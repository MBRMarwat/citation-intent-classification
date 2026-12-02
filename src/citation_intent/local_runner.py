"""Preflight and sequential orchestration for local CUDA experiments."""

from __future__ import annotations

import json

import torch
from transformers import AutoTokenizer

from .config import RevisionConfig
from .data import validate_prepared_targets
from .io import atomic_write_json, environment_manifest
from .protocol import freeze_suite, payload_hash, suite_payload
from .reporting import build_final_report
from .training import FoldRequest, _build_model, run_fold, run_suite
from .validation import validate_dictionary, validate_dictionary_provenance, validate_split_isolation


def preflight(config: RevisionConfig, *, model_smoke: bool = True) -> dict:
    """Check inputs and an actual GPU forward/backward pass without starting training."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select a CUDA-enabled PyTorch environment.")
    if config.data.source_path is None:
        raise ValueError("The local confirmatory suite requires the original consensus source_path.")
    target_report = validate_prepared_targets(config.data.source_path, config.data.dataset_path)
    split_report = validate_split_isolation(
        config.data.dataset_path, config.data.splits_path,
        expected_seeds=config.experiment.seeds, outer_folds=config.experiment.outer_folds,
    )
    provenance = validate_dictionary_provenance(
        config.data.dictionary_path, config.data.dictionary_provenance_path,
        require_complete=False,
    )
    if config.experiment.loss_selection != "nested_pilot":
        raise ValueError("The local confirmatory suite requires loss_selection=nested_pilot.")
    if not config.model.use_safetensors or not config.model.weights_revision:
        raise ValueError("A pinned safetensors weight revision is required.")
    result = {
        "environment": environment_manifest(), "splits": split_report,
        "targets": target_report,
        "dictionary": validate_dictionary(config.data.dictionary_path),
        "dictionary_provenance": provenance, "gpu_forward_backward": "not_requested",
        "suite": suite_payload(config),
        "warnings": (
            [f"Provenance metadata is incomplete for {provenance['incomplete_rows']} dictionary rules. "
             "Rule independence cannot be established; disclose this in research claims."]
            if not provenance["complete"] else []
        ),
        "pilot_trainings": 6 * len(config.experiment.seeds) * config.experiment.outer_folds,
        "confirmatory_folds": (
            len(config.experiment.conditions) * len(config.experiment.seeds)
            * config.experiment.outer_folds
        ),
    }
    if model_smoke:
        tokenizer = AutoTokenizer.from_pretrained(
            config.model.checkpoint, local_files_only=config.model.local_files_only,
        )
        # Preserve RNGs so preflight cannot alter subsequent model initialization.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            model = _build_model(config, "gated_ccro").to("cuda").train()
            torch.cuda.reset_peak_memory_stats()
            batch = tokenizer(
                ["This approach extends previous work."] * config.training.train_batch_size,
                return_tensors="pt", padding="max_length", truncation=True,
                max_length=config.model.max_length,
            )
            batch = {key: value.to("cuda") for key, value in batch.items()}
            features = torch.ones(
                (config.training.train_batch_size, config.model.explicit_dim), device="cuda",
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.learning_rate)
            scaler = torch.cuda.amp.GradScaler(
                enabled=config.training.mixed_precision, init_scale=128.0,
            )
            with torch.cuda.amp.autocast(enabled=config.training.mixed_precision):
                output = model(**batch, explicit_features=features)
                loss = torch.nn.functional.cross_entropy(
                    output.logits,
                    torch.ones(config.training.train_batch_size, dtype=torch.long, device="cuda"),
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            if not optimizer.state or not torch.isfinite(loss) or not any(
                parameter.grad is not None for parameter in model.encoder.parameters()
            ):
                raise RuntimeError("GPU smoke test failed: invalid loss, gradients or optimizer update.")
            result["gpu_forward_backward"] = "passed"
            result["smoke_loss"] = float(loss.detach().cpu())
            result["gpu_optimizer_update"] = "passed"
            result["smoke_batch_size"] = config.training.train_batch_size
            result["smoke_sequence_length"] = config.model.max_length
            result["smoke_peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
            del output, loss, model, batch, features, optimizer, scaler
        torch.cuda.empty_cache()
    result["suite_signature"] = payload_hash(result["suite"])
    return result


def run_local_suite(config: RevisionConfig) -> dict:
    """Run independent per-fold loss selection and the matched confirmatory suite."""
    checks = preflight(config)
    for warning in checks["warnings"]:
        print(f"DISCLOSURE: {warning}", flush=True)
    revision_root = config.experiment.output_root.parent
    freeze_suite(config)
    atomic_write_json(revision_root / "preflight.json", checks)
    print(json.dumps(checks["environment"], indent=2), flush=True)
    print(
        f"Nested loss pilot: {checks['pilot_trainings']} trainings; "
        f"confirmatory suite: {checks['confirmatory_folds']} folds.", flush=True,
    )
    first_request = FoldRequest(config.experiment.conditions[0], config.experiment.seeds[0], 1)
    first_dir = run_fold(config, first_request)
    completion = json.loads((first_dir / "complete.json").read_text(encoding="utf-8"))
    hours = float(completion["runtime_seconds"]) / 3600.0
    print(f"First model-fold runtime (excluding its loss pilot): {hours:.2f} hours.", flush=True)
    print("Total duration also includes independent six-training pilots and diagnostics.", flush=True)
    completed = run_suite(
        config,
        progress=lambda request, destination: print(
            f"COMPLETE condition={request.condition} seed={request.seed} "
            f"fold={request.fold}: {destination}", flush=True,
        ),
    )
    report_dir = revision_root / "final_report"
    report = build_final_report(
        config.experiment.output_root, report_dir, config=config,
        expected_folds_per_condition=len(config.experiment.seeds) * config.experiment.outer_folds,
    )
    return {
        "loss_selection": "nested_pilot", "completed_fold_directories": len(completed),
        "report_dir": str(report_dir), "report": report,
    }
