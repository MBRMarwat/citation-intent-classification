"""Small inner-validation-only loss pilot; outer test labels are never evaluated."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from .config import RevisionConfig
from .constants import CLASS_TO_INDEX
from .data import load_experiment_dataset, validate_prepared_targets
from .features import CCROFeatureExtractor
from .io import (
    atomic_write_csv,
    atomic_write_json,
    sha256_file,
)
from .training import (
    FoldRequest,
    _build_model,
    _features_for_partition,
    _indices_for_fold,
    _loader,
    _seed_everything,
    _train_epochs,
)
from .protocol import (
    freeze_suite, nested_pilot_dir, payload_hash, suite_payload, verify_pilot_result,
)
from .validation import validate_dictionary_provenance, validate_split_isolation


def run_loss_pilot(
    config: RevisionConfig,
    *,
    seed: int,
    fold: int,
    conditions: Sequence[str] = ("scibert", "gated_ccro"),
    losses: Sequence[str] = ("cross_entropy", "class_weight", "logit_adjustment"),
    output_dir: str | Path | None = None,
) -> dict:
    """Select one shared loss from inner validation only.

    The selected loss maximizes mean inner-validation macro-F1 across the baseline and proposed
    condition, preventing the loss choice from favoring only one side of the primary comparison.
    """

    if seed not in config.experiment.seeds or not 1 <= fold <= config.experiment.outer_folds:
        raise ValueError("Pilot seed/fold must belong to the configured experiment.")
    if config.training.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for loss-pilot training.")
    if config.data.source_path is not None:
        validate_prepared_targets(config.data.source_path, config.data.dataset_path)
    validate_split_isolation(
        config.data.dataset_path, config.data.splits_path,
        expected_seeds=config.experiment.seeds, outer_folds=config.experiment.outer_folds,
    )
    validate_dictionary_provenance(
        config.data.dictionary_path,
        config.data.dictionary_provenance_path,
        require_complete=False,
    )
    freeze_suite(config)
    destination = Path(output_dir) if output_dir is not None else nested_pilot_dir(config, seed, fold)
    destination.mkdir(parents=True, exist_ok=True)
    signature_payload = {
        "suite": suite_payload(config),
        "seed": seed,
        "fold": fold,
        "conditions": list(conditions),
        "losses": list(losses),
    }
    signature = payload_hash(signature_payload)
    result_path = destination / "result.json"
    if result_path.exists():
        existing = json.loads(result_path.read_text(encoding="utf-8"))
        if existing.get("signature") == signature:
            verify_pilot_result(destination, existing)
            return existing
        raise RuntimeError("Existing loss pilot has a different configuration signature.")

    frame = load_experiment_dataset(config.data.dataset_path)
    manifest = pd.read_csv(config.data.splits_path, dtype={"example_id": str})
    train_indices, validation_indices, _ = _indices_for_fold(
        frame, manifest, seed=seed, fold=fold
    )
    texts = frame["Citation_Text"].astype(str).tolist()
    labels = frame["CCRO_Class"].map(CLASS_TO_INDEX).to_numpy(dtype=np.int64)
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.checkpoint, local_files_only=config.model.local_files_only
    )
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=config.model.max_length,
        return_tensors="pt",
    )
    extractor = CCROFeatureExtractor.from_csv(config.data.dictionary_path)
    ccro = extractor.transform(
        texts, relation_strength=config.model.ontology_relation_strength
    )
    rows: list[dict] = []
    for condition in conditions:
        explicit, _ = _features_for_partition(
            condition,
            texts,
            labels,
            train_indices,
            ccro_features=ccro,
            config=config,
        )
        for loss_name in losses:
            run_path = destination / condition / loss_name
            run_path.mkdir(parents=True, exist_ok=True)
            completed_path = run_path / "complete.json"
            if completed_path.exists():
                completed = json.loads(completed_path.read_text(encoding="utf-8"))
                if completed["signature"] != signature:
                    raise RuntimeError(f"Pilot checkpoint signature differs: {completed_path}")
                rows.append(completed["metrics"])
                (run_path / "recovery.pt").unlink(missing_ok=True)
                continue
            run_seed = seed * 100 + fold
            _seed_everything(run_seed)
            train_loader = _loader(
                encoded,
                labels,
                explicit,
                train_indices,
                batch_size=config.training.train_batch_size,
                shuffle=True,
                seed=run_seed,
                workers=config.training.num_workers,
            )
            validation_loader = _loader(
                encoded,
                labels,
                explicit,
                validation_indices,
                batch_size=config.training.eval_batch_size,
                shuffle=False,
                seed=run_seed,
                workers=config.training.num_workers,
            )
            model = _build_model(config, condition)
            started = time.perf_counter()
            model, history, best_epoch = _train_epochs(
                model,
                train_loader,
                labels[train_indices],
                config=config,
                loss_name=loss_name,
                epochs=config.training.max_epochs,
                validation_loader=validation_loader,
                checkpoint_path=run_path / "recovery.pt",
                checkpoint_signature=signature + ":" + condition + ":" + loss_name,
            )
            best_row = max(history, key=lambda row: row["validation_macro_f1"])
            rows.append(
                {
                    "condition": condition,
                    "loss": loss_name,
                    "best_epoch": best_epoch,
                    "validation_macro_f1": best_row["validation_macro_f1"],
                    "validation_weighted_f1": best_row["validation_weighted_f1"],
                    "validation_accuracy": best_row["validation_accuracy"],
                }
            )
            atomic_write_json(completed_path, {
                "signature": signature, "metrics": rows[-1], "history": history,
                "runtime_seconds": time.perf_counter() - started,
                "outer_test_evaluated": False,
            })
            (run_path / "recovery.pt").unlink(missing_ok=True)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    metrics = pd.DataFrame(rows)
    ranking = (
        metrics.groupby("loss", as_index=False)["validation_macro_f1"]
        .mean()
        .sort_values(["validation_macro_f1", "loss"], ascending=[False, True])
    )
    selected_loss = str(ranking.iloc[0]["loss"])
    result = {
        "signature": signature,
        "signature_payload": signature_payload,
        "seed": seed,
        "fold": fold,
        "selection_data": "inner_validation_only",
        "outer_test_evaluated": False,
        "selection_rule": "highest mean validation macro-F1 across declared conditions",
        "selected_loss": selected_loss,
        "ranking": ranking.to_dict(orient="records"),
    }
    atomic_write_csv(destination / "metrics.csv", metrics)
    result["metrics_sha256"] = sha256_file(destination / "metrics.csv")
    result["completion_sha256"] = {
        f"{condition}/{loss}/complete.json": sha256_file(
            destination / condition / loss / "complete.json"
        )
        for condition in conditions for loss in losses
    }
    verify_pilot_result(destination, result)
    atomic_write_json(result_path, result)
    return result


def select_fold_loss(config: RevisionConfig, request: FoldRequest) -> tuple[str, dict]:
    """Every condition in a matched fold uses the same nested selection procedure."""
    if request.loss_name is not None:
        raise ValueError("Per-condition loss overrides are forbidden; use the shared configuration.")
    if config.experiment.loss_selection == "fixed":
        return config.experiment.primary_loss, {
            "method": "fixed", "selected_loss": config.experiment.primary_loss,
        }
    if config.experiment.loss_selection != "nested_pilot":
        raise ValueError("loss_selection must be nested_pilot or fixed.")
    result = run_loss_pilot(
        config, seed=request.seed, fold=request.fold,
        output_dir=nested_pilot_dir(config, request.seed, request.fold),
    )
    return result["selected_loss"], {
        "method": "nested_pilot", "seed": request.seed, "fold": request.fold,
        "selected_loss": result["selected_loss"], "pilot_signature": result["signature"],
        "pilot_result_sha256": sha256_file(
            nested_pilot_dir(config, request.seed, request.fold) / "result.json"
        ),
    }

