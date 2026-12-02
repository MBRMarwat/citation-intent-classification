"""Two-stage inner-selection and outer-test training with fold-level checkpoints."""

from __future__ import annotations

import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .config import RevisionConfig
from .checkpoints import load_checkpoint, restore_rng, rng_state, save_checkpoint
from .constants import CCRO_CLASSES, CLASS_TO_INDEX
from .data import load_experiment_dataset, validate_prepared_targets
from .features import CCROFeatureExtractor, MatchedLexicalControl
from .features.lexical import LexicalControlConfig
from .io import (
    atomic_save_npz,
    atomic_write_csv,
    atomic_write_json,
    environment_manifest,
    package_source_hash,
    sha256_file,
)
from .losses import ClassificationLoss
from .models import CitationIntentModel
from .protocol import (
    freeze_suite, payload_hash, required_fold_artifacts, suite_payload,
    verify_fold_artifacts,
)
from .validation import validate_dictionary_provenance, validate_split_isolation


@dataclass(frozen=True, slots=True)
class FoldRequest:
    condition: str
    seed: int
    fold: int
    loss_name: str | None = None


class _EncodedDataset(Dataset):
    def __init__(
        self,
        encoded: dict[str, torch.Tensor],
        labels: np.ndarray,
        explicit: np.ndarray,
        indices: np.ndarray,
    ) -> None:
        self.encoded = encoded
        self.labels = torch.as_tensor(labels, dtype=torch.long)
        self.explicit = torch.as_tensor(explicit, dtype=torch.float32)
        self.indices = torch.as_tensor(indices, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int) -> dict[str, torch.Tensor]:
        index = int(self.indices[position])
        item = {name: values[index] for name, values in self.encoded.items()}
        item["labels"] = self.labels[index]
        item["explicit_features"] = self.explicit[index]
        item["row_index"] = torch.tensor(index, dtype=torch.long)
        return item


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _loader(
    encoded: dict[str, torch.Tensor],
    labels: np.ndarray,
    explicit: np.ndarray,
    indices: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    workers: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        _EncodedDataset(encoded, labels, explicit, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def _fusion_for_condition(condition: str) -> str:
    if condition == "scibert":
        return "none"
    if condition == "concat_ccro":
        return "concat"
    if condition in {"gated_ccro", "gated_lexical"}:
        return "gated"
    raise ValueError(f"Unknown experiment condition: {condition}")


def _build_model(config: RevisionConfig, condition: str) -> CitationIntentModel:
    return CitationIntentModel(
        config.model.checkpoint,
        num_labels=len(CCRO_CLASSES),
        fusion=_fusion_for_condition(condition),
        explicit_dim=config.model.explicit_dim,
        explicit_hidden_dim=config.model.explicit_hidden_dim,
        dropout=config.model.dropout,
        local_files_only=config.model.local_files_only,
        use_safetensors=config.model.use_safetensors,
        weights_revision=config.model.weights_revision,
        gradient_checkpointing=config.training.gradient_checkpointing,
    )


def _move_batch(
    batch: dict[str, torch.Tensor], device: torch.device
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    labels = batch.pop("labels").to(device, non_blocking=True)
    row_indices = batch.pop("row_index")
    inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    return inputs, labels, row_indices


def _predict(
    model: CitationIntentModel,
    loader: DataLoader,
    *,
    device: torch.device,
    explicit_override: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    model.eval()
    logits_batches: list[np.ndarray] = []
    label_batches: list[np.ndarray] = []
    index_batches: list[np.ndarray] = []
    gate_batches: list[np.ndarray] = []
    with torch.inference_mode():
        for raw_batch in loader:
            inputs, labels, row_indices = _move_batch(raw_batch, device)
            if explicit_override is not None:
                inputs["explicit_features"] = torch.as_tensor(
                    explicit_override[row_indices.numpy()], dtype=torch.float32, device=device
                )
            output = model(**inputs)
            logits_batches.append(output.logits.detach().cpu().numpy())
            label_batches.append(labels.detach().cpu().numpy())
            index_batches.append(row_indices.numpy())
            if output.gate is not None:
                gate_batches.append(output.gate.mean(dim=1).detach().cpu().numpy())
    result = {
        "logits": np.concatenate(logits_batches).astype(np.float32),
        "labels": np.concatenate(label_batches).astype(np.int64),
        "indices": np.concatenate(index_batches).astype(np.int64),
    }
    result["gate_mean"] = (
        np.concatenate(gate_batches).astype(np.float32)
        if gate_batches
        else np.full(len(result["labels"]), np.nan, dtype=np.float32)
    )
    return result


def _metric_payload(labels: np.ndarray, logits: np.ndarray) -> dict:
    if (
        logits.shape != (len(labels), len(CCRO_CLASSES))
        or not np.isfinite(logits).all() or not np.isin(labels, range(len(CCRO_CLASSES))).all()
    ):
        raise ValueError("Evaluation requires finite eight-class logits and valid labels.")
    predicted = logits.argmax(axis=1)
    report = classification_report(
        labels,
        predicted,
        labels=np.arange(len(CCRO_CLASSES)),
        target_names=CCRO_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    return {
        "macro_f1": float(f1_score(
            labels, predicted, labels=np.arange(len(CCRO_CLASSES)), average="macro", zero_division=0,
        )),
        "weighted_f1": float(f1_score(labels, predicted, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "recall": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in CCRO_CLASSES
        },
    }


def _integrated_gradients_explicit(
    model: CitationIntentModel,
    loader: DataLoader,
    *,
    device: torch.device,
    steps: int,
) -> pd.DataFrame:
    """Attribute predicted logits to explicit inputs using a zero baseline.

    The text representation is computed once and detached. Gradients therefore describe only the
    explicit branch and its interaction with the fixed text state in this trained model.
    """

    if steps < 2:
        raise ValueError("Integrated Gradients requires at least two integration steps.")
    model.eval()
    rows: list[dict[str, float | int]] = []
    for raw_batch in loader:
        inputs, _, row_indices = _move_batch(raw_batch, device)
        explicit = inputs.pop("explicit_features").detach()
        encoder_inputs = {
            key: value
            for key, value in inputs.items()
            if key in {"input_ids", "attention_mask", "token_type_ids"}
        }
        with torch.no_grad():
            text = model.encoder(**encoder_inputs).last_hidden_state[:, 0, :].detach()
            full_output = model.classify_representations(text, explicit)
            zero_output = model.classify_representations(text, torch.zeros_like(explicit))
            targets = full_output.logits.argmax(dim=1)
            full_target_logits = full_output.logits.gather(1, targets[:, None]).squeeze(1)
            zero_target_logits = zero_output.logits.gather(1, targets[:, None]).squeeze(1)
        gradient_sum = torch.zeros_like(explicit)
        for step in range(steps):
            alpha = (step + 0.5) / steps
            interpolated = (explicit * alpha).detach().requires_grad_(True)
            output = model.classify_representations(text, interpolated)
            selected = output.logits.gather(1, targets[:, None]).sum()
            gradient = torch.autograd.grad(selected, interpolated, retain_graph=False)[0]
            gradient_sum += gradient.detach()
        attributions = explicit * (gradient_sum / steps)
        for batch_index, row_index in enumerate(row_indices.tolist()):
            row: dict[str, float | int] = {
                "row_index": int(row_index),
                "predicted_class_index": int(targets[batch_index].cpu()),
                "attribution_sum": float(attributions[batch_index].sum().cpu()),
                "target_logit_delta": float(
                    (full_target_logits[batch_index] - zero_target_logits[batch_index]).cpu()
                ),
            }
            for class_index, class_name in enumerate(CCRO_CLASSES):
                safe_name = class_name.lower().replace(" ", "_")
                row[f"attribution_{safe_name}"] = float(
                    attributions[batch_index, class_index].cpu()
                )
            rows.append(row)
    return pd.DataFrame(rows)


def _step_optimizer_and_scheduler(scaler, optimizer, scheduler) -> bool:
    """Advance the schedule only when AMP actually performs an optimizer update."""
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    # GradScaler reduces its scale when nonfinite gradients cause a skipped update.
    updated = scaler.get_scale() >= previous_scale
    if updated:
        scheduler.step()
    return updated


def _train_epochs(
    model: CitationIntentModel,
    train_loader: DataLoader,
    labels_for_loss: np.ndarray,
    *,
    config: RevisionConfig,
    loss_name: str,
    epochs: int,
    validation_loader: DataLoader | None,
    checkpoint_path: Path | None = None,
    checkpoint_signature: str = "",
    checkpoint_interval_seconds: float = 2400,
) -> tuple[CitationIntentModel, list[dict], int]:
    device = _device()
    if config.training.require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA is required by this experiment configuration; CPU fallback refused.")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    updates_per_epoch = math.ceil(
        len(train_loader) / config.training.gradient_accumulation_steps
    )
    total_updates = max(1, updates_per_epoch * epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_updates * config.training.warmup_ratio),
        num_training_steps=total_updates,
    )
    objective = ClassificationLoss(
        loss_name,
        labels_for_loss,
        num_classes=len(CCRO_CLASSES),
        device=device,
    )
    use_amp = config.training.mixed_precision and device.type == "cuda"
    # torch.cuda.amp is retained for compatibility with the local PyTorch 2.2 CUDA build.
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    history: list[dict] = []
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = epochs
    best_macro = -math.inf
    epochs_without_gain = 0
    resume = None
    if checkpoint_path is not None and checkpoint_path.exists():
        resume = load_checkpoint(checkpoint_path, checkpoint_signature)
        model.load_state_dict(resume["model"])
        history = resume["history"]
        best_epoch = resume["best_epoch"]
        if resume["finished"]:
            return model, history, best_epoch
        optimizer.load_state_dict(resume["optimizer"])
        scheduler.load_state_dict(resume["scheduler"])
        scaler.load_state_dict(resume["scaler"])
        best_state = resume["best_state"]
        best_macro = resume["best_macro"]
        epochs_without_gain = resume["epochs_without_gain"]
    last_checkpoint_time = time.monotonic()

    def persist(epoch, step, epoch_generator, running_loss, updates, skipped, finished=False):
        nonlocal last_checkpoint_time
        if checkpoint_path is None:
            return
        save_checkpoint(checkpoint_path, {
            "signature": checkpoint_signature,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "history": history, "best_epoch": best_epoch, "best_state": best_state,
            "best_macro": best_macro, "epochs_without_gain": epochs_without_gain,
            "epoch": epoch, "step": step, "epoch_generator": epoch_generator,
            "running_loss": running_loss, "updates": updates, "skipped": skipped,
            "rng": rng_state(), "finished": finished,
        })
        last_checkpoint_time = time.monotonic()

    for epoch in range(resume["epoch"] if resume else 1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch_generator = train_loader.generator.get_state()
        start_step = 0
        running_loss = 0.0
        optimizer_updates = 0
        skipped_optimizer_updates = 0
        if resume:
            epoch_generator = resume["epoch_generator"]
            train_loader.generator.set_state(epoch_generator)
            start_step = resume["step"]
            running_loss = resume["running_loss"]
            optimizer_updates = resume["updates"]
            skipped_optimizer_updates = resume["skipped"]
        for step, raw_batch in enumerate(train_loader, start=1):
            if step <= start_step:
                continue
            if resume:
                restore_rng(resume["rng"])
                resume = None
            inputs, targets, _ = _move_batch(raw_batch, device)
            amp_context = (
                torch.cuda.amp.autocast(dtype=torch.float16) if use_amp else nullcontext()
            )
            with amp_context:
                output = model(**inputs)
                loss = objective(output.logits, targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss; refusing to save valid results.")
                # The final accumulation group may contain fewer microbatches.
                group_start = ((step - 1) // config.training.gradient_accumulation_steps) * (
                    config.training.gradient_accumulation_steps
                )
                group_size = min(
                    config.training.gradient_accumulation_steps, len(train_loader) - group_start
                )
                scaled_loss = loss / group_size
            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.detach().cpu())
            if (
                step % config.training.gradient_accumulation_steps == 0
                or step == len(train_loader)
            ):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.max_grad_norm)
                updated = _step_optimizer_and_scheduler(scaler, optimizer, scheduler)
                optimizer_updates += int(updated)
                skipped_optimizer_updates += int(not updated)
                optimizer.zero_grad(set_to_none=True)
                if time.monotonic() - last_checkpoint_time >= checkpoint_interval_seconds:
                    persist(epoch, step, epoch_generator, running_loss,
                            optimizer_updates, skipped_optimizer_updates)
        if resume:
            restore_rng(resume["rng"])
            resume = None
        epoch_row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": running_loss / max(1, len(train_loader)),
            "optimizer_updates": optimizer_updates,
            "skipped_optimizer_updates": skipped_optimizer_updates,
        }
        if validation_loader is not None:
            validation = _predict(model, validation_loader, device=device)
            validation_metrics = _metric_payload(validation["labels"], validation["logits"])
            epoch_row.update(
                {
                    "validation_macro_f1": validation_metrics["macro_f1"],
                    "validation_weighted_f1": validation_metrics["weighted_f1"],
                    "validation_accuracy": validation_metrics["accuracy"],
                }
            )
            if validation_metrics["macro_f1"] > best_macro + 1e-8:
                best_macro = validation_metrics["macro_f1"]
                best_epoch = epoch
                best_state = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
                epochs_without_gain = 0
            else:
                epochs_without_gain += 1
        history.append(epoch_row)
        if (
            validation_loader is not None
            and epochs_without_gain >= config.training.early_stopping_patience
        ):
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    persist(epochs + 1, 0, train_loader.generator.get_state(), 0.0, 0, 0, finished=True)
    return model, history, best_epoch


def _lexical_config(config: RevisionConfig) -> LexicalControlConfig:
    return LexicalControlConfig(
        cue_budget=config.lexical_control.cue_budget,
        candidate_max_features=config.lexical_control.candidate_max_features,
        ngram_min=config.lexical_control.ngram_min,
        ngram_max=config.lexical_control.ngram_max,
        min_df=config.lexical_control.min_df,
    )


def _features_for_partition(
    condition: str,
    texts: list[str],
    labels: np.ndarray,
    fit_indices: np.ndarray,
    *,
    ccro_features: np.ndarray,
    config: RevisionConfig,
) -> tuple[np.ndarray, list[dict] | None]:
    if condition == "gated_lexical":
        extractor = MatchedLexicalControl(_lexical_config(config))
        extractor.fit([texts[index] for index in fit_indices], labels[fit_indices])
        return extractor.transform(texts), extractor.export_cues()
    if condition == "scibert":
        return np.zeros_like(ccro_features, dtype=np.float32), None
    return ccro_features, None


def _indices_for_fold(
    frame: pd.DataFrame, split_manifest: pd.DataFrame, *, seed: int, fold: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    subset = split_manifest[
        (split_manifest["seed"].astype(int) == seed)
        & (split_manifest["outer_fold"].astype(int) == fold)
    ]
    if len(subset) != len(frame):
        raise ValueError(f"Split seed={seed}, fold={fold} does not cover the dataset exactly once.")
    partition_by_id = subset.set_index("example_id")["partition"]
    partitions = frame["example_id"].map(partition_by_id)
    if partitions.isna().any():
        raise ValueError("Split manifest is missing experiment examples.")
    return (
        np.flatnonzero(partitions.eq("train").to_numpy()),
        np.flatnonzero(partitions.eq("validation").to_numpy()),
        np.flatnonzero(partitions.eq("test").to_numpy()),
    )


def run_fold(config: RevisionConfig, request: FoldRequest) -> Path:
    if request.condition not in config.experiment.conditions:
        raise ValueError(f"Condition {request.condition!r} is not declared in the configuration.")
    if request.seed not in config.experiment.seeds:
        raise ValueError(f"Seed {request.seed} is not declared in the configuration.")
    if not 1 <= request.fold <= config.experiment.outer_folds:
        raise ValueError("Fold number is outside the declared outer-fold range.")

    if config.training.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; activate a CUDA-enabled PyTorch environment.")
    if request.loss_name is not None:
        raise ValueError("Per-condition loss overrides are forbidden; use the shared configuration.")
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
    frame = load_experiment_dataset(config.data.dataset_path)
    split_manifest = pd.read_csv(config.data.splits_path, dtype={"example_id": str})
    train_indices, validation_indices, test_indices = _indices_for_fold(
        frame, split_manifest, seed=request.seed, fold=request.fold
    )
    outer_train_indices = np.concatenate((train_indices, validation_indices))
    texts = frame["Citation_Text"].astype(str).tolist()
    labels = frame["CCRO_Class"].map(CLASS_TO_INDEX).to_numpy(dtype=np.int64)
    from .pilot import select_fold_loss

    freeze_suite(config)
    loss_name, loss_selection = select_fold_loss(config, request)
    fold_dir = (
        config.experiment.output_root
        / request.condition
        / f"seed-{request.seed}"
        / f"fold-{request.fold}"
    )
    fold_dir.mkdir(parents=True, exist_ok=True)
    signature_payload = {
        "suite": suite_payload(config),
        "condition": request.condition,
        "seed": request.seed,
        "fold": request.fold,
        "loss": loss_name,
        "loss_selection": loss_selection,
    }
    signature = payload_hash(signature_payload)
    completion_path = fold_dir / "complete.json"
    if completion_path.exists():
        existing = json.loads(completion_path.read_text(encoding="utf-8"))
        if existing.get("signature") == signature:
            verify_fold_artifacts(fold_dir, existing)
            for name in ("selection_recovery.pt", "refit_recovery.pt"):
                (fold_dir / name).unlink(missing_ok=True)
                (fold_dir / (name + ".tmp")).unlink(missing_ok=True)
            return fold_dir
        raise RuntimeError(f"Existing fold has a different signature: {fold_dir}")

    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    _seed_everything(request.seed * 100 + request.fold)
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
    ccro_extractor = CCROFeatureExtractor.from_csv(config.data.dictionary_path)
    ccro_features = ccro_extractor.transform(
        texts, relation_strength=config.model.ontology_relation_strength
    )

    inner_features, _ = _features_for_partition(
        request.condition,
        texts,
        labels,
        train_indices,
        ccro_features=ccro_features,
        config=config,
    )
    train_loader = _loader(
        encoded,
        labels,
        inner_features,
        train_indices,
        batch_size=config.training.train_batch_size,
        shuffle=True,
        seed=request.seed,
        workers=config.training.num_workers,
    )
    validation_loader = _loader(
        encoded,
        labels,
        inner_features,
        validation_indices,
        batch_size=config.training.eval_batch_size,
        shuffle=False,
        seed=request.seed,
        workers=config.training.num_workers,
    )
    selection_model = _build_model(config, request.condition)
    selection_model, selection_history, best_epoch = _train_epochs(
        selection_model,
        train_loader,
        labels[train_indices],
        config=config,
        loss_name=loss_name,
        epochs=config.training.max_epochs,
        validation_loader=validation_loader,
        checkpoint_path=fold_dir / "selection_recovery.pt",
        checkpoint_signature=signature + ":selection",
    )
    del selection_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    _seed_everything(request.seed * 100 + request.fold)
    final_features, lexical_cues = _features_for_partition(
        request.condition,
        texts,
        labels,
        outer_train_indices,
        ccro_features=ccro_features,
        config=config,
    )
    final_train_loader = _loader(
        encoded,
        labels,
        final_features,
        outer_train_indices,
        batch_size=config.training.train_batch_size,
        shuffle=True,
        seed=request.seed,
        workers=config.training.num_workers,
    )
    final_model = _build_model(config, request.condition)
    final_model, final_history, _ = _train_epochs(
        final_model,
        final_train_loader,
        labels[outer_train_indices],
        config=config,
        loss_name=loss_name,
        epochs=best_epoch,
        validation_loader=None,
        checkpoint_path=fold_dir / "refit_recovery.pt",
        checkpoint_signature=signature + ":refit",
    )
    test_loader = _loader(
        encoded,
        labels,
        final_features,
        test_indices,
        batch_size=config.training.eval_batch_size,
        shuffle=False,
        seed=request.seed,
        workers=config.training.num_workers,
    )
    device = _device()
    prediction = _predict(final_model, test_loader, device=device)
    metrics = _metric_payload(prediction["labels"], prediction["logits"])

    intervention: dict[str, float | dict] | None = None
    if _fusion_for_condition(request.condition) != "none":
        zero_features = np.zeros_like(final_features)
        zero_prediction = _predict(
            final_model, test_loader, device=device, explicit_override=zero_features
        )
        generator = np.random.default_rng(request.seed * 100 + request.fold)
        permuted_features = final_features.copy()
        permuted_features[test_indices] = permuted_features[
            generator.permutation(test_indices)
        ]
        permuted_prediction = _predict(
            final_model, test_loader, device=device, explicit_override=permuted_features
        )
        zero_metrics = _metric_payload(zero_prediction["labels"], zero_prediction["logits"])
        permutation_metrics = _metric_payload(
            permuted_prediction["labels"], permuted_prediction["logits"]
        )
        normal_predicted = prediction["logits"].argmax(axis=1)
        intervention = {
            "zero_explicit": zero_metrics,
            "permute_explicit": permutation_metrics,
            "macro_f1_delta_zero": metrics["macro_f1"] - zero_metrics["macro_f1"],
            "macro_f1_delta_permutation": (
                metrics["macro_f1"] - permutation_metrics["macro_f1"]
            ),
            "prediction_flip_rate_zero": float(
                np.mean(normal_predicted != zero_prediction["logits"].argmax(axis=1))
            ),
            "prediction_flip_rate_permutation": float(
                np.mean(normal_predicted != permuted_prediction["logits"].argmax(axis=1))
            ),
        }
        attribution_frame = _integrated_gradients_explicit(
            final_model,
            test_loader,
            device=device,
            steps=config.experiment.attribution_steps,
        )
        attribution_frame.insert(
            0,
            "example_id",
            frame.iloc[attribution_frame["row_index"].to_numpy()]["example_id"].to_numpy(),
        )
        attribution_frame["predicted_class"] = attribution_frame[
            "predicted_class_index"
        ].map(lambda index: CCRO_CLASSES[int(index)])
        atomic_write_csv(fold_dir / "explicit_attributions.csv", attribution_frame)

    probabilities = torch.softmax(torch.from_numpy(prediction["logits"]), dim=1).numpy()
    predicted = prediction["logits"].argmax(axis=1)
    prediction_frame = pd.DataFrame(
        {
            "example_id": frame.iloc[prediction["indices"]]["example_id"].to_numpy(),
            "seed": request.seed,
            "fold": request.fold,
            "condition": request.condition,
            "true_class": [CCRO_CLASSES[index] for index in prediction["labels"]],
            "predicted_class": [CCRO_CLASSES[index] for index in predicted],
            "confidence": probabilities.max(axis=1),
            "gate_mean": prediction["gate_mean"],
        }
    )
    for class_index, class_name in enumerate(CCRO_CLASSES):
        safe_name = class_name.lower().replace(" ", "_")
        prediction_frame[f"probability_{safe_name}"] = probabilities[:, class_index]
    atomic_write_csv(fold_dir / "predictions.csv", prediction_frame)
    atomic_save_npz(
        fold_dir / "logits.npz",
        example_indices=prediction["indices"],
        labels=prediction["labels"],
        logits=prediction["logits"],
        gate_mean=prediction["gate_mean"],
        explicit_features=final_features[test_indices],
    )
    atomic_write_json(fold_dir / "metrics.json", metrics)
    atomic_write_json(
        fold_dir / "training_history.json",
        {
            "selection": selection_history,
            "selected_epoch": best_epoch,
            "final_refit": final_history,
        },
    )
    if intervention is not None:
        atomic_write_json(fold_dir / "explicit_interventions.json", intervention)
    if lexical_cues is not None:
        atomic_write_json(fold_dir / "lexical_cues.json", lexical_cues)
    if request.condition in {"concat_ccro", "gated_ccro"}:
        audit_rows = []
        for index in test_indices:
            audit_rows.append(
                {
                    "example_id": frame.iloc[index]["example_id"],
                    "trigger_hits": json.dumps(
                        ccro_extractor.explain(texts[index]), ensure_ascii=False
                    ),
                }
            )
        atomic_write_csv(fold_dir / "trigger_audit.csv", pd.DataFrame(audit_rows))
    if config.experiment.save_model_checkpoints:
        temporary_checkpoint = fold_dir / ".model.pt.tmp"
        torch.save(final_model.state_dict(), temporary_checkpoint)
        os.replace(temporary_checkpoint, fold_dir / "model.pt")

    elapsed = time.perf_counter() - started
    counts = lambda indices: {
        name: int(np.sum(labels[indices] == class_index))
        for class_index, name in enumerate(CCRO_CLASSES)
    }
    completion = {
        "signature": signature,
        "signature_payload": signature_payload,
        "suite_signature": payload_hash(signature_payload["suite"]),
        "loss_selection": loss_selection,
        "condition": request.condition,
        "seed": request.seed,
        "fold": request.fold,
        "loss": loss_name,
        "selected_epoch": best_epoch,
        "runtime_seconds": elapsed,
        "class_counts": {
            "inner_train": counts(train_indices),
            "inner_validation": counts(validation_indices),
            "outer_train": counts(outer_train_indices),
            "outer_test": counts(test_indices),
        },
        "validation_resampled": False,
        "test_used_for_selection": False,
        "environment": environment_manifest(),
        "peak_cuda_allocated_bytes": (
            torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0
        ),
        "implementation_sha256": package_source_hash(),
        "metrics": metrics,
        "artifact_sha256": {
            name: sha256_file(fold_dir / name)
            for name in required_fold_artifacts(
                request.condition, config.experiment.save_model_checkpoints
            )
        },
    }
    atomic_write_json(fold_dir / "complete.json", completion)
    for recovery_name in ("selection_recovery.pt", "refit_recovery.pt"):
        (fold_dir / recovery_name).unlink(missing_ok=True)
        (fold_dir / (recovery_name + ".tmp")).unlink(missing_ok=True)
    return fold_dir


def suite_requests(config: RevisionConfig) -> Iterable[FoldRequest]:
    for condition in config.experiment.conditions:
        for seed in config.experiment.seeds:
            for fold in range(1, config.experiment.outer_folds + 1):
                yield FoldRequest(condition=condition, seed=seed, fold=fold)


def run_suite(config: RevisionConfig, *, progress=None) -> list[Path]:
    completed: list[Path] = []
    for request in suite_requests(config):
        destination = run_fold(config, request)
        completed.append(destination)
        if progress is not None:
            progress(request, destination)
    return completed

