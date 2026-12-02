"""Shared experiment identity for recovery, matched comparisons, and reporting."""

from __future__ import annotations

import json
import platform
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .config import RevisionConfig
from .io import atomic_write_json, package_source_hash, sha256_file, stable_hash


def payload_hash(payload: dict) -> str:
    return stable_hash(json.dumps(payload, sort_keys=True))


def suite_payload(config: RevisionConfig) -> dict:
    return {
        "protocol_version": "nested-loss-v1",
        "config": config.as_dict(),
        "implementation_sha256": package_source_hash(),
        "runtime": {
            "python": platform.python_version(),
            "packages": {name: version(name) for name in (
                "torch", "transformers", "tokenizers", "numpy", "pandas", "scikit-learn",
                "scipy", "huggingface-hub", "safetensors",
            )},
        },
        "input_sha256": {
            key: sha256_file(value) for key, value in input_paths(config).items()
        },
    }


def input_paths(config: RevisionConfig) -> dict[str, Path]:
    paths = {
        "dataset": config.data.dataset_path,
        "dictionary": config.data.dictionary_path,
        "dictionary_provenance": config.data.dictionary_provenance_path,
        "splits": config.data.splits_path,
    }
    if config.data.source_path is not None:
        paths["consensus_source"] = config.data.source_path
    return paths


def nested_pilot_dir(config: RevisionConfig, seed: int, fold: int) -> Path:
    return (
        config.experiment.output_root.parent / "development" / "nested_loss_pilot"
        / f"seed-{seed}" / f"fold-{fold}"
    )


def freeze_suite(config: RevisionConfig) -> dict:
    suite = suite_payload(config)
    frozen = {"suite": suite, "suite_signature": payload_hash(suite)}
    path = config.experiment.output_root.parent / "frozen_runtime_config.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != frozen:
            raise RuntimeError(
                "Frozen protocol differs; use a new experiment directory, "
                "for example runs/revision_v2/confirmatory."
            )
    else:
        atomic_write_json(path, frozen)
    return frozen


def required_fold_artifacts(condition: str, save_model: bool) -> set[str]:
    names = {"metrics.json", "predictions.csv", "logits.npz", "training_history.json"}
    if condition != "scibert":
        names.update({"explicit_attributions.csv", "explicit_interventions.json"})
    if condition in {"concat_ccro", "gated_ccro"}:
        names.add("trigger_audit.csv")
    if condition == "gated_lexical":
        names.add("lexical_cues.json")
    if save_model:
        names.add("model.pt")
    return names


def verify_fold_artifacts(directory: Path, payload: dict) -> None:
    required = required_fold_artifacts(
        payload["condition"],
        payload["signature_payload"]["suite"]["config"]["experiment"]["save_model_checkpoints"],
    )
    hashes = payload.get("artifact_sha256", {})
    if not required.issubset(hashes):
        raise ValueError(f"Fold artifact manifest is incomplete: {directory}")
    for name in required:
        path = directory / name
        if not path.is_file() or sha256_file(path) != hashes[name]:
            raise ValueError(f"Missing or modified fold artifact: {path}")


def verify_pilot_result(directory: Path, result: dict) -> None:
    identity = result.get("signature_payload", {})
    if payload_hash(identity) != result.get("signature"):
        raise ValueError(f"Invalid nested pilot signature: {directory}")
    expected = {
        f"{condition}/{loss}/complete.json"
        for condition in identity["conditions"] for loss in identity["losses"]
    }
    hashes = result.get("completion_sha256", {})
    if set(hashes) != expected:
        raise ValueError(f"Incomplete nested pilot evidence: {directory}")
    rows = []
    for name in sorted(expected):
        path = directory / name
        if not path.is_file() or sha256_file(path) != hashes[name]:
            raise ValueError(f"Missing or modified pilot completion: {path}")
        completed = json.loads(path.read_text(encoding="utf-8"))
        condition, loss, _ = name.split("/")
        if (
            completed.get("signature") != result["signature"]
            or completed["metrics"]["condition"] != condition
            or completed["metrics"]["loss"] != loss
        ):
            raise ValueError(f"Incompatible pilot completion: {path}")
        rows.append(completed["metrics"])
    ranking = (
        pd.DataFrame(rows).groupby("loss", as_index=False)["validation_macro_f1"].mean()
        .sort_values(["validation_macro_f1", "loss"], ascending=[False, True])
    )
    if (
        not pd.DataFrame(rows)["validation_macro_f1"].between(0, 1).all()
        or ranking.to_dict(orient="records") != result.get("ranking")
        or str(ranking.iloc[0]["loss"]) != result.get("selected_loss")
    ):
        raise ValueError(f"Pilot selection does not reproduce from completion records: {directory}")
    metrics_path = directory / "metrics.csv"
    if not metrics_path.is_file() or sha256_file(metrics_path) != result.get("metrics_sha256"):
        raise ValueError(f"Missing or modified pilot metrics: {directory}")
