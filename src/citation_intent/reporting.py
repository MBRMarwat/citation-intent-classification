"""Aggregate only complete, signature-bearing folds and run primary comparisons."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import numpy as np

from .config import RevisionConfig
from .constants import CCRO_CLASSES, CORE_CONDITIONS
from .io import atomic_write_csv, atomic_write_json, sha256_file
from .protocol import payload_hash, suite_payload, verify_fold_artifacts, verify_pilot_result
from .statistics import corrected_resampled_t_test, holm_adjust


PRIMARY_COMPARISONS = (
    ("gated_ccro", "scibert"),
    ("gated_ccro", "concat_ccro"),
    ("gated_ccro", "gated_lexical"),
)


def collect_complete_folds(
    output_root: str | Path, *, config: RevisionConfig | None = None,
) -> pd.DataFrame:
    rows: list[dict] = []
    suite_signature = payload_hash(suite_payload(config)) if config is not None else None
    selected_losses: dict[tuple[int, int], dict] = {}
    for path in sorted(Path(output_root).glob("*/seed-*/fold-*/complete.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        identity = payload.get("signature_payload")
        if not identity or payload_hash(identity) != payload.get("signature"):
            raise ValueError(f"Missing or invalid fold signature: {path}")
        actual_suite = payload_hash(identity["suite"])
        if suite_signature is None:
            suite_signature = actual_suite
        if actual_suite != suite_signature or payload.get("suite_signature") != actual_suite:
            raise ValueError(f"Incompatible experiment/input/source signatures: {path}")
        for field in ("condition", "seed", "fold", "loss", "loss_selection"):
            if payload.get(field) != identity.get(field):
                raise ValueError(f"Completion metadata disagrees with signature ({field}): {path}")
        experiment = identity["suite"]["config"]["experiment"]
        condition, seed, fold = payload["condition"], payload["seed"], payload["fold"]
        if (
            condition not in experiment["conditions"] or seed not in experiment["seeds"]
            or not 1 <= fold <= experiment["outer_folds"]
            or path.parent.name != f"fold-{fold}"
            or path.parent.parent.name != f"seed-{seed}"
            or path.parent.parent.parent.name != condition
        ):
            raise ValueError(f"Unexpected fold identity or directory: {path}")
        key = (seed, fold)
        selection = payload["loss_selection"]
        if selection.get("method") != experiment["loss_selection"]:
            raise ValueError(f"Unexpected loss selection method: {path}")
        if selection["method"] == "nested_pilot":
            pilot_path = (
                Path(output_root).parent / "development" / "nested_loss_pilot"
                / f"seed-{seed}" / f"fold-{fold}" / "result.json"
            )
            if (
                selection.get("seed") != seed or selection.get("fold") != fold
                or not pilot_path.is_file()
                or sha256_file(pilot_path) != selection.get("pilot_result_sha256")
            ):
                raise ValueError(f"Missing or incompatible nested pilot evidence: {path}")
            pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
            verify_pilot_result(pilot_path.parent, pilot)
            pilot_identity = pilot.get("signature_payload", {})
            if (
                pilot.get("signature") != selection.get("pilot_signature")
                or payload_hash(pilot_identity) != pilot.get("signature")
                or payload_hash(pilot_identity.get("suite", {})) != actual_suite
                or pilot.get("selected_loss") != payload["loss"]
                or pilot.get("seed") != seed or pilot.get("fold") != fold
                or pilot.get("outer_test_evaluated") is not False
                or pilot_identity.get("conditions") != ["scibert", "gated_ccro"]
                or pilot_identity.get("losses") != [
                    "cross_entropy", "class_weight", "logit_adjustment",
                ]
            ):
                raise ValueError(f"Nested pilot identity disagrees with trained fold: {path}")
        if key in selected_losses and selected_losses[key] != selection:
            raise ValueError(f"Matched conditions used different loss selection: {path}")
        selected_losses[key] = selection
        if selection.get("selected_loss") != payload["loss"]:
            raise ValueError(f"Selected and trained losses differ: {path}")
        if payload.get("test_used_for_selection") is not False:
            raise ValueError(f"Fold does not assert test_used_for_selection=false: {path}")
        if payload.get("validation_resampled") is not False:
            raise ValueError(f"Fold does not assert validation_resampled=false: {path}")
        verify_fold_artifacts(path.parent, payload)
        metrics = payload["metrics"]
        saved_metrics = json.loads((path.parent / "metrics.json").read_text(encoding="utf-8"))
        from .training import _metric_payload

        with np.load(path.parent / "logits.npz", allow_pickle=False) as arrays:
            reproduced = _metric_payload(arrays["labels"], arrays["logits"])
        if metrics != saved_metrics or metrics != reproduced:
            raise ValueError(f"Metrics do not reproduce from saved logits: {path}")
        row = {
            "condition": payload["condition"],
            "seed": int(payload["seed"]),
            "fold": int(payload["fold"]),
            "macro_f1": float(metrics["macro_f1"]),
            "weighted_f1": float(metrics["weighted_f1"]),
            "accuracy": float(metrics["accuracy"]),
            "runtime_seconds": float(payload["runtime_seconds"]),
            "outer_train_size": sum(payload["class_counts"]["outer_train"].values()),
            "outer_test_size": sum(payload["class_counts"]["outer_test"].values()),
            "path": str(path.parent),
            "loss": payload["loss"],
            "suite_signature": actual_suite,
        }
        for class_name in CCRO_CLASSES:
            class_metrics = metrics["per_class"][class_name]
            safe = class_name.lower().replace(" ", "_")
            row[f"{safe}_precision"] = float(class_metrics["precision"])
            row[f"{safe}_recall"] = float(class_metrics["recall"])
            row[f"{safe}_f1"] = float(class_metrics["f1"])
        rows.append(row)
    return pd.DataFrame(rows)


def build_final_report(
    output_root: str | Path,
    report_dir: str | Path,
    *,
    expected_folds_per_condition: int | None = None,
    require_complete: bool = True,
    config: RevisionConfig | None = None,
) -> dict:
    folds = collect_complete_folds(output_root, config=config)
    if folds.empty:
        raise ValueError("No complete folds were found.")
    counts = folds.groupby("condition").size().to_dict()
    if folds.duplicated(["condition", "seed", "fold"]).any():
        raise ValueError("Duplicate condition/seed/fold results.")
    first_path = Path(folds.iloc[0]["path"]) / "complete.json"
    embedded = json.loads(first_path.read_text(encoding="utf-8"))
    experiment = embedded["signature_payload"]["suite"]["config"]["experiment"]
    expected_count = len(experiment["seeds"]) * experiment["outer_folds"]
    if expected_folds_per_condition is not None and expected_folds_per_condition != expected_count:
        raise ValueError("Requested report fold count disagrees with the frozen protocol.")
    expected_folds_per_condition = expected_count
    expected = {
        (condition, seed, fold)
        for condition in experiment["conditions"]
        for seed in experiment["seeds"]
        for fold in range(1, experiment["outer_folds"] + 1)
    }
    actual = set(folds[["condition", "seed", "fold"]].itertuples(index=False, name=None))
    if not actual.issubset(expected) or (require_complete and actual != expected):
        raise ValueError("Incomplete or unexpected confirmatory seed/fold grid.")
    if require_complete:
        errors = {
            condition: counts.get(condition, 0)
            for condition in CORE_CONDITIONS
            if counts.get(condition, 0) != expected_folds_per_condition
        }
        if errors:
            raise ValueError(f"Incomplete confirmatory suite: {errors}")
    report_destination = Path(report_dir)
    report_destination.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(report_destination / "fold_metrics.csv", folds)
    summary = (
        folds.groupby("condition")[["macro_f1", "weighted_f1", "accuracy", "runtime_seconds"]]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.columns = [
        column if isinstance(column, str) else "_".join(part for part in column if part)
        for column in summary.columns
    ]
    atomic_write_csv(report_destination / "comparison.csv", summary)
    per_class_columns = [
        column
        for column in folds.columns
        if column.endswith(("_precision", "_recall", "_f1"))
        and column not in {"macro_f1", "weighted_f1"}
    ]
    per_class = folds.groupby("condition")[per_class_columns].agg(["mean", "std"]).reset_index()
    per_class.columns = [
        column if isinstance(column, str) else "_".join(part for part in column if part)
        for column in per_class.columns
    ]
    atomic_write_csv(report_destination / "per_class_metrics.csv", per_class)

    tests: list[dict] = []
    for first, second in PRIMARY_COMPARISONS:
        if not require_complete:
            # Partial results are descriptive only; never issue interim significance tests.
            continue
        first_rows = folds[folds["condition"] == first][["seed", "fold", "macro_f1"]]
        second_rows = folds[folds["condition"] == second][["seed", "fold", "macro_f1"]]
        paired = first_rows.merge(
            second_rows, on=["seed", "fold"], suffixes=("_first", "_second"), validate="one_to_one"
        )
        if len(paired) != len(first_rows) or len(paired) != len(second_rows):
            raise ValueError(f"Unmatched fold pairs for {first} vs {second}.")
        result = corrected_resampled_t_test(
            paired["macro_f1_first"],
            paired["macro_f1_second"],
            test_train_ratio=float(
                (
                    folds[folds["condition"] == first]["outer_test_size"]
                    / folds[folds["condition"] == first]["outer_train_size"]
                ).mean()
            ),
            comparison=f"{first} vs {second}",
        )
        tests.append(result.as_dict())
    adjusted = holm_adjust([row["p_value_two_sided"] for row in tests])
    for row, adjusted_p in zip(tests, adjusted, strict=True):
        row["holm_adjusted_p"] = adjusted_p
        row["significant_at_0.05"] = adjusted_p < 0.05
    payload = {
        "suite_signature": str(folds.iloc[0]["suite_signature"]),
        "confirmatory_complete": require_complete,
        "fold_counts": {key: int(value) for key, value in counts.items()},
        "validation_resampled": False,
        "primary_metric": "macro_f1",
        "primary_comparisons": tests,
    }
    atomic_write_json(report_destination / "report.json", payload)
    return payload

