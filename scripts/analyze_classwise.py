"""Post-hoc per-class F1 comparisons; leaves the frozen training package untouched.

Run with the experiment Python: python scripts/analyze_classwise.py
All eight classes and all three original model contrasts form one 24-test family.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

PROJECT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from citation_intent.config import load_config
from citation_intent.constants import CCRO_CLASSES, CLASS_TO_INDEX
from citation_intent.data import load_experiment_dataset, validate_prepared_targets
from citation_intent.io import atomic_write_json, sha256_file
from citation_intent.protocol import payload_hash, suite_payload
from citation_intent.reporting import PRIMARY_COMPARISONS
from citation_intent.statistics import corrected_resampled_t_test, holm_adjust
from citation_intent.training import _metric_payload
from citation_intent.validation import validate_split_isolation


def main() -> None:
    config = load_config(PROJECT / "configs/confirmatory/core.toml")
    root = config.experiment.output_root
    destination = root.parent / "exploratory_classwise"
    destination.mkdir(parents=True, exist_ok=True)
    plan = {
        "analysis_type": "post_hoc_exploratory",
        "outcome": "per_class_f1",
        "classes": list(CCRO_CLASSES),
        "comparisons": [list(pair) for pair in PRIMARY_COMPARISONS],
        "family_size": len(CCRO_CLASSES) * len(PRIMARY_COMPARISONS),
        "test": "two_sided_Nadeau_Bengio_corrected_resampled_t_test",
        "multiplicity": "Holm_across_all_24_tests",
        "alpha": 0.05,
        "pairing": "seed_and_outer_fold; 2_seeds_x_5_folds",
        "selection": "all_classes_and_all_three_contrasts; no_metric_or_test_search",
    }
    plan_path = destination / "analysis_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise RuntimeError("Existing exploratory analysis uses a different plan.")
    atomic_write_json(plan_path, plan)

    validate_prepared_targets(config.data.source_path, config.data.dataset_path)
    validate_split_isolation(
        config.data.dataset_path, config.data.splits_path,
        expected_seeds=config.experiment.seeds, outer_folds=config.experiment.outer_folds,
    )
    primary_path = root.parent / "final_report/report.json"
    primary = json.loads(primary_path.read_text(encoding="utf-8"))
    suite_signature = payload_hash(suite_payload(config))
    if not primary["confirmatory_complete"] or primary["suite_signature"] != suite_signature:
        raise ValueError("The complete primary report must match the current frozen protocol.")
    frame = load_experiment_dataset(config.data.dataset_path)
    labels = frame["CCRO_Class"].map(CLASS_TO_INDEX).to_numpy(dtype=np.int64)
    splits = pd.read_csv(config.data.splits_path, dtype={"example_id": str})
    all_folds: dict[tuple[str, int, int], dict] = {}
    manifest = {str(primary_path): sha256_file(primary_path)}
    selections: dict[tuple[int, int], dict] = {}
    expected_paths = set()
    for condition in config.experiment.conditions:
        for seed in config.experiment.seeds:
            for fold in range(1, config.experiment.outer_folds + 1):
                directory = root / condition / f"seed-{seed}" / f"fold-{fold}"
                completion_path = directory / "complete.json"
                expected_paths.add(completion_path)
                payload = json.loads(completion_path.read_text(encoding="utf-8"))
                identity = payload["signature_payload"]
                if (
                    payload_hash(identity) != payload["signature"]
                    or payload_hash(identity["suite"]) != suite_signature
                    or payload["suite_signature"] != suite_signature
                    or payload["condition"] != condition or payload["seed"] != seed
                    or payload["fold"] != fold
                    or payload["test_used_for_selection"] is not False
                    or payload["validation_resampled"] is not False
                ):
                    raise ValueError(f"Incompatible fold identity: {directory}")
                for name in ("metrics.json", "logits.npz"):
                    path = directory / name
                    digest = sha256_file(path)
                    if digest != payload["artifact_sha256"][name]:
                        raise ValueError(f"Modified statistical input: {path}")
                    manifest[str(path)] = digest
                manifest[str(completion_path)] = sha256_file(completion_path)
                subset = splits[splits.seed.eq(seed) & splits.outer_fold.eq(fold)]
                partition = frame.example_id.map(subset.set_index("example_id").partition)
                test_indices = np.flatnonzero(partition.eq("test").to_numpy())
                with np.load(directory / "logits.npz", allow_pickle=False) as arrays:
                    if (
                        not np.array_equal(arrays["example_indices"], test_indices)
                        or not np.array_equal(arrays["labels"], labels[test_indices])
                    ):
                        raise ValueError(f"Test instances or labels disagree with frozen splits: {directory}")
                    reproduced = _metric_payload(arrays["labels"], arrays["logits"])
                saved = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
                if reproduced != saved or reproduced != payload["metrics"]:
                    raise ValueError(f"Metrics fail reproduction: {directory}")
                key = seed, fold
                if key in selections and selections[key] != payload["loss_selection"]:
                    raise ValueError("Matched conditions used different loss selection.")
                selections[key] = payload["loss_selection"]
                all_folds[condition, seed, fold] = payload
    if set(root.glob("*/seed-*/fold-*/complete.json")) != expected_paths:
        raise ValueError("Unexpected or missing confirmatory folds.")
    atomic_write_json(destination / "input_manifest.json", manifest)
    print(f"Verified labels, split identities, signatures and reproduced metrics for {len(all_folds)} folds.", flush=True)

    results = []
    fold_values = []
    for first, second in PRIMARY_COMPARISONS:
        for name in CCRO_CLASSES:
            first_scores, second_scores, ratios, supports = [], [], [], []
            for seed in config.experiment.seeds:
                for fold in range(1, config.experiment.outer_folds + 1):
                    a, b = all_folds[first, seed, fold], all_folds[second, seed, fold]
                    first_class = a["metrics"]["per_class"][name]
                    second_class = b["metrics"]["per_class"][name]
                    if first_class["support"] != second_class["support"] or first_class["support"] <= 0:
                        raise ValueError("Per-class tests need matched nonzero test support.")
                    if a["class_counts"] != b["class_counts"]:
                        raise ValueError("Compared folds have different partition counts.")
                    first_scores.append(first_class["f1"])
                    second_scores.append(second_class["f1"])
                    supports.append(first_class["support"])
                    ratios.append(
                        sum(a["class_counts"]["outer_test"].values())
                        / sum(a["class_counts"]["outer_train"].values())
                    )
                    fold_values.append({
                        "comparison": f"{first} vs {second}", "class": name, "seed": seed,
                        "fold": fold, "first_f1": first_scores[-1], "second_f1": second_scores[-1],
                        "test_support": supports[-1],
                    })
            ratio = float(np.mean(ratios))
            result = corrected_resampled_t_test(
                first_scores, second_scores, test_train_ratio=ratio,
                comparison=f"{first} vs {second}",
            ).as_dict()
            # Independent calculation of the CV correction and two-sided p-value.
            difference = np.array(first_scores) - np.array(second_scores)
            se = np.sqrt((1 / len(difference) + ratio) * np.var(difference, ddof=1))
            reference_p = 2 * stats.t.sf(abs(np.mean(difference) / se), len(difference) - 1)
            if not np.isclose(reference_p, result["p_value_two_sided"], rtol=1e-12):
                raise AssertionError("Independent corrected-test calculation disagrees.")
            result.update({
                "class": name, "first_mean_f1": float(np.mean(first_scores)),
                "second_mean_f1": float(np.mean(second_scores)),
                "mean_difference_percentage_points": 100 * result["mean_difference"],
                "test_train_ratio": ratio,
                "wins": int(np.sum(difference > 0)), "losses": int(np.sum(difference < 0)),
                "ties": int(np.sum(difference == 0)),
                "test_support_min": min(supports), "test_support_max": max(supports),
                "unique_dataset_instances_of_class": int(frame.CCRO_Class.eq(name).sum()),
            })
            results.append(result)
    adjusted = holm_adjust([row["p_value_two_sided"] for row in results])
    reference_adjusted = multipletests(
        [row["p_value_two_sided"] for row in results], alpha=plan["alpha"], method="holm",
    )[1]
    np.testing.assert_allclose(adjusted, reference_adjusted, rtol=1e-12)
    for row, adjusted_p in zip(results, adjusted, strict=True):
        row["holm_adjusted_p_all_24"] = adjusted_p
        row["significant_after_holm_0_05"] = adjusted_p < 0.05
    payload = {
        "created_at": datetime.now(ZoneInfo("Asia/Karachi")).isoformat(),
        "analysis_plan": plan, "suite_signature": suite_signature,
        "analysis_script_sha256": sha256_file(Path(__file__)),
        "input_manifest_sha256": sha256_file(destination / "input_manifest.json"),
        "verified_fold_count": len(all_folds),
        "significant_comparisons_after_holm": sum(row["significant_after_holm_0_05"] for row in results),
        "interval_note": "confidence_interval_95 is pointwise, CV-corrected, not simultaneous or multiplicity-adjusted",
        "limitations": [
            "Exploratory analysis requested after seeing aggregate results; it cannot replace the primary macro-F1 findings.",
            "The corrected t-test is an approximate dependence correction across only ten paired folds, not a guarantee of exact calibration.",
            "Rare-class F1 is variable and based on small per-fold supports.",
            "The two seeds evaluate the same source instances; they do not double the independent dataset size.",
            "Original annotation-reliability and dictionary-provenance limitations remain.",
        ],
        "method_references": [
            "https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html",
            "https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html",
        ],
        "results": results, "paired_fold_values": fold_values,
    }
    atomic_write_json(destination / "report.json", payload)
    lines = [
        "EXPLORATORY CLASS-WISE F1 ANALYSIS", "",
        "Post-hoc: 8 classes x 3 contrasts = 24 two-sided tests.",
        "Nadeau-Bengio CV correction; Holm adjustment across the full 24-test family.",
        "Means are unweighted averages of per-fold class F1, not pooled predictions.",
        "Pointwise 95% intervals are CV-corrected but not multiplicity-adjusted.",
        f"Significant results after Holm: {payload['significant_comparisons_after_holm']}/24.", "",
    ]
    for first, second in PRIMARY_COMPARISONS:
        comparison = f"{first} vs {second}"
        lines.extend([comparison, "Class | First F1 % | Second F1 % | Difference pp | CV-corrected p | Holm p (24)"])
        for row in results:
            if row["comparison"] == comparison:
                lines.append(
                    f"{row['class']} | {100*row['first_mean_f1']:.2f} | "
                    f"{100*row['second_mean_f1']:.2f} | {row['mean_difference_percentage_points']:+.2f} | "
                    f"{row['p_value_two_sided']:.4f} | {row['holm_adjusted_p_all_24']:.4f}"
                )
        lines.append("")
    lines.extend(["LIMITATIONS", *payload["limitations"]])
    (destination / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
