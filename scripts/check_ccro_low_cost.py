"""Fixed, exploratory CCRO diagnostics using existing held-out outputs only.

No training, fitting of ensemble weights, threshold search, or significance search.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT / "src"))

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score

from citation_intent.config import load_config
from citation_intent.constants import CCRO_CLASSES, CLASS_TO_INDEX
from citation_intent.data import load_experiment_dataset, validate_prepared_targets
from citation_intent.io import atomic_save_npz, atomic_write_json, sha256_file
from citation_intent.protocol import payload_hash, suite_payload
from citation_intent.validation import validate_split_isolation


def metrics(labels, probabilities):
    predicted = probabilities.argmax(axis=1)
    return {
        "macro_f1": float(f1_score(labels, predicted, labels=range(8), average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "per_class_f1": dict(zip(CCRO_CLASSES, f1_score(
            labels, predicted, labels=range(8), average=None, zero_division=0,
        ).tolist())),
    }


def main():
    started = time.perf_counter()
    config = load_config("configs/confirmatory/core.toml")
    out = Path("runs/revision/exploratory_seed_ensemble_ccro")
    out.mkdir(parents=True, exist_ok=True)
    plan = {
        "type": "post_hoc_exploratory",
        "recipe": "uniform_probability_average_of_exactly_two_out_of_fold_seed_predictions",
        "conditions": list(config.experiment.conditions), "seeds": list(config.experiment.seeds),
        "weights": [0.5, 0.5],
        "primary_contrast": "gated_ccro vs gated_lexical under the identical ensemble procedure",
        "diagnostic_strata": ["no_trigger", "single_trigger_class", "multiple_trigger_classes"],
        "strata_definition": "number of distinct fired dictionary classes, without using gold labels",
        "fitting": "none", "threshold_search": False, "significance_tests": False,
        "constraint": "Each constituent prediction must come from its own outer-test fold.",
    }
    atomic_write_json(out / "analysis_plan.json", plan)
    validate_prepared_targets(config.data.source_path, config.data.dataset_path)
    validate_split_isolation(config.data.dataset_path, config.data.splits_path,
                             expected_seeds=config.experiment.seeds, outer_folds=5)
    frame = load_experiment_dataset(config.data.dataset_path)
    labels = frame.CCRO_Class.map(CLASS_TO_INDEX).to_numpy(dtype=np.int64)
    splits = pd.read_csv(config.data.splits_path, dtype={"example_id": str})
    suite_signature = payload_hash(suite_payload(config))
    buffers = {}
    coverage = {}
    manifest = {}
    intervention_flips = 0
    intervention_instances = 0
    for condition in config.experiment.conditions:
        buffers[condition] = []
        for seed in config.experiment.seeds:
            probabilities = np.full((len(frame), 8), np.nan)
            seen = np.zeros(len(frame), dtype=int)
            repeat_coverage = np.full(len(frame), -1)
            for fold in range(1, 6):
                directory = config.experiment.output_root / condition / f"seed-{seed}" / f"fold-{fold}"
                complete_path = directory / "complete.json"
                completed = json.loads(complete_path.read_text(encoding="utf-8"))
                assert completed["suite_signature"] == suite_signature
                assert payload_hash(completed["signature_payload"]) == completed["signature"]
                assert (completed["condition"], completed["seed"], completed["fold"]) == (condition, seed, fold)
                subset = splits[splits.seed.eq(seed) & splits.outer_fold.eq(fold)]
                partitions = frame.example_id.map(subset.set_index("example_id").partition)
                test_indices = np.flatnonzero(partitions.eq("test").to_numpy())
                logits_path = directory / "logits.npz"
                digest = sha256_file(logits_path)
                assert digest == completed["artifact_sha256"]["logits.npz"]
                manifest[str(logits_path)] = digest
                manifest[str(complete_path)] = sha256_file(complete_path)
                with np.load(logits_path, allow_pickle=False) as saved:
                    assert np.array_equal(saved["example_indices"], test_indices)
                    assert np.array_equal(saved["labels"], labels[test_indices])
                    assert np.isfinite(saved["logits"]).all()
                    probabilities[test_indices] = softmax(saved["logits"].astype(np.float64), axis=1)
                    seen[test_indices] += 1
                if condition == "gated_ccro":
                    path = directory / "trigger_audit.csv"
                    assert sha256_file(path) == completed["artifact_sha256"]["trigger_audit.csv"]
                    manifest[str(path)] = sha256_file(path)
                    audit = pd.read_csv(path, dtype={"example_id": str}).set_index("example_id")
                    assert len(audit) == len(test_indices) and audit.index.is_unique
                    for index in test_indices:
                        hits = json.loads(audit.loc[frame.iloc[index].example_id, "trigger_hits"])
                        repeat_coverage[index] = len({hit["class"] for hit in hits})
                    path = directory / "explicit_interventions.json"
                    assert sha256_file(path) == completed["artifact_sha256"]["explicit_interventions.json"]
                    manifest[str(path)] = sha256_file(path)
                    values = json.loads(path.read_text(encoding="utf-8"))
                    flips = values["prediction_flip_rate_zero"] * len(test_indices)
                    assert np.isclose(flips, round(flips))
                    intervention_flips += round(flips)
                    intervention_instances += len(test_indices)
            assert (seen == 1).all() and np.isfinite(probabilities).all()
            np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-12)
            buffers[condition].append(probabilities)
            if condition == "gated_ccro":
                assert (repeat_coverage >= 0).all()
                coverage[seed] = repeat_coverage
    seeds = config.experiment.seeds
    assert len(seeds) == 2
    np.testing.assert_array_equal(coverage[seeds[0]], coverage[seeds[1]])
    hit_classes = coverage[seeds[0]]
    strata = {"no_trigger": hit_classes == 0, "single_trigger_class": hit_classes == 1,
              "multiple_trigger_classes": hit_classes > 1, "any_trigger": hit_classes > 0}
    summary = {}
    predictions = {"example_id": frame.example_id.to_numpy(dtype=str), "labels": labels,
                   "distinct_trigger_classes": hit_classes}
    for condition, repeats in buffers.items():
        ensemble = np.mean(repeats, axis=0)
        separate = [metrics(labels, probabilities) for probabilities in repeats]
        summary[condition] = {
            "single_repeat_pooled_metrics": dict(zip(map(str, seeds), separate)),
            "mean_single_repeat_pooled_macro_f1": float(np.mean([m["macro_f1"] for m in separate])),
            "ensemble_pooled_metrics": metrics(labels, ensemble),
            "between_repeat_prediction_disagreement": float(np.mean(
                repeats[0].argmax(axis=1) != repeats[1].argmax(axis=1)
            )),
            "strata": {name: {
                "instances": int(mask.sum()),
                "gold_class_counts": dict(zip(CCRO_CLASSES, np.bincount(labels[mask], minlength=8).tolist())),
                "ensemble_metrics": metrics(labels[mask], ensemble[mask]),
                "mean_single_repeat_macro_f1": float(np.mean([
                    metrics(labels[mask], probabilities[mask])["macro_f1"] for probabilities in repeats
                ])),
            } for name, mask in strata.items() if mask.any()},
        }
        predictions[f"{condition}_ensemble_probabilities"] = ensemble
    atomic_save_npz(out / "predictions.npz", **predictions)
    atomic_write_json(out / "input_manifest.json", manifest)
    covered = int((hit_classes > 0).sum())
    report = {
        "plan": plan, "suite_signature": suite_signature,
        "script_sha256": sha256_file(Path(__file__)), "results": summary,
        "instances": len(frame), "coverage": {name: int(mask.sum()) for name, mask in strata.items()},
        "zero_intervention": {
            "prediction_flips_across_both_repeats": intervention_flips,
            "evaluations_across_both_repeats": intervention_instances,
            "flip_rate_overall": intervention_flips / intervention_instances,
            "flip_rate_among_trigger_covered_evaluations": intervention_flips / (len(seeds) * covered),
        },
        "runtime_seconds": time.perf_counter() - started,
        "limitations": [
            "This is a fixed post-hoc ensemble diagnostic, not a new confirmatory experiment.",
            "Pooled out-of-fold F1 and the original mean of ten fold F1 values use different aggregation and must not be interchanged.",
            "Every constituent prediction excludes its own example and group, but the method was proposed after test outcomes were inspected.",
            "Different seeds also have different training splits; between-repeat disagreement is not a pure fixed-split seed effect.",
            "Stratum analyses are exploratory, all strata are reported, and no subgroup was chosen by its result.",
            "These analyses do not establish significance or remove dictionary-provenance limitations.",
        ],
    }
    atomic_write_json(out / "report.json", report)
    lines = ["EXPLORATORY CCRO DIAGNOSTICS - NO RETRAINING", "",
             "Uniform probabilities across the two held-out seed predictions; all conditions receive the same treatment.",
             "Pooled F1 below is not the original mean of fold-level F1.", ""]
    for condition, values in summary.items():
        lines.append(f"{condition}: mean individual-repeat pooled macro-F1 "
                     f"{100*values['mean_single_repeat_pooled_macro_f1']:.2f}%; "
                     f"two-seed ensemble {100*values['ensemble_pooled_metrics']['macro_f1']:.2f}%")
    lines.append("\nCoverage: " + json.dumps(report["coverage"]))
    for name in strata:
        if not strata[name].any():
            continue
        a, b = summary["gated_ccro"]["strata"][name], summary["gated_lexical"]["strata"][name]
        lines.append(f"{name}, n={a['instances']}: CCRO ensemble "
                     f"{100*a['ensemble_metrics']['macro_f1']:.2f}%, lexical ensemble "
                     f"{100*b['ensemble_metrics']['macro_f1']:.2f}%")
    lines.append("\nZero-intervention evidence: " + json.dumps(report["zero_intervention"]))
    lines.extend(["\nLIMITATIONS", *report["limitations"]])
    (out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
