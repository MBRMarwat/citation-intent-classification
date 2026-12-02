"""Exploratory scientometric measurement audit using existing held-out predictions.

No fitting, relabelling, tuning, model selection, or new significance tests.
Bootstrap intervals describe sampling uncertainty conditional on fixed predictions.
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from citation_intent.config import load_config
from citation_intent.constants import CCRO_CLASSES, CLASS_TO_INDEX
from citation_intent.data import load_experiment_dataset, validate_prepared_targets
from citation_intent.io import atomic_write_json, sha256_file
from citation_intent.protocol import payload_hash, suite_payload
from citation_intent.splitting import connected_components
from citation_intent.training import _metric_payload
from citation_intent.validation import validate_split_isolation


def total_variation(reference, estimated):
    return np.abs(reference - estimated).sum(axis=-1) / 2


def tie_inclusive_top_k(values, names, k=10):
    if len(values) < k:
        return None
    cutoff = np.sort(values)[-k]
    if cutoff <= 0:
        return None
    return set(np.asarray(names)[values >= cutoff].tolist())


def count_matrix(groups, classes, n_groups, n_classes=8):
    counts = np.zeros((n_groups, n_classes), dtype=float)
    np.add.at(counts, (groups, classes), 1)
    return counts


def self_checks():
    # Corpus-wide agreement can hide substantial errors for individual papers.
    gold = np.array([[8, 2], [0, 10]], dtype=float)
    predicted = np.array([[6, 4], [2, 8]], dtype=float)
    np.testing.assert_allclose(total_variation(gold/10, predicted/10), [0.2, 0.2])
    np.testing.assert_allclose(gold.sum(0), predicted.sum(0))
    assert tie_inclusive_top_k(np.array([3, 2, 2, 0]), np.array(list("abcd")), 2) == {"a", "b", "c"}
    assert tie_inclusive_top_k(np.array([1, 0, 0]), np.array(list("abc")), 2) is None
    np.testing.assert_array_equal(count_matrix(np.array([0, 0, 1]), np.array([0, 1, 1]), 2, 2), [[1, 1], [0, 1]])


def main():
    started = time.perf_counter()
    self_checks()
    config = load_config("configs/confirmatory/core.toml")
    out = Path("runs/revision/exploratory_citation_profiles")
    out.mkdir(parents=True, exist_ok=True)
    primary_path = Path("runs/revision/final_report/report.json")
    original_hash = sha256_file(primary_path)
    annotation_path = Path("docs/annotation_provenance_author_statement.json")
    plan = {
        "analysis_type": "post_hoc_exploratory_scientometric_measurement_audit",
        "models": list(config.experiment.conditions), "seeds": list(config.experiment.seeds),
        "predictions": "Only original outer-test predictions; each instance counted once per repeat.",
        "no_new_model_training": True,
        "main_estimand": "mean total-variation error of cited-paper eight-class intent profiles",
        "main_cohort": "cited papers with at least 10 annotated citation instances",
        "support_thresholds_reported_without_selection": [5, 10, 20],
        "profile_estimators": ["hard_prediction_counts", "uncalibrated_probability_sums"],
        "ranking": "Within-corpus per-class citation counts; Spearman correlation and tie-inclusive top-10 Jaccard.",
        "ranking_ties": "All papers tied at the tenth count are retained; skip if tenth count is zero.",
        "uncertainty": "1000 bootstrap samples of citing-paper/canonical-text connected components; fixed predictions; corpus class-share bias only.",
        "bootstrap_seed": 20261127, "model_uncertainty": "repeat-specific results shown; no algorithm-level confidence claim",
        "significance_tests": "none; original corrected primary tests remain authoritative",
        "calibration": "none; raw soft counts are a diagnostic, not an assumed valid prevalence estimator",
        "scope": "Only the observed annotated corpus; no complete citation histories, research-quality rankings or unseen-target generalization.",
        "script_sha256": sha256_file(Path(__file__)),
        "annotation_statement_sha256": sha256_file(annotation_path),
        "original_primary_report_sha256": original_hash,
        "suite_signature": payload_hash(suite_payload(config)),
    }
    plan_path = out / "analysis_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise ValueError("Existing audit uses a different plan; preserve the prior output.")
    atomic_write_json(plan_path, plan)
    frame = load_experiment_dataset(config.data.dataset_path)
    validate_prepared_targets(config.data.source_path, config.data.dataset_path)
    validate_split_isolation(config.data.dataset_path, config.data.splits_path,
                             expected_seeds=config.experiment.seeds, outer_folds=5)
    labels = frame.CCRO_Class.map(CLASS_TO_INDEX).to_numpy(dtype=int)
    splits = pd.read_csv(config.data.splits_path, dtype={"example_id": str})
    target_codes, target_names = pd.factorize(frame.Target_Papers, sort=True)
    source_components, component_names = pd.factorize(connected_components(frame), sort=True)
    n, t, g = len(frame), len(target_names), len(component_names)
    counts = np.bincount(target_codes, minlength=t)
    gold_paper = count_matrix(target_codes, labels, t)
    gold_corpus = gold_paper.sum(axis=0)
    gold_groups = count_matrix(source_components, labels, g)
    references = {str(primary_path): original_hash, str(annotation_path): sha256_file(annotation_path)}
    probabilities = {}
    fold_macro = {}
    for condition in config.experiment.conditions:
        probabilities[condition] = []
        fold_macro[condition] = []
        for seed in config.experiment.seeds:
            values = np.full((n, 8), np.nan)
            seen = np.zeros(n, dtype=int)
            for fold in range(1, 6):
                directory = config.experiment.output_root / condition / f"seed-{seed}" / f"fold-{fold}"
                completed_path = directory / "complete.json"
                completed = json.loads(completed_path.read_text(encoding="utf-8"))
                assert completed["suite_signature"] == plan["suite_signature"]
                assert payload_hash(completed["signature_payload"]) == completed["signature"]
                assert (completed["condition"], completed["seed"], completed["fold"]) == (condition, seed, fold)
                assert completed["validation_resampled"] is False and completed["test_used_for_selection"] is False
                subset = splits[splits.seed.eq(seed) & splits.outer_fold.eq(fold)]
                partition = frame.example_id.map(subset.set_index("example_id").partition)
                indices = np.flatnonzero(partition.eq("test").to_numpy())
                path = directory / "logits.npz"
                digest = sha256_file(path)
                assert digest == completed["artifact_sha256"]["logits.npz"]
                references[str(path)] = digest
                references[str(completed_path)] = sha256_file(completed_path)
                with np.load(path, allow_pickle=False) as saved:
                    assert np.array_equal(saved["example_indices"], indices)
                    assert np.array_equal(saved["labels"], labels[indices])
                    assert _metric_payload(saved["labels"], saved["logits"]) == completed["metrics"]
                    values[indices] = softmax(saved["logits"].astype(float), axis=1)
                seen[indices] += 1
                fold_macro[condition].append(completed["metrics"]["macro_f1"])
            assert (seen == 1).all() and np.isfinite(values).all()
            np.testing.assert_allclose(values.sum(axis=1), 1, atol=1e-12)
            probabilities[condition].append(values)
    print(f"Verified all 40 folds: {n} instances, {t} cited papers, {g} source/text components.", flush=True)
    atomic_write_json(out / "input_manifest.json", references)
    rng = np.random.default_rng(plan["bootstrap_seed"])
    bootstrap_weights = rng.multinomial(g, np.full(g, 1/g), size=1000).astype(float)
    bootstrap_denominators = bootstrap_weights @ gold_groups.sum(axis=1)
    bootstrap_gold = bootstrap_weights @ gold_groups
    cohort_info = {str(threshold): {
        "cited_papers": int((counts >= threshold).sum()),
        "citation_instances": int(counts[counts >= threshold].sum()),
    } for threshold in (5, 10, 20)}
    summaries, paper_outputs = {}, {}
    paired_tv = {}
    for condition, repeats in probabilities.items():
        summaries[condition] = {"original_mean_fold_macro_f1": float(np.mean(fold_macro[condition])), "estimators": {}}
        paper_outputs[condition] = {}
        for estimator in plan["profile_estimators"]:
            paper_repeats, group_repeats = [], []
            for values in repeats:
                if estimator == "hard_prediction_counts":
                    predicted = values.argmax(axis=1)
                    paper_repeats.append(count_matrix(target_codes, predicted, t))
                    group_repeats.append(count_matrix(source_components, predicted, g))
                else:
                    paper_counts = np.zeros((t, 8)); group_counts = np.zeros((g, 8))
                    np.add.at(paper_counts, target_codes, values)
                    np.add.at(group_counts, source_components, values)
                    paper_repeats.append(paper_counts); group_repeats.append(group_counts)
            for matrix in paper_repeats:
                np.testing.assert_allclose(matrix.sum(axis=1), counts, atol=1e-9)
            mean_paper_counts = np.mean(paper_repeats, axis=0)
            mean_group_counts = np.mean(group_repeats, axis=0)
            mean_corpus_counts = mean_paper_counts.sum(axis=0)
            share_bias = 100 * (mean_corpus_counts - gold_corpus) / n
            with threadpool_limits(limits=2):
                bootstrap_pred = bootstrap_weights @ mean_group_counts
            bootstrap_bias = 100 * (bootstrap_pred - bootstrap_gold) / bootstrap_denominators[:, None]
            lower, upper = np.quantile(bootstrap_bias, [0.025, 0.975], axis=0)
            class_bias = {name: {
                "reference_count": int(gold_corpus[index]),
                "mean_predicted_count": float(mean_corpus_counts[index]),
                "mean_share_bias_percentage_points": float(share_bias[index]),
                "relative_count_bias_percent": float(100 * (mean_corpus_counts[index]/gold_corpus[index]-1)),
                "conditional_sampling_interval_95_pp": [float(lower[index]), float(upper[index])],
            } for index, name in enumerate(CCRO_CLASSES)}
            by_threshold = {}
            for threshold in (5, 10, 20):
                eligible = counts >= threshold
                tvs = np.array([total_variation(gold_paper[eligible]/counts[eligible,None],
                                                matrix[eligible]/counts[eligible,None])
                                for matrix in paper_repeats])
                by_threshold[str(threshold)] = {
                    "mean_paper_total_variation": float(tvs.mean()),
                    "repeat_specific_mean_paper_total_variation": dict(zip(map(str,config.experiment.seeds),tvs.mean(axis=1).tolist())),
                    "citation_weighted_mean_paper_total_variation": float(np.mean([
                        np.average(row, weights=counts[eligible]) for row in tvs
                    ])),
                    "median_of_paper_mean_total_variation": float(np.median(tvs.mean(axis=0))),
                }
                if threshold == 10:
                    paired_tv[condition, estimator] = tvs
            ranks = {}
            eligible = counts >= 10
            for index, name in enumerate(CCRO_CLASSES):
                true = gold_paper[eligible,index]
                names = np.asarray(target_names)[eligible]
                true_top = tie_inclusive_top_k(true, names)
                repeat_rank = []
                for seed, matrix in zip(config.experiment.seeds, paper_repeats, strict=True):
                    predicted = matrix[eligible,index]
                    rho = None
                    if len(np.unique(true)) > 1 and len(np.unique(predicted)) > 1:
                        rho = float(spearmanr(true, predicted).statistic)
                    pred_top = tie_inclusive_top_k(predicted, names)
                    jaccard = None if true_top is None or pred_top is None else len(true_top & pred_top)/len(true_top | pred_top)
                    repeat_rank.append({"seed": seed, "spearman_rho": rho,
                                        "tie_inclusive_top10_jaccard": jaccard,
                                        "reference_top_set_size": None if true_top is None else len(true_top),
                                        "predicted_top_set_size": None if pred_top is None else len(pred_top)})
                ranks[name] = {"reference_positive_papers": int((true>0).sum()), "repeats": repeat_rank}
            summaries[condition]["estimators"][estimator] = {
                "corpus_class_bias": class_bias,
                "corpus_total_variation_of_mean_estimated_shares": float(np.abs(share_bias).sum()/200),
                "paper_profiles_by_support_threshold": by_threshold,
                "intent_count_ranking_diagnostics_main_cohort": ranks,
            }
            paper_outputs[condition][estimator] = {str(seed): matrix.tolist()
                                                  for seed,matrix in zip(config.experiment.seeds,paper_repeats,strict=True)}
    comparisons = []
    for estimator in plan["profile_estimators"]:
        for control in ("scibert", "concat_ccro", "gated_lexical"):
            differences = paired_tv["gated_ccro", estimator] - paired_tv[control, estimator]
            comparisons.append({"comparison": f"gated_ccro vs {control}", "estimator": estimator,
                "mean_paper_profile_error_difference_pp": float(100*differences.mean()),
                "direction": "negative values favour CCRO", "inferential_significance_claim": False})
    assert sha256_file(primary_path) == original_hash
    report = {
        "plan": plan, "instances": n, "unique_citing_papers": int(frame.Source_Papers.nunique()),
        "unique_cited_papers": t, "source_text_components": g, "cohorts": cohort_info,
        "summaries": summaries, "descriptive_profile_comparisons": comparisons,
        "elapsed_seconds": time.perf_counter()-started,
        "original_primary_report_unchanged": True,
        "annotation_statement": json.loads(annotation_path.read_text(encoding="utf-8")),
        "limitations": [
            "Exploratory, within-corpus measurement audit; no new confirmatory superiority claims.",
            "Reference labels are the author-supplied final labels after independent expert annotation and joint resolution; initial agreement is not available.",
            "Class-share bootstrap intervals condition on the already fitted predictions and do not measure model-training uncertainty or replace corrected CV tests.",
            "Repeats are averaged as repeated predictions of the same instances, not treated as independent additional observations.",
            "Soft sums are uncalibrated; imbalance-aware training can make them unsuitable as population prevalence estimates.",
            "Target papers were not the outer split grouping variable; these results do not establish generalization to unseen cited papers.",
            "Observed citation-role counts are not complete citation histories or research-quality measures.",
            "Dictionary construction provenance remains incomplete.",
        ],
    }
    atomic_write_json(out / "report.json", report)
    atomic_write_json(out / "paper_profiles.json", {
        "target_ids": target_names.tolist(), "observed_total_citations": counts.tolist(),
        "class_order": list(CCRO_CLASSES), "reference_class_counts": gold_paper.astype(int).tolist(),
        "predicted_class_counts_by_model_estimator_repeat": paper_outputs,
    })
    print("MAIN HARD-COUNT PROFILE RESULTS (lower TV is better):", flush=True)
    lines = ["EXPLORATORY SCIENTOMETRIC MEASUREMENT AUDIT", "",
             f"{n} instances; {t} cited papers; main cohort: {cohort_info['10']['cited_papers']} cited papers with at least 10 observed citations.",
             "Profile TV is half the sum of absolute differences in the eight intent shares. It measures error in the aggregate profile, not per-instance misclassification.",
             "", "Model | Mean cited-paper profile error (TV %) | Corpus share error (TV %)"]
    for condition in config.experiment.conditions:
        values=summaries[condition]["estimators"]["hard_prediction_counts"]
        line=f"{condition} | {100*values['paper_profiles_by_support_threshold']['10']['mean_paper_total_variation']:.2f} | {100*values['corpus_total_variation_of_mean_estimated_shares']:.2f}"
        lines.append(line); print(line,flush=True)
    lines.extend(["", "GATED CCRO CLASS-COUNT BIASES (hard predictions, mean over repeats)",
                  "Class | Reference count | Estimated count | Relative count bias %"])
    for name,values in summaries["gated_ccro"]["estimators"]["hard_prediction_counts"]["corpus_class_bias"].items():
        lines.append(f"{name} | {values['reference_count']} | {values['mean_predicted_count']:.1f} | {values['relative_count_bias_percent']:+.1f}")
    lines.extend(["", "LIMITATIONS", *report["limitations"]])
    (out / "report.txt").write_text("\n".join(lines)+"\n",encoding="utf-8")

    bias = np.array([[summaries[condition]["estimators"]["hard_prediction_counts"]["corpus_class_bias"][name]["mean_share_bias_percentage_points"]
                      for name in CCRO_CLASSES] for condition in config.experiment.conditions])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(11.5,3.8), layout="constrained")
    limit=max(float(np.abs(bias).max()),0.1)
    image=ax.imshow(bias,cmap="RdBu_r",vmin=-limit,vmax=limit,aspect="auto")
    ax.set_xticks(range(8),CCRO_CLASSES,rotation=25,ha="right")
    ax.set_yticks(range(4),["SciBERT","CCRO concatenation","Gated CCRO","Gated lexical"])
    for i in range(4):
        for j in range(8):
            ax.text(j,i,f"{bias[i,j]:+.2f}",ha="center",va="center",
                    color="white" if abs(bias[i,j])>0.6*limit else "black")
    ax.set_title("Bias in estimated citation-intent shares\nHard out-of-fold predictions; average of two repeats")
    fig.colorbar(image,ax=ax,label="Estimated share minus reference share (percentage points)",shrink=0.9)
    fig.savefig(out/"corpus_bias_heatmap.png",dpi=220)
    fig.savefig(out/"corpus_bias_heatmap.svg")
    plt.close(fig)
    print(f"Completed in {(time.perf_counter()-started):.1f} seconds. Original results unchanged.",flush=True)


if __name__ == "__main__":
    main()
