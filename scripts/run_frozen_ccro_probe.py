"""Bounded exploratory CCRO probe with a frozen, pretrained SciBERT encoder.

No original fine-tuned models, package source, labels, or confirmatory results are modified.
Only inner-validation scores select a shared regularization value in each outer fold.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
os.chdir(PROJECT)
sys.path.insert(0, str(PROJECT / "src"))
os.environ["HF_HOME"] = str(PROJECT / "artifacts/huggingface")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from transformers import AutoTokenizer

from citation_intent.config import load_config
from citation_intent.constants import CLASS_TO_INDEX
from citation_intent.data import load_experiment_dataset, validate_prepared_targets
from citation_intent.features import CCROFeatureExtractor, MatchedLexicalControl
from citation_intent.features.lexical import LexicalControlConfig
from citation_intent.io import atomic_save_npz, atomic_write_json, sha256_file
from citation_intent.protocol import payload_hash, suite_payload
from citation_intent.statistics import corrected_resampled_t_test, holm_adjust
from citation_intent.training import _build_model, _indices_for_fold, _metric_payload
from citation_intent.validation import validate_split_isolation

CONDITIONS = ("frozen_text", "frozen_text_ccro", "frozen_text_lexical")
CANDIDATES = (0.1, 1.0, 10.0)
MAX_SECONDS = 6000


def main():
    started = time.perf_counter()
    deadline = started + MAX_SECONDS
    config = load_config("configs/confirmatory/core.toml")
    out = Path("runs/revision/development/frozen_encoder_probe")
    out.mkdir(parents=True, exist_ok=True)
    primary_path = Path("runs/revision/final_report/report.json")
    primary_hash = sha256_file(primary_path)
    plan = {
        "status": "post_hoc_exploratory_followup",
        "question": "Does fixed CCRO information help a frozen pretrained semantic representation beyond matched lexical cues?",
        "conditions": list(CONDITIONS), "seeds": list(config.experiment.seeds), "folds": 5,
        "encoder": "pinned_pretrained_SciBERT; no fine_tuning or supervised adaptation",
        "pooling": "attention_masked_mean_last_hidden_state_including_special_tokens",
        "max_length": 192, "gpu_inference_batch_size": 16, "mixed_precision_inference": True,
        "classifier": "multinomial_logistic_regression", "class_weight": "balanced",
        "regularization_C_candidates": list(CANDIDATES), "max_iter": 200, "tol": 0.001,
        "C_selection": "highest mean inner-validation macro-F1 across all three conditions; smaller C breaks ties",
        "scaling": "StandardScaler fitted to the relevant training partition only",
        "lexical_control": "611 training-fitted cues, eight aggregate dimensions; refitted for outer training",
        "ccro_features": "existing frozen dictionary and polarity relation strength 0.25",
        "primary_metric": "macro_f1", "new_exploratory_test_family": [
            "frozen_text_ccro vs frozen_text", "frozen_text_ccro vs frozen_text_lexical",
        ],
        "tests": "two-sided CV-corrected paired tests; Holm across the two exploratory contrasts",
        "time_limit_seconds": MAX_SECONDS, "script_sha256": sha256_file(Path(__file__)),
        "original_suite_signature": payload_hash(suite_payload(config)),
        "original_primary_report_sha256": primary_hash,
    }
    signature = payload_hash(plan)
    plan_path = out / "analysis_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        raise RuntimeError("An existing probe uses a different plan; do not overwrite its results.")
    atomic_write_json(plan_path, plan)

    def budget():
        if time.perf_counter() >= deadline:
            atomic_write_json(out / "budget_stop.json", {
                "elapsed_seconds": time.perf_counter() - started,
                "reason": "Fixed compute budget reached; completed folds retained.",
            })
            raise TimeoutError("Probe stopped at its fixed compute budget.")

    frame = load_experiment_dataset(config.data.dataset_path)
    validate_prepared_targets(config.data.source_path, config.data.dataset_path)
    validate_split_isolation(config.data.dataset_path, config.data.splits_path,
                             expected_seeds=config.experiment.seeds, outer_folds=5)
    manifest = pd.read_csv(config.data.splits_path, dtype={"example_id": str})
    labels = frame.CCRO_Class.map(CLASS_TO_INDEX).to_numpy(dtype=np.int64)
    texts = frame.Citation_Text.tolist()
    embedding_path = out / "pretrained_embeddings.npz"
    cache_identity = {
        "dataset_sha256": sha256_file(config.data.dataset_path), "checkpoint": config.model.checkpoint,
        "revision": config.model.weights_revision, "pooling": plan["pooling"],
        "max_length": plan["max_length"],
    }
    cache_metadata_path = out / "embedding_manifest.json"
    if embedding_path.exists():
        metadata = json.loads(cache_metadata_path.read_text(encoding="utf-8"))
        if metadata["identity"] != cache_identity or metadata["sha256"] != sha256_file(embedding_path):
            raise ValueError("Embedding cache is incompatible.")
        with np.load(embedding_path, allow_pickle=False) as saved:
            if not np.array_equal(saved["example_id"], frame.example_id.to_numpy(dtype=str)):
                raise ValueError("Embedding row identities disagree.")
            embeddings = saved["embeddings"]
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("The bounded embedding pass requires CUDA.")
        tokenizer = AutoTokenizer.from_pretrained(config.model.checkpoint, local_files_only=True)
        model = _build_model(config, "scibert").eval().to("cuda")
        model.requires_grad_(False)
        chunks = []
        with torch.inference_mode():
            for start in range(0, len(texts), 16):
                budget()
                batch = tokenizer(texts[start:start+16], return_tensors="pt", padding="max_length",
                                  truncation=True, max_length=192)
                batch = {key: value.to("cuda") for key, value in batch.items()}
                with torch.cuda.amp.autocast(dtype=torch.float16):
                    hidden = model.encoder(**batch).last_hidden_state
                mask = batch["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden.float() * mask).sum(1) / mask.sum(1)
                chunks.append(pooled.cpu().numpy())
                if start % 1024 == 0:
                    print(f"Frozen GPU embeddings: {min(start+16, len(texts))}/{len(texts)}", flush=True)
        embeddings = np.concatenate(chunks)
        del model, batch, hidden, pooled, chunks
        torch.cuda.empty_cache()
        if not np.isfinite(embeddings).all():
            raise ValueError("Nonfinite frozen embeddings.")
        atomic_save_npz(embedding_path, example_id=frame.example_id.to_numpy(dtype=str), embeddings=embeddings)
        atomic_write_json(cache_metadata_path, {"identity": cache_identity, "sha256": sha256_file(embedding_path)})
    print(f"Embedding cache ready: {embeddings.shape}; elapsed {(time.perf_counter()-started)/60:.1f} min", flush=True)
    ccro = CCROFeatureExtractor.from_csv(config.data.dictionary_path).transform(texts, relation_strength=0.25)
    lexical_config = LexicalControlConfig(**{
        key: getattr(config.lexical_control, key)
        for key in ("cue_budget", "candidate_max_features", "ngram_min", "ngram_max", "min_df")
    })

    def features(train_indices):
        extractor = MatchedLexicalControl(lexical_config)
        extractor.fit([texts[index] for index in train_indices], labels[train_indices])
        lexical = extractor.transform(texts)
        return {
            "frozen_text": np.concatenate([embeddings, np.zeros_like(ccro)], axis=1),
            "frozen_text_ccro": np.concatenate([embeddings, ccro], axis=1),
            "frozen_text_lexical": np.concatenate([embeddings, lexical], axis=1),
        }, extractor.export_cues()

    def fit(x, y, c):
        budget()
        classifier = LogisticRegression(C=c, class_weight="balanced", max_iter=200, tol=0.001,
                                        solver="lbfgs", random_state=42)
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always", ConvergenceWarning)
            classifier.fit(x, y)
        return classifier, [str(w.message) for w in recorded]

    folds = []
    with threadpool_limits(limits=2):
        for seed in config.experiment.seeds:
            for fold in range(1, 6):
                budget()
                destination = out / f"seed-{seed}" / f"fold-{fold}"
                completed_path = destination / "complete.json"
                if completed_path.exists():
                    completed = json.loads(completed_path.read_text(encoding="utf-8"))
                    if completed["signature"] != signature:
                        raise ValueError("Incompatible probe fold.")
                    folds.append(completed)
                    continue
                destination.mkdir(parents=True, exist_ok=True)
                train, validation, test = _indices_for_fold(frame, manifest, seed=seed, fold=fold)
                inner_features, _ = features(train)
                validation_rows = []
                for condition, values in inner_features.items():
                    scaler = StandardScaler().fit(values[train])
                    x_train, x_validation = scaler.transform(values[train]), scaler.transform(values[validation])
                    for c in CANDIDATES:
                        classifier, notes = fit(x_train, labels[train], c)
                        scores = classifier.decision_function(x_validation)
                        validation_rows.append({
                            "condition": condition, "C": c,
                            "macro_f1": _metric_payload(labels[validation], scores)["macro_f1"],
                            "warnings": notes,
                        })
                ranking = (pd.DataFrame(validation_rows).groupby("C", as_index=False).macro_f1.mean()
                           .sort_values(["macro_f1", "C"], ascending=[False, True]))
                selected_c = float(ranking.iloc[0].C)
                outer_train = np.concatenate([train, validation])
                final_features, cues = features(outer_train)
                metrics_by_condition = {}
                fitting_notes = {}
                for condition, values in final_features.items():
                    scaler = StandardScaler().fit(values[outer_train])
                    classifier, notes = fit(scaler.transform(values[outer_train]), labels[outer_train], selected_c)
                    assert np.array_equal(classifier.classes_, np.arange(8))
                    logits = classifier.decision_function(scaler.transform(values[test]))
                    metrics_by_condition[condition] = _metric_payload(labels[test], logits)
                    fitting_notes[condition] = notes
                    atomic_save_npz(destination / f"{condition}.npz", logits=logits, labels=labels[test],
                                    example_indices=test, coef=classifier.coef_, intercept=classifier.intercept_,
                                    scaler_mean=scaler.mean_, scaler_scale=scaler.scale_)
                atomic_write_json(destination / "lexical_cues.json", cues)
                completed = {
                    "signature": signature, "seed": seed, "fold": fold, "selected_C": selected_c,
                    "selection_data": "inner_validation_only", "outer_test_used_for_selection": False,
                    "validation_results": validation_rows, "fitting_warnings": fitting_notes,
                    "metrics": metrics_by_condition,
                    "test_train_ratio": len(test) / len(outer_train),
                    "artifacts": {path.name: sha256_file(path) for path in destination.glob("*.npz")},
                }
                atomic_write_json(completed_path, completed)
                folds.append(completed)
                print(f"COMPLETE seed={seed} fold={fold} C={selected_c}: "
                      + json.dumps({name: round(100*m['macro_f1'],2) for name,m in metrics_by_condition.items()})
                      + f"; elapsed {(time.perf_counter()-started)/60:.1f} min", flush=True)
    assert len(folds) == 10
    results = []
    for comparator in ("frozen_text", "frozen_text_lexical"):
        first = [fold["metrics"]["frozen_text_ccro"]["macro_f1"] for fold in folds]
        second = [fold["metrics"][comparator]["macro_f1"] for fold in folds]
        result = corrected_resampled_t_test(first, second,
                    test_train_ratio=float(np.mean([fold["test_train_ratio"] for fold in folds])),
                    comparison=f"frozen_text_ccro vs {comparator}").as_dict()
        results.append(result)
    for result, p in zip(results, holm_adjust([r["p_value_two_sided"] for r in results]), strict=True):
        result["holm_adjusted_p_two_exploratory_tests"] = p
        result["significant_exploratory_0_05"] = p < 0.05
    summary = {name: {
        metric: float(np.mean([fold["metrics"][name][metric] for fold in folds]))
        for metric in ("macro_f1", "weighted_f1", "accuracy")
    } for name in CONDITIONS}
    assert sha256_file(primary_path) == primary_hash
    report = {
        "plan": plan, "signature": signature, "complete_outer_folds": 10, "summary": summary,
        "exploratory_comparisons": results, "elapsed_seconds": time.perf_counter() - started,
        "original_primary_results_unchanged": True,
        "limitations": [
            "This tests a new frozen-encoder regime and cannot replace the original fine-tuned comparisons.",
            "The follow-up was proposed after observing original outcomes, so all new claims are exploratory.",
            "A CCRO gain would support this fixed feature resource, not independently establish ontology semantics or rule independence.",
            "The fixed polarity propagation is a linear transformation of eight raw cue activations; its effect is not separately identified here.",
            "Original annotation and dictionary-provenance limitations remain.",
        ],
    }
    atomic_write_json(out / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
