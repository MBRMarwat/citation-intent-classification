from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from citation_intent.config import load_config
from citation_intent.constants import CCRO_CLASSES
from citation_intent.io import atomic_write_json, sha256_file
from citation_intent.pilot import select_fold_loss
from citation_intent.protocol import freeze_suite, nested_pilot_dir, payload_hash, suite_payload
from citation_intent.reporting import build_final_report, collect_complete_folds
from citation_intent.splitting import SplitConfig, create_split_manifest
from citation_intent.training import FoldRequest, _metric_payload
from citation_intent.validation import validate_split_isolation


@pytest.fixture
def config(tmp_path, split_files):
    config = load_config("configs/confirmatory/core.toml")
    dataset, splits = split_files
    return replace(
        config,
        data=replace(config.data, dataset_path=dataset, splits_path=splits, source_path=None),
        experiment=replace(config.experiment, output_root=tmp_path / "confirmatory"),
    )


@pytest.fixture
def split_files(tmp_path):
    rows = [
        {"example_id": f"{i}-{j}", "Citation_Text": f"text {i} {j}",
         "canonical_text": f"text {i} {j}", "CCRO_Class": label,
         "Source_Papers": f"source-{i}-{j}"}
        for i, label in enumerate(CCRO_CLASSES) for j in range(30)
    ]
    dataset, splits = tmp_path / "dataset.csv", tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(dataset, index=False)
    create_split_manifest(dataset, splits, SplitConfig((42,), 3, 0.25))
    return dataset, splits


@pytest.mark.parametrize("corruption", [
    "duplicate", "missing_row", "missing_fold", "unknown_partition", "validation_leakage",
    "test_repeated", "missing_seed",
])
def test_split_validator_rejects_corruption(split_files, corruption):
    dataset, splits = split_files
    frame = pd.read_csv(splits)
    assert validate_split_isolation(dataset, splits, expected_seeds=(42,), outer_folds=3)["valid"]
    if corruption == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    elif corruption == "missing_row":
        frame = frame.drop(index=0)
    elif corruption == "missing_fold":
        frame = frame[frame.outer_fold.ne(3)]
    elif corruption == "unknown_partition":
        frame.loc[0, "partition"] = "development"
    elif corruption == "validation_leakage":
        data = pd.read_csv(dataset)
        fold = frame[frame.outer_fold.eq(1)]
        first = fold[fold.partition.eq("train")].iloc[0].example_id
        second = fold[fold.partition.eq("validation")].iloc[0].example_id
        data.loc[data.example_id.eq(second), "Source_Papers"] = (
            data.loc[data.example_id.eq(first), "Source_Papers"].iloc[0]
        )
        data.to_csv(dataset, index=False)
    elif corruption == "test_repeated":
        example = frame[frame.outer_fold.eq(1) & frame.partition.eq("test")].iloc[0].example_id
        frame.loc[frame.example_id.eq(example) & frame.outer_fold.eq(2), "partition"] = "test"
    elif corruption == "missing_seed":
        frame["seed"] = 123
    frame.to_csv(splits, index=False)
    with pytest.raises(ValueError):
        validate_split_isolation(dataset, splits, expected_seeds=(42,), outer_folds=3)


def test_nested_loss_is_fold_local_and_shared_between_conditions(config, monkeypatch):
    import citation_intent.pilot as pilot

    observed = []

    def fake_pilot(config, *, seed, fold, output_dir):
        observed.append((seed, fold, output_dir))
        result = {"selected_loss": "class_weight" if fold == 1 else "cross_entropy",
                  "signature": f"pilot-{seed}-{fold}"}
        atomic_write_json(output_dir / "result.json", result)
        return result

    monkeypatch.setattr(pilot, "run_loss_pilot", fake_pilot)
    first = select_fold_loss(config, FoldRequest("scibert", 42, 1))
    matched = select_fold_loss(config, FoldRequest("gated_ccro", 42, 1))
    second = select_fold_loss(config, FoldRequest("scibert", 42, 2))
    assert first == matched
    assert first[0] != second[0]
    assert observed[0][2] == nested_pilot_dir(config, 42, 1)
    assert observed[2][2] != observed[0][2]
    with pytest.raises(ValueError, match="overrides"):
        select_fold_loss(config, FoldRequest("scibert", 42, 1, "cross_entropy"))


def test_pilot_never_trains_or_validates_on_outer_test(config, split_files, monkeypatch):
    import torch
    import citation_intent.pilot as pilot

    dataset, splits = split_files
    config = replace(
        config, data=replace(config.data, dataset_path=dataset, splits_path=splits, source_path=None),
        experiment=replace(config.experiment, seeds=(42,), outer_folds=3),
        training=replace(config.training, require_cuda=False),
    )
    frame = pd.read_csv(dataset)
    manifest = pd.read_csv(splits)
    test_ids = set(manifest[
        manifest.outer_fold.eq(1) & manifest.partition.eq("test")
    ].example_id)
    calls = []

    def train(model, loader, labels, **kwargs):
        train_ids = set(frame.iloc[loader.dataset.indices.numpy()].example_id)
        validation_ids = set(frame.iloc[
            kwargs["validation_loader"].dataset.indices.numpy()
        ].example_id)
        assert not train_ids & test_ids
        assert not validation_ids & test_ids
        assert not train_ids & validation_ids
        assert set(frame.example_id) == train_ids | validation_ids | test_ids
        calls.append(kwargs["loss_name"])
        score = 0.5 if kwargs["loss_name"] == "class_weight" else 0.1
        return model, [{"validation_macro_f1": score, "validation_weighted_f1": score,
                        "validation_accuracy": score}], 1

    monkeypatch.setattr(pilot.AutoTokenizer, "from_pretrained", lambda *a, **k: (
        lambda texts, **kw: {"input_ids": torch.zeros(len(texts), 2, dtype=torch.long)}
    ))
    monkeypatch.setattr(pilot, "_build_model", lambda *a: object())
    monkeypatch.setattr(pilot, "_train_epochs", train)
    directory = nested_pilot_dir(config, 42, 1)
    result = pilot.run_loss_pilot(config, seed=42, fold=1, output_dir=directory)
    assert result["selected_loss"] == "class_weight"
    assert len(calls) == 6
    assert pilot.run_loss_pilot(config, seed=42, fold=1, output_dir=directory) == result
    assert len(calls) == 6  # Resumption must not repeat any completed pilot.
    completed = directory / "scibert" / "class_weight" / "complete.json"
    completed.write_text(completed.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="modified pilot completion"):
        pilot.run_loss_pilot(config, seed=42, fold=1, output_dir=directory)


def test_confirmatory_training_refuses_cpu_fallback(config, monkeypatch):
    import citation_intent.training as training

    monkeypatch.setattr(training.torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is required"):
        training.run_fold(config, FoldRequest("scibert", 42, 1))
    assert not config.experiment.output_root.exists()


def test_nonfinite_logits_cannot_be_reported_as_results():
    with pytest.raises(ValueError, match="finite eight-class logits"):
        _metric_payload(np.arange(8), np.full((8, 8), np.nan))


def test_protocol_freeze_is_resumable_and_refuses_changed_configuration(config):
    assert freeze_suite(config) == freeze_suite(config)
    changed = replace(config, training=replace(config.training, learning_rate=1e-4))
    with pytest.raises(RuntimeError, match="Frozen protocol differs"):
        freeze_suite(changed)


def write_fold(config, *, condition="scibert", seed=42, fold=1):
    """Small real metrics/artifacts, with no expensive transformer training."""
    config = replace(config, experiment=replace(
        config.experiment, loss_selection="fixed", save_model_checkpoints=False,
    ))
    directory = config.experiment.output_root / condition / f"seed-{seed}" / f"fold-{fold}"
    directory.mkdir(parents=True)
    labels = np.arange(8)
    logits = np.eye(8, dtype=np.float32)
    metrics = _metric_payload(labels, logits)
    atomic_write_json(directory / "metrics.json", metrics)
    atomic_write_json(directory / "training_history.json", {})
    pd.DataFrame({"example_id": [str(i) for i in labels]}).to_csv(
        directory / "predictions.csv", index=False,
    )
    np.savez(directory / "logits.npz", labels=labels, logits=logits)
    selection = {"method": "fixed", "selected_loss": config.experiment.primary_loss}
    identity = {"suite": suite_payload(config), "condition": condition, "seed": seed,
                "fold": fold, "loss": config.experiment.primary_loss, "loss_selection": selection}
    payload = {
        **{key: value for key, value in identity.items() if key != "suite"},
        "signature_payload": identity, "signature": payload_hash(identity),
        "suite_signature": payload_hash(identity["suite"]),
        "validation_resampled": False, "test_used_for_selection": False,
        "metrics": metrics, "runtime_seconds": 1,
        "class_counts": {"outer_train": {label: 8 for label in CCRO_CLASSES},
                         "outer_test": {label: 1 for label in CCRO_CLASSES}},
        "artifact_sha256": {name: sha256_file(directory / name) for name in (
            "metrics.json", "training_history.json", "predictions.csv", "logits.npz",
        )},
    }
    atomic_write_json(directory / "complete.json", payload)
    return config, directory, payload


@pytest.mark.parametrize("corruption", ["mixed_config", "modified_artifact", "wrong_identity",
                                         "metrics", "missing_artifact", "missing_signature"])
def test_report_rejects_inconsistent_evidence(config, corruption):
    config, directory, payload = write_fold(config)
    assert len(collect_complete_folds(config.experiment.output_root, config=config)) == 1
    if corruption == "mixed_config":
        config = replace(config, training=replace(config.training, learning_rate=1e-4))
    elif corruption == "modified_artifact":
        (directory / "predictions.csv").write_text("changed", encoding="utf-8")
    elif corruption == "missing_artifact":
        (directory / "logits.npz").unlink()
    elif corruption == "wrong_identity":
        payload["fold"] = 2
    elif corruption == "missing_signature":
        payload.pop("signature_payload")
    elif corruption == "metrics":
        payload["metrics"]["accuracy"] = 0.2
    atomic_write_json(directory / "complete.json", payload)
    with pytest.raises(ValueError):
        collect_complete_folds(config.experiment.output_root, config=config)


def test_partial_report_has_no_interim_significance_tests(config):
    config, directory, _ = write_fold(config)
    result = build_final_report(
        config.experiment.output_root, directory.parent / "report",
        config=config, require_complete=False,
    )
    assert result["primary_comparisons"] == []
    assert result["confirmatory_complete"] is False
    with pytest.raises(ValueError, match="Incomplete"):
        build_final_report(config.experiment.output_root, directory.parent / "final", config=config)


def test_complete_nested_suite_and_report_with_tiny_encoder(config, split_files, monkeypatch):
    """Exercise real selection/refit, checkpoint resume, interventions and reporting together."""
    from types import SimpleNamespace
    import torch
    from torch import nn
    import citation_intent.models.fusion as fusion
    import citation_intent.training as training

    dataset, splits = split_files
    config = replace(
        config, data=replace(config.data, dataset_path=dataset, splits_path=splits, source_path=None),
        experiment=replace(config.experiment, seeds=(42,), outer_folds=3,
                           attribution_steps=2, save_model_checkpoints=True),
        model=replace(config.model, use_safetensors=False, weights_revision=None,
                      explicit_hidden_dim=8),
        training=replace(config.training, max_epochs=1, train_batch_size=256,
                         eval_batch_size=256, gradient_accumulation_steps=1,
                         mixed_precision=False, require_cuda=False),
        lexical_control=replace(config.lexical_control, cue_budget=8, min_df=1),
    )

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(hidden_size=8)
            self.embedding = nn.Embedding(32, 8)

        def gradient_checkpointing_enable(self):
            pass

        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    def tokenizer(texts, **kwargs):
        indices = torch.arange(len(texts))[:, None] % 32
        return {"input_ids": indices, "attention_mask": torch.ones_like(indices)}

    monkeypatch.setattr(fusion.AutoModel, "from_pretrained", lambda *a, **kw: Encoder())
    monkeypatch.setattr(training.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(training, "_device", lambda: torch.device("cpu"))
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        completed = training.run_suite(config)
        assert len(completed) == 12
        result = build_final_report(
            config.experiment.output_root, config.experiment.output_root.parent / "final_report",
            config=config, expected_folds_per_condition=3,
        )
        assert result["fold_counts"] == {condition: 3 for condition in config.experiment.conditions}
        assert len(result["primary_comparisons"]) == 3
        # Completed folds must resume without constructing or training any new model.
        monkeypatch.setattr(training, "_build_model", lambda *a: pytest.fail("Unexpected retraining"))
        assert training.run_suite(config) == completed
    finally:
        torch.set_num_threads(old_threads)
