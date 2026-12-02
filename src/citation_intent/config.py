"""Typed TOML configuration for development and confirmatory runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 used by the cloned project environment.
    import tomli as tomllib


@dataclass(frozen=True, slots=True)
class DataConfig:
    dataset_path: Path
    dictionary_path: Path
    dictionary_provenance_path: Path
    splits_path: Path
    source_path: Path | None = None


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    output_root: Path
    seeds: tuple[int, ...]
    outer_folds: int
    inner_validation_fraction: float
    conditions: tuple[str, ...]
    primary_loss: str
    save_model_checkpoints: bool
    attribution_steps: int
    loss_selection: str = "nested_pilot"


@dataclass(frozen=True, slots=True)
class ModelConfig:
    checkpoint: str
    max_length: int
    explicit_dim: int
    explicit_hidden_dim: int
    dropout: float
    ontology_relation_strength: float
    local_files_only: bool = False
    use_safetensors: bool = False
    weights_revision: str | None = None


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    max_epochs: int
    early_stopping_patience: int
    train_batch_size: int
    eval_batch_size: int
    gradient_accumulation_steps: int
    max_grad_norm: float
    mixed_precision: bool
    gradient_checkpointing: bool
    num_workers: int
    require_cuda: bool = True


@dataclass(frozen=True, slots=True)
class LexicalConfig:
    cue_budget: int
    candidate_max_features: int
    ngram_min: int
    ngram_max: int
    min_df: int


@dataclass(frozen=True, slots=True)
class RevisionConfig:
    data: DataConfig
    experiment: ExperimentConfig
    model: ModelConfig
    training: TrainingConfig
    lexical_control: LexicalConfig

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key, value in payload["data"].items():
            payload["data"][key] = str(value) if value is not None else None
        payload["experiment"]["output_root"] = str(payload["experiment"]["output_root"])
        payload["experiment"]["seeds"] = list(payload["experiment"]["seeds"])
        payload["experiment"]["conditions"] = list(payload["experiment"]["conditions"])
        return payload


def load_config(path: str | Path) -> RevisionConfig:
    with Path(path).open("rb") as stream:
        raw = tomllib.load(stream)
    data = raw["data"]
    experiment = raw["experiment"]
    model = raw["model"]
    training = raw["training"]
    lexical = raw["lexical_control"]
    return RevisionConfig(
        data=DataConfig(
            dataset_path=Path(data["dataset_path"]),
            dictionary_path=Path(data["dictionary_path"]),
            dictionary_provenance_path=Path(data["dictionary_provenance_path"]),
            splits_path=Path(data["splits_path"]),
            source_path=Path(data["source_path"]) if data.get("source_path") else None,
        ),
        experiment=ExperimentConfig(
            output_root=Path(experiment["output_root"]),
            seeds=tuple(int(seed) for seed in experiment["seeds"]),
            outer_folds=int(experiment["outer_folds"]),
            inner_validation_fraction=float(experiment["inner_validation_fraction"]),
            conditions=tuple(str(value) for value in experiment["conditions"]),
            primary_loss=str(experiment["primary_loss"]),
            save_model_checkpoints=bool(experiment["save_model_checkpoints"]),
            attribution_steps=int(experiment.get("attribution_steps", 16)),
            loss_selection=str(experiment.get("loss_selection", "nested_pilot")),
        ),
        model=ModelConfig(
            checkpoint=str(model["checkpoint"]),
            max_length=int(model["max_length"]),
            explicit_dim=int(model["explicit_dim"]),
            explicit_hidden_dim=int(model["explicit_hidden_dim"]),
            dropout=float(model["dropout"]),
            ontology_relation_strength=float(model.get("ontology_relation_strength", 0.25)),
            local_files_only=bool(model.get("local_files_only", False)),
            use_safetensors=bool(model.get("use_safetensors", False)),
            weights_revision=(
                str(model["weights_revision"])
                if model.get("weights_revision")
                else None
            ),
        ),
        training=TrainingConfig(
            learning_rate=float(training["learning_rate"]),
            weight_decay=float(training["weight_decay"]),
            warmup_ratio=float(training["warmup_ratio"]),
            max_epochs=int(training["max_epochs"]),
            early_stopping_patience=int(training["early_stopping_patience"]),
            train_batch_size=int(training["train_batch_size"]),
            eval_batch_size=int(training["eval_batch_size"]),
            gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
            max_grad_norm=float(training["max_grad_norm"]),
            mixed_precision=bool(training["mixed_precision"]),
            gradient_checkpointing=bool(training["gradient_checkpointing"]),
            num_workers=int(training["num_workers"]),
            require_cuda=bool(training.get("require_cuda", True)),
        ),
        lexical_control=LexicalConfig(
            cue_budget=int(lexical["cue_budget"]),
            candidate_max_features=int(lexical["candidate_max_features"]),
            ngram_min=int(lexical["ngram_min"]),
            ngram_max=int(lexical["ngram_max"]),
            min_df=int(lexical["min_df"]),
        ),
    )

