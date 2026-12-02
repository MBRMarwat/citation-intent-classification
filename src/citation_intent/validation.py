"""Input and leakage validation used as a hard pre-training gate."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .constants import CCRO_CLASSES, DICTIONARY_COLUMNS
from .data import inspect_consensus, load_consensus, load_experiment_dataset
from .io import sha256_file

PROVENANCE_COLUMNS = (
    "Trigger_ID",
    "Curator",
    "Construction_Date",
    "Version",
    "Source_Type",
    "Source_Citation",
    "Evaluation_Corpus_Consulted",
    "Rationale",
    "Independent_Example",
    "Verification_Status",
)


def validate_dictionary(path: str | Path) -> dict:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [column for column in DICTIONARY_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Dictionary is missing columns: {missing}")
    errors: list[str] = []
    if frame["Trigger_ID"].duplicated().any():
        errors.append("Trigger_ID values are not unique")
    if frame["Regex_Pattern"].duplicated().any():
        errors.append("Regex_Pattern values are not unique")
    unexpected = sorted(set(frame["CCRO_Class"]) - set(CCRO_CLASSES))
    if unexpected:
        errors.append(f"unknown classes: {unexpected}")
    missing_classes = sorted(set(CCRO_CLASSES) - set(frame["CCRO_Class"]))
    if missing_classes:
        errors.append(f"classes without rules: {missing_classes}")
    invalid_regex: list[str] = []
    for trigger_id, pattern in frame[["Trigger_ID", "Regex_Pattern"]].itertuples(index=False):
        try:
            re.compile(pattern, flags=re.IGNORECASE)
        except re.error as error:
            invalid_regex.append(f"{trigger_id}: {error}")
    if invalid_regex:
        errors.append(f"invalid regex rules: {invalid_regex[:10]}")
    if errors:
        raise ValueError("Dictionary validation failed: " + "; ".join(errors))
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "valid_unique_rules": len(frame),
        "class_rule_counts": {
            key: int(value) for key, value in frame["CCRO_Class"].value_counts().items()
        },
    }


def create_dictionary_provenance_template(
    dictionary_path: str | Path, output_path: str | Path
) -> pd.DataFrame:
    dictionary = pd.read_csv(dictionary_path, dtype=str, keep_default_na=False)
    validate_dictionary(dictionary_path)
    template = pd.DataFrame({"Trigger_ID": dictionary["Trigger_ID"]})
    for column in PROVENANCE_COLUMNS[1:]:
        template[column] = ""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    template.to_csv(destination, index=False)
    return template


def validate_dictionary_provenance(
    dictionary_path: str | Path,
    provenance_path: str | Path,
    *,
    require_complete: bool = True,
) -> dict:
    dictionary = pd.read_csv(dictionary_path, dtype=str, keep_default_na=False)
    provenance = pd.read_csv(provenance_path, dtype=str, keep_default_na=False)
    missing_columns = [column for column in PROVENANCE_COLUMNS if column not in provenance]
    if missing_columns:
        raise ValueError(f"Dictionary provenance is missing columns: {missing_columns}")
    if provenance["Trigger_ID"].duplicated().any():
        raise ValueError("Dictionary provenance contains duplicate Trigger_ID values.")
    expected, actual = set(dictionary["Trigger_ID"]), set(provenance["Trigger_ID"])
    if expected != actual:
        raise ValueError(
            "Dictionary/provenance Trigger_ID mismatch: "
            f"missing={len(expected - actual)}, extra={len(actual - expected)}"
        )
    incomplete_mask = provenance[list(PROVENANCE_COLUMNS[1:])].apply(
        lambda column: column.str.strip().eq("")
    ).any(axis=1)
    incomplete = int(incomplete_mask.sum())
    if require_complete and incomplete:
        raise ValueError(f"Dictionary provenance is incomplete for {incomplete} rules.")
    return {
        "path": str(provenance_path),
        "sha256": sha256_file(provenance_path),
        "rows": len(provenance),
        "incomplete_rows": incomplete,
        "complete": incomplete == 0,
    }


def validate_source_inputs(
    corpus_path: str | Path,
    dictionary_path: str | Path,
    provenance_path: str | Path | None = None,
) -> dict:
    frame = load_consensus(corpus_path)
    corpus_summary, conflicts = inspect_consensus(frame, source_path=corpus_path)
    blockers: list[str] = []
    warnings: list[str] = []
    if not conflicts.empty:
        warnings.append(
            f"{corpus_summary['conflicting_text_groups']} repeated canonical texts have "
            "different expert labels; they are retained as valid citation instances and grouped "
            "into one partition"
        )
    provenance = None
    if provenance_path is not None:
        try:
            provenance = validate_dictionary_provenance(
                dictionary_path, provenance_path, require_complete=False
            )
            if not provenance["complete"]:
                warnings.append(
                    f"dictionary provenance is incomplete for {provenance['incomplete_rows']} rules"
                )
        except (FileNotFoundError, ValueError) as error:
            blockers.append(str(error))
    return {
        "training_authorized": not blockers,
        "blockers": blockers,
        "warnings": warnings,
        "corpus": corpus_summary,
        "dictionary": validate_dictionary(dictionary_path),
        "dictionary_provenance": provenance,
        "sentiment_retained_as_metadata_only": True,
    }


def validate_split_isolation(
    dataset_path: str | Path,
    splits_path: str | Path,
    *,
    expected_seeds: tuple[int, ...] | None = None,
    outer_folds: int | None = None,
) -> dict:
    data = load_experiment_dataset(dataset_path)
    splits = pd.read_csv(splits_path, dtype={"example_id": str})
    required = {"example_id", "seed", "outer_fold", "partition", "component_id"}
    missing = sorted(required - set(splits.columns))
    if missing:
        raise ValueError(f"Split manifest is missing columns: {missing}")
    if splits.empty or splits[list(required)].isna().any().any():
        raise ValueError("Split manifest is empty or contains missing identifiers.")
    if not set(splits["partition"]).issubset({"train", "validation", "test"}):
        raise ValueError("Split manifest contains unknown partition names.")
    for column in ("seed", "outer_fold"):
        numeric = pd.to_numeric(splits[column], errors="raise")
        if (numeric % 1 != 0).any():
            raise ValueError(f"Split {column} must contain integers.")
        splits[column] = numeric.astype(int)
    seeds = set(splits["seed"]) if expected_seeds is None else set(expected_seeds)
    if set(splits["seed"]) != seeds:
        raise ValueError("Split manifest does not cover the configured seeds.")
    fold_count = outer_folds if outer_folds is not None else int(splits["outer_fold"].max())
    expected_pairs = {(seed, fold) for seed in seeds for fold in range(1, fold_count + 1)}
    actual_pairs = set(splits[["seed", "outer_fold"]].itertuples(index=False, name=None))
    if fold_count < 2 or actual_pairs != expected_pairs:
        raise ValueError("Split manifest does not cover every expected seed/fold.")
    merged = splits.merge(data, on="example_id", how="left", validate="many_to_one")
    if merged["Citation_Text"].isna().any():
        raise ValueError("Split manifest references unknown examples.")
    violations: list[str] = []
    expected_ids = set(data["example_id"])
    for (seed, fold), subset in merged.groupby(["seed", "outer_fold"]):
        prefix = f"seed={seed}, fold={fold}"
        if subset["example_id"].duplicated().any() or set(subset["example_id"]) != expected_ids:
            violations.append(f"{prefix}: incomplete or duplicate example coverage")
        if set(subset["partition"]) != {"train", "validation", "test"}:
            violations.append(f"{prefix}: all three partitions must be nonempty")
        for identity in ("canonical_text", "component_id"):
            if subset.groupby(identity)["partition"].nunique().gt(1).any():
                violations.append(f"{prefix}: {identity} leakage across partitions")
        sources = subset[["Source_Papers", "partition"]].copy()
        sources["source"] = sources["Source_Papers"].str.split(";")
        sources = sources.explode("source")
        sources = sources[sources["source"].ne("")]
        if sources.groupby("source")["partition"].nunique().gt(1).any():
            violations.append(f"{prefix}: citing-paper leakage across partitions")
        for partition, rows in subset.groupby("partition"):
            if set(rows["CCRO_Class"]) != set(CCRO_CLASSES):
                violations.append(f"{prefix}: missing class in {partition}")
    for seed, subset in merged.groupby("seed"):
        counts = subset[subset["partition"].eq("test")]["example_id"].value_counts()
        if set(counts.index) != expected_ids or not counts.eq(1).all():
            violations.append(f"seed={seed}: each example must be tested exactly once")
    if violations:
        raise ValueError("Split isolation failed: " + "; ".join(violations[:10]))
    return {"valid": True, "rows": len(splits), "validation_resampled": False}

