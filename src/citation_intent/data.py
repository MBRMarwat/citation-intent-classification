"""Immutable target loading and deterministic text-level dataset preparation."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .constants import CCRO_CLASSES, SOURCE_COLUMNS
from .io import sha256_file, stable_hash


class DataIntegrityError(ValueError):
    """Raised when an input cannot safely be used as evaluation data."""


def canonicalize_text(text: str) -> str:
    """Canonicalize only for identity/leakage checks, never for model input."""

    normalized = unicodedata.normalize("NFKC", str(text)).casefold().strip()
    normalized = normalized.replace("“", '"').replace("”", '"').replace("’", "'")
    return re.sub(r"\s+", " ", normalized)


def load_consensus(path: str | Path) -> pd.DataFrame:
    """Load expert labels verbatim; this function never derives or changes a target."""

    source = Path(path)
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    missing = [column for column in SOURCE_COLUMNS if column not in frame.columns]
    if missing:
        raise DataIntegrityError(f"Consensus file is missing required columns: {missing}")
    frame = frame.loc[:, SOURCE_COLUMNS].copy()
    if frame["Citation_Text"].str.strip().eq("").any():
        raise DataIntegrityError("Citation_Text contains empty values.")
    if frame["Source_Paper"].str.strip().eq("").any():
        raise DataIntegrityError("Source_Paper contains empty values required for grouping.")
    unexpected = sorted(set(frame["CCRO_Class"]) - set(CCRO_CLASSES))
    if unexpected:
        raise DataIntegrityError(f"Unknown CCRO_Class values: {unexpected}")
    return frame


@dataclass(frozen=True, slots=True)
class PreparationSummary:
    input_rows: int
    exact_duplicates_removed: int
    unique_canonical_texts: int
    repeated_text_groups: int
    conflicting_text_groups: int
    output_rows: int
    input_sha256: str

    def as_dict(self) -> dict[str, int | str]:
        return {
            "input_rows": self.input_rows,
            "exact_duplicates_removed": self.exact_duplicates_removed,
            "unique_canonical_texts": self.unique_canonical_texts,
            "repeated_text_groups": self.repeated_text_groups,
            "conflicting_text_groups": self.conflicting_text_groups,
            "output_rows": self.output_rows,
            "input_sha256": self.input_sha256,
        }


def inspect_consensus(frame: pd.DataFrame, *, source_path: str | Path) -> tuple[dict, pd.DataFrame]:
    exact_mask = frame.duplicated(subset=list(SOURCE_COLUMNS), keep="first")
    deduplicated = frame.loc[~exact_mask].copy()
    deduplicated["canonical_text"] = deduplicated["Citation_Text"].map(canonicalize_text)
    grouped = deduplicated.groupby("canonical_text", sort=False, dropna=False)
    sizes = grouped.size()
    label_counts = grouped["CCRO_Class"].nunique()
    conflicts = deduplicated[
        deduplicated["canonical_text"].isin(label_counts[label_counts > 1].index)
    ].copy()
    conflicts.insert(0, "conflict_id", conflicts["canonical_text"].map(stable_hash))
    summary = PreparationSummary(
        input_rows=len(frame),
        exact_duplicates_removed=int(exact_mask.sum()),
        unique_canonical_texts=int(sizes.size),
        repeated_text_groups=int((sizes > 1).sum()),
        conflicting_text_groups=int((label_counts > 1).sum()),
        output_rows=len(deduplicated),
        input_sha256=sha256_file(source_path),
    ).as_dict()
    summary["class_counts_before_preparation"] = {
        key: int(value) for key, value in frame["CCRO_Class"].value_counts().items()
    }
    return summary, conflicts


def prepare_unique_text_dataset(
    source_path: str | Path,
    *,
    output_path: str | Path,
    variation_audit_path: str | Path,
) -> PreparationSummary:
    """Remove complete duplicates while retaining valid citation-edge repetitions.

    Repeated canonical text, including text carrying different expert labels, remains in the
    experiment table as distinct citation instances. The conflict packet is an audit artifact,
    not an adjudication queue. Splitting code keeps every occurrence of canonical text in one
    connected component so these repetitions cannot leak across partitions.
    """

    frame = load_consensus(source_path)
    summary_dict, conflicts = inspect_consensus(frame, source_path=source_path)
    audit_destination = Path(variation_audit_path)
    audit_destination.parent.mkdir(parents=True, exist_ok=True)
    conflicts.to_csv(audit_destination, index=False)
    deduplicated = frame.drop_duplicates(subset=list(SOURCE_COLUMNS), keep="first").copy()
    deduplicated["canonical_text"] = deduplicated["Citation_Text"].map(canonicalize_text)
    text_counts = deduplicated["canonical_text"].value_counts()
    label_counts = deduplicated.groupby("canonical_text")["CCRO_Class"].nunique()
    rows: list[dict[str, str | int]] = []
    for source_row_index, row in deduplicated.iterrows():
        canonical = row["canonical_text"]
        identity = "\x1f".join(str(row[column]) for column in SOURCE_COLUMNS)
        rows.append(
            {
                "example_id": stable_hash(identity)[:20],
                "Citation_Text": row["Citation_Text"],
                "canonical_text": canonical,
                "CCRO_Class": row["CCRO_Class"],
                "Source_Papers": row["Source_Paper"],
                "Target_Papers": row["Target_Paper"],
                "source_row_index": int(source_row_index),
                "canonical_text_occurrences": int(text_counts[canonical]),
                "canonical_text_label_count": int(label_counts[canonical]),
            }
        )
    prepared = pd.DataFrame(rows)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    prepared.to_csv(destination, index=False)
    return PreparationSummary(
        input_rows=int(summary_dict["input_rows"]),
        exact_duplicates_removed=int(summary_dict["exact_duplicates_removed"]),
        unique_canonical_texts=int(summary_dict["unique_canonical_texts"]),
        repeated_text_groups=int(summary_dict["repeated_text_groups"]),
        conflicting_text_groups=int(summary_dict["conflicting_text_groups"]),
        output_rows=len(prepared),
        input_sha256=str(summary_dict["input_sha256"]),
    )


def load_experiment_dataset(path: str | Path) -> pd.DataFrame:
    required = {
        "example_id",
        "Citation_Text",
        "canonical_text",
        "CCRO_Class",
        "Source_Papers",
    }
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise DataIntegrityError(f"Prepared dataset is missing columns: {missing}")
    if "Sentiment" in frame.columns:
        raise DataIntegrityError("Sentiment must not appear in the experiment dataset.")
    if frame["example_id"].duplicated().any():
        raise DataIntegrityError("Prepared dataset contains duplicate example_id values.")
    if frame.empty or frame["Citation_Text"].str.strip().eq("").any():
        raise DataIntegrityError("Prepared dataset is empty or contains empty citation text.")
    if frame["Source_Papers"].str.strip().eq("").any():
        raise DataIntegrityError("Prepared dataset has empty citing-paper identities.")
    if not frame["canonical_text"].eq(frame["Citation_Text"].map(canonicalize_text)).all():
        raise DataIntegrityError("Prepared canonical identities do not match citation text.")
    unexpected = sorted(set(frame["CCRO_Class"]) - set(CCRO_CLASSES))
    if unexpected:
        raise DataIntegrityError(f"Unknown CCRO classes in experiment dataset: {unexpected}")
    return frame


def validate_prepared_targets(source_path: str | Path, dataset_path: str | Path) -> dict:
    """Verify every prepared instance against the immutable source, without rewriting either."""
    source = load_consensus(source_path).drop_duplicates(subset=list(SOURCE_COLUMNS))
    prepared = load_experiment_dataset(dataset_path)
    if "Target_Papers" not in prepared:
        raise DataIntegrityError("Prepared dataset is missing target-paper metadata.")
    expected = source.rename(columns={
        "Source_Paper": "Source_Papers", "Target_Paper": "Target_Papers",
    }).copy()
    expected["example_id"] = source[list(SOURCE_COLUMNS)].agg("\x1f".join, axis=1).map(
        lambda identity: stable_hash(identity)[:20]
    )
    if set(expected["example_id"]) != set(prepared["example_id"]) or len(expected) != len(prepared):
        raise DataIntegrityError("Prepared instances do not match the deduplicated consensus source.")
    expected = expected.set_index("example_id").loc[prepared["example_id"]]
    for column in ("Citation_Text", "CCRO_Class", "Source_Papers", "Target_Papers"):
        if not (expected[column].to_numpy() == prepared[column].to_numpy()).all():
            raise DataIntegrityError(f"Prepared {column} differs from the immutable consensus source.")
    return {"valid": True, "rows": len(prepared), "source_sha256": sha256_file(source_path)}

