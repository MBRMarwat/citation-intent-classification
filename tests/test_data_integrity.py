from pathlib import Path

import pandas as pd
from citation_intent.data import (
    canonicalize_text,
    load_experiment_dataset,
    prepare_unique_text_dataset,
    validate_prepared_targets,
    DataIntegrityError,
)


def _row(text: str, label: str, source: str = "S1") -> dict[str, str]:
    return {
        "Source_Paper": source,
        "Target_Paper": "T1",
        "Sentiment": "o",
        "Citation_Text": text,
        "CCRO_Class": label,
    }


def test_canonicalization_is_identity_only() -> None:
    assert canonicalize_text("  A\nB  ") == "a b"


def test_conflicting_text_is_retained_but_audited(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    pd.DataFrame([_row("Same text", "Discuss"), _row(" same  text ", "Compare")]).to_csv(
        source, index=False
    )
    summary = prepare_unique_text_dataset(
        source,
        output_path=tmp_path / "prepared.csv",
        variation_audit_path=tmp_path / "variation.csv",
    )
    assert (tmp_path / "variation.csv").exists()
    prepared = load_experiment_dataset(tmp_path / "prepared.csv")
    assert len(prepared) == 2
    assert prepared["canonical_text"].nunique() == 1
    assert summary.conflicting_text_groups == 1


def test_preparation_drops_exact_duplicates_and_sentiment(tmp_path: Path) -> None:
    source = tmp_path / "source.csv"
    rows = [_row("Unique text", "Discuss"), _row("Unique text", "Discuss")]
    pd.DataFrame(rows).to_csv(source, index=False)
    summary = prepare_unique_text_dataset(
        source,
        output_path=tmp_path / "prepared.csv",
        variation_audit_path=tmp_path / "variation.csv",
    )
    prepared = load_experiment_dataset(tmp_path / "prepared.csv")
    assert summary.exact_duplicates_removed == 1
    assert len(prepared) == 1
    assert "Sentiment" not in prepared.columns


def test_prepared_targets_must_match_consensus_source(tmp_path: Path) -> None:
    import pytest

    source = tmp_path / "source.csv"
    prepared_path = tmp_path / "prepared.csv"
    pd.DataFrame([_row("Original expert annotation", "Discuss")]).to_csv(source, index=False)
    prepare_unique_text_dataset(
        source, output_path=prepared_path, variation_audit_path=tmp_path / "variation.csv",
    )
    assert validate_prepared_targets(source, prepared_path)["valid"]
    prepared = pd.read_csv(prepared_path)
    prepared["CCRO_Class"] = "Compare"  # A valid label is still an unauthorized annotation change.
    prepared.to_csv(prepared_path, index=False)
    with pytest.raises(DataIntegrityError, match="CCRO_Class differs"):
        validate_prepared_targets(source, prepared_path)

