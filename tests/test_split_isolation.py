from pathlib import Path

import pandas as pd

from citation_intent.constants import CCRO_CLASSES
from citation_intent.splitting import SplitConfig, create_split_manifest
from citation_intent.validation import validate_split_isolation


def test_grouped_split_keeps_citing_papers_isolated(tmp_path: Path) -> None:
    rows = []
    for class_index, label in enumerate(CCRO_CLASSES):
        for repetition in range(8):
            rows.append(
                {
                    "example_id": f"e-{class_index}-{repetition}",
                    "Citation_Text": f"unique text {class_index} {repetition}",
                    "canonical_text": f"unique text {class_index} {repetition}",
                    "CCRO_Class": label,
                    "Source_Papers": f"S-{class_index}-{repetition}",
                    "Target_Papers": f"T-{class_index}",
                    "duplicate_count": "1",
                }
            )
    dataset = tmp_path / "dataset.csv"
    splits = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(dataset, index=False)
    manifest = create_split_manifest(
        dataset,
        splits,
        SplitConfig(seeds=(42,), outer_folds=2, inner_validation_fraction=0.5),
    )
    assert len(manifest) == len(rows) * 2
    assert validate_split_isolation(dataset, splits)["valid"] is True


def test_repeated_text_instances_share_a_partition(tmp_path: Path) -> None:
    rows = []
    for class_index, label in enumerate(CCRO_CLASSES):
        for repetition in range(8):
            canonical = f"text {class_index} {repetition}"
            rows.append(
                {
                    "example_id": f"e-{class_index}-{repetition}",
                    "Citation_Text": canonical,
                    "canonical_text": canonical,
                    "CCRO_Class": label,
                    "Source_Papers": f"S-{class_index}-{repetition}",
                    "Target_Papers": "T",
                }
            )
    rows.append(
        {
            "example_id": "repeated-edge",
            "Citation_Text": "text 0 0",
            "canonical_text": "text 0 0",
            "CCRO_Class": "Compare",
            "Source_Papers": "ANOTHER-SOURCE",
            "Target_Papers": "T2",
        }
    )
    dataset = tmp_path / "dataset.csv"
    splits = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(dataset, index=False)
    manifest = create_split_manifest(
        dataset,
        splits,
        SplitConfig(seeds=(42,), outer_folds=2, inner_validation_fraction=0.5),
    )
    repeated = manifest[manifest["example_id"].isin(["e-0-0", "repeated-edge"])]
    assert repeated.groupby("outer_fold")["partition"].nunique().max() == 1

