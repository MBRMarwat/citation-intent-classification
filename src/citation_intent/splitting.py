"""Connected-component grouped, stratified outer and inner partitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .data import load_experiment_dataset


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def connected_components(frame: pd.DataFrame) -> np.ndarray:
    """Join rows sharing any citing paper or canonical citation text."""

    union_find = _UnionFind()
    for row in frame.itertuples(index=False):
        example_node = f"example:{row.example_id}"
        union_find.union(example_node, f"text:{row.canonical_text}")
        for source in filter(None, str(row.Source_Papers).split(";")):
            union_find.union(example_node, f"source:{source}")
    roots = [union_find.find(f"example:{example_id}") for example_id in frame["example_id"]]
    root_to_id = {root: f"component-{index:05d}" for index, root in enumerate(sorted(set(roots)))}
    return np.asarray([root_to_id[root] for root in roots], dtype=object)


@dataclass(frozen=True, slots=True)
class SplitConfig:
    seeds: tuple[int, ...]
    outer_folds: int = 5
    inner_validation_fraction: float = 0.15


def _inner_train_validation(
    labels: np.ndarray,
    groups: np.ndarray,
    candidate_indices: np.ndarray,
    *,
    seed: int,
    validation_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    inner_folds = max(2, round(1.0 / validation_fraction))
    splitter = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
    train_relative, validation_relative = next(
        splitter.split(
            np.zeros(len(candidate_indices)),
            labels[candidate_indices],
            groups[candidate_indices],
        )
    )
    return candidate_indices[train_relative], candidate_indices[validation_relative]


def create_split_manifest(
    dataset_path: str | Path,
    output_path: str | Path,
    config: SplitConfig,
) -> pd.DataFrame:
    frame = load_experiment_dataset(dataset_path)
    labels = frame["CCRO_Class"].to_numpy()
    groups = connected_components(frame)
    rows: list[dict[str, object]] = []
    for seed in config.seeds:
        outer = StratifiedGroupKFold(
            n_splits=config.outer_folds, shuffle=True, random_state=seed
        )
        for fold, (outer_train, outer_test) in enumerate(
            outer.split(np.zeros(len(frame)), labels, groups), start=1
        ):
            inner_train, inner_validation = _inner_train_validation(
                labels,
                groups,
                outer_train,
                seed=seed * 100 + fold,
                validation_fraction=config.inner_validation_fraction,
            )
            inner_train_set = set(inner_train.tolist())
            inner_validation_set = set(inner_validation.tolist())
            outer_test_set = set(outer_test.tolist())
            for index, example_id in enumerate(frame["example_id"]):
                if index in outer_test_set:
                    partition = "test"
                elif index in inner_validation_set:
                    partition = "validation"
                elif index in inner_train_set:
                    partition = "train"
                else:
                    raise RuntimeError("Every example must receive exactly one partition.")
                rows.append(
                    {
                        "example_id": example_id,
                        "seed": seed,
                        "outer_fold": fold,
                        "partition": partition,
                        "component_id": groups[index],
                    }
                )
    manifest = pd.DataFrame(rows)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(destination, index=False)
    return manifest

