"""Transparent eight-dimensional CCRO trigger activations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ..constants import CCRO_CLASSES, CCRO_POLARITY, CLASS_TO_INDEX
from ..validation import validate_dictionary


@dataclass(frozen=True, slots=True)
class TriggerRule:
    trigger_id: str
    class_index: int
    phrase: str
    pattern: re.Pattern[str]


class CCROFeatureExtractor:
    """Map dictionary rule matches to binary class activations and auditable hit IDs."""

    def __init__(self, rules: Sequence[TriggerRule]) -> None:
        self.rules = tuple(rules)

    @classmethod
    def from_csv(cls, path: str | Path) -> "CCROFeatureExtractor":
        validate_dictionary(path)
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        rules = [
            TriggerRule(
                trigger_id=row.Trigger_ID,
                class_index=CLASS_TO_INDEX[row.CCRO_Class],
                phrase=row.Trigger_Phrase,
                pattern=re.compile(row.Regex_Pattern, flags=re.IGNORECASE),
            )
            for row in frame.itertuples(index=False)
        ]
        return cls(rules)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return CCRO_CLASSES

    def transform_raw(self, texts: Sequence[str]) -> np.ndarray:
        features = np.zeros((len(texts), len(CCRO_CLASSES)), dtype=np.float32)
        for row_index, text in enumerate(texts):
            for rule in self.rules:
                if rule.pattern.search(str(text)):
                    features[row_index, rule.class_index] = 1.0
        return features

    @staticmethod
    def ontology_relation_matrix() -> np.ndarray:
        """Return a fixed same-polarity neighbor matrix with zero diagonal.

        Each class distributes unit mass equally over its siblings in the documented polarity
        group. This operationalizes only the relation stated in ontology_mapping.csv and does not
        infer new target labels.
        """

        matrix = np.zeros((len(CCRO_CLASSES), len(CCRO_CLASSES)), dtype=np.float32)
        for source_index, source_class in enumerate(CCRO_CLASSES):
            neighbors = [
                target_index
                for target_index, target_class in enumerate(CCRO_CLASSES)
                if target_index != source_index
                and CCRO_POLARITY[target_class] == CCRO_POLARITY[source_class]
            ]
            if neighbors:
                matrix[source_index, neighbors] = 1.0 / len(neighbors)
        return matrix

    def transform(
        self,
        texts: Sequence[str],
        *,
        relation_strength: float = 0.25,
    ) -> np.ndarray:
        if not 0.0 <= relation_strength <= 1.0:
            raise ValueError("relation_strength must be between 0 and 1.")
        direct = self.transform_raw(texts)
        related = direct @ self.ontology_relation_matrix()
        return direct + np.float32(relation_strength) * related

    def explain(self, text: str) -> list[dict[str, str]]:
        hits: list[dict[str, str]] = []
        for rule in self.rules:
            match = rule.pattern.search(str(text))
            if match:
                hits.append(
                    {
                        "trigger_id": rule.trigger_id,
                        "class": CCRO_CLASSES[rule.class_index],
                        "trigger_phrase": rule.phrase,
                        "matched_text": match.group(0),
                    }
                )
        return hits

