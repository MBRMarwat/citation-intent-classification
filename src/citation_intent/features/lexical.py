"""Training-fold-only matched-size conventional lexical cue control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2

from ..constants import CCRO_CLASSES


@dataclass(frozen=True, slots=True)
class LexicalControlConfig:
    cue_budget: int = 611
    candidate_max_features: int = 20_000
    ngram_min: int = 1
    ngram_max: int = 3
    min_df: int = 2


class MatchedLexicalControl:
    """Select a fixed total cue budget and aggregate cues into eight class activations.

    Selection uses labels from the fitting partition only. The learned cue-to-class mapping is
    therefore refitted for every inner or outer training set and never sees validation/test labels.
    """

    def __init__(self, config: LexicalControlConfig) -> None:
        self.config = config
        self.vectorizer: CountVectorizer | None = None
        self.selected_columns: np.ndarray | None = None
        self.selected_classes: np.ndarray | None = None
        self.selected_scores: np.ndarray | None = None

    def fit(self, texts: Sequence[str], labels: np.ndarray) -> "MatchedLexicalControl":
        vectorizer = CountVectorizer(
            lowercase=True,
            binary=True,
            ngram_range=(self.config.ngram_min, self.config.ngram_max),
            min_df=self.config.min_df,
            max_features=self.config.candidate_max_features,
            token_pattern=r"(?u)\b\w[\w-]+\b",
        )
        matrix = vectorizer.fit_transform(texts)
        if matrix.shape[1] == 0:
            raise ValueError("No lexical-control candidates survived the fitting thresholds.")
        all_scores = np.zeros((len(CCRO_CLASSES), matrix.shape[1]), dtype=np.float64)
        for class_index in range(len(CCRO_CLASSES)):
            binary_target = (labels == class_index).astype(np.int8)
            all_scores[class_index] = np.nan_to_num(chi2(matrix, binary_target)[0])
        assigned_class = all_scores.argmax(axis=0)
        best_score = all_scores.max(axis=0)
        budget = min(self.config.cue_budget, matrix.shape[1])
        selected = np.argsort(best_score, kind="stable")[-budget:][::-1]
        self.vectorizer = vectorizer
        self.selected_columns = selected.astype(np.int64)
        self.selected_classes = assigned_class[selected].astype(np.int64)
        self.selected_scores = best_score[selected]
        return self

    def _require_fit(self) -> tuple[CountVectorizer, np.ndarray, np.ndarray]:
        if self.vectorizer is None or self.selected_columns is None or self.selected_classes is None:
            raise RuntimeError("MatchedLexicalControl must be fitted before transform.")
        return self.vectorizer, self.selected_columns, self.selected_classes

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        vectorizer, selected_columns, selected_classes = self._require_fit()
        selected: sparse.csr_matrix = vectorizer.transform(texts)[:, selected_columns].tocsr()
        output = np.zeros((selected.shape[0], len(CCRO_CLASSES)), dtype=np.float32)
        for class_index in range(len(CCRO_CLASSES)):
            class_columns = np.flatnonzero(selected_classes == class_index)
            if len(class_columns):
                counts = np.asarray(selected[:, class_columns].sum(axis=1)).ravel()
                output[:, class_index] = counts / np.sqrt(len(class_columns))
        return output

    def fit_transform(self, texts: Sequence[str], labels: np.ndarray) -> np.ndarray:
        return self.fit(texts, labels).transform(texts)

    def export_cues(self) -> list[dict[str, str | float]]:
        vectorizer, selected_columns, selected_classes = self._require_fit()
        names = vectorizer.get_feature_names_out()
        scores = self.selected_scores
        assert scores is not None
        return [
            {
                "cue": str(names[column]),
                "assigned_class": CCRO_CLASSES[int(class_index)],
                "chi2_score": float(score),
            }
            for column, class_index, score in zip(
                selected_columns, selected_classes, scores, strict=True
            )
        ]

