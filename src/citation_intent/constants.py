"""Shared class definitions and experiment constants."""

from __future__ import annotations

CCRO_CLASSES: tuple[str, ...] = (
    "Incorporate",
    "Extend",
    "Based on",
    "Negate",
    "Criticize",
    "Contrast",
    "Compare",
    "Discuss",
)
CLASS_TO_INDEX = {label: index for index, label in enumerate(CCRO_CLASSES)}
INDEX_TO_CLASS = {index: label for label, index in CLASS_TO_INDEX.items()}
CONFIRMATORY_SEEDS: tuple[int, ...] = (42, 123)
CCRO_POLARITY: dict[str, str] = {
    "Incorporate": "Positive",
    "Extend": "Positive",
    "Based on": "Positive",
    "Negate": "Negative",
    "Criticize": "Negative",
    "Contrast": "Negative",
    "Compare": "Neutral",
    "Discuss": "Neutral",
}

SOURCE_COLUMNS: tuple[str, ...] = (
    "Source_Paper",
    "Target_Paper",
    "Sentiment",
    "Citation_Text",
    "CCRO_Class",
)
DICTIONARY_COLUMNS: tuple[str, ...] = (
    "Trigger_ID",
    "CCRO_Class",
    "Sentiment_Polarity",
    "Trigger_Phrase",
    "Regex_Pattern",
    "Rule_Type",
)

CORE_CONDITIONS: tuple[str, ...] = (
    "scibert",
    "concat_ccro",
    "gated_ccro",
    "gated_lexical",
)

