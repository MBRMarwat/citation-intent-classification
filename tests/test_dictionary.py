from pathlib import Path

import pandas as pd
import pytest

from citation_intent.features import CCROFeatureExtractor
from citation_intent.validation import (
    create_dictionary_provenance_template,
    validate_dictionary_provenance,
)


def test_dictionary_features_are_binary_and_auditable(tmp_path: Path) -> None:
    rows = []
    classes = (
        "Incorporate",
        "Extend",
        "Based on",
        "Negate",
        "Criticize",
        "Contrast",
        "Compare",
        "Discuss",
    )
    for index, label in enumerate(classes):
        rows.append(
            {
                "Trigger_ID": f"R{index}",
                "CCRO_Class": label,
                "Sentiment_Polarity": "Neutral",
                "Trigger_Phrase": f"cue{index}",
                "Regex_Pattern": rf"\bcue{index}\b",
                "Rule_Type": "literal",
            }
        )
    path = tmp_path / "dictionary.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    extractor = CCROFeatureExtractor.from_csv(path)
    features = extractor.transform(["cue0 and cue0", "none"])
    assert features.shape == (2, 8)
    assert features[0, 0] == 1.0
    assert features[0, 1] > 0.0
    assert features[1].sum() == 0.0
    assert extractor.explain("cue0")[0]["trigger_id"] == "R0"

    provenance = tmp_path / "provenance.csv"
    template = create_dictionary_provenance_template(path, provenance)
    assert len(template) == 8
    with pytest.raises(ValueError, match="incomplete"):
        validate_dictionary_provenance(path, provenance, require_complete=True)

