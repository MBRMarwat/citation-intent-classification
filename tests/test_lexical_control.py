import numpy as np

from citation_intent.features.lexical import LexicalControlConfig, MatchedLexicalControl


def test_lexical_control_has_eight_fold_fitted_dimensions() -> None:
    texts = [f"class{index % 8} common token {index}" for index in range(80)]
    labels = np.asarray([index % 8 for index in range(80)], dtype=np.int64)
    control = MatchedLexicalControl(
        LexicalControlConfig(cue_budget=16, candidate_max_features=100, min_df=2)
    )
    features = control.fit_transform(texts, labels)
    assert features.shape == (80, 8)
    assert len(control.export_cues()) <= 16

