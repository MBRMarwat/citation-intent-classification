import numpy as np
import pytest

from citation_intent.statistics import corrected_resampled_t_test, holm_adjust


def test_corrected_test_and_holm() -> None:
    first = np.asarray([0.4, 0.5, 0.6, 0.55, 0.52])
    second = first - 0.02
    result = corrected_resampled_t_test(
        first, second, test_train_ratio=0.25, comparison="first vs second"
    )
    assert np.isclose(result.mean_difference, 0.02)
    adjusted = holm_adjust([0.01, 0.04, 0.03])
    assert all(0 <= value <= 1 for value in adjusted)
    assert adjusted[0] <= adjusted[1]


def test_negative_constant_difference_keeps_effect_direction() -> None:
    result = corrected_resampled_t_test(
        [0.0] * 5, [1.0] * 5, test_train_ratio=0.25, comparison="worse vs better",
    )
    assert result.cohen_dz == -float("inf")


def test_nonfinite_statistics_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        corrected_resampled_t_test(
            [0.5, float("nan")], [0.4, 0.4], test_train_ratio=0.25, comparison="invalid",
        )
    with pytest.raises(ValueError):
        holm_adjust([0.01, float("nan")])

