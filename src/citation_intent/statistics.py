"""Predeclared paired tests and multiplicity correction for repeated grouped CV."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy import stats


@dataclass(frozen=True, slots=True)
class CorrectedTestResult:
    comparison: str
    n: int
    mean_difference: float
    standard_deviation: float
    corrected_standard_error: float
    t_statistic: float
    degrees_of_freedom: int
    p_value_two_sided: float
    confidence_interval_95: tuple[float, float]
    cohen_dz: float

    def as_dict(self) -> dict:
        return {
            "comparison": self.comparison,
            "n": self.n,
            "mean_difference": self.mean_difference,
            "standard_deviation": self.standard_deviation,
            "corrected_standard_error": self.corrected_standard_error,
            "t_statistic": self.t_statistic,
            "degrees_of_freedom": self.degrees_of_freedom,
            "p_value_two_sided": self.p_value_two_sided,
            "confidence_interval_95": list(self.confidence_interval_95),
            "cohen_dz": self.cohen_dz,
        }


def corrected_resampled_t_test(
    first: Sequence[float],
    second: Sequence[float],
    *,
    test_train_ratio: float,
    comparison: str,
) -> CorrectedTestResult:
    """Nadeau-Bengio corrected paired test on matched fold/seed observations."""

    first_array = np.asarray(first, dtype=np.float64)
    second_array = np.asarray(second, dtype=np.float64)
    if first_array.shape != second_array.shape or first_array.ndim != 1:
        raise ValueError("Paired metric arrays must be one-dimensional with equal length.")
    if len(first_array) < 2:
        raise ValueError("At least two paired observations are required.")
    if not np.isfinite(first_array).all() or not np.isfinite(second_array).all():
        raise ValueError("Paired metrics must be finite.")
    if not math.isfinite(test_train_ratio) or test_train_ratio <= 0:
        raise ValueError("test_train_ratio must be finite and positive.")
    differences = first_array - second_array
    n = len(differences)
    mean = float(differences.mean())
    standard_deviation = float(differences.std(ddof=1))
    corrected_se = standard_deviation * math.sqrt((1.0 / n) + test_train_ratio)
    if corrected_se == 0:
        t_statistic = math.copysign(math.inf, mean) if mean else 0.0
        p_value = 0.0 if mean else 1.0
    else:
        t_statistic = mean / corrected_se
        p_value = float(2.0 * stats.t.sf(abs(t_statistic), df=n - 1))
    critical = float(stats.t.ppf(0.975, df=n - 1))
    interval = (mean - critical * corrected_se, mean + critical * corrected_se)
    effect = mean / standard_deviation if standard_deviation else (
        math.copysign(math.inf, mean) if mean else 0.0
    )
    return CorrectedTestResult(
        comparison=comparison,
        n=n,
        mean_difference=mean,
        standard_deviation=standard_deviation,
        corrected_standard_error=corrected_se,
        t_statistic=float(t_statistic),
        degrees_of_freedom=n - 1,
        p_value_two_sided=p_value,
        confidence_interval_95=(float(interval[0]), float(interval[1])),
        cohen_dz=float(effect),
    )


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    values = np.asarray(p_values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must be a one-dimensional sequence in [0, 1].")
    order = np.argsort(values)
    adjusted_sorted = np.empty(len(values), dtype=np.float64)
    running_max = 0.0
    for rank, index in enumerate(order):
        adjusted = min(1.0, (len(values) - rank) * values[index])
        running_max = max(running_max, adjusted)
        adjusted_sorted[rank] = running_max
    result = np.empty(len(values), dtype=np.float64)
    result[order] = adjusted_sorted
    return result.tolist()

