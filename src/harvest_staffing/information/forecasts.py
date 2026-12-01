"""Conditional revision quantiles with explicit horizon-specific coefficients.

Predictor order: (1, issue_week, weather..., previous_forecast, last_revision).
Quantile rearrangement, linear interpolation, and constant endpoints implement
A.6. Supplying synthetic coefficients is distinct from estimating them.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm


@dataclass(frozen=True)
class QuantileModel:
    levels: tuple[float, ...]
    coefficients: tuple  # indexed [horizon][quantile][predictor]
    provenance: str

    def __post_init__(self):
        if tuple(sorted(set(self.levels))) != self.levels or not all(
            0 < q < 1 for q in self.levels
        ):
            raise ValueError(
                "Quantile levels must be unique, increasing and inside (0,1)"
            )
        a = np.asarray(self.coefficients, float)
        if a.ndim != 3 or a.shape[1] != len(self.levels) or not np.isfinite(a).all():
            raise ValueError("Invalid quantile coefficient dimensions or values")

    def draw(self, horizon, predictors, uniform):
        if not 0 <= uniform <= 1:
            raise ValueError("Quantile draw must be uniform on [0,1]")
        fitted = np.asarray(self.coefficients[horizon]) @ np.asarray(predictors)
        return float(np.interp(uniform, self.levels, np.sort(fitted)))


def synthetic_quantiles(final_week, revision_scale=1.0):
    """Engineering specification, NOT fitted crop/forecast evidence.

    Weather and lagged revision are shared predictors. Independent residual
    uniforms retain exactly the manuscript's baseline factorization.
    """
    levels = (0.05, 0.25, 0.5, 0.75, 0.95)
    coefficients = []
    for h in range(final_week + 1):
        spread = revision_scale * (1.5 if h == 0 else 0.35 + 0.025 * h)
        coefficients.append(
            tuple(
                (spread * norm.ppf(q), 0.0, 0.15 * revision_scale, 0.0, 0.1)
                for q in levels
            )
        )
    return QuantileModel(
        levels, tuple(coefficients), "synthetic coefficients; no empirical fit"
    )


def fit_quantiles(training, levels, max_horizon):
    """Fit pinball regressions from explicit (X,y) data per horizon.

    Training splits and predictor construction belong to calibration. We refuse
    rank-deficient designs instead of silently changing the appendix's vector.
    """
    coefficients = []
    for horizon in range(max_horizon + 1):
        x, y = (np.asarray(a, float) for a in training[horizon])
        if (
            x.ndim != 2
            or len(y) != len(x)
            or len(y) <= x.shape[1]
            or np.linalg.matrix_rank(x) != x.shape[1]
        ):
            raise ValueError(
                f"Insufficient or rank-deficient training design at horizon {horizon}"
            )
        count, width = x.shape
        # y-X beta = positive_residual-negative_residual; minimize pinball loss.
        equality = np.hstack((x, np.eye(count), -np.eye(count)))
        estimates = []
        for q in levels:
            objective = np.r_[np.zeros(width), np.full(count, q), np.full(count, 1 - q)]
            result = linprog(
                objective,
                A_eq=equality,
                b_eq=y,
                bounds=[(None, None)] * width + [(0, None)] * (2 * count),
                method="highs",
            )
            if not result.success:
                raise RuntimeError(
                    f"Quantile fit failed at horizon {horizon}, level {q}"
                )
            estimates.append(tuple(result.x[:width]))
        coefficients.append(tuple(estimates))
    return QuantileModel(
        tuple(levels), tuple(coefficients), "fitted on supplied training split"
    )
