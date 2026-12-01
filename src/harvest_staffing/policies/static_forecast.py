"""Forecast-update ablation: initial forecasts held fixed; current actuals observed."""

from dataclasses import replace
from .lookahead import LookaheadPolicy


class StaticForecastPolicy(LookaheadPolicy):
    name = "initial_forecast_lookahead"

    def decide(self, state):
        fixed = tuple(
            state.initial_forecasts[u] if u > state.week else 0.0
            for u in range(self.inputs.final_week + 1)
        )
        observed = replace(state.observed, forecasts=fixed)
        # The original history is retained, but this decision rule deliberately
        # ignores newer tree forecasts. Current ripe counts/domestic availability
        # and binding physical quantities are unchanged.
        result = super().decide(replace(state, observed=observed))
        result.diagnostics["forecast_rule"] = "initial_forecasts_held_fixed"
        return result
