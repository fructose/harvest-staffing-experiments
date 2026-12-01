"""A forecast-deficit hiring comparator with feasible MILP operating recourse.

This is explicitly a hybrid: hiring follows a simple rule while operating
decisions and feasible future commitments are completed by the same reviewed
MILP. It is not described as an optimization-free heuristic. If forced orders
are infeasible, the declared fallback is the unforced baseline policy.
"""

import math
import time
from dataclasses import replace
from ..domain import Order
from ..regimes import catalog, guest_available
from .lookahead import LookaheadPolicy


class DeficitHiringPolicy(LookaheadPolicy):
    name = "forecast_deficit_hiring_with_milp_recourse"

    def __init__(self, *args, buffer=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.buffer = buffer

    def fixed_orders(self, state):
        windows, required = catalog(self.inputs, self.regime)
        used = {o.label for o in state.orders}
        eligible = [
            w for w in windows if w.label not in used and w.cutoff == state.week
        ]
        chosen = []
        for label in sorted({w.label for w in eligible}):
            options = [w for w in eligible if w.label == label]
            scored = []
            for w in options:
                deficits = []
                for u in range(w.start, w.end + 1):
                    forecast = state.observed.forecasts[u]
                    domestic = self.inputs.domestic_plan_input(state.observed, u)
                    existing = guest_available(state.orders + tuple(chosen), u)
                    capacity = self.inputs.productivity * (
                        self.inputs.regular_hours + self.inputs.overtime_hours
                    )
                    deficits.append(max(0, forecast / capacity - domestic - existing))
                score = max(deficits, default=0) + self.buffer
                scored.append((score, -w.end, w))
            score, _, window = max(scored, key=lambda row: (row[0], row[1]))
            count = min(self.inputs.batch_cap, max(0, math.ceil(score)))
            later = any(w.label == label and w.cutoff > state.week for w in windows)
            if label in required and not later:
                count = max(1, count)
            if count:
                chosen.append(
                    Order(label, window.cutoff, window.start, window.end, count)
                )
        return tuple(chosen)

    def decide(self, state):
        started = time.perf_counter()
        result = super().decide(state)
        if result.action is None:
            # A rule may violate the full remaining-season allowance. Preserve a
            # feasible continuation through an explicit baseline fallback.
            remaining = self.settings.weekly_time_limit - (
                time.perf_counter() - started
            )
            if remaining <= 0:
                result.diagnostics["heuristic_fallback"] = "budget_exhausted"
                return result
            fallback = LookaheadPolicy(
                self.inputs,
                self.regime,
                replace(self.settings, weekly_time_limit=remaining),
                self.env,
            ).decide(state)
            for row in result.passes:
                row["attempt"] = "forced_heuristic"
            for row in fallback.passes:
                row["attempt"] = "baseline_fallback"
            fallback.passes = result.passes + fallback.passes
            fallback.diagnostics["heuristic_fallback"] = True
            fallback.diagnostics["heuristic_failed_seconds"] = result.diagnostics.get(
                "runtime_seconds", 0
            )
            fallback.diagnostics["runtime_seconds"] = fallback.diagnostics.get(
                "runtime_seconds", 0
            ) + result.diagnostics.get("runtime_seconds", 0)
            return fallback
        result.diagnostics["heuristic_fallback"] = False
        return result
