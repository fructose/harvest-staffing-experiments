"""One-window inventory-theory comparator for Proposition 4.1."""

import math
import numpy as np

from .lookahead import LookaheadPolicy
from ..domain import Order
from ..regimes import guest_available, Regime


def inventory_order(residual, benefit, unit_cost, fixed_cost, cap, probabilities=None):
    """Pick the smallest expected contribution maximizer over integer sizes."""
    residual = np.asarray(residual, dtype=float)
    benefit = np.asarray(benefit, dtype=float)
    if residual.ndim != 2 or residual.shape[1:] != benefit.shape or not len(residual):
        raise ValueError("Provide a nonempty scenario-by-week residual matrix")
    if not np.isfinite(residual).all() or not np.isfinite(benefit).all():
        raise ValueError("Finite residuals and benefits required")
    if np.any(residual < 0) or np.any(benefit < 0) or min(unit_cost, fixed_cost, cap) < 0:
        raise ValueError("Residuals, benefits, and costs must be nonnegative")
    marginal = []
    for worker in range(1, cap + 1):
        served = np.clip(residual - worker + 1, 0, 1)
        gain = float(np.average(served @ benefit, weights=probabilities)) - unit_cost
        if gain <= 1e-10:
            break
        marginal.append(gain)
    return len(marginal) if math.fsum(marginal) > fixed_cost + 1e-10 else 0


class InventoryWindowPolicy(LookaheadPolicy):
    """Use the approximation at its one cutoff, then full-model recourse."""

    name = "one_window_inventory"

    def __init__(self, inputs, settings, env, window, residual_scenarios):
        super().__init__(inputs, Regime.FULL, settings, env,
                         window_filter=lambda w: w == window)
        self.window = window
        self.residual_scenarios = residual_scenarios

    def fixed_orders(self, state):
        if state.week != self.window.cutoff:
            return None
        data = self.inputs
        u = self.window
        hours = data.regular_hours
        residual = self.residual_scenarios(state, self.window)
        weekly_benefit = max(0.0, (data.price_fresh * data.productivity - data.wage) * hours)
        count = inventory_order(
            residual, [weekly_benefit] * (u.end - u.start + 1),
            data.worker_hiring_cost + data.support_cost * (u.end - u.start + 1),
            data.batch_cost, data.batch_cap,
        )
        if state.allowance is not None:
            reserve = sum(
                data.support_cost * o.workers * max(0, o.end - max(state.week, o.start) + 1)
                for o in state.orders
            )
            per_worker = data.worker_hiring_cost + data.support_cost * (u.end - u.start + 1)
            room = state.allowance - reserve - data.batch_cost
            affordable = max(0, math.floor(room / per_worker)) if per_worker else data.batch_cap
            count = min(count, affordable) if room >= 0 else 0
        if count == 0:
            return ()
        return (Order(u.label, u.cutoff, u.start, u.end, count),)


def fixed_window_residual(inputs, state, window, profiles, headcounts):
    """Convert jointly forecast ripening and domestic labor to the residual."""
    return [
        [
            max(0.0, profile[u] / (inputs.productivity * inputs.regular_hours)
                - domestic[u] - guest_available(state.orders, u))
            for u in range(window.start, window.end + 1)
        ]
        for profile, domestic in zip(profiles, headcounts, strict=True)
    ]
