"""Remaining-season planning, sequential selection, and current-action extraction."""

import time
import gurobipy as gp
from ..domain import Action, Decision, Order
from ..optimization.model import build_model
from ..optimization.selection import select_plan, value


class LookaheadPolicy:
    name = "weekly_deterministic_lookahead"

    def __init__(self, inputs, regime, settings, env, *, window_filter=None):
        self.window_filter = window_filter
        self.inputs, self.regime, self.settings, self.env = (
            inputs,
            regime,
            settings,
            env,
        )

    def fixed_orders(self, state):
        return None

    def alternative_forecasts(self, state):
        return ()

    def decide(self, state):
        started = time.perf_counter()
        plan = None
        try:
            plan = build_model(
                self.inputs, state, self.regime, self.env, self.fixed_orders(state),
                window_filter=self.window_filter,
                alternative_forecasts=self.alternative_forecasts(state),
            )
            vector, diagnostics, passes = select_plan(plan, self.settings, started)
            if vector is None:
                return Decision(None, diagnostics, passes)

            # Integer coordinates are rounded only to remove solver integrality
            # tolerance. Continuous harvest/hours are never rounded to trees.
            def x(var):
                v = float(vector[var.index])
                return max(0.0, v) if v >= -self.settings.validation_tolerance else v

            v = plan.operations[state.week]
            orders = tuple(
                Order(w.label, w.cutoff, w.start, w.end, int(round(x(plan.size[w]))))
                for w in plan.activation
                if w.cutoff == state.week and x(plan.activation[w]) > 0.5
            )
            action = Action(
                x(v["fresh"]),
                x(v["late"]),
                tuple(int(round(x(v[f"s_{k}"]))) for k in ("d", "f")),
                tuple(x(v[f"h_{k}"]) for k in ("d", "f")),
                tuple(x(v[f"o_{k}"]) for k in ("d", "f")),
                tuple(x(v[f"z_{k}"]) for k in ("d", "f")),
                int(round(x(v["use"]))),
                orders,
            )
            provisional = [
                {
                    "label": w.label,
                    "start": w.start,
                    "end": w.end,
                    "cutoff": w.cutoff,
                    "workers": int(round(x(plan.size[w]))),
                    "binding_now": w.cutoff == state.week,
                }
                for w in plan.activation
                if x(plan.activation[w]) > 0.5
            ]
            return Decision(action, diagnostics, passes, provisional)
        except (ValueError, RuntimeError, gp.GurobiError) as exc:
            return Decision(
                None,
                {"failure": str(exc), "runtime_seconds": time.perf_counter() - started},
            )
        finally:
            if plan is not None:
                plan.model.dispose()
