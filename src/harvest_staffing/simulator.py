"""Policy-agnostic weekly loop (Algorithm 2). No Gurobi code is embedded here."""

from dataclasses import asdict
import math
import time
from .domain import State
from .physical import apply_action
from .validation import check_action, check_path
from .regimes import guest_available


def simulate(inputs, regime, policy, path, tolerance=1e-5, on_week=None):
    """Return complete records or an explicit stopped-path disposition."""
    started = time.perf_counter()
    path_errors = check_path(inputs, path)
    if path_errors:
        raise ValueError(f"Invalid external path: {path_errors[:5]}")
    backlog, allowance, orders = 0.0, inputs.allowance, inputs.initial_orders
    history, trace, passes, failures = [], [], [], []
    for obs in path.observations:
        history.append(obs)
        state = State(
            obs.week,
            backlog,
            allowance,
            orders,
            obs,
            tuple(history),
            path.initial_forecasts,
            path.initial_revisions,
        )
        # This is the ONLY policy call. The private path is never passed to it.
        decision = policy.decide(state)
        for record in decision.passes:
            passes.append({"path_id": path.path_id, "week": obs.week, **record})
        if decision.action is None:
            failures.append(
                {
                    "path_id": path.path_id,
                    "week": obs.week,
                    "check": "policy_no_action",
                    "diagnostics": decision.diagnostics,
                }
            )
            break
        errors = check_action(inputs, regime, state, decision.action, tolerance)
        if errors:
            failures += [
                {"path_id": path.path_id, "week": obs.week, **row} for row in errors
            ]
            break
        result = apply_action(inputs, state, decision.action)
        # Independent transition identities catch account/transition mistakes.
        expected_backlog = (
            backlog + obs.ripe - decision.action.fresh - decision.action.late
        )
        if not inputs.in_harvest(obs.week):
            expected_backlog = backlog
        if (
            abs(result.backlog - expected_backlog) > tolerance
            or result.backlog < -tolerance
        ):
            failures.append(
                {
                    "path_id": path.path_id,
                    "week": obs.week,
                    "check": "backlog_transition",
                }
            )
            break
        trace.append(
            {
                "path_id": path.path_id,
                "week": obs.week,
                "opening_backlog": backlog,
                "opening_allowance": allowance,
                "binding_orders": asdict(state)["orders"],
                "ripe": obs.ripe,
                "domestic_available": obs.domestic,
                "guest_available": guest_available(orders, obs.week),
                "forecasts": list(obs.forecasts),
                "weather": list(obs.weather),
                "lagged_revisions": list(obs.lagged_revisions),
                "action": asdict(decision.action),
                "transition": asdict(result),
                "solver": decision.diagnostics,
                "provisional_plan": decision.plan,
                "validation_passed": True,
            }
        )
        backlog, allowance, orders = result.backlog, result.allowance, result.orders
        if on_week is not None:
            on_week(obs.week, decision.diagnostics)
    completed = len(trace) == inputs.final_week and not failures
    # An incomplete path has no fabricated full-season profit.
    total_volume = sum(o.ripe for o in path.observations)
    partial_profit = sum(r["transition"]["contribution"] for r in trace)
    outcome = {
        "path_id": path.path_id,
        "path_hash": path.content_hash,
        "completed": completed,
        "failed": bool(failures),
        "weeks_completed": len(trace),
        "profit": partial_profit if completed else None,
        "partial_profit": partial_profit,
        "total_ripe": total_volume,
        "fresh": sum(r["action"]["fresh"] for r in trace),
        "late": sum(r["action"]["late"] for r in trace),
        "terminal_backlog": backlog if completed else None,
        "worker_weeks": sum(sum(r["action"]["schedules"]) for r in trace),
        "guest_hires": sum(o["workers"] for r in trace for o in r["action"]["orders"]),
        "overtime_hours": sum(sum(r["action"]["overtime"]) for r in trace),
        "outlay": sum(r["transition"]["outlay"] for r in trace),
        "revenue": sum(r["transition"]["revenue"] for r in trace),
        "terminal_charge": sum(r["transition"]["terminal_charge"] for r in trace),
        "remaining_allowance": allowance,
        "hierarchy_incomplete_calls": sum(
            not r["solver"].get("hierarchy_complete", False) for r in trace
        ),
        "optimizer_calls": sum(r["solver"].get("optimizer_calls", 0) for r in trace),
        "runtime_seconds": time.perf_counter() - started,
    }
    # A declared diagnostic, not extra capacity in the policy: workers needed
    # to harvest this week's newly ripe trees fresh using every available
    # worker's maximum hours. It ignores lead time, costs, and budget by design.
    per_worker = inputs.productivity * (inputs.regular_hours + inputs.overtime_hours)
    for row in trace:
        gap = max(
            0.0,
            row["ripe"] / per_worker
            - row["domestic_available"]
            - row["guest_available"],
        )
        row["fresh_capacity_worker_deficit"] = max(0, int(math.ceil(gap - 1e-9)))
    outcome["max_fresh_capacity_worker_deficit"] = max(
        (r["fresh_capacity_worker_deficit"] for r in trace), default=0
    )
    outcome["fresh_capacity_deficit_worker_weeks"] = sum(
        r["fresh_capacity_worker_deficit"] for r in trace
    )
    return {"outcome": outcome, "trace": trace, "passes": passes, "failures": failures}
