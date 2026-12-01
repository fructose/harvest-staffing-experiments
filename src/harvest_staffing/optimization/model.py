"""Full remaining-season MILP from Appendix B; one row per physical relation.

No uncertain future realization is an input. Future schedules alone are relaxed;
batch sizes and guest-use indicators retain their integer/binary domains.
Calculated availability, costs and timing are linear expressions rather than
redundant variables. Their definitions are recorded in the equation map.
"""

from dataclasses import dataclass
import gurobipy as gp
from gurobipy import GRB
from ..domain import ModelInputs, State
from ..regimes import Regime, catalog, guest_available
from ..validation import validate_state


@dataclass
class PlanningModel:
    model: gp.Model
    operations: dict
    backlog: dict
    activation: dict
    size: dict
    availability: dict
    outlays: dict
    profit: gp.LinExpr
    worker_weeks: gp.LinExpr
    new_hires: gp.LinExpr
    coordinates: list
    state: State
    inputs: ModelInputs
    scenario_profits: tuple = ()


def build_model(inputs, state, regime, env, fixed_current_orders=None, *,
                window_filter=None, alternative_forecasts=()):
    """Construct B.2 exactly; optional fixed orders implement a comparator policy."""
    t = state.week
    validate_state(inputs, regime, state)
    if state.observed.week != t or not 1 <= t <= inputs.final_week:
        raise ValueError("State/observation calendar mismatch")
    all_windows, required = catalog(inputs, Regime(regime))
    finalized = {o.label for o in state.orders}
    windows = tuple(
        w for w in all_windows
        if w.label not in finalized and w.cutoff >= t
        and (window_filter is None or window_filter(w))
    )
    if any(
        k not in finalized and not any(w.label == k for w in windows) for k in required
    ):
        raise ValueError("Required unfinalized label has no remaining window")
    model = gp.Model("harvest_remaining_season", env=env)
    model.Params.OutputFlag = 0
    b, n = {}, {}
    # eq:activation, eq:size. Candidate label packing spans ALL remaining cutoffs.
    for w in windows:
        tag = f"{w.label}_{w.start}_{w.end}"
        b[w] = model.addVar(vtype=GRB.BINARY, name=f"b_{tag}")
        n[w] = model.addVar(vtype=GRB.INTEGER, ub=inputs.batch_cap, name=f"n_{tag}")
        model.addConstr(n[w] >= b[w], name=f"size_lower_{tag}")
        model.addConstr(n[w] <= inputs.batch_cap * b[w], name=f"size_upper_{tag}")
    for k in sorted({w.label for w in windows}):
        packed = gp.quicksum(b[w] for w in windows if w.label == k)
        if k in required:
            model.addConstr(packed == 1, name=f"required_{k}")
        else:
            model.addConstr(packed <= 1, name=f"optional_{k}")
    if fixed_current_orders is not None:
        # The heuristic fixes only now-finalizable orders. Future choices still
        # complete a feasible plan, protecting future costs and required labels.
        desired = {(o.label, o.start, o.end): o.workers for o in fixed_current_orders}
        current_keys = {(w.label, w.start, w.end) for w in windows if w.cutoff == t}
        if not set(desired) <= current_keys:
            raise ValueError("Comparator proposed an inadmissible current order")
        for w in windows:
            if w.cutoff == t:
                count = desired.get((w.label, w.start, w.end), 0)
                model.addConstr(
                    n[w] == count, name=f"comparator_n_{w.label}_{w.start}_{w.end}"
                )
                model.addConstr(
                    b[w] == int(count > 0),
                    name=f"comparator_b_{w.label}_{w.start}_{w.end}",
                )
    nominal = _build_recourse(
        model, inputs, state, windows, b, n, state.observed.forecasts, ""
    )
    ops, backlog, availability, outlays, profit, worker_weeks = nominal
    scenario_profits = [profit]
    scenario_staffing = [worker_weeks]
    # All paths share hires. The current operating action is shared too.
    # The design assumes scenario identities are revealed at the next call,
    # so operations in later target weeks are separate recourse decisions.
    for index, forecast in enumerate(alternative_forecasts, start=1):
        other_ops, _, _, _, other_profit, other_staffing = _build_recourse(
            model, inputs, state, windows, b, n, forecast, f"_scenario{index}"
        )
        for key, var in ops[t].items():
            model.addConstr(other_ops[t][key] == var, name=f"shared_{index}_{key}")
        scenario_profits.append(other_profit)
        scenario_staffing.append(other_staffing)
    if alternative_forecasts:
        eta = model.addVar(lb=-GRB.INFINITY, name="worst_case_contribution")
        for index, scenario_profit in enumerate(scenario_profits):
            model.addConstr(eta <= scenario_profit, name=f"profit_floor_{index}")
        profit = eta
        worker_weeks = gp.quicksum(scenario_staffing) / len(scenario_staffing)
    new_hires = gp.quicksum(n.values())
    # A--B November 25: tie only the implemented action, with due
    # activations and sizes first, then greater fresh and late harvest.
    current = [w for w in windows if w.cutoff == t]
    ordered = [(b[w], 1) for w in current] + [(n[w], 1) for w in current]
    ordered += [(ops[t]["fresh"], -1), (ops[t]["late"], -1)]
    ordered += [(ops[t][f"{key}_{worker}"], 1)
                for worker in ("d", "f") for key in ("s", "h", "o", "z")]
    ordered += [(ops[t]["use"], 1)]
    model.update()
    coordinates = [(v, sign) for v, sign in ordered if v.UB > v.LB]
    return PlanningModel(
        model, ops, backlog, b, n, availability, outlays, profit,
        worker_weeks, new_hires, coordinates, state, inputs,
        tuple(scenario_profits),
    )


def _build_recourse(model, inputs, state, windows, b, n, forecast, suffix):
    """Build operating and cost constraints for one set of as-issued inputs."""
    t = state.week
    weeks = range(t, inputs.final_week + 1)
    ops, backlog, availability, outlays = {}, {}, {}, {}
    backlog[t - 1] = state.backlog  # eq:planned_initial_backlog: inherited input.
    for u in weeks:
        harvest = inputs.in_harvest(u)
        f = state.observed.ripe if u == t else forecast[u]
        if not harvest:
            f = 0.0
        a_d = inputs.domestic_plan_input(state.observed, u)
        a_f = guest_available(state.orders, u) + gp.quicksum(
            n[w] for w in windows if w.start <= u <= w.end
        )
        availability[u] = a_f
        v = {}
        v["fresh"] = model.addVar(ub=f if harvest else 0, name=f"q_fresh_{u}{suffix}")
        v["late"] = model.addVar(ub=GRB.INFINITY if harvest else 0, name=f"q_late_{u}{suffix}")
        # eq:plandomains: CURRENT integer schedules, FUTURE continuous schedules.
        schedule_type = GRB.INTEGER if u == t else GRB.CONTINUOUS
        for worker in ("d", "f"):
            bound = a_d if worker == "d" else GRB.INFINITY
            v[f"s_{worker}"] = model.addVar(
                vtype=schedule_type, ub=bound if harvest else 0, name=f"s_{worker}_{u}{suffix}"
            )
            for kind in ("h", "o", "z"):
                v[f"{kind}_{worker}"] = model.addVar(
                    ub=GRB.INFINITY if harvest else 0, name=f"{kind}_{worker}_{u}{suffix}"
                )
        v["use"] = model.addVar(
            vtype=GRB.BINARY, ub=1 if harvest else 0, name=f"u_f_{u}{suffix}"
        )
        ops[u] = v
        backlog[u] = model.addVar(
            ub=0 if u < inputs.harvest_start else GRB.INFINITY, name=f"B_{u}{suffix}"
        )
        if harvest:
            # eq:planbalance/planbounds: fresh and backlog sources stay separate.
            model.addConstr(
                backlog[u] == backlog[u - 1] + f - v["fresh"] - v["late"],
                name=f"balance_{u}{suffix}",
            )
            model.addConstr(v["late"] <= backlog[u - 1], name=f"late_source_{u}{suffix}")
            model.addConstr(
                v["fresh"] + v["late"] == inputs.productivity * (v["z_d"] + v["z_f"]),
                name=f"capacity_{u}{suffix}",
            )
            model.addConstr(v["s_f"] <= a_f, name=f"guest_schedule_{u}{suffix}")
            for worker in ("d", "f"):
                model.addConstr(
                    v[f"h_{worker}"] <= inputs.regular_hours * v[f"s_{worker}"],
                    name=f"regular_{worker}_{u}{suffix}",
                )
                model.addConstr(
                    v[f"o_{worker}"] <= inputs.overtime_hours * v[f"s_{worker}"],
                    name=f"overtime_{worker}_{u}{suffix}",
                )
                model.addConstr(
                    v[f"z_{worker}"] <= v[f"h_{worker}"] + v[f"o_{worker}"],
                    name=f"productive_{worker}_{u}{suffix}",
                )
            # eq:planpriority1/2: productive guest work triggers domestic priority.
            model.addConstr(
                v["z_f"] <= inputs.guest_hour_bound * v["use"], name=f"guest_use_{u}{suffix}"
            )
            model.addConstr(
                v["s_d"] >= a_d * v["use"], name=f"domestic_schedule_priority_{u}{suffix}"
            )
            model.addConstr(
                v["z_d"] >= inputs.regular_hours * a_d * v["use"],
                name=f"domestic_productive_priority_{u}{suffix}",
            )
        elif u > inputs.harvest_end:
            model.addConstr(
                backlog[u] == backlog[u - 1], name=f"postharvest_backlog_{u}{suffix}"
            )
        # eq:planoutlay: order charges at cutoff; support for ALL active workers.
        wages = inputs.wage * (
            v["h_d"] + v["h_f"] + inputs.overtime_multiplier * (v["o_d"] + v["o_f"])
        )
        batch_charges = inputs.batch_cost * gp.quicksum(
            b[w] for w in windows if w.cutoff == u
        )
        worker_charges = inputs.worker_hiring_cost * gp.quicksum(
            n[w] for w in windows if w.cutoff == u
        )
        outlays[u] = wages + inputs.support_cost * a_f + batch_charges + worker_charges
    if state.allowance is not None:
        model.addConstr(
            gp.quicksum(outlays.values()) <= state.allowance, name=f"remaining_allowance{suffix}"
        )
    profit = gp.quicksum(
        inputs.price_fresh * v["fresh"] + inputs.price_late * v["late"] - outlays[u]
        for u, v in ops.items()
    )
    if t <= inputs.harvest_end:
        profit -= inputs.terminal_loss * backlog[inputs.harvest_end]
    worker_weeks = gp.quicksum(v["s_d"] + v["s_f"] for v in ops.values())
    return ops, backlog, availability, outlays, profit, worker_weeks
