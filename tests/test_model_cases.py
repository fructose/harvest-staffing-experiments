"""Small Gurobi cases whose answers can be calculated before solving.

Each case uses explicit named inputs and deterministic observations. Expected
results below are derived from those inputs, not copied from saved experiments.
"""

from dataclasses import replace
from itertools import product

import gurobipy as gp
import pytest

from harvest_staffing_model.domain import (
    Candidate,
    ModelInputs,
    Observation,
    Order,
    SolverSettings,
    State,
)
from harvest_staffing_model.information.paths import SeasonPath
from harvest_staffing_model.policies.lookahead import LookaheadPolicy
from harvest_staffing_model.regimes import Regime
from harvest_staffing_model.simulator import simulate
from harvest_staffing_model.optimization.model import build_model


@pytest.fixture
def small_inputs():
    return ModelInputs(
        final_week=4,
        harvest_start=3,
        harvest_end=4,
        lead_time=1,
        min_duration=1,
        max_duration=2,
        batch_cap=4,
        candidates=(Candidate(label=1, reference_duration=2, benchmark_start=3),),
        domestic_initial=1,
        retention=1.0,  # Limiting check: deterministic domestic availability.
        price_fresh=10.0,
        price_late=8.0,
        wage=1.0,
        regular_hours=4.0,
        overtime_hours=0.0,
        productivity=1.0,
        support_cost=0.0,
        batch_cost=0.0,
        worker_hiring_cost=1.0,
        terminal_loss=0.0,
        allowance=1000.0,
    )


@pytest.fixture
def solver_env():
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        yield env


def explicit_season(inputs, ripe_by_week, initial_by_target=None, releases=None):
    """Create as-issued forecasts, including consistent pre-season revisions.

    releases[issue_week] supplies target-specific updates. Current observations
    never enter forecasts before their declared release/realization week.
    """
    total = inputs.final_week
    initial_by_target = ripe_by_week if initial_by_target is None else initial_by_target
    initial = tuple(float(initial_by_target.get(u, 0)) for u in range(total + 1))
    latest = list(initial)
    previous = earlier = initial
    observations = []
    for t in range(1, total + 1):
        lagged = tuple(
            previous[u] - earlier[u] if u >= t and inputs.in_harvest(u) else 0.0
            for u in range(total + 1)
        )
        for target, forecast in (releases or {}).get(t, {}).items():
            if target <= t:
                raise ValueError("A forecast update must refer to a future target")
            latest[target] = forecast
        published = tuple(float(latest[u]) if u > t else 0.0 for u in range(total + 1))
        observations.append(
            Observation(
                t,
                float(ripe_by_week.get(t, 0)),
                inputs.domestic_initial,
                published,
                (0.0,),
                lagged,
            )
        )
        earlier, previous = previous, published
    return SeasonPath(
        0,
        "hand_check",
        tuple(observations),
        initial,
        (0.0,) * (total + 1),
        "explicit_hand_case",
        {},
    )


def solve_case(inputs, regime, path, env):
    result = simulate(
        inputs, regime, LookaheadPolicy(inputs, regime, SolverSettings(), env), path
    )
    assert result["outcome"]["completed"], result["failures"]
    assert result["outcome"]["hierarchy_incomplete_calls"] == 0
    return result


def test_benchmark_matches_independent_enumeration(small_inputs, solver_env):
    inputs = replace(
        small_inputs,
        final_week=6,
        harvest_end=6,
        max_duration=3,
        batch_cap=3,
        candidates=(Candidate(1, 3, 3), Candidate(2, 3, 4)),
        price_late=0.0,
        overtime_hours=1.0,
        support_cost=2.0,
        batch_cost=1.0,
        worker_hiring_cost=2.0,
        allowance=None,
    )
    ripe = {3: 6, 4: 12, 5: 12, 6: 11}

    # Positive margins justify fresh harvest even in overtime. Backlog has
    # zero value and no terminal charge, so each week's operating value is
    # independent once the two overlapping order sizes are fixed.
    def contribution(counts):
        first, second = counts
        guest_workers = (first, first + second, first + second, second)
        hiring = 2 + 2 * sum(counts)
        total = -hiring
        for crop, guests in zip(ripe.values(), guest_workers):
            workers = 1 + guests
            fresh = min(crop, 5 * workers)
            regular = min(fresh, 4 * workers)
            total += 10 * fresh - regular - 1.5 * (fresh - regular) - 2 * guests
        return total

    values = {counts: contribution(counts) for counts in product(range(1, 4), repeat=2)}
    best = max(values, key=values.get)
    assert best == (1, 2)
    assert values[best] == 343
    assert sum(value == values[best] for value in values.values()) == 1

    result = solve_case(
        inputs, Regime.BENCHMARK, explicit_season(inputs, ripe), solver_env
    )
    orders = [order for row in result["trace"] for order in row["action"]["orders"]]
    assert tuple((o["cutoff"], o["start"], o["end"], o["workers"]) for o in orders) == (
        (2, 3, 5, 1), (3, 4, 6, 2)
    )
    assert result["outcome"]["profit"] == pytest.approx(values[best], abs=1e-3)


def test_benchmark_uses_profitable_domestic_overtime(small_inputs, solver_env):
    inputs = replace(
        small_inputs,
        candidates=(Candidate(1, 1, 4),),
        overtime_hours=1.0,
    )
    result = solve_case(
        inputs, Regime.BENCHMARK, explicit_season(inputs, {3: 5}), solver_env
    )
    harvest = result["trace"][2]
    assert harvest["guest_available"] == 0
    assert harvest["action"]["regular"] == pytest.approx((4.0, 0.0), abs=1e-4)
    assert harvest["action"]["overtime"] == pytest.approx((1.0, 0.0), abs=1e-4)
    assert harvest["action"]["fresh"] == pytest.approx(5.0, abs=1e-4)
    # Five fresh units at 10, less four regular hours, one overtime hour
    # at 1.5, and one mandatory guest hire that begins in the following week.
    assert result["outcome"]["profit"] == pytest.approx(43.5, abs=1e-3)


def test_surplus_domestic_capacity_needs_no_optional_guest_order(
    small_inputs, solver_env
):
    inputs = replace(small_inputs, domestic_initial=4)
    result = solve_case(
        inputs, Regime.FULL, explicit_season(inputs, {3: 8, 4: 8}), solver_env
    )
    out = result["outcome"]
    # Revenue 16*10; wages 16*1; no guest-worker hiring or support.
    assert out["profit"] == pytest.approx(144, abs=1e-3)
    assert out["guest_hires"] == 0
    assert out["fresh"] == pytest.approx(16, abs=1e-3)
    assert out["worker_weeks"] == 4


def test_zero_domestic_pool_is_served_by_integer_guest_hires(small_inputs, solver_env):
    inputs = replace(small_inputs, domestic_initial=0)
    result = solve_case(
        inputs, Regime.BENCHMARK, explicit_season(inputs, {3: 8, 4: 8}), solver_env
    )
    out = result["outcome"]
    # Two guests supply 8 hours/week. Revenue 160, wages 16, hiring 2.
    assert out["guest_hires"] == 2
    assert out["profit"] == pytest.approx(142, abs=1e-3)
    assert all(row["action"]["schedules"][0] == 0 for row in result["trace"])


def test_new_order_cannot_harvest_before_its_arrival(small_inputs, solver_env):
    inputs = replace(
        small_inputs,
        final_week=5,
        harvest_end=5,
        domestic_initial=0,
        min_duration=2,
        max_duration=2,
        candidates=(Candidate(1, 2, 4),),
    )
    result = solve_case(
        inputs, Regime.BENCHMARK, explicit_season(inputs, {3: 8}), solver_env
    )
    week3, week4, week5 = result["trace"][2:5]
    assert week3["action"]["orders"][0]["cutoff"] == 3
    assert week3["guest_available"] == 0
    assert week3["action"]["fresh"] == 0
    assert week3["transition"]["backlog"] == pytest.approx(8)
    assert week4["guest_available"] == 1
    assert week4["action"]["late"] == pytest.approx(4, abs=1e-3)
    assert week5["action"]["late"] == pytest.approx(4, abs=1e-3)
    # All eight units earn late revenue: 8*8 - 8 paid hours - one hire = 55.
    assert result["outcome"]["profit"] == pytest.approx(55, abs=1e-3)


def test_unpicked_fresh_trees_become_next_weeks_late_harvest(small_inputs, solver_env):
    inputs = replace(small_inputs, worker_hiring_cost=100)
    result = solve_case(
        inputs, Regime.FULL, explicit_season(inputs, {3: 8}), solver_env
    )
    week3, week4 = result["trace"][2:4]
    assert result["outcome"]["guest_hires"] == 0
    assert week3["action"]["fresh"] == pytest.approx(4, abs=1e-3)
    assert week3["action"]["late"] == 0
    assert week3["transition"]["backlog"] == pytest.approx(4, abs=1e-3)
    assert week4["ripe"] == 0
    assert week4["action"]["late"] == pytest.approx(4, abs=1e-3)
    # Four fresh plus four late; eight hours of wages.
    assert result["outcome"]["profit"] == pytest.approx(4 * 10 + 4 * 8 - 8, abs=1e-3)


def test_one_allowance_is_carried_across_weeks_without_reset(small_inputs, solver_env):
    inputs = replace(small_inputs, worker_hiring_cost=100, allowance=6)
    result = solve_case(
        inputs, Regime.FULL, explicit_season(inputs, {3: 8}), solver_env
    )
    week3, week4 = result["trace"][2:4]
    # Six total wage units buy four fresh units, then only two late units.
    assert week3["transition"]["outlay"] == pytest.approx(4, abs=1e-3)
    assert week4["opening_allowance"] == pytest.approx(2, abs=1e-3)
    assert week4["action"]["late"] == pytest.approx(2, abs=1e-3)
    assert result["outcome"]["outlay"] == pytest.approx(6, abs=1e-3)
    assert result["outcome"]["terminal_backlog"] == pytest.approx(2, abs=1e-3)
    assert result["outcome"]["profit"] == pytest.approx(4 * 10 + 2 * 8 - 6, abs=1e-3)


def test_overlapping_binding_contracts_add_capacity_without_repeat_hiring_charges(
    small_inputs, solver_env
):
    inputs = replace(
        small_inputs,
        domestic_initial=0,
        candidates=(),
        support_cost=2,
        initial_orders=(Order(10, 0, 3, 4, 1, 3), Order(11, 0, 3, 4, 1, 3)),
    )
    result = solve_case(
        inputs, Regime.FULL, explicit_season(inputs, {3: 8, 4: 8}), solver_env
    )
    for row in result["trace"][2:4]:
        assert row["guest_available"] == 2
        assert row["transition"]["support"] == 4
        assert row["transition"]["hiring"] == 0
    assert result["outcome"]["guest_hires"] == 0
    # Revenue 160, wages 16, active-contract support 2 guests*2 weeks*2.
    assert result["outcome"]["profit"] == pytest.approx(136, abs=1e-3)


def test_two_cutoffs_allow_second_order_to_respond_but_keep_first_order_binding(
    small_inputs, solver_env
):
    inputs = replace(
        small_inputs,
        final_week=6,
        harvest_end=6,
        domestic_initial=0,
        min_duration=2,
        max_duration=2,
        candidates=(Candidate(1, 2, 3), Candidate(2, 2, 5)),
    )
    common_forecasts = {3: 4, 4: 4, 5: 4, 6: 4}
    low = explicit_season(inputs, common_forecasts)
    high = explicit_season(
        inputs,
        {3: 4, 4: 4, 5: 8, 6: 8},
        initial_by_target=common_forecasts,
        releases={3: {5: 8, 6: 8}},
    )
    results = [solve_case(inputs, Regime.BENCHMARK, p, solver_env) for p in (low, high)]
    orders = [
        [o for row in r["trace"] for o in row["action"]["orders"]] for r in results
    ]
    assert orders[0][0] == orders[1][0]
    assert orders[0][0]["cutoff"] == 2 and orders[0][0]["workers"] == 1
    assert orders[0][1]["cutoff"] == orders[1][1]["cutoff"] == 4
    assert orders[0][1]["workers"] == 1
    assert orders[1][1]["workers"] == 2
    for result in results:
        assert result["trace"][3]["binding_orders"][0]["workers"] == 1
    assert results[0]["outcome"]["profit"] == pytest.approx(142, abs=1e-3)
    assert results[1]["outcome"]["profit"] == pytest.approx(213, abs=1e-3)


@pytest.mark.parametrize(
    "violation",
    [
        "late_source",
        "guest_availability",
        "capacity",
        "overtime",
        "domestic_priority",
        "window_packing",
    ],
)
def test_gurobi_rejects_forced_illegal_operations(small_inputs, solver_env, violation):
    """Force a physically forbidden choice and ask Gurobi for feasibility only.

    These checks interrogate Gurobi's rows/bounds directly, independently of the
    separate action checker and of which action happens to maximize profit.
    """
    inputs = small_inputs
    if violation == "domestic_priority":
        inputs = replace(inputs, initial_orders=(Order(10, 0, 3, 4, 1, 3),))
    path = explicit_season(inputs, {3: 8, 4: 8})
    t = 2 if violation == "window_packing" else 3
    state = State(
        t,
        0,
        inputs.allowance,
        inputs.initial_orders,
        path.observations[t - 1],
        path.observations[:t],
        path.initial_forecasts,
        path.initial_revisions,
    )
    plan = build_model(inputs, state, Regime.FULL, solver_env)
    model = plan.model
    try:
        v = plan.operations[t]
        if violation == "late_source":
            model.addConstr(v["late"] == 1)  # Opening backlog is zero.
        elif violation == "guest_availability":
            model.addConstr(v["s_f"] == 1)  # No binding guest contract is active.
        elif violation == "capacity":
            model.addConstr(v["fresh"] == 1)
            model.addConstr(v["late"] == 0)
            model.addConstr(v["z_d"] == 0)
            model.addConstr(v["z_f"] == 0)
        elif violation == "overtime":
            model.addConstr(v["s_d"] == 1)
            model.addConstr(v["o_d"] == 1)  # Overtime limit is zero.
        elif violation == "domestic_priority":
            model.addConstr(v["z_f"] == 1)
            model.addConstr(v["z_d"] == 0)  # Available domestic regular capacity is 4.
        elif violation == "window_packing":
            same_cutoff = [w for w in plan.activation if w.cutoff == t]
            assert len(same_cutoff) == 2
            for window in same_cutoff:
                model.addConstr(plan.activation[window] == 1)
        model.Params.DualReductions = 0
        model.optimize()  # Zero objective: does ANY feasible plan exist?
        assert model.Status == gp.GRB.INFEASIBLE
    finally:
        model.dispose()
