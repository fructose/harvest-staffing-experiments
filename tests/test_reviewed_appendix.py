"""Regression cases for the reviewed A--B policy and protected extension."""

from dataclasses import replace
from itertools import product
import numpy as np
import pytest

from harvest_staffing_model.domain import Action, Candidate, Order, SolverSettings, State
from harvest_staffing_model.policies.fixed_window import inventory_order
from harvest_staffing_model.policies.lookahead import LookaheadPolicy
from harvest_staffing_model.policies.protective import RobustPolicy, concentrate
from harvest_staffing_model.policies.static_forecast import StaticForecastPolicy
from harvest_staffing_model.regimes import Regime
from harvest_staffing_model.simulator import simulate
from harvest_staffing_model.validation import check_action
from test_model_cases import explicit_season, small_inputs, solver_env


def state_at(path, index, backlog=0.0, allowance=None, orders=()):
    obs = path.observations[index]
    return State(obs.week, backlog, allowance, orders, obs, path.observations[:index+1],
                 path.initial_forecasts, path.initial_revisions)


def test_reviewed_tie_coordinates_use_due_orders_then_current_operations(small_inputs, solver_env):
    from harvest_staffing_model.optimization.model import build_model
    path = explicit_season(small_inputs, {3: 8, 4: 4})
    harvest = build_model(small_inputs, state_at(path, 2, orders=(
        Order(1, 2, 3, 4, 1),)),
        Regime.BENCHMARK, solver_env)
    with harvest.model:
        assert [(v.VarName, sign) for v, sign in harvest.coordinates[:2]] == [
            ("q_fresh_3", -1), ("q_late_3", -1)]
        assert all(v.VarName.endswith("_3") for v, _ in harvest.coordinates)
    due = build_model(small_inputs, state_at(path, 1), Regime.BENCHMARK, solver_env)
    with due.model:
        assert [(v.VarName, sign) for v, sign in due.coordinates] == [
            ("b_1_3_4", 1), ("n_1_3_4", 1)]


def test_forecast_revision_at_last_eligible_cutoff(small_inputs, solver_env):
    inputs = replace(small_inputs, final_week=6, harvest_end=6, domestic_initial=0,
                     candidates=(Candidate(1, 2, 3), Candidate(2, 2, 5)))
    actual = {3: 4, 4: 4, 5: 8, 6: 8}
    initial = dict.fromkeys(actual, 4)
    updated = explicit_season(inputs, actual, initial, releases={4: {5: 8, 6: 8}})
    late = explicit_season(inputs, actual, initial, releases={5: {6: 8}})
    counts = []
    for policy, path in ((LookaheadPolicy, updated), (StaticForecastPolicy, updated),
                         (LookaheadPolicy, late)):
        result = simulate(inputs, Regime.BENCHMARK,
                          policy(inputs, Regime.BENCHMARK, SolverSettings(), solver_env), path)
        assert result["outcome"]["completed"], result["failures"]
        counts.append([o["workers"] for r in result["trace"] for o in r["action"]["orders"]])
    assert counts == [[1, 2], [1, 1], [1, 1]]


def test_external_domestic_forecast_changes_due_order(small_inputs, solver_env):
    path = explicit_season(small_inputs, {3: 8, 4: 8})
    ordinary = state_at(path, 1)
    revised = replace(ordinary, observed=replace(ordinary.observed,
        domestic_forecasts=(0., 0., 0., 0., 0.)))
    policy = LookaheadPolicy(small_inputs, Regime.BENCHMARK, SolverSettings(), solver_env)
    assert policy.decide(ordinary).action.orders[0].workers == 1
    assert policy.decide(revised).action.orders[0].workers == 2


def test_reserve_rejects_spending_needed_for_required_future_order(small_inputs):
    inputs = replace(small_inputs, final_week=6, harvest_end=6,
                     candidates=(Candidate(2, 2, 5),),
                     allowance=5, batch_cost=2, worker_hiring_cost=1, support_cost=1)
    path = explicit_season(inputs, {3: 4})
    state = state_at(path, 2, allowance=5)
    wage_spending = Action(fresh=4, schedules=(1,0), regular=(4,0), productive=(4,0))
    errors = check_action(inputs, Regime.BENCHMARK, state, wage_spending)
    assert [(x["check"], x["residual"]) for x in errors] == [("required_order_reserve", 4.0)]
    assert not check_action(inputs, Regime.BENCHMARK, state, Action())


def test_required_last_cutoff_cannot_be_skipped(small_inputs):
    path = explicit_season(small_inputs, {3: 4})
    result = check_action(small_inputs, Regime.BENCHMARK, state_at(path, 1), Action())
    assert any(x["check"] == "last_required_cutoff_1" for x in result)


def test_nominal_robust_action_agrees_with_deterministic(small_inputs, solver_env):
    path = explicit_season(small_inputs, {3: 10, 4: 7})
    settings = SolverSettings()
    for regime in (Regime.BENCHMARK, Regime.FULL):
        p = LookaheadPolicy(small_inputs, regime, settings, solver_env)
        r = RobustPolicy(small_inputs, regime, settings, solver_env, stress_levels=())
        baseline = simulate(small_inputs, regime, p, path)
        robust = simulate(small_inputs, regime, r, path)
        assert baseline["outcome"]["completed"] and robust["outcome"]["completed"]
        assert [t["action"] for t in baseline["trace"]] == [t["action"] for t in robust["trace"]]


def test_robust_bound_matches_worst_of_separate_scenario_values(small_inputs, solver_env):
    inputs = replace(small_inputs, domestic_initial=0, allowance=100.)
    path = explicit_season(inputs, {3: 12, 4: 8})
    state = state_at(path, 1, allowance=100.)
    robust = RobustPolicy(inputs, Regime.BENCHMARK, SolverSettings(), solver_env)
    decision = robust.decide(state)
    assert decision.action is not None
    values = decision.diagnostics["scenario_forecast_contribution"]
    assert len(values) == 3
    assert decision.diagnostics["forecast_profit"] == pytest.approx(min(values), abs=2e-4)
    assert not check_action(inputs, Regime.BENCHMARK, state, decision.action)


def test_fixed_window_rule_against_exhaustive_enumeration():
    residual = np.array([[0, 1], [1, 3], [3, 0], [4, 5]], float)
    v = np.array([50, 75.])
    for unit, fixed in product((0, 20, 70, 120), (0, 30, 150)):
        expected = [float(np.mean(np.minimum(residual, n) @ v)) - unit*n - fixed*(n>0)
                    for n in range(6)]
        assert inventory_order(residual, v, unit, fixed, 5) == int(np.argmax(expected))


def test_compression_preserves_mass_and_gives_expected_peak():
    assert concentrate((0., 2., 4., 6.), range(1,4), 3, .5) == (0.,1.,2.,9.)


def test_no_capacity_means_no_activity_and_one_lost_crop_charge(small_inputs, solver_env):
    inputs = replace(small_inputs, final_week=5, domestic_initial=0,
                     candidates=(), terminal_loss=3)
    path = explicit_season(inputs, {3: 6, 4: 3})
    policy = LookaheadPolicy(inputs, Regime.FULL, SolverSettings(), solver_env)
    result = simulate(inputs, Regime.FULL, policy, path)
    assert result["outcome"]["completed"]
    assert result["outcome"]["fresh"] == result["outcome"]["late"] == 0
    assert [row["transition"]["terminal_charge"] for row in result["trace"]] == [0,0,0,27,0]
    assert result["outcome"]["terminal_backlog"] == 9


def test_adaptive_catalog_permits_benchmark_and_earlier_optional_windows(small_inputs):
    from harvest_staffing_model.regimes import catalog
    inputs = replace(small_inputs, harvest_start=2, min_duration=1,
                     lead_time=1, candidates=(Candidate(1, 2, 3),))
    benchmark, required = catalog(inputs, Regime.BENCHMARK)
    fully, optional = catalog(inputs, Regime.FULL)
    assert required == {1} and optional == set()
    assert set(benchmark) < set(fully)
    assert any(w.start==2 and w.cutoff==1 for w in fully)


def test_absent_gurobi_gap_metadata_is_diagnostic_only():
    from harvest_staffing_model.optimization.selection import numeric_attribute

    class OnNumericTermination:
        @property
        def MIPGap(self):
            raise AttributeError("Unable to retrieve attribute MIPGap")

    assert numeric_attribute(OnNumericTermination(), "MIPGap") is None
