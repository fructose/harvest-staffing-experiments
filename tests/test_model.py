"""Hand-calculated and adversarial checks, independent of saved old results."""

from dataclasses import replace
import time
import gurobipy as gp
import numpy as np
import pytest
from model.domain import (
    Action,
    Candidate,
    ModelInputs,
    Observation,
    Order,
    SolverSettings,
    State,
)
from model.information.paths import SeasonPath, quantile_path, bootstrap_path
from model.information.forecasts import synthetic_quantiles, QuantileModel
from model.information.seeds import rng
from model.policies.lookahead import LookaheadPolicy
from model.regimes import Regime, catalog
from model.simulator import simulate
from model.validation import check_action
from model.physical import apply_action
from model.evaluation import cvar, paired
from model.optimization.model import build_model
from model.optimization.selection import select_plan


@pytest.fixture
def inputs():
    return ModelInputs(
        4,
        3,
        4,
        1,
        1,
        2,
        4,
        (Candidate(1, 2, 3),),
        1,
        1,
        10,
        8,
        1,
        4,
        0,
        1,
        0,
        0,
        1,
        allowance=1000,
    )


@pytest.fixture
def env():
    with gp.Env(empty=True) as environment:
        environment.setParam("OutputFlag", 0)
        environment.start()
        yield environment


def known_path(inputs, volume=8):
    initial = tuple(
        volume if inputs.in_harvest(u) else 0 for u in range(inputs.final_week + 1)
    )
    observations = tuple(
        Observation(
            t,
            volume if inputs.in_harvest(t) else 0,
            inputs.domestic_initial,
            tuple(initial[u] if u > t else 0 for u in range(inputs.final_week + 1)),
            (0.0,),
            tuple(0.0 for _ in initial),
        )
        for t in range(1, inputs.final_week + 1)
    )
    return SeasonPath(
        0, "hand", observations, initial, tuple(0.0 for _ in initial), "hand_case", {}
    )


def test_hand_calculated_complete_season(inputs, env):
    policy = LookaheadPolicy(inputs, Regime.BENCHMARK, SolverSettings(), env)
    result = simulate(inputs, Regime.BENCHMARK, policy, known_path(inputs))
    o = result["outcome"]
    assert o["completed"], result["failures"]
    # 16 fresh * 10, less 16 productive paid hours and one worker hiring charge.
    assert o["profit"] == pytest.approx(143, abs=1e-3)
    assert o["guest_hires"] == 1
    assert o["worker_weeks"] == 4
    assert o["hierarchy_incomplete_calls"] == 0
    assert len(result["trace"][0]["action"]["orders"]) == 0
    assert result["trace"][1]["action"]["orders"][0]["cutoff"] == 2
    assert result["trace"][1]["guest_available"] == 0
    assert result["trace"][2]["guest_available"] == 1


@pytest.mark.parametrize("regime", list(Regime))
def test_zero_crop_required_vs_optional(inputs, env, regime):
    result = simulate(
        inputs,
        regime,
        LookaheadPolicy(inputs, regime, SolverSettings(), env),
        known_path(inputs, 0),
    )
    assert result["outcome"]["completed"], result["failures"]
    assert result["outcome"]["guest_hires"] == (
        0 if regime in (Regime.COUNT, Regime.FULL) else 1
    )
    assert result["outcome"]["fresh"] == 0


def test_zero_allowance_required_is_failure(inputs, env):
    p = replace(inputs, allowance=0)
    result = simulate(
        p,
        Regime.BENCHMARK,
        LookaheadPolicy(p, Regime.BENCHMARK, SolverSettings(), env),
        known_path(p),
    )
    assert not result["outcome"]["completed"]
    assert result["outcome"]["profit"] is None
    assert result["failures"][0]["check"] == "policy_no_action"
    from model.evaluation import summarize

    s = summarize([result["outcome"]], {"profit_min": 0, "fresh_fraction_min": 0.95})
    assert (
        s["profit_target_success"] == 0
        and s["fresh_target_success_nonzero_volume"] == 0
    )
    assert not s["unconditional_profit_available"]


def test_integer_current_relaxed_future(inputs, env):
    path = known_path(inputs)
    state = State(
        3,
        0,
        1000,
        (),
        path.observations[2],
        path.observations[:3],
        path.initial_forecasts,
        path.initial_revisions,
    )
    p = build_model(inputs, state, Regime.FULL, env)
    assert p.operations[3]["s_d"].VType == "I"
    assert p.operations[4]["s_d"].VType == "C"
    assert all(v.VType == "I" for v in p.size.values())
    p.model.dispose()


def test_cutoff_selection_and_single_window(inputs):
    windows, required = catalog(inputs, Regime.DURATION)
    assert required == {1}
    assert all(w.cutoff == w.start - inputs.lead_time for w in windows)
    assert len({w.end for w in windows if w.cutoff == 2}) == 2
    path = known_path(inputs)
    state = State(
        2,
        0,
        1000,
        (),
        path.observations[1],
        path.observations[:2],
        path.initial_forecasts,
        path.initial_revisions,
    )
    a = Action(orders=(Order(1, 2, 3, 3, 1), Order(1, 2, 3, 4, 1)))
    assert any(
        e["check"].startswith("unique_label")
        for e in check_action(inputs, Regime.DURATION, state, a)
    )


def test_priority_productive_not_scheduled(inputs):
    p = replace(inputs, initial_orders=(Order(10, 0, 3, 4, 1, 3),), support_cost=2)
    obs = Observation(3, 2, 1, (0, 0, 0, 0, 0))
    s = State(3, 0, 1000, p.initial_orders, obs, (obs,), (0,) * 5, (0,) * 5)
    idle_guest = Action(2, 0, (1, 1), (2, 0), (0, 0), (2, 0), 0)
    assert not check_action(p, Regime.FULL, s, idle_guest)
    illegal = replace(idle_guest, productive=(1, 1), regular=(1, 1), guest_use=1)
    assert any(
        e["check"] == "domestic_productive_priority"
        for e in check_action(p, Regime.FULL, s, illegal)
    )
    assert apply_action(p, s, idle_guest).support == 2


def test_terminal_charge_once(inputs):
    p = replace(inputs, final_week=5, terminal_loss=3)
    obs = Observation(4, 2, 0, (0,) * 6)
    s = State(4, 1, 1000, (), obs, (obs,), (0,) * 6, (0,) * 6)
    close = apply_action(p, s, Action())
    assert close.terminal_charge == 9
    after = apply_action(
        p,
        replace(s, week=5, backlog=3, observed=replace(obs, week=5, ripe=0)),
        Action(),
    )
    assert after.terminal_charge == 0 and after.backlog == 3


def test_stable_independent_named_streams():
    assert np.array_equal(
        rng(1, "test", 7, "weather").random(10), rng(1, "test", 7, "weather").random(10)
    )
    assert not np.array_equal(
        rng(1, "test", 7, "weather").random(10), rng(1, "test", 8, "weather").random(10)
    )


def test_quantile_path_and_replay(inputs):
    weather = np.zeros((2, 5, 1))
    q = synthetic_quantiles(4)
    a = quantile_path(inputs, q, (0, 0, 0, 8, 8), weather, 17, "test", 3)
    b = quantile_path(inputs, q, (0, 0, 0, 8, 8), weather, 17, "test", 3)
    assert a.content_hash == b.content_hash
    replay = bootstrap_path(inputs, [a], 17, "test", 9)
    assert [o.ripe for o in replay.observations] == [o.ripe for o in a.observations]
    assert replay.initial_forecasts == a.initial_forecasts


def test_cvar_ties_and_fractional_tail():
    assert cvar([1, 1, 1, 10], 0.5) == pytest.approx(5.5)
    assert cvar([1, 2, 3], 0.5) == pytest.approx(8 / 3)


def test_timeout_without_incumbent(inputs, env):
    path = known_path(inputs)
    state = State(
        1,
        0,
        1000,
        (),
        path.observations[0],
        path.observations[:1],
        path.initial_forecasts,
        path.initial_revisions,
    )
    p = build_model(inputs, state, Regime.FULL, env)
    vector, diag, records = select_plan(
        p, SolverSettings(weekly_time_limit=1e-9), time.perf_counter() - 1
    )
    assert vector is None and diag["hierarchy_complete"] is False
    p.model.dispose()


def test_future_information_does_not_change_first_action(inputs, env):
    original = known_path(inputs)
    altered = replace(
        original,
        observations=original.observations[:2]
        + tuple(replace(o, ripe=100) for o in original.observations[2:]),
    )
    # Compare at the actual week-2 hiring cutoff, when an order must be made.
    # The old week-1 check had no eligible orders or harvest and was too weak.
    for path in (original, altered):
        obs = path.observations[1]
        state = State(
            2,
            0,
            1000,
            (),
            obs,
            path.observations[:2],
            path.initial_forecasts,
            path.initial_revisions,
        )
        decision = LookaheadPolicy(
            inputs, Regime.BENCHMARK, SolverSettings(), env
        ).decide(state)
        assert decision.action is not None
        assert len(decision.action.orders) == 1
        assert decision.action.orders[0].workers == 1
        if path is original:
            first = decision.action
        else:
            assert decision.action == first


@pytest.mark.parametrize("with_incumbent", [True, False])
def test_secondary_timeout_preserves_profit_and_stops(inputs, env, with_incumbent):
    path = known_path(inputs)
    state = State(
        1,
        0,
        1000,
        (),
        path.observations[0],
        path.observations[:1],
        path.initial_forecasts,
        path.initial_revisions,
    )
    plan = build_model(inputs, state, Regime.BENCHMARK, env)
    actual = plan.model

    class InterruptedSecondPass:
        def __init__(self):
            self.calls = 0

        def __getattr__(self, name):
            if name == "Status" and self.calls >= 2:
                return gp.GRB.TIME_LIMIT
            if name == "SolCount" and self.calls >= 2 and not with_incumbent:
                return 0
            return getattr(actual, name)

        def optimize(self):
            actual.optimize()
            self.calls += 1

    proxy = InterruptedSecondPass()
    plan.model = proxy
    vector, diag, records = select_plan(plan, SolverSettings(), time.perf_counter())
    assert vector is not None
    assert diag["last_certified_pass"] == 1
    assert not diag["hierarchy_complete"]
    assert len(records) == 2 and proxy.calls == 2
    from model.optimization.selection import value, feasibility

    assert (
        value(plan.profit, vector)
        >= -records[0]["min_objective"] - SolverSettings().profit_protection - 1e-6
    )
    assert feasibility(actual, vector, 1e-5)[0]
    actual.dispose()


def test_retention_boundaries_and_total_loss(inputs):
    p = replace(inputs, retention=0, final_week=5)
    q = synthetic_quantiles(5)
    path = quantile_path(p, q, (0, 0, 0, 8, 8, 0), np.zeros((1, 6, 1)), 4, "test", 0)
    assert [o.domestic for o in path.observations] == [1, 1, 1, 0, 0]


def test_quantile_rearrangement_and_endpoint_rules():
    q = QuantileModel((0.1, 0.5, 0.9), (((3.0,), (1.0,), (2.0,)),), "test")
    assert q.draw(0, (1,), 0) == 1
    assert q.draw(0, (1,), 1) == 3
    assert q.draw(0, (1,), 0.5) == 2


def test_fit_quantiles_exact_linear_response():
    from model.information.forecasts import fit_quantiles

    x = np.column_stack((np.ones(25), np.arange(25)))
    y = 2 + 3 * x[:, 1]
    model = fit_quantiles({0: (x, y)}, (0.1, 0.5, 0.9), 0)
    assert model.draw(0, (1, 4), 0.5) == pytest.approx(14)
    with pytest.raises(ValueError):
        fit_quantiles({0: (np.ones((25, 2)), y)}, (0.1, 0.5, 0.9), 0)


def test_hiring_charge_once_and_support_unscheduled(inputs):
    p = replace(inputs, support_cost=2, batch_cost=3, worker_hiring_cost=5)
    obs = Observation(2, 0, 1, (0, 0, 0, 8, 8))
    s = State(2, 0, 1000, (), obs, (obs,), (0, 0, 0, 8, 8), (0,) * 5)
    order = Order(1, 2, 3, 4, 2)
    finalized = apply_action(p, s, Action(orders=(order,)))
    assert finalized.hiring == 13 and finalized.support == 0
    later = apply_action(
        p,
        replace(s, week=3, orders=(order,), observed=replace(obs, week=3, ripe=0)),
        Action(),
    )
    assert later.hiring == 0 and later.support == 4


def test_fractional_tree_units(inputs, env):
    result = simulate(
        inputs,
        Regime.FULL,
        LookaheadPolicy(inputs, Regime.FULL, SolverSettings(), env),
        known_path(inputs, 2.5),
    )
    assert result["outcome"]["completed"]
    assert result["outcome"]["fresh"] == pytest.approx(5, abs=1e-3)


def test_runner_checkpoint_resume_and_provenance(inputs, tmp_path, monkeypatch):
    import json
    from dataclasses import asdict
    from hashlib import sha256
    from model import experiments

    monkeypatch.setattr(experiments, "ROOT", tmp_path)
    (tmp_path / "docs").mkdir()
    source = b"current appendix snapshot\n"
    (tmp_path / "docs/Appendix.tex").write_bytes(source)
    (tmp_path / "docs/Appendix_A_B_Review.tex").write_bytes(b"earlier reviewed snapshot\n")
    config = {
        "experiment_id": "test",
        "stage": "validation",
        "policy": "weekly_deterministic_lookahead",
        "regime": "Benchmark",
        "n_paths": 2,
        "split": "test",
        "master_seed": 17,
        "inputs": asdict(inputs),
        "solver": asdict(SolverSettings()),
        "generator": {
            "method": "conditional_quantile",
            "revision_scale": 0.1,
            "peaks": [
                {"first": 3, "last": 4, "center": 3.5, "width": 0.5, "volume": 16}
            ],
        },
    }
    filename = tmp_path / "config.json"
    filename.write_text(json.dumps(config))
    first = experiments.run(filename, tracking="disabled")
    saved_config = json.loads((first / "config.json").read_text())
    assert saved_config["model_sha256"] == sha256(source).hexdigest()
    assert (first / "model_snapshot.tex").read_bytes() == source
    original = [f.read_bytes() for f in sorted((first / "paths").glob("*.gz"))]
    second = experiments.run(filename, tracking="disabled")
    assert first == second
    assert original == [f.read_bytes() for f in sorted((second / "paths").glob("*.gz"))]
    done = json.loads((second / "completion.json").read_text())
    assert done["accounted_paths"] == 2 and done["all_ids_unique"]


def test_initial_revisions_and_hidden_bootstrap_records(inputs):
    from model.validation import check_path

    p = quantile_path(
        inputs,
        synthetic_quantiles(4),
        [0, 0, 0, 8, 8],
        np.zeros((1, 5, 1)),
        2,
        "test",
        0,
        initial_revisions=[0, 0, 0, 1, 2],
    )
    assert p.observations[0].lagged_revisions[3:] == (1, 2)
    assert not check_path(inputs, p)
    with pytest.raises(ValueError):
        quantile_path(
            inputs,
            synthetic_quantiles(4),
            [0, 0, 0, 8, 8],
            np.zeros((1, 5, 1)),
            2,
            "test",
            0,
            initial_revisions=[0, 0, 0, 9, 0],
        )


def test_fixed_volume_shift_and_release_timing(inputs):
    from model.information.paths import timing_shift
    from model.validation import check_path

    # H=2..5; one ripe pulse in week 3 fits both one-week shifts.
    p = replace(inputs, final_week=5, harvest_start=2, harvest_end=5)
    initial = (0, 0, 0, 8, 0, 0)
    observations = tuple(
        Observation(
            t,
            8 if t == 3 else 0,
            1,
            tuple(initial[u] if u > t else 0 for u in range(6)),
            (0,),
            tuple(0 for _ in range(6)),
        )
        for t in range(1, 6)
    )
    path = SeasonPath(0, "stress", observations, initial, (0,) * 6, "controlled", {})
    shifted = timing_shift(p, path, 1, reveal_week=2)
    assert sum(o.ripe for o in shifted.observations) == 8
    assert shifted.observations[0].forecasts == path.observations[0].forecasts
    assert shifted.observations[1].forecasts[4] == 8
    assert shifted.observations[3].ripe == 8
    assert not check_path(p, shifted)
    with pytest.raises(ValueError):
        timing_shift(replace(p, harvest_end=3), path, 1, reveal_week=2)


def test_invalid_binding_history_is_rejected(inputs, env):
    path = known_path(inputs)
    state = State(
        3,
        0,
        1000,
        (Order(1, 3, 3, 4, 1),),
        path.observations[2],
        path.observations[:3],
        path.initial_forecasts,
        path.initial_revisions,
    )
    with pytest.raises(ValueError):
        build_model(inputs, state, Regime.FULL, env)
