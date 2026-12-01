"""Independent physical residual checks; does not import the MILP builder."""

import math
from .regimes import catalog, guest_available


def valid_domestic_forecasts(inputs, obs):
    values = obs.domestic_forecasts
    return not values or (
        len(values) == inputs.final_week + 1 and all(
            math.isfinite(value) and value >= 0
            and (value == 0 or (target > obs.week and inputs.in_harvest(target)))
            for target, value in enumerate(values)
        )
    )


def validate_state(inputs, regime, state):
    """Reject malformed public states and invalid binding commitments."""
    obs = state.observed
    if not 1 <= state.week <= inputs.final_week or obs.week != state.week:
        raise ValueError("State/observation calendar mismatch")
    if not math.isfinite(state.backlog) or state.backlog < -1e-8:
        raise ValueError("Invalid opening backlog")
    if state.allowance is not None and (
        not math.isfinite(state.allowance) or state.allowance < -1e-5
    ):
        raise ValueError("Invalid opening allowance")
    if (
        type(obs.domestic) is not int
        or obs.domestic < 0
        or not math.isfinite(obs.ripe)
        or obs.ripe < 0
    ):
        raise ValueError("Invalid observed ripe trees or domestic availability")
    if len(obs.forecasts) != inputs.final_week + 1 or any(
        not math.isfinite(f) or f < 0 for f in obs.forecasts
    ):
        raise ValueError("Invalid forecast shape or support")
    if not valid_domestic_forecasts(inputs, obs):
        raise ValueError("Invalid as-issued domestic forecast")
    windows, _ = catalog(inputs, regime)
    allowed = {(w.label, w.cutoff, w.start, w.end) for w in windows}
    initial = {o.label: o for o in inputs.initial_orders}
    seen = set()
    for order in state.orders:
        if (
            order.label in seen
            or order.cutoff >= state.week
            or type(order.workers) is not int
            or not 1 <= order.workers <= inputs.batch_cap
        ):
            raise ValueError("Invalid finalized order label, timing or worker count")
        seen.add(order.label)
        if order.label in initial:
            if order != initial[order.label]:
                raise ValueError("Initially inherited order has been changed")
        elif (order.label, order.cutoff, order.start, order.end) not in allowed:
            raise ValueError("Finalized new order is inconsistent with regime windows")
    if not set(initial) <= seen:
        raise ValueError("Initially inherited order has been removed")


def check_action(inputs, regime, state, action, tolerance=1e-5):
    residuals = {}

    def upper(name, left, right):
        residuals[name] = max(0.0, float(left - right))

    def equal(name, left, right):
        residuals[name] = abs(float(left - right))

    quantities = [
        action.fresh,
        action.late,
        *action.schedules,
        *action.regular,
        *action.overtime,
        *action.productive,
        action.guest_use,
    ]
    if not all(math.isfinite(v) for v in quantities):
        return [
            {"check": "finite_action", "residual": math.inf, "tolerance": tolerance}
        ]
    for i, v in enumerate(quantities):
        upper(f"nonnegative_{i}", 0, v)
    for i, v in enumerate((*action.schedules, action.guest_use)):
        equal(f"integer_{i}", v, round(v))
    upper("binary_use", action.guest_use, 1)
    t, obs = state.week, state.observed
    if inputs.in_harvest(t):
        upper("fresh_source", action.fresh, obs.ripe)
        upper("late_source", action.late, state.backlog)
        upper("domestic_schedule", action.schedules[0], obs.domestic)
        upper("guest_schedule", action.schedules[1], guest_available(state.orders, t))
        equal(
            "harvest_productivity",
            action.fresh + action.late,
            inputs.productivity * sum(action.productive),
        )
        for k in range(2):
            upper(
                f"regular_limit_{k}",
                action.regular[k],
                inputs.regular_hours * action.schedules[k],
            )
            upper(
                f"overtime_limit_{k}",
                action.overtime[k],
                inputs.overtime_hours * action.schedules[k],
            )
            upper(
                f"paid_productive_{k}",
                action.productive[k],
                action.regular[k] + action.overtime[k],
            )
        upper(
            "guest_use_trigger",
            action.productive[1],
            inputs.guest_hour_bound * action.guest_use,
        )
        upper(
            "domestic_schedule_priority",
            obs.domestic * action.guest_use,
            action.schedules[0],
        )
        upper(
            "domestic_productive_priority",
            inputs.regular_hours * obs.domestic * action.guest_use,
            action.productive[0],
        )
    else:
        for i, v in enumerate(quantities):
            equal(f"outside_harvest_zero_{i}", v, 0)
        if t < inputs.harvest_start:
            equal("preharvest_backlog", state.backlog, 0)
    windows, required = catalog(inputs, regime)
    allowed = {(w.label, w.cutoff, w.start, w.end) for w in windows}
    finalized = {o.label for o in state.orders}
    new_labels = set()
    for order in action.orders:
        key = (order.label, order.cutoff, order.start, order.end)
        residuals[f"window_{order.label}"] = 0 if key in allowed else 1
        residuals[f"unique_label_{order.label}"] = (
            0 if order.label not in finalized | new_labels else 1
        )
        new_labels.add(order.label)
        equal(f"current_cutoff_{order.label}", order.cutoff, t)
        equal(f"lead_time_{order.label}", order.start, t + inputs.lead_time)
        upper(f"size_lower_{order.label}", 1, order.workers)
        upper(f"size_upper_{order.label}", order.workers, inputs.batch_cap)
        equal(f"size_integer_{order.label}", order.workers, round(order.workers))
    minimum_required_cost = 0.0
    for label in sorted(required - finalized - new_labels):
        future_durations = [
            w.end - w.start + 1 for w in windows if w.label == label and w.cutoff > t
        ]
        if future_durations:
            minimum_required_cost += (
                inputs.batch_cost + inputs.worker_hiring_cost
                + inputs.support_cost * min(future_durations)
            )
        else:
            residuals[f"last_required_cutoff_{label}"] = 1
    # Independent arithmetic, rather than calling physical.apply_action.
    wages = inputs.wage * (
        sum(action.regular) + inputs.overtime_multiplier * sum(action.overtime)
    )
    support = inputs.support_cost * guest_available(state.orders, t)
    hiring = inputs.batch_cost * len(action.orders) + inputs.worker_hiring_cost * sum(
        o.workers for o in action.orders
    )
    if state.allowance is not None:
        upper("current_allowance", wages + support + hiring, state.allowance)
        reserve = sum(
            inputs.support_cost * o.workers * max(0, o.end - max(t + 1, o.start) + 1)
            for o in state.orders + action.orders
        )
        upper(
            "committed_support_reserve",
            wages + support + hiring + reserve,
            state.allowance,
        )
        upper(
            "required_order_reserve",
            wages + support + hiring + reserve + minimum_required_cost,
            state.allowance,
        )
    return [
        {"check": name, "residual": r, "tolerance": tolerance}
        for name, r in residuals.items()
        if r > tolerance
    ]


def check_path(inputs, path):
    errors = []
    if len(path.observations) != inputs.final_week:
        return ["path_length"]
    count = inputs.final_week + 1
    if len(path.initial_forecasts) != count or len(path.initial_revisions) != count:
        return ["initial_forecast_shape"]
    previous_forecasts = path.initial_forecasts
    earlier_forecasts = tuple(
        f - d for f, d in zip(path.initial_forecasts, path.initial_revisions)
    )
    if any(
        not math.isfinite(v) or v < 0 for v in (*previous_forecasts, *earlier_forecasts)
    ):
        errors.append("initial_forecast_support")
    if any(
        previous_forecasts[u] != 0 or earlier_forecasts[u] != 0
        for u in range(count)
        if u == 0 or not inputs.in_harvest(u)
    ):
        errors.append("initial_forecast_domain")
    previous = inputs.domestic_initial
    for t, obs in enumerate(path.observations, 1):
        if obs.week != t or len(obs.forecasts) != inputs.final_week + 1:
            errors.append(f"calendar_or_forecast_shape:{t}")
            continue
        if (
            not math.isfinite(obs.ripe)
            or obs.ripe < 0
            or type(obs.domestic) is not int
            or not 0 <= obs.domestic <= previous
        ):
            errors.append(f"observations:{t}")
        if not inputs.in_harvest(t) and obs.ripe != 0:
            errors.append(f"ripe_outside_harvest:{t}")
        if (
            not inputs.harvest_start < t <= inputs.harvest_end
            and obs.domestic != previous
        ):
            errors.append(f"retention_boundary:{t}")
        for u, f in enumerate(obs.forecasts):
            if (
                not math.isfinite(f)
                or f < 0
                or ((u <= t or not inputs.in_harvest(u)) and f != 0)
            ):
                errors.append(f"forecast_domain:{t}:{u}")
        if len(obs.lagged_revisions) != count:
            errors.append(f"lagged_revision_shape:{t}")
        else:
            for u in range(t, inputs.harvest_end + 1):
                if (
                    inputs.in_harvest(u)
                    and abs(
                        obs.lagged_revisions[u]
                        - (previous_forecasts[u] - earlier_forecasts[u])
                    )
                    > 1e-7
                ):
                    errors.append(f"lagged_revision_identity:{t}:{u}")
        if not valid_domestic_forecasts(inputs, obs):
            errors.append(f"domestic_forecast_domain:{t}")
        if not all(math.isfinite(v) for v in obs.weather):
            errors.append(f"weather_support:{t}")
        earlier_forecasts, previous_forecasts = previous_forecasts, obs.forecasts
        previous = obs.domestic
    return errors
