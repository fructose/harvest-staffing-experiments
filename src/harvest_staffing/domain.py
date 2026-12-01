"""Typed inputs, observations and actions; no solver or simulator dependencies.

Immutable tuples keep future private paths out of policy state. Weeks are
one-based, and array index zero is a sentinel. Money and tree-equivalents are
continuous; all finalized hiring counts and current schedules are integers.
"""

from dataclasses import asdict, dataclass, field
import math


@dataclass(frozen=True)
class Candidate:
    label: int
    reference_duration: int
    benchmark_start: int | None = None


@dataclass(frozen=True, order=True)
class Order:
    label: int
    cutoff: int
    start: int
    end: int
    workers: int
    historical_lead: int | None = None


@dataclass(frozen=True)
class ModelInputs:
    final_week: int
    harvest_start: int
    harvest_end: int
    lead_time: int
    min_duration: int
    max_duration: int
    batch_cap: int
    candidates: tuple[Candidate, ...]
    domestic_initial: int
    retention: float
    price_fresh: float
    price_late: float
    wage: float
    regular_hours: float
    overtime_hours: float
    productivity: float
    support_cost: float
    batch_cost: float
    worker_hiring_cost: float
    overtime_multiplier: float = 1.5
    terminal_loss: float = 0.0
    allowance: float | None = None
    initial_orders: tuple[Order, ...] = ()
    provenance: str = "synthetic engineering inputs; not empirical calibration"

    def __post_init__(self):
        # Reject invalid exogenous inputs before constructing any model.
        integers = (
            self.final_week,
            self.harvest_start,
            self.harvest_end,
            self.lead_time,
            self.min_duration,
            self.max_duration,
            self.batch_cap,
            self.domestic_initial,
        )
        if any(type(v) is not int for v in integers):
            raise ValueError("Calendar, count and duration inputs must be integers")
        if not 1 <= self.harvest_start <= self.harvest_end <= self.final_week:
            raise ValueError("Invalid harvest calendar")
        if self.lead_time < 1 or not 1 <= self.min_duration <= self.max_duration:
            raise ValueError("Invalid positive lead time or duration range")
        if (
            self.batch_cap < 1
            or self.domestic_initial < 0
            or not 0 <= self.retention <= 1
        ):
            raise ValueError("Invalid worker cap, initial pool, or retention")
        costs = (
            self.price_fresh,
            self.price_late,
            self.wage,
            self.regular_hours,
            self.overtime_hours,
            self.support_cost,
            self.batch_cost,
            self.worker_hiring_cost,
            self.terminal_loss,
            self.overtime_multiplier,
        )
        if any(not math.isfinite(v) or v < 0 for v in costs):
            raise ValueError("Prices, costs and hours must be finite and nonnegative")
        if not math.isfinite(self.productivity) or self.productivity <= 0:
            raise ValueError("Productivity must be positive")
        if self.allowance is not None and (
            not math.isfinite(self.allowance) or self.allowance < 0
        ):
            raise ValueError("Allowance must be nonnegative or None for disabled")
        labels = [c.label for c in self.candidates]
        if labels != sorted(set(labels)):
            raise ValueError("Candidate labels must be unique and increasing")
        for c in self.candidates:
            if not self.min_duration <= c.reference_duration <= self.max_duration:
                raise ValueError("Candidate reference duration is outside limits")
            if c.benchmark_start is not None:
                if not (
                    self.harvest_start <= c.benchmark_start
                    and c.benchmark_start + c.reference_duration - 1 <= self.harvest_end
                    and 1 <= c.benchmark_start - self.lead_time <= self.final_week
                ):
                    raise ValueError(
                        "Benchmark window fails calendar/lead-time filters"
                    )
        seen = set(labels)
        for order in self.initial_orders:
            if order.label in seen:
                raise ValueError(
                    "Inherited labels must be unique and disjoint from candidates"
                )
            seen.add(order.label)
            lead = order.historical_lead
            if (
                lead is None
                or lead < 1
                or order.cutoff >= 1
                or order.start - order.cutoff != lead
                or not self.harvest_start
                <= order.start
                <= order.end
                <= self.harvest_end
                or not self.min_duration
                <= order.end - order.start + 1
                <= self.max_duration
                or not 1 <= order.workers <= self.batch_cap
            ):
                raise ValueError("Invalid inherited order or missing historical lead")

    def in_harvest(self, week):
        return self.harvest_start <= week <= self.harvest_end

    def domestic_plan_input(self, observation, target):
        """Use realized availability now and the as-issued forecast later."""
        if target == observation.week:
            return observation.domestic
        if observation.domestic_forecasts:
            return observation.domestic_forecasts[target]
        # The Appendix A retention mean is the baseline when a dated
        # external forecast is absent. Count only harvest transitions.
        steps = max(0, target - max(observation.week, self.harvest_start))
        return observation.domestic * self.retention ** steps

    @property
    def guest_hour_bound(self):
        # eq:hourbound includes ALL initially inherited workers plus the catalog cap.
        pool = (
            sum(o.workers for o in self.initial_orders)
            + len(self.candidates) * self.batch_cap
        )
        return (self.regular_hours + self.overtime_hours) * pool

    @classmethod
    def from_dict(cls, values):
        d = dict(values)
        d["candidates"] = tuple(Candidate(**c) for c in d["candidates"])
        d["initial_orders"] = tuple(Order(**o) for o in d.get("initial_orders", []))
        return cls(**d)


@dataclass(frozen=True)
class Observation:
    week: int
    ripe: float
    domestic: int
    forecasts: tuple[float, ...]
    weather: tuple[float, ...] = ()
    lagged_revisions: tuple[float, ...] = ()
    domestic_forecasts: tuple[float, ...] = ()


@dataclass(frozen=True)
class State:
    week: int
    backlog: float
    allowance: float | None
    orders: tuple[Order, ...]
    observed: Observation
    history: tuple[Observation, ...]
    initial_forecasts: tuple[float, ...]
    initial_revisions: tuple[float, ...]


@dataclass(frozen=True)
class Action:
    fresh: float = 0.0
    late: float = 0.0
    schedules: tuple[int, int] = (0, 0)  # domestic, guest
    regular: tuple[float, float] = (0.0, 0.0)
    overtime: tuple[float, float] = (0.0, 0.0)
    productive: tuple[float, float] = (0.0, 0.0)
    guest_use: int = 0
    orders: tuple[Order, ...] = ()


@dataclass(frozen=True)
class SolverSettings:
    weekly_time_limit: float = 30.0
    threads: int = 1
    seed: int = 20261123
    feasibility_tolerance: float = 1e-7
    integrality_tolerance: float = 1e-7
    profit_protection: float = 1e-4
    worker_week_protection: float = 1e-6
    continuous_protection: float = 1e-6
    validation_tolerance: float = 1e-5
    mip_gap: float = 0.0
    mip_gap_abs: float = 1e-8

    def __post_init__(self):
        if self.weekly_time_limit <= 0 or self.threads < 1:
            raise ValueError("Positive weekly time budget and thread count required")
        if any(
            v < 0
            for v in (
                self.profit_protection,
                self.worker_week_protection,
                self.continuous_protection,
                self.mip_gap,
                self.mip_gap_abs,
            )
        ):
            raise ValueError("Tolerances must be nonnegative")


@dataclass
class Decision:
    action: Action | None
    diagnostics: dict = field(default_factory=dict)
    passes: list[dict] = field(default_factory=list)
    plan: list[dict] = field(default_factory=list)


def encode(value):
    """JSON-friendly dataclass conversion used by records, never by the solver."""
    return asdict(value)
