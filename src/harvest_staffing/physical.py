"""Policy-independent physical accounting (A.4--A.5).

The action checker lives separately in validation.py. These functions do not
optimize, draw random numbers, or read a policy/forecast object.
"""

from dataclasses import dataclass
from .domain import Action, ModelInputs, State
from .regimes import guest_available


@dataclass(frozen=True)
class Transition:
    backlog: float
    allowance: float | None
    orders: tuple
    contribution: float
    outlay: float
    wages: float
    support: float
    hiring: float
    revenue: float
    terminal_charge: float


def apply_action(inputs: ModelInputs, state: State, action: Action):
    # Current orders cannot provide capacity now because lead time is positive.
    available = guest_available(state.orders, state.week)
    wages = inputs.wage * (
        sum(action.regular) + inputs.overtime_multiplier * sum(action.overtime)
    )
    support = inputs.support_cost * available
    hiring = inputs.batch_cost * len(action.orders) + inputs.worker_hiring_cost * sum(
        o.workers for o in action.orders
    )
    outlay = wages + support + hiring  # eq:outlay; each hiring charge enters once.
    backlog = state.backlog
    if inputs.in_harvest(state.week):
        backlog += state.observed.ripe - action.fresh - action.late
    # After harvest, backlog carries unchanged and its loss is not charged again.
    loss = inputs.terminal_loss * backlog if state.week == inputs.harvest_end else 0.0
    revenue = inputs.price_fresh * action.fresh + inputs.price_late * action.late
    allowance = None if state.allowance is None else state.allowance - outlay
    return Transition(
        backlog,
        allowance,
        state.orders + action.orders,
        revenue - outlay - loss,
        outlay,
        wages,
        support,
        hiring,
        revenue,
        loss,
    )
