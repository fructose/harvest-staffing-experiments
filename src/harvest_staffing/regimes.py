"""Finite window catalogs and regime rules (A.3; eq:windows, tab:regimes)."""

from dataclasses import dataclass
from enum import Enum
from .domain import ModelInputs


class Regime(str, Enum):
    BENCHMARK = "Benchmark"
    STARTS = "Adaptive Batch Starts"
    DURATION = "Adaptive Batch Starts + Duration"
    COUNT = "Adaptive Batch Starts + Count"
    FULL = "Fully Adaptive"


@dataclass(frozen=True, order=True)
class Window:
    label: int
    start: int
    end: int
    cutoff: int


def catalog(inputs: ModelInputs, regime: Regime):
    """Return windows sorted by (label,start,end) and required label IDs.

    A candidate is a label, not a preassigned cutoff. The selected start
    determines cutoff=start-lead, including in the adaptive regimes.
    """
    regime = Regime(regime)
    required = {c.label for c in inputs.candidates if c.benchmark_start is not None}
    optional = regime in (Regime.COUNT, Regime.FULL)
    windows = []
    for c in inputs.candidates:
        if not optional and c.label not in required:
            continue
        for start in range(inputs.harvest_start, inputs.harvest_end + 1):
            cutoff = start - inputs.lead_time
            if not 1 <= cutoff <= inputs.final_week:
                continue
            for duration in range(inputs.min_duration, inputs.max_duration + 1):
                end = start + duration - 1
                if end > inputs.harvest_end:
                    continue
                if regime is Regime.BENCHMARK and (
                    start != c.benchmark_start or duration != c.reference_duration
                ):
                    continue
                if (
                    regime in (Regime.STARTS, Regime.COUNT)
                    and duration != c.reference_duration
                ):
                    continue
                windows.append(Window(c.label, start, end, cutoff))
    required = set() if optional else required
    if any(not any(w.label == k for w in windows) for k in required):
        raise ValueError("Required candidate has no admissible window")
    return tuple(windows), frozenset(required)


def guest_available(orders, week):
    return sum(o.workers for o in orders if o.start <= week <= o.end)
