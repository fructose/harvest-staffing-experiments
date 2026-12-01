"""Finite-scenario protection with shared hiring and current operations."""

from .lookahead import LookaheadPolicy


def concentrate(values, targets, peak, fraction):
    """Move a fraction of the nonpeak volume to one target week."""
    changed = list(values)
    for target in targets:
        if target != peak:
            moved = fraction * changed[target]
            changed[target] -= moved
            changed[peak] += moved
    return tuple(changed)


class RobustPolicy(LookaheadPolicy):
    name = "rolling_maximin_ripening"

    def __init__(self, inputs, regime, settings, env, *,
                 stress_levels=(0.25, 0.40), window_filter=None):
        super().__init__(inputs, regime, settings, env, window_filter=window_filter)
        if any(not 0 < level <= 1 for level in stress_levels):
            raise ValueError("Additional planning stress levels must be in (0, 1]")
        self.stress_levels = tuple(stress_levels)

    def alternative_forecasts(self, state):
        targets = range(max(state.week + 1, self.inputs.harvest_start),
                        self.inputs.harvest_end + 1)
        if len(targets) < 2:
            return ()
        nominal = state.observed.forecasts
        peak = max(targets, key=lambda u: nominal[u])
        alternatives = (
            concentrate(nominal, targets, peak, level) for level in self.stress_levels
        )
        return tuple(dict.fromkeys(path for path in alternatives if path != nominal))
