"""Prespecified external season laws, with separate named random streams."""
from dataclasses import replace
import numpy as np

from harvest_staffing_model.domain import Observation
from harvest_staffing_model.information.paths import SeasonPath
from harvest_staffing_model.information.seeds import rng
from harvest_staffing_model.policies.protective import concentrate


def released_path(inputs, season, split, actual, initial, releases, domestic, description, details):
    """Create a public observation for each week without backfilling vintages."""
    size = inputs.final_week + 1
    previous = earlier = tuple(initial)
    observations = []
    for week in range(1, size):
        public = tuple(float(releases[week][target])
                       if target > week and inputs.in_harvest(target) else 0.0
                       for target in range(size))
        lag = tuple(previous[target] - earlier[target]
                    if target >= week and inputs.in_harvest(target) else 0.0
                    for target in range(size))
        observations.append(Observation(
            week, float(actual[week]), domestic[week], public, (), lag,
        ))
        earlier, previous = previous, public
    return SeasonPath(season, split, tuple(observations), tuple(initial),
                      (0.0,) * size, description, details)


def retention_path(inputs, master, split, season, dispersion=0.0):
    """Same expected survival at each week, different conditional dispersions."""
    start, end = inputs.harvest_start, inputs.harvest_end
    draw = rng(master, split, season, "individual_retention").random(
        (end - start, inputs.domestic_initial)
    )
    probability = np.full(len(draw), inputs.retention)
    if dispersion and 0 < inputs.retention < 1:
        strength = 1 / dispersion - 1
        probability = rng(master, split, season, "weekly_retention_propensity").beta(
            inputs.retention * strength, (1 - inputs.retention) * strength, size=len(draw)
        )
    count = [inputs.domestic_initial] * (start + 1)
    for uniforms, threshold in zip(draw, probability):
        count.append(int(np.count_nonzero(uniforms[:count[-1]] < threshold)))
    count.extend([count[-1]] * (inputs.final_week - end))
    return count


def synthetic_path(inputs, config, split, season, *, dispersion=0.0,
                   compression=0.0, announced=False):
    """Three within-pair timing shocks, two imperfect signals per shock.

    Crop volume may vary across seasons. Within a season the realized timing
    stresses preserve volume. The signal generator publishes estimates, never
    realized future ripening, and takes no input from the policy.
    """
    recipe, master = config["synthetic"], config["master_seed"]
    size, start = inputs.final_week + 1, inputs.harvest_start
    base = np.zeros(size)
    base[start:inputs.harvest_end + 1] = recipe["ripening_template"]
    volume = float(rng(master, split, season, "volume").choice(recipe["volume_multipliers"]))
    signs = rng(master, split, season, "timing").choice((-1, 1), size=3)
    first = rng(master, split, season, "early_signal").random(3)
    second = rng(master, split, season, "late_signal").random(3)
    a, b = recipe["early_signal_accuracy"], recipe["late_signal_accuracy"]
    actual = base * volume
    events = []
    for i, (sign, shift) in enumerate(zip(signs, recipe["opposite_week_transfers"])):
        target = start + 2 * i
        actual[target] += sign * shift * volume
        actual[target + 1] -= sign * shift * volume
        signals = (sign if first[i] < a else -sign, sign if second[i] < b else -sign)
        log_odds_early = signals[0] * np.log(a / (1 - a))
        log_odds_late = log_odds_early + signals[1] * np.log(b / (1 - b))
        events.append((target, shift, np.tanh(log_odds_early / 2), np.tanh(log_odds_late / 2)))
    targets = range(start, inputs.harvest_end + 1)
    peak = max(targets, key=lambda u: base[u])
    actual = concentrate(actual, targets, peak, compression)
    initial = concentrate(base, targets, peak, compression if announced else 0)
    releases = [[]]
    for week in range(1, size):
        forecast = base.copy()
        for target, shift, early, late in events:
            # Releases at t'-3 and t'-1. The second signal retains the first.
            conditional = late if week >= target - 1 else early if week >= target - 3 else 0
            forecast[target] += conditional * shift
            forecast[target + 1] -= conditional * shift
        if week >= start:
            # The synthetic volume law is revealed with the first harvest
            # observation. Future realized timing signs are still private.
            forecast *= volume
        if announced or week >= peak:
            forecast = concentrate(forecast, targets, peak, compression)
        releases.append(forecast)
    domestic = retention_path(inputs, master, split, season, dispersion)
    path = released_path(inputs, season, split, actual, initial, releases, domestic,
                         "synthetic dated signals", {
                             "dispersion": dispersion, "compression": compression,
                             "announced": announced,
                         })
    if not np.isclose(sum(obs.ripe for obs in path.observations), float(base.sum()) * volume):
        raise RuntimeError("Timing transformation changed seasonal crop volume")
    return path


def data_informed_path(inputs, config, case, profiles, season):
    """Conditional scenarios anchored by a restricted observed harvest bank."""
    master = config["master_seed"]
    split = f"data_informed_{case}"
    bank = np.asarray(profiles, dtype=float)
    selected = int(rng(master, split, season, "profile").integers(len(bank)))
    realized = bank[selected]
    reference = bank.mean(axis=0)
    releases = [reference.copy()]
    for t in range(1, len(reference)):
        prior = reference[:t+1].sum()
        scale = realized[:t+1].sum() / prior if prior > 0 else 1.0
        releases.append(reference * scale)
    domestic = retention_path(inputs, master, split, season)
    return released_path(inputs, season, split, realized, reference, releases, domestic,
                         "grower-derived harvest-shape scenario", {
                             "profile_index": selected, "historical_vintages_observed": False,
                         })
