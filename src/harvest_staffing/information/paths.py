"""Policy-independent complete season generation, replay, and controlled stresses.

SeasonPath is PRIVATE to the simulator/runner. Policies receive one Observation
at a time and cannot access later actuals, releases, innovations, or record IDs.
"""

from dataclasses import asdict, dataclass, replace
import hashlib
import json
import numpy as np
from scipy.special import ndtr, ndtri
from .forecasts import QuantileModel
from .seeds import rng
from ..domain import Observation


@dataclass(frozen=True)
class SeasonPath:
    path_id: int
    split: str
    observations: tuple[Observation, ...]
    initial_forecasts: tuple[float, ...]
    initial_revisions: tuple[float, ...]
    generator: str
    metadata: dict

    @property
    def content_hash(self):
        record = asdict(self)
        # Keep the identities of prior paths lacking external forecasts.
        for observation in record["observations"]:
            if not observation["domestic_forecasts"]:
                observation.pop("domestic_forecasts")
        encoded = json.dumps(
            record, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        return hashlib.sha256(encoded).hexdigest()


def quantile_path(
    inputs,
    quantiles,
    initial_forecasts,
    weather_records,
    master_seed,
    split,
    path_id,
    dependence=0.0,
    initial_revisions=None,
):
    """A.6 baseline when dependence=0; other values are labeled stresses."""
    total = inputs.final_week
    initial = np.asarray(initial_forecasts, float)
    if initial.shape != (total + 1,) or (initial < 0).any():
        raise ValueError("Need one nonnegative initial forecast per calendar index")
    initial_delta = (
        np.zeros(total + 1)
        if initial_revisions is None
        else np.asarray(initial_revisions, float)
    )
    if (
        initial_delta.shape != initial.shape
        or not np.isfinite(initial_delta).all()
        or (initial - initial_delta < 0).any()
    ):
        raise ValueError(
            "Initial revisions must imply nonnegative issue-minus-one forecasts"
        )
    for u in range(1, total + 1):
        if not inputs.in_harvest(u) and initial[u] != 0:
            raise ValueError("Initial forecasts outside harvest must be zero")
    weather_bank = np.asarray(weather_records, float)
    if (
        weather_bank.ndim != 3
        or weather_bank.shape[1] != total + 1
        or len(weather_bank) == 0
    ):
        raise ValueError(
            "Weather bank must be nonempty with (record,week,feature) dimensions"
        )
    selected = int(
        rng(master_seed, split, path_id, "weather_record").integers(len(weather_bank))
    )
    weather = weather_bank[selected]
    uniforms = rng(master_seed, split, path_id, "quantile_innovations").random(
        (total + 1, total + 1)
    )
    if dependence:
        if not -1 < dependence < 1:
            raise ValueError("Dependence stress must be strictly between -1 and 1")
        # Same base innovations across dependence settings; calendar-target AR(1)
        # correlation is positive definite for the actual target index set.
        targets = np.arange(inputs.harvest_start, inputs.harvest_end + 1)
        corr = dependence ** np.abs(targets[:, None] - targets[None, :])
        chol = np.linalg.cholesky(corr)
        # Derive normals from the BASELINE uniforms, so eta comparisons share
        # innovations as well as weather/retention. Eta=0 recovers that baseline.
        gaussian = ndtri(
            np.clip(
                uniforms[:, targets], np.nextafter(0.0, 1.0), np.nextafter(1.0, 0.0)
            )
        )
        uniforms[:, targets] = ndtr(gaussian @ chol.T)
    retention = rng(master_seed, split, path_id, "domestic_retention").random(
        (total + 1, inputs.domestic_initial)
    )
    previous, revision = initial.copy(), initial_delta.copy()
    domestic = inputs.domestic_initial
    observations = []
    for t in range(1, total + 1):
        # Retention occurs only after a harvest week, using the current pool size.
        if inputs.harvest_start < t <= inputs.harvest_end:
            domestic = int(
                np.count_nonzero(retention[t - 1, :domestic] <= inputs.retention)
            )
        ripe = 0.0
        if inputs.in_harvest(t):
            psi = (1.0, float(t), *weather[t], previous[t], revision[t])
            ripe = max(0.0, previous[t] + quantiles.draw(0, psi, uniforms[t, t]))
        published, new_revision = np.zeros(total + 1), np.zeros(total + 1)
        for u in range(max(t + 1, inputs.harvest_start), inputs.harvest_end + 1):
            psi = (1.0, float(t), *weather[t], previous[u], revision[u])
            published[u] = max(
                0.0, previous[u] + quantiles.draw(u - t, psi, uniforms[t, u])
            )
            new_revision[u] = published[u] - previous[u]
        # Keep only lagged revisions for current/future harvest targets in state.
        lagged = tuple(
            float(revision[u]) if u >= t and inputs.in_harvest(u) else 0.0
            for u in range(total + 1)
        )
        observations.append(
            Observation(
                t, float(ripe), domestic, tuple(published), tuple(weather[t]), lagged
            )
        )
        previous, revision = published, new_revision
    return SeasonPath(
        path_id,
        split,
        tuple(observations),
        tuple(initial),
        tuple(initial_delta),
        "conditional_quantile" if dependence == 0 else "dependent_quantile_stress",
        {
            "weather_record": selected,
            "dependence": dependence,
            "quantiles": quantiles.provenance,
        },
    )


def bootstrap_path(inputs, records, master_seed, split, path_id):
    """Replay one complete paired record; never sample target weeks separately.

    records are SeasonPath objects or their serialized dicts. A bootstrap library
    may be synthetic; metadata must identify its provenance. Domestic retention
    remains independently sampled as specified by the baseline manuscript.
    """
    if not records:
        raise ValueError("Empty paired historical/forecast library")
    index = int(
        rng(master_seed, split, path_id, "bootstrap_record").integers(len(records))
    )
    source = records[index]
    if isinstance(source, dict):
        source = path_from_dict(source)
    if len(source.observations) != inputs.final_week:
        raise ValueError("Replay record calendar mismatch")
    uniforms = rng(master_seed, split, path_id, "domestic_retention").random(
        (inputs.final_week + 1, inputs.domestic_initial)
    )
    domestic, observations = inputs.domestic_initial, []
    for obs in source.observations:
        t = obs.week
        if inputs.harvest_start < t <= inputs.harvest_end:
            domestic = int(
                np.count_nonzero(uniforms[t - 1, :domestic] <= inputs.retention)
            )
        observations.append(replace(obs, domestic=domestic))
    return SeasonPath(
        path_id,
        split,
        tuple(observations),
        source.initial_forecasts,
        source.initial_revisions,
        "complete_record_bootstrap",
        {"record_index": index, "record_provenance": source.generator},
    )


def timing_shift(inputs, source, delta, reveal_week):
    """Controlled fixed-volume timing stress with an explicitly dated update.

    All baseline actual support must fit after shifting; reject rather than clip.
    Before reveal_week forecasts stay as issued. Thereafter target indices shift
    using only that issue's forecast or already observed source counts. This is
    a constructed stress law, not a claim of empirical calibration.
    """
    if delta not in (-1, 0, 1) or not 1 <= reveal_week <= inputs.final_week:
        raise ValueError("Invalid timing stress")
    actual = {o.week: o.ripe for o in source.observations}
    for u, count in actual.items():
        if count > 1e-12 and not inputs.in_harvest(u + delta):
            raise ValueError("Timing shift would cross a harvest boundary")
    changed = []
    for obs in source.observations:
        values = list(obs.forecasts)
        if obs.week >= reveal_week:
            for u in range(obs.week + 1, inputs.final_week + 1):
                origin = u - delta
                if not inputs.in_harvest(u):
                    values[u] = 0.0
                elif origin > obs.week and 0 <= origin < len(values):
                    values[u] = obs.forecasts[origin]
                elif origin <= obs.week:
                    values[u] = actual.get(origin, 0.0)
                else:
                    values[u] = 0.0
        changed.append(
            replace(
                obs, ripe=actual.get(obs.week - delta, 0.0), forecasts=tuple(values)
            )
        )
    if abs(sum(o.ripe for o in changed) - sum(actual.values())) > 1e-8:
        raise ValueError("Fixed-volume identity failed")
    # Lagged revisions must refer to ACTUAL published releases after transformation.
    earlier = np.asarray(source.initial_forecasts) - np.asarray(
        source.initial_revisions
    )
    prev = np.asarray(source.initial_forecasts)
    coherent = []
    for obs in changed:
        lag = tuple(
            (
                float(prev[u] - earlier[u])
                if u >= obs.week and inputs.in_harvest(u)
                else 0.0
            )
            for u in range(inputs.final_week + 1)
        )
        coherent.append(replace(obs, lagged_revisions=lag))
        earlier, prev = prev, np.asarray(obs.forecasts)
    return replace(
        source,
        observations=tuple(coherent),
        generator="fixed_volume_timing_stress",
        metadata={**source.metadata, "delta": delta, "reveal_week": reveal_week},
    )


def path_from_dict(record):
    d = dict(record)
    d["observations"] = tuple(
        Observation(
            **{
                **o,
                "forecasts": tuple(o["forecasts"]),
                "weather": tuple(o["weather"]),
                "domestic_forecasts": tuple(o.get("domestic_forecasts", ())),
                "lagged_revisions": tuple(o["lagged_revisions"]),
            }
        )
        for o in d["observations"]
    )
    d["initial_forecasts"] = tuple(d["initial_forecasts"])
    d["initial_revisions"] = tuple(d["initial_revisions"])
    return SeasonPath(**d)
