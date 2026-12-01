"""Run matched staffing experiments and retain independently audited weekly traces."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import platform
import sys
import zipfile

import gurobipy as gp
import numpy as np

from harvest_staffing_model.domain import ModelInputs, SolverSettings
from harvest_staffing_model.information.seeds import rng
from harvest_staffing_model.policies.fixed_window import InventoryWindowPolicy, fixed_window_residual
from harvest_staffing_model.policies.lookahead import LookaheadPolicy
from harvest_staffing_model.policies.protective import RobustPolicy
from harvest_staffing_model.regimes import Regime, Window
from harvest_staffing_model.simulator import simulate

from season_design import data_informed_path, synthetic_path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "results"
CONFIG = json.loads((HERE / "design.json").read_text())
BASE = ModelInputs.from_dict(CONFIG["model"])
SETTINGS = SolverSettings(**CONFIG["solver"])
BENCH, ADAPT = Regime.BENCHMARK, Regime.FULL
ENV = None
CAL = None
CAP = None


class ScheduledForecastPolicy(LookaheadPolicy):
    """Change the current ripening vintage while leaving observations intact."""

    def __init__(self, *args, release_weeks, **kwargs):
        super().__init__(*args, **kwargs)
        self.release_weeks = release_weeks

    def decide(self, state):
        latest = max((t for t in self.release_weeks if t <= state.week), default=0)
        vintage = state.history[latest - 1].forecasts if latest else state.initial_forecasts
        values = tuple(vintage[u] if u > state.week else 0 for u in range(len(vintage)))
        decision = super().decide(replace(state, observed=replace(state.observed, forecasts=values)))
        decision.diagnostics["ripening_vintage"] = latest
        decision.diagnostics["ripening_forecast_used"] = values
        return decision


class WindowRobustPolicy(RobustPolicy):
    """Apply protection at the common hiring cutoff, with common later recourse."""

    def __init__(self, *args, window, **kwargs):
        super().__init__(*args, window_filter=lambda other: other == window, **kwargs)
        self.cutoff = window.cutoff

    def alternative_forecasts(self, state):
        return super().alternative_forecasts(state) if state.week == self.cutoff else ()


def init_worker(calibration, cap):
    global ENV, CAL, CAP
    ENV = gp.Env(empty=True)
    ENV.setParam("OutputFlag", 0)
    ENV.start()
    CAL, CAP = calibration, cap


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def simulation_sources():
    """Keep analysis and rendering changes outside the simulation fingerprint."""
    return sorted((HERE.parent / "src").rglob("*.py")) + [
        HERE / "run_experiments.py", HERE / "season_design.py"
    ]


def source_hash():
    digest = hashlib.sha256()
    for path in simulation_sources():
        digest.update(str(path.relative_to(HERE.parent)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def store_source_snapshot(output):
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in simulation_sources() + [HERE / "design.json", HERE.parent / "requirements.lock.txt"]:
            archive.write(path, path.relative_to(HERE.parent))


def audit(inputs, path, result):
    """Independent realized ledger based on observations and returned actions."""
    orders = [asdict(o) for o in inputs.initial_orders]
    allowance, backlog, contribution = inputs.allowance, 0., 0.
    tolerance = 4e-5
    errors = []

    def same(field, actual, expected, week):
        if actual is None or abs(actual - expected) > tolerance:
            errors.append(f"{field}:{week}")

    for row in result["trace"]:
        t, action, transition = row["week"], row["action"], row["transition"]
        obs = path.observations[t - 1]
        same("ripe", row["ripe"], obs.ripe, t)
        same("domestic", row["domestic_available"], obs.domestic, t)
        same("opening_backlog", row["opening_backlog"], backlog, t)
        expected_forecast = row["solver"].get("ripening_forecast_used")
        if expected_forecast is not None:
            vintage = row["solver"]["ripening_vintage"]
            release = path.observations[vintage - 1].forecasts if vintage else path.initial_forecasts
            if vintage > t or any(expected_forecast[u] != release[u] for u in range(t + 1, len(release))):
                errors.append(f"forecast_vintage:{t}")
        active = sum(o["workers"] for o in orders if o["start"] <= t <= o["end"])
        same("foreign_availability", row["guest_available"], active, t)
        if list(row["binding_orders"]) != orders:
            errors.append(f"finalized_order_record:{t}")
        for order in action["orders"]:
            if (order["cutoff"] != t or order["start"] != t + inputs.lead_time
                    or any(o["label"] == order["label"] for o in orders)):
                errors.append(f"order_timing:{t}")
            orders.append(order)
        domestic_hours, foreign_hours = action["productive"]
        same("physical_capacity", action["fresh"] + action["late"],
             inputs.productivity * (domestic_hours + foreign_hours), t)
        if foreign_hours > tolerance and domestic_hours + tolerance < obs.domestic * inputs.regular_hours:
            errors.append(f"domestic_priority:{t}")
        backlog += obs.ripe - action["fresh"] - action["late"]
        same("closing_backlog", transition["backlog"], backlog, t)
        wages = inputs.wage * (sum(action["regular"]) +
                               inputs.overtime_multiplier * sum(action["overtime"]))
        hires = sum(inputs.batch_cost + inputs.worker_hiring_cost * o["workers"]
                    for o in action["orders"])
        outlay = wages + hires + inputs.support_cost * active
        same("outlay", transition["outlay"], outlay, t)
        if allowance is not None:
            same("opening_allowance", row["opening_allowance"], allowance, t)
            allowance -= outlay
            if allowance < -tolerance:
                errors.append(f"negative_balance:{t}")
        terminal = inputs.terminal_loss * backlog if t == inputs.harvest_end else 0.
        same("terminal_charge", transition["terminal_charge"], terminal, t)
        contribution += (inputs.price_fresh * action["fresh"] +
                         inputs.price_late * action["late"] - outlay - terminal)
    if result["outcome"]["completed"]:
        same("season_contribution", result["outcome"]["profit"], contribution, inputs.final_week)
    return errors


def run_cell(cells, key, inputs, regime, path, policy=None):
    if policy is None:
        policy = LookaheadPolicy(inputs, regime, SETTINGS, ENV)
    result = simulate(inputs, regime, policy, path)
    failures = audit(inputs, path, result)
    result["independent_audit_errors"] = failures
    result["model_inputs_used"] = asdict(inputs)
    result["outcome"]["validated"] = result["outcome"]["completed"] and not failures
    result["outcome"]["orders"] = [o for row in result["trace"] for o in row["action"]["orders"]]
    cells[key] = result


def cadence(inputs, regime, slots):
    return ScheduledForecastPolicy(inputs, regime, SETTINGS, ENV, release_weeks=slots)


def inventory_profiles(state, window):
    """Integrate an independent, finite conditional bank at the common cutoff."""
    n = 64
    random = rng(CONFIG["master_seed"], "policy1_planning", state.week,
                 "fixed_joint_innovations")
    factors = random.choice((0.7, 1., 1.3), size=(n, BASE.final_week + 1), p=(.25,.5,.25))
    expected = np.asarray(state.observed.forecasts)
    profiles = factors * expected
    domestic = np.full(n, state.observed.domestic)
    survivors = np.zeros_like(profiles)
    for target in range(state.week + 1, BASE.final_week + 1):
        if BASE.harvest_start < target <= BASE.harvest_end:
            domestic = random.binomial(domestic, BASE.retention)
        survivors[:, target] = domestic
    return fixed_window_residual(BASE, state, window, profiles, survivors)


def simulate_group(group, season):
    cells = {}
    master = CONFIG["master_seed"]
    synthetic = CONFIG["synthetic"]
    weekly = tuple(range(1, BASE.final_week))
    if group in ("benchmark_factorial", "adaptive_factorial"):
        regime = BENCH if group == "benchmark_factorial" else ADAPT
        for name, dispersion in (("lower", 0.), ("higher", synthetic["higher_retention_correlation"])):
            path = synthetic_path(BASE, CONFIG, group, season, dispersion=dispersion)
            for mode, slots in (("initial", ()), ("weekly", weekly)):
                run_cell(cells, f"{name}:{mode}", BASE, regime, path, cadence(BASE, regime, slots))
    elif group in ("budget_pilot", "lead_time"):
        if group == "budget_pilot":
            path = synthetic_path(BASE, CONFIG, group, season)
            run_cell(cells, "reference", BASE, BENCH, path)
        else:
            for shape, concentration in (("spread", 0.), ("concentrated", .25)):
                path = synthetic_path(BASE, CONFIG, group, season,
                                      compression=concentration, announced=True)
                for budget, cap in (("uncapped", None), ("tight", CAP)):
                    for lead in (2, 3, 4):
                        inputs = replace(BASE, lead_time=lead, allowance=cap)
                        run_cell(cells, f"{shape}:{budget}:{lead}", inputs, BENCH, path)
                        if shape == "concentrated" and budget == "uncapped" and lead in (2,4):
                            run_cell(cells, f"{shape}:{budget}:{lead}:initial", inputs, BENCH,
                                     path, cadence(inputs, BENCH, ()))
    elif group == "across_seasons":
        path = synthetic_path(BASE, CONFIG, group, season)
        for regime in (BENCH, ADAPT):
            run_cell(cells, regime.value, BASE, regime, path)
    elif group in ("frequency_screen", "frequency_holdout"):
        for name, dispersion in (("lower", 0.), ("higher", synthetic["higher_retention_correlation"])):
            path = synthetic_path(BASE, CONFIG, group, season, dispersion=dispersion)
            schedules = {"none": (), "mid": (4,), "cutoffs": (2,4,6), "weekly": weekly}
            for mode, slots in schedules.items():
                run_cell(cells, f"{name}:{mode}", BASE, BENCH, path, cadence(BASE, BENCH, slots))
    elif group in ("tail", "fixed_window"):
        for level in synthetic["realized_compression_fractions"]:
            path = synthetic_path(BASE, CONFIG, group, season, compression=level)
            if group == "tail":
                run_cell(cells, f"{level}:benchmark", BASE, BENCH, path)
                run_cell(cells, f"{level}:adaptive", BASE, ADAPT, path)
                robust = RobustPolicy(BASE, ADAPT, SETTINGS, ENV,
                                      stress_levels=tuple(synthetic["robust_planning_fractions"]))
                run_cell(cells, f"{level}:robust", BASE, ADAPT, path, robust)
            else:
                candidate = BASE.candidates[1]
                window = Window(candidate.label, candidate.benchmark_start,
                                BASE.harvest_end, candidate.benchmark_start - BASE.lead_time)
                policies = (
                    InventoryWindowPolicy(BASE, SETTINGS, ENV, window, inventory_profiles),
                    LookaheadPolicy(BASE, ADAPT, SETTINGS, ENV,
                                    window_filter=lambda other: other == window),
                    WindowRobustPolicy(BASE, ADAPT, SETTINGS, ENV, window=window,
                                       stress_levels=tuple(synthetic["robust_planning_fractions"])),
                )
                for index, policy in enumerate(policies, 1):
                    run_cell(cells, f"{level}:{index}", BASE, ADAPT, path, policy)
    elif group == "data_informed":
        for case, item in CAL["cases"].items():
            inputs = ModelInputs.from_dict(item["inputs"])
            path = data_informed_path(inputs, CONFIG, case,
                                     [r["profile"] for r in item["reference_profiles"]], season)
            for regime in (BENCH, ADAPT):
                run_cell(cells, f"{case}:{regime.value}", inputs, regime, path)
    else:
        raise ValueError(f"Unknown group {group}")
    return cells


def store_group(job):
    group, season, target = job
    cells = simulate_group(group, season)
    temporary = target.with_suffix(".tmp")
    with gzip.open(temporary, "wt") as f:
        json.dump(cells, f, separators=(",", ":"), allow_nan=False)
    temporary.replace(target)
    return len(cells), sum(cell["outcome"]["validated"] for cell in cells.values())


def run_bank(pool, folder, group, count):
    directory = folder / group
    directory.mkdir(exist_ok=True)
    jobs = [(group, i, directory / f"{i:05d}.json.gz") for i in range(count)]
    missing = [job for job in jobs if not job[2].exists()]
    attempts, valid = 0, 0
    for index, result in enumerate(pool.map(store_group, missing, chunksize=1), 1):
        attempts += result[0]
        valid += result[1]
        if index % min(25,len(missing)) == 0 or index == len(missing):
            print(f"{group} {index}/{len(missing)} new season IDs: {valid}/{attempts} validated", flush=True)
    return directory


def calibrate_cap(pool, folder, count):
    directory = run_bank(pool, folder, "budget_pilot", count)
    spends = []
    for path in sorted(directory.glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            outcome = json.load(f)["reference"]["outcome"]
        if outcome["validated"]:
            spends.append(outcome["outlay"])
    if len(spends) != count:
        raise RuntimeError("The cap pilot must validate all of its attempted seasons")
    base_commitment = sum(BASE.batch_cost + BASE.worker_hiring_cost +
                          BASE.support_cost * c.reference_duration for c in BASE.candidates)
    cap = round(0.9 * float(np.median(spends)), 3)
    if cap < base_commitment:
        raise RuntimeError("Pilot cap cannot fund mandatory commitments")
    return cap, sum(x > cap for x in spends)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "study")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--groups", nargs="+", choices=tuple(CONFIG["samples"]))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    calibration = json.loads(args.calibration.read_text()) if args.calibration else None
    config_hash = hash_file(HERE / "design.json")
    digest = source_hash()
    manifest_path = args.output / "run_manifest.json"
    record = {
        "source_sha256": digest, "design_sha256": config_hash,
        "calibration_sha256": None if not args.calibration else hash_file(args.calibration),
        "python": platform.python_version(), "gurobi": gp.gurobi.version(),
        "numpy": np.__version__, "design": CONFIG,
        "smoke": args.smoke,
        "source_archive": "../simulation_source_snapshot.zip",
    }
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        for key in ("source_sha256", "design_sha256", "calibration_sha256", "smoke"):
            if record[key] != existing[key]:
                raise ValueError(f"Refusing to combine different runs ({key})")
    store_source_snapshot(args.output.parent / "simulation_source_snapshot.zip")
    manifest_path.write_text(json.dumps(record, indent=2) + "\n")
    studies = args.groups or [g for g in CONFIG["samples"] if g != "budget_pilot"]
    samples = {k: min(4, v) if args.smoke else v for k,v in CONFIG["samples"].items()}
    cap = None
    if "lead_time" in studies or "budget_pilot" in studies:
        with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(None, None)) as pool:
            cap, binding = calibrate_cap(pool, args.output, samples["budget_pilot"])
        record["budget_calibration"] = {"cap": cap, "pilot_above_cap": binding,
                                        "pilot_n": samples["budget_pilot"]}
        manifest_path.write_text(json.dumps(record, indent=2) + "\n")
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(calibration, cap)) as pool:
        for study in studies:
            if study == "budget_pilot":
                continue
            if study == "data_informed" and calibration is None:
                print("Data-informed group requires --calibration.", file=sys.stderr)
                continue
            run_bank(pool, args.output, study, samples[study])


if __name__ == "__main__":
    main()
