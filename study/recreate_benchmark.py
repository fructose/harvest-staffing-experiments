"""Freeze and rerun the paper's synthetic Policy 2 Benchmark comparison."""

import argparse
from dataclasses import asdict
import csv
import gzip
import json
import os
from pathlib import Path
import platform
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
import zipfile

import gurobipy as gp
import numpy as np

from harvest_staffing_model.regimes import Regime, catalog
from run_experiments import (
    BASE, CONFIG, HERE, SETTINGS, hash_file, source_hash, store_source_snapshot,
)
from season_design import synthetic_path


GROUP = "benchmark_factorial"
SNAPSHOT = "Appendix_A_B_Review_Nov_25_Morning.tex"
FIELDS = (
    "profit", "fresh", "late", "terminal_backlog", "guest_hires", "worker_weeks",
    "overtime_hours", "outlay", "revenue", "terminal_charge",
)


def validate_report(path):
    suites = ET.parse(path).getroot()
    cases = suites.findall(".//testcase")
    required = {
        "test_benchmark_matches_independent_enumeration",
        "test_benchmark_uses_profitable_domestic_overtime",
    }
    passed = cases and not any(
        node.tag in {"failure", "error", "skipped"} for case in cases for node in case
    )
    if not passed or not required.issubset({case.get("name") for case in cases}):
        raise ValueError("Supply a passing JUnit report for the complete Benchmark checks")
    return len(cases)


def flatten(value, name=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from flatten(item, f"{name}.{key}" if name else key)
    elif isinstance(value, list) and value and isinstance(value[0], dict):
        for i, item in enumerate(value, 1):
            yield from flatten(item, f"{name}.{i}")
    else:
        yield name, json.dumps(value, separators=(",", ":"))


def freeze(args):
    """Record effective defaults, contract cutoffs, and every external path."""
    tests = validate_report(args.validation)
    if args.appendix.name != SNAPSHOT:
        raise ValueError(f"Use the named formulation snapshot, {SNAPSHOT}")
    inputs = args.output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    if (inputs / "freeze_manifest.json").exists():
        raise FileExistsError("Use a fresh output directory for a new freeze")
    (inputs / SNAPSHOT).write_bytes(args.appendix.read_bytes())
    (inputs / "design.json").write_bytes((HERE / "design.json").read_bytes())
    windows, required = catalog(BASE, Regime.BENCHMARK)
    levels = {"lower": 0.0, "higher": CONFIG["synthetic"]["higher_retention_correlation"]}
    count = CONFIG["samples"][GROUP]
    effective = {
        "model": asdict(BASE),
        "solver": asdict(SETTINGS),
        "benchmark_windows": [asdict(window) for window in windows],
        "required_batch_labels": sorted(required),
        "uncertainty_conditions": levels,
        "forecast_release_weeks": {"initial": [], "weekly": list(range(1, BASE.final_week))},
        "master_seed": CONFIG["master_seed"],
        "season_ids": [0, count - 1],
        "synthetic": {
            key: value for key, value in CONFIG["synthetic"].items()
            if key not in {"robust_planning_fractions", "realized_compression_fractions"}
        },
        "realized_ripening_compression": 0.0,
    }
    (inputs / "effective_inputs.json").write_text(json.dumps(effective, indent=2) + "\n")
    with (inputs / "input_table.csv").open("w", newline="") as handle:
        csv.writer(handle).writerows([("input", "value"), *flatten(effective)])

    expected = {}
    for season in range(count):
        for uncertainty, dispersion in levels.items():
            path = synthetic_path(BASE, CONFIG, GROUP, season, dispersion=dispersion)
            expected[(season, uncertainty)] = path.content_hash
    with (inputs / "season_path_hashes.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("season_id", "uncertainty", "path_sha256"))
        writer.writerows((season, level, digest) for (season, level), digest in expected.items())

    archive = inputs / "frozen_simulation_source.zip"
    store_source_snapshot(archive)
    manifest = {
        "group": GROUP,
        "source_sha256": source_hash(),
        "design_sha256": hash_file(inputs / "design.json"),
        "driver_sha256": hash_file(Path(__file__)),
        "validation_sha256": hash_file(args.validation),
        "tests_passed": tests,
        "python": platform.python_version(),
        "gurobi": gp.gurobi.version(),
        "numpy": np.__version__,
        "processes": args.workers,
        "paths": len(expected),
        "policy_seasons": 2 * len(expected),
        "input_sha256": {p.name: hash_file(p) for p in sorted(inputs.iterdir())},
    }
    (inputs / "freeze_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Frozen {len(expected)} external paths and {2 * len(expected)} policy runs.", flush=True)
    return archive, manifest, expected


def read_cells(directory, season):
    with gzip.open(directory / GROUP / f"{season:05d}.json.gz", "rt") as handle:
        return json.load(handle)


def run_frozen(archive, manifest, output, workers):
    """Run the existing Gurobi engine from the frozen source and design."""
    with TemporaryDirectory(prefix="harvest-benchmark-") as folder:
        staged = Path(folder)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(staged)
        run = output / "run"
        env = os.environ.copy()
        env.update(
            PYTHONPATH=str(staged / "src"), PYTHONDONTWRITEBYTECODE="1",
            OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", WANDB_MODE="disabled",
        )
        subprocess.run(
            [sys.executable, str(staged / "study/run_experiments.py"),
             "--output", str(run), "--groups", GROUP, "--workers", str(workers)],
            cwd=staged, env=env, check=True,
        )
    report = json.loads((run / "run_manifest.json").read_text())
    for key in ("source_sha256", "design_sha256"):
        if report[key] != manifest[key]:
            raise ValueError(f"Executed {key} differs from the frozen input")
    return run


def summarize(run, expected, reference):
    """Check paired inputs and audits before preparing local results."""
    records = []
    disagreements = []
    order_changes = {"lower": 0, "higher": 0}
    for season in sorted({i for i, _ in expected}):
        cells = read_cells(run, season)
        previous = read_cells(reference, season) if reference else None
        for level in order_changes:
            hashes = expected[(season, level)]
            for mode in ("initial", "weekly"):
                key = f"{level}:{mode}"
                cell = cells[key]
                outcome = cell["outcome"]
                if (outcome["path_hash"] != hashes or not outcome["validated"]
                    or cell["independent_audit_errors"]):
                    raise ValueError(f"Input or path audit failed for {season}, {key}")
                record = {
                    "season_id": season, "uncertainty": level, "forecast": mode,
                    **{field: outcome[field] for field in FIELDS},
                    "weeks_completed": outcome["weeks_completed"],
                    "hierarchy_incomplete_calls": outcome["hierarchy_incomplete_calls"],
                }
                records.append(record)
                if previous:
                    prior = previous[key]["outcome"]
                    same_orders = outcome["orders"] == prior["orders"]
                    same_values = all(abs(outcome[f] - prior[f]) <= 1e-4 for f in FIELDS)
                    if prior["path_hash"] != hashes or not same_orders or not same_values:
                        disagreements.append({"season_id": season, "cell": key})
            order_changes[level] += (
                cells[f"{level}:initial"]["outcome"]["orders"]
                != cells[f"{level}:weekly"]["outcome"]["orders"]
            )
    with (run.parent / "season_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {
        "attempted": len(expected) * 2,
        "validated": len(records),
        "weekly_audits": sum(r["weeks_completed"] for r in records),
        "hierarchy_incomplete_weeks": sum(r["hierarchy_incomplete_calls"] for r in records),
        "orders_changed_with_weekly_releases": order_changes,
        "mean_contribution": {
            f"{level}:{mode}": mean(r["profit"] for r in records
                                     if (r["uncertainty"], r["forecast"]) == (level, mode))
            for level in order_changes for mode in ("initial", "weekly")
        },
        "reference_compared": reference is not None,
        "reference_absolute_tolerance": 1e-4,
        "reference_disagreements": disagreements,
    }
    (run.parent / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if disagreements:
        raise ValueError(f"{len(disagreements)} disagreements with the reference run")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--appendix", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output = args.output.resolve()
    archive, manifest, expected = freeze(args)
    run = run_frozen(archive, manifest, args.output, args.workers)
    summarize(run, expected, args.reference)


if __name__ == "__main__":
    main()
