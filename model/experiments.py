"""Versioned path banks, atomic path checkpoints, W&B and experiment registry.

Commands: paths, run, report, status. There is no hidden execution on import.
Configurations explicitly distinguish synthetic engineering cases from fitted
empirical inputs. The default tracker writes offline and requires no login.
"""

import argparse
from dataclasses import asdict, replace
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import sqlite3
import time
import zipfile
import numpy as np
import pandas as pd
import gurobipy as gp
from .domain import ModelInputs, SolverSettings
from .evaluation import summarize
from .information.forecasts import synthetic_quantiles, QuantileModel
from .information.paths import (
    quantile_path,
    bootstrap_path,
    path_from_dict,
    SeasonPath,
    timing_shift,
)
from .information.calibration import forecast_diagnostics
from .information.seeds import rng
from .policies.lookahead import LookaheadPolicy
from .policies.heuristic import DeficitHiringPolicy
from .policies.static_forecast import StaticForecastPolicy
from .regimes import Regime
from .simulator import simulate
from .tracking import Tracker


ROOT = Path(__file__).resolve().parent.parent


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def code_hash():
    files = sorted((ROOT / "model").rglob("*.py"))
    content = b"".join(
        str(p.relative_to(ROOT)).encode() + p.read_bytes() for p in files
    )
    return hashlib.sha256(content).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def write_compressed(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(value, f, allow_nan=False, separators=(",", ":"))
    tmp.replace(path)


def read_compressed(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def configuration(path):
    c = json.loads(Path(path).read_text())
    c["inputs"] = asdict(ModelInputs.from_dict(c["inputs"]))
    # Canonical JSON types prevent tuple/list differences from breaking resume.
    return json.loads(json.dumps(c))


def weather_library(inputs, seed, count=24):
    records = []
    for record in range(count):
        noise = rng(seed, "weather_library", record, "weather_ar1").normal(
            size=inputs.final_week + 1
        )
        values = np.zeros((inputs.final_week + 1, 1))
        for t in range(1, inputs.final_week + 1):
            values[t, 0] = 0.7 * values[t - 1, 0] + np.sqrt(1 - 0.7**2) * noise[t]
        records.append(values)
    return np.asarray(records)


def initial_profile(inputs, specification):
    profile = np.zeros(inputs.final_week + 1)
    for peak in specification["peaks"]:
        weeks = np.arange(peak["first"], peak["last"] + 1)
        if not all(inputs.in_harvest(int(w)) for w in weeks):
            raise ValueError("Synthetic profile outside harvest")
        shape = np.exp(-0.5 * ((weeks - peak["center"]) / peak["width"]) ** 2)
        profile[weeks] += shape / shape.sum() * peak["volume"]
    return profile


def make_paths(config, n_paths, split, cache=True):
    inputs = ModelInputs.from_dict(config["inputs"])
    spec = config["generator"]
    seed = config["master_seed"]
    # Only external-law inputs define the path bank. Regime, lead time and costs
    # are absent, so compatible policy/parameter cases reuse identical records.
    identity = {
        "generator": spec,
        "seed": seed,
        "split": split,
        "n": n_paths,
        "calendar": [inputs.final_week, inputs.harvest_start, inputs.harvest_end],
        "domestic": [inputs.domestic_initial, inputs.retention],
        "sampler_code": code_hash(),
    }
    if spec["method"] not in ("conditional_quantile", "bootstrap", "controlled_timing"):
        raise ValueError("Unsupported generator method; no silent fallback")
    for field in (
        "coefficients_file",
        "records_file",
        "weather_file",
        "initial_forecasts_file",
        "initial_revisions_file",
    ):
        if spec.get(field):
            identity[field + "_sha256"] = hashlib.sha256(
                Path(spec[field]).read_bytes()
            ).hexdigest()
    bank = ROOT / "data/pathbanks" / digest(identity)[:20]
    paths = []
    weather = weather_library(inputs, seed)
    if spec.get("weather_file"):
        weather = np.asarray(json.loads(Path(spec["weather_file"]).read_text()), float)
    initial = (
        np.asarray(json.loads(Path(spec["initial_forecasts_file"]).read_text()), float)
        if spec.get("initial_forecasts_file")
        else (
            initial_profile(inputs, spec)
            if spec.get("peaks")
            else np.zeros(inputs.final_week + 1)
        )
    )
    initial_delta = (
        np.asarray(json.loads(Path(spec["initial_revisions_file"]).read_text()), float)
        if spec.get("initial_revisions_file")
        else np.zeros(inputs.final_week + 1)
    )
    q = synthetic_quantiles(inputs.final_week, spec.get("revision_scale", 1.0))
    if spec.get("coefficients_file"):
        fitted = json.loads(Path(spec["coefficients_file"]).read_text())
        q = QuantileModel(
            tuple(fitted["levels"]), tuple(fitted["coefficients"]), fitted["provenance"]
        )
    library = None
    if spec["method"] == "bootstrap":
        filename = spec.get("records_file")
        if not filename:
            raise ValueError(
                "Bootstrap requires an explicit paired-record library; no historical records are fabricated"
            )
        library = [path_from_dict(r) for r in json.loads(Path(filename).read_text())]
    for path_id in range(n_paths):
        filename = bank / f"path-{path_id:05d}.json.gz"
        if cache and filename.exists():
            path = path_from_dict(read_compressed(filename))
        elif library is not None:
            path = bootstrap_path(inputs, library, seed, split, path_id)
        else:
            path = quantile_path(
                inputs,
                q,
                initial,
                weather,
                seed,
                split,
                path_id,
                spec.get("dependence", 0.0),
                initial_delta,
            )
            if spec["method"] == "controlled_timing":
                reveal = spec["reveal_week"]
                scale = 1.0 + float(
                    rng(seed, split, path_id, "timing_volume").uniform(-0.05, 0.05)
                )
                controlled = []
                for obs in path.observations:
                    factor = scale if obs.week >= reveal else 1.0
                    forecasts = tuple(
                        float(initial[u] * factor) if u > obs.week else 0.0
                        for u in range(inputs.final_week + 1)
                    )
                    controlled.append(
                        replace(
                            obs,
                            ripe=float(initial[obs.week] * scale),
                            forecasts=forecasts,
                        )
                    )
                path = replace(
                    path,
                    observations=tuple(controlled),
                    generator="controlled_timing",
                    metadata={
                        "synthetic": True,
                        "volume_scale": scale,
                        "exact_profile_update_week": reveal,
                    },
                )
                path = timing_shift(inputs, path, spec.get("delta", 0), reveal)
        if cache and not filename.exists():
            write_compressed(filename, asdict(path))
        paths.append(path)
    if cache:
        bank.mkdir(parents=True, exist_ok=True)
        write_json(bank / "generator.json", identity)
        pd.DataFrame(
            [{"path_id": p.path_id, "path_hash": p.content_hash} for p in paths]
        ).to_csv(bank / "path_manifest.csv", index=False)
        write_json(
            bank / "seed_manifest.json",
            {
                "master_seed": seed,
                "split": split,
                "scheme": "SHA256 named sources -> SeedSequence -> NumPy default_rng",
                "sources": [
                    "weather_record",
                    "quantile_innovations",
                    "domestic_retention",
                    "copula_normals",
                ],
                "numpy_version": np.__version__,
            },
        )
        if not (bank / "path_bank.json.gz").exists():
            write_compressed(bank / "path_bank.json.gz", [asdict(p) for p in paths])
        errors, by_horizon = forecast_diagnostics(paths)
        by_horizon.to_csv(bank / "forecast_diagnostics.csv", index=False)
    return paths, bank


def registry(run_id, config, status, directory, summary=None):
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    with sqlite3.connect(folder / "registry.sqlite", timeout=60) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS runs (run_id TEXT PRIMARY KEY, experiment TEXT, stage TEXT, regime TEXT, policy TEXT, status TEXT, updated_utc TEXT, directory TEXT, summary_json TEXT)"
        )
        db.execute(
            "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?)",
            (
                run_id,
                config["experiment_id"],
                config["stage"],
                config["regime"],
                config["policy"],
                status,
                datetime.now(timezone.utc).isoformat(),
                str(directory),
                json.dumps(summary or {}),
            ),
        )
        temp = folder / f"run_registry.{os.getpid()}.tmp"
        pd.read_sql_query("SELECT * FROM runs ORDER BY updated_utc", db).to_csv(
            temp, index=False
        )
        temp.replace(folder / "run_registry.csv")


def run(
    config_path, n_paths=None, split=None, regime=None, tracking="offline", entity=None
):
    config = configuration(config_path)
    if regime:
        config["regime"] = Regime(regime).value
    count = n_paths or config["n_paths"]
    split = split or config["split"]
    config.update(n_paths=count, split=split, code_sha256=code_hash())
    model_file = ROOT / "docs/Appendix_A_B_Review.tex"
    config["model_sha256"] = (
        hashlib.sha256(model_file.read_bytes()).hexdigest()
        if model_file.exists()
        else None
    )
    if config["model_sha256"] is None:
        raise ValueError(
            "Reviewed source snapshot is required in docs/Appendix_A_B_Review.tex"
        )
    paths, bank = make_paths(config, count, split)
    config["path_bank_sha256"] = digest([(p.path_id, p.content_hash) for p in paths])
    run_id = config["experiment_id"] + "-" + digest(config)[:16]
    directory = ROOT / "results/runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "config.json").exists() and json.loads(
        (directory / "config.json").read_text()
    ) != config:
        raise ValueError("Resume configuration mismatch")
    write_json(directory / "config.json", config)
    shutil.copy2(model_file, directory / "model_snapshot.tex")
    with zipfile.ZipFile(
        directory / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for source in sorted((ROOT / "model").rglob("*.py")):
            archive.write(source, str(source.relative_to(ROOT)))
    versions = {
        p: importlib.metadata.version(p)
        for p in ["gurobipy", "numpy", "pandas", "scipy", "matplotlib", "wandb"]
    }
    write_json(
        directory / "versions.json",
        {
            "packages": versions,
            "python": platform.python_version(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
    )
    for name in ("path_manifest.csv", "seed_manifest.json", "generator.json"):
        shutil.copy2(bank / name, directory / name)
    registry(run_id, config, "running", directory)
    tracker = Tracker(
        config,
        directory,
        run_id,
        config.get("group", config["experiment_id"]),
        tracking,
        entity,
    )
    inputs = ModelInputs.from_dict(config["inputs"])
    settings = SolverSettings(**config["solver"])
    outcomes = []
    try:
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            policies = {
                c.name: c
                for c in (LookaheadPolicy, DeficitHiringPolicy, StaticForecastPolicy)
            }
            if config["policy"] not in policies:
                raise ValueError("Unknown policy; no silent substitution")
            cls = policies[config["policy"]]
            kwargs = config.get("policy_parameters", {})
            policy = cls(inputs, Regime(config["regime"]), settings, env, **kwargs)
            for path in paths:
                checkpoint = directory / "paths" / f"path-{path.path_id:05d}.json.gz"
                if checkpoint.exists():
                    record = read_compressed(checkpoint)
                    if record["outcome"]["path_hash"] != path.content_hash:
                        raise ValueError("Checkpoint path hash mismatch")
                else:

                    def progress(week, diagnostics):
                        write_json(
                            directory / "progress.json",
                            {
                                "path_id": path.path_id,
                                "week": week,
                                "requested_paths": count,
                                "completed_checkpoints": len(outcomes),
                                "last_call": diagnostics,
                            },
                        )

                    record = simulate(
                        inputs,
                        Regime(config["regime"]),
                        policy,
                        path,
                        settings.validation_tolerance,
                        progress,
                    )
                    write_compressed(checkpoint, record)
                outcomes.append(record["outcome"])
                if (
                    len(outcomes) == 1
                    or len(outcomes) % 10 == 0
                    or len(outcomes) == count
                ):
                    tracker.log(
                        {
                            "progress/completed": len(outcomes),
                            "progress/requested": count,
                            "validation/failed_paths": sum(
                                o["failed"] for o in outcomes
                            ),
                        }
                    )
                    print(
                        json.dumps(
                            {
                                "run_id": run_id,
                                "paths": len(outcomes),
                                "requested": count,
                                "failed": sum(o["failed"] for o in outcomes),
                            }
                        ),
                        flush=True,
                    )
    except BaseException as exc:
        failure = {
            "status": "execution_failed",
            "exception_type": type(exc).__name__,
            "completed_checkpoints": len(outcomes),
            "requested_paths": count,
        }
        write_json(directory / "execution_failure.json", failure)
        tracker.finish(
            failure, [directory / "config.json", directory / "execution_failure.json"]
        )
        registry(run_id, config, "execution_failed", directory, failure)
        raise
    summary = summarize(outcomes, config.get("targets"))
    summary["run_id"] = run_id
    frame = pd.DataFrame(outcomes)
    frame.to_csv(directory / "season_outcomes.csv", index=False)
    write_json(directory / "summary.json", summary)
    complete = all(o["completed"] for o in outcomes) and len(outcomes) == count
    write_json(
        directory / "completion.json",
        {
            "status": "complete" if complete else "complete_with_failures",
            "requested_paths": count,
            "accounted_paths": len(outcomes),
            "all_ids_unique": len({o["path_id"] for o in outcomes}) == count,
            "results_sha256": digest(outcomes),
        },
    )
    tracker.finish(
        summary,
        [
            directory / n
            for n in (
                "config.json",
                "versions.json",
                "path_manifest.csv",
                "seed_manifest.json",
                "summary.json",
                "season_outcomes.csv",
                "completion.json",
                "model_snapshot.tex",
                "source_snapshot.zip",
            )
        ]
        + [bank / "path_bank.json.gz"],
    )
    registry(
        run_id,
        config,
        "complete" if complete else "complete_with_failures",
        directory,
        summary,
    )
    print(json.dumps({"directory": str(directory), "summary": summary}, indent=2))
    return directory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run")
    r.add_argument("config", type=Path)
    r.add_argument("--n-paths", type=int)
    r.add_argument("--split")
    r.add_argument("--regime", choices=[r.value for r in Regime])
    r.add_argument(
        "--tracking", choices=["offline", "online", "disabled"], default="offline"
    )
    r.add_argument("--entity")
    paths = commands.add_parser("paths")
    paths.add_argument("config", type=Path)
    report = commands.add_parser("report")
    report.add_argument("directories", type=Path, nargs="+")
    report.add_argument("--output", type=Path, required=True)
    commands.add_parser("status")
    a = p.parse_args()
    if a.command == "run":
        run(a.config, a.n_paths, a.split, a.regime, a.tracking, a.entity)
    elif a.command == "paths":
        c = configuration(a.config)
        paths, bank = make_paths(c, c["n_paths"], c["split"])
        print(bank)
    elif a.command == "report":
        from .reporting import report

        report(a.directories, a.output)
    else:
        f = ROOT / "results/run_registry.csv"
        print(f.read_text() if f.exists() else "No experiment runs yet")


if __name__ == "__main__":
    main()
