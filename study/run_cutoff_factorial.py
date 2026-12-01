"""Follow-up factorial on later cutoffs, using an independent matched bank."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import argparse
import gzip
import json
from pathlib import Path

import run_experiments as core
from season_design import synthetic_path

SPLIT = "cutoff_followup"


def run(job):
    seed, target = job
    cells = {}
    weekly = tuple(range(1, core.BASE.final_week))
    for label, dispersion in (("lower", 0.0), ("higher", 0.25)):
        path = synthetic_path(core.BASE, core.CONFIG, SPLIT, seed, dispersion=dispersion)
        for lead in (2, 4):
            inputs = replace(core.BASE, lead_time=lead)
            for mode, releases in (("initial", ()), ("weekly", weekly)):
                rule = core.cadence(inputs, core.BENCH, releases)
                core.run_cell(cells, f"{lead}:{label}:{mode}", inputs, core.BENCH, path, rule)
    temporary = target.with_suffix(".tmp")
    with gzip.open(temporary, "wt") as file:
        json.dump(cells, file, separators=(",", ":"), allow_nan=False)
    temporary.replace(target)
    return sum(cell["outcome"]["validated"] for cell in cells.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seasons", type=int, default=256)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [(seed, args.output / f"{seed:05d}.json.gz") for seed in range(args.seasons)]
    with ProcessPoolExecutor(args.workers, initializer=core.init_worker,
                             initargs=(None, None)) as executor:
        passed = sum(executor.map(run, jobs))
    manifest = {
        "split": SPLIT, "seasons": args.seasons, "cells_per_seed": 8,
        "core_sha256": core.source_hash(), "driver_sha256": core.hash_file(Path(__file__)),
        "design_sha256": core.hash_file(core.HERE / "design.json"),
        "design": "Post-result Benchmark follow-up: lead times 2 and 4; "
                  "original forecast-by-domestic-dispersion factorial; independent seed split.",
        "validated": passed,
    }
    (args.output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Cutoff follow-up: {passed}/{8*args.seasons} validated season-configurations")


if __name__ == "__main__":
    main()
