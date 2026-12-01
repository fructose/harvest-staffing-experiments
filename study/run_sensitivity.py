"""Secondary Policy 2 sensitivities using the same external random streams."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import argparse
import gzip
import json
from pathlib import Path

import run_experiments as core
from season_design import synthetic_path


def evaluate(job):
    season, directory = job
    cases = {
        "retention_070": replace(core.BASE, retention=.70),
        "retention_085": core.BASE,
        "retention_095": replace(core.BASE, retention=.95),
        "productivity_080": replace(core.BASE, productivity=.8 * core.BASE.productivity),
        "productivity_120": replace(core.BASE, productivity=1.2 * core.BASE.productivity),
    }
    cells = {}
    for name, inputs in cases.items():
        path = synthetic_path(inputs, core.CONFIG, "secondary_sensitivity", season)
        for regime in (core.BENCH, core.ADAPT):
            core.run_cell(cells, f"{name}:{regime.value}", inputs, regime, path)
    output = directory / f"{season:05d}.json.gz"
    temporary = output.with_suffix(".tmp")
    with gzip.open(temporary, "wt") as f:
        json.dump(cells, f, separators=(",",":"), allow_nan=False)
    temporary.replace(output)
    return sum(cell["outcome"]["validated"] for cell in cells.values())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--seasons", type=int, default=80)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    jobs = [(i,args.output) for i in range(args.seasons)]
    with ProcessPoolExecutor(args.workers, initializer=core.init_worker, initargs=(None,None)) as pool:
        valid = sum(pool.map(evaluate,jobs,chunksize=1))
    print(f"Sensitivity: {valid}/{10*args.seasons} validated seasons/configurations", flush=True)


if __name__ == "__main__":
    main()
