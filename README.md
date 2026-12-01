# Harvest Staffing Experiments

Code and experiment archive for *Harvest Staffing under Ripening and Labor Uncertainty*. The study compares advance hiring and harvest policies as ripening forecasts evolve and domestic labor availability changes.

## Experiment catalog

| Experiment | Question | Where to start |
| --- | --- | --- |
| Synthetic Benchmark, November 30, 2026 | Do weekly ripening updates change advance orders or realized contribution at two levels of domestic labor uncertainty? | [Run record, frozen inputs, and figures](experiments/benchmark-2026-11-30) |
| Other study designs | Fully Adaptive hiring, hiring lead time, forecast frequency, across-season performance, tail risk, and comparison on a common contract window | [Design](study/design.json), [study runner](study/run_experiments.py), and [analysis](study/analyze.py) |
| Sensitivity and cutoff follow-up | How do attrition, productivity, and later cutoffs change the results? | [Sensitivity runner](study/run_sensitivity.py) and [cutoff runner](study/run_cutoff_factorial.py) |

## Setup and first run

Use Python 3.12 and a working Gurobi 13 license.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install gurobipy==13.0.3 numpy==1.26.4 scipy==1.13.1 pandas==2.2.2 matplotlib==3.9.2 pytest==7.4.4 wandb==0.31.2
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WANDB_MODE=disabled
python -m pytest -q
python study/run_experiments.py --groups benchmark_factorial --smoke --workers 1 --output results/smoke
```

The [Benchmark run record](experiments/benchmark-2026-11-30) contains the full reproduction command, report, and archived results.

## Repository layout

| Directory | Contents |
| --- | --- |
| [src/harvest_staffing](src/harvest_staffing) | Harvest simulator, Gurobi model, three policies, and independent checks |
| [study](study) | Experiment design and seeds, runners, analysis, and plotting code |
| [experiments](experiments) | Archived experiment inputs, results, figures, and run records |
| [tests](tests) | Solver and simulator validation cases |
| [docs](docs) | [Reviewed model](docs/Appendix_A_B_Review.tex), [equation-to-code map](docs/equation_to_code.csv), and [data interfaces](docs/data_interfaces.md) |
| [data](data) | Input access and placement notes |

Record each archived experiment in the catalog with its question, configuration, seed, code fingerprint, validation status, and outputs. The generated `results/` directory is for local runs. The [model-to-code assumptions](study/ASSUMPTIONS.md) document the shared implementation choices.

## Data access

The archive starts with synthetic inputs and results. The grower agreements govern access to empirical files and outputs. Store those in the approved research workspace and use the [data instructions](data/README.md) for authorized runs.
