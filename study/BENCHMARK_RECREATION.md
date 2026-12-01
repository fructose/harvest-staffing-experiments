# Benchmark recreation

This run recreates the synthetic four-week-lead-time Benchmark from the paper. Policy 2 solves the remaining-season Gurobi MILP each week. The recreation driver reuses the model, simulator, and independent audit in the replication package.

## Formulation and verification

The freeze includes the exact `Appendix_A_B_Review_Nov_25_Morning.tex` source. Appendix A specifies orders, crop balances, labor priority, and costs. Appendix B specifies the weekly lookahead and tie-breaking. The archived Manuscript's Appendix E sets out the validation protocol. EC.6 summarizes the checks in the assembled paper. The executable cases and hand calculations appear in [the test inventory](../tests/README.md).

The recreation adds two checks to the existing suite. Nine possible batch-size pairs in a two-window Benchmark give a unique optimum of one worker in the first batch and two in the second, with contribution 343. In a separate case, the grower uses one domestic overtime hour before the guest batch arrives and earns contribution 43.50. The tests use constructed inputs.

## Assumptions frozen before solving

| Area | Assumption |
| --- | --- |
| Scope | This run reproduces the paper's synthetic benchmark factorial. It uses no grower records, historical forecast vintages, or newly fit parameters. It measures implementation and replication. |
| Calendar and orders | Planning weeks 1–11 and harvest weeks 6–11. Benchmark requires all three batches in weeks 6–11, 8–11, and 10–11, inclusive. Four weeks of lead time gives cutoffs 2, 4, and 6. Each required order contains 1–10 workers. No orders enter the initial state. |
| Crop and forecasts | The prespecified 100-tree-equivalent profile receives a seasonal volume multiplier and within-pair timing shocks. Two imperfect signals per pair revise forecasts on their issue dates. This run applies zero ripening compression. |
| Domestic labor | Five workers at harvest start. Both uncertainty conditions have mean weekly retention 0.85. Low uncertainty uses independent retention, and high uncertainty uses a shared weekly beta propensity with within-week retention correlation 0.25. |
| Capacity and priority | The synthetic worker supplies up to four regular hours and one overtime hour. Both pools use the same productivity and hourly wage. Positive foreign productive hours require scheduling all available domestic workers and using their regular productive capacity. |
| Cash and harvest | Initial backlog is zero. New-order costs enter at finalization, support costs enter in active contract weeks, and lost-crop charges enter once at harvest close. The synthetic base case has no expenditure cap, minimum harvest target, or guaranteed minimum paid hours. |
| Information treatments | Both arms observe the current week and replan weekly. The initial-forecast arm retains issue-week-zero ripening forecasts for future weeks. The weekly arm uses the latest release. Both arms use the same domestic forecasting rule and realized path within a pair. |
| Seed hierarchy | The master seed is `20261129`, the seed in the paper's design. The scenario generator derives NumPy streams with SHA-256 of `harvest-v1\|split\|season_id\|source` and `SeedSequence` with the master seed. Crop volume, crop timing, the early and late signals, individual retention, and the weekly propensity each use named streams. Worker process ordering and policy choices never advance those streams. |
| Solver | Gurobi 13.0.3 uses seed `20261129`, one solver thread per process, a 20-second weekly limit, and the numerical guards in the frozen effective inputs. The weekly rule maximizes contribution before minimizing planned worker-weeks and new hires, then breaks ties on the current action. |
| Validation and pairing | Season IDs 0–255 yield 256 seasons per uncertainty condition and two forecast arms per season. The recreation checks the frozen path hash, validates each current action, and independently audits the realized ledger. Reference parity requires identical orders and absolute deviations at most `1e-4` on reported season outcomes. |
| Reporting | The diagnostics select the lowest and lower-median realized contribution among seasons in the weekly-forecast arm of each domestic uncertainty condition. Season ID breaks ties. The paired summaries and exported tables use all season runs. |

## Repeat the run

From `replication/`, use the licensed Python 3.12 environment with the pinned dependencies. Use a new output directory for each independent recreation.

```sh
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WANDB_MODE=disabled
mkdir -p results/benchmark_recreation_review
python -m pytest -q -p no:cacheprovider \
  --junitxml=results/benchmark_recreation_review/validation.xml
python study/recreate_benchmark.py \
  --appendix /path/to/Appendix_A_B_Review_Nov_25_Morning.tex \
  --validation results/benchmark_recreation_review/validation.xml \
  --output results/benchmark_recreation_review \
  --reference results/study --workers 5
```

`inputs/input_table.csv` lists the resolved values. `inputs/season_path_hashes.csv` identifies the complete external paths. `inputs/freeze_manifest.json` fingerprints the exact appendix, input files, validation report, and engine. The driver extracts the frozen source archive and executes the copy, then checks the executed source and design hashes. `benchmark_summary.json` records the audit and reference comparison. `season_summary.csv` gives one row per season and treatment, and `run/benchmark_factorial/` retains the weekly records.

The seed-order check reran season IDs 255, 127, 37, and 0 in reverse order with one worker process. All 16 season-treatment checks reproduced the path fingerprints and finalized orders, with season outcomes within the audit tolerance. See `seed_order_check.json` in the completed run.

## Generate the diagnostics

From `replication/`, using the licensed Python environment and its Weights & Biases SDK, run

```sh
WANDB_MODE=offline WANDB_ERROR_REPORTING=false \
  python study/benchmark_diagnostics.py results/benchmark_recreation_review
```

The SDK writes an offline run with the diagnostic plots and tables. The `diagnostics/` directory also contains the PNGs, full weekly and finalized-order CSVs, paired estimates, and the path to the local run in `tracking_status.json`.
