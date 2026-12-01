# Synthetic Benchmark, November 30, 2026

Policy 2 implements the deterministic rolling-horizon Benchmark with fixed batch start weeks and lengths. The paired experiment crosses initial versus weekly ripening forecasts with lower versus higher domestic labor uncertainty. Both forecast treatments observe current conditions and replan every week. Each pair shares a realized season. The domestic retention mean is 0.85 in both uncertainty conditions.

## Results and validation

All 1,024 policy-season runs passed the independent audit, covering 11,264 implemented weeks. The 54 solver and simulator tests passed. The recreation matched the saved study on finalized orders and audited season outcomes. Every required batch hired one worker. Weekly ripening forecasts raised mean seasonal contribution by $0.29 under lower domestic labor uncertainty and $0.12 under higher uncertainty.

| Record | Files |
| --- | --- |
| Frozen design and solver inputs | [Input table](inputs/input_table.csv), [forecast and model settings](inputs/effective_inputs.json), and [original appendix](inputs/Appendix_A_B_Review_Nov_25_Morning.tex) |
| Reproducibility | [Input and source fingerprints](inputs/freeze_manifest.json), [realized path hashes](inputs/season_path_hashes.csv), [executed source](inputs/frozen_simulation_source.zip), [execution manifest](run/run_manifest.json), and [seed-order check](seed_order_check.json) |
| Outcome and solver records | [1,024 season outcomes](season_summary.csv), [paired effects](paired_forecast_effects.json), [audit summary](benchmark_summary.json), and [solver certification counts](solver_status_counts.csv) |
| Weekly traces | [256 compressed records](run/benchmark_factorial), each containing all four treatment cells for a season ID |
| Diagnostic figures | [Crop and backlog](figures/weekly-crop-harvest-and-backlog.png), [labor and orders](figures/weekly-labor-hours-and-orders.png), and [solver and contribution](figures/solver-and-contribution.png) |
| Run dashboard | [Weights & Biases](https://forge.coreweave.com/wandb/sanchitadaskgp-university-of-washington/harvest-staffing-analysis/runs/lmgmrocs) |

The archived source and fingerprints record the original execution, including its original package path. The commands below use the current package layout and compare the new outcomes against the archived run.

## Reproduce this experiment

Follow [the repository setup](../../README.md) and run from the repository root. Use a fresh output directory for each independent recreation.

```sh
mkdir -p results/benchmark_reproduced
python -m pytest -q --junitxml=results/benchmark_reproduced/validation.xml
python study/recreate_benchmark.py \
  --appendix experiments/policy-2-benchmark-forecast-updates/inputs/Appendix_A_B_Review_Nov_25_Morning.tex \
  --validation results/benchmark_reproduced/validation.xml \
  --output results/benchmark_reproduced \
  --reference experiments/policy-2-benchmark-forecast-updates/run --workers 5
python study/benchmark_diagnostics.py results/benchmark_reproduced --figures-only
```

The master seed and Gurobi seed are both `20261129`. The [assumption register](../../study/BENCHMARK_RECREATION.md) describes the generator, tie-breaking, and audit tolerances.
