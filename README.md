# Harvest Staffing under Ripening and Labor Uncertainty

**Talk** (link pending) · **Slides** (link pending) · **Poster** (link pending)

This repository contains the model, tests, and experiments for a study of advance hiring and weekly harvest decisions. We compare staffing policies as ripening forecasts change and domestic worker availability remains uncertain.

## Repository map

```mermaid
flowchart LR
    A["Study design and seeds<br/>study/design.json"] --> B["Experiment runner<br/>study/run_experiments.py"]
    C["Staffing model and policies<br/>src/harvest_staffing_model/"] --> B
    D["Model equations and checks<br/>docs/ and tests/"] --> C
    E["Input formats and data access<br/>data/"] --> A
    B --> F["Local run outputs<br/>results/"]
    F --> G["Analysis and plotting<br/>study/"]
    G --> H["Archived runs, tables, and figures<br/>experiments/"]
```

**Start with the [archived synthetic Benchmark](experiments/policy-2-benchmark-forecast-updates).** Its run record links the frozen inputs, 1,024 season outcomes, weekly traces, figures, and Weights & Biases dashboard. To inspect the model, use the [equation-to-code map](docs/equation_to_code.csv) alongside the [reviewed appendix](docs/Appendix_A_B_Review.tex).

## Folder hierarchy

The tree shows the main tracked files and where to find the Benchmark inputs, traces, and figures.

```text
harvest-staffing-experiments/
├── data/
│   └── README.md
├── docs/
│   ├── Appendix_A_B_Review.tex
│   ├── data_interfaces.md
│   └── equation_to_code.csv
├── experiments/
│   └── policy-2-benchmark-forecast-updates/
│       ├── inputs/
│       │   ├── Appendix_A_B_Review_Nov_25_Morning.tex
│       │   ├── design.json
│       │   ├── effective_inputs.json
│       │   ├── freeze_manifest.json
│       │   ├── frozen_simulation_source.zip
│       │   ├── input_table.csv
│       │   └── season_path_hashes.csv
│       ├── run/
│       │   ├── benchmark_factorial/
│       │   │   ├── 00000.json.gz
│       │   │   ├── …
│       │   │   └── 00255.json.gz
│       │   └── run_manifest.json
│       ├── figures/
│       │   ├── solver-and-contribution.png
│       │   ├── weekly-crop-harvest-and-backlog.png
│       │   └── weekly-labor-hours-and-orders.png
│       ├── README.md
│       ├── benchmark_summary.json
│       ├── paired_forecast_effects.json
│       └── season_summary.csv
├── src/
│   └── harvest_staffing_model/
│       ├── information/
│       ├── optimization/
│       ├── policies/
│       ├── simulator.py
│       └── validation.py
├── study/
│   ├── ASSUMPTIONS.md
│   ├── BENCHMARK_RECREATION.md
│   ├── analyze.py
│   ├── benchmark_diagnostics.py
│   ├── design.json
│   ├── recreate_benchmark.py
│   ├── run_cutoff_factorial.py
│   ├── run_experiments.py
│   ├── run_sensitivity.py
│   └── season_design.py
├── tests/
│   ├── README.md
│   ├── test_model.py
│   ├── test_model_cases.py
│   └── test_reviewed_appendix.py
├── .gitattributes
├── .gitignore
├── README.md
├── pyproject.toml
└── requirements.lock.txt
```

## Citation

Use this working-paper entry once the author list and publication details are confirmed.

```bibtex
@unpublished{harvest_staffing,
  author = {AUTHOR LIST},
  title  = {Harvest Staffing under Ripening and Labor Uncertainty},
  year   = {YEAR},
  note   = {Working paper}
}
```

## Setup

Use Python 3.12 and a working Gurobi 13 license. Run the remaining commands from the repository root with the virtual environment active.

```sh
git clone https://github.com/fructose/harvest-staffing-experiments.git
cd harvest-staffing-experiments
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install gurobipy==13.0.3 numpy==1.26.4 scipy==1.13.1 pandas==2.2.2 matplotlib==3.9.2 pytest==7.4.4 wandb==0.31.2
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WANDB_MODE=disabled
```

## Evaluation

| Experiment | Question | Where to start |
| --- | --- | --- |
| Synthetic Benchmark | Do weekly updates change advance orders or seasonal contribution at two levels of domestic labor uncertainty? | [Archived run and exact reproduction command](experiments/policy-2-benchmark-forecast-updates#reproduce-this-experiment) |
| Other study designs | What changes under flexible contracts, shorter lead times, fewer forecast updates, or extreme weather? How do the policies compare on a common contract window? | [Design and sample sizes](study/design.json) · [Runner](study/run_experiments.py) |
| Sensitivity and cutoff follow-up | How do attrition, productivity, and later hiring cutoffs affect the results? | [Sensitivity runner](study/run_sensitivity.py) · [Cutoff runner](study/run_cutoff_factorial.py) |

Run the Benchmark comparison on the full synthetic sample with the command below. See the archived run for the workflow that freezes inputs and compares the new output to the saved results.

```sh
python study/run_experiments.py --groups benchmark_factorial --workers 5 \
  --output results/benchmark
```

## Training

Policy 2 solves a deterministic optimization problem each week using current observations and the latest eligible forecast. The synthetic experiments draw from the generator in [`study/season_design.py`](study/season_design.py) using the parameters and seeds in [`study/design.json`](study/design.json).

For a forecast model fitted to authorized training data, [`fit_quantiles`](src/harvest_staffing_model/information/forecasts.py#L59) is the Python entry point. The [data interface](docs/data_interfaces.md#quantile-coefficients) specifies the training arrays and the format for saving coefficients.

## Testing

```sh
python -m pytest -q
python study/run_experiments.py --groups benchmark_factorial --smoke --workers 1 \
  --output results/smoke
```

The [test inventory](tests/README.md) explains the expected answers and edge cases. The smoke run uses four season IDs and checks all four treatment combinations for each ID.

## Plots and Visualization

Regenerate the Benchmark diagnostics from the archived weekly traces. Copy the archive to `results/` so the plotting script writes its output there.

```sh
mkdir -p results/benchmark-plot-review
cp -R experiments/policy-2-benchmark-forecast-updates/. results/benchmark-plot-review/
python study/benchmark_diagnostics.py results/benchmark-plot-review --figures-only
```

The script writes three PNGs under `results/benchmark-plot-review/diagnostics/`. View the archived [crop and backlog](experiments/policy-2-benchmark-forecast-updates/figures/weekly-crop-harvest-and-backlog.png), [labor and orders](experiments/policy-2-benchmark-forecast-updates/figures/weekly-labor-hours-and-orders.png), and [solver and contribution](experiments/policy-2-benchmark-forecast-updates/figures/solver-and-contribution.png) plots on GitHub, or explore the logged run in [Weights & Biases](https://forge.coreweave.com/wandb/sanchitadaskgp-university-of-washington/harvest-staffing-analysis/runs/lmgmrocs). For the full study, [`study/analyze.py`](study/analyze.py) combines results across the experiment groups and builds the manuscript exhibits.

## FAQ

**Where are grower records and calibration files?**

Grower agreements govern access. The [data access notes](data/README.md) explain how authorized researchers supply inputs from the approved research workspace.

**Where do I find the seed and exact inputs for a run?**

Open the run record under [`experiments/`](experiments). For the Benchmark, the [input table](experiments/policy-2-benchmark-forecast-updates/inputs/input_table.csv) gives the effective settings and the [freeze manifest](experiments/policy-2-benchmark-forecast-updates/inputs/freeze_manifest.json) fingerprints the inputs and code.

**Where do new outputs go?**

Scripts write local outputs under `results/` by default or to the path you pass. For a run you want to archive, follow the example in [`experiments/policy-2-benchmark-forecast-updates/`](experiments/policy-2-benchmark-forecast-updates).

## Acknowledgements

*Project acknowledgements and funding details to be added.*

## Contributions

Use an issue for a question or proposed change and a pull request for code or documentation. For a new experiment, include the question, configuration, seed, code fingerprint, validation status, and a link to the results. Record any changes to model assumptions in the [assumption register](study/ASSUMPTIONS.md).

## License

*License selection pending.* Contact the maintainers about reuse or redistribution.

## Contact

* Sanchita Das, contact email: sanchitadaskgp@gmail.com. Repository members can use [GitHub Issues](https://github.com/fructose/harvest-staffing-experiments/issues) for questions about the code or experiments.
