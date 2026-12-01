# Input data

The synthetic generator uses [the study design](../study/design.json). Each archived experiment specifies its effective inputs and seeds. See [the data interfaces](../docs/data_interfaces.md) for forecast and historical replay formats.

For authorized grower-derived experiments, supply the calibration file from the approved research workspace with `study/run_experiments.py --calibration /path/to/calibration_from_workbook.json --groups data_informed --output /path/to/internal/results`. Keep grower records, calibration files, and detailed empirical outputs in that workspace. Git ignores local files in this directory.
