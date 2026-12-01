"""Forecast diagnostics; synthetic diagnostics do not establish empirical validity."""

import numpy as np
import pandas as pd


def forecast_diagnostics(paths):
    records = []
    for path in paths:
        actual = {o.week: o.ripe for o in path.observations}
        for obs in path.observations:
            for target in range(obs.week + 1, len(obs.forecasts)):
                if obs.forecasts[target] > 0 or actual[target] > 0:
                    error = obs.forecasts[target] - actual[target]
                    records.append(
                        {
                            "path_id": path.path_id,
                            "issue": obs.week,
                            "target": target,
                            "horizon": target - obs.week,
                            "forecast": obs.forecasts[target],
                            "actual": actual[target],
                            "error": error,
                        }
                    )
    frame = pd.DataFrame(records)
    if frame.empty:
        return frame, pd.DataFrame()
    by_horizon = (
        frame.groupby("horizon")["error"]
        .agg(
            n="count",
            bias="mean",
            mae=lambda x: np.abs(x).mean(),
            rmse=lambda x: np.sqrt(np.square(x).mean()),
        )
        .reset_index()
    )
    return frame, by_horizon
