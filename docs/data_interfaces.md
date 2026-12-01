# Data and policy interfaces

The paper uses synthetic seasons and two restricted crop-profile scenario banks. To run the dated-vintage or fitted-model designs, retain the reviewed mathematical domains and supply versioned inputs.

## Quantile coefficients

A JSON file contains `levels`, `coefficients[horizon][quantile][predictor]`, and `provenance`. The predictor order is `(1, issue_week, weather..., previous_forecast, last_published_revision)`. Include horizon zero. Set `generator.coefficients_file` to its path. `fit_quantiles` fits the pinball objective from explicit horizon-specific `(X,y)` training arrays and rejects rank-deficient designs. It does not silently create horizon/target covariates.

Optional `generator.weather_file` is a JSON array with dimensions `(record, week_index, weather_feature)`, including the unused zero index and all calendar weeks. Weather feature dimensions must match coefficients. Record selection is independent of the quantile and domestic innovation streams.

## Paired historical replay

Set `generator.method` to `bootstrap` and provide `generator.records_file`. The file is a JSON list of serialized `SeasonPath` records. Each includes `observations`, `initial_forecasts`, `initial_revisions`, `generator`, `metadata`, `path_id`, and `split`. Each observation has `week`, `ripe`, `domestic`, `forecasts`, `weather`, and `lagged_revisions`; the simulator resamples domestic retention independently under the baseline law. Preserve actual ripening, as-issued forecasts and weather within the same record. Do not resample individual targets independently.

Initial issues -1 and 0 are represented by `initial_forecasts` (issue 0) and `initial_revisions`; issue -1 is their difference. Both forecasts must be nonnegative. Every current forecast array contains positive-horizon harvest targets only; past/current targets and targets outside harvest are zero. Its length is `final_week+1`.

## Policy interface

`decide(State) -> Decision(action, diagnostics, passes, provisional_plan)`. `State` is immutable. A private `SeasonPath` is never an argument or field. A policy may use its own regime/model/settings and a separate private random stream if declared. It returns only current operations and orders whose finalization is now. Future planned orders are diagnostic records, never binding state updates.

## Additional models

The implemented protected policy uses a finite set of ripening scenarios with one current action and shared planned hiring. Crop-specific backlog, minimum-hour guarantees, other weather effects, and a deeper scenario tree require revised formulations. See the study assumption register for the comparison that was run.
