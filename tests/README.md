# Model test cases: inputs and expected answers

These are small verification cases for the reviewed model. Their expected
answers are calculated before solving. They are separate from policy-comparison
experiments and do not use previously saved experiment results as the answer key.

Run the complete suite on the Mac:

```bash
cd "$HOME/Downloads/Harvest_Staffing_Project/code"
.venv/bin/python -m pytest tests -v
```

## Worked cases that solve the Gurobi model

Unless changed below, one worker supplies four regular hours per week, overtime
is zero, productivity is one tree-equivalent per productive hour, wages are one
currency unit per paid hour, fresh price is 10, late price is 8, hiring costs
one per guest worker, and retention is 1 as a deterministic limiting check.
These are normalized test inputs, not farm calibration values.

| Case | Inputs and rule being checked | Expected answer |
|---|---|---|
| Baseline hand calculation | Weeks 3–4 each have 8 newly ripe units; one domestic worker; one required guest batch covering both weeks. | Hire 1 guest; harvest 16 fresh; profit = 160 − 16 wages − 1 hiring = **143**. Existing test in `test_model.py`. |
| Sufficient domestic capacity | Four domestic workers; 8 ripe units in each of weeks 3–4; optional guest batches. | Hire no guests; harvest 16 fresh; profit **144**. |
| Zero domestic availability | No domestic workers; required batch serves 8 units in each of weeks 3–4. | Hire 2 guests; profit = 160 − 16 − 2 = **142**. |
| Hiring lead time | Eight units ripen in week 3; no domestic workers; required order is finalized in week 3 but available in weeks 4–5. | No week-3 harvest; closing backlog 8; harvest 4 late in each of weeks 4–5; profit **55**. |
| Fresh → backlog → late | Eight units ripen in week 3, none in week 4; one domestic worker; guest hiring costs 100. | Harvest 4 fresh in week 3, carry 4, harvest those 4 late in week 4; profit **64**. |
| Binding seasonal allowance | Previous case with an allowance of 6. | Spend 4 in week 3; carry allowance 2; harvest only 2 late in week 4; terminal backlog 2; total outlay 6; profit **50**. |
| Overlapping binding contracts | Two inherited one-worker contracts cover weeks 3–4; no domestic workers; support cost 2 per active worker-week. | Guest availability 2; support cost 4 each active week; no repeated hiring charge; profit **136**. |
| Two hiring cutoffs and a forecast update | Required batches cover weeks 3–4 and 5–6, with cutoffs 2 and 4. Initial forecasts are 4 ripe units per harvest week. In one path, a week-3 update raises weeks 5–6 forecasts to 8 each. | First order remains **1 worker in both paths**. Second order is **1 worker in the low path, 2 in the updated path**. Profits **142** and **213**. |
| Enumerated Benchmark with overlap | Two required batches overlap in weeks 4–5. Enumerate all nine size pairs, price regular and overtime hours independently, and charge hiring and active-week support. | Unique sizes **1 and 2**, contribution **343**. |
| Profitable domestic overtime before guest arrival | Five units ripen in week 3. One domestic worker supplies four regular hours and one overtime hour. The required guest batch starts in week 4. | Harvest 5 fresh in week 3 using one domestic overtime hour, contribution **43.50**. |

The nine worked cases beyond the original baseline are in `test_model_cases.py`. All require a complete
season, a feasible implemented action at every week, and a fully numerically
certified hierarchy. Money and continuous quantities are checked within an
explicit tolerance because the numerical hierarchy protects objectives within
the declared tolerances.

## Force an illegal choice and require Gurobi to reject it

The same file also fixes variables to forbidden values and solves for
feasibility. The expected status is **INFEASIBLE** in each case. These tests
check Gurobi's actual rows and bounds, rather than only our separate checker.

| Forced violation | Why it must be infeasible | Appendix B |
|---|---|---|
| Positive late harvest with zero opening backlog | Late harvest cannot use this week's newly ripe trees. | B.15d |
| Schedule a guest worker before any binding guest contract is active | A current order does not create current capacity. | B.10, B.17d |
| Positive harvest with zero productive hours in both pools | Harvest must equal productivity times productive hours. | B.16 |
| Positive overtime when its limit is zero | Scheduled workers cannot exceed the overtime-hour limit. | B.18d |
| Productive guest work with zero domestic productive hours despite available domestic regular capacity | Guest use triggers the domestic productive-priority requirement. | B.19–B.20 |
| Select two current windows for the same optional candidate | One candidate can select at most one window. | B.4b |

## Other existing checks and their scope

`test_model.py` also covers zero crop across all five regimes, an unaffordable
required contract, current integer/future continuous schedules, fractional
tree-equivalents, terminal charging once, support costs for unscheduled guests,
invalid binding histories, and solver interruption/fallback.

The information test now compares actions **at the actual week-2 hiring
cutoff**, with a nonzero order. The earlier week-1 version was weak because no
order or harvest was eligible then. Two private futures with the same observed
information must produce the same current order.

Forecast generation, seeds, quantile fitting, CVaR, fixed-volume shifts, and
checkpoint/resume have separate checks. They count toward the complete test
suite but are not additional hand-calculated staffing cases.

## What this does and does not establish

The tests verify selected known answers and forbidden choices in the coded
model. The saved-output audit additionally checks every selected experiment
path's physical and accounting consistency. Neither is an empirical validation
of the crop/labor assumptions or a proof of optimality for the stochastic
control problem.

Further useful verification includes additional binding-budget cases involving
future support obligations.
