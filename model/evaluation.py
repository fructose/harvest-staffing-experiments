"""Realized outcomes, paired estimators, and empirical tail statistics."""

import numpy as np
from scipy.stats import t as student_t


def cvar(losses, alpha=0.95):
    """Empirical CVaR via the convex finite-sample definition; ties are valid."""
    x = np.asarray(losses, float)
    if len(x) == 0 or not np.isfinite(x).all() or not 0 < alpha < 1:
        raise ValueError("Finite loss vector and alpha inside (0,1) required")
    eta = float(np.quantile(x, alpha, method="higher"))
    return float(eta + np.maximum(x - eta, 0).mean() / (1 - alpha))


def summarize(outcomes, targets=None):
    full = [r for r in outcomes if r["completed"]]
    result = {
        "requested_paths": len(outcomes),
        "completed_paths": len(full),
        "failed_paths": sum(r["failed"] for r in outcomes),
        "unconditional_profit_available": len(full) == len(outcomes),
        "profit_mean_ci_low": None,
        "profit_mean_ci_high": None,
    }
    # Target success is the composite event "completed AND met target".
    # An incomplete season counts as a miss without inventing its profit.
    for name, threshold in (targets or {}).items():
        if name == "profit_min":
            result["profit_target_success"] = (
                (
                    sum(r["completed"] and r["profit"] >= threshold for r in outcomes)
                    / len(outcomes)
                )
                if outcomes
                else None
            )
        elif name == "fresh_fraction_min":
            eligible = [r for r in outcomes if r["total_ripe"] > 0]
            result["fresh_target_success_nonzero_volume"] = (
                (
                    sum(
                        r["completed"] and r["fresh"] / r["total_ripe"] >= threshold
                        for r in eligible
                    )
                    / len(eligible)
                )
                if eligible
                else None
            )
    result["targets_failure_convention"] = (
        "incomplete season counts as miss; profit stays undefined"
    )
    if not full:
        return result
    x = np.asarray([r["profit"] for r in full])
    result["summary_population"] = (
        "all_requested_paths"
        if len(full) == len(outcomes)
        else "completed_paths_only_incomplete_evaluation"
    )
    result.update(
        profit_mean=float(x.mean()),
        profit_std=float(x.std(ddof=1)) if len(x) > 1 else None,
        profit_q05=float(np.quantile(x, 0.05, method="linear")),
        profit_worst05_mean=-cvar(-x),
        loss_cvar95=cvar(-x),
    )
    if len(x) > 1:
        half = float(student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
        result.update(
            profit_mean_ci_low=float(x.mean() - half),
            profit_mean_ci_high=float(x.mean() + half),
        )
    for key in (
        "worker_weeks",
        "guest_hires",
        "outlay",
        "terminal_backlog",
        "overtime_hours",
        "runtime_seconds",
        "hierarchy_incomplete_calls",
        "max_fresh_capacity_worker_deficit",
        "fresh_capacity_deficit_worker_weeks",
    ):
        result[key + "_mean"] = float(np.mean([r[key] for r in full]))
    fractions = [r["fresh"] / r["total_ripe"] for r in full if r["total_ripe"] > 0]
    result["fresh_fraction_mean"] = float(np.mean(fractions)) if fractions else None
    result["zero_volume_paths"] = sum(r["total_ripe"] == 0 for r in full)
    return result


def paired(first, second):
    a, b = ({r["path_id"]: r for r in seq} for seq in (first, second))
    if len(a) != len(first) or len(b) != len(second) or set(a) != set(b):
        raise ValueError(
            "Paired comparisons require identical unique requested path IDs"
        )
    if any(a[k]["path_hash"] != b[k]["path_hash"] for k in a):
        raise ValueError("Paired comparison external path hashes do not match")
    if not all(a[k]["completed"] and b[k]["completed"] for k in a):
        return {
            "matched_paths": len(a),
            "complete": False,
            "reason": "incomplete_requested_paths",
        }
    d = np.asarray([a[k]["profit"] - b[k]["profit"] for k in sorted(a)])
    half = (
        float(student_t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        if len(d) > 1
        else None
    )
    return {
        "matched_paths": len(d),
        "complete": True,
        "mean_difference": float(d.mean()),
        "ci95_low": float(d.mean() - half) if half is not None else None,
        "ci95_high": float(d.mean() + half) if half is not None else None,
        "std_difference": float(d.std(ddof=1)) if len(d) > 1 else None,
    }
