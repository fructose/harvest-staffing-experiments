"""Recreate tables and scientific figures from saved outcomes, without solving."""

from pathlib import Path
import json
import textwrap
import gzip
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .evaluation import paired

PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]
FIGURE_NOTE = "Synthetic engineering experiment"


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "axes.prop_cycle": plt.cycler(color=PALETTE),
        }
    )


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.text(0.5, -0.045, FIGURE_NOTE, ha="center", va="top", fontsize=7, color="0.35")
    fig.savefig(folder / (name + ".pdf"))
    fig.savefig(folder / (name + ".png"), dpi=240)
    plt.close(fig)


def report(directories, output):
    global FIGURE_NOTE
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    figures = output / "figures"
    tables = output / "tables"
    tables.mkdir(exist_ok=True)
    runs = []
    for directory in directories:
        d = Path(directory)
        c = json.loads((d / "config.json").read_text())
        s = json.loads((d / "summary.json").read_text())
        f = pd.read_csv(d / "season_outcomes.csv")
        # A report is explicit about stage, calibration and failed-path population.
        runs.append({"directory": d, "config": c, "summary": s, "outcomes": f})
    summary = pd.DataFrame(
        [
            {
                **r["summary"],
                "regime": r["config"]["regime"],
                "policy": r["config"]["policy"],
                "experiment_id": r["config"]["experiment_id"],
                "stage": r["config"]["stage"],
                "lead_time": r["config"]["inputs"]["lead_time"],
                "retention": r["config"]["inputs"]["retention"],
                "revision_scale": r["config"]["generator"].get("revision_scale"),
                "dependence": r["config"]["generator"].get("dependence", 0),
                "fresh_target_success": r["summary"].get(
                    "fresh_target_success_nonzero_volume"
                ),
            }
            for r in runs
        ]
    )
    summary.to_csv(tables / "T3_performance.csv", index=False)
    counts = sorted(set(int(r["summary"]["requested_paths"]) for r in runs))
    calendars = sorted(set(r["config"]["inputs"]["final_week"] for r in runs))
    FIGURE_NOTE = (
        "Synthetic engineering data | "
        + ", ".join(sorted(set(r["config"]["stage"] for r in runs)))
        + " | seasons per run: "
        + ", ".join(map(str, counts))
        + " | calendar weeks: "
        + ", ".join(map(str, calendars))
    )
    comparison = []
    for a in runs:
        for b in runs:
            if a is b:
                continue
            ca, cb = a["config"], b["config"]
            baseline = (
                cb["policy"] == "weekly_deterministic_lookahead"
                if ca["experiment_id"] == "E5"
                else cb["regime"] == "Benchmark"
            )
            if (
                not baseline
                or ca["experiment_id"] != cb["experiment_id"]
                or ca["inputs"] != cb["inputs"]
            ):
                continue
            if (
                ca["path_bank_sha256"] != cb["path_bank_sha256"]
                or ca["stage"] != cb["stage"]
            ):
                continue
            result = paired(
                a["outcomes"].to_dict("records"), b["outcomes"].to_dict("records")
            )
            comparison.append(
                {
                    "run_id": a["summary"]["run_id"],
                    "regime": ca["regime"],
                    "baseline_run_id": b["summary"]["run_id"],
                    "experiment_id": ca["experiment_id"],
                    **result,
                }
            )
    contrasts = pd.DataFrame(comparison)
    contrasts.to_csv(tables / "paired_comparisons.csv", index=False)
    pd.DataFrame(
        [
            {
                "regime": r["config"]["regime"],
                "policy": r["config"]["policy"],
                "generator": r["config"]["generator"]["method"],
                "stage": r["config"]["stage"],
                "provenance": r["config"]["inputs"]["provenance"],
            }
            for r in runs
        ]
    ).to_csv(tables / "T1_regimes_and_policies.csv", index=False)
    parameters = []
    for r in runs:
        for key, val in r["config"]["inputs"].items():
            if isinstance(val, (int, float, str)):
                parameters.append(
                    {
                        "run_id": r["summary"]["run_id"],
                        "parameter": key,
                        "value": val,
                        "calibration": "synthetic engineering input",
                    }
                )
    pd.DataFrame(parameters).to_csv(tables / "T2_input_provenance.csv", index=False)
    style()
    eligible = summary[summary["experiment_id"] == "E1"]
    if len(eligible):
        fig, ax = plt.subplots(figsize=(8.2, 3.8))
        x = np.arange(len(eligible))
        mean = eligible["profit_mean"].to_numpy()
        low = eligible["profit_mean_ci_low"].fillna(eligible["profit_mean"])
        high = eligible["profit_mean_ci_high"].fillna(eligible["profit_mean"])
        ax.errorbar(
            x,
            mean,
            yerr=np.vstack((mean - low, high - mean)),
            fmt="o",
            capsize=4,
            color=PALETTE[0],
        )
        ax.set_xticks(x, [textwrap.fill(v, 20) for v in eligible["regime"]])
        ax.set_ylabel("Realized seasonal profit (synthetic currency units)")
        ax.set_title(
            "E1: mean profit and 95% mean intervals; "
            + str(int(eligible["requested_paths"].min()))
            + " seasons per run"
        )
        fig.tight_layout()
        save(fig, figures, "F1a_profit_by_regime")
        if len(contrasts) and "mean_difference" in contrasts:
            con = contrasts[
                (contrasts["experiment_id"] == "E1") & contrasts["complete"]
            ]
            if len(con):
                fig, ax = plt.subplots(figsize=(8.2, 3.8))
                x = np.arange(len(con))
                gain = con["mean_difference"].to_numpy()
                ax.errorbar(
                    x,
                    gain,
                    yerr=np.vstack(
                        (
                            gain - con["ci95_low"].fillna(con["mean_difference"]),
                            con["ci95_high"].fillna(con["mean_difference"]) - gain,
                        )
                    ),
                    fmt="o",
                    capsize=4,
                )
                ax.axhline(0, color="0.5", lw=0.8)
                ax.set_xticks(x, [textwrap.fill(v, 22) for v in con["regime"]])
                ax.set_ylabel("Paired profit gain versus Benchmark")
                ax.set_title("E1: matched-season gains with 95% paired intervals")
                fig.tight_layout()
                save(fig, figures, "F1b_paired_flexibility")
        fig, ax = plt.subplots(figsize=(6.5, 3.7))
        for i, r in enumerate(r for r in runs if r["config"]["experiment_id"] == "E1"):
            values = np.sort(
                r["outcomes"].loc[r["outcomes"]["completed"], "profit"].dropna()
            )
            if len(values):
                ax.step(
                    values,
                    np.arange(1, len(values) + 1) / len(values),
                    where="post",
                    label=r["config"]["regime"],
                    color=PALETTE[i % 5],
                )
        ax.set(
            xlabel="Realized seasonal profit",
            ylabel="Empirical cumulative probability",
            ylim=(0, 1),
        )
        ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        save(fig, figures, "F4_profit_distribution")
    lead = summary[summary["experiment_id"] == "E2"]
    if len(lead):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        for regime, part in lead.groupby("regime"):
            part = part.sort_values("lead_time")
            axes[0].plot(part["lead_time"], part["profit_mean"], "o-", label=regime)
            axes[1].plot(
                part["lead_time"], part["fresh_fraction_mean"], "o-", label=regime
            )
        axes[0].set(xlabel="Hiring lead time (weeks)", ylabel="Mean realized profit")
        axes[1].set(
            xlabel="Hiring lead time (weeks)", ylabel="Mean seasonal fresh fraction"
        )
        axes[1].legend(fontsize=6)
        fig.tight_layout()
        save(fig, figures, "F2_lead_time_response")
    stress = summary[summary["experiment_id"].isin(["E3", "E4"])]
    if len(stress):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        for regime, part in stress.groupby("regime"):
            part = part.sort_values("retention")
            axes[0].plot(part["retention"], part["profit_mean"], "o-", label=regime)
            axes[1].plot(
                part["retention"], part["fresh_target_success"], "o-", label=regime
            )
        axes[0].set(
            xlabel="Weekly domestic retention probability",
            ylabel="Mean realized profit",
        )
        axes[1].set(
            xlabel="Weekly domestic retention probability",
            ylabel="Fresh-harvest target attainment",
            ylim=(-0.03, 1.03),
        )
        axes[1].legend(fontsize=6)
        fig.tight_layout()
        save(fig, figures, "F5_operational_limits")
    policies = summary[summary["experiment_id"] == "E5"]
    if len(policies):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        x = np.arange(len(policies))
        axes[0].bar(x, policies["profit_mean"], color=PALETTE[: len(policies)])
        axes[1].bar(x, policies["runtime_seconds_mean"], color=PALETTE[: len(policies)])
        labels = [textwrap.fill(v.replace("_", " "), 24) for v in policies["policy"]]
        for ax in axes:
            ax.set_xticks(x, labels)
        axes[0].set_ylabel("Mean realized profit")
        axes[1].set_ylabel("Mean full-season runtime (seconds)")
        fig.tight_layout()
        save(fig, figures, "F6_policy_comparison")
    compute, weekly = [], []
    for r in runs:
        per_call = []
        # Read each saved path separately to keep memory bounded.
        for file in sorted((r["directory"] / "paths").glob("*.json.gz")):
            with gzip.open(file, "rt") as stream:
                record = json.load(stream)
            for row in record["trace"]:
                per_call.append(row["solver"].get("runtime_seconds", 0))
                weekly.append(
                    {
                        "run_id": r["summary"]["run_id"],
                        "path_id": row["path_id"],
                        "week": row["week"],
                        "regime": r["config"]["regime"],
                        "ripe": row["ripe"],
                        "capacity_deficit": row["fresh_capacity_worker_deficit"],
                        "backlog": row["transition"]["backlog"],
                    }
                )
        compute.append(
            {
                "run_id": r["summary"]["run_id"],
                "regime": r["config"]["regime"],
                "calls": len(per_call),
                "median_seconds": float(np.median(per_call)) if per_call else None,
                "p95_seconds": float(np.quantile(per_call, 0.95)) if per_call else None,
                "incomplete_calls": int(
                    r["outcomes"]["hierarchy_incomplete_calls"].sum()
                ),
                "failed_paths": int(r["outcomes"]["failed"].sum()),
            }
        )
    pd.DataFrame(compute).to_csv(tables / "T4_computation.csv", index=False)
    pd.DataFrame(weekly).to_csv(tables / "weekly_capacity_diagnostics.csv", index=False)
    # Select the lowest-profit complete path by a recorded rule, not visual appeal.
    if runs and not runs[0]["outcomes"].loc[runs[0]["outcomes"]["completed"]].empty:
        run = runs[0]
        done = run["outcomes"].loc[run["outcomes"]["completed"]]
        path_id = int(done.loc[done["profit"].idxmin(), "path_id"])
        with gzip.open(
            run["directory"] / "paths" / f"path-{path_id:05d}.json.gz", "rt"
        ) as f:
            record = json.load(f)
        tr = record["trace"]
        weeks = [r["week"] for r in tr]
        fig, axes = plt.subplots(4, 1, figsize=(9, 8), sharex=True)
        axes[0].plot(weeks, [r["ripe"] for r in tr], label="Newly ripe trees", lw=1.5)
        axes[0].plot(
            weeks, [r["action"]["fresh"] for r in tr], label="Fresh harvest", ls="--"
        )
        axes[0].set_ylabel("Tree equivalents")
        axes[0].legend(fontsize=8)
        axes[1].step(
            weeks,
            [r["domestic_available"] for r in tr],
            where="mid",
            label="Domestic available",
        )
        axes[1].step(
            weeks,
            [r["guest_available"] for r in tr],
            where="mid",
            label="Guest available",
        )
        axes[1].set_ylabel("Workers")
        axes[1].legend(fontsize=8)
        for row in tr:
            for order in row["action"]["orders"]:
                axes[2].plot(
                    [order["cutoff"], order["start"]],
                    [order["label"]] * 2,
                    ls=":",
                    color=PALETTE[0],
                )
                axes[2].plot(
                    [order["start"], order["end"] + 1],
                    [order["label"]] * 2,
                    lw=5,
                    color=PALETTE[2],
                )
                axes[2].scatter(
                    order["cutoff"], order["label"], marker="v", color=PALETTE[0], s=20
                )
        axes[2].set_ylabel("Finalized batch label")
        labels = sorted({o["label"] for r in tr for o in r["action"]["orders"]})
        axes[2].set_yticks(labels)
        axes[3].plot(
            weeks, [r["transition"]["backlog"] for r in tr], label="Closing backlog"
        )
        axes[3].plot(
            weeks, [r["action"]["late"] for r in tr], label="Late harvest", ls="--"
        )
        axes[3].set(xlabel="Calendar week", ylabel="Tree equivalents")
        axes[3].legend(fontsize=8)
        fig.suptitle(
            f"F3: lowest-profit completed path {path_id}; {run['config']['regime']}",
            fontsize=10,
        )
        fig.tight_layout()
        save(fig, figures, "F3_selected_season")
        selection = {
            "rule": "lowest realized profit among completed paths in first listed run",
            "run_id": run["summary"]["run_id"],
            "path_id": path_id,
        }
    else:
        selection = None
    exhibits = (
        sorted(str(p.relative_to(output)) for p in figures.glob("*.pdf"))
        if figures.exists()
        else []
    )
    manifest = {
        "runs": [
            {
                "directory": str(r["directory"]),
                "run_id": r["summary"]["run_id"],
                "code_sha256": r["config"]["code_sha256"],
                "model_sha256": r["config"]["model_sha256"],
                "path_bank_sha256": r["config"]["path_bank_sha256"],
            }
            for r in runs
        ],
        "selection": selection,
        "figures": exhibits,
        "results_only_no_optimization": True,
    }
    (output / "exhibit_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    lines = [
        "# Experiment and analysis outputs",
        "",
        "These are executed synthetic engineering experiments, not empirically calibrated grower results.",
        "",
        "| Study | Regime | Stage | Requested | Completed | Mean profit |",
        "|---|---|---|---:|---:|---:|",
    ]
    for r in runs:
        c, s = r["config"], r["summary"]
        lines.append(
            f"| {c['experiment_id']} | {c['regime']} | {c['stage']} | {s['requested_paths']} | {s['completed_paths']} | {s.get('profit_mean',float('nan')):.3f} |"
        )
    lines += [
        "",
        "Profit is calculated from implemented contributions. Comparisons use paired path IDs and matching external hashes. Incomplete evaluations are labeled and cannot support unconditional mean-profit claims.",
        "",
        "The fresh-capacity deficit is the additional instantaneously available workers needed to cover current newly ripe trees at maximum allowable hours; it ignores hiring lead time, costs and allowance and is not economically optimal hiring demand.",
        "",
        "The full numerical hierarchy may be incomplete on time-limited calls; consult T4 and pass records. No global stochastic optimality or robust guarantee follows from these experiments.",
        "",
        "Empirical calibration, a fully specified robust counterpart (E6), and any unexecuted grid remain outstanding. Fitted forecast validation is not inferred from synthetic prediction diagnostics.",
    ]
    (output / "analysis.md").write_text("\n".join(lines) + "\n")
    print(f"Saved {len(exhibits)} figures and analysis tables to {output}")
