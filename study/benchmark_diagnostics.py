"""Render Benchmark checks and write a local, offline Weights & Biases run."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from analyze import factorial, load
from recreate_benchmark import GROUP
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DOMESTIC, GUEST, CROP, BACKLOG = "#1C6873", "#AB622B", "#3A4B67", "#935466"
LEVELS = ("lower", "higher")
MODES = ("initial", "weekly")


def make_tables(seasons):
    weekly, orders, statuses = [], [], Counter()
    for cells in seasons:
        for key, cell in cells.items():
            level, mode = key.split(":")
            outcome = cell["outcome"]
            if not outcome["validated"] or cell["independent_audit_errors"]:
                raise ValueError("Diagnostics require independently audited seasons")
            common = dict(season_id=outcome["path_id"], uncertainty=level, forecast=mode)
            key_passes = {p["week"]: p for p in cell["passes"] if p["priority"] == "profit"}
            for p in cell["passes"]:
                statuses[(level, mode, str(p["status"]), p["certified"])] += 1
            for order in outcome["orders"]:
                orders.append({**common, **{field: order[field] for field in
                               ("label", "cutoff", "start", "end", "workers")}})
            for row in cell["trace"]:
                week = row["week"]
                action, transition, solver = row["action"], row["transition"], row["solver"]
                primary = key_passes[week]
                ledger = {
                    **common, "week": week, "newly_ripe": row["ripe"],
                    "fresh_harvest": action["fresh"], "late_harvest": action["late"],
                    "opening_backlog": row["opening_backlog"],
                    "closing_backlog": transition["backlog"],
                    "domestic_available": row["domestic_available"],
                    "guest_available": row["guest_available"],
                    "contribution": transition["contribution"], "revenue": transition["revenue"],
                    "outlay": transition["outlay"], "wages": transition["wages"],
                    "support": transition["support"], "hiring": transition["hiring"],
                    "terminal_charge": transition["terminal_charge"],
                    "forecast_vintage": solver["ripening_vintage"],
                    "solve_ms": 1000 * solver["runtime_seconds"],
                    "primary_status": str(primary["status"]),
                    "primary_gap": primary["gap"],
                    "primary_certified": primary["certified"],
                    "full_hierarchy_certified": solver["hierarchy_complete"],
                    "max_plan_residual": solver["max_plan_residual"],
                }
                for column, field in (("scheduled", "schedules"), ("regular", "regular"),
                                      ("overtime", "overtime"), ("productive", "productive")):
                    ledger[f"domestic_{column}"], ledger[f"guest_{column}"] = action[field]
                weekly.append(ledger)
    status_rows = [
        dict(uncertainty=level, forecast=mode, status=status, certified=cert, passes=count)
        for (level, mode, status, cert), count in sorted(statuses.items())
    ]
    return pd.DataFrame(weekly), pd.DataFrame(orders), pd.DataFrame(status_rows)


def diagnostic_seasons(table):
    """Use deterministic order statistics on weekly-release contribution."""
    chosen = {}
    for level in LEVELS:
        subset = table[(table.uncertainty == level) & (table.forecast == "weekly")]
        subset = subset.sort_values(["profit", "season_id"])
        chosen[(level, "worst")] = int(subset.iloc[0].season_id)
        chosen[(level, "median")] = int(subset.iloc[(len(subset) - 1) // 2].season_id)
    return chosen


def select(table, level, season):
    return table[(table.uncertainty == level) & (table.season_id == season)
                 & (table.forecast == "weekly")]


def crop_plot(weekly, selected, model, filename):
    fig, panels = plt.subplots(2, 2, figsize=(9, 6.1), sharex=True, sharey=True)
    for ax, ((level, choice), season) in zip(panels.flat, selected.items()):
        data = select(weekly, level, season)
        data = data[data.week.between(model["harvest_start"], model["harvest_end"])]
        ax.bar(data.week, data.fresh_harvest, color=DOMESTIC, width=.68, label="Fresh harvest")
        ax.bar(data.week, data.late_harvest, bottom=data.fresh_harvest, width=.68,
               color="#A3C7CA", label="Late harvest")
        ax.plot(data.week, data.newly_ripe, "o-", lw=1.4, color=CROP, label="Newly ripe")
        ax.plot(data.week, data.closing_backlog, "s--", lw=1.4,
                color=BACKLOG, label="Closing backlog")
        ax.set_title(f"{level.title()} uncertainty · {choice} · season {season}", loc="left")
        ax.set_xticks(data.week)
        ax.tick_params(axis="x", labelbottom=True, pad=2)
        ax.set_xlabel("Harvest week", labelpad=2)
        ax.grid(axis="y", alpha=.2)
    fig.supylabel("Tree equivalents")
    fig.legend(*panels[0, 0].get_legend_handles_labels(), ncols=4, loc="lower center", frameon=False)
    fig.subplots_adjust(left=.095, right=.98, top=.93, bottom=.16, wspace=.16, hspace=.46)
    fig.savefig(filename, dpi=190)
    plt.close(fig)


def labor_plot(weekly, orders, selected, model, filename):
    fig, panels = plt.subplots(3, 4, figsize=(13, 8.5), sharex=True, sharey="row")
    for col, ((level, choice), season) in enumerate(selected.items()):
        workers, hours, hiring = panels[:, col]
        data = select(weekly, level, season)
        for prefix, label, color in (("domestic", "Domestic", DOMESTIC),
                                     ("guest", "Foreign guest", GUEST)):
            for kind, style in (("available", "-"), ("scheduled", "--")):
                workers.step(data.week, data[f"{prefix}_{kind}"], where="mid", lw=1.6,
                             color=color, linestyle=style, label=f"{label} {kind}")
        regular = data.domestic_regular + data.guest_regular
        overtime = data.domestic_overtime + data.guest_overtime
        hours.bar(data.week, regular, color="#A7C9CC", width=.66, label="Regular paid")
        hours.bar(data.week, overtime, bottom=regular, color=GUEST, width=.66, label="Overtime paid")
        hours.plot(data.week, data.domestic_productive + data.guest_productive, "o-",
                   color=CROP, markersize=2.5, lw=1, label="Productive")
        for row in select(orders, level, season).itertuples(index=False):
            hiring.hlines(row.label, row.start - .38, row.end + .38, color=GUEST, lw=5)
            hiring.plot(row.cutoff, row.label, marker="D", color=CROP, ms=4,
                        label="Cutoff" if row.label == 1 else None)
            unit = "worker" if row.workers == 1 else "workers"
            hiring.text(row.start + .04, row.label + .18, f"{row.workers} {unit}",
                        color=GUEST, fontsize=8)
        workers.set_title(f"{level.title()} · {choice}\nSeason {season}", loc="left")
        labels = sorted(orders.label.unique())
        hiring.set_yticks(labels)
        hiring.set_ylim(labels[0] - .45, labels[-1] + .75)
        hiring.set_xticks(range(1, model["final_week"] + 1, 2))
        hiring.set_xlim(.5, model["final_week"] + .55)
        for ax in (workers, hours):
            ax.axvspan(model["harvest_start"] - .5, model["harvest_end"] + .5,
                       color="#EEF2F4", zorder=-1)
            ax.grid(axis="y", alpha=.2)
    for row, label in enumerate(("Workers", "Hours", "Batch")):
        panels[row, 0].set_ylabel(label)
    for ax in panels.flat:
        ax.tick_params(axis="x", labelbottom=True, pad=2)
        ax.set_xlabel("Planning week", labelpad=2, fontsize=9)
    handles, labels = [], []
    for ax in panels[:, 0]:
        h, l = ax.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)
    fig.legend(handles, labels, ncols=4, loc="lower center", frameon=False)
    fig.subplots_adjust(left=.065, right=.982, top=.92, bottom=.155, wspace=.30, hspace=.44)
    fig.savefig(filename, dpi=184)
    plt.close(fig)


def solver_plot(weekly, season, selected, filename):
    fig, panels = plt.subplots(2, 2, figsize=(9.6, 6.7))
    a, b, c, d = panels.flat
    keys = [(level, mode) for level in LEVELS for mode in MODES]
    values = [season[(season.uncertainty == level) & (season.forecast == mode)].profit
              for level, mode in keys]
    a.boxplot(values, tick_labels=[f"{level.title()}\n{mode}" for level, mode in keys],
              widths=.57, showfliers=False, medianprops={"color": DOMESTIC, "linewidth": 1.6})
    a.set_title("Seasonal contribution", loc="left")
    a.set_ylabel("Dollars")
    a.set_xlabel("Domestic uncertainty and forecast release", labelpad=2)
    for level, color in (("lower", DOMESTIC), ("higher", GUEST)):
        pairs = season[season.uncertainty == level].pivot(index="season_id", columns="forecast", values="profit")
        delta = np.sort(pairs.weekly - pairs.initial)
        b.step(delta, np.arange(1, len(delta) + 1) / len(delta), where="post", color=color,
               label=f"{level.title()} uncertainty")
    b.axvline(0, color=".7", lw=.8)
    b.set_title("Paired effect of weekly revisions", loc="left")
    b.set_xlabel("Weekly minus initial contribution ($)", labelpad=2)
    b.set_ylabel("Cumulative share of seasons")
    b.legend(frameon=False, fontsize=8)
    runtime = weekly.groupby("week").solve_ms.quantile([.5, .95]).unstack()
    c.plot(runtime.index, runtime[.5], "o-", ms=3, color=DOMESTIC, label="Median")
    c.plot(runtime.index, runtime[.95], "o--", ms=3, color=GUEST, label="95th percentile")
    c.set_title("Weekly solve time", loc="left")
    c.set_ylabel("Milliseconds")
    c.legend(frameon=False, fontsize=8)
    for (level, choice), path in selected.items():
        data = select(weekly, level, path)
        d.plot(data.week, data.contribution, lw=1.4, color=DOMESTIC if level == "lower" else GUEST,
               linestyle="-" if choice == "median" else "--", label=f"{level.title()}, {choice}")
    d.set_title("Realized weekly contribution", loc="left")
    d.set_ylabel("Dollars")
    d.legend(loc="upper left", frameon=False, fontsize=7.5, ncols=2)
    for ax in (c, d):
        ax.set_xlabel("Planning week", labelpad=2)
        ax.set_xticks(sorted(weekly.week.unique())[::2])
    for ax in panels.flat:
        ax.tick_params(axis="x", pad=2)
        ax.grid(axis="y", alpha=.22)
    fig.subplots_adjust(left=.10, right=.97, top=.93, bottom=.10, hspace=.57, wspace=.32)
    fig.savefig(filename, dpi=190)
    plt.close(fig)


def offline_run(directory, freeze, season, weekly, orders, statuses, selected, estimates, figures):
    # Keep the offline SDK cache and staging area inside this synthetic run.
    runtime = directory / "wandb_runtime"
    for key, suffix in (("WANDB_DATA_DIR", "data"), ("WANDB_CACHE_DIR", "cache"),
                        ("WANDB_CONFIG_DIR", "config")):
        dest = runtime / suffix
        dest.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(dest)
    os.environ.update(WANDB_MODE="offline", WANDB_DISABLE_CODE="true", WANDB_CONSOLE="off")
    import wandb

    eligible = [column for column in weekly.columns if column not in
                {"season_id", "uncertainty", "forecast", "week", "primary_status"}]
    artifacts = ["weekly_diagnostics.csv", "finalized_orders.csv", "solver_status_counts.csv",
                 "selected_seasons.csv", "paired_forecast_effects.json"]
    with wandb.init(project="harvest-staffing-analysis", mode="offline", dir=str(directory),
                    name="benchmark-2026-11-30", group="benchmark-recreation",
                    config={"master_seed": freeze["master_seed"], "solver_seed": freeze["solver"]["seed"],
                            "synthetic": True, "season_ids": freeze["season_ids"]},
                    settings=wandb.Settings(quiet=True, disable_git=True)) as run:
        run.define_metric("week")
        run.define_metric("path/*", step_metric="week")
        run.log({
            "tables/season_summary": wandb.Table(dataframe=season),
            "tables/finalized_orders": wandb.Table(dataframe=orders),
            "tables/solver_status_counts": wandb.Table(dataframe=statuses),
            "tables/paired_forecast_effects": wandb.Table(dataframe=pd.DataFrame([
                {"uncertainty": level, "metric": metric, **stats}
                for level, metrics in estimates.items() for metric, stats in metrics.items()
            ])),
            **{name: wandb.Image(str(path)) for name, path in figures.items()},
        })
        for week in sorted(weekly.week.unique()):
            row = {"week": int(week)}
            for (level, choice), path in selected.items():
                values = select(weekly, level, path).loc[lambda x: x.week == week].iloc[0]
                row.update({f"path/{level}/{choice}/{key}": values[key] for key in eligible})
            run.log(row)
        run.summary["validated_policy_seasons"] = len(season)
        run.summary["audited_weeks"] = len(weekly)
        run.summary["uncertified_weeks"] = int((~weekly.full_hierarchy_certified).sum())
        artifact = wandb.Artifact("benchmark-validation-diagnostics", type="synthetic-validation")
        for path in [*(directory / name for name in artifacts), *figures.values()]:
            artifact.add_file(str(path), name=path.name)
        run.log_artifact(artifact)
        run_path = str(Path(run.dir).parent)
        status = {"mode": run.settings.mode, "run_id": run.id, "offline_run": run_path}
    (directory / "tracking_status.json").write_text(json.dumps(status, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recreation", type=Path)
    parser.add_argument("--figures-only", action="store_true",
                        help="Redraw the figures without rewriting tables or creating a W&B run.")
    args = parser.parse_args()
    root = args.recreation.resolve()
    directory = root / "diagnostics"
    directory.mkdir(exist_ok=True)
    season = pd.read_csv(root / "season_summary.csv")
    inputs = json.loads((root / "inputs/effective_inputs.json").read_text())
    seasons = load(root / "run", GROUP)
    if len(season) != 4 * len(seasons):
        raise ValueError("The season table and audited trace counts differ")
    weekly, orders, statuses = make_tables(seasons)
    selected = diagnostic_seasons(season)
    figures = {
        "crop": directory / "weekly-crop-harvest-and-backlog.png",
        "labor": directory / "weekly-labor-hours-and-orders.png",
        "solver": directory / "solver-and-contribution.png",
    }
    crop_plot(weekly, selected, inputs["model"], figures["crop"])
    labor_plot(weekly, orders, selected, inputs["model"], figures["labor"])
    solver_plot(weekly, season, selected, figures["solver"])
    if args.figures_only:
        return
    estimates = factorial(seasons)
    weekly.to_csv(directory / "weekly_diagnostics.csv", index=False)
    orders.to_csv(directory / "finalized_orders.csv", index=False)
    statuses.to_csv(directory / "solver_status_counts.csv", index=False)
    pd.DataFrame([(level, choice, path) for (level, choice), path in selected.items()],
                 columns=["uncertainty", "selection", "season_id"]).to_csv(
                     directory / "selected_seasons.csv", index=False)
    (directory / "paired_forecast_effects.json").write_text(json.dumps(estimates, indent=2) + "\n")
    offline_run(directory, inputs, season, weekly, orders, statuses, selected, estimates, figures)


if __name__ == "__main__":
    main()
