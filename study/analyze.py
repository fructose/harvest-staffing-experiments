"""Reduce the validated matched study to exhibit-level estimates and figure files."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import NormalDist
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from harvest_staffing_model.evaluation import cvar


PURPLE, TEAL, RUST, GRAY = "#66569A", "#116B76", "#9C472D", "#697680"
RANDOM = np.random.default_rng(20261129)
BOOT = 4000
REGIMES = ("Benchmark", "Fully Adaptive")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.75, "axes.labelpad": 4,
})


def load(study, group):
    rows = []
    for path in sorted((study / group).glob("*.json.gz")):
        with gzip.open(path, "rt") as f:
            rows.append(json.load(f))
    return rows


def outcome(row, cell):
    return row[cell]["outcome"]


def matched(rows, keys):
    return [row for row in rows if all(outcome(row, key)["validated"] for key in keys)]


def field(row, cell, key):
    return outcome(row, cell)[key]


def fresh(row, cell):
    out = outcome(row, cell)
    return 100 * out["fresh"] / out["total_ripe"]


def fresh_difference(row, primary, comparator):
    difference = fresh(row, primary) - fresh(row, comparator)
    # Near-equal solver actions can differ at the continuous guard.
    return 0.0 if abs(difference) < 1e-6 else difference


def order_sizes(row, cell):
    return {o["label"]: o["workers"] for o in field(row, cell, "orders")}


def changed(row, primary, comparator):
    return order_sizes(row, primary) != order_sizes(row, comparator)


def contracted_worker_weeks(row, cell):
    return sum(order["workers"] * (order["end"] - order["start"] + 1)
               for order in field(row,cell,"orders"))


def estimate(values, binary=False):
    array = np.asarray(values, dtype=float)
    n = len(array)
    if not n:
        return {"n": 0, "mean": None, "lo": None, "hi": None, "upper": None}
    mean = float(array.mean())
    if binary:
        z = NormalDist().inv_cdf(.975)
        p = mean / 100
        denominator = 1 + z**2 / n
        center = (p + z*z / (2*n)) / denominator
        half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
        lo, hi = 100 * max(0., center-half), 100 * min(1., center+half)
        upper = hi
    else:
        draws = RANDOM.integers(n, size=(BOOT,n))
        sample = array[draws].mean(axis=1)
        lo, upper, hi = map(float, np.quantile(sample, (.025,.95,.975)))
    return {"n": n, "mean": mean, "lo": lo, "hi": hi, "upper": upper}


def pair_metrics(rows, p, c):
    pairs = matched(rows, (p,c))
    if any(field(row,p,"path_hash") != field(row,c,"path_hash") for row in pairs):
        raise ValueError(f"External paths do not match: {p} and {c}")
    return {
        "orders": estimate([100*changed(row,p,c) for row in pairs], binary=True),
        "profit": estimate([field(row,p,"profit")-field(row,c,"profit") for row in pairs]),
        "fresh": estimate([fresh_difference(row,p,c) for row in pairs]),
    }


def factorial(rows):
    metrics = {level: pair_metrics(rows, f"{level}:weekly", f"{level}:initial")
               for level in ("lower", "higher")}
    keys = tuple(f"{g}:{p}" for g in ("lower","higher") for p in ("initial","weekly"))
    pairs = matched(rows, keys)

    def diff(row, group, k):
        p, c = f"{group}:weekly", f"{group}:initial"
        if k == "orders":
            return 100*changed(row,p,c)
        if k == "profit":
            return field(row,p,"profit")-field(row,c,"profit")
        return fresh_difference(row,p,c)

    metrics["effect_modification"] = {
        k: estimate([diff(row,"higher",k)-diff(row,"lower",k) for row in pairs])
        for k in ("orders","profit","fresh")
    }
    return metrics


def normalized_histogram(orders, field):
    def get(order):
        return order["start"] if field == "start" else order["end"]-order["start"]+1
    return {x: n/len(orders) for x,n in Counter(get(o) for o in orders).items()}


def adaptive(rows):
    metrics = {}
    for level in ("lower","higher"):
        p, c = f"{level}:weekly", f"{level}:initial"
        pairs = matched(rows, (p,c))
        all_orders = [(field(row,p,"orders"), field(row,c,"orders")) for row in pairs]
        nonzero = [(a,b) for a,b in all_orders if a and b]
        metrics[level] = {
            fieldname: estimate([100*(normalized_histogram(a,fieldname) != normalized_histogram(b,fieldname))
                                 for a,b in nonzero], binary=True)
            for fieldname in ("start","duration")
        }
        metrics[level]["count"] = estimate([100*(len(a)!=len(b)) for a,b in all_orders], binary=True)
    return metrics


def fixed_window_results(rows, levels):
    comparisons = {}
    for level in levels:
        names = [f"{level}:{p}" for p in (1,2,3)]
        pairs = matched(rows, names)
        comparisons[str(level)] = {
            str(p): {
                "n": len(pairs),
                "workers": mean([field(row, cell, "guest_hires") for row in pairs]),
                "order_rate": mean([100*(field(row,cell,"guest_hires")>0) for row in pairs]),
                "absolute": mean([field(row,cell,"profit") for row in pairs]),
                "tail_loss": float(cvar([field(row,"0.0:2","profit")-field(row,cell,"profit")
                                       for row in pairs if outcome(row,"0.0:2")["validated"]])),
                "fresh": mean([fresh(row, cell) for row in pairs]),
                "profit": estimate([field(row,cell,"profit") - field(row,names[1],"profit")
                                    for row in pairs]),
            }
            for p, cell in enumerate(names, 1)
        }
    return comparisons


def mean(values):
    return None if not values else float(np.mean(values))


def completions(rows, key):
    counts = Counter()
    for row in rows:
        run = outcome(row,key)
        category = "failed" if not run["validated"] else (
            "saved_plan" if run["hierarchy_incomplete_calls"] else "fully_certified"
        )
        counts[category] += 1
    return dict(counts)


def audit_totals(banks):
    totals = {}
    for group, rows in banks.items():
        counts = Counter()
        for row in rows:
            for run in row.values():
                outcome = run["outcome"]
                counts["attempted"] += 1
                counts["validated"] += int(outcome["validated"])
                counts["weeks"] += len(run["trace"])
                counts["accounting_violations"] += len(run["independent_audit_errors"])
                counts["uncertified_weekly_calls"] += outcome["hierarchy_incomplete_calls"]
                counts["retained_plan_seasons"] += int(
                    outcome["validated"] and outcome["hierarchy_incomplete_calls"] > 0
                )
        totals[group] = dict(counts)
    return totals


def tails(rows, levels):
    all_results = {}
    for level in levels:
        b0,a0 = "0.0:benchmark","0.0:adaptive"
        b,a,r = (f"{level}:{name}" for name in ("benchmark","adaptive","robust"))
        pairs = matched(rows, (b0,a0,b,a,r))
        expenses = np.array([[field(row,k,"profit") for k in (b0,a0,b,a,r)] for row in pairs])
        if not len(expenses):
            continue
        bench_loss = expenses[:,0]-expenses[:,2]
        adapt_loss = expenses[:,1]-expenses[:,3]
        robust_loss = expenses[:,1]-expenses[:,4]
        indices = RANDOM.integers(len(pairs),size=(BOOT,len(pairs)))

        def tail(values, other_values=None):
            point = float(cvar(values))
            bootstrap = np.array([cvar(values[idx]) for idx in indices])
            if other_values is not None:
                point -= float(cvar(other_values))
                bootstrap -= [cvar(other_values[idx]) for idx in indices]
            lo,hi = np.quantile(bootstrap, [.025,.975]).tolist()
            return {"n":len(values), "mean":point, "lo":float(lo), "hi":float(hi)}

        all_results[str(level)] = {
            "benchmark_loss": estimate(bench_loss),
            "adaptive_loss": estimate(adapt_loss),
            "avoided_operational_loss": estimate(bench_loss-adapt_loss),
            "benchmark_tail": tail(bench_loss),
            "adaptive_tail": tail(adapt_loss),
            "robust_tail": tail(robust_loss),
            "tail_protection": tail(adapt_loss,robust_loss),
            "robust_profit": estimate(expenses[:,4]-expenses[:,3]),
            "robust_fresh": estimate([fresh(row,r)-fresh(row,a) for row in pairs]),
            "benchmark_fresh": estimate([fresh(row,b)-fresh(row,b0) for row in pairs]),
            "adaptive_fresh": estimate([fresh(row,a)-fresh(row,a0) for row in pairs]),
            "benchmark_backlog": estimate([field(row,b,"terminal_backlog")-field(row,b0,"terminal_backlog") for row in pairs]),
            "adaptive_backlog": estimate([field(row,a,"terminal_backlog")-field(row,a0,"terminal_backlog") for row in pairs]),
            "robust_worker_weeks": estimate([
                sum(o["workers"]*(o["end"]-o["start"]+1) for o in field(row,r,"orders"))
                - sum(o["workers"]*(o["end"]-o["start"]+1) for o in field(row,a,"orders"))
                for row in pairs
            ]),
        }
    return all_results


def data_informed(rows):
    if not rows:
        return {}
    cases = {cell.split(":")[0] for cell in rows[0]}
    return {
        case: pair_metrics(rows, f"{case}:Fully Adaptive", f"{case}:Benchmark")
        for case in sorted(cases)
    }


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def dots(ax, items, labels, ylabel, zero=False, percent=False):
    for x, item in enumerate(items):
        value = item["mean"]
        if value is None:
            continue
        ax.errorbar(x, value,
                    yerr=[[max(0,value-item["lo"])],[max(0,item["hi"]-value)]],
                    color=(TEAL,RUST)[x%2], marker="o", ls="none", capsize=3)
    if zero:
        ax.axhline(0, color=GRAY, lw=.7, zorder=0)
    ax.set(xlim=(-.35,len(items)-.65), xticks=range(len(items)), xticklabels=labels, ylabel=ylabel)
    if percent:
        ax.set_ylim(0,105)


def line(ax, levels, estimates, color, label):
    valid = [(100*x,e) for x,e in zip(levels,estimates) if e["mean"] is not None]
    if not valid:
        return
    x,y = zip(*valid)
    mu = np.asarray([e["mean"] for e in y])
    ax.errorbar(x, mu, yerr=[[max(0,e["mean"]-e["lo"]) for e in y],
                            [max(0,e["hi"]-e["mean"]) for e in y]],
                color=color, marker="o", ms=3, lw=1.2, capsize=2.5, label=label)


def render_figures(figures, stats, banks):
    for filename, modes, labels, showzero in (
        ("study_benchmark_forecasts", ("orders","profit","fresh"),
         ("Seasons with changed order (%)", "Contribution change ($)", "Fresh harvest change (pp)"), (0,1,1)),
        ("study_adaptive_forecasts", ("start","duration","count"),
         ("Start distribution changed (%)","Duration distribution changed (%)","Batch count changed (%)"), (0,0,0)),
    ):
        obj = stats["factorial" if filename.startswith("study_benchmark") else "adaptive"]
        if not obj:
            continue
        fig, axes = plt.subplots(1,3,figsize=(9,2.6), layout="constrained")
        for j,(ax,key,label) in enumerate(zip(axes,modes,labels)):
            dots(ax, [obj[group][key] for group in ("lower","higher")],
                 ("Lower","Higher"), label, zero=bool(showzero[j]), percent="(%)" in label)
            if filename.startswith("study_benchmark") and key == "orders":
                upper = max(obj[group][key]["hi"] for group in ("lower","higher"))
                if upper < 5:
                    ax.set_ylim(-.18, max(2, upper*1.15))
            if key == "fresh" and all(obj[group][key]["lo"]==obj[group][key]["hi"]==0
                                      for group in ("lower","higher")):
                ax.set(ylim=(-.1,.1),yticks=(-.1,0,.1))
            ax.set_xlabel("Domestic availability uncertainty")
            ax.set_title(chr(97+j), loc="left", fontweight="bold")
        save(fig, figures / f"{filename}.pdf")

    if stats["cutoff_followup"]:
        fig, axes = plt.subplots(1,2,figsize=(7,2.65),layout="constrained")
        for index,(ax,metric) in enumerate(zip(axes,("orders","profit"))):
            for group,color in (("lower",TEAL),("higher",RUST)):
                values = [stats["cutoff_followup"][lead][group][metric] for lead in ("2","4")]
                line(ax,(.02,.04),values,color,f"{group.capitalize()} domestic uncertainty")
            ax.set(xticks=(2,4),xlabel="Hiring lead time (weeks)",
                   ylabel=("Changed batch size (%)" if index==0 else "Contribution change ($)"))
            ax.set_title(chr(97+index),loc="left",fontweight="bold")
            ax.axhline(0,color=GRAY,lw=.7,zorder=0)
        axes[1].legend(frameon=False,fontsize=7)
        save(fig,figures/"study_cutoff_followup.pdf")

    if stats["lead"]:
        fig,axes=plt.subplots(1,2,figsize=(7,2.6),layout="constrained",sharey=True)
        for ax,shape in zip(axes,("spread","concentrated")):
            for budget,color in (("uncapped",TEAL),("tight",RUST)):
                line(ax, (.02,.03), [stats["lead"][f"{shape}:{budget}:{lead}"]["profit"]
                                     for lead in (2,3)], color,budget.capitalize())
            ax.axhline(0,color=GRAY,lw=.7)
            ax.set(title=shape.capitalize(),xlabel="Hiring lead time (weeks)",xticks=(2,3))
        axes[0].set_ylabel("Contribution gain vs. 4 weeks ($)")
        axes[1].legend(frameon=False)
        save(fig,figures/"study_lead_time.pdf")

    if stats["across"]:
        bank=banks["across_seasons"]
        pairs=matched(bank,REGIMES)
        gain=sorted(field(r,REGIMES[1],"profit")-field(r,REGIMES[0],"profit") for r in pairs)
        fig,axes=plt.subplots(1,2,figsize=(7,2.55),layout="constrained")
        axes[0].step(gain,(np.arange(len(gain))+1)/len(gain),where="post",color=TEAL,lw=1.7)
        axes[0].axvline(0,color=GRAY,lw=.7)
        axes[0].set(xlabel="Fully Adaptive − Benchmark ($)",ylabel="Cumulative share")
        bottom=np.zeros(2)
        for category,color in (("fully_certified",TEAL),("saved_plan",RUST),("failed",GRAY)):
            height=[100*stats["across"]["completion"][r].get(category,0)/len(bank) for r in REGIMES]
            axes[1].bar(REGIMES,height,bottom=bottom,color=color,label=category.replace("_"," "))
            bottom+=height
        axes[1].set(ylabel="Attempted seasons (%)",ylim=(0,103))
        axes[1].legend(frameon=False,fontsize=7)
        save(fig,figures/"study_across_seasons.pdf")
        traces(figures,pairs)

    if stats["frequency"] and "frequency_holdout" in stats["frequency"]:
        fig,axes=plt.subplots(1,2,figsize=(8,2.7),layout="constrained",sharey=True)
        for ax,level in zip(axes,("lower","higher")):
            holdout=stats["frequency"]["frequency_holdout"][level]["effects"]
            screen=stats["frequency"]["frequency_screen"][level]["scale"]
            labels=["0","1","3","10"]
            dots(ax,[holdout[x]["profit"] for x in ("none","mid","cutoffs","weekly")],
                 labels,"Contribution loss relative to weekly updates ($)")
            ax.axhline(.01*abs(screen),color=RUST,ls="--",lw=.8,label="1% tolerance")
            ax.set(title=level.capitalize()+" domestic uncertainty",xlabel="Additional releases")
        axes[1].legend(frameon=False)
        save(fig,figures/"study_frequency.pdf")

    if stats["sensitivity"]:
        fig,axes=plt.subplots(1,2,figsize=(8,2.7),layout="constrained",sharey=True)
        for ax,params,ticks in (
            (axes[0],("retention_070","retention_085","retention_095"),("0.70","0.85","0.95")),
            (axes[1],("productivity_080","retention_085","productivity_120"),("0.8","1.0","1.2")),
        ):
            dots(ax,[stats["sensitivity"][x]["profit"] for x in params],ticks,
                 "Fully Adaptive − Benchmark ($)",zero=True)
        axes[0].set_xlabel("Weekly domestic retention probability")
        axes[1].set_xlabel("Productivity relative to baseline")
        save(fig,figures/"study_sensitivity.pdf")

    if stats["tail"]:
        levels=[float(x) for x in stats["tail"]]
        specs=(
            (("benchmark_loss","adaptive_loss"),("Benchmark","Fully Adaptive"),"Mean loss vs. own reference ($)"),
            (("benchmark_tail","adaptive_tail"),("Benchmark","Fully Adaptive"),"Worst 5% mean loss ($)"),
            (("robust_profit",),("Policy 3 − Policy 2",),"Paired contribution change ($)"),
            (("adaptive_tail","robust_tail"),("Policy 2","Policy 3"),"Worst 5% loss vs. Policy 2 reference ($)"),
        )
        for name, selected in (("study_tail",range(4)),("study_operational_risk",range(2)),
                               ("study_robust_risk",range(2,4))):
            fig,grid=plt.subplots(len(selected)//2,2,figsize=(8,2.5*(len(selected)//2)),
                                  layout="constrained",squeeze=False)
            for ax,j in zip(grid.ravel(),selected):
                fields,labels,axis=specs[j]
                for k,(key,label) in enumerate(zip(fields,labels)):
                    line(ax,levels,[stats["tail"][str(x)][key] for x in levels],(TEAL,RUST)[k],label)
                ax.axhline(0,color=GRAY,lw=.65,zorder=0)
                ax.set(xlabel="Nonpeak volume moved to peak (%)",ylabel=axis)
                ax.set_title(chr(97+j),loc="left",fontweight="bold")
                ax.legend(frameon=False,fontsize=7)
            save(fig,figures/f"{name}.pdf")


def traces(figures, pairs):
    ordered=sorted(pairs,key=lambda r: field(r,"Benchmark","profit"))
    selected=(ordered[len(ordered)//2],ordered[max(0,int(.05*len(ordered))-1)])
    fig,grid=plt.subplots(3,2,figsize=(8,6),layout="constrained",sharex=True)
    for column,(record,title) in enumerate(zip(selected,("Median Benchmark season","Lower-tail Benchmark season"))):
        ax_crop,ax_labor,ax_order=grid[:,column]
        ax_crop.set_title(title)
        for regime,color in zip(REGIMES,(TEAL,RUST)):
            trace=record[regime]["trace"]
            t=np.array([r["week"] for r in trace])
            ripe=np.array([r["ripe"] for r in trace])
            q=[r["action"]["fresh"] for r in trace]
            b=[r["transition"]["backlog"] for r in trace]
            a=[r["guest_available"] for r in trace]
            if regime=="Benchmark":
                ax_crop.plot(t,ripe,ls=":",c=GRAY,label="Newly ripe")
                ax_labor.plot(t,[r["domestic_available"] for r in trace],c=GRAY,ls=":",label="Domestic")
            ax_crop.plot(t,q,c=color,label=f"{regime} fresh")
            ax_crop.plot(t,b,c=color,ls="--",lw=.8,label=f"{regime} backlog")
            ax_labor.step(t,a,c=color,where="mid",label=f"{regime} foreign")
            for n,order in enumerate(field(record,regime,"orders")):
                y=n+(0 if regime=="Benchmark" else 4)
                ax_order.hlines(y,order["start"],order["end"],colors=color,lw=3)
                ax_order.plot(order["cutoff"],y,"o",color=color,ms=4)
        ax_order.set(yticks=[],xlabel="Decision week")
        for ax,label in zip((ax_crop,ax_labor,ax_order),("Tree equivalents","Workers available","New contracts")):
            if column==0:
                ax.set_ylabel(label)
    grid[0,1].legend(frameon=False,fontsize=6)
    grid[1,1].legend(frameon=False,fontsize=6)
    save(fig,figures/"study_weekly_traces.pdf")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",type=Path)
    parser.add_argument("--figures",type=Path,required=True)
    args=parser.parse_args()
    args.figures.mkdir(exist_ok=True,parents=True)
    manifest=json.loads((args.study/"run_manifest.json").read_text())
    groups=manifest["design"]["samples"]
    banks={g:load(args.study,g) for g in groups}
    banks["cutoff_followup"]=load(args.study,"cutoff_followup")
    levels=manifest["design"]["synthetic"]["realized_compression_fractions"]
    across=banks["across_seasons"]
    stats={"sizes":{k:len(v) for k,v in banks.items()}}
    stats["factorial"]=factorial(banks["benchmark_factorial"]) if banks["benchmark_factorial"] else {}
    stats["adaptive"]=adaptive(banks["adaptive_factorial"]) if banks["adaptive_factorial"] else {}
    followup=banks["cutoff_followup"]
    stats["cutoff_followup"]={}
    if followup:
        for row in followup:
            for dispersion in ("lower","higher"):
                if field(row,f"2:{dispersion}:weekly","path_hash") != field(
                        row,f"4:{dispersion}:weekly","path_hash"):
                    raise ValueError("Cutoff follow-up requires matched paths across lead times")
        for lead in ("2","4"):
            cells=[{key[2:]:value for key,value in row.items() if key.startswith(lead+":")}
                   for row in followup]
            stats["cutoff_followup"][lead]=factorial(cells)
    stats["lead"]={}
    lead=banks["lead_time"]
    if lead:
        for shape in ("spread","concentrated"):
            for budget in ("uncapped","tight"):
                base=f"{shape}:{budget}"
                for weeks in (2,3):
                    stats["lead"][f"{base}:{weeks}"]=pair_metrics(lead,f"{base}:{weeks}",f"{base}:4")
        stats["initial_lead_gain"]=pair_metrics(lead,"concentrated:uncapped:2:initial",
                                              "concentrated:uncapped:4:initial")
        stats["budget"]=manifest["budget_calibration"]
    if across:
        stats["across"]=pair_metrics(across,REGIMES[1],REGIMES[0])
        stats["across"]["completion"]={r:completions(across,r) for r in REGIMES}
        pairs=matched(across,REGIMES)
        stats["across"]["absolute"]={
            k:{"profit":mean([field(r,k,"profit") for r in pairs]),
               "fresh":mean([fresh(r,k) for r in pairs]),
               "sd":float(np.std([field(r,k,"profit") for r in pairs],ddof=1)),
               "backlog":mean([field(r,k,"terminal_backlog") for r in pairs]),
               "contracts":mean([contracted_worker_weeks(r,k) for r in pairs]),
               "tail":-float(cvar([-field(r,k,"profit") for r in pairs]))}
            for k in REGIMES
        }
        gains=np.array([field(r,REGIMES[1],"profit")-field(r,REGIMES[0],"profit") for r in pairs])
        stats["across"]["gain_tie_loss"]={
            "gains":int(np.sum(gains>.01)), "ties":int(np.sum(np.abs(gains)<=.01)),
            "losses":int(np.sum(gains<-.01)),
        }
    else:
        stats["across"]={}
    stats["frequency"]={}
    for group in ("frequency_screen","frequency_holdout"):
        if banks[group]:
            stats["frequency"][group]={}
            for level in ("lower","higher"):
                keys=[f"{level}:{x}" for x in ("none","mid","cutoffs","weekly")]
                same=matched(banks[group],keys)
                stats["frequency"][group][level]={
                    "scale":mean([field(r,keys[-1],"profit") for r in same]),
                    "effects":{mode:pair_metrics(same,keys[-1],key)
                               for mode,key in zip(("none","mid","cutoffs","weekly"),keys)},
                }
    stats["tail"]=tails(banks["tail"],levels)
    stats["common"]=fixed_window_results(banks["fixed_window"],levels)
    stats["data_informed"]=data_informed(banks["data_informed"])
    sens=load(args.study.parent,"sensitivity")
    stats["sensitivity"]={}
    if sens:
        names=sorted({key.split(":")[0] for key in sens[0]})
        stats["sensitivity"]={name:pair_metrics(
            sens,f"{name}:Fully Adaptive",f"{name}:Benchmark"
        ) for name in names}
        banks["sensitivity"]=sens
    stats["completion"]={
        study:{key:completions(bank,key) for key in bank[0]}
        for study,bank in banks.items() if bank
    }
    stats["audit_totals"]=audit_totals(banks)
    (args.figures/"statistics.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
    render_figures(args.figures,stats,banks)


if __name__=="__main__":
    main()
