"""Explicit sequential lexicographic passes (B.2.2, Algorithm 1).

The saved incumbent is a complete vector, not a single reported objective.
Every pass checks linear rows, bounds and integrality independently of solver
status. A stopped priority prevents all lower priorities. Algebraically fixed
coordinates and attained variable bounds need no extra optimization call.
"""

import math
import time
import numpy as np
import gurobipy as gp
from gurobipy import GRB


def value(expression, vector):
    expr = gp.LinExpr(expression)
    return expr.getConstant() + sum(
        expr.getCoeff(i) * vector[expr.getVar(i).index] for i in range(expr.size())
    )


def feasibility(model, vector, tolerance):
    """Check the actual linear model, including every completed protection."""
    if vector is None or len(vector) != model.NumVars or not np.isfinite(vector).all():
        return False, math.inf
    rows = model.getA() @ vector
    rhs = np.asarray(model.getAttr("RHS"))
    senses = np.asarray(model.getAttr("Sense"))
    residual = rows - rhs
    residual = np.where(
        senses == "=", np.abs(residual), np.where(senses == "<", residual, -residual)
    )
    lower = np.asarray(model.getAttr("LB")) - vector
    upper = vector - np.asarray(model.getAttr("UB"))
    integer = np.asarray(model.getAttr("VType")) != "C"
    domain = np.abs(vector[integer] - np.rint(vector[integer]))
    worst = max(
        0.0,
        float(np.max(residual, initial=0)),
        float(np.max(lower, initial=0)),
        float(np.max(upper, initial=0)),
        float(np.max(domain, initial=0)),
    )
    return worst <= tolerance, worst


def lower_bound(expression):
    expr = gp.LinExpr(expression)
    bound = expr.getConstant()
    for i in range(expr.size()):
        c, var = expr.getCoeff(i), expr.getVar(i)
        edge = var.LB if c >= 0 else var.UB
        if abs(edge) >= GRB.INFINITY:
            return -math.inf
        bound += c * edge
    return bound


def numeric_attribute(model, name):
    """Gurobi can retain a usable incumbent with unavailable gap metadata."""
    try:
        result = float(getattr(model, name))
    except (AttributeError, gp.GurobiError):
        return None
    return result if math.isfinite(result) else None


def select_plan(plan, settings, started_at):
    m = plan.model
    m.Params.Threads = settings.threads
    m.Params.Seed = settings.seed
    m.Params.FeasibilityTol = settings.feasibility_tolerance
    m.Params.IntFeasTol = settings.integrality_tolerance
    m.Params.MIPGap = settings.mip_gap
    m.Params.MIPGapAbs = settings.mip_gap_abs
    # Prevent near-integer big-M trigger values from creating trickle capacity.
    m.Params.IntegralityFocus = 1
    m.Params.NumericFocus = 2
    # A uniform minimization convention simplifies protection constraints.
    objectives = [
        ("profit", -plan.profit, False, settings.profit_protection),
        ("worker_weeks", plan.worker_weeks, False, settings.worker_week_protection),
        ("new_hires", plan.new_hires, True, 0.0),
    ]
    objectives += [
        (v.VarName, sign * v, v.VType != "C", settings.continuous_protection)
        for v, sign in plan.coordinates
    ]
    saved = None
    records = []
    last_certified = 0
    failure = None
    for number, (name, objective, integer, protection) in enumerate(objectives, 1):
        remaining = settings.weekly_time_limit - (time.perf_counter() - started_at)
        if remaining <= 0:
            failure = "weekly_time_budget_exhausted"
            break
        m.update()
        lb = lower_bound(objective)
        # A feasible plan attaining a valid global objective lower bound is a
        # numerical certificate; this avoids redundant solves, not priorities.
        algebraic = saved is not None and abs(value(objective, saved) - lb) <= 1e-9
        pass_start = time.perf_counter()
        bound = None
        gap = None
        status = "lower_bound_attained" if algebraic else "not_solved"
        certified = algebraic
        worst = 0.0
        if not algebraic:
            if saved is not None:
                m.setAttr("Start", m.getVars(), saved.tolist())
            m.Params.TimeLimit = max(0.001, remaining)
            m.setObjective(objective, GRB.MINIMIZE)
            m.optimize()
            status = int(m.Status)
            candidate = np.asarray(m.getAttr("X")) if m.SolCount else None
            if candidate is not None:
                integer_mask = np.asarray(m.getAttr("VType")) != "C"
                integer_coordinates = candidate[integer_mask]
                nearest = np.rint(integer_coordinates)
                if np.all(np.abs(integer_coordinates - nearest) <= settings.integrality_tolerance):
                    candidate[integer_mask] = nearest
            candidates = []
            for tag, vector in (("saved", saved), ("incumbent", candidate)):
                valid, residual = feasibility(m, vector, settings.validation_tolerance)
                if valid:
                    # Saved plan wins exact ties by stable insertion order.
                    candidates.append((value(objective, vector), tag, vector, residual))
            if candidates:
                chosen = min(candidates, key=lambda row: row[0])
                saved, worst = chosen[2].copy(), chosen[3]
            else:
                saved = None
            if m.SolCount:
                bound = numeric_attribute(m, "ObjBound")
                gap = numeric_attribute(m, "MIPGap") if m.IsMIP else 0.0
            certified = m.Status == GRB.OPTIMAL and saved is not None
            if certified and integer:
                # Fixing an integer optimum needs an integer-compatible bound.
                selected = round(value(objective, saved))
                certified = bound is not None and math.ceil(bound - 1e-6) >= selected
        optimum = None if saved is None else value(objective, saved)
        records.append(
            {
                "pass": number,
                "priority": name,
                "status": status,
                "min_objective": optimum,
                "bound": lb if algebraic else bound,
                "gap": 0.0 if algebraic else gap,
                "certified": bool(certified),
                "seconds": time.perf_counter() - pass_start,
                "protection": 0 if integer else protection,
                "max_residual": worst,
            }
        )
        if not certified:
            failure = "no_feasible_plan" if saved is None else "priority_not_certified"
            break
        last_certified = number
        if integer:
            m.addConstr(objective == round(optimum), name=f"protect_integer_{number}")
        else:
            m.addConstr(
                objective <= optimum + protection, name=f"protect_continuous_{number}"
            )
    m.update()
    valid, residual = feasibility(m, saved, settings.validation_tolerance)
    if not valid:
        saved = None
        failure = "returned_plan_failed_validation"
    diagnostics = {
        "last_certified_pass": last_certified,
        "total_priorities": len(objectives),
        "hierarchy_complete": last_certified == len(objectives),
        "failure": failure,
        "max_plan_residual": residual if math.isfinite(residual) else None,
        "variables": m.NumVars,
        "constraints": m.NumConstrs,
        "optimizer_calls": sum(isinstance(r["status"], int) for r in records),
        "scenario_forecast_contribution": (
            [] if saved is None else [value(p, saved) for p in plan.scenario_profits]
        ),
        "runtime_seconds": time.perf_counter() - started_at,
        "forecast_profit": None if saved is None else value(plan.profit, saved),
    }
    return saved, diagnostics, records
