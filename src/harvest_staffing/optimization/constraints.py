"""Translate named Gurobi rows back to reviewed equation families.

All rows are constructed together in model.build_model so the complete
remaining-season formulation is reviewable in one file. This small dictionary
is for interpreting solver rows and residual diagnostics, not a second builder.
Nonnegativity, upper bounds and domains also appear as variable attributes.
"""

ROW_EQUATIONS = {
    "size_lower_": "eq:size:1",
    "size_upper_": "eq:size:2",
    "required_": "eq:activation:1",
    "optional_": "eq:activation:2",
    "balance_": "eq:planbalance:1",
    "late_source_": "eq:planbounds:4",
    "capacity_": "eq:plancapacity",
    "guest_schedule_": "eq:planschedules:4",
    "regular_": "eq:planhours:2",
    "overtime_": "eq:planhours:4",
    "productive_": "eq:planhours:6",
    "guest_use_": "eq:planpriority1:1",
    "domestic_schedule_priority_": "eq:planpriority1:2",
    "domestic_productive_priority_": "eq:planpriority2:1",
    "postharvest_backlog_": "eq:planned_backlog_boundaries:2",
    "remaining_allowance": "eq:plancap",
    "protect_integer_": "eq:lex_protect_integer",
    "protect_continuous_": "eq:lex_protect_continuous",
}


def equation_for_row(name):
    for prefix in sorted(ROW_EQUATIONS, key=len, reverse=True):
        if name.startswith(prefix):
            return ROW_EQUATIONS[prefix]
    return "Comparator-specific row or unrecognized row; inspect model.py"
