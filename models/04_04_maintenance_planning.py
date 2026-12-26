"""Best days for four maintenance shutdowns (04.04-Maintenance-Planning).

Four models: big-M and hull reformulation of the shutdown rule, then with ramping
of the capacity, and finally with at least ten days between two maintenance
periods. The daily profits are random in the notebook and stored in `data/` here.
In the hull version the disaggregated variables have been eliminated by hand,
which leaves one constraint per day instead of one per maintenance period.
"""

import gamspy as gp
from _maintenance import LENGTH, RAMP_DOWN, RAMP_UP, maintenance_data, window

PERIODS = 4
SPACING = 10


def plan(rule, ramp=False, spacing=0):
    m = gp.Container()
    t, s, first, profit = maintenance_data(m)
    x = gp.Variable(m, "x", type="positive" if ramp else "binary", domain=t, description="operating level")
    x.up[t] = 1
    y = gp.Variable(m, "y", type="binary", domain=t, description="maintenance starts")

    number = gp.Equation(m, "number")
    number[...] = gp.Sum(first[t], y[t]) == PERIODS
    spread = gp.Equation(m, "spread", domain=t, description="one start in any window")
    spread[first[t]] = gp.Sum(s.where[window(t, s, LENGTH + spacing)], y[s]) <= 1

    if rule == "big_m":
        off = gp.Equation(m, "off", domain=t)
        off[first[t]] = gp.Sum(s.where[window(t, s, LENGTH)], x[s]) <= (LENGTH + spacing) * (1 - y[t])
    else:  # hull of [y(t) = 0] or [x = 0 during the period]
        active = gp.Variable(m, "active", type="binary", domain=t, description="second disjunct holds")
        start_allowed = gp.Equation(m, "start_allowed", domain=t)
        start_allowed[first[t]] = y[t] <= active[t]
        off = gp.Equation(m, "off", domain=[t, s])
        off[first[t], s].where[window(t, s, LENGTH)] = x[s] <= 1 - active[t]
    if ramp:
        up = gp.Variable(m, "up", type="positive", domain=t)
        down = gp.Variable(m, "down", type="positive", domain=t)
        up.up[t] = RAMP_UP
        down.up[t] = RAMP_DOWN
        change = gp.Equation(m, "change", domain=t)
        change[t].where[~t.first] = x[t] == x[t.lag(1)] + up[t] - down[t]

    model = gp.Model(
        m,
        "maintenance",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum(t, profit[t] * x[t]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    return {
        "big_m": plan("big_m"),
        "hull": plan("hull"),
        "ramp": plan("hull", ramp=True),
        "ramp_spacing": plan("big_m", ramp=True, spacing=SPACING),
    }


if __name__ == "__main__":
    print(solve())
