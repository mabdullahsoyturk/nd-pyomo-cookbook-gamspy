"""Exercise: at most N days of operation between shutdowns (04.04-Maintenance-Planning).

The number of maintenance periods is free. On every day the unit either operates
or is inside a maintenance period of three days, and no window of N + 1 days may
consist of operating days only. N is 20 here.
"""

import gamspy as gp
from _maintenance import LENGTH, maintenance_data, window

LONGEST_RUN = 20


def solve():
    m = gp.Container()
    t, s, first, profit = maintenance_data(m)
    x = gp.Variable(m, "x", type="binary", domain=t, description="unit operates")
    y = gp.Variable(m, "y", type="binary", domain=t, description="maintenance starts")
    mode = gp.Equation(m, "mode", domain=t, description="operating, or in maintenance started on day s")
    mode[t] = x[t] + gp.Sum(first[s].where[window(s, t, LENGTH)], y[s]) == 1
    run = gp.Equation(m, "run", domain=t)
    run[t].where[gp.Ord(t) <= gp.Card(t) - LONGEST_RUN] = (
        gp.Sum(s.where[window(t, s, LONGEST_RUN + 1)], x[s]) <= LONGEST_RUN
    )
    model = gp.Model(
        m,
        "longest_run",
        equations=[mode, run],
        problem="MIP",
        sense="max",
        objective=gp.Sum(t, profit[t] * x[t]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "starts": [day for day, on in y.toDict().items() if on > 0.5]}


if __name__ == "__main__":
    print(solve())
