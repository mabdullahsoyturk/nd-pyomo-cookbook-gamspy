"""Unit commitment with semi-continuous output (04.06-Unit-Commitment).

Demand and unit costs are random in the notebook and stored in `data/` here. The
notebook's second model states "off, or output of at least pmin" as a disjunction;
its hull reformulation is written out.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = json.loads((Path(__file__).resolve().parent.parent / "data" / "unit_commitment.json").read_text())


def solve():
    p_min, p_max = DATA["pmin"], DATA["pmax"]
    m = gp.Container()
    t = gp.Set(m, "t", records=range(1, len(DATA["demand"]) + 1), description="periods")
    n = gp.Set(m, "n", records=range(1, len(DATA["a"]) + 1), description="generating units")
    demand = gp.Parameter(m, "demand", domain=t, records=list(enumerate(DATA["demand"], 1)))
    a = gp.Parameter(m, "a", domain=n, records=list(enumerate(DATA["a"], 1)), description="cost per unit of power")
    b = gp.Parameter(m, "b", domain=n, records=list(enumerate(DATA["b"], 1)), description="cost of running")

    x = gp.Variable(m, "x", type="positive", domain=[n, t], description="power")
    x.up[n, t] = p_max
    meet = gp.Equation(m, "meet", domain=t)
    meet[t] = gp.Sum(n, x[n, t]) == demand[t]

    u = gp.Variable(m, "u", type="binary", domain=[n, t], description="unit is on")
    lower = gp.Equation(m, "lower", domain=[n, t])
    lower[n, t] = p_min * u[n, t] <= x[n, t]
    upper = gp.Equation(m, "upper", domain=[n, t])
    upper[n, t] = x[n, t] <= p_max * u[n, t]
    conventional = gp.Model(
        m,
        "conventional",
        equations=[meet, lower, upper],
        problem="MIP",
        sense="min",
        objective=gp.Sum([n, t], a[n] * x[n, t] + b[n] * u[n, t]),
    )

    d = gp.Set(m, "d", records=["off", "on"], description="disjuncts")
    y = gp.Variable(m, "y", type="binary", domain=[n, t, d], description="disjunct is active")
    part = gp.Variable(m, "part", type="positive", domain=[n, t, d], description="power within a disjunct")
    part.fx[n, t, "off"] = 0
    choose = gp.Equation(m, "choose", domain=[n, t])
    choose[n, t] = gp.Sum(d, y[n, t, d]) == 1
    gather = gp.Equation(m, "gather", domain=[n, t])
    gather[n, t] = x[n, t] == gp.Sum(d, part[n, t, d])
    bound = gp.Equation(m, "bound", domain=[n, t, d])
    bound[n, t, d] = part[n, t, d] <= p_max * y[n, t, d]
    running = gp.Equation(m, "running", domain=[n, t])
    running[n, t] = part[n, t, "on"] >= p_min * y[n, t, "on"]
    hull = gp.Model(
        m,
        "hull",
        equations=[meet, choose, gather, bound, running],
        problem="MIP",
        sense="min",
        objective=gp.Sum([n, t], a[n] * x[n, t] + b[n] * y[n, t, "on"]),
    )

    results = {}
    for name, model in {"semicontinuous": conventional, "hull": hull}.items():
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
        assert model.status == gp.ModelStatus.OptimalGlobal
        results[name] = model.objective_value
    return results


if __name__ == "__main__":
    print(solve())
