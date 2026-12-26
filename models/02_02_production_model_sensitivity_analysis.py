"""Shadow prices and slacks of the production model (02.02-Production-Model-Sensitivity-Analysis).

The notebook also derives the shadow prices with numpy from the matrix of active
constraints; only the optimisation model is translated.
"""

import gamspy as gp

PROFIT = {"x": 40, "y": 30}
CAPACITY = {"demand": 40, "laborA": 80, "laborB": 100}
USAGE = [("demand", "x", 1), ("laborA", "x", 1), ("laborA", "y", 1), ("laborB", "x", 2), ("laborB", "y", 1)]


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=list(PROFIT), description="products")
    r = gp.Set(m, "r", records=list(CAPACITY), description="resources and market limits")
    profit = gp.Parameter(m, "profit", domain=p, records=list(PROFIT.items()))
    capacity = gp.Parameter(m, "capacity", domain=r, records=list(CAPACITY.items()))
    usage = gp.Parameter(m, "usage", domain=[r, p], records=USAGE)
    q = gp.Variable(m, "q", type="positive", domain=p, description="weekly production")

    limit = gp.Equation(m, "limit", domain=r)
    limit[r] = gp.Sum(p, usage[r, p] * q[p]) <= capacity[r]
    model = gp.Model(
        m, "production", equations=[limit], problem="LP", sense="max", objective=gp.Sum(p, profit[p] * q[p])
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    activity = limit.records.set_index("r")
    return {
        "objective": model.objective_value,
        "q": q.toDict(),
        "dual": activity["marginal"].to_dict(),
        "slack": (activity["upper"] - activity["level"]).to_dict(),
    }


if __name__ == "__main__":
    print(solve())
