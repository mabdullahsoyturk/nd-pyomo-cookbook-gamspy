"""Exercise: the bonus problem as a disjunctive model with data tables (02.07-Non-Continuous-Objective).

Each product with a bonus has two disjuncts: production below the level at the
normal profit, or above it at the higher profit plus the fixed bonus. The hull
reformulation needs no big-M; the upper bounds come from the resources.
"""

import gamspy as gp
from _bonus import BONUS, CAPACITY, PROFIT, USAGE


def solve():
    tiers = {}
    for name, usual in PROFIT.items():
        most = min(CAPACITY[r] / use for r, p, use in USAGE if p == name)
        if name in BONUS:
            level = BONUS[name]["level"]
            tiers[name, "normal"] = (0, level, usual, 0)
            tiers[name, "bonus"] = (level, most, BONUS[name]["profit"], BONUS[name]["fixed"])
        else:
            tiers[name, "normal"] = (0, most, usual, 0)

    m = gp.Container()
    p = gp.Set(m, "p", records=list(PROFIT), description="products")
    d = gp.Set(m, "d", records=["normal", "bonus"], description="disjuncts")
    has = gp.Set(m, "has", domain=[p, d], records=list(tiers))
    r = gp.Set(m, "r", records=list(CAPACITY), description="resources and market limits")
    capacity = gp.Parameter(m, "capacity", domain=r, records=list(CAPACITY.items()))
    usage = gp.Parameter(m, "usage", domain=[r, p], records=USAGE)
    low, high, profit, fixed = (
        gp.Parameter(m, name, domain=[p, d], records=[(*key, row[n]) for key, row in tiers.items()])
        for n, name in enumerate(["low", "high", "profit", "fixed"])
    )
    q = gp.Variable(m, "q", type="positive", domain=[p, d], description="production within a disjunct")
    y = gp.Variable(m, "y", type="binary", domain=[p, d], description="disjunct is active")
    choose = gp.Equation(m, "choose", domain=p)
    choose[p] = gp.Sum(has[p, d], y[p, d]) == 1
    at_least = gp.Equation(m, "at_least", domain=[p, d])
    at_least[has[p, d]] = q[p, d] >= low[p, d] * y[p, d]
    at_most = gp.Equation(m, "at_most", domain=[p, d])
    at_most[has[p, d]] = q[p, d] <= high[p, d] * y[p, d]
    limit = gp.Equation(m, "limit", domain=r)
    limit[r] = gp.Sum(has[p, d], usage[r, p] * q[p, d]) <= capacity[r]
    model = gp.Model(
        m,
        "bonus_hull",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum(has[p, d], profit[p, d] * q[p, d] + fixed[p, d] * y[p, d]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "q": q.toDict()}


if __name__ == "__main__":
    print(solve())
