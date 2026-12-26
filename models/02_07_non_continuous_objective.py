"""Production planning with bonuses above a production level (02.07-Non-Continuous-Objective).

Without bonuses the problem is an LP. With bonuses the production is split into
the part up to the level and the part above it, linked by big-M constraints. The
jump of the profit at the level is the fixed bonus plus the extra unit profit
earned on the units below the level (600 for both products).
"""

import gamspy as gp
from _bonus import BONUS, CAPACITY, PROFIT, USAGE

BIG_M = 100


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=list(PROFIT), description="products")
    b = gp.Set(m, "b", domain=p, records=list(BONUS), description="products with a bonus")
    r = gp.Set(m, "r", records=list(CAPACITY), description="resources and market limits")
    profit = gp.Parameter(m, "profit", domain=p, records=list(PROFIT.items()))
    capacity = gp.Parameter(m, "capacity", domain=r, records=list(CAPACITY.items()))
    usage = gp.Parameter(m, "usage", domain=[r, p], records=USAGE)
    level = gp.Parameter(m, "level", domain=p, records=[(k, v["level"]) for k, v in BONUS.items()])
    high = gp.Parameter(m, "high", domain=p, records=[(k, v["profit"]) for k, v in BONUS.items()])
    fixed = gp.Parameter(m, "fixed", domain=p, records=[(k, v["fixed"]) for k, v in BONUS.items()])
    jump = gp.Parameter(m, "jump", domain=p)
    jump[b[p]] = fixed[p] + (high[p] - profit[p]) * level[p]

    q = gp.Variable(m, "q", type="positive", domain=p, description="production")
    q0 = gp.Variable(m, "q0", type="positive", domain=p, description="production up to the bonus level")
    q1 = gp.Variable(m, "q1", type="positive", domain=p, description="production above the bonus level")
    on = gp.Variable(m, "on", type="binary", domain=p, description="bonus is earned")
    q0.up[b[p]] = level[p]

    limit = gp.Equation(m, "limit", domain=r)
    limit[r] = gp.Sum(p, usage[r, p] * q[p]) <= capacity[r]
    split = gp.Equation(m, "split", domain=p)
    split[b[p]] = q[p] == q0[p] + q1[p]
    reached = gp.Equation(m, "reached", domain=p)
    reached[b[p]] = q0[p] >= level[p] - BIG_M * (1 - on[p])
    above = gp.Equation(m, "above", domain=p)
    above[b[p]] = q1[p] <= BIG_M * on[p]

    plain = gp.Model(m, "plain", equations=[limit], problem="LP", sense="max", objective=gp.Sum(p, profit[p] * q[p]))
    plain.solve()
    assert plain.status == gp.ModelStatus.OptimalGlobal
    without_bonus = plain.objective_value

    bonus = gp.Model(
        m,
        "bonus",
        equations=[limit, split, reached, above],
        problem="MIP",
        sense="max",
        objective=gp.Sum(p.where[~b[p]], profit[p] * q[p])
        + gp.Sum(b[p], profit[p] * q0[p] + high[p] * q1[p] + jump[p] * on[p]),
    )
    bonus.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert bonus.status == gp.ModelStatus.OptimalGlobal
    production = q.toDict()
    return {
        "without_bonus": without_bonus,
        "with_bonus": bonus.objective_value,
        "y": production["y"],
        "z": production["z"],
    }


if __name__ == "__main__":
    print(solve())
