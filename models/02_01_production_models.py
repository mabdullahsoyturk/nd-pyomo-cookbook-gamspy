"""Production planning with limited labour and demand (02.01-Production-Models-with-Linear-Constraints).

The notebook solves three small LPs: product X alone, product Y alone, and both
together. They are one model here, solved for different sets of offered products.
"""

import gamspy as gp

PROFIT = {"x": 40, "y": 30}
CAPACITY = {"demand": 40, "laborA": 80, "laborB": 100}
USAGE = [("demand", "x", 1), ("laborA", "x", 1), ("laborA", "y", 1), ("laborB", "x", 2), ("laborB", "y", 1)]


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=list(PROFIT), description="products")
    offered = gp.Set(m, "offered", domain=p, description="products in the current plan")
    r = gp.Set(m, "r", records=list(CAPACITY), description="resources and market limits")
    profit = gp.Parameter(m, "profit", domain=p, records=list(PROFIT.items()))
    capacity = gp.Parameter(m, "capacity", domain=r, records=list(CAPACITY.items()))
    usage = gp.Parameter(m, "usage", domain=[r, p], records=USAGE)
    q = gp.Variable(m, "q", type="positive", domain=p, description="weekly production")

    limit = gp.Equation(m, "limit", domain=r)
    limit[r] = gp.Sum(offered[p], usage[r, p] * q[p]) <= capacity[r]
    model = gp.Model(
        m, "production", equations=[limit], problem="LP", sense="max", objective=gp.Sum(offered[p], profit[p] * q[p])
    )

    results = {}
    for name, products in {"product_x": ["x"], "product_y": ["y"], "mixed": ["x", "y"]}.items():
        offered.setRecords(products)
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        results[name] = model.objective_value
    return results | q.toDict()  # quantities of the mixed plan


if __name__ == "__main__":
    print(solve())
