"""Exercises on the single product plans (02.01-Production-Models-with-Linear-Constraints).

Product X with a larger demand; the wage of labour B at which product X earns
nothing; and the value of an extra hour of labour A for product Y.
"""

import gamspy as gp

PRICE, MATERIAL, WAGE_A, WAGE_B = 270, 100, 50, 40


def product_x(demand):
    m = gp.Container()
    x = gp.Variable(m, "x", type="positive")
    labor_a = gp.Equation(m, "labor_a", definition=x <= 80)
    labor_b = gp.Equation(m, "labor_b", definition=2 * x <= 100)
    market = gp.Equation(m, "market", definition=x <= demand)
    profit = (PRICE - MATERIAL - WAGE_A - 2 * WAGE_B) * x
    model = gp.Model(m, "x_only", equations=[labor_a, labor_b, market], problem="LP", sense="max", objective=profit)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def break_even_wage():
    """Highest wage of labour B with a non-negative profit per unit."""
    m = gp.Container()
    wage = gp.Variable(m, "wage", type="positive")
    earns = gp.Equation(m, "earns", definition=PRICE - MATERIAL - WAGE_A - 2 * wage >= 0)
    model = gp.Model(m, "break_even", equations=[earns], problem="LP", sense="max", objective=wage)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def product_y():
    m = gp.Container()
    r = gp.Set(m, "r", records=["laborA", "laborB"])
    hours = gp.Parameter(m, "hours", domain=r, records=[("laborA", 80), ("laborB", 100)])
    y = gp.Variable(m, "y", type="positive")
    limit = gp.Equation(m, "limit", domain=r)
    limit[r] = y <= hours[r]
    model = gp.Model(m, "y_only", equations=[limit], problem="LP", sense="max", objective=30 * y)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return limit.records.set_index("r")["marginal"].to_dict()


def solve():
    return {
        "profit_demand_50": product_x(50),
        "profit_demand_60": product_x(60),
        "break_even_wage_b": break_even_wage(),
        "value_of_labor_for_y": product_y(),
    }


if __name__ == "__main__":
    print(solve())
