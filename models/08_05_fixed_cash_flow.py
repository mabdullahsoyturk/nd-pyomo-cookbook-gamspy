"""Smallest investment that pays a fixed amount every year (08.05-Real-Options, first model)."""

import gamspy as gp

YEARS, RATE, PAYMENT = 10, 0.10, 10000


def solve():
    m = gp.Container()
    k = gp.Set(m, "k", records=range(YEARS + 1), description="years")
    y = gp.Variable(m, "y", type="positive", domain=k, description="balance before the payment")
    grow = gp.Equation(m, "grow", domain=k)
    grow[k].where[gp.Ord(k) > 1] = (y[k.lag(1)] - PAYMENT) * (1 + RATE) >= y[k]
    model = gp.Model(m, "annuity", equations=[grow], problem="LP", sense="min", objective=1 * y["0"])
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value}


if __name__ == "__main__":
    print(solve())
