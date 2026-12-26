"""Cheapest blend of two beers and water with a given alcohol content (02.03-Linear-Blending-Problem)."""

import gamspy as gp

COMPONENTS = {  # alcohol by volume, cost per gallon
    "A": (0.045, 0.32),
    "B": (0.037, 0.25),
    "W": (0.000, 0.05),
}
VOLUME, ABV = 100, 0.040


def solve():
    m = gp.Container()
    c = gp.Set(m, "c", records=list(COMPONENTS), description="blending components")
    abv = gp.Parameter(m, "abv", domain=c, records=[(k, v[0]) for k, v in COMPONENTS.items()])
    cost = gp.Parameter(m, "cost", domain=c, records=[(k, v[1]) for k, v in COMPONENTS.items()])
    x = gp.Variable(m, "x", type="positive", domain=c, description="gallons used")
    volume = gp.Equation(m, "volume")
    volume[...] = gp.Sum(c, x[c]) == VOLUME
    strength = gp.Equation(m, "strength")
    strength[...] = gp.Sum(c, x[c] * (abv[c] - ABV)) == 0
    model = gp.Model(
        m, "beer_blend", equations=[volume, strength], problem="LP", sense="min", objective=gp.Sum(c, cost[c] * x[c])
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "x": x.toDict()}


if __name__ == "__main__":
    print(solve())
