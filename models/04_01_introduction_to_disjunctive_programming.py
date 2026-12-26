"""Vitamin blend with incompatible components (04.01-Introduction_to_Disjunctive_Programming).

Three models, as in the notebook: without the compatibility rule, with the rule as
a big-M constraint, and with the rule as a disjunction. GAMSPy has no automatic
hull transformation, so the hull reformulation of the disjunction is written out.
"""

import gamspy as gp

COMPONENTS = {  # cost and composition
    "A": {"cost": 2.0, "Vit A": 0.5, "Vit B": 0.2},
    "B": {"cost": 2.0, "Vit A": 0.4, "Vit B": 0.1},
    "C": {"cost": 5.0, "Vit A": 0.3, "Vit B": 0.3},
}
REQUIREMENTS = {"Vit A": (0.0, 0.4), "Vit B": (0.2, 1.0)}
EXCLUDED_PAIRS = [("A", "B")]
BIG_M = 100


def solve():
    m = gp.Container()
    c = gp.Set(m, "c", records=list(COMPONENTS), description="components")
    cc = gp.Alias(m, "cc", c)
    r = gp.Set(m, "r", records=list(REQUIREMENTS), description="vitamins")
    pair = gp.Set(m, "pair", domain=[c, cc], records=EXCLUDED_PAIRS, description="components that cannot be mixed")
    cost = gp.Parameter(m, "cost", domain=c, records=[(k, v["cost"]) for k, v in COMPONENTS.items()])
    content = gp.Parameter(
        m, "content", domain=[c, r], records=[(k, n, v[n]) for k, v in COMPONENTS.items() for n in REQUIREMENTS]
    )
    lower = gp.Parameter(m, "lower", domain=r, records=[(k, v[0]) for k, v in REQUIREMENTS.items()])
    upper = gp.Parameter(m, "upper", domain=r, records=[(k, v[1]) for k, v in REQUIREMENTS.items()])

    x = gp.Variable(m, "x", type="positive", domain=c, description="mass fraction")
    mass = gp.Equation(m, "mass")
    mass[...] = gp.Sum(c, x[c]) == 1
    at_least = gp.Equation(m, "at_least", domain=r)
    at_least[r] = gp.Sum(c, content[c, r] * x[c]) >= lower[r]
    at_most = gp.Equation(m, "at_most", domain=r)
    at_most[r] = gp.Sum(c, content[c, r] * x[c]) <= upper[r]
    blend = [mass, at_least, at_most]

    # big-M: y = 1 keeps the first component of the pair, y = 0 the second
    y = gp.Variable(m, "y", type="binary", domain=[c, cc])
    first = gp.Equation(m, "first", domain=[c, cc])
    first[pair[c, cc]] = x[c] <= BIG_M * y[c, cc]
    second = gp.Equation(m, "second", domain=[c, cc])
    second[pair[c, cc]] = x[cc] <= BIG_M * (1 - y[c, cc])

    # hull of [x(first) = 0] or [x(second) = 0]: one copy of x and one binary per disjunct
    d = gp.Set(m, "d", records=["no_first", "no_second"], description="disjuncts")
    e = gp.Alias(m, "e", c)
    active = gp.Variable(m, "active", type="binary", domain=[c, cc, d])
    copy = gp.Variable(m, "copy", type="positive", domain=[c, cc, d, e], description="x within a disjunct")
    copy.fx[c, cc, "no_first", c] = 0
    copy.fx[c, cc, "no_second", cc] = 0
    choose = gp.Equation(m, "choose", domain=[c, cc])
    choose[pair[c, cc]] = gp.Sum(d, active[c, cc, d]) == 1
    bound = gp.Equation(m, "bound", domain=[c, cc, d, e], description="x is at most 1")
    bound[pair[c, cc], d, e] = copy[c, cc, d, e] <= active[c, cc, d]
    gather = gp.Equation(m, "gather", domain=[c, cc, e])
    gather[pair[c, cc], e] = x[e] == gp.Sum(d, copy[c, cc, d, e])

    versions = {
        "without_compatibility": ("LP", []),
        "big_m": ("MIP", [first, second]),
        "hull": ("MIP", [choose, bound, gather]),
    }
    results = {}
    for name, (problem, compatibility) in versions.items():
        model = gp.Model(
            m,
            name,
            equations=blend + compatibility,
            problem=problem,
            sense="min",
            objective=gp.Sum(c, cost[c] * x[c]),
        )
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
        assert model.status == gp.ModelStatus.OptimalGlobal
        results[name] = model.objective_value
    return results | {"x": x.toDict()}


if __name__ == "__main__":
    print(solve())
