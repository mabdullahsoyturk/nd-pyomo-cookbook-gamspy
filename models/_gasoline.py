"""Data and model of the gasoline blending notebook, shared by the base case and the exercises."""

import gamspy as gp

PRODUCTS = {  # price, octane, RVPmin, RVPmax, benzene
    "Regular": (2.75, 87, 0.0, 15.0, 1.1),
    "Premium": (2.85, 91, 0.0, 15.0, 1.1),
}
STREAMS = {  # RON, MON, RVP, benzene, cost, gallons available
    "Butane": (93.0, 92.0, 54.0, 0.00, 0.85, 30000),
    "LSR": (78.0, 76.0, 11.2, 0.73, 2.05, 35000),
    "Isomerate": (83.0, 81.1, 13.5, 0.00, 2.20, 0),
    "Reformate": (100.0, 88.2, 3.2, 1.85, 2.80, 60000),
    "Reformate LB": (93.7, 84.0, 2.8, 0.12, 2.75, 0),
    "FCC Naphtha": (92.1, 77.1, 1.4, 1.06, 2.60, 70000),
    "Alkylate": (97.3, 95.9, 4.6, 0.00, 2.75, 40000),
}


def blend(products=PRODUCTS, streams=STREAMS, alternatives=()):
    """Most profitable blend: (profit, volumes, chosen alternatives).

    `alternatives` lists groups of streams of which only one can be produced; the
    amount available of each is then multiplied by a binary variable.
    """
    m = gp.Container()
    s = gp.Set(m, "s", records=list(streams), description="refinery streams")
    p = gp.Set(m, "p", records=list(products), description="gasoline products")
    spec = gp.Set(m, "spec", records=["octane", "RVPmin", "RVPmax", "benzene"], description="quality limits")
    price = gp.Parameter(m, "price", domain=p, records=[(k, v[0]) for k, v in products.items()])
    cost = gp.Parameter(m, "cost", domain=s, records=[(k, v[4]) for k, v in streams.items()])
    avail = gp.Parameter(m, "avail", domain=s, records=[(k, v[5]) for k, v in streams.items()])

    # Every specification reads sum(s, margin[s, p, spec] * x[s, p]) >= 0. Vapour pressures blend with the
    # power 1.25; the octane number is the mean of RON and MON.
    rows = []
    for sn, (ron, mon, rvp, benzene, _, _) in streams.items():
        for pn, (_, octane, rvp_min, rvp_max, benzene_max) in products.items():
            rows += [
                (sn, pn, "octane", (ron + mon) / 2 - octane),
                (sn, pn, "RVPmin", rvp**1.25 - rvp_min**1.25),
                (sn, pn, "RVPmax", rvp_max**1.25 - rvp**1.25),
                (sn, pn, "benzene", benzene_max - benzene),
            ]
    margin = gp.Parameter(m, "margin", domain=[s, p, spec], records=rows)

    group = gp.Set(m, "group", records=range(max(1, len(alternatives))), description="groups of alternative streams")
    member = gp.Set(
        m, "member", domain=[group, s], records=[(n, sn) for n, names in enumerate(alternatives) for sn in names]
    )
    optional = gp.Set(m, "optional", domain=s, records=[sn for names in alternatives for sn in names])

    x = gp.Variable(m, "x", type="positive", domain=[s, p], description="gallons of stream s in product p")
    use = gp.Variable(m, "use", type="binary", domain=s, description="stream is produced")
    use.fx[s].where[~optional[s]] = 1
    supply = gp.Equation(m, "supply", domain=s)
    supply[s] = gp.Sum(p, x[s, p]) <= avail[s] * use[s]
    quality = gp.Equation(m, "quality", domain=[p, spec])
    quality[p, spec] = gp.Sum(s, margin[s, p, spec] * x[s, p]) >= 0
    one = gp.Equation(m, "one", domain=group)
    one[group] = gp.Sum(member[group, s], use[s]) <= 1
    model = gp.Model(
        m,
        "gasoline",
        equations=[supply, quality, one],
        problem="MIP",
        sense="max",
        objective=gp.Sum([s, p], (price[p] - cost[s]) * x[s, p]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value, x.toDict(), [name for name, value in use.toDict().items() if value > 0.5]
