"""Transportation model shared by the notebook case and its exercise."""

import gamspy as gp

DEMAND = {"Lon": 125, "Ber": 175, "Maa": 225, "Ams": 250, "Utr": 225, "Hag": 200}
COST = {  # euro per ton; 1000 marks a link that does not exist
    "Arn": {"Lon": 1000, "Ber": 2.5, "Maa": 1.6, "Ams": 1.4, "Utr": 0.8, "Hag": 1.4},
    "Gou": {"Lon": 2.5, "Ber": 1000, "Maa": 2.0, "Ams": 1.0, "Utr": 1.0, "Hag": 0.8},
}


def transport(supply_data, demand_data=DEMAND):
    m = gp.Container()
    s = gp.Set(m, "s", records=list(supply_data), description="sources")
    c = gp.Set(m, "c", records=list(demand_data), description="customers")
    supply = gp.Parameter(m, "supply", domain=s, records=list(supply_data.items()))
    demand = gp.Parameter(m, "demand", domain=c, records=list(demand_data.items()))
    cost = gp.Parameter(
        m, "cost", domain=[s, c], records=[(i, j, v) for i, row in COST.items() for j, v in row.items()]
    )
    x = gp.Variable(m, "x", type="positive", domain=[s, c], description="tons shipped")
    source = gp.Equation(m, "source", domain=s)
    source[s] = gp.Sum(c, x[s, c]) <= supply[s]
    customer = gp.Equation(m, "customer", domain=c)
    customer[c] = gp.Sum(s, x[s, c]) == demand[c]
    model = gp.Model(
        m,
        "transport",
        equations=[source, customer],
        problem="LP",
        sense="min",
        objective=gp.Sum([s, c], cost[s, c] * x[s, c]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    shipped = x.toDict()
    return {
        "objective": model.objective_value,
        "shipments": {i: {j: shipped[i, j] for j in demand_data} for i in supply_data},
        "margin_source": source.records.set_index("s")["marginal"].to_dict(),
        "margin_customer": customer.records.set_index("c")["marginal"].to_dict(),
    }
