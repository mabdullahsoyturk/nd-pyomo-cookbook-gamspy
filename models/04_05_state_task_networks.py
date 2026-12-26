"""Multipurpose batch plant as a state-task network (notebook 04.05).

The notebook lists the same plant twice, with a horizon of 10 and of 16 hours, and
solves the second one. Both are solved here.
"""

import gamspy as gp

STATES = {  # capacity, initial inventory, price
    "Feed_A": (500, 500, 0),
    "Feed_B": (500, 500, 0),
    "Feed_C": (500, 500, 0),
    "Hot_A": (100, 0, -100),
    "Int_AB": (200, 0, -100),
    "Int_BC": (150, 0, -100),
    "Impure_E": (100, 0, -100),
    "Product_1": (500, 0, 10),
    "Product_2": (500, 0, 10),
}
INPUTS = [  # state, task, fraction of the batch
    ("Feed_A", "Heating", 1.0),
    ("Feed_B", "Reaction_1", 0.5),
    ("Feed_C", "Reaction_1", 0.5),
    ("Feed_C", "Reaction_3", 0.2),
    ("Hot_A", "Reaction_2", 0.4),
    ("Int_AB", "Reaction_3", 0.8),
    ("Int_BC", "Reaction_2", 0.6),
    ("Impure_E", "Separation", 1.0),
]
OUTPUTS = [  # task, state, fraction of the batch, hours until it is available
    ("Heating", "Hot_A", 1.0, 1),
    ("Reaction_2", "Product_1", 0.4, 2),
    ("Reaction_2", "Int_AB", 0.6, 2),
    ("Reaction_1", "Int_BC", 1.0, 2),
    ("Reaction_3", "Impure_E", 1.0, 1),
    ("Separation", "Int_AB", 0.1, 2),
    ("Separation", "Product_2", 0.9, 1),
]
UNIT_TASKS = [  # unit, task, smallest batch, largest batch, cost per batch, cost per kg, cleaning time
    ("Heater", "Heating", 0, 100, 1, 0, 0),
    ("Reactor_1", "Reaction_1", 0, 80, 1, 0, 0),
    ("Reactor_1", "Reaction_2", 0, 80, 1, 0, 0),
    ("Reactor_1", "Reaction_3", 0, 80, 1, 0, 0),
    ("Reactor_2", "Reaction_1", 0, 80, 1, 0, 0),
    ("Reactor_2", "Reaction_2", 0, 80, 1, 0, 0),
    ("Reactor_2", "Reaction_3", 0, 80, 1, 0, 0),
    ("Still", "Separation", 0, 200, 1, 0, 0),
]


def plan(horizon):
    m = gp.Container()
    t = gp.Set(m, "t", records=range(horizon + 1), description="hours")
    tt = gp.Alias(m, "tt", t)
    s = gp.Set(m, "s", records=list(STATES), description="states")
    i = gp.Set(m, "i", records=list(dict.fromkeys(row[1] for row in UNIT_TASKS)), description="tasks")
    j = gp.Set(m, "j", records=list(dict.fromkeys(row[0] for row in UNIT_TASKS)), description="units")
    can = gp.Set(m, "can", domain=[i, j], records=[(row[1], row[0]) for row in UNIT_TASKS], description="j can do i")
    makes = gp.Set(m, "makes", domain=[i, s], records=[row[:2] for row in OUTPUTS])

    capacity, initial, price = (
        gp.Parameter(m, name, domain=s, records=[(k, v[n]) for k, v in STATES.items()])
        for n, name in enumerate(["capacity", "initial", "price"])
    )
    rho_in = gp.Parameter(m, "rho_in", domain=[s, i], records=INPUTS)
    rho_out = gp.Parameter(m, "rho_out", domain=[i, s], records=[(a, b, r) for a, b, r, _ in OUTPUTS])
    delay = gp.Parameter(m, "delay", domain=[i, s], records=[(a, b, d) for a, b, _, d in OUTPUTS])
    b_min, b_max, cost, unit_cost, clean = (
        gp.Parameter(m, name, domain=[i, j], records=[(row[1], row[0], row[n]) for row in UNIT_TASKS])
        for n, name in enumerate(["b_min", "b_max", "cost", "unit_cost", "clean"], 2)
    )
    busy = gp.Parameter(m, "busy", domain=[i, j], description="hours a batch blocks the unit")
    busy[can[i, j]] = gp.Smax(makes[i, s], delay[i, s]) + clean[i, j]

    w = gp.Variable(m, "w", type="binary", domain=[i, j, t], description="task i starts in unit j")
    b = gp.Variable(m, "b", type="positive", domain=[i, j, t], description="batch size")
    inventory = gp.Variable(m, "inventory", type="positive", domain=[s, t])
    content = gp.Variable(m, "content", type="positive", domain=[j, t], description="material in the unit")
    value = gp.Variable(m, "value", type="positive")
    total_cost = gp.Variable(m, "total_cost", type="positive")
    inventory.up[s, t] = capacity[s]
    content.fx[j, t].where[t.last] = 0

    value_def = gp.Equation(m, "value_def")
    value_def[...] = value == gp.Sum(gp.Domain(s, t).where[t.last], price[s] * inventory[s, t])
    cost_def = gp.Equation(m, "cost_def")
    cost_def[...] = total_cost == gp.Sum([can[i, j], t], cost[i, j] * w[i, j, t] + unit_cost[i, j] * b[i, j, t])

    one_task = gp.Equation(m, "one_task", domain=[j, t])
    started = (gp.Ord(tt) <= gp.Ord(t)) & (gp.Ord(tt) > gp.Ord(t) - busy[i, j])
    one_task[j, t] = gp.Sum(gp.Domain(i, tt).where[can[i, j] & started], w[i, j, tt]) <= 1
    smallest = gp.Equation(m, "smallest", domain=[i, j, t])
    smallest[can[i, j], t] = b_min[i, j] * w[i, j, t] <= b[i, j, t]
    largest = gp.Equation(m, "largest", domain=[i, j, t])
    largest[can[i, j], t] = b[i, j, t] <= b_max[i, j] * w[i, j, t]

    state_balance = gp.Equation(m, "state_balance", domain=[s, t])
    state_balance[s, t] = inventory[s, t] == initial[s].where[t.first] + inventory[s, t.lag(1)] + gp.Sum(
        gp.Domain(i, j).where[can[i, j] & makes[i, s]], rho_out[i, s] * b[i, j, t.lag(delay[i, s])]
    ) - gp.Sum(can[i, j], rho_in[s, i] * b[i, j, t])
    unit_balance = gp.Equation(m, "unit_balance", domain=[j, t])
    unit_balance[j, t] = content[j, t] == content[j, t.lag(1)] + gp.Sum(can[i, j], b[i, j, t]) - gp.Sum(
        gp.Domain(i, s).where[can[i, j] & makes[i, s]], rho_out[i, s] * b[i, j, t.lag(delay[i, s])]
    )
    model = gp.Model(m, "stn", equations=m.getEquations(), problem="MIP", sense="max", objective=value - total_cost)
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value, float(value.toValue()), float(total_cost.toValue())


def solve():
    results = {}
    for horizon in (10, 16):
        results |= dict(zip((f"horizon_{horizon}", f"value_{horizon}", f"cost_{horizon}"), plan(horizon)))
    return results


if __name__ == "__main__":
    print(solve())
