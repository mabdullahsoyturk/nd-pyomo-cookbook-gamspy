"""Lease of the Simplico gold mine (08.05-Real-Options, three lease models).

Values in millions: the lease as it is, the lease with better equipment, and the
lease with the option to buy that equipment at any time.
"""

import gamspy as gp
from _binomial import cheapest, portfolio, tree

GOLD, UP, DOWN, YEARS, RATE = 400, 1.2, 0.9, 10, 0.10
OUTPUT, COST = 10000, 200  # ounces per year, cost per ounce
NEW_OUTPUT, NEW_COST = 12500, 240
EQUIPMENT = 4  # million


def solve():
    m = gp.Container()
    t = tree(m, GOLD, UP, DOWN, YEARS)
    k, s = t.k, t.s
    profit = OUTPUT * gp.math.Max(0, t.price[k, s] - COST) / 1e6
    new_profit = NEW_OUTPUT * gp.math.Max(0, t.price[k, s] - NEW_COST) / 1e6
    lease, lease_equations = portfolio(m, t, RATE, "_lease", profit)
    new, new_equations = portfolio(m, t, RATE, "_new", new_profit)
    lease.lo[f"{YEARS}", s] = 0
    new.lo[f"{YEARS}", s] = 0
    switch = gp.Equation(m, "switch", domain=[k, s], description="the owner can buy the equipment")
    switch[t.node[k, s]] = lease[k, s] >= new[k, s] - EQUIPMENT
    return {
        "lease": cheapest(m, lease, lease_equations),
        "enhanced": cheapest(m, new, new_equations),
        "with_option": cheapest(m, lease, [*lease_equations, *new_equations, switch]),
    }


if __name__ == "__main__":
    print(solve())
