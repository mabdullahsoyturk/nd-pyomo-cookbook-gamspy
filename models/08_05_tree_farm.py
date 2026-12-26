"""When to cut a growing forest with an uncertain lumber price (08.05-Real-Options, last model).

The lease of the land costs 2 per year. The forest can be cut at any time.
"""

import gamspy as gp
import numpy as np
from _binomial import cheapest, portfolio, tree

LUMBER, UP, DOWN, YEARS, RATE, LEASE = 5, 1.2, 0.9, 10, 0.10, 2
GROWTH = [1.6, 1.5, 1.4, 1.3, 1.2, 1.15, 1.1, 1.05, 1.02, 1.01]  # yearly growth of the trees


def solve():
    m = gp.Container()
    t = tree(m, LUMBER, UP, DOWN, YEARS)
    k, s = t.k, t.s
    size = gp.Parameter(m, "size", domain=k, records=np.cumprod([1, *GROWTH]))
    # as in the notebook, the portfolio receives the lease and its interest
    value, equations = portfolio(m, t, RATE, income=-LEASE * (1 + RATE))
    harvest = gp.Equation(m, "harvest", domain=[k, s])
    harvest[t.node[k, s]] = value[k, s] >= size[k] * t.price[k, s]
    return {"objective": cheapest(m, value, [*equations, harvest])}


if __name__ == "__main__":
    print(solve())
