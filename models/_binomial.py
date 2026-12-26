"""Binomial price trees and self-financing portfolios on them."""

from types import SimpleNamespace

import gamspy as gp


def tree(m, start, up, down, periods):
    """Nodes (k, s): period k after s down moves; price[k, s] of the asset."""
    k = gp.Set(m, "k", records=range(periods + 1), description="periods")
    s = gp.Set(m, "s", records=range(periods + 1), description="number of down moves")
    node = gp.Set(m, "node", domain=[k, s])
    node[k, s] = gp.Ord(s) <= gp.Ord(k)
    price = gp.Parameter(m, "price", domain=[k, s])
    price[node[k, s]] = start * up ** (gp.Ord(k) - gp.Ord(s)) * down ** (gp.Ord(s) - 1)
    return SimpleNamespace(k=k, s=s, node=node, price=price, periods=periods)


def portfolio(m, t, r, name="", income=0):
    """Portfolio of the asset and cash that can always be rolled over.

    `value` is the value at a node. After an up or a down move the portfolio must
    be worth the value at the next node plus `income`, an expression in [k, s]
    that is due one period after the node. Returns (value, equations).
    """
    k, s, node, price = t.k, t.s, t.node, t.price
    value = gp.Variable(m, f"value{name}", domain=[k, s])
    asset = gp.Variable(m, f"asset{name}", domain=[k, s], description="units of the asset")
    cash = gp.Variable(m, f"cash{name}", domain=[k, s])
    worth = gp.Equation(m, f"worth{name}", domain=[k, s])
    worth[node[k, s]] = value[k, s] == asset[k, s] * price[k, s] + cash[k, s]
    equations = [worth]
    for move in ("up", "down"):
        after = (k.lead(1), s) if move == "up" else (k.lead(1), s.lead(1))
        roll = gp.Equation(m, f"roll_{move}{name}", domain=[k, s])
        roll[node[k, s]].where[gp.Ord(k) < gp.Card(k)] = (
            asset[k, s] * price[after] + cash[k, s] * (1 + r) >= value[after] + income
        )
        equations.append(roll)
    return value, equations


def cheapest(m, value, equations):
    """Smallest initial value of the portfolio."""
    model = gp.Model(m, "cheapest", equations=equations, problem="LP", sense="min", objective=1 * value["0", "0"])
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value
