"""Portfolio with minimum mean absolute deviation (08.04-MAD-Portfolio-Optimization).

The return must be at least that of an equally weighted, daily rebalanced
portfolio. The notebook uses historical prices of the Dow Jones stocks; this port
uses the synthetic prices in data/synthetic_prices.csv.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "synthetic_prices.csv"


def solve():
    names = DATA.read_text().split("\n", 1)[0].split(",")[1:]
    prices = np.loadtxt(DATA, delimiter=",", skiprows=1, usecols=range(1, len(names) + 1))
    returns = prices[1:] / prices[:-1] - 1
    # the notebook divides the change of the rebalanced portfolio by its new value
    wealth = np.cumprod((1 + returns).mean(axis=1))
    target = float((1 - wealth[:-1] / wealth[1:]).mean())

    m = gp.Container()
    s = gp.Set(m, "s", records=names, description="assets")
    t = gp.Set(m, "t", records=range(len(returns)), description="days")
    mean = gp.Parameter(m, "mean", domain=s, records=returns.mean(axis=0))
    a = gp.Parameter(m, "a", domain=[t, s], records=returns - returns.mean(axis=0))
    w = gp.Variable(m, "w", type="positive", domain=s, description="portfolio weights")
    y = gp.Variable(m, "y", type="positive", domain=t, description="absolute deviation")
    above = gp.Equation(m, "above", domain=t)
    above[t] = y[t] >= gp.Sum(s, a[t, s] * w[s])
    below = gp.Equation(m, "below", domain=t)
    below[t] = y[t] >= -gp.Sum(s, a[t, s] * w[s])
    reward = gp.Equation(m, "reward", definition=gp.Sum(s, mean[s] * w[s]) >= target)
    budget = gp.Equation(m, "budget", definition=gp.Sum(s, w[s]) == 1)
    model = gp.Model(
        m,
        "mad",
        equations=[above, below, reward, budget],
        problem="LP",
        sense="min",
        objective=gp.Sum(t, y[t]) / gp.Card(t),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "w": w.toDict()}


if __name__ == "__main__":
    print(solve())
