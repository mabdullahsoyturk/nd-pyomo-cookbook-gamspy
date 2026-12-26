"""Response of a linear first-order system to several inputs (notebook 05.01).

The notebook integrates tau * dy/dt + y = K * u(t) with scipy. Here the equation is
discretised by Radau collocation, which gives a square linear system. The inputs
are a constant, a sine, two smooth steps and a truncated square wave.
"""

import gamspy as gp
import numpy as np
from _collocation import at_ends, collocation, continuity


def response(u, gain=5, tau=1, tfinal=30, start=0, nfe=300):
    m = gp.Container()
    grid = collocation(m, nfe, ncp=4)
    e, j, k, a = grid.e, grid.j, grid.k, grid.a
    h = tfinal / nfe
    inputs = gp.Parameter(m, "inputs", domain=[e, k], records=u(h * grid.time.toDense()))
    y = gp.Variable(m, "y", domain=[e, k])
    y.fx["e1", "0"] = start
    ode = gp.Equation(m, "ode", domain=[e, k])
    ode[e, j] = tau * gp.Sum(k, a[k, j] * y[e, k]) + h * y[e, j] == h * gain * inputs[e, j]
    model = gp.Model(
        m, "first_order", equations=[ode, *continuity(m, grid, y)], problem="LP", sense=gp.Sense.FEASIBILITY
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return at_ends(grid, y)


def square(t, f=0.1, n=31):
    k = np.arange(1, n + 1, 2)
    return (
        4 / np.pi * np.sum(n * np.sin(k * np.pi / n) / (k * np.pi) * np.sin(2 * np.pi * f * k * t[..., None]) / k, -1)
    )


def solve():
    def step_down(t):
        return 1 / (1 + (t / 10) ** 100)

    every = slice(None, None, 30)  # every third time unit
    return {
        "constant": response(np.ones_like, tfinal=10, start=4, nfe=20)[::2].tolist(),
        "sine": response(np.sin)[every].tolist(),
        "step_down": response(step_down)[every].tolist(),
        "step_up": response(lambda t: 1 - step_down(t))[every].tolist(),
        "square_wave": response(square)[every].tolist(),
    }


if __name__ == "__main__":
    print(solve())
