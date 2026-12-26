"""Diffusion with Langmuir adsorption in a polymer membrane (05.04-Diffusion_Adsorption_in_Polymers).

Two models: one with physical parameters and the scaled one. As in the notebook,
space and time derivatives are backward differences, so the equation at point x
uses the points x, x-1 and x-2.
"""

import gamspy as gp
import gamspy.math as gpm
from _finite_difference import grid, solve_square


def membrane(diffusivity, surface, capacity, affinity, tfinal, nx, nt):
    """dc/dt * (1 + capacity / (1 + affinity * c)^2) = diffusivity * d2c/dx2 on 0 <= x <= 1."""
    m = gp.Container()
    x, t = grid(m, "x", nx), grid(m, "t", nt)
    dx, dt = 1 / nx, tfinal / nt
    # u = c / surface keeps the numbers near one
    u = gp.Variable(m, "u", domain=[t, x], description="concentration relative to the surface")
    pde = gp.Equation(m, "pde", domain=[t, x])
    pde[t, x].where[(gp.Ord(t) > 1) & (gp.Ord(x) > 2)] = (u[t, x] - u[t.lag(1), x]) * (
        1 + capacity / gpm.sqr(1 + affinity * surface * u[t, x])
    ) == diffusivity * dt / dx**2 * (u[t, x] - 2 * u[t, x.lag(1)] + u[t, x.lag(2)])
    closed = gp.Equation(m, "closed", domain=t, description="no flux at the far side")
    closed[t].where[gp.Ord(t) > 1] = u[t, f"x{nx}"] == u[t, f"x{nx - 1}"]
    u.lo[t, x] = -0.01  # keeps the solver away from the pole of the isotherm
    u.up[t, x] = 1
    u.fx["t0", x] = 0
    u.fx[t, "x0"] = 1
    solve_square(m, "membrane", problem="NLP", solver="conopt")
    return surface * u.toDense()


def solve():
    physical = membrane(diffusivity=2.68, surface=0.0025, capacity=20000.0, affinity=20000.0, tfinal=80, nx=40, nt=40)
    scaled = membrane(diffusivity=1, surface=5, capacity=5, affinity=1, tfinal=1, nx=50, nt=100)
    return {"physical": physical[::20, ::10].tolist(), "scaled": scaled[::20, ::10].tolist()}


if __name__ == "__main__":
    print(solve())
