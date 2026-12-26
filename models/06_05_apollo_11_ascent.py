"""Time-optimal ascent from the Moon to a circular orbit (06.05-Launching-Apollo-11-from-the-Moon).

Direct transcription as in the notebook: 30 elements with six Radau points and one
thrust angle per element, on a time axis scaled with the free final time. Lengths
are in km here, and speeds are divided by the final time only in the equations.
"""

import math

import gamspy as gp
import gamspy.math as gpm
from _collocation import collocation, continuity

H = 185.2  # orbit height [km]
VC = 1.627  # orbital speed [km/s]
G = 1.62e-3  # [km/s^2]
F = 3 * G  # thrust per unit of mass
NFE, NCP = 30, 6


def solve():
    m = gp.Container()
    grid = collocation(m, NFE, NCP)
    e, j, k, a = grid.e, grid.j, grid.k, grid.a
    x, y, vx, vy = (gp.Variable(m, name, type="positive", domain=[e, k]) for name in ("x", "y", "vx", "vy"))
    alpha = gp.Variable(m, "alpha", domain=e, description="thrust angle")
    tf = gp.Variable(m, "tf", type="positive", description="final time [s]")

    # vx and vy are real speeds [km/s]
    equations = continuity(m, grid, x, y, vx, vy)
    for state, rhs in {
        x: vx[e, j],
        y: vy[e, j],
        vx: F * gpm.cos(alpha[e]),
        vy: F * gpm.sin(alpha[e]) - G,
    }.items():
        ode = gp.Equation(m, f"ode_{state.name}", domain=[e, k])
        ode[e, j] = NFE * gp.Sum(k, a[k, j] * state[e, k]) == tf * rhs
        equations.append(ode)

    alpha.lo[e] = -math.pi
    alpha.up[e] = math.pi
    alpha.l[e] = 0.5
    tf.l[...] = 500
    y.l[e, k] = H * grid.time[e, k] / NFE
    vx.l[e, k] = VC * grid.time[e, k] / NFE
    for state in (x, y, vx, vy):
        state.fx["e1", "0"] = 0
    last = f"e{NFE}", str(NCP)
    y.fx[last] = H
    vx.fx[last] = VC
    vy.fx[last] = 0
    model = gp.Model(m, "ascent", equations=equations, problem="NLP", sense="min", objective=tf)
    model.solve(solver="conopt")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": model.objective_value, "alpha": alpha.toDense().tolist()}


if __name__ == "__main__":
    print(solve())
