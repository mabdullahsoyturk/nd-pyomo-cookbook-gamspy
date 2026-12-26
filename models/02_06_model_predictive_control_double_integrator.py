"""Steering a double integrator to the origin with an LP (02.06-Model-Predictive-Control-of-a-Double-Integrator).

Position and control are split into positive and negative parts so that the sum of
their absolute values is linear. The notebook solves the LP once per initial
state; here the initial states are an extra index `c` and one LP covers them all.
The notebook then interpolates the first control move and simulates the closed
loop; that part is not translated.
"""

import gamspy as gp


def mpc(initial_states, n, h, gamma):
    """Return the optimal cost of each (position, velocity) in `initial_states`."""
    m = gp.Container()
    c = gp.Set(m, "c", records=range(len(initial_states)), description="initial states")
    k = gp.Set(m, "k", records=range(n + 1), description="sample points")
    i = gp.Set(m, "i", records=["position", "velocity"])
    part = gp.Set(m, "part", records=["pos", "neg"], description="positive and negative part")
    rows = [(r, name, v) for r, state in enumerate(initial_states) for name, v in zip(["position", "velocity"], state)]
    initial = gp.Parameter(m, "initial", domain=[c, i], records=rows)
    sign = gp.Parameter(m, "sign", domain=part, records=[("pos", 1), ("neg", -1)])

    x = gp.Variable(m, "x", domain=[c, i, k], description="state")
    u = gp.Variable(m, "u", domain=[c, k], description="control force")
    u_part = gp.Variable(m, "u_part", type="positive", domain=[c, part, k])
    y_part = gp.Variable(m, "y_part", type="positive", domain=[c, part, k])
    u.lo[c, k] = -1
    u.up[c, k] = 1
    x.lo[c, "position", k] = -1
    x.up[c, "position", k] = 1
    u_part.up[c, part, k] = 1
    y_part.up[c, part, k] = 1
    x.fx[c, i, k].where[k.first] = initial[c, i]
    x.fx[c, i, k].where[k.last] = 0

    split_u = gp.Equation(m, "split_u", domain=[c, k])
    split_u[c, k] = u[c, k] == gp.Sum(part, sign[part] * u_part[c, part, k])
    split_y = gp.Equation(m, "split_y", domain=[c, k])
    split_y[c, k] = x[c, "position", k] == gp.Sum(part, sign[part] * y_part[c, part, k])
    position = gp.Equation(m, "position", domain=[c, k])
    position[c, k].where[~k.last] = (
        x[c, "position", k.lead(1)] == x[c, "position", k] + h * x[c, "velocity", k] + h**2 / 2 * u[c, k]
    )
    velocity = gp.Equation(m, "velocity", domain=[c, k])
    velocity[c, k].where[~k.last] = x[c, "velocity", k.lead(1)] == x[c, "velocity", k] + h * u[c, k]

    model = gp.Model(
        m,
        "mpc",
        equations=m.getEquations(),
        problem="LP",
        sense="min",
        objective=gp.Sum([c, part, k], gamma * u_part[c, part, k] + (1 - gamma) * y_part[c, part, k]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    each = gp.Parameter(m, "each", domain=c, description="cost of each initial state")
    each[c] = gp.Sum([part, k], gamma * u_part.l[c, part, k] + (1 - gamma) * y_part.l[c, part, k])
    values = each.toDict()
    return [values.get(str(r), 0.0) for r in range(len(initial_states))]


def solve():
    grid = [-0.7 + 0.1 * n for n in range(14)]
    policy = mpc([(y, v) for v in grid for y in grid], n=10, h=0.5, gamma=0.4)
    return {
        "horizon_5": mpc([(1.0, 0.2)], n=5, h=0.5, gamma=0.5)[0],
        "horizon_10": mpc([(-0.72, -0.76)], n=10, h=0.5, gamma=0.54)[0],
        "feasible_points": len(policy),
        "policy_objectives": policy,
    }


if __name__ == "__main__":
    print(solve())
