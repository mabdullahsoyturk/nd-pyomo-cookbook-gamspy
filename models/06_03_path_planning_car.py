"""Path planning for a simple car (06.03-Path-Planning-for-a-Simple-Car).

The car starts and stops at rest and ends next to its starting position. The first
model has a fixed duration, the second one is scaled with the free final time.
Backward differences with 30 intervals and the trapezoidal rule, as in the notebook.

The scaled model of the notebook keeps the wheel base L = 5 in the equation of the
orientation although its lengths are already in units of L. `free_time` is the
model as published, `free_time_rescaled` has a wheel base of one. All problems are
nonconvex; the best local optimum of several random starts is returned.
"""

import gamspy as gp
import gamspy.math as gpm

NT = 30
A_LONG, A_LAT = 2.8, 2.8  # acceleration limits
PHI_MAX = 0.7  # steering angle
V_MAX, V_MIN = 30, -4
L = 5  # wheel base


def car(free_time, starts, wheel_base=L):
    m = gp.Container()
    t = gp.Set(m, "t", records=range(NT + 1), description="time points")
    start = gp.Set(m, "start", domain=t, records=[0])
    end = gp.Set(m, "end", domain=t, records=[NT])
    weight = gp.Parameter(m, "weight", domain=t, records=[(n, 0.5 if n in (0, NT) else 1) for n in range(NT + 1)])
    x = gp.Variable(m, "x", type="positive", domain=t)
    y = gp.Variable(m, "y", type="positive", domain=t)
    angle = gp.Variable(m, "angle", domain=t, description="orientation of the car")
    v = gp.Variable(m, "v", domain=t, description="speed")
    acc = gp.Variable(m, "acc", domain=t, description="acceleration")
    phi = gp.Variable(m, "phi", domain=t, description="steering angle")
    turn = gp.Variable(m, "turn", domain=t, description="lateral acceleration")
    tf = gp.Variable(m, "tf", type="positive", description="final time")

    # fixed time: physical units; free time: lengths in units of L and time in units of tf
    dt = 1 / NT if free_time else 40 / NT
    length = L if free_time else 1  # unit of length
    radius = L / length  # wheel base in the lateral acceleration, always scaled correctly
    if not free_time:
        tf.fx[...] = 1

    right_hand_sides = {
        x: v[t] * gpm.cos(angle[t]),
        y: v[t] * gpm.sin(angle[t]),
        angle: v[t] * gpm.tan(phi[t]) / wheel_base,
        v: acc[t],
    }
    equations = []
    for state, rhs in right_hand_sides.items():
        ode = gp.Equation(m, f"ode_{state.name}", domain=t)
        ode[t].where[~start[t]] = state[t] - state[t.lag(1)] == dt * rhs
        equations.append(ode)
    lateral = gp.Equation(m, "lateral", domain=t)
    lateral[t] = turn[t] == gpm.sqr(v[t]) * gpm.sin(phi[t]) / radius
    equations.append(lateral)
    for name, var, low, high, power in (
        ("speed", v, V_MIN, V_MAX, 1),
        ("longitudinal", acc, -A_LONG, A_LONG, 2),
        ("sideways", turn, -A_LAT, A_LAT, 2),
    ):
        scale = tf if power == 1 else gpm.sqr(tf)
        at_least = gp.Equation(m, f"{name}_min", domain=t)
        at_least[t] = var[t] >= scale * low / length
        at_most = gp.Equation(m, f"{name}_max", domain=t)
        at_most[t] = var[t] <= scale * high / length
        equations += [at_least, at_most]

    phi.lo[t] = -PHI_MAX
    phi.up[t] = PHI_MAX
    for state, final in ((x, 0), (y, 4 * L / length), (angle, 0), (v, 0)):
        state.fx[start] = 0
        state.fx[end] = final
    acc.fx[end] = 0
    phi.fx[end] = 0
    effort = dt * gp.Sum(t, weight[t] * (gpm.sqr(acc[t]) + gpm.sqr(turn[t])))
    if free_time:
        tf.lo[...] = 1
        objective = tf + L**2 * effort / gpm.power(tf, 3)
    else:
        objective = effort
    model = gp.Model(m, "car", equations=equations, problem="NLP", sense="min", objective=objective)
    inner = ~start[t] & ~end[t]
    best = None
    for _ in range(starts):
        for variable in (x, y, angle, v, acc, phi):
            variable.l[t].where[inner] = gpm.uniform(-0.5, 0.5)
        if free_time:
            tf.l[...] = 20
        model.solve(solver="ipopt")
        if model.status == gp.ModelStatus.OptimalLocal and (best is None or model.objective_value < best[0]):
            best = model.objective_value, float(tf.toValue())
    assert best is not None
    return best


def solve():
    fixed, _ = car(free_time=False, starts=10)
    free, tf = car(free_time=True, starts=6)
    rescaled, tf_rescaled = car(free_time=True, starts=6, wheel_base=1)
    return {
        "fixed_time": fixed,
        "free_time": free,
        "tf": tf,
        "free_time_rescaled": rescaled,
        "tf_rescaled": tf_rescaled,
    }


if __name__ == "__main__":
    print(solve())
