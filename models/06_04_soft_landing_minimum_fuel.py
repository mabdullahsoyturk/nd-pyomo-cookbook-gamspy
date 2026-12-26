"""Minimum-fuel landing with a free landing time (06.04-Soft-Landing-Apollo-11-on-the-Moon, last two models).

Time is scaled with the landing time T; forward differences with 50 intervals and
the trapezoidal rule for the fuel. The first model has constant mass, the second
one loses the mass of the burnt fuel. The notebook sets the scaled speed dh/dtau,
not dh/dt, to the initial speed; this port keeps that boundary condition.
"""

import gamspy as gp
import gamspy.math as gpm
from _lunar_module import H_INITIAL, TOTAL, U_MAX, V_EXHAUST, V_INITIAL, G

NT = 50


def land(variable_mass):
    m = gp.Container()
    t = gp.Set(m, "t", records=range(NT + 1), description="time points")
    later = gp.Ord(t) < gp.Card(t)
    weight = gp.Parameter(m, "weight", domain=t, records=[(n, 0.5 if n in (0, NT) else 1) for n in range(NT + 1)])
    h = gp.Variable(m, "h", domain=t, description="height [km]")
    v = gp.Variable(m, "v", domain=t, description="dh/dtau [km]")
    u = gp.Variable(m, "u", domain=t, description="fuel flow [kg/s]")
    mass = gp.Variable(m, "mass", domain=t, description="mass [t]")
    tland = gp.Variable(m, "tland", type="positive", description="landing time [s]")

    height = gp.Equation(m, "height", domain=t)
    height[t].where[later] = NT * (h[t.lead(1)] - h[t]) == v[t]
    speed = gp.Equation(m, "speed", domain=t)
    speed[t].where[later] = NT * (v[t.lead(1)] - v[t]) == gpm.sqr(tland) / 1000 * (
        V_EXHAUST / 1000 * u[t] / mass[t] - G
    )
    burn = gp.Equation(m, "burn", domain=t)
    burn[t].where[later] = NT * (mass[t.lead(1)] - mass[t]) == -tland * u[t] / 1000

    h.fx["0"] = H_INITIAL / 1000
    v.fx["0"] = -V_INITIAL / 1000
    h.fx[f"{NT}"] = 0
    v.fx[f"{NT}"] = 0
    u.lo[t] = 0
    u.up[t] = U_MAX
    mass.l[t] = TOTAL / 1000
    mass.lo[t] = 1
    tland.lo[...] = 50
    tland.up[...] = 3000
    tland.l[...] = 500
    h.l[t].where[later & (gp.Ord(t) > 1)] = H_INITIAL / 1000 * (1 - (gp.Ord(t) - 1) / NT)
    u.l[t] = U_MAX / 2
    equations = [height, speed]
    if variable_mass:
        mass.fx["0"] = TOTAL / 1000
        h.lo[t].where[later & (gp.Ord(t) > 1)] = 0
        equations.append(burn)
    else:
        mass.fx[t] = TOTAL / 1000
    model = gp.Model(
        m,
        "minimum_fuel",
        equations=equations,
        problem="NLP",
        sense="min",
        objective=tland * gp.Sum(t, weight[t] * u[t]) / NT,
    )
    model.solve(solver="conopt")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {
        "fuel": model.objective_value,
        "landing_time": float(tland.toValue()),
        "final_mass": 1000 * float(mass.toDense()[-1]),
    }


def solve():
    return {"constant_mass": land(False), "variable_mass": land(True)}


if __name__ == "__main__":
    print(solve())
