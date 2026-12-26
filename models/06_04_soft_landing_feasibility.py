"""Landing of the lunar module at a given time (06.04-Soft-Landing-Apollo-11-on-the-Moon, first three models).

Constant mass and forward differences with 200 intervals. The notebook looks for
any feasible trajectory: hitting the ground at 100 s, landing softly at 100 s,
and landing softly at 3000 s with limited thrust. The fuel for a soft landing
follows from the end points alone, so it is the same for every trajectory; this
is why these two results can be compared.
"""

import gamspy as gp
from _lunar_module import H_INITIAL, TOTAL, U_MAX, V_EXHAUST, V_INITIAL, G

NT = 200


def land(tfinal, soft, limited):
    m = gp.Container()
    t = gp.Set(m, "t", records=range(NT + 1), description="time points")
    dt = tfinal / NT
    h = gp.Variable(m, "h", domain=t, description="height [km]")
    v = gp.Variable(m, "v", domain=t, description="speed [km/s]")
    u = gp.Variable(m, "u", type="positive", domain=t, description="fuel flow [kg/s]")
    height = gp.Equation(m, "height", domain=t)
    height[t].where[gp.Ord(t) < gp.Card(t)] = h[t.lead(1)] == h[t] + dt * v[t]
    speed = gp.Equation(m, "speed", domain=t)
    speed[t].where[gp.Ord(t) < gp.Card(t)] = v[t.lead(1)] == v[t] + dt / 1000 * (V_EXHAUST / TOTAL * u[t] - G)
    h.fx["0"] = H_INITIAL / 1000
    v.fx["0"] = -V_INITIAL / 1000
    h.fx[f"{NT}"] = 0
    if soft:
        v.fx[f"{NT}"] = 0
    if limited:
        u.up[t] = U_MAX
    model = gp.Model(m, "landing", equations=[height, speed], problem="LP", sense=gp.Sense.FEASIBILITY)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return 1000 * h.toDense(), dt * u.toDense()[:-1].sum()


def solve():
    height, _ = land(100, soft=False, limited=False)
    _, fuel_soft = land(100, soft=True, limited=False)
    _, fuel_realistic = land(3000, soft=True, limited=True)
    return {"final_height": float(height[-1]), "fuel_soft": float(fuel_soft), "fuel_realistic": float(fuel_realistic)}


if __name__ == "__main__":
    print(solve())
