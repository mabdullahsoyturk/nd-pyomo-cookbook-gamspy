"""Exothermic stirred tank reactor for several coolant temperatures (05.02-Exothermic-CSTR).

The notebook integrates the mole and energy balance with scipy. Here they are
discretised by Radau collocation and solved as a feasibility problem, one minute
after the other, because the reactor can ignite within seconds.
"""

import gamspy as gp
import gamspy.math as gpm
from _collocation import collocation, continuity

EA_R = 72750 / 8.314  # activation temperature [K]
K0 = 7.2e10  # Arrhenius rate constant [1/min]
V = 100.0  # volume [L]
RHO_CP = 1000.0 * 0.239  # [J/L/K]
DHR = -5.0e4  # enthalpy of reaction [J/mol]
UA = 5.0e4  # heat transfer [J/min/K]
Q = 100.0  # flow rate [L/min]
CA_IN, T_IN = 1.0, 350.0  # feed
CA_0, T_0 = 0.5, 350.0  # initial state
MINUTES, NFE = 10, 40  # length of the simulation, elements per minute


def solve():
    m = gp.Container()
    grid = collocation(m, NFE, ncp=5)
    e, j, k, a = grid.e, grid.j, grid.k, grid.a
    h = 1 / NFE
    coolant = gp.Parameter(m, "coolant", description="coolant temperature [K]")
    ca = gp.Variable(m, "ca", type="positive", domain=[e, k], description="concentration [mol/L]")
    temp = gp.Variable(m, "temp", domain=[e, k], description="temperature [K]")
    rate = gp.Variable(m, "rate", domain=[e, k], description="reaction rate [mol/L/min]")

    arrhenius = gp.Equation(m, "arrhenius", domain=[e, k])
    arrhenius[e, j] = rate[e, j] == gpm.exp(gpm.log(K0) - EA_R / temp[e, j]) * ca[e, j]
    moles = gp.Equation(m, "moles", domain=[e, k])
    moles[e, j] = gp.Sum(k, a[k, j] * ca[e, k]) == h * (Q / V * (CA_IN - ca[e, j]) - rate[e, j])
    energy = gp.Equation(m, "energy", domain=[e, k])
    energy[e, j] = gp.Sum(k, a[k, j] * temp[e, k]) == h * (
        Q / V * (T_IN - temp[e, j]) - DHR / RHO_CP * rate[e, j] + UA / (V * RHO_CP) * (coolant - temp[e, j])
    )
    model = gp.Model(
        m,
        "cstr",
        equations=[arrhenius, moles, energy, *continuity(m, grid, ca, temp)],
        problem="NLP",
        sense=gp.Sense.FEASIBILITY,
    )

    temp.lo[e, k] = 200
    temp.up[e, k] = 700
    results = {}
    for tc in (290, 300, 304.4, 305):
        coolant[...] = tc
        states = [(CA_0, T_0)]
        for _ in range(MINUTES):
            ca_start, temp_start = states[-1]
            ca.l[e, k] = ca_start
            temp.l[e, k] = temp_start
            ca.fx["e1", "0"] = ca_start
            temp.fx["e1", "0"] = temp_start
            rate.l[e, j] = gpm.exp(gpm.log(K0) - EA_R / temp.l[e, j]) * ca.l[e, j]
            model.solve(solver="ipopt")
            assert model.status == gp.ModelStatus.OptimalLocal, model.status
            states.append((ca.toDense()[-1, -1], temp.toDense()[-1, -1]))
        results[f"Tc_{tc:g}"] = {"cA": [float(s[0]) for s in states], "T": [float(s[1]) for s in states]}
    return results


if __name__ == "__main__":
    print(solve())
