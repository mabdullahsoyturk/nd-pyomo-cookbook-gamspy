"""Stove fuel with the highest vapour pressure at -10 C (02.04-Mixture-Design-Cold-Weather-Fuel).

Raoult's law makes the vapour pressure of the mixture linear in the mole
fractions. At 30 C and 40 C it may not exceed that of denatured alcohol.
"""

import gamspy as gp

SPECIES = {  # molecular weight, specific gravity, Antoine coefficients A, B, C
    "ethanol": (46.07, 0.791, 8.04494, 1554.3, 222.65),
    "methanol": (32.04, 0.791, 7.89750, 1474.08, 229.13),
    "isopropyl alcohol": (60.10, 0.785, 8.11778, 1580.92, 219.61),
    "acetone": (58.08, 0.787, 7.02447, 1161.0, 224.0),
    "xylene": (106.16, 0.870, 6.99052, 1453.43, 215.31),
    "toluene": (92.14, 0.865, 6.95464, 1344.8, 219.48),
}
DENATURED = {"ethanol": 0.4, "methanol": 0.6}
COLD, WARM = -10, [30, 40]


def solve():
    m = gp.Container()
    s = gp.Set(m, "s", records=list(SPECIES), description="species")
    ss = gp.Alias(m, "ss", s)
    t = gp.Set(m, "t", records=[COLD, *WARM], description="temperatures in C")
    warm = gp.Set(m, "warm", domain=t, records=WARM)
    prop = gp.Set(m, "prop", records=["MW", "SG", "A", "B", "C"])
    rows = [(k, n, v) for k, row in SPECIES.items() for n, v in zip(["MW", "SG", "A", "B", "C"], row)]
    data = gp.Parameter(m, "data", domain=[s, prop], records=rows)
    temperature = gp.Parameter(m, "temperature", domain=t, records=[(v, v) for v in [COLD, *WARM]])
    denatured = gp.Parameter(m, "denatured", domain=s, records=list(DENATURED.items()))
    pvap = gp.Parameter(m, "pvap", domain=[t, s], description="vapour pressure in mmHg (Antoine)")
    pvap[t, s] = 10 ** (data[s, "A"] - data[s, "B"] / (temperature[t] + data[s, "C"]))

    x = gp.Variable(m, "x", type="positive", domain=s, description="mole fraction")
    total = gp.Equation(m, "total")
    total[...] = gp.Sum(s, x[s]) == 1
    limit = gp.Equation(m, "limit", domain=t)
    limit[warm[t]] = gp.Sum(s, pvap[t, s] * x[s]) <= gp.Sum(s, pvap[t, s] * denatured[s])
    model = gp.Model(
        m,
        "fuel",
        equations=[total, limit],
        problem="LP",
        sense="max",
        objective=gp.Sum(s, pvap[str(COLD), s] * x[s]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    volume = gp.Parameter(m, "volume", domain=s, description="volume fraction")
    volume[s] = x.l[s] * data[s, "MW"] / data[s, "SG"] / gp.Sum(ss, x.l[ss] * data[ss, "MW"] / data[ss, "SG"])
    fractions = volume.toDict()
    return {
        "objective": model.objective_value,
        "mole_fraction": x.toDict(),
        "volume_fraction": {name: fractions.get(name, 0.0) for name in SPECIES},
    }


if __name__ == "__main__":
    print(solve())
