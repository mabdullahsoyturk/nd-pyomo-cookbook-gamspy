"""Bootstrap of the reaction order, rate constant and activation energy (07.01-Parameter-Estimation-Catalytic-Reactor).

The notebook repeats the fit with the ideal gas factor for 100 random resamples of
the data. Here the 100 independent least-squares problems form one separable model.
The resamples are stored in data/bootstrap.json.
"""

import json
from collections import Counter
from pathlib import Path

import gamspy as gp
import gamspy.math as gpm
import numpy as np
from _reactor_data import M_Q, ROWS, T_REF

DATA = Path(__file__).resolve().parent.parent / "data" / "bootstrap.json"
SCALE = 1e4  # concentrations are of the order of 1e-4


def solve():
    samples = json.loads(DATA.read_text())["rows"]
    m = gp.Container()
    b = gp.Set(m, "b", records=range(len(samples)), description="resamples")
    i = gp.Set(m, "i", records=range(len(ROWS)), description="measurements")
    count = gp.Parameter(
        m,
        "count",
        domain=[b, i],
        records=[(n, row, times) for n, sample in enumerate(samples) for row, times in Counter(sample).items()],
    )
    c0, t, c = (
        gp.Parameter(m, name, domain=i, records=np.array([row[n] for row in ROWS]))
        for n, name in enumerate(["c0", "t", "c"])
    )
    order, lnk0, ertr = (gp.Variable(m, name, domain=b) for name in ("order", "lnk0", "ertr"))
    r = gp.Variable(m, "r", domain=[b, i], description="scaled residuals")
    residual = gp.Equation(m, "residual", domain=[b, i])
    residual[b, i].where[count[b, i]] = r[b, i] == SCALE * (
        c0[i]
        - c[i]
        - M_Q * gpm.exp(order[b] * (gpm.log(c[i]) + gpm.log(t[i] / T_REF)) + lnk0[b] - ertr[b] * T_REF / t[i])
    )
    # the fit to all the data is a good start
    order.l[b], lnk0.l[b], ertr.l[b] = 0.65, 13.65, 34.21
    fit = gp.Model(
        m,
        "fits",
        equations=[residual],
        problem="NLP",
        sense="min",
        objective=gp.Sum([b, i], count[b, i] * gpm.sqr(r[b, i])),
    )
    fit.solve(solver="conopt")
    assert fit.status == gp.ModelStatus.OptimalLocal
    results = {"sum_of_squares": fit.objective_value / SCALE**2}
    for name, variable in (("n", order), ("lnk0", lnk0), ("ERTr", ertr)):
        values = variable.toDense()
        results[name] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    return results


if __name__ == "__main__":
    print(solve())
