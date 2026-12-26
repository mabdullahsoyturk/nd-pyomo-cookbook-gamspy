"""Least-squares fits of a rate law to reactor data (07.01-Parameter-Estimation-Catalytic-Reactor).

Three models for the conversion in a differential reactor: order n with the ideal
gas temperature factor, order n without it, and first order. The residuals are
multiplied by 1e4, because the concentrations are of the order of 1e-4.
"""

import gamspy as gp
import gamspy.math as gpm
import numpy as np
from _reactor_data import M_Q, ROWS, T_REF

SCALE = 1e4


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(ROWS)), description="measurements")
    c0, t, c = (
        gp.Parameter(m, name, domain=i, records=np.array([row[n] for row in ROWS]))
        for n, name in enumerate(["c0", "t", "c"])
    )
    n = gp.Variable(m, "n", description="reaction order")
    lnk0 = gp.Variable(m, "lnk0")
    ertr = gp.Variable(m, "ertr", description="activation energy / (R * T_REF)")
    r = gp.Variable(m, "r", domain=i, description="scaled residuals")
    gas_factor = gp.Parameter(m, "gas_factor", description="1: with the factor (T / T_REF)^n")
    residual = gp.Equation(m, "residual", domain=i)
    residual[i] = r[i] == SCALE * (
        c0[i]
        - c[i]
        - M_Q * gpm.exp(n * (gpm.log(c[i]) + gas_factor * gpm.log(t[i] / T_REF)) + lnk0 - ertr * T_REF / t[i])
    )
    fit = gp.Model(m, "fit", equations=[residual], problem="NLP", sense="min", objective=gp.Sum(i, gpm.sqr(r[i])))

    results = {}
    for name, factor, first_order in (("fit_1", 1, False), ("fit_2", 0, False), ("fit_3", 0, True)):
        gas_factor[...] = factor
        n.l[...], lnk0.l[...], ertr.l[...] = 1, 15, 38
        if first_order:
            n.fx[...] = 1
        fit.solve(solver="conopt")
        assert fit.status == gp.ModelStatus.OptimalLocal
        results[name] = {
            "sum_of_squares": fit.objective_value / SCALE**2,
            "n": float(n.toValue()),
            "lnk0": float(lnk0.toValue()),
            "ERTr": float(ertr.toValue()),
        }
    return results


if __name__ == "__main__":
    print(solve())
