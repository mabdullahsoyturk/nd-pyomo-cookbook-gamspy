"""Batch time that maximises the intermediate product of A -> B -> C (notebook 06.02).

Same discretisation as the notebook: ten elements with three Radau points each,
on a time axis scaled with the free final time.
"""

import gamspy as gp
from _collocation import at_ends, collocation, continuity

KA, KB, CAF = 0.5, 0.1, 2.0  # 1/min, 1/min, mol/L
NFE = 10


def solve():
    m = gp.Container()
    grid = collocation(m, NFE, ncp=3)
    e, j, k, a = grid.e, grid.j, grid.k, grid.a
    ca = gp.Variable(m, "ca", type="positive", domain=[e, k], description="concentration of A")
    cb = gp.Variable(m, "cb", type="positive", domain=[e, k], description="concentration of B")
    tf = gp.Variable(m, "tf", type="positive", description="batch time [min]")
    ode_a = gp.Equation(m, "ode_a", domain=[e, k])
    ode_a[e, j] = NFE * gp.Sum(k, a[k, j] * ca[e, k]) == -tf * KA * ca[e, j]
    ode_b = gp.Equation(m, "ode_b", domain=[e, k])
    ode_b[e, j] = NFE * gp.Sum(k, a[k, j] * cb[e, k]) == tf * (KA * ca[e, j] - KB * cb[e, j])
    ca.l[e, k] = 1
    tf.l[...] = 1
    ca.fx["e1", "0"] = CAF
    cb.fx["e1", "0"] = 0
    model = gp.Model(
        m,
        "batch",
        equations=[ode_a, ode_b, *continuity(m, grid, ca, cb)],
        problem="NLP",
        sense="max",
        objective=1 * cb[f"e{NFE}", "3"],
    )
    model.solve(solver="conopt")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {"objective": model.objective_value, "tf": float(tf.toValue()), "cA": at_ends(grid, ca).tolist()}


if __name__ == "__main__":
    print(solve())
