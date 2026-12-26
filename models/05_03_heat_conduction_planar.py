"""Transient heat conduction in a slab (05.03-Heat_Conduction_in_Various_Geometries, planar).

Implicit Euler in time. As in the notebook, the second space derivative is a
backward difference of a backward difference, so the equation at point r uses the
points r, r-1 and r-2.
"""

import gamspy as gp
from _finite_difference import grid, solve_square

NR, NT, TFINAL = 50, 50, 2


def solve():
    m = gp.Container()
    r, t = grid(m, "r", NR), grid(m, "t", NT)
    dr, dt = 1 / NR, TFINAL / NT
    temp = gp.Variable(m, "temp", domain=[t, r], description="temperature")
    slope = gp.Variable(m, "slope", domain=[t, r], description="space derivative")

    gradient = gp.Equation(m, "gradient", domain=[t, r])
    gradient[t, r].where[gp.Ord(r) > 1] = dr * slope[t, r] == temp[t, r] - temp[t, r.lag(1)]
    pde = gp.Equation(m, "pde", domain=[t, r])
    pde[t, r].where[(gp.Ord(t) > 1) & (gp.Ord(r) > 1)] = dr * (temp[t, r] - temp[t.lag(1), r]) == dt * (
        slope[t, r] - slope[t, r.lag(1)]
    )
    temp.fx["t0", r] = 0
    temp.fx[t, f"r{NR}"] = 1
    slope.fx[t, "r0"] = 0
    solve_square(m, "slab")
    return {"T": temp.toDense()[::10, ::10].tolist()}


if __name__ == "__main__":
    print(solve())
