"""Transient heat conduction in a cylinder (05.03-Heat_Conduction_in_Various_Geometries, cylindrical).

Central differences in space and implicit Euler in time.
The central differences of the notebook leave the temperature at the centre
undetermined, because its boundary condition acts on a derivative that no other
equation uses. Here the zero gradient at the centre is written as a forward
difference.
"""

import gamspy as gp
from _finite_difference import grid, solve_square

NR, NT, TFINAL = 20, 50, 2
SHAPE = 1  # 0 slab, 1 cylinder, 2 sphere


def solve():
    m = gp.Container()
    r, t = grid(m, "r", NR), grid(m, "t", NT)
    dr, dt = 1 / NR, TFINAL / NT
    radius = gp.Parameter(m, "radius", domain=r, records=[(f"r{n}", n * dr) for n in range(NR + 1)])
    temp = gp.Variable(m, "temp", domain=[t, r], description="temperature")

    later = gp.Ord(t) > 1
    pde = gp.Equation(m, "pde", domain=[t, r])
    pde[t, r].where[later & (gp.Ord(r) > 1) & (gp.Ord(r) < gp.Card(r))] = dr**2 * (
        temp[t, r] - temp[t.lag(1), r]
    ) == dt * (
        temp[t, r.lead(1)]
        - 2 * temp[t, r]
        + temp[t, r.lag(1)]
        + SHAPE / radius[r] * dr / 2 * (temp[t, r.lead(1)] - temp[t, r.lag(1)])
    )
    centre = gp.Equation(m, "centre", domain=t)
    centre[t].where[later] = temp[t, "r0"] == temp[t, "r1"]
    temp.fx["t0", r] = 0
    temp.fx[t, f"r{NR}"].where[later] = 1
    solve_square(m, "cylindrical")
    return {"T": temp.toDense()[::10, ::4].tolist()}


if __name__ == "__main__":
    print(solve())
