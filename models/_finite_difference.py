"""Uniform grids for finite-difference models of partial differential equations."""

import gamspy as gp


def grid(m, name, intervals):
    """Set with the points name0 .. name<intervals>."""
    return gp.Set(m, name, records=[f"{name}{n}" for n in range(intervals + 1)])


def solve_square(m, name, problem="LP", **options):
    model = gp.Model(m, name, equations=m.getEquations(), problem=problem, sense=gp.Sense.FEASIBILITY)
    model.solve(**options)
    assert model.status in (gp.ModelStatus.OptimalGlobal, gp.ModelStatus.OptimalLocal), model.status
    return model
