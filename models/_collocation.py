"""Orthogonal collocation on finite elements with Radau points."""

from types import SimpleNamespace

import gamspy as gp
import numpy as np


def radau_points(ncp):
    """The ncp Radau points in (0, 1], the last one being 1."""
    p = np.polynomial.legendre.Legendre.basis
    return (np.sort((p(ncp) - p(ncp - 1)).roots().real) + 1) / 2


def radau_matrix(ncp):
    """a[k, j]: derivative at point j of the Lagrange polynomial of point k; point 0 is the element start."""
    points = np.append(0.0, radau_points(ncp))
    a = np.zeros((ncp + 1, ncp + 1))
    for k in range(ncp + 1):
        others = np.delete(points, k)
        lagrange = np.polynomial.Polynomial.fromroots(others) / np.prod(points[k] - others)
        a[k] = lagrange.deriv()(points)
    return a


def collocation(m, nfe, ncp):
    """Sets and derivative matrix for `nfe` elements with `ncp` collocation points each.

    e: elements; c, k: points 0..ncp (0 is the start of the element); j: points
    1..ncp; a[k, j]: derivative matrix for an element of length one; time[e, c]:
    position of a point when every element has length one.
    """
    e = gp.Set(m, "e", records=[f"e{n}" for n in range(1, nfe + 1)], description="finite elements")
    c = gp.Set(m, "c", records=[str(n) for n in range(ncp + 1)], description="points of an element")
    j = gp.Set(m, "j", domain=c, records=[str(n) for n in range(1, ncp + 1)], description="collocation points")
    end = gp.Set(m, "end", domain=c, records=[str(ncp)], description="end of the element")
    k = gp.Alias(m, "k", c)
    a = gp.Parameter(m, "a", domain=[c, c], records=radau_matrix(ncp), description="derivatives of the polynomials")
    points = np.append(0.0, radau_points(ncp))
    time = gp.Parameter(m, "time", domain=[e, c], records=np.arange(nfe)[:, None] + points)
    return SimpleNamespace(e=e, c=c, j=j, k=k, end=end, a=a, time=time, points=points, nfe=nfe)


def continuity(m, grid, *variables):
    """Every element starts where the previous one ends."""
    e, k, end = grid.e, grid.k, grid.end
    equations = []
    for y in variables:
        link = gp.Equation(m, f"link_{y.name}", domain=e)
        link[e].where[gp.Ord(e) > 1] = y[e, "0"] == gp.Sum(end[k], y[e.lag(1), k])
        equations.append(link)
    return equations


def at_ends(grid, variable):
    """Values at the start of the horizon and at the end of every element."""
    values = variable.toDense()
    return np.append(values[0, 0], values[:, -1])
