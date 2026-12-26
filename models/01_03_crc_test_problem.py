"""Three-variable LP used to test a solver installation (01.03-Running-Pyomo-on-the-Notre-Dame-CRC-Cluster)."""

import gamspy as gp


def solve():
    m = gp.Container()
    x1 = gp.Variable(m, "x1", type="positive")
    x2 = gp.Variable(m, "x2", type="positive")
    x3 = gp.Variable(m, "x3", type="positive")
    c1 = gp.Equation(m, "c1", definition=x1 + x2 + x3 <= 1)
    c2 = gp.Equation(m, "c2", definition=x1 + 2 * x2 >= 0.3)
    model = gp.Model(m, "test_problem", equations=[c1, c2], problem="LP", sense="max", objective=x3)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "x": [float(x.toValue()) for x in (x1, x2, x3)]}


if __name__ == "__main__":
    print(solve())
