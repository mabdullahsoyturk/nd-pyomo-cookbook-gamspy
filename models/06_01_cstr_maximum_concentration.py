"""Flow rate that maximises the intermediate product of A -> B -> C in a stirred tank (notebook 06.01)."""

import gamspy as gp

V, KA, KB, CAF = 40, 0.5, 0.1, 2.0  # litres, 1/min, 1/min, mol/L


def solve():
    m = gp.Container()
    q = gp.Variable(m, "q", type="positive", description="flow rate [L/min]")
    ca = gp.Variable(m, "ca", type="positive", description="concentration of A")
    cb = gp.Variable(m, "cb", type="positive", description="concentration of B")
    q.l[...] = 1

    # the concentration as a function of the flow rate
    explicit = gp.Model(
        m,
        "explicit",
        problem="NLP",
        sense="max",
        objective=q * V * KA * CAF / (q + V * KB) / (q + V * KA),
    )
    explicit.solve(solver="conopt")
    assert explicit.status == gp.ModelStatus.OptimalLocal
    results = {"cB_explicit": explicit.objective_value, "q_explicit": float(q.toValue())}

    # the steady-state balances as constraints
    q.l[...] = 1
    balance_a = gp.Equation(m, "balance_a", definition=q * (CAF - ca) == V * KA * ca)
    balance_b = gp.Equation(m, "balance_b", definition=V * KA * ca == (q + V * KB) * cb)
    balances = gp.Model(m, "balances", equations=[balance_a, balance_b], problem="NLP", sense="max", objective=cb)
    balances.solve(solver="conopt")
    assert balances.status == gp.ModelStatus.OptimalLocal
    return results | {"objective": balances.objective_value, "q": float(q.toValue())}


if __name__ == "__main__":
    print(solve())
