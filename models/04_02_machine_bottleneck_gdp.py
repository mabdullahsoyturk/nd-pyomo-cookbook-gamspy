"""Seven jobs on one machine with sequencing disjunctions (04.02-Machine-Bottleneck, "Pyomo model").

The hull reformulation that Pyomo.GDP generates is written out in `_no_overlap.py`.
"""

import gamspy as gp
from _jobs import HORIZON, job_data
from _no_overlap import no_overlap


def solve():
    m = gp.Container()
    j, k, pairs, release, duration, due = job_data(m)
    start = gp.Variable(m, "start", type="positive", domain=j)
    pastdue = gp.Variable(m, "pastdue", type="positive", domain=j)
    early = gp.Variable(m, "early", type="positive", domain=j)
    makespan = gp.Variable(m, "makespan", type="positive")
    max_pastdue = gp.Variable(m, "max_pastdue", type="positive")
    is_pastdue = gp.Variable(m, "is_pastdue", type="binary", domain=j)
    for v in (start, pastdue, early):
        v.up[j] = HORIZON
    start.lo[j] = release[j]
    makespan.up = HORIZON
    max_pastdue.up = HORIZON

    due_date = gp.Equation(m, "due_date", domain=j)
    due_date[j] = start[j] + duration[j] + early[j] == due[j] + pastdue[j]
    worst = gp.Equation(m, "worst", domain=j)
    worst[j] = pastdue[j] <= max_pastdue
    last = gp.Equation(m, "last", domain=j)
    last[j] = start[j] + duration[j] <= makespan
    count = gp.Equation(m, "count", domain=j)
    count[j] = pastdue[j] <= HORIZON * is_pastdue[j]
    sequence = no_overlap(m, pairs, start[j], start[k], duration[j], duration[k], HORIZON)

    model = gp.Model(
        m,
        "bottleneck",
        equations=[due_date, worst, last, count, *sequence],
        problem="MIP",
        sense="min",
        objective=gp.Sum(j, pastdue[j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "start": start.toDict()}


if __name__ == "__main__":
    print(solve())
