"""Seven jobs on one machine, the model built up in four steps (04.02-Machine-Bottleneck).

Step 1 minimises the makespan without release times and without machine conflicts,
step 2 adds release times, step 3 the big-M conflict constraints, and step 4
minimises the total time past due.
"""

import gamspy as gp
from _jobs import job_data

BIG_M = 100


def solve():
    m = gp.Container()
    j, k, pairs, release, duration, due = job_data(m)
    start = gp.Variable(m, "start", type="positive", domain=j)
    finish = gp.Variable(m, "finish", type="positive", domain=j)
    pastdue = gp.Variable(m, "pastdue", type="positive", domain=j)
    makespan = gp.Variable(m, "makespan", type="positive")
    y = gp.Variable(m, "y", type="binary", domain=[j, k], description="job k runs before job j")

    ends = gp.Equation(m, "ends", domain=j)
    ends[j] = finish[j] == start[j] + duration[j]
    last = gp.Equation(m, "last", domain=j)
    last[j] = finish[j] <= makespan
    released = gp.Equation(m, "released", domain=j)
    released[j] = start[j] >= release[j]
    j_first = gp.Equation(m, "j_first", domain=[j, k])
    j_first[pairs[j, k]] = finish[j] <= start[k] + BIG_M * y[j, k]
    k_first = gp.Equation(m, "k_first", domain=[j, k])
    k_first[pairs[j, k]] = finish[k] <= start[j] + BIG_M * (1 - y[j, k])
    late = gp.Equation(m, "late", domain=j)
    late[j] = finish[j] <= due[j] + pastdue[j]

    steps = {
        "step_1": (makespan, [ends, last]),
        "step_2": (makespan, [ends, last, released]),
        "step_3": (makespan, [ends, last, released, j_first, k_first]),
        "step_4": (gp.Sum(j, pastdue[j]), [ends, last, released, j_first, k_first, late]),
    }
    results = {}
    for name, (objective, equations) in steps.items():
        model = gp.Model(m, name, equations=equations, problem="MIP", sense="min", objective=objective)
        model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
        assert model.status == gp.ModelStatus.OptimalGlobal
        results[name] = model.objective_value
    return results | {"start": start.toDict()}


if __name__ == "__main__":
    print(solve())
