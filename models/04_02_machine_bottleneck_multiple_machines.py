"""Seven jobs on two machines, big-M and disjunctive version (04.02-Machine-Bottleneck, "Multiple machines").

The objective is the total time past due plus the makespan minus the total
earliness. The disjunctive version writes out the hull reformulation of its three
families of disjunctions.
"""

import gamspy as gp
from _jobs import HORIZON, job_data

MACHINES = ["A", "B"]
BIG_M = HORIZON
START_UP, PASTDUE_UP, EARLY_UP = 1000, 1000, 10000  # variable bounds of the notebook


def schedule(disjunctive):
    m = gp.Container()
    j, k, pairs, release, duration, due = job_data(m)
    i = gp.Set(m, "i", records=MACHINES, description="machines")
    start = gp.Variable(m, "start", type="positive", domain=j)
    pastdue = gp.Variable(m, "pastdue", type="positive", domain=j)
    early = gp.Variable(m, "early", type="positive", domain=j)
    makespan = gp.Variable(m, "makespan", type="positive")
    max_pastdue = gp.Variable(m, "max_pastdue", type="positive")
    is_pastdue = gp.Variable(m, "is_pastdue", type="binary", domain=j)
    z = gp.Variable(m, "z", type="binary", domain=[j, i], description="job j runs on machine i")
    start.lo[j] = release[j]
    start.up[j] = START_UP

    due_date = gp.Equation(m, "due_date", domain=j)
    due_date[j] = start[j] + duration[j] + early[j] == due[j] + pastdue[j]
    assign = gp.Equation(m, "assign", domain=j)
    assign[j] = gp.Sum(i, z[j, i]) == 1
    worst = gp.Equation(m, "worst", domain=j)
    worst[j] = pastdue[j] <= max_pastdue
    last = gp.Equation(m, "last", domain=j)
    last[j] = start[j] + duration[j] <= makespan

    if not disjunctive:
        y = gp.Variable(m, "y", type="binary", domain=[j, k], description="job k runs before job j")
        count = gp.Equation(m, "count", domain=j)
        count[j] = pastdue[j] <= BIG_M * is_pastdue[j]
        j_first = gp.Equation(m, "j_first", domain=[i, j, k])
        j_first[i, pairs[j, k]] = start[j] + duration[j] <= start[k] + BIG_M * (y[j, k] + 2 - z[j, i] - z[k, i])
        k_first = gp.Equation(m, "k_first", domain=[i, j, k])
        k_first[i, pairs[j, k]] = start[k] + duration[k] <= start[j] + BIG_M * (3 - y[j, k] - z[j, i] - z[k, i])
    else:
        pastdue.up[j] = PASTDUE_UP
        early.up[j] = EARLY_UP
        # [early = 0] or [pastdue = 0]
        on_time = gp.Variable(m, "on_time", type="binary", domain=j)
        no_early = gp.Equation(m, "no_early", domain=j)
        no_early[j] = early[j] <= EARLY_UP * on_time[j]
        no_pastdue = gp.Equation(m, "no_pastdue", domain=j)
        no_pastdue[j] = pastdue[j] <= PASTDUE_UP * (1 - on_time[j])
        # [pastdue = 0] or [is_pastdue = 1]
        flag = gp.Variable(m, "flag", type="binary", domain=j)
        flag_pastdue = gp.Equation(m, "flag_pastdue", domain=j)
        flag_pastdue[j] = pastdue[j] <= PASTDUE_UP * flag[j]
        count = gp.Equation(m, "count", domain=j)
        count[j] = is_pastdue[j] >= flag[j]
        # [j before k] or [k before j] on every machine that runs both; start and z get a copy per disjunct
        d = gp.Set(m, "d", records=["j_leads", "k_leads"], description="disjuncts")
        who = gp.Set(m, "who", records=["j", "k"], description="the two jobs of a pair")
        y = gp.Variable(m, "y", type="binary", domain=[i, j, k, d])
        s_copy = gp.Variable(m, "s_copy", type="positive", domain=[i, j, k, d, who])
        z_copy = gp.Variable(m, "z_copy", type="positive", domain=[i, j, k, d, who])
        choose = gp.Equation(m, "choose", domain=[i, j, k])
        choose[i, pairs[j, k]] = gp.Sum(d, y[i, j, k, d]) == 1
        s_bound = gp.Equation(m, "s_bound", domain=[i, j, k, d, who])
        s_bound[i, pairs[j, k], d, who] = s_copy[i, j, k, d, who] <= START_UP * y[i, j, k, d]
        z_bound = gp.Equation(m, "z_bound", domain=[i, j, k, d, who])
        z_bound[i, pairs[j, k], d, who] = z_copy[i, j, k, d, who] <= y[i, j, k, d]
        for name, job in (("j", j), ("k", k)):
            s_gather = gp.Equation(m, f"s_gather_{name}", domain=[i, j, k])
            s_gather[i, pairs[j, k]] = start[job] == gp.Sum(d, s_copy[i, j, k, d, name])
            z_gather = gp.Equation(m, f"z_gather_{name}", domain=[i, j, k])
            z_gather[i, pairs[j, k]] = z[job, i] == gp.Sum(d, z_copy[i, j, k, d, name])
        for name, lead, follow, job in (("j_leads", "j", "k", j), ("k_leads", "k", "j", k)):
            order = gp.Equation(m, f"order_{name}", domain=[i, j, k])
            order[i, pairs[j, k]] = s_copy[i, j, k, name, lead] + duration[job] * y[i, j, k, name] <= s_copy[
                i, j, k, name, follow
            ] + BIG_M * (2 * y[i, j, k, name] - gp.Sum(who, z_copy[i, j, k, name, who]))

    model = gp.Model(
        m,
        "two_machines",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(j, pastdue[j]) + makespan - gp.Sum(j, early[j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value


def solve():
    return {"big_m": schedule(disjunctive=False), "disjunctive": schedule(disjunctive=True)}


if __name__ == "__main__":
    print(solve())
