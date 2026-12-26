"""Job shop model of notebook 04.03, shared by the examples, the LA19 benchmark and the exercises."""

import gamspy as gp
from _no_overlap import no_overlap


def recipe(jobs, machines, durations):
    """Tasks of identical jobs: {(job, machine): (duration, previous machine)}."""
    return {
        (job, machine): (duration, previous)
        for job in jobs
        for machine, duration, previous in zip(machines, durations, [None, *machines])
    }


def job_shop(tasks, clean=0.0, zero_wait=False, big_m=False):
    """Return (makespan, start times).

    `clean` is the cleaning time between two jobs on a machine, a number or a
    dictionary with the time after each task. With `zero_wait` a task starts as
    soon as the previous task of its job ends. The machine conflicts are written as
    the hull reformulation, or with `big_m` as big-M constraints.
    """
    m = gp.Container()
    j = gp.Set(m, "j", records=list(dict.fromkeys(job for job, _ in tasks)), description="jobs")
    i = gp.Set(m, "i", records=list(dict.fromkeys(machine for _, machine in tasks)), description="machines")
    k, before = gp.Alias(m, "k", j), gp.Alias(m, "before", i)
    task = gp.Set(m, "task", domain=[j, i], records=list(tasks))
    precedes = gp.Set(
        m,
        "precedes",
        domain=[j, before, i],
        records=[(job, prev, machine) for (job, machine), (_, prev) in tasks.items() if prev is not None],
        description="task (j, before) comes directly before task (j, i)",
    )
    conflict = gp.Set(m, "conflict", domain=[j, k, i], description="jobs j < k both use machine i")
    conflict[j, k, i] = task[j, i] & task[k, i] & (gp.Ord(j) < gp.Ord(k))
    duration = gp.Parameter(m, "duration", domain=[j, i], records=[(*key, v[0]) for key, v in tasks.items()])
    cleaning = gp.Parameter(
        m,
        "cleaning",
        domain=[j, i],
        records=[(*key, clean[key] if isinstance(clean, dict) else clean) for key in tasks],
    )
    horizon = sum(v[0] for v in tasks.values())

    makespan = gp.Variable(m, "makespan", type="positive")
    start = gp.Variable(m, "start", type="positive", domain=[j, i])
    makespan.up = horizon
    start.up[j, i] = horizon

    last = gp.Equation(m, "last", domain=[j, i])
    last[task[j, i]] = start[j, i] + duration[j, i] <= makespan
    preceding = gp.Equation(m, "preceding", domain=[j, before, i], type="EQ" if zero_wait else "LEQ")
    ready = start[j, before] + duration[j, before]
    preceding[precedes[j, before, i]] = ready == start[j, i] if zero_wait else ready <= start[j, i]
    machine = []
    if len(conflict):
        first, second = duration[j, i] + cleaning[j, i], duration[k, i] + cleaning[k, i]
        if big_m:
            y = gp.Variable(m, "y", type="binary", domain=[j, k, i], description="job k runs before job j")
            j_first = gp.Equation(m, "j_first", domain=[j, k, i])
            j_first[conflict[j, k, i]] = start[j, i] + first <= start[k, i] + 2 * horizon * y[j, k, i]
            k_first = gp.Equation(m, "k_first", domain=[j, k, i])
            k_first[conflict[j, k, i]] = start[k, i] + second <= start[j, i] + 2 * horizon * (1 - y[j, k, i])
            machine = [j_first, k_first]
        else:
            machine = no_overlap(m, conflict, start[j, i], start[k, i], first, second, horizon)
    model = gp.Model(
        m, "job_shop", equations=[last, preceding, *machine], problem="MIP", sense="min", objective=makespan
    )
    model.solve(options=gp.Options(relative_optimality_gap=0, threads=4))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value, start.toDict()
