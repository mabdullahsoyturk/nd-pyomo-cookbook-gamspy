"""Jobs of the machine bottleneck notebook: release time, duration, due time."""

import gamspy as gp

JOBS = {
    "A": (2, 5, 10),
    "B": (5, 6, 21),
    "C": (4, 8, 15),
    "D": (0, 4, 10),
    "E": (0, 2, 5),
    "F": (8, 3, 15),
    "G": (9, 2, 22),
}
HORIZON = max(job[0] for job in JOBS.values()) + sum(job[1] for job in JOBS.values())


def job_data(m):
    """Return the set of jobs, an alias, the pairs j < k, and the three data parameters."""
    j = gp.Set(m, "j", records=list(JOBS), description="jobs")
    k = gp.Alias(m, "k", j)
    pairs = gp.Set(m, "pairs", domain=[j, k], description="pairs of jobs, each once")
    pairs[j, k] = gp.Ord(j) < gp.Ord(k)
    parameters = [
        gp.Parameter(m, name, domain=j, records=[(job, row[n]) for job, row in JOBS.items()])
        for n, name in enumerate(["release", "duration", "due"])
    ]
    return j, k, pairs, *parameters
