"""Exercise: job shop with a cleaning time for every task (04.03-Job-Shop-Scheduling).

Two batches of each of the products A, B and C. The notebook asks for a data
format but gives no numbers; the cleaning hours below are chosen for this port.
"""

from _job_shop import job_shop

BATCHES = ("A1", "A2", "B1", "B2", "C1", "C2")
RECIPES = {  # product: (machine, duration, cleaning time afterwards)
    "A": [("Mixer", 1, 0.5), ("Reactor", 5, 1.5), ("Separator", 4, 1), ("Packaging", 1.5, 0)],
    "B": [("Separator", 4.5, 0.5), ("Packaging", 1, 0.5)],
    "C": [("Separator", 5, 2), ("Reactor", 3, 0.5), ("Packaging", 1.5, 0)],
}


def solve():
    tasks, clean = {}, {}
    for batch in BATCHES:
        previous = None
        for machine, duration, cleaning in RECIPES[batch[0]]:
            tasks[batch, machine] = (duration, previous)
            clean[batch, machine] = cleaning
            previous = machine
    return {"objective": job_shop(tasks, clean=clean)[0]}


if __name__ == "__main__":
    print(solve())
