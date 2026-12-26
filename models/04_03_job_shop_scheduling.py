"""Job shop: paper printing and batch process examples (04.03-Job-Shop-Scheduling).

`clean` is a cleaning time between jobs, `zero_wait` forbids waiting between the
tasks of a job. The LA19 benchmark of the same notebook is in
`04_03_job_shop_la19.py`.
"""

from _job_shop import job_shop, recipe

PAPER = {  # (job, machine): (duration, previous machine)
    ("Paper_1", "Blue"): (45, None),
    ("Paper_1", "Yellow"): (10, "Blue"),
    ("Paper_2", "Blue"): (20, "Green"),
    ("Paper_2", "Green"): (10, None),
    ("Paper_2", "Yellow"): (34, "Blue"),
    ("Paper_3", "Blue"): (12, "Yellow"),
    ("Paper_3", "Green"): (17, "Blue"),
    ("Paper_3", "Yellow"): (28, None),
}
RECIPES = {
    "A": (["Mixer", "Reactor", "Separator", "Packaging"], [1, 5, 4, 1.5]),
    "B": (["Separator", "Packaging"], [4.5, 1]),
    "C": (["Separator", "Reactor", "Packaging"], [5, 3, 1.5]),
}


def batches(**count):
    """Tasks for the given number of batches of each product."""
    tasks = {}
    for product, n in count.items():
        tasks |= recipe([f"{product}{b}" for b in range(1, n + 1)], *RECIPES[product])
    return tasks


def solve():
    two_of_each = batches(A=2, B=2, C=2)
    cases = {
        "paper": (PAPER, {}),
        "A": (batches(A=1), {}),
        "B": (batches(B=1), {}),
        "C": (batches(C=1), {}),
        "4A": (batches(A=4), {}),
        "ABC": (batches(A=1, B=1, C=1), {}),
        "2A2B2C": (two_of_each, {}),
        "2A2B2C_clean": (two_of_each, {"clean": 0.5}),
        "2A2B2C_clean_zero_wait": (two_of_each, {"clean": 0.5, "zero_wait": True}),
    }
    return {name: job_shop(tasks, **policy)[0] for name, (tasks, policy) in cases.items()}


if __name__ == "__main__":
    print(solve())
