"""LA19 job shop benchmark, with and without a zero-wait policy (04.03-Job-Shop-Scheduling).

The notebook sends its hull model to CPLEX on the NEOS server. The big-M form is
used here, because CPLEX proves optimality much sooner with it. The zero-wait
variant is an exercise of the notebook.
"""

from _job_shop import job_shop
from _la19 import la19


def solve():
    return {
        "objective": job_shop(la19(), big_m=True)[0],
        "zero_wait": job_shop(la19(), zero_wait=True, big_m=True)[0],
    }


if __name__ == "__main__":
    print(solve())
