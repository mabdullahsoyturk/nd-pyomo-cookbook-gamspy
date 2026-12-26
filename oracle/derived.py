"""Reference values that no notebook prints or computes, obtained without GAMSPy."""

import itertools
import json
from pathlib import Path

import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent.parent


def entry(source, note, expected, **more):
    return {"source": f"notebooks/{source}.ipynb", "kind": "derived", "note": note, **more, "expected": expected}


def production_exercises():
    margin = 270 - 100 - 50 - 2 * 40
    return entry(
        "02.01-Production-Models-with-Linear-Constraints",
        "Closed form: labour B limits X to 50 units; the profit per unit is 120 - 2 * wage; labour A limits Y.",
        {
            "profit_demand_50": margin * min(50, 80, 100 / 2),
            "profit_demand_60": margin * min(60, 80, 100 / 2),
            "break_even_wage_b": (270 - 100 - 50) / 2,
            "value_of_labor_for_y": {"laborA": 30, "laborB": 0},
        },
    )


def supply_exercise():
    demand = [125, 175, 225, 250, 225, 200]
    cost = [1000, 2.5, 1.6, 1.4, 0.8, 1.4, 2.5, 1000, 2.0, 1.0, 1.0, 0.8]
    source, customer = np.kron(np.eye(2), np.ones(6)), np.kron(np.ones(2), np.eye(6))
    before, after = (
        linprog(cost, A_ub=source, b_ub=supply, A_eq=customer, b_eq=demand).fun for supply in ([600, 650], [650, 600])
    )
    return entry(
        "03.01-Transportation-Networks",
        "The notebook has no solution of the exercise; solved with scipy.optimize.linprog.",
        {"objective": after, "saving": before - after},
    )


STREAMS = {  # octane, RVP, benzene, cost, available
    "Butane": (92.5, 54.0, 0.0, 0.85, 30000),
    "LSR": (77.0, 11.2, 0.73, 2.05, 35000),
    "Isomerate": (82.05, 13.5, 0.0, 2.20, 0),
    "Reformate": (94.1, 3.2, 1.85, 2.80, 60000),
    "Reformate LB": (88.85, 2.8, 0.12, 2.75, 0),
    "FCC Naphtha": (84.6, 1.4, 1.06, 2.60, 70000),
    "Alkylate": (96.6, 4.6, 0.0, 2.75, 40000),
}


def gasoline(products, available):
    """LP with scipy; returns the profit."""
    s, p = len(STREAMS), len(products)
    data = np.array(list(STREAMS.values()))
    c, rows, rhs = [], [], []
    for price, *_ in products:
        c.extend(data[:, 3] - price)
    for n, name in enumerate(STREAMS):
        rows.append(np.kron(np.ones(p), np.eye(s)[n]))
        rhs.append(available.get(name, data[n, 4]))
    for n, (_, octane, rvp_max, benzene) in enumerate(products):
        for row in (octane - data[:, 0], data[:, 1] ** 1.25 - rvp_max**1.25, data[:, 2] - benzene):
            rows.append(np.kron(np.eye(p)[n], row))
            rhs.append(0)
    result = linprog(c, A_ub=np.array(rows), b_ub=rhs, method="highs")
    assert result.success
    return -result.fun


def gasoline_exercises():
    base, mid = [(2.75, 87), (2.85, 91)], [(2.82, 89)]
    strict = [(*q, 9.0, 0.62) for q in base]
    best = {}
    for name, products in (("two", strict), ("three", strict + [(*q, 9.0, 0.62) for q in mid])):
        options = []
        for reformate, light in itertools.product(("Reformate", "Reformate LB"), ("LSR", "Isomerate")):
            available = dict.fromkeys(("Reformate", "Reformate LB", "LSR", "Isomerate"), 0)
            available |= {reformate: 60000, light: 35000}
            options.append((gasoline(products, available), sorted((reformate, light)), available))
        best[name] = max(options, key=lambda option: option[0])
    profit, _, available = best["three"]
    price = {}
    for name, row in STREAMS.items():
        more = available | {name: available.get(name, row[4]) + 1}
        price[name] = gasoline(products, more) - profit + row[3]
    return entry(
        "02.05-Gasoline-Blending",
        "The notebook has no solution of the exercises. scipy.optimize.linprog, with all four combinations of the "
        "alternative streams enumerated; purchase price = profit of one more gallon + cost.",
        {
            "midgrade": gasoline([(*q, 15.0, 1.1) for q in base + mid], {}),
            "regulation": gasoline(strict, {}),
            "alternatives": best["two"][0],
            "alternatives_chosen": best["two"][1],
            "all_exercises": profit,
            "purchase_price": price,
        },
        rtol=1e-5,
    )


def bonus_exercise():
    best = 0
    a = [[1, 0, 0], [1, 1, 0], [2, 0, 1], [0, 0, 1]]
    for by, bz in itertools.product((0, 1), repeat=2):
        profit = [40, 50 if by else 30, 60 if bz else 50]
        bounds = [(0, None), (20, None) if by else (0, 20), (30, None) if bz else (0, 30)]
        result = linprog([-v for v in profit], A_ub=a, b_ub=[40, 80, 100, 50], bounds=bounds, method="highs")
        best = max(best, -result.fun + 200 * by + 300 * bz)
    return entry(
        "02.07-Non-Continuous-Objective",
        "The notebook has no solution of the exercise. One LP per combination of bonuses, solved with scipy; the "
        "value equals that of the notebook's big-M model.",
        {"objective": best},
    )


def cp_job_shop(tasks, clean=None, zero_wait=False):
    """Makespan with CP-SAT; all durations integer."""
    model = cp_model.CpModel()
    horizon = sum(d for d, _ in tasks.values()) + sum((clean or {}).values())
    start = {key: model.new_int_var(0, horizon, str(key)) for key in tasks}
    makespan = model.new_int_var(0, horizon, "makespan")
    for machine in {machine for _, machine in tasks}:
        model.add_no_overlap(
            model.new_fixed_size_interval_var(start[key], tasks[key][0] + (clean or {}).get(key, 0), str(key))
            for key in tasks
            if key[1] == machine
        )
    for (job, machine), (duration, previous) in tasks.items():
        model.add(makespan >= start[job, machine] + duration)
        if previous:
            ready = start[job, previous] + tasks[job, previous][0]
            model.add(start[job, machine] == ready if zero_wait else start[job, machine] >= ready)
    model.minimize(makespan)
    solver = cp_model.CpSolver()
    solver.parameters.num_workers = 4
    assert solver.solve(model) == cp_model.OPTIMAL
    return int(solver.objective_value)


def la19():
    from _notebook import run

    source = "04.03-Job-Shop-Scheduling"
    data = run(notebooks() / f"{source}.ipynb", [2, (31, {"tasks": "TASKS"})])["tasks"]
    tasks = {key: (row["dur"], row["prec"][1] if row["prec"] else None) for key, row in data.items()}
    return entry(
        source,
        "The notebook solves LA19 on the NEOS server and does not print the makespan. Both values were proven optimal "
        "with OR-Tools CP-SAT on the data of the notebook; 842 is also the known optimum of LA19.",
        {"objective": cp_job_shop(tasks), "zero_wait": cp_job_shop(tasks, zero_wait=True)},
    )


def cleanout_exercise():
    recipes = {
        "A": [("Mixer", 2, 1), ("Reactor", 10, 3), ("Separator", 8, 2), ("Packaging", 3, 0)],
        "B": [("Separator", 9, 1), ("Packaging", 2, 1)],
        "C": [("Separator", 10, 4), ("Reactor", 6, 1), ("Packaging", 3, 0)],
    }
    tasks, clean = {}, {}
    for product, number in itertools.product(recipes, (1, 2)):
        previous = None
        for machine, duration, cleaning in recipes[product]:
            tasks[product + str(number), machine] = (duration, previous)
            clean[product + str(number), machine] = cleaning
            previous = machine
    return entry(
        "04.03-Job-Shop-Scheduling",
        "Exercise without data or solution; the cleaning times are chosen for this port. OR-Tools CP-SAT in units of "
        "half an hour.",
        {"objective": cp_job_shop(tasks, clean) / 2},
    )


def longest_run_exercise(longest=20, length=3):
    profit = json.loads((ROOT / "data" / "maintenance_profit.json").read_text())["profit"]
    days = len(profit)
    best = np.full((days + 1, longest + 1), -np.inf)  # best[t, r]: t days planned, unit has run for r days
    best[0, 0] = 0
    for t in range(days):
        for r in range(longest + 1):
            if r < longest:
                best[t + 1, r + 1] = max(best[t + 1, r + 1], best[t, r] + profit[t])
            if t + length <= days:
                best[t + length, 0] = max(best[t + length, 0], best[t, r])
    return entry(
        "04.04-Maintenance-Planning",
        "Exercise without solution; N = 20 is chosen for this port. Dynamic programming over (day, length of the run).",
        {"objective": float(best[days].max())},
    )


def bootstrap():
    from _notebook import run
    from scipy.optimize import least_squares

    source = "07.01-Parameter-Estimation-Catalytic-Reactor"
    captures = {"residuals": "residuals", "df": "df"}
    samples = json.loads((ROOT / "data" / "bootstrap.json").read_text())["rows"]
    out = run(notebooks() / f"{source}.ipynb", [2, 5, 7, 11, (14, captures)])
    residuals, df = out["residuals"], out["df"]
    options = {"x_scale": [1, 15, 35], "xtol": 1e-15, "ftol": 1e-15, "gtol": 1e-15}
    fits = [
        least_squares(lambda p, rows: 1e4 * residuals(p, df.iloc[rows]), [0.65, 13.65, 34.2], args=(rows,), **options)
        for rows in samples
    ]
    values = np.array([fit.x for fit in fits])
    expected = {
        name: {"mean": float(values[:, n].mean()), "std": float(values[:, n].std(ddof=1))}
        for n, name in enumerate(["n", "lnk0", "ERTr"])
    }
    return entry(
        source,
        "The notebook draws the resamples without a seed and fits them with a simplex search that stops early. 100 "
        "resamples were drawn once with its code and fitted with scipy.optimize.least_squares and its residual "
        "function.",
        {"sum_of_squares": sum(2 * fit.cost for fit in fits) / 1e8, **expected},
        rtol=1e-5,
        atol=1e-12,
    )


def notebooks():
    import sys

    return Path(sys.argv[1]).resolve() / "notebooks"


DERIVED = {
    "02_01_exercises": production_exercises,
    "03_01_exercise_move_supply": supply_exercise,
    "02_05_exercises": gasoline_exercises,
    "02_07_exercise_disjunctive": bonus_exercise,
    "04_03_job_shop_la19": la19,
    "04_03_exercise_task_specific_cleanout": cleanout_exercise,
    "04_04_exercise_longest_run": longest_run_exercise,
    "07_01_bootstrap": bootstrap,
}
