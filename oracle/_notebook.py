"""Execute selected cells of a Jupyter notebook without Jupyter."""

import contextlib
import io
import json
import re

import matplotlib
from pyomo.opt.base.solvers import OptSolver

matplotlib.use("Agg")

solved = []  # Pyomo models in the order they were solved
_solve = OptSolver.solve


def _recording_solve(self, *args, **kwargs):
    results = _solve(self, *args, **kwargs)
    solved.append(args[0])
    return results


OptSolver.solve = _recording_solve


def load(path):
    return ["".join(cell["source"]) for cell in json.loads(path.read_text())["cells"]]


def clean(source, patches):
    for old, new in patches:
        source = source.replace(old, new)
    source = re.sub(r"^(\s*)[!%].*$", r"\1pass", source, flags=re.MULTILINE)  # shell commands and magics
    return source


def run(path, steps, patches=(), namespace=None):
    """Run `steps` in one namespace and return the captured values.

    A step is a cell number, or a tuple (cell number, {key: expression}) whose
    expressions are evaluated right after the cell. A string step is executed as is.
    """
    import matplotlib.pyplot as plt

    cells = load(path)
    ns = {"__name__": "notebook", "solved": solved, **(namespace or {})}
    out = {}
    for step in steps:
        captures = {}
        if isinstance(step, tuple):
            step, captures = step
        source = step if isinstance(step, str) else cells[step]
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(clean(source, patches), f"{path.name}[{step}]", "exec"), ns)
        plt.close("all")
        for key, expression in captures.items():
            out[key] = eval(expression, ns)
    return out
