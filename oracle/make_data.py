"""Draw the random data once: with the code of the notebooks and seed 0 where there is any.

    python oracle/make_data.py <checkout of ND-Pyomo-Cookbook>

Writes data/maintenance_profit.json (04.04), data/unit_commitment.json (04.06),
data/bootstrap.json (07.01) and data/synthetic_prices.csv (08.04). The prices are
invented: a one-factor model with normal daily log returns replaces the
historical prices of the notebook.
"""

import json
import sys
from pathlib import Path

import numpy as np
from _notebook import run

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOKS = Path(sys.argv[1]).resolve() / "notebooks"
SEED = "import numpy as np; np.random.seed(0)"


def write(name, content):
    (ROOT / "data" / name).write_text(json.dumps(content, indent=1) + "\n")


out = run(NOTEBOOKS / "04.04-Maintenance-Planning.ipynb", [2, SEED, (9, {"profit": "[float(c[t]) for t in c]"})])
write("maintenance_profit.json", out)

captures = {"a": "a.tolist()", "b": "b.tolist()", "pmin": "float(pmin)", "pmax": "float(pmax)"}
out = run(NOTEBOOKS / "04.06-Unit-Commitment.ipynb", [2, SEED, (6, {"demand": "d.tolist()"}), (8, captures)])
write("unit_commitment.json", out)

steps = [
    2,
    5,
    7,
    "import random; random.seed(0); df['row'] = range(len(df))",
    "def resample(df): return df.iloc[random.choices(range(0, len(df)), k=len(df))]",  # as in cell 30
    ("samples = [[int(v) for v in resample(df)['row']] for _ in range(100)]", {"rows": "samples"}),
]
out = run(NOTEBOOKS / "07.01-Parameter-Estimation-Catalytic-Reactor.ipynb", steps)
(ROOT / "data" / "bootstrap.json").write_text(json.dumps(out).replace("], [", "],\n[") + "\n")

rng = np.random.default_rng(0)
days, assets = 378, 12
drift, beta = rng.uniform(-2e-4, 1e-3, assets), rng.uniform(0.6, 1.4, assets)
noise = rng.uniform(0.006, 0.014, assets) * rng.standard_normal((days - 1, assets))
log_returns = drift + beta * 0.008 * rng.standard_normal((days - 1, 1)) + noise
prices = 100 * np.exp(np.vstack([np.zeros(assets), log_returns.cumsum(axis=0)]))
header = ",".join(["day", *(f"S{n:02d}" for n in range(1, assets + 1))])
rows = [",".join([str(n), *(f"{v:.4f}" for v in row)]) for n, row in enumerate(prices)]
(ROOT / "data" / "synthetic_prices.csv").write_text("\n".join([header, *rows]) + "\n")
