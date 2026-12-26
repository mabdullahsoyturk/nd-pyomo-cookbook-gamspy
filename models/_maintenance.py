"""Maintenance planning model of notebook 04.04."""

import json
from pathlib import Path

import gamspy as gp

PROFIT = json.loads((Path(__file__).resolve().parent.parent / "data" / "maintenance_profit.json").read_text())["profit"]
LENGTH = 3  # days of a maintenance period
RAMP_UP, RAMP_DOWN = 0.3334, 0.5  # largest change of capacity per day


def maintenance_data(m):
    """Return the set of days, an alias, the possible first days, and the daily profit."""
    t = gp.Set(m, "t", records=range(1, len(PROFIT) + 1), description="days")
    s = gp.Alias(m, "s", t)
    first = gp.Set(m, "first", domain=t, description="days on which maintenance can start")
    first[t] = gp.Ord(t) <= gp.Card(t) - LENGTH + 1
    profit = gp.Parameter(m, "profit", domain=t, records=list(enumerate(PROFIT, 1)))
    return t, s, first, profit


def window(t, s, length):
    """Condition: day s is one of the `length` days that begin with day t."""
    return (gp.Ord(s) >= gp.Ord(t)) & (gp.Ord(s) <= gp.Ord(t) + length - 1)
