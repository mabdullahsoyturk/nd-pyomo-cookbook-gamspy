"""Data of the production problem with bonuses."""

PROFIT = {"x": 40, "y": 30, "z": 50}
CAPACITY = {"demand": 40, "laborA": 80, "laborB": 100, "laborC": 50}
USAGE = [
    ("demand", "x", 1),
    ("laborA", "x", 1),
    ("laborA", "y", 1),
    ("laborB", "x", 2),
    ("laborB", "z", 1),
    ("laborC", "z", 1),
]
# Above the level, all units earn the higher unit profit and a fixed bonus is paid.
BONUS = {"y": {"level": 20, "profit": 50, "fixed": 200}, "z": {"level": 30, "profit": 60, "fixed": 300}}
