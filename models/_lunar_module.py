"""Data of the lunar module (06.04)."""

DRY = 2445.0 + 2376.0 + 2034.0  # ascent stage, its fuel, and descent stage without fuel [kg]
TOTAL = DRY + 8248.0  # with descent fuel [kg]
V_EXHAUST = 3050.0  # exhaust velocity [m/s]
U_MAX = 45050.0 / V_EXHAUST  # fuel flow at full thrust [kg/s]
H_INITIAL = 100000.0  # [m]
V_INITIAL = 1520  # [m/s]
G = 1.62  # [m/s^2]
