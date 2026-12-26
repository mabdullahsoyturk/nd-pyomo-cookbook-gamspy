"""Measurements of three packed-bed reactor experiments (07.01): inlet concentration, temperature, concentration."""

EXPERIMENTS = {
    "A": (
        1.64e-4,
        [423, 449, 471, 495, 518, 534, 549, 563],
        [1.66e-4, 1.66e-4, 1.59e-4, 1.37e-4, 8.90e-5, 5.63e-5, 3.04e-5, 1.71e-5],
    ),
    "B": (
        3.69e-4,
        [423, 446, 469, 490, 507, 523, 539, 553, 575],
        [3.73e-4, 3.72e-4, 3.59e-4, 3.26e-4, 2.79e-4, 2.06e-4, 1.27e-4, 7.56e-5, 3.76e-5],
    ),
    "C": (
        2.87e-4,
        [443, 454, 463, 475, 485, 497, 509, 520, 534, 545, 555, 568],
        [2.85e-4, 2.84e-4, 2.84e-4, 2.74e-4, 2.57e-4, 2.38e-4, 2.04e-4, 1.60e-4, 1.12e-4, 6.37e-5, 5.07e-5, 4.49e-5],
    ),
}
ROWS = [(c0, t, c) for c0, temps, concs in EXPERIMENTS.values() for t, c in zip(temps, concs)]
T_REF = 298  # reference temperature
M_Q = 1 / 0.1  # catalyst mass over flow rate
