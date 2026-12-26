"""Run the original Pyomo notebooks and record their results in oracle/expected.json.

    python oracle/run_reference.py <checkout of ND-Pyomo-Cookbook> [name ...]

The cells listed in CASES are executed from the checkout. cbc and ipopt must be
on the PATH. Only shell commands and solver names are patched, unless a case has
an explicit patch or an extra step (a string of code), which is then described
in its note. Entries of kind "derived" come from oracle/derived.py.
"""

import json
import sys
from pathlib import Path

from _notebook import run
from derived import DERIVED

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
NOTEBOOKS = Path(sys.argv[1]).resolve() / "notebooks"
EXPECTED = ROOT / "oracle" / "expected.json"

GLPK = [("'glpk'", "'cbc'"), ('"glpk"', '"cbc"'), ("glpsol", "cbc")]
PROFIT = f"import json; c = dict(enumerate(json.load(open({str(DATA / 'maintenance_profit.json')!r}))['profit'], 1))"
UNITS = f"""import json
data = json.load(open({str(DATA / "unit_commitment.json")!r}))
d, a, b = (np.array(data[k]) for k in ("demand", "a", "b"))
pmin, pmax = data["pmin"], data["pmax"]
"""


# best local optimum of several random starts, for nonconvex problems
SEARCH = """
import logging, random
logging.getLogger('pyomo').setLevel(logging.CRITICAL)
def search(m, runs, amplitudes=(.3, .5, .7, 1.5)):
    free = [v for v in m.component_data_objects(Var, active=True) if not v.fixed and '_dot' not in v.name]
    best = {'objective': float('inf')}
    for seed in range(runs):
        random.seed(seed)
        size = amplitudes[seed % len(amplitudes)]
        for v in free:
            v.value = 20 if v.name == 'tf' else random.uniform(-size, size)
        try:
            results = SolverFactory('ipopt').solve(m, options={'max_iter': 1000})
        except Exception:
            continue
        if str(results.solver.termination_condition) == 'optimal' and m.obj() < best['objective']:
            best = {'objective': m.obj(), 'tf': m.tf() if hasattr(m, 'tf') else None}
    return best
"""


def temperature(step):
    return f"[[m.T[t, r].value for r in list(m.r)[::{step}]] for t in list(m.t)[::10]]"


def objective(name, key="objective", **more):
    return {key: f"float(solved[-1].{name}())", **more}


RESPONSE = "[float(v) for v in y[::30, 0]]"
CENTRE = (
    "TransformationFactory('dae.finite_difference').apply_to(m, nfe=50, wrt=m.t, scheme='BACKWARD')",
    "TransformationFactory('dae.finite_difference').apply_to(m, nfe=50, wrt=m.t, scheme='BACKWARD')\n"
    "m.centre = Constraint(m.t, rule=lambda m, t: m.T[t, 0] == m.T[t, m.r.at(2)] if t > 0 else Constraint.Skip)",
)
HELPER = ("exec(requests.get(url).content, helper.__dict__)\nhelper.install_pyomo()\nhelper.install_ipopt()", "")
ASCENT_START = """solver = SolverFactory('ipopt')
model.T.value = 500
for t in model.t:
    model.alpha[t].value = 1 - 1.5*t
    for v, value in ((model.x, Vc*500*t*t/2), (model.y, h*t), (model.xdot, Vc*500*t), (model.ydot, h),
                     (model.xdoubledot, Vc*500), (model.ydoubledot, 0)):
        if not v[t].fixed: v[t].value = value
"""

CRC = """
from pyomo.environ import *
m = ConcreteModel()
m.x = Var([1,2,3], domain=NonNegativeReals)
m.c1 = Constraint(expr = m.x[1] + m.x[2] + m.x[3] <= 1)
m.c2 = Constraint(expr = m.x[1] + 2*m.x[2] >= 0.3)
m.OBJ = Objective(expr = m.x[3], sense=maximize)
SolverFactory('cbc').solve(m)
"""

CASES = {
    "01_03_crc_test_problem": {
        "source": "01.03-Running-Pyomo-on-the-Notre-Dame-CRC-Cluster",
        "steps": [(CRC, {"objective": "m.OBJ()", "x": "[m.x[i]() for i in m.x]"})],
        "note": "The code is in a text cell of the notebook; it was copied and run with cbc instead of ipopt.",
    },
    "02_01_production_models": {
        "source": "02.01-Production-Models-with-Linear-Constraints",
        "steps": [
            3,
            (8, objective("profit", "product_x")),
            (17, objective("profit", "product_y")),
            (24, {**objective("profit", "mixed"), "x": "model.x()", "y": "model.y()"}),
        ],
    },
    "02_02_production_model_sensitivity_analysis": {
        "source": "02.02-Production-Model-Sensitivity-Analysis",
        "steps": [
            3,
            (
                23,
                {
                    **objective("profit"),
                    "dual": "{c: abs(model.dual[getattr(model, c)]) for c in ('demand', 'laborA', 'laborB')}",
                    "slack": "{c: getattr(model, c).uslack() for c in ('demand', 'laborA', 'laborB')}",
                },
            ),
        ],
    },
    "02_03_linear_blending_problem": {
        "source": "02.03-Linear-Blending-Problem",
        "steps": [2, 5, (11, objective("cost", x="{c: solved[-1].x[c]() for c in data}"))],
    },
    "02_04_mixture_design_cold_weather_fuel": {
        "source": "02.04-Mixture-Design-Cold-Weather-Fuel",
        "steps": [
            2,
            5,
            7,
            (12, objective("obj", mole_fraction="{s: m.x[s]() for s in S}")),
            (14, {"volume_fraction": "{s: float(results.loc[s, 'vol fraction']) for s in S}"}),
        ],
    },
    "02_05_gasoline_blending": {
        "source": "02.05-Gasoline-Blending",
        "steps": [2, 4, 6, (9, objective("profit", volume="vol"))],
    },
    "02_06_model_predictive_control_double_integrator": {
        "source": "02.06-Model-Predictive-Control-of-a-Double-Integrator",
        "patches": [
            ("from scipy.interpolate import interp2d", "import scipy"),
            ("u[i] = model.u[0]()", "u[i] = model.u[0](); values.append(model.obj())"),
            ("u[i] = None", "u[i] = None; values.append(None)"),
        ],
        "steps": [
            2,
            6,
            (8, objective("obj", "horizon_5")),
            (11, objective("obj", "horizon_10")),
            "values = []",
            (13, {"feasible_points": "sum(v is not None for v in values)", "policy_objectives": "values"}),
        ],
        "note": "The optimal control is not unique, so the objectives of the open-loop problems are compared: the two "
        "single problems and all 196 initial conditions of the control policy (null = infeasible).",
    },
    "02_07_non_continuous_objective": {
        "source": "02.07-Non-Continuous-Objective",
        "steps": [
            3,
            (7, objective("profit", "without_bonus")),
            (13, objective("profit", "with_bonus", y="model.y()", z="model.z()")),
        ],
    },
    "03_01_transportation_networks": {
        "source": "03.01-Transportation-Networks",
        "steps": [
            2,
            9,
            (
                11,
                {
                    **objective("cost"),
                    "shipments": "{s: {c: model.x[c, s]() for c in CUS} for s in SRC}",
                    "margin_source": "{s: model.dual[model.src[s]] for s in SRC}",
                    "margin_customer": "{c: model.dual[model.dmd[c]] for c in CUS}",
                },
            ),
            "Supply = {'Arn': 550, 'Gou': 700}",
            (11, objective("cost", "objective_text_supply")),
        ],
        "note": "The code uses supplies of 600 and 650 tons, the table in the text 550 and 700. Both were run; "
        "the second run needs one extra line that replaces Supply.",
    },
    "04_01_introduction_to_disjunctive_programming": {
        "source": "04.01-Introduction_to_Disjunctive_Programming",
        "steps": [
            2,
            5,
            7,
            9,
            (11, objective("cost", "without_compatibility")),
            (13, objective("cost", "big_m")),
            (15, objective("cost", "hull")),
        ],
        "note": "Components A and B give the same cost in the hull model, so only objectives are compared.",
    },
    "04_02_machine_bottleneck": {
        "source": "04.02-Machine-Bottleneck",
        "steps": [
            2,
            4,
            6,
            8,
            14,
            (31, objective("makespan", "step_1")),
            (33, objective("makespan", "step_2")),
            (35, objective("makespan", "step_3")),
            (37, objective("OBJ", "step_4")),
        ],
    },
    "04_02_machine_bottleneck_gdp": {
        "source": "04.02-Machine-Bottleneck",
        "steps": [2, 4, 6, 8, 14, (39, objective("OBJ"))],
    },
    "04_02_machine_bottleneck_multiple_machines": {
        "source": "04.02-Machine-Bottleneck",
        "steps": [2, 4, 6, 8, 14, (41, objective("OBJ", "big_m")), (43, objective("OBJ", "disjunctive"))],
    },
    "04_03_job_shop_scheduling": {
        "source": "04.03-Job-Shop-Scheduling",
        "steps": [
            2,
            6,
            9,
            10,
            14,
            (10, objective("makespan", "paper")),
            17,
            (17, objective("makespan", "A")),
            (18, objective("makespan", "B")),
            (19, objective("makespan", "C")),
            (21, objective("makespan", "4A")),
            (23, objective("makespan", "ABC")),
            (25, objective("makespan", "2A2B2C")),
            (27, objective("makespan", "2A2B2C_clean")),
            (29, objective("makespan", "2A2B2C_clean_zero_wait")),
        ],
    },
    "04_04_maintenance_planning": {
        "source": "04.04-Maintenance-Planning",
        "steps": [
            2,
            9,
            PROFIT,
            (11, objective("profit", "big_m")),
            13,
            (15, objective("profit", "hull")),
            17,
            (18, objective("profit", "ramp")),
            20,
            (21, objective("profit", "ramp_spacing")),
        ],
        "note": "The daily profits are random in the notebook; one draw (seed 0) is stored in data/ and used on both "
        "sides.",
    },
    "04_05_state_task_networks": {
        "source": "04.05-Scheduling-Multipurpose-Batch-Processes-using-State-Task_Networks",
        "steps": [
            2,
            7,
            *(12, 13, 15, 17),
            (19, {**objective("obj", "horizon_10"), "value_10": "model.Value()", "cost_10": "model.Cost()"}),
            8,
            *(12, 13, 15, 17),
            (19, {**objective("obj", "horizon_16"), "value_16": "model.Value()", "cost_16": "model.Cost()"}),
        ],
        "note": "The notebook solves only the second data set (horizon 16); the first one (horizon 10) was run with "
        "the same cells.",
    },
    "04_06_unit_commitment": {
        "source": "04.06-Unit-Commitment",
        "patches": [
            (".indicator_var*b[n]", ".binary_indicator_var*b[n]"),
            ("d.model().x[n,t] == 0)", "setattr(d, 'c', pyo.Constraint(expr=d.model().x[n,t] == 0)))"),
            ("d.model().x[n,t] >= pmin)", "setattr(d, 'c', pyo.Constraint(expr=d.model().x[n,t] >= pmin)))"),
        ],
        "steps": [2, 6, 8, UNITS, (10, objective("cost", "semicontinuous")), (12, objective("cost", "hull"))],
        "note": "Demand and costs are random in the notebook; one draw (seed 0) is stored in data/ and used on both "
        "sides. "
        "The disjunctive model of the notebook has a bug: its Disjunct rules return a constraint instead of attaching "
        "it, "
        "so the disjuncts are empty and the result is too low (537.42 on this data). The reference run attaches the "
        "constraints and uses binary_indicator_var, since Pyomo dropped the implicit conversion.",
    },
    "05_01_response_first_order_system": {
        "source": "05.01-Response-of-a-First-Order-System-to-Step-and-Square-Wave-Inputs",
        "patches": [
            ("numpoints=1000)", "numpoints=301, integrator='lsoda', integrator_options=TOL); global y; y = profiles")
        ],
        "steps": [
            "TOL = {'rtol': 1e-10, 'atol': 1e-12, 'max_step': 0.01, 'nsteps': 100000}",
            2,
            4,
            (6, {"constant": "[float(v) for v in profiles[::10, 0]]"}),
            (9, {"sine": RESPONSE}),
            (11, {"step_down": RESPONSE}),
            (12, {"step_up": RESPONSE}),
            (14, {"square_wave": RESPONSE}),
        ],
        "rtol": 1e-5,
        "atol": 1e-5,
        "note": "scipy simulation of the notebook, compared every third time unit; the simulations of the inputs that "
        "vary with time use tighter integrator tolerances and 301 output points.",
    },
    "05_02_exothermic_cstr": {
        "source": "05.02-Exothermic-CSTR",
        "patches": [("numpoints=100)", "numpoints=101, integrator='lsoda', integrator_options=TOL)")],
        "steps": [
            "TOL = {'rtol': 1e-11, 'atol': 1e-13, 'nsteps': 100000}",
            2,
            10,
            (
                "result = {}\nfor Tc in (290, 300, 304.4, 305):\n"
                "    tsim, y = Simulator(cstr(), package='scipy').simulate(numpoints=100)\n"
                "    result[f'Tc_{Tc:g}'] = {'cA': y[::10, 0].tolist(), 'T': y[::10, 1].tolist()}",
                {f"Tc_{tc:g}": f"result['Tc_{tc:g}']" for tc in (290, 300, 304.4, 305)},
            ),
        ],
        "rtol": 1e-4,
        "note": "scipy simulation of the notebook with tighter tolerances and 101 output points, compared every "
        "minute.",
    },
    "05_03_heat_conduction_planar": {
        "source": "05.03-Heat_Conduction_in_Various_Geometries",
        "patches": [
            ("import idaes\nfrom idaes.core.util.model_diagnostics import degrees_of_freedom", ""),
            ('print("Degrees of Freedom:", degrees_of_freedom(m))', ""),
        ],
        "steps": [2, 8, ("SolverFactory('ipopt').solve(m)", {"T": temperature(10)})],
        "atol": 1e-5,
        "note": "The diagnostics calls of the notebook need another idaes version and are left out.",
    },
    "05_03_heat_conduction_cylindrical": {
        "source": "05.03-Heat_Conduction_in_Various_Geometries",
        "patches": [CENTRE],
        "steps": [2, 6, (16, {"T": temperature(4)})],
        "atol": 1e-5,
        "note": "With CENTRAL differences the condition dT/dr = 0 at r = 0 acts on a derivative that is not linked to "
        "T, "
        "so the notebook's model has 50 degrees of freedom and its result depends on the solver. The reference run "
        "adds T[t,0] = T[t,1].",
    },
    "05_03_heat_conduction_spherical": {
        "source": "05.03-Heat_Conduction_in_Various_Geometries",
        "patches": [CENTRE],
        "steps": [2, 6, (18, {"T": temperature(4)})],
        "atol": 1e-5,
        "note": "The model of the notebook leaves T at r = 0 undetermined (see the cylinder); the reference run adds "
        "T[t,0] = T[t,1]. The other temperatures do not depend on it.",
    },
    "05_04_transport_polymer_membrane": {
        "source": "05.04-Diffusion_Adsorption_in_Polymers",
        "steps": [
            4,
            (6, {"physical": "[[m.c[t, x]() for x in list(m.x)[::10]] for t in list(m.t)[::20]]"}),
            8,
            (11, {"scaled": "[[m.c[t, x]() for x in list(m.x)[::10]] for t in list(m.t)[::20]]"}),
        ],
        "atol": 1e-8,
    },
    "06_01_cstr_maximum_concentration": {
        "source": "06.01-Unconstrained-Scalar-Optimization",
        "steps": [
            2,
            (10, {"cB_explicit": "m.CBmax()", "q_explicit": "m.q()"}),
            (12, {"objective": "m.CBmax()", "q": "m.q()"}),
        ],
        "rtol": 1e-5,
    },
    "06_02_batch_maximum_concentration": {
        "source": "06.02-Maximizing-Concentration-of-an-Intermediate-in-a-Batch-Reactor",
        "steps": [3, (13, {"objective": "m.cB[1]()", "tf": "m.tf()"})],
        "rtol": 1e-5,
    },
    "06_03_path_planning_car": {
        "source": "06.03-Path-Planning-for-a-Simple-Car",
        "patches": [HELPER, ("SolverFactory('ipopt').solve(m).write()", "pass")],
        "steps": [
            2,
            SEARCH,
            5,
            ("best = search(m, 100)", {"fixed_time": "best['objective']"}),
            11,
            (
                "SolverFactory('ipopt').solve(m); m.phi[0].value = m.av[0].value = 0",
                {"free_time": "m.obj()", "tf": "m.tf()"},
            ),
            "m.del_component('ode_a'); m.ode_a = Constraint(m.t, rule=lambda m, t: m.a_dot[t] == m.v[t]*tan(m.phi[t]))",
            ("best = search(m, 12)", {"free_time_rescaled": "best['objective']", "tf_rescaled": "best['tf']"}),
        ],
        "rtol": 1e-5,
        "note": "Local optima. From the default start the notebook's fixed-time model stops at 3.0543; the reference "
        "is the "
        "best of 100 random ipopt starts of the same model. The free-time model of the notebook divides by the wheel "
        "base although lengths are already scaled with it; free_time_rescaled was run without that division.",
    },
    "06_04_soft_landing_feasibility": {
        "source": "06.04-Soft-Landing-Apollo-11-on-the-Moon",
        "steps": [
            3,
            5,
            7,
            (11, {"final_height": "m.h[t_f]()"}),
            (14, {"fuel_soft": "t_f/200*sum(m.u[t]() for t in list(m.t)[:-1])"}),
            (17, {"fuel_realistic": "t_f/200*sum(m.u[t]() for t in list(m.t)[:-1])"}),
        ],
    },
    "06_04_soft_landing_minimum_fuel": {
        "source": "06.04-Soft-Landing-Apollo-11-on-the-Moon",
        "steps": [
            3,
            5,
            19,
            21,
            (23, {"constant_mass": "{'fuel': m.fuel(), 'landing_time': m.T()}"}),
            (26, {"variable_mass": "{'fuel': m.fuel(), 'landing_time': m.T(), 'final_mass': m.m[1]()}"}),
        ],
        "rtol": 1e-5,
        "note": "The notebook fixes dh/dtau, the speed on the scaled time axis, to the initial speed in m/s, so the "
        "module "
        "effectively starts at 1520/T m/s. The port keeps this condition.",
    },
    "06_05_apollo_11_ascent": {
        "source": "06.05-Launching-Apollo-11-from-the-Moon",
        "patches": [("solver = SolverFactory('ipopt')", ASCENT_START)],
        "steps": [(4, {"objective": "tf_direct", "alpha": "[model.alpha[t]() for t in list(model.t)[6::6]]"})],
        "rtol": 1e-4,
        "note": "ipopt 3.13 fails from the notebook's default start; the reference run starts from simple profiles "
        "and T = 500. The result equals the output stored in the notebook (481.2801 s), whose indirect method gives "
        "481.2039 s.",
    },
    "07_01_parameter_estimation_catalytic_reactor": {
        "source": "07.01-Parameter-Estimation-Catalytic-Reactor",
        "patches": [("sum(residuals[k]**2 ", "sum((1e4*residuals[k])**2 ")],
        "steps": [
            2,
            5,
            7,
            11,
            14,
            16,
            (34, {"fit_1": "fit(parameter_values_1, r1)"}),
            (36, {"fit_2": "fit(parameter_values_2, r2)"}),
            (42, {"fit_3": "fit(parameter_values_3, r3)"}),
        ],
        "namespace": {"fit": lambda p, r: dict(zip(("n", "lnk0", "ERTr"), p), sum_of_squares=sum(v**2 for v in r))},
        "rtol": 1e-5,
        "atol": 1e-12,
        "note": "The objective is multiplied by 1e8 in the reference run; without scaling it is of the order of 1e-8 "
        "and "
        "ipopt stops after three correct digits.",
    },
    "08_03_option_pricing": {
        "source": "08.03-Binomial-Model-for-Pricing-Options",
        "steps": [
            2,
            "nu, sigma, S = 0.00080934, 0.01513892, [175.07]",
            10,
            12,
            14,
            16,
            18,
            20,
            (21, objective("OBJ", "european_call")),
            (23, objective("OBJ", "european_put")),
            (29, objective("OBJ", "american_put")),
        ],
        "note": "Drift, volatility and stock price are the numbers printed in the notebook; its price file has been "
        "extended since then.",
    },
    "08_04_mad_portfolio": {
        "source": "08.04-MAD-Portfolio-Optimization",
        "steps": [
            2,
            f"S_hist = pd.read_csv({str(DATA / 'synthetic_prices.csv')!r}, index_col=0); portfolio = "
            "list(S_hist.columns)",
            15,
            21,
            28,
            30,
            (36, {**objective("MAD"), "w": "w"}),
        ],
        "atol": 1e-5,
        "note": "The code of the notebook was run on the synthetic prices in data/, not on its historical prices.",
    },
    "08_05_fixed_cash_flow": {"source": "08.05-Real-Options", "steps": [2, (5, objective("OBJ"))]},
    "08_05_simplico_gold_mine": {
        "source": "08.05-Real-Options",
        "steps": [
            2,
            8,
            (10, {"lease": "W[0, 0]"}),
            (13, {"enhanced": "Woption[0, 0]"}),
            (17, {"with_option": "W[0, 0]"}),
        ],
    },
    "08_05_tree_farm": {"source": "08.05-Real-Options", "steps": [2, 21, 23, (24, objective("OBJ"))]},
}


def main(names):
    expected = json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}
    for name, case in CASES.items():
        if names and name not in names:
            continue
        values = run(
            NOTEBOOKS / (case["source"] + ".ipynb"),
            case["steps"],
            [*GLPK, *case.get("patches", [])],
            case.get("namespace"),
        )
        entry = {"source": f"notebooks/{case['source']}.ipynb", "kind": "executed"}
        entry |= {k: case[k] for k in ("note", "rtol", "atol") if k in case}
        expected[f"models/{name}.py"] = entry | {"expected": case.get("post", lambda v: v)(values)}
        print(name, {k: v for k, v in values.items() if not isinstance(v, (list, dict))}, flush=True)
    for name, function in DERIVED.items():
        if names and name not in names:
            continue
        expected[f"models/{name}.py"] = function()
        print(name, expected[f"models/{name}.py"]["expected"], flush=True)
    EXPECTED.write_text(json.dumps(dict(sorted(expected.items())), indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[2:])
