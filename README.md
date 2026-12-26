# ND Pyomo Cookbook in GAMSPy

GAMSPy translations of the models in the
[ND Pyomo Cookbook](https://github.com/jckantor/ND-Pyomo-Cookbook) by Jeffrey C.
Kantor: linear programs, blending, transportation, job shop and batch scheduling
with disjunctions, unit commitment, differential equations, optimal control,
parameter estimation and financial models.

Translated from `jckantor/ND-Pyomo-Cookbook` at commit
`2cd9456617c8962c33ae47760d35573eb0907b8e`. Only the code was translated. The text
and figures of the notebooks are not included; read them in the original. This is
an independent adaptation, not affiliated with the authors of the cookbook.

## Usage

```sh
uv sync
uv run gamspy install solver ipopt --use-uv
uv run python models/02_05_gasoline_blending.py   # run one model
uv run pytest -n 4                                # compare every model with its reference value
```

CPLEX and CONOPT come with GAMSPy; the second command adds IPOPT. Several models
need a full or academic GAMSPy license because of their size.

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares
them with `oracle/expected.json`. Most entries were recorded by executing the
cells of the original notebooks with Pyomo, cbc and ipopt:

```sh
uv run --group oracle python oracle/run_reference.py <checkout of ND-Pyomo-Cookbook>
```

Entries of kind `derived` are exercises without a published solution. They were
checked with an independent method (scipy, OR-Tools CP-SAT, dynamic programming
or a closed form), see `oracle/derived.py`. The `note` of an entry says what had to
be changed to run the notebook.

Some notebooks draw random data without a seed or read historical stock prices.
`oracle/make_data.py` drew the random data once and generated synthetic prices;
both are in `data/`.

GAMSPy has no automatic transformations for disjunctions and differential
equations, so the hull and big-M reformulations, finite differences and Radau
collocation are written out as equations (`_no_overlap.py`, `_collocation.py`,
`_finite_difference.py`).

## Differences found in the notebooks

- 03.01: the text gives supplies of 550 and 700 tons, the code uses 600 and 650.
  The costs are 1715 and 1705.
- 04.06: the disjuncts of the disjunctive model are empty because their rules
  return a constraint instead of attaching it. Its cost is therefore too low. With
  the constraints attached, both models of the notebook agree.
- 05.03: in the cylindrical and spherical models the condition at the centre is not
  linked to the temperature, which leaves the centre temperature free. The port
  adds a first-order condition.
- 06.03: the time-scaled model divides by the wheel base although its lengths are
  already scaled with it. The port has the published model and a corrected one.
- 06.04: the minimum-fuel models set the derivative with respect to scaled time to
  the initial speed. The port keeps this.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [01_03_crc_test_problem](models/01_03_crc_test_problem.py) | Three-variable LP used to test a solver installation (01.03-Running-Pyomo-on-the-Notre-Dame-CRC-Cluster). | `notebooks/01.03-Running-Pyomo-on-the-Notre-Dame-CRC-Cluster.ipynb` | executed |
| [02_01_exercises](models/02_01_exercises.py) | Exercises on the single product plans (02.01-Production-Models-with-Linear-Constraints). | `notebooks/02.01-Production-Models-with-Linear-Constraints.ipynb` | derived |
| [02_01_production_models](models/02_01_production_models.py) | Production planning with limited labour and demand (02.01-Production-Models-with-Linear-Constraints). | `notebooks/02.01-Production-Models-with-Linear-Constraints.ipynb` | executed |
| [02_02_production_model_sensitivity_analysis](models/02_02_production_model_sensitivity_analysis.py) | Shadow prices and slacks of the production model (02.02-Production-Model-Sensitivity-Analysis). | `notebooks/02.02-Production-Model-Sensitivity-Analysis.ipynb` | executed |
| [02_03_linear_blending_problem](models/02_03_linear_blending_problem.py) | Cheapest blend of two beers and water with a given alcohol content (02.03-Linear-Blending-Problem). | `notebooks/02.03-Linear-Blending-Problem.ipynb` | executed |
| [02_04_mixture_design_cold_weather_fuel](models/02_04_mixture_design_cold_weather_fuel.py) | Stove fuel with the highest vapour pressure at -10 C (02.04-Mixture-Design-Cold-Weather-Fuel). | `notebooks/02.04-Mixture-Design-Cold-Weather-Fuel.ipynb` | executed |
| [02_05_exercises](models/02_05_exercises.py) | Exercises of the gasoline blending notebook (02.05-Gasoline-Blending). | `notebooks/02.05-Gasoline-Blending.ipynb` | derived |
| [02_05_gasoline_blending](models/02_05_gasoline_blending.py) | Blending refinery streams into regular and premium gasoline (02.05-Gasoline-Blending). | `notebooks/02.05-Gasoline-Blending.ipynb` | executed |
| [02_06_model_predictive_control_double_integrator](models/02_06_model_predictive_control_double_integrator.py) | Steering a double integrator to the origin with an LP (02.06-Model-Predictive-Control-of-a-Double-Integrator). | `notebooks/02.06-Model-Predictive-Control-of-a-Double-Integrator.ipynb` | executed |
| [02_07_exercise_disjunctive](models/02_07_exercise_disjunctive.py) | Exercise: the bonus problem as a disjunctive model with data tables (02.07-Non-Continuous-Objective). | `notebooks/02.07-Non-Continuous-Objective.ipynb` | derived |
| [02_07_non_continuous_objective](models/02_07_non_continuous_objective.py) | Production planning with bonuses above a production level (02.07-Non-Continuous-Objective). | `notebooks/02.07-Non-Continuous-Objective.ipynb` | executed |
| [03_01_exercise_move_supply](models/03_01_exercise_move_supply.py) | Exercise: move 50 tons of supply from Gouda to Arnhem (03.01-Transportation-Networks). | `notebooks/03.01-Transportation-Networks.ipynb` | derived |
| [03_01_transportation_networks](models/03_01_transportation_networks.py) | Transportation from two factories to six cities, with marginal costs (03.01-Transportation-Networks). | `notebooks/03.01-Transportation-Networks.ipynb` | executed |
| [04_01_introduction_to_disjunctive_programming](models/04_01_introduction_to_disjunctive_programming.py) | Vitamin blend with incompatible components (04.01-Introduction_to_Disjunctive_Programming). | `notebooks/04.01-Introduction_to_Disjunctive_Programming.ipynb` | executed |
| [04_02_machine_bottleneck](models/04_02_machine_bottleneck.py) | Seven jobs on one machine, the model built up in four steps (04.02-Machine-Bottleneck). | `notebooks/04.02-Machine-Bottleneck.ipynb` | executed |
| [04_02_machine_bottleneck_gdp](models/04_02_machine_bottleneck_gdp.py) | Seven jobs on one machine with sequencing disjunctions (04.02-Machine-Bottleneck, "Pyomo model"). | `notebooks/04.02-Machine-Bottleneck.ipynb` | executed |
| [04_02_machine_bottleneck_multiple_machines](models/04_02_machine_bottleneck_multiple_machines.py) | Seven jobs on two machines, big-M and disjunctive version (04.02-Machine-Bottleneck, "Multiple machines"). | `notebooks/04.02-Machine-Bottleneck.ipynb` | executed |
| [04_03_exercise_task_specific_cleanout](models/04_03_exercise_task_specific_cleanout.py) | Exercise: job shop with a cleaning time for every task (04.03-Job-Shop-Scheduling). | `notebooks/04.03-Job-Shop-Scheduling.ipynb` | derived |
| [04_03_job_shop_la19](models/04_03_job_shop_la19.py) | LA19 job shop benchmark, with and without a zero-wait policy (04.03-Job-Shop-Scheduling). | `notebooks/04.03-Job-Shop-Scheduling.ipynb` | derived |
| [04_03_job_shop_scheduling](models/04_03_job_shop_scheduling.py) | Job shop: paper printing and batch process examples (04.03-Job-Shop-Scheduling). | `notebooks/04.03-Job-Shop-Scheduling.ipynb` | executed |
| [04_04_exercise_longest_run](models/04_04_exercise_longest_run.py) | Exercise: at most N days of operation between shutdowns (04.04-Maintenance-Planning). | `notebooks/04.04-Maintenance-Planning.ipynb` | derived |
| [04_04_maintenance_planning](models/04_04_maintenance_planning.py) | Best days for four maintenance shutdowns (04.04-Maintenance-Planning). | `notebooks/04.04-Maintenance-Planning.ipynb` | executed |
| [04_05_state_task_networks](models/04_05_state_task_networks.py) | Multipurpose batch plant as a state-task network (notebook 04.05). | `notebooks/04.05-Scheduling-Multipurpose-Batch-Processes-using-State-Task_Networks.ipynb` | executed |
| [04_06_unit_commitment](models/04_06_unit_commitment.py) | Unit commitment with semi-continuous output (04.06-Unit-Commitment). | `notebooks/04.06-Unit-Commitment.ipynb` | executed |
| [05_01_response_first_order_system](models/05_01_response_first_order_system.py) | Response of a linear first-order system to several inputs (notebook 05.01). | `notebooks/05.01-Response-of-a-First-Order-System-to-Step-and-Square-Wave-Inputs.ipynb` | executed |
| [05_02_exothermic_cstr](models/05_02_exothermic_cstr.py) | Exothermic stirred tank reactor for several coolant temperatures (05.02-Exothermic-CSTR). | `notebooks/05.02-Exothermic-CSTR.ipynb` | executed |
| [05_03_heat_conduction_cylindrical](models/05_03_heat_conduction_cylindrical.py) | Transient heat conduction in a cylinder (05.03-Heat_Conduction_in_Various_Geometries, cylindrical). | `notebooks/05.03-Heat_Conduction_in_Various_Geometries.ipynb` | executed |
| [05_03_heat_conduction_planar](models/05_03_heat_conduction_planar.py) | Transient heat conduction in a slab (05.03-Heat_Conduction_in_Various_Geometries, planar). | `notebooks/05.03-Heat_Conduction_in_Various_Geometries.ipynb` | executed |
| [05_03_heat_conduction_spherical](models/05_03_heat_conduction_spherical.py) | Transient heat conduction in a sphere (05.03-Heat_Conduction_in_Various_Geometries, spherical). | `notebooks/05.03-Heat_Conduction_in_Various_Geometries.ipynb` | executed |
| [05_04_transport_polymer_membrane](models/05_04_transport_polymer_membrane.py) | Diffusion with Langmuir adsorption in a polymer membrane (05.04-Diffusion_Adsorption_in_Polymers). | `notebooks/05.04-Diffusion_Adsorption_in_Polymers.ipynb` | executed |
| [06_01_cstr_maximum_concentration](models/06_01_cstr_maximum_concentration.py) | Flow rate that maximises the intermediate product of A -> B -> C in a stirred tank (notebook 06.01). | `notebooks/06.01-Unconstrained-Scalar-Optimization.ipynb` | executed |
| [06_02_batch_maximum_concentration](models/06_02_batch_maximum_concentration.py) | Batch time that maximises the intermediate product of A -> B -> C (notebook 06.02). | `notebooks/06.02-Maximizing-Concentration-of-an-Intermediate-in-a-Batch-Reactor.ipynb` | executed |
| [06_03_path_planning_car](models/06_03_path_planning_car.py) | Path planning for a simple car (06.03-Path-Planning-for-a-Simple-Car). | `notebooks/06.03-Path-Planning-for-a-Simple-Car.ipynb` | executed |
| [06_04_soft_landing_feasibility](models/06_04_soft_landing_feasibility.py) | Landing of the lunar module at a given time (06.04-Soft-Landing-Apollo-11-on-the-Moon, first three models). | `notebooks/06.04-Soft-Landing-Apollo-11-on-the-Moon.ipynb` | executed |
| [06_04_soft_landing_minimum_fuel](models/06_04_soft_landing_minimum_fuel.py) | Minimum-fuel landing with a free landing time (06.04-Soft-Landing-Apollo-11-on-the-Moon, last two models). | `notebooks/06.04-Soft-Landing-Apollo-11-on-the-Moon.ipynb` | executed |
| [06_05_apollo_11_ascent](models/06_05_apollo_11_ascent.py) | Time-optimal ascent from the Moon to a circular orbit (06.05-Launching-Apollo-11-from-the-Moon). | `notebooks/06.05-Launching-Apollo-11-from-the-Moon.ipynb` | executed |
| [07_01_bootstrap](models/07_01_bootstrap.py) | Bootstrap of the reaction order, rate constant and activation energy (07.01-Parameter-Estimation-Catalytic-Reactor). | `notebooks/07.01-Parameter-Estimation-Catalytic-Reactor.ipynb` | derived |
| [07_01_parameter_estimation_catalytic_reactor](models/07_01_parameter_estimation_catalytic_reactor.py) | Least-squares fits of a rate law to reactor data (07.01-Parameter-Estimation-Catalytic-Reactor). | `notebooks/07.01-Parameter-Estimation-Catalytic-Reactor.ipynb` | executed |
| [08_03_option_pricing](models/08_03_option_pricing.py) | European call, European put and American put on a binomial tree (08.03-Binomial-Model-for-Pricing-Options). | `notebooks/08.03-Binomial-Model-for-Pricing-Options.ipynb` | executed |
| [08_04_mad_portfolio](models/08_04_mad_portfolio.py) | Portfolio with minimum mean absolute deviation (08.04-MAD-Portfolio-Optimization). | `notebooks/08.04-MAD-Portfolio-Optimization.ipynb` | executed |
| [08_05_fixed_cash_flow](models/08_05_fixed_cash_flow.py) | Smallest investment that pays a fixed amount every year (08.05-Real-Options, first model). | `notebooks/08.05-Real-Options.ipynb` | executed |
| [08_05_simplico_gold_mine](models/08_05_simplico_gold_mine.py) | Lease of the Simplico gold mine (08.05-Real-Options, three lease models). | `notebooks/08.05-Real-Options.ipynb` | executed |
| [08_05_tree_farm](models/08_05_tree_farm.py) | When to cut a growing forest with an uncertain lumber price (08.05-Real-Options, last model). | `notebooks/08.05-Real-Options.ipynb` | executed |

Files that start with `_` hold data and equations shared by several models.

## Not translated

- 01.00, 01.01, 01.02, 01.04: installation and first steps; the example in 01.02 is
  the mixed product plan of 02.01.
- 02.00, 03.00, 04.00, 05.00, 06.00, 07.00, 08.00: chapter title pages.
- 08.01, 08.02: download and plots of stock prices, no model.
- 09.01: style guide.
- Parts of translated notebooks without an optimisation model: the sequences by
  dispatching rule and their Gantt charts (04.02), the closed-loop simulation that
  uses an interpolated blending table (02.06), the Monte Carlo experiments on
  diversification (08.04) and the search with `scipy` that repeats a Pyomo result
  (06.02, 07.01).
- Exercises without a definite answer: business improvements (03.01), the
  comparison of maintenance strategies (04.04) and the recipe diagram (04.05).
- `PyomoFest/`: workshop slides and exercises, not part of the cookbook.

## License

The code is under the MIT license, as the code of the original. The copyright
notice is kept in [LICENSE](LICENSE). The text of the cookbook has its own license
(CC BY-NC-ND) and is not part of this repository.
