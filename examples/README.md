# Jaddle Examples

Short, self-contained scripts that show how to set up and solve problems with
Jaddle. They are grouped by solver:

- [`lp/`](lp/): linear programs, solved with `jaddle.jaddle_linear`; those that
  design trusses are in [`lp/truss/`](lp/truss/)
- [`mip/`](mip/): mixed-integer linear programs, solved by branch and bound
  with `jaddle.jaddle_mip`
- [`conic/`](conic/): second-order cone, semidefinite and exponential cone programs, solved with
  `jaddle.jaddle_linear` on cone-constrained variables
- [`cp/`](cp/): general convex programs, solved with `jaddle.jaddle_convex`
- [`stochastic/`](stochastic/): convex programs whose objective and
  constraints are means over a large dataset, solved from minibatches with
  `jaddle.jaddle_stochastic`

Every example is written in the "percent" cell format (`# %%` / `# %% [markdown]`).
You can run it as a plain script, or step through it cell by cell in VS Code's
Interactive Window or in Jupyter (via jupytext).

```bash
pip install -e .                  # from the repo root
python examples/lp/intro_example.py
```

## Linear programs (`lp/`)

| Example | What it shows | Extra dependencies |
|---|---|---|
| [`intro_example.py`](lp/intro_example.py) | The smallest end-to-end LP: build an `LP` from NumPy/SciPy arrays, call `jl.solve`, and read off the primal solution and objective. | — |
| [`cvxpy_transport.py`](lp/cvxpy_transport.py) | The same kind of LP written in CVXPY: a production and shipping plan with three variables (output per plant with capacity bounds, a plant × market shipment matrix, unmet demand per market), flow-balance, demand and emissions-cap constraints. Solved with `jcv.JaddleSolver` (HiGHS presolve, Jaddle, postsolve); prints the plan and reads each market's marginal cost and the implicit carbon price off the constraints' duals, checked against HiGHS. | `cvxpy` |
| [`miplib.py`](lp/miplib.py) | Load a MIPLIB instance with HiGHS, relax integrality, and solve it with `jl.solve_with_presolve`: HiGHS presolve, a Jaddle solve with feasibility polishing, crossover to a basic solution, and postsolve back to the original model. | a MIPLIB `.mps` file |
| [`battery_sizing.py`](lp/battery_sizing.py) | Batched, differentiable solves: size a battery by gradient descent, where each step solves 32 daily operating LPs at once with `jax.vmap` and differentiates their optimal costs with `jl.make_optimal_value`. The battery's price has economies of scale, so the sizing problem is not one large LP. Checks the result with a second run from a different start and plots the design's convergence and a day's schedule. | `matplotlib` |
| [`truss/truss_layout.py`](lp/truss/truss_layout.py) | The lightest truss that carries a load: one large sparse LP over every bar between the joints of a grid (260,444 possible bars on a GPU), with an exact lower bound on the weight built from the duals. Then moves the joints of a coarse grid by gradient descent, differentiating the LP's optimal value through its constraint matrix with `jl.make_optimal_value`. Checked against HiGHS; draws both trusses and writes `truss_layout.gif`, an animation of the joints moving. | `matplotlib` |
| [`truss/bridge_layout.py`](lp/truss/bridge_layout.py) | `truss_layout.py` extended to a bridge: one size per bar has to do for nine load cases (empty, full, and one truck on each cross-beam), and the steel's own weight is a load too. Shows that a bridge designed only for the empty and full cases cannot carry a single truck, with exact lower bounds on the weights. Then moves a coarse grid's joints by gradient descent, with a few warm-started epochs of `jl.make_solver` per step in place of full solves. Checked against HiGHS; draws the bridges and writes `bridge_layout.gif`, an animation of a truck crossing. | `matplotlib` |
| [`truss/twisted_truss.py`](lp/truss/twisted_truss.py) | The lightest 3D truss that carries a twist between two rings. Starts from a tube and moves the joints by gradient descent through the LP with `jl.make_optimal_value`; they settle on a ball wrapped in spirals, the shape Michell found in 1904, whose theory also gives a weight no truss can beat. Uses the symmetry to shrink the LP sixteenfold. The lightest ball folds at a nudge, so a second LP makes it carry random sideways pushes too, and a buckling calculation checks both. Checked against HiGHS; writes `twisted_truss.gif`, an animation of the tube becoming a ball. | `matplotlib` |
| [`truss/sunflower_arm.py`](lp/truss/sunflower_arm.py) | The lightest arm that joins a sideways load to a round hub. Starts from evenly spaced rings of joints and moves the rings by gradient descent through the LP with `jl.make_optimal_value`, until the bars follow two families of logarithmic spirals, as Michell showed in 1904. The same proof covers many arms on one hub, which make a sunflower. Checked against HiGHS, against a weight no truss can beat, and for buckling; writes `sunflower_arm.gif`, an animation of the arm forming and the flower filling up. | `matplotlib` |
| [`truss/roof_tree.py`](lp/truss/roof_tree.py) | A steel frame that holds up a roof from four feet, and branches like a tree. A bar in compression can buckle, which makes its weight grow with the square root of its force: a non-convex problem, solved as a sequence of LPs that are each fitted to the last design. Joints move at the same time, with a few warm-started epochs of `jl.make_solver` per step. Five load cases cover snow, half snow, wind and nudges. Checked against HiGHS, then resized for the way real steel shares a load and checked for buckling; writes `roof_tree.gif`, an animation of the tree growing. | `matplotlib` |
| [`decision_focused_routing.py`](lp/decision_focused_routing.py) | Decision-focused learning: three cables are routed across a map on forecast digging costs, and the forecast is trained on the price of the routes it leads to, not on its accuracy. `jl.make_perturbed_solution` differentiates the smoothed routes through 512 LPs per training step. Compared on 200 unseen maps with least squares, least squares on log costs and a richer forecast with mountain interactions. | `matplotlib`; a GPU is recommended |

### `intro_example.py`

Solves

```
minimise    3 x1 + 2 x2
subject to  x1 + x2 >= 4
            x1, x2 >= 0
```

Jaddle's standard form is `min cᵀx  s.t.  A_eq x = b_eq,  A_ineq x ≤ b_ineq,
l ≤ x ≤ u`, so the `≥` constraint is negated to become `-x1 - x2 ≤ -4`. The
example runs on CPU because the problem is tiny. The expected answer is
`x = (0, 4)` with objective `8`.

### `miplib.py`

The MPS files are **not** shipped with Jaddle. Download the instances you want
from the [MIPLIB website](https://miplib.zib.de/) and put the `.mps` files in
`data/pdlp_set/` at the repo root. The script reads `data/pdlp_set/<PROBLEM_NAME>.mps` (default
`stp3d`, `float64`); edit `PROBLEM_NAME` (or `PATH_TO_MPS`) at the top of the
file to change instance.

It asks for tight feasibility (`1e-8`) with a looser gap (`1e-4`), the case
feasibility polishing is built for, then crosses over to a vertex and prints
the objective and the original problem's certificate residuals. When an
instance misbehaves, `jl.lp_summary_statistics(lp)` prints its size and
coefficient ranges, which is a good first check. A GPU is strongly
recommended for these.

### `battery_sizing.py`

A site with solar panels buys a battery of some energy capacity (kWh) and
power rating (kW). Operating it for a day at least cost is an LP, and the
size appears only in that LP's upper bounds. The example minimises the
battery's daily cost plus the average optimal operating cost over 32 scenario
days, each with its own prices, demand and solar output.

The battery's cost grows as the 0.8 power of its size. With a cost
proportional to size the whole problem would be a single LP (the size as two
extra variables beside every scenario's operating problem), and solving that
directly takes well under a second, far quicker than the approach here.
Economies of scale make the cost concave, so no such LP exists and the
decomposition is needed.

The gradient of an LP's optimal value with respect to a bound is the reduced
cost there, so `jax.grad` of the batched `jl.make_optimal_value` gives the
design's gradient without differentiating through the solver. Forty Adam steps
bring the daily cost from $6.02 with no battery to $3.83. The problem is not
convex, so the example repeats the run from an oversized battery: the two
runs agree within 0.03% in cost (14.3 kWh against 14.6 kWh; the cost is flat
near the optimum). It takes about 50 seconds on a CPU.

### `truss/truss_layout.py`

A bracket is fixed to a wall on its left and carries a load on its right. Each
possible bar has a tension `t` or a compression `s`, and needs material in
proportion to its length times its force:

```
minimise    Σ lengthᵢ (tᵢ + sᵢ)
subject to  B (t − s) = −load     (forces balance at every free joint)
            t, s ≥ 0
```

The solver's answer is only accurate to its tolerance, so the example turns it
into exact bounds. A least-squares correction makes the forces balance, which
gives a truss that carries the load. The duals are a small movement of the
joints, and dividing them by the largest strain they cause gives a weight that
no truss on the grid can beat.

| | Joints | Possible bars | Weight | Lower bound |
|---|---|---|---|---|
| Fine grid (GPU) | 925 | 260,444 | 9.0177 | 9.0177 |
| Fine grid (CPU) | 425 | 55,008 | 9.0297 | 9.0297 |
| Coarse grid | 35 | 585 | 9.3000 | |
| Coarse grid, joints moved | 35 | 585 | 9.123 | 9.123 |

Each bound holds for the joints in its own row. The weight is not convex in
the joints' positions, so the moved joints are a good layout, not a provably
best one. They end within 1.2% of the fine grid's weight, with a much simpler
truss.

Moving a joint changes the lengths and directions of its bars, and so the LP's
costs and matrix. The derivative of the optimal value with respect to a matrix
entry is the row's dual times the column's primal, so each of the 101 gradient
evaluations needs one LP solve. The script takes about 30 seconds on an RTX
5070 Ti laptop GPU, and about the same on a CPU with its smaller grid. The
first run on a GPU takes longer, because JAX has to compile.

### `truss/bridge_layout.py`

One side of an 80 m steel bridge, pinned at one end and on a roller at the other.
The road hangs from it at seven cross-beams. Each bar has one size, and its own
tension `t_k` and compression `s_k` in each load case `k`:

```
minimise    Σ steel · lengthᵢ · sizeᵢ
subject to  B (t_k − s_k) + W size = −load_k     (forces balance, own weight included)
            t_k + (5/3) s_k ≤ size               (steel is weaker in compression here)
            size, t_k, s_k ≥ 0
```

A truck between two cross-beams is a mixture of the two load cases beside it, so
covering the truck at each cross-beam covers it everywhere. On a GPU:

| Designed for | Joints | Possible bars | Weight | Lower bound | Carries one truck |
|---|---|---|---|---|---|
| Empty and full only | 85 | 2,196 | 25.92 t | 25.92 t | no, 0.3% of it |
| Every case | 85 | 2,196 | 26.04 t | 26.04 t | yes |
| Every case, coarse grid | 27 | 323 | 27.06 t | 27.06 t | yes |
| Every case, coarse grid, joints moved | 27 | 323 | 25.87 t | 25.87 t | yes |

The first bridge stands under a truck on every cross-beam, but not under one truck
alone: outside the middle 20 m it can carry almost nothing. Making it safe takes
0.45% more steel. (On the CPU's smaller grid the first bridge carries 40% of a
truck, and making it safe takes 0.64% more steel.)

Moving the joints of the coarse grid makes it lighter than any bridge on the fine
grid can be, with a third of the joints. Each step runs only ten epochs from the
last step's solution, and the final joints are solved properly at the end. The
weight is not convex in the joints' positions and GPU runs are not repeatable to
the last digit, so the final weight varies a little, between 25.8 and 25.9 t.

This is a sketch of a layout and not a finished design: it is flat, and leaves out
wind, fatigue, connections and the buckling of whole parts of the bridge. A
uniformly lower strength in compression stands in for the buckling of single bars.

The script takes about 20 seconds on an RTX 5070 Ti laptop GPU, and about 40 on a
CPU, where the fixed grid is smaller. The first run takes longer, because JAX has
to compile.

### `truss/twisted_truss.py`

One ring of joints is held and another, 4.6 radii above it, is twisted. The LP is
that of `truss_layout.py`, in 3D. The best truss can have the symmetry of the
load, so one force for each set of sixteen rotated bars is enough.

| | Weight | Lower bound for these joints | Ways to fold freely | Buckles at |
|---|---|---|---|---|
| Tube | 10.094 | 10.094 | | |
| Rings moved | 6.446 | 6.446 | 128 | 0 × the twist |
| Rings moved, safe from nudges | 6.95 | 6.93 | 0 | 4.9 × the twist |
| Any truss at all (Michell) | | 6.281 | | |

The descent is told nothing about balls, but every joint ends within 0.02 of a
sphere of radius 2.51. The last row holds for trusses with any number of joints in
any places: Michell's movement of space strains no line by more than 1, which the
script checks on a million random lines.

The lightest truss balances the twist and nothing else. To make it stable, each
compressed bar also pushes its joints in random directions with 2% of its force,
which keeps the problem an LP and adds 8% to the weight. The bound in that row is
for the same joints, bars and pushes. With three other sets of random pushes it
also had no way to fold, and buckled at 2 to 3 times the twist. The check assumes
steel, 1000 times stiffer than it is strong. It covers the truss as a whole and
not single bars that bow between their joints.

The script takes about 15 seconds on an RTX 5070 Ti laptop GPU, and about 40 on a
CPU. The first run takes longer, because JAX has to compile.

### `truss/sunflower_arm.py`

A hub of radius 1 holds an arm whose tip, 8 from the centre, is pushed sideways. The
LP is that of `truss_layout.py`, with 36 joints on each of 13 rings:

| | Possible bars | Weight | Lower bound for these joints and bars |
|---|---|---|---|
| Even rings | 15,228 | 34.223 | 34.223 |
| Rings moved | 15,228 | 33.444 | 33.444 |
| Any truss at all (Michell) | | | 33.271 |

The rings move with only the 1,728 shortest bars allowed, so that none is passed
over. With those bars the arm's weight falls from 40.31 to 33.444, and the longer
bars then make it no lighter. Each ring ends 1.18 to 1.19 times as large as the one
inside it. Spirals at 45 degrees to the spokes need 1.191.

Michell's movement of the plane proves the last row for trusses with any number of
joints in any places. It covers every load around the hub at once, so 18 arms on one
hub, which share their joints, are within 0.5% of the best truss for all 18 loads.

Unlike the lightest ball in `twisted_truss.py`, the arm has no way to fold freely, and
buckles in its own plane at 11 times the load, whichever way it is pushed. The check
assumes steel, 1000 times stiffer than it is strong. It does not cover single bars
that bow between their joints, or a flat arm that topples sideways.

The script takes about 20 seconds on an RTX 5070 Ti laptop GPU, and about 30 on a
CPU. The first run takes longer, because JAX has to compile.

### `truss/roof_tree.py`

An 8 m by 8 m roof stands 6 m up on four feet, 1.2 m apart. The other truss examples
charge for each bar's length times its force. Here a bar in compression also needs
steel against buckling, in proportion to its length squared and the square root of
its force. One strut then costs much less than several that share its load, so loads
gather into twigs, branches and trunks on the way down.

A square root is not linear, so each LP replaces it by its tangent at the last design,
which is never below it. Each step solves that LP for five epochs from the last
solution, and moves the joints along the gradient of the true weight. The problem is
not convex, so the tree is a good design and not a provably best one.

| | On paper | With steel against buckling | In real steel |
|---|---|---|---|
| An LP that ignores buckling | 89 kg | 369 kg | 437 to 478 kg |
| **The tree** | | 287 kg | **390 kg** |

The last column is the fair comparison. An LP may share a load between bars in any way
that balances, but in a real frame each bar's share depends on its stiffness. So a last
pass works out those forces and resizes every bar until none is overloaded in any load
case, with none thinner than a 3 mm wire. It also takes out bars that cost more than
they help, as long as the frame stays firm. The tree then buckles as a whole at no less
than 10 times its loads. The other truss examples leave this pass out.

Many frames are equally light for the LP that ignores buckling, and the solver finds a
different one in each run, so its weight in real steel varies. The tree's did not in
five runs.

The load cases are full snow, snow on one half, wind, and full snow with every joint
pushed in a random direction, and in the opposite one, by 2% of its bars' forces. The
pushes keep the frame braced. They come from the last design: when an LP could choose
the forces that set them, it chose forces whose pushes cancelled.

This is a sketch of a layout. It leaves out the frame's own weight, connections and the
roof's own stiffness. The script takes about 45 seconds on an RTX 5070 Ti laptop GPU,
and about the same on a CPU. The first run takes longer, because JAX has to compile.

### `decision_focused_routing.py`

Three backup cables cross a region from west to east, and no two may share a
cell. The routes are a flow LP whose costs, the digging cost of each cell, have
to be forecast from survey data: whether the cell is mountain, how hard the
ground is and how thick the vegetation is. Hard ground is cheap to dig on the
plains and very expensive in the mountains.

A linear forecast has one weight for hardness, so it cannot say both. Least
squares fits the mountains, where the large costs are, and steers the cables
away from hard ground everywhere. Training on the price of the routes flips
that weight's sign, because the cables stay on the plains.

On 200 unseen maps, on a GPU, with the extra price relative to routes planned
on the true costs (± one standard error):

| Forecast | Forecast error (RMSE) | Extra price |
|---|---|---|
| Least squares | 3.13 | 41.1% ± 0.9% |
| Least squares on log costs | 3.48 | 19.1% ± 1.2% |
| **Trained on decisions** | **3.45** | **14.5% ± 1.2%** |
| Least squares, mountain interactions | 1.68 | 6.4% ± 0.4% |
| Trained on decisions, mountain interactions | 2.38 | 4.5% ± 0.2% |

The maps are synthetic, and made to show the effect. With two other random
seeds, training on decisions saves 22% and 28% against least squares, and 2–3%
against least squares on log costs.

The forecasts with mountain interactions have a second weight per feature for
the mountains, and beat the others however they are trained. Training them on
decisions saves another 2% with each of the three seeds. Training on decisions
helps most when a forecast cannot describe the costs well; a better forecast,
when there is one, is worth more.

It takes about 35 seconds on an RTX 5070 Ti laptop GPU, longer the first time.
On a CPU the example uses a quarter of the samples and more smoothing, and
takes about 6½ minutes. The gradients are noisier, and training on decisions
then does less well: 17.8% for the simple forecast, and 6.7% with mountain
interactions, no better than least squares.

## Mixed-integer programs (`mip/`)

| Example | What it shows | Extra dependencies |
|---|---|---|
| [`facility_location.py`](mip/facility_location.py) | Capacitated facility location: binary site openings and continuous shipments, built as a `jm.MIP` from NumPy/SciPy arrays and solved with `jm.solve`. Prints the progress log, the sites opened and their loads, and checks the cost against HiGHS through `jm.to_highs`. | — |
| [`cvxpy_facility_location.py`](mip/cvxpy_facility_location.py) | The same facility-location model written in CVXPY, with `boolean=True` openings, solved with `jcv.JaddleSolver` (which hands mixed-integer LPs to `jm.solve`) and checked against CVXPY's HiGHS interface. | `cvxpy` |
| [`secret_santa.py`](mip/secret_santa.py) | A Christmas Secret Santa draw for twelve friends in four households: an assignment MIP with no self, same-household or last-year pairs, maximising a "fun score". Miller–Tucker–Zemlin constraints force the draw into one loop through everyone, not several small ones. Built as a `jm.MIP`, solved with `jm.solve`, printed as a gift chain and checked against HiGHS. | — |
| [`cvxpy_drone_swarm.py`](mip/cvxpy_drone_swarm.py) | Mixed-integer trajectory planning (Richards & How, 2002), written in CVXPY: four drones swap sides of a room through a doorway in a wall, with thrust and speed limits, minimising fuel. Avoiding the wall and each other are "or" constraints, modelled with big-M `boolean=True` variables, and the search decides who goes through the door when and on which side. Each pair of drones is solved alone first, and its bound becomes a fuel floor that lifts the swarm's weak big-M bound. Solved with `jcv.JaddleSolver` under a time limit (`max_seconds`, passed on to `jm.solve`). Checks the continuous flight against the real geometry and writes `drone_swarm.gif`. | `cvxpy`, `matplotlib` |

### `cvxpy_drone_swarm.py`

Each drone is a double integrator on a time grid of 8 steps of 1.5 s. To keep
the model small, every position gets bounds from how far the drone can get
from its start and goal in the time available. Binaries are only created
where those bounds leave a choice open, and each big-M comes from them. A
drone that is clear of a wall at both ends of a step, on the same side, is
clear along the straight line between them. The real path bends away from
that line by at most `u_max dt² / 8`, so the walls are grown by that margin
as well as the drone's radius. The script samples the flight finely
afterwards and asserts it never touches a wall or another drone.

Big-M relaxations are weak: with fractional binaries a drone can fly
straight through another, so the swarm's LP bound ignores the cost of
avoiding each other. To recover that cost, the script first solves each
pair of drones on its own (6 small MIPs of about 70 binaries). Each pair's
proven bound becomes a row `fuel_i + fuel_j >= floor_ij` of the swarm's
model. On this scene, in 60 s, the floors cut HiGHS's gap from about 30% to
2.5%, and Jaddle's from 37% to 15%. The script then flies the best plan
found within the time limit and prints the remaining gap: no plan uses less
fuel than the bound.

Branch and bound on a MIPLIB instance, compared with HiGHS's branch and cut,
is a benchmark now:
[`benchmarks/benchmark_mip.py`](../benchmarks/benchmark_mip.py).

## Conic programs (`conic/`)

| Example | What it shows | Extra dependencies |
|---|---|---|
| [`cvxpy_portfolio.py`](conic/cvxpy_portfolio.py) | A second-order cone program in CVXPY: long-only portfolio weights for 500 assets that maximise expected return under a volatility limit, with risk from a factor model. Solved with `jcv.JaddleConicSolver`; sweeps the limit to trace the efficient frontier, warm-starting each solve, and reads the frontier's slope off the risk limit's dual. Checked against Clarabel. | `cvxpy` |
| [`cvxpy_kelly.py`](conic/cvxpy_kelly.py) | An exponential cone program in CVXPY: a log-optimal (Kelly) portfolio of 20 assets over 1000 return scenarios, one exponential cone per `log`. Solved with `jcv.JaddleConicSolver` for a sweep of per-asset weight caps (later solves reuse the compiled program), printing the growth rate, concentration and the cap's shadow price. Checked against Clarabel. | `cvxpy` |
| [`cvxpy_maxcut.py`](conic/cvxpy_maxcut.py) | A semidefinite program in CVXPY: the Goemans–Williamson relaxation of Max-Cut on a random 30-node graph, solved with `jcv.JaddleConicSolver` (a PSD projection each step) and rounded to a cut with random hyperplanes. Checks the bound against SCS and against the dual certificate. | `cvxpy` |
| [`few_xrays.py`](conic/few_xrays.py) | A CT scan from very few X-rays, and what it can prove. Finds the simplest picture that agrees with the X-rays (the least total variation), then the faintest and brightest that a spot could be in all the pictures that agree, and the simplest picture with no spot. The duals prove that no picture is outside these limits. Second-order cone programs written directly with `jl.Cones`, without CVXPY: one cone for the noise and one for each of 16,384 pixels. Writes `few_xrays.gif`, an animation of the pictures and the limits as X-rays are added. | `matplotlib`; a GPU is recommended |

### `few_xrays.py`

A picture agrees if it fits the X-rays up to the noise, has pixels between 0 and 1, and
has a total variation within a budget, 2% above a healthy head's. The spot is brighter
than the brain around it by 0.1. On a grid of 128 x 128 pixels:

| X-rays | Contrast in the simplest picture | Proven limits | Simplest picture without a spot | Proven? |
|---|---|---|---|---|
| 8 | 0.015 | -0.521 to 0.867 | fits | no |
| 12 | 0.095 | -0.129 to 0.322 | fits | no |
| 16 | 0.096 | -0.016 to 0.201 | over the budget | yes |
| 24 | 0.099 | 0.054 to 0.147 | over the budget | yes |

With 8 X-rays the simplest picture misses the spot. With 12 it shows it almost perfectly,
but a picture without it agrees with the same X-rays. With 16 there is no such picture:
the duals prove that one would need a variation of at least 719, and the budget is 670.
For a healthy head, 24 X-rays prove that there is no such spot.

With 16 X-rays the limits on the contrast still include zero, because the contrast is a
mean: a blob with a ring around it can have a mean contrast of zero without being flat.

Any duals give a valid limit, so the proofs do not depend on the solver's tolerance. They
do depend on the budget, and on the noise staying within its allowance, which it does in
about 399 scans of 400. The X-rays are also made from the pixels themselves. A real head
is not made of pixels, and the allowance would have to cover that error too, which makes
the limits wider.

The script takes about 1½ minutes on an RTX 5070 Ti laptop GPU. On a CPU it uses 48 x 48
pixels and only 8 and 24 X-rays, and takes about a minute.

## Convex programs (`cp/`)

A convex program is defined by a `JaddleCP`: a JAX-traceable objective, a
function returning equality residuals (`= 0`), a function returning inequality
residuals (`≤ 0`), and box bounds. Jaddle differentiates them automatically.

| Example | What it shows | Extra dependencies |
|---|---|---|
| [`isotonic_regression.py`](cp/isotonic_regression.py) | Fit a non-decreasing sequence to noisy cubic data: a least-squares objective with `n-1` ordering inequalities `y[i] - y[i+1] ≤ 0` and box bounds `[-1, 1]`. Plots the fit and prints the maximum constraint violation. | `matplotlib` |
| [`linear_regression.py`](cp/linear_regression.py) | Non-linear regression with Random Fourier Features: mean-squared error over RBF features, subject to a nonlinear norm-ball constraint `‖w‖² ≤ 200`, with unbounded variables. Plots predictions against the data. | `matplotlib`, `scikit-learn` |
| [`lasso_regression.py`](cp/lasso_regression.py) | Sparse regression with an L1 penalty, split into positive and negative parts so the problem is smooth with bound constraints. Checks the fit against scikit-learn, solves the whole regularization path with one `vmap`-ed `jc.make_solver`, then tunes `alpha` by gradient descent on the validation loss, differentiating the solution with `jc.make_solution`. Finishes with one penalty per feature (50 hyperparameters), which brings the test loss to the noise floor. | `matplotlib`, `scikit-learn` |
| [`fair_logistic_regression.py`](cp/fair_logistic_regression.py) | Logistic regression on historically biased lending data, with a demographic-parity constraint (Zafar et al., 2017) on the covariance between group and score. Shows that leaving the group attribute out does not remove the bias, traces the fairness/accuracy trade-off in one `vmap`-ed solve over the constraint bound, and plots the price of fairness from the constraint's duals. | `matplotlib` |
| [`cvxpy_lasso.py`](cp/cvxpy_lasso.py) | The same sparse-regression data modelled in CVXPY: the lasso solved through `jcv.JaddleSolver` (CVXPY's QP form, solved by `jc.quadratic_program`), and L1-penalised logistic regression through `jcv.solve`, which compiles the expression tree into a smooth `JaddleCP`. Both are checked against Clarabel, and the compiled problem's size is compared with CVXPY's exponential-cone form. | `cvxpy` |
| [`cvxpy_channel_capacity.py`](cp/cvxpy_channel_capacity.py) | CVXPY's channel capacity example (Boyd & Vandenberghe, ex. 4.57): the mutual information `c @ x + Σ entr(P x) / log 2` maximised over input distributions on the simplex, solved with `jcv.solve`, which keeps `entr` smooth instead of using exponential cones. Recovers `1 − H₂(0.25)` for a binary symmetric channel, then checks a random 8 × 6 channel against Blahut–Arimoto and Clarabel, and reads the optimality conditions (equal divergences on the used inputs, the dual of `sum(x) == 1`) off the solution. | `cvxpy` |
| [`cvxpy_robust_kalman.py`](cp/cvxpy_robust_kalman.py) | CVXPY's robust Kalman filtering example: smoothing a 1000-step trajectory of a damped vehicle from position measurements, a fifth of them outliers. The least-squares (Kalman) smoother is a QP and goes through `jcv.JaddleSolver`; the robust one, with `huber(norm(v[t]))` on the measurement noise, is compiled by `jcv.solve` into a smooth `JaddleCP` instead of second-order cones. Both are checked against Clarabel, and the plot shows the outliers pulling the least-squares estimate off the true path while the robust one stays on it. | `cvxpy`, `matplotlib` |
| [`mpc_fleet.py`](cp/mpc_fleet.py) | Model predictive control of a fleet of 1000 oscillating-mass systems (Wang & Boyd's benchmark), 30 closed-loop steps. Each step is 1000 small QPs (105 variables, soft position limits) that share their matrices. `jc.make_qp_solver` scales the matrices once, and one `vmap`-ed solve handles the whole fleet, warm-started from the shifted previous plans. Benchmarked against warm-started SCS looping over the fleet, with a reference check of both solvers' accuracy and a sweep of time per QP from 1 to 10,000 systems on the GPU and the CPU. Writes `mpc_fleet.gif`, an animation of four systems' masses and actuators beside the whole fleet's positions. | `scs` (installed with `cvxpy`), `matplotlib` |
| [`rag_reranker.py`](cp/rag_reranker.py) | A hybrid retrieval stack for SciFact: BM25 and dense embeddings (bge-small via `fastembed`, computed once and cached) merged by reciprocal rank fusion, then a linear ranking SVM that reranks the top 100 over 17 features per (query, document), including a cross-fitted learned term-weight score. Each regularisation path is one `vmap`-ed `jc.make_qp_solver` call, checked against Clarabel, with bootstrap intervals on the gains. A keyword-only reranker on the same candidates shows what the embeddings add. | `rag_examples` extra, the dataset download, and a ~130 MB model download |
| [`kernel_svm.py`](cp/kernel_svm.py) | Train an RBF-kernel support vector machine on two interleaved half-moons. The SVM dual is a quadratic program, solved with `jc.quadratic_program`; the intercept is read off the equality constraint's dual. Plots the decision boundary, margins and support vectors. | `matplotlib` |
| [`monitor_network_design.py`](cp/monitor_network_design.py) | Optimal experimental design on open data: which of 470 candidate EPA PM2.5 sites to monitor so that the daily PM2.5 at 235 held-out target sites is predicted best. A 20-factor model is fitted to 2023 data. The relaxed I-optimal design (one budget row, box bounds) is solved with `jc.solve`, rounded, and improved by Woodbury-updated exchanges, and the relaxation's optimum certifies the result. The chosen networks are checked on 2024 against random, evenly spread, greedy and D-optimal ones. A `vmap`-ed `jc.make_solver` sweeps 16 budgets, and the dual of the budget row gives the marginal value of a monitor. One `jax.grad` of `jc.make_optimal_value` gives the derivatives with respect to the budget and all 705 noise variances. | `matplotlib`, and a ~20 MB download of EPA data |
| [`crowd_least_action.py`](cp/crowd/crowd_least_action.py) | Lagrangian mechanics as a convex program: a crowd moves through two gaps in a wall, and fills a solid heart through an opening at its top, with the least action (Benamou & Brenier's dynamic optimal transport), with and without gravity and with a limit on its density. 385,024 variables, solved coarse to fine with `jc.solve`. The duals give a lower bound that no plan on the grid can beat, everyone's velocity, and the pressure in the queues. Writes `crowd_least_action.gif`, an animation of two plans side by side. | `matplotlib`, and a GPU |
| [`crowd_least_action_3d.py`](cp/crowd/crowd_least_action_3d.py) | The same crowd in a room with depth: 32 x 32 x 32 cells and 16 steps, or 2,015,232 variables, with and without gravity. Writes `crowd_least_action_3d.html`, a page to open in a browser, where you can rotate, zoom and scrub through the animation. It is made from [`crowd_least_action_3d_viewer.html`](cp/crowd/crowd_least_action_3d_viewer.html), which uses plain WebGL and no libraries. The duals put both plans within 0.02% of the best on their grid. Takes 3 to 4 minutes on an RTX 5070 Ti laptop GPU. | A GPU |
| [`stadium_entry.py`](cp/stadium/stadium_entry.py) | The last 10,000 people enter a stadium: they arrive over a pedestrian bridge across a river and from two car parks, queue at the turnstiles of the gate on their ticket and find a seat. Minimises the time until they sit, with one crowd per kind of ticket in a shared space, and a walking speed that falls as it gets denser (nonlinear convex constraints). 543,360 variables with four kinds of ticket, solved in stages with `jc.solve`. Compares any gate, the gate on the ticket, and turnstiles shared out like the tickets. The duals bound how far each plan is from the best, and say what one more turnstile at each gate is worth. Writes `stadium_entry.gif`, an animation of the three plans, and `stadium_entry.png`. | `matplotlib`, and a GPU |
| [`stadium_agents.py`](cp/stadium/stadium_agents.py) | The same stadium with 10,000 separate people who decide for themselves, to compare with the plan of `stadium_entry.py`. An agent-based simulation in NumPy and SciPy that does not use Jaddle. Writes `stadium_agents.gif` and `stadium_agents.png`. | `matplotlib` |

### `rag_reranker.py`

The reranker's QP, with `D`'s rows the feature differences `x⁺ₜ − x⁻ₜ` of the
`T` training triplets:

```
minimise    ½‖v‖² + (C/T)·Σ ξ_t
subject to  D v + ξ ≥ 1,   ξ ≥ 0
```

SciFact test nDCG@10:

| | nDCG@10 |
|---|---|
| BM25 | 0.681 |
| Learned term weights | 0.708 |
| Dense (bge-small) | 0.720 |
| RRF of BM25 and dense | 0.731 |
| Keyword reranker (14 features) | 0.724 |
| **Hybrid reranker (17 features)** | **0.770** |

The hybrid reranker beats RRF by +0.040 (95% interval [+0.021, +0.060]) and
the keyword reranker by +0.046 ([+0.023, +0.071]). Each 11-QP path solves in
about 3 s on an RTX 5070 Ti laptop GPU. Embedding SciFact takes about
4 minutes on the CPU the first time, and the run then takes about 35 s.

### `monitor_network_design.py`

Each site's daily `log(1 + PM2.5)` follows a probabilistic-PCA factor model,
`y = μ + W f + ε`. A random third of the 705 well-covered sites are targets,
whose PM2.5 we want to predict, and the rest are candidate monitor sites. A
network `z` gives the factors a posterior precision
`P(z) = I + Σ zᵢ wᵢwᵢᵀ/dᵢ`. The I-optimal criterion `φ(z) = tr(C P(z)⁻¹) / tr(C)`,
with `C = W_Tᵀ W_T` over the targets, is the share of the targets' regional
variance left unexplained. With `0 ≤ z ≤ 1` on candidates, `z = 0` on
targets and `Σz = k`, it is a convex `JaddleCP`, and `P(z) ⪰ I` keeps every
iterate in its domain.

At `k = 50`, with prediction errors measured at the targets:

| Network | φ (2023 model) | 2024 RMSE, µg/m³ |
|---|---|---|
| No monitors (target averages) | 1.000 | 5.21 |
| Random (mean of 20) | 0.139 | 4.04 |
| Spread out (farthest-point) | 0.126 | 4.16 |
| Greedy | 0.067 | 3.70 |
| D-optimal, exchanged | 0.069 | 3.69 |
| **I-optimal, exchanged** | **0.066** | **3.71** |
| Relaxation (lower bound) | 0.066 | |

The relaxation's bound puts the I-optimal network within 1.3% of the best of
the ~10⁶⁸ possible 50-site networks, under the model. The designed networks
are about equal on 2024, and 8% better than random ones. Across the budget
sweep, about 35 designed monitors predict the targets as well as 150 random
ones. The bound is within 5% from about 24 monitors up, but loose (up to 45%)
below the model's 20 factors. The marginal value of a monitor falls roughly
as `k^-1.7`. The run takes under 2 minutes on an RTX 5070 Ti laptop GPU and
about 3½ on the CPU, most of it in the 16-budget sweep.

### `crowd_least_action.py`

With density `ρ`, flow `m = ρv` and gravity `g`, the action is convex and the
conservation of people is linear:

```
minimise    ∫∫ |m|² / (2ρ) − g y ρ
subject to  ∂ρ/∂t + div m = 0,   0 ≤ ρ ≤ 1
```

The room is 1 wide, the move takes a time of 1, and the crowd starts at a density of
1, so nobody may ever stand closer than at the start. On a grid of 64 x 64 cells and
32 steps:

| Gravity | Action per person | Above the best plan, at most | Take the upper gap |
|---|---|---|---|
| 0 | 0.4147 | 0.01% | 67% |
| 2 | -0.7479 | 0.01% | 92% |

Without gravity the crowd flows round the obstacles. With it, most of the crowd flies
through the upper gap in an arc and drops into the heart. The heart's wall has no
thickness: the flow is zero on every face between a cell inside it and a cell outside,
except in the opening.

The third column is a share of the kinetic energy, and comes from the duals: any
potential proves a lower bound on the action of every plan on the grid. It says nothing
about the error of the grid itself, which is larger: from 32 x 32 cells to 64 x 64, both
actions still fall by about 0.04. In an empty room with gravity, where everyone flies
like a thrown ball and the exact answer is -1.0417, a 32 x 32 grid gives -1.0451.

The density limit's dual is the pressure in the queues. With gravity, it predicts that
a limit 2% higher saves 0.00177, and solving again saves 0.00175.

A thin crowd of density 0.005 fills the room, so that the energy never divides by
zero. A much thinner one makes the solver a lot slower.

The dots in the animation are traced through the plan afterwards, and drift by up to
a few cells. The 8 to 10% that never arrive are left out, and the rest are moved to evenly
spaced places once they are inside the heart. Half of them move by 0.017 or less.

The script takes about a minute on an RTX 5070 Ti laptop GPU. It is not meant for a
CPU.

### `stadium_entry.py`

Each kind of ticket `k` has a density `ρₖ`, a flow `mₖ` and arrivals `aₖ`. With their total
density `ρ`, walking speed `v` and jam density `J`:

```
minimise    ∫∫ ρ outside the stands
subject to  ∂ρₖ/∂t + div mₖ = aₖ,   |mₖ| ≤ v ρₖ
            Σ |mₖ| ≤ v ρ (1 − ρ/J),   0 ≤ ρ ≤ limit
            inward flow through a gate ≤ its turnstiles' rate, and only with its ticket
```

The most that can flow is concave in the density, so the limit on the sum is a convex
constraint. It makes crowds that cross slow each other down. It does not tie their speeds
together, so one crowd can walk past another that stands still.

A turnstile passes 660 people an hour and a walkway at most 82 per metre and minute, the
limits in the Guide to Safety at Sports Grounds (6th edition). The venue and the crowd
are made up. The tickets are 20% each for the West and East gates and 30% each for South
and North, whichever way people come. With 80 turnstiles, on cells of 8 m and 30 steps:

| Plan | Mean time from arrival to seat | Late for the kick-off | Above the best plan, at most | One more turnstile saves, per person: West, East, South, North |
|---|---|---|---|---|
| Any gate, 20 turnstiles each | 3.36 min | 0 | 0.2% | 4.1, 4.1, 3.5, 3.5 s |
| By ticket, 20 turnstiles each | 4.33 min | 439 | 0.4% | 1.2, 0.8, 4.7, 4.3 s |
| By ticket, 16, 16, 24 and 24 | 4.03 min | 0 | 0.5% | 3.1, 2.1, 3.7, 3.3 s |

Tickets cost 58 s per person, and 439 people miss the kick-off, as 3,000 people are too
many for 20 turnstiles in the time. Sharing the turnstiles out like the tickets gets
everyone in, and wins back 18 s.

The river is closed cells, and the bridge a strip of open ones, 8 m wide. The speed limit
alone caps it at 656 people a minute. Up to 639 cross, so it is only just wide enough.

With 20 turnstiles at each gate and tickets, the duals predict that two more at the South
gate save 9.4 s per person, and solving again saves 9.2 s.

The length of a flow has a kink at zero, which the example rounds off. The rounding has
to be very small: it lets thin crowds walk too fast, and the plan then spreads people out
to use that. With 2% of the walking speed, 38% of the walking was too fast, and the mean
time by ticket came out at 3.2 minutes instead of 4.3. The duals do not notice, as they
bound the program with the rounding in it. So the example solves in stages, down to 0.1%,
and prints how much of the walking is above the limit: at most 3.4% in the final plans.

Where people wait makes no difference to the time, so a small extra cost, 3% for each
100 m to their nearest gate, makes them queue there. The bounds are for the cost with
this extra in it, on the grid.

This is the best that a perfectly coordinated crowd could do, not a forecast. Once
inside, anyone may take any seat. Do not use it to assess safety or evacuation.

The script takes about 6 minutes on an RTX 5070 Ti laptop GPU that is running hot. It is
not meant for a CPU. Cells of 4 m and 60 steps give a sharper picture, but take far longer.

### `stadium_agents.py`

The plan of `stadium_entry.py` says what a perfectly coordinated crowd could do. Here each
person walks the quickest way they can see, picks a turnstile, keeps some space and steps
around slower people (a collision-free speed model). The venue, tickets, arrivals, mean
walking speed and mean turnstile rate are the same. The spacing is tuned so that a packed
bridge passes as many people as in the plan: 659 a minute, against 656. Means of 5 runs:

| Case | The best plan | People who decide for themselves |
|---|---|---|
| Any gate, people take the nearest | 3.36 min, 0 late | 6.85 min, 3,977 late |
| Any gate, people know the queues | 3.36 min, 0 late | 3.73 min, 3 late |
| By ticket, 20 turnstiles each | 4.33 min, 439 late | 4.65 min, 574 late |
| By ticket, 16, 16, 24 and 24 | 4.03 min, 0 late | 4.34 min, 1 late |

The plan and the simulation agree about the design: moving the turnstiles saves about
18 s per person in both. Without tickets or information, half the turnstiles stand idle.

The rules are simple and not fitted to real crowds. With time steps half as long, one run
of the last case gave 4.33 minutes instead of 4.35. The 22 runs take about 4 minutes on
6 cores of a laptop.

The first two examples use `jc.solve(cp)` with its default settings, so they
are a good starting template: replace the objective and constraint functions
with your own. `kernel_svm.py` is the template for a problem you can write
down as matrices.

## Stochastic convex programs (`stochastic/`)

A `JaddleCPStochastic` describes a convex program whose objective and
constraints are means over data: each term is a function of the variables and
one example, plus the data, and optional deterministic parts. `js.solve`
estimates the Lagrangian's gradient from a minibatch each iteration (with SVRG
variance reduction by default), and tests convergence on the full problem.

| Example | What it shows | Extra dependencies |
|---|---|---|
| [`fair_logistic_regression.py`](stochastic/fair_logistic_regression.py) | The fairness-constrained logistic regression of `cp/`, on 200,000 applicants with 1,000 features each (1.6 GB in float64). Writes the log-loss and the covariance constraint per applicant, solves with and without the constraint from batches of 1,280, and checks the model and the price of fairness against `jc.solve` on `full_cp()`. On an RTX 5070 Ti laptop GPU each stochastic solve takes 2–7 s, compilation included, against about 22 s for `jc.solve`. On a CPU the stochastic solves take about 10 s each and `jc.solve` about 2½ minutes. | a GPU (recommended) |
| [`risk_constrained_kelly.py`](stochastic/risk_constrained_kelly.py) | Risk-constrained Kelly betting (Busseti, Ryu & Boyd, 2016) over 2,000,000 return scenarios with rare market crashes: maximise the mean log return of 100 assets plus cash, subject to a mean power-utility constraint that bounds the chance of ever losing 10% by 10%. Both terms are written per scenario, and log and power are patched below a wealth floor so early iterates stay in their domain. Full Kelly breaks the limit on a fresh test set; the constrained portfolio holds it. Five fits to 1,000 scenarios each meet the limit in sample but all break it out of sample, which is why millions of scenarios matter. Checks the growth rate and the risk limit's dual against `jc.solve` on `full_cp()`. On a CPU the stochastic solves take about 2.5 s and 6.5 s, compilation included, against about 40 s for `jc.solve`. | — |

## Precision

`jaddle.jaddle_optimisers.configure_jax(profile)` sets JAX's precision
globally and should be called before any arrays are created. The MIPLIB
examples use `"float64"`, which real LPs generally need to reach tight
tolerances. `isotonic_regression.py` uses `"float32"`, which is enough for a
small, well-conditioned problem.

## See also

- [`benchmarks/`](../benchmarks/README.md): batch harnesses that run Jaddle over
  whole directories of MIPLIB instances and over a suite of convex problems.
