# %% [markdown]
# # Training a Forecast on the Decisions It Leads To
# Three backup power cables have to cross a region from west to east. Digging
# costs differ from cell to cell and are only known once the digging starts, so
# the routes are planned on a forecast made from survey data. The usual way to
# train that forecast is to make it accurate. But an accurate forecast is not the
# aim: cheap routes are, and a forecast can be wrong about places no cable would
# ever go.
#
# Decision-focused learning trains the forecast on the cost of the routes it
# leads to. That needs the derivative of a linear program's solution with respect
# to its costs, which is zero almost everywhere: a small change in the forecast
# usually leaves the routes alone. `jl.make_perturbed_solution` smooths it, by
# averaging the routes over many randomly perturbed forecasts (Berthet et al.,
# 2020).

# %%
import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import optax
import scipy.sparse as sp
from scipy.ndimage import gaussian_filter
from scipy.optimize import linprog

import jaddle.jaddle_linear as jl
import jaddle.jaddle_optimisers as jo

jo.configure_jax("float32")

# %% [markdown]
# ## The Maps
# The survey records three things about each cell: whether it is mountain, how
# hard the ground is, and how thick the vegetation is. On the plains, hard ground
# is cheap, because soft ground is bog. In the mountains hard ground is rock that
# must be blasted, and costs up to 35. The digging cost also varies by up to 20%
# for reasons the survey does not see.
rng = np.random.default_rng(0)
rows, columns, cables = 12, 18, 3
num_train, num_test = 80, 200


def smooth_noise(num_maps, width):
    noise = rng.normal(size=(num_maps, columns, rows))
    noise = gaussian_filter(noise, (0, width, width), mode="wrap")
    return (noise / noise.std(axis=(1, 2), keepdims=True)).reshape(num_maps, -1)


def make_maps(num_maps):
    mountain = smooth_noise(num_maps, 1.5) > 0.85
    hardness = smooth_noise(num_maps, 1.2)
    vegetation = smooth_noise(num_maps, 1.2)
    plains_cost = 1 + 2 / (1 + np.exp(2 * hardness)) + 0.5 / (1 + np.exp(-2 * vegetation))
    mountain_cost = 4 * np.exp(np.clip(hardness, -1, 2))
    cost = np.where(mountain, mountain_cost, plains_cost)
    cost = cost * rng.uniform(0.8, 1.2, cost.shape)
    return np.stack([mountain, hardness, vegetation], axis=-1), cost


train_features, train_cost = make_maps(num_train)
test_features, test_cost = make_maps(num_test)

# %% [markdown]
# ## The Routing Problem
# A cable enters at any cell of the west edge and moves one column east at a
# time, straight or diagonally. No two cables may share a cell, so that one
# accident cannot cut both. As a linear program, the cables are a flow:
#
#     minimise    sum_m cost[cell m enters] * length[m] * x[m]
#     subject to  flow into a cell - flow out of it = 0   (conservation)
#                 flow into the west edge = 3             (entry)
#                 flow into a cell <= 1                   (one cable per cell)
#                 0 <= x <= 1
#
# Conservation leaves out the east edge, where the cables end.
#
# With one cable this would be a shortest path. The limit on each cell is what
# makes the cables compete, and calls for an LP. Its vertices are whole routes,
# so there is no need for integer variables.
num_cells = rows * columns
moves = np.array(
    [
        (c * rows + r, (c + 1) * rows + r + turn, np.hypot(1, turn))
        for c in range(columns - 1)
        for r in range(rows)
        for turn in (-1, 0, 1)
        if 0 <= r + turn < rows
    ]
)
leaves = moves[:, 0].astype(int)
# The first variables are the entries on the west edge, then come the moves.
enters = np.concatenate([np.arange(rows), moves[:, 1].astype(int)])
length = np.concatenate([np.ones(rows), moves[:, 2]])
num_variables = len(enters)

# `inflow @ x` is the flow into each cell, and `outflow @ x` the flow out of it.
inflow = sp.csr_matrix(
    (np.ones(num_variables), (enters, np.arange(num_variables))),
    shape=(num_cells, num_variables),
)
outflow = sp.csr_matrix(
    (np.ones(len(moves)), (leaves, rows + np.arange(len(moves)))),
    shape=(num_cells, num_variables),
)

# The constraints, each a matrix and its right-hand side. Cells are numbered
# column by column, so the east edge is the last `rows` of them.
before_east_edge = num_cells - rows
conservation = (inflow - outflow)[:before_east_edge], np.zeros(before_east_edge)
entry = sp.csr_matrix(np.arange(num_variables) < rows, dtype=float), [cables]
one_cable_per_cell = inflow, np.ones(num_cells)

equalities = sp.vstack([conservation[0], entry[0]]).tocsc()
equality_values = np.concatenate([conservation[1], entry[1]])
limits, limit_values = one_cable_per_cell[0].tocsc(), one_cable_per_cell[1]


def routing_lp(cell_cost):
    """The LP for one map. Only the costs differ from map to map."""
    return jl.LP(
        c=cell_cost[enters] * length,
        A_eq=equalities,
        b_eq=equality_values,
        A_ineq=limits,
        b_ineq=limit_values,
        lower_bounds=np.zeros(num_variables),
        upper_bounds=np.ones(num_variables),
    )


# %% [markdown]
# ## Judging a Forecast
# A forecast is judged by its regret: plan the routes on the forecast, pay the
# true costs, and compare with the routes that knew the true costs all along.
# `jax.vmap` plans the routes of all the maps in one call.
solve_all = jax.jit(
    jax.vmap(
        jl.make_solver(
            routing_lp,
            max_epochs=400,
            primal_feasibility_tolerance=1e-4,
            dual_feasibility_tolerance=1e-4,
            dual_gap_tolerance=1e-4,
        )
    )
)


def plan(cell_costs):
    result = solve_all(jnp.asarray(cell_costs, jnp.float32))
    assert bool(result.converged.all())
    return np.asarray(result.solution.primal, dtype=float)


def price(routes, cell_costs):
    return np.sum(routes * cell_costs[:, enters] * length, axis=1)


best_routes = plan(test_cost)
best_price = price(best_routes, test_cost)
for i in range(5):  # check a few against HiGHS
    lp = routing_lp(test_cost[i])
    highs = linprog(
        lp.c, A_ub=lp.A_ineq, b_ub=lp.b_ineq, A_eq=lp.A_eq, b_eq=lp.b_eq, bounds=(0, 1)
    )
    assert abs(highs.fun - best_price[i]) < 2e-3 * highs.fun

# %% [markdown]
# ## Training for Accuracy
# The forecast is linear in the three features: a weight for each and a constant.
# Least squares gives the most accurate one. Mountain costs are large and vary a
# lot, so they decide the fit, and in the mountains hard ground is expensive.
# The forecast learns to avoid hard ground everywhere, and so sends the cables
# through the bogs.
#
# Two alternatives for comparison: least squares on the logarithm of the cost,
# which gives the mountains less say, and a richer forecast in which each
# feature has a second weight for the mountains.


def with_constant(features):
    return np.concatenate([features, np.ones(features.shape[:2] + (1,))], axis=-1)


def with_interactions(features):
    return with_constant(
        np.concatenate([features, features[..., :1] * features[..., 1:]], axis=-1)
    )


def least_squares(inputs, target):
    return np.linalg.lstsq(
        inputs.reshape(-1, inputs.shape[-1]), target.ravel(), rcond=None
    )[0]


train_inputs, test_inputs = with_constant(train_features), with_constant(test_features)
rich_train_inputs = with_interactions(train_features)
rich_test_inputs = with_interactions(test_features)
accurate_weights = least_squares(train_inputs, train_cost)
log_weights = least_squares(train_inputs, np.log(train_cost))
interaction_weights = least_squares(rich_train_inputs, train_cost)

# %% [markdown]
# ## Training for Decisions
# Start from the least-squares weights and minimise the true price of the routes
# directly. Each step takes 16 maps, and `make_perturbed_solution` solves each
# map's LP under 32 perturbed forecasts, 512 LPs in one batch. Their average is
# the smoothed plan, and how the plans vary with the perturbations gives its
# gradient. Loose tolerances are enough for these solves, since sampling noise is
# the larger error.
#
# More smoothing gives a steadier gradient, but of a problem further from the
# real one. A CPU takes several seconds over 512 LPs, so there the example
# smooths more and samples less. Its noisier gradients train worse forecasts: the
# simple one still beats least squares by far, but the richer one below does not.
steps, maps_per_step = 100, 16
sigma, num_samples = (0.5, 32) if jax.default_backend() == "gpu" else (1.0, 8)
smoothed_routes = jl.make_perturbed_solution(
    routing_lp,
    sigma=sigma,
    num_samples=num_samples,
    max_epochs=20,
    iterations_per_epoch=128,
    primal_feasibility_tolerance=1e-2,
    dual_feasibility_tolerance=1e-2,
    dual_gap_tolerance=1e-2,
)


def smoothed_price(weights, inputs, move_cost, key):
    keys = jax.random.split(key, len(inputs))
    routes = jax.vmap(smoothed_routes)(inputs @ weights, keys)
    return jnp.mean(jnp.sum(routes * move_cost, axis=1))


price_and_gradient = jax.jit(jax.value_and_grad(smoothed_price))
move_cost = jnp.asarray(train_cost[:, enters] * length, jnp.float32)


def train_on_decisions(inputs, start):
    """The weights at every step, from `start` on."""
    inputs = jnp.asarray(inputs, jnp.float32)
    weights = jnp.asarray(start, jnp.float32)
    optimiser = optax.adam(optax.cosine_decay_schedule(0.1, steps))
    opt_state = optimiser.init(weights)
    key = jax.random.PRNGKey(0)
    path = [np.asarray(weights, dtype=float)]
    for _ in range(steps):
        key, batch_key, noise_key = jax.random.split(key, 3)
        batch = jax.random.choice(batch_key, num_train, (maps_per_step,), replace=False)
        _, gradient = price_and_gradient(
            weights, inputs[batch], move_cost[batch], noise_key
        )
        updates, opt_state = optimiser.update(gradient, opt_state)
        weights = optax.apply_updates(weights, updates)
        path.append(np.asarray(weights, dtype=float))
    return np.array(path)


# %% [markdown]
# The richer forecast is trained the same way, from its own least-squares weights.
start_time = time.perf_counter()
path = train_on_decisions(train_inputs, accurate_weights)
rich_path = train_on_decisions(rich_train_inputs, interaction_weights)
decision_weights, rich_decision_weights = path[-1], rich_path[-1]
print(
    f"Two forecasts, {steps} steps each of {maps_per_step * num_samples} LPs "
    f"({num_variables} variables each) in {time.perf_counter() - start_time:.1f} s, "
    "compilation included"
)

# %% [markdown]
# ## Results on New Maps
# The decision-focused forecast is a little less accurate, and its routes are
# much cheaper. It has learned the right sign for the ground's hardness on the
# plains, where the cables go, and gives up on the mountains beyond "stay out".
#
# It is not the only way to get there. Logarithms bring most of the saving, and
# giving the forecast the interactions it lacks does better than either. Once it
# has them, training on decisions adds less: about 2%. It matters most when a
# forecast cannot describe the costs well, and nobody knows what it is missing.
forecasts = {
    "Least squares": test_inputs @ accurate_weights,
    "Least squares, log cost": np.exp(test_inputs @ log_weights),
    "Trained on decisions": test_inputs @ decision_weights,
    "Least squares, mountain interactions": rich_test_inputs @ interaction_weights,
    "Trained on decisions, interactions": rich_test_inputs @ rich_decision_weights,
}
routes = {name: plan(forecast) for name, forecast in forecasts.items()}
# Each map's extra price, as a share of the average best price.
regret = {
    name: (price(x, test_cost) - best_price) / best_price.mean()
    for name, x in routes.items()
}

print(f"\n{'':38}{'forecast error':>15}{'extra price of its routes':>28}")
for name, forecast in forecasts.items():
    error = np.sqrt(np.mean((forecast - test_cost) ** 2))
    spread = regret[name].std() / np.sqrt(num_test)
    print(
        f"{name:38}{error:15.2f}{100 * regret[name].mean():20.1f}% ± {100 * spread:.1f}%"
    )
print("\nSaved by training on decisions:")
for ours, other in (
    ("Trained on decisions", "Least squares"),
    ("Trained on decisions", "Least squares, log cost"),
    ("Trained on decisions, interactions", "Least squares, mountain interactions"),
):
    saving = 100 * (regret[other] - regret[ours])
    print(
        f"  against {other[0].lower() + other[1:]}: "
        f"{saving.mean():.1f}% ± {saving.std() / np.sqrt(num_test):.1f}%"
    )
print("\nWeight on hardness:                       plains  mountains")
for name, w in (
    ("Least squares", accurate_weights),
    ("Trained on decisions", decision_weights),
    ("Least squares, mountain interactions", interaction_weights),
    ("Trained on decisions, interactions", rich_decision_weights),
):
    # With interactions, weight 3 is what the mountains add to the hardness weight.
    in_mountains = w[1] + (w[3] if len(w) == 6 else 0)
    print(f"{name:38}{w[1]:10.2f}{in_mountains:11.2f}")
assert regret["Trained on decisions"].mean() < 0.7 * regret["Least squares"].mean()

# %% [markdown]
# ## Draw the Routes
# One test map with a typical saving: the one closest to the average.
best_trained = "Trained on decisions, interactions"
saving = regret["Least squares"] - regret[best_trained]
shown = int(np.argmin(np.abs(saving - saving.mean())))


def draw_routes(axes, x, title):
    axes.imshow(
        np.log(test_cost[shown]).reshape(columns, rows).T, cmap="YlOrBr", origin="lower"
    )
    # Repeated 20 times each way, so that the outline follows the cells' edges.
    mountain = np.kron(
        test_features[shown, :, 0].reshape(columns, rows).T, np.ones((20, 20))
    )
    extent = (-0.5, columns - 0.5, -0.5, rows - 0.5)
    axes.contour(mountain, levels=[0.5], colors="0.35", linewidths=1, extent=extent)
    for flow, start, end in zip(x[rows:], leaves, enters[rows:]):
        if flow > 0.5:
            axes.plot(
                [start // rows, end // rows],
                [start % rows, end % rows],
                color="#1f4e9c",
                linewidth=3,
                solid_capstyle="round",
            )
    axes.set_title(f"{title}: price {price(x[None], test_cost[shown][None])[0]:.0f}")
    axes.set_xticks([])
    axes.set_yticks([])


figure, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")
draw_routes(axes[0, 0], routes["Least squares"][shown], "Least squares")
draw_routes(axes[0, 1], routes[best_trained][shown], best_trained)
draw_routes(axes[1, 0], best_routes[shown], "True costs known")
names = ("Mountain", "Hardness", "Vegetation", "Mountain × hardness", "Mountain × vegetation")
for column, name in enumerate(names):
    axes[1, 1].plot(rich_path[:, column], label=name)
axes[1, 1].axhline(0, color="0.6", linewidth=1)
axes[1, 1].set_xlabel("Training step")
axes[1, 1].set_title("The forecast's weights, from least squares on")
axes[1, 1].legend()
figure.suptitle("Darker cells cost more to dig; mountains are outlined")
plt.show()

# %%
