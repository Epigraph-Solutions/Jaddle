# %% [markdown]
# # A Secret Santa Draw with Jaddle's MIP Solver
# Twelve friends in four households do a Secret Santa. Each person buys
# exactly one gift and receives exactly one. The rules:
#
# - nobody draws themselves or someone from their own household;
# - nobody draws the same person as last year;
# - the draw is **one loop**: start at anyone, follow who-gives-to-whom, and
#   you meet all twelve people before you get back to the start. On the day,
#   the gifts are opened in that order, so no small group finishes early.
#
# Among all draws that follow the rules, we want the one with the highest
# total "fun score": how much each giver will enjoy shopping for their
# receiver.
#
# ```
# maximise    Σ_ij fun_ij x_ij
# subject to  Σ_j x_ij = 1                         everyone gives once
#             Σ_i x_ij = 1                         everyone receives once
#             x_ij = 0                             for forbidden pairs
#             u_i − u_j + (n−1) x_ij <= n − 2      for i, j >= 1, i ≠ j
#             x_ij ∈ {0, 1},  1 <= u_i <= n − 1
# ```
#
# Without the last row this is an assignment problem, and its best answer
# usually breaks into several small loops. The last row is the
# Miller–Tucker–Zemlin constraint. `u_i` is person i's position in the loop,
# counted from person 0. If i gives to j, j must come after i, and that is
# impossible around any loop that skips person 0. So only one loop is left.

# %%
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # small problem: CPU is faster

import jaddle.jaddle_optimisers as jo

jo.configure_jax("float64")

import highspy
import numpy as np
import scipy.sparse as sp

import jaddle.jaddle_linear as jl
import jaddle.jaddle_mip as jm

# %% [markdown]
# ## The friends
# The fun scores are random from 1 to 10. Last year's draw is a random loop.

# %%
households = [
    ["Ada", "Ben", "Cleo"],
    ["Dev", "Eve"],
    ["Finn", "Gus", "Hana", "Ivy"],
    ["Jun", "Kai", "Lea"],
]
names = [name for house in households for name in house]
house_of = {name: h for h, house in enumerate(households) for name in house}
n = len(names)

rng = np.random.default_rng(2512)
fun = rng.integers(1, 11, (n, n)).astype(float)

order = rng.permutation(n)
last_year = {order[k]: order[(k + 1) % n] for k in range(n)}  # giver -> receiver

allowed = np.array(
    [
        [
            i != j and house_of[names[i]] != house_of[names[j]] and last_year[i] != j
            for j in range(n)
        ]
        for i in range(n)
    ]
)
print(f"{n} people, {allowed.sum()} allowed giver → receiver pairs out of {n * n}")

# %% [markdown]
# ## Building the MIP
# The variables are the `n × n` gift choices `x`, then the positions `u_1 …
# u_{n−1}`. A forbidden pair gets the upper bound 0. Jaddle minimises, so we
# minimise `−fun`.

# %%
n_x = n * n
n_vars = n_x + (n - 1)


def x_index(i, j):
    return i * n + j


def u_index(i):  # i = 1 … n−1
    return n_x + i - 1


A_eq = sp.lil_matrix((2 * n, n_vars))
for i in range(n):
    for j in range(n):
        A_eq[i, x_index(i, j)] = 1.0  # i gives once
        A_eq[n + j, x_index(i, j)] = 1.0  # j receives once

mtz_pairs = [(i, j) for i in range(1, n) for j in range(1, n) if i != j and allowed[i, j]]
A_ineq = sp.lil_matrix((len(mtz_pairs), n_vars))
for row, (i, j) in enumerate(mtz_pairs):
    A_ineq[row, u_index(i)] = 1.0
    A_ineq[row, u_index(j)] = -1.0
    A_ineq[row, x_index(i, j)] = n - 1.0

lp = jl.LP(
    c=np.concatenate([-fun.ravel(), np.zeros(n - 1)]),
    A_eq=A_eq.tocsc(),
    b_eq=np.ones(2 * n),
    A_ineq=A_ineq.tocsc(),
    b_ineq=np.full(len(mtz_pairs), n - 2.0),
    lower_bounds=np.concatenate([np.zeros(n_x), np.ones(n - 1)]),
    upper_bounds=np.concatenate([allowed.ravel().astype(float), np.full(n - 1, n - 1.0)]),
)
integer = np.arange(n_vars) < n_x  # the gift choices are binary; positions continuous
mip = jm.MIP(lp, integer)

# %% [markdown]
# ## Drawing names

# %%
result = jm.solve(mip, verbose=True)

x = result["x"][:n_x].reshape(n, n) > 0.5
gives_to = {i: int(np.flatnonzero(x[i])[0]) for i in range(n)}

chain, person = [0], gives_to[0]
while person != 0:
    chain.append(person)
    person = gives_to[person]

print(f"\nStatus: {result['status']}, {result['nodes']} nodes")
print(f"Total fun: {-result['objective']:.0f} (bound {-result['bound']:.0f})\n")
print(" 🎁→ ".join(names[p] for p in chain + [0]))

assert len(chain) == n, "the draw is not a single loop"
assert all(allowed[i, j] for i, j in gives_to.items()), "a rule is broken"

# %% [markdown]
# ## Checking against HiGHS

# %%
highs = highspy.Highs()
highs.setOptionValue("output_flag", False)
highs.passModel(jm.to_highs(mip))
highs.run()
reference = highs.getInfo().objective_function_value
print(f"HiGHS optimum: {-reference:.0f}")
relative_error = abs(result["objective"] - reference) / abs(reference)
print(f"Relative difference: {relative_error:.2e}")
assert result["status"] == "optimal"
assert relative_error <= 1e-4  # the default mip_rel_gap

# %%
