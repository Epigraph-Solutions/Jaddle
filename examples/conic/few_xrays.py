# %% [markdown]
# # What Can a Few X-Rays Prove?
# A CT scanner takes X-rays of a head from many directions, and works out a picture of
# the inside. Fewer X-rays mean less radiation, but then many different pictures agree
# with them. A good choice is the simplest one: the picture with the least total
# variation, which adds up how much the brightness changes from pixel to pixel. It is
# often almost perfect.
#
# But is it right? Say that it shows a faint spot. Perhaps another picture agrees with
# the X-rays just as well, and has no spot. This example looks for one. It also finds
# the faintest and the brightest that the spot could be, in all the pictures that agree.
# The solver's duals prove that no picture is outside these limits. With enough X-rays
# they prove that the spot is there, or, for a healthy head, that it is not.
#
# These are second-order cone programs, written with `jl.Cones`.

# %%
import os

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import time

import jax
import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp
from matplotlib.animation import FuncAnimation, PillowWriter

import jaddle.jaddle_linear as jl
import jaddle.jaddle_optimisers as jo

jo.configure_jax("float64")
on_gpu = jax.default_backend() == "gpu"

# %% [markdown]
# ## Two Heads
# The heads are made of ellipses, like the Shepp-Logan phantom that is used to test
# scanners. The skull has a brightness of 1 and the brain 0.2. One head is healthy, and
# the other has a round spot that is brighter than the brain around it by 0.1.
size = 128 if on_gpu else 48  # pixels along each side
pixels = size**2
ellipses = [  # brightness added, half axes, centre, angle in degrees
    (1.0, 0.69, 0.92, 0.0, 0.0, 0),
    (-0.8, 0.66, 0.874, 0.0, -0.018, 0),
    (-0.2, 0.10, 0.27, 0.22, 0.12, -18),
    (-0.2, 0.14, 0.33, -0.23, 0.12, 18),
    (0.1, 0.20, 0.17, 0.0, 0.55, 0),
    (0.1, 0.05, 0.05, 0.0, 0.18, 0),
    (0.1, 0.06, 0.035, -0.30, -0.55, 0),
]
spot_y, spot_radius, spot_brightness = -0.42, 0.08, 0.1
spot = (spot_brightness, spot_radius, spot_radius, 0.0, spot_y, 0)


def grid(points):
    middle = (np.arange(points) + 0.5) / points * 2 - 1
    return np.meshgrid(middle, middle, indexing="ij")


def draw(ellipses, detail=8):
    """The mean brightness in each pixel."""
    x, y = grid(size * detail)
    picture = np.zeros_like(x)
    for brightness, a, b, centre_x, centre_y, angle in ellipses:
        turn = np.exp(-1j * np.deg2rad(angle))
        moved = (x - centre_x + 1j * (y - centre_y)) * turn
        picture += brightness * ((moved.real / a) ** 2 + (moved.imag / b) ** 2 < 1)
    return picture.reshape(size, detail, size, detail).mean(axis=(1, 3)).ravel()


heads = {"Healthy head": draw(ellipses), "Head with a spot": draw([*ellipses, spot])}

# %% [markdown]
# The contrast of the spot is the mean brightness inside it, less the mean in a ring
# around it. That is a linear function of the picture.
x, y = grid(size)
from_spot = np.hypot(x, y - spot_y).ravel()
inside = from_spot < spot_radius - 1 / size
ring = (from_spot > spot_radius + 2 / size) & (from_spot < 2 * spot_radius)
contrast = inside / inside.sum() - ring / ring.sum()

# %% [markdown]
# ## The X-Rays
# An X-ray is a row of readings, one for each ray. A reading is the brightness added up
# along the ray, so it is linear in the pixels too. Each reading has a little noise.
#
# The readings are made from the pixels themselves. A real head is not made of pixels,
# and that error would have to be added to the allowance for the noise.
noise = 5e-4


def rays(count, detail=6):
    """The matrix from pixels to the readings of `count` evenly spread X-rays."""
    fine = size * detail
    x, y = grid(fine)
    index = np.arange(fine) // detail
    pixel = index[:, None] * size + index
    seen = np.hypot(x, y) < 1
    blocks = []
    for angle in np.arange(count) * np.pi / count:
        across = x[seen] * np.cos(angle) + y[seen] * np.sin(angle)
        ray = np.minimum((across + 1) / 2 * size, size - 1).astype(int)
        weight = np.full(ray.size, (2 / fine) ** 2 / (2 / size))  # area / ray's width
        blocks.append(sp.csr_matrix((weight, (ray, pixel[seen])), (size, pixels)))
    return sp.vstack(blocks).tocsr()


def allowance(readings):
    """The size of the noise, which goes over this about once in 400 scans."""
    return noise * (np.sqrt(readings) + 2)


# %% [markdown]
# ## The Pictures That Agree
# A picture `u` agrees with what is known if
#
#     |rays @ u - readings| <= allowance       it fits the X-rays, up to the noise
#     0 <= u <= 1                              nothing is brighter than the skull
#     total variation of u <= budget           it is no rougher than a head should be
#
# The total variation is the sum over the pixels of `|(across, up)|`, the size of the
# change to the next pixel across and up. The budget is 2% more than the total variation
# of the healthy head. In real life it would come from earlier scans of other heads.
#
# Four questions are asked about these pictures:
#
# - Which is the simplest? This one has the variation as its cost, so it needs no budget.
# - In which does the spot have the least contrast, and in which the most?
# - Which is the simplest without a spot? All the pixels in and around the spot are
#   merged into one flat patch, so they share a variable. If even this picture is over
#   the budget, no picture without a spot agrees.
#
# Both sizes are second-order cones, `|z| <= t`. The variables are the patches, then one
# cone for all the X-rays, `(allowance, misfit)`, and one for each pixel,
# `(change, across, up)`.
step = sp.diags([-np.ones(size), np.ones(size - 1)], [0, 1]).tolil()
step[-1] = 0  # the last pixel has no next one
across, up = sp.kron(step, sp.eye(size)).tocsr(), sp.kron(sp.eye(size), step).tocsr()


def total_variation(picture):
    return np.hypot(across @ picture, up @ picture).sum()


budget = 1.02 * total_variation(heads["Healthy head"])


# The solver is told to stay a little inside the limits. Its pictures then agree in full,
# even though it is only accurate to a tolerance. The proofs below use the real limits.
within = dict(allowance=0.997, budget=0.9998)

# Which patch each pixel is in. Usually each pixel is a patch of its own.
separate = sp.eye(pixels, format="csr")
area = from_spot < 2 * spot_radius
patch = np.where(area, np.sum(~area), np.cumsum(~area) - 1)
spotless = sp.csr_matrix((np.ones(pixels), (np.arange(pixels), patch)))


def program(matrix, values, cost=None, patches=separate):
    """The picture that agrees with the readings in `values` and has the lowest cost, or
    the least variation if there is no `cost`."""
    readings, unknowns = len(values), patches.shape[1]
    pixel = np.arange(pixels)
    entry = [
        sp.csr_matrix((np.ones(pixels), (pixel, 3 * pixel + k)), (pixels, 3 * pixels))
        for k in range(3)
    ]
    A_eq = sp.bmat(
        [
            [matrix @ patches, None, sp.eye(readings), None],  # rays @ u + misfit
            [across @ patches, None, None, -entry[1]],
            [up @ patches, None, None, -entry[2]],
            [None, sp.eye(1), None, None],  # the first cone's t is the allowance
        ]
    ).tocsc()
    variables = A_eq.shape[1]
    changes = np.zeros(variables)
    changes[unknowns + 1 + readings :: 3] = 1
    if cost is None:
        c, A_ineq, b_ineq = changes, sp.csc_matrix((0, variables)), np.zeros(0)
    else:
        c = np.concatenate([patches.T @ cost, np.zeros(variables - unknowns)])
        A_ineq, b_ineq = sp.csc_matrix(changes), np.array([within["budget"] * budget])
    free = np.full(variables - unknowns, np.inf)
    room = within["allowance"] * allowance(readings)
    return jl.LP(
        c=c,
        A_eq=A_eq,
        b_eq=np.concatenate([values, np.zeros(2 * pixels), [room]]),
        A_ineq=A_ineq,
        b_ineq=b_ineq,
        lower_bounds=np.concatenate([np.zeros(unknowns), -free]),
        upper_bounds=np.concatenate([np.ones(unknowns), free]),
        cones=jl.Cones(soc=(1 + readings,) + (3,) * pixels),
    )


# %% [markdown]
# ## The Proof
# The solver's answer is only accurate to its tolerance, so it proves nothing by itself.
# But any duals at all give a limit that no picture can pass. Take a number `z` for each
# reading, an arrow `p` for each pixel, and a price `q >= 0` for going over the budget. If
# no arrow is longer than `q`, then every picture that agrees costs at least
#
#     sum over the patches of min(0, cost + across' p1 + up' p2 + rays' z)
#         - z . readings - allowance * |z| - q * budget
#
# When the variation itself is the cost, the arrows may have a length of 1 and there is no
# budget. The solver's duals are shortened where an arrow is too long, and then put into
# this formula. Nothing about the solver has to be trusted.


def lowest_cost(matrix, values, solution, cost=None, patches=separate):
    """What every picture that agrees must cost, at least."""
    duals = np.asarray(solution.dual_eq)
    z, p = duals[: len(values)], duals[len(values) :][: 2 * pixels]
    p = p.reshape(2, pixels)
    if cost is None:
        cost, longest, spent = np.zeros(pixels), 1.0, 0.0
    else:
        longest = max(float(solution.dual_ineq[0]), 0.0)
        spent = longest * budget
    p = p * np.minimum(1, longest / np.maximum(np.hypot(*p), 1e-300))
    reduced = patches.T @ (cost + across.T @ p[0] + up.T @ p[1] + matrix.T @ z)
    known = z @ values + allowance(len(values)) * np.linalg.norm(z) + spent
    return np.minimum(reduced, 0).sum() - known


def back_projection(matrix, values):
    """The classic way: sharpen each X-ray, and smear it back over the picture."""
    sharpen = np.abs(np.fft.fftfreq(2 * size))
    padded = np.fft.fft(values.reshape(-1, size), 2 * size, axis=1)
    sharp = np.fft.ifft(padded * sharpen, axis=1).real[:, :size]
    # A reading sums over the ray, and the matrix holds lengths: undo both.
    return matrix.T @ sharp.ravel() * np.pi * size**2 / 4 / (len(values) / size)


# %% [markdown]
# ## Solving for More and More X-Rays
# The proof needs no converged answer. When no picture without a spot fits, the solver
# has nothing to converge to, and is stopped once it has had time to find a proof.
counts = [8, 12, 16, 24] if on_gpu else [8, 24]


def misfit(matrix, picture, values):
    return np.linalg.norm(matrix @ picture - values) / allowance(len(values))


def solve(matrix, values, cost=None, patches=separate):
    """The best picture, its cost, and what the duals prove about the cost."""
    result = jl.solve(
        program(matrix, values, cost, patches),
        max_epochs=80 if patches is spotless else 400,
        primal_feasibility_tolerance=1e-5,
        dual_feasibility_tolerance=1e-4 if cost is None else 1e-5,
        dual_gap_tolerance=1e-4,
    )
    solution = result["solution"]
    picture = patches @ np.clip(np.asarray(solution.primal)[: patches.shape[1]], 0, 1)
    if result["converged"]:
        assert misfit(matrix, picture, values) <= 1
    else:
        assert patches is spotless
    value = total_variation(picture) if cost is None else cost @ picture
    return picture, value, lowest_cost(matrix, values, solution, cost, patches)


def study(count):
    start = time.perf_counter()
    matrix = rays(count)
    rng = np.random.default_rng(count)
    errors = noise * rng.normal(size=matrix.shape[0])
    results = {}
    for name, head in heads.items():
        scan = matrix @ head + errors
        simplest, variation, least = solve(matrix, scan)
        faintest, faint, low = solve(matrix, scan, contrast)
        brightest, bright, high = solve(matrix, scan, -contrast)
        bright, high = -bright, -high

        # The pictures nearly reach the proven limits, so both are good.
        assert least <= variation < 1.005 * least and variation <= budget
        for picture in (faintest, brightest):
            assert total_variation(picture) <= budget
        assert low <= faint < low + 0.003 and high - 0.003 < bright <= high
        # The real head agrees with what is known, so it has to be inside the limits.
        assert misfit(matrix, head, scan) <= 1 and total_variation(head) <= budget
        assert low <= contrast @ head <= high
        results[name] = dict(
            classic=back_projection(matrix, scan),
            simplest=simplest,
            shown=contrast @ simplest,
            limits=(low, high),
        )
        print(
            f"{count} X-rays, {name.lower()}: the simplest picture shows "
            f"{contrast @ simplest:.3f}, and it is between {low:.3f} and {high:.3f}"
        )

    # Now without a spot, for the head that has one.
    picture, variation, least = solve(matrix, scan, patches=spotless)
    proven = least > budget
    if proven:
        print(f"  a picture without it varies by {least:.0f} or more: over {budget:.0f}")
    else:
        assert variation <= budget and misfit(matrix, picture, scan) <= 1
        print(f"  a picture without it fits too, and varies by {variation:.0f}")
    results["Head with a spot"]["spotless"] = None if proven else picture
    print(f"  ({time.perf_counter() - start:.0f} s)", flush=True)
    return results


print(f"{size} x {size} pixels. The spot's contrast is {spot_brightness}, or 0 without it")
studies = {count: study(count) for count in counts}

# %% [markdown]
# ## What They Prove
# The spot is proven when no picture without it agrees. It is ruled out when even the
# brightest picture has less than the real spot's contrast.
#
# The limits on the contrast can still include zero when the spot is proven. The contrast
# is a mean, and a blob with a ring around it can have a mean contrast of zero without
# being flat.
proven = [c for c in counts if studies[c]["Head with a spot"]["spotless"] is None]
ruled_out = [
    c for c in counts if studies[c]["Healthy head"]["limits"][1] < spot_brightness
]
print(f"The spot is proven to be there with these numbers of X-rays: {proven}")
print(f"In the healthy head, it is proven not to be there with: {ruled_out}")
assert counts[0] not in proven and counts[-1] in proven

# %% [markdown]
# ## An Animation
# On the left is the classic picture, and in the middle the simplest one. On the right
# is the simplest picture without a spot, for as long as there is one that agrees. Below
# are the proven limits for both heads.
colours = {"Healthy head": "#257de0", "Head with a spot": "#f47230"}
ink, quiet = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.edgecolor": "#c3c2b7"})
figure = plt.figure(figsize=(9.6, 7.6), facecolor="#fcfcfb")
layout = figure.add_gridspec(
    2, 3, height_ratios=[1.25, 1], left=0.09, right=0.98, top=0.86, bottom=0.1,
    hspace=0.24, wspace=0.05,
)  # fmt: skip
title = figure.text(0.5, 0.945, "", ha="center", fontsize=16, weight="bold")
views = []
names = ["Classic picture", "Simplest picture", "Simplest without a spot"]
for column, name in enumerate(names):
    axis = figure.add_subplot(layout[0, column])
    axis.set_title(name)
    axis.axis("off")
    view = axis.imshow(
        np.zeros((size, size)), cmap="gray", vmin=0, vmax=0.45, origin="lower",
        extent=(-1, 1, -1, 1),
    )  # fmt: skip
    axis.add_patch(plt.Circle((0, spot_y), 0.17, fill=False, color="#eda100", lw=1.5))
    views.append(view)
nothing = axis.text(
    0, 0, "None fits:\nthe spot is proven", ha="center", va="center", color="white",
    fontsize=13,
)  # fmt: skip

chart = figure.add_subplot(layout[1, :], facecolor="#fcfcfb")
chart.axhline(0, color="#c3c2b7", lw=1, zorder=0)
chart.set_xticks(range(len(counts)), counts)
chart.set_xlim(-0.6, len(counts) - 0.5)
edge = 0.42  # the limits for the fewest X-rays go off the chart
chart.set_ylim(-edge, edge)
chart.set_xlabel("Number of X-rays", color=quiet)
chart.set_ylabel("Contrast of the spot", color=quiet)
chart.tick_params(colors=quiet, length=0)
chart.grid(axis="y", color="#e1e0d9", lw=0.8)
chart.set_axisbelow(True)
chart.spines[["top", "right", "left"]].set_visible(False)
marks = []
for k, count in enumerate(counts):
    group = []
    for side, (name, result) in zip([-0.1, 0.1], studies[count].items()):
        group += chart.plot(
            [k + side] * 2, result["limits"], color=colours[name], lw=6,
            solid_capstyle="butt", label=f"{name}: proven limits" if k == 0 else None,
        )  # fmt: skip
        group += chart.plot(
            k + side, result["shown"], "o", color=ink, ms=6, mec="#fcfcfb", mew=1.5,
            label="Simplest picture" if k == 0 and side > 0 else None,
        )  # fmt: skip
        for limit in result["limits"]:
            if abs(limit) > edge:  # write down where the bar ends
                group.append(
                    chart.text(
                        k + 2.2 * side, np.sign(limit) * 0.92 * edge, f"to {limit:.2f}",
                        ha="right" if side < 0 else "left", va="center", color=quiet,
                    )
                )  # fmt: skip
    marks.append(group)
chart.legend(
    frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1), ncols=3, labelcolor=quiet
)


def show(frame):
    count = counts[min(frame, len(counts) - 1)]
    result = studies[count]["Head with a spot"]
    title.set_text(f"A head with a faint spot, from {count} X-rays")
    pictures = [result["classic"], result["simplest"], result["spotless"]]
    for view, picture in zip(views, pictures):
        picture = np.zeros(pixels) if picture is None else picture
        view.set_data(picture.reshape(size, size).T)
    nothing.set_visible(result["spotless"] is None)
    for k, group in enumerate(marks):
        for mark in group:
            mark.set_visible(counts[k] <= count)


animation = FuncAnimation(figure, show, frames=len(counts) + 2)
animation.save("few_xrays.gif", writer=PillowWriter(fps=0.7), dpi=80)
print("Wrote few_xrays.gif")
plt.show()
