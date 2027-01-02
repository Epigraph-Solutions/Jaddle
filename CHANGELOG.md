# Changelog

## Unreleased

### Added

- `engine="native"` in `jm.solve` (off by default): the whole search in one
  Rust call, with no JAX, PDHG or HiGHS in it. So far it has the native
  presolve, the root LP, the root's cut rounds (cliques, network rows and the
  other families of `cut_round_lp="lean"`) and the lean tree on `lean_threads`
  threads, with cuts at single nodes, conflict learning, and heuristics: a
  jump beside the root, 1-opt, dives, and sub-MIPs (RENS, RINS and
  neighbourhoods of the best point) that it solves itself. It refuses settings
  it lacks. `jaddle.native_mip.solve` also takes `cutoff` and `heuristics`. Without cuts pk1 runs about
  80,000 nodes/s on 8 threads, where the lean tree runs about 22,000.
- `feed_lean_engine="native"` in `jm.solve` (default `"python"`): the lean feed
  runs on the native engine, whose tree does not hold the GIL. It shares
  points and cuts both ways and can be parked; `feed_lean_options` it lacks
  and `share_lean_tree` raise. Beside a lean tree on 4 threads each it visited
  2 to 7 times the nodes in 12 s on pk1, mas76, neos5 and timtab1.
- `feed_twin` in `jm.solve` (off by default): two lean trees on the native
  engine, one with cuts and one without, as one feed beside any `tree` (the
  GPU's too) and any other feed. They pass points straight to each other, the
  better of their bounds counts, and either finishing ends the solve.
  `feed_twin_threads`, `feed_twin_options`, `twin_feed_log`; counts in
  `result["twin_feed"]`.
- `feed_scip_threads` in `jm.solve` (default 1): with `feed_scip`, that many
  SCIPs race on the MIP, a thread each, with different seeds and settings. They
  pass points to each other, the best of their bounds counts, and the first to
  finish ends the feed. Counts for each in `result["scip_feed"]["racers"]`.
- `presolve="native"` takes out wide integer columns that an equation defines by
  other integers and keeps within their bounds (rule `integer_flows`, also with
  `presolve_free_columns=False`). rococoC10-001000's 122 flows go: 740 rows and
  10,137 nonzeros become 578 and 7,258, all columns binary.
- `submip_solver="native"` in `jm.solve` (default still `"highs"`): the sub-MIPs
  (RINS, RENS, crossover, proximity, local branching, products, the LNS
  library, the lean feed's) and the objective's levels run on the native
  engine. The ten levels of 30n20b8 up to its optimum took 1.3 s; HiGHS took
  49 s and left three unsolved at 12 s each. On RINS boxes neither is always faster.
- The native engine on one thread jumps after the root, not before it, and for
  no longer than the root took.
- Clique cuts are separated in Rust without the GIL, in every search: the same
  cuts, 35 times faster on 30n20b8 and 55 times on eil33-2.
- `jaddle-mip`: the native engine as a command on an MPS file, with no Python.
  Build it with `cargo build --release --no-default-features --features cli` in
  `rust/`.
- `presolve="native"` in `jm.solve`: a presolve of our own, in Rust. It stops
  at a work limit (HiGHS's takes over 10 s on 5 of 63 benchmark models), its
  time counts in `result["seconds"]`, and new incumbents are checked on the
  model as given.
  It probes the binaries, and takes out columns that one of them sets.
  The incumbent, cut and node queues work with it, in the model's own columns.
- COGNITO: `presolve` can be set to `native` (it was locked at off). The queues
  and the pool stay in the model's own columns, and a resumed run keeps its
  checkpoint's presolve.
- `tree="auto"` in `jm.solve`: runs the lean and the device tree together from
  the same root, sharing incumbents, and after `tree_race_seconds` (default 30)
  goes on with the one whose proven bound is better. `result["tree_choice"]`
  says which one, why, and both bounds.
- `share_lean_tree` in `jm.solve` (off by default): the lean feed gives its root
  and node LP points to the main search's RINS and RENS. With
  `disable_jaddle_lb` the search solves no LP, so neither ran.
- `lean_cuts="node"` in `jm.solve` (off by default): the lean tree gives cuts
  to single nodes, and only their children keep them, so other nodes' LPs
  stay small. After 45 s on 2 threads, pg5_34's gap is 0.7% and 1.0% where it
  was 6.2% and 6.4%; pk1, timtab1 and rococoC10-001000 also end closer.
  Models with very small LPs can lose: neos5 does. `feed_lean_cuts="node"`
  does the same for the lean feed.
- `feed_lean=True` with `tree="lean"` runs a second lean tree beside the
  first (it was ignored), such as one with cuts and one without:
  `cuts=False, lean_cuts=False, feed_lean=True, feed_lean_cuts=True`.
  `settings_queue` can start and stop it too.
- `root_lp="lean"` and `cut_round_lp="lean"` in `jm.solve`: the root LP and
  the root cut rounds on the native dual simplex.
- With `tree="lean"` and the root LP on HiGHS or the native simplex, the root
  runs no PDHG: the simplex's vertex and duals are the root's result, before
  and after the cut rounds. `root_lp="lean"` had solved the root with PDHG.
- The native dual simplex starts a cold solve from exact steepest-edge weights
  when its first basis holds columns: mzzv11's root LP takes 10,739 pivots,
  where it was not solved after 24,000.
- `dicut_cuts` also runs rounds before the root LP, up to 1,000 rows a round
  found in Rust, and the binding ones join the searched MIP
  (`result["dicut_rows"]`). mc11's LP bound goes from 609 to its optimum,
  11,689, in about a second, and mc11, beasleyC3 and p200x1188c now solve in
  seconds. The cuts also take an unused arc by its binary, not its flow.
- `gpu_jump` caches its compiled kernels on disk, so only the first solve
  compiles them.
- Symmetry breaking from a stabilizer chain (Schreier-Sims table cuts), used
  where it fixes a tenth of the columns more than the orbitopes. cod105 now
  solves at the root, in seconds, where the bound stayed at -18.
- Three cut families that work from structure spanning many rows, after ideas
  in popso, all off by default: `cancel_aggregation` (rows summed so that their
  continuous columns cancel), `dicut_cuts` (fixed-charge networks) and
  `network_cuts` (flow networks with integer capacities).
- `result["lean_tree"]` has `lock_wait_seconds` and `lock_held_seconds` (the
  tree's lock, over its threads) and `incumbent_seconds`, and the log has lines
  for what runs before the root LP: presolve and setup, propagation, symmetry,
  probing and dicut rows, each where it takes 0.05 s or more.
- `park_tree=True` with `tree="lean"` and `feed_lean=True` also parks the lean
  feed's tree while the main tree's bound leads it by a wide margin, and gives
  the feed more threads when it is the one that leads.
- `benchmark_mip.py --lean-cuts {off,on,node}`.
- `benchmark_mip.py --tree {auto,jaddle,lean}`. Its lean runs no longer force
  one thread.

### Changed

- `feed_lean=True` with `feed_lean_cuts=False` has root cut rounds where the
  root is flat (its bound stands still, and at least 15% of the free integers
  are fractional): CMS750_4's feed bound reaches 251, where it stayed at 250.
  Other roots still get none, as their rows slowed the feed's tree on
  ns1830653. `feed_lean_options={"root_cuts": ...}` takes `True`, `False` or
  `"flat"`.
- `park_tree` no longer leaves the tree parked behind a feed that has ended while
  another one runs on, and a bound is no longer lowered by rounding it to an
  objective step too fine to matter. On neos-4738912-atrato the two left the
  search still at a gap of 0.01% until its time limit.
- The lean tree no longer waits for the node LPs its threads have under way
  once the search is over. On dano3_3, whose root LPs are long, the lean feed's
  bound closed the gap and `solve` went on for 17 s to a minute at a gap of 0%.
- `jm.solve` ends closer to `max_seconds`: a feasibility jump under way sees
  the end of the search, GPU launches are kept to about 0.25 s, and every lane
  is told to stop before any is waited for. pg5_34 with a 9 s limit ended at
  12.9 s, now at 9.2 s.
- With `tree="lean"` the root restarts only once 10% of the free integers are
  fixed, up from 2.5%. roll3000 and binkar10_1 spent seconds on second and
  third roots for 3-8%, which the tree puts to better use.
- The lean tree's native plunges see a new incumbent's cutoff at their next node,
  not at their next call, and with several threads they return after 0.05 s, so
  that on models with slow LPs the other threads get their siblings sooner.
- The lean tree expands and compresses its nodes' boxes in Rust, outside the
  GIL and its lock, and at most 16 no-good jobs wait for their thread. With 8
  threads and no feed, pk1 runs about 22,000 nodes a second (11,500 before) and
  mas76 24,000 (16,000), and a time limit is kept: on pk1 the tree used to end
  with a wait for over 1,000 such jobs, 6.7 s.
- The lean feed takes its tree's bound four times a second at most, not at
  every tick: it scans all the open nodes under the tree's lock.
- `presolve="auto"`, the default, is now `"native"`, also with the incumbent, cut
  and node queues. `presolve=True` is still HiGHS's.
- `restart_presolve=True` uses our own presolve, and its search starts from the
  incumbent.
- The lean feed's root cut rounds no longer give up on a flat, very fractional
  root (the bound stands still and at least 15% of the free integers are
  fractional). After each round the vertex is moved by primal pivots inside the
  optimal face towards an integer point, and the rounds go on while the number
  of fractional integers falls. On CMS750_4 it goes from about 1,600 to
  60-75 in 13 to 16 rounds; given the optimum, 252, the feed then proves it in
  3 to 5 s and 19 to 304 nodes (`feed_lean_cuts="node"`), where 134,000 nodes
  in 170 s left the bound at 250. popso does the same.
  `result["lean_feed"]["root_cuts"]` has `fractional` (first, last) and
  `moves_seconds`.
- The lean tree repairs a rounded point's continuous columns with HiGHS, not
  PDHG. The repair runs under the tree's lock, so all its threads waited: on
  CMS750_4 for two minutes, with an optimal incumbent unread.
- The lean feed no longer runs proximity search, local branching and crossover:
  the main search runs them beside it, from the incumbents of both.
  `feed_lean_options={"proximity_seconds": 20}` and the like turn them on.
- After such a root, the lean feed searches around its last vertex for points: a
  HiGHS thread fixes a random share of the whole integers there (once there is
  an incumbent, in every other job only those it agrees on). Counted in
  `result["lean_feed"]["root_rens"]`;
  `feed_lean_options={"root_rens": False}` turns it off.
- `lean_cuts="node"` cuts once there is a cutoff, not only an incumbent: with
  `presolve=True` a `mip_start` is only a cutoff, and turned the cuts off.
- `objective_levels` runs in the lean feed too, on a HiGHS thread of its own. The
  search and the feed take different levels and share those shown empty.
  `feed_lean_options={"objective_levels": ...}` sets the feed's alone.
- With `feed_highs`, `feed_scip` or `feed_lean`, the log's BestBound and gap are
  the best over all the solvers, marked with the one that holds it. They were
  Jaddle's own, so `-inf` with `disable_jaddle_lb`. `log_bound="jaddle"` keeps
  that, and COGNITO's run script sets it.
- `feed_lean=True` runs its own root cut rounds before its tree, as the HiGHS and
  SCIP feeds do, with the Rust simplex. It had none, and got root cuts only through the shared pool.
  `feed_lean_options={"root_cuts": False}` turns them off;
  `result["lean_feed"]["root_cuts"]` counts them.
- The lean tree (`tree="lean"`) runs many more nodes a second:
  - Conflicts are propagated inside the native plunges instead of from Python,
    and conflict work is limited to a tenth of the LP time unless it prunes
    nodes. On gen-ip054 it took nine tenths of the tree's time (40,138 nodes
    in 40 s, now 662,762).
  - Strong branching has a budget: half the node LPs' pivots plus 100,000
    (SCIP's rule), then pseudocosts. On mcsched it took nine tenths of the LP
    time.
  - `lean_threads="auto"` sizes its threads after 200 nodes or 2 s, whichever
    is first, and again as the tree goes on. It used to wait for both, so a
    tree with slow nodes stayed on one thread. On mcsched, 113 nodes in 40 s
    are now 9,987, and the bound 193,826 is 197,602.
  - Propagation skips rows with room for every one of their columns. On
    mas76, whose rows are dense, it took three quarters of the plunges' time:
    4,632 nodes a second on one thread are now 7,909.
    `result["lean_tree"]` has `prop_seconds` and `prop_work`.
  - A node LP stops as soon as its duals prove the cutoff, instead of going on
    to its optimum: 17.1 pivots an LP are now 14.9 on timtab1.
    `result["lean_tree"]["cutoff_stops"]` counts the stops.
  - Queued nodes keep their steepest-edge weights with their bases, as 32-bit
    floats. On rococoC10-001000, 57.6 pivots an LP are now 45.7. Under memory
    pressure the weights go before the bases.
  - The objective is propagated too, as a row `c·x <= cutoff` beside the
    conflicts. Knapsacks take about a fifth fewer nodes; assignment problems
    are unchanged.
  - Every second node taken off the queue is the one of best estimate, not of
    best bound, once there is an incumbent (never with
    `node_selection="best_first"`). On timtab1, 45 s end at 764,772, 776,687
    and 791,516, where they ended at 788,784, 793,813 and 825,770.
  - `result["lean_tree"]` has `strong_pivots`, `strong_skipped`,
    `conflict_seconds`, `conflict_off` and `native_seconds`.

### Examples

- `examples/cp/crowd/crowd_least_action.py`: a crowd moves through two gaps in a wall,
  and pours into a heart through an opening at its top, with the least action, with
  gravity and without. That is a convex program in density and flow (Benamou and
  Brenier). A limit on the density makes queues. The duals prove the final plans
  within 0.01% of the best on their grid, and give the pressure in the queues. Writes
  an animation.
- `examples/cp/crowd/crowd_least_action_3d.py`: the same in 3D, with 2 million variables.
  Writes a web page with an animation to grab and rotate, which works offline.
- `examples/cp/stadium/stadium_entry.py`: 10,000 people come over a bridge and from two
  car parks, and enter a stadium through the turnstiles of the gate on their ticket. There is
  one crowd for each kind of ticket, and walking slows down where they are dense. Finds
  the fastest plan with tickets and without, and reads what one more turnstile is worth
  from the duals. Writes an animation.
- `examples/cp/stadium/stadium_agents.py`: the same stadium with 10,000 simulated people
  who decide for themselves, to compare with that plan.
- `examples/conic/few_xrays.py`: a CT scan from very few X-rays. Finds the simplest
  picture that agrees with them, and uses the duals to prove whether a faint spot is
  there. The first example to use `jl.Cones` directly.

### Fixed

- The lean tree and the native engine (`feed_twin` too) could end `"optimal"`
  with a gap over the tolerance on models with large costs on continuous columns:
  binkar10_1 (costs to 1e6) at 0.13%. Leaves closed on a bound over columns
  widened by 1e-7, 9 below their LP's value. A leaf with an integral point now
  closes on its bound over the box itself, less the rounding error. A tree whose
  closed regions fall short of the cutoff all the same ends `"unresolved"`.
- The lean tree and the native engine no longer stop strong branching once its
  pivots are spent: a column then needs one probe a side, not
  `reliability_threshold`, before its pseudocost is trusted. Half of
  rococoC10-001000's branchings fell to columns never tried; with probes its
  bound after 90 s on 9 threads went from 10652 to 10971. Before a first point
  probing still stops there. Strong gains count from the node LP's value.
- Integer columns with a finite range over 1,000 count as continuous to the cut
  separators, in Python and in `engine="native"`, so networks whose flows are
  declared integer get flow cover, variable bound and network cuts.
  rococoC10-001000's root bound: 9,194 before, 10,126 after.
- The lean tree no longer takes the objective's bound as a row of its LPs
  (`objective_cuts`); it still joins the rows zero-half cuts combine. With a feed's
  bound in it every node LP was worth that bound, whatever was branched on:
  rococoC10-001000's tree stayed at 10,224 for 43,000 nodes.
- The native dual simplex gave up on a vertex within its tolerance scaled but not
  unscaled (columns of a large scale), and the node was solved again from cold:
  half the node LPs of rococoC10-001000 with cuts. It now pivots on.
- Reduced-cost fixing could lose the optimum of a model with unbounded integers:
  a reduced cost that was only rounding gave one a bound of about 1e16, and the
  next dual bound was then off by several units. No such bound is set past 1e9.
- `root_lp="lean"` without `max_seconds` no longer panics.
- `network_cuts` and `dicut_cuts` look for flow rows in passes over the columns
  still in too many of them, not over all: 0.1 s for 5.2 s on CMS750_4 after
  presolve.
- `tree="lean"` no longer rebuilds the LP for new cuts once the search is
  ending, which kept `solve` going past `max_seconds`.
- `solve` could wait up to 10 s for a cutoff-probing job after the search had
  ended at the root; the job now stops when told to.
- `jm.solve` could stop at exactly `mip_rel_gap` without converging. Nodes
  close at the cutoff the gap gives, so the last bound can equal the tolerance,
  or be a rounding error over it. Such a bound now counts as closing the gap,
  and a feed's proof now covers nodes the main search left unresolved.
- The lean tree could lose the optimum and report a worse point as optimal
  (binkar10_1: 6746.76, where the optimum is 6742.20). Four causes:
  - With 32-bit JAX (the default without `configure_jax("float64")`), the rows
    and cuts that bounds, propagation and HiGHS use were rounded to float32. They
    are now the model's own float64 numbers.
  - A node whose continuous bounds crossed by a rounding error was taken as
    empty.
  - A node with an integral LP point was closed at the LP's bound even when the
    rounded point cost more. It is now split until the bound proves it.
  - Gomory cuts treated rounding-size coefficients as zero, and could cut off
    feasible points by about 1e-8.

## 0.7.0

### Added

- `engine="rust"` in `jl.crossover` and `crossover_engine="rust"` in
  `jl.solve_with_presolve` (the default stays HiGHS): a primal-dual push
  crossover in Jaddle's compiled simplex. Experimental: on 14 presolved MIPLIB
  LPs each engine was faster on about half. Should it fail or stall in its
  primal cleanup, it solves the LP from cold.
- `benchmark_simplex.py --crossover` times it against HiGHS's from accurate,
  noisy and all-zero points.
- `shared_root` in `jm.solve` (off by default): the Jaddle-Simplex feed
  (`feed_lean`) waits for the first root LP, crosses it over to a vertex and
  starts its tree from that basis. `result["lean_feed"]["shared_root"]`
  reports the wait and the crossover.
- `variable_scaling` in `jc.solve`, `jc.make_solver` and `js.solve` (off by
  default): solves in rescaled variables that equilibrate the KKT matrix at
  the start point, estimated from random Jacobian and Hessian products
  without forming either. `gradient_scaling` cannot fix variables in
  mismatched units. With each variable of the five `benchmark_convex.py`
  problems in units of 10^U(-2, 2), none solves to 1e-5 in 400 epochs of 200
  iterations without it and all five do with it. `save_cp` stores the scales;
  files saved before this need saving again to use it.

### Examples

- `examples/lp/truss/truss_layout.py`: the lightest truss that carries a load, as
  one LP over 260,444 possible bars with an exact lower bound from its duals,
  then on a coarse grid whose joints move by gradient descent through the
  LP's constraint matrix (`jl.make_optimal_value`). Writes an animation.
- `examples/lp/truss/bridge_layout.py`: the lightest 80 m bridge that stands empty,
  full of trucks and with one truck anywhere, as one LP over nine load cases
  with the steel's own weight and an exact lower bound. Then moves a coarser
  bridge's joints with warm-started, unfinished solves (`jl.make_solver`).
  Writes an animation of a truck crossing.
- `examples/lp/truss/twisted_truss.py`: the lightest 3D truss for a twist. Gradient
  descent through the LP (`jl.make_optimal_value`) turns a tube into Michell's
  ball, 2.6% above a weight that no truss can beat. A second LP makes it stable,
  checked by a buckling calculation. Writes an animation.
- `examples/lp/truss/sunflower_arm.py`: the lightest arm on a round hub. Gradient
  descent through the LP (`jl.make_optimal_value`) turns evenly spaced rings of
  joints into Michell's spirals, 0.5% above a weight that no truss can beat, and
  18 such arms make a sunflower. Writes an animation.
- `examples/lp/truss/roof_tree.py`: a steel frame that branches like a tree. Bars
  that can buckle make the weight a square root of the force, so a sequence of LPs,
  each fitted to the last design, picks the bars while gradient descent moves the
  joints (warm-started `jl.make_solver`). Sized as real steel, the tree needs 11
  to 18% less than the frame of an LP that ignores buckling. Writes an animation.
- `examples/lp/decision_focused_routing.py`: decision-focused learning with
  `jl.make_perturbed_solution`. A digging-cost forecast trained on the price
  of the cable routes it leads to costs 15% more than perfect information on
  unseen maps, against 41% for least squares.

### Changed

- The JAX compilation cache is capped at 200 MB, down from 10 GB. JAX scans the
  whole cache on every write, and a cache of 124,000 small files (2 GB) made
  each new compile take about 1 s, against 30 ms with an empty one.
- `jc.solve`, `js.solve` and `jc.make_solver` stop once the reported point's
  objective or residuals have been NaN or infinite for two epochs in a row,
  with `stop_reason="non_finite"` and `converged=False`. Such a solve used to
  run to its budget, or for ever without one. Through CVXPY its status is a
  solver error rather than a user limit. A NaN average no longer hides a
  finite last iterate.
- `jl.solve` and `jc.solve` always return to Python about once a second. With
  no budget and no log, the whole solve used to be one device call that
  Ctrl-C could not interrupt.
- `jl.solve_with_presolve(repair=True)` (the default): when the reduced solve
  meets its tolerances but the postsolved point misses them on the original
  LP, `solve()` runs on the original LP from that point, for at most
  `max(50, 2 * epochs)` epochs and what is left of `max_seconds` and
  `max_epochs`. Its point is returned if it certifies. `result["repair"]`
  reports it. At 1e-4 it certified neos-578379, neos-1593097, ns1830653 and
  neos-498623 in 1 to 3 epochs; leo1, whose cost presolve rescales by 3e9,
  still does not certify. Off in `solve_concurrent`, which is decided on the
  reduced solve. `repair=False` gives the old behaviour.
- `js.solve(variance_reduction=None)`: `step_decay` now shrinks the
  extragradient look-ahead step as well as the update. The two gradients of
  an iteration share a minibatch, so a look-ahead of fixed length left a bias
  that never faded: on a logistic regression with sampled constraints the
  residuals stayed near 3e-2 however long it ran, and now fall below 1e-2 in
  100 epochs. SVRG and `"vreg"` use no decay by default and are unaffected.
- `js.solve`: no two iterations draw their minibatch from the same key. After
  rejected steps, about 5% of an epoch's minibatches used to be repeated in
  the next one. A seed gives a different (still repeatable) run than before.
- `iterations_per_epoch` below 100 is kept after a restart in `jl.solve`,
  `jl.solve_many`, `jc.solve` and `js.solve`. The first restart used to raise
  it to `iterations_per_epoch_min` (100), even without decay. In
  `jl.solve_many` a member then stood still, unconverged, until the epoch
  budget ran out; `jm.solve` uses it for batched node LPs, at 64 iterations
  per epoch.
- Faster native dual simplex (`jaddle._native.simplex`), most of all on LPs
  with many more rows than columns. Dense triangular solves visit only the
  positions with work to do, factorization peels singletons directly and
  reuses its buffers, and pivot rows use 32-bit indices. Costs are
  perturbed before cold solves and when warm ones turn degenerate, and
  primal simplex pivots then restore the true costs; such solves used to
  end `"failed"` when a one-sided column was left dual infeasible. A
  42,620-row model that did not solve cold in 40 s now takes about 2.5 s
  with most perturbation seeds. newman1's lean tree (2 threads, no cuts,
  45 s) ends at a gap of 0.01% instead of 0.46%.
- `SimplexSession` takes a `seed` for the perturbation, and has `stats()`
  (work counters and why the last solve failed) and `dse_weights()`.
  `benchmarks/benchmark_simplex.py` compares the native simplex with
  HiGHS's.
- `solve(presolve="auto")` is the new default: HiGHS presolve runs unless
  the search must stay in the model's own columns (incumbent, cut or node
  queues, `incumbent_callback`, resuming a checkpoint written without
  presolve, CVXPY problems). Checkpoints record whether they were
  presolved. Pass `presolve=False` for the old behaviour.
- Tree restarts must pay for themselves: the re-root (the slowest root so
  far) at most 15% of the time left, and the tree thrown away at most two
  re-roots of work unless the bound has stalled; a larger open tree needs a
  larger fixed share. `result["restarts_refused"]` counts refusals by
  reason. On ns1830653 a restart at 71 s had thrown away 2013 nodes and
  ~45 s of re-rooting.
- Faster tree on cut-heavy models (ns1830653, GPU, presolved, best first,
  180 s: 35.7 → 59.5 nodes a second). Cut postprocessing
  (`postprocess_cuts`) runs as one native call without the GIL
  (`jaddle._native.separate.postprocess_cuts`) instead of a Python loop a
  cut on the tree cut thread, which starved the search loop; zero-half
  cuts are assembled from one sparse product; a tree cut refresh finds
  slots with arrays; and the propagation after a node's reduced-cost
  fixing starts from the tightened columns' rows alone
  (`incremental_propagation`). Cuts and slots are the same as before.
- Cheaper reliability branching on the device (`strong_backend="jax"`).
  No-goods (`learn_nogood`) are minimised on their own thread, with
  incremental propagation and deletion in halving blocks, and join the
  conflict pool at the next conflict pass. Strong branching's screen,
  child LPs and child bounds run on their own thread (on a GPU the LP call
  only returns when its loop is done), launched for every member of a
  batch before any is evaluated (`prelaunch_strong`). On ns1830653
  (threshold 2, 120 s): 185 → 273 strong-branched nodes.

- The MIP solver's CPU kernels are written in Rust (`rust/`, built as
  `jaddle._native` with PyO3 and setuptools-rust) instead of numba:
  bound propagation (`jaddle._native.propagate`), probing (`probe`),
  Lagrangian bounds and the dual polish (`bound`), cut separation
  (`separate`), the incremental feasibility jump (`jump`), and Local-MIP
  and shift-and-propagate (`local_search`). They come with every install,
  in the wheels, instead of behind the `fast` extra, which is gone. The
  rules are the numba ones step for step: propagation, probing and the
  Lagrangian bounds give the same results bit for bit. The jumps and
  Local-MIP draw from their own random number generator (xoshiro256**), so
  a seed gives a different (still repeatable) run than under numba. Ties in
  sorts are now broken by position everywhere. A source install needs a
  Rust toolchain; `JADDLE_NO_NATIVE=1` installs without the kernels, and
  the solver falls back to its JAX and numpy versions.
- **Breaking:** the backend name `"numba"` is now `"native"`, everywhere one
  is chosen: `BoundPropagator(backend=)`, `probe(backend=)`,
  `CutSeparator(backend=)`, `feasibility_jump(backend=)`, and `solve`'s
  `probing_backend`, `separation_backend` and `jump_backend`. `"numba"` is
  rejected with a `ValueError`.
- numba is no longer a dependency of any extra but `gpu_jump`, whose GPU
  jump chains (`jaddle._jump_cuda`) stay on numba-cuda.

### Fixed

- **`jm.solve` could return a worse solution as optimal.** When a node's bound
  equalled the best objective still worth finding, reduced-cost fixing took
  rounding errors of 1e-15 for real reduced costs and could fix away the
  optimum. A 10 by 40 assignment problem ended at 639 instead of 638 in about
  1 run in 20. Earlier releases use the same arithmetic.
- The Rust simplex could cycle on LPs with many boxed columns and tied reduced
  costs: bound flips and steps within the tolerance counted as progress, so
  the costs were never perturbed. Its primal cleanup prices by Devex instead
  of largest infeasibility, which could stall for 100,000 pivots.
- Cutoff probing panicked when a basis turned out singular while it refreshed
  its starting point; it now carries on from the previous one.
- `jaddle_cvxpy.solve` and `compile_problem` raised a `TypeError` on many
  problems under CVXPY 1.10, where `huber` became a function.
- `result["time"]["device_wait_share"]` could exceed 1: the root's waits on
  the device (strong branching) were counted as the tree's.
- `tree="lean"` with a `node_queue` could end `"node_limit"` at the optimum: a
  claim on a node being solved was lost on its children.

## 0.6.0

### Changed

- `jaddle_mip.solve`'s defaults follow the COGNITO seed script:
  `feed_highs=True`, `lns_library=True`, `cut_library=True`,
  `batch_size=16`, `exact_nodes=0`, `aggregate_integers=True`,
  `separation_threads=4`, `jump_threads=2` (were `False`, `None`, `None`,
  `1`, `16`, `"auto"`, `"auto"`, `4`). `device` stays `"auto"`, which picks
  the GPU when there is one. The learned libraries now read and write
  `~/.jaddle` on every solve by default (`JADDLE_LNS_LIBRARY`,
  `JADDLE_CUT_LIBRARY` move them; `None` turns them off). The tests pin
  the old values and keep their library files in a temporary folder.

### Added

- Learned node selection (`jaddle.jaddle_nodesel`,
  `solve(node_policy=True)`; off by default). A contextual bandit (the LNS
  library's discounted UCB) picks a node-selection policy every
  `node_policy_epoch` seconds (default 30, and 50 nodes) of the tree after
  the first incumbent. A policy sets `plunge_depth` and `plunge_gap`, the
  share of node picks taken by lowest estimate instead of lowest bound
  (`estimate_share`, as in SCIP's best-estimate interleaving), and the
  second heap key among equal bounds (`tie`: estimate or depth). An
  epoch's reward is the share of its starting gap that the tree closed per
  second: the rise of its own open bound plus incumbent drops by points
  the tree found, never HiGHS's, the LNS lanes' or the user's. Policies
  only reorder nodes, so bounds and pruning stay exact. Eight seed
  policies (`jaddle/data/nodesel_seed.json`); per-context win rates are
  saved to `~/.jaddle/node_policy_library.json`
  (`JADDLE_NODE_POLICY_LIBRARY`) with `node_policy_learn`, and used as
  later runs' priors. Result and status: `node_policy`.
  `jaddle_lns.Bandit.decay` is new.
- Structure detector (`jaddle.jaddle_detect.detect`), in the manner of
  GCG: detectors propose bordered block-diagonal forms (connected
  components; long rows over a sweep of length quantiles; row classes by
  type and row-name prefix, alone and in pairs, as the border; the values
  of one index dimension of a named column family; a k-way partition of
  the columns by reverse Cuthill-McKee order refined by greedy moves, in
  place of hMETIS), merged to at most `max_blocks` blocks and ranked by
  GCG's max-white score or, for a Lagrangian, by the area off the blocks
  weighted towards blocks with knapsack or general rows. MIPs read through
  HiGHS keep their row names (`MIP.row_names`) for the row classes.
  `lagrange_bound` uses the detector's best decomposition by default.
- Lagrangian decomposition bound (`jaddle.jaddle_lagrange`,
  `solve(lagrange_bound=True)`): the rows that join the MIP's blocks
  (`jaddle_detect`'s best decomposition, then `linking_blocks`, then the
  periods of a time-like column index, `time_decomposition`; or a partition
  or detector names in `lagrange_decomposition`) move into
  the objective with multipliers warm from the root LP's duals, and each
  block is solved alone by HiGHS (its proven dual bound when it does not
  close, so the bound holds under any time limit). Polyak subgradient
  steps push it towards the Dantzig-Wolfe bound, which can pass the LP's
  and the cuts'. It raises the global and proven bound (an `L bound` log
  line and a "Lagrange" row in COGNITO's Proven bound panel), then bounds
  the open nodes holding the bound down, re-solving only the blocks each
  node's box changed (`lagrange_nodes`, `lagrange_node_seconds`). Blocks
  with one sparsity pattern can also run as one batched LP on the device
  (`lagrange_batched`), to warm the multipliers and to stand in for a
  block HiGHS did not close. The block solutions are repaired into
  incumbents (`lagrange_repair`, marked `g`). The multipliers and the bound
  go into checkpoints; `result["lagrange"]` reports the run. Off by
  default. On small generalized assignment problems it closes the whole
  LP gap at the root.
- Learned LNS library (`jaddle.jaddle_lns`): structured LNS neighbourhoods
  kept across runs as JSON specs (`window`, `block`, `band`, `rows`,
  `changed`, optionally `coupled`), bound to the index families of the
  model's column names (`name_structure`) and drawn from a softmax over
  UCB scores (relative gain per second), without replacement among the
  jobs running. Arms grow when their boxes prove empty and
  shrink when they time out, and a winning draw is replayed on a newer
  incumbent. The library keeps each spec's stats globally and per
  structure context (`Structure.signature`: the largest families' arity
  and log2 sizes), and an untried arm's starting score uses the context's
  finds per call shrunk towards the global rate (a tabular contextual
  bandit), so one model family's runs do not set another's priors.
  The context also carries the dominant row type (`row_type_shares`:
  precedence, partition, cover, packing, knapsack, other) and whether a
  family has a time-like dimension (`time_dimension`: short rows that
  vary in one index alone, at two consecutive values). A spec may target
  that dimension with `"dim": "time"`; rmine11's period index is found
  this way. The seed specs ship in `jaddle/data/lns_seed.json`. The user's
  library lives at `~/.jaddle/lns_library.json` (`JADDLE_LNS_LIBRARY`).
- Learned cut library (`jaddle.jaddle_cuts_lib`): templates that say
  where to look for cuts, never the cuts themselves. `window_sum` adds up
  the rows of one class over a window of the time-like index, and
  `index_sum` the rows sharing one index value, before c-MIR and lifted
  covers run on the sum. `induced_cover` gives precedence-constrained
  knapsack covers. Every cut is valid by construction. The same contextual
  bandit and library file format as the LNS library
  (`~/.jaddle/cut_library.json`, `JADDLE_CUT_LIBRARY`, seed
  `jaddle/data/cuts_seed.json`); root rounds credit templates with the
  bound's rise, shared by their cuts' duals.
- `jm.solve(cut_library=..., cut_library_templates=3, cut_library_learn=True)`:
  templates sampled each root round (PDHG and HiGHS loops) and in tree
  separation; cuts are family `lib:<id>:<arm>`, counted under
  `cuts["library"]`; the result and status report `cut_library`.
- `jm.solve(lns_library=..., library_lns_seconds=10, library_learn=True)`:
  library jobs on their own lane of `library_threads` threads (default 4,
  one single-threaded HiGHS each; `0` shares the sub-MIP lane, taking
  every other turn), marked `"b"`. The result and the status snapshot report
  `library_lns`.
- `jaddle_lns.run(...)`: a parallel HiGHS LNS loop over the library for
  scripts. `jaddle_lns.save_spec(...)` adds a neighbourhood found in a
  session.
- `MIP.col_names`: `from_highs` keeps the model's column names, and they
  survive HiGHS's presolve.
- COGNITO: the seed turns the library on, the prompt says to use it and
  save to it, and the Tree panel shows its jobs and finds.

## 0.5.2

### Added

- `jm.solve(tree="cupdlpx")` (experimental): the default tree with its node
  LPs solved by cuPDLPx, one at a time (`batch_size=1`). Optional extra
  `jaddle[cupdlpx]`; the result's `cupdlpx_nodes` reports its solves,
  iterations and seconds.
- `jm.CutQueue` and `solve(cut_queue=...)`: cuts sent while the search runs
  go into the global cut pool (family `"external"`). They are trusted to be
  valid; a cut the incumbent violates, or one of the wrong shape, is
  dropped. The result's `cut_queue` has the counts. Not with
  `presolve=True`. Checkpoints keep them (`external_*` arrays; older
  checkpoints still resume) and a resume puts them back in the pool. COGNITO's seed reads them from `inbox/cuts/*.json`, and
  the console has a `/api/cuts` endpoint and a Cuts panel in Steer
  (one `2 x3 - x7 <= 5` line per cut, or JSON rows); the Tree panel shows
  the cut queue's counts.

### Changed

- Symmetry detection uses dejavu (Markus Anders, MIT; `csrc/dejavu`),
  compiled into `jaddle._dejavu` and shipped in platform wheels (one abi3
  wheel each for manylinux x86_64, manylinux aarch64 and macOS arm64). It
  keeps each generator as the vertices it moves. On a graph of 85,000
  vertices with 2,020 generators, it used 26 MB where igraph used 8 GB, and
  its search took 0.04 s against 5 s. igraph remains the fallback where the
  extension isn't built: the sdist compiles it if a C++14 compiler is there
  and installs without it otherwise. `result["symmetry"]["backend"]` names
  the search used. The 1,000,000-nonzero limit on symmetry detection now
  applies to igraph only: dejavu searches models of any size. The exact
  check of each generator now looks only at the nonzeros it moves. On a
  1.2M-nonzero model with 6,080 generators, detection plus orbitopes went
  from 69 s to 11 s. Orbitopes are
  now chosen largest first, so the choice
  doesn't depend on the order of the generators.
- Symmetry detection uses much less memory. On a 160,000-nonzero
  model, bliss took the solver from 1.2 GB to 9.5 GB, because igraph returns
  each generator as a full Python list. Large graphs now run in a child
  Python capped at half the memory available, and symmetry is skipped
  (`result["symmetry"]["skipped"]`) rather than running the machine out of
  memory. Colour refinement drops fixed vertices before bliss, rows with one
  coefficient get no coefficient vertices, and generators are kept sparse.
- Packing orbitope rows grow as `p·r²/2` (9.5 million nonzeros on a
  40,000-nonzero bin packing). They now stop at the larger of 100,000
  nonzeros and the MIP's own; the fixings all stay. `result["symmetry"]`
  reports `rows_nnz`, `rows_dropped`, `vertices` and `vertices_searched`.

### Fixed

- `tree="lean"`: the worker threads now check `max_nodes` and serve the
  node queue before each node. Only the main loop did, every 0.05 s, so on
  a slow machine the workers could finish a small tree first: the search
  ran past `max_nodes` (status `optimal`, not `node_limit`) and published
  no nodes to the node queue.

## 0.5.1

### Added

- **COGNITO console** (`jaddle-cognito`): a web app to monitor and steer a
  solve. It has a Run button and settings switchboards, "Jump in" to join a
  running solve, and an optional Claude panel. Bounds and node charts zoom
  (hold Alt and scroll, or drag a box). Panels collapse and resize, and
  Focus minimises them all. The Steer panel is a single page. It also
  accepts CVXPY model scripts.
- COGNITO command line: `--run MODEL` and `--orchestrate MODEL`; `-v` shows
  the Jaddle log.

### Changed

- MIP: models are stored in float64 by default and LP tolerances are 1e-4.
  A HiGHS feed that contradicts the search is distrusted.

### Fixed

- MIP log: a heartbeat line never shows a bound beyond the search's last
  logged bound.
- COGNITO: the seed script no longer repeats a setting that was commented
  out (`SyntaxError: keyword argument repeated`).

## 0.5.0

### Added

- **Jaddle: COGNITO**, interaction with a MIP solve while it is in flight
  (`tree="jaddle"`). Run `jm.solve` in one thread and steer it from
  another; the search takes what is sent at its polls, between batches.
  - `jm.IncumbentQueue` (`incumbent_queue`): send points to the running
    search. Each is checked as a `mip_start` is and becomes the incumbent
    if feasible and better (source `"A"`). New result key:
    `incumbent_queue`.
  - `incumbent_callback`: called with each new incumbent (its history
    entry plus `x`); errors in it are reported and ignored.
  - `jm.SettingsQueue` (`settings_queue`): change limits, heuristic,
    branching and cut settings mid-solve (`SettingsQueue.LIVE`). New
    result keys: `settings_changes`, `settings_skipped`.
  - `jm.SearchStatus` (`status`): a live, thread-safe snapshot of the
    search: nodes, open nodes, objective, bound, gap, what holds the bound
    and where the time went.
  - `jm.NodeQueue` (`node_queue`): the open nodes of lowest bound, handed
    out so another thread or solver can prove bounds on them
    (`submit_bound`, `close`); claims are trusted. With `hold_seconds`
    the published nodes are kept out of the search while worked on. New
    result key: `node_queue`.
  - Checkpoints (`checkpoint`, `checkpoint_every`, default 60 s;
    `resume_from`; `jm.load_checkpoint`): write the tree to disk while it
    runs and restart the search from it later. New result keys:
    `checkpoint`, `resumed`.
  - Ctrl-C stops the search cleanly and returns its incumbent and bound
    (status `"interrupted"`).

- Product LNS on the sub-MIP lane (`product_lns_seconds`, default 10 s a
  job; `0`: off; needs `submip_solver="highs"`), for models that
  linearise products `w = y·v` (`v` binary, `0 <= y <= M`) by McCormick's
  three rows, such as prepack models. `jm.product_structure` finds the
  products, their two factor sides and the factor groups (components of
  the product graph). Around each new incumbent HiGHS searches boxes that
  fix factors only. It starts with alternation: one side fixed whole,
  then the other. Then it frees one group at a time, then pairs of
  groups (marked `"Y"`). Each job starts HiGHS from the incumbent, and
  the queue is served before the other sub-MIP heuristics and rebuilt for
  each new incumbent, so `incumbent_queue` points are polished at once.
  New result key: `product_lns`.

- GPU feasibility jump lane (`gpu_jump=True`): a population of
  Feasibility Jump chains on a CUDA GPU, one thread block per chain, each
  improving past its own points and the search's incumbent (source
  `"W"`). On satellites2-40, 128 chains found a point in 3.4 s where 8
  host jump seeds found none in 60 s. Needs the new `jaddle[gpu_jump]`
  extra (numba-cuda).

- `park_tree` (with `feed_highs`): stops the tree taking new nodes while
  HiGHS's bound has led the tree's own by more than half the remaining
  gap for `park_tree_seconds`. The queues, heuristic and sub-MIP lanes,
  HiGHS and checkpoints keep running; the tree unparks if HiGHS ends
  without closing the gap or the tree comes back within the margin. Also
  parks `tree="lean"`. On bab3 the tree ran 1.1 nodes/s, 24,161 behind
  HiGHS's bound, and grew the RSS from 6 to 16.5 GB.

- `disable_jaddle_lb=True` (with `feed_highs`): skips the root LP, cut
  rounds and tree. HiGHS holds the bound and the proof; the search runs
  only the LP-free heuristics and passes their points to HiGHS.

- More live settings for `SettingsQueue`: `park_tree`, `gpu_jump` (off
  frees the lane's device memory; on starts a lane, even in a run that
  began without one), `dual_polish`, `tree_cuts` (main and lean tree),
  `heuristic_every`, and each primal heuristic by name (`rins`, `dive`,
  `crossover`, `feasibility_jump`, ...) or all at once with
  `heuristics=False/True`. Turning on a feature that was off at the start
  is skipped with a reason. `result["gpu_jump"]` sums over the run's
  lanes.

- With `feed_highs`, the verbose log marks the BestBound column with `*`
  when HiGHS's dual bound is the one holding it.

- `checkpoint` / `resume_from` restore node warm starts.

### Removed

- HiGHS's first solution (`first_solution_seconds`; marked `"W"`; result
  keys `first_solution_calls`, `first_solution_finds`). HiGHS on the
  whole MIP before the first incumbent is superseded by `feed_highs`,
  which runs it alongside the search for the whole solve. Passing
  `first_solution_seconds` now raises `TypeError`. Before the first
  incumbent the sub-MIP lane alternates RENS and dual-guided fixing.

### Changed

- With McCormick products found, RINS and crossover leave the products
  free (they fix only the other integers, `decision_ints`), and local
  branching's distance row leaves them out. Fixing a product fixed its
  factors, and on allcolor58 it left these heuristics nothing to search.

- `jl.solve_concurrent` accepts the PDLP leg on its presolved problem's
  verdict (`reduced_converged`), even when the postsolved point misses the
  tolerances on the original problem (on leo1 presolve rescales ‖c‖ by
  ~3e9). `"converged"` reports the accepted verdict; the original-problem
  one is in `"original_converged"` when PDLP wins.

- HiGHS runs inside the MIP search use one thread each. HiGHS's scheduler
  is process-global, so when a default-threaded solve has already started
  it and `threads=1` is refused, the run retries on the existing pool.

- `LowRankPSD`: improved factorization and scaling.

### Fixed

- Memory pressure could lock the tree into depth-first search for good:
  the warm-start estimate passed the budget while the measured total did
  not, so trimming freed nothing and the pressure never eased (on rmine11
  the bound froze for minutes). Pressure now follows the total measured
  after trimming, easing at three quarters of the budget.

## 0.4.0

### Added

- Local branching on the sub-MIP lane (`local_branching_seconds`, default
  10 s a call; `0`: off; needs `submip_solver="highs"`; Fischetti and
  Lodi). HiGHS searches the whole base box below the cutoff with one more
  row, the incumbent's Hamming ball over the binaries, so any `k` binaries
  may flip where RINS and crossover fix integers (marked `"V"`). `k`
  starts at 10, grows 1.5x when a ball is shown empty or searched in under
  half its time, and shrinks when a search times out. It takes turns with
  RINS, proximity search and crossover. New result keys:
  `local_branching_calls`, `local_branching_finds`,
  `local_branching_empty`.
- HiGHS alongside the search (`feed_highs`, off by default;
  `highs_feed_options`). HiGHS's MIP solver runs on the same MIP in a
  background thread. Each new incumbent is passed to it, its improving
  points come back as incumbents (marked `M`), and its dual bound raises
  the search's. The search stops once either side closes the gap. New
  result key: `highs_feed` (status, bound, points fed and received).
- Objective cuts (`objective_cuts`, on by default; family `"objective"`).
  With integral objective values the rounded-up global bound,
  `c·x >= ⌈bound⌉`, joins the rows for c-MIR and is a cut itself.
- GUB cover cuts (`gub_cover_cuts`, on by default; family `"gubcover"`;
  `jm.gub_cover_cuts`): cover cuts over a partition of a row's binaries
  into sets that allow at most one 1 (from rows and conflict cliques), so
  a capacity row beside assignment rows gets covers that respect them.
- Dual polish of node bounds (`dual_polish`, on by default; needs numba;
  `jm.DualPolish`, `dual_polish_sweeps`, `dual_polish_children`). After
  dual repair, each row's dual is moved to the exact maximiser of the
  bound along it, `dual_polish_sweeps` (3) passes over the rows. This
  reaches integer columns and equality rows, and can make a non-rigorous
  bound rigorous. Over node boxes of 11 MIPLIB instances it won back 15%
  to 99% of the gap to HiGHS's LP optimum, in 0.1 to 10 ms a node. New
  result key: `dual_polish`.
- Primal target (`primal_target`): the search stops, with status
  `"primal_target"`, as soon as an incumbent is at least as good as the
  given value (in the model's own sense).
- The lean tree (`tree="lean"`, `lean_threads`, `lean_cuts`): a
  best-bound tree whose node LPs are all HiGHS's dual simplex, warm from
  the parent's basis, with reliability branching on HiGHS and rigorous
  dual bounds. For small MIPs, whose device LPs cost far more than
  HiGHS's: on pk1 it ran about 2,000 nodes a second against about 160.
  New result key: `lean_tree`.
- The support gate (`support_gate`, `support_gate_dives`, on by default).
  At the root, the LP point's near-integral integers are fixed and the
  rows propagated; when that is infeasible, every solution needs columns
  the LP does not use. RENS skips a neighbourhood that fails the same
  test, and LP dives from such a point are skipped. New result keys:
  `support_gate`, `dives_skipped`.
- Tree memory caps: `warm_start_memory` (default 1e9 bytes) for the open
  nodes' PDHG warm starts, `max_open_nodes` (default no cap), and
  `memory_limit`, which caps both byte budgets together (half for warm
  starts, a quarter for exact bases). Past a cap the worst-bound nodes
  lose their warm starts, and node selection goes depth first until the
  frontier is back under half of it.
- A load cache (`jm.load(path, cache=True)`): the loaded model's arrays
  are kept next to the file (`<path>.jaddle.npz`) and read instead of
  parsing the file again. The cache is rebuilt when the file's size or
  modification time changes, and is not used with `presolve` or
  `highs_options`.
- Aggressive proximity search and improving jumps (`proximity_gap_share`,
  `jump_gap_share`, default 0: any improvement). The next point must close
  that share of the gap between the incumbent and the search's bound, as
  in Fischetti and Monaci's proximity search with a large improvement
  step. Proximity's cutoff is set there. The improving jumps (background
  and root) start their objective row there and drop it as far again
  after each point they find. A call that finds nothing halves the share,
  which drops to 0 below a sixteenth of the setting; a find restores it.
- Larger RINS and RENS neighbourhoods. `rins_fixing_rate` (default 1)
  fixes only that share, drawn at random, of the integers where the
  incumbent and the point agree, on the HiGHS lane and in the Jaddle
  sub-search alike. On the lane the adaptive rate starts there and never
  rises above it, and its floor is 0.4, or the setting if lower.
  `rens_fixing_rate` (default 1) fixes only that share of the integral
  integers. The rest get their whole box: `[floor, ceil]` of a whole
  number would fix them anyway.
- Dual-guided fixing (`dual_fix_seconds`, default 20 s a call; `0`: off; needs
  `submip_solver="highs"`). The root LP's reduced costs rank the free
  integers of the root box. The share `dual_fix_rate` (default 0.7) with
  the largest `|r_j|` is fixed at the bound each one's sign prefers, and
  HiGHS searches the rest on the sub-MIP lane below the cutoff (marked
  `G`). This is reduced-cost fixing without the proof. It needs no
  incumbent and no LP point, so it takes turns with HiGHS's first solution
  and RENS before the first incumbent, and with RINS, proximity search and
  crossover after it. The rate adapts as RINS's does. New result keys:
  `dual_fix_calls`, `dual_fix_finds`, `dual_fix_rate`.
- Integer-projected PDHG (`projected_pdhg`, off by default;
  `jm.projected_pdhg`). At the root, before the pump, PDHG runs on the LP
  from the root point and duals, with the integers' box projection
  replaced by a rounding (as the nonconvex-ADMM heuristic of Takapoui et
  al.). It uses Pock–Chambolle diagonal steps. `projected_pdhg_lanes`
  (default 8) lanes run as one batched device loop for up to
  `projected_pdhg_iterations` (default 2,000) steps, with objective
  weights 1 to 0.03 (duals scaled to match) and plain or noisy rounding.
  Points are marked `I`, and the least violated one seeds a jump. New
  result keys: `projected_pdhg_calls`, `projected_pdhg_finds`.
- Progress heartbeat (`verbose`): a background thread prints a table line
  whenever the search has printed none for `log_every_seconds`, so the
  bound and incumbent keep showing through long steps that log nothing
  themselves. On irp the first exact cut round separated for 70 s with no
  line after the first incumbent's. The root LP's bound is also the global
  bound as soon as it is solved, so the first incumbent's line shows it
  instead of `-inf`.
- Dual repair of node bounds (`dual_repair`, on by default;
  `jm.DualRepair`). A node's Lagrangian bound charges each reduced cost at
  the bound it points at, so loose PDHG duals lose ε·1e6 of bound on a
  continuous column boxed to 1e6. Before the bound of a device node or a
  strong-branching child is taken, its inequality duals are scaled back
  until no reduced cost points at a continuous column's wide side, and the
  higher of the two bounds is kept (any duals give a valid bound). On
  CMS750_4 the node bounds were 50–43,000 below HiGHS's LP over the same
  box; the repair recovers 98.7% of that for about 7 ms a node, and
  reduced-cost fixing went from 0 to 37,846 tightenings in 120 s. New
  result key: `dual_repairs` (`tried`, `improved`, `seconds`).
- Wider c-MIR aggregation (`aggregation_width`, default 3): the first
  aggregation step of each tight row tries the partner rows of its best
  three columns to cancel, not only the best, and each branch continues
  greedily. `aggregation_width=1` gives the earlier paths exactly.
- More c-MIR cuts per row (`cmir_per_row`, default 3): the most
  efficacious cuts over a row's aggregates, not only the best one.
- Scored cut selection (`cut_score_weights`, default `(0.1, 0.1, 0.5)`),
  after SCIP's hybrid selector: normalised efficacy plus weighted
  objective parallelism, integer support and directed cutoff distance
  toward the incumbent. `None` ranks by efficacy alone, as before.
- `aggregate_integers="auto"` is now on for every MIP when the numba
  separation backend is in use (it was on only for MIPs with at most
  10,000 nonzeros).

- Proximity search on the sub-MIP lane (`proximity_seconds`, default 20 s
  a call, marked `"X"`; Fischetti & Monaci). HiGHS keeps the objective as
  a row under the cutoff and searches the whole box for the feasible point
  nearest the incumbent, then re-solves the continuous variables for the
  true objective. Needs no LP point. It takes turns with RINS and
  crossover. New result keys: `proximity_calls`, `proximity_finds`,
  `proximity_empty`.
- Cut separation compiled with numba (`jaddle._separate_numba`;
  `CutSeparator(backend="numba")`, `jm.solve(separation_backend="numba")`).
  One call per round, with the GIL released, runs every tight row's
  lifted covers, aggregation path, c-MIR (with variable-bound
  substitution) and flow cover searches, and gives the numpy searches'
  cuts up to rounding in near-ties. At the LP point a round took 19 ms on
  beasleyC3 (JAX 127 ms, numpy 390 ms), 91 ms on air05 (both 1.5 s) and
  112 ms on dano3_3 (JAX 0.84 s, numpy 3.9 s). The default
  `separation_backend` is now `"auto"`: numba when it is installed,
  else `"jax"` as before.
- Lagrangian bounds compiled with numba (`jaddle._bound_numba`):
  `box_bound`, `lagrangian_terms` (with a CSR `A_T`), `_exact_side_bound`
  and the search's `bound_over` each run in one pass without
  temporaries, with the GIL released, when numba is installed.
- Probing compiled with numba (`jaddle._probe_numba`,
  `jm.probe(backend="numba")`, picked by `"auto"` when numba is installed):
  each side propagates incrementally from the probed variable, visiting
  only the rows whose variables changed, and is undone after. The numpy
  and JAX backends sweep every row each pass (on presolved mzzv11 20 ms
  and 80 ms a variable on the CPU). Under numba a probe that implies a
  bound on another variable counts as progress for `probing_max_useless`
  (on mzzv11 no probe fixes or tightens anything, but each implies about
  250 bounds).
- Conflicts from probing in the clique cuts' conflict graph
  (`jm.solve(probing_cliques=True)`, the default;
  `ConflictGraph.add_implications`): when fixing binary `z` to `d` forces
  binary `y` to `w`, literals `z = d` and `y = 1 − w` conflict, so
  cliques can grow across rows. `result["probing"]["conflicts"]` counts
  them.
- `jm.solve(root_lp="highs")` (default `"jaddle"`): HiGHS solves the first
  root LP, then PDHG re-solves it warm from HiGHS's vertex, for timing the
  two; `result["root_lp"]` gives the solver and the time, and the MIP
  benchmark writes it (`jaddle_root_lp`, `jaddle_root_lp_seconds`).
- `jm.solve(presolve=True)` times HiGHS's presolve on its own
  (`result["presolve_seconds"]`) and leaves it out of `max_seconds` and
  `result["seconds"]`, as `jl.solve_with_presolve` does. The MIP
  benchmark's `jaddle_seconds` follows, with `jaddle_presolve_seconds`
  and `jaddle_wall_seconds` beside it.
- `jaddle.presolve.defined_integers`: general integers that an equality
  row defines (`z = Σ a_j x_j` over integers, `|a_z| = 1`, zero cost,
  integer coefficients and right-hand side) substituted out of a MIP's
  rows, with their bounds as rows over a given box.
- `jm.feasibility_jump(..., substitute=True)` (numba backend): the jump
  moves in those substituted rows and recomputes `z` from the point it
  finds. On 30n20b8 (57 start times `S_j = Σ_t t·x_jt`) the jump used to
  stall with a few defining rows violated; it now finds points on every
  seed in 1–3 s, and the search's first incumbent comes at 15 s.
- An adaptive RINS fixing rate on the sub-MIP lane
  (`_BranchAndBound.adapt_rins_fixing`, `result["rins_fixing_rate"]`):
  after a job that finds nothing and ends early, only a random share of
  the agreeing integers is fixed (down to 40%); after one that runs out
  of time, more. On 30n20b8, RINS fixed 96% of the integers and every box
  was empty; with the rate it went 453 → 353 → 302 (optimal) in 148 s.
- Objective levels (`jm.solve(objective_levels=True)`, the default;
  `objective_level_seconds=2.0`; `jm.objective_level_table`). When every
  nonzero cost is on at most 3 integer columns with finite bounds and at
  most 10,000 assignments of them, HiGHS searches those assignments
  (levels) on a CPU thread of its own, lowest objective first, with the
  level's columns fixed in the root box. A level shown infeasible drops
  out, the bound is at least the lowest level left, a point found is an
  incumbent (log source `L`), and the search ends once no level below
  the cutoff is left (`result["objective_levels"]`). On 30n20b8
  (`100·R1 + 51·R2`) the bound used to stop at 151 with 98% of the tree
  explored: the LP stays at 151 with `R1 = R2 = 1` at any depth, and
  neither is fractional, so neither is branched on. HiGHS's presolve
  shows each of the 13 levels below 302 empty in at most 2 s, and the
  search now proves 302 optimal in 27 s (GPU, the benchmark's settings).

- Exact root cut rounds (`jm.solve(cut_round_lp="highs")`; default
  `"pdhg"`; `_BranchAndBound.exact_cut_loop`, `result["exact_cut_rounds"]`).
  The root's cut rounds re-solve with HiGHS's dual simplex, warm from the
  last basis, the cuts added and dropped as rows; each round separates at
  an exact vertex (Gomory cuts from its basis), a cut leaves once idle for
  `min(cut_age, 10)` rounds, and the rounds take at most 25% of
  `max_seconds`. The kept cuts then go into the PDHG root LP, warm from
  HiGHS's solution. On beasleyC3 (benchmark settings with root cuts,
  `cut_rounds=60`): root 238 → 717–728 in 47 s (PDHG rounds: 661 in 46 s;
  HiGHS: 733), and 738 after 180 s with `tree_cut_rows=2000` (was 692).
  The single-node flow-set closure there is only 433 and Jaddle's cuts on
  its own aggregated rows converge to their exact hulls, so what the
  rounds lacked was exact points and rounds, not cut strength.

### Changed

- More sub-MIP heuristics run by default: dual-guided fixing
  (`dual_fix_seconds=20`, was off), local branching
  (`local_branching_seconds=10`) and HiGHS's first solution
  (`first_solution_seconds=40`). Proximity search's default rose from
  10 s a call to 20 s. Pass `0` to turn any of them off.

- The tree starts with the root cuts that carry the bound. When the cut
  rounds end, `compact_cuts` keeps only the cuts with a nonzero dual when
  it has exact duals: the last solve's with `cut_round_lp="highs"`, or one
  HiGHS solve of the root LP when the exact lane is on (`exact_nodes`
  with batches; within `exact_root_seconds` and a tenth of the time
  left). The LP's value is the same without the others, and they stay in
  the cut pool for the tree's refreshes. Before, every cut tight at the
  last re-solve stayed. On beasleyC3 about 550 of 5,100 root cuts have a
  nonzero dual and 3,400 are tight (mostly flow covers); with the 550 a
  lane strong branching LP takes 21 ms where it took 156. Without exact
  duals (PDHG rounds, no lane) the rule is as before.
- A node's iterative refinement (`node_refinement`) stops after
  `node_refinement_seconds` (new option, 2 s), as a node crossover does.
  Its only limit was the time left, and it runs on the host: on beasleyC3
  one node's refinement to 1e-6 ran for 108 s and held the node loop up.
- `benchmarks/benchmark_mip.py` no longer sets `node_crossover`,
  `node_refinement`, `max_cut_rows=1e5` or `tree_cut_rows=1e5`. On
  beasleyC3 the node crossovers took 198 of the tree's 203 s, and the cut
  row caps padded the tree LP to 132,000 rows (6,500 with entries). In
  150 s there: 6,550 nodes (51/s) with 754 found and a bound of 739, where
  240 s gave 86 nodes, 758 and 736.
- Faster cut separation rounds (`jaddle._separate_numba`), with the same
  cuts unless noted:
  - A round's rows are spread over `separation_threads` threads (new
    option; default `"auto"`: the CPUs, at most 16; also
    `CutSeparator(threads=...)`), in chunks of about equal work. The
    kernel holds no GIL and a row's cuts depend on no other row.
  - Lifting a cover starts its dynamic program from the cover's sorted
    weights (it ran one pass per cover item), lifts the items the LP
    point uses first, and stops when the cut cannot be violated. On
    eil33-2's root the aggregated rows give covers of 1,200 items, nine
    in ten not violated, and this was 90% of a round.
  - The c-MIR search scores each divisor and flip without building the
    cut, and builds only the one it keeps.
  - A c-MIR search tries at most `200,000 / k` complementation flips on a
    row of `k` entries (at least 16), the integers farthest from a bound
    first. This changes cuts only on rows of more than a few hundred
    entries with more fractional integers than that.
  - Clique separation grows a clique through the positive literals'
    neighbours among themselves, and lifts it on bit masks
    (`ConflictGraph._lift_clique`), where it built the union of whole
    cliques for every literal met: on eil33-2 (32 cliques of 1,400
    literals) a call late in the root's rounds went from 0.5–0.9 s to
    0.025 s.

  A round at the root LP point went from 3.1 s to 0.08 s on eil33-2,
  3.9 s to 0.09 s on bab5, 1.0 s to 0.08 s on air05 and about 290 s to
  3.5 s on rmine11 (16 threads).
- Children of exact lane nodes go straight back to the lane
  (`exact_direct`, on by default). A child with its parent's basis and a
  bound in the band is queued for the lane without a device LP first,
  while the lane's queue has room, so the lane keeps itself fed between
  batches. Before, every node waited for a batch to screen it: on
  binkar10_1 (CPU) batches came 1.3 s apart, nearly every node was
  promoted anyway, and the 16 threads were idle over 90% of the time. New
  result key `exact_nodes["direct"]`.
- A node's conflict pass is skipped when the pool, the cutoff and the root
  box are as they were when its box last went through
  (`conflict_passes_skipped` in the result): a child was propagated when
  it was made and again when it was picked up.
- Pool-only tree cut refreshes keep to 5% of the tree's time, apart from
  `tree_cut_share` (new result keys `tree_pool_skipped`,
  `tree_pool_seconds`): with 8 nodes a batch they took a quarter of the
  tree on binkar10_1.

- Exact lane nodes start from their parent's basis. A node whose parent
  the lane solved is solved by dual simplex from the parent's kept
  optimal basis (`exact_basis_memory`); before, every screened node was
  crossed over from its own PDHG point and the basis was thrown away. A
  node without a basis, or whose basis start runs out of time, is still
  crossed over. On binkar10_1 (90 s, CPU, benchmark settings, one run
  each): 36 pivots a node against 1,133, 4,833 nodes against 2,148, bound
  6739.3 against 6724.5 (optimum 6742.2).
- The tree's pool refresh asks the cut pool once for all of a batch's
  points (`_CutPool.best_violated`: one product, each cut at its best
  point) instead of once a point with each cut scored again in Python
  (on binkar10_1, 1.5 million calls in 45 refreshes).
- Both pools drop by use, not age. A full conflict pool drops the proof
  that has gone longest without tightening or closing a box (new result
  key `conflict_evictions`: `evicted`, `unused`); a full cut pool drops
  the cuts no node point has violated for longest, a tenth at a time.
- Open nodes of equal bound are taken by the lower estimate of their best
  solution (bound plus the pseudocost gains of rounding the parent's
  fractional integers, `_Node.estimate`), then the deeper first; before,
  the deeper first only. Bounds tie whenever an objective step rounds
  them.

- Open nodes take less host memory, with the search unchanged (every
  number read back is bit for bit the one stored). A node's warm start is
  kept packed: mostly-zero arrays (inequality duals, binaries at 0) as
  their nonzeros, the rest as their own copies, where a batch member's
  view kept the whole batch's block alive. A node's bound changes keep
  `int32` indices and, where exact, `float32` bounds. On ns1830653 (240 s,
  defaults) peak RSS fell from 3.58 GB to 2.48 GB, each open node from
  about 43 KB to 14 KB.
- `exact_band="auto"` now widens as the gap closes: once a batch the band
  is 0.25 over the relative gap, within [0.001, 1] (a quarter of the gap
  at a 100% gap, half at 50%, all of it from 25% down), so its width stays
  near 25% of the incumbent's value. It no longer follows the length of the lane's
  queue; `exact_overflow_share` hands a queue the threads cannot keep up
  with to the device.
- Cut separation's batched JAX kernels run on the CPU
  (`jm.solve(separation_device="cpu")`, the new default; `"search"`: on
  the search's device, as before; `CutSeparator(device=...)`). They run in
  float64, which consumer GPUs are slow at, on rows small enough that
  transfers outweigh the work. On beasleyC3 (GPU search, exact cut
  rounds, 25% of 180 s) the rounds fit 21 (root 719) where they had fit
  13 (689): separation 1.1 s a round, was 3.0 s.

- `jm.solve(exact_strong_lookahead=k)` (default `None`: off): the exact
  lane's strong branching stops after `k` candidates in a row that do not
  beat the best gain product so far. `exact_strong_cutoff=True` (default
  `False`) stops a strong side once its dual objective passes the cutoff.
- `jm.solve(exact_strong_iterations="auto")` is the default (was 5000):
  a strong-branching side on the exact lane gets twice the mean pivots of
  the lane's node LPs so far, within 10 to 500
  (`result["exact_nodes"]["strong_iterations"]`). At 5000 most sides ran
  to optimality and strong branching took 60–85% of the lane's time.
- The exact lane is serviced while the main thread waits for the device
  (`_BranchAndBound.await_device`): finished lane nodes are evaluated and
  the threads refilled as soon as a job completes, instead of once a
  batch (`result["batch_timing"]["exact_service_seconds"]`).
- Tree cut refreshes pick their non-parallel cuts with `select_cuts`'s
  greedy pass (`_spread_out`) instead of one sparse product per candidate
  per cut taken.
- `jm.solve(batch_size="auto")` is the default (was 32), and on a GPU or
  TPU it now sizes the batch from the device's memory
  (`jm.auto_batch_size`): the largest power of two up to 128 whose node
  LPs (`16·(n + m) + 4·nnz` words a member, tree cut block included) and,
  when they would run, device children kernels (64 bytes a padded nonzero
  a member) fit in 75% of the free memory. The envelope is fitted to peak
  memory measured on 30n20b8, ns1830653, map06, bab5,
  academictimetablesmall and neos-5114902-kasavu (12 GB GPU); it gives
  128 on most of them and 32 on neos-5114902-kasavu. A CPU still gets 32,
  and a device that reports no memory 128. The verbose log names the
  size.
- Tree cut separation runs on a worker thread (`jm.solve(tree_cut_async=True)`,
  the default; `result["tree_cut_async_jobs"]`): a full refresh hands its
  points to the worker, and the next refresh takes the cuts, judged at the
  points they were separated at, while the main thread is blocked on the
  device (which releases the GIL). Results from before a restart are
  dropped.
- The exact lane bounds its own node and strong sides on its threads
  (`jm.exact_lane_bounds`, `result["exact_bounds_reused"]`), with the
  function the search's `exact_bound` now uses (`_exact_side_bound`), so
  the main thread only reuses them when the job solved the current rows.
  In short GPU runs this did not make collecting the lane's results
  noticeably cheaper (the bounds are not where that time goes).
- `result["batch_timing"]`: the main thread's seconds blocked on the device
  (`wait_seconds`), evaluating batch members (`evaluate_seconds`), in
  Lagrangian bounds (`bound_seconds`), tree cut refreshes, exact-lane
  results, device-built branching and heuristics.
- Cover cut lifting skips covers no lifting can make violated, and finds
  the items outside a cover without a sort: the same cuts, 1.25× faster.
- Clique cut separation (`ConflictGraph.cuts`) grows each clique by
  intersecting its members' neighbour sets instead of checking each
  candidate against each member: the same cuts, about 4× faster on
  30n20b8's node points (2.3–4.5 s a call to 0.6–1.1 s).

### Fixed

- `solve(..., presolve=True)` raised `NameError` when HiGHS's presolve
  found the model infeasible.
- The serial tree could pop an empty node heap (`IndexError`) when a new
  incumbent or the lanes' results emptied it between the loop's check and
  the next node.
- The reported bound could pass the search's bound. A node's rigorous
  bound (`proven`, from strong branching or an exact LP) can exceed the
  bound it prunes on, and `global_bound` used only the latter. It now
  takes the larger of the two, which also prunes such nodes sooner.
- A child that conflict propagation emptied kept only the cutoff as its
  proven bound, dropping its parent's, so `bound_rigorous` came back
  `False` on searches whose every bound was rigorous.
- No-goods are learned against the root box, which reduced-cost fixing
  tightens using the incumbent, so they hold only below the cutoff. The
  conflict pool now records that cutoff with them, as it already did for
  its other rows.
- Unknown `node_lp_options` for batched search were accepted when the
  root closed the model before the first batch. They are now checked when
  the search is built.

- With a large tree cut pool (`tree_cut_rows`) the device kernels for a
  batch's children and for strong branching ran out of memory.
  `children_backend="auto"` and the strong screen sized them by the rows'
  nonzeros, but their arrays are padded to a full tree cut block. With
  `tree_cut_rows=1e5` on beasleyC3, 44,000 nonzeros were padded to 4.2
  million and the children of a batch of 64 asked for 39 GB: the solve
  ran past its time limit and ended in `RESOURCE_EXHAUSTED`. Both now
  count the padded entries, so such a MIP's children are built on the
  host.
- The exact lane's pseudocosts (`exact_nodes`) stopped learning once each
  candidate was reliable. Lane nodes branch by them alone, but only the
  lane's strong branching fed them, and it skips reliable candidates. On
  binkar10_1 (170 binaries, `reliability_threshold=4`) they froze after
  about 1,700 strong LPs while the lane solved 44,000 of the 46,000 nodes.
  A lane node's exact LP gain over its parent's exact LP now feeds them,
  except on a split strong branching already measured, and except when
  the value was taken before a tree-cut re-solve (it may be the device's).
- The reported bound could pass the optimum. A Lagrangian bound that drops
  wrong-sign reduced costs at infinite bounds (within `reduced_cost_tol =
  lp_tolerance·(1+‖c‖₂)`) is not a bound, but node bounds took it and the
  result reported it. On buildingenergy (every column unbounded above)
  `lp_tolerance=1e-3` made that tolerance 7.43. The root duals dropped
  17,701 reduced costs, worth about −22 at the LP point, and the bound
  reached 33,287.8 against an optimum of 33,283.85. The search still prunes
  on these bounds, but `result["bound"]` (and the log's BestBound, the
  history and the gap) is now the proven part (`_BranchAndBound.proven_bound`).
  Each node carries the rigorous bound it holds: the root's when its LP
  bound is rigorous (an exact crossover's), raised by its own LP's and its
  strong children's rigorous bounds. A region closed on a bound that is not
  rigorous keeps only that. The pruning bound is `result["search_bound"]`.
  `bound_rigorous` was True in some such cases, when the root closed on its
  (not rigorous) LP or cut-round bound. It is now False whenever
  `search_bound` passes `bound`.
- Progress lines could show a bound past the optimum for a moment. A node
  taken from the queue (a batch being built, a serial or plunge node while
  its LP is solved) was in no list the bounds read. A line printed
  meanwhile, by an exact node evaluated during batch building or by the
  heartbeat, skipped it: buildingenergy showed 33,340 between lines of
  33,246. Both bounds now count nodes in transit.
- Root cut rounds stop once a round selects no new cut. At a loose PDHG
  point (`lp_tolerance=1e-3`) a cut already in the LP could pass the
  selection's efficacy again. A round of only those re-added rows the LP
  had, so it was never empty and the loop went on. Cuts the LP keeps (same
  columns and coefficients, a right-hand side no tighter) no longer count.
  A tighter version still does, and so does an idle cut that the round
  drops and selects again.
- A search could restart after its gap had closed. A new incumbent lowers
  the cutoff, root reduced-cost fixing against it fixed the share a restart
  needs, and the restart check came before the tree's convergence check,
  which ran only every 20 nodes. One run spent 14 s on restart presolve and
  a new root after reaching 0%. Restarts now need an open gap, and the tree
  checks convergence as soon as the incumbent changes.
- The global bound could drop when the root branched. The root node started
  from the last cut round's re-solve, which can be weaker than the rounds'
  best, so its children did too. It now starts from the rounds' best. On
  irp the bound fell from 33,249.82 to 33,242.52 and stayed there.
- c-MIR's variable-bound substitution broke ties the wrong way. When a
  continuous column's variable bound and simple bound are equally close to
  the LP point, it now takes the side whose shifted term the MIR drops: a
  lower bound for a positive coefficient, an upper one for a negative one,
  as HiGHS does. Before, it always took the variable bound. A
  fixed-charge network's unused arcs sit at y = 0 = u·z, so each outflow
  was shifted to its VUB, and the cut-set inequalities came out with u·z
  terms (x₁ + x₂ ≥ 1 became x₁ + x₂ + 81·x₃ + 81·x₄ − y₃ − y₄ ≥ 1) too
  shallow to be selected. On beasleyC3 with exact cut rounds, the root
  LP after one round goes from 351 to 462, after ten from 631 to about
  675, and after thirty from 721 to 735 (HiGHS's root: 733). The same
  fix applies in all three backends (numpy, JAX, numba).

## 0.3.1

### Added

- `jl.solve_many(lp, lower_bounds, upper_bounds, ...)`: a batch of LPs
  that share `lp`'s rows, costs and right-hand sides and differ in their
  bounds, in one asynchronous device call. It runs `solve()`'s own
  compiled programs (`_SolvePrograms`) under `jax.vmap`, with the LP,
  sparsity pattern included, as data: a batch with other rows but the same
  shapes reuses the compile, where `make_solver` compiles the pattern in.
  It keeps the last LP it scaled: called again with the same LP object and
  settings, it skips the scaling (Ruiz passes over the whole matrix).
  The LP is scaled once (scaling never reads the bounds). Each member
  matches a separate `jl.solve` (same objective, same epochs on the tests'
  random LPs). Options as `solve()`'s, with warm starts, `max_epochs` and
  `bound_target`.
- Hybrid branching scores in `jm.solve`, as SCIP's and HiGHS's
  (`_BranchAndBound.branching_scores`).
  - The bound-gain product (pseudocost estimates, or strong branching's
    child gains) still decides. A variable's conflict, cutoff and
    inference history settle near ties, each mapped to
    `1 − 1/(1 + v/v̄)` against its mean and weighed 1e-2, 1e-4 and 1e-4
    (SCIP's defaults).
  - Conflict: a decaying (VSIDS) count of the closed boxes the variable
    was tightened in. Cutoff: the share of its children, either way,
    that closed at once (infeasible after propagation, cut off by the
    conflict pool, bounded past the cutoff, or closed by their own LP).
    Inference: the product over directions of the mean bounds propagation
    fixed beyond the split.
  - Until now children that closed at once taught the branching nothing,
    and the inferences only chose the plunge child. On ns1830653 most
    branchings are at x = 0.5, where pseudocost products are close.
  - Pseudocosts come from a child's LP before its re-solve with new tree
    cuts. Cut rounds raised almost every node's bound by hundreds on
    ns1830653, whatever was branched on, so that gain had been credited to
    the branched variable.
- In-out separation in `jm.solve` (`inout_separation`, a λ in (0, 1); off
  by default).
  - With an incumbent `x̄`, the root and tree cut rounds also separate at
    `λ·x + (1 − λ)·x̄`. A valid cut violated there is violated at the LP
    point `x` too, since `x̄` satisfies it, and every candidate is still
    chosen at `x`.
  - From a point nearer the feasible region the separators pick other
    rows, divisors and covers (Ben-Ameur and Neto 2007; Fischetti and
    Salvagnin 2010).
  - A round that keeps none of those cuts moves λ halfway to 1. Past 0.9
    it stops until the incumbent changes.
  - At the root an incumbent exists during the rounds after a `mip_start`,
    after the background HiGHS search finds one, and after a restart.
  - On a generalised assignment test model (6 agents, 30 jobs, optimum
    531, starting from the optimum), 20 root rounds took the bound from
    504.7 to 527.8 instead of 526.9.
  - New results: `inout_cuts`, `inout_rounds`.
- Bound propagation compiled with numba (`jaddle._propagate_numba`, with
  the `fast` extra). `jm.BoundPropagator` (and `jm.CutoffPropagator`) uses
  it when numba is installed (`backend="auto"`; `"numpy"` keeps the numpy
  passes). It follows the numpy version's rules step for step and sums
  each row in the same order, so the bounds match bit for bit. That is
  checked on 1,200 random boxes across six test models. On ns1830653 a
  call takes 0.11 ms against 0.82 ms. In the tree phase
  (benchmark settings, 150 s) propagation fell from about 20 s to 4 s and
  the node rate rose from 16.7 to 22.6 nodes/s. HiGHS's node and
  strong-branching LPs are now about 86% of the tree's time.
- A user starting solution for `jm.solve` (`mip_start`): one entry per
  column of the model (NaN allowed for continuous ones, which the repair
  LP fills in). It is tried before the root LP, so its value prunes and
  drives reduced-cost fixing from the start; `result["mip_start_accepted"]`
  reports whether it was feasible, and its `history` entry has source
  `"S"`. With `presolve=True`, where HiGHS cannot map a point into the
  reduced MIP, the start is completed in the original model, and the
  reduced search looks only for points better by more than the gap
  tolerances; the start comes back when none turns up.
- Implied-bound cuts (`jm.solve(implied_bound_cuts=True)`, the default;
  `jm.ImpliedBounds`). When probing a binary `z` shows `x_j <= u0` at
  `z = 0` and `x_j <= u1` at `z = 1`, the cut `x_j <= u0 + (u1 − u0)·z`
  holds for every feasible point (likewise for lower bounds). On facility
  location they give the `y_fk <= u·x_f` links the capacity rows state
  only in aggregate. New result key: `cuts["impliedbound"]`.
- Branching on implied integers in `jm.solve` (`branch_implied`, off by
  default until compared on large MIPs). Fractional implied integers join
  the branching candidates and are scored like integers (pseudocosts,
  strong branching, `branching_impact`). They stay out of the integrality
  test, so a node whose real integers are integral still closes on its
  repaired point; this keeps what loading them as continuous gained.
  Their branched bounds go into node LPs rounded outward to whole numbers.
  On ns1830653 the 134 implied columns cost 1,000 each. Branching on the
  binaries alone left the bound at the root's 12,622 for 450 nodes, and
  root strong branching's 64 child LPs gained nothing. Before they loaded
  as continuous, plunges that branched on them raised the bound by 500 to
  1,000 a step. New result: `implied_branchings`.
- Gap-aware plunging in `jm.solve` (`plunge_gap=0.25`, as SCIP's
  `maxplungequot`). A plunge stops at a child whose bound is more than
  `plunge_gap` of the way from the best open bound to the cutoff, and the
  next LP goes to the best open node. Until now only `plunge_depth`
  ended a plunge, so with deep plunges (`plunge_depth=1000` in the
  ns1830653 benchmark) most LPs went to nodes above the global bound.
  `1.0` restores the old behaviour. New result: `plunges_stopped`.
- Objective propagation in the search (`jm.solve(objective_propagation=True)`,
  off by default until compared on large MIPs; `jm.CutoffPropagator`).
  The search's bound propagation (node boxes before their LPs, children
  after branching, strong branching's children, the root box at a
  restart) also runs the row `c·x <= cutoff`, at the current cutoff, read
  at every call. Until now only the heuristics propagated it. Boxes with
  no room left below the cutoff close before their LP. Host propagation
  only: batched device children and device strong branching skip it.
- 1-opt on every new incumbent (`jm.solve(one_opt=True)`, the default;
  `jm.one_opt`): each integer with a nonzero cost moves in its improving
  direction as far as its bounds and the rows' slack allow, largest gains
  first, with the continuous variables fixed. Points it improves have
  source `"1"`; `result["one_opt_finds"]` counts them.
- Cut separation counts implied integers as integers
  (`jm.solve(implied_integer_cuts=True)`, the default), as HiGHS's cuts
  do. This covers the Gomory, cover, c-MIR, flow cover, clique (the
  conflict graph's binaries) and zero-half cuts, at the root and in the
  tree (`CutSeparator(integrality=...)`, `ConflictGraph(integrality=...)`).
  - Presolve has shown that every choice of the integers has a best
    completion with them integral. No such cut removes it, so node bounds
    stay valid, and node points with fractional implied columns still
    count as integral.
  - On ns1830653 the root bound (100 rounds, no restarts) rose from 11,819
    to 12,583 (HiGHS: 11,622), with 92 zero-half and 20 clique cuts in the
    LP against 8 and 3.
- Cut pool propagation in `jm.solve` (`cut_pool_propagation`, off by
  default). Every cut the root and tree rounds select is kept (those with
  at most `max(32, n / 8)` nonzeros, the newest 10,000), and the search's
  bound propagation runs them beside the rows at every node, also after
  they have left the LP. HiGHS propagates its cut pool the same way: on
  ns1830653 it keeps 6,000 to 10,000 cuts with 100 to 170 in its LP, and
  about 38% of its nodes are leaves. Jaddle's open nodes there grew almost
  one for one with the nodes solved. New result: `cut_pool_rows`.
- Two ways for `jm.solve` to raise the bound with the incumbent, both off
  by default until compared on large MIPs:
  - `root_redcost_propagation`: the root's reduced-cost row joins the
    conflict pool (`ConflictPool.set_global`) and propagates at every node
    with the current cutoff. A node that has moved variables off their
    bounds has used up part of the room, which can fix others before its
    LP.
  - `global_redcost_fixing`: reduced-cost fixing of the root box with every
    node LP's duals, not only the root's.

  New result: `global_redcost_fixed`.
- Settings for the growth of the root cut pool in `jm.solve`. The defaults
  keep the current behaviour.
  - `max_cut_rows=None`: a cap on the cut rows in the root LP. A round
    that would pass it drops the kept cuts that have been idle longest
    (never an active one), then takes fewer new cuts.
  - `gomory_candidates=None`: the number of tableau rows a round tries
    for Gomory cuts (until now always `2 × max_cuts_per_round`).

  On bab5 (20 rounds, `max_cuts_per_round=500`), slack cuts kept for 10
  rounds grew the LP to about 3,300 cut rows, 2,400 of them zero-half
  cuts, and a round slowed from about 5 s to 35 s.
- Restarts in `jm.solve` (`restarts=5`, the most; `0` turns them off).
  Once reduced-cost fixing of the root box has fixed 2.5% of the integers
  free at the start of a round (at the root, after its heuristics) or 10%
  (in the tree), the search starts again from that box, as HiGHS does:
  coefficient tightening, probing, the root LP, the cut rounds and the
  root's heuristics are redone over the smaller box; the incumbent,
  pseudocosts, conflict pool and symmetry rows carry over, the cuts that
  were tight or had a dual at their last solve join the searched MIP's
  rows (so the new root starts from about their bound), and the bound
  reached so far stays as a floor. `result["restarts"]` and
  `result["restart_log"]` report them. HiGHS restarts four times on bab5
  (20,508 → 11,243 columns); Jaddle's root reduced-cost fixing there fixed
  up to 14% of the integers.
- Symmetry breaking in `jm.solve` (`symmetry="auto"`: on when igraph is
  installed, `pip install jaddle[symmetry]`). `jm.symmetry_generators`
  finds the MIP's column symmetries over the root box as automorphisms of
  a coloured graph with bliss (through igraph), each checked exactly;
  `jm.orbitopes` assembles the ones that swap blocks of columns into
  orbitopes; `jm.symmetry_rows` breaks each at the root, keeping an optimal
  solution: packing orbitopes by `x[i, j] = 0` for `j > i` and
  `x[i, j] <= Σ_{k<i} x[k, j−1]`, others by ordering the columns' sums.
  The rows join the searched MIP (as coefficient tightening's do);
  incumbents are checked against the MIP as given. `result["symmetry"]`
  reports it. On bab5 bliss takes 0.02 s and finds 5 two-column orbitopes
  of 440 or 446 binaries (4,412 columns, none packing): 5 rows. A 600 s
  run found 104 strong-branching fixings (22 without), but its 20-round
  root bound was −108,874 (−107,344 in the run without), so it ended at a
  2.66% gap.
- `jm.solve(max_tree_cuts_per_round=10)`: the most cuts a tree cut round
  (`tree_cuts`) adds, until now fixed at 10. The pool reserves room for at
  least two rounds' worth beyond the root's cuts. On a generalised
  assignment test model, 40 a round adds 40, 25 and 32 in its first three
  rounds.
- `jm.solve(tree_cut_rows=None, tree_cut_nnz=None)`: the size of the tree
  cut pool (cuts, the root's included, and their nonzeros), until now
  fixed at twice the root's. With only `tree_cut_rows`, the nonzeros
  scale with it. `result["tree_cuts_dropped"]` counts violated tree cuts
  left out for want of room, and the log's cut lines show the pool's
  cuts and nonzeros. On a generalised assignment test model with 40 cuts
  a round, the default pool fills and drops 156 cuts; with
  `tree_cut_rows=1000` it drops none.
- `jm.solve` zero-half cuts (`zero_half_cuts=True`, family `"zerohalf"`).
  `jm.zero_half_cuts` separates {0, ½}-Chvátal–Gomory cuts: half the sum of
  a set of rows with integer coefficients on integer variables, rounded
  down, with each variable measured from its nearer bound. The sets come
  from Gaussian elimination over GF(2) on the parities of the tight rows
  (packed 64-bit words), as in HiGHS's mod-k separator with k = 2. Root and
  tree rounds separate them from the LP's rows and the cuts in it. On
  bab5's root, with exact LPs and 20 rounds, they take the bound with the
  other families from −111,209 to −107,410, past HiGHS's root bound
  (−107,454); alone they reach −111,545 in 4 s.
- `jaddle.jaddle_stochastic`: stochastic saddle-point optimisation for
  convex problems whose objective and constraints are means over data.
  `JaddleCPStochastic` takes each term as a per-example function
  `fn(x, example)` with its data (a pytree with a leading example axis),
  plus optional deterministic parts (`*_det`). `js.solve` runs
  `jc.solve`'s algorithms on minibatch gradients of the Lagrangian
  (`batch_size`; every gradient within one iteration shares its minibatch),
  with SVRG variance reduction by default (`variance_reduction="svrg"`: an
  exact pass per epoch anchors the estimates). `variance_reduction=None`
  gives plain stochastic gradients, with a `step_decay` that shrinks the
  updates but not their exploration. The convergence test, restart merits,
  primal-weight initialisation and gradient scales use the full problem
  (`JaddleCPStochastic.full_cp`, `eval_chunk_size` for data that does not
  fit in one pass), so `"certificate"` certifies the full problem. The
  default `update_mode` is `"extragradient"`: `"alternating"` and `"pdhg"`
  are not contractive and can diverge when constraints are sampled. On
  fairness-constrained logistic regression with 200,000 examples, it
  certifies at 1e-5 in 1.3 s on CPU, where `jc.solve` takes 2.7 s.
- `jc.GradientOracle`: the hook through which `jc.solve`'s epoch loop takes
  stochastic gradients.
- `jm.solve` clique cuts (`clique_cuts=True`, family `"clique"`).
  `jm.ConflictGraph` builds a conflict graph on the binaries once from the
  rows over the root box (two literals conflict when a row cannot hold with
  both at 1), storing each row's clique and its other conflicts as edges.
  Root and tree rounds grow cliques greedily from the LP point's positive
  literals and lift them with literals at zero. On bab5 the graph takes
  0.2 s; on exact LPs the clique cuts alone take the root bound from
  −115,370 to −113,411 in 56 cuts, and they add about 1,000 to it alongside
  the other families.

### Fixed

- Batched search's device kernels (`_ChildKernels`, and strong
  branching's `_StrongKernels`) recompiled at every tree cut refresh: their
  row data had the cut block's exact nonzeros, which a refresh changes.
  The data is now padded to the block's capacity (a free row of ones,
  `_propagation_data(nnz_capacity=...)`), so a refresh reuses the compile.
  On ns1830653 the child kernels were rebuilt 14 times a minute (about 16 s
  of compiling in a 3-minute run); now once (811 → 889 nodes in a minute).
- A `mip_start` with `presolve=True` no longer leaves hybrid node
  selection diving for the whole search. The start sets the reduced
  search's cutoff, but its point is not in the reduced MIP's columns, so
  the search had no incumbent and dived for one as if it knew no
  solution. Its bound stayed near the root's (on ns1830653 started at the
  optimum: 12,378 after 6,305 nodes). That search now plunges from the
  best bound as with an incumbent (`cutoff_from_start`). Sub-MIPs still
  dive.
- `MIP.violation` and `MIP.is_feasible`, and with them every incumbent
  check in `jm.solve`, now measure each row's violation against its own
  `1 + |b_i|`. Before, every row's was divided by `1 + ‖b‖∞`, so one large
  right-hand side excused large violations of every other row. On map06
  (one right-hand side of 5.1e7) the root rounding was taken as an
  incumbent at -402.49 against a known optimum of -289, with 7,174 rows
  violated by up to 0.32, and the search stopped as "optimal". The jump
  heuristic's row tolerances (`_jump_rows`) and the repair's violated rows
  (`_violated_rows`) use the same per-row measure.
- HiGHS's implicit integers now load as continuous columns. Presolve marks
  continuous columns that some optimal solution has integral
  (`kImplicitInteger`). They were loaded as integers, so a node LP point
  counted as integral only if they were integral too, and the search
  branched on them.
  - On ns1830653 they are 134 of the 592 columns after presolve. The model
    has 171 continuous columns and 1,458 binaries, and presolve leaves
    "458 binary, 134 implied int., 0 continuous".
  - No node LP ever gave an incumbent, and they took 11 of 32 branchings
    in a traced plunge, most at x = 0.5. HiGHS improves its incumbent there
    mostly from integral node LPs.
  - `MIP.implied` now marks them, carried through `with_rows`, coefficient
    tightening, sub-searches and restarts. They count as integral only for
    the objective step (`objective_step`): ns1830653's are all costed, and
    its objective still has step 1, as HiGHS reports.
- Plunges and depth-first dives now follow the LP point's rounding
  direction. `branch` compared each child's `down` flag with `prefer_up`,
  which put the wrong child last, so the plunge child (and, in a dive, the
  child popped next) was the one against the LP value. On ns1830653
  plunges went up at x = 0.08 and their bounds climbed by 500–1,000 a
  step, from 12,598 to 31,039. In 891 nodes no plunge reached an integral
  leaf, and the root incumbent (35,622) never improved. HiGHS improves
  its incumbent mostly from integral node LPs at the bottom of its
  plunges, and reaches the optimum (20,622) in 236 s.
- The plunge child, and in a dive the child taken next, is now the one
  with the higher `(1 + inferences) / (1 + cost / unit)`:
  - `inferences` is the number of bounds the child's propagation tightened
    beyond the split (now kept as `_Node.inferences`);
  - `cost` is its estimated bound gain: its bound (from the parent's
    duals or strong branching), plus its pseudocost gain once both
    directions of the variable have observations;
  - `unit` is the mean pseudocost gain observed so far.

  Equal scores go to the lower estimated bound, then to the rounding
  direction (within 1e-9, relative). `jm.solve(plunge_child=...)` picks
  the rule: `"score"` (the default), `"estimate"` (the lower estimated
  bound, then rounding) or `"rounding"` (the LP point's direction only).
  It was chosen while implicit integers still loaded as integers, so it
  has not been compared on ns1830653. A child that fixes many variables
  reaches an integral point in fewer steps. On ns1830653, plunges that
  kept to the cheaper child still had about 100 fractional integers at
  depth 27. Most of its branchings are at x = 0.5, where rounding says
  nothing.

### Changed

- Batched node LPs are truncated by default: `batch_epochs` 10 → 2, and
  `node_max_epochs` `200` → `None`, under which a node gets its one batch
  call and branches on its point instead of going back to the queue (its
  Lagrangian bound holds at any duals). Pseudocost gains use that bound
  when the LP did not converge. A node with every integer fixed still gets
  up to 200 epochs, so it closes proven. `node_max_epochs` given keeps the
  old continuous batching; serial node LPs, dives and the pump keep 200.
  On ns1830653 (GPU, batches of 8, 60 s): 16 → 147 nodes a second, bound
  13,555 → 15,239. The solving report's `Nodes` row gives the tree's node
  rate, and the result `"tree_seconds"`.
- Batched search is pipelined (`pipeline_batches`, default `True`): the
  host evaluates one batch (bounds, tree cuts, heuristics, branching)
  while the device solves the next, and the batch's children are built on
  the device after it, reaching a batch two steps later. The LP and child
  calls go through a device thread: XLA drives their data-dependent loops
  from the host on a GPU, so a call returns only when its work is done,
  and dispatched from the search's own thread it overlapped nothing. In
  flight nodes count in the global bound; a batch solved before a tree cut
  refresh has the replaced slots' duals zeroed (`stale_free`, shared with
  `fit_warm`). On ns1830653 (GPU, 128 a batch, repeatable runs): 440 →
  523 nodes a second; with the background heuristics on, about 630-660.
  Tree cut separation on a background thread was tried and dropped: the
  separators are Python-heavy, and contending for the GIL halved the rate.
- `batch_size` defaults to `"auto"`: 128 on a GPU or TPU, 32 on a CPU. A
  batch's warm starts are stacked and cast on the host and sent once per
  array (member by member, they took half of `solve_batch` at 128), and
  bulk rounding's row data is padded like the child kernels' (a tree cut
  refresh recompiled it). On ns1830653 (GPU, 60 s): 8 a batch 147 nodes a
  second, 32 298, 128 394, bound 14,560 (HiGHS: 14,543 after 180 s).

- A node's background rounding that fails is followed, in the same job,
  by an improving feasibility jump from the node point in its box, below
  the cutoff, for `node_jump_seconds` (default 1; `"J"`;
  `result["background_jumps"]`). On ns1830653 a node point has about 200
  of its 458 integers at 0.5: every rounding failed (67 of 67, with or
  without the cutoff row), while a 1 s jump beat the incumbent from 2 of
  30 node points.
- Every node's LP point is rounded by fix-and-propagate on the background
  `"round"` thread (`parallel_rounding`, on by default, with
  `parallel_heuristics`; `result["background_roundings"]`), beside the
  node LPs; a point is skipped while the thread is busy. The root's and
  cut rounds' background roundings follow `parallel_rounding` too, not
  `fix_and_propagate` (off by default, so they had not run). A node's
  LP point is rarely integral (on the tests' MIPs, a median of 10
  integers more than 0.01 off), so near-integral checks alone found none.
- Tree cuts check the cut pool every node (`tree_pool_every`, default 1;
  `result["tree_pool_refreshes"]`): violated pooled cuts go into the LP's
  cut block between the full refreshes (separation too) every
  `tree_cut_every` nodes, as HiGHS checks its pool at every node. Members
  a pooled cut cuts off are re-solved before they branch, as after a full
  refresh. Both kinds share `tree_cut_share` of the tree's time. The
  pool's row block is now rebuilt only when its set of cuts changes.
- The global cut pool takes every candidate a root or tree round
  separates that its point violates, not only those chosen for the LP, as
  HiGHS's pool does. The tree's refreshes have more to take back, and the
  log's `Cuts` column (the pool) now compares with HiGHS's.
- `jm.solve`'s verbose log follows HiGHS's MIP log. The progress table
  has HiGHS's columns (`Src`, `Proc.`, `InQueue`, `Leaves`, `Expl.`,
  `BestBound`, `BestSol`, `Gap`, `Cuts`, `InLp`, `Confl.`, then PDHG
  epochs and time), printed with a source legend at its first line. The
  run ends with a "Solving report" block. The status lines that printed
  mid-table are gone (tree cut room, round and repair, root heuristics,
  root dives, root strong branching, root reduced-cost fixing, conflict
  graph, implied bounds), as are the tree cut refresh (`C`) lines.
- Node LP points close to integral are tried as incumbents
  (`near_integral_tolerance`, default 1e-2, `"T"`; `result["near_integral"]`).
  A float32 PDHG point at 1e-4 without node crossover rarely passed the
  integrality test (1e-5), so `T` incumbents had stopped appearing.
- `jm.solve`'s root cut loop runs more rounds, with primal heuristics
  beside them.
  - The loop judges progress only once three rounds have run (the test,
    meant for three rounds, had judged the first round alone), and, with
    an incumbent, against the gap to it rather than the objective.
    rmine13's root is 0.27% of its objective from the best known value,
    so the loop stopped after one round where HiGHS kept cutting.
  - The root heuristics run on the first root LP, before the cut rounds,
    and again after them (one shared `heuristic_seconds` budget). Each
    round from the second rounds its point (fix-and-propagate, and bulk
    rounding while there is no incumbent), and with `parallel_heuristics`
    the improving jump runs on its background thread during the rounds.
    Before, the first incumbent came only after the cut loop.
  - With `parallel_heuristics` the rounds do not wait for these: the first
    root LP's fix-and-propagate and its two jumps, and each later round's
    fix-and-propagate, run on background threads (a new `"round"` lane
    beside the `"jump"` lane), as the improving jump does beside the node
    LPs. Bulk rounding and the pump run on the device, so they wait for
    the root heuristics after the rounds.
  - `history[0]` is now usually an incumbent from before the cuts, at the
    root bound without them.
  - The verbose log no longer prints a `Cut round` line per round; the
    solving report's `Cuts` row still gives the cuts in the LP by family.
- Batched node LPs (`batch_size > 1`) and strong-branching children start
  from their parent's PDHG step sizes (`k`, `eta`), and each node keeps its
  own final ones for its children. Before, the batched solver dropped them,
  and every node LP re-learned them from the defaults.
- `jm.solve` no longer runs infeasibility detection (`detect_infeasibility`)
  in root cut rounds, after them, when compacting the cut block, or on node
  LPs that stop unconverged. Its chunked solves and host-side ray checks
  (a scipy least-squares fix over the whole matrix) cost more than the
  re-solves themselves on large LPs. Each of these is now a plain warm
  `jl.solve`; an LP made infeasible by cuts or branching stops when its
  Lagrangian bound passes the cutoff, and an unconverged node keeps its
  bound and branches on its point. Only a root LP that stops unconverged
  is still checked. Farkas proofs from detected rays are no longer learned
  (the `"farkas"` count in `conflicts` stays 0).
- `jm.solve` searches with Jaddle's own LPs only: the root, its cut rounds
  and every node LP are PDHG solves, batched on the device. HiGHS stays
  for crossover (`jl.crossover`: Gomory cut rounds, `root_crossover`,
  `node_crossover`), and for reading models and presolve/postsolve.
  - Why: the goal is very large MIPs, solved fast. HiGHS inside the
    search serialised the tree in Python (one node LP, its basis and its
    solution copied in and out at a time), its sub-MIPs and simplex cut
    rounds competed for the CPU, and it could not use Jaddle's GPU root
    LP.
  - Removed options: `node_lp_solver`, `node_lp_threads`,
    `simplex_cut_rounds`, `cutoff_probing`, `cutoff_probing_share`,
    `cutoff_obbt`, `cutoff_obbt_share`, `highs_incumbent_seconds`,
    `rins_solver`, `node_cuts`, `node_cut_rounds`, `node_cuts_per_round`,
    `node_cut_rows`, `node_cut_age`, `node_cut_share`, `node_cut_max_nnz`,
    `node_cut_plunges`, `node_pool_cuts`, `node_cut_separators`. Removed
    functions: `jm.highs_incumbent`, `jm.highs_submip`, `jm.highs_rins`,
    `jm.highs_rens`, `jm.highs_round_repair`; `gomory_cuts` loses `highs=`.
    Removed results: `node_lp_solver`, `node_lp_solves`,
    `node_simplex_iterations`, `node_lp_seconds`, `node_lp_fallbacks`,
    `node_basis_restores`, `simplex_rounds`, `cutoff_probing_*`,
    `cutoff_obbt_*`, `node_cut_*`, `parallel_steps`, `parallel_nodes`,
    `highs_incumbent_calls`.
  - RINS and RENS are Jaddle sub-searches (`jaddle_rins`, `sub_search`);
    RENS defaults to 5 s on MIPs with at most 10,000 nonzeros, else off.
    Round and repair tries each rounding through `try_incumbent`, whose
    PDHG LP solves for the continuous variables. A `mip_start` under
    presolve is completed the same way. The background lane runs the
    numba improving jump only. `branching="auto"` is `"pseudocost"`.
  - Root cut retention: a cut leaves the LP once it has been idle (slack,
    with a zero dual) for `cut_age` rounds in a row (default 10; was
    `simplex_cut_age`, for HiGHS's simplex rounds only). This replaces
    dropping a cut after two idle rounds (PDHG) or as soon as it was
    basic (crossover), which cycled between optimal vertices on degenerate
    LPs. Every root and tree cut also joins a global cut pool (`_CutPool`,
    the newest 10,000).
- Tree cuts are on by default and run batched (`tree_cuts=True`). Between
  solving node LPs (a batch, or one node) and evaluating them, every
  `tree_cut_every` nodes, the LP's fixed-capacity cut block is refreshed
  from all of their points (`_BranchAndBound.refresh_cuts`):
  - slots idle at every point age; pooled cuts any point violates come
    back, and new cuts are separated (the root's separators and zero-half,
    over the root box) at the `tree_cut_points` lowest-bound points
    (default 4);
  - at most `max_tree_cuts_per_round` go in, none a near-duplicate, into
    free slots or in place of cuts idle for two refreshes;
  - members a new cut cuts off are solved again against it before they
    branch, up to `tree_cut_rounds` times (default 1); their pseudocosts
    use the LP value before the cuts;
  - the results just solved have the duals of replaced slots zeroed, so
    their bounds hold for the new rows, and an open node's warm start has
    them zeroed when it is solved (`fit_warm`, by block version);
  - refreshes take at most `tree_cut_share` (default 0.25) of the tree's
    time; cuts denser than `tree_cut_max_nnz` are left out.
  New results: `tree_cut_refreshes`, `tree_cut_requeued`,
  `tree_cut_pool_hits`, `tree_cut_skipped`, `tree_cut_seconds`,
  `tree_cut_families`, `cut_pool`. On a 6×30 generalised assignment
  model (batches of 4, a refresh every node) the search took 21 nodes
  instead of 251.
- Batched node LPs run through `jl.solve_many`, which takes the LP's rows
  as data (see Added), so a refreshed cut block of the same capacity never
  recompiles them. The device kernels for children and strong branching
  swap in the new rows' data the same way (`set_mip`).

- A node whose LP point is integral but does not settle it (the point
  fails the feasibility check, or its LP did not converge) is split on a
  free integer instead of being closed on its LP bound. Preferred is the
  integer in a broken row of the MIP as given with the largest
  `|coefficient|`, else the one with the largest `|reduced cost|`. The
  split is half a unit from the point's value, and no pseudocost is
  learned from it. Closing it put its bound into the global bound for
  good: in a bab5 run, a node closed at −106,162 against an incumbent of
  −106,018 held the gap at 0.14% at least, and its other integer points
  were never searched. Only a node with every integer fixed is still
  closed (`"unresolved_nodes"`). New result: `"integral_splits"`.
- With batched node LPs, `"nodes"` (and the log's node count, and
  `max_nodes`) counts nodes finished. A node LP sent back unconverged
  for more epochs (`batch_requeues`) used to count once per slice, so
  with `batch_epochs=10` and `node_max_epochs=200` one node counted up
  to 20 times. On bab5 with `batch_size=64` the log showed 115 nodes
  with one open at depth 1: a few shallow nodes, each solved slice by
  slice.
- Faster root cut rounds, with the same cuts. On bab5 (20 rounds,
  `max_cuts_per_round=500`), a profile put the rounds at about 370 s:
  Gomory cuts 105 s, the re-solves 89 s, `select_cuts` 75 s, the
  separators 74 s (cover cuts 60 s), and rebuilding the searched MIP's
  device LP every round 44 s.
  - `select_cuts` takes a block's cosines from one Gram matrix
    (`_gram`), computed with dense BLAS products over column chunks when
    the cuts are dense (bab5's Gomory cuts use about half its 20,508
    columns). Before, it ran one sparse product per chosen cut, each over
    all of the block's nonzeros. On the 20 rounds' recorded candidates it
    took 7.4 s instead of 40.8 s, and chose the same cuts.
  - `cover_cuts` returns at once when the binaries are integral at the LP
    point and fit the knapsack: no valid cover inequality can cut such a
    point off.
- `jm.solve` solves the root LP to convergence with one
  `jaddle_linear.solve` call (within `root_max_epochs`; `None`, the
  default: no limit) instead of `detect_infeasibility`, whose chunks of
  doubling length with a check between them cost a feasible root about
  2.5×: on bab5's root 0.8 s and 24 epochs against 0.3 s and 17, on
  neos-4306827-ravan's 0.7 s and 20 against 0.3 s and 16 (compiled). The
  infeasibility check now runs only on a root LP that stops unconverged
  with time left, so without an epoch limit an infeasible or unbounded
  root LP runs until `max_seconds`.
- Faster root cut rounds; the cuts are unchanged. bab5's cut rounds take
  84 s instead of 141 s:
  - batched c-MIR and flow cover searches size each call to at most
    256 × 1,024 padded entries (`_SEPARATION_ENTRIES`), so one wide base
    no longer pads a whole 256-row chunk. bab5 had one 5,538-term base in
    a 256 × 16,384 call, nine times all the others' entries; c-MIR time
    went from 42 s to 5 s.
  - `jm.gomory_cuts` computes its tableau rows in blocks of 64 (one solve
    with the factors and one product with Aᵀ a block, the rest
    vectorised), from 35 s to 15 s.
  - `jm.select_cuts` takes its cosines a block of candidates at a time.
- `jm.solve`'s `max_cuts_per_round` default is 100 (was 10). With 10 a
  round, the strongest cover cuts took every slot on bab5 and no Gomory cut
  got in. With clique cuts, 100 takes bab5's root bound from −113,254 to
  −111,358 (357 s instead of 47 s) and ns1830653's from 10,621 to 11,622,
  HiGHS's root bound (22 s instead of 12 s). The tests already pinned 100.

### Fixed

- `jc.solve(verbose=True)` no longer fails with an index error when a
  restart is logged with `diag_adapt=True` but the adaptive step off.
- `js.solve`, and `jc.solve` on `JaddleCPStochastic.full_cp()`, pass the
  data to their compiled programs as an argument. Before, every program
  embedded it as a constant, so a 1.6 GB dataset (200,000 × 1,000) built a
  3.2 GB program, overran the compilation cache's 2 GiB limit and the GPU's
  memory, and took 79 s to solve instead of under 7 s. Terms given the same
  array now also share one device copy of it, rather than one each.

### Examples

- `examples/stochastic/fair_logistic_regression.py` now has 1,000 features
  (990 skills, 10 weak proxies) for 200,000 applicants, and solves the
  unconstrained model as well as the fair one. On a laptop GPU each
  stochastic solve takes 2–7 s (compilation included) and `jc.solve` 22 s.
- `examples/stochastic/risk_constrained_kelly.py`: risk-constrained Kelly
  betting over 2,000,000 scenarios with rare crashes, from minibatches. The
  drawdown limit holds out of sample, where fits to 1,000 scenarios break
  it. On a CPU the stochastic solves take 2.5 s and 6.5 s and `jc.solve`
  40 s.

## 0.3.0

### Added

- Round and repair in `jm.solve` (`round_repair=True`, `round_repair_every`,
  `round_repair_seconds`), marked `U`. An LP point's integers are rounded
  up, to nearest and down (`jm.integer_roundings`, snapping near-integral
  PDHG values by `100·lp_tolerance` first), and HiGHS solves the rest with
  them fixed (`jm.highs_round_repair`: presolve leaves an exact LP over the
  continuous variables), keeping only improving points. It runs on the
  root LP (its exact vertex first, when the root is crossed over), on the
  LP points of the root's strong children of its branching variable, and
  every `round_repair_every` nodes (default `heuristic_every`). In the tree
  it runs on the background HiGHS lane with `parallel_heuristics`, else
  within `heuristic_effort`. On buildingenergy's presolved model, rounding
  up and repairing gives 33,325 from the root vertex in 0.6 s, and 33,285.6
  from the sizing variable's up child (optimum 33,283.85). RENS gave 33,747
  after 190 s. Rounding to nearest, as `try_incumbent` does, gives 33,688
  there, and its PDHG repair (`repair_max_epochs=20`) is far from converged
  on a 145,000-variable LP.
- Mixed-integer LPs through CVXPY: `JaddleSolver` is now `MIP_CAPABLE`, and
  a problem with `integer=True` or `boolean=True` variables is solved by
  `jm.solve` (options of `problem.solve` pass through; `tol` sets
  `lp_tolerance`). Boolean columns get their 0/1 bounds, budget stops give
  `USER_LIMIT` with the incumbent, and `extra_stats` holds the bound and
  gap. No duals. Mixed-integer QPs, and mixed-integer problems on
  `jcv.solve(qp_route=False)`, raise `SolverError`. New example
  `examples/mip/cvxpy_facility_location.py`.
- Root strong-branching sweep in `jm.solve` (`root_strong_candidates`,
  `"auto"` = `strong_candidates`; `root_strong_epochs`, default
  `strong_epochs`). Before the root branches, the fractional integers with
  the largest `jm.branching_impact(mip) · f(1 − f)` (column length times
  `1 + |cⱼ|/c̄`) get both child LPs in one vmapped call. That seeds their
  pseudocosts, so `branching="pseudocost"` no longer starts most-fractional
  among variables that cannot move the bound. Reliability branching also
  ranks its unreliable candidates by score times impact. On buildingenergy,
  branching on the one fractional sizing variable (35,000 rows) takes the
  LP bound from 33,246 to the optimum, 33,283.8; the 8,000 fractional
  hourly integers (3 rows) each gain about 0. The sweep (8 candidates, 50
  epochs) ranks it first by a wide margin, in 28 s on a laptop GPU. Child
  bounds that are not rigorous only score; they neither raise nor close.
- `root_crossover` in `jm.solve` (`"auto"`: when the PDHG root bound is not
  rigorous). The root LP is crossed over to an exact vertex (reusing RENS's
  crossover), and its duals bound the root and drive root reduced-cost
  fixing. Root fixing now also runs once before the root branches, with
  the root heuristics' incumbent. Reduced costs at the vertex that point at
  an infinite bound and are round-off (at most `1e-9·(1 + max|c|)`) are
  zeroed. On buildingenergy the crossover takes 2 s and gives a rigorous
  33,246.2 (HiGHS's LP optimum), where the PDHG bound dropped 8,209
  reduced costs and gave 33,247.9, above the LP optimum. Reduced-cost
  fixing had been skipped for want of a rigorous bound; with exact duals,
  the RENS incumbent fixes the two dearest sizing variables to 0. Node
  crossovers (`node_crossover`) clean their vertices the same way, and
  their rigorous bound now wins over a PDHG bound that is not.

- `parallel_heuristics=True` in `jm.solve` runs the CPU heuristics on
  background threads while the main thread keeps the device busy with
  node LPs. HiGHS's RENS, RINS and incumbent search share one thread, one
  job at a time; the numba improving jump has another and runs in 5 s
  slices, each from the incumbent of its time. The search checks finished
  jobs' points between nodes. Background RINS takes no time from the
  tree, so `heuristic_effort` no longer limits it. Runs then depend on
  timing, so it is off by default. On academictimetablesmall with the
  example's settings (120 s, `batch_size=1`), the incumbent reached 1,071
  against 1,683–2,502 serially, at the same node rate. The result reports
  the jobs under `"parallel_heuristics"`. `highs_submip` and
  `highs_incumbent` take a prebuilt HiGHS `model` and a `stop` event, and
  `feasibility_jump` takes `stop` (numba).
- Incremental feasibility jump (`jaddle._jump_numba`, `pip install
  jaddle[fast]` for numba). It moves one variable a step and updates only
  that variable's rows: their activities, the in-place scores of their
  two-valued variables, and the jump values of the rest. HiGHS does the
  same. A step costs about the nonzeros of those rows, against a pass and
  a sort over every nonzero for the device jump. On academictimetablesmall
  (230,000 nonzeros) a move takes 1.5–3 µs, and 6 of 8 seeds find a
  feasible point in 0.1–0.8 s from zero. The device jump took 12 s to over
  90 s on a laptop GPU, and 85 ms a step on the CPU. `jm.feasibility_jump`
  and `jm.solve` take `backend`/`jump_backend` (`"auto"`, `"numba"`,
  `"jax"`); `"auto"` uses numba when it is installed. Under numba `steps`
  counts single moves, so the pump's and the tree's short jumps
  (`pump_jump_iterations`, `tree_jump_iterations`, now `None` by default)
  get `5·(n + m)` moves, at least 10,000. With JAX they keep 3000 steps.
- `jm.feasibility_jump(improve=True)` (numba): after each point it finds,
  the objective row `c·x <= cutoff` drops below that point by
  `improve_step` (the objective step, else 1e-4 relative), and the search
  goes on with its weights. It returns the best point. `jm.solve` gives the
  root heuristic time left after an incumbent to such a jump from it, and
  the tree heuristics' jumps improve the same way. On
  academictimetablesmall, with the example's settings (10 s of
  heuristics), the first incumbent went from 5,611 (from HiGHS, at 28 s)
  to 3,595 from Jaddle's jump at 11 s, then 1,509 at 14.5 s. Before, the
  run was still at 5,153 after 180 s; HiGHS alone has 4,562 after 120 s.

- `node_precision` (`jm.solve`, or `node_lp_options={"precision": ...}`):
  node LPs run at their own precision profile, apart from `precision`.
  Serial and batched node solves and strong branching's child LPs use it.
  The root LP, cut rounds, heuristic LPs and infeasibility checks stay at
  `precision`. Warm starts are cast between the two. For example,
  `precision="float64", node_precision="float32"` gives an accurate root
  and cheaper nodes.
- Node crossover (`jm.solve(node_crossover=True)`, opt-in). Every
  `node_crossover_every` (1) nodes the LP bound does not close, HiGHS
  crosses the node LP's PDHG point over to an optimal vertex
  (`jl.crossover`, at most `node_crossover_seconds` (2) a call). The vertex
  is used for the integrality test, so an integral vertex becomes a `T`
  incumbent as in HiGHS's "evaluate node", and for branching and the
  heuristics. Its duals' bound replaces the node's when higher. Results
  report `node_crossovers`, `node_crossover_vertices`,
  `node_crossover_integral` and `node_crossover_seconds`.
- GPU tree heuristics (`jm.solve(tree_heuristics=True)`, opt-in). Once there
  is an incumbent, every `tree_heuristic_every` (20) nodes, the node's LP
  point is bulk rounded and, if that finds nothing better, the feasibility
  jump runs from it (`tree_jump_iterations`, 3000 steps), within
  `tree_heuristic_share` (5%) of the elapsed time; each call stops once it
  has used the share left (at least 1 s). Before, the GPU
  heuristics ran only at the root, until the first incumbent. Results
  report `tree_heuristic_calls`, `tree_heuristic_finds` and
  `tree_heuristic_seconds`.
- `jm.feasibility_jump(cutoff=...)`: adds the row `c·x <= cutoff`, so the
  jump looks only for points better than an incumbent. The objective row is
  left out of the jump's one-move-per-row rule, so moves still batch.
  `data=` reuses the device arrays between calls.
- `node_lp_options` (`jm.solve`): `jl.solve` options for node LPs only, for
  example `{"iterations_per_epoch": 64}`. They sit over `lp_options`, which
  still applies to every LP, and over `node_lp_tolerance`. They reach serial
  and batched node LPs and strong branching's child LPs. A key that batched
  LPs (`jl.make_solver`) cannot take raises instead of being dropped. Fix:
  batched search (`batch_size > 1`) ignored `node_lp_tolerance`, in node LPs
  and strong branching alike; it now uses it.
- Faster node LPs in batched search.
  - **Continuous batching** (`batch_epochs=10`). A batched node LP runs at
    most this many epochs per call. An unfinished one goes back to the
    queue, warm-started, until `node_max_epochs` in all, so one slow member
    no longer holds its batch: the share of member-epochs lost to lockstep
    fell from 52% to about 30% on ns1830653.
  - **Root-box cutoff.** No feasible point has `c·x` above the objective's
    maximum over the root box, so the cutoff starts just above it (when
    finite). Infeasible node LPs then stop on their bound before there is
    an incumbent, where one used to run all 200 epochs and hold its batch
    for 1.8 s. On ns1830653, 1,047 nodes stopped this way before the first
    incumbent, and batches took 112 ms on average.
  - Device time per node LP after an incumbent, `batch_size=16` before →
    `batch_size=32` now: ~12 → ~6 ms. A batch of 32 costs little more than
    one of 16 on a laptop GPU; 64 is no better per node.
    `examples/mip/miplib.py` now batches 32. `batch_retries` is gone,
    replaced by the epoch budget.
- Early stopping for batched node LPs. `jl.make_solver(bound_stop=True)`'s
  solve function takes a `bound_target`: a member stops (`stop_code` 4, not
  converged) once its Lagrangian bound reaches the target, as
  `solve(bound_target=...)` does. Under `vmap` the target can be one for the
  batch or one per member. Batched tree search (`batch_size > 1`) passes
  the node target, so `node_bound_stop` now works there too, and so does
  strong branching's batch. Batched search also no longer builds a node LP
  for every member (only for the rare `detect`), and puts unconverged
  members back for another batch before a serial infeasibility solve. ns1830653, `batch_size=16`, GPU, 150 s: 8.1 → 27.9
  nodes/s, with the device time per node down from ~92 ms to ~12 ms; the
  host is now the larger share.
- Device-side children for batched search (`children_backend="auto"`: on
  above 10,000 nonzeros; `jm._ChildKernels`). The members of a batch are
  split together. One jitted call builds both children of every member,
  propagates them (`_propagate_jax`) and bounds them by the member's duals.
  `branch()` then does only the conflict pool, pruning and the queue.
  ns1830653, as above: 27.9 → 32.9 nodes/s, branching 8.4 → 2.7 ms a node,
  bound after 150 s 13,619 → 14,463. Batching the tree's roundings into one
  bulk rounding (`batch_roundings=True`) is opt-in: it took ~1 s a batch,
  against ~55 ms a call for the classic fix-and-propagate.
  `bulk_fix_and_propagate` takes `boxes=` (one per start), `pad_to=` and
  `propagator=`.
- Primal heuristics after cuOpt's GPU primal heuristics (Çördük et al.,
  2025).
  - **Root probing** (`probing=True`, `probing_seconds`,
    `probing_max_variables`, `probing_backend`; `jm.probe`,
    `jm.ProbingCache`). Each integer variable's two sides are propagated.
    An empty side fixes the variable, and otherwise all bounds tighten to
    the hull of the two sides. Conflict-prone variables go first. Above
    10,000 nonzeros, chunks of variables run in one vmapped JAX call.
    On misc07 it fixes 21 binaries, on p0201 6, and on fixnet6 it tightens
    483 bounds, each in under a second; it never changed the optimum on the
    19 models checked. It stops after `probing_max_useless=1000`
    variables in a row that change nothing. On fiball, probing all
    32,399 variables took 11 s for one tightened bound; it now stops
    after 1,088 variables, in 0.9 s, with the same result.
  - **Bulk fix-and-propagate** (`bulk_rounding=True`, `bulk_starts=4`;
    `jm.bulk_fix_and_propagate`). It runs after the classic one at the root
    and in the pump, marked `"B"`. Bulks are √(free) variables in
    implied-slack order. Two random roundings per bulk are screened by the
    probing cache and propagated together. Several starts run side by side,
    alternating two orders, because each suits different models: it finds
    points on lseu where the classic one finds none, and the classic one
    finds points on some models where it finds none.
  - **Fused pump** (`pump_jump_iterations=3000`, `pump_jump_share=0.2`).
    Each rounding the pump rejects gets a short feasibility jump, and a
    cycling pump continues from the jump's near miss. New result keys:
    `pump_jumps`, `pump_jump_finds`, `probing`.
  - **`repair_share=0.2`.** `repair` of a near-feasible jump now gets at
    most this share of the heuristic time left, instead of all of it. On
    ns1830653 it used to take the whole budget, so the jump from the bounds
    nearest zero never ran. Now that jump finds an incumbent (136,622) at
    29 s of a 90 s heuristic budget, where before none was found.
  - `benchmarks/benchmark_primal.py` measures root-heuristic coverage and
    primal gap on MIPLIB 2017. It has not been run on the full set yet.
- Reliability branching, opt-in (`branching="reliability"`,
  `reliability_threshold=4`, `strong_candidates=8`, `strong_epochs=50`,
  `strong_screen=32`, `strong_max_depth`, `strong_backend="jax"`).
  Variables whose pseudocosts have fewer than `reliability_threshold`
  observations per direction are strong-branched. Strong branching runs as
  one device pipeline (fixed shapes, so it compiles once), dispatched
  before the node's heuristics and read back after them:
  1. Both children of up to `strong_screen` candidates are propagated in
     JAX (`_propagate_jax`, matching `BoundPropagator`) and bounded by the
     node's duals.
  2. The best unreliable candidates get child LPs in one vmapped call.
  3. The children's Lagrangian bounds are computed on the device.

  Closed children fix their variable to the other side, and the node's
  bound rises to the best candidate's lesser child bound. Gains (the
  strong-branching scores and the pseudocost updates) are measured on
  unrounded bounds. `strong_backend="numpy"` runs on the host, and tree
  cuts use it. New result keys: `strong_branch_nodes`, `strong_branch_lps`,
  `strong_branch_seconds`, `strong_fixings`. `solve_batch` now reads a
  batch back in one transfer.

  60 s, `gomory_cuts=True`, CPU, pseudocost → reliability:

  | Instance | Nodes | Time / result |
  |---|---|---|
  | p0033 | 42 → 8 | 2.5 → 2.7 s |
  | flugpl | 197 → 114 | 3.0 → 2.9 s |
  | stein27 | 4354 → 4141 | 29.9 → 31.0 s |
  | bell5 | both at the time limit | gap 0.088% → 0.078% |
  | lseu | 397 → 668 | 13.0 → 46.9 s |
  | p0201 | 521 → 66 | optimal in 31.5 s → 2% gap at the time limit; strong branching took 45 s for 732 child LPs |

  Not the default: on instances with many root cuts, strong branching costs
  too much per node.
- `jm.solve` conflict analysis (`conflicts=True`, `conflict_pool_size`,
  `conflict_max_nnz`; `jm.ConflictPool`). Nodes and children closed by
  their Lagrangian bound leave dual proofs (`constant + r·x <= cutoff`,
  valid at any duals), infeasible node LPs leave Farkas proofs from
  `detect`'s dual ray, and children that propagation proves infeasible leave
  no-goods over their binary fixings, minimised by a deletion filter.
  Proofs are sparsified against the root box, and the pool is propagated at
  every node before its LP; a node it shows empty is closed without its LP
  (`conflict_pruned`). At Jaddle's node rates the effect is small so far:
  ns1830653 (3 min) 111 nodes against 97, bound 11,660 against 11,644.
- HiGHS-style primal heuristics by default. `rins_solver="highs"` (was
  `"auto"`) now covers RENS too: `jm.highs_submip` has HiGHS presolve and
  search the neighbourhood, with the cutoff as its `objective_bound` (no
  dense cutoff row) and the incumbent as its start. RENS runs at the root
  for every MIP size (`rens_seconds=None`: 10% of `max_seconds`, up to
  30s) from an exact vertex (the cut loop's crossover); RINS is on
  (`rins_seconds=None`: 5s a call), with an adaptive node limit and a
  `heuristic_effort=0.1` time budget. Why: a HiGHS ablation showed its root
  RENS is its most useful heuristic (misc07 20s → 45s without it; ns1830653
  25,808 → 30,808 after 60s). Jaddle (60s, `gomory_cuts=True`): vpm2 reaches
  its optimum 13.75 at 12s (14.5 before), pp08a is within 1% at 4.6s (30s
  before) and optimal at 5.1s; misc07 is unchanged (its RENS neighbourhood
  is infeasible). New result keys `submip_calls`, `submip_seconds`.
- Early stopping of node LPs (`node_bound_stop=True`; `jl.solve(bound_target=...)`).
  `jl.solve` can stop (`stop_reason="bound_target"`) once the Lagrangian
  bound of the reported point, `−bᵀy + Σ min(rⱼlⱼ, rⱼuⱼ)`, reaches a target;
  it is checked on the device every epoch and returned as
  `"lagrangian_bound"`. Branch and bound passes the cutoff (rounded as its
  pruning test rounds), so a node stops as soon as it would be pruned
  anyway. An infeasible LP's duals diverge along a Farkas ray, so its bound
  passes any finite target fast: 1 epoch against 500 unconverged on a test
  LP. ns1830653 (3 minutes): 140 → 385 nodes, 21.9 → 10.2 LP epochs a
  node, bound 11,678 → 11,976. No effect while the incumbent is far from the
  bound (misc07: no node reached the cutoff).
- Batched cut separation in JAX (`separation_backend="jax"`, the default;
  `jm.batched_cmir_cuts`, `jm.batched_flow_cover_cuts`). `CutSeparator`
  first builds every base inequality of a round (tight rows and their
  aggregation paths), then runs the c-MIR search (plain and over variable
  bounds) and the flow cover search on all of them in jitted float64
  kernels, in chunks of 256 rows padded to widths 16, 64, 256, … Same cuts
  as the per-row numpy searches (`"numpy"`) up to rounding in near-ties;
  rounds with fewer than 32 base inequalities use numpy. Per round, warm:
  fixnet6 277 → 113 ms, vpm2 4× faster over a root (5.8 → 1.35 s).
  `select_cuts` is vectorised too (one sparse product per chosen cut), with
  the same choices.
- Flow cover cuts (`jm.flow_cover_cut`, family `"flowcover"`, `flow_covers=True`):
  generalised flow cover inequalities from the single-node flow set of each
  row and aggregate with a continuous variable, over its variable upper
  bounds (`y <= u·z`). fixnet6 (`gomory_cuts=True`, 120 s): solved in 71 s
  against a 4.3% gap at the time limit without them.

- Per-call `device` and `precision`. `jl.solve`, `jc.solve` and
  `jc.quadratic_program` take `device=` (`"cpu"`, `"gpu"`, `"tpu"` or a
  `jax.Device`; `None` keeps JAX's default). They also take `precision=`
  (`"float64"`, `"float32"` or `"float16"`; `None` keeps the global
  profile), and so does `jm.solve`. The problem and warm start are converted
  to the requested precision. `jaddle_optimisers.local_settings(precision,
  device)` applies both to a whole block of code. `jm.solve`'s `device` also
  accepts a `jax.Device`, and `lp_options` can no longer set `device` or
  `precision`.
- `jaddle.jaddle_mip` (**highly experimental**): a branch-and-bound solver
  for mixed-integer linear programs, with `jaddle_linear.solve` at every
  node. Its interface, defaults and behaviour may change without notice;
  check its results against an established MIP solver.
  - `MIP` holds a Jaddle LP and a mask of integer columns, plus the
    objective constant and sense. `load` and `from_highs` read one from any
    model HiGHS reads (MPS/LP files, `highspy.Highs`, `highspy.HighsLp`),
    keeping its integrality, optionally after HiGHS's presolve; `to_highs`
    goes the other way.
  - `solve` runs the search: activity-based bound propagation at the root
    and at every child, warm-started node LPs, pseudocost or
    most-fractional branching, a dive to the first incumbent and then
    best-bound search, a rounding heuristic (with an LP repair of the
    continuous variables), and HiGHS presolve and postsolve with
    `presolve=True`.
  - Bounds from duals: each child is bounded by its parent's duals over
    its own propagated box (`lagrangian_terms`, `box_bound`) and closed
    without an LP solve when that reaches the cutoff; reduced-cost fixing
    (`reduced_cost_tightening`) at every node and on the root box whenever
    the incumbent improves.
  - Opt-in branch and cut (`tree_cuts=True`, `tree_cut_every`): global
    cover and MIR cuts separated at node LP points join a fixed-capacity
    cut pool, so the LP solver is never recompiled. On lseu (400 nodes)
    the bound reaches 1,080 instead of 1,064.
  - `device="auto"` (default): MIPs with at most 10,000 nonzeros run on
    the CPU, where their latency-bound node LPs are several times faster
    (flugpl: 3s, against 18s on a GPU).
  - Cuts are separated from the original rows as well as the
    coefficient-tightened ones.
  - Big-M coefficient tightening at the root (`tighten_coefficients`,
    `coefficient_tightening=True`): a binary's coefficient in an
    inequality row is cut to the row's excess over the propagated root
    box. Same integer-feasible points, a tighter relaxation and better
    conditioned rows; on fixnet6 the median within-row spread drops from
    500 to 5.
  - Cheaper incumbent repair: the LP over a rounded point's continuous
    variables gets its own budget (`repair_max_epochs`, default 20), and is
    skipped for integers that already failed, when no violated row has a
    continuous variable, or when propagation shows the fixed box
    infeasible (`lp_repairs`, `lp_repairs_skipped` in the result). On
    flugpl these LPs took two thirds of the time.
  - Integral objectives (`objective_step`): when every objective value is a
    multiple of a step, node bounds are rounded up to it and the cutoff is
    at most half a step below the incumbent.
  - Root cuts (cut-and-branch): knapsack cover cuts (up to three covers
    per row, lifted exactly by a dynamic program, `cover_cuts`) and c-MIR cuts on single and aggregated rows (`cover_cut`,
    `mir_cut`, `CutSeparator`), in up to `cut_rounds` rounds. The cut block
    is padded to power-of-two sizes so the rounds and the tree share one
    compiled LP solver. On a 6-site, 12-customer facility-location MIP
    they close 73% of the root gap.
  - A stronger MIR generator (`cmir_cut`): every integer coefficient as
    the scaling, efficacy in the original variables, and complementation
    flips (Marchand and Wolsey). Aggregation through integer variables
    (`aggregate_integers="auto"`, up to five rows) with MIR and cover
    cuts from every aggregate; cut rounds now stop on the gain over the
    last three rounds. lseu's root bound goes from 1,022 to 1,091 (HiGHS's
    cuts alone: 1,092) and it solves in 473 nodes instead of 1,929.
    `gomory_cuts(..., tableau_mir=True)` also runs c-MIR on tableau rows
    (off: it added little).
  - Gomory mixed-integer cuts (`gomory_cuts`, `gomory_cuts()`): each root
    round crosses over to an optimal vertex with `jaddle_linear.crossover`
    and builds GMI cuts from its basis. `"auto"` (default) turns them on for
    MIPs with at most 10,000 nonzeros, with up to 20 cut rounds
    (`cut_rounds=None`, `cut_min_progress=None`); lseu's root bound goes
    from 1,022 to 1,045, p0282's from 245,918 to 256,076.
  - After the cut rounds the cut block is rebuilt without idle cuts or
    growth padding, so node LPs stay small.
  - Feasibility jump (`feasibility_jump`): an LP-free weighted local search
    for feasible points, run on the device in compiled chunks, at the root
    before the feasibility pump.
  - Plunging in the default `"hybrid"` node selection (`plunge_depth`).
  - Batched node solves (`batch_size`): open nodes solved together in one
    `vmap`-ed `jaddle_linear.make_solver` call.
  - Opt-in HiGHS help for hard instances: `highs_incumbent_seconds` (a first
    incumbent from HiGHS).
  - Cut rounds re-solve the root LP for at most `cut_round_epochs` (20)
    epochs, with one converged solve after the last round. Root time on
    lseu 17s → 7s, mod008 25s → 7s; full solves: lseu 33s → 15s, p0282
    16s → 6s (141 → 19 nodes).
  - Incumbent heuristics: RENS at the root (`rens_seconds`, on for small
    MIPs), LP-based dives (`dive_every`, opt-in; fractional, guided and
    pseudocost rules), objective-aware propagation in fix-and-propagate
    and dives, and RINS triggered by every new incumbent. A shared
    `sub_search` runs RINS and RENS sub-MIPs on the compiled LP solver.
    On p0282, propagation and RENS cut the search from 301 to 141 nodes.
  - Fixed: a search could pass `jl.solve` a non-positive time limit when
    its deadline fell between the time check and the LP solve.
  - RINS (`rins_seconds`, opt-in), at the root and every `rins_every` nodes,
    with the sub-MIP searched by Jaddle's own branch and bound
    (`rins_solver="jaddle"`; `rins_nodes`) or by HiGHS (`"highs"`).
    `"auto"` (default) uses Jaddle for MIPs with at most 10,000 nonzeros and
    HiGHS above that: on ns1830653 (300s) the Jaddle sub-searches took a
    third of the run and left a 71% gap, against 52% with HiGHS. The Jaddle
    sub-search reuses the compiled LP solver, warm-starts its root, and
    prunes at the parent's cutoff.
  - Primal heuristics: `fix_and_propagate` (chunked rounding with bound
    propagation, at the root and in the tree) and an objective feasibility
    pump at the root, whose LPs change only the cost and so reuse the
    root's compiled solver.
  - Nodes are pruned on the Lagrangian bound of their duals
    (`lagrangian_bound`), which is valid for approximate first-order
    solutions and for LPs that did not converge.
  - `examples/mip/facility_location.py` and `examples/mip/miplib.py`.
- `highs_helpers.highs_integrality` reads a HiGHS model's integer columns,
  and `highs_helpers.jaddle_lp_to_highs` takes an optional `integrality`.
- `examples/cp/monitor_network_design.py`: optimal experimental design on
  open data. It chooses which of 470 candidate EPA PM2.5 sites to monitor so
  that the daily PM2.5 at 235 held-out target sites is predicted best. A
  factor model is fitted to 2023 data. The relaxed I-optimal design (one budget row, box bounds) is
  solved with `jc.solve`, rounded, and improved by Woodbury-updated
  exchanges, and its optimum certifies the 50-monitor network to within
  1.3%. The chosen networks are checked on 2024 against random,
  evenly spread, greedy and D-optimal ones; the designed networks have 8%
  less error than random ones. Other parts of the example:
  - one `vmap`-ed `jc.make_solver` call sweeps 16 budgets, and the dual of
    the budget row gives the marginal value of a monitor;
  - one `jax.grad` of `jc.make_optimal_value` differentiates the optimal
    design's error with respect to the budget and all 705 noise variances.

### Changed

- `jm.solve`'s defaults are now the settings of `examples/mip/miplib.py`,
  tuned for large MIPs on a GPU: `precision="float64"`,
  `node_precision="float32"`, `lp_tolerance=1e-4`,
  `node_lp_options={"iterations_per_epoch": 64}` (when `None`, unless
  `lp_options` sets it), `batch_size=32`, `gomory_cuts=True`,
  `root_crossover=False`, `cut_round_epochs=10`, `max_cuts_per_round=10`,
  `heuristic_every=5`, `heuristic_seconds=10`, `fix_and_propagate=False`,
  `pump_jump_iterations=3000`, `highs_incumbent_seconds=10`, `rins_every=5`,
  `heuristic_effort=0.3`, `parallel_heuristics=True`, `dive_every=50`,
  `tree_heuristics=True` and `tree_heuristic_every=10`. Runs are no longer
  repeatable by default (pass `parallel_heuristics=False`), batching turns
  tree cuts off (pass `batch_size=1` with `tree_cuts=True`), and the first
  solve compiles the batched float32 node solver. `node_lp_tolerance` stays
  `None` (`lp_tolerance`): at 1e-3 with float32 node LPs, small MIPs with
  general integers ended `"unresolved"`. `miplib.py` and
  `benchmarks/benchmark_small.py` now rely on the defaults; the tests pin
  the previous ones (`tests/test_mip.py`'s `PINNED`).
- `jm.solve` root Gomory cuts. `gomory_cuts` takes `max_nnz` (`"auto"`, the
  old cap of `max(n // 2, min(n, 100))` nonzeros, or `None` for no cap), and
  the root cut loop uses `None`: the cap rejected 197 of 198 GMI cuts at the
  root of ns1830653. With Gomory cuts on, each round now drops the cuts
  whose rows are basic (slack) in its crossover basis, instead of keeping
  them for two rounds, and the default is 40 rounds whatever the MIP's size.
  On ns1830653 (`gomory_cuts=True`) the root bound goes from 7,630 to
  11,622 (HiGHS's root bound) in 13 s, with 10 cuts left in the tree LP.
- c-MIR cuts use variable bounds. `jm.variable_bounds(mip)` reads the
  two-term rows that bound a continuous variable by an integer one (such as
  `y <= u·z`), and `cmir_cut(..., variable_bounds=...)` may shift a
  continuous variable to such a bound when it is nearer the LP point than
  its simple bounds, keeping the better of that cut and the plain one.
  `CutSeparator` passes them in, so root and tree cuts both use them. On
  vpm1 (`gomory_cuts=True`) the root bound goes from 18.9 to 20, the
  optimum, and the search from 173 nodes to 31. Root bounds: vpm2 12.50 →
  13.00, pp08a 7,014 → 7,182, fixnet6 3,594 → 3,712.
- `jm.highs_incumbent` (`highs_incumbent_seconds`) returns HiGHS's best
  solution within its time limit instead of its first. On ns1830653 the
  first was 133,808, against 36,622 a few seconds later.
- The `float16` profile now stores only the scaled LP the solver iterates on
  in half precision. Iterates, norms, dot products, the step size and primal
  weight, and the final certificate use float32, and `to_jaddle_sparse` /
  `JaddleLP.from_scipy` build the unscaled LP in float32. Before, the profile
  returned NaN or a stalled start point on most MIPLIB instances: float16
  squares overflow above 256, which turned the step-size test into
  `inf / inf`, and residuals below ~1e-3 rounded to exactly 0. Plain solves
  reach relative tolerances of about 1e-3 (the matrix's rounding);
  `solve_with_refinement` reaches tighter ones.
- Likewise for `jaddle_convex.quadratic_program` and `make_qp_solver`: under
  `float16` the scaled Q and constraint matrices are stored in half precision
  and the vectors and iterates in float32 (they were all float16). A dense QP
  then takes half the memory and runs about 20% faster than under float32
  (n = 4000). `quadratic_program`'s `converged` also requires the float64
  certificate to meet the tolerances, since float16 used to report
  convergence with residuals above them.
- `jaddle_convex.solve` computes its step-size test, primal-weight
  initialisation and primal-weight update in at least float32, and keeps k
  and eta in at least float32, whatever the dtype of the problem's data.

### Fixed

- A warm start's step state (`initial_opt_state`) from a solve in another
  update mode, or from an LP with other rows, crashed `solve`. That happened
  in the MIP search with `update_mode="halpern"` in `node_lp_options` only
  ("not enough values to unpack"), or in `lp_options` with cut rounds
  (shape mismatch). Halpern now anchors at the warm start when the state
  has no usable anchor, and the other modes ignore the anchor.
- With `node_precision` below float64 and batched nodes, repairing a node's
  rounding by an LP could fail with "lax.add requires arguments to have the
  same dtypes, got int32, int64". JAX reused a 32-bit copy of the LP's sort
  permutation from the node LPs in a float64 context. The permutations are
  now int32 (when the LP has under 2^31 nonzeros), which reads the same at
  every precision.
- Root bulk rounding (`bulk_rounding`) ran only after the classic
  fix-and-propagate, so `fix_and_propagate=False` silently turned it off,
  at the root and in the feasibility pump. It now runs on its own.
- One slow root heuristic could take the whole heuristic budget. On
  academictimetablesmall, the device jump from the LP point (and, once it
  ran again, bulk rounding) did, though a jump from zero finds a point in
  under a second. Bulk rounding, the two jump starts and the pump now each
  get an equal share of the time left when they start.

- `jm.solve`'s progress log no longer shows the bound falling. Nodes held
  outside the queue were left out of the global bound, so it read too high:
  the root while the root heuristics ran (an incumbent found there showed
  bound = incumbent and a 0% gap), and a batch's members not yet evaluated
  (`batch_size > 1`). Only the log and the incumbent history were affected;
  the gap check runs between batches.
- The `float16` profile's sparse matrix-vector products sum in float32.
  JAX's float16 sparse sum ran 7-24x slower than float32 on GPU (dc1l: 271 s
  to 1.2 s for 20 epochs).
- The primal-weight update (in both `jaddle_linear.solve` and
  `jaddle_convex.solve`) no longer turns `k` into NaN after an epoch in which
  the primal or the dual did not move. Its `+ 1e-60` guard was 0 outside
  float64; such an epoch now keeps `k`.

## 0.2.6

### Fixed

- `flatbuffers` is now a dependency. `jax.export` needs it to save and load
  functions (`jl.save_solver` / `jl.load_solver`, `jc.save_cp` /
  `jc.load_cp`, `jc.save_solver` / `jc.load_solver`), but `jax` does not
  install it, so these failed with an `ImportError` in a clean install.
- A failed save with `vjp_order=1` no longer blames the function's gradient
  when the cause is a missing package.

## 0.2.5

### Added

- `examples/cp/rag_reranker.py`: hybrid retrieval and a linear ranking-SVM
  reranker on SciFact. BM25 and bge-small dense embeddings (via `fastembed`,
  cached in `data/`) are merged by reciprocal rank fusion. The reranker
  reorders the top 100 using 17 features per pair, including a cross-fitted
  learned term-weight score. SciFact test nDCG@10 is 0.770, against 0.731 for
  the fusion alone and 0.681 for BM25.
- `rag_examples` extra (`fastembed`, `snowballstemmer`, and `examples`) for
  the retrieval examples.
- `jc.save_cp` / `jc.load_cp`: write a `JaddleCP` to a single file with
  `jax.export` and load it back without the code that built it. The file
  holds the objective, the constraints and any `dual_bound` / `residuals`,
  plus the bounds. A loaded CP solves with `jc.solve` as before, including
  `gradient_scaling`, since the scales are exported too. Shapes, dtype and
  target platforms are fixed when saving, and a loaded CP cannot be used
  under `vmap`.
- `jl.save_lp` / `jl.load_lp`: write a `JaddleLP` to a single `.npz` file
  and read it back. The file keeps the numbers exactly (dtype, sparsity
  pattern and entry order) and the cones. `load_lp(path, dtype=...)`
  converts the numbers on loading, e.g. a float64 file to float32.
- `jc.save_solver` / `jc.load_solver` and `jl.save_solver` /
  `jl.load_solver`: the same for a family of problems. They save a function
  built with `make_solver`, `make_optimal_value`, `make_solution` or (LPs)
  `make_perturbed_solution`, with the solver settings fixed:
  `save_solver(fn, path, *example_args)`. `batch=True` saves a batched
  solver that takes any batch size. `vjp_order=1` saves gradients with
  respect to the arguments. `jl.make_solution`'s gradient runs on the host,
  so it saves without one.
- `jl.solve_concurrent`: races Jaddle against HiGHS's interior-point method on
  the same LP and returns the first to converge. The loser is stopped through
  `cancelSolve()` (HiGHS) or a new `cancel` event on `jl.solve` (PDLP, with
  `stop_reason="cancelled"`). The result is the winner's dict plus `"winner"`
  and per-leg `"legs"`. It takes the same inputs as
  `jl.solve_with_presolve`.

### Changed

- `jl.solve` and `jc.solve` no longer keep a running-average copy of the
  solution when `average=False`. This saves one solution-sized buffer
  (primal and duals) in memory. Results are unchanged.

## 0.2.4

### Added

- `jc.make_qp_solver`: batched quadratic programs that share their matrices.
  The matrices are checked and KKT-scaled once, and the returned
  `solve_fn(c, b_eq, b_ineq, initial_solution)` is pure JAX, so it can be
  `jit`-ed and `vmap`-ed over the vectors, with warm starts. It uses the same
  scaling and stopping test as `jc.quadratic_program`.
- `examples/cp/mpc_fleet.py`: closed-loop MPC of 1000 oscillating-mass systems,
  with each step's QPs solved in one batched call. On an RTX 5070 Ti laptop
  GPU, 10.5 µs per QP against 420 µs for warm-started SCS at a tolerance of
  1e-3. Jaddle's plans are also closer to a 1e-9 reference (median relative
  cost error 5e-6, against 2e-4 for SCS). SCS is faster for a single system.

### Changed

- `jc.quadratic_program` and `jc.make_qp_solver` hold matrices with at most
  65,536 entries dense, whatever their density. At 105 × 120 with 20%
  nonzeros, a batched sparse product made the MPC example 9× slower. Dense
  products of these matrices use full precision, so a `vmap`-ed solve is not
  limited to TF32 accuracy.

## 0.2.3

### Added

- `jc.solve(update_mode="pdhg")`: adaptive PDHG for the convex solver, in the
  cuPDLP style used by `jl.solve`. Each iteration costs one VJP and one
  constraint-only evaluation, where extragradient costs two VJPs. The line
  search checks each step one iteration late and rolls it back if it
  overshot. On `benchmarks/benchmark_convex.py` it took fewer or equal epochs
  than adaptive extragradient on every problem, and 25–45% less wall time. It
  requires `adaptive_eta=True`. The default is unchanged.
- `jl.solve(adaptive_eta=False)` (or `None`): plain PDHG on a fixed step, with
  the line search off. `diag_adapt` can make a fixed step unstable, so pass
  `diag_adapt=False` with it.
- `jl.solve_with_refinement`: iterative refinement for LPs (Gleixner, Steffy &
  Wolter, INFORMS JOC 2016). A first solve stops at a loose tolerance, then
  each round solves a correction LP at the current point and adds its
  scaled-down solution. Each round restarts on a well-scaled problem. On stp3d
  (float64, presolved, `tol=1e-8`) it certified in one round, about 94 s, where
  a plain solve was still uncertified after 150 s. On small random LPs it is
  no better than a plain solve. Use it on presolved models with
  `jl.solve_with_presolve(model, reduced_solver=jl.solve_with_refinement)`.
  Conic problems raise `NotImplementedError`.
- `benchmarks/benchmark.py --refine`: solves with `jl.solve_with_refinement`
  (not combinable with `--polish`) and records `jaddle_refine_rounds`.
- Exponential cones: `jl.Cones(exp=k)` adds `k` exponential cones, projected
  with Friberg's root search (ported from SCS). `jcv.JaddleConicSolver` accepts
  CVXPY's `ExpCone`, so `log`, `log_det`, `log_sum_exp`, `logistic`, `entr`,
  `rel_entr` and similar atoms go through it. See
  `examples/conic/cvxpy_kelly.py`. The projection is 1.3–2.2× faster, and an
  exponential-cone epoch about 20% faster on CPU and 10–20% on GPU.
- Second-order and PSD cones in the LP solver: `jl.LP(..., cones=jl.Cones(
  soc=..., psd=...))`. `jl.solve`, `make_solver`, `solve_batch` and
  `make_optimal_value` take conic problems. Presolve, crossover, polishing,
  infeasibility detection and `make_solution` raise `NotImplementedError` for
  them. Pure LPs are unaffected. New module `jaddle.cones`.
- `jcv.JaddleConicSolver`: a CVXPY conic solver for zero, nonnegative,
  second-order and PSD cones. A cone constraint on a variable itself
  (`X >> 0`) is applied to that variable, not to slack copies tied to it by
  equality rows. On the 200-node Max-Cut SDP this cut iterations from about
  6,100 to 2,000 and time from 9.2 s to 4.0 s. `cone_substitution=False`
  restores the slack form. See `examples/conic/`.
- `jcv.solve` compiles CVXPY's `entr` atom. Below `jcv.ENTR_FLOOR` (1e-8) it
  continues along the tangent line, so iterates outside `entr`'s domain get a
  finite value and gradient. See `examples/cp/cvxpy_channel_capacity.py`.
- `examples/cp/cvxpy_robust_kalman.py`: CVXPY's robust Kalman filtering
  example, on the QP route and the compiled route.
- `jcv.compile_problem(eliminate=True)` (also `jcv.solve`): an equality that
  defines a variable, such as `y == C @ x + v` for `v`, is substituted out
  instead of becoming a row. On the robust Kalman example this halves the
  robust solve (29→14 epochs, 1.45→0.77 s).

### Changed

- **Breaking:** `jl.solve` and `jl.make_solver` take `step_size` (default
  `1.0`), the starting step, and `adaptive_eta` (default `True`), a switch for
  the line search. A float or `"auto"` passed as `adaptive_eta` raises and
  names `step_size`. The `"auto"` step is now `0.99/‖[[A, b], [cᵀ, 0]]‖₂`
  (was `1/‖·‖₂`).
- **Breaking:** `jc.solve` and `jc.make_solver` take the same two arguments.
  The fixed-step optimiser is `jo.gd(step_size)`, which was `jo.gd(0.5)`, so
  pass `step_size=0.5` to keep the old fixed step. `adaptive_eta="auto"` is
  gone. An explicit `optimiser` needs `adaptive_eta=False`. `jcv`'s QP
  defaults set `step_size=0.5`.
- **Breaking:** the LP functions `make_solver`, `solve_batch`,
  `make_optimal_value`, `make_solution` and `make_perturbed_solution` take a
  builder. `build_lp(params)` returns an `LP` or `JaddleLP`, and the returned
  function takes `params` (any pytree), so costs, bounds and matrix entries
  can depend on `params`. Migration:
  - the old `LPValues` interface is `make_solver(jaddle_lp.with_values)`;
  - `solve_batch(build_lp, params, in_axes=0)` replaces `solve_batch(lp, values)`;
  - the perturbed solution is `x_fn(params, key)`;
  - `solve_fn()` no longer defaults to the LP's own values, and the `.pattern`
    attribute is gone.
- `jc.solve` and `jc.make_solver` take `jl.solve`'s defaults where the two
  share a setting: `iterations_per_epoch=256` (was 1000), `restarts=True`
  (was `False`), `diag_adapt=True` (was `False`) and `gradient_scaling=True`.
  `k_scale` is `100` (was 10). On `benchmarks/benchmark_convex.py` the new
  defaults certify 9 of 10 runs, against 5 of 10 for the old ones.
- `jc.solve`: `update_mode="alternating"` supports the adaptive step, and
  `adaptive_eta=True` is its default. Adaptive alternating is the `"pdhg"`
  step with the dual reading `c(x⁺)` instead of `2c(x⁺) − c(x)`. Passing an
  `optimiser` requires `adaptive_eta=False`.
- `jc.solve`: `diag_adapt` works with the adaptive `"alternating"` and
  `"pdhg"` modes, not only extragradient. Where it cannot apply, it does
  nothing instead of raising, as in `jl.solve`.
- `jc.solve`: when `‖∇f(0)‖` or the constraint values at 0 are zero, the
  primal weight starts at 1 (PDLP's rule), not at the edge of the `k_scale`
  clamp.
- The adaptive step's retry is no longer a loop inside each PDHG iteration. A
  rejected step leaves the iteration where it was, and the iteration count
  advances only on accepted steps. This costs about 30 µs per iteration on GPU
  less than before. A rejection now uses up one of the epoch's iterations, so
  results can differ slightly.
- `jl.solve` no longer recompiles on every call. Its device programs are
  cached per settings and problem shape, and the problem's numbers are passed
  as arguments. A repeat solve of the same shape skips tracing: a small LP
  re-solve takes 0.05 s instead of 0.8 s. Results are unchanged, and CPU
  results are bit-identical.
- `to_jaddle_sparse` (and `JaddleLP`) accept traced numbers.

### Removed

- `jc.solve(update_mode="forward_reflected")`. It was a net loss against
  adaptive extragradient, taking 2.3–2.9× more epochs. Use `"pdhg"` instead.

## 0.2.2

### Added

- `jaddle.jaddle_cvxpy`, a CVXPY front end (`pip install "jaddle[cvxpy]"`).
  `JaddleSolver` is a CVXPY QP solver, used as
  `prob.solve(solver=JaddleSolver())`. It solves LPs with
  `solve_with_presolve` and QPs with `quadratic_program`. `jcv.solve(prob)`
  compiles any other DCP problem into a `JaddleCP` for the convex solver.
  Smooth atoms (logistic, log-sum-exp, Huber, ...) stay smooth there, and
  piecewise-linear ones become epigraph rows, avoiding CVXPY's
  exponential-cone reformulation. Results are written back as CVXPY's
  (status, values, duals). See `examples/lp/cvxpy_transport.py` and
  `examples/cp/cvxpy_lasso.py`.

- LP and convex `solve`/`make_solver`: `diag_adapt` (with `diag_theta` and
  `diag_clamp`), a per-coordinate diagonal step metric on top of the scaling,
  adapted at each restart. The convex solver supports it only for adaptive
  extragradient with restarts, and leaves it off by default.

- LP `solve`/`make_solver`: `gap_test` selects the relative gap tested
  against `dual_gap_tolerance`. `"pdlp"` is PDLP's signed
  |primal_obj − dual_obj|; `"abs"` sums the absolute complementarity terms so
  they cannot cancel.

- Convex `solve`/`make_solver`: `gradient_scaling` (with `gradient_scaling_probes`)
  rescales the objective and each constraint row by its gradient norm at the
  start point, as IPOPT does. Off by default; the CVXPY compiler turns it on.

### Fixed

- Convex `solve`: a solve whose residuals had become NaN (a diverged run)
  passed the convergence test and was reported as certified. The test now
  requires every residual to be within tolerance, so NaN fails it.

### Changed

- LP `solve`/`make_solver`: `diag_adapt=True` is the default. On the MIPLIB
  2017 LP set it certifies 380/383 presolved instances (376 before) and cuts
  the shifted geometric-mean solve time from 8.62 s to 7.04 s.
- LP certificate: the default gap test is now `gap_test="pdlp"` (the signed
  gap, as in PDLP and cuPDLP). Pass `gap_test="abs"` for the previous,
  stricter no-cancellation test.

## 0.2.1

### Changed

- Convex `solve`: a solve that meets its convergence criteria now reports
  `stop_reason="certificate"`, as the LP solver does, instead of
  `"converged"`.
- Convex `solve` no longer prints its end-of-solve summary unless
  `verbose=True`. In both solvers the max-epochs and time-limit messages are
  printed only with `verbose=True`; the Ctrl-C notice is still always printed.

### Added

- `CITATION.cff`, for GitHub's "Cite this repository".
- Docstrings for `jaddle_linear.to_jaddle_sparse`,
  `jaddle_linear.lp_summary_statistics` and the optimisers in
  `jaddle_optimisers`.

## 0.2.0

### Added

**LP solver (`jaddle.jaddle_linear`)**

- `load`: read an MPS or LP file into a `JaddleLP`, optionally presolved by
  HiGHS.
- `solve_with_presolve`: HiGHS presolve, a Jaddle solve of the reduced LP and
  HiGHS postsolve of the primal and dual solution. The result is certified on
  the LP as given (`converged`), with the reduced solve's verdict in
  `reduced_converged`. Options `polish=True` and `run_crossover=True`.
- `crossover`: take a first-order solution to an optimal basic solution with
  HiGHS.
- `detect_infeasibility` and `evaluate_infeasibility_certificate`: PDLP-style
  primal and dual infeasibility detection.
- Batched and differentiable solves: `make_solver`, `solve_batch`,
  `make_optimal_value`, `make_solution`, `make_perturbed_solution`, the
  `LPValues` pytree and `SolveCoreResult`.
- `solve_with_polishing` now takes the three certificate tolerances, a time
  limit and an objective row for the primal polish
  (`polish_objective_slack`), with a configurable trigger (`polish_trigger`,
  `first_polish_epoch`, `polish_ready_factor`, `polish_fraction`).
- `evaluate_lp_certificate` takes `norm` and `dual_residual`.

**Convex solver (`jaddle.jaddle_convex`)**

- `quadratic_program`: QPs from `Q`, `c` and constraint matrices, with
  symmetric KKT equilibration and an LP-style certificate in the problem's
  own units.
- Batched and differentiable solves: `make_solver`, `make_optimal_value`,
  `make_solution` and `SolveCoreResult`.
- `report_best` (default on): test and return whichever of the average and the
  last iterate has the lower KKT merit.
- `JaddleCP` takes an optional `residuals` function to supply a problem's own
  stopping test.

**HiGHS helpers (`jaddle.highs_helpers`)**

- `read_model`, `jaddle_lp_to_highs`, `highs_duals_to_jaddle`,
  `jaddle_duals_to_highs`, `standard_form_row_map` and
  `standard_form_basis_to_highs`.

**Examples**

- `lp/battery_sizing.py`, `cp/lasso_regression.py`,
  `cp/fair_logistic_regression.py` and `cp/kernel_svm.py`.
- `lp/miplib.py` replaces `lp/miplib_standard.py`.

### Changed

- LP and convex `solve`: `epochs_per_restart` now defaults to `None` (no cap
  on the restart cycle length) instead of `10`.
- Convex `solve`: `update_mode` defaults to `"alternating"` instead of
  `"extragradient"`, and `average` defaults to `True`.
- The LP iteration loop runs on the device in chunks of about a second, which
  makes solves 2–3× faster. Runs are no longer bit-identical to 0.1.0's after
  a restart.

### Removed

- LP `solve`: `eq_projection_threshold`.
- `solve_with_polishing`: `max_rounds`.

### Fixed

- LP `solve`: the relative dual feasibility residual left out the cost
  normalisation factor. Under the default augmented scaling the factor is
  close to 1, but with `scaled_augmented=False` the solver could report false
  certificates.
- LP `solve`: a warm start's duals were mapped into the scaled problem without
  the cost normalisation factor, so warm starts did not start from the point
  supplied.

## 0.1.0

First release.
