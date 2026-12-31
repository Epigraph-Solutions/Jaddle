Find the best possible **lower and upper bounds** for the MIP at `{MODEL_PATH}`, using Jaddle (this repository) as the core solver together with custom algorithms of your own. Work for `{TIME_BUDGET}` of wall time. Every `{CADENCE}` minutes, check every worker, reassess the strategy, and report progress: incumbent, proven bound, gap, what changed and why. Put all scripts, logs and solutions in `{LOG_DIR}`.

## Ground rules
- **Upper bound** (minimisation; reverse for maximisation): only a point checked against the *original* model counts. Its maximum row and bound violation must be ≤ 1e-6, and you recompute its objective yourself.
- **Lower bound**: only Jaddle's proven bound counts (the result's or the status snapshot's `"bound"`). If it depends on claims you submitted through the `NodeQueue`, say so and say how each claim was proven.
- You may look up the instance's published status and best-known value (for example its MIPLIB page) as a yardstick. Never download or use a published solution.
- Prefer primal ideas Jaddle does not already implement. When an approach stops paying off, say so and change approach; don't keep tuning it.

## 1. Understand the model (≤ 10 min, while the seed run starts)
- Classify the rows: their patterns, coefficient signs, row and column names. Most hard MIPs have a structure, such as scheduling, packing or a network, and the best heuristics are written for it.
- Solve the LP relaxation exactly with HiGHS **dual simplex** (`solver="simplex"`); IPM can be far slower. Keep the duals.
- Write a small module with an exact feasibility check and objective in the problem's natural representation, plus conversions to and from Jaddle's `x`.

## 2. Start Jaddle with the seed below, in the background
The file-based bridge in it lets your own processes do five things without touching the solver's thread:
- send incumbents: `inbox/inc/*.npy`, to the `IncumbentQueue`
- change live settings: `inbox/set/*.json`, to the `SettingsQueue` (see `jm.SettingsQueue.LIVE`)
- submit node bounds: `inbox/claims/*.json` such as `{"id": 123, "bound": -2510.0}` or `{"id": 123, "close": true}`, to the `NodeQueue`
- send cuts: `inbox/cuts/*.json`, one row `{"idx": [0, 4, 7], "coef": [1, 1, 1], "upper": 2}` (or `"lower"`, or both) or a list of them, to the `CutQueue`. Cuts are in the model's columns and **trusted** to hold at every feasible point: a wrong one can cut off the optimum. Jaddle checks only their shape and that the incumbent satisfies them. They go into the global cut pool, which the tree's cut refreshes read. The checkpoint keeps them, so a restart doesn't need them sent again
- read state: `status.json` (the `SearchStatus` snapshot), `pool/*.npy` (every incumbent Jaddle finds) and `nodes/<id>.npz` (open nodes handed out: box, bound, depth)

## 3. Primal (upper bound)
- Run external heuristics as separate processes, each starting from the best point in `pool/` or from your own pool, and send improvements through the inbox. Jaddle's jump and 1-opt heuristics often polish what you send.
- **Learned LNS library first** (`jaddle.jaddle_lns`). Jaddle's sub-MIP lane already runs the library's specs (`lns_library=True` in the seed; `status.json` → `library_lns` shows each arm's calls, finds and size scale). For your own workers, `jaddle_lns.run(MODEL, x0, workers=N, seconds=T, incumbent_queue=...)` runs the same arms on HiGHS threads, or write points to `inbox/inc` from `on_improve`. `jaddle_lns.name_structure(jm.from_highs(MODEL)).summary()` shows the index families the specs bind to. When the library's kinds do not fit the structure, write your own neighbourhood. If it pays off, express it as a spec (`window`, `block`, `band`, `rows`, `changed`, optionally `"coupled": true`; sizes as `width_frac`/`k_frac` of a dimension, the dimension as `dim_rank` by size) and save it with `jaddle_lns.save_spec(spec, origin="<instance>", note="why it works", calls=..., finds=..., gain_rel=..., model=MODEL)`, so the next run starts with it. If no spec kind can express it, say so in the report: that is a new kind to add.
- Large-neighbourhood search: fix most of the incumbent and let HiGHS solve the rest. **Cap the neighbourhood size.** Log size, status and success for each neighbourhood kind, and re-tune from that data: many short solves of mid-size neighbourhoods usually beat a few long, large ones.
- When the pool collapses into one lineage (top points differ in only a few variables), the search is in one basin. Diversify: independent multi-starts (for example `jm.feasibility_jump(..., improve=True, backend="native", seed=k)`), each polished in its own chain. Also certify: prove neighbourhoods optimal, so you know which regions are exhausted.

## 4. Dual (lower bound)
- Jaddle's tree is the bound engine. Watch `status.json`: `bound_unchanged_seconds`, `bound_holder` (the source, and a node's id, depth and `pushes`), `nodes_per_second` and `time` (`tree_loop` steps, `device_wait_share`).
  - A long-frozen bound held by one node is a problem to diagnose, not wait out.
  - A small `device_wait_share` with an idle GPU means the host is the bottleneck.
- Change live settings through `inbox/set`. A setting that isn't live needs a restart from the checkpoint: stop with SIGINT, wait for `DONE`, then rerun with `"<checkpoint>.npz"` as the first argument and `{"cuts": false, ...}`. The checkpoint already holds the cut rows, so `cuts=False` skips minutes of root cut rounds. Measure nodes/s and the bound's rise before and after every change.
- **Cut templates** (`jaddle.jaddle_cuts_lib`, on in the seed; `status.json` → `cut_library`). They say which rows to add up before Jaddle's c-MIR and cover separators run (`window_sum` over the time-like index, `index_sum` over one index value) or look for precedence-constrained knapsack covers (`induced_cover`). Their cuts are valid by construction, so unlike `CutQueue` cuts they need no trust. When a hand-derived cut family works and is a sum of model rows followed by c-MIR or a cover, save it as a template with `jaddle_cuts_lib.save_template(spec, origin="<instance>", note=..., model=MODEL)`. A cut that needs a new proof stays a `CutQueue` cut: report it as a candidate new template kind.
- Use the `NodeQueue` for exact sub-proofs. Take a node from `nodes/`, solve its box with HiGHS (or your own exact method), and claim only what is proven: HiGHS's `mip_dual_bound`, or its optimum when it reports `kOptimal`. Jaddle trusts claims without checking. `NodeQueue(hold_seconds=...)` keeps Jaddle from splitting nodes while you work on them.

## 5. Finish
Stop the solve cleanly: SIGINT to the **python** process (not its shell wrapper), then wait for `DONE`. Report:
- the final bounds, gap, where each came from, and the files holding the best point and final checkpoint
- what worked and what didn't, with numbers
- any Jaddle issues found, with evidence

## Operational notes
- Never `pkill -f` or `pgrep -f` a pattern: it matches your own shell's command line and kills it. Select processes with `ps -eo pid,cmd | awk '$2=="python" && $3=="script.py" {print $1}'`.
- `exact_nodes` only takes effect with `batch_size > 1`. On models with around 100k rows the exact lane can slow the tree to a crawl, so measure before keeping it.
- `presolve="native"` in the seed runs Jaddle's own presolve. Points, cuts, node boxes and `pool/` stay in the model's columns: Jaddle maps them. A cut that treats columns presolve merged differently is weakened, or counted in `cut_queue` → `rejected`. A run resumed from a checkpoint keeps the presolve the checkpoint was written with, whatever the setting.
- Checkpoint writes slow down as open nodes grow: keep `checkpoint_every` ≥ 300.
- `Highs.cancelSolve()` alone does not stop a HiGHS MIP. Interrupt your own sub-MIPs with an interrupt callback (see `jm._stop_on`) or time limits.
- Keep the total load below the core count. Jaddle's own threads need room, and starving them costs bound progress.

## Seed: `{LOG_DIR}/run_jaddle.py`
Launch it with `cd {LOG_DIR} && nohup python -u run_jaddle.py > jaddle_run1.log 2>&1 &`.

```python
"""Jaddle on {MODEL_PATH}, with a file bridge for external workers.
Usage: python -u run_jaddle.py [resume_from.npz | -] ['{"extra": "settings"}']"""
import os, sys, json, glob, time, threading

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
import numpy as np
import jaddle.jaddle_mip as jm

MODEL = "{MODEL_PATH}"
D = os.path.dirname(os.path.abspath(__file__))
os.chdir(D)
for sub in ("pool", "nodes", "inbox/inc", "inbox/set", "inbox/claims", "inbox/cuts", "inbox/done"):
    os.makedirs(sub, exist_ok=True)
resume = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] != "-" else None
extra = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}

iq, sq, cq = jm.IncumbentQueue(), jm.SettingsQueue(), jm.CutQueue()
st = jm.SearchStatus(every=1.0)
nq = jm.NodeQueue(size=8, every=10.0, hold_seconds=extra.pop("hold_seconds", None))
stop = threading.Event()


def take(pattern, use):
    for f in sorted(glob.glob(pattern)):
        try:
            use(f)
        except Exception as e:  # a bad file must not stop the bridge
            print(f"[bridge] {f}: {e!r}", flush=True)
        os.replace(f, os.path.join("inbox/done", os.path.basename(f)))


def claim(f):
    c = json.load(open(f))
    if c.get("close"):
        nq.close(c["id"])
    else:
        nq.submit_bound(c["id"], c["bound"])


def cuts(f):
    rows = json.load(open(f))
    for c in rows if isinstance(rows, list) else [rows]:
        cq.put(c["idx"], c["coef"], c.get("lower", -np.inf), c.get("upper", np.inf))


def bridge():
    # The inbox is checked every 0.2 s and status.json rewritten when Jaddle
    # publishes a new snapshot, so a change is seen within about a second.
    written, published = set(), -1
    while not stop.is_set():
        take("inbox/inc/*.npy", lambda f: iq.put(np.load(f)))
        take("inbox/set/*.json", lambda f: sq.put(**json.load(open(f))))
        take("inbox/claims/*.json", claim)
        take("inbox/cuts/*.json", cuts)
        for node in nq.nodes():
            if node["id"] not in written:
                written.add(node["id"])
                np.savez(f"nodes/{node['id']}.npz", **node)
        snap = st.snapshot()
        if snap is not None and st.published != published:
            published = st.published
            snap = dict(
                snap,
                incumbent_queue=iq.stats(),
                node_queue=nq.stats(),
                cut_queue=cq.stats(),
                settings_applied=[list(map(str, a)) for a in sq.applied],
                settings_skipped=[list(map(str, a)) for a in sq.skipped],
            )
            with open("status.tmp", "w") as fh:
                json.dump(snap, fh, default=float, indent=1)
            os.replace("status.tmp", "status.json")
        stop.wait(0.2)


threading.Thread(target=bridge, daemon=True).start()
settings = dict(
    presolve=False,  # or "native": the bridge still speaks the model's own columns. Not True (HiGHS's)
    device="gpu",
    precision="float64",  # the model's exact numbers: float32 rounding can make HiGHS's lanes solve another MIP
    node_precision="float64",
    feed_highs=True,
    lns_library=True,  # ~/.jaddle/lns_library.json plus the shipped seed specs
    cut_library=True,  # ~/.jaddle/cut_library.json: structure-driven cut templates
    batch_size=16,
    exact_nodes=0,  # see the notes: measure before turning the exact lane on
    aggregate_integers=True,
    objective_cuts=True,
    separation_threads=4,
    tree_cut_async=True,
    gpu_jump=False,
    parallel_heuristics=True,
    jump_threads=2,
    incumbent_callback=lambda e: np.save(
        f"pool/{e['objective']:.6f}_{e['source']}_{time.time():.0f}.npy", e["x"]
    ),
    incumbent_queue=iq,
    settings_queue=sq,
    status=st,
    node_queue=nq,
    cut_queue=cq,
    checkpoint="checkpoint.npz",
    checkpoint_every=600.0,
    resume_from=resume,
    verbose=True,
    log_bound="jaddle",  # the log has Jaddle's own bound; status.json has every solver's
)
settings.update(extra)
if resume:
    settings["presolve"] = "auto"  # as the checkpoint was written
res = jm.solve(MODEL, **settings)
stop.set()
print("DONE", res["status"], res["objective"], res["bound"], flush=True)
if res["x"] is not None:
    np.save("final_x.npy", res["x"])
    if os.path.exists(MODEL + ".presolve.json"):
        # MODEL is HiGHS's presolve of the original (jaddle.highs_presolve):
        # map the answer back to the original model's columns.
        from jaddle import highs_presolve
        try:
            post = highs_presolve.postsolve_file(MODEL, "final_x.npy")
            print("POSTSOLVE", post["objective"], "feasible" if post["feasible"] else "NOT feasible",
                  "->", post["file"], flush=True)
        except Exception as e:  # the reduced answer is saved either way
            print(f"POSTSOLVE failed: {e!r}", flush=True)
with open("final_result.json", "w") as fh:
    json.dump({k: v for k, v in res.items() if k != "x"}, fh, default=str, indent=1)
# Exit now: a HiGHS job that ignored the stop (one in presolve or an LP) would
# otherwise keep the process alive until its own time limit.
sys.stdout.flush()
os._exit(0)
```

