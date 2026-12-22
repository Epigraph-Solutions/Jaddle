"""COGNITO from the command line: the console's Run and Orchestrate, without the web page.

    server.py --run MODEL           start Jaddle on MODEL and stream its log
    server.py --orchestrate MODEL   start a coding-agent session (Claude Code or OpenCode)
                                    that orchestrates the solve, and stream its transcript
                                    with a status line now and then

Both use the run folder (--run-dir, default ./cognito_runs/<model name>) exactly as the console
does: the same seed script, settings, prompt and files, so the console can open the folder
at any time, during the run or after it. Ctrl-C stops the solve cleanly (Jaddle: SIGINT,
then it writes its checkpoint and DONE; the agent: its driver is stopped); a second Ctrl-C
leaves it running in the background and exits. --detach starts it and exits at once.
With --orchestrate, a line typed on the terminal is sent to the agent as a message, and
-v/--verbose streams Jaddle's log as well (lines marked "│ run1 │"). --run always streams it.
"""

import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import server as S

MODEL_SUFFIXES = (".gz", ".bz2", ".xz", ".zst", ".mps", ".lp", ".json", ".mof", ".py")


def add_arguments(p):
    g = p.add_argument_group("command line (no web console)")
    mode = g.add_mutually_exclusive_group()
    mode.add_argument("--run", metavar="MODEL", help="run Jaddle on MODEL (MPS, LP or a CVXPY script) and stream its log")
    mode.add_argument("--orchestrate", metavar="MODEL", help="let a coding agent (Claude Code or OpenCode) orchestrate the solve of MODEL")
    g.add_argument("--settings", metavar="JSON", help="jm.solve settings, as the console's Settings: '{\"batch_size\": 32}'")
    g.add_argument("--resume", action="store_true", help="--run: resume from the run folder's checkpoint.npz")
    g.add_argument("--presolve", action="store_true",
                   help="presolve MODEL with HiGHS first: the run solves the run folder's presolved.mps, "
                        "and the answer is postsolved at the end (final_x_original.npy)")
    g.add_argument("--detach", action="store_true", help="start in the background and exit")
    g.add_argument("--budget", type=float, default=240, metavar="MIN", help="--orchestrate: wall-time budget, minutes (240)")
    g.add_argument("--cadence", type=float, default=15, metavar="MIN", help="--orchestrate: report every MIN minutes (15)")
    g.add_argument("--backend", choices=S.BACKENDS, default=None,
                   help="--orchestrate: agent backend (claude or opencode; auto-detected if omitted)")
    g.add_argument("--model", default=None,
                   help="--orchestrate: agent model (e.g. opus for claude, provider/model for opencode)")
    g.add_argument("--claude-model", default=None, help="--orchestrate: alias for --model")
    g.add_argument("--effort", default=None, help="--orchestrate: reasoning effort / variant (claude default: high)")
    g.add_argument("--permission-mode", default="auto", help="--orchestrate: permission mode (auto)")
    g.add_argument("--max-budget-usd", type=float, help="--orchestrate: spend cap, USD")
    g.add_argument("--guidance", help="--orchestrate: extra guidance appended to the prompt")
    g.add_argument("--no-nudge", action="store_true", help="--orchestrate: no check-in when the agent is idle")
    g.add_argument("-v", "--verbose", action="store_true",
                   help="--orchestrate: stream Jaddle's log (jaddle_run*.log) beside the agent's transcript, "
                        "in place of the status lines")
    g.add_argument("--status-every", type=float, default=60, metavar="S", help="--orchestrate: seconds between status lines (60)")


def default_run_dir(model):
    name = Path(model).name
    while True:
        stem, dot, ext = name.rpartition(".")
        if not dot or "." + ext.lower() not in MODEL_SUFFIXES:
            break
        name = stem
    return Path.cwd() / "cognito_runs" / name


def status_line(run_dir):
    st = S.read_json(run_dir / "status.json")
    if not st:
        return None
    gap = st.get("gap")
    gap = "—" if gap is None else f"{100 * gap:.3f}%"
    return (f"[status {S.human_minutes(st.get('seconds', 0) / 60) if st.get('seconds') else '—'}] "
            f"incumbent {st.get('objective')}  bound {st.get('bound')}  gap {gap}  "
            f"nodes {st.get('nodes')} ({st.get('open_nodes')} open)  phase {st.get('phase')}")


class Interrupts:
    """First Ctrl-C: ``stop()``. Second: detach (leave the background process running)."""

    def __init__(self, stop, what):
        self.stop, self.what, self.count = stop, what, 0
        signal.signal(signal.SIGINT, self.handle)

    def handle(self, *_):
        self.count += 1
        if self.count == 1:
            print(f"\n— stopping {self.what} cleanly (Ctrl-C again to leave it running and exit)", flush=True)
            try:
                self.stop()
            except Exception as exc:  # already gone
                print(f"— {exc}", flush=True)
        else:
            raise KeyboardInterrupt

    @property
    def detached(self):
        return self.count >= 2


def child_alive(pid):
    """Whether ``pid`` still runs. Jaddle is this process's child, so it is reaped here: an
    exited child stays a zombie, which ``pid_alive`` still sees, until its parent waits on it."""
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)
        return done == 0
    except ChildProcessError:  # not ours
        return S.pid_alive(pid)


def follow_run(run_dir, log, pid):
    stop = Interrupts(lambda: os.kill(pid, signal.SIGINT), "Jaddle")
    done = None
    try:
        with open(log, "r", encoding="utf-8", errors="replace") as fh:
            while True:
                line = fh.readline()
                if line:
                    sys.stdout.write(line); sys.stdout.flush()
                    m = S.DONE_LINE.match(line)
                    if m:
                        done = m.groups()
                    continue
                if not child_alive(pid):
                    rest = fh.read()
                    if rest:
                        sys.stdout.write(rest)
                    break
                time.sleep(0.3)
    except KeyboardInterrupt:
        print(f"\nJaddle keeps running (pid {pid}); log {log}", flush=True)
        return 0
    if done:
        print(f"\nDONE: status {done[0]}, objective {done[1]}, bound {done[2]}  ({run_dir})")
        return 0
    print(f"\nJaddle exited without a DONE line; see {log}")
    return 1


class LogFollower:
    """Jaddle's logs in the run folder (``jaddle_run*.log``) as they grow, for ``--verbose``:
    logs there before the start are read from their end, new ones (the agent's runs) from
    their beginning. Lines are marked with a bar to set them apart from the agent's."""

    def __init__(self, run_dir):
        self.run_dir = run_dir
        self.offsets = {p: p.stat().st_size for p in run_dir.glob("jaddle_run*.log")}
        self.rest = {}

    def poll(self):
        for path in sorted(self.run_dir.glob("jaddle_run*.log")):
            size = path.stat().st_size
            start = self.offsets.get(path, 0)
            if size < start:  # rewritten
                start = 0
            if size == start:
                continue
            with open(path, "rb") as fh:
                fh.seek(start)
                data = self.rest.pop(path, b"") + fh.read(size - start)
            self.offsets[path] = size
            lines = data.split(b"\n")
            if lines[-1]:
                self.rest[path] = lines[-1]
            for raw in lines[:-1]:
                print(f"│ {path.stem[len('jaddle_'):]} │ " + raw.decode("utf-8", "replace"))
        sys.stdout.flush()


def print_event(ev):
    k = ev["k"]
    if k == "text":
        print("\n" + ev["text"].rstrip())
    elif k == "tool":
        print(f"  ▸ {ev.get('name')}: {(ev.get('head') or '').splitlines()[0] if ev.get('head') else ''}")
    elif k == "tool_result" and ev.get("error"):
        print("  ✗ " + (ev.get("text") or "").strip().splitlines()[0][:200] if (ev.get("text") or "").strip() else "  ✗ error")
    elif k in ("checkin", "wrapup", "user"):
        label = {"checkin": "check-in", "wrapup": "wrap-up", "user": "you"}[k]
        print(f"\n[{label}] " + (ev.get("text") or "").strip())
    elif k in ("error", "stopping"):
        print(f"\n[{k}] " + (ev.get("text") or "").strip())
    elif k == "init":
        bits = [f"session {ev.get('session')}"]
        if ev.get("backend"):
            bits.append(ev["backend"])
        if ev.get("model"):
            bits.append(ev["model"])
        if ev.get("mode"):
            bits.append(ev["mode"])
        print("[" + " · ".join(bits) + "]")
    elif k == "result":
        cost = ev.get("cost")
        print(f"\n[result {ev.get('subtype')}" + (f" · ${cost:.2f}" if cost is not None else "")
              + (f" · {ev['turns']} turns" if ev.get("turns") else "") + "]")
    elif k == "exit":
        print(f"[agent exited, code {ev.get('code')}]")
    sys.stdout.flush()


def read_messages(run_dir):
    """Lines typed on the terminal go to the agent's inbox."""
    for line in sys.stdin:
        text = line.strip()
        if text:
            try:
                S.agent_message({"dir": str(run_dir), "text": text})
            except ValueError as exc:
                print(f"— not sent: {exc}", flush=True)


def follow_agent(run_dir, status_every, verbose=False):
    def stop():
        S.agent_stop({"dir": str(run_dir)})
    stop_ctl = Interrupts(stop, "the agent")
    if sys.stdin.isatty():
        threading.Thread(target=read_messages, args=(run_dir,), daemon=True).start()
        print("(type a line and press Enter to message the agent)")
    offset, last_status, started = 0, 0.0, time.time()
    logs = LogFollower(run_dir) if verbose else None
    try:
        while True:
            events, offset = S.agent_events(run_dir, offset)
            for ev in events:
                print_event(ev)
            if logs:
                logs.poll()
            if not logs and time.time() - last_status >= status_every:
                last_status = time.time()
                line = status_line(run_dir)
                if line:
                    print(line, flush=True)
            st = S.agent_state(run_dir)
            if st is not None and not st.get("alive") and time.time() - started > 5:
                events, offset = S.agent_events(run_dir, offset)
                for ev in events:
                    print_event(ev)
                break
            time.sleep(1.0)
    except KeyboardInterrupt:
        print(f"\nThe agent keeps running; follow it in the console or {run_dir / 'agent' / 'stream.jsonl'}", flush=True)
        return 0
    line = status_line(run_dir)
    if line:
        print("\n" + line)
    jaddle = S.jaddle_process(run_dir)
    if jaddle:
        print(f"Jaddle is still running (pid {jaddle['pid']}): stop it with kill -INT {jaddle['pid']}")
    return 0


def main(args):
    model = args.run or args.orchestrate
    model_path = Path(model).expanduser().resolve()
    if not model_path.exists():
        print(f"model file not found: {model}", file=sys.stderr)
        return 2
    run_dir = Path(args.run_dir).expanduser().resolve() if args.run_dir else default_run_dir(model_path)
    try:
        settings = json.loads(args.settings) if args.settings else None
    except ValueError as exc:
        print(f"--settings is not valid JSON: {exc}", file=sys.stderr)
        return 2
    try:
        if args.run:
            seed = run_dir / "run_jaddle.py"
            if seed.exists():
                print(f"using the run folder's run_jaddle.py (it solves {S.model_from_seed(run_dir) or 'its own model'})")
            res = S.jaddle_start({"dir": str(run_dir), "model_path": str(model_path),
                                  "solve_settings": settings, "resume": args.resume,
                                  "presolve": args.presolve})
            log = run_dir / res["log"]
            print(f"Jaddle started (pid {res['pid']}) in {run_dir}; log {log.name}", flush=True)
            if args.detach:
                print(f"stop it cleanly with: kill -INT {res['pid']}")
                return 0
            return follow_run(run_dir, log, res["pid"])
        backend = args.backend or S.default_backend()
        model_choice = args.model if args.model is not None else args.claude_model
        if model_choice is None:
            model_choice = "opus" if backend == "claude" else ""
        effort_choice = args.effort if args.effort is not None else ("high" if backend == "claude" else "")
        body = {
            "dir": str(run_dir), "model_path": str(model_path), "budget_minutes": args.budget,
            "cadence": args.cadence, "backend": backend, "model": model_choice, "effort": effort_choice,
            "permission_mode": args.permission_mode, "max_budget_usd": args.max_budget_usd,
            "nudge": not args.no_nudge, "guidance": args.guidance, "solve_settings": settings, "presolve": args.presolve,
        }
        if not S.find_backend_bin(backend):
            print(f"the {backend} CLI is not on PATH", file=sys.stderr)
            return 2
        S.agent_start(body)
        print(f"Orchestration started ({backend}) in {run_dir} for {S.human_minutes(args.budget)}", flush=True)
        if args.detach:
            print(f"follow it with the console (server.py --run-dir {run_dir} --open) "
                  f"or stop it with: kill $(python -c 'import json;print(json.load(open(\"{run_dir}/agent/state.json\"))[\"driver_pid\"])')")
            return 0
        for _ in range(50):  # the driver writes state.json as it starts
            if S.agent_state(run_dir):
                break
            time.sleep(0.1)
        return follow_agent(run_dir, args.status_every, args.verbose)
    except (ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
