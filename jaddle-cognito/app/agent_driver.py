"""Run one coding-agent session that orchestrates a Jaddle solve, detached from the web app.

Supports two backends:
- ``claude``: starts one persistent ``claude -p`` process in stream-json mode with the
  repository as its working directory and the run folder added, sending turns on stdin.
- ``opencode``: runs ``opencode run --format json`` turn-by-turn, capturing its
  ``sessionID`` on the first turn and resuming with ``--session`` on every follow-up
  message, cadence check-in, and wrap-up.

In both modes the driver:
- forwards each line appended to ``<run>/agent/inbox.jsonl`` (``{"text": ...}``)
  as a user message, so you can talk to the agent while it works;
- when the agent goes idle before the time budget is spent, sends a check-in
  every ``--cadence`` minutes, asking it to report and carry on;
- when the budget runs out, sends one wrap-up message (section 5 of the prompt).

Everything the backend prints goes to ``<run>/agent/stream.jsonl``, with the driver's
own events interleaved as ``{"type": "cognito", ...}`` lines, and the session's
state goes to ``<run>/agent/state.json``. The web app reads those files, so the
session survives restarts of the app. SIGTERM or SIGINT ends the session; the
Jaddle run the agent started is not touched.

Usage:
    python agent_driver.py --run-dir DIR --repo REPO --deadline EPOCH \
        (--prompt-file FILE | --resume SESSION_ID) [--backend claude|opencode] [options]
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

CHECK_IN = (
    "Cadence check-in from the COGNITO console: {elapsed} of the {budget} budget used, "
    "{remaining} left. Check every worker, reassess the strategy, and report progress: "
    "incumbent, proven bound, gap, what changed and why. Leave the workers running and "
    "end your turn; the next check-in comes after {cadence} min of idleness."
)
WRAP_UP = (
    "The {budget} time budget is spent. Finish now as in section 5 of your instructions: "
    "stop the solve cleanly (SIGINT to the python process, then wait for DONE) and give "
    "the final report."
)


def human(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, m = divmod(seconds // 60, 60)
    return f"{h} h {m:02d} min" if h else f"{m} min"


def _stop_proc(proc: subprocess.Popen):
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGINT)
    except OSError:
        return
    try:
        proc.wait(15)
    except subprocess.TimeoutExpired:
        try:
            proc.terminate()
            proc.wait(10)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
                proc.wait(5)
            except OSError:
                pass


class Driver:
    def __init__(self, args):
        self.args = args
        self.backend = args.backend
        self.binary = args.binary or (args.claude if self.backend == "claude" else "opencode")
        self.run_dir = Path(args.run_dir).resolve()
        self.dir = self.run_dir / "agent"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.inbox = self.dir / "inbox.jsonl"
        self.inbox.touch()
        self.stderr_path = self.dir / "stderr.log"
        self.stream = open(self.dir / "stream.jsonl", "a", buffering=1, encoding="utf-8")
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.proc = None
        self.reader_thread = None
        self.exit_code = None
        self.budget_capped = False

        state_file = self.dir / "state.json"
        previous = json.loads(state_file.read_text()) if state_file.exists() else {}
        default_sid = args.resume if args.resume else (str(uuid.uuid4()) if self.backend == "claude" else None)
        self.state = {
            "backend": self.backend,
            "driver_pid": os.getpid(),
            "agent_pid": None,
            "claude_pid": None,
            "session_id": default_sid,
            "model": args.model,
            "model_resolved": previous.get("model_resolved") if args.resume else None,
            "effort": args.effort,
            "permission_mode": args.permission_mode,
            "max_budget_usd": args.max_budget_usd,
            "model_path": args.model_path,
            "budget_seconds": args.budget_minutes * 60,
            "cadence_minutes": args.cadence,
            "nudge": not args.no_nudge,
            "started": previous.get("started", time.time()) if args.resume else time.time(),
            "launched": time.time(),
            "deadline": args.deadline,
            "busy": False,
            "last_activity": time.time(),
            "cost_usd": previous.get("cost_usd", 0.0) if args.resume else 0.0,
            "turns": previous.get("turns", 0) if args.resume else 0,
            "check_ins": previous.get("check_ins", 0) if args.resume else 0,
            "wrapped_up": previous.get("wrapped_up", False) if args.resume else False,
            "running": True,
            "exit_code": None,
            "ended": None,
        }
        # A resumed session continues from where the earlier driver stopped reading
        # the inbox; a new session's inbox starts empty (the app sets the old one aside).
        self.inbox_offset = previous.get("inbox_offset", 0) if args.resume else 0
        self.state["inbox_offset"] = self.inbox_offset
        # Each claude process reports its own cost from zero; opencode reports per-step cost.
        self.cost_base = self.state["cost_usd"]
        self.opencode_inited = bool(args.resume)
        self.save()

    # -- bookkeeping -------------------------------------------------------
    def _save_locked(self):
        tmp = self.dir / "state.tmp"
        tmp.write_text(json.dumps(self.state, indent=1))
        os.replace(tmp, self.dir / "state.json")

    def save(self):
        with self.lock:
            self._save_locked()

    def log(self, subtype: str, **fields):
        line = json.dumps({"type": "cognito", "subtype": subtype, "t": time.time(), **fields})
        with self.lock:
            self.stream.write(line + "\n")

    def _stderr_tail(self, offset: int) -> str:
        try:
            with open(self.stderr_path, "rb") as fh:
                fh.seek(offset)
                raw = fh.read().decode("utf-8", "replace").strip()
        except OSError:
            return ""
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        return "\n".join(lines[-8:])[:1200]

    # -- claude backend (persistent stream-json process) -------------------
    def claude_command(self):
        a = self.args
        cmd = [
            self.binary, "-p",
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--verbose",
            "--model", a.model,
            "--permission-mode", a.permission_mode,
            "--permission-prompts", "none",
            "--add-dir", str(self.run_dir),
        ]
        if a.effort:
            cmd += ["--effort", a.effort]
        if a.max_budget_usd:
            cmd += ["--max-budget-usd", str(a.max_budget_usd)]
        if a.resume:
            cmd += ["--resume", a.resume]
        else:
            cmd += ["--session-id", self.state["session_id"]]
        return cmd

    def start_claude(self):
        cmd = self.claude_command()
        self.log("launch", command=cmd, resume=bool(self.args.resume), backend="claude")
        with open(self.stderr_path, "ab") as err_fh:
            self.proc = subprocess.Popen(
                cmd,
                cwd=self.args.repo,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err_fh,
                text=True,
                bufsize=1,
            )
        with self.lock:
            self.state["agent_pid"] = self.proc.pid
            self.state["claude_pid"] = self.proc.pid
            self._save_locked()
        self.reader_thread = threading.Thread(target=self.read_claude, daemon=True)
        self.reader_thread.start()

    def read_claude(self):
        for line in self.proc.stdout:
            line = line.rstrip("\n")
            if not line:
                continue
            with self.lock:
                self.stream.write(line + "\n")
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = event.get("type")
            with self.lock:
                if kind == "system" and event.get("subtype") == "init":
                    self.state["session_id"] = event.get("session_id", self.state["session_id"])
                    self.state["model_resolved"] = event.get("model")
                elif kind == "result":
                    self.state["busy"] = False
                    self.state["last_activity"] = time.time()
                    if event.get("total_cost_usd") is not None:
                        self.state["cost_usd"] = self.cost_base + event["total_cost_usd"]
                    self.state["turns"] += event.get("num_turns", 0) or 0
                elif kind == "assistant":
                    # Also covers turns Claude Code starts by itself, such as when a
                    # background task finishes: no check-in may land in the middle of one.
                    self.state["busy"] = True
                    self.state["last_activity"] = time.time()
                self._save_locked()

    def send_claude(self, text: str, kind: str):
        message = {"type": "user", "message": {"role": "user", "content": text}}
        try:
            self.proc.stdin.write(json.dumps(message) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError) as exc:
            self.log("error", text=f"could not send the {kind} message: {exc!r}")
            return
        self.log(kind, text=text)
        with self.lock:
            self.state["busy"] = True
            self.state["last_activity"] = time.time()
            self._save_locked()

    # -- opencode backend (turn-per-invocation with --session resume) ------
    def opencode_model_arg(self) -> str:
        model = (self.args.model or "").strip()
        effort = (self.args.effort or "").strip()
        if model and effort and "#" not in model:
            return f"{model}#{effort}"
        return model

    def opencode_command(self):
        a = self.args
        cmd = [self.binary, "run", "--format", "json"]
        if a.permission_mode != "default":
            cmd.append("--auto")
        model_arg = self.opencode_model_arg()
        if model_arg:
            cmd += ["--model", model_arg]
        sid = self.state.get("session_id")
        if sid:
            cmd += ["--session", sid]
        else:
            cmd += ["--title", f"Jaddle COGNITO: {self.run_dir.name}"]
        return cmd

    def opencode_env(self):
        env = dict(os.environ)
        # Allow reading/writing the run folder (which typically lives outside the repo)
        # without hanging on an interactive external_directory prompt.
        if self.args.permission_mode != "default":
            try:
                existing = json.loads(env.get("OPENCODE_PERMISSION") or "{}")
                if not isinstance(existing, dict):
                    existing = {}
            except ValueError:
                existing = {}
            ext = existing.get("external_directory")
            if isinstance(ext, dict):
                ext = dict(ext)
            else:
                ext = {}
            ext[f"{self.run_dir}/*"] = "allow"
            ext[str(self.run_dir)] = "allow"
            existing["external_directory"] = ext
            env["OPENCODE_PERMISSION"] = json.dumps(existing)
        return env

    def send_opencode(self, text: str, kind: str):
        cmd = self.opencode_command()
        stderr_offset = self.stderr_path.stat().st_size if self.stderr_path.exists() else 0
        self.log(kind, text=text)
        try:
            with open(self.stderr_path, "ab") as err_fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=self.args.repo,
                    env=self.opencode_env(),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=err_fh,
                    text=True,
                    bufsize=1,
                )
        except OSError as exc:
            self.log("error", text=f"could not start opencode for {kind}: {exc!r}")
            if not self.state.get("session_id"):
                self.exit_code = 1
                self.stop.set()
            return

        with self.lock:
            self.proc = proc
            self.state["busy"] = True
            self.state["agent_pid"] = proc.pid
            self.state["claude_pid"] = proc.pid
            self.state["last_activity"] = time.time()
            self._save_locked()

        def feed_stdin():
            try:
                proc.stdin.write(text)
                proc.stdin.close()
            except (BrokenPipeError, ValueError, OSError):
                pass

        threading.Thread(target=feed_stdin, daemon=True).start()
        self.reader_thread = threading.Thread(
            target=self.read_opencode_turn,
            args=(proc, time.time(), kind, stderr_offset),
            daemon=True,
        )
        self.reader_thread.start()

    def read_opencode_turn(self, proc: subprocess.Popen, t0: float, kind: str, stderr_offset: int):
        turn_steps = 0
        saw_error = False
        model_label = self.opencode_model_arg() or "default"
        for line in proc.stdout:
            line = line.rstrip("\n")
            if not line:
                continue
            with self.lock:
                self.stream.write(line + "\n")
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            now = time.time()
            sid = event.get("sessionID")
            emit_init = False
            hit_cap = False
            with self.lock:
                if sid and not self.state.get("session_id"):
                    self.state["session_id"] = sid
                if sid and not self.opencode_inited:
                    self.opencode_inited = True
                    self.state["model_resolved"] = model_label
                    emit_init = True
                etype = event.get("type")
                part = event.get("part") if isinstance(event.get("part"), dict) else {}
                if etype == "step_finish":
                    turn_steps += 1
                    self.state["turns"] += 1
                    cost = part.get("cost")
                    if isinstance(cost, (int, float)):
                        self.state["cost_usd"] += float(cost)
                    cap = self.args.max_budget_usd
                    if cap and self.state["cost_usd"] >= cap and not self.budget_capped:
                        self.budget_capped = True
                        hit_cap = True
                elif etype == "error":
                    saw_error = True
                self.state["last_activity"] = now
                self._save_locked()
            if emit_init:
                self.log(
                    "init",
                    session=sid,
                    model=model_label,
                    mode=self.args.permission_mode,
                    backend="opencode",
                )
            if hit_cap:
                self.log("error", text=f"spend cap (${self.args.max_budget_usd:.2f}) reached; stopping turn")
                _stop_proc(proc)
                break

        code = proc.wait()
        duration_ms = int((time.time() - t0) * 1000)
        with self.lock:
            cost_now = self.state["cost_usd"]
            sid_now = self.state.get("session_id")
            self.proc = None
            self.state["busy"] = False
            self.state["agent_pid"] = None
            self.state["claude_pid"] = None
            self.state["last_activity"] = time.time()
            self._save_locked()

        if code != 0 and not self.stop.is_set() and not self.budget_capped:
            tail = self._stderr_tail(stderr_offset)
            if tail and not saw_error:
                self.log("error", text=f"opencode exited with code {code}:\n{tail}")
            elif not saw_error:
                self.log("error", text=f"opencode exited with code {code}")

        self.log(
            "turn_result",
            status="success" if code == 0 else ("budget_capped" if self.budget_capped else "error"),
            error=code != 0 and not self.budget_capped,
            cost=cost_now,
            duration=duration_ms,
            turns=turn_steps,
            code=code,
        )

        # If the initial prompt failed before establishing a session, end the driver
        # instead of sitting idle with no session to resume.
        if kind == "prompt" and code != 0 and not sid_now:
            self.exit_code = code
            self.stop.set()

    # -- dispatch ----------------------------------------------------------
    def send(self, text: str, kind: str):
        if self.backend == "claude":
            self.send_claude(text, kind)
        else:
            self.send_opencode(text, kind)

    # -- main loop ---------------------------------------------------------
    def poll_inbox(self):
        # Turn-based backends (opencode) hold operator messages in the inbox until
        # the active turn finishes, then launch the next turn immediately.
        if self.backend != "claude" and self.state["busy"]:
            return
        size = self.inbox.stat().st_size
        if size <= self.inbox_offset:
            return
        with open(self.inbox, encoding="utf-8") as fh:
            fh.seek(self.inbox_offset)
            chunk = fh.read()
        complete, _, _ = chunk.rpartition("\n")
        if not complete:
            return
        self.inbox_offset += len((complete + "\n").encode("utf-8"))
        with self.lock:
            self.state["inbox_offset"] = self.inbox_offset
            self._save_locked()
        messages = []
        for line in complete.splitlines():
            try:
                text = json.loads(line)["text"].strip()
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                continue
            if text:
                messages.append(text)
        if not messages:
            return
        if self.backend == "claude":
            for text in messages:
                self.send(text, "user")
        else:
            self.send("\n\n".join(messages), "user")

    def pace(self):
        if self.budget_capped:
            return
        now = time.time()
        st = self.state
        budget = human(st["budget_seconds"])
        if now >= st["deadline"]:
            if not st["wrapped_up"]:
                if self.backend != "claude" and st["busy"]:
                    return
                with self.lock:
                    st["wrapped_up"] = True
                    self._save_locked()
                self.send(WRAP_UP.format(budget=budget), "wrapup")
            return
        if not st["nudge"] or st["busy"]:
            return
        if now - st["last_activity"] >= self.args.cadence * 60:
            with self.lock:
                st["check_ins"] += 1
                self._save_locked()
            self.send(
                CHECK_IN.format(
                    elapsed=human(now - st["started"]),
                    budget=budget,
                    remaining=human(st["deadline"] - now),
                    cadence=f"{self.args.cadence:g}",
                ),
                "checkin",
            )

    def run(self):
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_: self.stop.set())
        if self.backend == "claude":
            self.start_claude()
            if self.args.prompt_file:
                self.send(Path(self.args.prompt_file).read_text(encoding="utf-8"), "prompt")
            while not self.stop.is_set() and self.proc.poll() is None:
                self.poll_inbox()
                self.pace()
                self.stop.wait(1.0)
        else:
            self.log("launch", command=self.opencode_command(), resume=bool(self.args.resume), backend="opencode")
            if self.args.prompt_file:
                self.send(Path(self.args.prompt_file).read_text(encoding="utf-8"), "prompt")
            while not self.stop.is_set():
                self.poll_inbox()
                self.pace()
                self.stop.wait(1.0)
        self.finish()

    def finish(self):
        proc = self.proc
        if proc is not None and proc.poll() is None:
            self.log("stopping", text="session ended from the console")
            _stop_proc(proc)
        if self.reader_thread is not None and self.reader_thread.is_alive():
            self.reader_thread.join(timeout=2.0)
        else:
            time.sleep(0.2)
        code = self.exit_code if self.exit_code is not None else (proc.returncode if proc is not None else 0)
        self.log("exit", code=code)
        with self.lock:
            self.state.update(running=False, busy=False, agent_pid=None, claude_pid=None, exit_code=code, ended=time.time())
            self._save_locked()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--repo", required=True, help="working directory for the agent (the Jaddle repository)")
    p.add_argument("--backend", choices=("claude", "opencode"), default="claude")
    p.add_argument("--binary", help="path to the backend CLI binary (defaults to --claude or opencode)")
    p.add_argument("--prompt-file", help="first message: the filled prompt")
    p.add_argument("--resume", help="session id to continue instead of starting a new one")
    p.add_argument("--deadline", type=float, required=True, help="end of the time budget, epoch seconds")
    p.add_argument("--budget-minutes", type=float, required=True)
    p.add_argument("--cadence", type=float, default=15.0, help="minutes between check-ins")
    p.add_argument("--no-nudge", action="store_true", help="send no check-ins (the wrap-up is still sent)")
    p.add_argument("--model", default="")
    p.add_argument("--effort", default="")
    p.add_argument("--permission-mode", default="auto")
    p.add_argument("--max-budget-usd", type=float)
    p.add_argument("--model-path", default="")
    p.add_argument("--claude", default="claude")
    args = p.parse_args()
    if args.backend == "claude" and not args.model:
        args.model = "opus"
    if not args.prompt_file and not args.resume:
        p.error("give --prompt-file or --resume")
    Driver(args).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
