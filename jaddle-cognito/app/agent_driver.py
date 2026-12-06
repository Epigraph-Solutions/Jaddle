"""Run one Claude Code session that orchestrates a Jaddle solve, detached from the web app.

The driver starts ``claude -p`` in stream-json mode with the repository as its
working directory and the run folder added, sends it the filled prompt, and then:

- forwards each line appended to ``<run>/agent/inbox.jsonl`` (``{"text": ...}``)
  as a user message, so you can talk to the agent while it works;
- when the agent goes idle before the time budget is spent, sends a check-in
  every ``--cadence`` minutes, asking it to report and carry on;
- when the budget runs out, sends one wrap-up message (section 5 of the prompt).

Everything Claude prints goes to ``<run>/agent/stream.jsonl``, with the driver's
own events interleaved as ``{"type": "cognito", ...}`` lines, and the session's
state goes to ``<run>/agent/state.json``. The web app reads those files, so the
session survives restarts of the app. SIGTERM or SIGINT ends the session; the
Jaddle run the agent started is not touched.

Usage:
    python agent_driver.py --run-dir DIR --repo REPO --deadline EPOCH \
        (--prompt-file FILE | --resume SESSION_ID) [options]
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


class Driver:
    def __init__(self, args):
        self.args = args
        self.run_dir = Path(args.run_dir).resolve()
        self.dir = self.run_dir / "agent"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.inbox = self.dir / "inbox.jsonl"
        self.inbox.touch()
        self.stream = open(self.dir / "stream.jsonl", "a", buffering=1, encoding="utf-8")
        self.lock = threading.Lock()
        self.stop = threading.Event()
        state_file = self.dir / "state.json"
        previous = json.loads(state_file.read_text()) if state_file.exists() else {}
        self.state = {
            "driver_pid": os.getpid(),
            "claude_pid": None,
            "session_id": args.resume or str(uuid.uuid4()),
            "model": args.model,
            "effort": args.effort,
            "permission_mode": args.permission_mode,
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
        # Each claude process reports its own cost from zero.
        self.cost_base = self.state["cost_usd"]
        self.save()

    # -- bookkeeping -------------------------------------------------------
    def save(self):
        tmp = self.dir / "state.tmp"
        tmp.write_text(json.dumps(self.state, indent=1))
        os.replace(tmp, self.dir / "state.json")

    def log(self, subtype: str, **fields):
        line = json.dumps({"type": "cognito", "subtype": subtype, "t": time.time(), **fields})
        with self.lock:
            self.stream.write(line + "\n")

    # -- claude ------------------------------------------------------------
    def command(self):
        a = self.args
        cmd = [
            a.claude, "-p",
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

    def start(self):
        cmd = self.command()
        self.log("launch", command=cmd, resume=bool(self.args.resume))
        self.proc = subprocess.Popen(
            cmd,
            cwd=self.args.repo,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=open(self.dir / "stderr.log", "ab"),
            text=True,
            bufsize=1,
        )
        self.state["claude_pid"] = self.proc.pid
        self.save()
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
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
            self.save()

    def send(self, text: str, kind: str):
        message = {"type": "user", "message": {"role": "user", "content": text}}
        try:
            self.proc.stdin.write(json.dumps(message) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, ValueError, OSError) as exc:
            self.log("error", text=f"could not send the {kind} message: {exc!r}")
            return
        self.log(kind, text=text)
        self.state["busy"] = True
        self.state["last_activity"] = time.time()
        self.save()

    # -- main loop ---------------------------------------------------------
    def poll_inbox(self):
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
        self.state["inbox_offset"] = self.inbox_offset
        self.save()
        for line in complete.splitlines():
            try:
                text = json.loads(line)["text"].strip()
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
                continue
            if text:
                self.send(text, "user")

    def pace(self):
        now = time.time()
        st = self.state
        budget = human(st["budget_seconds"])
        if now >= st["deadline"]:
            if not st["wrapped_up"]:
                st["wrapped_up"] = True
                self.send(WRAP_UP.format(budget=budget), "wrapup")
            return
        if not st["nudge"] or st["busy"]:
            return
        if now - st["last_activity"] >= self.args.cadence * 60:
            st["check_ins"] += 1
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
        self.start()
        if self.args.prompt_file:
            self.send(Path(self.args.prompt_file).read_text(encoding="utf-8"), "prompt")
        while not self.stop.is_set() and self.proc.poll() is None:
            self.poll_inbox()
            self.pace()
            self.stop.wait(1.0)
        self.finish()

    def finish(self):
        if self.proc.poll() is None:
            self.log("stopping", text="session ended from the console")
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        time.sleep(0.5)  # let the reader thread drain the last lines
        code = self.proc.returncode
        self.log("exit", code=code)
        self.state.update(running=False, busy=False, exit_code=code, ended=time.time())
        self.save()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--repo", required=True, help="working directory for Claude (the Jaddle repository)")
    p.add_argument("--prompt-file", help="first message: the filled prompt")
    p.add_argument("--resume", help="session id to continue instead of starting a new one")
    p.add_argument("--deadline", type=float, required=True, help="end of the time budget, epoch seconds")
    p.add_argument("--budget-minutes", type=float, required=True)
    p.add_argument("--cadence", type=float, default=15.0, help="minutes between check-ins")
    p.add_argument("--no-nudge", action="store_true", help="send no check-ins (the wrap-up is still sent)")
    p.add_argument("--model", default="opus")
    p.add_argument("--effort", default="high")
    p.add_argument("--permission-mode", default="auto")
    p.add_argument("--max-budget-usd", type=float)
    p.add_argument("--model-path", default="")
    p.add_argument("--claude", default="claude")
    args = p.parse_args()
    if not args.prompt_file and not args.resume:
        p.error("give --prompt-file or --resume")
    Driver(args).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
