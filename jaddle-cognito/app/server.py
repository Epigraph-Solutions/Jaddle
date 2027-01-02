"""COGNITO console: a local web app to monitor and steer a Jaddle solve.

It works on one run folder at a time, the folder the jaddle-cognito prompt calls
{LOG_DIR}: it reads status.json, pool/, nodes/, inbox/ and the jaddle_run*.log
files the seed script writes, writes live settings, node claims and incumbents
into the inbox, starts and stops Jaddle, and runs a coding-agent session (Claude
Code or OpenCode) that orchestrates the solve from prompt_template.md (see
agent_driver.py).

Standard library only (numpy, when importable, adds node bounds and depths).

Usage:
    python jaddle-cognito/app/server.py [--run-dir DIR] [--port 8765] [--open]
    python jaddle-cognito/app/server.py --run MODEL [--run-dir DIR] [--settings JSON] [--resume] [--detach]
    python jaddle-cognito/app/server.py --orchestrate MODEL [--run-dir DIR] [--budget MIN] [--detach] ...
The last two work without the web console: see cli.py.
then open http://127.0.0.1:8765 (--open does that for you, and only opens the
browser if the console is already running on that port). --open uses a
Chromium-family browser's app mode (a window with no tabs or address bar) when
one is installed, else a normal browser tab; set COGNITO_BROWSER to the browser
command to choose one.
"""

import argparse
import ast
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import urllib.request
import webbrowser
from urllib.parse import parse_qs, quote, urlparse

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
COGNITO = HERE.parent
REPO = COGNITO.parent
MIP_SOURCE = REPO / "jaddle" / "jaddle_mip.py"
SETTINGS_DIR = COGNITO / "settings"
PRESET_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

sys.path.insert(0, str(COGNITO))
from create_prompt import FIELD, TEMPLATE  # noqa: E402  (the template and its placeholder pattern)

try:
    import numpy as np
except ImportError:  # the console works without it, minus node details
    np = None

SKIP_EXES = {"bash", "sh", "zsh", "dash", "sleep", "tail", "timeout", "nohup", "ps", "awk", "grep", "curl"}
POOL_NAME = re.compile(r"^(-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)_(.+)_(\d+)\.npy$")
# One row of Jaddle's progress table: Src Proc InQueue Leaves Expl% BestBound[j|h|s|n] BestSol Gap Cuts InLp Confl Epochs Time
# (the bound's holder: Jaddle, HiGHS, SCIP or Lean; "*" from older logs means HiGHS)
LOG_ROW = re.compile(
    r"^ ([A-Za-z0-9 ]) +(\d+) +(\d+) +(\d+) +([\d.]+)% +(-?inf|nan|[^\s*jhsnw]+)([*jhsnw]?) +(\S+) +(\S+) +(\d+) +(\d+) +(\d+) +(\d+) +([\d.]+)s\s*$"
)
SRC_LEGEND = re.compile(r"([A-Za-z0-9]) => ([^;]+)")
DONE_LINE = re.compile(r"^DONE (\S+) (\S+) (\S+)\s*$")  # the seed script's last line: status, objective, bound


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def num(text):
    try:
        return float(text.rstrip("%"))
    except (ValueError, AttributeError):
        return None


def finite(x):
    return x if isinstance(x, (int, float)) and x == x and abs(x) != float("inf") else None


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, path)


def human_minutes(minutes):
    minutes = float(minutes)
    if minutes >= 60 and minutes % 60 == 0:
        h = int(minutes // 60)
        return f"{h} hour" + ("s" if h != 1 else "")
    if minutes >= 60:
        return f"{minutes / 60:g} hours"
    return f"{minutes:g} minutes"


def run_dir_from(value):
    if not value:
        raise ValueError("no run folder given")
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError("give the run folder as an absolute path")
    return path.resolve()


# Model files HiGHS reads, and CVXPY model scripts (see prepare_model).
MODEL_FILE = re.compile(r"(\.(mps|lp|mof\.json)(\.(gz|bz2|xz|zst))?|\.py)$", re.I)


def complete_path(text, dirs_only=False, limit=200):
    """Completions for a path being typed: folders, and (unless dirs_only) the model files among the files."""
    text = os.path.expanduser(text or "")
    if not text.startswith("/"):
        return {"base": None, "entries": []}
    base, _, stem = text.rpartition("/")
    base = base or "/"
    try:
        with os.scandir(base) as it:
            found = []
            for entry in it:
                name = entry.name
                if not name.startswith(stem) or (name.startswith(".") and not stem.startswith(".")):
                    continue
                try:
                    is_dir = entry.is_dir()
                except OSError:
                    continue
                if is_dir or (not dirs_only and MODEL_FILE.search(name)):
                    found.append((not is_dir, name.lower(), name, is_dir))
    except OSError:
        return {"base": base, "entries": []}
    found.sort()
    prefix = base.rstrip("/") + "/"
    return {
        "base": prefix,
        "entries": [{"path": prefix + name + ("/" if is_dir else ""), "name": name, "dir": is_dir}
                    for _, _, name, is_dir in found[:limit]],
        "more": max(0, len(found) - limit),
    }


def pid_alive(pid):
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, PermissionError, ValueError):
        return False
    return True


def cmdline(pid):
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return []


# ---------------------------------------------------------------------------
# Jaddle facts read from the repository
# ---------------------------------------------------------------------------
def live_settings():
    """SettingsQueue.LIVE with types, read from jaddle_mip.py without importing it (no JAX start-up)."""
    try:
        tree = ast.parse(MIP_SOURCE.read_text())
    except (OSError, SyntaxError):
        return []
    found, heuristics = [], []
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)):
            continue
        name = getattr(node.targets[0], "id", None)
        if name == "_LIVE_SETTINGS":
            for key, val in zip(node.value.keys, node.value.values):
                if not isinstance(key, ast.Constant) or not isinstance(val, ast.Tuple):
                    continue
                kind = getattr(val.elts[1], "id", "float")
                least = val.elts[2].value if isinstance(val.elts[2], ast.Constant) else None
                nullable = bool(val.elts[3].value) if isinstance(val.elts[3], ast.Constant) else False
                found.append({"name": key.value, "type": kind, "min": least, "nullable": nullable, "group": "search"})
        elif name == "_LIVE_HEURISTICS":
            heuristics = [k.value for k in node.value.keys if isinstance(k, ast.Constant)]
    found += [{"name": h, "type": "bool", "min": None, "nullable": False, "group": "heuristic"} for h in [*heuristics, "heuristics"]]
    return found


LIVE = {s["name"]: s for s in live_settings()}


# ---------------------------------------------------------------------------
# jm.solve's own settings: the Settings switchboard, used by Run and Orchestrate
# ---------------------------------------------------------------------------
# The docstring's sections, folded into the switchboard's groups.
SOLVE_GROUPS = {
    "Limits and output": ("General", "Limits, queues and output"),
    "Root and presolve": ("Root", "Symmetry", "Restarts", "Coefficient tightening", "Probing",
                          "Iterative refinement", "Starting solution"),
    "Cuts": ("Root cuts", "Tree cuts", "In-out separation", "Cut pool propagation"),
    "Tree and nodes": ("Lean tree", "Nodes", "Node LPs", "Batched nodes", "Node selection", "Bounds from duals",
                       "Conflicts", "Objective propagation", "Integral objective", "Objective-aware propagation",
                       "More from the incumbent", "Branching on implied integers", "The support gate",
                       "Node crossover"),
    "Branching": ("Branching",),
    "Device and precision": ("Device", "Precision"),
    "Exact nodes": ("Exact nodes",),
}
SOLVE_GROUP_ORDER = [*SOLVE_GROUPS, "HiGHS alongside", "Primal heuristics", "Other"]
# Settings the docstring first mentions in passing, placed by hand.
SOLVE_GROUP_PINS = {
    **dict.fromkeys(("mip_rel_gap", "mip_abs_gap", "max_nodes", "max_seconds", "primal_target", "verbose",
                     "log_every_seconds", "memory_limit", "max_open_nodes"), "Limits and output"),
    **dict.fromkeys(("feed_highs", "park_tree", "highs_feed_options", "highs_options", "feed_scip", "scip_feed_options", "feed_scip_threads", "feed_lean", "feed_lean_threads", "feed_lean_cuts", "feed_lean_options", "feed_lean_engine", "feed_twin", "feed_twin_threads", "feed_twin_options", "twin_feed_log", "shared_root", "share_lean_tree"), "HiGHS alongside"),
    **dict.fromkeys(("gpu_jump", "gpu_jump_chains", "gpu_jump_moves", "parallel_heuristics", "jump_threads"),
                    "Primal heuristics"),
}
# Settings whose boolean default hides further values: shown as a list of these.
# presolve has no True: HiGHS's cannot serve the seed's queues.
SOLVE_CHOICES = {"submip_solver": ["highs", "native", "jaddle"], "lean_cuts": [False, True, "node"], "feed_lean_cuts": [False, True, "node"],
                 "presolve": [False, "native"]}
# Settings the seed script owns: the switchboard shows them locked.
SEED_OWNED = {
    "model": "set from the Model field",
    "checkpoint": "the seed writes checkpoint.npz",
    "resume_from": "the seed's first argument (Steer › Jaddle: resume from checkpoint.npz)",
    "mip_start": "an array: send a starting point through inbox/inc instead",
    "incumbent_callback": "the seed's bridge: writes pool/",
    "incumbent_queue": "the seed's bridge: inbox/inc",
    "settings_queue": "the seed's bridge: inbox/set",
    "status": "the seed's bridge: status.json",
    "node_queue": "the seed's bridge: nodes/ and inbox/claims",
    "cut_queue": "the seed's bridge: inbox/cuts",
}


def _literal(node, constants):
    try:
        return True, ast.literal_eval(node)
    except ValueError:
        if isinstance(node, ast.Name) and node.id in constants:
            return True, constants[node.id]
        return False, None


def solve_params():
    """jm.solve's settings, read from jaddle_mip.py without importing it: name, default, type,
    group and the docstring's sentence on it."""
    try:
        tree = ast.parse(MIP_SOURCE.read_text())
    except (OSError, SyntaxError):
        return []
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            ok, value = _literal(node.value, {})
            if ok:
                constants[node.targets[0].id] = value
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve"), None)
    if fn is None:
        return []
    doc = ast.get_docstring(fn) or ""
    sections, title, lines = [], "General", []
    for line in doc.splitlines():
        m = re.match(r"\* \*\*(.+?)\*\*", line)
        if m:
            sections.append((title, lines))
            title, lines = m.group(1).rstrip("."), [line[2:]]
        elif line and not line.startswith((" ", "*")) and title != "General":
            sections.append((title, lines))
            title, lines = "Limits, queues and output", [line]
        else:
            lines.append(line)
    sections.append((title, lines))
    texts = [(t, " ".join(x.strip() for x in ls), ls[0] if ls else "") for t, ls in sections]
    group_of = {sec: g for g, secs in SOLVE_GROUPS.items() for sec in secs}
    args = fn.args.args
    defaults = [None] * (len(args) - len(fn.args.defaults)) + list(fn.args.defaults)
    out = []
    for arg, node in zip(args, defaults):
        name = arg.arg
        ok, default = (True, None) if node is None else _literal(node, constants)
        if isinstance(default, tuple):
            default = list(default)
        kind = ("bool" if isinstance(default, bool) else "int" if isinstance(default, int)
                else "float" if isinstance(default, float) else "str" if isinstance(default, str) else "any")
        if name in SOLVE_CHOICES:
            kind = "choice"
        # Its section: the one whose heading names it, else the limits paragraph, else the first
        # that mentions it.
        tag = f"``{name}``"
        hits = [(t, text) for t, text, head in texts if tag in text]
        pick = (next(((t, x) for t, x, head in texts if tag in head), None)
                or next(((t, x) for t, x in hits if t == "Limits, queues and output"), None)
                or (hits[0] if hits else None))
        section, sentence = None, ""
        if pick:
            section, text = pick
            i = text.find(tag)
            before = text.rfind(". ", 0, i)
            start = before + 2 if before >= 0 else 0
            end = text.find(". ", i)
            sentence = text[start:end + 1 if end >= 0 else len(text)].replace("``", "").replace("**", "")
            if len(sentence) > 420:
                sentence = sentence[:417] + "…"
        if name in SOLVE_GROUP_PINS:
            group = SOLVE_GROUP_PINS[name]
        elif section in group_of:
            group = group_of[section]
        elif section is not None and section != "General":
            group = "Primal heuristics"
        elif "cut" in name or "separation" in name or name.startswith(("mir", "implied_integer")):
            group = "Cuts"
        elif any(k in name for k in ("dive", "jump", "crossover", "submip", "rounding")):
            group = "Primal heuristics"
        elif name.startswith("exact"):
            group = "Exact nodes"
        elif "strong" in name or "plunge" in name:
            group = "Branching"
        elif "tolerance" in name or name.startswith("log_"):
            group = "Limits and output"
        else:
            group = "Other"
        out.append({"name": name, "default": default if ok else None, "known": ok, "type": kind,
                    "choices": SOLVE_CHOICES.get(name),
                    "group": group, "section": section, "doc": sentence})
    return out


SOLVE = {p["name"]: p for p in solve_params()}


def seed_settings(seed_text):
    """The literal entries of the seed's ``settings = dict(...)``, and the names set there otherwise."""
    try:
        tree = ast.parse(seed_text)
    except SyntaxError:
        return {}, set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", None) == "settings"
                and isinstance(node.value, ast.Call) and getattr(node.value.func, "id", None) == "dict"):
            values, other = {}, set()
            for kw in node.value.keywords:
                try:
                    values[kw.arg] = ast.literal_eval(kw.value)
                except ValueError:
                    other.add(kw.arg)
            return values, other
    return {}, set()


def solve_settings_view(run_dir):
    """What the Settings switchboard shows: every jm.solve setting, the run folder's seed values
    (its run_jaddle.py, or the template's seed for a new folder) and the ones the seed owns."""
    seed_file = run_dir / "run_jaddle.py" if run_dir else None
    if seed_file is not None and seed_file.exists():
        text, source = seed_file.read_text(), "run_jaddle.py"
    else:
        text, source = seed_script("MODEL", run_dir or Path("/")), "the prompt's seed script"
    values, other = seed_settings(text)
    owned = dict(SEED_OWNED)
    for name in other:
        owned.setdefault(name, "set by the seed script")
    return {"params": list(SOLVE.values()), "groups": SOLVE_GROUP_ORDER, "seed": values,
            "owned": owned, "source": source}


def check_solve_settings(settings):
    """The switchboard's choices, checked against jm.solve's settings: a dict of name -> value."""
    if not settings:
        return {}
    if not isinstance(settings, dict):
        raise ValueError("solve settings must be an object")
    out = {}
    for name, value in settings.items():
        spec = SOLVE.get(name)
        if spec is None:
            raise ValueError(f"'{name}' is not a setting of jm.solve")
        if name in SEED_OWNED:
            raise ValueError(f"'{name}' is set by the seed script: {SEED_OWNED[name]}")
        kind = spec["type"]
        if value is not None:
            if kind == "bool" and not isinstance(value, bool):
                raise ValueError(f"'{name}' takes true or false")
            if kind == "int" and (isinstance(value, bool) or not isinstance(value, int)):
                raise ValueError(f"'{name}' takes an integer")
            if kind == "float" and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"'{name}' takes a number")
        # By type too: 1 == True.
        if kind == "choice" and not any(type(value) is type(c) and value == c for c in spec["choices"]):
            raise ValueError(f"'{name}' takes {' or '.join(json.dumps(c) for c in spec['choices'])}")
        out[name] = value
    return out


def preset_path(name):
    """Validated path inside SETTINGS_DIR for a named settings JSON file."""
    raw = str(name or "").strip()
    if raw.lower().endswith(".json"):
        raw = raw[:-5]
    if not PRESET_NAME.match(raw) or ".." in raw:
        raise ValueError("preset name must start with a letter or digit and use only letters, digits, ., _ or -")
    return raw, SETTINGS_DIR / f"{raw}.json"


def list_settings_presets():
    """Saved jm.solve settings JSON files in SETTINGS_DIR."""
    presets = []
    if SETTINGS_DIR.is_dir():
        for path in sorted(SETTINGS_DIR.glob("*.json"), key=lambda p: p.name.lower()):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    continue
                st = path.stat()
                presets.append({
                    "name": path.stem,
                    "file": path.name,
                    "count": len(data),
                    "mtime": st.st_mtime,
                })
            except (OSError, ValueError):
                continue
    return {"dir": str(SETTINGS_DIR), "presets": presets}


def load_settings_preset(name):
    stem, path = preset_path(name)
    if not path.is_file():
        raise ValueError(f"settings file '{stem}.json' not found")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"'{stem}.json' is not valid JSON: {exc}") from None
    checked = check_solve_settings(raw)
    return {"name": stem, "file": path.name, "path": str(path), "settings": checked}


def save_settings_preset(body):
    stem, path = preset_path(body.get("name"))
    checked = check_solve_settings(body.get("settings") or {})
    SETTINGS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(checked, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return {"ok": True, "name": stem, "file": path.name, "path": str(path), "count": len(checked)}


def delete_settings_preset(body):
    stem, path = preset_path(body.get("name"))
    if not path.is_file():
        raise ValueError(f"settings file '{stem}.json' not found")
    path.unlink()
    return {"ok": True, "name": stem}


def validate_settings_payload(body):
    checked = check_solve_settings(body.get("settings"))
    return {"ok": True, "settings": checked}


def bake_seed(seed_text, settings):
    """The seed script with ``settings`` written into its ``settings = dict(...)``: an entry it
    has gets the new value, the others go at the end, marked as the console's."""
    if not settings:
        return seed_text
    lines = seed_text.split("\n")
    try:
        start = lines.index("settings = dict(")
        end = lines.index(")", start)
    except ValueError:
        raise RuntimeError("could not find settings = dict( in the seed script") from None
    added = []
    for name, value in settings.items():
        entry = f"    {name}={value!r},"
        for i in range(start + 1, end):
            # the entry's code, without a trailing comment (``precision="float64",  # the model's ...``)
            code = lines[i].split("  # ", 1)[0].rstrip()
            if re.match(rf"    {re.escape(name)}=", code) and code.endswith((",", ")")):
                lines[i] = entry + f"  # set in the COGNITO console (was {code.strip().split('=', 1)[1].rstrip(',')})"
                break
        else:
            added.append(entry + "  # set in the COGNITO console")
    lines[end:end] = added
    return "\n".join(lines)


SOLVE_NOTE = """## Solve settings chosen by the operator
These settings were chosen in the COGNITO console and are already in the seed script's `settings = dict(...)` in section 2 (marked `# set in the COGNITO console`): {LIST}. Keep them for the first run; change one only with evidence that it hurts, and say so in your report.
"""


def fill_template(values):
    template = TEMPLATE.read_text(encoding="utf-8")
    missing = set()

    def substitute(match):
        value = values.get(match.group(1))
        if value in (None, ""):
            missing.add(match.group(1))
            return match.group(0)
        return str(value)

    return FIELD.sub(substitute, template), sorted(missing)


# Sent with the prompt when the console drives the session. Without it the agent
# paces itself with sleeps and polling loops inside one endless turn, so it never
# goes idle and the driver never sends a check-in.
PACING = """## Pacing: the COGNITO console keeps the time
This session runs headless under the COGNITO console. Ending your turn does not end the job:
- Start every process you launch (Jaddle, workers) detached (`nohup ... &`), so they keep running between your turns.
- When everything is started and you have reported, **end your turn**. Don't wait inside it: no `sleep` longer than about 30 s, no `until`/`while` polling loops, no waiting on background tasks.
- After {CADENCE} minutes of idleness the console sends you a check-in; do the check from the top of these instructions then, and end your turn again.
- Operator messages reach you as they arrive, and when the budget is spent the console tells you to finish (section 5).
"""


# Put before the prompt by "Jump in": the agent joins a Jaddle run already in progress.
JOIN = """# You are joining a solve already in progress
Jaddle is already running in `{LOG_DIR}`: python pid {PID}, up for {UP}, logging to `{LOG}`. The instructions below were written for a fresh solve; read them with these changes:
- **Don't start another Jaddle**, and don't overwrite `run_jaddle.py`, `status.json`, `pool/` or the checkpoint. Section 2's bridge is already live: use it as described.
- Before anything else, take stock: read `run_jaddle.py` (the settings in force), `status.json`, the best points in `pool/`, the end of `{LOG}`, and any scripts, logs and notes an earlier session left in the folder. Check which other processes already work on this run (`ps -eo pid,etimes,args`) and keep the useful ones.
- Then report where the solve stands (incumbent, proven bound, gap, what is running) and carry on with sections 1, 3 and 4. Restart Jaddle from its checkpoint only when a setting that isn't live needs it, as section 4 describes.
- Your time budget counts from now; the solve's earlier time doesn't use it up.

---

"""


def jaddle_process(run_dir):
    return next((p for p in processes(run_dir) if p["role"] == "jaddle"), None)


def console_prompt(body, values, run_dir=None):
    """Fill the template for a console-driven session, with the join, pacing and operator sections,
    and the Settings switchboard's choices in the seed script."""
    prompt, missing = fill_template(values)
    chosen = {} if body.get("join") else check_solve_settings(body.get("solve_settings"))
    if chosen:
        match = re.search(r"(## Seed:.*?```python\n)(.*?)(```)", prompt, re.S)
        if not match:
            raise RuntimeError("could not find the seed script in prompt_template.md")
        prompt = prompt[:match.start(2)] + bake_seed(match.group(2), chosen) + prompt[match.end(2):]
        listed = ", ".join(f"`{k}={v!r}`" for k, v in chosen.items())
        prompt += "\n\n" + SOLVE_NOTE.replace("{LIST}", listed)
    if body.get("join") and run_dir is not None:
        proc = jaddle_process(run_dir)
        if proc is None:
            raise ValueError("Jaddle is not running in this run folder: nothing to jump into")
        logs = log_files(run_dir)
        intro = JOIN
        for key, value in (("LOG_DIR", str(run_dir)), ("PID", str(proc["pid"])),
                           ("UP", "%d h %02d min" % divmod(proc["elapsed"] // 60, 60)), ("LOG", logs[0] if logs else "jaddle_run*.log")):
            intro = intro.replace("{" + key + "}", value)
        prompt = intro + prompt
    if body.get("nudge", True) and values.get("CADENCE"):
        prompt += "\n\n" + PACING.replace("{CADENCE}", values["CADENCE"])
    guidance = (body.get("guidance") or "").strip()
    if guidance:
        prompt += "\n\n## Additional guidance from the operator\n" + guidance + "\n"
    return prompt, missing


def seed_script(model_path, run_dir):
    filled, _ = fill_template({"MODEL_PATH": model_path, "LOG_DIR": str(run_dir), "TIME_BUDGET": "", "CADENCE": ""})
    match = re.search(r"## Seed:.*?```python\n(.*?)```", filled, re.S)
    if not match:
        raise RuntimeError("could not find the seed script in prompt_template.md")
    return match.group(1)


def model_from_seed(run_dir):
    try:
        text = (run_dir / "run_jaddle.py").read_text()
    except OSError:
        return None
    match = re.search(r'^MODEL = "(.*)"', text, re.M)
    return match.group(1) if match else None


# ---------------------------------------------------------------------------
# CVXPY models: a .py model script becomes the run folder's model.mps
# ---------------------------------------------------------------------------
CVXPY_EXPORT_SECONDS = 600

# Added to the prompt when the model is a CVXPY script.
CVXPY_NOTE = """## The model is a CVXPY script
`{MODEL_PATH}` was generated from the CVXPY model script `{SOURCE}` (by `python -m jaddle.cvxpy_import export`). Treat the MPS file as the model, and don't edit or regenerate it while Jaddle runs. Its columns are named after the CVXPY variables: `x[i_j]` for entry (i, j) of `x`, in CVXPY's column-major order, and `_aux<j>` for the auxiliary columns CVXPY's canonicalisation adds. `{MODEL_PATH}.columns.json` maps each variable to its columns. Points (`pool/*.npy`, `final_x.npy`) are in these columns.
When you report the final answer, also map it back onto the model's variables: `python -m jaddle.cvxpy_import unpack {SOURCE} final_x.npy` (or a pool file) prints the objective and every variable and saves them next to the point.
"""


def is_cvxpy_script(model_path):
    return bool(model_path) and Path(model_path).suffix.lower() == ".py"


def model_source(run_dir):
    """The CVXPY script behind the run folder's model.mps, if that is the model its seed solves."""
    try:
        meta = json.loads((run_dir / "model_source.json").read_text())
    except (OSError, ValueError):
        return None
    seeded = presolve_source(run_dir) or model_from_seed(run_dir)
    return meta.get("source") if seeded in (None, meta.get("mps")) else None


def shown_model(run_dir):
    """The model to show for a run folder: the CVXPY script if there is one, else the model the seed
    solves (the original model, when it solves its HiGHS-presolved copy)."""
    return model_source(run_dir) or presolve_source(run_dir) or model_from_seed(run_dir)


def solved_model(model_path, run_dir, presolve=False):
    """The file Jaddle and the agent solve for a model path: itself, or the run folder's model.mps for
    a CVXPY script; with ``presolve``, the run folder's presolved.mps made from that."""
    if presolve:
        return str(run_dir / PRESOLVED)
    if is_cvxpy_script(model_path):
        return str(run_dir / "model.mps")
    return str(Path(model_path).expanduser())


def prepare_model(model_path, run_dir, presolve=False):
    """Make the model file ready and return its path: the CVXPY export (``prepare_source``), then with
    ``presolve`` HiGHS's presolve of it (``prepare_presolved``)."""
    source = prepare_source(model_path, run_dir)
    return prepare_presolved(source, run_dir) if presolve else source


def prepare_source(model_path, run_dir):
    """The model file, made ready. A CVXPY model script (.py) is run once, in a
    subprocess with Jaddle's Python, and its problem written to the run folder's model.mps (see
    jaddle/cvxpy_import.py); this is skipped when model.mps is newer than the script."""
    if not is_cvxpy_script(model_path):
        return str(Path(model_path).expanduser())
    src = Path(model_path).expanduser().resolve()
    out = Path(solved_model(model_path, run_dir))
    meta = Path(str(out) + ".columns.json")
    fresh = False
    if out.exists() and meta.exists():
        try:
            recorded = json.loads(meta.read_text()).get("source")
        except ValueError:
            recorded = None
        fresh = recorded == str(src) and out.stat().st_mtime >= src.stat().st_mtime
    if not fresh:
        if out.exists() and jaddle_process(run_dir) is not None:
            raise ValueError("Jaddle is running on this folder's model.mps: stop it before the CVXPY model is rebuilt")
        run_dir.mkdir(parents=True, exist_ok=True)
        # On the CPU: the export needs no accelerator, and must not take memory from a solve.
        env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
        try:
            proc = subprocess.run(
                [jaddle_python(), "-m", "jaddle.cvxpy_import", "export", str(src), str(out)],
                cwd=str(src.parent), env=env, capture_output=True, text=True,
                timeout=CVXPY_EXPORT_SECONDS, stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            raise ValueError(f"building the CVXPY model {src.name} took over {CVXPY_EXPORT_SECONDS} s") from None
        if proc.returncode != 0:
            tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-8:])
            raise ValueError(f"could not build the CVXPY model {src.name}:\n{tail}")
    (run_dir / "model_source.json").write_text(json.dumps({"source": str(src), "kind": "cvxpy", "mps": str(out)}, indent=1))
    return str(out)


def cvxpy_note(model_path, run_dir):
    if not is_cvxpy_script(model_path):
        return ""
    src = str(Path(model_path).expanduser().resolve())
    return "\n\n" + CVXPY_NOTE.replace("{MODEL_PATH}", solved_model(model_path, run_dir)).replace("{SOURCE}", src)


# ---------------------------------------------------------------------------
# HiGHS presolve: the run solves the run folder's presolved.mps, postsolved at the end
# ---------------------------------------------------------------------------
PRESOLVED = "presolved.mps"
PRESOLVE_SECONDS = 600

# Added to the prompt when the run solves the presolved model.
PRESOLVE_NOTE = """## The model is HiGHS-presolved
`{MODEL_PATH}` is HiGHS's presolve of `{SOURCE}` (written by `python -m jaddle.highs_presolve export`; `{MODEL_PATH}.presolve.json` records it). Jaddle solves the presolved model, so everything in this run folder is in its columns: points in `pool/` and `final_x.npy`, open nodes in `nodes/`, and anything you send through the inbox (`inbox/inc` points, `inbox/cuts` rows). Point your own workers at `{MODEL_PATH}`, not at `{SOURCE}`: its objective values (constant included) are the original model's. Don't edit or regenerate it while Jaddle runs.
When Jaddle finishes, the seed maps its answer back to `{SOURCE}`'s columns as `final_x_original.npy` (see `POSTSOLVE` in the log). To map any other point: `python -m jaddle.highs_presolve postsolve {MODEL_PATH} POINT.npy` saves `POINT_original.npy` and prints its objective and whether it is feasible in the original model.
"""


def presolve_meta(run_dir):
    """The record of the run folder's presolved.mps (``jaddle.highs_presolve.export``), or ``None``."""
    return read_json(run_dir / (PRESOLVED + ".presolve.json"))


def presolve_source(run_dir):
    """The original model, when the run folder's seed solves its presolved.mps."""
    if model_from_seed(run_dir) != str(run_dir / PRESOLVED):
        return None
    return (presolve_meta(run_dir) or {}).get("source")


# ---------------------------------------------------------------------------
# Problem statistics (for the Run KPI tile's drop-down panel)
# ---------------------------------------------------------------------------
_STATS_LOCK = threading.Lock()
_STATS_CACHE = {}  # (resolved_path, mtime_ns, size) -> dict


def _range_stats(arr):
    """Min, max, dynamic ratio (max/min) and count of finite nonzeros in ``arr``."""
    if np is not None:
        a = np.asarray(arr, dtype=np.float64)
        nz = np.abs(a[np.isfinite(a) & (a != 0.0)])
        if nz.size == 0:
            return {"min": None, "max": None, "ratio": None, "nnz": 0}
        lo, hi = float(nz.min()), float(nz.max())
        return {"min": lo, "max": hi, "ratio": hi / lo if lo > 0 else None, "nnz": int(nz.size)}
    nz = [abs(float(v)) for v in arr if v == v and abs(v) != float("inf") and v != 0.0]
    if not nz:
        return {"min": None, "max": None, "ratio": None, "nnz": 0}
    lo, hi = min(nz), max(nz)
    return {"min": lo, "max": hi, "ratio": hi / lo if lo > 0 else None, "nnz": len(nz)}


def _count_summary(counts):
    if np is not None:
        a = np.asarray(counts, dtype=np.int64)
        if a.size == 0:
            return {"min": 0, "median": 0, "max": 0}
        return {"min": int(a.min()), "median": float(np.median(a)), "max": int(a.max())}
    c = sorted(int(x) for x in counts)
    if not c:
        return {"min": 0, "median": 0, "max": 0}
    mid = len(c) // 2
    med = c[mid] if len(c) % 2 else 0.5 * (c[mid - 1] + c[mid])
    return {"min": c[0], "median": med, "max": c[-1]}


def _resolve_stats_model(run_dir, model_hint=None):
    """Pick the readable model file (MPS/LP/etc.) behind ``run_dir``, plus presolve metadata."""
    candidates = []
    if run_dir is not None:
        seeded = model_from_seed(run_dir)
        if seeded:
            candidates.append(seeded)
        for name in (PRESOLVED, "model.mps"):
            p = run_dir / name
            if p.is_file():
                candidates.append(str(p))
    if model_hint:
        hint = model_hint.strip()
        if hint and not is_cvxpy_script(hint):
            candidates.append(hint)
    chosen = None
    for raw in candidates:
        p = Path(raw).expanduser()
        if p.is_file() and not is_cvxpy_script(str(p)):
            chosen = p.resolve()
            break
    if chosen is None:
        return None, None
    meta = None
    if run_dir is not None and chosen == (run_dir / PRESOLVED).resolve():
        meta = presolve_meta(run_dir)
    return chosen, meta


def problem_stats(run_dir, model_hint=None):
    """Dimension, type and coefficient-range statistics for the run's model."""
    chosen, pmeta = _resolve_stats_model(run_dir, model_hint)
    if chosen is None:
        return {"available": False, "reason": "No model file found for this run yet."}
    try:
        st = chosen.stat()
    except OSError as exc:
        return {"available": False, "reason": f"Cannot stat model file: {exc}"}
    key = (str(chosen), st.st_mtime_ns, st.st_size)
    with _STATS_LOCK:
        cached = _STATS_CACHE.get(key)
    if cached is None:
        try:
            import highspy as hspy
        except ImportError:
            return {"available": False, "reason": "highspy is not installed in the COGNITO server environment."}
        h = hspy.Highs()
        h.setOptionValue("output_flag", False)
        status = h.readModel(str(chosen))
        if status == hspy.HighsStatus.kError and chosen.name.lower().endswith((".mps", ".mps.gz")):
            h.setOptionValue("mps_parser_type_free", False)
            status = h.readModel(str(chosen))
        if status == hspy.HighsStatus.kError:
            return {"available": False, "reason": f"HiGHS could not read {chosen.name}."}
        lp = h.getLp()
        n_cols = int(lp.num_col_)
        n_rows = int(lp.num_row_)
        sense = "maximise" if lp.sense_ == hspy.ObjSense.kMaximize else "minimise"
        offset = float(lp.offset_)

        # Matrix entries & row/column degrees (HiGHS stores CSC by default).
        mat = lp.a_matrix_
        vals = np.asarray(mat.value_, dtype=np.float64) if np is not None else list(mat.value_)
        starts = np.asarray(mat.start_, dtype=np.int64) if np is not None else list(mat.start_)
        indices = np.asarray(mat.index_, dtype=np.int64) if np is not None else list(mat.index_)
        nnz = int(len(vals))
        density = (nnz / (n_rows * n_cols)) if (n_rows > 0 and n_cols > 0) else 0.0

        is_colwise = getattr(mat, "format_", None) != getattr(hspy.MatrixFormat, "kRowwise", None)
        if np is not None:
            if is_colwise:
                col_counts = np.diff(starts[: n_cols + 1]) if n_cols > 0 else np.zeros(0, dtype=np.int64)
                row_counts = np.bincount(indices, minlength=n_rows) if n_rows > 0 else np.zeros(0, dtype=np.int64)
            else:
                row_counts = np.diff(starts[: n_rows + 1]) if n_rows > 0 else np.zeros(0, dtype=np.int64)
                col_counts = np.bincount(indices, minlength=n_cols) if n_cols > 0 else np.zeros(0, dtype=np.int64)
        else:
            if is_colwise:
                col_counts = [starts[j + 1] - starts[j] for j in range(n_cols)]
                row_counts = [0] * n_rows
                for r in indices:
                    row_counts[r] += 1
            else:
                row_counts = [starts[i + 1] - starts[i] for i in range(n_rows)]
                col_counts = [0] * n_cols
                for c_idx in indices:
                    col_counts[c_idx] += 1

        # Variable types and bound classes.
        col_lo = np.asarray(lp.col_lower_, dtype=np.float64) if np is not None else [float(x) for x in lp.col_lower_]
        col_hi = np.asarray(lp.col_upper_, dtype=np.float64) if np is not None else [float(x) for x in lp.col_upper_]
        integrality = list(lp.integrality_)
        VT = hspy.HighsVarType
        n_bin = n_int = n_cont = n_semi = 0
        if not integrality:
            n_cont = n_cols
        else:
            for j, vt in enumerate(integrality):
                if vt == VT.kContinuous:
                    n_cont += 1
                elif vt == VT.kInteger:
                    lo, hi = float(col_lo[j]), float(col_hi[j])
                    if lo >= 0.0 and hi <= 1.0:
                        n_bin += 1
                    else:
                        n_int += 1
                else:
                    n_semi += 1

        if np is not None:
            fin_lo = np.isfinite(col_lo)
            fin_hi = np.isfinite(col_hi)
            n_fixed = int(np.sum(fin_lo & fin_hi & (col_lo == col_hi)))
            n_boxed = int(np.sum(fin_lo & fin_hi & (col_lo != col_hi)))
            n_one = int(np.sum(fin_lo ^ fin_hi))
            n_free_c = int(np.sum(~fin_lo & ~fin_hi))
        else:
            n_fixed = n_boxed = n_one = n_free_c = 0
            for lo, hi in zip(col_lo, col_hi):
                fl, fh = abs(lo) != float("inf"), abs(hi) != float("inf")
                if fl and fh:
                    if lo == hi:
                        n_fixed += 1
                    else:
                        n_boxed += 1
                elif fl or fh:
                    n_one += 1
                else:
                    n_free_c += 1

        # Row classes.
        row_lo = np.asarray(lp.row_lower_, dtype=np.float64) if np is not None else [float(x) for x in lp.row_lower_]
        row_hi = np.asarray(lp.row_upper_, dtype=np.float64) if np is not None else [float(x) for x in lp.row_upper_]
        if np is not None:
            r_fin_lo = np.isfinite(row_lo)
            r_fin_hi = np.isfinite(row_hi)
            n_eq = int(np.sum(r_fin_lo & r_fin_hi & (row_lo == row_hi)))
            n_ranged = int(np.sum(r_fin_lo & r_fin_hi & (row_lo != row_hi)))
            n_ineq = int(np.sum(r_fin_lo ^ r_fin_hi))
            n_free_r = int(np.sum(~r_fin_lo & ~r_fin_hi))
            rhs_vals = np.concatenate([row_lo[r_fin_lo], row_hi[r_fin_hi]])
            bnd_vals = np.concatenate([col_lo[fin_lo], col_hi[fin_hi]])
        else:
            n_eq = n_ranged = n_ineq = n_free_r = 0
            rhs_vals, bnd_vals = [], []
            for lo, hi in zip(row_lo, row_hi):
                fl, fh = abs(lo) != float("inf"), abs(hi) != float("inf")
                if fl:
                    rhs_vals.append(lo)
                if fh:
                    rhs_vals.append(hi)
                if fl and fh:
                    if lo == hi:
                        n_eq += 1
                    else:
                        n_ranged += 1
                elif fl or fh:
                    n_ineq += 1
                else:
                    n_free_r += 1
            for lo, hi in zip(col_lo, col_hi):
                if abs(lo) != float("inf"):
                    bnd_vals.append(lo)
                if abs(hi) != float("inf"):
                    bnd_vals.append(hi)

        cached = {
            "available": True,
            "name": chosen.name,
            "path": str(chosen),
            "size_bytes": st.st_size,
            "sense": sense,
            "offset": offset,
            "n_cols": n_cols,
            "n_rows": n_rows,
            "nnz": nnz,
            "density": density,
            "col_types": {"binary": n_bin, "integer": n_int, "continuous": n_cont, "semi": n_semi},
            "col_bounds": {"fixed": n_fixed, "boxed": n_boxed, "one_sided": n_one, "free": n_free_c},
            "row_types": {"eq": n_eq, "ineq": n_ineq, "ranged": n_ranged, "free": n_free_r},
            "row_nnz": _count_summary(row_counts),
            "col_nnz": _count_summary(col_counts),
            "ranges": {
                "matrix": _range_stats(vals),
                "obj": _range_stats(lp.col_cost_),
                "rhs": _range_stats(rhs_vals),
                "bounds": _range_stats(bnd_vals),
            },
        }
        with _STATS_LOCK:
            if len(_STATS_CACHE) >= 16:
                _STATS_CACHE.pop(next(iter(_STATS_CACHE)))
            _STATS_CACHE[key] = cached

    out = dict(cached)
    if pmeta:
        orig = pmeta.get("original") or {}
        src = pmeta.get("source")
        out["presolved"] = True
        out["original_name"] = Path(src).name if src else None
        out["original_cols"] = orig.get("columns")
        out["original_rows"] = orig.get("rows")
    else:
        out["presolved"] = False
    return out


def prepare_presolved(source, run_dir):
    """HiGHS's presolve of ``source``, written to the run folder's presolved.mps in a subprocess with
    Jaddle's Python; skipped when the file there was made from this ``source`` as it is now."""
    out = run_dir / PRESOLVED
    src = Path(source).expanduser().resolve()
    meta = presolve_meta(run_dir)
    stat = src.stat()
    fresh = out.exists() and meta is not None and meta.get("source") == str(src) and (
        meta.get("source_size"), meta.get("source_mtime_ns")) == (stat.st_size, stat.st_mtime_ns)
    if fresh:
        return str(out)
    if out.exists() and jaddle_process(run_dir) is not None:
        raise ValueError("Jaddle is running on this folder's presolved.mps: stop it before the model is presolved again")
    run_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false")
    try:
        proc = subprocess.run(
            [jaddle_python(), "-m", "jaddle.highs_presolve", "export", str(src), str(out)],
            cwd=str(REPO), env=env, capture_output=True, text=True,
            timeout=PRESOLVE_SECONDS, stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired:
        raise ValueError(f"HiGHS presolve of {src.name} took over {PRESOLVE_SECONDS} s") from None
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).strip().splitlines()[-8:])
        raise ValueError(f"could not presolve {src.name}:\n{tail}")
    return str(out)


def presolve_note_for(model_path, run_dir, presolve):
    """The prompt's note for a new run on ``model_path``, with or without ``presolve``."""
    if not presolve:
        return ""
    source = str(Path(solved_model(model_path, run_dir)).expanduser().resolve())
    return "\n\n" + PRESOLVE_NOTE.replace("{MODEL_PATH}", str(run_dir / PRESOLVED)).replace("{SOURCE}", source)


def presolve_note(run_dir):
    """The prompt's note when the run folder's seed solves presolved.mps."""
    source = presolve_source(run_dir)
    if source is None:
        return ""
    return "\n\n" + PRESOLVE_NOTE.replace("{MODEL_PATH}", str(run_dir / PRESOLVED)).replace("{SOURCE}", source)


# ---------------------------------------------------------------------------
# Machine and processes
# ---------------------------------------------------------------------------
_gpu_cache = {"t": 0.0, "value": None}


def gpu():
    if time.time() - _gpu_cache["t"] < 5:
        return _gpu_cache["value"]
    value = None
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=3,
            ).stdout.strip().splitlines()
            if out:
                name, util, used, total = [p.strip() for p in out[0].split(",")]
                value = {"name": name, "util": num(util), "mem_used": num(used), "mem_total": num(total)}
        except (subprocess.SubprocessError, ValueError, OSError):
            value = None
    _gpu_cache.update(t=time.time(), value=value)
    return value


def machine():
    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, rest = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable"):
                mem[key] = int(rest.split()[0]) / 1048576  # GiB
    except OSError:
        pass
    return {
        "cores": os.cpu_count(),
        "load": os.getloadavg(),
        "mem_total": mem.get("MemTotal"),
        "mem_available": mem.get("MemAvailable"),
        "gpu": gpu(),
    }


def processes(run_dir):
    """Processes working on this run: Jaddle, the agent and its workers."""
    rd = str(run_dir)
    try:
        out = subprocess.run(["ps", "-eo", "pid=,ppid=,etimes=,pcpu=,rss=,args="], capture_output=True, text=True, timeout=5).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    found = []
    for line in out.splitlines():
        parts = line.split(None, 5)
        if len(parts) < 6:
            continue
        pid, ppid, elapsed, cpu, rss, args = parts
        if int(pid) == os.getpid():
            continue
        argv = args.split()
        exe = os.path.basename(argv[0])
        if exe in SKIP_EXES:
            continue
        try:
            cwd = os.readlink(f"/proc/{pid}/cwd")
        except OSError:
            cwd = ""
        if not (cwd == rd or cwd.startswith(rd + "/") or rd in args):
            continue
        if "agent_driver.py" in args:
            role = "driver"
        elif exe in ("claude", "opencode"):
            role = "agent"
        elif any(os.path.basename(a) == "run_jaddle.py" for a in argv[1:3]):
            role = "jaddle"
        elif "jaddle.highs_presolve" in args:
            role = "presolve"
        else:
            role = "worker"
        found.append({
            "pid": int(pid), "ppid": int(ppid), "elapsed": int(elapsed), "cpu": float(cpu),
            "rss_gb": int(rss) / 1048576, "role": role, "args": args[:400],
        })
    order = {"jaddle": 0, "presolve": 1, "agent": 2, "driver": 3, "worker": 4}
    found.sort(key=lambda p: (order[p["role"]], -p["cpu"]))
    return found


# ---------------------------------------------------------------------------
# Run folder: pool, nodes, inbox, logs
# ---------------------------------------------------------------------------
def pool_points(run_dir, minimise):
    folder = run_dir / "pool"
    points = []
    if folder.is_dir():
        for f in os.listdir(folder):
            m = POOL_NAME.match(f)
            if m:
                points.append({"file": f, "objective": float(m.group(1)), "source": m.group(2), "t": int(m.group(3))})
    points.sort(key=lambda p: p["objective"], reverse=not minimise)
    return points


_node_cache = {}


def node_details(path):
    key = (str(path), path.stat().st_mtime)
    if key in _node_cache:
        return _node_cache[key]
    info = {}
    if np is not None:
        try:
            with np.load(path, allow_pickle=False) as z:
                for k in ("bound", "depth", "pushes"):
                    if k in z.files:
                        info[k] = finite(float(z[k]))
        except Exception:  # a node file mid-write or of another shape
            pass
    _node_cache[key] = info
    return info


def open_nodes(run_dir, limit=40):
    folder = run_dir / "nodes"
    if not folder.is_dir():
        return 0, []
    entries = [e for e in os.scandir(folder) if e.name.endswith(".npz")]
    entries.sort(key=lambda e: e.stat().st_mtime, reverse=True)
    rows = []
    for e in entries[:limit]:
        row = {"id": e.name[:-4], "t": e.stat().st_mtime}
        row.update(node_details(Path(e.path)))
        rows.append(row)
    return len(entries), rows


def inbox_summary(run_dir):
    base = run_dir / "inbox"
    pending = {k: len(list((base / k).glob("*"))) if (base / k).is_dir() else 0 for k in ("inc", "set", "claims", "cuts")}
    recent = []
    done = base / "done"
    if done.is_dir():
        entries = sorted(os.scandir(done), key=lambda e: e.stat().st_mtime, reverse=True)[:12]
        for e in entries:
            item = {"name": e.name, "t": e.stat().st_mtime}
            if e.name.endswith(".json") and e.stat().st_size < 4096:
                item["body"] = read_json(e.path)
            recent.append(item)
    return {"pending": pending, "recent": recent}


def log_files(run_dir):
    logs = [p for p in run_dir.glob("jaddle_run*.log")]
    logs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.name for p in logs]


FEED_LOGS = ("highs", "scip", "lean")


def feed_log_name(log_name, solver):
    """The feed log of a run's log: ``jaddle_run3.log`` -> ``highs_run3.log``."""
    return re.sub(r"^jaddle_run", f"{solver}_run", log_name)


def feed_log_path(run_dir, log_name, solver):
    """The file a run's feed logged to: COGNITO's own name for it (``highs_run3.log``), else the
    path the run's settings give (``highs_feed_log='./highs_log'`` in run_jaddle.py, relative to
    the run folder), else None (the feed was off, or has not started)."""
    own = run_dir / feed_log_name(log_name, solver)
    if own.exists():
        return own
    try:
        seed = (run_dir / "run_jaddle.py").read_text()
    except OSError:
        return None
    match = None
    for match in re.finditer(rf"^\s*{solver}_feed_log=(.+?),?\s*(?:#.*)?$", seed, re.M):
        pass  # the last entry: the console's own come after the template's
    if match is None:
        return None
    try:
        value = ast.literal_eval(match.group(1).rstrip(","))
    except (ValueError, SyntaxError):
        return None
    if not isinstance(value, str) or not value:
        return None
    path = Path(value).expanduser()
    path = path if path.is_absolute() else run_dir / path
    return path if path.is_file() else None


def feed_log_tail(path, n=200):
    """The last ``n`` lines of a feed's log (plain text, no row collapsing)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 100_000))
            lines = fh.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    return lines[-n:]


def pick_log(run_dir, name):
    names = log_files(run_dir)
    if name and name in names:
        return run_dir / name
    return run_dir / names[0] if names else None


class LogSeries:
    """Incremental parser of Jaddle's progress table; keeps one point per change."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cache = {}

    def update(self, path):
        """Read what the log gained since the last call; return its cache entry. Hold self.lock."""
        st = path.stat()
        entry = self.cache.get(str(path))
        if entry is None or st.st_size < entry["offset"] or st.st_ino != entry["ino"]:
            entry = {"offset": 0, "ino": st.st_ino, "points": [], "events": [], "legend": {}, "last": None,
                     "bound_since": None, "recent": deque(maxlen=120), "done": None, "rest": b""}
            self.cache[str(path)] = entry
        entry["mtime"] = st.st_mtime
        if st.st_size > entry["offset"]:
            with open(path, "rb") as fh:
                fh.seek(entry["offset"])
                data = entry["rest"] + fh.read(st.st_size - entry["offset"])
            entry["offset"] = st.st_size
            lines = data.split(b"\n")
            entry["rest"] = lines.pop()
            for raw in lines:
                self.parse(entry, raw.decode("utf-8", "replace"))
        return entry

    def latest(self, path):
        """What the headline shows: the newest progress row, when the bound last changed, the
        recent node rate, the incumbents found, the DONE line if the run has ended, and when
        the log was last written."""
        with self.lock:
            entry = self.update(path)
            recent, rate = entry["recent"], None
            if len(recent) >= 2:
                t1, n1 = recent[-1]
                t0, n0 = next(((t, n) for t, n in reversed(recent) if t1 - t >= 10.0), recent[0])
                rate = (n1 - n0) / (t1 - t0) if t1 > t0 else None
            return {"row": entry["last"], "bound_since": entry["bound_since"], "rate": rate,
                    "incumbents": len(entry["events"]), "done": entry["done"], "mtime": entry["mtime"]}

    def get(self, path):
        with self.lock:
            entry = self.update(path)
            pts = entry["points"]
            if entry["last"] is not None and (not pts or pts[-1] is not entry["last"]):
                pts = pts + [entry["last"]]
            return {"points": pts, "events": entry["events"], "legend": entry["legend"]}

    @staticmethod
    def parse(entry, line):
        m = LOG_ROW.match(line)
        if not m:
            d = DONE_LINE.match(line)
            if d:
                entry["done"] = {"status": d.group(1), "objective": finite(num(d.group(2))), "bound": finite(num(d.group(3)))}
                return
            if line.startswith("Src:") or line.startswith("     ") and "=>" in line:
                entry["legend"].update({k: v.strip() for k, v in SRC_LEGEND.findall(line)})
            return
        src = m.group(1).strip()
        bound, inc, gap = num(m.group(6)), num(m.group(8)), num(m.group(9))
        point = [
            num(m.group(14)), finite(bound), finite(inc), finite(gap),
            int(m.group(2)), int(m.group(3)), {"*": "h", "h": "h", "s": "s", "n": "n", "w": "w"}.get(m.group(7), 0),
        ]  # t, bound, incumbent, gap %, nodes, open, bound's holder: 0 Jaddle, "h" HiGHS, "s" SCIP, "n" Lean, "w" Twin
        entry["done"] = None
        entry["recent"].append((point[0], point[4]))
        last = entry["last"]
        if last is None or last[1] != point[1] or point[0] < last[0]:
            entry["bound_since"] = point[0]
        prev = entry["points"][-1] if entry["points"] else None
        if prev is None or prev[1:4] != point[1:4] or prev[6] != point[6] or point[0] - prev[0] >= 60:
            entry["points"].append(point)
        entry["last"] = point
        if src and point[2] is not None:
            entry["events"].append([point[0], src, point[2]])


SERIES = LogSeries()

HIGHS_ROW = re.compile(
    r"^ (.) +(\d+) +(\d+) +(\d+) +([\d.]+)% +(\S+) +(\S+) +(\S+) +(\d+) +(\d+) +(\d+) +(\d+) +([\d.]+)s\s*$"
)
SCIP_TIME = re.compile(r"^\s*[^\s|]*?\s*([\d.]+)s\s*$")
LEAN_ENDED = re.compile(r"Lean feed ended:.*?\bnodes=(\d+)")


def parse_compact_int(text):
    text = (text or "").strip().rstrip("*")
    if not text:
        return None
    mult = 1
    if text[-1] in ("k", "K"):
        mult, text = 1_000, text[:-1]
    elif text[-1] in ("m", "M"):
        mult, text = 1_000_000, text[:-1]
    try:
        return int(round(float(text) * mult))
    except ValueError:
        return None


class FeedLogSeries:
    """Incremental parser of HiGHS, SCIP and Jaddle-Simplex (lean) feed logs:
    extracts ``(t, bound)`` series for the bounds plot and latest node counts."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cache = {}

    def _record(self, entry, t, bound, nodes=None):
        if nodes is not None and nodes >= 0:
            entry["nodes"] = max(entry["nodes"] or 0, nodes)
        if t is None or bound is None:
            return
        point = [t, bound]
        prev = entry["points"][-1] if entry["points"] else None
        if prev is None or prev[1] != bound or t - prev[0] >= 60:
            entry["points"].append(point)
        entry["last"] = point

    def parse_line(self, entry, solver, line):
        if solver == "lean":
            m = LOG_ROW.match(line)
            if m:
                self._record(entry, num(m.group(14)), finite(num(m.group(6))), int(m.group(2)))
                return
            em = LEAN_ENDED.search(line)
            if em:
                self._record(entry, None, None, int(em.group(1)))
            return
        if solver == "highs":
            m = HIGHS_ROW.match(line)
            if m:
                self._record(entry, num(m.group(13)), finite(num(m.group(6))), int(m.group(2)))
                return
            s = line.strip()
            if s.startswith("Dual bound "):
                val = finite(num(s[len("Dual bound "):].strip().split()[0]))
                if val is not None:
                    entry["report_bound"] = val
            elif s.startswith("Timing "):
                toks = s[len("Timing "):].strip().split()
                if toks:
                    t = finite(num(toks[0]))
                    if t is not None and entry.get("report_bound") is not None:
                        self._record(entry, t, entry["report_bound"])
            elif s.startswith("Nodes "):
                toks = s[len("Nodes "):].strip().split()
                if toks and toks[0].isdigit():
                    self._record(entry, None, None, int(toks[0]))
            return
        if solver == "scip":
            if "|" in line:
                cols = [c.strip() for c in line.split("|")]
                low = [c.lower() for c in cols]
                if "dualbound" in low and "node" in low:
                    entry["scip_node_col"] = low.index("node")
                    entry["scip_dual_col"] = low.index("dualbound")
                    return
                if len(cols) >= 10:
                    tm = SCIP_TIME.match(cols[0])
                    if tm:
                        t = finite(num(tm.group(1)))
                        nc = entry.get("scip_node_col", 1)
                        dc = entry.get("scip_dual_col", len(cols) - 4)
                        nodes = parse_compact_int(cols[nc]) if 0 <= nc < len(cols) else None
                        bound = finite(num(cols[dc])) if 0 <= dc < len(cols) else None
                        self._record(entry, t, bound, nodes)
                        return
            if line.startswith("Solving Time (sec)"):
                parts = line.split(":", 1)
                if len(parts) == 2:
                    entry["report_time"] = finite(num(parts[1].strip().split()[0]))
            elif line.startswith("Solving Nodes"):
                parts = line.split(":", 1)
                if len(parts) == 2:
                    n = parse_compact_int(parts[1].strip().split()[0])
                    if n is not None:
                        self._record(entry, None, None, n)
            elif line.startswith("Dual Bound"):
                parts = line.split(":", 1)
                if len(parts) == 2:
                    b = finite(num(parts[1].strip().split()[0]))
                    if b is not None and entry.get("report_time") is not None:
                        self._record(entry, entry["report_time"], b)

    def get(self, path, solver):
        with self.lock:
            st = path.stat()
            key = (str(path), solver)
            entry = self.cache.get(key)
            if entry is None or st.st_size < entry["offset"] or st.st_ino != entry["ino"]:
                entry = {"offset": 0, "ino": st.st_ino, "points": [], "last": None, "nodes": None, "rest": b""}
                self.cache[key] = entry
            if st.st_size > entry["offset"]:
                with open(path, "rb") as fh:
                    fh.seek(entry["offset"])
                    data = entry["rest"] + fh.read(st.st_size - entry["offset"])
                entry["offset"] = st.st_size
                lines = data.split(b"\n")
                entry["rest"] = lines.pop()
                for raw in lines:
                    self.parse_line(entry, solver, raw.decode("utf-8", "replace"))
            pts = entry["points"]
            if entry["last"] is not None and (not pts or pts[-1] is not entry["last"]):
                pts = pts + [entry["last"]]
            return {"points": pts, "nodes": entry["nodes"]}


FEED_SERIES = FeedLogSeries()


def feed_series_for(run_dir, log_name):
    """Per-feed ``[[t, bound], ...]`` series from the feed logs of ``log_name``."""
    out = {}
    for solver in FEED_LOGS:
        fpath = feed_log_path(run_dir, log_name, solver)
        if fpath is not None:
            try:
                fs = FEED_SERIES.get(fpath, solver)
            except OSError:
                continue
            if fs["points"]:
                out[solver] = fs["points"]
    return out


def feed_nodes_for(run_dir, log_name):
    """Latest parsed node counts from each feed log of ``log_name``."""
    if not log_name:
        return {}
    out = {}
    for solver in FEED_LOGS:
        fpath = feed_log_path(run_dir, log_name, solver)
        if fpath is not None:
            try:
                fs = FEED_SERIES.get(fpath, solver)
            except OSError:
                continue
            if fs["nodes"] is not None:
                out[solver] = fs["nodes"]
    return out


def log_tail(path, n=120):
    """The last rows of the log, with runs of identical progress rows collapsed to their last."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - 200_000))
            lines = fh.read().decode("utf-8", "replace").splitlines()[1:]
    except OSError:
        return []
    out, prev_key = [], None
    for line in lines:
        m = LOG_ROW.match(line)
        key = m.groups()[:-1] if m else None
        if key is not None and key == prev_key:
            out[-1] = line
        else:
            out.append(line)
        prev_key = key
    return out[-n:]


def alerts(status, status_age, procs, mach):
    out = []
    jaddle_alive = any(p["role"] == "jaddle" for p in procs)
    if status:
        phase = status.get("phase")
        if jaddle_alive and status_age is not None and status_age > 30:
            out.append(("warn", f"status.json is {status_age:.0f} s old while Jaddle-GPU runs: the bridge thread may be stuck."))
        if not jaddle_alive and phase not in ("done", None):
            out.append(("warn", f"No Jaddle-GPU process found, but the last status says phase '{phase}'."))
        frozen = finite(status.get("bound_unchanged_seconds"))
        holder = status.get("bound_holder") or {}
        if jaddle_alive and frozen and frozen > 900:
            who = holder.get("source", "?")
            if holder.get("node") is not None:
                who = f"node {holder.get('node')} (depth {holder.get('depth')}, pushes {holder.get('pushes')})"
            out.append(("warn", f"Bound frozen for {frozen / 60:.0f} min, held by {who}: diagnose it, don't wait it out."))
        share = finite((status.get("time") or {}).get("device_wait_share"))
        util = (mach.get("gpu") or {}).get("util")
        if jaddle_alive and share is not None and share < 0.05 and util is not None and util < 15:
            out.append(("info", f"Device wait share {share:.1%} with the GPU at {util:.0f}%: the host is the bottleneck."))
        if status.get("parked"):
            out.append(("info", "The tree is parked: HiGHS's bound is ahead of its own."))
        iq = status.get("incumbent_queue") or {}
        if iq.get("rejected"):
            out.append(("warn", f"{iq['rejected']} submitted incumbents were rejected."))
        for item in status.get("settings_skipped") or []:
            out.append(("warn", "Setting skipped: " + " ".join(map(str, item[1:]))))
    load = mach["load"][0]
    if mach["cores"] and load > mach["cores"]:
        out.append(("warn", f"Load {load:.1f} is above the {mach['cores']} cores: Jaddle-GPU's own threads are starving."))
    return [{"level": a, "text": b} for a, b in out]


def state(run_dir):
    if not run_dir.is_dir():
        return {"exists": False, "dir": str(run_dir)}
    status_path = run_dir / "status.json"
    status = read_json(status_path)
    status_age = time.time() - status_path.stat().st_mtime if status_path.exists() else None
    final = read_json(run_dir / "final_result.json")
    obj = finite((status or {}).get("objective"))
    bound = finite((status or {}).get("bound"))
    minimise = True
    if obj is not None and bound is not None:
        minimise = bound <= obj + 1e-9 * max(1.0, abs(obj))
    procs = processes(run_dir)
    mach = machine()
    pool = pool_points(run_dir, minimise)
    count, nodes = open_nodes(run_dir)
    ckpt = run_dir / "checkpoint.npz"
    logs = log_files(run_dir)
    if status and isinstance(status.get("solver_bounds"), list):
        fnodes = feed_nodes_for(run_dir, logs[0] if logs else None)
        key_for = {"HiGHS": "highs", "SCIP": "scip", "Lean": "lean", "Twin": "twin"}
        enriched = []
        for row in status["solver_bounds"]:
            if isinstance(row, dict):
                r = dict(row)
                if r.get("nodes") is None:
                    sname = r.get("solver")
                    if sname == "Jaddle":
                        r["nodes"] = status.get("nodes")
                    elif sname in key_for and key_for[sname] in fnodes:
                        r["nodes"] = fnodes[key_for[sname]]
                enriched.append(r)
            else:
                enriched.append(row)
        status = dict(status, solver_bounds=enriched)
    return {
        "exists": True,
        "dir": str(run_dir),
        "now": time.time(),
        "status": status,
        "status_age": status_age,
        "minimise": minimise,
        "final": final,
        "pool": {"count": len(pool), "best": pool[:15]},
        "nodes": {"count": count, "recent": nodes},
        "inbox": inbox_summary(run_dir),
        "processes": procs,
        "machine": mach,
        "logs": logs,
        "alerts": alerts(status, status_age, procs, mach),
        "seed": (run_dir / "run_jaddle.py").exists(),
        "model_path": shown_model(run_dir),
        "checkpoint": {"exists": ckpt.exists(), "t": ckpt.stat().st_mtime, "size": ckpt.stat().st_size} if ckpt.exists() else None,
        "agent": agent_state(run_dir),
    }


# ---------------------------------------------------------------------------
# The coding agent (Claude Code or OpenCode)
# ---------------------------------------------------------------------------
BACKENDS = ("claude", "opencode")
_BACKEND_FALLBACKS = {
    "claude": (Path.home() / ".local" / "bin" / "claude",),
    "opencode": (
        Path.home() / ".opencode" / "bin" / "opencode",
        Path.home() / ".local" / "bin" / "opencode",
    ),
}
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_models_cache = {"t": 0.0, "bin": None, "models": []}


def find_backend_bin(backend):
    """Locate the CLI executable for ``backend``, checking PATH then standard install locations."""
    if backend not in BACKENDS:
        return None
    found = shutil.which(backend)
    if found:
        return found
    for candidate in _BACKEND_FALLBACKS.get(backend, ()):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def default_backend():
    for name in BACKENDS:
        if find_backend_bin(name):
            return name
    return "claude"


def opencode_models(force=False):
    """List configured ``provider/model`` identifiers via ``opencode models`` (cached)."""
    binary = find_backend_bin("opencode")
    if not binary:
        return []
    now = time.time()
    if not force and _models_cache["bin"] == binary and now - _models_cache["t"] < 60:
        return list(_models_cache["models"])
    try:
        proc = subprocess.run(
            [binary, "models"],
            capture_output=True, text=True, timeout=8, stdin=subprocess.DEVNULL,
        )
        if proc.returncode != 0:
            return list(_models_cache["models"])
        models = []
        seen = set()
        for raw in proc.stdout.splitlines():
            line = _ANSI_RE.sub("", raw).strip()
            if "/" in line and " " not in line and line not in seen:
                seen.add(line)
                models.append(line)
    except (subprocess.SubprocessError, OSError):
        return list(_models_cache["models"])
    _models_cache.update(t=now, bin=binary, models=models)
    return list(models)


def backends_info(refresh_models=False):
    claude_bin = find_backend_bin("claude")
    opencode_bin = find_backend_bin("opencode")
    return {
        "claude": {"available": bool(claude_bin), "path": claude_bin},
        "opencode": {
            "available": bool(opencode_bin),
            "path": opencode_bin,
            "models": opencode_models(force=refresh_models) if opencode_bin else [],
        },
    }


def agent_state(run_dir):
    st = read_json(run_dir / "agent" / "state.json")
    if not st:
        return None
    st.setdefault("backend", "claude")
    pid = st.get("driver_pid")
    alive = pid_alive(pid) and any(b"agent_driver.py" in part for part in cmdline(pid))
    st["alive"] = alive
    if st.get("running") and not alive:
        st["running"] = False
        st["busy"] = False
        st["crashed"] = True
    return st


def text_of(content, limit):
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text")
    else:
        text = ""
    return text if len(text) <= limit else text[:limit] + f"\n… ({len(text) - limit} more characters)"


def tool_summary(name, inp):
    if not isinstance(inp, dict):
        return name, ""
    detail = ""
    low = (name or "").lower()
    if low in ("bash", "shell"):
        head = inp.get("description") or (inp.get("command") or "").splitlines()[0:1]
        head = head if isinstance(head, str) else (head[0] if head else "")
        detail = inp.get("command", "")
    elif any(k in inp for k in ("file_path", "filePath", "path")):
        head = inp.get("file_path") or inp.get("filePath") or inp.get("path") or ""
        detail = inp.get("content") or inp.get("new_string") or inp.get("newString") or ""
    elif "pattern" in inp:
        head = inp["pattern"]
    elif "prompt" in inp:
        head = inp.get("description") or inp["prompt"][:120]
        detail = inp["prompt"]
    else:
        strings = [v for v in inp.values() if isinstance(v, str)]
        head = strings[0][:160] if strings else ""
        detail = json.dumps(inp, indent=1)[:2000]
    detail = detail if len(detail) <= 2000 else detail[:2000] + " …"
    return head, detail


def _opencode_tool_error(state):
    if state.get("status") == "error":
        return True
    meta = state.get("metadata")
    if isinstance(meta, dict):
        exit_code = meta.get("exit")
        if exit_code is None and isinstance(meta.get("metadata"), dict):
            exit_code = meta["metadata"].get("exit")
        if isinstance(exit_code, int) and exit_code != 0:
            return True
    return False


def agent_events(run_dir, since):
    """Transcript events from stream.jsonl after byte offset ``since``."""
    path = run_dir / "agent" / "stream.jsonl"
    if not path.exists():
        return [], 0
    size = path.stat().st_size
    if since > size:
        since = 0
    with open(path, "rb") as fh:
        fh.seek(since)
        data = fh.read()
    end = data.rfind(b"\n") + 1
    events = []
    for raw in data[:end].splitlines():
        try:
            ev = json.loads(raw)
        except ValueError:
            continue
        kind = ev.get("type")
        if kind == "cognito":
            sub = ev.get("subtype")
            if sub in ("prompt", "user", "checkin", "wrapup", "error", "stopping"):
                events.append({"k": sub, "t": ev.get("t"), "text": text_of(ev.get("text", ""), 60000 if sub == "prompt" else 8000)})
            elif sub == "launch":
                events.append({"k": "launch", "t": ev.get("t"), "resume": ev.get("resume"), "backend": ev.get("backend")})
            elif sub == "init":
                events.append({
                    "k": "init", "model": ev.get("model"), "session": ev.get("session"),
                    "mode": ev.get("mode"), "backend": ev.get("backend"),
                })
            elif sub == "turn_result":
                events.append({
                    "k": "result", "subtype": ev.get("status"), "error": ev.get("error"),
                    "cost": ev.get("cost"), "duration": ev.get("duration"), "turns": ev.get("turns"),
                })
            elif sub == "exit":
                events.append({"k": "exit", "t": ev.get("t"), "code": ev.get("code")})
        elif kind == "system" and ev.get("subtype") == "init":
            events.append({
                "k": "init", "model": ev.get("model"), "session": ev.get("session_id"),
                "mode": ev.get("permissionMode"), "backend": "claude",
            })
        elif kind == "assistant":
            if ev.get("parent_tool_use_id"):
                continue
            for block in (ev.get("message") or {}).get("content") or []:
                if block.get("type") == "text" and block.get("text", "").strip():
                    events.append({"k": "text", "text": block["text"]})
                elif block.get("type") == "tool_use":
                    head, detail = tool_summary(block.get("name", ""), block.get("input"))
                    events.append({"k": "tool", "id": block.get("id"), "name": block.get("name"), "head": head, "detail": detail})
        elif kind == "user":
            if ev.get("parent_tool_use_id"):
                continue
            content = (ev.get("message") or {}).get("content")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        events.append({
                            "k": "tool_result", "id": block.get("tool_use_id"),
                            "error": bool(block.get("is_error")), "text": text_of(block.get("content"), 1500),
                        })
        elif kind == "result":
            events.append({
                "k": "result", "subtype": ev.get("subtype"), "error": ev.get("is_error"),
                "cost": ev.get("total_cost_usd"), "duration": ev.get("duration_ms"), "turns": ev.get("num_turns"),
            })
        # OpenCode ``--format json`` events
        elif kind == "text":
            part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
            txt = part.get("text") or ""
            if txt.strip():
                events.append({"k": "text", "text": txt})
        elif kind == "tool_use":
            part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
            st = part.get("state") if isinstance(part.get("state"), dict) else {}
            tid = part.get("id") or part.get("callID") or part.get("partID") or ""
            tname = part.get("tool") or "tool"
            head, detail = tool_summary(tname, st.get("input"))
            events.append({"k": "tool", "id": tid, "name": tname, "head": head, "detail": detail})
            status = st.get("status")
            out_val = st.get("output") if st.get("output") is not None else st.get("error")
            if status in ("completed", "error") or out_val is not None:
                events.append({
                    "k": "tool_result", "id": tid,
                    "error": _opencode_tool_error(st),
                    "text": text_of(out_val or "", 1500),
                })
        elif kind == "error":
            err = ev.get("error")
            if isinstance(err, dict):
                msg = (err.get("data") or {}).get("message") or err.get("message") or err.get("name") or json.dumps(err)
            else:
                msg = str(err or ev.get("message") or "unknown agent error")
            events.append({"k": "error", "t": ev.get("timestamp"), "text": text_of(msg, 2000)})
    return events, since + end


def spawn_driver(run_dir, backend, extra_args):
    if backend not in BACKENDS:
        raise ValueError(f"unsupported backend '{backend}' (choose from {', '.join(BACKENDS)})")
    binary = find_backend_bin(backend)
    if not binary:
        raise ValueError(f"the {backend} CLI was not found on PATH")
    agent_dir = run_dir / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-u", str(HERE / "agent_driver.py"),
        "--run-dir", str(run_dir),
        "--repo", str(REPO),
        "--backend", backend,
        "--binary", binary,
        *extra_args,
    ]
    with open(agent_dir / "driver.log", "ab") as log:
        subprocess.Popen(cmd, cwd=str(REPO), stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True)


def agent_start(body):
    run_dir = run_dir_from(body.get("dir"))
    current = agent_state(run_dir) if run_dir.is_dir() else None
    if current and current.get("alive"):
        raise ValueError("an agent session is already running for this run folder")
    backend = (body.get("backend") or default_backend()).strip().lower()
    if backend not in BACKENDS:
        raise ValueError(f"unsupported backend '{backend}' (choose from {', '.join(BACKENDS)})")
    if not find_backend_bin(backend):
        raise ValueError(f"the {backend} CLI was not found on PATH")
    model_path = (body.get("model_path") or "").strip()
    if not model_path and body.get("join") and run_dir.is_dir():
        model_path = shown_model(run_dir) or ""
    if not model_path:
        raise ValueError("give the model path")
    if not Path(model_path).expanduser().exists():
        raise ValueError(f"model file not found: {model_path}")
    minutes = float(body.get("budget_minutes") or 0)
    cadence = float(body.get("cadence") or 15)
    if minutes <= 0 or cadence <= 0:
        raise ValueError("the time budget and the cadence must be positive")
    run_dir.mkdir(parents=True, exist_ok=True)
    prompt, missing = console_prompt(body, {
        # Joining a running solve never rebuilds its model.
        "MODEL_PATH": (model_from_seed(run_dir) or solved_model(model_path, run_dir)) if body.get("join")
        else prepare_model(model_path, run_dir, bool(body.get("presolve"))),
        "TIME_BUDGET": human_minutes(minutes),
        "CADENCE": f"{cadence:g}",
        "LOG_DIR": str(run_dir),
    }, run_dir)
    if missing:
        raise ValueError("unfilled template fields: " + ", ".join(missing))
    if body.get("join"):
        prompt += cvxpy_note(model_path, run_dir) + presolve_note(run_dir)
    else:
        prompt += cvxpy_note(model_path, run_dir) + presolve_note_for(
            model_path, run_dir, bool(body.get("presolve")))
    agent_dir = run_dir / "agent"
    agent_dir.mkdir(exist_ok=True)
    if (agent_dir / "stream.jsonl").exists():  # keep earlier sessions' transcripts
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for name in ("stream.jsonl", "state.json", "inbox.jsonl"):
            if (agent_dir / name).exists():
                os.replace(agent_dir / name, agent_dir / f"{stamp}-{name}")
    (agent_dir / "prompt.md").write_text(prompt, encoding="utf-8")
    default_model = "opus" if backend == "claude" else ""
    default_effort = "high" if backend == "claude" else ""
    model_val = (body.get("model") if body.get("model") is not None else default_model) or default_model
    effort_val = (body.get("effort") if body.get("effort") is not None else default_effort)
    args = [
        "--prompt-file", str(agent_dir / "prompt.md"),
        "--deadline", str(time.time() + minutes * 60),
        "--budget-minutes", f"{minutes:g}",
        "--cadence", f"{cadence:g}",
        "--model", model_val,
        "--effort", effort_val,
        "--permission-mode", body.get("permission_mode") or "auto",
        "--model-path", model_path,
    ]
    if body.get("max_budget_usd"):
        args += ["--max-budget-usd", str(float(body["max_budget_usd"]))]
    if not body.get("nudge", True):
        args.append("--no-nudge")
    spawn_driver(run_dir, backend, args)
    return {"ok": True}


def agent_resume(body):
    run_dir = run_dir_from(body.get("dir"))
    st = agent_state(run_dir)
    if not st or not st.get("session_id"):
        raise ValueError("no earlier session to resume in this run folder")
    if st.get("alive"):
        raise ValueError("the session is still running")
    backend = st.get("backend") or "claude"
    default_model = "opus" if backend == "claude" else ""
    default_effort = "high" if backend == "claude" else ""
    args = [
        "--resume", st["session_id"],
        "--deadline", str(st["deadline"]),
        "--budget-minutes", f"{st['budget_seconds'] / 60:g}",
        "--cadence", f"{st.get('cadence_minutes', 15):g}",
        "--model", st.get("model") if st.get("model") is not None else default_model,
        "--effort", st.get("effort") if st.get("effort") is not None else default_effort,
        "--permission-mode", st.get("permission_mode") or "auto",
        "--model-path", st.get("model_path") or "",
    ]
    if st.get("max_budget_usd"):
        args += ["--max-budget-usd", str(float(st["max_budget_usd"]))]
    if not st.get("nudge", True):
        args.append("--no-nudge")
    spawn_driver(run_dir, backend, args)
    text = (body.get("text") or "").strip()
    if text:
        append_inbox(run_dir, text)
    return {"ok": True}


def append_inbox(run_dir, text):
    with open(run_dir / "agent" / "inbox.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"text": text, "t": time.time()}) + "\n")


def agent_message(body):
    run_dir = run_dir_from(body.get("dir"))
    text = (body.get("text") or "").strip()
    if not text:
        raise ValueError("empty message")
    st = agent_state(run_dir)
    if not st or not st.get("alive"):
        raise ValueError("the agent is not running: resume the session first")
    append_inbox(run_dir, text)
    return {"ok": True}


def agent_stop(body):
    run_dir = run_dir_from(body.get("dir"))
    st = agent_state(run_dir)
    if not st or not st.get("alive"):
        raise ValueError("the agent is not running")
    os.kill(int(st["driver_pid"]), signal.SIGTERM)
    return {"ok": True}


def agent_preview(body):
    run_dir = run_dir_from(body.get("dir"))
    model_path = (body.get("model_path") or "").strip() or (shown_model(run_dir) if run_dir.is_dir() else None)
    prompt, missing = console_prompt(body, {
        "MODEL_PATH": solved_model(model_path, run_dir, bool(body.get("presolve"))) if model_path else None,
        "TIME_BUDGET": human_minutes(body["budget_minutes"]) if body.get("budget_minutes") else None,
        "CADENCE": f"{float(body['cadence']):g}" if body.get("cadence") else None,
        "LOG_DIR": str(run_dir),
    }, run_dir if body.get("join") else None)
    prompt += cvxpy_note(model_path, run_dir)
    if model_path:
        prompt += presolve_note_for(model_path, run_dir, bool(body.get("presolve")))
    return {"prompt": prompt, "missing": missing}


# ---------------------------------------------------------------------------
# Steering Jaddle through the inbox, starting and stopping it
# ---------------------------------------------------------------------------
def coerce_setting(name, value):
    spec = LIVE.get(name)
    if spec is None:
        raise ValueError(f"'{name}' is not a live setting")
    if value is None or value == "":
        if spec["nullable"]:
            return None
        raise ValueError(f"'{name}' needs a value")
    kind = spec["type"]
    if kind == "bool":
        if isinstance(value, bool):
            return value
        if str(value).lower() in ("true", "1", "on", "yes"):
            return True
        if str(value).lower() in ("false", "0", "off", "no"):
            return False
        raise ValueError(f"'{name}' takes true or false")
    try:
        cast = int(value) if kind == "int" else float(value)
    except (TypeError, ValueError):
        raise ValueError(f"'{name}' takes a{'n integer' if kind == 'int' else ' number'}") from None
    if spec["min"] is not None and cast < spec["min"]:
        raise ValueError(f"'{name}' must be at least {spec['min']}")
    return cast


def inbox_write(run_dir, sub, name, payload):
    folder = run_dir / "inbox" / sub
    if not folder.is_dir():
        raise ValueError(f"{folder} does not exist: is this a run folder of the seed script?")
    stamp = f"{time.time():.3f}"
    path = folder / f"{stamp}_{name}.json"
    tmp = folder / f".{stamp}_{name}.tmp"
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)
    return path.name


def post_setting(body):
    run_dir = run_dir_from(body.get("dir"))
    name = body.get("name", "")
    value = coerce_setting(name, body.get("value"))
    return {"ok": True, "file": inbox_write(run_dir, "set", f"console_{name}", {name: value})}


def post_settings(body):
    """Several live settings in one inbox file, one SettingsQueue.put (the switchboard).
    "heuristics" goes first, so switching all off and then some back on works."""
    run_dir = run_dir_from(body.get("dir"))
    settings = body.get("settings")
    if not isinstance(settings, dict) or not settings:
        raise ValueError("no settings to send")
    names = sorted(settings, key=lambda n: n != "heuristics")
    payload = {name: coerce_setting(name, settings[name]) for name in names}
    return {"ok": True, "file": inbox_write(run_dir, "set", "console_switchboard", payload), "sent": payload}


def post_claim(body):
    run_dir = run_dir_from(body.get("dir"))
    try:
        node = int(body.get("id"))
    except (TypeError, ValueError):
        raise ValueError("the node id must be an integer") from None
    if body.get("close"):
        payload = {"id": node, "close": True}
    else:
        bound = num(str(body.get("bound")))
        if bound is None:
            raise ValueError("give a proven bound or close the node")
        payload = {"id": node, "bound": bound}
    return {"ok": True, "file": inbox_write(run_dir, "claims", f"console_{node}", payload)}


def check_cut(row):
    """A cut row as the seed's bridge reads it: ``idx``, ``coef`` and at least
    one finite side of ``lower``/``upper``. The solver checks the rest."""
    if not isinstance(row, dict):
        raise ValueError("a cut is an object with idx, coef and lower and/or upper")
    idx, coef = row.get("idx"), row.get("coef")
    if not isinstance(idx, list) or not isinstance(coef, list) or not idx or len(idx) != len(coef):
        raise ValueError("a cut needs idx and coef lists of the same, nonzero length")
    if not all(isinstance(i, int) and not isinstance(i, bool) and i >= 0 for i in idx):
        raise ValueError("idx must be column numbers")
    coef = [finite(num(str(c))) for c in coef]
    if any(c is None for c in coef):
        raise ValueError("coef must be finite numbers")
    out = {"idx": idx, "coef": coef}
    for side in ("lower", "upper"):
        if row.get(side) is not None:
            value = finite(num(str(row[side])))
            if value is None:
                raise ValueError(f"{side} must be a finite number")
            out[side] = value
    if "lower" not in out and "upper" not in out:
        raise ValueError("give lower, upper or both")
    return out


def post_cuts(body):
    """Cuts for the run's CutQueue: ``cuts`` is one row or a list of rows."""
    run_dir = run_dir_from(body.get("dir"))
    rows = body.get("cuts")
    rows = rows if isinstance(rows, list) else [rows]
    if not rows:
        raise ValueError("no cuts to send")
    payload = [check_cut(row) for row in rows]
    return {"ok": True, "file": inbox_write(run_dir, "cuts", "console_cuts", payload), "sent": len(payload)}


def post_resend(body):
    run_dir = run_dir_from(body.get("dir"))
    name = os.path.basename(body.get("file", ""))
    src = run_dir / "pool" / name
    if not POOL_NAME.match(name) or not src.is_file():
        raise ValueError("no such pool point")
    dest = run_dir / "inbox" / "inc"
    if not dest.is_dir():
        raise ValueError("the run folder has no inbox/inc")
    tmp = dest / f".{name}.tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dest / f"console_{name}")
    return {"ok": True}


def jaddle_python():
    venv = REPO / "venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


def jaddle_start(body):
    run_dir = run_dir_from(body.get("dir"))
    procs = processes(run_dir)
    if any(p["role"] == "jaddle" for p in procs):
        raise ValueError("Jaddle-GPU is already running in this folder")
    if any(p["role"] == "presolve" for p in procs):
        raise ValueError("Presolve is already running in this folder")
    chosen = check_solve_settings(body.get("solve_settings"))
    seed = run_dir / "run_jaddle.py"
    if not seed.exists():
        model_path = (body.get("model_path") or "").strip()
        if not model_path or not Path(model_path).expanduser().exists():
            raise ValueError("there is no run_jaddle.py yet: give an existing model path to write it")
        run_dir.mkdir(parents=True, exist_ok=True)
        seed.write_text(bake_seed(seed_script(prepare_model(model_path, run_dir, bool(body.get("presolve"))), run_dir), chosen))
    elif body.get("presolve") and presolve_source(run_dir) is None:
        raise ValueError("this folder's run_jaddle.py solves the model itself: presolve needs a new run folder")
    # The Settings switchboard's choices go in as the seed's extra settings (so they hold for an
    # existing run_jaddle.py and on resume); the Jaddle tab's JSON field has the last word.
    extra = body.get("extra") or ""
    merged = dict(chosen)
    if extra:
        try:
            typed = json.loads(extra)
        except ValueError as exc:
            raise ValueError(f"extra settings are not valid JSON: {exc}") from None
        if not isinstance(typed, dict):
            raise ValueError("extra settings must be a JSON object")
        merged.update(typed)
    resume = "checkpoint.npz" if body.get("resume") and (run_dir / "checkpoint.npz").exists() else "-"
    n = 1
    while (run_dir / f"jaddle_run{n}.log").exists():
        n += 1
    log = run_dir / f"jaddle_run{n}.log"
    # The feeds' own logs beside the run's (the HiGHS and SCIP log panels); unused when a feed is off.
    for solver in FEED_LOGS:
        merged.setdefault(f"{solver}_feed_log", feed_log_name(log.name, solver))
    extra = json.dumps(merged) if merged else ""
    args = [jaddle_python(), "-u", "run_jaddle.py", resume] + ([extra] if extra else [])
    with open(log, "ab") as fh:
        proc = subprocess.Popen(args, cwd=str(run_dir), stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    return {"ok": True, "log": log.name, "pid": proc.pid}


def signal_process(body, roles=None):
    run_dir = run_dir_from(body.get("dir"))
    sig = {"INT": signal.SIGINT, "TERM": signal.SIGTERM, "KILL": signal.SIGKILL}.get(body.get("sig", "INT"))
    if sig is None:
        raise ValueError("signal must be INT, TERM or KILL")
    procs = processes(run_dir)
    if roles:
        targets = [p for p in procs if p["role"] in roles]
    else:
        targets = [p for p in procs if p["pid"] == body.get("pid") and p["role"] in ("worker", "presolve", "jaddle")]
    if not targets:
        raise ValueError("no matching process of this run")
    for p in targets:
        os.kill(p["pid"], sig)
    return {"ok": True, "pids": [p["pid"] for p in targets]}


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
POSTS = {
    "/api/settings": post_setting,
    "/api/settings/batch": post_settings,
    "/api/solve_settings/preset": save_settings_preset,
    "/api/solve_settings/preset/delete": delete_settings_preset,
    "/api/solve_settings/validate": validate_settings_payload,
    "/api/claim": post_claim,
    "/api/cuts": post_cuts,
    "/api/resend": post_resend,
    "/api/jaddle/start": jaddle_start,
    "/api/jaddle/stop": lambda b: signal_process({**b, "sig": "INT"}, roles=("jaddle",)),
    "/api/process/signal": signal_process,
    "/api/agent/start": agent_start,
    "/api/agent/resume": agent_resume,
    "/api/agent/message": agent_message,
    "/api/agent/stop": agent_stop,
    "/api/agent/preview": agent_preview,
}


class Handler(BaseHTTPRequestHandler):
    server_version = "COGNITO"
    default_dir = None

    def log_message(self, fmt, *args):  # quiet: one line per error only
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    # Only same-origin requests to a loopback host: a page elsewhere must not drive the agent.
    def trusted(self, post=False):
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        if host not in ("127.0.0.1", "localhost", "[::1]"):
            return False
        if post:
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).hostname not in ("127.0.0.1", "localhost", "::1"):
                return False
            if self.headers.get("X-Cognito") != "1":
                return False
        return True

    def send_json(self, payload, code=200):
        data = json.dumps(payload, default=str, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not self.trusted():
            return self.send_error(HTTPStatus.FORBIDDEN)
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/api/config":
                info = backends_info(refresh_models=q.get("refresh") == "1")
                return self.send_json({
                    "repo": str(REPO),
                    "default_dir": self.default_dir,
                    "live": list(LIVE.values()),
                    "claude": info["claude"]["path"],
                    "backends": info,
                    "numpy": np is not None,
                })
            if url.path == "/api/state":
                return self.send_json(clean(state(run_dir_from(q.get("dir")))))
            if url.path == "/api/series":
                run_dir = run_dir_from(q.get("dir"))
                log = pick_log(run_dir, q.get("log"))
                if log is None:
                    return self.send_json({"log": None, "points": [], "events": [], "legend": {}, "feeds": {}})
                return self.send_json(clean({"log": log.name, **SERIES.get(log), "feeds": feed_series_for(run_dir, log.name)}))
            if url.path == "/api/live":
                # The headline numbers, all from the newest log (a progress row about once a second).
                log = pick_log(run_dir_from(q.get("dir")), None)
                if log is None:
                    return self.send_json({"log": None, "row": None})
                return self.send_json(clean({"log": log.name, **SERIES.latest(log)}))
            if url.path == "/api/logtail":
                run_dir = run_dir_from(q.get("dir"))
                log = pick_log(run_dir, q.get("log"))
                return self.send_json({"log": log.name if log else None, "lines": log_tail(log) if log else []})
            if url.path == "/api/feedlog":
                run_dir = run_dir_from(q.get("dir"))
                log = pick_log(run_dir, q.get("log"))
                solver = q.get("solver")
                if log is None or solver not in FEED_LOGS:
                    return self.send_json({"log": None, "lines": None})
                path = feed_log_path(run_dir, log.name, solver)
                if path is None:
                    return self.send_json({"log": None, "lines": None})
                return self.send_json({"log": path.name, "lines": feed_log_tail(path)})
            if url.path == "/api/solve_settings":
                return self.send_json(clean(solve_settings_view(run_dir_from(q["dir"]) if q.get("dir") else None)))
            if url.path == "/api/solve_settings/presets":
                return self.send_json(clean(list_settings_presets()))
            if url.path == "/api/solve_settings/preset":
                return self.send_json(clean(load_settings_preset(q.get("name"))))
            if url.path == "/api/complete":
                return self.send_json(complete_path(q.get("path", ""), dirs_only=q.get("dirs") == "1"))
            if url.path == "/api/problem_stats":
                rd = run_dir_from(q["dir"]) if q.get("dir") else None
                return self.send_json(clean(problem_stats(rd, q.get("model"))))
            if url.path == "/api/agent":
                run_dir = run_dir_from(q.get("dir"))
                events, offset = agent_events(run_dir, int(q.get("since") or 0))
                return self.send_json(clean({"state": agent_state(run_dir), "events": events, "offset": offset}))
            return self.static(url.path)
        except ValueError as exc:
            return self.send_json({"error": str(exc)}, 400)

    def static(self, path):
        name = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (STATIC / name).resolve()
        if STATIC not in target.parents or not target.is_file():
            return self.send_error(HTTPStatus.NOT_FOUND)
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if not self.trusted(post=True):
            return self.send_error(HTTPStatus.FORBIDDEN)
        handler = POSTS.get(urlparse(self.path).path)
        if handler is None:
            return self.send_error(HTTPStatus.NOT_FOUND)
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            return self.send_json(clean(handler(body)))
        except (ValueError, KeyError, OSError) as exc:
            return self.send_json({"error": str(exc)}, 400)


def clean(obj):
    """JSON-safe: NaN and infinities become None."""
    if isinstance(obj, float):
        return finite(obj)
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    return obj


def console_running(host: str, port: int) -> bool:
    """True if a COGNITO console already answers on host:port."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/config", timeout=2) as resp:
            return "live" in json.loads(resp.read())
    except (OSError, ValueError):
        return False


APP_BROWSERS = (
    "chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "brave-browser",
    "microsoft-edge", "microsoft-edge-stable", "vivaldi", "chrome", "msedge",
)


def open_console(url: str) -> None:
    """Open url in a browser's app mode (no tabs or address bar), else a normal tab."""
    choice = os.environ.get("COGNITO_BROWSER")
    exe = shutil.which(choice) if choice else next(filter(None, map(shutil.which, APP_BROWSERS)), None)
    if exe:
        try:
            subprocess.Popen(
                [exe, f"--app={url}"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return
        except OSError:
            pass
    webbrowser.open(url)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", help="run folder to open first (with --run or --orchestrate: the run folder, "
                                     "default ./cognito_runs/<model name>)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="open the console in a browser window (app mode when possible)")
    import cli  # the command-line modes: --run, --orchestrate
    cli.add_arguments(p)
    args = p.parse_args()
    if args.run or args.orchestrate:
        sys.exit(cli.main(args))
    Handler.default_dir = str(Path(args.run_dir).expanduser().resolve()) if args.run_dir else None
    browse_host = "127.0.0.1" if args.host in ("", "0.0.0.0", "::") else args.host
    url = f"http://{browse_host}:{args.port}/"
    if Handler.default_dir:
        url += "?dir=" + quote(Handler.default_dir)
    try:
        httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    except OSError as exc:
        if args.open and console_running(browse_host, args.port):
            print(f"COGNITO console already running on http://{browse_host}:{args.port}; opening it", flush=True)
            open_console(url)
            return
        sys.exit(f"cannot listen on {args.host}:{args.port}: {exc.strerror or exc} (try --port)")
    httpd.daemon_threads = True
    print(f"COGNITO console on http://{args.host}:{args.port}  (repository {REPO})", flush=True)
    if args.open:
        threading.Timer(0.3, open_console, (url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
