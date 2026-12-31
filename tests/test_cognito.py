import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jaddle-cognito" / "app"))
import server  # noqa: E402


def test_bake_seed_replaces_commented_entries():
    # The seed's ``precision="float64",  # ...`` ends in a comment: the console's
    # value must replace it, not add a second ``precision=`` (a SyntaxError).
    seed = server.seed_script("/models/m.mps", Path("/runs/m"))
    baked = server.bake_seed(seed, {"precision": "float32", "batch_size": 32, "max_nodes": 10})
    ast.parse(baked)
    lines = baked.splitlines()
    start = lines.index("settings = dict(")
    names = [line.split("=", 1)[0].strip() for line in lines[start + 1 : lines.index(")", start)] if "=" in line]
    assert names.count("precision") == 1 and names.count("max_nodes") == 1
    assert "    precision='float32',  # set in the COGNITO console (was \"float64\")" in lines


def test_post_cuts_writes_the_inbox(tmp_path):
    (tmp_path / "inbox" / "cuts").mkdir(parents=True)
    out = server.post_cuts({"dir": str(tmp_path), "cuts": {"idx": [0, 2], "coef": [1, "2"], "upper": 3}})
    assert out["sent"] == 1
    (path,) = (tmp_path / "inbox" / "cuts").glob("*.json")
    assert server.read_json(path) == [{"idx": [0, 2], "coef": [1.0, 2.0], "upper": 3.0}]


def test_post_cuts_rejects_bad_rows(tmp_path):
    import pytest

    (tmp_path / "inbox" / "cuts").mkdir(parents=True)
    for row in (
        {"idx": [0], "coef": [1]},  # no side
        {"idx": [0, 1], "coef": [1], "upper": 1},  # lengths differ
        {"idx": [-1], "coef": [1], "upper": 1},
        {"idx": [0], "coef": ["inf"], "upper": 1},
        {"idx": [0], "coef": [1], "upper": "nan"},
    ):
        with pytest.raises(ValueError):
            server.post_cuts({"dir": str(tmp_path), "cuts": row})
    assert not list((tmp_path / "inbox" / "cuts").glob("*"))


def test_agent_events_parses_opencode_and_claude(tmp_path):
    import json

    agent_dir = tmp_path / "agent"
    agent_dir.mkdir()
    lines = [
        {"type": "cognito", "subtype": "launch", "t": 1.0, "resume": False, "backend": "opencode"},
        {"type": "cognito", "subtype": "init", "t": 1.1, "session": "ses_abc", "model": "openai/gpt-5#high", "mode": "auto", "backend": "opencode"},
        {
            "type": "tool_use",
            "timestamp": 1000,
            "sessionID": "ses_abc",
            "part": {
                "id": "call_1",
                "tool": "shell",
                "state": {
                    "status": "completed",
                    "input": {"command": "echo hi"},
                    "output": "hi\n",
                    "metadata": {"metadata": {"exit": 0}},
                },
            },
        },
        {
            "type": "tool_use",
            "timestamp": 1100,
            "sessionID": "ses_abc",
            "part": {
                "callID": "call_2",
                "tool": "read",
                "state": {
                    "status": "completed",
                    "input": {"filePath": "/tmp/foo.py"},
                    "output": "fail",
                    "metadata": {"exit": 1},
                },
            },
        },
        {"type": "text", "timestamp": 1200, "sessionID": "ses_abc", "part": {"type": "text", "text": "All done."}},
        {"type": "error", "timestamp": 1250, "error": {"data": {"message": "rate limit"}}},
        {"type": "cognito", "subtype": "turn_result", "t": 2.0, "status": "success", "error": False, "cost": 0.12, "duration": 500, "turns": 2},
        # Legacy Claude events still parse identically
        {"type": "system", "subtype": "init", "session_id": "cl_1", "model": "claude-opus-5-5", "permissionMode": "auto"},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "Hi from Claude"}]}},
    ]
    (agent_dir / "stream.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    events, offset = server.agent_events(tmp_path, 0)
    assert offset > 0
    kinds = [e["k"] for e in events]
    assert kinds == [
        "launch", "init", "tool", "tool_result", "tool", "tool_result",
        "text", "error", "result", "init", "text",
    ]
    assert events[0]["backend"] == "opencode"
    assert events[1]["session"] == "ses_abc"
    assert events[2]["name"] == "shell" and events[2]["head"] == "echo hi"
    assert events[3]["error"] is False and events[3]["text"] == "hi\n"
    assert events[4]["head"] == "/tmp/foo.py"
    assert events[5]["error"] is True
    assert events[6]["text"] == "All done."
    assert events[7]["text"] == "rate limit"
    assert events[8]["cost"] == 0.12 and events[8]["turns"] == 2
    assert events[9]["backend"] == "claude" and events[10]["text"] == "Hi from Claude"


def test_driver_opencode_multi_turn_and_inbox(tmp_path):
    import json
    import os
    import signal
    import subprocess
    import time

    # Fake opencode binary that records its argv + stdin and emits v2.6.7 JSONL.
    calls_file = tmp_path / "calls.jsonl"
    fake_bin = tmp_path / "fake_opencode.py"
    fake_bin.write_text(
        f"""#!{sys.executable}
import json, os, sys
prompt = sys.stdin.read()
with open({str(calls_file)!r}, "a") as fh:
    fh.write(json.dumps({{"argv": sys.argv[1:], "prompt": prompt, "perm": os.environ.get("OPENCODE_PERMISSION")}}) + "\\n")
sid = "ses_test123"
if "--session" in sys.argv:
    sid = sys.argv[sys.argv.index("--session") + 1]
for ev in (
    {{"type": "step_start", "sessionID": sid, "part": {{"type": "step-start"}}}},
    {{"type": "tool_use", "sessionID": sid, "part": {{"id": "c1", "tool": "shell", "state": {{"status": "completed", "input": {{"command": "true"}}, "output": "ok"}}}}}},
    {{"type": "text", "sessionID": sid, "part": {{"type": "text", "text": "Reply: " + prompt.strip()[:40]}}}},
    {{"type": "step_finish", "sessionID": sid, "part": {{"reason": "stop", "cost": 0.05, "tokens": {{"input": 10, "output": 5}}}}}},
):
    print(json.dumps(ev), flush=True)
""",
        encoding="utf-8",
    )
    os.chmod(fake_bin, 0o755)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text("Initial solve prompt", encoding="utf-8")
    driver_py = Path(__file__).resolve().parents[1] / "jaddle-cognito" / "app" / "agent_driver.py"
    proc = subprocess.Popen(
        [
            sys.executable, "-u", str(driver_py),
            "--run-dir", str(run_dir),
            "--repo", str(tmp_path),
            "--backend", "opencode",
            "--binary", str(fake_bin),
            "--prompt-file", str(prompt_file),
            "--deadline", str(time.time() + 3600),
            "--budget-minutes", "60",
            "--cadence", "60",
            "--model", "openai/gpt-5",
            "--effort", "high",
            "--permission-mode", "auto",
        ],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        # Wait for turn 1 to finish and populate session_id.
        deadline = time.time() + 10
        st = None
        while time.time() < deadline:
            st = server.read_json(run_dir / "agent" / "state.json")
            if st and st.get("session_id") == "ses_test123" and not st.get("busy") and st.get("turns", 0) >= 1:
                break
            time.sleep(0.1)
        assert st and st["session_id"] == "ses_test123"
        assert st["backend"] == "opencode"
        assert abs(st["cost_usd"] - 0.05) < 1e-9

        # Send a follow-up message through inbox.jsonl -> must resume with --session ses_test123.
        server.append_inbox(run_dir, "Check progress")
        deadline = time.time() + 10
        while time.time() < deadline:
            st = server.read_json(run_dir / "agent" / "state.json")
            if st and not st.get("busy") and st.get("turns", 0) >= 2:
                break
            time.sleep(0.1)
        assert st["turns"] == 2
        assert abs(st["cost_usd"] - 0.10) < 1e-9
    finally:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10)

    calls = [json.loads(ln) for ln in calls_file.read_text().splitlines()]
    assert len(calls) == 2
    assert "--auto" in calls[0]["argv"]
    assert "openai/gpt-5#high" in calls[0]["argv"]
    assert "--session" not in calls[0]["argv"]
    assert calls[0]["prompt"] == "Initial solve prompt"
    perm = json.loads(calls[0]["perm"])
    assert perm["external_directory"][f"{run_dir.resolve()}/*"] == "allow"
    assert "--session" in calls[1]["argv"]
    assert calls[1]["argv"][calls[1]["argv"].index("--session") + 1] == "ses_test123"
    assert calls[1]["prompt"] == "Check progress"

    events, _ = server.agent_events(run_dir, 0)
    assert any(e["k"] == "init" and e["session"] == "ses_test123" for e in events)
    assert sum(1 for e in events if e["k"] == "text") == 2
    assert sum(1 for e in events if e["k"] == "result") == 2
    assert events[-1]["k"] == "exit" and events[-1]["code"] == 0


def test_problem_stats_reads_model_and_ranges(tmp_path):
    import highspy
    import numpy as np

    # Build a small mixed-integer model: 1 binary, 1 general integer, 1 continuous;
    # 1 equality row, 1 inequality row, 1 ranged row; known entry ranges.
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.addVars(3, np.array([0.0, 0.0, -5.0]), np.array([1.0, 10.0, highspy.kHighsInf]))
    h.changeColsCost(3, np.array([0, 1, 2], dtype=np.int32), np.array([2.0, 200.0, 0.0]))
    h.changeColsIntegrality(
        3,
        np.array([0, 1, 2], dtype=np.int32),
        np.array(
            [
                highspy.HighsVarType.kInteger,
                highspy.HighsVarType.kInteger,
                highspy.HighsVarType.kContinuous,
            ]
        ),
    )
    h.addRow(4.0, 4.0, 2, np.array([0, 1], dtype=np.int32), np.array([1.0, 100.0]))
    h.addRow(-highspy.kHighsInf, 8.0, 2, np.array([1, 2], dtype=np.int32), np.array([0.5, 2.0]))
    h.addRow(1.0, 3.0, 1, np.array([2], dtype=np.int32), np.array([1.0]))
    mps = tmp_path / "toy.mps"
    h.writeModel(str(mps))

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run_jaddle.py").write_text(f'MODEL = "{mps}"\n')

    stats = server.problem_stats(run_dir)
    assert stats["available"] is True
    assert stats["name"] == "toy.mps"
    assert stats["sense"] == "minimise"
    assert stats["n_cols"] == 3 and stats["n_rows"] == 3 and stats["nnz"] == 5
    assert stats["col_types"] == {"binary": 1, "integer": 1, "continuous": 1, "semi": 0}
    assert stats["row_types"] == {"eq": 1, "ineq": 1, "ranged": 1, "free": 0}
    assert stats["col_bounds"] == {"fixed": 0, "boxed": 2, "one_sided": 1, "free": 0}
    assert stats["ranges"]["matrix"]["min"] == 0.5
    assert stats["ranges"]["matrix"]["max"] == 100.0
    assert stats["ranges"]["matrix"]["ratio"] == 200.0
    assert stats["ranges"]["obj"]["min"] == 2.0 and stats["ranges"]["obj"]["max"] == 200.0
    assert stats["ranges"]["obj"]["nnz"] == 2
    assert stats["ranges"]["rhs"]["min"] == 1.0 and stats["ranges"]["rhs"]["max"] == 8.0

    # Empty folder with no model returns available=False cleanly.
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    missing = server.problem_stats(empty_dir)
    assert missing["available"] is False



def test_presolve_is_off_or_native():
    assert server.check_solve_settings({"presolve": "native"}) == {"presolve": "native"}
    assert server.check_solve_settings({"presolve": False}) == {"presolve": False}
    for value in (True, "auto"):  # HiGHS's presolve cannot serve the queues
        with pytest.raises(ValueError, match='takes false or "native"'):
            server.check_solve_settings({"presolve": value})
    view = server.solve_settings_view(None)
    assert view["seed"]["presolve"] is False and "presolve" not in view["owned"]


def test_seed_runs_with_native_presolve_and_resumes(tmp_path):
    """The seed itself, all its queues on: its points are in the model's
    columns, and a resumed run presolves as its checkpoint did."""
    import highspy
    import numpy as np

    from jaddle import native_presolve

    if not native_presolve.available():
        pytest.skip("the native module has no presolve")
    rng = np.random.default_rng(3)
    n = 30
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    for c in rng.integers(20, 60, n):
        highs.addVar(0, 1)
        highs.changeColCost(highs.getNumCol() - 1, -float(c))
        highs.changeColIntegrality(highs.getNumCol() - 1, highspy.HighsVarType.kInteger)
    highs.addVar(1, 1)  # presolve takes this one out
    highs.changeColCost(n, 5.0)
    idx = np.arange(n + 1, dtype=np.int32)
    weights = [np.append(rng.integers(15, 55, n), 1).astype(float) for _ in range(2)]
    for w in weights:
        highs.addRow(-highspy.kHighsInf, float(w.sum() // 2), n + 1, idx, w)
    model = tmp_path / "m.mps"
    highs.writeModel(str(model))
    highs.run()
    best = highs.getInfo().objective_function_value

    settings = server.check_solve_settings(
        {"presolve": "native", "device": "cpu", "feed_highs": False, "max_seconds": 60.0}
    )
    seed = server.bake_seed(server.seed_script(str(model), tmp_path), settings)
    (tmp_path / "run_jaddle.py").write_text(seed)
    (tmp_path / "inbox" / "inc").mkdir(parents=True)
    (tmp_path / "inbox" / "cuts").mkdir()
    np.save(tmp_path / "inbox" / "inc" / "a.npy", np.append(np.zeros(n), 1.0))
    (tmp_path / "inbox" / "cuts" / "a.json").write_text(json.dumps(
        {"idx": idx.tolist(), "coef": weights[0].tolist(), "upper": float(weights[0].sum() // 2)}
    ))
    env = dict(os.environ, JAX_PLATFORMS="cpu",
               PYTHONPATH=str(Path(__file__).resolve().parents[1]))

    def run(*args):
        done = subprocess.run([sys.executable, "run_jaddle.py", *args], cwd=tmp_path, env=env,
                              capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]
        assert "[bridge]" not in done.stdout, done.stdout
        return json.loads((tmp_path / "final_result.json").read_text())

    result = run()
    assert result["presolve"] == "reduced"
    assert result["status"] == "optimal"
    assert result["objective"] == pytest.approx(best, rel=1e-4)
    points = [np.load(p) for p in (tmp_path / "pool").glob("*.npy")]
    assert points and all(p.shape == (n + 1,) and p[n] == 1 for p in points)
    assert np.load(tmp_path / "final_x.npy").shape == (n + 1,)

    # Stopped early with a checkpoint, then resumed with presolve off in the seed.
    run("-", '{"max_nodes": 0, "cuts": false, "checkpoint": "stop.npz"}')
    resumed = run("stop.npz", '{"presolve": false}')
    assert "native_presolve" in resumed
    assert resumed["objective"] == pytest.approx(best, rel=1e-4)
