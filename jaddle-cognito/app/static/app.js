"use strict";
// Jaddle COGNITO console. Polls the local server; every value from the run folder
// or the agent is inserted as text (or through the escaping markdown renderer).

const $ = (id) => document.getElementById(id);
const S = { dir: "", config: null, state: null, live: null, series: null, log: "",
            agentOffset: 0, agentDir: "", tools: new Map(), timers: [],
            allFeeds: false, liveFeeds: {}, starting: "",
            problemStats: null, problemStatsKey: "", problemStatsErr: "", problemStatsLoading: false };

// ---------- formatting ----------
const fmtNum = (x, d = 6) => (x === null || x === undefined || !isFinite(x)) ? "—" :
  (Math.abs(x) >= 1e13 ? x.toExponential(4) : (+x.toFixed(d)).toLocaleString(undefined, { maximumFractionDigits: Math.abs(x) >= 1e6 ? Math.min(d, 2) : d }));
const fmtInt = (x) => (x === null || x === undefined) ? "—" : Math.round(x).toLocaleString();
const fmtPct = (x) => (x === null || x === undefined || !isFinite(x)) ? "—" : (x < 0.01 ? x.toPrecision(2) : x.toFixed(x < 10 ? 3 : 1)) + "%";
function fmtDur(s) {
  if (s === null || s === undefined || !isFinite(s)) return "—";
  s = Math.max(0, s);
  if (s < 60) return `${s.toFixed(0)} s`;
  const m = Math.floor(s / 60), h = Math.floor(m / 60);
  if (h >= 48) return `${Math.floor(h / 24)} d ${h % 24} h`;
  return h ? `${h} h ${String(m % 60).padStart(2, "0")} min` : `${m} min ${String(Math.floor(s % 60)).padStart(2, "0")} s`;
}
const fmtClock = (s) => { const h = Math.floor(s / 3600), m = Math.floor(s % 3600 / 60), x = Math.floor(s % 60);
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(x).padStart(2, "0")}` : `${m}:${String(x).padStart(2, "0")}`; };
const ago = (t) => t ? fmtDur(Date.now() / 1000 - t) + " ago" : "";
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v; else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else e.setAttribute(k, v);
  }
  for (const k of kids) if (k !== null && k !== undefined) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
}
function toast(msg, err = false) {
  const t = $("toast"); t.textContent = msg; t.className = "toast" + (err ? " err" : ""); t.hidden = false;
  clearTimeout(toast.h); toast.h = setTimeout(() => (t.hidden = true), err ? 6000 : 3000);
}

// ---------- server ----------
async function get(path, params = {}) {
  const q = new URLSearchParams(params).toString();
  const r = await fetch(`${path}?${q}`);
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || r.statusText);
  return body;
}
async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", "X-Cognito": "1" },
                                body: JSON.stringify({ dir: S.dir, ...body }) });
  const out = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok || out.error) throw new Error(out.error || r.statusText);
  return out;
}
function setConn(ok, text) { $("conn-dot").className = "dot " + (ok ? "ok" : "bad"); $("conn-text").textContent = text; }

// ---------- run folder ----------
// The console keeps no UI state between visits: recent folders last only as long as the page.
const recentDirs = () => S.recent || [];
function openDir(dir) {
  dir = dir.trim(); if (dir.length > 1) dir = dir.replace(/\/+$/, ""); if (!dir) return;
  S.dir = dir; S.log = ""; S.live = null; S.liveFeeds = {}; S.agentOffset = 0; S.agentDir = ""; S.tools.clear();
  S.problemStats = null; S.problemStatsKey = ""; S.problemStatsErr = ""; S.problemStatsLoading = false;
  $("transcript").replaceChildren(); $("dir-input").value = dir;
  if (dir !== S.lastDir) { $("model-path").value = ""; ssReset(); }
  S.lastDir = dir;
  const dirs = [dir, ...recentDirs().filter((d) => d !== dir)].slice(0, 12);
  S.recent = dirs;
  updateRunButton(null);
  refreshAll();
}
// After something is sent to Jaddle: read the state a few times over the next
// seconds, so the change shows as soon as the bridge and Jaddle take it.
function pollSoon() { for (const ms of [400, 1200, 2500, 4500]) setTimeout(pollState, ms); }
async function refreshAll() { await Promise.allSettled([pollState(), pollLive(), pollSeries(), pollLog(), pollFeedLogs(), pollAgent()]); }

// ---------- state ----------
async function pollState() {
  if (!S.dir) return;
  try {
    const st = await get("/api/state", { dir: S.dir });
    S.state = st; setConn(true, "updated " + new Date().toLocaleTimeString());
    renderState(st);
  } catch (e) { setConn(false, e.message); }
}

// ---------- headline numbers ----------
// All from the newest jaddle_run*.log: its latest progress row (about once a second) and,
// once the run has ended, the seed script's DONE line with the final objective and bound.
async function pollLive() {
  if (!S.dir) return;
  const dir = S.dir;
  try { const live = await get("/api/live", { dir }); if (dir === S.dir) { S.live = live; renderKpis(); renderKpiPopups(); } } catch { /* shown by pollState */ }
}

function renderKpis() {
  const lv = S.live, row = lv && lv.row, done = lv && lv.done;
  const st = S.state && S.state.status;
  const set = (id, text) => { $(id).textContent = text; };
  const has = (x) => x !== null && x !== undefined && isFinite(x);
  if (!row && !st) {
    for (const k of ["inc", "bound", "gap", "nodes", "frozen", "run"]) { set("k-" + k, "—"); set(`k-${k}-sub`, ""); }
    if (lv) set("k-run-sub", lv.log ? `waiting for progress rows in ${lv.log}` : "no jaddle_run*.log yet");
    return;
  }
  const [t, rowBound, rowInc, rowGap, nodes, open, holder] = row || [st.seconds ?? 0, null, null, null, st.nodes ?? 0, st.open_nodes ?? 0, 0];
  // Overall incumbent, proven bound and gap come from status.json (all solvers combined) while
  // running, and from DONE once ended; jaddle_run*.log tracks Jaddle's own progress.
  const inc = done && has(done.objective) ? done.objective : (st && has(st.objective) ? st.objective : rowInc);
  const bound = done && has(done.bound) ? done.bound : (st && has(st.bound) ? st.bound : rowBound);
  const gapPct = done && has(inc) && has(bound)
    ? 100 * Math.abs(inc - bound) / Math.max(Math.abs(inc), 1e-9)
    : (st && has(st.gap) ? 100 * st.gap
      : (has(inc) && has(bound) ? 100 * Math.abs(inc - bound) / Math.max(Math.abs(inc), 1e-9) : rowGap));
  const sb = (st && st.solver_bounds) || [];
  const holderRow = sb.find((b) => b.holds);
  const holderName = holderRow ? solverDisplayName(holderRow.solver) : boundHolderName(holder);
  const sense = has(inc) && has(bound) ? (bound <= inc ? "minimise" : "maximise") : "";
  set("k-inc", fmtNum(inc));
  set("k-inc-sub", [`${lv ? lv.incumbents : (st && st.incumbents) || 0} found`, sense].filter(Boolean).join(" · "));
  set("k-bound", fmtNum(bound));
  set("k-bound-sub", (done ? "final · " : "") + "from " + holderName);
  set("k-gap", fmtPct(gapPct));
  set("k-gap-sub", has(inc) && has(bound) ? "abs " + fmtNum(Math.abs(inc - bound), 4) : "");
  set("k-nodes", fmtInt(nodes));
  set("k-nodes-sub", `${fmtInt(open)} open` + (lv && has(lv.rate) && !done ? ` · ${lv.rate.toFixed(1)}/s` : ""));
  const frozenSec = st && has(st.bound_unchanged_seconds) ? st.bound_unchanged_seconds : (lv && has(lv.bound_since) ? t - lv.bound_since : null);
  set("k-frozen", has(frozenSec) ? fmtDur(frozenSec) : "—");
  set("k-frozen-sub", has(frozenSec) ? `since ${fmtClock(Math.max(0, (st && has(st.seconds) ? st.seconds : t) - frozenSec))}` : "");
  set("k-run", fmtDur(t));
  const alive = !!(S.state && S.state.processes && S.state.processes.some((p) => p.role === "jaddle"));
  set("k-run-sub", `${done ? done.status : alive ? "running" : "stopped"}` + (lv && lv.mtime ? ` · log ${ago(lv.mtime)}` : ""));
}

function updateRunButton(st) {
  const procs = (st && st.processes) || [];
  const alive = procs.some((p) => p.role === "jaddle");
  const presolving = procs.some((p) => p.role === "presolve");
  const starting = !!S.dir && S.starting === S.dir;
  $("run-jaddle").disabled = alive || presolving || starting;
  $("run-jaddle").title = presolving ? "Presolve worker is running in this run folder"
    : alive ? "Jaddle-GPU is running in this run folder"
    : starting ? "Starting Jaddle-GPU in this run folder…"
    : "Start Jaddle-GPU in this run folder (resume from the checkpoint: Steer › Jaddle-GPU)";
}

function renderState(st) {
  const exists = st.exists, hasStatus = exists && st.status;
  $("empty").hidden = !!hasStatus;
  $("empty-text").textContent = !exists ? "This folder does not exist yet. Start a solve with an agent and it will be created." :
    hasStatus ? "" : "No status.json here yet. Start Jaddle-GPU or let an agent orchestrate the solve.";
  $("kpis").hidden = $("bounds-card").hidden = !hasStatus && !(exists && st.logs.length);
  if (!exists) { updateRunButton(st); renderAgentForm(st); return; }
  const s = st.status || {}, alive = st.processes.some((p) => p.role === "jaddle");
  recordLiveFeeds(st);
  renderKpis();

  // alerts
  $("alerts").replaceChildren(...st.alerts.map((a) => el("div", { class: "alert " + a.level }, icon(a.level), el("span", { text: displayLabel(a.text) }))));

  renderTree(s);
  renderKpiPopups();
  if (!S.drag && S.series) drawCharts();
  renderPool(st);
  renderNodes(st);
  renderProcesses(st);
  renderInbox(st.inbox);
  // log selector
  const sel = $("log-select"), names = st.logs;
  if (sel.options.length !== names.length || [...sel.options].some((o, i) => o.value !== names[i])) {
    sel.replaceChildren(...names.map((n) => el("option", { value: n, text: n })));
    sel.value = S.log || names[0] || "";
  }
  $("j-resume").disabled = !st.checkpoint;
  $("j-resume").parentElement.title = st.checkpoint ? `checkpoint.npz, ${ago(st.checkpoint.t)}` : "no checkpoint.npz yet";
  renderSettingsSummary(st);
  if ($("switchboard").open) sbFooter();
  $("j-stop").disabled = !alive;
  updateRunButton(st);
  renderAgentForm(st);
}

function icon(level) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.innerHTML = level === "warn"
    ? '<path fill="currentColor" d="M8 1.5 15 14H1L8 1.5Zm-.8 4.5v4h1.6V6H7.2Zm0 5.2v1.6h1.6v-1.6H7.2Z"/>'
    : '<path fill="currentColor" d="M8 1a7 7 0 1 1 0 14A7 7 0 0 1 8 1Zm-.8 6v5h1.6V7H7.2Zm0-3v1.6h1.6V4H7.2Z"/>';
  return svg;
}

// Display names: "Jaddle" -> "Jaddle-GPU" and "Lean" -> "Jaddle-Simplex".
function solverDisplayName(name) {
  if (!name) return "—";
  const low = String(name).toLowerCase();
  if (low === "jaddle") return "Jaddle-GPU";
  if (low === "lean") return "Jaddle-Simplex";
  if (low === "twin") return "Jaddle-Twin";
  return name;
}

function displayLabel(text) {
  if (!text) return text;
  return String(text)
    .replace(/\bLean\s+tree\s+feed\b/gi, "Jaddle-Simplex feed")
    .replace(/\bTwin(\s+tree)?\s+feed\b/gi, "Jaddle-Twin feed")
    .replace(/\bLean\b/gi, "Jaddle-Simplex")
    .replace(/\bJaddle\b(?!-(?:GPU|Simplex|Twin)|\s+COGNITO)/g, "Jaddle-GPU");
}

// Who holds the bound in a progress row (``LogSeries.parse``): 0 Jaddle-GPU,
// "h" HiGHS (feed_highs; 1 in series parsed before SCIP), "s" SCIP (feed_scip),
// "n" Jaddle-Simplex (feed_lean), "w" Jaddle-Twin (feed_twin).
function boundHolderName(holder) {
  return holder === "s" ? "SCIP" : holder === "n" ? "Jaddle-Simplex" : holder === "w" ? "Jaddle-Twin" : holder ? "HiGHS" : "Jaddle-GPU";
}

const solverState = (b) => b.distrusted ? "ignored: " + b.distrusted : b.live ? (b.status || "running") : (b.status || "ended");

const FEED_META = [
  { key: "lean", solver: "Lean", label: "Jaddle-Simplex", shortLabel: "Simplex", color: "#0f9d74" },
  { key: "twin", solver: "Twin", label: "Jaddle-Twin", shortLabel: "Twin", color: "#b45f06" },
  { key: "highs", solver: "HiGHS", label: "HiGHS", shortLabel: "HiGHS", color: "#7b5cd6" },
  { key: "scip", solver: "SCIP", label: "SCIP", shortLabel: "SCIP", color: "#c2185b" },
];

function recordLiveFeeds(st) {
  const s = st && st.status;
  if (!s || !Array.isArray(s.solver_bounds) || !isFinite(s.seconds)) return;
  const t = s.seconds;
  for (const fm of FEED_META) {
    const row = s.solver_bounds.find((b) => b.solver === fm.solver);
    if (!row || row.bound === null || row.bound === undefined || !isFinite(row.bound)) continue;
    const arr = (S.liveFeeds[fm.key] ||= []);
    const prev = arr[arr.length - 1];
    if (!prev || prev[1] !== row.bound || t - prev[0] >= 15) arr.push([t, row.bound]);
  }
}

function overallRunState() {
  const st = S.state && S.state.status;
  const done = S.live && S.live.done;
  const alive = jaddleAlive();
  return (done && done.status) || (alive ? "running" : (st && (st.status || st.phase)) || "stopped");
}

// The Proven bound panel's drop-down: bound information and running state only (no gap).
function renderBoundPop() {
  const pop = $("bound-pop");
  if (pop.hidden) return;
  const st = S.state && S.state.status;
  const done = S.live && S.live.done;
  const rows = (st && st.solver_bounds) || [];
  if (!rows.length && !st) { pop.replaceChildren(el("div", { class: "muted small", text: "No per-solver bounds in status.json yet (restart the run on this Jaddle-GPU)." })); return; }
  const has = (x) => x !== null && x !== undefined && isFinite(x);
  const overallBound = done && has(done.bound) ? done.bound : (st && has(st.bound) ? st.bound : null);
  const holderRow = rows.find((b) => b.holds);
  const bodyRows = [
    el("tr", { class: "overall" },
      el("td", { text: "Overall" + (holderRow ? ` (${solverDisplayName(holderRow.solver)})` : "") }),
      el("td", { class: "num", text: has(overallBound) ? fmtNum(overallBound) : "—" }),
      el("td", { class: "muted", text: overallRunState() })),
    ...rows.map((b) => el("tr", { class: b.holds ? "holds" : "" },
      el("td", { text: solverDisplayName(b.solver) + (b.holds ? " ★" : "") }),
      el("td", { class: "num", text: has(b.bound) ? fmtNum(b.bound) : "—" }),
      el("td", { class: "muted", text: solverState(b) }))),
  ];
  pop.replaceChildren(el("table", { class: "tbl bound-tbl" },
    el("thead", {}, el("tr", {},
      el("th", { text: "Solver" }),
      el("th", { class: "num", text: "Bound" }),
      el("th", { text: "State" }))),
    el("tbody", {}, ...bodyRows)));
}

// The Gap panel's drop-down: current gap to each feed.
function renderGapPop() {
  const pop = $("gap-pop");
  if (pop.hidden) return;
  const st = S.state && S.state.status;
  const done = S.live && S.live.done;
  const rows = (st && st.solver_bounds) || [];
  if (!rows.length && !st) { pop.replaceChildren(el("div", { class: "muted small", text: "No per-solver data in status.json yet." })); return; }
  const has = (x) => x !== null && x !== undefined && isFinite(x);
  const inc = done && has(done.objective) ? done.objective : (st && has(st.objective) ? st.objective : null);
  const overallBound = done && has(done.bound) ? done.bound : (st && has(st.bound) ? st.bound : null);
  const gapFor = (b, g) => has(g) ? 100 * g : (has(inc) && has(b) ? 100 * Math.abs(inc - b) / Math.max(Math.abs(inc), 1e-9) : null);
  const overallGap = gapFor(overallBound, done ? null : (st ? st.gap : null));
  const holderRow = rows.find((b) => b.holds);
  const bodyRows = [
    el("tr", { class: "overall" },
      el("td", { text: "Overall" + (holderRow ? ` (${solverDisplayName(holderRow.solver)})` : "") }),
      el("td", { class: "num", text: has(overallGap) ? fmtPct(overallGap) : "—" }),
      el("td", { class: "muted", text: overallRunState() })),
    ...rows.map((b) => {
      const g = gapFor(b.bound, done ? null : b.gap);
      return el("tr", { class: b.holds ? "holds" : "" },
        el("td", { text: solverDisplayName(b.solver) + (b.holds ? " ★" : "") }),
        el("td", { class: "num", text: has(g) ? fmtPct(g) : "—" }),
        el("td", { class: "muted", text: solverState(b) }));
    }),
  ];
  pop.replaceChildren(el("table", { class: "tbl bound-tbl" },
    el("thead", {}, el("tr", {},
      el("th", { text: "Solver" }),
      el("th", { class: "num", text: "Gap" }),
      el("th", { text: "State" }))),
    el("tbody", {}, ...bodyRows)));
}

// The Nodes panel's drop-down: nodes processed for each running feed.
function renderNodesPop() {
  const pop = $("nodes-pop");
  if (pop.hidden) return;
  const st = S.state && S.state.status;
  const rows = (st && st.solver_bounds) || [];
  if (!rows.length && !st) { pop.replaceChildren(el("div", { class: "muted small", text: "No per-solver data in status.json yet." })); return; }
  const has = (x) => x !== null && x !== undefined && isFinite(x);
  const running = rows.filter((b) => b.live && b.solver !== "Lagrange");
  if (!running.length) {
    pop.replaceChildren(el("div", { class: "muted small", text: "No feeds currently running." }));
    return;
  }
  const bodyRows = running.map((b) => {
    const n = has(b.nodes) ? b.nodes : (b.solver === "Jaddle" && has(st && st.nodes) ? st.nodes : null);
    return el("tr", {},
      el("td", { text: solverDisplayName(b.solver) }),
      el("td", { class: "num", text: has(n) ? fmtInt(n) : "—" }),
      el("td", { class: "muted", text: solverState(b) }));
  });
  pop.replaceChildren(el("table", { class: "tbl bound-tbl" },
    el("thead", {}, el("tr", {},
      el("th", { text: "Feed" }),
      el("th", { class: "num", text: "Nodes" }),
      el("th", { text: "State" }))),
    el("tbody", {}, ...bodyRows)));
}

function fmtSci(x) {
  if (x === null || x === undefined || !isFinite(x)) return "—";
  if (x === 0) return "0";
  const a = Math.abs(x);
  if (a >= 1e-2 && a < 1e4) return (+x.toPrecision(3)).toString();
  return x.toExponential(1).replace("e+", "e");
}

function fmtBytes(n) {
  if (n === null || n === undefined || !isFinite(n)) return "";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

// The Run panel's drop-down: problem dimensions, variable/constraint types and entry ranges.
async function fetchProblemStats(key) {
  if (S.problemStatsLoading && S.problemStatsKey === key) return;
  S.problemStatsKey = key;
  S.problemStatsLoading = true;
  S.problemStatsErr = "";
  const params = {};
  if (S.dir) params.dir = S.dir;
  const m = ($("model-path") && $("model-path").value || "").trim();
  if (m) params.model = m;
  try {
    const data = await get("/api/problem_stats", params);
    if (S.problemStatsKey === key) {
      S.problemStats = data;
      S.problemStatsLoading = false;
      renderRunPop();
    }
  } catch (e) {
    if (S.problemStatsKey === key) {
      S.problemStats = null;
      S.problemStatsErr = e.message || String(e);
      S.problemStatsLoading = false;
      renderRunPop();
    }
  }
}

function renderRunPop() {
  const pop = $("run-pop");
  if (pop.hidden) return;
  const modelVal = ($("model-path") && $("model-path").value || "").trim();
  const stateModel = (S.state && S.state.model_path) || "";
  const key = `${S.dir}|${stateModel}|${modelVal}`;
  if (S.problemStatsKey !== key && !S.problemStatsLoading) {
    S.problemStats = null;
    S.problemStatsErr = "";
    pop.replaceChildren(el("div", { class: "muted small", text: "Loading problem statistics…" }));
    fetchProblemStats(key);
    return;
  }
  if (S.problemStatsLoading) {
    pop.replaceChildren(el("div", { class: "muted small", text: "Loading problem statistics…" }));
    return;
  }
  if (S.problemStatsErr) {
    pop.replaceChildren(el("div", { class: "muted small", text: S.problemStatsErr }));
    return;
  }
  const ps = S.problemStats;
  if (!ps || !ps.available) {
    pop.replaceChildren(el("div", { class: "muted small", text: (ps && ps.reason) || "No problem statistics available." }));
    return;
  }
  const ct = ps.col_types || {}, cb = ps.col_bounds || {}, rt = ps.row_types || {};
  const colParts = [
    ct.binary ? `${fmtInt(ct.binary)} bin` : null,
    ct.integer ? `${fmtInt(ct.integer)} int` : null,
    ct.continuous ? `${fmtInt(ct.continuous)} cont` : null,
    ct.semi ? `${fmtInt(ct.semi)} semi` : null,
  ].filter(Boolean).join(" · ");
  const rowParts = [
    rt.eq ? `${fmtInt(rt.eq)} =` : null,
    rt.ineq ? `${fmtInt(rt.ineq)} ≤/≥` : null,
    rt.ranged ? `${fmtInt(rt.ranged)} ranged` : null,
    rt.free ? `${fmtInt(rt.free)} free` : null,
  ].filter(Boolean).join(" · ");
  const bndParts = [
    cb.fixed ? `${fmtInt(cb.fixed)} fixed` : null,
    cb.boxed ? `${fmtInt(cb.boxed)} boxed` : null,
    cb.one_sided ? `${fmtInt(cb.one_sided)} 1-sided` : null,
    cb.free ? `${fmtInt(cb.free)} free` : null,
  ].filter(Boolean).join(" · ");
  const fmtDeg = (d) => d ? `${fmtInt(d.min)} / ${fmtNum(d.median, 1)} / ${fmtInt(d.max)}` : "—";
  const facts = [
    ["Columns", `${fmtInt(ps.n_cols)}` + (colParts ? ` (${colParts})` : "")],
    ["Rows", `${fmtInt(ps.n_rows)}` + (rowParts ? ` (${rowParts})` : "")],
    ["Nonzeros", `${fmtInt(ps.nnz)} (${fmtPct((ps.density || 0) * 100)})`],
    ["Row / col nnz", `${fmtDeg(ps.row_nnz)}  ·  ${fmtDeg(ps.col_nnz)}`],
    ["Col bounds", bndParts || "—"],
  ];
  if (ps.presolved && ps.original_cols != null && ps.original_rows != null) {
    facts.unshift(["Presolved from", `${fmtInt(ps.original_cols)} cols × ${fmtInt(ps.original_rows)} rows`]);
  }
  if (ps.offset) {
    facts.push(["Obj offset", fmtNum(ps.offset)]);
  }
  const rng = ps.ranges || {};
  const rangeRows = [
    ["Matrix |A|", rng.matrix],
    ["Objective |c|", rng.obj],
    ["RHS |b|", rng.rhs],
    ["Bounds |l, u|", rng.bounds],
  ].map(([label, r]) => {
    const bigRatio = r && r.ratio !== null && r.ratio >= 1e6;
    const countNote = label === "Objective |c|" && r && r.nnz != null ? ` (${fmtInt(r.nnz)})` : "";
    return el("tr", {},
      el("td", { text: label + countNote }),
      el("td", { class: "num", text: r ? fmtSci(r.min) : "—" }),
      el("td", { class: "num", text: r ? fmtSci(r.max) : "—" }),
      el("td", { class: "num" + (bigRatio ? " stats-warn" : ""), text: r && r.ratio !== null ? fmtSci(r.ratio) + "×" : "—" }));
  });
  const metaParts = [ps.sense, fmtBytes(ps.size_bytes), ps.presolved ? "presolved" : null].filter(Boolean).join(" · ");
  const titleText = ps.presolved && ps.original_name ? `${ps.original_name} (${ps.name})` : ps.name;
  pop.replaceChildren(
    el("div", { class: "stats-head" },
      el("span", { class: "stats-title", text: titleText, title: ps.path }),
      el("span", { class: "stats-meta", text: metaParts })),
    el("dl", { class: "stats-grid" }, ...facts.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: v })])),
    el("div", { class: "stats-sec", text: "Entry ranges (nonzero |·|)" }),
    el("table", { class: "tbl bound-tbl" },
      el("thead", {}, el("tr", {},
        el("th", { text: "Field" }),
        el("th", { class: "num", text: "Min" }),
        el("th", { class: "num", text: "Max" }),
        el("th", { class: "num", text: "Ratio" }))),
      el("tbody", {}, ...rangeRows)));
}

const KPI_POPS = [
  ["kpi-bound", "bound-pop", renderBoundPop],
  ["kpi-gap", "gap-pop", renderGapPop],
  ["kpi-nodes", "nodes-pop", renderNodesPop],
  ["kpi-run", "run-pop", renderRunPop],
];

function renderKpiPopups() {
  for (const [, , render] of KPI_POPS) render();
}

function closeKpiPopups(exceptPopId = null) {
  for (const [kpiId, popId] of KPI_POPS) {
    if (popId === exceptPopId) continue;
    $(popId).hidden = true;
    $(kpiId).setAttribute("aria-expanded", "false");
  }
}

function toggleKpiPopup(kpiId, popId, render) {
  return (e) => {
    if (e.type === "keydown" && e.key !== "Enter" && e.key !== " ") return;
    if (e.target.closest && e.target.closest("#" + popId)) return;  // clicks inside the table keep it open
    e.preventDefault();
    const pop = $(popId), opening = pop.hidden;
    closeKpiPopups(opening ? popId : null);
    pop.hidden = !opening;
    $(kpiId).setAttribute("aria-expanded", String(opening));
    if (opening) render();
  };
}

function renderTree(s) {
  $("tree-phase").textContent = [s.phase, s.status].filter(Boolean).join(" · ");
  const h = s.bound_holder || {}, iq = s.incumbent_queue || {}, nq = s.node_queue || {};
  const rows = [
    ["Bound holder", h.source ? [solverDisplayName(h.source),
      h.node && h.node.id != null ? `node ${h.node.id}` : null,
      h.node && h.node.depth != null ? `depth ${h.node.depth}` : null,
      h.node && h.node.pushes != null ? `pushes ${h.node.pushes}` : null,
      h.held_seconds ? `held ${fmtDur(h.held_seconds)}` : null].filter(Boolean).join(" · ") : "—"],
    ["Search bound", fmtNum(s.search_bound)],
    ["Parked", s.parked ? `yes (${fmtDur(s.parked_seconds)})` : "no"],
    ["Device wait share", s.time && s.time.device_wait_share != null ? fmtPct(s.time.device_wait_share * 100) : "—"],
    ["Incumbent queue", iq.received !== undefined ? `${iq.received} received · ${iq.accepted} accepted · ${iq.rejected} rejected` : "—"],
    ["Cut queue", s.cut_queue && s.cut_queue.received !== undefined ? `${s.cut_queue.received} received · ${s.cut_queue.accepted} accepted · ${s.cut_queue.rejected} rejected · ${s.cut_queue.cut_off_incumbent} cut off the incumbent` : "—"],
    ["Node queue", nq.published !== undefined ? `${nq.published} published · ${nq.applied} applied · ${nq.nodes_pruned} pruned · ${nq.stale} stale` : "—"],
    ["LNS library", (s.library_lns || []).length ? (() => {
      const arms = s.library_lns, calls = arms.reduce((a, r) => a + r.calls, 0), finds = arms.reduce((a, r) => a + r.finds, 0);
      const best = arms[0];
      return `${calls} jobs · ${finds} finds` + (best && best.finds ? ` · best: ${best.label} (${best.finds} finds)` : "");
    })() : "off"],
    ["Cut library", (s.cut_library || []).length ? (() => {
      const arms = s.cut_library, calls = arms.reduce((a, r) => a + r.calls, 0), finds = arms.reduce((a, r) => a + r.finds, 0);
      const best = arms[0];
      return `${calls} template rounds · ${finds} credited` + (best && best.finds ? ` · best: ${best.label}` : "");
    })() : "off"],
    ["Settings applied", (s.settings_applied || []).length ? (s.settings_applied || []).slice(-4).map((a) => `${a[1]}: ${a[2]}→${a[3]} @${fmtDur(+a[0])}`).join("; ") : "none"],
  ];
  $("tree-facts").replaceChildren(...rows.flatMap(([k, v]) => [el("dt", { text: k }), el("dd", { text: v })]));
  const t = s.time || {};
  bars($("time-loop"), t.tree_loop);
  bars($("time-within"), t.within);
}
function bars(host, obj) {
  if (!obj) { host.replaceChildren(el("div", { class: "muted small", text: "—" })); return; }
  const entries = Object.entries(obj).filter(([, v]) => typeof v === "number").sort((a, b) => b[1] - a[1]);
  const max = Math.max(1e-9, ...entries.map((e) => e[1]));
  host.replaceChildren(...entries.map(([k, v]) => el("div", { class: "bar-row" },
    el("span", { class: "bar-name", text: k.replace(/_/g, " ") }),
    el("div", { class: "bar-track" }, el("div", { class: "bar-fill", style: `width:${(100 * v / max).toFixed(1)}%` })),
    el("span", { class: "bar-val", text: fmtDur(v) }))));
}

function renderPool(st) {
  const legend = (S.series && S.series.legend) || {};
  $("pool-count").textContent = `${st.pool.count} points`;
  const head = el("tr", {}, el("th", { class: "num", text: "Objective" }), el("th", { text: "Source" }), el("th", { text: "Found" }), el("th", {}));
  const rows = st.pool.best.map((p, i) => el("tr", { class: i === 0 ? "best" : "" },
    el("td", { class: "num", text: fmtNum(p.objective) }),
    el("td", {}, el("span", { class: "src", text: p.source, title: displayLabel(legend[p.source]) || "external worker" })),
    el("td", { class: "muted", text: ago(p.t) }),
    el("td", { class: "act" }, el("button", { class: "btn", text: "Resend", title: "Copy to inbox/inc for the IncumbentQueue",
      onclick: () => post("/api/resend", { file: p.file }).then(() => { toast("Sent to the IncumbentQueue"); pollSoon(); }).catch((e) => toast(e.message, true)) }))));
  $("pool-table").replaceChildren(el("thead", {}, head), el("tbody", {}, ...rows));
}

function renderNodes(st) {
  $("nodes-count").textContent = `${fmtInt(st.nodes.count)} files${S.config && !S.config.numpy ? " · install numpy for bounds" : ""}`;
  const head = el("tr", {}, el("th", { text: "Node" }), el("th", { class: "num", text: "Bound" }), el("th", { class: "num", text: "Depth" }), el("th", { text: "Published" }), el("th", {}));
  const rows = st.nodes.recent.map((n) => el("tr", {},
    el("td", { text: n.id }), el("td", { class: "num", text: fmtNum(n.bound) }), el("td", { class: "num", text: n.depth ?? "—" }),
    el("td", { class: "muted", text: ago(n.t) }),
    el("td", { class: "act" }, el("button", { class: "btn", text: "Claim…", onclick: () => {
      showClaimForm(); $("claim-id").value = n.id; $("claim-bound").focus(); } }))));
  $("nodes-table").replaceChildren(el("thead", {}, head), el("tbody", {}, ...rows));
}

function renderProcesses(st) {
  const m = st.machine, g = m.gpu;
  const bits = [["Load", `${m.load[0].toFixed(1)} / ${m.cores} cores`],
                ["Memory", m.mem_total ? `${(m.mem_total - m.mem_available).toFixed(1)} / ${m.mem_total.toFixed(0)} GB` : "—"]];
  if (g) bits.push(["GPU", `${g.util ?? "?"}% · ${(g.mem_used / 1024).toFixed(1)} / ${(g.mem_total / 1024).toFixed(0)} GB`]);
  $("machine").replaceChildren(...bits.map(([k, v]) => el("span", {}, k + " ", el("b", { text: v }))));
  const head = el("tr", {}, el("th", { text: "Role" }), el("th", { class: "num", text: "PID" }), el("th", { class: "num", text: "CPU" }),
    el("th", { class: "num", text: "RSS" }), el("th", { class: "num", text: "Up" }), el("th", { text: "Command" }), el("th", {}));
  const rows = st.processes.map((p) => el("tr", {},
    el("td", {}, el("span", { class: "role " + p.role, text: p.role === "jaddle" ? "Jaddle COGNITO" : p.role })), el("td", { class: "num", text: p.pid }),
    el("td", { class: "num", text: p.cpu.toFixed(0) + "%" }), el("td", { class: "num", text: p.rss_gb.toFixed(1) + " GB" }),
    el("td", { class: "num", text: fmtDur(p.elapsed) }), el("td", { class: "args", text: p.args }),
    el("td", { class: "act" }, (p.role === "worker" || p.role === "presolve") ? el("button", { class: "btn btn-danger", text: "Stop", onclick: () => {
      if (confirm(`Send SIGTERM to ${p.pid}?\n${p.args.slice(0, 200)}`))
        post("/api/process/signal", { pid: p.pid, sig: "TERM" }).then(() => toast(`SIGTERM sent to ${p.pid}`)).catch((e) => toast(e.message, true)); } })
      : p.role === "jaddle" ? el("button", { class: "btn btn-danger", text: "Kill", title: "SIGKILL: ends Jaddle COGNITO at once, without a checkpoint", onclick: () => {
      if (confirm(`Kill Jaddle COGNITO (pid ${p.pid}) with SIGKILL?\nIt stops at once and writes no checkpoint or result; work since the last checkpoint is lost. Stop (SIGINT) in Steer › Jaddle-GPU shuts it down cleanly.`))
        post("/api/process/signal", { pid: p.pid, sig: "KILL" }).then(() => { toast(`Jaddle COGNITO (pid ${p.pid}) killed`); setTimeout(pollState, 800); }).catch((e) => toast(e.message, true)); } }) : null)));
  $("proc-table").replaceChildren(el("thead", {}, head), el("tbody", {}, ...(rows.length ? rows : [el("tr", {}, el("td", { colspan: 7, class: "muted", text: "No processes are working on this run." }))])));
}

function renderInbox(inbox) {
  const p = inbox.pending, items = [];
  const cuts = p.cuts || 0, waiting = p.inc + p.set + p.claims + cuts;
  if (waiting) items.push(el("li", {}, el("span", { class: "k", text: "pending" }), el("span", { class: "v", text: `${p.inc} incumbents · ${p.set} settings · ${p.claims} claims · ${cuts} cut files waiting for the bridge` })));
  for (const r of inbox.recent) {
    const kind = r.name.endsWith(".npy") ? "incumbent" : r.name.includes("_cuts") || Array.isArray(r.body) ? "cuts" : r.body && "id" in r.body ? "claim" : "setting";
    items.push(el("li", {}, el("span", { class: "k", text: kind }),
      el("span", { class: "v", text: r.body ? JSON.stringify(r.body) : r.name, title: r.name }), el("span", { class: "t", text: ago(r.t) })));
  }
  $("inbox-list").replaceChildren(...(items.length ? items : [el("li", { class: "muted", text: "Nothing yet." })]));
}

// ---------- charts ----------
// Three charts share one time axis: bounds, gap (log) and nodes. Zoom with Alt+wheel (time
// around the cursor; Alt+Shift+wheel zooms the bounds value axis; a plain wheel scrolls the page), drag a box on the bounds chart
// to zoom into it, drag on the gap or nodes chart to pick a time span, Shift+drag (or Alt+drag) to pan,
// double-click or "Reset zoom" to see everything again. While zoomed out the view follows the run.
async function pollSeries() {
  if (!S.dir) return;
  try { S.series = await get("/api/series", { dir: S.dir, log: S.log }); if (!S.drag) drawCharts(); } catch { /* shown by pollState */ }
}

const NS = "http://www.w3.org/2000/svg";
const svgEl = (tag, attrs = {}) => { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || Math.abs(hi) || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || 10 * mag;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toPrecision(12)); return out;
}
function timeTicks(t0, t1, n = 7) {
  const steps = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 28800, 86400];
  const step = steps.find((s) => (t1 - t0) / s <= n) || 86400; const out = [];
  for (let v = Math.ceil(t0 / step) * step; v <= t1 + 1e-9; v += step) out.push(+v.toPrecision(12)); return out;
}
const fmtTick = (s) => (s % 1 ? s.toFixed(1) + "s" : fmtClock(s));
const M = { l: 92, r: 96, t: 10, b: 22 };  // l is set per draw to fit the value labels
const EV_COLORS = ["#e8730c", "#0f9d74", "#c2185b", "#7b5cd6", "#2a8fbd", "#9a6b00", "#d94e3a", "#4a7f2c"];
const evColor = (src) => { const keys = Object.keys((S.series && S.series.legend) || {}).sort();
  let i = keys.indexOf(src); if (i < 0) i = [...src].reduce((a, c) => a + c.charCodeAt(0), 0); return EV_COLORS[i % EV_COLORS.length]; };
S.view = null;   // {t0, t1, y0, y1}: null fields follow the data
S.hide = new Set();

function activeFeedSeries(sr, tEnd) {
  const feeds = (sr && sr.feeds) || {};
  const newestLog = S.state && S.state.logs && S.state.logs[0];
  const isNewest = !S.log || !newestLog || S.log === newestLog;
  const sb = (S.state && S.state.status && S.state.status.solver_bounds) || [];
  const out = [];
  for (const fm of FEED_META) {
    let pts = Array.isArray(feeds[fm.key]) && feeds[fm.key].length ? feeds[fm.key]
      : (isNewest && Array.isArray(S.liveFeeds[fm.key]) ? S.liveFeeds[fm.key] : []);
    const row = isNewest ? sb.find((b) => b.solver === fm.solver) : null;
    const liveBound = row && row.bound !== null && row.bound !== undefined && isFinite(row.bound) ? row.bound : null;
    if (!pts.length && liveBound !== null) {
      pts = [[0, liveBound], [tEnd, liveBound]];
    } else if (pts.length && row && row.live && pts[pts.length - 1][0] < tEnd) {
      pts = [...pts, [tEnd, liveBound !== null ? liveBound : pts[pts.length - 1][1]]];
    }
    if (pts.length) out.push({ ...fm, points: pts });
  }
  return out;
}

function feedVisible(pts, t0, t1) {
  if (!pts.length || pts[0][0] > t1) return [];
  let i0 = pts.findIndex((p) => p[0] >= t0); if (i0 < 0) i0 = pts.length - 1; i0 = Math.max(0, i0 - 1);
  let i1 = pts.findIndex((p) => p[0] > t1); if (i1 < 0) i1 = pts.length - 1;
  return pts.slice(i0, i1 + 1);
}

function bestBoundSeries(pts, feeds, flip) {
  const sources = [{ label: "Jaddle-GPU", pts: pts.map((p) => [p[0], p[1]]) }];
  for (const f of feeds) sources.push({ label: f.label, pts: f.points });
  const tSet = new Set();
  for (const s of sources) for (const p of s.pts) tSet.add(p[0]);
  const ts = [...tSet].sort((a, b) => a - b);
  const idx = sources.map(() => -1);
  const cur = sources.map(() => null);
  const out = [];
  for (let ti = 0; ti < ts.length; ti++) {
    const t = ts[ti];
    for (let k = 0; k < sources.length; k++) {
      const sp = sources[k].pts;
      while (idx[k] + 1 < sp.length && sp[idx[k] + 1][0] <= t) {
        idx[k]++;
        cur[k] = sp[idx[k]][1];
      }
    }
    let best = null, holder = null;
    for (let k = 0; k < sources.length; k++) {
      const q = cur[k];
      if (q === null || q === undefined || !isFinite(q)) continue;
      if (best === null || (flip ? q < best : q > best)) {
        best = q;
        holder = sources[k].label;
      }
    }
    const prev = out[out.length - 1];
    if (!prev || prev[1] !== best || prev[2] !== holder || ti === ts.length - 1) {
      out.push([t, best, holder]);
    }
  }
  return out;
}

function drawCharts() {
  const sr = S.series, svgB = $("chart-bounds"), svgG = $("chart-gap"), svgN = $("chart-nodes");
  for (const s of [svgB, svgG, svgN]) s.replaceChildren();
  const pts = (sr && sr.points) || [];
  renderSeriesTable(pts);
  $("zoom-reset").hidden = !S.view;
  const W = svgB.clientWidth || 800, H = svgB.clientHeight || 300, HG = svgG.clientHeight || 120, HN = svgN.clientHeight || 120;
  if (pts.length < 2) {
    svgB.append(svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "empty-text" }));
    svgB.lastChild.textContent = sr && sr.log ? "Waiting for progress rows in the log…" : "No jaddle_run*.log in this folder yet.";
    $("chart-stats").replaceChildren();
    $("feed-legend").hidden = true;
    return;
  }
  const tEnd = Math.max(pts[pts.length - 1][0], 1);
  const v = S.view || {};
  const t0 = v.t0 ?? 0, t1 = v.t1 ?? tEnd;
  const flip = S.state && S.state.minimise === false;
  // rows in view, plus the one before (step lines carry it in) and after
  let i0 = pts.findIndex((p) => p[0] >= t0); if (i0 < 0) i0 = pts.length - 1; i0 = Math.max(0, i0 - 1);
  let i1 = pts.findIndex((p) => p[0] > t1); if (i1 < 0) i1 = pts.length - 1;
  const vis = pts.slice(i0, i1 + 1);
  const last = pts[pts.length - 1];
  const allFeeds = activeFeedSeries(sr, tEnd);
  const feedList = S.allFeeds ? allFeeds.map((f) => ({ ...f, vis: feedVisible(f.points, t0, t1) })) : [];
  const bestPts = bestBoundSeries(pts, allFeeds, flip);
  const bestVis = feedVisible(bestPts, t0, t1);
  const bestLast = bestPts.length ? bestPts[bestPts.length - 1] : null;

  const fl = $("feed-legend");
  fl.hidden = !S.allFeeds;
  if (S.allFeeds) {
    const items = [
      el("span", { class: "fl-item" }, el("i", { class: "line-key key-bound" }), "Jaddle-GPU"),
      ...feedList.map((f) => el("span", { class: "fl-item" }, el("i", { class: "line-key", style: `background:${f.color}` }), f.label)),
    ];
    if (!feedList.length) items.push(el("span", { class: "muted", text: "no external feed bounds recorded yet" }));
    fl.replaceChildren(...items);
  }

  // ---- bounds: y fits what is in view (each series that is shown), unless the user zoomed it
  let lo, hi, clipped = 0;
  if (v.y0 != null) { lo = v.y0; hi = v.y1; } else {
    const vals = [];
    if (!S.hide.has("inc")) for (const p of vis) if (p[2] !== null) vals.push(p[2]);
    if (S.allFeeds) {
      if (!S.hide.has("bound")) for (const p of vis) if (p[1] !== null) vals.push(p[1]);
      for (const f of feedList) for (const p of f.vis) if (p[1] !== null) vals.push(p[1]);
    } else if (!S.hide.has("bound")) {
      for (const p of bestVis) if (p[1] !== null) vals.push(p[1]);
    }
    if (!vals.length) {
      for (const p of bestVis) if (p[1] !== null) vals.push(p[1]);
      for (const p of vis) if (p[2] !== null) vals.push(p[2]);
    }
    // keep early outliers (a first incumbent miles off) from flattening the rest: fit values
    // within 30 widths of the latest gap of it, and flag what lies beyond
    const refB = bestVis.length && bestVis[bestVis.length - 1][1] !== null ? bestVis[bestVis.length - 1][1] : vis[vis.length - 1][1];
    const li = vis[vis.length - 1][2];
    if (refB !== null && li !== null) {
      const w = Math.max(Math.abs(li - refB), Math.abs(li) * 1e-4, 1e-6);
      const near = vals.filter((q) => q >= Math.min(refB, li) - 30 * w && q <= Math.max(refB, li) + 30 * w);
      if (near.length < vals.length && near.length > 0) { clipped = vals.length - near.length; vals.length = 0; vals.push(...near); }
    }
    if (vals.length) {
      lo = Math.min(...vals); hi = Math.max(...vals);
      const pad = (hi - lo) * 0.06 || Math.abs(hi) * 1e-6 || 1; lo -= pad; hi += pad;
    } else { lo = 0; hi = 1; }
  }
  // the plot starts just right of its widest value label
  const yTicks = niceTicks(lo, hi, 6);
  M.l = Math.max(36, 10 + 6.6 * Math.max(...yTicks.map((q) => fmtNum(q, 5).length)));
  const pw = W - M.l - M.r;
  const x = (t) => M.l + pw * (t - t0) / (t1 - t0);
  const tAt = (px) => t0 + (px - M.l) / pw * (t1 - t0);
  const ph = H - M.t - M.b;
  const y = (q) => M.t + ph * (1 - (q - lo) / (hi - lo));
  const yAt = (py) => lo + (1 - (py - M.t) / ph) * (hi - lo);

  const defs = svgEl("defs");
  for (const [id, h] of [["clipB", H], ["clipG", HG], ["clipN", HN]]) {
    const c = svgEl("clipPath", { id }); c.append(svgEl("rect", { x: M.l, y: M.t - 1, width: pw, height: h - M.t - M.b + 2 })); defs.append(c);
  }
  const grad = svgEl("linearGradient", { id: "gapFill", gradientUnits: "userSpaceOnUse", x1: 0, x2: 0,
                                         y1: flip ? H - M.b : M.t, y2: flip ? M.t : H - M.b });
  grad.append(svgEl("stop", { offset: "0", "stop-color": "#e8730c", "stop-opacity": "0.14" }), svgEl("stop", { offset: "1", "stop-color": "#1f63d6", "stop-opacity": "0.14" }));
  defs.append(grad); svgB.append(defs);

  const xt = timeTicks(t0, t1);
  axes(svgB, yTicks, y, W, H, (q) => fmtNum(q, 5), xt, x);
  const plot = svgEl("g", { "clip-path": "url(#clipB)" }); svgB.append(plot);
  if (!S.hide.has("gap") && bestPts.length) {
    const bts = [...new Set([...vis.map((p) => p[0]), ...bestVis.map((p) => p[0])])].sort((a, b) => a - b);
    let band = "";
    for (let i = 0; i < bts.length - 1; i++) {
      const ta = bts[i], tb = bts[i + 1];
      const up = pts[rowAt(pts, ta)], bp = bestPts[rowAt(bestPts, ta)];
      const u = up && up[0] <= ta ? up[2] : null;
      const b = bp && bp[0] <= ta ? bp[1] : null;
      if (b === null || u === null) continue;
      const xa = x(ta), xb = x(tb);
      band += `M${xa},${y(u)}H${xb}V${y(b)}H${xa}Z`;
    }
    plot.append(svgEl("path", { d: band, fill: "url(#gapFill)" }));
  }
  if (S.allFeeds) {
    if (!S.hide.has("bound")) plot.append(svgEl("path", { d: stepPath(vis, 1, x, y), class: "s-bound" }));
    for (const f of feedList) {
      plot.append(svgEl("path", { d: stepPath(f.vis, 1, x, y), class: "s-feed", stroke: f.color }));
    }
  } else if (!S.hide.has("bound")) {
    plot.append(svgEl("path", { d: stepPath(bestVis, 1, x, y), class: "s-bound" }));
  }
  if (!S.hide.has("inc")) plot.append(svgEl("path", { d: stepPath(vis, 2, x, y), class: "s-inc" }));
  if (!S.hide.has("ev")) for (const [t, src, q] of sr.events) {
    if (t < t0 || t > t1) continue;
    const c = svgEl("circle", { cx: x(t), cy: y(q), r: 4.5, class: "ev", fill: evColor(src) });
    const title = svgEl("title"); title.textContent = `${fmtNum(q)} · ${displayLabel(sr.legend[src] || src)} · ${fmtClock(t)}`; c.append(title); plot.append(c);
  }
  // current values, labelled at the right edge
  const labels = [];
  if (!S.hide.has("inc")) labels.push({ q: last[2], cls: "inc", label: "inc", color: null });
  if (S.allFeeds) {
    if (!S.hide.has("bound")) labels.push({ q: last[1], cls: "bound", label: "GPU", color: null });
    for (const f of feedList) {
      const flast = f.points[f.points.length - 1];
      if (flast) labels.push({ q: flast[1], cls: "feed", label: f.shortLabel, color: f.color });
    }
  } else if (!S.hide.has("bound") && bestLast) {
    labels.push({ q: bestLast[1], cls: "bound", label: "bnd", color: null });
  }
  const inView = labels.filter((l) => l.q !== null && l.q >= lo && l.q <= hi);
  for (const l of inView) {
    const attrs = { x1: M.l, x2: W - M.r, y1: y(l.q), y2: y(l.q), class: "ref " + l.cls };
    if (l.color) attrs.stroke = l.color;
    svgB.append(svgEl("line", attrs));
  }
  // Space right-edge labels vertically so none overlap.
  const placed = inView.map((l) => ({ ...l, py: y(l.q) })).sort((a, b) => a.py - b.py);
  for (let i = 1; i < placed.length; i++) {
    if (placed[i].py - placed[i - 1].py < 13) placed[i].py = placed[i - 1].py + 13;
  }
  for (const l of placed) {
    const attrs = { x: W - M.r + 6, y: l.py + 4, class: "ref-label " + l.cls };
    if (l.color) attrs.fill = l.color;
    const t = svgEl("text", attrs); t.textContent = l.label + " " + fmtNum(l.q, 6); svgB.append(t);
  }
  if (clipped) {
    const t = svgEl("text", { x: M.l + 6, y: M.t + 12, class: "clip-note" });
    t.textContent = `${clipped} value${clipped > 1 ? "s" : ""} off scale · Alt+Shift+wheel to zoom out`; svgB.append(t);
  }

  // ---- gap, log scale
  const gaps = vis.map((p) => p[3]).filter((g) => g !== null && g > 0);
  if (gaps.length) {
    const glo = Math.log10(Math.min(...gaps)) - 0.1, ghi = Math.log10(Math.max(...gaps)) + 0.1;
    const yg = (g) => M.t + (HG - M.t - M.b) * (1 - (Math.log10(g) - glo) / (ghi - glo || 1));
    const decades = []; for (let d = Math.ceil(glo); d <= Math.floor(ghi); d++) decades.push(d);
    const ticks = decades.length >= 2 ? decades.map((d) => 10 ** d) : [10 ** glo * 1.1, 10 ** ((glo + ghi) / 2), 10 ** ghi / 1.1];
    axes(svgG, ticks, yg, W, HG, (g) => (g >= 1 ? g.toFixed(0) : g.toPrecision(1)) + "%", xt, x);
    const g = svgEl("g", { "clip-path": "url(#clipG)" }); svgG.append(g);
    g.append(svgEl("path", { d: stepPath(vis.map((p) => [p[0], p[3] > 0 ? p[3] : null]), 1, x, yg), class: "s-gap" }));
    const lg = last[3]; if (lg > 0 && Math.log10(lg) >= glo && Math.log10(lg) <= ghi) {
      const t = svgEl("text", { x: W - M.r + 6, y: yg(lg) + 4, class: "ref-label gap" }); t.textContent = fmtPct(lg); svgG.append(t); }
  }

  // ---- nodes (explored) and open nodes, on their own scales
  const nmax = Math.max(1, ...vis.map((p) => p[4] || 0)), omax = Math.max(1, ...vis.map((p) => p[5] || 0));
  const nmin = Math.min(...vis.map((p) => p[4] || 0));
  const hn = HN - M.t - M.b;
  const yn = (q) => M.t + hn * (1 - (q - nmin) / (nmax - nmin || 1));
  const yo = (q) => M.t + hn * (1 - q / omax);
  axes(svgN, niceTicks(nmin, nmax, 3).filter(Number.isInteger), yn, W, HN, (q) => compact(q), xt, x);
  for (const q of niceTicks(0, omax, 3).filter(Number.isInteger)) { const t = svgEl("text", { x: W - M.r + 6, y: yo(q) + 4, class: "axis-r" }); t.textContent = compact(q); svgN.append(t); }
  const gN = svgEl("g", { "clip-path": "url(#clipN)" }); svgN.append(gN);
  gN.append(svgEl("path", { d: linePath(vis, 5, x, yo), class: "s-open" }));
  gN.append(svgEl("path", { d: linePath(vis, 4, x, yn), class: "s-nodes" }));

  renderStats(pts, vis, t0, t1);

  // ---- interaction layer, shared by all three charts
  for (const [svg, h, box] of [[svgB, H, true], [svgG, HG, false], [svgN, HN, false]]) {
    const line = svgEl("line", { class: "cross", y1: M.t, y2: h - M.b, visibility: "hidden" }); svg.append(line);
    const sel = svgEl("rect", { class: "sel", visibility: "hidden" }); svg.append(sel);
    const hit = svgEl("rect", { x: M.l, y: 0, width: pw, height: h, fill: "transparent", class: "hit" }); svg.append(hit);
    const local = (e) => { const r = svg.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    hit.addEventListener("pointermove", (e) => { if (!S.drag) hover(e, svg, pts, x, tAt, W, (py) => (box ? yAt(py) : null), feedList, bestPts); });
    hit.addEventListener("pointerleave", () => { if (S.drag) return; $("tooltip").hidden = true; document.querySelectorAll(".cross").forEach((c) => c.setAttribute("visibility", "hidden")); });
    hit.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      const [sx, sy] = local(e), pan = e.altKey || e.shiftKey, yz = v.y0 != null;
      S.drag = { svg }; $("tooltip").hidden = true;
      const move = (ev) => {
        const [px, py] = local(ev);
        if (pan) {
          const dt = (sx - px) / pw * (t1 - t0), dy = box && yz ? (py - sy) / ph * (hi - lo) : 0;
          let a = t0 + dt, b = t1 + dt; if (a < 0) { b -= a; a = 0; } if (b > tEnd) { a -= b - tEnd; b = tEnd; }
          S.view = { t0: Math.max(0, a), t1: b, y0: yz ? lo + dy : null, y1: yz ? hi + dy : null };
          drawCharts(); return;
        }
        const r = svg.querySelector(".sel");
        const xa = Math.max(M.l, Math.min(sx, px)), xb = Math.min(W - M.r, Math.max(sx, px));
        const ya = box ? Math.max(M.t, Math.min(sy, py)) : M.t, yb = box ? Math.min(h - M.b, Math.max(sy, py)) : h - M.b;
        Object.entries({ x: xa, y: ya, width: xb - xa, height: yb - ya, visibility: "visible" }).forEach(([k, q]) => r.setAttribute(k, q));
      };
      const up = (ev) => {
        window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
        S.drag = null;
        const [px, py] = local(ev);
        if (pan || Math.abs(px - sx) < 5) { drawCharts(); return; }   // a pan, or a click
        const ta = tAt(Math.max(M.l, Math.min(sx, px))), tb = tAt(Math.min(W - M.r, Math.max(sx, px)));
        const nv = { t0: ta, t1: tb, y0: null, y1: null };
        if (box && Math.abs(py - sy) >= 5) { nv.y0 = yAt(Math.min(h - M.b, Math.max(sy, py))); nv.y1 = yAt(Math.max(M.t, Math.min(sy, py))); }
        setView(nv);
      };
      window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
    });
    hit.addEventListener("dblclick", () => setView(null));
    hit.addEventListener("wheel", (e) => {
      if (!e.altKey) return;   // a plain wheel scrolls the page; Alt+wheel zooms
      e.preventDefault();
      // Shift turns some wheels sideways (deltaX), so read whichever moved
      const [px, py] = local(e), f = Math.exp(Math.sign(e.deltaY || e.deltaX) * 0.18);
      if (box && e.shiftKey) {   // value axis
        const c = yAt(py); setView({ t0: v.t0 ?? null, t1: v.t1 ?? null, y0: c - (c - lo) * f, y1: c + (hi - c) * f });
      } else {
        const c = tAt(px); let a = c - (c - t0) * f, b = c + (t1 - c) * f;
        if (b - a >= tEnd) { a = 0; b = tEnd; }
        a = Math.max(0, a); b = Math.min(tEnd, b); if (b - a < 0.05) return;
        setView({ t0: a, t1: b, y0: v.y0 ?? null, y1: v.y1 ?? null });
      }
    }, { passive: false });
  }
}
function setView(nv) {
  if (nv) { const tEnd = S.series.points[S.series.points.length - 1][0];
    if ((nv.t0 == null || nv.t0 <= 0) && (nv.t1 == null || nv.t1 >= tEnd) && nv.y0 == null) nv = null; }
  if (nv && nv.t0 == null) { nv.t0 = 0; }
  if (nv && nv.t1 == null) { nv.t1 = S.series.points[S.series.points.length - 1][0]; }
  S.view = nv; drawCharts();
}
const compact = (q) => (q >= 1e6 ? (q / 1e6).toPrecision(3) + "M" : q >= 1e3 ? (q / 1e3).toPrecision(3) + "k" : String(Math.round(q)));
function stepPath(pts, k, x, y) {
  let d = "", open = false;
  for (const p of pts) {
    const q = p[k];
    if (q === null) { open = false; continue; }
    const px = x(p[0]), py = y(q);
    if (!open) { d += `M${px},${py}`; open = true; } else d += `H${px}V${py}`;
  }
  return d;
}
function linePath(pts, k, x, y) {
  let d = ""; for (const p of pts) if (p[k] !== null && p[k] !== undefined) d += (d ? "L" : "M") + x(p[0]) + "," + y(p[k]); return d;
}
function axes(svg, yt, y, W, H, fy, xt, x) {
  const grid = svgEl("g", { class: "grid" }), ax = svgEl("g", { class: "axis" });
  for (const q of yt) {
    const py = y(q); if (py < M.t - 1 || py > H - M.b + 1) continue;
    grid.append(svgEl("line", { x1: M.l, x2: W - M.r, y1: py, y2: py }));
    const t = svgEl("text", { x: M.l - 8, y: py + 4, "text-anchor": "end" }); t.textContent = fy(q); ax.append(t);
  }
  for (const q of xt) { const px = x(q); if (px < M.l - 1 || px > W - M.r + 1) continue;
    grid.append(svgEl("line", { x1: px, x2: px, y1: M.t, y2: H - M.b, class: "vgrid" }));
    const t = svgEl("text", { x: px, y: H - 4, "text-anchor": "middle" }); t.textContent = fmtTick(q); ax.append(t); }
  svg.append(grid, ax);
}
function rowAt(pts, t) {
  let lo = 0, hi = pts.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (pts[mid][0] <= t) lo = mid; else hi = mid - 1; }
  return lo;
}
function hover(e, svg, pts, x, tAt, W, valueAt, feedList = [], bestPts = []) {
  const rect = svg.getBoundingClientRect(), px0 = e.clientX - rect.left;
  const t = tAt(px0), i = rowAt(pts, t), p = pts[i], px = x(p[0]);
  document.querySelectorAll(".cross").forEach((c) => { c.setAttribute("x1", px); c.setAttribute("x2", px); c.setAttribute("visibility", "visible"); });
  // node rate over ~10 s before this row
  let j = i; while (j > 0 && p[0] - pts[j][0] < 10) j--;
  const rate = p[0] > pts[j][0] ? (p[4] - pts[j][4]) / (p[0] - pts[j][0]) : null;
  const evs = (S.series.events || []).filter((ev) => ev[0] <= p[0]);
  const lastEv = evs[evs.length - 1];
  const tip = $("tooltip"), wrap = $("chart-wrap").getBoundingClientRect();
  const row = (cls, value, label, color) => el("div", { class: "tt-row" },
    cls ? el("i", { class: "line-key " + cls }) : color ? el("i", { class: "dot", style: `background:${color}` }) : el("i", { class: "line-key blank" }),
    el("b", { text: value }), el("span", { text: label }));
  const feedRows = feedList.map((f) => {
    if (!f.points.length || f.points[0][0] > p[0]) return null;
    const fp = f.points[rowAt(f.points, p[0])];
    return el("div", { class: "tt-row" },
      el("i", { class: "line-key", style: `background:${f.color}` }),
      el("b", { text: fmtNum(fp[1]) }), el("span", { text: `${f.label} bound` }));
  });
  const bp = bestPts.length && bestPts[0][0] <= p[0] ? bestPts[rowAt(bestPts, p[0])] : null;
  const bestBound = bp ? bp[1] : p[1];
  const bestHolder = bp && bp[2] ? bp[2] : (p[6] ? boundHolderName(p[6]) : null);
  const shownBound = S.allFeeds ? p[1] : bestBound;
  const absGap = bestBound !== null && p[2] !== null ? Math.abs(p[2] - bestBound) : null;
  const relGap = absGap !== null ? 100 * absGap / Math.max(Math.abs(p[2]), 1e-9) : p[3];
  const q = valueAt(e.clientY - rect.top);
  tip.replaceChildren(el("div", { class: "tt-time", text: fmtClock(p[0]) + " into the run" }),
    row("key-inc", fmtNum(p[2]), "incumbent"),
    row("key-bound", fmtNum(shownBound), S.allFeeds ? "Jaddle-GPU bound" : (bestHolder ? `bound (from ${bestHolder})` : "bound")),
    ...feedRows,
    row(null, fmtPct(relGap), "gap"), row(null, fmtNum(absGap, 4), "absolute gap"),
    row(null, `${fmtInt(p[4])} / ${fmtInt(p[5])}`, "nodes / open"),
    row(null, rate === null ? "—" : fmtInt(rate) + "/s", "node rate"),
    lastEv ? row(null, fmtDur(p[0] - lastEv[0]), `since incumbent (${displayLabel(S.series.legend[lastEv[1]] || lastEv[1])})`, evColor(lastEv[1])) : null,
    q !== null ? el("div", { class: "tt-cursor", text: "cursor " + fmtNum(q, 6) }) : null);
  tip.hidden = false;
  const left = e.clientX - wrap.left + 16;
  tip.style.left = (left + 240 > wrap.width ? left - 270 : left) + "px";
  tip.style.top = Math.max(0, e.clientY - wrap.top - 40) + "px";
}
function renderStats(pts, vis, t0, t1) {
  // what changed across the time in view
  const a = pts[rowAt(pts, t0)], b = pts[rowAt(pts, t1)], sr = S.series;
  const evs = sr.events.filter((ev) => ev[0] >= t0 && ev[0] <= t1);
  const bySrc = {}; for (const ev of evs) bySrc[ev[1]] = (bySrc[ev[1]] || 0) + 1;
  const dt = b[0] - a[0];
  const stat = (label, value) => el("span", { class: "stat" }, el("span", { class: "muted", text: label }), el("b", { text: value }));
  const move = (k) => (a[k] !== null && b[k] !== null ? fmtNum(b[k] - a[k], 4) : "—");
  const kids = [
    stat("View", `${fmtClock(t0)} – ${fmtClock(t1)}`),
    stat("Bound moved", move(1)), stat("Incumbent moved", move(2)),
    stat("Gap", `${fmtPct(a[3])} → ${fmtPct(b[3])}`),
    stat("Nodes", dt > 0 ? `${fmtInt(b[4] - a[4])} (${fmtInt((b[4] - a[4]) / dt)}/s)` : fmtInt(b[4] - a[4])),
    stat("Incumbents", String(evs.length)),
  ];
  for (const [src, n] of Object.entries(bySrc).sort((p, q) => q[1] - p[1]))
    kids.push(el("span", { class: "stat stat-src" }, el("i", { class: "dot", style: `background:${evColor(src)}` }), el("span", { text: `${displayLabel(sr.legend[src] || src)} ×${n}` })));
  $("chart-stats").replaceChildren(...kids);
}
function renderSeriesTable(pts) {
  const host = $("series-table"); if (host.hidden) return;
  const head = el("tr", {}, ...["Time", "Incumbent", "Bound", "Gap"].map((h, i) => el("th", { class: i ? "num" : "", text: h })));
  const rows = pts.slice(-300).reverse().map((p) => el("tr", {}, el("td", { text: fmtClock(p[0]) }), el("td", { class: "num", text: fmtNum(p[2]) }),
    el("td", { class: "num", text: fmtNum(p[1]) }), el("td", { class: "num", text: fmtPct(p[3]) })));
  host.replaceChildren(el("table", { class: "tbl" }, el("thead", {}, head), el("tbody", {}, ...rows)));
}

// ---------- log ----------
async function pollLog() {
  if (!S.dir || !$("log-follow").checked) return;
  try {
    const r = await get("/api/logtail", { dir: S.dir, log: S.log });
    const pre = $("log"), atEnd = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 30;
    pre.textContent = r.lines.join("\n"); $("log-name").textContent = r.log || "";
    if (atEnd) pre.scrollTop = pre.scrollHeight;
  } catch { /* ignore */ }
}

// The HiGHS, SCIP and Lean feeds' own logs (``highs_run<n>.log``, ``scip_run<n>.log``,
// ``lean_run<n>.log``) for the selected run; each panel shows only when its file exists.
async function pollFeedLogs() {
  if (!S.dir) return;
  await Promise.allSettled(["highs", "scip", "lean"].map(async (solver) => {
    if (!$(`${solver}-log-follow`).checked) return;
    const r = await get("/api/feedlog", { dir: S.dir, log: S.log, solver });
    const card = $(`${solver}-log-card`), pre = $(`${solver}-log`);
    card.hidden = !r.lines;
    if (!r.lines) return;
    const atEnd = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 30;
    pre.textContent = r.lines.join("\n"); $(`${solver}-log-name`).textContent = r.log || "";
    if (atEnd) pre.scrollTop = pre.scrollHeight;
  }));
}

// ---------- steering ----------
// Cuts typed in the Cuts panel: JSON rows, or one "a x3 - b x7 <= c" line per cut
// ("lo <= terms <= up" bounds both sides; "=" both at once). Throws on a line it can't read.
function parseCuts(text) {
  text = text.trim();
  if (!text) return [];
  if (text[0] === "[" || text[0] === "{") { const j = JSON.parse(text); return Array.isArray(j) ? j : [j]; }
  const num = (s, line) => { const v = Number(s); if (s === "" || !Number.isFinite(v)) throw new Error(`not a number: "${s}" in "${line}"`); return v; };
  return text.split("\n").map((l) => l.trim()).filter((l) => l && !l.startsWith("#")).map((line) => {
    const parts = line.split(/(<=|>=|=)/).map((s) => s.trim());
    let lhs, lower, upper;
    if (parts.length === 3) {
      lhs = parts[0]; const v = num(parts[2], line);
      if (parts[1] === "<=") upper = v; else if (parts[1] === ">=") lower = v; else lower = upper = v;
    } else if (parts.length === 5 && parts[1] === "<=" && parts[3] === "<=") {
      lower = num(parts[0], line); lhs = parts[2]; upper = num(parts[4], line);
    } else throw new Error(`can't read "${line}": use terms <= c, terms >= c, terms = c or lo <= terms <= up`);
    const terms = new Map();
    const re = /([+-])?\s*(\d*\.?\d+(?:e[+-]?\d+)?)?\s*\*?\s*x(\d+)/giy;
    let rest = lhs.replace(/\s+/g, " "), at = 0, m;
    re.lastIndex = 0;
    while (at < rest.length) {
      while (rest[at] === " ") at++;
      if (at >= rest.length) break;
      re.lastIndex = at; m = re.exec(rest);
      if (!m || (at > 0 && !m[1])) throw new Error(`can't read the terms of "${line}": write them as 2 x3 - x7 + 0.5 x9`);
      const j = Number(m[3]), c = (m[1] === "-" ? -1 : 1) * (m[2] ? Number(m[2]) : 1);
      terms.set(j, (terms.get(j) || 0) + c);
      at = re.lastIndex;
    }
    if (!terms.size) throw new Error(`no terms in "${line}"`);
    const row = { idx: [...terms.keys()], coef: [...terms.values()] };
    if (lower !== undefined) row.lower = lower;
    if (upper !== undefined) row.upper = upper;
    return row;
  });
}
function showClaimForm() {
  const card = $("f-claim").closest(".card");
  if (card.classList.contains("collapsed")) card._setCollapsed(false);
  $("f-claim").scrollIntoView({ behavior: "smooth", block: "center" });
}
// ---------- switchboard: every live setting at its current value ----------
// Groups by what the settings do (SettingsQueue's docstring); a name missing here lands in "Other".
const SB_GROUPS = [
  ["Lower-bound solvers", ["jaddle_lb", "feed_highs", "feed_scip", "feed_lean", "feed_twin", "park_tree"]],
  ["Limits", ["mip_rel_gap", "mip_abs_gap", "max_nodes", "max_seconds", "verbose"]],
  ["Heuristic pacing", ["heuristic_effort", "heuristic_every", "rins_every", "rins_seconds", "dive_every", "round_repair_every"]],
  ["Branching", ["reliability_threshold", "strong_candidates", "strong_epochs"]],
  ["Cuts and bounds", ["tree_cuts", "tree_cut_every", "cut_age", "dual_polish"]],
  ["Lanes", ["gpu_jump"]],
];
const SB = { base: {}, edits: {}, bad: new Set(), locked: {}, limits: {}, known: false };
const sbFmt = (v) => v === null ? "none" : v === undefined ? "?" : typeof v === "boolean" ? (v ? "on" : "off") : String(+(+v).toPrecision(10));

function openSwitchboard() {
  const st = S.state || {}, status = st.status || null;
  SB.base = (status && status.settings) || {};
  SB.locked = (status && status.settings_locked) || {};
  SB.limits = (status && status.settings_limits) || {};
  SB.known = !!(status && status.settings);
  SB.edits = {}; SB.bad = new Set();
  $("sb-asof").textContent = !status ? "no status.json yet: current values unknown"
    : !SB.known ? "this Jaddle-GPU doesn't publish its settings: current values unknown"
    : `Jaddle-GPU's values ${st.status_age != null ? `as of ${fmtDur(st.status_age)} ago` : ""}`;
  renderSwitchboard();
  $("switchboard").showModal();
}

function renderSwitchboard() {
  const live = S.config.live, byName = new Map(live.map((s) => [s.name, s])), placed = new Set();
  const groups = SB_GROUPS.map(([title, names]) => [title, names.filter((n) => byName.has(n))]);
  groups.forEach(([, names]) => names.forEach((n) => placed.add(n)));
  const heur = live.filter((s) => s.group === "heuristic" && !placed.has(s.name)).map((s) => s.name);
  heur.sort((x, y) => (x === "heuristics" ? -1 : y === "heuristics" ? 1 : 0));
  heur.forEach((n) => placed.add(n));
  groups.push(["Primal heuristics", heur]);
  const rest = live.filter((s) => !placed.has(s.name)).map((s) => s.name);
  if (rest.length) groups.push(["Other", rest]);
  $("sb-body").replaceChildren(...groups.filter(([, n]) => n.length).map(([title, names]) =>
    el("section", { class: "sb-group" }, el("h3", { text: title }),
      el("div", { class: "sb-grid" }, ...names.map((n) => byName.get(n).type === "bool" ? sbSwitch(byName.get(n)) : sbNumber(byName.get(n)))))));
  sbFooter();
}

const SB_HINTS = {
  jaddle_lb: "Jaddle-GPU's own B&B tree",
  feed_highs: "HiGHS lower-bound feed",
  feed_scip: "SCIP lower-bound feed",
  feed_lean: "Jaddle-Simplex lower-bound feed",
  feed_twin: "Jaddle-Twin lower-bound feed",
  heuristics: "all of them, and gpu_jump",
};

function sbSwitch(spec) {
  const name = spec.name, base = SB.base[name], value = name in SB.edits ? SB.edits[name] : base;
  const changed = name in SB.edits, lock = SB.locked[name] && displayLabel(SB.locked[name].replace(name + " was", "was"));
  const hint = SB_HINTS[name];
  const sub = lock && base !== true ? lock
    : changed ? `was ${sbFmt(base)}`
    : base === undefined ? (hint || "current value unknown")
    : hint ? `${sbFmt(base)} now · ${hint}` : `${sbFmt(base)} now`;
  const b = el("button", { type: "button", class: "sw" + (value === true ? " on" : value === undefined ? " unknown" : "") + (changed ? " changed" : "") + (name === "heuristics" ? " master" : ""),
    role: "switch", "aria-checked": String(value === true), title: lock || "" },
    el("span", { class: "sw-text" }, el("span", { class: "sw-name", text: name }), el("span", { class: "sw-sub", text: sub })),
    el("span", { class: "sw-toggle" }));
  if (lock && base !== true) b.disabled = true;
  b.addEventListener("click", () => {
    const next = value !== true;
    sbSet(name, next);
    if (name === "heuristics") {  // the master switch moves the ones it switches, so the board shows what Jaddle will run
      for (const s of S.config.live) if (s.group === "heuristic" && s.name !== "heuristics" && !(SB.locked[s.name] && SB.base[s.name] !== true)) sbSet(s.name, next);
    }
    renderSwitchboard();
  });
  return b;
}

function sbSet(name, value) { if (SB.known && value === SB.base[name]) delete SB.edits[name]; else SB.edits[name] = value; }

function sbNumber(spec) {
  const name = spec.name, base = SB.base[name], changed = name in SB.edits;
  const lock = SB.locked[name], max = SB.limits[name];
  const shown = changed ? SB.edits[name] : base;
  const input = el("input", { inputmode: "decimal", spellcheck: "false", autocomplete: "off",
    placeholder: spec.nullable ? "none" : base === undefined ? "unknown" : "" });
  input.value = shown === undefined || shown === null ? "" : sbFmt(shown);
  if (lock) input.disabled = true;
  const sub = el("span", { class: "sb-sub" });
  const box = el("label", { class: "sb-num" }, el("span", { class: "sb-name", text: name }), input, sub);
  const paint = () => {
    const now = name in SB.edits, isBad = SB.bad.has(name);
    box.className = "sb-num" + (now ? " changed" : base !== undefined && base !== null && base !== 0 && !lock ? " set" : "") + (isBad ? " bad" : "") + (lock ? " locked" : "");
    const limits = [spec.min !== null ? `≥ ${spec.min}` : "", max !== undefined ? `≤ ${max}` : "", spec.type === "int" ? "integer" : ""].filter(Boolean).join(", ");
    sub.textContent = lock ? lock : isBad ? `needs ${limits || "a number"}${spec.nullable ? ", or empty for none" : ""}`
      : now ? `was ${sbFmt(base)}` : base === undefined ? (limits || "current value unknown") : `${sbFmt(base)} now${limits ? " · " + limits : ""}`;
    box.title = lock || limits;
  };
  input.addEventListener("input", () => {
    const raw = input.value.trim();
    let v = raw === "" ? null : Number(raw), ok = true;
    if (v === null) ok = spec.nullable || (!SB.known && base === undefined);
    else ok = isFinite(v) && (spec.type !== "int" || Number.isInteger(v)) && (spec.min === null || v >= spec.min) && (max === undefined || v <= max);
    SB.bad.delete(name);
    if (!ok) { SB.bad.add(name); delete SB.edits[name]; }
    else if (raw === "" && !spec.nullable) delete SB.edits[name];  // unknown base left empty: nothing to send
    else if (SB.known && (v === base || (v !== null && base !== null && Math.abs(v - base) <= 1e-12 * Math.max(1, Math.abs(base))))) delete SB.edits[name];
    else SB.edits[name] = v;
    paint(); sbFooter();
  });
  paint();
  return box;
}

function sbFooter() {
  const n = Object.keys(SB.edits).length, alive = jaddleAlive();
  $("sb-count").textContent = n ? `${n} change${n === 1 ? "" : "s"}` : "No changes";
  $("sb-note").textContent = SB.bad.size ? `Fix ${[...SB.bad].join(", ")} first.` : !alive ? "Jaddle-GPU is not running in this run folder." : n ? "Sent together, in one SettingsQueue.put." : "";
  $("sb-send").disabled = !n || SB.bad.size > 0 || !alive;
  $("sb-reset").disabled = !n && !SB.bad.size;
}

function renderSettingsSummary(st) {
  const s = st.status || {}, applied = s.settings_applied || [], skipped = s.settings_skipped || [];
  const parts = [];
  if (applied.length) { const a = applied[applied.length - 1]; parts.push(`last applied: ${a[1]} ${a[2]} → ${a[3]}`); }
  if (skipped.length) parts.push(`${skipped.length} skipped`);
  $("sb-summary").textContent = parts.join(" · ");
}

function setupSettings() {
  $("sb-open").addEventListener("click", () => { if (!S.dir) { toast("Open a run folder first", true); return; } openSwitchboard(); });
  $("sb-close").addEventListener("click", () => $("switchboard").close());
  $("sb-reset").addEventListener("click", () => { SB.edits = {}; SB.bad = new Set(); renderSwitchboard(); });
  $("sb-send").addEventListener("click", async () => {
    const settings = SB.edits, n = Object.keys(settings).length;
    $("sb-send").disabled = true;
    try {
      const r = await post("/api/settings/batch", { settings });
      toast(`${n} setting${n === 1 ? "" : "s"} sent to the SettingsQueue: ${Object.entries(r.sent).map(([k, v]) => `${k}=${sbFmt(v)}`).join(", ")}`);
      $("switchboard").close(); pollSoon();
    } catch (x) { toast(x.message, true); sbFooter(); }
  });
  $("f-claim").addEventListener("submit", (e) => {
    e.preventDefault();
    const close = $("claim-close").checked, id = $("claim-id").value;
    if (!confirm(close ? `Close node ${id}? Jaddle-GPU will not check this.` : `Claim bound ${$("claim-bound").value} for node ${id}? Jaddle-GPU will not check this.`)) return;
    post("/api/claim", { id, close, bound: $("claim-bound").value })
      .then(() => { toast("Claim submitted to the NodeQueue"); pollSoon(); }).catch((x) => toast(x.message, true));
  });
  const cutsPreview = () => {
    try { const n = parseCuts($("cuts-text").value).length; $("cuts-preview").textContent = n ? `${n} cut${n === 1 ? "" : "s"}` : ""; }
    catch (x) { $("cuts-preview").textContent = x.message; }
  };
  $("cuts-text").addEventListener("input", cutsPreview);
  $("f-cuts").addEventListener("submit", (e) => {
    e.preventDefault();
    let cuts;
    try { cuts = parseCuts($("cuts-text").value); } catch (x) { toast(x.message, true); return; }
    if (!cuts.length) { toast("No cuts to send", true); return; }
    if (!confirm(`Send ${cuts.length} cut${cuts.length === 1 ? "" : "s"}? Jaddle-GPU trusts them: a wrong cut can cut off the optimum.`)) return;
    post("/api/cuts", { cuts })
      .then((r) => { toast(`${r.sent} cut${r.sent === 1 ? "" : "s"} submitted to the CutQueue`); $("cuts-text").value = ""; cutsPreview(); pollSoon(); })
      .catch((x) => toast(x.message, true));
  });
  $("claim-close").addEventListener("change", (e) => ($("claim-bound").disabled = e.target.checked));
  const startJaddle = () => {
    if (!S.dir) { toast("Open a run folder first", true); $("dir-input").focus(); return; }
    const dir = S.dir, n = Object.keys(SS.edits).length;
    S.starting = dir;
    updateRunButton(S.state);
    post("/api/jaddle/start", { model_path: $("model-path").value.trim(), resume: $("j-resume").checked, solve_settings: SS.edits,
                                presolve: $("m-presolve").checked })
      .then((r) => { toast(`Jaddle-GPU started${n ? ` with ${n} changed setting${n === 1 ? "" : "s"}` : ""}, logging to ${r.log}`); S.log = ""; setTimeout(refreshAll, 1500); })
      .catch((x) => toast(x.message, true))
      .finally(() => { if (S.starting === dir) S.starting = ""; updateRunButton(S.state); pollState(); });
  };
  $("run-jaddle").addEventListener("click", startJaddle);
  $("j-stop").addEventListener("click", () => {
    if (!confirm("Send SIGINT to Jaddle-GPU? It writes its checkpoint and stops.")) return;
    post("/api/jaddle/stop", {}).then(() => toast("SIGINT sent: wait for DONE in the log")).catch((x) => toast(x.message, true));
  });
}

// ---------- the agent ----------
const BACKEND_LABELS = { claude: "Claude Code", opencode: "OpenCode" };
const BACKEND_PERMS = {
  claude: [
    ["auto", "Auto: a classifier allows routine actions, blocks risky ones"],
    ["dontAsk", "Pre-approved only: tools allowed in your settings, nothing else"],
    ["bypassPermissions", "Bypass: no checks at all"],
  ],
  opencode: [
    ["auto", "Auto: auto-approve non-denied actions (--auto)"],
    ["default", "Config only: follow opencode.json permissions"],
  ],
};
const BACKEND_EFFORTS = {
  claude: [["low", "low"], ["medium", "medium"], ["high", "high"], ["xhigh", "xhigh"], ["max", "max"]],
  opencode: [["", "default"], ["low", "low"], ["medium", "medium"], ["high", "high"], ["xhigh", "xhigh"], ["max", "max"]],
};
const backendLabel = (b) => BACKEND_LABELS[b] || BACKEND_LABELS.claude;
const selectedBackend = () => $("a-backend").value || "claude";
function backendInfo(b) {
  const all = S.config && S.config.backends;
  if (all && all[b]) return all[b];
  if (b === "claude") return { available: !!(S.config && S.config.claude), path: S.config && S.config.claude };
  return { available: false, path: null, models: [] };
}
const backendAvailable = (b) => !!backendInfo(b).available;

function syncBackendUi() {
  const b = selectedBackend(), isOc = b === "opencode", info = backendInfo(b);
  $("a-model").hidden = isOc;
  $("a-oc-model").hidden = !isOc;
  $("a-model-label").textContent = isOc ? "Model (provider/model)" : "Claude model";
  $("a-effort-label").textContent = isOc ? "Variant" : "Effort";
  const ef = $("a-effort"), efOpts = BACKEND_EFFORTS[b] || BACKEND_EFFORTS.claude;
  ef.replaceChildren(...efOpts.map(([v, label]) => el("option", { value: v, text: label })));
  ef.value = isOc ? "" : "high";
  const perm = $("a-perm"), pOpts = BACKEND_PERMS[b] || BACKEND_PERMS.claude;
  perm.replaceChildren(...pOpts.map(([v, label]) => el("option", { value: v, text: label })));
  perm.value = "auto";
  if (isOc) {
    const models = info.models || [];
    $("a-oc-models").replaceChildren(...models.map((m) => el("option", { value: m })));
    if (!$("a-oc-model").value && models.length) $("a-oc-model").placeholder = models[0] + " (or blank for default)";
  }
  const hint = $("a-hint");
  if (!info.available) {
    hint.textContent = isOc
      ? "The opencode CLI was not found on PATH or in ~/.opencode/bin."
      : "The claude CLI was not found on the server's PATH.";
  } else if (isOc) {
    const n = (info.models || []).length;
    hint.replaceChildren(
      "Runs ", el("code", { text: "opencode run --format json" }),
      " turn-by-turn in the repository, resuming the session for check-ins and messages.",
      n ? ` ${n} model${n === 1 ? "" : "s"} found via opencode models.` : " Run opencode auth login to add providers (Anthropic, OpenAI, Google, etc.)."
    );
  } else {
    hint.replaceChildren(
      "Runs ", el("code", { text: "claude -p" }),
      " headless in the repository, with this run folder added. The agent starts Jaddle-GPU itself from the seed script, on the model given in the top bar."
    );
  }
  $("a-start").disabled = !info.available;
  updateJoin();
}

function initBackends() {
  const sel = $("a-backend");
  for (const opt of sel.options) {
    const ok = backendAvailable(opt.value);
    const base = opt.value === "opencode" ? "OpenCode (multi-model)" : "Claude Code";
    opt.textContent = ok ? base : `${base} (not found)`;
  }
  if (!backendAvailable(sel.value)) {
    const first = [...sel.options].find((o) => backendAvailable(o.value));
    if (first) sel.value = first.value;
  }
  syncBackendUi();
}

function agentValues() {
  const b = selectedBackend();
  const model = b === "opencode" ? $("a-oc-model").value.trim() : $("a-model").value;
  return { backend: b, model_path: $("model-path").value.trim(), budget_minutes: +$("a-budget").value, cadence: +$("a-cadence").value,
           model, effort: $("a-effort").value, permission_mode: $("a-perm").value,
           max_budget_usd: $("a-cap").value ? +$("a-cap").value : null, nudge: $("a-nudge").checked, guidance: $("a-guidance").value,
           solve_settings: SS.edits, presolve: $("m-presolve").checked };
}

function renderAgentForm(st) {
  if (!$("model-path").value) $("model-path").value = st.model_path || "";
  updateJoin();
}
const jaddleAlive = () => !!(S.state && S.state.processes && S.state.processes.some((p) => p.role === "jaddle"));
function updateJoin() {
  const b = selectedBackend(), ok = backendAvailable(b), alive = jaddleAlive();
  $("a-join").disabled = !ok || !alive;
  $("a-join").title = !ok ? `The ${b} CLI was not found on the server's PATH`
    : alive ? `Start a ${backendLabel(b)} session that picks up the Jaddle-GPU run already going in this folder` : "Jaddle-GPU is not running in this run folder";
}

async function pollAgent() {
  if (!S.dir) return;
  if (S.agentDir !== S.dir) { S.agentDir = S.dir; S.agentOffset = 0; S.tools.clear(); $("transcript").replaceChildren(); }
  let r;
  try { r = await get("/api/agent", { dir: S.dir, since: S.agentOffset }); } catch { return; }
  if (r.offset < S.agentOffset) { S.tools.clear(); $("transcript").replaceChildren(); }
  S.agentOffset = r.offset;
  const tr = $("transcript"), atEnd = tr.scrollHeight - tr.scrollTop - tr.clientHeight < 60;
  for (const ev of r.events) addEvent(ev);
  if (r.events.length && atEnd) tr.scrollTop = tr.scrollHeight;
  renderAgentState(r.state);
}

function renderAgentState(a) {
  const pill = $("agent-pill"), run = $("agent-run"), composer = $("composer");
  const show = $("agent-show");
  if (!a) {
    show.dataset.status = ""; show.title = "Show the Agent panel";
    $("agent-title").textContent = "Agent";
    pill.hidden = true; run.hidden = true; composer.hidden = true; $("agent-form").hidden = false;
    $("agent-sub").replaceChildren("Orchestrates the solve from ", el("code", { text: "prompt_template.md" }));
    return;
  }
  const b = a.backend || "claude";
  const status = a.alive ? (a.busy ? "working" : "idle") : (a.crashed ? "crashed" : "ended");
  $("agent-title").textContent = backendLabel(b);
  pill.hidden = false; pill.className = "pill " + status;
  pill.textContent = { working: "Working", idle: "Idle, awaiting you", ended: "Ended", crashed: "Driver stopped" }[status];
  show.dataset.status = status; show.title = `Show the Agent panel (${pill.textContent.toLowerCase()})`;
  const bits = [a.model_resolved || a.model || "default"];
  if (a.effort) bits.push(`effort ${a.effort}`);
  if (a.permission_mode) bits.push(a.permission_mode);
  $("agent-sub").textContent = bits.join(" · ");
  run.hidden = false; composer.hidden = false;
  const now = Date.now() / 1000, total = a.budget_seconds, used = Math.min(total, (a.alive ? now : (a.ended || now)) - a.started);
  $("budget-fill").style.width = (100 * Math.max(0, used) / total).toFixed(1) + "%";
  $("budget-text").textContent = now >= a.deadline ? `Budget spent (${fmtDur(total)})${a.wrapped_up ? " · wrap-up sent" : ""}` : `${fmtDur(used)} of ${fmtDur(total)} · ${a.check_ins} check-ins`;
  $("agent-cost").textContent = `$${(a.cost_usd || 0).toFixed(2)}`;
  $("a-stop").hidden = !a.alive;
  $("a-new").hidden = a.alive;
  $("say-btn").textContent = a.alive ? "Send" : "Resume & send";
  $("say").placeholder = a.alive ? "Message the agent… (Enter sends, Shift+Enter for a new line)" : "The session has ended. Write a message to resume it.";
  if (a.alive) delete $("a-new").dataset.wantNew;
  $("agent-form").hidden = a.alive || !$("a-new").dataset.wantNew;
}

function addEvent(ev) {
  const tr = $("transcript");
  const sys = (text, detail) => {
    const node = el("div", { class: "sys" });
    if (detail) { const d = el("details", {}, el("summary", { text }), el("pre", { text: detail })); node.append(d); } else node.textContent = text;
    tr.append(node);
  };
  switch (ev.k) {
    case "launch": sys(ev.resume ? "Session resumed" : `Launching ${backendLabel(ev.backend)}…`); break;
    case "init": sys(`Session started · ${[ev.backend && backendLabel(ev.backend), ev.model, ev.mode].filter(Boolean).join(" · ")}`); break;
    case "prompt": sys("Solve prompt sent (show)", ev.text); break;
    case "checkin": sys("⏱ Cadence check-in sent", ev.text); break;
    case "wrapup": sys("⏹ Time budget spent: wrap-up sent", ev.text); break;
    case "stopping": sys("Ending the session…"); break;
    case "error": sys("⚠ " + ev.text); break;
    case "exit": sys(`Session ended (exit code ${ev.code})`); break;
    case "user": tr.append(el("div", { class: "msg msg-user" }, el("div", { class: "who", text: "You" }), ev.text)); break;
    case "text": { const m = el("div", { class: "msg" }); m.innerHTML = markdown(ev.text); tr.append(m); break; }
    case "tool": {
      const d = el("details", { class: "tool pending" },
        el("summary", {}, el("span", { class: "tname", text: ev.name }), el("span", { class: "thead", text: ev.head || "" })));
      if (ev.detail) d.append(el("pre", { text: ev.detail }));
      S.tools.set(ev.id, d); tr.append(d); break;
    }
    case "tool_result": {
      const d = S.tools.get(ev.id); if (!d) break;
      d.classList.remove("pending"); if (ev.error) d.classList.add("error");
      if (ev.text) d.append(el("pre", { class: "out", text: ev.text }));
      break;
    }
    case "result": {
      const bits = [ev.subtype === "success" ? "turn finished" : (ev.subtype || "turn ended").replace(/_/g, " ")];
      if (ev.duration) bits.push(fmtDur(ev.duration / 1000));
      if (ev.cost !== null && ev.cost !== undefined) bits.push(`$${ev.cost.toFixed(2)} so far`);
      tr.append(el("div", { class: "turn-end", text: bits.join(" · ") })); break;
    }
  }
}

// Minimal markdown: the text is escaped first, then a few constructs are formatted.
function escapeHtml(s) { return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function inline(s) {
  return s.replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/(^|[^*])\*([^*\s][^*]*)\*/g, "$1<em>$2</em>");
}
function markdown(src) {
  const lines = escapeHtml(src).split("\n"); const out = []; let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (/^```/.test(line)) { const buf = []; i++; while (i < lines.length && !/^```/.test(lines[i])) buf.push(lines[i++]); i++; out.push(`<pre>${buf.join("\n")}</pre>`); continue; }
    if (/^#{1,4} /.test(line)) { const n = line.match(/^#+/)[0].length; out.push(`<h${n}>${inline(line.slice(n + 1))}</h${n}>`); i++; continue; }
    if (/^\s*\|.*\|\s*$/.test(line) && i + 1 < lines.length && /^\s*\|[\s:|-]+\|\s*$/.test(lines[i + 1])) {
      const cells = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
      let html = "<table><thead><tr>" + cells(line).map((c) => `<th>${c}</th>`).join("") + "</tr></thead><tbody>"; i += 2;
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) html += "<tr>" + cells(lines[i++]).map((c) => `<td>${c}</td>`).join("") + "</tr>";
      out.push(html + "</tbody></table>"); continue;
    }
    if (/^\s*([-*]|\d+\.) /.test(line)) {
      const ordered = /^\s*\d+\./.test(line), items = [];
      while (i < lines.length && /^\s*([-*]|\d+\.) /.test(lines[i])) items.push(inline(lines[i++].replace(/^\s*([-*]|\d+\.) /, "")));
      out.push(`<${ordered ? "ol" : "ul"}>${items.map((x) => `<li>${x}</li>`).join("")}</${ordered ? "ol" : "ul"}>`); continue;
    }
    if (!line.trim()) { i++; continue; }
    const para = []; while (i < lines.length && lines[i].trim() && !/^(```|#{1,4} |\s*([-*]|\d+\.) |\s*\|)/.test(lines[i])) para.push(lines[i++]);
    if (!para.length) para.push(lines[i++]);
    out.push(`<p>${inline(para.join("<br>"))}</p>`);
  }
  return out.join("");
}

function setupAgent() {
  // join: pick up the Jaddle run already going in this folder instead of starting one.
  const startAgent = async (join) => {
    const v = { ...agentValues(), join };
    if (!S.dir) { toast("Open a run folder first", true); $("dir-input").focus(); return; }
    if (!$("agent-form").reportValidity()) return;
    if (join && !jaddleAlive()) { toast("Jaddle-GPU is not running in this run folder: use Run or Orchestrate", true); return; }
    if (!v.model_path && !join) { toast("Give the model path in the top bar", true); $("model-path").focus(); return; }
    if (v.permission_mode === "bypassPermissions" && !confirm("Bypass mode runs every command without any check. Continue?")) return;
    const label = backendLabel(v.backend);
    const nSet = Object.keys(SS.edits).length;
    const what = join ? "join the running Jaddle-GPU solve" : `solve ${v.model_path}${nSet ? ` with ${nSet} changed jm.solve setting${nSet === 1 ? "" : "s"}` : ""}`;
    if (!confirm(`Start a ${label} session to ${what} for ${v.budget_minutes} min?\nIt runs ${label} headless until the budget is spent or you end it.`)) return;
    $("a-start").disabled = $("a-join").disabled = true;
    try {
      await post("/api/agent/start", v);
      delete $("a-new").dataset.wantNew; toast(join ? `${label} is jumping in…` : `${label} is starting…`);
      S.agentOffset = 0; S.tools.clear(); $("transcript").replaceChildren();
      setTimeout(refreshAll, 1200);
    } catch (x) { toast(x.message, true); } finally { $("a-start").disabled = !backendAvailable(selectedBackend()); updateJoin(); }
  };
  $("a-backend").addEventListener("change", syncBackendUi);
  $("agent-form").addEventListener("submit", (e) => { e.preventDefault(); startAgent(false); });
  $("a-join").addEventListener("click", () => startAgent(true));
  $("a-preview").addEventListener("click", async () => {
    try {
      const r = await post("/api/agent/preview", { ...agentValues(), join: jaddleAlive() });
      $("prompt-text").textContent = r.prompt;
      $("prompt-missing").textContent = r.missing.length ? "unfilled: " + r.missing.join(", ") : "";
      $("prompt-dialog").showModal();
    } catch (x) { toast(x.message, true); }
  });
  $("prompt-close").addEventListener("click", () => $("prompt-dialog").close());
  $("a-stop").addEventListener("click", () => {
    if (!confirm("End the agent session? The Jaddle-GPU run and any workers it started keep running.")) return;
    post("/api/agent/stop", {}).then(() => toast("Ending the session…")).catch((x) => toast(x.message, true));
  });
  $("a-new").addEventListener("click", () => { $("a-new").dataset.wantNew = "1"; $("agent-form").hidden = false; $("model-path").focus(); });
  const send = async (text) => {
    text = text.trim(); if (!text) return;
    try {
      const alive = S.state && S.state.agent && S.state.agent.alive;
      await post(alive ? "/api/agent/message" : "/api/agent/resume", { text });
      $("say").value = ""; toast(alive ? "Sent to the agent" : "Resuming the session…"); setTimeout(pollAgent, 800);
    } catch (x) { toast(x.message, true); }
  };
  $("composer").addEventListener("submit", (e) => { e.preventDefault(); send($("say").value); });
  $("say").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send($("say").value); } });
  document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => send(c.dataset.say)));
}

// ---------- Claude panel visibility ----------
// ---------- panels: collapse and resize ----------
// Every card in the main column gets a collapse button in its head and a grip on its bottom edge
// (drag for height, double-click to fit its content again). Cards side by side get a divider
// between them, and the Claude panel one on its left edge. The layout is kept in localStorage.
const PANELS_KEY = "cognito.panels";
const panelState = (() => { try { return JSON.parse(localStorage.getItem(PANELS_KEY)) || {}; } catch { return {}; } })();
const savePanels = () => localStorage.setItem(PANELS_KEY, JSON.stringify(panelState));
const panelOf = (k) => (panelState[k] ||= {});

function dragY(e, onMove, onDone) {
  e.preventDefault(); document.body.classList.add("resizing-y");
  const move = (ev) => onMove(ev.clientY);
  const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
    document.body.classList.remove("resizing-y"); onDone(); };
  window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
}
function dragX(e, onMove, onDone) {
  e.preventDefault(); document.body.classList.add("resizing-x");
  const move = (ev) => onMove(ev.clientX);
  const up = () => { window.removeEventListener("pointermove", move); window.removeEventListener("pointerup", up);
    document.body.classList.remove("resizing-x"); onDone(); };
  window.addEventListener("pointermove", move); window.addEventListener("pointerup", up);
}

function setupPanels() {
  const chevron = '<svg viewBox="0 0 16 16"><path d="M4 6l4 4 4-4"/></svg>';
  for (const card of document.querySelectorAll(".col-main > .card, .col-main > .two > .card")) {
    if (card.id === "empty") continue;
    const head = card.querySelector(":scope > .card-head"); if (!head) continue;
    const key = head.querySelector("h2").textContent.trim();
    card.dataset.panel = key;
    const st = panelOf(key);
    // everything under the head in one body, which scrolls when the card is given a height
    const body = el("div", { class: "card-body" });
    body.append(...[...card.children].filter((c) => c !== head)); card.append(body);

    const btn = el("button", { type: "button", class: "panel-collapse", title: "Minimise" }); btn.innerHTML = chevron;
    head.prepend(btn);
    const setCollapsed = (on) => {
      card.classList.toggle("collapsed", on); btn.title = on ? "Expand" : "Minimise"; btn.setAttribute("aria-expanded", String(!on));
      st.collapsed = on; savePanels(); if (!on && card.id === "bounds-card") drawCharts();
    };
    card._setCollapsed = setCollapsed;
    btn.addEventListener("click", (e) => { e.stopPropagation(); setCollapsed(!card.classList.contains("collapsed")); });
    head.addEventListener("dblclick", (e) => { if (e.target.closest("button, select, input, a, .seg")) return; setCollapsed(!card.classList.contains("collapsed")); });
    if (st.collapsed) setCollapsed(true);

    // height: the bounds card grows its main chart; the others scroll inside a fixed height
    const grip = el("div", { class: "panel-grip", title: "Drag to resize · double-click to reset" }); card.append(grip);
    const isBounds = card.id === "bounds-card";
    const apply = () => {
      if (isBounds) { $("chart-bounds").style.height = st.height ? st.height + "px" : ""; }
      else { card.style.height = st.height ? st.height + "px" : ""; card.classList.toggle("sized", !!st.height); }
    };
    apply();
    grip.addEventListener("pointerdown", (e) => {
      if (card.classList.contains("collapsed")) return;
      const y0 = e.clientY, h0 = isBounds ? $("chart-bounds").getBoundingClientRect().height : card.getBoundingClientRect().height;
      dragY(e, (y) => { st.height = Math.max(isBounds ? 140 : 90, Math.round(h0 + y - y0)); apply(); if (isBounds) drawCharts(); },
        () => { savePanels(); if (isBounds) drawCharts(); });
    });
    grip.addEventListener("dblclick", () => { delete st.height; apply(); savePanels(); if (isBounds) drawCharts(); });
  }

  // side-by-side pairs: a divider sets the split
  document.querySelectorAll(".col-main > .two").forEach((row, i) => {
    const key = "split:" + [...row.querySelectorAll(":scope > .card")].map((c) => c.dataset.panel).join("|");
    const st = panelOf(key);
    const div = el("div", { class: "split-x", title: "Drag to resize · double-click to reset" });
    row.insertBefore(div, row.children[1]);
    const apply = () => { const f = st.frac ?? 0.5; row.style.gridTemplateColumns = `minmax(0, ${f}fr) 8px minmax(0, ${1 - f}fr)`; };
    apply();
    div.addEventListener("pointerdown", (e) => {
      const r = row.getBoundingClientRect();
      dragX(e, (x) => { st.frac = Math.min(0.85, Math.max(0.15, (x - r.left) / r.width)); apply(); }, savePanels);
    });
    div.addEventListener("dblclick", () => { delete st.frac; apply(); savePanels(); });
  });

  // the Claude panel's width
  const layout = document.querySelector(".layout"), agent = $("agent"), st = panelOf("agent");
  const div = el("div", { class: "split-agent", title: "Drag to resize the Claude panel · double-click to reset" });
  agent.prepend(div);
  const apply = () => { layout.style.setProperty("--agent-w", (st.width || 440) + "px"); };
  apply();
  div.addEventListener("pointerdown", (e) => {
    const x0 = e.clientX, w0 = agent.getBoundingClientRect().width;
    dragX(e, (x) => { st.width = Math.round(Math.min(window.innerWidth * 0.6, Math.max(300, w0 + x0 - x))); apply(); drawCharts(); }, savePanels);
  });
  div.addEventListener("dblclick", () => { delete st.width; apply(); savePanels(); drawCharts(); });

  // Focus minimises every panel, leaving the headline stats; the app opens that way
  const focus = () => { for (const c of document.querySelectorAll(".card[data-panel]")) c._setCollapsed(true); };
  delete panelState.focus; savePanels();   // the old toggle's saved layout
  $("panels-focus").addEventListener("click", focus);
  focus();
}

function setAgentHidden(hidden) {
  document.body.classList.toggle("agent-hidden", hidden);
  $("agent-show").hidden = !hidden;
  if (!hidden) { const tr = $("transcript"); tr.scrollTop = tr.scrollHeight; }
  drawCharts();
}

// ---------- solve settings: jm.solve's own, for the next Run or Orchestrate ----------
// The page keeps the choices (SS.edits) for the open run folder only; Run passes them as the
// seed's extra settings, Orchestrate writes them into the prompt's seed script.
const SS = { view: null, edits: {}, bad: new Set(), presets: [], presetDir: "" };
const ssSame = (x, y) => JSON.stringify(x) === JSON.stringify(y);
const ssShow = (v) => v === null || v === undefined ? "none" : typeof v === "boolean" ? (v ? "on" : "off")
  : typeof v === "string" ? JSON.stringify(v) : typeof v === "number" ? String(v) : JSON.stringify(v);
const ssText = (v) => v === null || v === undefined ? "" : typeof v === "string" ? v : typeof v === "number" ? String(v) : JSON.stringify(v);
function ssBase(p) { return p.name in SS.view.seed ? SS.view.seed[p.name] : p.default; }
function ssBadge() {
  const n = Object.keys(SS.edits).length;
  $("ss-count").hidden = !n; $("ss-count").textContent = n;
  $("ss-open").title = n ? `${n} jm.solve setting${n === 1 ? "" : "s"} changed for the next Run or Orchestrate` : "jm.solve's settings for the next Run or Orchestrate";
}
function ssReset() { SS.edits = {}; SS.bad = new Set(); ssBadge(); }

async function openSolveSettings() {
  try { SS.view = await get("/api/solve_settings", S.dir ? { dir: S.dir } : {}); } catch (x) { toast(x.message, true); return; }
  $("ss-source").textContent = `jm.solve's ${SS.view.params.length} settings, at the values of ${SS.view.source}`;
  await refreshSolvePresets();
  renderSolveSettings();
  $("solve-dialog").showModal();
  $("ss-search").focus();
}

function ssCollectEffective() {
  const out = {};
  if (!SS.view) return out;
  for (const p of SS.view.params) {
    if (SS.view.owned[p.name]) continue;
    const base = ssBase(p);
    const val = p.name in SS.edits ? SS.edits[p.name] : base;
    if (p.name in SS.edits || !ssSame(val, p.default)) out[p.name] = val;
  }
  return out;
}

function ssApplyLoaded(settings) {
  SS.edits = {};
  SS.bad = new Set();
  const byName = new Map(SS.view.params.map((p) => [p.name, p]));
  for (const [name, value] of Object.entries(settings)) {
    const p = byName.get(name);
    if (!p || SS.view.owned[name]) continue;
    if (!ssSame(value, ssBase(p))) SS.edits[name] = value;
  }
  ssBadge();
  renderSolveSettings();
}

async function refreshSolvePresets(selectName = null) {
  const sel = $("ss-preset");
  const prev = selectName !== null ? selectName : sel.value;
  try {
    const res = await get("/api/solve_settings/presets");
    SS.presets = res.presets || [];
    SS.presetDir = res.dir || "";
  } catch {
    SS.presets = [];
  }
  sel.replaceChildren(
    el("option", { value: "", text: SS.presets.length ? "— Saved settings —" : "— No saved settings —" }),
    ...SS.presets.map((p) => el("option", { value: p.name, text: `${p.name} (${p.count})` }))
  );
  if (prev && SS.presets.some((p) => p.name === prev)) sel.value = prev;
  if (sel.value && !$("ss-name").value.trim()) $("ss-name").value = sel.value;
  ssPresetButtons();
}

function ssPresetButtons() {
  const hasSel = !!$("ss-preset").value;
  const hasName = !!$("ss-name").value.trim();
  $("ss-load").disabled = !hasSel;
  $("ss-delete").disabled = !hasSel;
  $("ss-save").disabled = !hasName || SS.bad.size > 0;
  $("ss-export").disabled = SS.bad.size > 0;
}

async function ssLoadSelected() {
  const name = $("ss-preset").value;
  if (!name) return;
  try {
    const res = await get("/api/solve_settings/preset", { name });
    ssApplyLoaded(res.settings || {});
    $("ss-name").value = res.name;
    ssPresetButtons();
    toast(`Loaded settings "${res.file}" (${Object.keys(res.settings || {}).length} settings)`);
  } catch (x) {
    toast(x.message, true);
  }
}

async function ssSavePreset() {
  if (SS.bad.size) { toast(`Fix ${[...SS.bad].join(", ")} before saving`, true); return; }
  const name = $("ss-name").value.trim();
  if (!name) { $("ss-name").focus(); return; }
  try {
    const settings = ssCollectEffective();
    const res = await post("/api/solve_settings/preset", { name, settings });
    $("ss-name").value = res.name;
    await refreshSolvePresets(res.name);
    toast(`Saved "${res.file}" (${res.count} setting${res.count === 1 ? "" : "s"})`);
  } catch (x) {
    toast(x.message, true);
  }
}

async function ssDeleteSelected() {
  const name = $("ss-preset").value;
  if (!name) return;
  if (!confirm(`Delete saved settings file "${name}.json"?`)) return;
  try {
    await post("/api/solve_settings/preset/delete", { name });
    if ($("ss-name").value.trim() === name) $("ss-name").value = "";
    await refreshSolvePresets("");
    toast(`Deleted "${name}.json"`);
  } catch (x) {
    toast(x.message, true);
  }
}

async function ssImportFile(file) {
  if (!file) return;
  try {
    const text = await file.text();
    let parsed;
    try { parsed = JSON.parse(text); } catch { throw new Error(`${file.name} is not valid JSON`); }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error(`${file.name} must contain a JSON object of setting names to values`);
    }
    const res = await post("/api/solve_settings/validate", { settings: parsed });
    ssApplyLoaded(res.settings || {});
    toast(`Imported "${file.name}" (${Object.keys(res.settings || {}).length} settings)`);
  } catch (x) {
    toast(x.message, true);
  } finally {
    $("ss-file").value = "";
  }
}

function ssExportFile() {
  if (SS.bad.size) { toast(`Fix ${[...SS.bad].join(", ")} before exporting`, true); return; }
  const settings = ssCollectEffective();
  const baseName = $("ss-name").value.trim() || $("ss-preset").value || "jaddle_settings";
  const blob = new Blob([JSON.stringify(settings, null, 2) + "\n"], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = baseName.endsWith(".json") ? baseName : `${baseName}.json`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  toast(`Exported ${a.download} (${Object.keys(settings).length} settings)`);
}

// A typed value: empty or none -> null, true/false, a number, JSON for [ { ", else the text itself.
function ssParse(raw) {
  raw = raw.trim();
  if (raw === "" || /^(none|null)$/i.test(raw)) return { v: null };
  if (/^true$/i.test(raw)) return { v: true };
  if (/^false$/i.test(raw)) return { v: false };
  if (/^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(raw) || /^[-+]?inf(inity)?$/i.test(raw)) return { v: /inf/i.test(raw) ? null : Number(raw), inf: /inf/i.test(raw) };
  if (/^[\[{"]/.test(raw)) { try { return { v: JSON.parse(raw) }; } catch { return { bad: "not valid JSON" }; } }
  return { v: raw };
}
function ssCheck(p, v) {
  if (p.type === "choice") return p.choices.includes(v) ? null : `needs ${p.choices.map(ssShow).join(" or ").replaceAll('"', "")}`;
  if (v === null) return p.type === "any" || p.default === null ? null : "needs a value";
  if (p.type === "int") return typeof v === "number" && Number.isInteger(v) ? null : "needs an integer";
  if (p.type === "float") return typeof v === "number" ? null : "needs a number";
  if (p.type === "str") return ["string", "boolean", "number"].includes(typeof v) ? null : "needs text, a number or true/false";
  return null;
}

function renderSolveSettings() {
  const q = $("ss-search").value.trim().toLowerCase(), only = $("ss-only").checked, view = SS.view;
  const keep = (p) => (!q || p.name.toLowerCase().includes(q) || displayLabel(p.doc || "").toLowerCase().includes(q) || displayLabel(p.section || "").toLowerCase().includes(q))
    && (!only || p.name in SS.edits || !ssSame(ssBase(p), p.default));
  const groups = view.groups.map((g) => [g, view.params.filter((p) => p.group === g && keep(p))]).filter(([, ps]) => ps.length);
  $("ss-body").replaceChildren(...(groups.length ? groups.map(([g, ps]) => el("section", { class: "sb-group" },
    el("h3", {}, g, el("span", { class: "sb-group-count", text: String(ps.length) })),
    el("div", { class: "sb-grid" }, ...ps.map((p) => p.type === "bool" ? ssSwitch(p) : p.type === "choice" ? ssChoice(p) : ssField(p)))))
    : [el("p", { class: "hint", text: "No setting matches." })]));
  ssFooter();
}

function ssSub(p, base) {
  const seeded = p.name in SS.view.seed && !ssSame(base, p.default);
  if (p.name in SS.edits) return `was ${ssShow(base)}${seeded ? " (seed)" : ""}`;
  return seeded ? `seed: ${ssShow(base)} · default ${ssShow(p.default)}` : `default ${ssShow(p.default)}`;
}
function ssTitle(p) { return displayLabel([p.name, p.section && p.doc ? `${p.section}: ${p.doc}` : p.doc].filter(Boolean).join("\n\n")); }

function ssSwitch(p) {
  const base = ssBase(p), owned = SS.view.owned[p.name], changed = p.name in SS.edits;
  const value = changed ? SS.edits[p.name] : base;
  const b = el("button", { type: "button", class: "sw" + (value === true ? " on" : "") + (changed ? " changed" : ""),
    role: "switch", "aria-checked": String(value === true), title: owned ? `${p.name}: ${owned}` : ssTitle(p) },
    el("span", { class: "sw-text" }, el("span", { class: "sw-name", text: p.name }), el("span", { class: "sw-sub", text: owned || ssSub(p, base) })),
    el("span", { class: "sw-toggle" }));
  if (owned) b.disabled = true;
  b.addEventListener("click", () => {
    const next = value !== true;
    if (ssSame(next, base)) delete SS.edits[p.name]; else SS.edits[p.name] = next;
    ssBadge(); renderSolveSettings();
  });
  return b;
}

// A setting with a few named values (lean_cuts: off, on, node).
function ssChoice(p) {
  const base = ssBase(p), owned = SS.view.owned[p.name], changed = p.name in SS.edits;
  const value = changed ? SS.edits[p.name] : base;
  const select = el("select", {}, ...p.choices.map((c, i) => el("option", { value: String(i), text: ssShow(c).replaceAll('"', "") })));
  select.value = String(p.choices.indexOf(value));
  if (owned) select.disabled = true;
  select.addEventListener("change", () => {
    const next = p.choices[Number(select.value)];
    SS.bad.delete(p.name);
    if (ssSame(next, base)) delete SS.edits[p.name]; else SS.edits[p.name] = next;
    ssBadge(); renderSolveSettings();
  });
  const seeded = p.name in SS.view.seed && !ssSame(base, p.default);
  return el("label", { class: "sb-num" + (changed ? " changed" : seeded ? " set" : "") + (owned ? " locked" : ""),
    title: owned ? `${p.name}: ${owned}` : ssTitle(p) },
    el("span", { class: "sb-name", text: p.name }), select, el("span", { class: "sb-sub", text: owned || ssSub(p, base) }));
}

function ssField(p) {
  const base = ssBase(p), owned = SS.view.owned[p.name];
  const input = el("input", { spellcheck: "false", autocomplete: "off", placeholder: base === null ? "none" : "" });
  input.value = ssText(p.name in SS.edits ? SS.edits[p.name] : base);
  if (owned) input.disabled = true;
  const sub = el("span", { class: "sb-sub" });
  const box = el("label", { class: "sb-num", title: owned ? `${p.name}: ${owned}` : ssTitle(p) }, el("span", { class: "sb-name", text: p.name }), input, sub);
  const paint = (err) => {
    const changed = p.name in SS.edits, seeded = p.name in SS.view.seed && !ssSame(base, p.default);
    box.className = "sb-num" + (changed ? " changed" : seeded ? " set" : "") + (err ? " bad" : "") + (owned ? " locked" : "");
    sub.textContent = owned || err || ssSub(p, base);
  };
  input.addEventListener("blur", () => { if (!input.value.trim() && !(p.name in SS.edits)) input.value = ssText(base); });
  input.addEventListener("input", () => {
    // Emptied: back to its current value, unless it takes none.
    if (!input.value.trim() && base !== null && p.type !== "any") {
      SS.bad.delete(p.name); delete SS.edits[p.name]; paint(""); ssBadge(); ssFooter(); return;
    }
    const r = ssParse(input.value);
    const err = r.bad || (r.inf ? "use none for no limit" : ssCheck(p, r.v));
    SS.bad.delete(p.name);
    if (err) { SS.bad.add(p.name); delete SS.edits[p.name]; }
    else if (ssSame(r.v, base)) delete SS.edits[p.name];
    else SS.edits[p.name] = r.v;
    paint(err); ssBadge(); ssFooter();
  });
  paint(SS.bad.has(p.name) ? "fix this value" : "");
  return box;
}

function ssFooter() {
  const n = Object.keys(SS.edits).length;
  $("ss-total").textContent = n ? `${n} change${n === 1 ? "" : "s"}` : "No changes";
  $("ss-note").textContent = SS.bad.size ? `Fix ${[...SS.bad].join(", ")}: those values are not kept.`
    : n ? "Used by the next Run (as the seed's extra settings) and Orchestrate (written into the prompt's seed script)." : "";
  $("ss-reset").disabled = !n && !SS.bad.size;
  ssPresetButtons();
}

function setupSolveSettings() {
  $("ss-open").addEventListener("click", openSolveSettings);
  $("ss-close").addEventListener("click", () => $("solve-dialog").close());
  $("ss-done").addEventListener("click", () => $("solve-dialog").close());
  $("ss-reset").addEventListener("click", () => { ssReset(); renderSolveSettings(); });
  $("ss-preset").addEventListener("change", () => {
    if ($("ss-preset").value) $("ss-name").value = $("ss-preset").value;
    ssPresetButtons();
  });
  $("ss-name").addEventListener("input", ssPresetButtons);
  $("ss-name").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); ssSavePreset(); } });
  $("ss-load").addEventListener("click", ssLoadSelected);
  $("ss-save").addEventListener("click", ssSavePreset);
  $("ss-delete").addEventListener("click", ssDeleteSelected);
  $("ss-import").addEventListener("click", () => $("ss-file").click());
  $("ss-file").addEventListener("change", (e) => ssImportFile(e.target.files && e.target.files[0]));
  $("ss-export").addEventListener("click", ssExportFile);
  let timer = 0;
  $("ss-search").addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(renderSolveSettings, 120); });
  $("ss-only").addEventListener("change", renderSolveSettings);
  ssBadge();
}

// ---------- path completion (the run folder and model fields) ----------
// Lists folders (and, unless dirs, model files) under what is typed. Tab completes
// the common prefix (or takes the highlighted entry), arrows move, Enter takes, Esc
// closes; taking a folder lists its contents. With recent, an empty field lists
// those paths, and taking one calls onPick.
function pathComplete(input, list, { dirs = false, recent = null, onPick = null } = {}) {
  let items = [], on = -1, seq = 0, timer = 0;
  const folder = '<svg viewBox="0 0 16 16"><path d="M1.5 4.5v8h13v-6.5h-7l-1.5-1.5z"/></svg>';
  const file = '<svg viewBox="0 0 16 16"><path d="M3.5 1.5h6l3 3v10h-9z M9.5 1.5v3h3"/></svg>';
  const show = (open) => { list.hidden = !open; input.setAttribute("aria-expanded", open ? "true" : "false"); };
  const highlight = (i) => {
    on = i;
    [...list.querySelectorAll(".ac-item")].forEach((n, k) => n.classList.toggle("on", k === on));
    const n = list.querySelectorAll(".ac-item")[on]; if (n) n.scrollIntoView({ block: "nearest" });
  };
  const render = (r) => {
    items = r.entries || []; on = -1;
    list.replaceChildren(...items.map((e, k) => {
      const n = el("div", { class: "ac-item" + (e.dir ? " dir" : ""), role: "option" });
      n.innerHTML = e.dir ? folder : file;
      n.append(el("span", { class: "ac-name", text: e.name + (e.dir && !e.final ? "/" : "") }));
      n.addEventListener("mousedown", (ev) => { ev.preventDefault(); take(k); });
      return n;
    }));
    if (r.title) list.prepend(el("div", { class: "ac-note", text: r.title }));
    if (r.more) list.append(el("div", { class: "ac-note", text: `and ${r.more} more: type to narrow` }));
    if (!items.length && r.base) list.append(el("div", { class: "ac-note", text: dirs ? "no folders here" : "no folders or model files here" }));
    show(document.activeElement === input && (items.length > 0 || !!r.base));
  };
  const fetchNow = async () => {
    const mine = ++seq, value = input.value;
    if (!value.trim() && recent) {
      const paths = recent();
      return render({ title: paths.length ? "Recent" : "", entries: paths.map((d) => ({ path: d, name: d, dir: true, final: true })) });
    }
    if (!/^[\/~]/.test(value)) { items = []; show(false); return; }
    try { const r = await get("/api/complete", { path: value, dirs: dirs ? 1 : 0 }); if (mine === seq) render(r); } catch { /* server away */ }
  };
  const refresh = () => { clearTimeout(timer); timer = setTimeout(fetchNow, 120); };
  const take = (k) => {
    const e = items[k]; if (!e) return;
    input.value = e.path; input.dispatchEvent(new Event("change"));
    if (e.dir && !e.final) fetchNow(); else { items = []; show(false); if (onPick) onPick(e.path); }
  };
  const common = () => {
    let p = items[0].path;
    for (const e of items) while (!e.path.startsWith(p)) p = p.slice(0, -1);
    return p;
  };
  input.addEventListener("input", refresh);
  input.addEventListener("focus", refresh);
  if (input.form) input.form.addEventListener("submit", () => { clearTimeout(timer); seq++; items = []; show(false); });
  input.addEventListener("blur", () => { clearTimeout(timer); seq++; show(false); });
  input.addEventListener("keydown", (ev) => {
    const open = !list.hidden && items.length > 0;
    if (ev.key === "ArrowDown" || ev.key === "ArrowUp") {
      if (!open) { if (ev.key === "ArrowDown") { ev.preventDefault(); fetchNow(); } return; }
      ev.preventDefault();
      const d = ev.key === "ArrowDown" ? 1 : -1;
      highlight((on + d + items.length) % items.length);
    } else if (ev.key === "Tab" && !ev.shiftKey && open) {
      ev.preventDefault();
      if (on >= 0) return take(on);
      if (items.length === 1) return take(0);
      const p = common();
      if (p.length > input.value.length) { input.value = p; fetchNow(); } else highlight(0);
    } else if (ev.key === "Enter" && open && on >= 0) {
      ev.preventDefault(); take(on);
    } else if (ev.key === "Escape" && !list.hidden) {
      ev.preventDefault(); show(false);
    }
  });
}

// ---------- start ----------
async function main() {
  // Start blank: drop what earlier versions stored, and undo the browser's restoring of field values on reload.
  for (const k of Object.keys(localStorage)) if (k.startsWith("cognito.")) localStorage.removeItem(k);
  document.querySelectorAll("form").forEach((f) => f.reset());
  $("model-path").value = "";
  const fromUrl = new URLSearchParams(location.search).get("dir");
  if (location.search) history.replaceState(null, "", location.pathname);
  try { S.config = await get("/api/config"); } catch (e) { setConn(false, "server unreachable"); return; }
  initBackends();
  setupSettings(); setupAgent(); setupSolveSettings(); setupPanels();
  pathComplete($("model-path"), $("model-ac"));
  pathComplete($("dir-input"), $("dir-ac"), { dirs: true, recent: recentDirs, onPick: openDir });
  $("agent-hide").addEventListener("click", () => setAgentHidden(true));
  $("agent-show").addEventListener("click", () => setAgentHidden(false));
  $("zoom-reset").addEventListener("click", () => setView(null));
  document.querySelectorAll("#legend [data-series]").forEach((b) => b.addEventListener("click", () => {
    const k = b.dataset.series; S.hide.has(k) ? S.hide.delete(k) : S.hide.add(k); b.classList.toggle("off", S.hide.has(k)); drawCharts(); }));
  for (const [kpiId, popId, render] of KPI_POPS) {
    const fn = toggleKpiPopup(kpiId, popId, render);
    $(kpiId).addEventListener("click", fn);
    $(kpiId).addEventListener("keydown", fn);
  }
  document.addEventListener("click", (e) => {
    if (!e.target.closest || !e.target.closest(".kpi-pop")) closeKpiPopups();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeKpiPopups(); });
  $("all-feeds-toggle").addEventListener("click", () => {
    S.allFeeds = !S.allFeeds;
    const b = $("all-feeds-toggle");
    b.classList.toggle("on", S.allFeeds);
    b.setAttribute("aria-pressed", String(S.allFeeds));
    drawCharts();
  });
  $("log-select").addEventListener("change", (e) => { S.log = e.target.value; pollSeries(); pollLog(); pollFeedLogs(); });
  $("table-toggle").addEventListener("click", () => { const h = $("series-table"); h.hidden = !h.hidden; $("table-toggle").textContent = h.hidden ? "Table" : "Hide table"; drawCharts(); });
  $("dir-form").addEventListener("submit", (e) => { e.preventDefault(); openDir($("dir-input").value); });
  window.addEventListener("resize", () => { clearTimeout(main.r); main.r = setTimeout(drawCharts, 150); });
  const start = fromUrl || S.config.default_dir;
  if (start) openDir(start); else { $("empty").hidden = false; setConn(true, "no run folder open"); }
  setInterval(pollState, 3000); setInterval(pollLive, 1000); setInterval(pollSeries, 5000); setInterval(pollLog, 4000); setInterval(pollFeedLogs, 4000); setInterval(pollAgent, 2000);
}
main();
