"use strict";
// Jaddle COGNITO console. Polls the local server; every value from the run folder
// or the agent is inserted as text (or through the escaping markdown renderer).

const $ = (id) => document.getElementById(id);
const S = { dir: "", config: null, state: null, live: null, series: null, range: "focus", log: "",
            agentOffset: 0, agentDir: "", tools: new Map(), timers: [] };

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
function recentDirs() { try { return JSON.parse(localStorage.getItem("cognito.dirs") || "[]"); } catch { return []; } }
function openDir(dir) {
  dir = dir.trim(); if (dir.length > 1) dir = dir.replace(/\/+$/, ""); if (!dir) return;
  S.dir = dir; S.log = ""; S.live = null; S.agentOffset = 0; S.agentDir = ""; S.tools.clear();
  $("transcript").replaceChildren(); $("dir-input").value = dir;
  if (dir !== S.lastDir) $("model-path").value = "";
  S.lastDir = dir;
  const dirs = [dir, ...recentDirs().filter((d) => d !== dir)].slice(0, 12);
  localStorage.setItem("cognito.dirs", JSON.stringify(dirs));
  history.replaceState(null, "", "?dir=" + encodeURIComponent(dir));
  refreshAll();
}
async function refreshAll() { await Promise.allSettled([pollState(), pollLive(), pollSeries(), pollLog(), pollAgent()]); }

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
  try { const live = await get("/api/live", { dir }); if (dir === S.dir) { S.live = live; renderKpis(); } } catch { /* shown by pollState */ }
}

function renderKpis() {
  const lv = S.live, row = lv && lv.row, done = lv && lv.done;
  const set = (id, text) => { $(id).textContent = text; };
  if (!row) {
    for (const k of ["inc", "bound", "gap", "nodes", "frozen", "run"]) { set("k-" + k, "—"); set(`k-${k}-sub`, ""); }
    if (lv) set("k-run-sub", lv.log ? `waiting for progress rows in ${lv.log}` : "no jaddle_run*.log yet");
    return;
  }
  const [t, rowBound, rowInc, rowGap, nodes, open, fromHighs] = row;
  const inc = done && done.objective !== null ? done.objective : rowInc;
  const bound = done && done.bound !== null ? done.bound : rowBound;
  const has = (x) => x !== null && x !== undefined;
  const gapPct = done && has(inc) && has(bound) ? 100 * Math.abs(inc - bound) / Math.max(Math.abs(inc), 1e-9) : rowGap;
  const sense = has(inc) && has(bound) ? (bound <= inc ? "minimise" : "maximise") : "";
  set("k-inc", fmtNum(inc));
  set("k-inc-sub", [`${lv.incumbents} found`, sense].filter(Boolean).join(" · "));
  set("k-bound", fmtNum(bound));
  set("k-bound-sub", done ? "final" : fromHighs ? "from HiGHS" : "from the tree");
  set("k-gap", fmtPct(gapPct));
  set("k-gap-sub", has(inc) && has(bound) ? "abs " + fmtNum(Math.abs(inc - bound), 4) : "");
  set("k-nodes", fmtInt(nodes));
  set("k-nodes-sub", `${fmtInt(open)} open` + (has(lv.rate) && !done ? ` · ${lv.rate.toFixed(1)}/s` : ""));
  set("k-frozen", has(lv.bound_since) ? fmtDur(t - lv.bound_since) : "—");
  set("k-frozen-sub", has(lv.bound_since) ? `since ${fmtClock(lv.bound_since)}` : "");
  set("k-run", fmtDur(t));
  const alive = !!(S.state && S.state.processes && S.state.processes.some((p) => p.role === "jaddle"));
  set("k-run-sub", `${done ? done.status : alive ? "running" : "stopped"} · log ${ago(lv.mtime)}`);
}

function renderState(st) {
  const exists = st.exists, hasStatus = exists && st.status;
  $("empty").hidden = !!hasStatus;
  $("empty-text").textContent = !exists ? "This folder does not exist yet. Start a solve with Claude and it will be created." :
    hasStatus ? "" : "No status.json here yet. Start Jaddle or let Claude orchestrate the solve.";
  $("kpis").hidden = $("bounds-card").hidden = !hasStatus && !(exists && st.logs.length);
  if (!exists) { renderAgentForm(st); return; }
  const s = st.status || {}, alive = st.processes.some((p) => p.role === "jaddle");
  renderKpis();

  // alerts
  $("alerts").replaceChildren(...st.alerts.map((a) => el("div", { class: "alert " + a.level }, icon(a.level), el("span", { text: a.text }))));

  renderTree(s);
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
  $("j-start").disabled = alive; $("j-stop").disabled = !alive;
  $("run-jaddle").disabled = alive;
  $("run-jaddle").title = alive ? "Jaddle is running in this run folder" : "Start Jaddle in this run folder (resume and extra settings: Steer › Jaddle)";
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

function renderTree(s) {
  $("tree-phase").textContent = [s.phase, s.status].filter(Boolean).join(" · ");
  const h = s.bound_holder || {}, iq = s.incumbent_queue || {}, nq = s.node_queue || {};
  const rows = [
    ["Bound holder", h.source ? `${h.source}${h.node != null ? ` · node ${h.node}` : ""}${h.depth != null ? ` · depth ${h.depth}` : ""}${h.pushes != null ? ` · pushes ${h.pushes}` : ""}` : "—"],
    ["Search bound", fmtNum(s.search_bound)],
    ["Parked", s.parked ? `yes (${fmtDur(s.parked_seconds)})` : "no"],
    ["Device wait share", s.time && s.time.device_wait_share != null ? fmtPct(s.time.device_wait_share * 100) : "—"],
    ["Incumbent queue", iq.received !== undefined ? `${iq.received} received · ${iq.accepted} accepted · ${iq.rejected} rejected` : "—"],
    ["Node queue", nq.published !== undefined ? `${nq.published} published · ${nq.applied} applied · ${nq.nodes_pruned} pruned · ${nq.stale} stale` : "—"],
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
    el("td", {}, el("span", { class: "src", text: p.source, title: legend[p.source] || "external worker" })),
    el("td", { class: "muted", text: ago(p.t) }),
    el("td", { class: "act" }, el("button", { class: "btn", text: "Resend", title: "Copy to inbox/inc for the IncumbentQueue",
      onclick: () => post("/api/resend", { file: p.file }).then(() => toast("Sent to the IncumbentQueue")).catch((e) => toast(e.message, true)) }))));
  $("pool-table").replaceChildren(el("thead", {}, head), el("tbody", {}, ...rows));
}

function renderNodes(st) {
  $("nodes-count").textContent = `${fmtInt(st.nodes.count)} files${S.config && !S.config.numpy ? " · install numpy for bounds" : ""}`;
  const head = el("tr", {}, el("th", { text: "Node" }), el("th", { class: "num", text: "Bound" }), el("th", { class: "num", text: "Depth" }), el("th", { text: "Published" }), el("th", {}));
  const rows = st.nodes.recent.map((n) => el("tr", {},
    el("td", { text: n.id }), el("td", { class: "num", text: fmtNum(n.bound) }), el("td", { class: "num", text: n.depth ?? "—" }),
    el("td", { class: "muted", text: ago(n.t) }),
    el("td", { class: "act" }, el("button", { class: "btn", text: "Claim…", onclick: () => {
      selectTab("claim"); $("claim-id").value = n.id; $("claim-bound").focus(); } }))));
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
    el("td", {}, el("span", { class: "role " + p.role, text: p.role })), el("td", { class: "num", text: p.pid }),
    el("td", { class: "num", text: p.cpu.toFixed(0) + "%" }), el("td", { class: "num", text: p.rss_gb.toFixed(1) + " GB" }),
    el("td", { class: "num", text: fmtDur(p.elapsed) }), el("td", { class: "args", text: p.args }),
    el("td", { class: "act" }, p.role === "worker" ? el("button", { class: "btn btn-danger", text: "Stop", onclick: () => {
      if (confirm(`Send SIGTERM to ${p.pid}?\n${p.args.slice(0, 200)}`))
        post("/api/process/signal", { pid: p.pid, sig: "TERM" }).then(() => toast(`SIGTERM sent to ${p.pid}`)).catch((e) => toast(e.message, true)); } }) : null)));
  $("proc-table").replaceChildren(el("thead", {}, head), el("tbody", {}, ...(rows.length ? rows : [el("tr", {}, el("td", { colspan: 7, class: "muted", text: "No processes are working on this run." }))])));
}

function renderInbox(inbox) {
  const p = inbox.pending, items = [];
  const waiting = p.inc + p.set + p.claims;
  if (waiting) items.push(el("li", {}, el("span", { class: "k", text: "pending" }), el("span", { class: "v", text: `${p.inc} incumbents · ${p.set} settings · ${p.claims} claims waiting for the bridge` })));
  for (const r of inbox.recent) {
    const kind = r.name.endsWith(".npy") ? "incumbent" : r.body && "id" in r.body ? "claim" : "setting";
    items.push(el("li", {}, el("span", { class: "k", text: kind }),
      el("span", { class: "v", text: r.body ? JSON.stringify(r.body) : r.name, title: r.name }), el("span", { class: "t", text: ago(r.t) })));
  }
  $("inbox-list").replaceChildren(...(items.length ? items : [el("li", { class: "muted", text: "Nothing yet." })]));
}

// ---------- charts ----------
async function pollSeries() {
  if (!S.dir) return;
  try { S.series = await get("/api/series", { dir: S.dir, log: S.log }); drawCharts(); } catch { /* shown by pollState */ }
}

const NS = "http://www.w3.org/2000/svg";
const svgEl = (tag, attrs = {}) => { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); return e; };
function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || Math.abs(hi) || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || 10 * mag;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toPrecision(12)); return out;
}
function timeTicks(tmax, n = 6) {
  const steps = [10, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 14400, 28800];
  const step = steps.find((s) => tmax / s <= n) || 86400; const out = [];
  for (let v = 0; v <= tmax; v += step) out.push(v); return out;
}
const M = { l: 92, r: 14, t: 10, b: 22 };

function drawCharts() {
  const sr = S.series, svgB = $("chart-bounds"), svgG = $("chart-gap");
  svgB.replaceChildren(); svgG.replaceChildren();
  const pts = (sr && sr.points) || [];
  renderSeriesTable(pts);
  const W = svgB.clientWidth || 800, H = svgB.clientHeight || 280, HG = svgG.clientHeight || 110;
  if (pts.length < 2) {
    svgB.append(svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", class: "empty-text" }));
    svgB.lastChild.textContent = sr && sr.log ? "Waiting for progress rows in the log…" : "No jaddle_run*.log in this folder yet.";
    return;
  }
  const tmax = Math.max(pts[pts.length - 1][0], 1);
  const x = (t) => M.l + (W - M.l - M.r) * t / tmax;

  // y range: focus on the final gap, or everything finite
  const last = pts[pts.length - 1];
  let lo, hi;
  const vals = pts.flatMap((p) => [p[1], p[2]]).filter((v) => v !== null);
  if (S.range === "focus" && last[1] !== null && last[2] !== null) {
    const w = Math.max(Math.abs(last[2] - last[1]), Math.abs(last[2]) * 1e-6, 1e-9);
    lo = Math.min(last[1], last[2]) - 0.8 * w; hi = Math.max(last[1], last[2]) + 0.8 * w;
  } else { lo = Math.min(...vals); hi = Math.max(...vals); const pad = (hi - lo) * 0.05 || 1; lo -= pad; hi += pad; }
  const y = (v) => M.t + (H - M.t - M.b) * (1 - (v - lo) / (hi - lo));

  const defs = svgEl("defs");
  const clip = svgEl("clipPath", { id: "clipB" }); clip.append(svgEl("rect", { x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b })); defs.append(clip);
  // the band shades from the incumbent's side (orange) to the bound's side (blue)
  const flip = S.state && S.state.minimise === false;
  const grad = svgEl("linearGradient", { id: "gapFill", gradientUnits: "userSpaceOnUse", x1: 0, x2: 0,
                                         y1: flip ? H - M.b : M.t, y2: flip ? M.t : H - M.b });
  grad.append(svgEl("stop", { offset: "0", "stop-color": "#e8730c", "stop-opacity": "0.14" }), svgEl("stop", { offset: "1", "stop-color": "#1f63d6", "stop-opacity": "0.14" }));
  defs.append(grad); svgB.append(defs);

  axes(svgB, niceTicks(lo, hi), y, W, H, (v) => fmtNum(v, 4), timeTicks(tmax), x);
  const plot = svgEl("g", { "clip-path": "url(#clipB)" }); svgB.append(plot);
  // gap band between the two step lines
  let band = "";
  for (let i = 0; i < pts.length - 1; i++) {
    const [t, b, u] = pts[i]; if (b === null || u === null) continue;
    const x0 = x(t), x1 = x(pts[i + 1][0]);
    band += `M${x0},${y(u)}H${x1}V${y(b)}H${x0}Z`;
  }
  plot.append(svgEl("path", { d: band, fill: "url(#gapFill)" }));
  plot.append(svgEl("path", { d: stepPath(pts, 1, x, y), class: "s-bound" }));
  plot.append(svgEl("path", { d: stepPath(pts, 2, x, y), class: "s-inc" }));
  for (const [t, src, v] of sr.events) {
    const c = svgEl("circle", { cx: x(t), cy: y(v), r: 4, class: "ev" });
    const title = svgEl("title"); title.textContent = `${fmtNum(v)} · ${sr.legend[src] || src} · ${fmtClock(t)}`; c.append(title); plot.append(c);
  }

  // gap chart, log scale
  const gaps = pts.map((p) => p[3]).filter((g) => g !== null && g > 0);
  if (gaps.length) {
    const glo = Math.log10(Math.min(...gaps)) - 0.1, ghi = Math.log10(Math.max(...gaps)) + 0.1;
    const yg = (g) => M.t + (HG - M.t - M.b) * (1 - (Math.log10(g) - glo) / (ghi - glo || 1));
    const decades = []; for (let d = Math.ceil(glo); d <= Math.floor(ghi); d++) decades.push(d);
    const ticks = decades.length >= 2 ? decades.map((d) => 10 ** d) : [10 ** glo * 1.1, 10 ** ((glo + ghi) / 2), 10 ** ghi / 1.1];
    axes(svgG, ticks, yg, W, HG, (g) => (g >= 1 ? g.toFixed(0) : g.toPrecision(1)) + "%", timeTicks(tmax), x);
    svgG.append(svgEl("path", { d: stepPath(pts.map((p) => [p[0], p[3] > 0 ? p[3] : null]), 1, x, yg), class: "s-gap" }));
  }
  // hover layer, shared by both charts
  for (const [svg, h] of [[svgB, H], [svgG, HG]]) {
    const line = svgEl("line", { class: "cross", y1: M.t, y2: h - M.b, visibility: "hidden" }); svg.append(line);
    const hit = svgEl("rect", { x: M.l, y: 0, width: W - M.l - M.r, height: h, fill: "transparent" }); svg.append(hit);
    hit.addEventListener("pointermove", (e) => hover(e, svg, pts, x, tmax, W));
    hit.addEventListener("pointerleave", () => { $("tooltip").hidden = true; document.querySelectorAll(".cross").forEach((c) => c.setAttribute("visibility", "hidden")); });
  }
}
function stepPath(pts, k, x, y) {
  let d = "", open = false;
  for (const p of pts) {
    const v = p[k];
    if (v === null) { open = false; continue; }
    const px = x(p[0]), py = y(v);
    if (!open) { d += `M${px},${py}`; open = true; } else d += `H${px}V${py}`;
  }
  return d;
}
function axes(svg, yt, y, W, H, fy, xt, x) {
  const grid = svgEl("g", { class: "grid" }), ax = svgEl("g", { class: "axis" });
  for (const v of yt) {
    const py = y(v); if (py < M.t - 1 || py > H - M.b + 1) continue;
    grid.append(svgEl("line", { x1: M.l, x2: W - M.r, y1: py, y2: py }));
    const t = svgEl("text", { x: M.l - 8, y: py + 4, "text-anchor": "end" }); t.textContent = fy(v); ax.append(t);
  }
  for (const v of xt) { const t = svgEl("text", { x: x(v), y: H - 4, "text-anchor": "middle" }); t.textContent = fmtClock(v); ax.append(t); }
  svg.append(grid, ax);
}
function hover(e, svg, pts, x, tmax, W) {
  const rect = svg.getBoundingClientRect();
  const t = (e.clientX - rect.left - M.l) / (W - M.l - M.r) * tmax;
  let lo = 0, hi = pts.length - 1;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (pts[mid][0] <= t) lo = mid; else hi = mid - 1; }
  const p = pts[lo], px = x(p[0]);
  document.querySelectorAll(".cross").forEach((c) => { c.setAttribute("x1", px); c.setAttribute("x2", px); c.setAttribute("visibility", "visible"); });
  const tip = $("tooltip"), wrap = $("chart-wrap").getBoundingClientRect();
  const row = (cls, value, label) => el("div", { class: "tt-row" }, cls ? el("i", { class: "line-key " + cls }) : null, el("b", { text: value }), el("span", { text: label }));
  tip.replaceChildren(el("div", { class: "tt-time", text: fmtClock(p[0]) + " into the run" }),
    row("key-inc", fmtNum(p[2]), "incumbent"), row("key-bound", fmtNum(p[1]), p[6] ? "bound (HiGHS)" : "bound"),
    row(null, fmtPct(p[3]), "gap"), row(null, `${fmtInt(p[4])} / ${fmtInt(p[5])}`, "nodes / open"));
  tip.hidden = false;
  const left = e.clientX - wrap.left + 16;
  tip.style.left = (left + 200 > wrap.width ? left - 230 : left) + "px";
  tip.style.top = Math.max(0, e.clientY - wrap.top - 40) + "px";
}
function renderSeriesTable(pts) {
  const host = $("series-table"); if (host.hidden) return;
  const head = el("tr", {}, ...["Time", "Incumbent", "Bound", "Gap", "Nodes", "Open"].map((h, i) => el("th", { class: i ? "num" : "", text: h })));
  const rows = pts.slice(-300).reverse().map((p) => el("tr", {}, el("td", { text: fmtClock(p[0]) }), el("td", { class: "num", text: fmtNum(p[2]) }),
    el("td", { class: "num", text: fmtNum(p[1]) }), el("td", { class: "num", text: fmtPct(p[3]) }), el("td", { class: "num", text: fmtInt(p[4]) }), el("td", { class: "num", text: fmtInt(p[5]) })));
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

// ---------- steering ----------
function selectTab(name) {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("on", t.dataset.tab === name));
  for (const n of ["setting", "claim", "jaddle"]) $("f-" + n).hidden = n !== name;
}
function setupSettings() {
  const sel = $("set-name"), live = S.config.live;
  const groups = { search: el("optgroup", { label: "Search" }), heuristic: el("optgroup", { label: "Heuristics (on/off)" }) };
  for (const s of live) groups[s.group].append(el("option", { value: s.name, text: s.name }));
  sel.replaceChildren(groups.search, groups.heuristic);
  const update = () => {
    const s = live.find((x) => x.name === sel.value); if (!s) return;
    const wrap = $("set-value-wrap"); const old = $("set-value");
    const input = s.type === "bool"
      ? el("select", { id: "set-value" }, el("option", { value: "true", text: "true (on)" }), el("option", { value: "false", text: "false (off)" }))
      : el("input", { id: "set-value", autocomplete: "off", inputmode: "decimal", placeholder: s.nullable ? "empty for none" : "" });
    old.replaceWith(input);
    $("set-hint").textContent = `${s.type}${s.min !== null ? `, at least ${s.min}` : ""}${s.nullable ? ", may be none" : ""}. Applied by Jaddle between batches; a setting that isn't live needs a restart from the checkpoint.`;
  };
  sel.addEventListener("change", update); update();
  $("f-setting").addEventListener("submit", (e) => {
    e.preventDefault();
    post("/api/settings", { name: sel.value, value: $("set-value").value })
      .then(() => { toast(`${sel.value} sent to the SettingsQueue`); pollState(); }).catch((x) => toast(x.message, true));
  });
  $("f-claim").addEventListener("submit", (e) => {
    e.preventDefault();
    const close = $("claim-close").checked, id = $("claim-id").value;
    if (!confirm(close ? `Close node ${id}? Jaddle will not check this.` : `Claim bound ${$("claim-bound").value} for node ${id}? Jaddle will not check this.`)) return;
    post("/api/claim", { id, close, bound: $("claim-bound").value })
      .then(() => { toast("Claim submitted to the NodeQueue"); pollState(); }).catch((x) => toast(x.message, true));
  });
  $("claim-close").addEventListener("change", (e) => ($("claim-bound").disabled = e.target.checked));
  const startJaddle = () => {
    if (!S.dir) { toast("Open a run folder first", true); $("dir-input").focus(); return; }
    post("/api/jaddle/start", { model_path: $("model-path").value.trim(), resume: $("j-resume").checked, extra: $("j-extra").value.trim() })
      .then((r) => { toast(`Jaddle started, logging to ${r.log}`); S.log = ""; setTimeout(refreshAll, 1500); }).catch((x) => toast(x.message, true));
  };
  $("f-jaddle").addEventListener("submit", (e) => { e.preventDefault(); startJaddle(); });
  $("run-jaddle").addEventListener("click", startJaddle);
  $("j-stop").addEventListener("click", () => {
    if (!confirm("Send SIGINT to Jaddle? It writes its checkpoint and stops.")) return;
    post("/api/jaddle/stop", {}).then(() => toast("SIGINT sent: wait for DONE in the log")).catch((x) => toast(x.message, true));
  });
}

// ---------- the agent ----------
function agentValues() {
  return { model_path: $("model-path").value.trim(), budget_minutes: +$("a-budget").value, cadence: +$("a-cadence").value,
           model: $("a-model").value, effort: $("a-effort").value, permission_mode: $("a-perm").value,
           max_budget_usd: $("a-cap").value ? +$("a-cap").value : null, nudge: $("a-nudge").checked, guidance: $("a-guidance").value };
}
function saveAgentPrefs() { const v = agentValues(); delete v.guidance; localStorage.setItem("cognito.agent", JSON.stringify(v)); }
function loadAgentPrefs() {
  let v = {}; try { v = JSON.parse(localStorage.getItem("cognito.agent") || "{}"); } catch { /* none */ }
  if (v.budget_minutes) $("a-budget").value = v.budget_minutes;
  if (v.cadence) $("a-cadence").value = v.cadence;
  for (const [k, id] of [["model", "a-model"], ["effort", "a-effort"], ["permission_mode", "a-perm"]]) if (v[k]) $(id).value = v[k];
  if (v.max_budget_usd) $("a-cap").value = v.max_budget_usd;
  if (v.nudge === false) $("a-nudge").checked = false;
  S.lastModelPath = v.model_path || "";
}

function renderAgentForm(st) {
  if (!$("model-path").value) $("model-path").value = st.model_path || S.lastModelPath || "";
  updateJoin();
}
const jaddleAlive = () => !!(S.state && S.state.processes && S.state.processes.some((p) => p.role === "jaddle"));
function updateJoin() {
  const ok = S.config && S.config.claude, alive = jaddleAlive();
  $("a-join").disabled = !ok || !alive;
  $("a-join").title = !ok ? "The claude CLI was not found on the server's PATH"
    : alive ? "Start a Claude session that picks up the Jaddle run already going in this folder" : "Jaddle is not running in this run folder";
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
  if (!a) { show.dataset.status = ""; show.title = "Show the Claude panel"; pill.hidden = true; run.hidden = true; composer.hidden = true; $("agent-form").hidden = false; $("agent-sub").replaceChildren("Orchestrates the solve from ", el("code", { text: "prompt_template.md" })); return; }
  const status = a.alive ? (a.busy ? "working" : "idle") : (a.crashed ? "crashed" : "ended");
  pill.hidden = false; pill.className = "pill " + status;
  pill.textContent = { working: "Working", idle: "Idle, awaiting you", ended: "Ended", crashed: "Driver stopped" }[status];
  show.dataset.status = status; show.title = `Show the Claude panel (${pill.textContent.toLowerCase()})`;
  $("agent-sub").textContent = `${a.model_resolved || a.model} · effort ${a.effort} · ${a.permission_mode}`;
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
    case "launch": sys(ev.resume ? "Session resumed" : "Launching Claude Code…"); break;
    case "init": sys(`Session started · ${ev.model || ""} · ${ev.mode || ""}`); break;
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
  loadAgentPrefs();
  // join: pick up the Jaddle run already going in this folder instead of starting one.
  const startAgent = async (join) => {
    const v = { ...agentValues(), join };
    if (!S.dir) { toast("Open a run folder first", true); $("dir-input").focus(); return; }
    if (!$("agent-form").reportValidity()) return;
    if (join && !jaddleAlive()) { toast("Jaddle is not running in this run folder: use Run or Orchestrate", true); return; }
    if (!v.model_path && !join) { toast("Give the model path in the top bar", true); $("model-path").focus(); return; }
    if (v.permission_mode === "bypassPermissions" && !confirm("Bypass mode runs every command without any check. Continue?")) return;
    const what = join ? "join the running Jaddle solve" : `solve ${v.model_path}`;
    if (!confirm(`Start a Claude session to ${what} for ${v.budget_minutes} min?\nIt runs Claude Code headless (billed to your Claude account) until the budget is spent or you end it.`)) return;
    saveAgentPrefs(); $("a-start").disabled = $("a-join").disabled = true;
    try {
      await post("/api/agent/start", v);
      delete $("a-new").dataset.wantNew; toast(join ? "Claude is jumping in…" : "Claude is starting…");
      S.agentOffset = 0; S.tools.clear(); $("transcript").replaceChildren();
      setTimeout(refreshAll, 1200);
    } catch (x) { toast(x.message, true); } finally { $("a-start").disabled = !S.config.claude; updateJoin(); }
  };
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
    if (!confirm("End the Claude session? The Jaddle run and any workers it started keep running.")) return;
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
function setAgentHidden(hidden) {
  document.body.classList.toggle("agent-hidden", hidden);
  $("agent-show").hidden = !hidden;
  localStorage.setItem("cognito.agentHidden", hidden ? "1" : "");
  if (!hidden) { const tr = $("transcript"); tr.scrollTop = tr.scrollHeight; }
  drawCharts();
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
  try { S.config = await get("/api/config"); } catch (e) { setConn(false, "server unreachable"); return; }
  if (!S.config.claude) { $("a-start").disabled = $("a-join").disabled = true; $("a-hint").textContent = "The claude CLI was not found on the server's PATH."; }
  setupSettings(); setupAgent();
  pathComplete($("model-path"), $("model-ac"));
  pathComplete($("dir-input"), $("dir-ac"), { dirs: true, recent: recentDirs, onPick: openDir });
  $("agent-hide").addEventListener("click", () => setAgentHidden(true));
  $("agent-show").addEventListener("click", () => setAgentHidden(false));
  if (localStorage.getItem("cognito.agentHidden")) setAgentHidden(true);
  document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => selectTab(t.dataset.tab)));
  document.querySelectorAll(".seg-btn").forEach((b) => b.addEventListener("click", () => {
    S.range = b.dataset.range; document.querySelectorAll(".seg-btn").forEach((x) => x.classList.toggle("on", x === b)); drawCharts(); }));
  $("log-select").addEventListener("change", (e) => { S.log = e.target.value; pollSeries(); pollLog(); });
  $("table-toggle").addEventListener("click", () => { const h = $("series-table"); h.hidden = !h.hidden; $("table-toggle").textContent = h.hidden ? "Table" : "Hide table"; drawCharts(); });
  $("dir-form").addEventListener("submit", (e) => { e.preventDefault(); openDir($("dir-input").value); });
  window.addEventListener("resize", () => { clearTimeout(main.r); main.r = setTimeout(drawCharts, 150); });
  const fromUrl = new URLSearchParams(location.search).get("dir");
  const start = fromUrl || S.config.default_dir || recentDirs()[0];
  if (start) openDir(start); else { $("empty").hidden = false; setConn(true, "no run folder open"); }
  setInterval(pollState, 3000); setInterval(pollLive, 1000); setInterval(pollSeries, 5000); setInterval(pollLog, 4000); setInterval(pollAgent, 2000);
}
main();
