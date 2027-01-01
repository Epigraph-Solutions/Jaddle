//! Dicut inequalities of single-commodity fixed-charge networks, for
//! `jaddle_structure_cuts.Dicut` (which finds the networks and says what the
//! cuts are). For a node set `S`, sinks `K` in it and `D` the demand of `K`
//! less the supply in `S`, the arcs into `S` must bring `D`: each counts its
//! flow, or `min(u, D_a)` times its binary, with `D_a` the demand of `K` that
//! its head reaches inside `S`.
//!
//! The sets: both ends of the minimum cuts between each sink and the origin
//! (the supplies and the outside), and those grown from the sink by the node
//! that sends the most flow into the set.

use std::collections::HashSet;
use std::time::{Duration, Instant};

#[cfg(feature = "python")]
use numpy::PyArray1;
#[cfg(feature = "python")]
use pyo3::prelude::*;

use crate::common::*;

const SUPPORT: f64 = 1e-9;
const FLOW_EPS: f64 = 1e-9;
/// The least violation, relative to the right-hand side.
const MIN_VIOLATION: f64 = 1e-4;
/// Rounding allowance on sums of demands and supplies.
const SUM_SLACK: f64 = 1e-13;

pub(crate) struct Network<'a> {
    /// Nodes; `nodes` itself is the outside.
    pub(crate) nodes: usize,
    pub(crate) demand: &'a [f64],
    pub(crate) tail: &'a [usize],
    /// The arcs into each node.
    pub(crate) into: &'a [Vec<usize>],
    pub(crate) switched: &'a [bool],
    pub(crate) capacity: &'a [f64],
    pub(crate) flow: &'a [f64],
    pub(crate) open: &'a [f64],
}

struct Edge {
    to: usize,
    rev: usize,
    cap: f64,
    /// The capacity at any demand, and the arc (`usize::MAX`: a supply).
    base: f64,
    arc: usize,
    forward: bool,
}

struct FlowGraph {
    start: Vec<usize>,
    edges: Vec<Edge>,
    level: Vec<i32>,
    cursor: Vec<usize>,
}

impl FlowGraph {
    fn new(net: &Network) -> Self {
        let origin = net.nodes;
        let mut raw = Vec::new();
        for v in 0..net.nodes {
            if net.demand[v] < 0.0 {
                raw.push((origin, v, -net.demand[v], usize::MAX));
            }
            for &a in &net.into[v] {
                let shut = net.switched[a] && net.open[a] <= SUPPORT;
                if net.flow[a] > SUPPORT && !shut && net.tail[a] != v {
                    raw.push((net.tail[a], v, net.flow[a], a));
                }
            }
        }
        let mut start = vec![0usize; origin + 2];
        for &(from, to, _, _) in &raw {
            start[from + 1] += 1;
            start[to + 1] += 1;
        }
        for v in 0..=origin {
            start[v + 1] += start[v];
        }
        let mut at = start.clone();
        let mut edges: Vec<Edge> = (0..2 * raw.len())
            .map(|_| Edge { to: 0, rev: 0, cap: 0.0, base: 0.0, arc: usize::MAX, forward: false })
            .collect();
        for (from, to, base, arc) in raw {
            let (f, b) = (at[from], at[to]);
            at[from] += 1;
            at[to] += 1;
            edges[f] = Edge { to, rev: b, cap: 0.0, base, arc, forward: true };
            edges[b] = Edge { to: from, rev: f, cap: 0.0, base: 0.0, arc, forward: false };
        }
        FlowGraph { start, edges, level: vec![-1; origin + 1], cursor: Vec::new() }
    }

    /// Distances to `t` in the residual graph, stopping at `origin`; whether
    /// it was reached. If not, the nodes with a level are those that reach `t`.
    fn levels(&mut self, t: usize, origin: usize) -> bool {
        self.level.fill(-1);
        self.level[t] = 0;
        let mut queue = vec![t];
        let mut q = 0;
        while q < queue.len() {
            let v = queue[q];
            q += 1;
            for k in self.start[v]..self.start[v + 1] {
                let e = &self.edges[k];
                if self.level[e.to] < 0 && self.edges[e.rev].cap > FLOW_EPS {
                    self.level[e.to] = self.level[v] + 1;
                    if e.to == origin {
                        return true;
                    }
                    queue.push(e.to);
                }
            }
        }
        false
    }

    /// Whether less than the demand `need` of `t` can reach it from the
    /// origin (Dinic, in units of `need`). If so the residual graph is that
    /// of a maximum flow, and `level` that of its last search.
    fn short(&mut self, net: &Network, t: usize, need: f64) -> bool {
        for e in &mut self.edges {
            e.cap = 0.0;
            if e.forward {
                let mut cap = e.base;
                if e.arc != usize::MAX && net.switched[e.arc] {
                    cap = cap.min(net.capacity[e.arc].min(need) * net.open[e.arc]);
                }
                e.cap = cap / need;
            }
        }
        let origin = net.nodes;
        let enough = 1.0 - MIN_VIOLATION;
        let mut value = 0.0;
        let mut path: Vec<usize> = Vec::new();
        while self.levels(t, origin) {
            self.cursor.clear();
            self.cursor.extend_from_slice(&self.start);
            path.clear();
            let mut v = origin;
            loop {
                if v == t {
                    let push = path.iter().fold(f64::INFINITY, |p, &k| p.min(self.edges[k].cap));
                    let mut keep = path.len();
                    for (s, &k) in path.iter().enumerate().rev() {
                        let rev = self.edges[k].rev;
                        self.edges[k].cap -= push;
                        self.edges[rev].cap += push;
                        if self.edges[k].cap <= FLOW_EPS {
                            keep = s;
                        }
                    }
                    value += push;
                    if value >= enough {
                        return false;
                    }
                    v = self.edges[self.edges[path[keep]].rev].to;
                    path.truncate(keep);
                    continue;
                }
                let end = self.start[v + 1];
                while self.cursor[v] < end {
                    let e = &self.edges[self.cursor[v]];
                    if e.cap > FLOW_EPS && self.level[e.to] >= 0 && self.level[e.to] + 1 == self.level[v] {
                        break;
                    }
                    self.cursor[v] += 1;
                }
                if self.cursor[v] < end {
                    path.push(self.cursor[v]);
                    v = self.edges[self.cursor[v]].to;
                } else if let Some(back) = path.pop() {
                    v = self.edges[self.edges[back].rev].to;
                    self.cursor[v] += 1;
                } else {
                    break;
                }
            }
        }
        true
    }

    /// The nodes the origin does not reach in the residual graph.
    fn unreached(&self, origin: usize) -> Vec<usize> {
        let mut reached = vec![false; origin + 1];
        reached[origin] = true;
        let mut queue = vec![origin];
        while let Some(v) = queue.pop() {
            for e in &self.edges[self.start[v]..self.start[v + 1]] {
                if e.cap > FLOW_EPS && !reached[e.to] {
                    reached[e.to] = true;
                    queue.push(e.to);
                }
            }
        }
        (0..origin).filter(|&v| !reached[v]).collect()
    }
}

#[derive(Default)]
pub(crate) struct Cuts {
    pub(crate) ptr: Vec<i64>,
    pub(crate) arcs: Vec<i64>,
    /// 0 where the arc's flow is in the cut, else its binary's coefficient.
    pub(crate) coef: Vec<f64>,
    pub(crate) rhs: Vec<f64>,
}

struct Tester<'a, 'b> {
    net: &'b Network<'a>,
    inside: Vec<bool>,
    reach: Vec<f64>,
    /// Scratch of `reach_all`: a bit per sink of the set, by node.
    bits: Vec<u64>,
    seen: HashSet<Vec<(usize, u64)>>,
    cuts: Cuts,
}

impl Tester<'_, '_> {
    /// The demand of `only`, for the nodes of the set that reach it.
    fn reach_one(&mut self, set: &[usize], only: usize) {
        for &v in set {
            self.reach[v] = 0.0;
        }
        let d = self.net.demand[only];
        self.reach[only] = d;
        let mut queue = vec![only];
        while let Some(v) = queue.pop() {
            for &a in &self.net.into[v] {
                let w = self.net.tail[a];
                if self.inside[w] && self.reach[w] == 0.0 {
                    self.reach[w] = d;
                    queue.push(w);
                }
            }
        }
    }

    /// The demand of all the set's sinks that each node reaches in the set.
    fn reach_all(&mut self, set: &[usize]) {
        let net = self.net;
        let sinks: Vec<usize> = set.iter().copied().filter(|&v| net.demand[v] > 0.0).collect();
        let words = sinks.len().div_ceil(64);
        self.bits.resize(net.nodes * words.max(1), 0);
        for &v in set {
            self.bits[v * words..(v + 1) * words].fill(0);
        }
        for (k, &v) in sinks.iter().enumerate() {
            self.bits[v * words + k / 64] |= 1 << (k % 64);
        }
        // To a fixed point, from the sinks back along the arcs.
        let mut queued = vec![false; net.nodes];
        let mut queue: std::collections::VecDeque<usize> = sinks.iter().copied().collect();
        for &v in &sinks {
            queued[v] = true;
        }
        while let Some(v) = queue.pop_front() {
            queued[v] = false;
            for &a in &net.into[v] {
                let w = net.tail[a];
                if !self.inside[w] || w == v {
                    continue;
                }
                let mut grew = false;
                for k in 0..words {
                    let (old, more) = (self.bits[w * words + k], self.bits[v * words + k]);
                    grew |= more & !old != 0;
                    self.bits[w * words + k] = old | more;
                }
                if grew && !queued[w] {
                    queued[w] = true;
                    queue.push_back(w);
                }
            }
        }
        for &v in set {
            let mut sum = 0.0;
            for k in 0..words {
                let mut left = self.bits[v * words + k];
                while left != 0 {
                    sum += net.demand[sinks[k * 64 + left.trailing_zeros() as usize]];
                    left &= left - 1;
                }
            }
            self.reach[v] = sum * (1.0 + SUM_SLACK * sinks.len() as f64);
        }
    }

    /// The cut of `set` for the sink `only`, or for all its sinks, kept if
    /// the point violates it.
    fn test(&mut self, set: &[usize], only: Option<usize>) {
        let net = self.net;
        for &v in set {
            self.inside[v] = true;
        }
        let (mut demand, mut supply) = (0.0, 0.0);
        for &v in set {
            let d = net.demand[v];
            if d < 0.0 {
                supply -= d;
            } else if only.is_none_or(|t| t == v) {
                demand += d;
            }
        }
        let mut rhs = demand - supply;
        if only.is_none() || supply > 0.0 {
            rhs -= SUM_SLACK * set.len() as f64 * (demand + supply);
        }
        if rhs > 1e-9 * demand {
            match only {
                Some(t) => self.reach_one(set, t),
                None => self.reach_all(set),
            }
            self.row(set, rhs);
        }
        for &v in set {
            self.inside[v] = false;
        }
    }

    fn row(&mut self, set: &[usize], rhs: f64) {
        let net = self.net;
        let limit = rhs * (1.0 - MIN_VIOLATION);
        let mut value = 0.0;
        let mut row: Vec<(usize, u64)> = Vec::new();
        for &v in set {
            // A head that reaches no sink of the cut brings it nothing.
            if self.reach[v] == 0.0 {
                continue;
            }
            for &a in &net.into[v] {
                if self.inside[net.tail[a]] {
                    continue;
                }
                let x = net.flow[a].max(0.0);
                let c = if net.switched[a] { net.capacity[a].min(self.reach[v]) } else { 0.0 };
                let y = c * net.open[a].max(0.0);
                // Ties go to the binary: with an unused arc's flow in the
                // cut, the LP would use that arc next without opening it.
                if net.switched[a] && y <= x + 1e-12 * rhs {
                    value += y;
                    row.push((a, c.to_bits()));
                } else {
                    value += x;
                    row.push((a, 0));
                }
            }
            if value >= limit {
                return;
            }
        }
        row.sort_unstable();
        if row.is_empty() || !self.seen.insert(row.clone()) {
            return;
        }
        for (a, c) in row {
            self.cuts.arcs.push(a as i64);
            self.cuts.coef.push(f64::from_bits(c));
        }
        self.cuts.ptr.push(self.cuts.arcs.len() as i64);
        self.cuts.rhs.push(rhs);
    }
}

pub(crate) fn find(net: &Network, grow: usize, deadline: Instant) -> Cuts {
    let mut graph = FlowGraph::new(net);
    let mut tester = Tester {
        net,
        inside: vec![false; net.nodes + 1],
        reach: vec![0.0; net.nodes],
        bits: Vec::new(),
        seen: HashSet::new(),
        cuts: Cuts { ptr: vec![0], ..Default::default() },
    };
    let mut sinks: Vec<usize> = (0..net.nodes).filter(|&v| net.demand[v] > 1e-9).collect();
    sinks.sort_by(|&a, &b| net.demand[b].total_cmp(&net.demand[a]));
    let mut gain = vec![0.0; net.nodes];
    for t in sinks {
        if Instant::now() >= deadline {
            break;
        }
        if graph.short(net, t, net.demand[t]) {
            let near: Vec<usize> = (0..net.nodes).filter(|&v| graph.level[v] >= 0).collect();
            let far = graph.unreached(net.nodes);
            tester.test(&near, Some(t));
            tester.test(&near, None);
            if far != near && far.contains(&t) {
                tester.test(&far, Some(t));
                tester.test(&far, None);
            }
        }
        let mut set = vec![t];
        let mut touched: Vec<usize> = Vec::new();
        let mut last = t;
        while grow > 0 {
            tester.test(&set, None);
            if set.len() >= grow {
                break;
            }
            for &a in &net.into[last] {
                let w = net.tail[a];
                if w < net.nodes && net.flow[a] > SUPPORT {
                    if gain[w] == 0.0 {
                        touched.push(w);
                    }
                    gain[w] += net.flow[a];
                }
            }
            let next = touched
                .iter()
                .copied()
                .filter(|v| !set.contains(v))
                .max_by(|&a, &b| gain[a].total_cmp(&gain[b]));
            match next {
                Some(v) => {
                    set.push(v);
                    last = v;
                }
                None => break,
            }
        }
        for v in touched {
            gain[v] = 0.0;
        }
    }
    tester.cuts
}

#[cfg(feature = "python")]
type Found<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<f64>>,
    Bound<'py, PyArray1<f64>>,
);

/// The violated cuts of one network at a point, `(ptr, arcs, coef, rhs)`:
/// cut `k` is `sum over ptr[k]..ptr[k+1] of (coef·y, or x where coef is 0)
/// >= rhs[k]`. Node `len(demand)` is the outside; `flow` and `open` are the
/// arcs' `x` and `y`.
#[cfg(feature = "python")]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn separate<'py>(
    py: Python<'py>,
    demand: &Bound<'py, PyAny>,
    tail: &Bound<'py, PyAny>,
    head: &Bound<'py, PyAny>,
    switched: &Bound<'py, PyAny>,
    capacity: &Bound<'py, PyAny>,
    flow: &Bound<'py, PyAny>,
    open: &Bound<'py, PyAny>,
    grow: usize,
    seconds: f64,
) -> PyResult<Found<'py>> {
    let (demand, tail, head) = (f64s(demand)?, ixs(tail)?, ixs(head)?);
    let (switched, capacity) = (bools(switched)?, f64s(capacity)?);
    let (flow, open) = (f64s(flow)?, f64s(open)?);
    let (demand, switched, capacity) = (slice(&demand), slice(&switched), slice(&capacity));
    let (flow, open) = (slice(&flow), slice(&open));
    let (t, h) = (tail.view(), head.view());
    let arcs = t.len();
    let nodes = demand.len();
    let tail: Vec<usize> = (0..arcs).map(|a| t.at(a)).collect();
    let head: Vec<usize> = (0..arcs).map(|a| h.at(a)).collect();
    let sizes = [h.len(), switched.len(), capacity.len(), flow.len(), open.len()];
    if sizes.iter().any(|&s| s != arcs) || tail.iter().chain(&head).any(|&v| v > nodes) {
        return Err(pyo3::exceptions::PyValueError::new_err("arc arrays do not match"));
    }
    let cuts = py.detach(|| {
        let mut into = vec![Vec::new(); nodes];
        for a in 0..arcs {
            if head[a] < nodes {
                into[head[a]].push(a);
            }
        }
        let net = Network { nodes, demand, tail: &tail, into: &into, switched, capacity, flow, open };
        let limit = Duration::from_secs_f64(seconds.clamp(0.0, 1e6));
        find(&net, grow, Instant::now() + limit)
    });
    Ok((
        PyArray1::from_vec(py, cuts.ptr),
        PyArray1::from_vec(py, cuts.arcs),
        PyArray1::from_vec(py, cuts.coef),
        PyArray1::from_vec(py, cuts.rhs),
    ))
}

#[cfg(feature = "python")]
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(separate, m)?)?;
    Ok(())
}
