//! Cuts from structure that spans many rows, as `jaddle_structure_cuts` has
//! them: rows summed until their continuous columns cancel (`Cancel`), the
//! arcs into node sets of fixed-charge networks (`Dicut`) and node sets of
//! networks with whole capacities (`CutSets`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::time::{Duration, Instant};

use super::separators::{Cut, MIN_EFFICACY, Separators};
use crate::dicut::{Network, find};
use crate::separate::Scratch;

/// Larger models are left alone, and so is a longer sum of rows.
const MAX_NNZ: usize = 500_000;
const MAX_BASE_NNZ: usize = 10_000;
/// Calls without a cut after which a network separator stops.
const PATIENCE: usize = 4;
const MAX_SETS: usize = 400;
/// The most seconds of one call of `Dicut::cuts`.
const DICUT_SECONDS: f64 = 10.0;

type Base = (Vec<i64>, Vec<f64>, f64);

/// `Σ weight · row`, without the terms that cancel.
fn sum(s: &Separators, rows: &[(usize, f64)]) -> Option<Base> {
    let mut at: BTreeMap<i64, f64> = BTreeMap::new();
    let (mut b, mut scale) = (0.0, 1.0_f64);
    for &(r, weight) in rows {
        let (idx, val) = s.rows.view().row(r);
        for (&j, &v) in idx.iter().zip(val) {
            *at.entry(j).or_insert(0.0) += weight * v;
            scale = scale.max((weight * v).abs());
        }
        b += weight * s.rows.b[r];
    }
    let (mut idx, mut a) = (Vec::new(), Vec::new());
    for (j, v) in at {
        if v == 0.0 {
            continue;
        }
        if v.abs() <= 1e-10 * scale {
            // Rounding error moves to the right side at the column's bound.
            let bound = if v > 0.0 { s.lower[j as usize] } else { s.upper[j as usize] };
            if !bound.is_finite() {
                return None;
            }
            b -= v * bound;
        } else {
            idx.push(j);
            a.push(v);
        }
    }
    Some((idx, a, b))
}

/// c-MIR and, with `covers`, cover cuts of a summed row.
fn round(s: &Separators, (idx, a, b): &Base, x: &[f64], covers: bool, scratch: &mut Scratch) -> Vec<Cut> {
    if idx.is_empty() || idx.len() > MAX_BASE_NNZ || !idx.iter().any(|&j| s.is_int[j as usize]) {
        return Vec::new();
    }
    s.of_row(idx, a, *b, x, covers, scratch)
}

/// The rows of every network at least `MIN_EFFICACY` violated, once each.
fn violated(cuts: Vec<Cut>, x: &[f64]) -> Vec<Cut> {
    super::separators::unique(cuts.into_iter().filter(|c| c.efficacy(x) >= MIN_EFFICACY).collect())
}

struct Flows {
    /// The flow rows and their coefficients' size.
    size: BTreeMap<usize, f64>,
    /// Each column's flow rows, with its sign there.
    ends: HashMap<usize, Vec<(usize, f64)>>,
    /// The rows linked by columns, each with its orientation.
    components: Vec<Vec<(usize, f64)>>,
}

fn continuous(s: &Separators, j: i64) -> bool {
    let j = j as usize;
    !s.is_int[j] && s.upper[j] > s.lower[j]
}

/// Rows of continuous columns `>= 0` of one coefficient size, oriented so
/// that each column leaves one (+1) and enters at most one other (-1). An
/// equation may take either sign.
fn flows(s: &Separators, least: usize) -> Flows {
    let rows = s.rows.view();
    let mut size = BTreeMap::new();
    for r in 0..rows.len() {
        let (idx, a) = rows.row(r);
        if idx.len() >= least.max(1)
            && a.iter().all(|v| v.abs() == a[0].abs())
            && idx.iter().all(|&j| continuous(s, j) && s.lower[j as usize] >= 0.0)
        {
            size.insert(r, a[0].abs());
        }
    }
    let ends_of = |size: &BTreeMap<usize, f64>| {
        let mut ends: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
        for &r in size.keys() {
            let (idx, a) = rows.row(r);
            for (&j, &v) in idx.iter().zip(a) {
                ends.entry(j as usize).or_default().push((r, v.signum()));
            }
        }
        ends
    };
    // A column in more than two rows drops the longest of them.
    let mut ends = ends_of(&size);
    loop {
        let drop: HashSet<usize> = ends
            .values()
            .filter(|at| at.len() > 2)
            .filter_map(|at| at.iter().map(|e| e.0).max_by_key(|&r| (rows.row(r).0.len(), r)))
            .collect();
        if drop.is_empty() {
            break;
        }
        size.retain(|r, _| !drop.contains(r));
        ends = ends_of(&size);
    }
    let mut links: HashMap<usize, Vec<(usize, f64)>> = HashMap::new();
    for at in ends.values() {
        if let [(r, s), (q, t)] = at[..] {
            links.entry(r).or_default().push((q, -s * t));
            links.entry(q).or_default().push((r, -s * t));
        }
    }
    let (mut components, mut seen) = (Vec::new(), HashSet::<usize>::new());
    for &seed in size.keys() {
        if seen.contains(&seed) {
            continue;
        }
        let mut sign: HashMap<usize, f64> = HashMap::from([(seed, 1.0)]);
        let (mut queue, mut at, mut consistent) = (vec![seed], 0, true);
        while at < queue.len() {
            let r = queue[at];
            at += 1;
            for &(q, ratio) in links.get(&r).into_iter().flatten() {
                let want = sign[&r] * ratio;
                match sign.get(&q) {
                    None => {
                        sign.insert(q, want);
                        queue.push(q);
                    }
                    Some(&held) => consistent &= held == want,
                }
            }
        }
        seen.extend(&queue);
        if consistent {
            components.push(queue.iter().map(|&r| (r, sign[&r])).collect());
        }
    }
    Flows { size, ends, components }
}

/// Rows joined where a continuous column lies in exactly two of them, which
/// fixes the ratio of their multipliers. Rows with proportional continuous
/// parts are one node, whose row the multiplier's sign picks.
struct Cancel {
    nodes: Vec<Vec<(usize, f64)>>,
    links: Vec<Vec<(usize, f64)>>,
}

impl Cancel {
    fn new(s: &Separators) -> Option<Self> {
        let rows = s.rows.view();
        let mut of_key: HashMap<(Vec<i64>, Vec<u64>), usize> = HashMap::new();
        let mut nodes: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut parts: Vec<Vec<(i64, f64)>> = Vec::new();
        for r in 0..rows.len() {
            let (idx, a) = rows.row(r);
            let part: Vec<(i64, f64)> =
                idx.iter().zip(a).filter(|(j, _)| continuous(s, **j)).map(|(&j, &v)| (j, v)).collect();
            // `x <= u·y` is a variable bound, not a row to sum.
            if part.is_empty() || (idx.len() == 2 && part.len() == 1) {
                continue;
            }
            let scale = part[0].1;
            let key = (
                part.iter().map(|p| p.0).collect(),
                part.iter().map(|p| (p.1 / scale * 1e12).round().to_bits()).collect(),
            );
            let v = *of_key.entry(key).or_insert_with(|| {
                nodes.push(Vec::new());
                parts.push(part.iter().map(|p| (p.0, p.1 / scale)).collect());
                nodes.len() - 1
            });
            nodes[v].push((r, scale));
        }
        let mut in_nodes: BTreeMap<i64, Vec<(usize, f64)>> = BTreeMap::new();
        for (v, part) in parts.iter().enumerate() {
            for &(j, value) in part {
                in_nodes.entry(j).or_default().push((v, value));
            }
        }
        let mut links = vec![Vec::new(); nodes.len()];
        for at in in_nodes.values() {
            if let [(u, a), (w, b)] = at[..] {
                links[u].push((w, -a / b));
                links[w].push((u, -b / a));
            }
        }
        links.iter().any(|l| !l.is_empty()).then_some(Cancel { nodes, links })
    }

    /// The tightest row of node `v` that may be taken `mu` times.
    fn pick(&self, s: &Separators, v: usize, mu: f64, slack: &[f64]) -> Option<(usize, f64)> {
        self.nodes[v]
            .iter()
            .filter(|&&(r, scale)| r < s.rows.n_eq || mu / scale > 0.0)
            .min_by(|a, b| (slack[a.0] / a.1.abs()).total_cmp(&(slack[b.0] / b.1.abs())).then(a.0.cmp(&b.0)))
            .map(|&(r, scale)| (r, mu / scale))
    }

    fn cuts(&self, s: &Separators, x: &[f64], scratch: &mut Scratch) -> Vec<Cut> {
        let slack = s.slacks(x);
        let mut cuts = Vec::new();
        for sign in [1.0, -1.0] {
            let mut seen = vec![false; self.nodes.len()];
            for seed in 0..self.nodes.len() {
                if seen[seed] || self.links[seed].is_empty() {
                    continue;
                }
                let Some(first) = self.pick(s, seed, sign, &slack) else { continue };
                seen[seed] = true;
                let mut chosen = vec![first];
                let mut queue = VecDeque::from([(seed, sign)]);
                while let Some((u, mu)) = queue.pop_front() {
                    for &(w, ratio) in &self.links[u] {
                        if seen[w] {
                            continue;
                        }
                        if let Some(picked) = self.pick(s, w, mu * ratio, &slack) {
                            seen[w] = true;
                            chosen.push(picked);
                            queue.push_back((w, mu * ratio));
                        }
                    }
                }
                if chosen.len() > 1 {
                    if let Some(base) = sum(s, &chosen) {
                        cuts.extend(round(s, &base, x, true, scratch));
                    }
                }
            }
        }
        cuts
    }
}

/// A network whose arcs binaries open. Node `demand.len()` is the outside.
struct Net {
    demand: Vec<f64>,
    column: Vec<usize>,
    tail: Vec<usize>,
    into: Vec<Vec<usize>>,
    /// The binary of each arc, `usize::MAX` for none, and its capacity.
    binary: Vec<usize>,
    switched: Vec<bool>,
    capacity: Vec<f64>,
}

/// For a node set and the sinks in it: each arc into it counts its flow, or
/// its binary times the demand it can reach, and they bring the demand.
pub struct Dicut {
    nets: Vec<Net>,
}

impl Dicut {
    pub fn new(s: &Separators) -> Option<Self> {
        let rows = s.rows.view();
        let mut switch: HashMap<usize, (usize, f64)> = HashMap::new();
        for r in rows.n_eq..rows.len() {
            let (idx, a) = rows.row(r);
            if idx.len() != 2 || rows.b[r] != 0.0 {
                continue;
            }
            for k in 0..2 {
                let (j, y) = (idx[k] as usize, idx[1 - k] as usize);
                if continuous(s, idx[k]) && s.is_binary[y] && a[k] > 0.0 && a[1 - k] < 0.0 {
                    let u = (-a[1 - k] / a[k]).min(s.upper[j]);
                    if switch.get(&j).is_none_or(|held| u < held.1) {
                        switch.insert(j, (y, u));
                    }
                }
            }
        }
        if switch.is_empty() {
            return None;
        }
        let flows = flows(s, 1);
        let mut nets = Vec::new();
        for part in &flows.components {
            let reversed: Vec<(usize, f64)> = part.iter().map(|&(r, v)| (r, -v)).collect();
            let fits = |part: &[(usize, f64)]| part.iter().all(|&(r, v)| r < rows.n_eq || v > 0.0);
            for direction in [part, &reversed] {
                if fits(direction) {
                    nets.extend(Self::net(s, direction, &flows, &switch));
                }
            }
        }
        (!nets.is_empty()).then_some(Dicut { nets })
    }

    fn net(
        s: &Separators, part: &[(usize, f64)], flows: &Flows, switch: &HashMap<usize, (usize, f64)>,
    ) -> Option<Net> {
        let n = part.len();
        // Out less in is at most `sign·b/size`: the rest is demand.
        let demand: Vec<f64> = part.iter().map(|&(r, v)| -v * s.rows.b[r] / flows.size[&r]).collect();
        if !demand.iter().any(|&d| d > 1e-9) {
            return None;
        }
        let mut arcs: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
        for (v, &(r, sign)) in part.iter().enumerate() {
            for &j in s.rows.view().row(r).0 {
                let arc = arcs.entry(j as usize).or_insert((n, n));
                for &(q, side) in &flows.ends[&(j as usize)] {
                    if q == r {
                        *(if sign * side > 0.0 { &mut arc.0 } else { &mut arc.1 }) = v;
                    }
                }
            }
        }
        let column: Vec<usize> = arcs.keys().copied().collect();
        if !column.iter().any(|j| switch.contains_key(j)) {
            return None;
        }
        let mut into = vec![Vec::new(); n];
        for (a, arc) in arcs.values().enumerate() {
            if arc.1 < n {
                into[arc.1].push(a);
            }
        }
        let of = |j: &usize| switch.get(j).copied().unwrap_or((usize::MAX, f64::INFINITY));
        Some(Net {
            demand,
            tail: arcs.values().map(|arc| arc.0).collect(),
            into,
            binary: column.iter().map(|j| of(j).0).collect(),
            switched: column.iter().map(|j| switch.contains_key(j)).collect(),
            capacity: column.iter().map(|j| of(j).1).collect(),
            column,
        })
    }

    /// Without the networks where under `share` of the arcs have a binary.
    pub fn switched(mut self, share: f64) -> Option<Self> {
        self.nets.retain(|net| {
            let count = net.switched.iter().filter(|&&on| on).count();
            count as f64 >= share * net.column.len() as f64
        });
        (!self.nets.is_empty()).then_some(self)
    }

    /// The violated cuts at `x`; sets also grown from each sink up to `grow`
    /// nodes.
    pub fn cuts(&self, x: &[f64], grow: usize, seconds: f64) -> Vec<Cut> {
        let ends = Instant::now() + Duration::from_secs_f64(seconds.clamp(0.0, 1e6));
        let mut cuts = Vec::new();
        for net in &self.nets {
            let flow: Vec<f64> = net.column.iter().map(|&j| x[j]).collect();
            let open: Vec<f64> =
                net.binary.iter().map(|&y| if y == usize::MAX { 0.0 } else { x[y] }).collect();
            let found = find(
                &Network {
                    nodes: net.demand.len(),
                    demand: &net.demand,
                    tail: &net.tail,
                    into: &net.into,
                    switched: &net.switched,
                    capacity: &net.capacity,
                    flow: &flow,
                    open: &open,
                },
                grow,
                ends,
            );
            for k in 0..found.rhs.len() {
                // Arcs of one binary add up.
                let mut at: BTreeMap<i64, f64> = BTreeMap::new();
                for p in found.ptr[k] as usize..found.ptr[k + 1] as usize {
                    let (a, c) = (found.arcs[p] as usize, found.coef[p]);
                    let (j, v) = if c > 0.0 { (net.binary[a], -c) } else { (net.column[a], -1.0) };
                    *at.entry(j as i64).or_insert(0.0) += v;
                }
                cuts.push(Cut {
                    idx: at.keys().copied().collect(),
                    coef: at.values().copied().collect(),
                    rhs: -found.rhs[k],
                });
            }
        }
        cuts
    }
}

fn root_of(parent: &mut [usize], mut v: usize) -> usize {
    while parent[v] != v {
        parent[v] = parent[parent[v]];
        v = parent[v];
    }
    v
}

/// Flow rows grouped into commodities and nodes through the capacity rows
/// `Σ flow - Σ c·y <= e` (`y` whole): the flow rows of a node set and the
/// capacity rows of the arcs into it, summed and rounded.
struct CutSets {
    nodes: usize,
    /// Per commodity, each node's flow rows with their orientation.
    flow_rows: Vec<HashMap<usize, Vec<(usize, f64)>>>,
    size: BTreeMap<usize, f64>,
    /// A flow column's capacity row, and its coefficient there.
    capacity: BTreeMap<usize, (usize, f64)>,
    arcs: Vec<(usize, Vec<usize>)>,
    neighbours: Vec<BTreeSet<usize>>,
}

impl CutSets {
    fn new(s: &Separators) -> Option<Self> {
        let rows = s.rows.view();
        let flows = flows(s, 2);
        // The oriented rows: their number, sign and commodity.
        let mut index: HashMap<usize, usize> = HashMap::new();
        let mut oriented: Vec<(usize, f64, usize)> = Vec::new();
        for (k, part) in flows.components.iter().enumerate() {
            for &(r, sign) in part {
                index.insert(r, oriented.len());
                oriented.push((r, sign, k));
            }
        }
        if oriented.len() < 2 {
            return None;
        }
        let mut found: BTreeMap<usize, (usize, usize, f64)> = BTreeMap::new();
        for r in rows.n_eq..rows.len() {
            let (idx, a) = rows.row(r);
            let whole = idx.iter().filter(|&&j| s.is_int[j as usize]).count();
            let fits = idx.iter().zip(a).all(|(&j, &v)| (v < 0.0) == s.is_int[j as usize]);
            if whole == 0 || whole == idx.len() || !fits {
                continue;
            }
            let on: Vec<(usize, f64)> = idx
                .iter()
                .zip(a)
                .filter(|(j, _)| !s.is_int[**j as usize] && flows.ends.contains_key(&(**j as usize)))
                .map(|(&j, &v)| (j as usize, v))
                .collect();
            for &(j, v) in &on {
                if found.get(&j).is_none_or(|held| on.len() > held.0) {
                    found.insert(j, (on.len(), r, v));
                }
            }
        }
        if found.is_empty() {
            return None;
        }
        let capacity: BTreeMap<usize, (usize, f64)> =
            found.into_iter().map(|(j, (_, r, v))| (j, (r, v))).collect();
        // Nodes: rows that touch the same capacity rows, then those at the
        // tail (or head) of one arc.
        let mut touching: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); oriented.len()];
        for (j, (r, _)) in &capacity {
            for (q, _) in &flows.ends[j] {
                if let Some(&q) = index.get(q) {
                    touching[q].insert(*r);
                }
            }
        }
        let mut parent: Vec<usize> = (0..oriented.len()).collect();
        let mut first: HashMap<&BTreeSet<usize>, usize> = HashMap::new();
        for (q, rows) in touching.iter().enumerate().filter(|(_, rows)| !rows.is_empty()) {
            let other = *first.entry(rows).or_insert(q);
            let (a, b) = (root_of(&mut parent, q), root_of(&mut parent, other));
            parent[a] = b;
        }
        let mut at: HashMap<(usize, bool), usize> = HashMap::new();
        for (j, (r, _)) in &capacity {
            for (q, side) in &flows.ends[j] {
                let Some(&q) = index.get(q) else { continue };
                let other = *at.entry((*r, oriented[q].1 * side > 0.0)).or_insert(q);
                if oriented[other].2 != oriented[q].2 {
                    let (a, b) = (root_of(&mut parent, q), root_of(&mut parent, other));
                    parent[a] = b;
                }
            }
        }
        let mut ids: HashMap<usize, usize> = HashMap::new();
        let node: Vec<usize> = (0..oriented.len())
            .map(|q| {
                let root = root_of(&mut parent, q);
                let next = ids.len();
                *ids.entry(root).or_insert(next)
            })
            .collect();
        let nodes = ids.len();
        let mut flow_rows = vec![HashMap::new(); flows.components.len()];
        for (q, &(r, sign, k)) in oriented.iter().enumerate() {
            flow_rows[k].entry(node[q]).or_insert_with(Vec::new).push((r, sign));
        }
        let mut arcs: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
        for (j, (r, _)) in &capacity {
            let ends = flows.ends[j].iter().filter_map(|(q, _)| index.get(q)).map(|&q| node[q]);
            arcs.entry(*r).or_default().extend(ends);
        }
        let mut neighbours = vec![BTreeSet::new(); nodes];
        for ends in arcs.values() {
            for &v in ends {
                neighbours[v].extend(ends.iter().copied().filter(|&w| w != v));
            }
        }
        if nodes < 2 || neighbours.iter().all(BTreeSet::is_empty) {
            return None;
        }
        let arcs = arcs.into_iter().map(|(r, ends)| (r, ends.into_iter().collect())).collect();
        Some(CutSets { nodes, flow_rows, size: flows.size, capacity, arcs, neighbours })
    }

    /// Single nodes, arcs' ends, and the parts left when the arcs with the
    /// most spare capacity are contracted, down to six nodes and below.
    fn sets(&self, slack: &[f64]) -> Vec<BTreeSet<usize>> {
        let mut sets: BTreeSet<BTreeSet<usize>> = (0..self.nodes).map(|v| BTreeSet::from([v])).collect();
        sets.extend(self.arcs.iter().filter(|a| a.1.len() == 2).map(|a| a.1.iter().copied().collect()));
        let mut order: Vec<usize> = (0..self.arcs.len()).collect();
        order.sort_by(|&a, &b| slack[self.arcs[b].0].total_cmp(&slack[self.arcs[a].0]));
        let mut part: Vec<usize> = (0..self.nodes).collect();
        let mut left = self.nodes;
        for k in order {
            let ends = &self.arcs[k].1;
            for &w in ends.iter().skip(1) {
                let (u, w) = (root_of(&mut part, ends[0]), root_of(&mut part, w));
                if u == w {
                    continue;
                }
                part[u] = w;
                left -= 1;
                if left <= 6 {
                    let mut groups: HashMap<usize, BTreeSet<usize>> = HashMap::new();
                    for v in 0..self.nodes {
                        groups.entry(root_of(&mut part, v)).or_default().insert(v);
                    }
                    sets.extend(groups.into_values());
                }
            }
        }
        let mut sets: Vec<_> = sets.into_iter().filter(|set| set.len() < self.nodes).collect();
        sets.sort_by_key(|set| set.len());
        sets
    }

    /// The flow rows of `set` for the commodities that must come in (or go
    /// out), and the capacity rows that cost less than the flow they bound.
    fn base(&self, s: &Separators, set: &BTreeSet<usize>, x: &[f64]) -> Option<Base> {
        let rows = s.rows.view();
        let mut chosen: Vec<(usize, f64)> = Vec::new();
        for of_node in &self.flow_rows {
            let part: Vec<(usize, f64)> =
                set.iter().filter_map(|v| of_node.get(v)).flatten().copied().collect();
            let demand: f64 = part.iter().map(|&(r, v)| -v * rows.b[r] / self.size[&r]).sum();
            let flip = if demand < 0.0 && part.iter().all(|p| p.0 < rows.n_eq) { -1.0 } else { 1.0 };
            if flip * demand > 1e-9 {
                chosen.extend(
                    part.iter()
                        .map(|&(r, v)| (r, flip * v / self.size[&r]))
                        .filter(|&(r, weight)| weight > 0.0 || r < rows.n_eq),
                );
            }
        }
        if chosen.is_empty() {
            return None;
        }
        let base = sum(s, &chosen)?;
        let mut inflow: BTreeMap<usize, Vec<(usize, f64, f64)>> = BTreeMap::new();
        for (&j, &v) in base.0.iter().zip(&base.1) {
            if let (true, Some(&(r, c))) = (v < 0.0, self.capacity.get(&(j as usize))) {
                inflow.entry(r).or_default().push((j as usize, -v / c, c));
            }
        }
        for (r, flows) in inflow {
            let weight = flows.iter().map(|f| f.1).fold(0.0, f64::max);
            let (idx, a) = rows.row(r);
            let opened: f64 = idx
                .iter()
                .zip(a)
                .filter(|(j, _)| s.is_int[**j as usize])
                .map(|(&j, v)| v * x[j as usize])
                .sum();
            let replaced: f64 = flows.iter().map(|&(j, w, c)| w * c * x[j]).sum();
            if weight * (rows.b[r] - opened) < replaced + 1e-9 {
                chosen.push((r, weight));
            }
        }
        sum(s, &chosen)
    }

    fn cuts(&self, s: &Separators, x: &[f64], scratch: &mut Scratch) -> Vec<Cut> {
        let sets = self.sets(&s.slacks(x));
        let mut tried: HashSet<BTreeSet<usize>> = sets.iter().cloned().collect();
        let mut cuts = Vec::new();
        let mut attempt = |set: &BTreeSet<usize>| {
            let found = self.base(s, set, x).map_or_else(Vec::new, |b| round(s, &b, x, false, scratch));
            let best = found.iter().map(|cut| cut.efficacy(x)).fold(0.0, f64::max);
            cuts.extend(found);
            best
        };
        let mut graded: Vec<(f64, BTreeSet<usize>)> =
            sets.into_iter().take(MAX_SETS).map(|set| (attempt(&set), set)).collect();
        graded.sort_by(|a, b| b.0.total_cmp(&a.0));
        // The best sets grow by their best neighbour.
        let mut budget = MAX_SETS;
        for (_, mut set) in graded.into_iter().take(20) {
            while budget > 0 && set.len() < (self.nodes - 1).min(12) {
                let around: BTreeSet<usize> =
                    set.iter().flat_map(|&v| &self.neighbours[v]).copied().filter(|v| !set.contains(v)).collect();
                let grown: Vec<BTreeSet<usize>> = around
                    .into_iter()
                    .take(8)
                    .map(|v| set.iter().copied().chain([v]).collect())
                    .filter(|set| tried.insert(BTreeSet::clone(set)))
                    .collect();
                if grown.is_empty() {
                    break;
                }
                budget = budget.saturating_sub(grown.len());
                let (mut best, mut at) = (0.0, None);
                for set in grown {
                    let grade = attempt(&set);
                    if grade > best {
                        (best, at) = (grade, Some(set));
                    }
                }
                let Some(next) = at else { break };
                set = next;
            }
        }
        cuts
    }
}

/// The structures the rows have, and the calls their separators had in vain.
pub struct Structure {
    cancel: Option<Cancel>,
    dicut: Option<Dicut>,
    sets: Option<CutSets>,
    idle: [usize; 2],
}

impl Structure {
    pub fn new(s: &Separators) -> Self {
        let none = s.rows.val.len() > MAX_NNZ || !(0..s.is_int.len()).any(|j| continuous(s, j as i64));
        if none {
            return Structure { cancel: None, dicut: None, sets: None, idle: [0; 2] };
        }
        Structure { cancel: Cancel::new(s), dicut: Dicut::new(s), sets: CutSets::new(s), idle: [0; 2] }
    }

    pub fn cuts(&mut self, s: &Separators, x: &[f64]) -> Vec<Cut> {
        let mut scratch = Scratch { pos: vec![-1; x.len()], acc: vec![0.0; x.len()] };
        let mut cuts = self.cancel.as_ref().map_or_else(Vec::new, |c| violated(c.cuts(s, x, &mut scratch), x));
        let mut note = |idle: &mut usize, found: Vec<Cut>| {
            let found = violated(found, x);
            *idle = if found.is_empty() { *idle + 1 } else { 0 };
            cuts.extend(found);
        };
        if let (Some(dicut), true) = (&self.dicut, self.idle[0] < PATIENCE) {
            note(&mut self.idle[0], dicut.cuts(x, 0, DICUT_SECONDS));
        }
        if let (Some(sets), true) = (&self.sets, self.idle[1] < PATIENCE) {
            note(&mut self.idle[1], sets.cuts(s, x, &mut scratch));
        }
        cuts
    }
}
