//! Presolve of a MIP `min c·x, rl <= A x <= ru, lb <= x <= ub`, some columns
//! integer, for `jaddle.native_presolve`. Every rule keeps at least one
//! optimal solution, and each removed column leaves a `Step` that
//! `postsolve` replays backwards (primal values only) and `crush` forwards.
//!
//! Every rule counts the entries it reads, and presolve stops at a work limit
//! or a deadline; the model is valid between any two reductions, so where it
//! stops does not matter. Where rounding could decide a reduction, it is left
//! out.

use std::collections::HashMap;
use std::time::{Duration, Instant};

#[cfg(feature = "python")]
use numpy::PyArray1;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;

use crate::common::*;
use crate::probe::{Lists, probe_binaries};

const INF: f64 = f64::INFINITY;
/// How far a row may be passed when a side or a row is dropped, relative.
const DROP_TOL: f64 = 1e-9;
/// A row or bound missed by more than this, relative, makes the model empty.
const FEAS_TOL: f64 = 1e-6;
/// An integer's bound may be this far off its integer by rounding.
const INT_TOL: f64 = 1e-6;

/// The rules, as bits of `rules`.
const ROWS: u32 = 1;
const COEF: u32 = 2;
const PARALLEL_ROWS: u32 = 4;
const DUAL: u32 = 8;
const DOMINATED: u32 = 16;
const MERGE: u32 = 32;
const DOUBLETONS: u32 = 64;
const FREE: u32 = 128;
const CONTAINED: u32 = 256;
const GROUPS: u32 = 512;
const PROBE: u32 = 1024;
const FLOWS: u32 = 2048;

/// Mask of every presolve rule.
pub const ALL_RULES: u32 = (1 << 12) - 1;

/// An integer column with more values than this is a flow to `FLOWS`.
const WIDE: f64 = 1000.0;

/// Entries probing may read in all, over its rounds: one to two seconds.
const PROBE_WORK: u64 = 200_000_000;
const PROBE_PASSES: i64 = 10;
/// Rounds of probing, the later ones only where the one before took out this
/// share of the model.
const PROBE_ROUNDS: usize = 3;
const PROBE_MIN_SHARE: f64 = 0.05;

/// No row takes more than this multiple of an equation: a point that misses
/// the equation by 1e-9 then misses that row by at most 1e-6.
const MAX_FACTOR: f64 = 1000.0;
/// Entries a substitution may add (continuous columns tolerate a little more
/// fill because eliminating them shrinks the LP basis directly).
const MAX_FILL: isize = 10;
const MAX_FILL_CONT: isize = 16;

/// Interchangeable rows are merged only where this share of the columns goes:
/// the sums are general integers, which symmetry breaking and the cuts on
/// binaries cannot use.
const MERGE_MIN_SHARE: f64 = 0.1;

const MAX_ROUNDS: usize = 25;

type Entry = (u32, f64);

enum Step {
    /// Column `j` had the value `v`.
    Fix { j: u32, v: f64 },
    /// Column `k` is at `v` as `j` does its work no worse: raising `j` (to
    /// at most `up`) by what `k` has above `v`.
    Dominated { j: u32, k: u32, v: f64, up: f64 },
    /// `a x_j + rest·x = b`, `x_j` within its bounds.
    Substitute { j: u32, a: f64, b: f64, rest: Vec<Entry>, lb: f64, ub: f64, int: bool },
    /// Column `j` stands for `x_j + s x_k`, the columns parallel and `s` the
    /// ratio of their entries, each within `[l, u]`.
    Parallel { j: u32, k: u32, s: f64, of_j: (f64, f64), of_k: (f64, f64) },
    /// The columns of the first of some interchangeable items (`columns[i][j]`:
    /// column `j` of item `i`) stand for the sums over them; `signs` says
    /// which are positive in the item's row, `lower` their bound in an item.
    Items { columns: Vec<Vec<u32>>, signs: Vec<bool>, lower: Vec<f64> },
}

/// A row's least and greatest activity: the finite part, and the number of
/// infinite terms.
#[derive(Clone, Copy, Default)]
struct Activity {
    min: f64,
    max: f64,
    min_inf: u32,
    max_inf: u32,
    /// The sum of the finite terms' magnitudes, for their rounding.
    size: f64,
}

impl Activity {
    fn low(&self) -> f64 {
        if self.min_inf > 0 { -INF } else { self.min }
    }
    fn high(&self) -> f64 {
        if self.max_inf > 0 { INF } else { self.max }
    }
}

/// The ends of `a·x` for `x` in `[l, u]`.
fn ends(a: f64, l: f64, u: f64) -> (f64, f64) {
    if a > 0.0 { (a * l, a * u) } else { (a * u, a * l) }
}

fn is_whole(v: f64) -> bool {
    v.abs() < 9e15 && v == v.round()
}

fn slack(v: f64) -> f64 {
    1.0 + v.abs()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stop {
    Infeasible,
    Limit,
}
type Go<T = ()> = Result<T, Stop>;

struct Model {
    /// Rows sorted by column; entries of dead columns stay until compacted.
    rows: Vec<Vec<Entry>>,
    /// The rows of each column (dead rows stay).
    cols: Vec<Vec<u32>>,
    rl: Vec<f64>,
    ru: Vec<f64>,
    lb: Vec<f64>,
    ub: Vec<f64>,
    cost: Vec<f64>,
    offset: f64,
    int: Vec<bool>,
    row_live: Vec<bool>,
    col_live: Vec<bool>,
    /// Live entries of each row and column.
    row_len: Vec<usize>,
    col_len: Vec<usize>,
    row_dirty: Vec<bool>,
    /// Activities kept up to date by `fix`, while `dominated` runs.
    acts: Vec<Activity>,
    steps: Vec<Step>,
    rules: u32,
    work: u64,
    work_limit: u64,
    /// Entries probing has read.
    probe_work: u64,
    deadline: Instant,
    /// Reductions made, by rule.
    counts: HashMap<&'static str, u64>,
}

impl Model {
    fn spend(&mut self, work: usize) -> Go {
        let before = self.work >> 16;
        self.work += work as u64 + 1;
        if self.work > self.work_limit
            || (self.work >> 16 != before && Instant::now() >= self.deadline)
        {
            return Err(Stop::Limit);
        }
        Ok(())
    }

    fn count(&mut self, rule: &'static str, by: u64) {
        *self.counts.entry(rule).or_insert(0) += by;
    }

    fn has(&self, rule: u32) -> bool {
        self.rules & rule != 0
    }

    /// Drops the entries of dead columns from row `i`.
    fn compact(&mut self, i: usize) {
        if self.rows[i].len() != self.row_len[i] {
            let live = &self.col_live;
            self.rows[i].retain(|&(j, _)| live[j as usize]);
        }
    }

    fn activity(&self, i: usize) -> Activity {
        let mut act = Activity::default();
        for &(j, a) in &self.rows[i] {
            let j = j as usize;
            if !self.col_live[j] {
                continue;
            }
            let (lo, hi) = ends(a, self.lb[j], self.ub[j]);
            if lo == -INF { act.min_inf += 1 } else { act.min += lo; act.size += lo.abs() }
            if hi == INF { act.max_inf += 1 } else { act.max += hi; act.size += hi.abs() }
        }
        act
    }

    fn touch_rows_of(&mut self, j: usize) {
        for &i in &self.cols[j] {
            self.row_dirty[i as usize] = true;
        }
    }

    fn remove_row(&mut self, i: usize) {
        self.row_live[i] = false;
        for &(j, _) in &self.rows[i] {
            if self.col_live[j as usize] {
                self.col_len[j as usize] -= 1;
            }
        }
        self.rows[i] = Vec::new();
        self.row_len[i] = 0;
    }

    fn value(&self, i: usize, j: usize) -> f64 {
        match self.rows[i].binary_search_by_key(&(j as u32), |e| e.0) {
            Ok(k) => self.rows[i][k].1,
            Err(_) => 0.0,
        }
    }

    /// Takes column `j` out at value `v`. (No limit stops here: it can be
    /// one part of a reduction.)
    fn fix(&mut self, j: usize, v: f64) {
        let v = self.take_out(j, v);
        self.steps.push(Step::Fix { j: j as u32, v });
    }

    fn take_out(&mut self, j: usize, v: f64) -> f64 {
        let v = if self.int[j] { v.round() } else { v };
        self.col_live[j] = false;
        self.offset += self.cost[j] * v;
        let rows = std::mem::take(&mut self.cols[j]);
        for &i in &rows {
            let i = i as usize;
            if !self.row_live[i] {
                continue;
            }
            let a = self.value(i, j);
            if let Some(act) = self.acts.get_mut(i) {
                let (lo, hi) = ends(a, self.lb[j], self.ub[j]);
                if lo == -INF { act.min_inf -= 1 } else { act.min -= lo }
                if hi == INF { act.max_inf -= 1 } else { act.max -= hi }
            }
            self.rl[i] -= a * v;
            self.ru[i] -= a * v;
            self.row_len[i] -= 1;
            self.row_dirty[i] = true;
        }
        self.work += rows.len() as u64;
        v
    }

    /// Bounds `[l, u]` for column `j` as well; whether they changed it.
    fn tighten(&mut self, j: usize, l: f64, u: f64) -> Go<bool> {
        let (mut l, mut u) = (l, u);
        if self.int[j] {
            l = (l - INT_TOL).ceil();
            u = (u + INT_TOL).floor();
        }
        let mut changed = false;
        if l > self.lb[j] {
            self.lb[j] = l;
            changed = true;
        }
        if u < self.ub[j] {
            self.ub[j] = u;
            changed = true;
        }
        let (l, u) = (self.lb[j], self.ub[j]);
        if l > u {
            if l - u > FEAS_TOL * slack(l.abs().min(u.abs())) {
                return Err(Stop::Infeasible);
            }
            // Apart by rounding only: one point.
            let v = 0.5 * (l + u);
            self.lb[j] = v;
            self.ub[j] = v;
        }
        if changed {
            self.touch_rows_of(j);
        }
        Ok(changed)
    }

    // ------------------------------------------------------------- one row
    fn row(&mut self, i: usize) -> Go {
        self.compact(i);
        self.spend(self.rows[i].len())?;
        if self.rl[i] > self.ru[i] {
            if self.rl[i] - self.ru[i] > FEAS_TOL * slack(self.ru[i]) {
                return Err(Stop::Infeasible);
            }
            let v = 0.5 * (self.rl[i] + self.ru[i]);
            self.rl[i] = v;
            self.ru[i] = v;
        }
        let len = self.rows[i].len();
        if len == 0 {
            // The sides carry the rounding of the columns taken out.
            if self.rl[i] > FEAS_TOL || self.ru[i] < -FEAS_TOL {
                return Err(Stop::Infeasible);
            }
            self.remove_row(i);
            self.count("empty_rows", 1);
            return Ok(());
        }
        if self.rl[i] == -INF && self.ru[i] == INF {
            self.remove_row(i);
            self.count("redundant_rows", 1);
            return Ok(());
        }
        if len == 1 {
            let (j, a) = (self.rows[i][0].0 as usize, self.rows[i][0].1);
            let (mut l, mut u) = (self.rl[i] / a, self.ru[i] / a);
            if a < 0.0 {
                std::mem::swap(&mut l, &mut u);
            }
            // The largest value a tiny coefficient allows is mostly rounding.
            if a.abs() < 1e-7 {
                return Ok(());
            }
            self.remove_row(i);
            self.count("singleton_rows", 1);
            self.tighten(j, l, u)?;
            return Ok(());
        }
        self.whole_row(i)?;
        let act = self.activity(i);
        let (low, high) = (act.low(), act.high());
        let (rl, ru) = (self.rl[i], self.ru[i]);
        let round = 1e-14 * act.size;
        if low > ru + FEAS_TOL * slack(ru) + round || high < rl - FEAS_TOL * slack(rl) - round {
            return Err(Stop::Infeasible);
        }
        if high <= ru + DROP_TOL * slack(ru) && ru < INF {
            self.ru[i] = INF;
        }
        if low >= rl - DROP_TOL * slack(rl) && rl > -INF {
            self.rl[i] = -INF;
        }
        // Forcing: the row holds only with every column at one end.
        for (at_low, side, reach) in [(true, ru, low), (false, rl, high)] {
            if side.is_finite() && reach.is_finite() {
                let gap = if at_low { side - reach } else { reach - side };
                if gap <= 1e-10 * slack(side) {
                    let entries = std::mem::take(&mut self.rows[i]);
                    self.row_live[i] = false;
                    for &(j, a) in &entries {
                        let j = j as usize;
                        self.col_len[j] -= 1;
                        let v = if (a > 0.0) == at_low { self.lb[j] } else { self.ub[j] };
                        self.fix(j, v);
                    }
                    self.row_len[i] = 0;
                    self.count("forcing_rows", 1);
                    return Ok(());
                }
            }
        }
        if self.rl[i] == -INF && self.ru[i] == INF {
            self.remove_row(i);
            self.count("redundant_rows", 1);
            return Ok(());
        }
        self.row_bounds(i, &act, None)?;
        if self.has(COEF) {
            self.coefficients(i)?;
        }
        Ok(())
    }

    /// A row of integer columns and whole coefficients: divided by their
    /// greatest common divisor, the sides rounded inwards.
    fn whole_row(&mut self, i: usize) -> Go {
        let mut g: u64 = 0;
        for &(j, a) in &self.rows[i] {
            if !self.int[j as usize] || !is_whole(a) || a.abs() > 1e12 {
                return Ok(());
            }
            let (mut p, mut q) = (g, a.abs() as u64);
            while q > 0 {
                (p, q) = (q, p % q);
            }
            g = p;
        }
        let d = g as f64;
        let (rl, ru) = (self.rl[i] / d, self.ru[i] / d);
        if rl.abs().min(ru.abs()) > 1e9 {
            return Ok(());
        }
        let tol = |v: f64| if v.is_finite() { FEAS_TOL * slack(v).min(1e3) } else { 0.0 };
        let (l, u) = ((rl - tol(rl)).ceil(), (ru + tol(ru)).floor());
        if l > u {
            return Err(Stop::Infeasible);
        }
        if g > 1 {
            for e in &mut self.rows[i] {
                e.1 /= d;
            }
        }
        if g > 1 || l != self.rl[i] || u != self.ru[i] {
            self.rl[i] = l;
            self.ru[i] = u;
            self.count("rounded_rows", 1);
        }
        Ok(())
    }

    /// Bounds that the row implies for its columns. A continuous one is moved
    /// out a little, against rounding, and taken only where it says much more.
    /// With `group`, the activity is that of `group_rows`, and the groups'
    /// columns are left alone.
    fn row_bounds(&mut self, i: usize, act: &Activity, group: Option<&[u32]>) -> Go {
        let (rl, ru) = (self.rl[i], self.ru[i]);
        for k in 0..self.rows[i].len() {
            let (j, a) = (self.rows[i][k].0 as usize, self.rows[i][k].1);
            if self.lb[j] == self.ub[j]
                || a.abs() < 1e-7
                || group.is_some_and(|g| g[j] != u32::MAX)
            {
                continue;
            }
            let (lo, hi) = ends(a, self.lb[j], self.ub[j]);
            let rest = |fin: f64, inf: u32, own: f64| match (inf, own.is_finite()) {
                (0, _) => Some(fin - own),
                (1, false) => Some(fin),
                _ => None,
            };
            let (mut l, mut u) = (-INF, INF);
            if ru < INF {
                if let Some(r) = rest(act.min, act.min_inf, lo) {
                    let v = (ru - r) / a;
                    if a > 0.0 { u = v } else { l = v }
                }
            }
            if rl > -INF {
                if let Some(r) = rest(act.max, act.max_inf, hi) {
                    let v = (rl - r) / a;
                    if a > 0.0 { l = l.max(v) } else { u = u.min(v) }
                }
            }
            // Rounding of the sums, over the coefficient, must stay below the
            // integers' tolerance.
            if (act.size + slack(if ru < INF { ru } else { rl })) * 1e-15 > 1e-7 * a.abs() {
                continue;
            }
            if !self.int[j] {
                let (lb, ub) = (self.lb[j], self.ub[j]);
                let width = if (ub - lb).is_finite() { ub - lb } else { INF };
                l -= 1e-7 * slack(l);
                u += 1e-7 * slack(u);
                if a.abs() < 1e-3 || !(l > lb + 0.05 * width || (lb == -INF && l > -1e6)) {
                    l = -INF;
                }
                if a.abs() < 1e-3 || !(u < ub - 0.05 * width || (ub == INF && u < 1e6)) {
                    u = INF;
                }
            }
            if self.tighten(j, l, u)? {
                self.count("bounds", 1);
            }
        }
        Ok(())
    }

    /// A one-sided row's integer coefficients cut to what they need: with
    /// `a_j` at its best end and one step from it the row says the same. The
    /// integer points stay, and the relaxation tightens.
    fn coefficients(&mut self, i: usize) -> Go {
        let sign = match (self.rl[i] > -INF, self.ru[i] < INF) {
            (false, true) => 1.0,
            (true, false) => -1.0,
            _ => return Ok(()),
        };
        let act = self.activity(i);
        let (top, side) = if sign > 0.0 { (act.high(), self.ru[i]) } else { (-act.low(), -self.rl[i]) };
        // How far the activity can pass the side: no change moves this.
        let excess = top - side;
        if !top.is_finite() || excess <= 1e-6 * slack(side) {
            return Ok(());
        }
        let exact = is_whole(side)
            && self.rows[i].iter().all(|&(j, a)| {
                let j = j as usize;
                is_whole(a) && is_whole(self.lb[j]) && is_whole(self.ub[j])
            });
        // A little looser against rounding, where there is any.
        let keep = if exact { excess } else { excess + 1e-9 * (slack(side) + act.size) };
        let mut side = side;
        let mut changed = 0;
        for k in 0..self.rows[i].len() {
            let (j, a) = (self.rows[i][k].0 as usize, sign * self.rows[i][k].1);
            if !self.int[j] || self.lb[j] == self.ub[j] || a.abs() <= keep * (1.0 + 1e-3) {
                continue;
            }
            let cut = a.abs() - keep;
            let end = if a > 0.0 { self.ub[j] } else { self.lb[j] };
            if cut * end.abs() > 1e9 {
                continue;
            }
            side -= a.signum() * cut * end;
            self.rows[i][k].1 = sign * a.signum() * keep;
            changed += 1;
        }
        if changed > 0 {
            if sign > 0.0 { self.ru[i] = side } else { self.rl[i] = -side }
            self.row_dirty[i] = true;
            self.count("coefficients", changed);
        }
        Ok(())
    }

    // ------------------------------------------------------- parallel rows
    fn parallel_rows(&mut self) -> Go {
        let mut seen: HashMap<u64, Vec<u32>> = HashMap::new();
        for i in 0..self.rows.len() {
            if !self.row_live[i] {
                continue;
            }
            self.compact(i);
            self.spend(self.rows[i].len())?;
            if self.rows[i].is_empty() {
                continue;
            }
            // Columns only, so nearly equal ratios meet too; compared below.
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &(j, _) in &self.rows[i] {
                h = (h ^ j as u64).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(23);
            }
            let same = seen.entry(h).or_default().clone();
            let mut merged = false;
            // A few candidates: many rows on the same columns are rare.
            for &k in same.iter().take(20) {
                let k = k as usize;
                self.spend(self.rows[i].len())?;
                let Some(f) = self.ratio(i, k) else { continue };
                // Row i = f · row k.
                let (mut l, mut u) = (self.rl[i] / f, self.ru[i] / f);
                if f < 0.0 {
                    std::mem::swap(&mut l, &mut u);
                }
                let (l, u) = (l.max(self.rl[k]), u.min(self.ru[k]));
                if l > u {
                    if l - u > FEAS_TOL * slack(u) {
                        return Err(Stop::Infeasible);
                    }
                    // Kept as the equation that one of them is.
                    let v = if self.rl[k] == self.ru[k] {
                        self.rl[k]
                    } else if self.rl[i] == self.ru[i] {
                        self.rl[i] / f
                    } else {
                        0.5 * (l + u)
                    };
                    self.rl[k] = v;
                    self.ru[k] = v;
                } else {
                    self.rl[k] = l;
                    self.ru[k] = u;
                }
                if f.abs() > 1.0 {
                    // The larger coefficients stay: a point is held to a row
                    // by the row's own scale.
                    self.rows[k] = self.rows[i].clone();
                    let (l, u) = (self.rl[k] * f, self.ru[k] * f);
                    (self.rl[k], self.ru[k]) = if f > 0.0 { (l, u) } else { (u, l) };
                }
                self.row_dirty[k] = true;
                self.remove_row(i);
                self.count("parallel_rows", 1);
                merged = true;
                break;
            }
            if !merged {
                seen.get_mut(&h).unwrap().push(i as u32);
            }
        }
        Ok(())
    }

    /// `f` with row `i` = `f` · row `k`, or `None`.
    fn ratio(&self, i: usize, k: usize) -> Option<f64> {
        let (p, q) = (&self.rows[i], &self.rows[k]);
        if p.len() != q.len() {
            return None;
        }
        let f = p[0].1 / q[0].1;
        p.iter()
            .zip(q)
            .all(|(x, y)| x.0 == y.0 && (x.1 - f * y.1).abs() <= 4e-16 * x.1.abs())
            .then_some(f)
    }

    /// An equation whose entries another row has too, all in one ratio, is
    /// taken off that row. (Of two set partitioning rows, one within the
    /// other, the columns only in the larger are then zero.)
    fn contained_equations(&mut self) -> Go {
        let limit = self.work + 20 * self.size() as u64 + 1_000_000;
        for i in 0..self.rows.len() {
            if self.work > limit {
                break;
            }
            if !self.row_live[i] || self.rl[i] != self.ru[i] || self.row_len[i] < 2 {
                continue;
            }
            self.compact(i);
            let equation = self.rows[i].clone();
            self.spend(equation.len())?;
            let &(j, a) = equation.iter().min_by_key(|e| self.col_len[e.0 as usize]).unwrap();
            for t in 0..self.cols[j as usize].len() {
                let r = self.cols[j as usize][t] as usize;
                self.work += 1;
                if r == i || !self.row_live[r] || self.row_len[r] <= equation.len() {
                    continue;
                }
                let f = self.value(r, j as usize) / a;
                let mut read = 0;
                let inside = equation.iter().all(|&(k, v)| {
                    read += 1;
                    self.value(r, k as usize) == f * v
                });
                self.work += read;
                if !inside || !(0.01..=100.0).contains(&f.abs()) || (f * self.rl[i]).abs() > 1e9 {
                    continue;
                }
                let mut q = 0;
                self.rows[r].retain(|&(k, _)| {
                    while q < equation.len() && equation[q].0 < k {
                        q += 1;
                    }
                    q == equation.len() || equation[q].0 != k
                });
                self.work += self.rows[r].len() as u64;
                self.row_len[r] -= equation.len();
                self.rl[r] -= f * self.rl[i];
                self.ru[r] -= f * self.ru[i];
                self.row_dirty[r] = true;
                for &(k, _) in &equation {
                    // (The loop goes over column `j`'s list: its entry is
                    // left dead until the end.)
                    self.col_len[k as usize] -= 1;
                    if k != j {
                        self.cols[k as usize].retain(|&v| v as usize != r);
                    }
                }
                self.count("contained_equations", 1);
            }
            let rows = &self.rows;
            self.cols[j as usize].retain(|&r| {
                rows[r as usize].binary_search_by_key(&j, |e| e.0).is_ok()
            });
        }
        Ok(())
    }

    /// The one-of groups: rows that let at most one (or exactly one) of some
    /// binaries be 1, each binary in one group. Returns each column's group
    /// (`u32::MAX`: none) and the groups: the row, whether exactly one is 1
    /// (every column of the row in the group), and the members.
    fn groups(&mut self) -> Go<(Vec<u32>, Vec<(usize, bool, Vec<u32>)>)> {
        let mut found: Vec<(bool, usize, usize)> = Vec::new();
        for i in 0..self.rows.len() {
            if !self.row_live[i] || self.ru[i] != 1.0 || self.row_len[i] < 2 {
                continue;
            }
            self.compact(i);
            self.spend(self.rows[i].len())?;
            if self.rows[i].iter().all(|&(j, a)| {
                let j = j as usize;
                a == 1.0 && self.int[j] && self.lb[j] == 0.0 && self.ub[j] <= 1.0
            }) {
                found.push((self.rl[i] != 1.0, usize::MAX - self.rows[i].len(), i));
            }
        }
        found.sort_unstable();
        let mut group = vec![u32::MAX; self.lb.len()];
        let mut groups = Vec::new();
        for (packing, _, i) in found {
            let members: Vec<u32> = self.rows[i]
                .iter()
                .map(|e| e.0)
                .filter(|&j| group[j as usize] == u32::MAX && self.ub[j as usize] == 1.0)
                .collect();
            if members.len() < 2 {
                continue;
            }
            let all = self.rows[i]
                .iter()
                .all(|e| group[e.0 as usize] == u32::MAX);
            for &j in &members {
                group[j as usize] = groups.len() as u32;
            }
            groups.push((i, !packing && all, members));
        }
        Ok((group, groups))
    }

    /// The rows' activities with one member of each group chosen, not each on
    /// its own: a member that no row allows is 0, and the other columns get
    /// the bounds, and the rows the slack, that follow.
    fn group_rows(&mut self) -> Go {
        let (group, groups) = self.groups()?;
        if groups.is_empty() {
            return Ok(());
        }
        let mut defines = vec![false; self.rows.len()];
        groups.iter().for_each(|g| defines[g.0] = true);
        // By group, in the row at hand: the least and greatest coefficient
        // and the members seen.
        let mut seen: Vec<(f64, f64, usize)> = vec![(0.0, 0.0, 0); groups.len()];
        let mut here: Vec<u32> = Vec::new();
        for i in 0..self.rows.len() {
            if !self.row_live[i] || defines[i] || self.row_len[i] < 2 {
                continue;
            }
            self.compact(i);
            self.spend(self.rows[i].len())?;
            here.clear();
            let mut act = Activity::default();
            let add = |act: &mut Activity, lo: f64, hi: f64| {
                if lo == -INF { act.min_inf += 1 } else { act.min += lo; act.size += lo.abs() }
                if hi == INF { act.max_inf += 1 } else { act.max += hi; act.size += hi.abs() }
            };
            for &(j, a) in &self.rows[i] {
                let c = j as usize;
                let g = group[c];
                // (A member fixed since is just a term that is 0.)
                if g != u32::MAX && self.ub[c] == 1.0 {
                    let slot = &mut seen[g as usize];
                    if slot.2 == 0 {
                        here.push(g);
                        *slot = (a, a, 1);
                    } else {
                        *slot = (slot.0.min(a), slot.1.max(a), slot.2 + 1);
                    }
                } else {
                    let (lo, hi) = ends(a, self.lb[c], self.ub[c]);
                    add(&mut act, lo, hi);
                }
            }
            let mut several = false;
            for &g in &here {
                let (_, exact, members) = &groups[g as usize];
                let slot = &mut seen[g as usize];
                several |= slot.2 > 1;
                if !exact || slot.2 < members.len() {
                    // None of those here may be the one chosen.
                    slot.0 = slot.0.min(0.0);
                    slot.1 = slot.1.max(0.0);
                }
                add(&mut act, slot.0, slot.1);
            }
            if several {
                let out = self.group_row(i, &act, &group, &seen);
                here.iter().for_each(|&g| seen[g as usize].2 = 0);
                out?;
            } else {
                here.iter().for_each(|&g| seen[g as usize].2 = 0);
            }
        }
        Ok(())
    }

    fn group_row(
        &mut self,
        i: usize,
        act: &Activity,
        group: &[u32],
        seen: &[(f64, f64, usize)],
    ) -> Go {
        let (rl, ru) = (self.rl[i], self.ru[i]);
        let round = 1e-14 * act.size;
        let (low, high) = (act.low(), act.high());
        if low > ru + FEAS_TOL * slack(ru) + round || high < rl - FEAS_TOL * slack(rl) - round {
            return Err(Stop::Infeasible);
        }
        for t in 0..self.rows[i].len() {
            let (j, a) = (self.rows[i][t].0 as usize, self.rows[i][t].1);
            if group[j] == u32::MAX || self.ub[j] != 1.0 {
                continue;
            }
            let (least, most, _) = seen[group[j] as usize];
            if low - least + a > ru + FEAS_TOL * slack(ru) + round
                || high - most + a < rl - FEAS_TOL * slack(rl) - round
            {
                self.tighten(j, 0.0, 0.0)?;
                self.count("group_fixed_columns", 1);
            }
        }
        self.row_bounds(i, act, Some(group))?;
        if high <= ru + DROP_TOL * slack(ru) && ru < INF {
            self.ru[i] = INF;
            self.row_dirty[i] = true;
        }
        if low >= rl - DROP_TOL * slack(rl) && rl > -INF {
            self.rl[i] = -INF;
            self.row_dirty[i] = true;
        }
        Ok(())
    }

    // ------------------------------------------------------------- columns
    /// Columns with one value left, and those in no row.
    fn plain_columns(&mut self) -> Go {
        for j in 0..self.lb.len() {
            if !self.col_live[j] {
                continue;
            }
            let (l, u) = (self.lb[j], self.ub[j]);
            if l == u || (l.is_finite() && !self.int[j] && u - l <= 1e-13 * slack(l)) {
                self.fix(j, l);
                self.count("fixed_columns", 1);
            } else if self.col_len[j] == 0 {
                let c = self.cost[j];
                let v = if c > 0.0 {
                    l
                } else if c < 0.0 {
                    u
                } else {
                    0.0f64.clamp(l, u)
                };
                // Unbounded unless the rest is infeasible: the search says.
                if v.is_finite() {
                    self.fix(j, v);
                    self.count("empty_columns", 1);
                }
            }
        }
        self.spend(self.lb.len() / 8)
    }

    /// Columns that no row keeps from the end their cost prefers.
    fn dual_fixing(&mut self) -> Go {
        for j in 0..self.lb.len() {
            if !self.col_live[j] || self.col_len[j] == 0 {
                continue;
            }
            self.spend(self.col_len[j])?;
            let (mut up, mut down) = (false, false); // a row holds it there
            for &i in &self.cols[j] {
                let i = i as usize;
                if !self.row_live[i] {
                    continue;
                }
                let positive = self.value(i, j) > 0.0;
                up |= if positive { self.ru[i] < INF } else { self.rl[i] > -INF };
                down |= if positive { self.rl[i] > -INF } else { self.ru[i] < INF };
                if up && down {
                    break;
                }
            }
            let c = self.cost[j];
            let v = if c >= 0.0 && !down {
                self.lb[j]
            } else if c <= 0.0 && !up {
                self.ub[j]
            } else {
                continue;
            };
            if v.is_finite() {
                self.fix(j, v);
                self.count("dual_fixed_columns", 1);
            }
        }
        Ok(())
    }

    /// Whether raising `j` and lowering `k` by the same amount keeps every
    /// row and costs nothing. `at` holds column `j`'s coefficients by row,
    /// where `mark` is `j`; `rising` counts its rows that a raise tightens.
    fn dominates(&self, j: usize, k: usize, at: &[f64], mark: &[u32], rising: usize) -> bool {
        if self.cost[j] > self.cost[k] || (self.int[j] && !self.int[k]) {
            return false;
        }
        let mut seen = 0;
        for &i in &self.cols[k] {
            let i = i as usize;
            if !self.row_live[i] {
                continue;
            }
            let b = self.value(i, k);
            let a = if mark[i] == j as u32 { at[i] } else { 0.0 };
            if (a > b && self.ru[i] < INF) || (a < b && self.rl[i] > -INF) {
                return false;
            }
            if mark[i] == j as u32 && self.tightens(i, a) {
                seen += 1;
            }
        }
        seen == rising
    }

    /// Whether raising a column with coefficient `a` can break row `i`.
    fn tightens(&self, i: usize, a: f64) -> bool {
        if a > 0.0 { self.ru[i] < INF } else { self.rl[i] > -INF }
    }

    /// With `j` dominating `k`: whether `k` can be at its lower bound in
    /// some optimum. A unit moves from `k` to `j` until `k` is there or `j` is
    /// at its upper bound, so either `j` has none, or `k` above its bound
    /// keeps `j` below its own, or `j` at its own does without `k`.
    fn replaces(&self, j: usize, k: usize) -> bool {
        if !self.lb[k].is_finite() {
            return false;
        }
        if self.ub[j] == INF {
            return true;
        }
        if !self.int[j] || !self.int[k] || !self.lb[j].is_finite() {
            return false;
        }
        let width = self.ub[j] - self.lb[j];
        let mut needless = self.cost[k] >= 0.0;
        for &i in &self.cols[k] {
            let i = i as usize;
            if !self.row_live[i] {
                continue;
            }
            let (a, b) = (self.value(i, j), self.value(i, k));
            let act = &self.acts[i];
            // Row `i` seen as `<=`, and as `>=`.
            for (s, side, low, high) in [
                (1.0, self.ru[i], act.low(), act.high()),
                (-1.0, -self.rl[i], -act.high(), -act.low()),
            ] {
                if side == INF {
                    continue;
                }
                let (a, b) = (s * a, s * b);
                // One more of `k` with `j` at its upper bound is too much.
                if low + a.max(0.0) * width + b.max(0.0) > side + FEAS_TOL * slack(side) {
                    return true;
                }
                // Lowering `k` hurts the row, unless `j` alone satisfies it.
                if b < 0.0 && high + a.min(0.0) * width > side + DROP_TOL * slack(side) {
                    needless = false;
                }
            }
        }
        needless
    }

    fn remove_dominated(&mut self, j: usize, k: usize) {
        let v = self.take_out(k, self.lb[k]);
        self.steps.push(Step::Dominated { j: j as u32, k: k as u32, v, up: self.ub[j] });
        self.count("dominated_columns", 1);
    }

    /// Parallel columns: of two alike the dearer is dominated, and two
    /// continuous ones of proportional cost are one.
    fn parallel_columns(&mut self) -> Go {
        let mut alike: HashMap<u64, Vec<u32>> = HashMap::new();
        for j in 0..self.lb.len() {
            if !self.col_live[j] || self.col_len[j] == 0 {
                continue;
            }
            self.spend(self.col_len[j])?;
            let live = &self.row_live;
            self.cols[j].retain(|&i| live[i as usize]);
            self.cols[j].sort_unstable();
            let first = self.value(self.cols[j][0] as usize, j);
            let mut h = self.int[j] as u64;
            for &i in &self.cols[j] {
                // The ratio to a few digits less, as it can be an ulp off.
                let r = (self.value(i as usize, j) / first) as f32;
                h = (h ^ i as u64 ^ (r.to_bits() as u64) << 32)
                    .wrapping_mul(0xFF51_AFD7_ED55_8CCD)
                    .rotate_left(31);
            }
            alike.entry(h).or_default().push(j as u32);
        }
        let mut groups: Vec<Vec<u32>> = alike.into_values().filter(|g| g.len() > 1).collect();
        groups.sort_unstable();
        let mut at = vec![0.0; self.rows.len()];
        let mut mark = vec![u32::MAX; self.rows.len()];
        for mut group in groups {
            group.sort_by(|&p, &q| {
                self.cost[p as usize].total_cmp(&self.cost[q as usize]).then(p.cmp(&q))
            });
            // The cheapest, and a few after it, against the rest.
            for t in 0..group.len().min(4) {
                let j = group[t] as usize;
                if !self.col_live[j] {
                    continue;
                }
                let mut rising = 0;
                for &i in &self.cols[j] {
                    let i = i as usize;
                    at[i] = self.value(i, j);
                    mark[i] = j as u32;
                    rising += self.tightens(i, at[i]) as usize;
                }
                for &k in &group[t + 1..] {
                    let k = k as usize;
                    if !self.col_live[k] {
                        continue;
                    }
                    self.spend(2 * self.cols[j].len())?;
                    if self.dominates(j, k, &at, &mark, rising) && self.replaces(j, k) {
                        self.remove_dominated(j, k);
                    } else if !self.int[j] && !self.int[k] {
                        self.join(j, k);
                    }
                }
            }
        }
        Ok(())
    }

    /// Continuous columns `j` and `k` as one, if parallel, costs included.
    fn join(&mut self, j: usize, k: usize) {
        let first = self.cols[j][0] as usize;
        let s = self.value(first, k) / self.value(first, j);
        let same = |a: f64, b: f64| (b - s * a).abs() <= 4e-16 * b.abs();
        if !(1e-3..=1e3).contains(&s.abs())
            || !same(self.cost[j], self.cost[k])
            || self.cols[j] != self.cols[k]
            || !self.cols[j].iter().all(|&i| same(self.value(i as usize, j), self.value(i as usize, k)))
        {
            return;
        }
        let (of_j, of_k) = ((self.lb[j], self.ub[j]), (self.lb[k], self.ub[k]));
        let (l, u) = ends(s, of_k.0, of_k.1);
        self.steps.push(Step::Parallel { j: j as u32, k: k as u32, s, of_j, of_k });
        self.col_live[k] = false;
        for i in std::mem::take(&mut self.cols[k]) {
            let i = i as usize;
            self.row_len[i] -= 1;
            self.row_dirty[i] = true;
        }
        self.lb[j] += l;
        self.ub[j] += u;
        self.count("parallel_columns", 1);
    }

    fn dominated(&mut self) -> Go {
        let n = self.lb.len();
        self.acts = (0..self.rows.len()).map(|i| self.activity(i)).collect();
        self.parallel_columns()?;
        let limit = self.work + 20 * self.size() as u64 + 1_000_000;
        let mut at = vec![0.0; self.rows.len()];
        let mut mark = vec![u32::MAX; self.rows.len()];
        for j in 0..n {
            if self.work > limit {
                break;
            }
            if !self.col_live[j] || self.col_len[j] == 0 {
                continue;
            }
            self.spend(self.col_len[j])?;
            // Any column that `j` dominates is in all the rows that a raise
            // of `j` tightens: the shortest gives the candidates. With no
            // such row they are in the rows it relaxes.
            let (mut rising, mut best, mut other) = (0, None::<usize>, None::<usize>);
            for t in 0..self.cols[j].len() {
                let i = self.cols[j][t] as usize;
                if !self.row_live[i] {
                    continue;
                }
                let a = self.value(i, j);
                at[i] = a;
                mark[i] = j as u32;
                let slot = if self.tightens(i, a) {
                    rising += 1;
                    &mut best
                } else {
                    &mut other
                };
                if slot.is_none_or(|b| self.row_len[i] < self.row_len[b]) {
                    *slot = Some(i);
                }
            }
            let Some(i) = best.or(other) else { continue };
            for t in 0..self.rows[i].len() {
                let k = self.rows[i][t].0 as usize;
                self.work += 1;
                if k == j
                    || !self.col_live[k]
                    || self.cost[j] > self.cost[k]
                    || self.col_len[k] < rising
                {
                    continue;
                }
                self.work += self.col_len[k].min(8) as u64;
                if self.lb[k] < self.ub[k]
                    && self.dominates(j, k, &at, &mark, rising)
                    && self.replaces(j, k)
                {
                    self.remove_dominated(j, k);
                }
            }
        }
        Ok(())
    }

    /// The bounds that the live rows but `skip` imply for column `j`.
    fn implied(&mut self, j: usize, skip: usize) -> (f64, f64) {
        let (mut l, mut u) = (-INF, INF);
        for &i in &self.cols[j] {
            let i = i as usize;
            if !self.row_live[i] || i == skip || self.row_len[i] > 1000 {
                continue;
            }
            self.work += self.row_len[i] as u64;
            let (il, iu) = self.implied_by(i, j);
            l = l.max(il);
            u = u.min(iu);
        }
        (l, u)
    }

    /// The bounds that row `i` implies for column `j`, moved out by what
    /// rounding can make of them.
    fn implied_by(&self, i: usize, j: usize) -> (f64, f64) {
        let mut act = Activity::default();
        let mut a = 0.0;
        for &(k, v) in &self.rows[i] {
            let k = k as usize;
            if k == j {
                a = v;
            } else if self.col_live[k] {
                let (lo, hi) = ends(v, self.lb[k], self.ub[k]);
                if lo == -INF { act.min_inf += 1 } else { act.min += lo; act.size += lo.abs() }
                if hi == INF { act.max_inf += 1 } else { act.max += hi; act.size += hi.abs() }
            }
        }
        let (low, high) = ((self.rl[i] - act.high()) / a, (self.ru[i] - act.low()) / a);
        let round = |side: f64| 1e-15 * (act.size + if side.is_finite() { side.abs() } else { 0.0 });
        let out = round(self.rl[i]).max(round(self.ru[i])) / a.abs();
        if a > 0.0 { (low - out, high + out) } else { (high - out, low + out) }
    }

    /// Whether `[l, u]`, implied, makes column `j`'s own bounds needless.
    fn is_free(&self, j: usize, (l, u): (f64, f64)) -> bool {
        let (lb, ub) = (self.lb[j], self.ub[j]);
        (lb == -INF || l >= lb - DROP_TOL * slack(lb)) && (ub == INF || u <= ub + DROP_TOL * slack(ub))
    }

    /// Columns taken out of equations: one of two columns, or one that needs
    /// no bounds of its own.
    fn substitutions(&mut self) -> Go {
        for i in 0..self.rows.len() {
            if !self.row_live[i] || self.rl[i] != self.ru[i] {
                continue;
            }
            self.compact(i);
            self.spend(self.rows[i].len())?;
            match self.rows[i].len() {
                2 if self.has(DOUBLETONS) => self.doubleton(i)?,
                3..=1000 => {
                    self.implied_integer_bounds(i)?;
                    let gone = self.has(FLOWS) && self.integer_flow(i)?;
                    if !gone && self.has(FREE) {
                        self.free_column(i)?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn doubleton(&mut self, i: usize) -> Go {
        // The shorter column goes, if it may.
        let mut pair = [self.rows[i][0], self.rows[i][1]];
        if self.col_len[pair[0].0 as usize] > self.col_len[pair[1].0 as usize] {
            pair.swap(0, 1);
        }
        for t in 0..2 {
            let ((j, a), (k, b)) = (pair[t], pair[1 - t]);
            let (j, k) = (j as usize, k as usize);
            if !self.can_leave(i, j, a) {
                continue;
            }
            // `x_j` within its bounds, as bounds of `x_k`.
            let d = self.rl[i];
            let end = |x: f64| (d - a * x) / b;
            let (mut l, mut u) = (end(self.lb[j]), end(self.ub[j]));
            if l > u {
                std::mem::swap(&mut l, &mut u);
            }
            if !self.int[k] {
                // Moved out by their rounding, so as not to cut a point off.
                let round = |v: f64, x: f64| {
                    if v.is_finite() { 1e-15 * (d.abs() + (a * x).abs()) / b.abs() } else { 0.0 }
                };
                let x = |v: f64| if v.is_finite() { v.abs() } else { 0.0 };
                let x = x(self.lb[j]).max(x(self.ub[j]));
                l -= round(l, x);
                u += round(u, x);
            }
            if !self.substitute(i, j)? {
                continue;
            }
            self.count("doubleton_equations", 1);
            self.tighten(k, l, u)?;
            return Ok(());
        }
        Ok(())
    }

    /// Whether equation `i` gives `x_j` a value that column `j` may take: any
    /// for a continuous one, else whole coefficients over `a` on integers.
    fn can_leave(&self, i: usize, j: usize, a: f64) -> bool {
        if !self.int[j] {
            return true;
        }
        is_whole(self.rl[i] / a)
            && self.rows[i].iter().all(|&(k, v)| {
                self.int[k as usize] && is_whole(v / a) && (v / a) * a == v
            })
    }

    /// An integer column of many values that equation `i` defines by other
    /// integers and keeps within its bounds: the flow on an arc as the sum of
    /// the demands sent over it (rococoC10). Without it the demands' binaries
    /// are in the capacity row themselves. Its coefficient may be far smaller
    /// than the others, as it divides them exactly (`can_leave`).
    fn integer_flow(&mut self, i: usize) -> Go<bool> {
        let wide = |p: &Self, j: usize| {
            p.int[j] && p.ub[j] - p.lb[j] > WIDE && p.col_len[j] <= 4
        };
        let flows: Vec<Entry> =
            self.rows[i].iter().copied().filter(|e| wide(self, e.0 as usize)).take(10).collect();
        for (j, a) in flows {
            let j = j as usize;
            self.spend(self.rows[i].len())?;
            if !self.can_leave(i, j, a) {
                continue;
            }
            let own = self.implied_by(i, j);
            if self.is_free(j, own) && self.substitute(i, j)? {
                self.count("integer_flows", 1);
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Tightens bounds of a continuous column that equation `i` forces to be
    /// integer: every other column in `i` is integer and dividing the row by
    /// the continuous column's coefficient yields exact whole numbers.
    fn implied_integer_bounds(&mut self, i: usize) -> Go {
        let mut target: Option<(usize, f64)> = None;
        for &(j, a) in &self.rows[i] {
            let j = j as usize;
            if !self.int[j] {
                if target.is_some() {
                    return Ok(());
                }
                target = Some((j, a));
            }
        }
        let Some((j, a)) = target else { return Ok(()) };
        if a == 0.0 || !is_whole(self.rl[i] / a) || (self.rl[i] / a) * a != self.rl[i] {
            return Ok(());
        }
        let exact = self.rows[i].iter().all(|&(k, v)| {
            k as usize == j || (is_whole(v / a) && (v / a) * a == v)
        });
        if !exact {
            return Ok(());
        }
        let nl = if self.lb[j].is_finite() { (self.lb[j] - INT_TOL).ceil() } else { -INF };
        let nu = if self.ub[j].is_finite() { (self.ub[j] + INT_TOL).floor() } else { INF };
        if nl > self.lb[j] || nu < self.ub[j] {
            if self.tighten(j, nl, nu)? {
                self.count("implied_integer_bounds", 1);
            }
        }
        Ok(())
    }

    fn free_column(&mut self, i: usize) -> Go {
        let top = self.rows[i].iter().fold(0.0f64, |t, e| t.max(e.1.abs()));
        let mut choice: Vec<(usize, usize, f64)> = self.rows[i]
            .iter()
            .filter(|&&(j, a)| {
                let j = j as usize;
                let max_deg = if self.int[j] { 4 } else { 12 };
                let min_ratio = if self.int[j] { 0.01 } else { 1e-3 };
                self.col_len[j] <= max_deg && a.abs() >= min_ratio * top
            })
            .map(|&(j, a)| (self.col_len[j as usize], j as usize, a))
            .collect();
        choice.sort_unstable_by_key(|c| (c.0, c.1));
        for (_, j, a) in choice.into_iter().take(20) {
            if !self.can_leave(i, j, a) {
                continue;
            }
            self.spend(self.rows[i].len())?;
            let own = self.implied_by(i, j);
            let free = self.is_free(j, own) || {
                let others = self.implied(j, i);
                self.is_free(j, (own.0.max(others.0), own.1.min(others.1)))
            };
            if free {
                if self.substitute(i, j)? {
                    self.count("free_columns", 1);
                    return Ok(());
                }
            } else if self.col_len[j] == 1 && self.slack_column(i, j, a)? {
                return Ok(());
            }
        }
        Ok(())
    }

    /// A column in equation `i` only: a slack, whose bounds become the row's
    /// sides, where one side is all that they leave (a row with two becomes
    /// two rows of the search).
    fn slack_column(&mut self, i: usize, j: usize, a: f64) -> Go<bool> {
        let d = self.rl[i];
        let (mut l, mut u) = (d - a * self.ub[j], d - a * self.lb[j]);
        if a < 0.0 {
            std::mem::swap(&mut l, &mut u);
        }
        let mut rest = Activity::default();
        for &(k, v) in &self.rows[i] {
            let k = k as usize;
            if k != j {
                let (lo, hi) = ends(v, self.lb[k], self.ub[k]);
                if lo == -INF { rest.min_inf += 1 } else { rest.min += lo }
                if hi == INF { rest.max_inf += 1 } else { rest.max += hi }
            }
        }
        let needless =
            |v: f64, side: f64| side.is_infinite() || v <= DROP_TOL * slack(side);
        if !needless(l - rest.low(), l) && !needless(rest.high() - u, u) {
            return Ok(false);
        }
        if !self.costs_move(i, j) {
            return Ok(false);
        }
        self.move_cost(i, j, a);
        self.rows[i].retain(|e| e.0 as usize != j);
        self.push_substitution(i, j, a);
        self.row_len[i] -= 1;
        self.col_live[j] = false;
        self.cols[j] = Vec::new();
        self.rl[i] = l;
        self.ru[i] = u;
        self.row_dirty[i] = true;
        self.count("slack_columns", 1);
        Ok(true)
    }

    fn push_substitution(&mut self, i: usize, j: usize, a: f64) {
        let rest = self.rows[i].iter().copied().filter(|e| e.0 as usize != j).collect();
        self.steps.push(Step::Substitute {
            j: j as u32,
            a,
            b: self.rl[i],
            rest,
            lb: self.lb[j],
            ub: self.ub[j],
            int: self.int[j],
        });
    }

    /// Whether taking `x_j` out by equation `i` leaves costs of a sane size.
    fn costs_move(&self, i: usize, j: usize) -> bool {
        let c = self.cost[j];
        c == 0.0 || (c / self.value(i, j)).abs() <= MAX_FACTOR * slack(c)
    }

    fn move_cost(&mut self, i: usize, j: usize, a: f64) {
        let c = self.cost[j];
        if c == 0.0 {
            return;
        }
        for &(k, v) in &self.rows[i] {
            let k = k as usize;
            if k != j {
                let (old, part) = (self.cost[k], c * v / a);
                let new = old - part;
                // A cost that cancels is no cost.
                self.cost[k] = if new.abs() <= 1e-14 * old.abs().max(part.abs()) { 0.0 } else { new };
            }
        }
        self.offset += c * self.rl[i] / a;
    }

    /// Takes `x_j` out of every row by equation `i`, and the equation out.
    /// Declined (`false`) where the numbers or the fill speak against it;
    /// nothing has changed then.
    fn substitute(&mut self, i: usize, j: usize) -> Go<bool> {
        let a = self.value(i, j);
        let d = self.rl[i];
        if !self.costs_move(i, j) {
            return Ok(false);
        }
        let equation = self.rows[i].clone();
        let others: Vec<usize> = self.cols[j]
            .iter()
            .map(|&r| r as usize)
            .filter(|&r| r != i && self.row_live[r])
            .collect();
        let mut changed: Vec<(usize, f64, Vec<Entry>)> = Vec::with_capacity(others.len());
        let mut fill = -(equation.len() as isize);
        for &r in &others {
            self.compact(r);
            self.spend(self.rows[r].len() + equation.len())?;
            let f = self.value(r, j) / a;
            if f.abs() > MAX_FACTOR || (f * d).abs() > 1e9 {
                return Ok(false);
            }
            let old = &self.rows[r];
            let mut new: Vec<Entry> = Vec::with_capacity(old.len() + equation.len());
            let (mut p, mut q) = (0, 0);
            while p < old.len() || q < equation.len() {
                let kp = old.get(p).map_or(u32::MAX, |e| e.0);
                let kq = equation.get(q).map_or(u32::MAX, |e| e.0);
                let k = kp.min(kq);
                let mut v = 0.0;
                let mut size = 0.0f64;
                if kp == k {
                    v = old[p].1;
                    size = v.abs();
                    p += 1;
                }
                if kq == k {
                    let part = f * equation[q].1;
                    v -= part;
                    size = size.max(part.abs());
                    q += 1;
                }
                if k as usize == j || v == 0.0 {
                    continue;
                }
                if v.abs() <= 1e-9 * size {
                    // What cancelled may be rounding or not. It goes only if
                    // it cannot matter either way.
                    let width = self.lb[k as usize].abs().max(self.ub[k as usize].abs());
                    if v.abs() * width <= 1e-9 {
                        continue;
                    }
                    return Ok(false);
                }
                if v.abs() < 1e-7 {
                    return Ok(false);
                }
                new.push((k, v));
            }
            fill += new.len() as isize - old.len() as isize;
            let fill_limit = if self.int[j] { MAX_FILL } else { MAX_FILL_CONT };
            if fill > fill_limit {
                return Ok(false);
            }
            changed.push((r, f, new));
        }
        self.move_cost(i, j, a);
        self.push_substitution(i, j, a);
        for (r, f, new) in changed {
            let old = std::mem::replace(&mut self.rows[r], new);
            // Which columns came and went.
            let (mut p, mut q) = (0, 0);
            while p < old.len() || q < self.rows[r].len() {
                let kp = old.get(p).map_or(u32::MAX, |e| e.0);
                let kq = self.rows[r].get(q).map_or(u32::MAX, |e| e.0);
                if kp < kq {
                    let k = kp as usize;
                    if k != j {
                        self.cols[k].retain(|&v| v as usize != r);
                        self.col_len[k] -= 1;
                    }
                    p += 1;
                } else if kq < kp {
                    self.cols[kq as usize].push(r as u32);
                    self.col_len[kq as usize] += 1;
                    q += 1;
                } else {
                    p += 1;
                    q += 1;
                }
            }
            self.row_len[r] = self.rows[r].len();
            self.rl[r] -= f * d;
            self.ru[r] -= f * d;
            self.row_dirty[r] = true;
        }
        self.remove_row(i);
        self.col_live[j] = false;
        self.cols[j] = Vec::new();
        Ok(true)
    }

    /// Interchangeable rows become one. An item is a row of integer columns
    /// with coefficients of one and whole sides; two are interchangeable when
    /// their columns match one to one: the same sign there, the same cost and
    /// bounds, and the same entries in every other row. The other rows see
    /// only the sums of matching columns, so `k` items become one row on the
    /// sums, with `k` times the sides and bounds. `deal` finds the items'
    /// values again, exactly.
    fn merge_items(&mut self) -> Go {
        let live = self.col_live.iter().filter(|&&v| v).count();
        let whole = |v: f64| v.is_infinite() || (is_whole(v) && v.abs() < 1e6);
        // Each column's hash over all its rows; the own row's part comes off.
        let part = |i: u32, a: f64| {
            (a.to_bits() ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                .rotate_left(29)
                .wrapping_mul(0x94D0_49BB_1331_11EB)
        };
        let mut hash = vec![0u64; self.lb.len()];
        for i in 0..self.rows.len() {
            if !self.row_live[i] {
                continue;
            }
            self.compact(i);
            self.spend(self.rows[i].len())?;
            for &(j, a) in &self.rows[i] {
                hash[j as usize] = hash[j as usize].wrapping_add(part(i as u32, a));
            }
        }
        let own = |m: &Self, i: u32, j: u32, a: f64| {
            let j = j as usize;
            let mut h = hash[j].wrapping_sub(part(i, a)) ^ (a > 0.0) as u64;
            for v in [m.cost[j], m.lb[j], m.ub[j]] {
                h = (h ^ (v + 0.0).to_bits()).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(31);
            }
            h
        };
        let mut alike: HashMap<(u64, usize, u64, u64), Vec<u32>> = HashMap::new();
        for i in 0..self.rows.len() {
            if !self.row_live[i] || !whole(self.rl[i]) || !whole(self.ru[i]) {
                continue;
            }
            let item = self.rows[i].iter().all(|&(j, a)| {
                let j = j as usize;
                a.abs() == 1.0 && self.int[j] && whole(self.lb[j]) && whole(self.ub[j])
            });
            if !item {
                continue;
            }
            let h = self.rows[i]
                .iter()
                .fold(0u64, |h, &(j, a)| h.wrapping_add(own(self, i as u32, j, a).wrapping_mul(3)));
            let sides = ((self.rl[i] + 0.0).to_bits(), (self.ru[i] + 0.0).to_bits());
            alike.entry((h, self.rows[i].len(), sides.0, sides.1)).or_default().push(i as u32);
        }
        // Compared to the bit: what a column is but for its own row.
        type Key = (bool, [u64; 3], Vec<(u32, u64)>);
        let mut classes: Vec<(Vec<u32>, Vec<Vec<u32>>)> = Vec::new();
        let mut lists: Vec<Vec<u32>> = alike.into_values().filter(|l| l.len() > 1).collect();
        lists.sort_unstable();
        for list in lists {
            let mut groups: HashMap<Vec<Key>, usize> = HashMap::new();
            let first = classes.len();
            for i in list {
                let mut keyed: Vec<(Key, u32)> = Vec::new();
                for t in 0..self.rows[i as usize].len() {
                    let (j, a) = self.rows[i as usize][t];
                    let c = j as usize;
                    self.spend(self.col_len[c])?;
                    let mut rest: Vec<(u32, u64)> = self.cols[c]
                        .iter()
                        .filter(|&&r| r != i && self.row_live[r as usize])
                        .map(|&r| (r, self.value(r as usize, c).to_bits()))
                        .collect();
                    rest.sort_unstable();
                    let own = [self.cost[c], self.lb[c], self.ub[c]].map(|v| (v + 0.0).to_bits());
                    keyed.push(((a > 0.0, own, rest), j));
                }
                keyed.sort_unstable();
                let (keys, columns): (Vec<Key>, Vec<u32>) = keyed.into_iter().unzip();
                let at = *groups.entry(keys).or_insert_with(|| {
                    classes.push((Vec::new(), Vec::new()));
                    classes.len() - 1
                });
                classes[at].0.push(i);
                classes[at].1.push(columns);
            }
            debug_assert!(classes.len() > first);
        }
        // The largest savings first; no column in two items.
        classes.retain(|c| c.0.len() > 1);
        classes.sort_by_key(|c| std::cmp::Reverse((c.0.len() - 1) * c.1[0].len()));
        let mut taken = vec![false; self.lb.len()];
        let mut gone = 0;
        for (rows, columns) in &mut classes {
            let mut keep = 0;
            for t in 0..rows.len() {
                if columns[t].iter().any(|&j| taken[j as usize]) {
                    continue;
                }
                columns[t].iter().for_each(|&j| taken[j as usize] = true);
                rows.swap(keep, t);
                columns.swap(keep, t);
                keep += 1;
            }
            rows.truncate(keep);
            columns.truncate(keep);
            gone += keep.saturating_sub(1) * columns.first().map_or(0, Vec::len);
        }
        if (gone as f64) < MERGE_MIN_SHARE * live as f64 {
            return Ok(());
        }
        for (rows, columns) in classes.into_iter().filter(|c| c.0.len() > 1) {
            let k = rows.len() as f64;
            let kept = rows[0] as usize;
            let signs = columns[0].iter().map(|&j| self.value(kept, j as usize) > 0.0).collect();
            let lower = columns[0].iter().map(|&j| self.lb[j as usize]).collect();
            for (row, item) in rows.iter().zip(&columns).skip(1) {
                self.remove_row(*row as usize);
                for &j in item {
                    let j = j as usize;
                    self.col_live[j] = false;
                    for i in std::mem::take(&mut self.cols[j]) {
                        if self.row_live[i as usize] {
                            self.row_len[i as usize] -= 1;
                            self.row_dirty[i as usize] = true;
                        }
                    }
                }
                self.count("merged_columns", item.len() as u64);
            }
            self.rl[kept] *= k;
            self.ru[kept] *= k;
            for &j in &columns[0] {
                self.lb[j as usize] *= k;
                self.ub[j as usize] *= k;
                self.touch_rows_of(j as usize);
            }
            self.steps.push(Step::Items { columns, signs, lower });
        }
        Ok(())
    }

    // --------------------------------------------------------------- rounds
    fn size(&self) -> usize {
        self.row_len.iter().sum::<usize>()
            + self.row_live.iter().filter(|&&v| v).count()
            + self.col_live.iter().filter(|&&v| v).count()
    }

    fn row_sweeps_if_on(&mut self) -> Go {
        if self.has(ROWS) { self.row_sweeps() } else { Ok(()) }
    }

    fn row_sweeps(&mut self) -> Go {
        for _ in 0..5 {
            let mut any = false;
            for i in 0..self.rows.len() {
                if self.row_live[i] && self.row_dirty[i] {
                    self.row_dirty[i] = false;
                    self.row(i)?;
                    any = true;
                }
            }
            self.plain_columns()?;
            if !any {
                break;
            }
        }
        Ok(())
    }

    /// Fixes each free binary at 0 and at 1 and propagates. A side with
    /// nothing in it fixes the binary; what holds on both sides holds; and a
    /// column at one value on each, `a` and `b`, is `a + (b - a)` times the
    /// binary, and goes by that equation. (Continuous bounds stay as they
    /// are: implied ones only make vertices degenerate.) Whether anything
    /// changed.
    fn probe(&mut self) -> Go<bool> {
        let n = self.lb.len();
        let free = |m: &Self, j: usize| {
            m.col_live[j] && m.int[j] && m.lb[j] == 0.0 && m.ub[j] == 1.0
        };
        let mut order: Vec<i64> = (0..n as i64)
            .filter(|&j| free(self, j as usize) && self.col_len[j as usize] > 0)
            .collect();
        if order.is_empty() {
            return Ok(false);
        }
        // Those in the fewest rows first: their probes are the cheapest.
        order.sort_by_key(|&j| self.col_len[j as usize]);
        let (mut row_ptr, mut row_col, mut row_val) = (vec![0i64], Vec::new(), Vec::new());
        let (mut row_lower, mut row_upper) = (Vec::new(), Vec::new());
        let mut col_ptr = vec![0i64; n + 1];
        for i in 0..self.rows.len() {
            if !self.row_live[i] {
                continue;
            }
            self.compact(i);
            for &(j, a) in &self.rows[i] {
                row_col.push(j as i64);
                row_val.push(a);
                col_ptr[j as usize + 1] += 1;
            }
            row_ptr.push(row_col.len() as i64);
            row_lower.push(self.rl[i]);
            row_upper.push(self.ru[i]);
        }
        self.spend(row_col.len())?;
        for j in 0..n {
            col_ptr[j + 1] += col_ptr[j];
        }
        let mut next = col_ptr.clone();
        let mut col_row = vec![0i64; row_col.len()];
        for i in 0..row_lower.len() {
            for &j in &row_col[row_ptr[i] as usize..row_ptr[i + 1] as usize] {
                col_row[next[j as usize] as usize] = i as i64;
                next[j as usize] += 1;
            }
        }
        let (mut lower, mut upper) = (self.lb.clone(), self.ub.clone());
        let deadline = self.deadline;
        let found = probe_binaries(
            Lists {
                row_ptr: &row_ptr,
                row_col: &row_col,
                row_val: &row_val,
                col_ptr: &col_ptr,
                col_row: &col_row,
                row_lower: &row_lower,
                row_upper: &row_upper,
                is_int: &self.int,
            },
            &order,
            &mut lower,
            &mut upper,
            PROBE_PASSES,
            PROBE_WORK - self.probe_work,
            || Instant::now() >= deadline,
        );
        // Its work has a limit of its own, not to take the other rules'.
        self.probe_work = (self.probe_work + found.work).min(PROBE_WORK);
        self.work_limit = self.work_limit.saturating_add(found.work);
        self.spend(found.work as usize)?;
        if found.infeasible {
            return Err(Stop::Infeasible);
        }
        let mut any = false;
        for j in 0..n {
            if self.col_live[j] && self.int[j] && (lower[j] > self.lb[j] || upper[j] < self.ub[j]) {
                if self.tighten(j, lower[j], upper[j])? {
                    self.count("probing_bounds", 1);
                    any = true;
                }
            }
        }
        // A binary that has gone is `(k, false)`, `x_k`, or `(k, true)`, `1 - x_k`.
        let mut stands: HashMap<usize, (usize, bool)> = HashMap::new();
        let resolve = |stands: &HashMap<usize, (usize, bool)>, mut j: usize| {
            let mut flip = false;
            while let Some(&(k, f)) = stands.get(&j) {
                (j, flip) = (k, flip != f);
            }
            (j, flip)
        };
        for (j, v, mut a, mut b) in found.equal {
            let ((j, fj), (v, fv)) = (resolve(&stands, j), resolve(&stands, v));
            if fj {
                (a, b) = (1.0 - a, 1.0 - b);
            }
            if fv {
                (a, b) = (b, a);
            }
            if j == v || !self.col_live[j] || self.lb[j] == self.ub[j] || !free(self, v) {
                continue;
            }
            // `x_j - (b - a) x_v = a`, as a row that leaves with one of the two.
            let both = free(self, j);
            let i = self.rows.len();
            let mut row = vec![(j as u32, 1.0), (v as u32, a - b)];
            row.sort_by_key(|e| e.0);
            let side = a;
            for k in [j, v] {
                self.cols[k].push(i as u32);
                self.col_len[k] += 1;
            }
            self.rows.push(row);
            self.rl.push(side);
            self.ru.push(side);
            self.row_live.push(true);
            self.row_len.push(2);
            self.row_dirty.push(false);
            self.doubleton(i)?;
            if self.row_live[i] {
                self.remove_row(i); // declined: the other rows imply it
                continue;
            }
            let (gone, kept) = if self.col_live[j] { (v, j) } else { (j, v) };
            if both {
                stands.insert(gone, (kept, a == 1.0));
            }
            self.count("probing_equal_columns", 1);
            any = true;
        }
        Ok(any)
    }

    fn run(&mut self) -> Go<usize> {
        for j in 0..self.lb.len() {
            let (l, u) = (self.lb[j], self.ub[j]);
            self.tighten(j, l, u)?;
        }
        // Before the other rules can treat like items differently.
        if self.has(MERGE) {
            self.merge_items()?;
        }
        let mut before = self.size();
        let mut probes = if self.has(PROBE) { PROBE_ROUNDS } else { 0 };
        let mut probed = usize::MAX; // the size at the last probing
        for round in 0..MAX_ROUNDS {
            self.row_sweeps_if_on()?;
            if self.has(PARALLEL_ROWS) {
                self.parallel_rows()?;
            }
            if self.has(CONTAINED) {
                self.contained_equations()?;
                self.row_sweeps_if_on()?;
            }
            if self.has(GROUPS) {
                self.group_rows()?;
                self.row_sweeps_if_on()?;
            }
            if self.has(DOUBLETONS) || self.has(FREE) || self.has(FLOWS) {
                self.substitutions()?;
            }
            if self.has(DUAL) {
                self.dual_fixing()?;
            }
            if self.has(DOMINATED) {
                let done = self.dominated();
                self.acts.clear();
                done?;
            }
            if self.has(MERGE) {
                self.merge_items()?;
            }
            let size = self.size();
            if before - size.min(before) <= before / 1000 {
                // The other rules are done: probe, and go on with what it finds.
                let most = (probed as f64 * (1.0 - PROBE_MIN_SHARE)) as usize;
                if probes > 0 && size <= most {
                    probes -= 1;
                    probed = size;
                    if self.probe()? {
                        before = usize::MAX;
                        continue;
                    }
                }
                self.plain_columns()?;
                return Ok(round + 1);
            }
            before = size;
        }
        self.plain_columns()?;
        Ok(MAX_ROUNDS)
    }
}

/// The items' values for the sums that the first one's columns hold. Of a sum
/// `Y` over `k` items each gets `floor(Y / k)`, and `Y mod k` of them one
/// more, dealt out in turn from column to column. An item's value is then the
/// floor or ceiling of `Y / k`, within whole bounds, and its row's sum that of
/// the merged row's over `k`, within whole sides.
fn deal(x: &mut [f64], columns: &[Vec<u32>], signs: &[bool]) {
    let k = columns.len();
    let mut turn = 0;
    for (j, &positive) in signs.iter().enumerate() {
        let s = if positive { 1.0 } else { -1.0 };
        let total = (s * x[columns[0][j] as usize]).round();
        let low = (total / k as f64).floor();
        let more = (total - low * k as f64) as usize;
        for item in columns {
            x[item[j] as usize] = s * low;
        }
        for t in 0..more {
            x[columns[(turn + t) % k][j] as usize] += s;
        }
        turn = (turn + more) % k;
    }
}

/// A presolved model and the way back.
pub struct Presolved {
    model: Model,
    /// The columns kept.
    pub kept: Vec<u32>,
    /// Columns of the given model.
    given: usize,
    /// `"done"`, `"limit"` (stopped early, the reductions so far stand) or
    /// `"infeasible"`.
    pub status: &'static str,
    pub rounds: usize,
    pub seconds: f64,
}

/// A model `min cost·x + offset, row_lower <= A x <= row_upper, lower <= x <=
/// upper`, `A` in CSR.
#[derive(Clone, Default)]
pub struct Arrays {
    pub ptr: Vec<usize>,
    pub idx: Vec<u32>,
    pub val: Vec<f64>,
    pub row_lower: Vec<f64>,
    pub row_upper: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
    pub cost: Vec<f64>,
    pub integer: Vec<bool>,
    pub offset: f64,
}

impl Presolved {
    /// The reduced model (rows two-sided, in CSR).
    pub fn arrays(&self) -> Arrays {
        let m = &self.model;
        let mut position = vec![u32::MAX; m.lb.len()];
        for (k, &j) in self.kept.iter().enumerate() {
            position[j as usize] = k as u32;
        }
        let pick = |v: &[f64]| self.kept.iter().map(|&j| v[j as usize]).collect::<Vec<f64>>();
        let mut a = Arrays {
            ptr: vec![0],
            lower: pick(&m.lb),
            upper: pick(&m.ub),
            cost: pick(&m.cost),
            integer: self.kept.iter().map(|&j| m.int[j as usize]).collect(),
            offset: m.offset,
            ..Default::default()
        };
        for i in (0..m.rows.len()).filter(|&i| m.row_live[i]) {
            for &(j, v) in &m.rows[i] {
                if m.col_live[j as usize] {
                    a.idx.push(position[j as usize]);
                    a.val.push(v);
                }
            }
            a.ptr.push(a.idx.len());
            a.row_lower.push(m.rl[i]);
            a.row_upper.push(m.ru[i]);
        }
        a
    }

    /// Reductions by rule.
    pub fn counts(&self) -> Vec<(&'static str, u64)> {
        let mut names: Vec<_> = self.model.counts.iter().map(|(&k, &v)| (k, v)).collect();
        names.sort();
        names.push(("work", self.model.work));
        names
    }

    /// A point of the reduced model in the given model's columns.
    pub fn postsolve(&self, x: &[f64]) -> Vec<f64> {
        let mut full = vec![0.0; self.given];
        for (&j, &v) in self.kept.iter().zip(x) {
            full[j as usize] = v;
        }
        for step in self.model.steps.iter().rev() {
            match step {
                Step::Fix { j, v } => full[*j as usize] = *v,
                Step::Dominated { k, v, .. } => full[*k as usize] = *v,
                Step::Substitute { j, a, b, rest, lb, ub, int } => {
                    let sum: f64 = rest.iter().map(|&(k, v)| v * full[k as usize]).sum();
                    let v = (b - sum) / a;
                    let v = if *int { v.round() } else { v };
                    full[*j as usize] = v.max(*lb).min(*ub);
                }
                Step::Parallel { j, k, s, of_j, of_k } => {
                    let total = full[*j as usize];
                    // `x_k` starts nearest zero; `x_j` takes what it can.
                    let start = 0.0f64.max(of_k.0).min(of_k.1);
                    let own = (total - s * start).max(of_j.0).min(of_j.1);
                    let other = (total - own) / s;
                    let other = other.max(of_k.0).min(of_k.1);
                    full[*k as usize] = other;
                    full[*j as usize] = (total - s * other).max(of_j.0).min(of_j.1);
                }
                Step::Items { columns, signs, .. } => deal(&mut full, columns, signs),
            }
        }
        full
    }

    /// A point of the given model in the reduced columns. A reduction can
    /// have left this point out (and kept one as good): the caller checks
    /// it against the reduced model.
    pub fn crush(&self, x: &[f64]) -> Vec<f64> {
        let mut x = x.to_vec();
        for step in &self.model.steps {
            match step {
                Step::Fix { j, v } => x[*j as usize] = *v,
                Step::Dominated { j, k, v, up } => {
                    let more = (x[*k as usize] - v).max(0.0);
                    x[*j as usize] = (x[*j as usize] + more).min(up.max(x[*j as usize]));
                    x[*k as usize] = *v;
                }
                Step::Substitute { .. } => {}
                Step::Parallel { j, k, s, .. } => x[*j as usize] += s * x[*k as usize],
                Step::Items { columns, .. } => {
                    for (j, &first) in columns[0].iter().enumerate() {
                        x[first as usize] = columns.iter().map(|c| x[c[j] as usize]).sum();
                    }
                }
            }
        }
        self.kept.iter().map(|&j| x[j as usize]).collect()
    }

    /// A box of the reduced columns in the given ones: every point of it
    /// postsolves into the box returned. `lower` and `upper` are the given
    /// model's bounds.
    pub fn box_of(
        &self,
        low: &[f64],
        high: &[f64],
        lower: &[f64],
        upper: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let (mut l, mut u) = (lower.to_vec(), upper.to_vec());
        for (&j, (&a, &b)) in self.kept.iter().zip(low.iter().zip(high)) {
            (l[j as usize], u[j as usize]) = (a, b);
        }
        for step in self.model.steps.iter().rev() {
            match step {
                Step::Fix { j, v } | Step::Dominated { k: j, v, .. } => {
                    (l[*j as usize], u[*j as usize]) = (*v, *v);
                }
                Step::Substitute { .. } => {}
                Step::Parallel { j, k, of_j, of_k, .. } => {
                    (l[*j as usize], u[*j as usize]) = *of_j;
                    (l[*k as usize], u[*k as usize]) = *of_k;
                }
                Step::Items { columns, .. } => {
                    let k = columns.len() as f64;
                    for (t, &first) in columns[0].iter().enumerate() {
                        let first = first as usize;
                        let (a, b) = ((l[first] / k).floor(), (u[first] / k).ceil());
                        for item in columns {
                            (l[item[t] as usize], u[item[t] as usize]) = (a, b);
                        }
                    }
                }
            }
        }
        (l, u)
    }

    /// `coef·x[idx] <= rhs`, which holds for every feasible point of the given
    /// model, in the reduced columns (dense), or `None` where it has no such
    /// form. It holds at a reduced point if the given one does at what that
    /// point postsolves to.
    pub fn crush_row(&self, coef: &[f64], rhs: f64) -> Option<(Vec<f64>, f64)> {
        let mut a = coef.to_vec();
        let mut rhs = rhs;
        for step in &self.model.steps {
            match step {
                Step::Fix { j, v } | Step::Dominated { k: j, v, .. } => {
                    rhs -= std::mem::take(&mut a[*j as usize]) * v;
                }
                Step::Substitute { j, a: own, b, rest, .. } => {
                    let f = std::mem::take(&mut a[*j as usize]) / own;
                    if f != 0.0 {
                        rhs -= f * b;
                        for &(k, v) in rest {
                            a[k as usize] -= f * v;
                        }
                    }
                }
                Step::Parallel { j, k, s, .. } => {
                    let other = std::mem::take(&mut a[*k as usize]);
                    if (other - s * a[*j as usize]).abs() > 1e-12 * other.abs() {
                        return None;
                    }
                }
                Step::Items { columns, lower, .. } => {
                    for (t, &first) in columns[0].iter().enumerate() {
                        // `sum a_i x_i >= least · sum x_i + sum (a_i - least) l`.
                        let all = columns.iter().map(|c| a[c[t] as usize]);
                        let least = all.clone().fold(INF, f64::min);
                        let over: f64 = all.map(|v| v - least).sum();
                        if over > 0.0 {
                            if !lower[t].is_finite() {
                                return None;
                            }
                            rhs -= over * lower[t];
                        }
                        columns.iter().for_each(|c| a[c[t] as usize] = 0.0);
                        a[first as usize] = least;
                    }
                }
            }
        }
        if !rhs.is_finite() || a.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some((self.kept.iter().map(|&j| a[j as usize]).collect(), rhs))
    }
}

/// Presolves `min cost·x, row_lower <= A x <= row_upper, lower <= x <= upper`
/// with `A` in CSR (columns sorted, none twice). `rules` is a mask of the
/// rules to use; `work` the entries it may read.
/// An error names what is wrong with the arrays.
pub fn presolve_model(
    given: &Arrays,
    rules: u32,
    work: u64,
    seconds: f64,
) -> Result<Presolved, &'static str> {
    let started = Instant::now();
    let big = |v: &[f64]| -> Vec<f64> {
        v.iter().map(|&v| if v.abs() >= 1e20 { v.signum() * INF } else { v }).collect()
    };
    let (rl, ru) = (big(&given.row_lower), big(&given.row_upper));
    let (lb, ub) = (big(&given.lower), big(&given.upper));
    let (cost, int) = (given.cost.clone(), given.integer.clone());
    let (ptr, idx, data) = (&given.ptr, &given.idx, &given.val);
    let (m, n) = (rl.len(), lb.len());
    let wrong = ru.len() != m || ub.len() != n || cost.len() != n || int.len() != n;
    if wrong || ptr.len() != m + 1 || idx.len() != data.len() || ptr[m] != data.len() {
        return Err("the arrays' lengths do not match");
    }
    let mut rows = Vec::with_capacity(m);
    let mut cols = vec![Vec::new(); n];
    for i in 0..m {
        let row: Vec<Entry> = (ptr[i]..ptr[i + 1])
            .filter(|&k| data[k] != 0.0)
            .map(|k| (idx[k], data[k]))
            .collect();
        let sorted = row.windows(2).all(|w| w[0].0 < w[1].0);
        if !sorted || row.last().is_some_and(|e| e.0 as usize >= n) {
            return Err("column indices not in order");
        }
        for &(j, _) in &row {
            cols[j as usize].push(i as u32);
        }
        rows.push(row);
    }
    let mut model = Model {
        row_len: rows.iter().map(Vec::len).collect(),
        col_len: cols.iter().map(Vec::len).collect(),
        rows,
        cols,
        rl,
        ru,
        lb,
        ub,
        cost,
        offset: 0.0,
        int,
        row_live: vec![true; m],
        col_live: vec![true; n],
        row_dirty: vec![true; m],
        acts: Vec::new(),
        steps: Vec::new(),
        rules,
        work: 0,
        work_limit: work,
        probe_work: 0,
        deadline: started + Duration::from_secs_f64(seconds.clamp(0.0, 1e6)),
        counts: HashMap::new(),
    };
    let (status, rounds) = match model.run() {
        Ok(rounds) => ("done", rounds),
        Err(Stop::Limit) => ("limit", 0),
        Err(Stop::Infeasible) => ("infeasible", 0),
    };
    let kept = (0..n as u32).filter(|&j| model.col_live[j as usize]).collect();
    Ok(Presolved {
        model,
        kept,
        given: n,
        status,
        rounds,
        seconds: started.elapsed().as_secs_f64(),
    })
}

#[cfg(feature = "python")]
mod python {
    use super::*;
    use pyo3::exceptions::PyValueError;

    #[pyclass(name = "Presolved", module = "jaddle._native")]
    pub struct PyPresolved {
        inner: Presolved,
    }

    type Vector<'py> = Bound<'py, PyArray1<f64>>;

    fn sized(name: &str, held: usize, wanted: usize) -> PyResult<()> {
        if held == wanted {
            return Ok(());
        }
        Err(PyValueError::new_err(format!("the {name} has {held} entries for {wanted} columns")))
    }

    #[pymethods]
    impl PyPresolved {
        #[getter]
        fn status(&self) -> &'static str {
            self.inner.status
        }

        #[getter]
        fn rounds(&self) -> usize {
            self.inner.rounds
        }

        #[getter]
        fn seconds(&self) -> f64 {
            self.inner.seconds
        }

        /// The reduced model's arrays (rows two-sided, in CSR).
        fn arrays<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let a = self.inner.arrays();
            let d = PyDict::new(py);
            d.set_item("indptr", out(py, a.ptr.iter().map(|&v| v as i64).collect::<Vec<_>>()))?;
            d.set_item("indices", out(py, a.idx.iter().map(|&v| v as i64).collect::<Vec<_>>()))?;
            d.set_item("data", out(py, a.val))?;
            d.set_item("row_lower", out(py, a.row_lower))?;
            d.set_item("row_upper", out(py, a.row_upper))?;
            d.set_item("lower", out(py, a.lower))?;
            d.set_item("upper", out(py, a.upper))?;
            d.set_item("cost", out(py, a.cost))?;
            d.set_item("integer", out(py, a.integer))?;
            let kept: Vec<i64> = self.inner.kept.iter().map(|&j| j as i64).collect();
            d.set_item("columns", out(py, kept))?;
            d.set_item("offset", a.offset)?;
            Ok(d)
        }

        /// Reductions by rule.
        fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
            let d = PyDict::new(py);
            for (k, v) in self.inner.counts() {
                d.set_item(k, v)?;
            }
            Ok(d)
        }

        fn postsolve<'py>(
            &self,
            py: Python<'py>,
            x: &Bound<'py, PyAny>,
        ) -> PyResult<Vector<'py>> {
            let x = f64s(x)?;
            sized("point", slice(&x).len(), self.inner.kept.len())?;
            Ok(out(py, self.inner.postsolve(slice(&x))))
        }

        fn crush<'py>(&self, py: Python<'py>, x: &Bound<'py, PyAny>) -> PyResult<Vector<'py>> {
            let x = f64s(x)?;
            sized("point", slice(&x).len(), self.inner.given)?;
            Ok(out(py, self.inner.crush(slice(&x))))
        }

        fn box_of<'py>(
            &self,
            py: Python<'py>,
            low: &Bound<'py, PyAny>,
            high: &Bound<'py, PyAny>,
            lower: &Bound<'py, PyAny>,
            upper: &Bound<'py, PyAny>,
        ) -> PyResult<(Vector<'py>, Vector<'py>)> {
            let (low, high, lower, upper) = (f64s(low)?, f64s(high)?, f64s(lower)?, f64s(upper)?);
            let (low, high, lower, upper) =
                (slice(&low), slice(&high), slice(&lower), slice(&upper));
            sized("box", low.len(), self.inner.kept.len())?;
            sized("box", high.len(), self.inner.kept.len())?;
            sized("box", lower.len(), self.inner.given)?;
            sized("box", upper.len(), self.inner.given)?;
            let (l, u) = self.inner.box_of(low, high, lower, upper);
            Ok((out(py, l), out(py, u)))
        }

        fn crush_row<'py>(
            &self,
            py: Python<'py>,
            coef: &Bound<'py, PyAny>,
            rhs: f64,
        ) -> PyResult<Option<(Vector<'py>, f64)>> {
            let coef = f64s(coef)?;
            sized("row", slice(&coef).len(), self.inner.given)?;
            Ok(self.inner.crush_row(slice(&coef), rhs).map(|(a, rhs)| (out(py, a), rhs)))
        }
    }

    /// `presolve_model` of numpy arrays.
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    pub fn presolve<'py>(
        py: Python<'py>,
        indptr: &Bound<'py, PyAny>,
        indices: &Bound<'py, PyAny>,
        data: &Bound<'py, PyAny>,
        row_lower: &Bound<'py, PyAny>,
        row_upper: &Bound<'py, PyAny>,
        lower: &Bound<'py, PyAny>,
        upper: &Bound<'py, PyAny>,
        cost: &Bound<'py, PyAny>,
        integer: &Bound<'py, PyAny>,
        rules: u32,
        work: u64,
        seconds: f64,
    ) -> PyResult<PyPresolved> {
        let (ptr, idx) = (ixs(indptr)?, ixs(indices)?);
        let (ptr, idx) = (ptr.view(), idx.view());
        let copy = |v: &Bound<'py, PyAny>| -> PyResult<Vec<f64>> { Ok(slice(&f64s(v)?).to_vec()) };
        let given = Arrays {
            ptr: (0..ptr.len()).map(|k| ptr.at(k)).collect(),
            idx: (0..idx.len()).map(|k| idx.at(k) as u32).collect(),
            val: copy(data)?,
            row_lower: copy(row_lower)?,
            row_upper: copy(row_upper)?,
            lower: copy(lower)?,
            upper: copy(upper)?,
            cost: copy(cost)?,
            integer: slice(&bools(integer)?).to_vec(),
            offset: 0.0,
        };
        py.detach(|| presolve_model(&given, rules, work, seconds))
            .map(|inner| PyPresolved { inner })
            .map_err(PyValueError::new_err)
    }
}

#[cfg(feature = "python")]
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<python::PyPresolved>()?;
    m.add_function(wrap_pyfunction!(python::presolve, m)?)?;
    Ok(())
}
