//! The model the search works on, and the checks of its points.

use std::sync::Arc;

use crate::presolve::Arrays;
use crate::simplex::matrix::TreeLp;

const INF: f64 = f64::INFINITY;
/// An integer's bound may be this far off its integer by rounding.
const ROUND_SLACK: f64 = 1e-6;

/// `arrays` with infinite bounds as infinities and integers' bounds rounded
/// inward.
pub fn cleaned(mut arrays: Arrays) -> Arrays {
    let big = |v: &mut Vec<f64>| {
        for v in v.iter_mut().filter(|v| v.abs() >= 1e20) {
            *v = v.signum() * INF;
        }
    };
    big(&mut arrays.row_lower);
    big(&mut arrays.row_upper);
    big(&mut arrays.lower);
    big(&mut arrays.upper);
    for j in (0..arrays.integer.len()).filter(|&j| arrays.integer[j]) {
        arrays.lower[j] = (arrays.lower[j] - ROUND_SLACK).ceil();
        arrays.upper[j] = (arrays.upper[j] + ROUND_SLACK).floor();
    }
    arrays
}

pub fn objective(a: &Arrays, x: &[f64]) -> f64 {
    a.cost.iter().zip(x).map(|(c, x)| c * x).sum::<f64>() + a.offset
}

/// Whether `x` keeps every row (to `tol` relative to `1 + |side|`), bound and
/// integer.
pub fn is_feasible(a: &Arrays, x: &[f64], tol: f64) -> bool {
    let columns = x.iter().enumerate().all(|(j, &v)| {
        v.is_finite()
            && v >= a.lower[j] - tol
            && v <= a.upper[j] + tol
            && (!a.integer[j] || (v - v.round()).abs() <= tol)
    });
    columns
        && (0..a.row_lower.len()).all(|i| {
            let at = a.ptr[i]..a.ptr[i + 1];
            let act: f64 = at.map(|k| a.val[k] * x[a.idx[k] as usize]).sum();
            let (lo, up) = (a.row_lower[i], a.row_upper[i]);
            (lo == -INF || act >= lo - tol * (1.0 + lo.abs()))
                && (up == INF || act <= up + tol * (1.0 + up.abs()))
        })
}

/// `arrays` as `A_eq x = b_eq`, `A x <= b`, the equations first.
pub fn standard_form(a: &Arrays) -> TreeLp {
    let n = a.cost.len();
    let m = a.row_lower.len();
    // (row, sign) of each row of the standard form.
    let mut rows: Vec<(usize, f64)> =
        (0..m).filter(|&i| a.row_lower[i] == a.row_upper[i]).map(|i| (i, 1.0)).collect();
    let n_eq = rows.len();
    let free = |i: &usize| a.row_lower[*i] != a.row_upper[*i];
    rows.extend((0..m).filter(free).filter(|&i| a.row_upper[i] < INF).map(|i| (i, 1.0)));
    rows.extend((0..m).filter(free).filter(|&i| a.row_lower[i] > -INF).map(|i| (i, -1.0)));
    let b = rows
        .iter()
        .map(|&(i, s)| if s > 0.0 { a.row_upper[i] } else { -a.row_lower[i] })
        .collect();
    let mut ptr = vec![0usize; n + 1];
    for &(i, _) in &rows {
        for k in a.ptr[i]..a.ptr[i + 1] {
            ptr[a.idx[k] as usize + 1] += 1;
        }
    }
    for j in 0..n {
        ptr[j + 1] += ptr[j];
    }
    let mut next = ptr.clone();
    let mut idx = vec![0usize; ptr[n]];
    let mut val = vec![0.0; ptr[n]];
    for (r, &(i, s)) in rows.iter().enumerate() {
        for k in a.ptr[i]..a.ptr[i + 1] {
            let at = &mut next[a.idx[k] as usize];
            idx[*at] = r;
            val[*at] = s * a.val[k];
            *at += 1;
        }
    }
    TreeLp::from_csc(rows.len(), n, n_eq, a.cost.clone(), b, &ptr, &idx, &val)
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// The largest `g` with the objective (without its offset) a multiple of `g`
/// at every point with whole integers, or 0: continuous columns must cost
/// nothing, and the costs times a power of ten up to 10^4 be whole.
pub fn objective_step(cost: &[f64], integer: &[bool]) -> f64 {
    if cost.iter().zip(integer).any(|(&c, &int)| c != 0.0 && !int) {
        return 0.0;
    }
    let costs: Vec<f64> = cost.iter().filter(|&&c| c != 0.0).map(|c| c.abs()).collect();
    if costs.is_empty() {
        return 0.0;
    }
    for scale in [1.0, 10.0, 100.0, 1e3, 1e4] {
        let scaled = costs.iter().map(|c| c * scale);
        if scaled.clone().any(|v| v >= 2f64.powi(52)) {
            return 0.0;
        }
        if scaled.clone().all(|v| (v - v.round()).abs() <= 1e-9 * v.max(1.0)) {
            return scaled.fold(0, |g, v| gcd(g, v.round() as u64)) as f64 / scale;
        }
    }
    0.0
}

/// What the search works on.
pub struct Problem {
    pub arrays: Arrays,
    pub lp: Arc<TreeLp>,
    /// Inequality rows of `lp`.
    pub n_ineq: usize,
    /// `objective_step`, 0 for none.
    pub step: f64,
}

impl Problem {
    pub fn new(arrays: Arrays) -> Self {
        let lp = standard_form(&arrays);
        let step = objective_step(&arrays.cost, &arrays.integer);
        Problem { n_ineq: lp.m - lp.n_eq, lp: Arc::new(lp), step, arrays }
    }

    pub fn n(&self) -> usize {
        self.arrays.cost.len()
    }

    /// `c·x`, without the offset: what the search compares.
    pub fn value(&self, x: &[f64]) -> f64 {
        self.arrays.cost.iter().zip(x).map(|(c, x)| c * x).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps() {
        assert_eq!(objective_step(&[6.0, 9.0], &[true, true]), 3.0);
        assert_eq!(objective_step(&[0.5, 0.25], &[true, true]), 0.25);
        assert_eq!(objective_step(&[1.0, 0.1], &[true, false]), 0.0);
        assert_eq!(objective_step(&[std::f64::consts::PI], &[true]), 0.0);
    }

    #[test]
    fn two_sided_rows_split() {
        let a = Arrays {
            ptr: vec![0, 2, 4, 5],
            idx: vec![0, 1, 0, 1, 0],
            val: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            row_lower: vec![-1.0, 7.0, -INF],
            row_upper: vec![6.0, 7.0, 9.0],
            lower: vec![0.0; 2],
            upper: vec![INF; 2],
            cost: vec![1.0; 2],
            integer: vec![false; 2],
            offset: 0.0,
        };
        let lp = standard_form(&a);
        assert_eq!((lp.n_eq, lp.m, lp.b.clone()), (1, 4, vec![7.0, 6.0, 9.0, 1.0]));
        assert!(is_feasible(&a, &[1.0, 1.0], 1e-9));
        assert!(!is_feasible(&a, &[1.0, 1.1], 1e-9));
    }
}
