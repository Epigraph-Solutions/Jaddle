//! Immutable LP matrix representation (`TreeLp`) shared across threads via
//! `Arc`, with CSC + CSR storage, power-of-2 Ruiz equilibration scaling,
//! incremental cut-row appending, and direct Rust rigorous Lagrangian /
//! Farkas bounding matching `bound.rs`.

use crate::common::pymax;

const INF: f64 = f64::INFINITY;

/// Nearest power of 2 to `x > 0`, clamped to `[2^-20, 2^20]`.
#[inline]
fn nearest_pow2(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    let exp = x.log2().round().clamp(-20.0, 20.0) as i32;
    2.0_f64.powi(exp)
}

#[inline(always)]
fn term(rj: f64, lo: f64, up: f64) -> f64 {
    if rj > 0.0 {
        rj * lo
    } else if rj < 0.0 {
        rj * up
    } else {
        0.0
    }
}

#[inline(always)]
fn widen(value: f64, down: bool, continuous: bool) -> f64 {
    if !continuous {
        return value;
    }
    let step = 1e-7 * (1.0 + value.abs());
    if down {
        value - step
    } else {
        value + step
    }
}

/// Shared immutable LP data in Jaddle standard form:
///
/// ```text
///     min cᵀx
///     s.t. A_eq x = b_eq        (rows 0..n_eq)
///          A_ineq x <= b_ineq   (rows n_eq..m)
/// ```
///
/// Internal computational form adds slack variables `s_i` (`n + i`) with
/// `A x + s = b`, where `s_i in [0, 0]` for `i < n_eq` and `s_i in [0, +inf)`
/// for `i >= n_eq`.
pub struct TreeLp {
    pub n: usize,
    pub m: usize,
    pub n_eq: usize,

    // Unscaled problem data (for rigorous bounding and returning solutions).
    pub c: Vec<f64>,
    pub b: Vec<f64>,
    pub c_max_abs: f64,

    // CSC of A (n columns; explicit zeros dropped, row indices sorted).
    pub csc_ptr: Vec<usize>,
    pub csc_idx: Vec<u32>,
    pub csc_val: Vec<f64>,

    // CSR of A (m rows; built from CSC, col indices sorted).
    pub csr_ptr: Vec<usize>,
    pub csr_idx: Vec<u32>,
    pub csr_val: Vec<f64>,

    // Power-of-2 Ruiz equilibration: A_sc = diag(row_scale) * A * diag(col_scale).
    pub scaled: bool,
    pub row_scale: Vec<f64>,
    pub col_scale: Vec<f64>,
    pub inv_row_scale: Vec<f64>,
    pub inv_col_scale: Vec<f64>,

    // Scaled values (same sparsity pattern as csc/csr).
    pub sc_c: Vec<f64>,
    pub sc_b: Vec<f64>,
    pub sc_csc_val: Vec<f64>,
    pub sc_csr_val: Vec<f64>,
}

impl TreeLp {
    /// Build a `TreeLp` from CSC arrays `(csc_ptr, csc_idx, csc_val)`,
    /// objective `c`, RHS `b`, and equality row count `n_eq`.
    pub fn from_csc(
        m: usize,
        n: usize,
        n_eq: usize,
        c: Vec<f64>,
        b: Vec<f64>,
        raw_ptr: &[usize],
        raw_idx: &[usize],
        raw_val: &[f64],
    ) -> Self {
        debug_assert_eq!(c.len(), n);
        debug_assert_eq!(b.len(), m);
        debug_assert_eq!(raw_ptr.len(), n + 1);

        // Strip explicit zeros and ensure each column's row indices are sorted.
        let mut csc_ptr = Vec::with_capacity(n + 1);
        let mut csc_idx = Vec::with_capacity(raw_val.len());
        let mut csc_val = Vec::with_capacity(raw_val.len());
        let mut col_buf: Vec<(usize, f64)> = Vec::new();
        csc_ptr.push(0);
        for j in 0..n {
            let start = raw_ptr[j];
            let end = raw_ptr[j + 1];
            col_buf.clear();
            let mut sorted = true;
            let mut prev = 0usize;
            for k in start..end {
                let v = raw_val[k];
                if v == 0.0 {
                    continue;
                }
                let r = raw_idx[k];
                if !col_buf.is_empty() && r <= prev {
                    sorted = false;
                }
                prev = r;
                col_buf.push((r, v));
            }
            if !sorted {
                col_buf.sort_unstable_by_key(|&(r, _)| r);
                // Merge any duplicate row indices just in case.
                let mut w = 0usize;
                for i in 0..col_buf.len() {
                    if w > 0 && col_buf[w - 1].0 == col_buf[i].0 {
                        col_buf[w - 1].1 += col_buf[i].1;
                    } else {
                        col_buf[w] = col_buf[i];
                        w += 1;
                    }
                }
                col_buf.truncate(w);
            }
            for &(r, v) in &col_buf {
                if v != 0.0 {
                    csc_idx.push(r as u32);
                    csc_val.push(v);
                }
            }
            csc_ptr.push(csc_idx.len());
        }

        // Build CSR from CSC via counting sort (columns visited in order 0..n,
        // so each CSR row's column indices are automatically sorted).
        let nnz = csc_val.len();
        let mut csr_ptr = vec![0usize; m + 1];
        for &r in &csc_idx {
            csr_ptr[r as usize + 1] += 1;
        }
        for i in 0..m {
            csr_ptr[i + 1] += csr_ptr[i];
        }
        let mut csr_idx = vec![0u32; nnz];
        let mut csr_val = vec![0.0_f64; nnz];
        let mut cursor = csr_ptr[..m].to_vec();
        for j in 0..n {
            for k in csc_ptr[j]..csc_ptr[j + 1] {
                let r = csc_idx[k] as usize;
                let pos = cursor[r];
                csr_idx[pos] = j as u32;
                csr_val[pos] = csc_val[k];
                cursor[r] = pos + 1;
            }
        }

        let c_max_abs = c.iter().fold(0.0_f64, |acc, &v| pymax(acc, v.abs()));

        // Check dynamic range to decide whether Ruiz equilibration is needed.
        let mut a_min = INF;
        let mut a_max = 0.0_f64;
        for &v in &csc_val {
            let av = v.abs();
            if av > 0.0 {
                if av < a_min {
                    a_min = av;
                }
                if av > a_max {
                    a_max = av;
                }
            }
        }
        let need_scale = nnz > 0 && a_max > 0.0 && (a_max / a_min > 1e2 || a_max > 1e3 || a_min < 1e-2);

        let mut row_scale = vec![1.0_f64; m];
        let mut col_scale = vec![1.0_f64; n];
        if need_scale {
            let mut r_norm = vec![0.0_f64; m];
            let mut c_norm = vec![0.0_f64; n];
            for _ in 0..6 {
                r_norm.fill(0.0);
                for j in 0..n {
                    let cs = col_scale[j];
                    for k in csc_ptr[j]..csc_ptr[j + 1] {
                        let r = csc_idx[k] as usize;
                        let av = (row_scale[r] * csc_val[k] * cs).abs();
                        if av > r_norm[r] {
                            r_norm[r] = av;
                        }
                    }
                }
                for i in 0..m {
                    if r_norm[i] > 0.0 {
                        row_scale[i] = nearest_pow2(row_scale[i] / r_norm[i].sqrt());
                    }
                }
                c_norm.fill(0.0);
                for j in 0..n {
                    let cs = col_scale[j];
                    let mut mx = 0.0_f64;
                    for k in csc_ptr[j]..csc_ptr[j + 1] {
                        let av = (row_scale[csc_idx[k] as usize] * csc_val[k] * cs).abs();
                        if av > mx {
                            mx = av;
                        }
                    }
                    c_norm[j] = mx;
                }
                for j in 0..n {
                    if c_norm[j] > 0.0 {
                        col_scale[j] = nearest_pow2(col_scale[j] / c_norm[j].sqrt());
                    }
                }
            }
        }

        let inv_row_scale: Vec<f64> = row_scale.iter().map(|&s| 1.0 / s).collect();
        let inv_col_scale: Vec<f64> = col_scale.iter().map(|&s| 1.0 / s).collect();

        let (sc_c, sc_b, sc_csc_val, sc_csr_val) = if need_scale {
            let sc_c: Vec<f64> = (0..n).map(|j| c[j] * col_scale[j]).collect();
            let sc_b: Vec<f64> = (0..m).map(|i| b[i] * row_scale[i]).collect();
            let mut sc_csc_val = vec![0.0; nnz];
            for j in 0..n {
                let cs = col_scale[j];
                for k in csc_ptr[j]..csc_ptr[j + 1] {
                    sc_csc_val[k] = row_scale[csc_idx[k] as usize] * csc_val[k] * cs;
                }
            }
            let mut sc_csr_val = vec![0.0; nnz];
            for i in 0..m {
                let rs = row_scale[i];
                for k in csr_ptr[i]..csr_ptr[i + 1] {
                    sc_csr_val[k] = rs * csr_val[k] * col_scale[csr_idx[k] as usize];
                }
            }
            (sc_c, sc_b, sc_csc_val, sc_csr_val)
        } else {
            (c.clone(), b.clone(), csc_val.clone(), csr_val.clone())
        };

        TreeLp {
            n,
            m,
            n_eq,
            c,
            b,
            c_max_abs,
            csc_ptr,
            csc_idx,
            csc_val,
            csr_ptr,
            csr_idx,
            csr_val,
            scaled: need_scale,
            row_scale,
            col_scale,
            inv_row_scale,
            inv_col_scale,
            sc_c,
            sc_b,
            sc_csc_val,
            sc_csr_val,
        }
    }

    /// Return a new `TreeLp` with additional `<=` inequality rows appended
    /// (CSR format for the new rows). Existing rows keep their exact indices
    /// and existing row/column scales are preserved so bases remain aligned.
    pub fn with_appended_ineq_rows(
        &self,
        new_b: &[f64],
        row_ptr: &[usize],
        row_idx: &[usize],
        row_val: &[f64],
    ) -> Self {
        let add_m = new_b.len();
        if add_m == 0 {
            return TreeLp {
                n: self.n,
                m: self.m,
                n_eq: self.n_eq,
                c: self.c.clone(),
                b: self.b.clone(),
                c_max_abs: self.c_max_abs,
                csc_ptr: self.csc_ptr.clone(),
                csc_idx: self.csc_idx.clone(),
                csc_val: self.csc_val.clone(),
                csr_ptr: self.csr_ptr.clone(),
                csr_idx: self.csr_idx.clone(),
                csr_val: self.csr_val.clone(),
                scaled: self.scaled,
                row_scale: self.row_scale.clone(),
                col_scale: self.col_scale.clone(),
                inv_row_scale: self.inv_row_scale.clone(),
                inv_col_scale: self.inv_col_scale.clone(),
                sc_c: self.sc_c.clone(),
                sc_b: self.sc_b.clone(),
                sc_csc_val: self.sc_csc_val.clone(),
                sc_csr_val: self.sc_csr_val.clone(),
            };
        }

        let new_m = self.m + add_m;
        let mut b = Vec::with_capacity(new_m);
        b.extend_from_slice(&self.b);
        b.extend_from_slice(new_b);

        let mut csr_ptr = Vec::with_capacity(new_m + 1);
        csr_ptr.extend_from_slice(&self.csr_ptr);
        let mut csr_idx = self.csr_idx.clone();
        let mut csr_val = self.csr_val.clone();
        let mut row_buf: Vec<(usize, f64)> = Vec::new();
        for i in 0..add_m {
            row_buf.clear();
            for k in row_ptr[i]..row_ptr[i + 1] {
                let v = row_val[k];
                if v != 0.0 {
                    row_buf.push((row_idx[k], v));
                }
            }
            row_buf.sort_unstable_by_key(|&(j, _)| j);
            for &(j, v) in &row_buf {
                csr_idx.push(j as u32);
                csr_val.push(v);
            }
            csr_ptr.push(csr_idx.len());
        }

        // Rebuild CSC from CSR in O(nnz).
        let nnz = csr_val.len();
        let mut csc_ptr = vec![0usize; self.n + 1];
        for &j in &csr_idx {
            csc_ptr[j as usize + 1] += 1;
        }
        for j in 0..self.n {
            csc_ptr[j + 1] += csc_ptr[j];
        }
        let mut csc_idx = vec![0u32; nnz];
        let mut csc_val = vec![0.0_f64; nnz];
        let mut cursor = csc_ptr[..self.n].to_vec();
        for i in 0..new_m {
            for k in csr_ptr[i]..csr_ptr[i + 1] {
                let j = csr_idx[k] as usize;
                let pos = cursor[j];
                csc_idx[pos] = i as u32;
                csc_val[pos] = csr_val[k];
                cursor[j] = pos + 1;
            }
        }

        // Keep existing row/col scales; scale each new row by its infinity norm.
        let mut row_scale = Vec::with_capacity(new_m);
        row_scale.extend_from_slice(&self.row_scale);
        let mut scaled = self.scaled;
        for i in self.m..new_m {
            let mut mx = 0.0_f64;
            for k in csr_ptr[i]..csr_ptr[i + 1] {
                let av = (csr_val[k] * self.col_scale[csr_idx[k] as usize]).abs();
                if av > mx {
                    mx = av;
                }
            }
            let rs = if mx > 0.0 && (scaled || mx > 1e3 || mx < 1e-2) {
                scaled = true;
                nearest_pow2(1.0 / mx)
            } else {
                1.0
            };
            row_scale.push(rs);
        }
        let inv_row_scale: Vec<f64> = row_scale.iter().map(|&s| 1.0 / s).collect();
        let col_scale = self.col_scale.clone();
        let inv_col_scale = self.inv_col_scale.clone();

        let (sc_c, sc_b, sc_csc_val, sc_csr_val) = if scaled {
            let sc_c: Vec<f64> = (0..self.n).map(|j| self.c[j] * col_scale[j]).collect();
            let sc_b: Vec<f64> = (0..new_m).map(|i| b[i] * row_scale[i]).collect();
            let mut sc_csc_val = vec![0.0; nnz];
            for j in 0..self.n {
                let cs = col_scale[j];
                for k in csc_ptr[j]..csc_ptr[j + 1] {
                    sc_csc_val[k] = row_scale[csc_idx[k] as usize] * csc_val[k] * cs;
                }
            }
            let mut sc_csr_val = vec![0.0; nnz];
            for i in 0..new_m {
                let rs = row_scale[i];
                for k in csr_ptr[i]..csr_ptr[i + 1] {
                    sc_csr_val[k] = rs * csr_val[k] * col_scale[csr_idx[k] as usize];
                }
            }
            (sc_c, sc_b, sc_csc_val, sc_csr_val)
        } else {
            (self.c.clone(), b.clone(), csc_val.clone(), csr_val.clone())
        };

        TreeLp {
            n: self.n,
            m: new_m,
            n_eq: self.n_eq,
            c: self.c.clone(),
            b,
            c_max_abs: self.c_max_abs,
            csc_ptr,
            csc_idx,
            csc_val,
            csr_ptr,
            csr_idx,
            csr_val,
            scaled,
            row_scale,
            col_scale,
            inv_row_scale,
            inv_col_scale,
            sc_c,
            sc_b,
            sc_csc_val,
            sc_csr_val,
        }
    }

    /// Exact match to `jaddle._native.bound.exact_side_bound`: computes the
    /// rigorous widened Lagrangian bound over `[lower, upper]` for Jaddle-convention
    /// duals `y` (`y[n_eq..] >= 0`, `L = cᵀx + yᵀ(Ax - b)`).
    pub fn exact_side_bound(
        &self,
        y: &[f64],
        lower: &[f64],
        upper: &[f64],
        is_int: &[bool],
        roundoff: f64,
        tol: f64,
    ) -> (f64, bool) {
        let limit = roundoff * (1.0 + self.c_max_abs);
        let mut constant = 0.0_f64;
        for i in 0..self.m {
            let yi = if i >= self.n_eq && y[i] < 0.0 { 0.0 } else { y[i] };
            constant -= self.b[i] * yi;
        }
        let mut total = 0.0_f64;
        let mut rigorous = true;
        for j in 0..self.n {
            let mut s = 0.0_f64;
            for k in self.csc_ptr[j]..self.csc_ptr[j + 1] {
                let i = self.csc_idx[k] as usize;
                let yi = if i >= self.n_eq && y[i] < 0.0 { 0.0 } else { y[i] };
                s += self.csc_val[k] * yi;
            }
            let mut rj = self.c[j] + s;
            let (lo, up) = (lower[j], upper[j]);
            if ((rj > 0.0 && !lo.is_finite()) || (rj < 0.0 && !up.is_finite()))
                && rj.abs() <= limit
            {
                rj = 0.0;
            }
            let cont = !is_int[j];
            let t = term(rj, widen(lo, true, cont), widen(up, false, cont));
            if !t.is_finite() {
                if rj.abs() > tol {
                    return (-INF, true);
                }
                rigorous = false;
                continue;
            }
            total += t;
        }
        (constant + total, rigorous)
    }

    /// `exact_side_bound` over the box itself: its continuous bounds are not
    /// widened, and a bound on the rounding error comes off instead. Widening
    /// costs `1e-7·|r|` a column, which large costs turn into a gap: 9 of 6742
    /// on binkar10_1 (costs to 1e6). `None` where it says nothing.
    pub fn box_side_bound(
        &self,
        y: &[f64],
        lower: &[f64],
        upper: &[f64],
        roundoff: f64,
    ) -> Option<f64> {
        let limit = roundoff * (1.0 + self.c_max_abs);
        let dual = |i: usize| if i >= self.n_eq && y[i] < 0.0 { 0.0 } else { y[i] };
        let (mut total, mut size) = (0.0_f64, 0.0_f64);
        for i in 0..self.m {
            let t = self.b[i] * dual(i);
            total -= t;
            size += t.abs();
        }
        for j in 0..self.n {
            let (mut rj, mut terms) = (self.c[j], self.c[j].abs());
            for k in self.csc_ptr[j]..self.csc_ptr[j + 1] {
                let t = self.csc_val[k] * dual(self.csc_idx[k] as usize);
                rj += t;
                terms += t.abs();
            }
            let end = if rj > 0.0 { lower[j] } else { upper[j] };
            if rj == 0.0 || !end.is_finite() && rj.abs() <= limit {
                continue;
            }
            if !end.is_finite() {
                return None;
            }
            total += rj * end;
            size += terms * end.abs();
        }
        // Each sum is off by at most its length times 1.1e-16 of its size.
        let length = (self.n + 2 * self.m + 2) as f64;
        let bound = total - 2.3e-16 * length * size;
        bound.is_finite().then_some(bound)
    }

    /// Fused `exact_side_bound` + `lagrangian_terms` + `reduced_cost_tightening`
    /// in a single pass over CSC of `A` (zero extra matvecs, zero temporary
    /// numpy allocations).
    ///
    /// Computes `(constant, r, bound, rigorous)` and, when `rigorous` and
    /// `cutoff` is finite with `bound < cutoff`, tightens `lower`/`upper` in
    /// place for integer variables and returns the tightened column indices in
    /// `rc_moved`.
    #[allow(clippy::too_many_arguments)]
    pub fn exact_bound_and_rc_fix(
        &self,
        y: &[f64],
        lower: &mut [f64],
        upper: &mut [f64],
        is_int: &[bool],
        roundoff: f64,
        tol: f64,
        cutoff: f64,
        r_out: &mut [f64],
        rc_moved: &mut Vec<usize>,
    ) -> (f64, f64, bool) {
        rc_moved.clear();
        let limit = roundoff * (1.0 + self.c_max_abs);
        let mut constant = 0.0_f64;
        for i in 0..self.m {
            let yi = if i >= self.n_eq && y[i] < 0.0 { 0.0 } else { y[i] };
            constant -= self.b[i] * yi;
        }
        let mut total = 0.0_f64;
        let mut rigorous = true;
        let mut hit_neg_inf = false;
        for j in 0..self.n {
            let mut s = 0.0_f64;
            for k in self.csc_ptr[j]..self.csc_ptr[j + 1] {
                let i = self.csc_idx[k] as usize;
                let yi = if i >= self.n_eq && y[i] < 0.0 { 0.0 } else { y[i] };
                s += self.csc_val[k] * yi;
            }
            let rj_raw = self.c[j] + s;
            r_out[j] = rj_raw;
            if hit_neg_inf {
                continue;
            }
            let mut rj = rj_raw;
            let (lo, up) = (lower[j], upper[j]);
            if ((rj > 0.0 && !lo.is_finite()) || (rj < 0.0 && !up.is_finite()))
                && rj.abs() <= limit
            {
                rj = 0.0;
            }
            let cont = !is_int[j];
            let t = term(rj, widen(lo, true, cont), widen(up, false, cont));
            if !t.is_finite() {
                if rj.abs() > tol {
                    hit_neg_inf = true;
                    continue;
                }
                rigorous = false;
                continue;
            }
            total += t;
        }
        let bound = if hit_neg_inf { -INF } else { constant + total };
        if rigorous && cutoff.is_finite() && bound.is_finite() && bound < cutoff {
            let room = crate::bound::reduced_cost_room(cutoff, bound);
            if room >= 0.0 {
                for j in 0..self.n {
                    if !is_int[j] {
                        continue;
                    }
                    let rj = r_out[j];
                    if rj > 0.0 {
                        let reach = room / rj;
                        let nu = (lower[j] + reach + 1e-6).floor();
                        if nu.abs() < crate::bound::MAX_FIXED_BOUND && nu < upper[j] {
                            upper[j] = nu;
                            rc_moved.push(j);
                        }
                    } else if rj < 0.0 {
                        let reach = room / (-rj);
                        let nl = (upper[j] - reach - 1e-6).ceil();
                        if nl.abs() < crate::bound::MAX_FIXED_BOUND && nl > lower[j] {
                            lower[j] = nl;
                            rc_moved.push(j);
                        }
                    }
                }
            }
        }
        (constant, bound, rigorous)
    }

    /// Rigorously verify that a Jaddle-convention Farkas ray `ray` (`ray[n_eq..] >= 0`)
    /// proves primal infeasibility of `A_eq x = b_eq, A_ineq x <= b_ineq, lower <= x <= upper`
    /// (with continuous bounds widened outward, matching `exact_side_bound`).
    ///
    /// For any feasible `x`: `0 >= rayᵀ(Ax - b) = -bᵀray + (Aᵀray)ᵀx >= g(ray)`.
    /// If `g(ray) > margin > 0` with no infinite-bound violations, no feasible `x` can exist.
    pub fn verify_farkas(
        &self,
        ray: &[f64],
        lower: &[f64],
        upper: &[f64],
        is_int: &[bool],
    ) -> bool {
        let mut ray_max = 0.0_f64;
        for i in 0..self.m {
            let yi = if i >= self.n_eq && ray[i] < 0.0 { 0.0 } else { ray[i] };
            if !yi.is_finite() {
                return false;
            }
            ray_max = pymax(ray_max, yi.abs());
        }
        if ray_max == 0.0 {
            return false;
        }
        let inv_max = 1.0 / ray_max;
        let mut constant = 0.0_f64;
        let mut scale = 0.0_f64;
        for i in 0..self.m {
            let yi = if i >= self.n_eq && ray[i] < 0.0 {
                0.0
            } else {
                ray[i] * inv_max
            };
            let prod = self.b[i] * yi;
            constant -= prod;
            scale += prod.abs();
        }
        let mut total = 0.0_f64;
        for j in 0..self.n {
            let mut rj = 0.0_f64;
            for k in self.csc_ptr[j]..self.csc_ptr[j + 1] {
                let i = self.csc_idx[k] as usize;
                let yi = if i >= self.n_eq && ray[i] < 0.0 {
                    0.0
                } else {
                    ray[i] * inv_max
                };
                rj += self.csc_val[k] * yi;
            }
            let (lo, up) = (lower[j], upper[j]);
            let cont = !is_int[j];
            let wlo = widen(lo, true, cont);
            let wup = widen(up, false, cont);
            // Strict: do not zero nonzero reduced costs at infinite bounds unless exact 0.
            let t = term(rj, wlo, wup);
            if !t.is_finite() {
                // Allow only machine-epsilon roundoff at infinite bounds (1e-13).
                if rj.abs() > 1e-13 {
                    return false;
                }
                continue;
            }
            total += t;
            scale += t.abs();
        }
        let g = constant + total;
        g.is_finite() && g > 1e-9 * (1.0 + scale)
    }

    /// Compute normalized Farkas Lagrangian terms `(constant, r)` where
    /// `constant = -bᵀy_ray`, `r = Aᵀy_ray` (with `y_ray[n_eq..] >= 0`).
    /// Every feasible point satisfies `constant + r·x <= 0`.
    pub fn farkas_terms(&self, ray: &[f64]) -> Option<(f64, Vec<f64>)> {
        let mut ray_max = 0.0_f64;
        for i in 0..self.m {
            let yi = if i >= self.n_eq && ray[i] < 0.0 { 0.0 } else { ray[i] };
            if !yi.is_finite() {
                return None;
            }
            ray_max = pymax(ray_max, yi.abs());
        }
        if ray_max == 0.0 {
            return None;
        }
        let inv_max = 1.0 / ray_max;
        let mut constant = 0.0_f64;
        for i in 0..self.m {
            let yi = if i >= self.n_eq && ray[i] < 0.0 {
                0.0
            } else {
                ray[i] * inv_max
            };
            constant -= self.b[i] * yi;
        }
        let mut r = vec![0.0_f64; self.n];
        for j in 0..self.n {
            let mut rj = 0.0_f64;
            for k in self.csc_ptr[j]..self.csc_ptr[j + 1] {
                let i = self.csc_idx[k] as usize;
                let yi = if i >= self.n_eq && ray[i] < 0.0 {
                    0.0
                } else {
                    ray[i] * inv_max
                };
                rj += self.csc_val[k] * yi;
            }
            r[j] = rj;
        }
        if constant.is_finite() {
            Some((constant, r))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_in_a_reduced_cost_bounds_nothing() {
        // min 1e-15 x0 + x1: x0 costs nothing but for rounding.
        let lp = TreeLp::from_csc(0, 2, 0, vec![1e-15, 1.0], vec![], &[0, 0, 0], &[], &[]);
        let (mut lower, mut upper) = (vec![0.0; 2], vec![INF; 2]);
        let (mut r, mut moved) = (vec![0.0; 2], Vec::new());
        lp.exact_bound_and_rc_fix(
            &[], &mut lower, &mut upper, &[true; 2], 1e-9, 1e-7, 7.5, &mut r, &mut moved,
        );
        assert_eq!((upper, moved), (vec![INF, 7.0], vec![1]));
    }
}
