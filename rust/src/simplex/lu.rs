//! Sparse Markowitz LU factorization with singleton peeling, threshold
//! pivoting, hyper-sparse FTRAN/BTRAN (iterative Gilbert–Peierls DFS with
//! dense fallback), and a zero-mutation PFI eta stack supporting O(1)
//! snapshot/rollback for strong branching and cutoff probing.

use crate::simplex::matrix::TreeLp;

const NONE: usize = usize::MAX;
const PIVOT_ABS_TOL: f64 = 1e-13;
const DROP_TOL: f64 = 1e-15;
const ZERO_PRUNE: f64 = 1e-16;
const SEARCH_LIMIT: usize = 4;

/// Sparse vector backed by a pre-zeroed dense array (`values`) and an index
/// list (`indices`) with O(1) timestamp-based membership checks.
///
/// Invariant: `values[i] == 0.0` for every `i` not in `indices`.
pub struct SparseVec {
    pub values: Vec<f64>,
    pub indices: Vec<usize>,
    marked: Vec<u32>,
    stamp: u32,
}

impl SparseVec {
    pub fn new(len: usize) -> Self {
        SparseVec {
            values: vec![0.0; len],
            indices: Vec::with_capacity(len.min(256)),
            marked: vec![0; len],
            stamp: 1,
        }
    }

    pub fn resize(&mut self, len: usize) {
        self.clear();
        if self.values.len() != len {
            self.values.resize(len, 0.0);
            self.marked.resize(len, 0);
            self.marked.fill(0);
            self.stamp = 1;
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        for &i in &self.indices {
            self.values[i] = 0.0;
        }
        self.indices.clear();
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.marked.fill(0);
            self.stamp = 1;
        }
    }

    #[inline(always)]
    pub fn set(&mut self, i: usize, v: f64) {
        if self.marked[i] != self.stamp {
            self.marked[i] = self.stamp;
            self.indices.push(i);
        }
        self.values[i] = v;
    }

    #[inline(always)]
    pub fn add(&mut self, i: usize, dv: f64) {
        if self.marked[i] != self.stamp {
            self.marked[i] = self.stamp;
            self.indices.push(i);
            self.values[i] = dv;
        } else {
            self.values[i] += dv;
        }
    }

    /// Rebuild `indices` after a dense sweep over `values` (zeros tiny entries).
    pub fn rebuild_indices_from_dense(&mut self, tol: f64) {
        self.indices.clear();
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.marked.fill(0);
            self.stamp = 1;
        }
        let s = self.stamp;
        for (i, v) in self.values.iter_mut().enumerate() {
            if v.abs() > tol {
                self.marked[i] = s;
                self.indices.push(i);
            } else {
                *v = 0.0;
            }
        }
    }

    /// Drop entries with `|v| <= tol` from `indices` and zero them in `values`.
    pub fn prune(&mut self, tol: f64) {
        let mut w = 0usize;
        for k in 0..self.indices.len() {
            let i = self.indices[k];
            if self.values[i].abs() > tol {
                self.indices[w] = i;
                w += 1;
            } else {
                self.values[i] = 0.0;
                self.marked[i] = 0;
            }
        }
        self.indices.truncate(w);
    }
}

/// Reusable scratch memory for hyper-sparse FTRAN and BTRAN.
pub struct LuWorkspace {
    dfs_vis: Vec<u32>,
    dfs_stamp: u32,
    dfs_stack: Vec<(usize, usize)>,
    post_order: Vec<usize>,
    perm_vec: SparseVec,
}

impl LuWorkspace {
    pub fn new(m: usize) -> Self {
        LuWorkspace {
            dfs_vis: vec![0; m],
            dfs_stamp: 1,
            dfs_stack: Vec::with_capacity(m.min(256)),
            post_order: Vec::with_capacity(m.min(256)),
            perm_vec: SparseVec::new(m),
        }
    }

    pub fn resize(&mut self, m: usize) {
        if self.dfs_vis.len() != m {
            self.dfs_vis.resize(m, 0);
            self.dfs_vis.fill(0);
            self.dfs_stamp = 1;
            self.perm_vec.resize(m);
        }
    }

    #[inline]
    fn next_dfs_stamp(&mut self) -> u32 {
        self.dfs_stamp = self.dfs_stamp.wrapping_add(1);
        if self.dfs_stamp == 0 {
            self.dfs_vis.fill(0);
            self.dfs_stamp = 1;
        }
        self.dfs_stamp
    }
}

/// Intrusive degree-bucket linked lists for O(1) Markowitz min-degree queries.
struct DegreeBuckets {
    head: Vec<usize>,
    prev: Vec<usize>,
    next: Vec<usize>,
    deg: Vec<usize>,
    min_deg: usize,
}

impl DegreeBuckets {
    fn new(m: usize) -> Self {
        DegreeBuckets {
            head: vec![NONE; m + 1],
            prev: vec![NONE; m],
            next: vec![NONE; m],
            deg: vec![0; m],
            min_deg: m + 1,
        }
    }

    #[inline]
    fn insert(&mut self, item: usize, d: usize) {
        self.deg[item] = d;
        let h = self.head[d];
        self.prev[item] = NONE;
        self.next[item] = h;
        if h != NONE {
            self.prev[h] = item;
        }
        self.head[d] = item;
        if d > 0 && d < self.min_deg {
            self.min_deg = d;
        }
    }

    #[inline]
    fn remove(&mut self, item: usize) {
        let d = self.deg[item];
        let p = self.prev[item];
        let n = self.next[item];
        if p != NONE {
            self.next[p] = n;
        } else {
            self.head[d] = n;
        }
        if n != NONE {
            self.prev[n] = p;
        }
        self.prev[item] = NONE;
        self.next[item] = NONE;
    }

    #[inline]
    fn move_to(&mut self, item: usize, new_d: usize) {
        if self.deg[item] == new_d {
            return;
        }
        self.remove(item);
        self.insert(item, new_d);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LuError {
    Singular,
}

/// Sparse LU factorization `P B Q = L U` plus an append-only PFI eta stack
/// `B_t = B_0 E_1 ... E_t`.
pub struct LuFactor {
    pub m: usize,
    row_perm: Vec<usize>,
    row_inv: Vec<usize>,
    col_perm: Vec<usize>,
    col_inv: Vec<usize>,
    u_diag: Vec<f64>,
    inv_u_diag: Vec<f64>,

    // Strictly lower L in CSC (for FTRAN) and CSR (for BTRAN).
    l_col_ptr: Vec<usize>,
    l_col_idx: Vec<usize>,
    l_col_val: Vec<f64>,
    l_row_ptr: Vec<usize>,
    l_row_idx: Vec<usize>,
    l_row_val: Vec<f64>,

    // Strictly upper U in CSR (for BTRAN) and CSC (for FTRAN).
    u_row_ptr: Vec<usize>,
    u_row_idx: Vec<usize>,
    u_row_val: Vec<f64>,
    u_col_ptr: Vec<usize>,
    u_col_idx: Vec<usize>,
    u_col_val: Vec<f64>,

    // PFI eta stack: B_t = B_0 E_1 ... E_t.
    eta_piv: Vec<usize>,
    eta_inv_piv: Vec<f64>,
    eta_start: Vec<usize>,
    eta_idx: Vec<usize>,
    eta_val: Vec<f64>,

    pub max_growth: f64,
}

impl LuFactor {
    pub fn empty() -> Self {
        LuFactor {
            m: 0,
            row_perm: Vec::new(),
            row_inv: Vec::new(),
            col_perm: Vec::new(),
            col_inv: Vec::new(),
            u_diag: Vec::new(),
            inv_u_diag: Vec::new(),
            l_col_ptr: vec![0],
            l_col_idx: Vec::new(),
            l_col_val: Vec::new(),
            l_row_ptr: vec![0],
            l_row_idx: Vec::new(),
            l_row_val: Vec::new(),
            u_row_ptr: vec![0],
            u_row_idx: Vec::new(),
            u_row_val: Vec::new(),
            u_col_ptr: vec![0],
            u_col_idx: Vec::new(),
            u_col_val: Vec::new(),
            eta_piv: Vec::new(),
            eta_inv_piv: Vec::new(),
            eta_start: vec![0],
            eta_idx: Vec::new(),
            eta_val: Vec::new(),
            max_growth: 1.0,
        }
    }

    #[inline]
    pub fn eta_count(&self) -> usize {
        self.eta_piv.len()
    }

    #[inline]
    pub fn eta_nnz(&self) -> usize {
        self.eta_idx.len()
    }

    #[inline]
    pub fn lu_nnz(&self) -> usize {
        self.l_col_val.len() + self.u_row_val.len() + self.m
    }

    #[inline]
    pub fn snapshot_etas(&self) -> (usize, usize) {
        (self.eta_piv.len(), self.eta_idx.len())
    }

    #[inline]
    pub fn rollback_etas(&mut self, snap: (usize, usize)) {
        let (count, nnz) = snap;
        self.eta_piv.truncate(count);
        self.eta_inv_piv.truncate(count);
        self.eta_start.truncate(count + 1);
        self.eta_idx.truncate(nnz);
        self.eta_val.truncate(nnz);
    }

    /// Push a PFI eta update for replacing column `p` of `B` with a column
    /// whose FTRAN vector is `alpha_q`.
    pub fn push_eta(&mut self, p: usize, alpha_q: &SparseVec) -> Result<(), LuError> {
        let piv = alpha_q.values[p];
        if !piv.is_finite() || piv.abs() < PIVOT_ABS_TOL {
            return Err(LuError::Singular);
        }
        self.eta_piv.push(p);
        self.eta_inv_piv.push(1.0 / piv);
        for &i in &alpha_q.indices {
            if i != p {
                let v = alpha_q.values[i];
                if v.abs() > ZERO_PRUNE {
                    self.eta_idx.push(i);
                    self.eta_val.push(v);
                }
            }
        }
        self.eta_start.push(self.eta_idx.len());
        Ok(())
    }

    /// Factorize the scaled basis matrix `B` defined by `basic_var[0..m]`
    /// into `P B Q = L U`, trying threshold `u = 0.1` first and retrying with
    /// `u = 0.5` if growth is excessive or singular.
    pub fn factorize(&mut self, lp: &TreeLp, basic_var: &[usize]) -> Result<(), LuError> {
        match self.factorize_with_u(lp, basic_var, 0.1) {
            Ok(()) if self.max_growth <= 1e7 => Ok(()),
            _ => self.factorize_with_u(lp, basic_var, 0.5),
        }
    }

    fn factorize_with_u(
        &mut self,
        lp: &TreeLp,
        basic_var: &[usize],
        u_thresh: f64,
    ) -> Result<(), LuError> {
        let m = lp.m;
        let n = lp.n;
        debug_assert_eq!(basic_var.len(), m);
        self.m = m;
        self.eta_piv.clear();
        self.eta_inv_piv.clear();
        self.eta_start.clear();
        self.eta_start.push(0);
        self.eta_idx.clear();
        self.eta_val.clear();

        if m == 0 {
            self.row_perm.clear();
            self.row_inv.clear();
            self.col_perm.clear();
            self.col_inv.clear();
            self.u_diag.clear();
            self.inv_u_diag.clear();
            self.l_col_ptr = vec![0];
            self.l_col_idx.clear();
            self.l_col_val.clear();
            self.l_row_ptr = vec![0];
            self.l_row_idx.clear();
            self.l_row_val.clear();
            self.u_row_ptr = vec![0];
            self.u_row_idx.clear();
            self.u_row_val.clear();
            self.u_col_ptr = vec![0];
            self.u_col_idx.clear();
            self.u_col_val.clear();
            self.max_growth = 1.0;
            return Ok(());
        }

        // Assemble active basis submatrix in row + col adjacency form.
        let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        let mut cols: Vec<Vec<usize>> = vec![Vec::new(); m];
        let mut orig_max = 0.0_f64;

        for p in 0..m {
            let var = basic_var[p];
            if var >= n {
                let r = var - n;
                rows[r].push((p, 1.0));
                cols[p].push(r);
                if 1.0 > orig_max {
                    orig_max = 1.0;
                }
            } else {
                let start = lp.csc_ptr[var];
                let end = lp.csc_ptr[var + 1];
                cols[p].reserve(end - start);
                for k in start..end {
                    let r = lp.csc_idx[k];
                    let v = lp.sc_csc_val[k];
                    if v != 0.0 {
                        rows[r].push((p, v));
                        cols[p].push(r);
                        let av = v.abs();
                        if av > orig_max {
                            orig_max = av;
                        }
                    }
                }
            }
        }
        if orig_max == 0.0 {
            return Err(LuError::Singular);
        }

        let mut row_buckets = DegreeBuckets::new(m);
        let mut col_buckets = DegreeBuckets::new(m);
        let mut row_max = vec![0.0_f64; m];
        let mut row_active = vec![true; m];
        let mut col_active = vec![true; m];

        for r in 0..m {
            let d = rows[r].len();
            if d == 0 {
                return Err(LuError::Singular);
            }
            let mut mx = 0.0_f64;
            for &(_, v) in &rows[r] {
                let av = v.abs();
                if av > mx {
                    mx = av;
                }
            }
            row_max[r] = mx;
            row_buckets.insert(r, d);
        }
        for c in 0..m {
            let d = cols[c].len();
            if d == 0 {
                return Err(LuError::Singular);
            }
            col_buckets.insert(c, d);
        }

        let mut row_perm = vec![0usize; m];
        let mut row_inv = vec![0usize; m];
        let mut col_perm = vec![0usize; m];
        let mut col_inv = vec![0usize; m];
        let mut u_diag = vec![0.0_f64; m];
        let mut inv_u_diag = vec![0.0_f64; m];

        let mut l_raw_ptr = Vec::with_capacity(m + 1);
        let mut l_raw_idx = Vec::with_capacity(2 * m);
        let mut l_raw_val = Vec::with_capacity(2 * m);
        l_raw_ptr.push(0);

        let mut u_raw_ptr = Vec::with_capacity(m + 1);
        let mut u_raw_idx = Vec::with_capacity(2 * m);
        let mut u_raw_val = Vec::with_capacity(2 * m);
        u_raw_ptr.push(0);

        let mut work_u = vec![0.0_f64; m];
        let mut work_mark = vec![0u32; m];
        let mut work_stamp = 0u32;
        let mut hit_mark = vec![0u32; m];
        let mut hit_stamp = 0u32;
        let mut piv_row_cols: Vec<usize> = Vec::with_capacity(64);
        let mut max_elem = orig_max;

        for k in 0..m {
            // 1. Choose pivot (pr, pc, piv).
            let (pr, pc, piv) = if col_buckets.head[1] != NONE {
                // Column singleton: zero fill, zero Schur complement!
                let c = col_buckets.head[1];
                let r = cols[c][0];
                let val = rows[r]
                    .iter()
                    .find(|&&(j, _)| j == c)
                    .map(|&(_, v)| v)
                    .unwrap_or(0.0);
                if val.abs() < PIVOT_ABS_TOL {
                    return Err(LuError::Singular);
                }
                (r, c, val)
            } else if row_buckets.head[1] != NONE {
                // Row singleton: zero fill, zero Schur complement!
                let r = row_buckets.head[1];
                let (c, val) = rows[r][0];
                if val.abs() < PIVOT_ABS_TOL {
                    return Err(LuError::Singular);
                }
                (r, c, val)
            } else {
                // Markowitz search over minimum-degree rows and columns.
                while row_buckets.min_deg <= m && row_buckets.head[row_buckets.min_deg] == NONE {
                    row_buckets.min_deg += 1;
                }
                while col_buckets.min_deg <= m && col_buckets.head[col_buckets.min_deg] == NONE {
                    col_buckets.min_deg += 1;
                }
                let start_deg = row_buckets.min_deg.min(col_buckets.min_deg);
                if start_deg > m {
                    return Err(LuError::Singular);
                }

                let mut best_r = NONE;
                let mut best_c = NONE;
                let mut best_val = 0.0_f64;
                let mut best_cost = usize::MAX;
                let mut best_rel = 0.0_f64;
                let mut searched = 0usize;

                'search: for deg in start_deg..=m {
                    // Check rows of degree `deg`.
                    let mut r = row_buckets.head[deg];
                    while r != NONE {
                        let next_r = row_buckets.next[r];
                        let rmax = row_max[r];
                        if rmax >= PIVOT_ABS_TOL {
                            let thresh = (u_thresh * rmax).max(PIVOT_ABS_TOL);
                            let dr1 = deg - 1;
                            for &(c, val) in &rows[r] {
                                let av = val.abs();
                                if av >= thresh {
                                    let cost = dr1 * (col_buckets.deg[c] - 1);
                                    let rel = av / rmax;
                                    if cost < best_cost || (cost == best_cost && rel > best_rel) {
                                        best_r = r;
                                        best_c = c;
                                        best_val = val;
                                        best_cost = cost;
                                        best_rel = rel;
                                    }
                                }
                            }
                        }
                        searched += 1;
                        if best_r != NONE && (best_cost <= (deg - 1) * (deg - 1) || searched >= SEARCH_LIMIT) {
                            break 'search;
                        }
                        r = next_r;
                    }

                    // Check columns of degree `deg`.
                    let mut c = col_buckets.head[deg];
                    while c != NONE {
                        let next_c = col_buckets.next[c];
                        let dc1 = deg - 1;
                        for &r in &cols[c] {
                            let rmax = row_max[r];
                            if rmax < PIVOT_ABS_TOL {
                                continue;
                            }
                            let val = rows[r]
                                .iter()
                                .find(|&&(j, _)| j == c)
                                .map(|&(_, v)| v)
                                .unwrap_or(0.0);
                            let av = val.abs();
                            if av >= (u_thresh * rmax).max(PIVOT_ABS_TOL) {
                                let cost = (row_buckets.deg[r] - 1) * dc1;
                                let rel = av / rmax;
                                if cost < best_cost || (cost == best_cost && rel > best_rel) {
                                    best_r = r;
                                    best_c = c;
                                    best_val = val;
                                    best_cost = cost;
                                    best_rel = rel;
                                }
                            }
                        }
                        searched += 1;
                        if best_r != NONE && (best_cost <= (deg - 1) * (deg - 1) || searched >= SEARCH_LIMIT) {
                            break 'search;
                        }
                        c = next_c;
                    }
                }

                if best_r == NONE {
                    return Err(LuError::Singular);
                }
                (best_r, best_c, best_val)
            };

            // 2. Record pivot and deactivate pr, pc.
            row_perm[k] = pr;
            row_inv[pr] = k;
            col_perm[k] = pc;
            col_inv[pc] = k;
            u_diag[k] = piv;
            inv_u_diag[k] = 1.0 / piv;
            row_buckets.remove(pr);
            col_buckets.remove(pc);
            row_active[pr] = false;
            col_active[pc] = false;

            let piv_row = std::mem::take(&mut rows[pr]);
            let piv_col = std::mem::take(&mut cols[pc]);

            // 3. Store U row k and scatter into work_u.
            work_stamp = work_stamp.wrapping_add(1);
            if work_stamp == 0 {
                work_mark.fill(0);
                work_stamp = 1;
            }
            piv_row_cols.clear();
            for &(j, val) in &piv_row {
                if j == pc {
                    continue;
                }
                u_raw_idx.push(j);
                u_raw_val.push(val);
                // Remove pr from cols[j].
                let cj = &mut cols[j];
                if let Some(pos) = cj.iter().position(|&r| r == pr) {
                    cj.swap_remove(pos);
                }
                col_buckets.move_to(j, cj.len());
                work_u[j] = val;
                work_mark[j] = work_stamp;
                piv_row_cols.push(j);
            }
            u_raw_ptr.push(u_raw_idx.len());

            // 4. Eliminate column pc from all other active rows in piv_col.
            let inv_piv = inv_u_diag[k];
            for &r in &piv_col {
                if r == pr {
                    continue;
                }
                // Remove pc from rows[r] and read a_rc.
                let rr = &mut rows[r];
                let pos = match rr.iter().position(|&(j, _)| j == pc) {
                    Some(p) => p,
                    None => continue,
                };
                let a_rc = rr.swap_remove(pos).1;
                let mult = a_rc * inv_piv;
                if mult.abs() > DROP_TOL {
                    l_raw_idx.push(r);
                    l_raw_val.push(mult);
                }

                if !piv_row_cols.is_empty() && mult != 0.0 {
                    hit_stamp = hit_stamp.wrapping_add(1);
                    if hit_stamp == 0 {
                        hit_mark.fill(0);
                        hit_stamp = 1;
                    }
                    let mut idx = 0usize;
                    while idx < rr.len() {
                        let (j, val) = rr[idx];
                        if work_mark[j] == work_stamp {
                            hit_mark[j] = hit_stamp;
                            let nv = val - mult * work_u[j];
                            let av = nv.abs();
                            if av <= DROP_TOL {
                                rr.swap_remove(idx);
                                let cj = &mut cols[j];
                                if let Some(p) = cj.iter().position(|&x| x == r) {
                                    cj.swap_remove(p);
                                }
                                col_buckets.move_to(j, cj.len());
                                continue;
                            } else {
                                rr[idx].1 = nv;
                                if av > max_elem {
                                    max_elem = av;
                                }
                            }
                        }
                        idx += 1;
                    }
                    // Fill-in entries.
                    for &j in &piv_row_cols {
                        if hit_mark[j] != hit_stamp {
                            let fv = -mult * work_u[j];
                            let av = fv.abs();
                            if av > DROP_TOL {
                                rr.push((j, fv));
                                cols[j].push(r);
                                col_buckets.move_to(j, cols[j].len());
                                if av > max_elem {
                                    max_elem = av;
                                }
                            }
                        }
                    }
                }

                // Update row_max[r] and bucket.
                let mut mx = 0.0_f64;
                for &(_, v) in rr.iter() {
                    let av = v.abs();
                    if av > mx {
                        mx = av;
                    }
                }
                row_max[r] = mx;
                if rr.is_empty() {
                    return Err(LuError::Singular);
                }
                row_buckets.move_to(r, rr.len());
            }
            l_raw_ptr.push(l_raw_idx.len());
            if col_buckets.head[0] != NONE {
                return Err(LuError::Singular);
            }
        }

        // Map raw row/col indices to permuted 0..m indices.
        for idx in &mut l_raw_idx {
            *idx = row_inv[*idx];
        }
        for idx in &mut u_raw_idx {
            *idx = col_inv[*idx];
        }

        // Build L_row (transpose of L_col) and U_col (transpose of U_row).
        let (l_row_ptr, l_row_idx, l_row_val) = transpose_sparse(m, &l_raw_ptr, &l_raw_idx, &l_raw_val);
        let (u_col_ptr, u_col_idx, u_col_val) = transpose_sparse(m, &u_raw_ptr, &u_raw_idx, &u_raw_val);

        self.row_perm = row_perm;
        self.row_inv = row_inv;
        self.col_perm = col_perm;
        self.col_inv = col_inv;
        self.u_diag = u_diag;
        self.inv_u_diag = inv_u_diag;
        self.l_col_ptr = l_raw_ptr;
        self.l_col_idx = l_raw_idx;
        self.l_col_val = l_raw_val;
        self.l_row_ptr = l_row_ptr;
        self.l_row_idx = l_row_idx;
        self.l_row_val = l_row_val;
        self.u_row_ptr = u_raw_ptr;
        self.u_row_idx = u_raw_idx;
        self.u_row_val = u_raw_val;
        self.u_col_ptr = u_col_ptr;
        self.u_col_idx = u_col_idx;
        self.u_col_val = u_col_val;
        self.max_growth = max_elem / orig_max;
        Ok(())
    }

    /// Hyper-sparse FTRAN: solve `B_t x = rhs`, writing result into `out`.
    pub fn ftran(&self, rhs: &SparseVec, out: &mut SparseVec, ws: &mut LuWorkspace) {
        let m = self.m;
        out.clear();
        if m == 0 {
            return;
        }
        ws.perm_vec.clear();
        for &r in &rhs.indices {
            let v = rhs.values[r];
            if v != 0.0 {
                ws.perm_vec.set(self.row_inv[r], v);
            }
        }
        if ws.perm_vec.indices.is_empty() {
            return;
        }

        let dense_thresh = (m / 10).max(32);

        // Solve L y = w (column-wise forward, edges k -> i with i > k).
        solve_triangular_unit(
            m,
            &self.l_col_ptr,
            &self.l_col_idx,
            &self.l_col_val,
            true,
            dense_thresh,
            ws,
        );

        // Solve U z = y (column-wise backward, edges k -> i with i < k).
        solve_triangular_diag(
            m,
            &self.u_col_ptr,
            &self.u_col_idx,
            &self.u_col_val,
            &self.inv_u_diag,
            false,
            dense_thresh,
            ws,
        );

        // Unpermute into out via col_perm.
        for &k in &ws.perm_vec.indices {
            let v = ws.perm_vec.values[k];
            if v.abs() > ZERO_PRUNE {
                out.set(self.col_perm[k], v);
            }
        }

        // Apply PFI etas E_1^{-1} ... E_t^{-1} in forward order.
        if !self.eta_piv.is_empty() {
            if out.indices.len() > m / 4 {
                for e in 0..self.eta_piv.len() {
                    let p = self.eta_piv[e];
                    let vp = out.values[p];
                    if vp != 0.0 {
                        let xp = vp * self.eta_inv_piv[e];
                        out.values[p] = xp;
                        for t in self.eta_start[e]..self.eta_start[e + 1] {
                            out.values[self.eta_idx[t]] -= self.eta_val[t] * xp;
                        }
                    }
                }
                out.rebuild_indices_from_dense(ZERO_PRUNE);
                return;
            }
            for e in 0..self.eta_piv.len() {
                let p = self.eta_piv[e];
                let vp = out.values[p];
                if vp != 0.0 {
                    let xp = vp * self.eta_inv_piv[e];
                    out.values[p] = xp;
                    let s = self.eta_start[e];
                    let end = self.eta_start[e + 1];
                    for t in s..end {
                        out.add(self.eta_idx[t], -self.eta_val[t] * xp);
                    }
                }
            }
        }
        out.prune(ZERO_PRUNE);
    }

    /// Dense FTRAN: solve `B_t x = rhs_dense`, writing result into `out_dense` (len m).
    pub fn ftran_dense(&self, rhs: &[f64], out: &mut [f64], ws: &mut LuWorkspace) {
        let m = self.m;
        if m == 0 {
            return;
        }
        ws.perm_vec.clear();
        let w = &mut ws.perm_vec.values;
        for k in 0..m {
            w[k] = rhs[self.row_perm[k]];
        }
        // L y = w
        for k in 0..m {
            let yk = w[k];
            if yk != 0.0 {
                for t in self.l_col_ptr[k]..self.l_col_ptr[k + 1] {
                    w[self.l_col_idx[t]] -= self.l_col_val[t] * yk;
                }
            }
        }
        // U z = y
        for k in (0..m).rev() {
            let zk = w[k] * self.inv_u_diag[k];
            w[k] = zk;
            if zk != 0.0 {
                for t in self.u_col_ptr[k]..self.u_col_ptr[k + 1] {
                    w[self.u_col_idx[t]] -= self.u_col_val[t] * zk;
                }
            }
        }
        for k in 0..m {
            out[self.col_perm[k]] = w[k];
            w[k] = 0.0;
        }
        // Apply PFI etas forward.
        for e in 0..self.eta_piv.len() {
            let p = self.eta_piv[e];
            let vp = out[p];
            if vp != 0.0 {
                let xp = vp * self.eta_inv_piv[e];
                out[p] = xp;
                for t in self.eta_start[e]..self.eta_start[e + 1] {
                    out[self.eta_idx[t]] -= self.eta_val[t] * xp;
                }
            }
        }
    }

    /// Hyper-sparse BTRAN for unit vector `e_p`: solve `B_t^T rho = e_p`.
    pub fn btran_unit(&self, p: usize, out: &mut SparseVec, ws: &mut LuWorkspace) {
        let m = self.m;
        out.clear();
        if m == 0 {
            return;
        }
        out.set(p, 1.0);
        self.btran_in_place(out, ws);
    }

    /// Hyper-sparse BTRAN: solve `B_t^T x = rhs` in-place on `vec`.
    pub fn btran_in_place(&self, vec: &mut SparseVec, ws: &mut LuWorkspace) {
        let m = self.m;
        if m == 0 || vec.indices.is_empty() {
            return;
        }
        // Apply PFI etas E_t^{-T} ... E_1^{-T} in reverse order.
        for e in (0..self.eta_piv.len()).rev() {
            let ep = self.eta_piv[e];
            let mut s = vec.values[ep];
            let start = self.eta_start[e];
            let end = self.eta_start[e + 1];
            for t in start..end {
                let v = vec.values[self.eta_idx[t]];
                if v != 0.0 {
                    s -= self.eta_val[t] * v;
                }
            }
            let nv = s * self.eta_inv_piv[e];
            if nv != 0.0 {
                vec.set(ep, nv);
            } else {
                vec.values[ep] = 0.0;
            }
        }

        ws.perm_vec.clear();
        for &j in &vec.indices {
            let v = vec.values[j];
            if v != 0.0 {
                ws.perm_vec.set(self.col_inv[j], v);
            }
        }
        if ws.perm_vec.indices.is_empty() {
            vec.clear();
            return;
        }

        let dense_thresh = (m / 10).max(32);

        // Solve U^T y = w (row-wise U = col-wise U^T, forward, edges k -> j with j > k).
        solve_triangular_diag(
            m,
            &self.u_row_ptr,
            &self.u_row_idx,
            &self.u_row_val,
            &self.inv_u_diag,
            true,
            dense_thresh,
            ws,
        );

        // Solve L^T z = y (row-wise L = col-wise L^T, backward, edges k -> j with j < k).
        solve_triangular_unit(
            m,
            &self.l_row_ptr,
            &self.l_row_idx,
            &self.l_row_val,
            false,
            dense_thresh,
            ws,
        );

        // Unpermute via row_perm into vec.
        vec.clear();
        for &k in &ws.perm_vec.indices {
            let v = ws.perm_vec.values[k];
            if v.abs() > ZERO_PRUNE {
                vec.set(self.row_perm[k], v);
            }
        }
    }

    /// Dense BTRAN: solve `B_t^T x = rhs`, writing result into `out` (len m).
    pub fn btran_dense(&self, rhs: &[f64], out: &mut [f64], ws: &mut LuWorkspace) {
        let m = self.m;
        if m == 0 {
            return;
        }
        out.copy_from_slice(rhs);
        // Apply PFI etas reverse.
        for e in (0..self.eta_piv.len()).rev() {
            let ep = self.eta_piv[e];
            let mut s = out[ep];
            for t in self.eta_start[e]..self.eta_start[e + 1] {
                s -= self.eta_val[t] * out[self.eta_idx[t]];
            }
            out[ep] = s * self.eta_inv_piv[e];
        }
        ws.perm_vec.clear();
        let w = &mut ws.perm_vec.values;
        for k in 0..m {
            w[k] = out[self.col_perm[k]];
        }
        // U^T y = w
        for k in 0..m {
            let yk = w[k] * self.inv_u_diag[k];
            w[k] = yk;
            if yk != 0.0 {
                for t in self.u_row_ptr[k]..self.u_row_ptr[k + 1] {
                    w[self.u_row_idx[t]] -= self.u_row_val[t] * yk;
                }
            }
        }
        // L^T z = y
        for k in (0..m).rev() {
            let zk = w[k];
            if zk != 0.0 {
                for t in self.l_row_ptr[k]..self.l_row_ptr[k + 1] {
                    w[self.l_row_idx[t]] -= self.l_row_val[t] * zk;
                }
            }
        }
        for k in 0..m {
            out[self.row_perm[k]] = w[k];
            w[k] = 0.0;
        }
    }
}

/// Linear-time counting-sort transpose of an `m x m` sparse matrix.
fn transpose_sparse(
    m: usize,
    ptr: &[usize],
    idx: &[usize],
    val: &[f64],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let nnz = val.len();
    let mut t_ptr = vec![0usize; m + 1];
    for &j in idx {
        t_ptr[j + 1] += 1;
    }
    for i in 0..m {
        t_ptr[i + 1] += t_ptr[i];
    }
    let mut t_idx = vec![0usize; nnz];
    let mut t_val = vec![0.0_f64; nnz];
    let mut cursor = t_ptr[..m].to_vec();
    for i in 0..m {
        for k in ptr[i]..ptr[i + 1] {
            let j = idx[k];
            let pos = cursor[j];
            t_idx[pos] = i;
            t_val[pos] = val[k];
            cursor[j] = pos + 1;
        }
    }
    (t_ptr, t_idx, t_val)
}

/// Iterative Gilbert–Peierls reachability DFS on the DAG `(ptr, idx)` from
/// `ws.perm_vec.indices`. Returns `true` if reach stayed within `dense_thresh`
/// (in which case `ws.post_order` holds reverse-topological order), or `false`
/// if it crossed the threshold and caller should switch to dense mode.
fn compute_reach(ptr: &[usize], idx: &[usize], dense_thresh: usize, ws: &mut LuWorkspace) -> bool {
    if ws.perm_vec.indices.len() > dense_thresh {
        return false;
    }
    let stamp = ws.next_dfs_stamp();
    ws.post_order.clear();
    ws.dfs_stack.clear();

    for &root in &ws.perm_vec.indices {
        if ws.dfs_vis[root] == stamp {
            continue;
        }
        ws.dfs_vis[root] = stamp;
        ws.dfs_stack.push((root, ptr[root]));
        while let Some((u, cur)) = ws.dfs_stack.last_mut() {
            let u_node = *u;
            let end = ptr[u_node + 1];
            let mut pushed = false;
            while *cur < end {
                let v = idx[*cur];
                *cur += 1;
                if ws.dfs_vis[v] != stamp {
                    ws.dfs_vis[v] = stamp;
                    ws.dfs_stack.push((v, ptr[v]));
                    pushed = true;
                    break;
                }
            }
            if !pushed {
                ws.dfs_stack.pop();
                ws.post_order.push(u_node);
                if ws.post_order.len() > dense_thresh {
                    return false;
                }
            }
        }
    }
    true
}

/// Solve unit-diagonal triangular system in-place on `ws.perm_vec`.
fn solve_triangular_unit(
    m: usize,
    ptr: &[usize],
    idx: &[usize],
    val: &[f64],
    forward: bool,
    dense_thresh: usize,
    ws: &mut LuWorkspace,
) {
    if compute_reach(ptr, idx, dense_thresh, ws) {
        let len = ws.post_order.len();
        for pos in (0..len).rev() {
            let k = ws.post_order[pos];
            let xk = ws.perm_vec.values[k];
            if xk != 0.0 {
                for t in ptr[k]..ptr[k + 1] {
                    ws.perm_vec.add(idx[t], -val[t] * xk);
                }
            }
        }
    } else if forward {
        for k in 0..m {
            let xk = ws.perm_vec.values[k];
            if xk != 0.0 {
                for t in ptr[k]..ptr[k + 1] {
                    ws.perm_vec.values[idx[t]] -= val[t] * xk;
                }
            }
        }
        ws.perm_vec.rebuild_indices_from_dense(ZERO_PRUNE);
    } else {
        for k in (0..m).rev() {
            let xk = ws.perm_vec.values[k];
            if xk != 0.0 {
                for t in ptr[k]..ptr[k + 1] {
                    ws.perm_vec.values[idx[t]] -= val[t] * xk;
                }
            }
        }
        ws.perm_vec.rebuild_indices_from_dense(ZERO_PRUNE);
    }
}

/// Solve non-unit-diagonal triangular system in-place on `ws.perm_vec`.
#[allow(clippy::too_many_arguments)]
fn solve_triangular_diag(
    m: usize,
    ptr: &[usize],
    idx: &[usize],
    val: &[f64],
    inv_diag: &[f64],
    forward: bool,
    dense_thresh: usize,
    ws: &mut LuWorkspace,
) {
    if compute_reach(ptr, idx, dense_thresh, ws) {
        let len = ws.post_order.len();
        for pos in (0..len).rev() {
            let k = ws.post_order[pos];
            let xk = ws.perm_vec.values[k] * inv_diag[k];
            ws.perm_vec.values[k] = xk;
            if xk != 0.0 {
                for t in ptr[k]..ptr[k + 1] {
                    ws.perm_vec.add(idx[t], -val[t] * xk);
                }
            }
        }
    } else if forward {
        for k in 0..m {
            let xk = ws.perm_vec.values[k] * inv_diag[k];
            ws.perm_vec.values[k] = xk;
            if xk != 0.0 {
                for t in ptr[k]..ptr[k + 1] {
                    ws.perm_vec.values[idx[t]] -= val[t] * xk;
                }
            }
        }
        ws.perm_vec.rebuild_indices_from_dense(ZERO_PRUNE);
    } else {
        for k in (0..m).rev() {
            let xk = ws.perm_vec.values[k] * inv_diag[k];
            ws.perm_vec.values[k] = xk;
            if xk != 0.0 {
                for t in ptr[k]..ptr[k + 1] {
                    ws.perm_vec.values[idx[t]] -= val[t] * xk;
                }
            }
        }
        ws.perm_vec.rebuild_indices_from_dense(ZERO_PRUNE);
    }
}
