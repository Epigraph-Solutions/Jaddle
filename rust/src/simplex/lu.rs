//! Sparse Markowitz LU factorization with singleton peeling, threshold
//! pivoting, dense Schur-complement tail, hyper-sparse FTRAN/BTRAN (iterative
//! Gilbert–Peierls DFS with bounded dense fallback), and zero-mutation
//! append-only Forrest–Tomlin (FT) updates supporting O(1) snapshot/rollback
//! for strong branching and cutoff probing.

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
    #[allow(dead_code)]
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

/// Reusable scratch memory for hyper-sparse FTRAN/BTRAN and Forrest–Tomlin updates.
pub struct LuWorkspace {
    dfs_vis: Vec<u32>,
    dfs_stamp: u32,
    dfs_stack: Vec<(u32, usize)>,
    post_order: Vec<u32>,
    perm_vec: SparseVec,
    // Pre-captured FT row-eta (from BTRAN U^{-T} e_k) and spike (from FTRAN F L^{-1} P a_q).
    ft_row_idx: Vec<u32>,
    ft_row_val: Vec<f64>,
    ft_row_max: f64,
    ft_spike_idx: Vec<u32>,
    ft_spike_val: Vec<f64>,
    ft_spike_max: f64,
    // `false` while `perm_vec.values` holds nonzeros that `perm_vec.indices`
    // does not list (after a dense sweep, until the final unpermute).
    idx_valid: bool,
    // Result densities per solve kind and stage, to skip a symbolic DFS that
    // would only end in a dense sweep.
    ftran_l: [Density; 3],
    ftran_u: [Density; 3],
    btran_u: Density,
    btran_l: Density,
}

/// What an FTRAN's right-hand side is. Their fill differs a lot, so each kind
/// predicts its own density.
#[derive(Clone, Copy)]
pub enum FtranKind {
    /// One matrix column (the entering column).
    Column = 0,
    /// `rho`, for the DSE update.
    Dse = 1,
    /// A combination of columns (bound flips and shifts).
    Flips = 2,
}

/// Running estimate of a solve stage's result density.
#[derive(Clone, Copy, Default)]
struct Density {
    mean: f64,
    calls: u32,
}

impl Density {
    /// Whether to go straight to the dense sweep. Every 64th call tries the
    /// DFS anyway, so a stage that turns sparse is noticed.
    #[inline]
    fn skip_dfs(&mut self) -> bool {
        self.calls = self.calls.wrapping_add(1);
        self.mean > 0.08 && (self.calls & 63) != 0
    }

    #[inline]
    fn observe(&mut self, nnz: usize, m: usize) {
        self.mean = 0.875 * self.mean + 0.125 * (nnz as f64 / m as f64);
    }
}

impl LuWorkspace {
    pub fn new(m: usize) -> Self {
        LuWorkspace {
            dfs_vis: vec![0; m],
            dfs_stamp: 1,
            dfs_stack: Vec::with_capacity(m.min(256)),
            post_order: Vec::with_capacity(m.min(256)),
            perm_vec: SparseVec::new(m),
            ft_row_idx: Vec::with_capacity(m.min(256)),
            ft_row_val: Vec::with_capacity(m.min(256)),
            ft_row_max: 0.0,
            ft_spike_idx: Vec::with_capacity(m.min(256)),
            ft_spike_val: Vec::with_capacity(m.min(256)),
            ft_spike_max: 0.0,
            idx_valid: true,
            ftran_l: [Density::default(); 3],
            ftran_u: [Density::default(); 3],
            btran_u: Density::default(),
            btran_l: Density::default(),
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

/// Sparse LU factorization `P B_0 Q = L U_0` plus zero-mutation append-only
/// Forrest–Tomlin updates `P B_T Q = L F_1^{-1} ... F_T^{-1} U_T` with `u32`
/// factor/update indices and O(1) snapshot/rollback.
pub struct LuFactor {
    pub m: usize,
    row_perm: Vec<u32>,
    row_inv: Vec<u32>,
    col_perm: Vec<u32>,
    col_inv: Vec<u32>,
    u_diag: Vec<f64>,
    inv_u_diag: Vec<f64>,

    // Strictly lower L in CSC (for FTRAN) and CSR (for BTRAN).
    l_col_ptr: Vec<usize>,
    l_col_idx: Vec<u32>,
    l_col_val: Vec<f64>,
    l_row_ptr: Vec<usize>,
    l_row_idx: Vec<u32>,
    l_row_val: Vec<f64>,

    // Strictly upper U_0 in CSR (for BTRAN) and CSC (for FTRAN).
    u_row_ptr: Vec<usize>,
    u_row_idx: Vec<u32>,
    u_row_val: Vec<f64>,
    u_col_ptr: Vec<usize>,
    u_col_idx: Vec<u32>,
    u_col_val: Vec<f64>,

    // Positions a dense sweep has to visit, ascending: those with off-diagonal
    // entries (or, for U, a diagonal other than 1). Slack columns have
    // neither, and most of a large basis is usually slacks.
    l_col_sweep: Vec<u32>,
    l_row_sweep: Vec<u32>,
    u_col_sweep: Vec<u32>,
    u_row_sweep: Vec<u32>,

    // Zero-mutation append-only Forrest–Tomlin state:
    // `ver[k] == 0` for untouched U_0 slots, else 1-based step `t` of latest update.
    ver: Vec<u32>,
    ft_k: Vec<u32>,
    ft_old_ver: Vec<u32>,
    ft_old_diag: Vec<f64>,
    ft_old_inv_diag: Vec<f64>,
    // Row-etas F_t = I + e_{k_t} r_t^T
    ft_r_start: Vec<usize>,
    ft_r_idx: Vec<u32>,
    ft_r_val: Vec<f64>,
    // Replacement U spikes s^{(t)}
    ft_s_start: Vec<usize>,
    ft_s_idx: Vec<u32>,
    ft_s_val: Vec<f64>,

    pub max_growth: f64,
    /// Buffers kept between factorizations.
    peel: PeelBuffers,
}

/// Scratch for `LuFactor::factorize`: the basis matrix by row, active entry
/// counts, and the adjacency lists of the block left after peeling.
#[derive(Default)]
struct PeelBuffers {
    row_ptr: Vec<usize>,
    row_col: Vec<u32>,
    row_val: Vec<f64>,
    fill: Vec<usize>,
    row_cnt: Vec<u32>,
    col_cnt: Vec<u32>,
    row_queue: Vec<u32>,
    col_queue: Vec<u32>,
    row_done: Vec<bool>,
    col_done: Vec<bool>,
    rows: Vec<Vec<(usize, f64)>>,
    cols: Vec<Vec<usize>>,
}

/// `v` emptied and refilled with `len` copies of `x`, keeping its allocation.
fn reset<T: Clone>(v: &mut Vec<T>, len: usize, x: T) {
    v.clear();
    v.resize(len, x);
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
            l_col_sweep: Vec::new(),
            l_row_sweep: Vec::new(),
            u_col_sweep: Vec::new(),
            u_row_sweep: Vec::new(),
            ver: Vec::new(),
            ft_k: Vec::new(),
            ft_old_ver: Vec::new(),
            ft_old_diag: Vec::new(),
            ft_old_inv_diag: Vec::new(),
            ft_r_start: vec![0],
            ft_r_idx: Vec::new(),
            ft_r_val: Vec::new(),
            ft_s_start: vec![0],
            ft_s_idx: Vec::new(),
            ft_s_val: Vec::new(),
            max_growth: 1.0,
            peel: PeelBuffers::default(),
        }
    }

    #[inline]
    pub fn eta_count(&self) -> usize {
        self.ft_k.len()
    }

    #[inline]
    pub fn eta_nnz(&self) -> usize {
        self.ft_r_idx.len() + self.ft_s_idx.len()
    }

    #[inline]
    pub fn lu_nnz(&self) -> usize {
        self.l_col_val.len() + self.u_row_val.len() + self.m
    }

    #[inline]
    pub fn snapshot_etas(&self) -> (usize, usize, usize) {
        (self.ft_k.len(), self.ft_r_idx.len(), self.ft_s_idx.len())
    }

    #[inline]
    pub fn rollback_etas(&mut self, snap: (usize, usize, usize)) {
        let (count, r_nnz, s_nnz) = snap;
        for t in (count..self.ft_k.len()).rev() {
            let k = self.ft_k[t] as usize;
            self.ver[k] = self.ft_old_ver[t];
            self.u_diag[k] = self.ft_old_diag[t];
            self.inv_u_diag[k] = self.ft_old_inv_diag[t];
        }
        self.ft_k.truncate(count);
        self.ft_old_ver.truncate(count);
        self.ft_old_diag.truncate(count);
        self.ft_old_inv_diag.truncate(count);
        self.ft_r_start.truncate(count + 1);
        self.ft_r_idx.truncate(r_nnz);
        self.ft_r_val.truncate(r_nnz);
        self.ft_s_start.truncate(count + 1);
        self.ft_s_idx.truncate(s_nnz);
        self.ft_s_val.truncate(s_nnz);
    }

    /// Push a Forrest–Tomlin update using the row-eta saved during
    /// `btran_unit_save_ft(p, ...)` and spike saved during
    /// `ftran_save_ft(a_q, p, ...)`.
    pub fn push_ft(&mut self, p: usize, apq: f64, ws: &LuWorkspace) -> Result<(), LuError> {
        let kp = self.col_inv[p] as usize;
        let old_diag = self.u_diag[kp];
        let new_diag = old_diag * apq;
        if !new_diag.is_finite()
            || new_diag.abs() < PIVOT_ABS_TOL
            || ws.ft_row_max > 1e6
            || ws.ft_spike_max > 1e7 * new_diag.abs()
        {
            return Err(LuError::Singular);
        }
        let t = (self.ft_k.len() + 1) as u32;
        self.ft_k.push(kp as u32);
        self.ft_old_ver.push(self.ver[kp]);
        self.ft_old_diag.push(old_diag);
        self.ft_old_inv_diag.push(self.inv_u_diag[kp]);

        self.ver[kp] = t;
        self.u_diag[kp] = new_diag;
        self.inv_u_diag[kp] = 1.0 / new_diag;

        self.ft_r_idx.extend_from_slice(&ws.ft_row_idx);
        self.ft_r_val.extend_from_slice(&ws.ft_row_val);
        self.ft_r_start.push(self.ft_r_idx.len());

        self.ft_s_idx.extend_from_slice(&ws.ft_spike_idx);
        self.ft_s_val.extend_from_slice(&ws.ft_spike_val);
        self.ft_s_start.push(self.ft_s_idx.len());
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
        debug_assert_eq!(basic_var.len(), m);
        self.m = m;
        self.ver.clear();
        self.ver.resize(m, 0);
        self.ft_k.clear();
        self.ft_old_ver.clear();
        self.ft_old_diag.clear();
        self.ft_old_inv_diag.clear();
        self.ft_r_start.clear();
        self.ft_r_start.push(0);
        self.ft_r_idx.clear();
        self.ft_r_val.clear();
        self.ft_s_start.clear();
        self.ft_s_start.push(0);
        self.ft_s_idx.clear();
        self.ft_s_val.clear();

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
            self.l_col_sweep.clear();
            self.l_row_sweep.clear();
            self.u_col_sweep.clear();
            self.u_row_sweep.clear();
            self.max_growth = 1.0;
            return Ok(());
        }

        // Basis matrix by row (its columns are the LP's own CSC columns).
        let mut peel = std::mem::take(&mut self.peel);
        let result = self.factorize_inner(lp, basic_var, u_thresh, &mut peel);
        self.peel = peel;
        result
    }

    fn factorize_inner(
        &mut self,
        lp: &TreeLp,
        basic_var: &[usize],
        u_thresh: f64,
        peel: &mut PeelBuffers,
    ) -> Result<(), LuError> {
        let (m, n) = (lp.m, lp.n);
        let column = |p: usize| {
            let v = basic_var[p];
            if v < n { lp.csc_ptr[v]..lp.csc_ptr[v + 1] } else { 0..0 }
        };
        reset(&mut peel.row_ptr, m + 1, 0);
        reset(&mut peel.col_cnt, m, 0);
        for p in 0..m {
            if basic_var[p] >= n {
                peel.row_ptr[basic_var[p] - n + 1] += 1;
                peel.col_cnt[p] = 1;
            } else {
                let range = column(p);
                peel.col_cnt[p] = range.len() as u32;
                for &r in &lp.csc_idx[range] {
                    peel.row_ptr[r as usize + 1] += 1;
                }
            }
        }
        peel.row_cnt.clear();
        peel.row_cnt.extend(peel.row_ptr[1..].iter().map(|&c| c as u32));
        if peel.row_cnt.contains(&0) || peel.col_cnt.contains(&0) {
            return Err(LuError::Singular);
        }
        for r in 0..m {
            peel.row_ptr[r + 1] += peel.row_ptr[r];
        }
        let nnz = peel.row_ptr[m];
        reset(&mut peel.row_col, nnz, 0);
        reset(&mut peel.row_val, nnz, 0.0);
        peel.fill.clear();
        peel.fill.extend_from_slice(&peel.row_ptr[..m]);
        let mut orig_max = 0.0_f64;
        for p in 0..m {
            let mut put = |r: usize, v: f64| {
                let at = peel.fill[r];
                peel.row_col[at] = p as u32;
                peel.row_val[at] = v;
                peel.fill[r] = at + 1;
                orig_max = orig_max.max(v.abs());
            };
            if basic_var[p] >= n {
                put(basic_var[p] - n, 1.0);
            } else {
                for k in column(p) {
                    put(lp.csc_idx[k] as usize, lp.sc_csc_val[k]);
                }
            }
        }

        let mut row_perm = std::mem::take(&mut self.row_perm);
        let mut row_inv = std::mem::take(&mut self.row_inv);
        let mut col_perm = std::mem::take(&mut self.col_perm);
        let mut col_inv = std::mem::take(&mut self.col_inv);
        let mut u_diag = std::mem::take(&mut self.u_diag);
        let mut inv_u_diag = std::mem::take(&mut self.inv_u_diag);
        for v in [&mut row_perm, &mut row_inv, &mut col_perm, &mut col_inv] {
            reset(v, m, 0);
        }
        reset(&mut u_diag, m, 0.0);
        reset(&mut inv_u_diag, m, 0.0);
        let mut l_raw_ptr = std::mem::take(&mut self.l_col_ptr);
        let mut l_raw_idx = std::mem::take(&mut self.l_col_idx);
        let mut l_raw_val = std::mem::take(&mut self.l_col_val);
        let mut u_raw_ptr = std::mem::take(&mut self.u_row_ptr);
        let mut u_raw_idx = std::mem::take(&mut self.u_row_idx);
        let mut u_raw_val = std::mem::take(&mut self.u_row_val);
        for v in [&mut l_raw_ptr, &mut u_raw_ptr] {
            v.clear();
            v.push(0);
        }
        for v in [&mut l_raw_idx, &mut u_raw_idx] {
            v.clear();
        }
        for v in [&mut l_raw_val, &mut u_raw_val] {
            v.clear();
        }

        // Peel singletons, columns first: they need no elimination, and they
        // are nearly all of a typical basis. A column singleton's row goes to
        // U as it is; a row singleton's column goes to L, divided by the pivot.
        reset(&mut peel.row_done, m, false);
        reset(&mut peel.col_done, m, false);
        peel.col_queue.clear();
        peel.col_queue.extend((0..m as u32).filter(|&p| peel.col_cnt[p as usize] == 1));
        peel.row_queue.clear();
        peel.row_queue.extend((0..m as u32).filter(|&r| peel.row_cnt[r as usize] == 1));
        let mut off = 0usize;
        let (mut next_col, mut next_row) = (0usize, 0usize);
        loop {
            let (r, c) = if next_col < peel.col_queue.len() {
                let c = peel.col_queue[next_col] as usize;
                next_col += 1;
                if peel.col_done[c] {
                    continue;
                }
                let r = if basic_var[c] >= n {
                    basic_var[c] - n
                } else {
                    match lp.csc_idx[column(c)].iter().find(|&&r| !peel.row_done[r as usize]) {
                        Some(&r) => r as usize,
                        None => return Err(LuError::Singular),
                    }
                };
                (r, c)
            } else if next_row < peel.row_queue.len() {
                let r = peel.row_queue[next_row] as usize;
                next_row += 1;
                if peel.row_done[r] {
                    continue;
                }
                let row = &peel.row_col[peel.row_ptr[r]..peel.row_ptr[r + 1]];
                match row.iter().find(|&&c| !peel.col_done[c as usize]) {
                    Some(&c) => (r, c as usize),
                    None => return Err(LuError::Singular),
                }
            } else {
                break;
            };
            if peel.row_done[r] {
                return Err(LuError::Singular);
            }
            peel.row_done[r] = true;
            peel.col_done[c] = true;
            let mut piv = 0.0_f64;
            for k in peel.row_ptr[r]..peel.row_ptr[r + 1] {
                let j = peel.row_col[k] as usize;
                if j == c {
                    piv = peel.row_val[k];
                } else if !peel.col_done[j] {
                    u_raw_idx.push(j as u32);
                    u_raw_val.push(peel.row_val[k]);
                    peel.col_cnt[j] -= 1;
                    match peel.col_cnt[j] {
                        0 => return Err(LuError::Singular),
                        1 => peel.col_queue.push(j as u32),
                        _ => {}
                    }
                }
            }
            if piv.abs() < PIVOT_ABS_TOL {
                return Err(LuError::Singular);
            }
            for k in column(c) {
                let i = lp.csc_idx[k] as usize;
                if !peel.row_done[i] {
                    let mult = lp.sc_csc_val[k] / piv;
                    if mult.abs() > DROP_TOL {
                        l_raw_idx.push(i as u32);
                        l_raw_val.push(mult);
                    }
                    peel.row_cnt[i] -= 1;
                    match peel.row_cnt[i] {
                        0 => return Err(LuError::Singular),
                        1 => peel.row_queue.push(i as u32),
                        _ => {}
                    }
                }
            }
            l_raw_ptr.push(l_raw_idx.len());
            u_raw_ptr.push(u_raw_idx.len());
            row_perm[off] = r as u32;
            row_inv[r] = off as u32;
            col_perm[off] = c as u32;
            col_inv[c] = off as u32;
            u_diag[off] = piv;
            inv_u_diag[off] = 1.0 / piv;
            off += 1;
        }

        // The block that is left, numbered 0..nk, in row + col adjacency form.
        let nk = m - off;
        let row_ids: Vec<u32> = (0..m as u32).filter(|&r| !peel.row_done[r as usize]).collect();
        let col_ids: Vec<u32> = (0..m as u32).filter(|&c| !peel.col_done[c as usize]).collect();
        debug_assert!(row_ids.len() == nk && col_ids.len() == nk);
        for (i, &c) in col_ids.iter().enumerate() {
            col_inv[c as usize] = i as u32; // local number until pivoted
        }
        let (rows, cols) = (&mut peel.rows, &mut peel.cols);
        if rows.len() < nk {
            rows.resize_with(nk, Vec::new);
            cols.resize_with(nk, Vec::new);
        }
        rows[..nk].iter_mut().for_each(Vec::clear);
        cols[..nk].iter_mut().for_each(Vec::clear);
        let mut row_buckets = DegreeBuckets::new(nk);
        let mut col_buckets = DegreeBuckets::new(nk);
        let mut row_max = vec![0.0_f64; nk];
        let mut row_active = vec![true; nk];
        let mut col_active = vec![true; nk];
        let mut active_nnz = 0usize;
        for (i, &r) in row_ids.iter().enumerate() {
            let r = r as usize;
            for k in peel.row_ptr[r]..peel.row_ptr[r + 1] {
                let c = peel.row_col[k] as usize;
                if !peel.col_done[c] {
                    let j = col_inv[c] as usize;
                    rows[i].push((j, peel.row_val[k]));
                    cols[j].push(i);
                    row_max[i] = row_max[i].max(peel.row_val[k].abs());
                }
            }
            active_nnz += rows[i].len();
            row_buckets.insert(i, rows[i].len());
        }
        for (j, col) in cols[..nk].iter().enumerate() {
            col_buckets.insert(j, col.len());
        }

        let mut work_u = vec![0.0_f64; nk];
        let mut work_mark = vec![0u32; nk];
        let mut work_stamp = 0u32;
        let mut hit_mark = vec![0u32; nk];
        let mut hit_stamp = 0u32;
        let mut piv_row_cols: Vec<usize> = Vec::with_capacity(64);
        let mut max_elem = orig_max;

        for step in 0..nk {
            let k = off + step;
            // Switch to a cache-friendly contiguous dense Schur-complement LU
            // once the remaining active block is sufficiently dense (no
            // singletons left, >= 20% density, up to 1024x1024).
            let rem = nk - step;
            if col_buckets.head[1] == NONE
                && row_buckets.head[1] == NONE
                && rem >= 2
                && rem <= 1024
                && active_nnz * 5 >= rem * rem
            {
                let mut d_rperm: Vec<usize> = Vec::with_capacity(rem);
                let mut d_cperm: Vec<usize> = Vec::with_capacity(rem);
                let mut d_slot = vec![0usize; nk];
                for r in 0..nk {
                    if row_active[r] {
                        d_rperm.push(r);
                    }
                }
                for c in 0..nk {
                    if col_active[c] {
                        d_slot[c] = d_cperm.len();
                        d_cperm.push(c);
                    }
                }
                if d_rperm.len() != rem || d_cperm.len() != rem {
                    return Err(LuError::Singular);
                }
                let mut dense = vec![0.0_f64; rem * rem];
                for (li, &r) in d_rperm.iter().enumerate() {
                    let row_off = li * rem;
                    for &(c, v) in &rows[r] {
                        dense[row_off + d_slot[c]] = v;
                    }
                }

                // In-place dense LU with partial pivoting (and column fallback
                // if a column slice is zero so nonsingular blocks never fail).
                for s in 0..rem {
                    let mut best_i = s;
                    let mut best_v = dense[s * rem + s].abs();
                    for i in (s + 1)..rem {
                        let av = dense[i * rem + s].abs();
                        if av > best_v {
                            best_v = av;
                            best_i = i;
                        }
                    }
                    if best_v < PIVOT_ABS_TOL {
                        // Search remaining submatrix for a non-zero column pivot.
                        let mut found_j = NONE;
                        for j in (s + 1)..rem {
                            for i in s..rem {
                                let av = dense[i * rem + j].abs();
                                if av > best_v {
                                    best_v = av;
                                    best_i = i;
                                    found_j = j;
                                }
                            }
                        }
                        if best_v < PIVOT_ABS_TOL || found_j == NONE {
                            return Err(LuError::Singular);
                        }
                        // Swap columns s and found_j across all rows 0..rem.
                        d_cperm.swap(s, found_j);
                        for i in 0..rem {
                            let off = i * rem;
                            dense.swap(off + s, off + found_j);
                        }
                    }
                    if best_i != s {
                        d_rperm.swap(s, best_i);
                        let (lo_r, hi_r) = (s * rem, best_i * rem);
                        let (head, tail) = dense.split_at_mut(hi_r);
                        head[lo_r..lo_r + rem].swap_with_slice(&mut tail[..rem]);
                    }
                    let piv = dense[s * rem + s];
                    let inv_piv = 1.0 / piv;
                    u_diag[k + s] = piv;
                    inv_u_diag[k + s] = inv_piv;

                    // Outer-product Schur complement update with split_at_mut
                    // so LLVM auto-vectorizes the inner FMA loop.
                    let trail = rem - s - 1;
                    if trail > 0 {
                        let (upper_part, lower_part) = dense.split_at_mut((s + 1) * rem);
                        let piv_tail = &upper_part[s * rem + s + 1..(s + 1) * rem];
                        for i_off in 0..trail {
                            let row_slice = &mut lower_part[i_off * rem..(i_off + 1) * rem];
                            let mult = row_slice[s] * inv_piv;
                            row_slice[s] = mult;
                            if mult != 0.0 {
                                let dst = &mut row_slice[s + 1..rem];
                                for j in 0..trail {
                                    dst[j] -= mult * piv_tail[j];
                                }
                            }
                        }
                    }
                }

                // Track peak element growth and emit final perms + L/U factors.
                for &v in &dense {
                    let av = v.abs();
                    if av > max_elem {
                        max_elem = av;
                    }
                }
                for s in 0..rem {
                    let gk = (k + s) as u32;
                    let r = row_ids[d_rperm[s]] as usize;
                    let c = col_ids[d_cperm[s]] as usize;
                    row_perm[k + s] = r as u32;
                    row_inv[r] = gk;
                    col_perm[k + s] = c as u32;
                    col_inv[c] = gk;
                }
                for s in 0..rem {
                    for i in (s + 1)..rem {
                        let mv = dense[i * rem + s];
                        if mv.abs() > DROP_TOL {
                            l_raw_idx.push(row_ids[d_rperm[i]]);
                            l_raw_val.push(mv);
                        }
                    }
                    l_raw_ptr.push(l_raw_idx.len());
                    let row_off = s * rem;
                    for j in (s + 1)..rem {
                        let uv = dense[row_off + j];
                        if uv.abs() > DROP_TOL {
                            u_raw_idx.push(col_ids[d_cperm[j]]);
                            u_raw_val.push(uv);
                        }
                    }
                    u_raw_ptr.push(u_raw_idx.len());
                }
                break;
            }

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
                while row_buckets.min_deg <= nk && row_buckets.head[row_buckets.min_deg] == NONE {
                    row_buckets.min_deg += 1;
                }
                while col_buckets.min_deg <= nk && col_buckets.head[col_buckets.min_deg] == NONE {
                    col_buckets.min_deg += 1;
                }
                let start_deg = row_buckets.min_deg.min(col_buckets.min_deg);
                if start_deg > nk {
                    return Err(LuError::Singular);
                }

                let mut best_r = NONE;
                let mut best_c = NONE;
                let mut best_val = 0.0_f64;
                let mut best_cost = usize::MAX;
                let mut best_rel = 0.0_f64;
                let mut searched = 0usize;

                'search: for deg in start_deg..=nk {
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
            row_perm[k] = row_ids[pr];
            row_inv[row_ids[pr] as usize] = k as u32;
            col_perm[k] = col_ids[pc];
            col_inv[col_ids[pc] as usize] = k as u32;
            u_diag[k] = piv;
            inv_u_diag[k] = 1.0 / piv;
            row_buckets.remove(pr);
            col_buckets.remove(pc);
            row_active[pr] = false;
            col_active[pc] = false;

            let mut piv_row = std::mem::take(&mut rows[pr]);
            let mut piv_col = std::mem::take(&mut cols[pc]);
            active_nnz -= piv_row.len();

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
                u_raw_idx.push(col_ids[j]);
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
                active_nnz -= 1;
                let mult = a_rc * inv_piv;
                if mult.abs() > DROP_TOL {
                    l_raw_idx.push(row_ids[r]);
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
                                active_nnz -= 1;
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
                                active_nnz += 1;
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
            // Hand the allocations back for the next factorization.
            piv_row.clear();
            piv_col.clear();
            rows[pr] = piv_row;
            cols[pc] = piv_col;
            if col_buckets.head[0] != NONE {
                return Err(LuError::Singular);
            }
        }

        // Map raw row/col indices to permuted 0..m indices.
        for idx in &mut l_raw_idx {
            *idx = row_inv[*idx as usize];
        }
        for idx in &mut u_raw_idx {
            *idx = col_inv[*idx as usize];
        }

        // Build L_row (transpose of L_col) and U_col (transpose of U_row).
        transpose_sparse(
            m,
            (&l_raw_ptr, &l_raw_idx, &l_raw_val),
            (&mut self.l_row_ptr, &mut self.l_row_idx, &mut self.l_row_val),
            &mut peel.fill,
        );
        transpose_sparse(
            m,
            (&u_raw_ptr, &u_raw_idx, &u_raw_val),
            (&mut self.u_col_ptr, &mut self.u_col_idx, &mut self.u_col_val),
            &mut peel.fill,
        );

        self.row_perm = row_perm;
        self.row_inv = row_inv;
        self.col_perm = col_perm;
        self.col_inv = col_inv;
        self.u_diag = u_diag;
        self.inv_u_diag = inv_u_diag;
        self.l_col_ptr = l_raw_ptr;
        self.l_col_idx = l_raw_idx;
        self.l_col_val = l_raw_val;
        self.u_row_ptr = u_raw_ptr;
        self.u_row_idx = u_raw_idx;
        self.u_row_val = u_raw_val;
        fill_sweep(&mut self.l_col_sweep, &self.l_col_ptr, None);
        fill_sweep(&mut self.l_row_sweep, &self.l_row_ptr, None);
        fill_sweep(&mut self.u_col_sweep, &self.u_col_ptr, Some(&self.u_diag));
        fill_sweep(&mut self.u_row_sweep, &self.u_row_ptr, Some(&self.u_diag));
        self.max_growth = max_elem / orig_max;
        Ok(())
    }

    /// Hyper-sparse FTRAN: solve `B_T x = rhs`, writing result into `out`.
    pub fn ftran(&self, rhs: &SparseVec, kind: FtranKind, out: &mut SparseVec, ws: &mut LuWorkspace) {
        self.ftran_inner(rhs, kind, None, out, ws);
    }

    /// Hyper-sparse FTRAN of one column that also captures the Forrest–Tomlin
    /// spike vector `s = F_T ... F_1 L^{-1} P rhs` (excluding slot
    /// `col_inv[leave_p]`) in `ws`.
    pub fn ftran_save_ft(
        &self,
        rhs: &SparseVec,
        leave_p: usize,
        out: &mut SparseVec,
        ws: &mut LuWorkspace,
    ) {
        self.ftran_inner(rhs, FtranKind::Column, Some(leave_p), out, ws);
    }

    fn ftran_inner(
        &self,
        rhs: &SparseVec,
        kind: FtranKind,
        save_leave_p: Option<usize>,
        out: &mut SparseVec,
        ws: &mut LuWorkspace,
    ) {
        let m = self.m;
        out.clear();
        ws.perm_vec.clear();
        if m > 0 {
            for &r in &rhs.indices {
                let v = rhs.values[r];
                if v != 0.0 {
                    ws.perm_vec.set(self.row_inv[r] as usize, v);
                }
            }
        }
        if ws.perm_vec.indices.is_empty() {
            if save_leave_p.is_some() {
                ws.ft_spike_idx.clear();
                ws.ft_spike_val.clear();
                ws.ft_spike_max = 0.0;
            }
            return;
        }
        ws.idx_valid = true;
        let kind = kind as usize;
        let dense_thresh = (m / 16).max(24);

        // 1. Solve L y = P rhs (column-wise forward, edges k -> i with i > k).
        let skip = ws.ftran_l[kind].skip_dfs();
        solve_triangular::<false, false>(
            &self.l_col_ptr,
            &self.l_col_idx,
            &self.l_col_val,
            &[],
            &[],
            &self.l_col_sweep,
            true,
            dense_thresh,
            skip,
            ws,
        );
        // Counting a dense result costs a scan, so skipped calls keep the
        // estimate and the periodic DFS attempt refreshes it.
        if !skip && !ws.idx_valid {
            ws.rebuild_indices();
        }
        if ws.idx_valid {
            ws.ftran_l[kind].observe(ws.perm_vec.indices.len(), m);
        }

        // 2. Apply FT row-etas F_1 ... F_T forward: y[k_t] += r_t^T y.
        let t_len = self.ft_k.len();
        for idx in 0..t_len {
            let (a, b) = (self.ft_r_start[idx], self.ft_r_start[idx + 1]);
            let mut dot = 0.0_f64;
            for (&i, &r) in self.ft_r_idx[a..b].iter().zip(&self.ft_r_val[a..b]) {
                dot += r * ws.perm_vec.values[i as usize];
            }
            if dot != 0.0 {
                let k = self.ft_k[idx] as usize;
                if ws.idx_valid {
                    ws.perm_vec.add(k, dot);
                } else {
                    ws.perm_vec.values[k] += dot;
                }
            }
        }

        // Optionally capture spike vector before U_T^{-1}.
        if let Some(leave_p) = save_leave_p {
            if !ws.idx_valid {
                ws.rebuild_indices();
            }
            let kp = self.col_inv[leave_p] as usize;
            ws.ft_spike_max = capture(
                &ws.perm_vec,
                kp,
                1.0,
                &mut ws.ft_spike_idx,
                &mut ws.ft_spike_val,
            );
        }

        // 3. Solve U_T z = y backward: active spikes t = T .. 1, then the
        // untouched U_0 columns.
        let skip = ws.ftran_u[kind].skip_dfs();
        if t_len > 0 {
            if skip || ws.perm_vec.indices.len() > dense_thresh {
                ws.idx_valid = false;
            }
            let track = ws.idx_valid;
            for idx in (0..t_len).rev() {
                let k = self.ft_k[idx] as usize;
                let t = (idx + 1) as u32;
                let yk = ws.perm_vec.values[k];
                if self.ver[k] != t || yk == 0.0 {
                    continue;
                }
                let zk = yk * self.inv_u_diag[k];
                ws.perm_vec.values[k] = zk;
                let (a, b) = (self.ft_s_start[idx], self.ft_s_start[idx + 1]);
                for (&i, &s) in self.ft_s_idx[a..b].iter().zip(&self.ft_s_val[a..b]) {
                    let i = i as usize;
                    if self.ver[i] < t {
                        if track {
                            ws.perm_vec.add(i, -s * zk);
                        } else {
                            ws.perm_vec.values[i] -= s * zk;
                        }
                    }
                }
            }
            solve_triangular::<true, true>(
                &self.u_col_ptr,
                &self.u_col_idx,
                &self.u_col_val,
                &self.inv_u_diag,
                &self.ver,
                &self.u_col_sweep,
                false,
                dense_thresh,
                skip,
                ws,
            );
        } else {
            solve_triangular::<true, false>(
                &self.u_col_ptr,
                &self.u_col_idx,
                &self.u_col_val,
                &self.inv_u_diag,
                &[],
                &self.u_col_sweep,
                false,
                dense_thresh,
                skip,
                ws,
            );
        }

        // 4. Unpermute into out via col_perm.
        ws.unpermute(&self.col_perm, out);
        ws.ftran_u[kind].observe(out.indices.len(), m);
    }

    /// Dense FTRAN: solve `B_T x = rhs_dense`, writing result into `out_dense` (len m).
    pub fn ftran_dense(&self, rhs: &[f64], out: &mut [f64], ws: &mut LuWorkspace) {
        let m = self.m;
        if m == 0 {
            return;
        }
        ws.perm_vec.clear();
        let w = &mut ws.perm_vec.values;
        for k in 0..m {
            w[k] = rhs[self.row_perm[k] as usize];
        }
        // 1. L y = P rhs
        for &k in &self.l_col_sweep {
            let k = k as usize;
            let yk = w[k];
            if yk != 0.0 {
                for t in self.l_col_ptr[k]..self.l_col_ptr[k + 1] {
                    w[self.l_col_idx[t] as usize] -= self.l_col_val[t] * yk;
                }
            }
        }
        // 2. Apply FT row-etas F_1 ... F_T forward.
        let t_len = self.ft_k.len();
        for idx in 0..t_len {
            let k = self.ft_k[idx] as usize;
            let mut dot = w[k];
            for pos in self.ft_r_start[idx]..self.ft_r_start[idx + 1] {
                dot += self.ft_r_val[pos] * w[self.ft_r_idx[pos] as usize];
            }
            w[k] = dot;
        }
        // 3. Solve U_T z = y backward.
        if t_len == 0 {
            for &k in self.u_col_sweep.iter().rev() {
                let k = k as usize;
                let zk = w[k] * self.inv_u_diag[k];
                w[k] = zk;
                if zk != 0.0 {
                    for t in self.u_col_ptr[k]..self.u_col_ptr[k + 1] {
                        w[self.u_col_idx[t] as usize] -= self.u_col_val[t] * zk;
                    }
                }
            }
        } else {
            for idx in (0..t_len).rev() {
                let k = self.ft_k[idx] as usize;
                let t = (idx + 1) as u32;
                if self.ver[k] != t {
                    continue;
                }
                let zk = w[k] * self.inv_u_diag[k];
                w[k] = zk;
                if zk != 0.0 {
                    for pos in self.ft_s_start[idx]..self.ft_s_start[idx + 1] {
                        let i = self.ft_s_idx[pos] as usize;
                        if self.ver[i] < t {
                            w[i] -= self.ft_s_val[pos] * zk;
                        }
                    }
                }
            }
            for &k in self.u_col_sweep.iter().rev() {
                let k = k as usize;
                if self.ver[k] != 0 {
                    continue;
                }
                let zk = w[k] * self.inv_u_diag[k];
                w[k] = zk;
                if zk != 0.0 {
                    for t in self.u_col_ptr[k]..self.u_col_ptr[k + 1] {
                        let i = self.u_col_idx[t] as usize;
                        if self.ver[i] == 0 {
                            w[i] -= self.u_col_val[t] * zk;
                        }
                    }
                }
            }
        }
        for k in 0..m {
            out[self.col_perm[k] as usize] = w[k];
            w[k] = 0.0;
        }
    }

    /// Hyper-sparse BTRAN for unit vector `e_p`: solve `B_T^T rho = e_p`.
    pub fn btran_unit(&self, p: usize, out: &mut SparseVec, ws: &mut LuWorkspace) {
        self.btran_unit_inner(p, false, out, ws);
    }

    /// Hyper-sparse BTRAN for unit vector `e_p` that also captures the
    /// Forrest–Tomlin row-eta `r = u_{k_p} * (U_T^{-T} e_{k_p})` in `ws`.
    pub fn btran_unit_save_ft(&self, p: usize, out: &mut SparseVec, ws: &mut LuWorkspace) {
        self.btran_unit_inner(p, true, out, ws);
    }

    fn btran_unit_inner(&self, p: usize, save_ft: bool, out: &mut SparseVec, ws: &mut LuWorkspace) {
        let m = self.m;
        out.clear();
        if m == 0 {
            if save_ft {
                ws.ft_row_idx.clear();
                ws.ft_row_val.clear();
                ws.ft_row_max = 0.0;
            }
            return;
        }
        ws.perm_vec.clear();
        ws.idx_valid = true;
        let kp = self.col_inv[p] as usize;
        ws.perm_vec.set(kp, 1.0);

        let dense_thresh = (m / 16).max(24);
        let t_len = self.ft_k.len();

        // 1. Solve U_T^T y = e_{k_p} forward: untouched U_0 rows, then spikes.
        let skip = ws.btran_u.skip_dfs();
        if t_len == 0 {
            solve_triangular::<true, false>(
                &self.u_row_ptr,
                &self.u_row_idx,
                &self.u_row_val,
                &self.inv_u_diag,
                &[],
                &self.u_row_sweep,
                true,
                dense_thresh,
                skip,
                ws,
            );
        } else {
            let mut first = 0usize;
            if self.ver[kp] == 0 {
                solve_triangular::<true, true>(
                    &self.u_row_ptr,
                    &self.u_row_idx,
                    &self.u_row_val,
                    &self.inv_u_diag,
                    &self.ver,
                    &self.u_row_sweep,
                    true,
                    dense_thresh,
                    skip,
                    ws,
                );
            } else {
                first = self.ver[kp] as usize - 1;
            }
            for idx in first..t_len {
                let k = self.ft_k[idx] as usize;
                let t = (idx + 1) as u32;
                if self.ver[k] != t {
                    continue;
                }
                let mut s = ws.perm_vec.values[k];
                let (a, b) = (self.ft_s_start[idx], self.ft_s_start[idx + 1]);
                for (&i, &sv) in self.ft_s_idx[a..b].iter().zip(&self.ft_s_val[a..b]) {
                    let vi = ws.perm_vec.values[i as usize];
                    if vi != 0.0 && self.ver[i as usize] < t {
                        s -= sv * vi;
                    }
                }
                let yk = s * self.inv_u_diag[k];
                if yk != 0.0 && ws.idx_valid {
                    ws.perm_vec.set(k, yk);
                } else {
                    ws.perm_vec.values[k] = yk;
                }
            }
        }
        if !ws.idx_valid && (save_ft || !skip) {
            ws.rebuild_indices();
        }
        if ws.idx_valid {
            ws.btran_u.observe(ws.perm_vec.indices.len(), m);
        }

        // Optionally capture FT row-eta r_i = u_diag[kp] * y_i (i != kp).
        if save_ft {
            ws.ft_row_max = capture(
                &ws.perm_vec,
                kp,
                self.u_diag[kp],
                &mut ws.ft_row_idx,
                &mut ws.ft_row_val,
            );
        }

        // 2. Apply FT row-etas backward: y <- F_1^T ... F_T^T y.
        let skip = ws.btran_l.skip_dfs();
        if t_len > 0 {
            if skip || ws.perm_vec.indices.len() > dense_thresh {
                ws.idx_valid = false;
            }
            let track = ws.idx_valid;
            for idx in (0..t_len).rev() {
                let yk = ws.perm_vec.values[self.ft_k[idx] as usize];
                if yk == 0.0 {
                    continue;
                }
                let (a, b) = (self.ft_r_start[idx], self.ft_r_start[idx + 1]);
                for (&i, &r) in self.ft_r_idx[a..b].iter().zip(&self.ft_r_val[a..b]) {
                    if track {
                        ws.perm_vec.add(i as usize, r * yk);
                    } else {
                        ws.perm_vec.values[i as usize] += r * yk;
                    }
                }
            }
        }

        // 3. Solve L^T z = y backward (row-wise L = col-wise L^T, edges k -> j with j < k).
        solve_triangular::<false, false>(
            &self.l_row_ptr,
            &self.l_row_idx,
            &self.l_row_val,
            &[],
            &[],
            &self.l_row_sweep,
            false,
            dense_thresh,
            skip,
            ws,
        );

        // 4. Unpermute via row_perm into out.
        ws.unpermute(&self.row_perm, out);
        ws.btran_l.observe(out.indices.len(), m);
    }

    /// Dense BTRAN: solve `B_T^T x = rhs`, writing result into `out` (len m).
    pub fn btran_dense(&self, rhs: &[f64], out: &mut [f64], ws: &mut LuWorkspace) {
        let m = self.m;
        if m == 0 {
            return;
        }
        ws.perm_vec.clear();
        let w = &mut ws.perm_vec.values;
        for k in 0..m {
            w[k] = rhs[self.col_perm[k] as usize];
        }
        // 1. Solve U_T^T y = Q^T rhs forward.
        let t_len = self.ft_k.len();
        if t_len == 0 {
            for &k in &self.u_row_sweep {
                let k = k as usize;
                let yk = w[k] * self.inv_u_diag[k];
                w[k] = yk;
                if yk != 0.0 {
                    for t in self.u_row_ptr[k]..self.u_row_ptr[k + 1] {
                        w[self.u_row_idx[t] as usize] -= self.u_row_val[t] * yk;
                    }
                }
            }
        } else {
            for &k in &self.u_row_sweep {
                let k = k as usize;
                if self.ver[k] != 0 {
                    continue;
                }
                let yk = w[k] * self.inv_u_diag[k];
                w[k] = yk;
                if yk != 0.0 {
                    for t in self.u_row_ptr[k]..self.u_row_ptr[k + 1] {
                        let j = self.u_row_idx[t] as usize;
                        if self.ver[j] == 0 {
                            w[j] -= self.u_row_val[t] * yk;
                        }
                    }
                }
            }
            for idx in 0..t_len {
                let k = self.ft_k[idx] as usize;
                let t = (idx + 1) as u32;
                if self.ver[k] != t {
                    continue;
                }
                let mut s = w[k];
                for pos in self.ft_s_start[idx]..self.ft_s_start[idx + 1] {
                    let i = self.ft_s_idx[pos] as usize;
                    if self.ver[i] < t {
                        s -= self.ft_s_val[pos] * w[i];
                    }
                }
                w[k] = s * self.inv_u_diag[k];
            }
            // 2. Apply FT row-etas backward: y <- F_1^T ... F_T^T y.
            for idx in (0..t_len).rev() {
                let k = self.ft_k[idx] as usize;
                let yk = w[k];
                if yk != 0.0 {
                    for pos in self.ft_r_start[idx]..self.ft_r_start[idx + 1] {
                        w[self.ft_r_idx[pos] as usize] += self.ft_r_val[pos] * yk;
                    }
                }
            }
        }
        // 3. L^T z = y backward.
        for &k in self.l_row_sweep.iter().rev() {
            let k = k as usize;
            let zk = w[k];
            if zk != 0.0 {
                for t in self.l_row_ptr[k]..self.l_row_ptr[k + 1] {
                    w[self.l_row_idx[t] as usize] -= self.l_row_val[t] * zk;
                }
            }
        }
        for k in 0..m {
            out[self.row_perm[k] as usize] = w[k];
            w[k] = 0.0;
        }
    }
}

type SparseRef<'a> = (&'a [usize], &'a [u32], &'a [f64]);
type SparseMut<'a> = (&'a mut Vec<usize>, &'a mut Vec<u32>, &'a mut Vec<f64>);

/// Linear-time counting-sort transpose of an `m x m` sparse matrix with `u32`
/// indices, into reused storage.
fn transpose_sparse(m: usize, from: SparseRef, to: SparseMut, cursor: &mut Vec<usize>) {
    let (ptr, idx, val) = from;
    let (t_ptr, t_idx, t_val) = to;
    reset(t_ptr, m + 1, 0);
    for &j in idx {
        t_ptr[j as usize + 1] += 1;
    }
    for i in 0..m {
        t_ptr[i + 1] += t_ptr[i];
    }
    reset(t_idx, val.len(), 0);
    reset(t_val, val.len(), 0.0);
    cursor.clear();
    cursor.extend_from_slice(&t_ptr[..m]);
    for i in 0..m {
        for k in ptr[i]..ptr[i + 1] {
            let pos = &mut cursor[idx[k] as usize];
            t_idx[*pos] = i as u32;
            t_val[*pos] = val[k];
            *pos += 1;
        }
    }
}

/// List the positions with off-diagonal entries (or a diagonal other than 1).
fn fill_sweep(out: &mut Vec<u32>, ptr: &[usize], diag: Option<&[f64]>) {
    out.clear();
    for k in 0..ptr.len() - 1 {
        if ptr[k + 1] > ptr[k] || diag.is_some_and(|d| d[k] != 1.0) {
            out.push(k as u32);
        }
    }
}

/// Copy `scale * v` without entry `skip` into `(idx, val)`; returns the
/// largest magnitude copied.
fn capture(v: &SparseVec, skip: usize, scale: f64, idx: &mut Vec<u32>, val: &mut Vec<f64>) -> f64 {
    idx.clear();
    val.clear();
    let mut max = 0.0_f64;
    for &i in &v.indices {
        let x = v.values[i] * scale;
        let ax = x.abs();
        if i != skip && ax > ZERO_PRUNE {
            idx.push(i as u32);
            val.push(x);
            if ax > max {
                max = ax;
            }
        }
    }
    max
}

impl LuWorkspace {
    fn rebuild_indices(&mut self) {
        self.perm_vec.rebuild_indices_from_dense(ZERO_PRUNE);
        self.idx_valid = true;
    }

    /// Move `perm_vec` into the empty `out`, entry `k` going to `perm[k]`, and
    /// leave `perm_vec` cleared. Solve results are only read and then cleared,
    /// so `out`'s membership marks are left unset: do not `add` to it.
    fn unpermute(&mut self, perm: &[u32], out: &mut SparseVec) {
        if self.idx_valid {
            for &k in &self.perm_vec.indices {
                let v = self.perm_vec.values[k];
                if v.abs() > ZERO_PRUNE {
                    let p = perm[k] as usize;
                    out.values[p] = v;
                    out.indices.push(p);
                }
            }
        } else {
            for (v, &p) in self.perm_vec.values.iter_mut().zip(perm) {
                if *v != 0.0 {
                    if v.abs() > ZERO_PRUNE {
                        out.values[p as usize] = *v;
                        out.indices.push(p as usize);
                    }
                    *v = 0.0;
                }
            }
            self.idx_valid = true;
        }
        self.perm_vec.clear();
    }
}

/// Iterative Gilbert–Peierls reachability DFS on the DAG `(ptr, idx)` from
/// `ws.perm_vec.indices`, restricted to `ver == 0` nodes when `FILTER`.
/// Returns `true` if reach stayed within `dense_thresh` (in which case
/// `ws.post_order` holds reverse-topological order), or `false` if it crossed
/// the threshold and caller should switch to dense mode.
fn compute_reach<const FILTER: bool>(
    ptr: &[usize],
    idx: &[u32],
    ver: &[u32],
    dense_thresh: usize,
    ws: &mut LuWorkspace,
) -> bool {
    if ws.perm_vec.indices.len() > dense_thresh {
        return false;
    }
    let stamp = ws.next_dfs_stamp();
    ws.post_order.clear();
    ws.dfs_stack.clear();

    for &root in &ws.perm_vec.indices {
        if (FILTER && ver[root] != 0) || ws.dfs_vis[root] == stamp {
            continue;
        }
        ws.dfs_vis[root] = stamp;
        ws.dfs_stack.push((root as u32, ptr[root]));
        while let Some((u, cur)) = ws.dfs_stack.last_mut() {
            let u_node = *u as usize;
            let end = ptr[u_node + 1];
            let mut pushed = false;
            while *cur < end {
                let v = idx[*cur] as usize;
                *cur += 1;
                if ws.dfs_vis[v] != stamp && (!FILTER || ver[v] == 0) {
                    ws.dfs_vis[v] = stamp;
                    ws.dfs_stack.push((v as u32, ptr[v]));
                    pushed = true;
                    break;
                }
            }
            if !pushed {
                ws.dfs_stack.pop();
                ws.post_order.push(u_node as u32);
                if ws.post_order.len() > dense_thresh {
                    return false;
                }
            }
        }
    }
    true
}

/// Solve a triangular system in place on `ws.perm_vec`, sparsely when the
/// symbolic reach is small and otherwise by a dense sweep over `sweep`, which
/// leaves `ws.idx_valid` false. `DIAG` applies `inv_diag` (else the diagonal
/// is 1); `FILTER` skips slots replaced by Forrest–Tomlin spikes (`ver != 0`).
#[allow(clippy::too_many_arguments)]
fn solve_triangular<const DIAG: bool, const FILTER: bool>(
    ptr: &[usize],
    idx: &[u32],
    val: &[f64],
    inv_diag: &[f64],
    ver: &[u32],
    sweep: &[u32],
    forward: bool,
    dense_thresh: usize,
    skip_dfs: bool,
    ws: &mut LuWorkspace,
) {
    if ws.idx_valid && !skip_dfs && compute_reach::<FILTER>(ptr, idx, ver, dense_thresh, ws) {
        for pos in (0..ws.post_order.len()).rev() {
            let k = ws.post_order[pos] as usize;
            let mut xk = ws.perm_vec.values[k];
            if xk == 0.0 {
                continue;
            }
            if DIAG {
                xk *= inv_diag[k];
                ws.perm_vec.values[k] = xk;
            }
            let (a, b) = (ptr[k], ptr[k + 1]);
            for (&i, &v) in idx[a..b].iter().zip(&val[a..b]) {
                if !FILTER || ver[i as usize] == 0 {
                    ws.perm_vec.add(i as usize, -v * xk);
                }
            }
        }
        return;
    }

    // Dense sweep, starting from the first nonzero when it is known.
    let known = ws.idx_valid;
    ws.idx_valid = false;
    let x = &mut ws.perm_vec.values[..];
    let mut step = |k: usize| {
        let mut xk = x[k];
        if xk == 0.0 || (FILTER && ver[k] != 0) {
            return;
        }
        if DIAG {
            xk *= inv_diag[k];
            x[k] = xk;
        }
        let (a, b) = (ptr[k], ptr[k + 1]);
        for (&i, &v) in idx[a..b].iter().zip(&val[a..b]) {
            if !FILTER || ver[i as usize] == 0 {
                x[i as usize] -= v * xk;
            }
        }
    };
    let nz = &ws.perm_vec.indices;
    if forward {
        let first = if known { nz.iter().copied().min().unwrap_or(0) } else { 0 };
        let at = sweep.partition_point(|&k| (k as usize) < first);
        for &k in &sweep[at..] {
            step(k as usize);
        }
    } else {
        let last = if known { nz.iter().copied().max().unwrap_or(0) } else { usize::MAX };
        let at = sweep.partition_point(|&k| k as usize <= last);
        for &k in sweep[..at].iter().rev() {
            step(k as usize);
        }
    }
}
