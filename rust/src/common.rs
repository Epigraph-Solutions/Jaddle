//! Array conversion, index views, sorting and the random numbers the
//! kernels share.

use std::cmp::Ordering;

#[cfg(feature = "python")]
use numpy::{
    Element, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadwriteArray1,
    PyUntypedArrayMethods,
};
#[cfg(feature = "python")]
use pyo3::exceptions::PyTypeError;
#[cfg(feature = "python")]
use pyo3::prelude::*;

/// `numpy.ascontiguousarray(ob, dtype)`.
#[cfg(feature = "python")]
fn contiguous<'py>(ob: &Bound<'py, PyAny>, dtype: &str) -> PyResult<Bound<'py, PyAny>> {
    ob.py()
        .import("numpy")?
        .call_method1("ascontiguousarray", (ob, dtype))
}

/// `ob` as a contiguous 1-D array of `T` to read: no copy when it already
/// is one, else converted as numpy converts (`dtype` names `T`).
#[cfg(feature = "python")]
pub fn ro<'py, T: Element>(
    ob: &Bound<'py, PyAny>,
    dtype: &str,
) -> PyResult<PyReadonlyArray1<'py, T>> {
    if let Ok(a) = ob.cast::<PyArray1<T>>() {
        if a.is_c_contiguous() {
            return Ok(a.readonly());
        }
    }
    let c = contiguous(ob, dtype)?;
    Ok(c.cast_into::<PyArray1<T>>()?.readonly())
}

#[cfg(feature = "python")]
pub fn f64s<'py>(ob: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArray1<'py, f64>> {
    ro(ob, "float64")
}

#[cfg(feature = "python")]
pub fn bools<'py>(ob: &Bound<'py, PyAny>) -> PyResult<PyReadonlyArray1<'py, bool>> {
    ro(ob, "bool")
}

/// `ob` as a contiguous 1-D array of `T` changed in place: it must be one
/// already (`what` names it in the error).
#[cfg(feature = "python")]
pub fn rw<'py, T: Element>(
    ob: &Bound<'py, PyAny>,
    what: &str,
) -> PyResult<PyReadwriteArray1<'py, T>> {
    let wrong = || {
        PyTypeError::new_err(format!(
            "{what} must be a writable contiguous 1-D array of {}",
            std::any::type_name::<T>()
        ))
    };
    let a = ob.cast::<PyArray1<T>>().map_err(|_| wrong())?;
    if !a.is_c_contiguous() {
        return Err(wrong());
    }
    a.try_readwrite().map_err(|_| wrong())
}

/// An index array held for reading: int32 or int64 (others converted to
/// int64).
#[cfg(feature = "python")]
pub enum IxArr<'py> {
    I32(PyReadonlyArray1<'py, i32>),
    I64(PyReadonlyArray1<'py, i64>),
}

#[cfg(feature = "python")]
impl<'py> IxArr<'py> {
    pub fn view(&self) -> Ix<'_> {
        match self {
            IxArr::I32(a) => Ix::I32(a.as_slice().expect("contiguous")),
            IxArr::I64(a) => Ix::I64(a.as_slice().expect("contiguous")),
        }
    }
}

#[cfg(feature = "python")]
pub fn ixs<'py>(ob: &Bound<'py, PyAny>) -> PyResult<IxArr<'py>> {
    if let Ok(a) = ob.cast::<PyArray1<i64>>() {
        if a.is_c_contiguous() {
            return Ok(IxArr::I64(a.readonly()));
        }
    }
    if let Ok(a) = ob.cast::<PyArray1<i32>>() {
        if a.is_c_contiguous() {
            return Ok(IxArr::I32(a.readonly()));
        }
    }
    Ok(IxArr::I64(ro(ob, "int64")?))
}

/// A slice of int32 or int64 indices.
#[derive(Clone, Copy)]
pub enum Ix<'a> {
    I32(&'a [i32]),
    I64(&'a [i64]),
}

impl<'a> Ix<'a> {
    /// Entry `k` as an index.
    #[inline(always)]
    pub fn at(&self, k: usize) -> usize {
        match self {
            Ix::I32(s) => s[k] as usize,
            Ix::I64(s) => s[k] as usize,
        }
    }
    /// Entry `k` as a signed integer.
    #[inline(always)]
    pub fn get(&self, k: usize) -> i64 {
        match self {
            Ix::I32(s) => s[k] as i64,
            Ix::I64(s) => s[k],
        }
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            Ix::I32(s) => s.len(),
            Ix::I64(s) => s.len(),
        }
    }
    /// Entries `start..end` as int64.
    pub fn range(&self, start: usize, end: usize) -> Vec<i64> {
        (start..end).map(|k| self.get(k)).collect()
    }
}

#[cfg(feature = "python")]
pub fn slice<'a, T: Element>(a: &'a PyReadonlyArray1<'_, T>) -> &'a [T] {
    a.as_slice().expect("contiguous")
}

#[cfg(feature = "python")]
pub fn slice_mut<'a, T: Element>(a: &'a mut PyReadwriteArray1<'_, T>) -> &'a mut [T] {
    a.as_slice_mut().expect("contiguous")
}

#[cfg(feature = "python")]
pub fn out<T: Element>(py: Python<'_>, v: Vec<T>) -> Bound<'_, PyArray1<T>> {
    PyArray1::from_vec(py, v)
}

/// Python's `min(a, b)`: `b` only when `b < a`.
#[inline(always)]
pub fn pymin(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// Python's `max(a, b)`: `b` only when `b > a`.
#[inline(always)]
pub fn pymax(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// numpy's order of floats: NaN last.
#[inline(always)]
pub fn fcmp(a: f64, b: f64) -> Ordering {
    match a.partial_cmp(&b) {
        Some(o) => o,
        None => match (a.is_nan(), b.is_nan()) {
            (true, true) => Ordering::Equal,
            (true, false) => Ordering::Greater,
            _ => Ordering::Less,
        },
    }
}

/// `np.argsort(v, kind="stable")`.
pub fn argsort(v: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_by(|&i, &j| fcmp(v[i], v[j]));
    order
}

/// Unstable argsort into a reusable scratch buffer (no allocation once sized).
pub fn argsort_unstable_into(v: &[f64], order: &mut Vec<usize>) {
    order.clear();
    order.extend(0..v.len());
    order.sort_unstable_by(|&i, &j| fcmp(v[i], v[j]));
}

/// `np.argsort(v, kind="stable")` of integers.
pub fn argsort_int(v: &[i64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_by_key(|&i| v[i]);
    order
}

/// `np.lexsort((secondary, primary))`: ascending `primary`, ties by
/// ascending `secondary`, then by position.
pub fn stable_by_two(primary: &[f64], secondary: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..primary.len()).collect();
    order.sort_by(|&i, &j| fcmp(primary[i], primary[j]).then(fcmp(secondary[i], secondary[j])));
    order
}

/// xoshiro256** seeded through splitmix64.
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        let mut z = seed;
        let mut s = [0u64; 4];
        for v in s.iter_mut() {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *v = x ^ (x >> 31);
        }
        Rng { s }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform in `0..n` (`n > 0`).
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() as u128 * n as u128) >> 64) as usize
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}
