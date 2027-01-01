//! Node boxes as their changes against the root box, as the lean tree's
//! queue keeps them (`_BranchAndBound.expand` and `compress` in Python).

/// The box `changes` (`idx`, `lo`, `up`) makes of the root box, into `lower`
/// and `upper`, which hold the root's: it may have been tightened since the
/// changes were taken. Returns whether the box is empty. Continuous bounds
/// that cross by rounding error (`tol`) meet instead: propagation lets them
/// pass the root box by a hair.
pub fn expand(
    idx: &[usize],
    lo: &[f64],
    up: &[f64],
    is_int: &[bool],
    tol: f64,
    lower: &mut [f64],
    upper: &mut [f64],
) -> bool {
    for ((&j, &l), &u) in idx.iter().zip(lo).zip(up) {
        lower[j] = lower[j].max(l);
        upper[j] = upper[j].min(u);
        if lower[j] > upper[j] && !is_int[j] && lower[j] <= upper[j] + tol * (1.0 + upper[j].abs())
        {
            upper[j] = lower[j];
        }
    }
    lower.iter().zip(upper.iter()).any(|(l, u)| l > u)
}

/// Bounds as 32-bit floats where that is exact (integer bounds and
/// infinities), else as they are.
pub enum Bounds {
    Narrow(Vec<f32>),
    Wide(Vec<f64>),
}

pub fn narrow(values: Vec<f64>) -> Bounds {
    if values.iter().all(|&v| (v as f32) as f64 == v) {
        Bounds::Narrow(values.iter().map(|&v| v as f32).collect())
    } else {
        Bounds::Wide(values)
    }
}

/// A box's changes against the root box: the columns, and their bounds.
pub fn compress(
    root_lower: &[f64],
    root_upper: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> (Vec<i32>, Bounds, Bounds) {
    let idx: Vec<i32> = (0..lower.len())
        .filter(|&j| lower[j] != root_lower[j] || upper[j] != root_upper[j])
        .map(|j| j as i32)
        .collect();
    let at = |of: &[f64]| idx.iter().map(|&j| of[j as usize]).collect::<Vec<_>>();
    let (lo, up) = (narrow(at(lower)), narrow(at(upper)));
    (idx, lo, up)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_box_comes_back_within_a_tighter_root() {
        let (rl, ru) = (vec![0.0, 0.0, -1e30, 0.0], vec![5.0, 1.0, f64::INFINITY, 0.3]);
        let (lo, up) = (vec![2.0, 0.0, -1e30, 0.1], vec![5.0, 0.0, 7.0, 0.3]);
        let (idx, l, u) = compress(&rl, &ru, &lo, &up);
        assert_eq!(idx, [0, 1, 2, 3]);
        let wide = |b: Bounds| match b {
            Bounds::Narrow(v) => v.iter().map(|&x| x as f64).collect(),
            Bounds::Wide(v) => v,
        };
        assert!(matches!(u, Bounds::Wide(_))); // 0.3 is not a 32-bit float
        let (l, u): (Vec<f64>, Vec<f64>) = (wide(l), wide(u));
        let at: Vec<usize> = idx.iter().map(|&j| j as usize).collect();
        let (mut a, mut b) = (rl.clone(), ru.clone());
        assert!(!expand(&at, &l, &u, &[true; 4], 1e-6, &mut a, &mut b));
        assert_eq!((a, b), (lo, up));
        // The root has since moved to x0 <= 1, which leaves nothing.
        let (mut a, mut b) = (rl, vec![1.0, 1.0, f64::INFINITY, 0.3]);
        assert!(expand(&at, &l, &u, &[true; 4], 1e-6, &mut a, &mut b));
    }

    #[test]
    fn only_continuous_bounds_meet_after_rounding() {
        for (is_int, off, empty) in [(false, 5e-10, false), (true, 5e-10, true), (false, 1e-3, true)]
        {
            let (mut lo, mut up) = (vec![0.0], vec![1.0]);
            assert_eq!(expand(&[0], &[0.0], &[-off], &[is_int], 1e-6, &mut lo, &mut up), empty);
            if !empty {
                assert_eq!(lo, up);
            }
        }
    }
}
