//! A running search's line from outside: points, cuts and orders go in by it,
//! at any time and from any thread. What the search finds comes out as
//! `Event`s.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use super::separators::Cut;
use crate::simplex::dual::CompactBasis;

#[derive(Default)]
pub struct Link {
    points: Mutex<Vec<Vec<f64>>>,
    cuts: Mutex<Vec<Cut>>,
    /// Optimal for the root LP of the model as given, which needs
    /// `Options::presolve` 0.
    basis: Mutex<Option<CompactBasis>>,
    waiting: AtomicBool,
    /// Another search on the same model, which gets this one's points.
    twin: Mutex<Weak<Link>>,
    /// The workers take no nodes.
    pub parked: AtomicBool,
    /// The workers at work, up to `Options::threads`; 0 for all.
    pub threads: AtomicUsize,
    /// Ends the search.
    pub stop: Arc<AtomicBool>,
}

impl Link {
    /// A point in the given columns, checked before it counts.
    pub fn offer(&self, x: Vec<f64>) {
        self.points.lock().unwrap().push(x);
        self.waiting.store(true, Ordering::Release);
    }

    /// Cuts that hold for every point of the given model, not only for the
    /// ones better than some cutoff.
    pub fn offer_cuts(&self, cuts: Vec<Cut>) {
        self.cuts.lock().unwrap().extend(cuts);
        self.waiting.store(true, Ordering::Release);
    }

    /// Passes this search's points on to `twin`'s.
    pub fn tell(&self, twin: &Arc<Link>) {
        *self.twin.lock().unwrap() = Arc::downgrade(twin);
    }

    /// The search has a better point. Its twin may have sent it, and then
    /// finds it no better than its own.
    pub(super) fn pass_on(&self, x: &[f64]) {
        let twin = self.twin.lock().unwrap().upgrade();
        if let Some(twin) = twin {
            twin.offer(x.to_vec());
        }
    }

    pub fn start_from(&self, basis: CompactBasis) {
        *self.basis.lock().unwrap() = Some(basis);
    }

    pub(super) fn take_basis(&self) -> Option<CompactBasis> {
        self.basis.lock().unwrap().take()
    }

    /// What has come since the last call.
    pub(super) fn take(&self) -> Option<(Vec<Vec<f64>>, Vec<Cut>)> {
        if !self.waiting.swap(false, Ordering::Acquire) {
            return None;
        }
        Some((
            std::mem::take(&mut self.points.lock().unwrap()),
            std::mem::take(&mut self.cuts.lock().unwrap()),
        ))
    }
}
