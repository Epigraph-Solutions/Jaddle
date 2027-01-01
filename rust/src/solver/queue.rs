//! The open nodes, in the orders they are taken in.

use std::collections::{BTreeMap, BTreeSet};

use crate::simplex::boxes::Bounds;
use crate::simplex::dual::CompactBasis;
use crate::simplex::plunge::BranchInfo;

/// A float with an order.
#[derive(Clone, Copy, PartialEq)]
pub struct Key(pub f64);

impl Eq for Key {}

impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Key {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// A region of the root box still to be searched.
pub struct Node {
    /// Its box's changes against the root box: columns and bounds.
    pub columns: Vec<i32>,
    pub lower: Bounds,
    pub upper: Bounds,
    /// What it is pruned on, and the part of that which is rigorous.
    pub bound: f64,
    pub proven: f64,
    pub estimate: f64,
    pub depth: usize,
    pub branch: Option<BranchInfo>,
    /// Its parent's basis, over the rows of `epoch`.
    pub basis: Option<CompactBasis>,
    pub epoch: usize,
    /// LPs of it that failed.
    pub failures: usize,
}

impl Node {
    pub fn root() -> Self {
        Node {
            columns: Vec::new(),
            lower: Bounds::Narrow(Vec::new()),
            upper: Bounds::Narrow(Vec::new()),
            bound: f64::NEG_INFINITY,
            proven: f64::NEG_INFINITY,
            estimate: f64::NEG_INFINITY,
            depth: 0,
            branch: None,
            basis: None,
            epoch: 0,
            failures: 0,
        }
    }

    fn by_bound(&self, id: u64) -> (Key, Key, i64, u64) {
        (Key(self.bound), Key(self.estimate), -(self.depth as i64), id)
    }

    fn by_estimate(&self, id: u64) -> (Key, u64) {
        (Key(self.estimate.max(self.bound)), id)
    }
}

/// How `take` picks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Order {
    /// The last one filed.
    Newest,
    Bound,
    Estimate,
}

#[derive(Default)]
pub struct Queue {
    nodes: BTreeMap<u64, Node>,
    bounds: BTreeSet<(Key, Key, i64, u64)>,
    estimates: BTreeSet<(Key, u64)>,
    next: u64,
    /// Bytes its nodes' bases hold.
    basis_bytes: usize,
}

impl Queue {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn push(&mut self, node: Node) {
        let id = self.next;
        self.next += 1;
        self.basis_bytes += node.basis.as_ref().map_or(0, CompactBasis::nbytes);
        self.bounds.insert(node.by_bound(id));
        self.estimates.insert(node.by_estimate(id));
        self.nodes.insert(id, node);
    }

    fn remove(&mut self, id: u64) -> Node {
        let node = self.nodes.remove(&id).expect("an open node");
        self.bounds.remove(&node.by_bound(id));
        self.estimates.remove(&node.by_estimate(id));
        self.basis_bytes -= node.basis.as_ref().map_or(0, CompactBasis::nbytes);
        node
    }

    pub fn take(&mut self, order: Order) -> Option<Node> {
        let id = match order {
            Order::Newest => *self.nodes.last_key_value()?.0,
            Order::Bound => self.bounds.first()?.3,
            Order::Estimate => self.estimates.first()?.1,
        };
        Some(self.remove(id))
    }

    /// A node whose bound has reached `cutoff`, if any.
    pub fn take_pruned(&mut self, cutoff: f64) -> Option<Node> {
        let &(Key(bound), _, _, id) = self.bounds.last()?;
        (bound >= cutoff).then(|| self.remove(id))
    }

    /// The lowest bound (infinity when empty).
    pub fn bound(&self) -> f64 {
        self.bounds.first().map_or(f64::INFINITY, |k| k.0.0)
    }

    /// The lowest rigorous bound: a scan.
    pub fn proven(&self) -> f64 {
        self.nodes.values().map(|node| node.proven).fold(f64::INFINITY, f64::min)
    }

    /// Drops bases, those of the nodes taken last first, once they hold more
    /// than `limit` bytes: down to three quarters of it.
    pub fn trim(&mut self, limit: usize) {
        if self.basis_bytes <= limit {
            return;
        }
        for &(_, _, _, id) in self.bounds.iter().rev() {
            if self.basis_bytes <= limit / 4 * 3 {
                return;
            }
            let node = self.nodes.get_mut(&id).expect("an open node");
            if let Some(basis) = node.basis.take() {
                self.basis_bytes -= basis.nbytes();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodes_leave_in_the_order_asked_for() {
        let mut queue = Queue::default();
        for (bound, estimate) in [(3.0, 3.5), (1.0, 9.0), (2.0, 2.0), (5.0, 5.0)] {
            queue.push(Node { bound, proven: bound - 1.0, estimate, ..Node::root() });
        }
        assert_eq!((queue.bound(), queue.proven()), (1.0, 0.0));
        assert_eq!(queue.take_pruned(5.0).unwrap().bound, 5.0);
        assert!(queue.take_pruned(5.0).is_none());
        assert_eq!(queue.take(Order::Estimate).unwrap().bound, 2.0);
        assert_eq!(queue.take(Order::Newest).unwrap().bound, 1.0);
        assert_eq!(queue.take(Order::Bound).unwrap().bound, 3.0);
        assert!(queue.take(Order::Bound).is_none() && queue.is_empty());
        assert_eq!(queue.basis_bytes, 0);
    }

    #[test]
    fn trimming_keeps_the_nodes() {
        let mut queue = Queue::default();
        for bound in 0..8 {
            let basis = CompactBasis {
                col_status: vec![0; 100],
                row_status: Vec::new(),
                weights: None,
                cuts: None,
            };
            queue.push(Node { bound: bound as f64, basis: Some(basis), ..Node::root() });
        }
        queue.trim(400);
        assert_eq!((queue.len(), queue.basis_bytes), (8, 300));
        assert!(queue.take(Order::Bound).unwrap().basis.is_some());
        assert!(queue.take(Order::Newest).unwrap().basis.is_none());
    }
}
