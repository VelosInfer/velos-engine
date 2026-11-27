//! Parallelism spec: how a model is sharded across a device group.
//!
//! Applied as **SPMD** — every rank runs the *same* forward; the spec only
//! decides local shard sizes and where collectives are inserted. It must be
//! identical across ranks (so collective call sequences match) and static (not
//! derived from per-rank runtime data), per `docs/architecture.md`.

use std::sync::Arc;

use hal_api::ops::collective::Communicator;

/// Degrees of tensor / expert parallelism. `1` means "not parallel on that axis".
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ParallelSpec {
    /// Tensor-parallel degree.
    pub tp: u32,
    /// Expert-parallel degree.
    pub ep: u32,
}

impl ParallelSpec {
    /// Single card: no parallelism.
    pub const fn single() -> Self {
        Self { tp: 1, ep: 1 }
    }

    /// Tensor-parallel only.
    pub const fn tp(tp: u32) -> Self {
        Self { tp, ep: 1 }
    }

    /// This rank's local share of a global count, split across the tp group.
    /// Panics if `total` is not divisible by `tp` (a static config error).
    pub fn shard(&self, total: usize) -> usize {
        let tp = self.tp.max(1) as usize;
        assert!(total % tp == 0, "cannot shard {total} across tp={tp}");
        total / tp
    }
}

/// Where this rank sits in the parallel group, and so what it loads and runs: the
/// degrees of every axis (the same [`ParallelSpec`] the forward runs under,
/// identical on all ranks) and this rank's index along each.
///
/// One value serves every consumer of a rank's share. A weight component reads
/// only the axes that split its weights (projections `tp`, routed experts `ep`,
/// and `tp` inside an expert); the model is built from it; the runner of the rank
/// runs under it. An axis that only splits activations (data, context, sequence
/// parallel) is ignored by the components. Adding an axis adds a field, not a
/// parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Placement {
    pub spec: ParallelSpec,
    /// Index in the tensor-parallel group, `0..spec.tp`.
    pub tp_rank: usize,
    /// Index in the expert-parallel group, `0..spec.ep`.
    pub ep_rank: usize,
}

/// A rank's communicators for the data plane (the collectives a module issues
/// inside a step), one per parallel axis that has a group. An axis with degree 1
/// has none. Distinct from the control plane (the schedulers' agreement on what
/// each step runs), which never goes through a communicator.
///
/// Axes are added as they are implemented; a module takes the group of the axis
/// that splits its work.
#[derive(Clone, Default)]
pub struct Groups {
    /// The tensor-parallel group, whose collectives the row-parallel projections,
    /// the vocabulary-parallel embedding and the `lm_head` gather run over.
    pub tp: Option<Arc<dyn Communicator>>,
}

impl Groups {
    /// The borrowed form modules read through [`Ctx`](super::Ctx).
    pub fn refs(&self) -> GroupRefs<'_> {
        GroupRefs { tp: self.tp.as_deref() }
    }
}

/// [`Groups`] as a module sees them: borrowed, `Copy`, and `Default` for a single
/// card.
#[derive(Clone, Copy, Default)]
pub struct GroupRefs<'c> {
    /// See [`Groups::tp`]. Present whenever the layout's `tp > 1`.
    pub tp: Option<&'c dyn Communicator>,
}
