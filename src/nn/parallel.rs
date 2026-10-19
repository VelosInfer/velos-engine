//! Parallelism spec: how a model is sharded across a device group.
//!
//! Applied as **SPMD** — every rank runs the *same* forward; the spec only
//! decides local shard sizes and where collectives are inserted. It must be
//! identical across ranks (so collective call sequences match) and static (not
//! derived from per-rank runtime data), per `docs/architecture.md`.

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
