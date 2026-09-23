//! The one engine-side abstraction: a composable [`Module`], plus the side
//! [`Ctx`] threaded to each. Module bodies call `hal_api::Executor` directly —
//! there is no per-op wrapper layer.

use hal_api::error::Result;
use hal_api::ops::collective::Communicator;
use hal_api::Executor;

use crate::tensor_mem::{Frame, Tensor};

use super::ParallelSpec;

/// Side context threaded to every module. The executor plus the SPMD parallel
/// layout this rank runs under (identical across ranks). mask / positions / KV
/// metadata join it as ops need them.
pub struct Ctx<'c> {
    /// The per-stream op surface every module issues through.
    pub exec: &'c Executor,
    /// Tensor/expert parallel layout — drives local shard sizes and where
    /// collectives are inserted.
    pub spec: ParallelSpec,
    /// TP-group communicator, threaded into row-parallel all-reduces. Present
    /// whenever `spec.tp > 1`; `None` on a single card (no collective is issued).
    pub comm: Option<&'c dyn Communicator>,
}

/// A composable sub-block (attention / MLP / MoE / …). One imperative `forward`
/// that allocates outputs from `frame` and issues kernels via `ctx.exec`.
/// Object-safe (only lifetime-generic), so pools and layers hold `Box<dyn Module>`.
pub trait Module {
    /// Threads one hidden tensor in, one out.
    fn forward<'f, 'a>(
        &self,
        h: Tensor<'f>,
        frame: &'f Frame<'a>,
        ctx: &Ctx<'_>,
    ) -> Result<Tensor<'f>>;

    /// Name, for tracing / inspection.
    fn name(&self) -> &str;
}
