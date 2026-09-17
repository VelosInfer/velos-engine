//! The `Module` abstraction — a **sub-block**: a group of ops sharing the
//! uniform `hidden_states -> hidden_states` interface (an attention block, an
//! MLP block, an MoE block). A module holds its ops (+ weights) and parallel
//! spec, threads the hidden stream through them **imperatively**, inserts comm
//! inline per degree, and adds its own residual in code.
//!
//! A module is **not** a full transformer layer — one "层" is *composed from*
//! modules; see [`crate::layer::DecoderLayer`].
//!
//! Reuse vs rewrite: same mode / different degree reuses one impl (tp1/tp2/tp4);
//! switching mode is a different `forward` ([`MoeModule`] vs the TP blocks).

use crate::op::{Attention, Axis, CommOp, Ctx, ExpertFfn, Gemm, Op, Tensor, residual_add};

/// Per-block parallel policy, fixed at construction. Degree lives here.
#[derive(Clone, Copy, Debug)]
pub struct ParallelSpec {
    /// Tensor-parallel degree (1 = no TP; comm degenerates to nothing).
    pub tp: usize,
    /// Expert-parallel degree (1 = no EP).
    pub ep: usize,
}

impl ParallelSpec {
    /// A spec with the given TP and EP degrees.
    pub fn new(tp: usize, ep: usize) -> Self {
        Self { tp, ep }
    }
}

/// A composable sub-block with an imperative `forward`.
pub trait Module {
    /// Module name (for inspection).
    fn name(&self) -> &str;
    /// Thread the hidden stream through this block (comm + residual included).
    fn forward(&self, h: Tensor, ctx: &Ctx) -> Tensor;
}

/// Attention sub-block with tensor parallelism + residual. Built for a fixed
/// spec; tp=1 simply skips the all-reduce.
pub struct AttentionModule {
    qkv: Gemm,
    out: Gemm,
    spec: ParallelSpec,
}
impl AttentionModule {
    /// Build an attention block for the given parallel spec.
    pub fn new(spec: ParallelSpec) -> Self {
        Self { qkv: Gemm::new("qkv_proj"), out: Gemm::new("out_proj"), spec }
    }
}
impl Module for AttentionModule {
    fn name(&self) -> &str {
        "attention"
    }
    fn forward(&self, x: Tensor, ctx: &Ctx) -> Tensor {
        let h = self.qkv.forward(x.clone(), ctx); // column-parallel
        let h = Attention.forward(h, ctx);
        let mut h = self.out.forward(h, ctx); // row-parallel -> Partial
        if self.spec.tp > 1 {
            h = CommOp::AllReduce(Axis::Tp).forward(h, ctx); // TP epilogue
        }
        residual_add(h, x, ctx) // residual as code
    }
}

/// Dense MLP sub-block with tensor parallelism + residual.
pub struct MlpModule {
    gate_up: Gemm,
    down: Gemm,
    spec: ParallelSpec,
}
impl MlpModule {
    /// Build a dense MLP block for the given parallel spec.
    pub fn new(spec: ParallelSpec) -> Self {
        Self { gate_up: Gemm::new("gate_up_proj"), down: Gemm::new("down_proj"), spec }
    }
}
impl Module for MlpModule {
    fn name(&self) -> &str {
        "mlp"
    }
    fn forward(&self, x: Tensor, ctx: &Ctx) -> Tensor {
        let h = self.gate_up.forward(x.clone(), ctx);
        let mut h = self.down.forward(h, ctx);
        if self.spec.tp > 1 {
            h = CommOp::AllReduce(Axis::Tp).forward(h, ctx);
        }
        residual_add(h, x, ctx)
    }
}

/// MoE sub-block with expert parallelism + residual — a *different* forward than
/// the TP blocks: router -> all-to-all dispatch -> experts -> all-to-all combine.
pub struct MoeModule {
    router: Gemm,
    spec: ParallelSpec,
}
impl MoeModule {
    /// Build an MoE block for the given parallel spec.
    pub fn new(spec: ParallelSpec) -> Self {
        Self { router: Gemm::new("router"), spec }
    }
}
impl Module for MoeModule {
    fn name(&self) -> &str {
        "moe"
    }
    fn forward(&self, x: Tensor, ctx: &Ctx) -> Tensor {
        let mut h = self.router.forward(x.clone(), ctx);
        if self.spec.ep > 1 {
            h = CommOp::AllToAll(Axis::Ep).forward(h, ctx); // dispatch
        }
        h = ExpertFfn.forward(h, ctx);
        if self.spec.ep > 1 {
            h = CommOp::AllToAll(Axis::Ep).forward(h, ctx); // combine
        }
        residual_add(h, x, ctx)
    }
}
