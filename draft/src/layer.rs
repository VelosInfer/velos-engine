//! The `DecoderLayer` abstraction — one full transformer layer, *composed from*
//! sub-[`Module`]s (an attention block + an FFN/MoE block). This is what people
//! call "一层": not a single group of ops, but a composition of modules.
//!
//! Everything runs **imperatively**: [`DecoderLayer::forward`] threads the
//! hidden stream through its modules, and [`run`] threads it through a whole
//! stack of layers (the full model forward). No graph IR — the fixed,
//! straight-line transformer structure doesn't need one; a static replay, if
//! wanted, is the HAL's job (CUDA-graph capture).

use crate::module::{AttentionModule, MlpModule, Module, MoeModule, ParallelSpec};
use crate::op::{Ctx, Tensor};

/// One transformer decoder layer = an ordered list of sub-modules.
pub struct DecoderLayer {
    modules: Vec<Box<dyn Module>>,
}

impl DecoderLayer {
    /// A dense layer: attention + MLP (both tensor-parallel).
    pub fn dense(spec: ParallelSpec) -> Self {
        Self { modules: vec![Box::new(AttentionModule::new(spec)), Box::new(MlpModule::new(spec))] }
    }

    /// An MoE layer: attention (TP) + MoE (experts EP).
    pub fn moe(spec: ParallelSpec) -> Self {
        Self { modules: vec![Box::new(AttentionModule::new(spec)), Box::new(MoeModule::new(spec))] }
    }

    /// Thread the hidden stream through this layer's modules.
    pub fn forward(&self, mut h: Tensor, ctx: &Ctx) -> Tensor {
        for m in &self.modules {
            h = m.forward(h, ctx);
        }
        h
    }
}

/// Run the full stack: thread hidden states through every decoder layer.
pub fn run(layers: &[DecoderLayer], mut h: Tensor, ctx: &Ctx) -> Tensor {
    for l in layers {
        h = l.forward(h, ctx);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_layer_tp4_ep2_runs_comm_and_residual() {
        let ctx = Ctx::new();
        let out = run(&[DecoderLayer::moe(ParallelSpec::new(4, 2))], Tensor::new(vec![2, 16]), &ctx);
        assert_eq!(out.shape, vec![2, 16]); // hidden shape preserved

        let t = ctx.trace();
        assert!(t.iter().any(|s| s.as_str() == "all_reduce")); // attention TP epilogue
        assert_eq!(t.iter().filter(|s| s.as_str() == "all_to_all").count(), 2); // EP dispatch+combine
        assert_eq!(t.iter().filter(|s| s.as_str() == "add").count(), 2); // one residual per module
    }

    #[test]
    fn dense_layer_tp1_has_no_comm() {
        let ctx = Ctx::new();
        run(&[DecoderLayer::dense(ParallelSpec::new(1, 1))], Tensor::new(vec![2, 16]), &ctx);

        let t = ctx.trace();
        assert!(!t.iter().any(|s| s.as_str() == "all_reduce"));
        assert!(!t.iter().any(|s| s.as_str() == "all_to_all"));
    }
}
