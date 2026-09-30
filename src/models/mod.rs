//! Per-model **factories**. Each architecture implements [`ModelFactory`],
//! assembling a [`Model`] from the shared block pool
//! ([`crate::nn::blocks`]) — layers may differ from one another. Weight loading
//! (checkpoint → device buffers, a model-specific concern) sits behind
//! [`Weights`].

pub mod tiny;

use crate::nn::blocks::DecoderConfig;
use crate::nn::Model;

/// The sub-layer weight bundles a checkpoint loader fills in. They are defined
/// beside the blocks that consume them ([`crate::nn::blocks`]) and re-exported
/// here so a loader reads one vocabulary — `models` — without tracking which
/// family namespace each bundle lives in.
pub use crate::nn::blocks::{AttentionWeights, MlpWeights};

/// Architecture-level shape config (no data values).
///
/// Only what is genuinely per-model sits here; the knobs every decoder
/// sub-layer shares (hidden width, head counts, `head_dim`, `page_size`, norm
/// `eps`, the rotary schedule, the attention gate flag) live in
/// [`DecoderConfig`], so a factory passes `cfg.decoder` to the blocks rather
/// than re-listing them.
pub struct ModelConfig {
    /// Number of decoder layers.
    pub n_layers: usize,
    /// The knobs every decoder layer's blocks read.
    pub decoder: DecoderConfig,
}

/// One decoder layer's weights: an optional attention sub-layer plus the MLP.
pub struct LayerWeights<'w> {
    /// Attention weights, present on a full-attention layer.
    pub attention: Option<AttentionWeights<'w>>,
    /// MLP weights, present on every layer.
    pub mlp: MlpWeights<'w>,
}

/// A model's weights, one entry per decoder layer in execution order.
///
/// Named per sub-layer rather than pulled from a positional cursor, so a loader
/// cannot silently shift a weight into the wrong slot — the factory reads a
/// field, and a missing or extra entry is a type error.
pub struct Weights<'w> {
    /// One entry per layer, in execution order.
    pub layers: Vec<LayerWeights<'w>>,
}

/// Assembles a model's (possibly heterogeneous) layer stack from config +
/// weights, drawing blocks from [`crate::nn::blocks`]. One impl per architecture.
pub trait ModelFactory {
    /// Architecture name, for selection / logging.
    fn name(&self) -> &str;
    /// Build the model.
    fn build<'w>(&self, cfg: &ModelConfig, weights: &Weights<'w>) -> Model<'w>;
}

/// The engine's **model-selection seam**: the factory for a checkpoint's
/// `model_type` (`config.json`'s `model_type`, or an `architectures[0]` alias).
///
/// This is the one place a new architecture is wired in — add its
/// [`crate::nn::blocks`] family namespace and its factory, then one arm here.
/// `None` means the checkpoint's architecture is not compiled in.
pub fn factory_for(model_type: &str) -> Option<Box<dyn ModelFactory>> {
    match model_type {
        "tiny" => Some(Box::new(tiny::TinyModel)),
        // Reserved: the Qwen3.5 MoE, whose blocks live in `nn::blocks::qwen3`.
        // "qwen3_5_moe" | "Qwen3_5MoeForConditionalGeneration" => Some(Box::new(qwen3::Qwen3Model)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factory_for_resolves_known_architectures() {
        assert_eq!(factory_for("tiny").map(|f| f.name().to_string()).as_deref(), Some("tiny"));
        // Reserved but not yet wired — the Qwen3.5 MoE (blocks live in
        // `nn::blocks::qwen3`); flip this when its factory lands.
        assert!(factory_for("qwen3_5_moe").is_none());
        assert!(factory_for("nope").is_none());
    }
}
