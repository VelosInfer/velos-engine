//! Per-model **factories**. Each architecture implements [`ModelFactory`],
//! assembling a [`Model`](crate::nn::Model) from the shared block pool
//! ([`crate::nn::blocks`]) — layers may differ from one another. Weight loading
//! (checkpoint → device buffers, a model-specific concern) sits behind
//! [`Weights`].

pub mod tiny;

use hal_api::tensor::TensorRef;

use crate::nn::Model;

/// Architecture-level shape config (no data values).
pub struct ModelConfig {
    /// Number of decoder layers.
    pub n_layers: usize,
    /// Hidden width.
    pub hidden: usize,
    /// Query/output attention heads.
    pub qo_heads: u32,
    /// Key/value heads.
    pub kv_heads: u32,
    /// Per-head dimension.
    pub head_dim: u32,
    /// Tokens per KV page.
    pub page_size: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

/// Pre-norm weight handles the factory wires into modules, in the order the
/// factory consumes them. A real loader fills this from a checkpoint; role
/// naming / layout is model-specific and lives behind here.
pub struct Weights<'w> {
    /// Pre-norm weights, consumed left-to-right as the factory builds blocks.
    pub norm: Vec<TensorRef<'w>>,
}

/// Assembles a model's (possibly heterogeneous) layer stack from config +
/// weights, drawing blocks from [`crate::nn::blocks`]. One impl per architecture.
pub trait ModelFactory {
    /// Architecture name, for selection / logging.
    fn name(&self) -> &str;
    /// Build the model.
    fn build<'w>(&self, cfg: &ModelConfig, weights: &Weights<'w>) -> Model<'w>;
}
