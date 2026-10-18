//! Qwen3-specific decoder blocks.
//!
//! Named for the family they implement — Qwen3.5's gated full attention
//! (`attn_output_gate`), per-head QK-norm and partial RoPE, its Gated DeltaNet
//! linear attention, and the pre-norm decoder layer that stacks them. The generic pieces they build on
//! ([`QkvPrepare`](super::QkvPrepare), [`MlpModule`](super::MlpModule), the
//! `linear` / `rms_norm` / `residual_add` helpers) stay in the pool.
//!
//! A new architecture adds its own `nn::blocks::<family>` namespace plus a
//! factory entry in [`crate::models`]; nothing here is shared across families
//! by accident.

mod attention;
mod layer;
mod linear_attention;

pub use attention::Qwen3Attention;
pub use layer::{TokenMixer, Qwen3TransformerLayer};
pub use linear_attention::{GatedDeltaNetConfig, GdnWidths, LinearAttentionWeights, Qwen3GatedDeltaNet};
