//! Qwen3.5 model assembly: the looked-up weights ([`Qwen35WeightRefs`]) turned
//! into a [`Model`] built from the shared block pool.
//!
//! **Provisional.** There is only the one decoder layer block,
//! [`TransformerLayer`] (full attention + a norm-only MLP stand-in), so:
//! - a full-attention layer runs the real attention, then the stand-in MLP on
//!   `post_attention_layernorm` in place of the sparse MoE;
//! - a linear-attention (Gated DeltaNet) layer has no mixer yet — it runs the
//!   stand-in MLP only.
//!
//! The embedding, final norm and head are looked up (so the check covers them)
//! but not run. Each of these becomes its real block once the GDN and MoE
//! blocks land; the weights they need are already in [`Qwen35WeightRefs`].

use crate::config::DecoderConfig;
use crate::nn::blocks::{AttentionWeights, GatedAttention, MlpModule, MlpWeights, TokenMixer, TransformerLayer};
use crate::nn::{Model, Module};

use super::weights::{MixerRefs, Qwen35WeightRefs};

/// The model, one block per layer in execution order.
pub fn build_model<'w>(d: &DecoderConfig, w: &Qwen35WeightRefs<'w>) -> Model<'w> {
    let layers = w
        .layers
        .iter()
        .map(|l| {
            let attention = match l.mixer {
                MixerRefs::Full(a) => Some(AttentionWeights {
                    input_norm: l.input_norm,
                    qkv_proj: a.qkv_proj,
                    o_proj: a.o_proj,
                    q_norm: a.q_norm,
                    k_norm: a.k_norm,
                }),
                // TODO: the Gated DeltaNet block.
                MixerRefs::Linear(_) => None,
            };
            // TODO: the sparse MoE block, on `l.ffn`.
            layer(d, attention, MlpWeights { norm: l.post_norm })
        })
        .collect();
    Model::new(layers)
}

/// One decoder layer from its block weights: attention when present, then
/// the MLP.
pub(crate) fn layer<'w>(d: &DecoderConfig, attention: Option<AttentionWeights<'w>>, mlp: MlpWeights<'w>) -> Box<dyn Module + 'w> {
    Box::new(TransformerLayer {
        mixer: attention.map(|weights| TokenMixer::Full(GatedAttention { weights, cfg: *d })),
        mlp: MlpModule { weights: mlp, cfg: *d },
    })
}
