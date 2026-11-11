//! Qwen3.5 model assembly from resident weights. Linear and full attention
//! run their mixers; the MLP is the sparse MoE ([`MlpModule`]), routed on the device.

use crate::config::{DecoderConfig, qwen3_5::LinearAttentionConfig};
use crate::nn::blocks::{
    AttentionWeights, GatedAttention, GatedDeltaNetConfig, LinearAttentionWeights, MlpModule, MlpWeights,
    Qwen3GatedDeltaNet, TokenMixer, TransformerLayer,
};
use crate::nn::{Head, Model, Module};

use super::weights::{MixerRefs, Qwen35WeightRefs};

/// Assemble every configured layer in checkpoint order.
/// `top_k` is the number of routed experts per token (`num_experts_per_tok`).
pub fn build_model<'w>(
    d: &DecoderConfig,
    linear: &LinearAttentionConfig,
    top_k: usize,
    w: &Qwen35WeightRefs<'w>,
) -> Model<'w> {
    let gdn = GatedDeltaNetConfig {
        hidden: d.hidden,
        key_heads: linear.key_heads,
        key_head_dim: linear.key_head_dim,
        value_heads: linear.value_heads,
        value_head_dim: linear.value_head_dim,
        conv_kernel: linear.conv_kernel,
        eps: d.eps,
    };
    let (mut attn_index, mut state_index) = (0, 0);
    let layers = w
        .layers
        .iter()
        .map(|l| {
            let mixer = match l.mixer {
                MixerRefs::Full(a) => {
                    let mixer = TokenMixer::Full(GatedAttention {
                        weights: AttentionWeights {
                            input_norm: l.input_norm,
                            qkv_proj: a.qkv_proj,
                            o_proj: a.o_proj,
                            q_norm: a.q_norm,
                            k_norm: a.k_norm,
                        },
                        cfg: *d,
                        attn_index,
                    });
                    attn_index += 1;
                    mixer
                }
                MixerRefs::Linear(a) => {
                    let mixer = TokenMixer::Linear(Qwen3GatedDeltaNet {
                        weights: LinearAttentionWeights {
                            input_norm: l.input_norm,
                            in_proj_qkvz: a.in_proj_qkvz,
                            in_proj_ba: a.in_proj_ba,
                            conv1d: a.conv1d,
                            a_log: a.a_log,
                            dt_bias: a.dt_bias,
                            norm: a.norm,
                            out_proj: a.out_proj,
                        },
                        cfg: gdn,
                        state_index,
                    });
                    state_index += 1;
                    mixer
                }
            };
            Box::new(TransformerLayer {
                mixer: Some(mixer),
                mlp: MlpModule { weights: MlpWeights { norm: l.post_norm, moe: l.ffn }, cfg: *d, top_k },
            }) as Box<dyn Module + 'w>
        })
        .collect();
    Model::new(layers).with_head(Head { embed: w.embed, norm: w.norm, lm_head: w.lm_head, eps: d.eps })
}

/// Single full-attention fixture for activation-sizing tests.
#[cfg(test)]
pub(crate) fn layer<'w>(
    d: &DecoderConfig,
    attention: Option<AttentionWeights<'w>>,
    mlp: MlpWeights<'w>,
) -> Box<dyn Module + 'w> {
    Box::new(TransformerLayer {
        mixer: attention.map(|weights| TokenMixer::Full(GatedAttention { weights, cfg: *d, attn_index: 0 })),
        mlp: MlpModule { weights: mlp, cfg: *d, top_k: 1 },
    })
}
