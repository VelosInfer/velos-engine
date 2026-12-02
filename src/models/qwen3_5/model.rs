//! Qwen3.5 model assembly from resident weights. Linear and full attention
//! run their mixers; the MLP is the sparse MoE ([`MlpModule`](crate::nn::blocks::MlpModule)), routed on the device.

use std::sync::Arc;

use hal_api::dtype::DType;

use crate::config::{ModelConfig, qwen3_5::Qwen35Config};
use crate::kv_cache::{AppendCacheSpec, CacheSpec, PartSpec, PoolId, RollingCacheSpec};
use crate::nn::blocks::{
    AttentionWeights, GatedAttention, GatedDeltaNetConfig, LinearAttentionWeights, MlpWeights,
    Qwen3GatedDeltaNet, TokenMixer, TransformerLayer,
};
use crate::nn::{InstanceConfig, Model, Module, Placement, PostProcess};
use crate::weights::{WeightError, WeightResult};

use super::kv_binding::Qwen35CacheBinder;
use super::weights::{MixerRefs, Qwen35WeightRefs};

/// Assemble every configured layer in checkpoint order.
pub fn build_model<'w>(
    config: &ModelConfig,
    qwen: &Qwen35Config,
    w: &Qwen35WeightRefs<'w>,
    at: Placement,
) -> WeightResult<Model<'w>> {
    let embed_dtype = w.embed.desc.dtype;
    let act = config.activation_dtype.unwrap_or(embed_dtype);
    if act != embed_dtype {
        return Err(WeightError(format!(
            "configured activation dtype {act:?} disagrees with embed_tokens.weight dtype {embed_dtype:?}"
        )));
    }
    let d = &config.decoder;
    let gdn = qwen.linear_attention.as_ref().map(|linear| GatedDeltaNetConfig {
        hidden: d.hidden,
        key_heads: linear.key_heads,
        key_head_dim: linear.key_head_dim,
        value_heads: linear.value_heads,
        value_head_dim: linear.value_head_dim,
        conv_kernel: linear.conv_kernel,
        eps: d.eps,
    });
    let (mut attn_index, mut state_index) = (0, 0);
    let mut layers: Vec<Box<dyn Module + 'w>> = Vec::with_capacity(w.layers.len());
    for l in &w.layers {
        let mixer = match l.mixer {
            MixerRefs::Full(a) => {
                let mixer = TokenMixer::Full(GatedAttention::new(
                    AttentionWeights {
                        input_norm: l.input_norm,
                        qkv_proj: a.qkv_proj,
                        o_proj: a.o_proj,
                        q_norm: a.q_norm,
                        k_norm: a.k_norm,
                    },
                    *d,
                    attn_index,
                ));
                attn_index += 1;
                mixer
            }
            MixerRefs::Linear(a) => {
                let gdn = gdn.ok_or_else(|| WeightError("GDN weights require linear_attention config".into()))?;
                let mixer = TokenMixer::Linear(Qwen3GatedDeltaNet::new(
                    LinearAttentionWeights {
                        input_norm: l.input_norm,
                        in_proj_qkvz: a.in_proj_qkvz,
                        in_proj_ba: a.in_proj_ba,
                        conv1d: a.conv1d,
                        a_log: a.a_log,
                        dt_bias: a.dt_bias,
                        norm: a.norm,
                        out_proj: a.out_proj,
                    },
                    gdn,
                    state_index,
                ));
                state_index += 1;
                mixer
            }
        };
        layers.push(Box::new(TransformerLayer::new(
            Some(mixer), MlpWeights { norm: l.post_norm, moe: l.ffn }, *d, qwen.moe.experts_per_token,
        )));
    }
    let mut pools: Vec<Arc<dyn CacheSpec>> = Vec::new();
    let attention_pool = if attn_index > 0 {
        let kv = PartSpec { shape: vec![at.spec.shard(d.kv_heads as usize), d.head_dim as usize], dtype: act };
        let storage = AppendCacheSpec::new(1, d.page_size as usize, attn_index, vec![kv.clone(), kv]);
        let id = PoolId(pools.len());
        pools.push(Arc::new(storage));
        Some(id)
    } else { None };
    let state_pool = if let Some(gdn) = gdn.filter(|_| state_index > 0) {
        if gdn.conv_kernel < 2 {
            return Err(WeightError("GDN state needs linear_conv_kernel_dim >= 2".into()));
        }
        let widths = gdn.widths(at.spec);
        let parts = vec![
            PartSpec { shape: vec![widths.conv_dim, gdn.conv_kernel - 1], dtype: act },
            PartSpec { shape: vec![widths.value_heads, gdn.value_head_dim, gdn.key_head_dim], dtype: DType::F32 },
        ];
        let storage = RollingCacheSpec::new(1, 1, state_index, parts, 0);
        let id = PoolId(pools.len());
        pools.push(Arc::new(storage));
        Some(id)
    } else { None };
    let post = PostProcess { norm: w.norm, lm_head: w.lm_head, eps: d.eps };
    let config = InstanceConfig { decoder: *d, placement: at, act };
    let binder = Qwen35CacheBinder {
        attention: attention_pool.into_iter().flat_map(|pool| (0..attn_index).map(move |layer| (pool, layer))).collect(),
        state: state_pool.map(|pool| (pool, state_index)),
    };
    Ok(Model::new(w.embed, layers, post, config, pools, binder.step_spec(), binder))
}

/// Single full-attention fixture for activation-sizing tests.
#[cfg(test)]
pub(crate) fn layer<'w>(
    d: &crate::config::DecoderConfig,
    attention: Option<AttentionWeights<'w>>,
    mlp: MlpWeights<'w>,
) -> Box<dyn Module + 'w> {
    let mixer = attention.map(|weights| TokenMixer::Full(GatedAttention::new(weights, *d, 0)));
    Box::new(TransformerLayer::new(mixer, mlp, *d, 1))
}
