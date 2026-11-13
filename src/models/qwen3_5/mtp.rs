//! Qwen learned MTP: shared token I/O, pre-FC norms, FC, one full-attention MoE block.
use hal_api::TensorRef;
use crate::config::{LayerKind, ModelConfig};
use crate::nn::{Model, Head};
use crate::nn::blocks::{AttentionWeights, GatedAttention, MlpModule, MlpWeights, TokenMixer, TransformerLayer, Weight};
use crate::weights::components::{Component, DecoderLayer, FullAttention, Linear, Norm, Placement, SparseMoe, Split};
use crate::weights::{Checkpoint, TensorMeta, WeightLookup, WeightResult, WeightStore, WeightError};
use super::Qwen35;

#[derive(Clone, Copy)]
pub struct MtpFusion<'w> {
    pub embedding_norm: TensorRef<'w>,
    pub hidden_norm: TensorRef<'w>,
    pub fc: Weight<'w>,
}

pub struct MtpModel<'w> {
    pub model: Model<'w>,
    pub config: ModelConfig,
    pub fusion: MtpFusion<'w>,
}

pub struct MtpWeights {
    embedding_norm: Norm,
    hidden_norm: Norm,
    fc: Linear,
    layer: DecoderLayer<FullAttention, SparseMoe>,
    norm: Norm,
}

impl Qwen35 {
    pub fn mtp_weights(&self) -> WeightResult<MtpWeights> {
        if self.extra().mtp_layers != 1 || self.config().quant.is_some() {
            return Err(WeightError("native MTP requires exactly one BF16 MTP layer".into()));
        }
        let d = self.config().decoder;
        let moe = &self.extra().moe;
        let norm = |name: &str| Norm { name: name.into(), dim: d.hidden };
        Ok(MtpWeights {
            embedding_norm: norm("pre_fc_norm_embedding"),
            hidden_norm: norm("pre_fc_norm_hidden"),
            // Replicate this small FC; output is full hidden on every TP rank.
            fc: Linear { name: "fc".into(), out_features: d.hidden, in_features: 2*d.hidden, split: Split::Replicated, quant: None },
            layer: DecoderLayer {
                input_norm: norm("input_layernorm"),
                mixer: FullAttention::new(&d, None),
                post_norm: norm("post_attention_layernorm"),
                ffn: SparseMoe::new(d.hidden, moe.num_experts, moe.experts_per_token,
                    moe.expert_intermediate, Some(moe.shared_expert_intermediate), None),
            },
            norm: norm("norm"),
        })
    }
}

use crate::models::ModelFamily;
impl MtpWeights {
    pub fn list_weights_meta(&self, at: &Placement) -> WeightResult<Vec<TensorMeta>> {
        self.fc.check_weights(at)?;
        self.layer.check_weights(at)?;
        let mut out = self.embedding_norm.list_weights_meta(at, "mtp");
        out.extend(self.hidden_norm.list_weights_meta(at, "mtp"));
        out.extend(self.fc.list_weights_meta(at, "mtp"));
        out.extend(self.layer.list_weights_meta(at, "mtp.layers.0"));
        out.extend(self.norm.list_weights_meta(at, "mtp"));
        Ok(out)
    }
    pub fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.list_weights_meta(at)?;
        self.embedding_norm.load_weights(ckpt, at, "mtp", "mtp", out)?;
        self.hidden_norm.load_weights(ckpt, at, "mtp", "mtp", out)?;
        self.fc.load_weights(ckpt, at, "mtp", "mtp", out)?;
        self.layer.load_weights(ckpt, at, "mtp.layers.0", "mtp.layers.0", out)?;
        self.norm.load_weights(ckpt, at, "mtp", "mtp", out)
    }
    pub fn build<'w>(&self, family: &Qwen35, target: &'w dyn WeightLookup, mtp: &'w dyn WeightLookup) -> WeightResult<MtpModel<'w>> {
        let w = self.layer.lookup_weights(mtp, "mtp.layers.0")?;
        let token = family.weights().lookup_weights(target)?;
        let mut config = family.config().clone();
        config.layers = vec![LayerKind::FullAttention];
        let d = config.decoder;
        let model = Model::new(vec![Box::new(TransformerLayer {
            mixer: Some(TokenMixer::Full(GatedAttention {
                weights: AttentionWeights {
                    input_norm: w.input_norm, qkv_proj: w.mixer.qkv_proj, o_proj: w.mixer.o_proj,
                    q_norm: w.mixer.q_norm, k_norm: w.mixer.k_norm,
                }, cfg: d, attn_index: 0,
            })),
            mlp: MlpModule::new(MlpWeights { norm: w.post_norm, moe: w.ffn },
                d, family.extra().moe.experts_per_token),
        })]).with_head(Head {
            embed: token.embed, lm_head: token.lm_head, norm: self.norm.lookup_weights(mtp, "mtp")?, eps: d.eps,
        });
        Ok(MtpModel { model, config, fusion: MtpFusion {
            embedding_norm: self.embedding_norm.lookup_weights(mtp, "mtp")?,
            hidden_norm: self.hidden_norm.lookup_weights(mtp, "mtp")?,
            fc: self.fc.lookup_weights(mtp, "mtp")?,
        } })
    }
}
