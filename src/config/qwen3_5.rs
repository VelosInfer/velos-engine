//! Qwen3.5 / Qwen3.6 MoE (`model_type: qwen3_5_moe`) config parsing.
//!
//! The checkpoint is a multimodal wrapper: the language model's settings sit in
//! `text_config`, and FP8 settings in the top-level `quantization_config`.
//! `parse` splits the document into the common [`ModelConfig`] and
//! [`Qwen35Config`], the settings only this family reads.

use hal_api::{dtype::DType, ops::position::RopeParams};

use super::{ConfigError, ConfigResult, DecoderConfig, Json, LayerKind, ModelConfig, QuantConfig};

/// Tokens per KV page. An engine knob rather than a checkpoint fact; fixed
/// here until the engine owns it.
const PAGE_SIZE: u32 = 16;

/// Mixture-of-experts feed-forward settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MoeConfig {
    pub num_experts: usize,
    pub experts_per_token: usize,
    pub expert_intermediate: usize,
    pub shared_expert_intermediate: usize,
}

/// Linear-attention (Gated DeltaNet) layer settings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearAttentionConfig {
    pub conv_kernel: usize,
    pub key_heads: usize,
    pub key_head_dim: usize,
    pub value_heads: usize,
    pub value_head_dim: usize,
}

/// Multimodal rotary embedding layout (`rope_parameters`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MropeConfig {
    /// Rotary lanes per position axis (temporal, height, width).
    pub section: Vec<usize>,
    pub interleaved: bool,
}

/// What only Qwen3.5 code reads: never part of the common config.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Config {
    /// Every `full_attention_interval`-th layer of the original checkpoint is
    /// full attention; the rest are linear attention.
    pub full_attention_interval: usize,
    pub moe: MoeConfig,
    pub linear_attention: Option<LinearAttentionConfig>,
    pub mrope: Option<MropeConfig>,
    /// Multi-token-prediction layers shipped beside the main stack.
    pub mtp_layers: usize,
    pub tie_word_embeddings: bool,
}

/// Text-model settings take precedence over the multimodal wrapper's defaults.
fn activation_dtype(text: &Json<'_>, root: &Json<'_>) -> ConfigResult<Option<DType>> {
    for config in [text, root] {
        for key in ["dtype", "torch_dtype"] {
            if config.has(key) {
                let dtype = match config.string(key)? {
                    "bfloat16" | "bf16" => DType::Bf16,
                    "float16" | "fp16" => DType::F16,
                    "float32" | "fp32" => DType::F32,
                    value => return Err(ConfigError(format!("unsupported activation dtype `{value}` in `{}`", config.field(key)))),
                };
                return Ok(Some(dtype));
            }
        }
    }
    Ok(None)
}

/// Parses the `config.json` document `root` into the common and the family
/// config.
pub(crate) fn parse(root: &Json<'_>) -> ConfigResult<(ModelConfig, Qwen35Config)> {
    let t = root.object("text_config")?;

    let layers = t
        .strings("layer_types")?
        .into_iter()
        .map(|kind| match kind {
            "full_attention" => Ok(LayerKind::FullAttention),
            "linear_attention" => Ok(LayerKind::LinearAttention),
            other => Err(ConfigError(format!("text_config.layer_types: unknown layer type `{other}`"))),
        })
        .collect::<ConfigResult<Vec<_>>>()?;
    let declared = t.uint("num_hidden_layers")?;
    if layers.len() != declared {
        return Err(ConfigError(format!(
            "text_config.layer_types lists {} layers but num_hidden_layers is {declared}",
            layers.len()
        )));
    }

    let head_dim = t.uint("head_dim")?;
    let rope = t.object("rope_parameters")?;
    let rotary_dim = (head_dim as f64 * rope.float("partial_rotary_factor")?).round() as usize;
    if rotary_dim % 2 != 0 || rotary_dim > head_dim {
        return Err(ConfigError(format!("rope: rotary_dim {rotary_dim} must be even and at most head_dim {head_dim}")));
    }
    let decoder = DecoderConfig {
        hidden: t.uint("hidden_size")?,
        qo_heads: t.uint("num_attention_heads")? as u32,
        kv_heads: t.uint("num_key_value_heads")? as u32,
        head_dim: head_dim as u32,
        page_size: PAGE_SIZE,
        eps: t.float("rms_norm_eps")? as f32,
        // NeoX ("rotate-half") layout, as Qwen uses.
        rope: RopeParams { rotary_dim, rope_theta: rope.float("rope_theta")? as f32, rope_scale: 1.0, interleave: false },
        attn_output_gate: t.has("attn_output_gate") && t.boolean("attn_output_gate")?,
    };

    let quant = if root.has("quantization_config") {
        let q = root.object("quantization_config")?;
        match (q.string("quant_method")?, q.uints("weight_block_size")?.as_slice()) {
            ("fp8", &[rows, cols]) if rows == cols => Some(QuantConfig::Fp8Block { block: rows }),
            (method, block) => {
                return Err(ConfigError(format!("quantization `{method}` with block {block:?} is not supported")));
            }
        }
    } else {
        None
    };

    let common = ModelConfig {
        activation_dtype: activation_dtype(&t, root)?,
        layers,
        decoder,
        vocab_size: t.uint("vocab_size")?,
        max_position_embeddings: t.uint("max_position_embeddings")?,
        quant,
    };

    let mrope = if rope.has("mrope_section") {
        Some(MropeConfig {
            section: rope.uints("mrope_section")?,
            interleaved: rope.has("mrope_interleaved") && rope.boolean("mrope_interleaved")?,
        })
    } else {
        None
    };
    let extra = Qwen35Config {
        full_attention_interval: t.uint("full_attention_interval")?,
        moe: MoeConfig {
            num_experts: t.uint("num_experts")?,
            experts_per_token: t.uint("num_experts_per_tok")?,
            expert_intermediate: t.uint("moe_intermediate_size")?,
            shared_expert_intermediate: t.uint("shared_expert_intermediate_size")?,
        },
        linear_attention: if common.layers.contains(&LayerKind::LinearAttention) {
            Some(LinearAttentionConfig {
                conv_kernel: t.uint("linear_conv_kernel_dim")?,
                key_heads: t.uint("linear_num_key_heads")?,
                key_head_dim: t.uint("linear_key_head_dim")?,
                value_heads: t.uint("linear_num_value_heads")?,
                value_head_dim: t.uint("linear_value_head_dim")?,
            })
        } else {
            None
        },
        mrope,
        mtp_layers: if t.has("mtp_num_hidden_layers") { t.uint("mtp_num_hidden_layers")? } else { 0 },
        tie_word_embeddings: root.has("tie_word_embeddings") && root.boolean("tie_word_embeddings")?,
    };
    Ok((common, extra))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_str(text: &str) -> ConfigResult<(ModelConfig, Qwen35Config)> {
        let doc: serde_json::Value = serde_json::from_str(text).unwrap();
        parse(&Json::root(&doc))
    }

    fn repo_config() -> String {
        std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("config.json")).unwrap()
    }

    #[test]
    fn splits_the_repo_config_into_common_and_family_settings() {
        let (c, q) = parse_str(&repo_config()).unwrap();
        assert_eq!(c.activation_dtype, Some(DType::Bf16));
        let d = c.decoder;
        assert_eq!((d.hidden, d.qo_heads, d.kv_heads, d.head_dim), (2048, 16, 2, 256));
        assert!(d.attn_output_gate);
        assert_eq!((d.rope.rotary_dim, d.rope.rope_theta, d.eps), (64, 1e7, 1e-6));
        assert_eq!(c.quant, Some(QuantConfig::Fp8Block { block: 128 }));

        assert_eq!(q.full_attention_interval, 4);
        assert_eq!(q.moe, MoeConfig { num_experts: 256, experts_per_token: 8, expert_intermediate: 512, shared_expert_intermediate: 512 });
        let linear = q.linear_attention.unwrap();
        assert_eq!((linear.key_heads, linear.value_heads, linear.conv_kernel), (16, 32, 4));
        assert_eq!(q.mrope, Some(MropeConfig { section: vec![11, 11, 10], interleaved: true }));
        assert_eq!((q.mtp_layers, q.tie_word_embeddings), (1, false));
    }

    #[test]
    fn text_dtype_takes_precedence_over_the_wrapper_and_legacy_key() {
        let mut doc: serde_json::Value = serde_json::from_str(&repo_config()).unwrap();
        doc["dtype"] = "float32".into();
        doc["text_config"]["torch_dtype"] = "float16".into();
        assert_eq!(parse_str(&doc.to_string()).unwrap().0.activation_dtype, Some(DType::Bf16));
        doc["text_config"].as_object_mut().unwrap().remove("dtype");
        assert_eq!(parse_str(&doc.to_string()).unwrap().0.activation_dtype, Some(DType::F16));
        doc["text_config"].as_object_mut().unwrap().remove("torch_dtype");
        assert_eq!(parse_str(&doc.to_string()).unwrap().0.activation_dtype, Some(DType::F32));
        doc["text_config"]["dtype"] = "int8".into();
        let err = parse_str(&doc.to_string()).unwrap_err();
        assert!(err.0.contains("text_config.dtype") && err.0.contains("int8"), "{err}");
    }

    #[test]
    fn errors_name_the_offending_field() {
        let mut doc: serde_json::Value = serde_json::from_str(&repo_config()).unwrap();
        doc["text_config"]["num_hidden_layers"] = 2.into();
        let err = parse_str(&doc.to_string()).unwrap_err();
        assert!(err.0.contains("num_hidden_layers"), "{err}");

        let mut doc: serde_json::Value = serde_json::from_str(&repo_config()).unwrap();
        doc["text_config"].as_object_mut().unwrap().remove("head_dim");
        assert!(parse_str(&doc.to_string()).unwrap_err().0.contains("missing `text_config.head_dim`"));

        let mut doc: serde_json::Value = serde_json::from_str(&repo_config()).unwrap();
        doc["quantization_config"]["quant_method"] = "awq".into();
        assert!(parse_str(&doc.to_string()).unwrap_err().0.contains("`awq`"));
    }
}
