//! Per-model code, one folder per family:
//!
//! - [`family`] — the [`ModelFamily`] trait: a parsed `config.json`, and the
//!   model's weight layout and loading, built from the shared weight
//!   components ([`crate::weights::components`]);
//! - one module per family (`qwen3_5/`, …) holding its family object and how
//!   it assembles its weights from those components;
//! - **factories** ([`ModelFactory`]) that assemble a [`Model`] from the shared
//!   block pool ([`crate::nn::blocks`]) — [`tiny`] is the worked example;
//! - the two **selection seams**, the only code that names concrete families:
//!   [`family_for`] (`model_type` → family) and [`factory_for`] (→ factory).
//!
//! Adding a family: its config parser in `config/<family>.rs`, a
//! `models/<family>/` module with an impl of [`ModelFamily`], plus one arm in
//! [`family_for`].

pub mod family;
pub mod qwen3_5;
pub mod tiny;

pub use family::ModelFamily;

use std::path::Path;

use crate::config::{ConfigError, ConfigResult, Json, ModelConfig};
use crate::nn::Model;
use qwen3_5::Qwen35;

/// Parses a `config.json` document into the family its `model_type` names,
/// erasing the concrete type right here.
pub fn family_for(config_json: &str) -> ConfigResult<Box<dyn ModelFamily>> {
    let doc: serde_json::Value = serde_json::from_str(config_json).map_err(|e| ConfigError(format!("not valid JSON: {e}")))?;
    let root = Json::root(&doc);
    match root.string("model_type")? {
        Qwen35::MODEL_TYPE => Ok(Box::new(Qwen35::parse(&root)?)),
        other => Err(ConfigError(format!("model_type `{other}` is not supported"))),
    }
}

/// [`family_for`] on a file.
pub fn family_from_file(path: &Path) -> ConfigResult<Box<dyn ModelFamily>> {
    let text = std::fs::read_to_string(path).map_err(|e| ConfigError(format!("{}: {e}", path.display())))?;
    family_for(&text)
}

/// The sub-layer weight bundles a checkpoint loader fills in. They are defined
/// beside the blocks that consume them ([`crate::nn::blocks`]) and re-exported
/// here so a loader reads one vocabulary — `models` — without tracking which
/// family namespace each bundle lives in.
pub use crate::nn::blocks::{AttentionWeights, MlpWeights};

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
    use crate::config::LayerKind;

    #[test]
    fn factory_for_resolves_known_architectures() {
        assert_eq!(factory_for("tiny").map(|f| f.name().to_string()).as_deref(), Some("tiny"));
        // Reserved but not yet wired — the Qwen3.5 MoE (blocks live in
        // `nn::blocks::qwen3`); flip this when its factory lands.
        assert!(factory_for("qwen3_5_moe").is_none());
        assert!(factory_for("nope").is_none());
    }

    #[test]
    fn the_repo_config_selects_qwen35_and_fills_the_common_config() {
        let family = family_from_file(&Path::new(env!("CARGO_MANIFEST_DIR")).join("config.json")).unwrap();
        assert_eq!(family.model_type(), "qwen3_5_moe");
        let c = family.config();
        use LayerKind::{FullAttention as F, LinearAttention as L};
        assert_eq!(c.layers, vec![L, L, L, F], "config.json is cut down to the first four layers");
        assert_eq!((c.decoder.hidden, c.decoder.qo_heads, c.decoder.kv_heads, c.decoder.head_dim), (2048, 16, 2, 256));
        assert_eq!((c.vocab_size, c.max_position_embeddings), (248320, 262144));
    }

    #[test]
    fn unknown_or_missing_model_types_are_rejected() {
        let err = family_for(r#"{"model_type": "llama"}"#).err().unwrap();
        assert!(err.0.contains("`llama` is not supported"), "{err}");
        assert!(family_for("{}").err().unwrap().0.contains("missing `model_type`"));
        assert!(family_for("not json").is_err());
    }
}
