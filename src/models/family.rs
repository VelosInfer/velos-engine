//! Model families and the one place a checkpoint is mapped to one.
//!
//! [`family_for`] reads `config.json`'s `model_type`, hands the document to that
//! family's own parser, and returns the family as a `Box<dyn ModelFamily>` —
//! the concrete type (e.g. [`Qwen35`](super::qwen3_5::Qwen35)) is erased right
//! there. Family-agnostic code only ever sees the trait object and the common
//! [`ModelConfig`]; a family's own config stays inside it and is used by its own
//! methods.
//!
//! Adding a family: a `models/<family>/` module with its config parser and an
//! impl of [`ModelFamily`], plus one arm in [`family_for`].

use std::path::Path;

use super::config::{ConfigError, ConfigResult, Json, ModelConfig};
use super::qwen3_5::Qwen35;

/// One model family, already parsed from its `config.json`.
pub trait ModelFamily: Send + Sync {
    /// The `model_type` it was selected by.
    fn model_type(&self) -> &str;

    /// The common config family-agnostic code reads.
    fn config(&self) -> &ModelConfig;
}

/// Parses a `config.json` document into the family its `model_type` names.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::config::LayerKind;

    #[test]
    fn the_repo_config_selects_qwen35_and_fills_the_common_config() {
        let family = family_from_file(&Path::new(env!("CARGO_MANIFEST_DIR")).join("config.json")).unwrap();
        assert_eq!(family.model_type(), "qwen3_5_moe");
        let c = family.config();
        assert_eq!(c.layers, vec![LayerKind::FullAttention], "config.json is cut down to one full-attention layer");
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
