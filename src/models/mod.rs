//! Per-model code, one folder per family:
//!
//! - [`family`] — the [`ModelFamily`] trait: a parsed `config.json`, the
//!   model's weights-meta listing and loading, built from the shared weight
//!   components ([`crate::weights::components`]), and the model built from
//!   the shared block pool ([`crate::nn::blocks`]);
//! - one module per family (`qwen3_5/`, …) holding its family object, how it
//!   assembles its weights from those components, and how it assembles its
//!   model from those blocks;
//! - the **selection seam**, the only code that names concrete families:
//!   [`family_for`] (`model_type` → family).
//!
//! Adding a family: its config parser in `config/<family>.rs`, a
//! `models/<family>/` module with an impl of [`ModelFamily`], plus one arm in
//! [`family_for`].

pub mod family;
pub mod qwen3_5;

pub use family::ModelFamily;

use std::path::Path;

use crate::config::{ConfigError, ConfigResult, Json};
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LayerKind;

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
