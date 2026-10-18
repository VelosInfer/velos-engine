//! The **common** model config: what family-agnostic code (KV cache, scheduler,
//! sizing, parallel checks, the block pool) reads, whichever model is loaded.
//!
//! Each family parses its own `config.json` (see [`super::family`]) and fills
//! this in; what only one family needs stays in that family's own config and
//! never comes through here. A field belongs here only when family-agnostic
//! code reads it — add fields as such readers appear.

use std::fmt;

use crate::nn::blocks::qwen3::GatedDeltaNetConfig;
use crate::nn::blocks::DecoderConfig;

/// What kind of token mixer a decoder layer uses — decides, e.g., whether the
/// layer owns paged KV cache (full attention) or a recurrent state (linear).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    FullAttention,
    LinearAttention,
}

/// Block-scale weight quantization of the checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantConfig {
    /// FP8 E4M3 weights with one scale per `block` x `block` tile.
    Fp8Block { block: usize },
}

/// Architecture-level shape config (no data values).
#[derive(Debug, Clone)]
pub struct ModelConfig {
    /// Kind of each decoder layer, in execution order.
    pub layers: Vec<LayerKind>,
    /// The knobs every decoder layer's blocks read.
    pub decoder: DecoderConfig,
    /// The Gated DeltaNet knobs; `Some` iff any layer is `LinearAttention`.
    pub linear: Option<GatedDeltaNetConfig>,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    /// `None` for an unquantized checkpoint.
    pub quant: Option<QuantConfig>,
}

impl ModelConfig {
    pub fn n_layers(&self) -> usize {
        self.layers.len()
    }
}

/// A `config.json` that cannot be read or does not describe a supported model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "config.json: {}", self.0)
    }
}

impl std::error::Error for ConfigError {}

pub type ConfigResult<T> = std::result::Result<T, ConfigError>;

/// Typed field access on a JSON object, with errors that name the field — the
/// helpers every family's parser uses.
pub(crate) struct Json<'a> {
    value: &'a serde_json::Value,
    /// Path of `value` from the document root, for error messages.
    path: String,
}

impl<'a> Json<'a> {
    pub(crate) fn root(value: &'a serde_json::Value) -> Self {
        Self { value, path: String::new() }
    }

    fn field(&self, key: &str) -> String {
        if self.path.is_empty() { key.to_string() } else { format!("{}.{key}", self.path) }
    }

    fn get(&self, key: &str) -> ConfigResult<&'a serde_json::Value> {
        self.value.get(key).ok_or_else(|| ConfigError(format!("missing `{}`", self.field(key))))
    }

    /// A nested object.
    pub(crate) fn object(&self, key: &str) -> ConfigResult<Json<'a>> {
        let value = self.get(key)?;
        if value.is_object() {
            Ok(Json { value, path: self.field(key) })
        } else {
            Err(ConfigError(format!("`{}` is not an object", self.field(key))))
        }
    }

    pub(crate) fn has(&self, key: &str) -> bool {
        self.value.get(key).is_some_and(|v| !v.is_null())
    }

    pub(crate) fn uint(&self, key: &str) -> ConfigResult<usize> {
        self.get(key)?
            .as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| ConfigError(format!("`{}` is not a non-negative integer", self.field(key))))
    }

    pub(crate) fn float(&self, key: &str) -> ConfigResult<f64> {
        self.get(key)?.as_f64().ok_or_else(|| ConfigError(format!("`{}` is not a number", self.field(key))))
    }

    pub(crate) fn boolean(&self, key: &str) -> ConfigResult<bool> {
        self.get(key)?.as_bool().ok_or_else(|| ConfigError(format!("`{}` is not a boolean", self.field(key))))
    }

    pub(crate) fn string(&self, key: &str) -> ConfigResult<&'a str> {
        self.get(key)?.as_str().ok_or_else(|| ConfigError(format!("`{}` is not a string", self.field(key))))
    }

    pub(crate) fn strings(&self, key: &str) -> ConfigResult<Vec<&'a str>> {
        let bad = || ConfigError(format!("`{}` is not a list of strings", self.field(key)));
        self.get(key)?.as_array().ok_or_else(bad)?.iter().map(|v| v.as_str().ok_or_else(bad)).collect()
    }

    pub(crate) fn uints(&self, key: &str) -> ConfigResult<Vec<usize>> {
        let bad = || ConfigError(format!("`{}` is not a list of integers", self.field(key)));
        self.get(key)?
            .as_array()
            .ok_or_else(bad)?
            .iter()
            .map(|v| v.as_u64().map(|n| n as usize).ok_or_else(bad))
            .collect()
    }
}
