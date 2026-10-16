//! The Qwen3.5 / Qwen3.6 MoE family (`model_type: qwen3_5_moe`). Its blocks live
//! in [`crate::nn::blocks::qwen3`]; this module holds the family object that
//! [`family_for`](crate::models::family_for) selects.

mod config;

pub use config::{LinearAttentionConfig, MoeConfig, MropeConfig, Qwen35Config};

use crate::models::config::{ConfigResult, Json, ModelConfig};
use crate::models::family::ModelFamily;

/// A parsed Qwen3.5 checkpoint config: the common part family-agnostic code
/// reads through [`ModelFamily::config`], and the Qwen-only part, which only
/// this family's own code reads.
#[derive(Debug, Clone)]
pub struct Qwen35 {
    common: ModelConfig,
    extra: Qwen35Config,
}

impl Qwen35 {
    pub const MODEL_TYPE: &'static str = "qwen3_5_moe";

    /// Parses the `config.json` document `root`. Not part of [`ModelFamily`]:
    /// only the selection in `family_for` calls it, while the type is still
    /// concrete.
    pub(crate) fn parse(root: &Json<'_>) -> ConfigResult<Self> {
        let (common, extra) = config::parse(root)?;
        Ok(Self { common, extra })
    }

    /// The Qwen-only settings, for this family's model assembly and weight
    /// loading.
    pub fn extra(&self) -> &Qwen35Config {
        &self.extra
    }
}

impl ModelFamily for Qwen35 {
    fn model_type(&self) -> &str {
        Self::MODEL_TYPE
    }

    fn config(&self) -> &ModelConfig {
        &self.common
    }
}
