//! The Qwen3.5 / Qwen3.6 MoE family (`model_type: qwen3_5_moe`). Its config
//! parser is [`crate::config::qwen3_5`] and its blocks come from the shared
//! pool [`crate::nn::blocks`]; this module holds the family object that
//! [`family_for`](crate::models::family_for) selects, its weights
//! ([`weights`]) and how they become a model ([`model`]).

pub mod model;
pub mod weights;

pub use crate::config::qwen3_5::{LinearAttentionConfig, MoeConfig, MropeConfig, Qwen35Config};
pub use weights::Qwen35Weights;

use crate::config::{qwen3_5, ConfigResult, Json, ModelConfig};
use crate::models::family::ModelFamily;
use crate::nn::Model;
use crate::weights::components::Placement;
use crate::weights::{check_weights_meta, Checkpoint, TensorMeta, WeightLookup, WeightResult, WeightStore};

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
        let (common, extra) = qwen3_5::parse(root)?;
        Ok(Self { common, extra })
    }

    /// The Qwen-only settings, for this family's model assembly and weight
    /// loading.
    pub fn extra(&self) -> &Qwen35Config {
        &self.extra
    }

    /// The model's weights as components — what loading and the lookup both
    /// walk.
    pub fn weights(&self) -> Qwen35Weights {
        weights::weights(&self.common, &self.extra)
    }
}

impl ModelFamily for Qwen35 {
    fn model_type(&self) -> &str {
        Self::MODEL_TYPE
    }

    fn config(&self) -> &ModelConfig {
        &self.common
    }

    fn get_weights_meta(&self, at: &Placement) -> WeightResult<Vec<TensorMeta>> {
        self.weights().list_weights_meta(at)
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.weights().load_weights(ckpt, at, out)
    }

    fn check_weight_meta(&self, at: &Placement, w: &dyn WeightLookup) -> WeightResult<()> {
        let weights = self.weights();
        check_weights_meta(&weights.list_weights_meta(at)?, w)?;
        weights.lookup_weights(w).map(|_| ())
    }

    fn build_model<'w>(&self, w: &'w dyn WeightLookup) -> WeightResult<Model<'w>> {
        Ok(model::build_model(
            &self.common.decoder,
            &self.extra.linear_attention,
            self.extra.moe.experts_per_token,
            &self.weights().lookup_weights(w)?,
        ))
    }
}
