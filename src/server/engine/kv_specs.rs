//! The KV cache a model needs, built from its config: one append pool for the
//! full-attention layers' K/V, and one state pool (a slot per sequence) for
//! the linear-attention layers' conv + recurrent state. The shapes are the
//! ones the runner checks when it binds the cache.

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::dtype::DType;

use crate::config::{Json, LayerKind, ModelConfig};
use crate::kv_cache::{AppendCacheSpec, CacheSpec, KvCacheManager, KvCachePool, PartSpec, RollingCacheSpec, VmmManager, build_layout};
use crate::models::qwen3_5::Qwen35;
use crate::nn::ParallelSpec;
use crate::nn::blocks::GatedDeltaNetConfig;

use super::{EngineError, EngineResult};

/// How much cache to reserve.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KvSizing {
    /// K/V tokens across all sequences (rounded up to whole pages).
    pub tokens: usize,
    /// Sequences that can hold linear-attention state at once.
    pub seqs: usize,
    /// Additional whole-sequence states retained as prefix checkpoints.
    pub snapshots: usize,
    /// Pages (and state slots) the engine takes from every pool for its own life,
    /// besides what the sequences use: the decode graphs' padding row.
    pub held: usize,
}

/// The linear-attention shape for families that have it. `ModelConfig` stays
/// family-agnostic, so this reads the family's own settings from `config.json`.
pub(crate) fn linear_config(config_json: &str, cfg: &ModelConfig) -> EngineResult<Option<GatedDeltaNetConfig>> {
    if !cfg.layers.contains(&LayerKind::LinearAttention) {
        return Ok(None);
    }
    let doc: serde_json::Value = serde_json::from_str(config_json).map_err(|e| EngineError(format!("config.json: {e}")))?;
    let root = Json::root(&doc);
    let model_type = root.string("model_type").map_err(|e| EngineError(e.to_string()))?;
    if model_type != Qwen35::MODEL_TYPE {
        return Err(EngineError(format!("no linear-attention cache layout for `{model_type}`")));
    }
    let family = Qwen35::parse(&root).map_err(|e| EngineError(e.to_string()))?;
    let (d, la) = (&cfg.decoder, &family.extra().linear_attention);
    Ok(Some(GatedDeltaNetConfig {
        hidden: d.hidden,
        key_heads: la.key_heads,
        key_head_dim: la.key_head_dim,
        value_heads: la.value_heads,
        value_head_dim: la.value_head_dim,
        conv_kernel: la.conv_kernel,
        eps: d.eps,
    }))
}

/// One pool per cache type the model's layers use, each on its own VA
/// reservation sized for `sizing`; and the pages each pool may hand out.
/// The backend rounds a reservation up to its mapping granularity, so a
/// pool's own capacity can exceed what `sizing` asked for.
pub(crate) fn build(
    ctx: &Arc<dyn DeviceContext>,
    cfg: &ModelConfig,
    linear: Option<GatedDeltaNetConfig>,
    spec: ParallelSpec,
    act: DType,
    sizing: KvSizing,
    state_interval: usize,
) -> EngineResult<(KvCacheManager, Vec<usize>)> {
    let count = |kind| cfg.layers.iter().filter(|&&k| k == kind).count();
    let d = &cfg.decoder;
    let page_size = d.page_size as usize;
    let checkpoint_gap = state_interval.max(1).div_ceil(page_size.max(1)) * page_size.max(1);
    let mut specs: Vec<(Arc<dyn CacheSpec>, usize)> = Vec::new();
    let attn = count(LayerKind::FullAttention);
    if attn > 0 {
        let kv = PartSpec { shape: vec![spec.shard(d.kv_heads as usize), d.head_dim as usize], dtype: act };
        let s = AppendCacheSpec::new(1, page_size, attn, vec![kv.clone(), kv]);
        specs.push((Arc::new(s), sizing.tokens.div_ceil(page_size).saturating_add(sizing.held)));
    }
    let lin_layers = count(LayerKind::LinearAttention);
    if lin_layers > 0 {
        let lin = linear.ok_or_else(|| EngineError("linear-attention layers without a linear config".into()))?;
        let w = lin.widths(spec);
        let parts = vec![
            PartSpec { shape: vec![w.conv_dim, lin.conv_kernel - 1], dtype: act },
            PartSpec { shape: vec![w.value_heads, lin.value_head_dim, lin.key_head_dim], dtype: DType::F32 },
        ];
        // State form: ratio 1, one whole-sequence cell per page.
        let slots = sizing
            .seqs
            .checked_add(sizing.snapshots)
            .and_then(|n| n.checked_add(sizing.held))
            .ok_or_else(|| EngineError("state cache size overflow".into()))?;
        specs.push((Arc::new(RollingCacheSpec::new(1, 1, lin_layers, parts, checkpoint_gap)), slots));
    }
    let limits = specs.iter().map(|&(_, pages)| pages.max(1)).collect();
    let pools = specs
        .into_iter()
        .map(|(s, pages)| {
            let page_bytes = build_layout(s.layout(), s.layers(), s.parts(), s.units_per_page(), 1).page_bytes();
            let bytes = pages.max(1).checked_mul(page_bytes).ok_or_else(|| hal_api::error::KernelError::InvalidArgument {
                op: "kv_cache_sizing",
                detail: "cache reservation size overflow".into(),
            })?;
            let vmm = VmmManager::new(ctx.clone(), bytes, 1)?;
            KvCachePool::new(s, vmm, ctx.default_stream().clone())
        })
        .collect::<hal_api::error::Result<Vec<_>>>()
        .map_err(|e| EngineError(format!("kv cache: {e}")))?;
    Ok((KvCacheManager::new(pools), limits))
}
