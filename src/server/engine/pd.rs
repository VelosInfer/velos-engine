//! Build the two runners with one weight slab and one cache manager.

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::stream::StreamPriority;

use crate::kv_cache::KvCacheManager;
use crate::nn::Model;
use crate::runner::{ExecutionMode, ModelRunner, StepLimits};
use crate::scheduler::policy::Budget;
use crate::scheduler::scheduler_core::{PdRunners, PdStreams};

use super::{EngineConfig, EngineError, EngineResult, PdConfig, err};

pub(super) fn validate(cfg: &EngineConfig, pd: &PdConfig) -> EngineResult<()> {
    if cfg.spec.tp != 1 || cfg.mode != ExecutionMode::Eager {
        return Err(EngineError("Green Context PD requires TP=1 and --mode eager".into()));
    }
    if pd.prefill_tokens == Some(0) || pd.prefill_batch == 0 || pd.prefill_batch > cfg.max_num_seqs
        || pd.decode_sm_buckets.is_empty()
        || pd.decode_sm_buckets.iter().any(|b| b.decode_sms == 0 || b.prefill_sms == Some(0))
        || pd.decode_sm_buckets.windows(2).any(|pair| pair[0].max_decode_batch >= pair[1].max_decode_batch)
    {
        return Err(EngineError("invalid Green Context PD parameters: use positive SM counts and prefill budget, prefill batch in 1..=max_num_seqs, and increasing decode thresholds".into()));
    }
    Ok(())
}

pub(super) fn streams(ctx: &dyn DeviceContext, pd: &PdConfig) -> EngineResult<Vec<PdStreams>> {
    let root = ctx.root_partition().ok_or_else(|| EngineError("the selected device has no Green Context support".into()))?;
    let mut streams = Vec::with_capacity(pd.decode_sm_buckets.len());
    for bucket in &pd.decode_sm_buckets {
        let max_decode_batch = bucket.max_decode_batch;
        let (decode, mut prefill) = root.split_off(bucket.decode_sms).map_err(err)?;
        if let Some(wanted) = bucket.prefill_sms {
            if wanted < prefill.compute_units() {
                let (taken, _) = prefill.split_off(wanted).map_err(err)?;
                prefill = taken;
            }
            if wanted != prefill.compute_units() || bucket.decode_sms != decode.compute_units() {
                return Err(EngineError(format!(
                    "cannot realize SM split {}/{wanted}: driver returned {}/{}",
                    bucket.decode_sms, decode.compute_units(), prefill.compute_units(),
                )));
            }
        }
        let (decode_sms, prefill_sms) = (decode.compute_units(), prefill.compute_units());
        let unused_sms = root.compute_units() - decode_sms - prefill_sms;
        tracing::info!(max_decode_batch, requested_sms = bucket.decode_sms, decode_sms, prefill_sms, unused_sms, "Green Context PD split");
        streams.push(PdStreams {
            max_decode_batch, decode_sms, prefill_sms,
            prefill: prefill.create_stream(StreamPriority::Normal).map_err(err)?,
            decode: decode.create_stream(StreamPriority::Normal).map_err(err)?,
        });
    }
    Ok(streams)
}

pub(super) fn runners<'w>(
    ctx: Arc<dyn DeviceContext>,
    kv: &mut KvCacheManager,
    prefill: Model<'w>,
    decode: Model<'w>,
    streams: Vec<PdStreams>,
    prefill_limits: StepLimits,
    pd: &PdConfig,
) -> EngineResult<PdRunners<'w>> {
    let decode_limits = StepLimits { max_tokens: prefill_limits.max_seqs, ..prefill_limits };
    let prefill_limits = StepLimits { max_seqs: pd.prefill_batch, ..prefill_limits };
    let idle_prefill = if pd.full_prefill_when_idle {
        let stream = ctx.create_stream(StreamPriority::Normal).map_err(err)?;
        tracing::info!(prefill_sms = ctx.properties().compute_units, "PD prefill can use the whole device when decode is idle");
        Some(stream)
    } else {
        None
    };
    let prefill = ModelRunner::partitioned(ctx.clone(), prefill, kv, prefill_limits, streams[0].prefill.clone()).map_err(err)?;
    let decode = ModelRunner::partitioned(ctx, decode, kv, decode_limits, streams[0].decode.clone()).map_err(err)?;
    Ok(PdRunners {
        prefill, decode, streams, idle_prefill,
        decode_on_idle_prefill: pd.decode_on_idle_prefill,
        prefill_budget: Budget {
            total_tokens: prefill_limits.max_tokens, prefill_tokens: prefill_limits.max_tokens,
            decode_tokens: prefill_limits.max_tokens, max_requests: prefill_limits.max_seqs,
        },
        decode_budget: Budget {
            total_tokens: decode_limits.max_tokens, prefill_tokens: 0,
            decode_tokens: decode_limits.max_tokens, max_requests: decode_limits.max_seqs,
        },
    })
}
