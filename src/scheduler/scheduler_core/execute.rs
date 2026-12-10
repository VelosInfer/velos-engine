//! 把一个批次交给 [`StepRunner`](crate::runner::StepRunner)：核对页表、组装
//! `StepBatch`、执行、校验并整理成 [`ExecutionReport`]。
//!
//! Core 在这里把逻辑批次翻译成 runner 的语言（页表来自 Cache，token 来自请求历史，
//! 采样参数换成 runner 的形式）；runner 与 Cache 彼此不知道对方。

use std::collections::HashSet;

use crate::kv_cache::ContextCache;
use crate::runner::{self, SeqStep, StepBatch, StepOutput, StepRunner};
use crate::scheduler::{
    execution::{DecodeMode, ExecutionBatch, ExecutionReport, RequestExecutionResult},
    types::{InterfaceResult, TokenLogprobs},
};

/// 一个同步批次：没有在途输入，采样只有 Normal。返回前 runner 已执行完，
/// 结果与 `batch` 逐项一一对应。设备完成无法确认时 Cache 被标记为不可复用。
pub(super) fn run_batch(
    cache: &mut dyn ContextCache,
    runner: &mut dyn StepRunner,
    batch: &ExecutionBatch<'_>,
) -> InterfaceResult<ExecutionReport> {
    let (kv, seqs) = prepare_batch(cache, batch)?;
    let out = runner.execute(&StepBatch { kv, seqs: &seqs });
    match out {
        Ok(out) => report(batch, out),
        Err(e) => {
            if e.device_lost() {
                cache.poison();
            }
            Err(e.into())
        }
    }
}

pub(super) fn prepare_batch<'a>(
    cache: &'a mut dyn ContextCache,
    batch: &ExecutionBatch<'a>,
) -> InterfaceResult<(&'a crate::kv_cache::KvCacheManager, Vec<SeqStep<'a>>)> {
    if batch.items.is_empty() {
        return Err("a batch needs at least one item".into());
    }
    if cache.poisoned() {
        return Err("cannot reuse the cache after a failed device completion check".into());
    }
    let mut ids = HashSet::with_capacity(batch.items.len());
    let mut spans = Vec::with_capacity(batch.items.len());
    for item in &batch.items {
        if !ids.insert(item.request_id) {
            return Err(format!("{:?} appears twice in a batch", item.request_id).into());
        }
        if !item.pending_inputs.is_none() {
            return Err("synchronous execution takes no pending inputs".into());
        }
        if item.sample.as_ref().is_some_and(|s| s.mode != DecodeMode::Normal || s.remaining_output_tokens == 0) {
            return Err("only Normal sampling with output remaining can be executed".into());
        }
        spans.push((item.request_id.0, item.token_range.clone()));
    }
    cache.prepare(&spans)?;

    let mut seqs = Vec::with_capacity(batch.items.len());
    for item in &batch.items {
        let table = cache
            .table(item.request_id.0)
            .ok_or_else(|| format!("{:?} has no allocated table", item.request_id))?;
        let tokens = item
            .context
            .token_ids
            .get(item.token_range.clone())
            .ok_or("scheduled range is outside the known token history")?;
        let sample = item.sample.as_ref().map(|s| runner::SamplingParams {
            temperature: s.params.temperature,
            top_k: 0,
            top_p: s.params.top_p,
            rng: Some(runner::SequenceRng { seed: s.params.seed, output_index: s.output_index }),
            logprobs: s.params.logprobs,
        });
        seqs.push(SeqStep { table, tokens, sample });
    }
    Ok((cache.manager(), seqs))
}

/// `batch` 的报告：runner 的输出按 `batch.items` 的顺序，逐项核对后转成结果。
pub(super) fn report(batch: &ExecutionBatch<'_>, out: StepOutput) -> InterfaceResult<ExecutionReport> {
    if out.sampled.len() != batch.items.len() || out.logprobs.len() != batch.items.len() {
        return Err("runner output length differs from the batch".into());
    }
    let mut results = Vec::with_capacity(batch.items.len());
    for ((item, sampled), logprobs) in batch.items.iter().zip(out.sampled).zip(out.logprobs) {
        if sampled.is_some() != item.sample.is_some() {
            return Err(format!("{:?}: runner sampling result does not match the request", item.request_id).into());
        }
        let requested = item.sample.as_ref().and_then(|s| s.params.logprobs);
        if logprobs.is_some() != requested.is_some() {
            return Err(format!("{:?}: runner logprobs do not match the request", item.request_id).into());
        }
        if let (Some(k), Some(lp)) = (requested, &logprobs) {
            // -inf is a valid log probability for a zero-mass candidate.
            let invalid = |p: f32| p.is_nan() || p > 0.0;
            if lp.top.len() > k || invalid(lp.logprob) || lp.top.iter().any(|(_, p)| invalid(*p)) {
                return Err(format!("{:?}: invalid runner logprobs", item.request_id).into());
            }
        }
        results.push(RequestExecutionResult {
            request_id: item.request_id,
            accepted_tokens: sampled.into_iter().collect(),
            logprobs: logprobs.into_iter().map(|lp| TokenLogprobs { logprob: lp.logprob, top: lp.top }).collect(),
            verified_tokens: item.token_range.len(),
            discarded: false,
        });
    }
    Ok(ExecutionReport { results })
}
