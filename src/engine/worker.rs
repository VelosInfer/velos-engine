//! [`RunnerWorker`]: the scheduler's [`WorkerExecutor`] over a
//! [`ModelRunner`]. Each item runs its token range against the page table
//! [`KvContextCache`](super::context_cache::KvContextCache) allocated for it.
//!
//! The runner returns once its step has drained, so `launch` runs the step
//! and `wait` only hands the report over. Each launch reads the latest page
//! tables, including Append pages deduplicated after the previous step.
//! Logprobs are still placeholders of the right shape.

use crate::runner::{self, ModelRunner, SeqStep, StepBatch};
use crate::scheduler::cache::CacheView;
use crate::scheduler::types::{InterfaceResult, RequestId, TokenLogprobs};
use crate::scheduler::worker::{
    ExecutionBatch, ExecutionReport, InFlight, RequestExecutionResult, WorkerCapabilities, WorkerExecutor,
};

use super::context_cache::SharedKv;

pub(crate) struct RunnerWorker<'w> {
    runner: ModelRunner<'w>,
    kv: SharedKv,
}

/// A finished step's report, handed out by `wait`.
struct Done(ExecutionReport);

impl<'w> RunnerWorker<'w> {
    pub fn new(runner: ModelRunner<'w>, kv: SharedKv) -> Self {
        Self { runner, kv }
    }
}

impl WorkerExecutor for RunnerWorker<'_> {
    fn capabilities(&self) -> WorkerCapabilities {
        WorkerCapabilities::default()
    }

    fn launch(&mut self, batch: &ExecutionBatch<'_>, _view: &CacheView) -> InterfaceResult<InFlight> {
        let kv = self.kv.borrow();
        let mut seqs = Vec::with_capacity(batch.items.len());
        for item in &batch.items {
            if !item.pending_inputs.is_none() {
                return Err("RunnerWorker runs synchronously: no pending inputs".into());
            }
            let table = kv.entries.get(&item.request_id).ok_or_else(|| format!("{:?} has no allocated table", item.request_id))?;
            let sample = item.sample.as_ref().map(|s| runner::SamplingParams {
                temperature: s.params.temperature,
                top_k: 0,
                top_p: s.params.top_p,
            });
            seqs.push(SeqStep { table, tokens: &item.context.token_ids[item.token_range.clone()], sample });
        }
        let out = self.runner.execute(&StepBatch { seqs: &seqs })?;
        let results = batch
            .items
            .iter()
            .zip(out.sampled)
            .map(|(item, sampled)| {
                let accepted_tokens: Vec<_> = sampled.into_iter().collect();
                let k = item.sample.as_ref().and_then(|s| s.params.logprobs);
                let logprobs = match k {
                    Some(k) => accepted_tokens
                        .iter()
                        .map(|&t| TokenLogprobs { logprob: 0.0, top: [(t, 0.0)].into_iter().take(k).collect() })
                        .collect(),
                    None => Vec::new(),
                };
                RequestExecutionResult {
                    request_id: item.request_id,
                    accepted_tokens,
                    logprobs,
                    verified_tokens: item.token_range.len(),
                    discarded: false,
                }
            })
            .collect();
        Ok(Box::new(Done(ExecutionReport { results })))
    }

    fn wait(&mut self, inflight: InFlight) -> InterfaceResult<ExecutionReport> {
        let Done(report) = *inflight.downcast::<Done>().map_err(|_| "foreign in-flight handle")?;
        Ok(report)
    }

    fn release(&mut self, _request_id: RequestId) {}
}
