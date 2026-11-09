//! [`RunnerWorker`]: the scheduler's [`WorkerExecutor`] over a
//! [`ModelRunner`]. Each item runs its token range against the page table
//! [`KvContextCache`](super::context_cache::KvContextCache) allocated for it.
//!
//! The runner returns once its step has drained, so `launch` runs the step
//! and `wait` only hands the report over. Each launch reads the latest page
//! tables, including Append pages deduplicated after the previous step.
//!
//! Under tensor parallelism every rank's worker runs the same step; the
//! leader's report is the one every rank commits (see [`super::tp`]).

use std::collections::HashSet;
use hal_api::error::KernelError;

use crate::runner::{self, ModelRunner, SeqStep, StepBatch};
use crate::scheduler::cache::CacheView;
use crate::scheduler::types::{InterfaceResult, RequestId, TokenLogprobs};
use crate::scheduler::worker::{
    DecodeMode, ExecutionBatch, ExecutionReport, InFlight, RequestExecutionResult,
    WorkerCapabilities, WorkerExecutor,
};

use super::context_cache::SharedKv;
use super::tp::Peers;

pub(crate) struct RunnerWorker<'w> {
    runner: ModelRunner<'w>,
    kv: SharedKv,
    peers: Peers,
}

/// A finished step's report, handed out by `wait`.
struct Done(InterfaceResult<ExecutionReport>);

impl<'w> RunnerWorker<'w> {
    pub fn new(runner: ModelRunner<'w>, kv: SharedKv, peers: Peers) -> Self {
        Self { runner, kv, peers }
    }

    /// Makes `own` (this rank's outcome) the one every rank commits: the
    /// leader hands it to the followers, a follower swaps it for the leader's.
    fn agree(&self, own: InterfaceResult<ExecutionReport>) -> InterfaceResult<ExecutionReport> {
        match &self.peers {
            Peers::Leader(followers) => {
                for f in followers {
                    let _ = f.send(own.as_ref().map(Clone::clone).map_err(ToString::to_string));
                }
                own
            }
            Peers::Follower(leader) => {
                let leader = leader.recv().map_err(|_| "tp leader is gone")?;
                // This rank's own failure stands: its cache may be unusable.
                let own = own?;
                let leader = leader.map_err(|e| format!("tp leader: {e}"))?;
                let tokens = |r: &ExecutionReport| r.results.iter().map(|r| r.accepted_tokens.clone()).collect::<Vec<_>>();
                if tokens(&own) != tokens(&leader) {
                    tracing::warn!(own = ?tokens(&own), leader = ?tokens(&leader), "tp follower drew other tokens than the leader; using the leader's");
                }
                Ok(leader)
            }
        }
    }
}

impl WorkerExecutor for RunnerWorker<'_> {
    fn capabilities(&self) -> WorkerCapabilities {
        WorkerCapabilities::default()
    }

    fn launch(
        &mut self,
        batch: &ExecutionBatch<'_>,
        _view: &CacheView,
    ) -> InterfaceResult<InFlight> {
        if batch.items.is_empty() {
            return Err("RunnerWorker needs a nonempty batch".into());
        }
        let kv = self.kv.borrow();
        if kv.poisoned {
            return Err(
                "RunnerWorker cannot reuse cache after a failed device completion check".into(),
            );
        }
        let mut seqs = Vec::with_capacity(batch.items.len());
        let mut ids = HashSet::with_capacity(batch.items.len());
        for item in &batch.items {
            if !ids.insert(item.request_id) {
                return Err(format!("{:?} appears twice in a batch", item.request_id).into());
            }
            if !item.pending_inputs.is_none() {
                return Err("RunnerWorker runs synchronously: no pending inputs".into());
            }
            let table = kv
                .entries
                .get(&item.request_id)
                .ok_or_else(|| format!("{:?} has no allocated table", item.request_id))?;
            if table.tokens() != item.token_range.end || item.token_range.is_empty() {
                return Err(format!(
                    "{:?}: allocated table does not cover the scheduled trailing range",
                    item.request_id
                )
                .into());
            }
            let tokens = item
                .context
                .token_ids
                .get(item.token_range.clone())
                .ok_or("scheduled range is outside the known token history")?;
            if item
                .sample
                .as_ref()
                .is_some_and(|s| s.mode != DecodeMode::Normal || s.remaining_output_tokens == 0)
            {
                return Err(
                    "RunnerWorker only supports Normal sampling with output remaining".into(),
                );
            }
            let sample = item.sample.as_ref().map(|s| runner::SamplingParams {
                temperature: s.params.temperature,
                top_k: 0,
                top_p: s.params.top_p,
                rng: Some(runner::SequenceRng {
                    seed: s.params.seed,
                    output_index: s.output_index,
                }),
                logprobs: s.params.logprobs,
            });
            seqs.push(SeqStep {
                table,
                tokens,
                sample,
            });
        }
        // A failed device synchronization surfaces as `DeviceLost`; the cache
        // state may then be mid-write, so it is not reused.
        let executed = self.runner.execute(&StepBatch { seqs: &seqs });
        drop(seqs);
        drop(kv);
        if matches!(executed, Err(KernelError::DeviceLost { .. })) {
            self.kv.borrow_mut().poisoned = true;
        }
        let result = executed.map_err(Into::into).and_then(|out| report(batch, out));
        Ok(Box::new(Done(self.agree(result))))
    }

    fn wait(&mut self, inflight: InFlight) -> InterfaceResult<ExecutionReport> {
        let Done(report) = *inflight
            .downcast::<Done>()
            .map_err(|_| "foreign in-flight handle")?;
        report
    }

    fn release(&mut self, _request_id: RequestId) {}
}

fn report(batch: &ExecutionBatch<'_>, out: runner::StepOutput) -> InterfaceResult<ExecutionReport> {
    if out.sampled.len() != batch.items.len() || out.logprobs.len() != batch.items.len() {
        return Err("runner output length differs from the batch".into());
    }
    let mut results = Vec::with_capacity(batch.items.len());
    for ((item, sampled), logprobs) in batch.items.iter().zip(out.sampled).zip(out.logprobs) {
        if sampled.is_some() != item.sample.is_some() {
            return Err(format!(
                "{:?}: runner sampling result does not match the request",
                item.request_id
            )
            .into());
        }
        let requested = item.sample.as_ref().and_then(|s| s.params.logprobs);
        if logprobs.is_some() != requested.is_some() {
            return Err(format!(
                "{:?}: runner logprobs do not match the request",
                item.request_id
            )
            .into());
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
            logprobs: logprobs
                .into_iter()
                .map(|lp| TokenLogprobs {
                    logprob: lp.logprob,
                    top: lp.top,
                })
                .collect(),
            verified_tokens: item.token_range.len(),
            discarded: false,
        });
    }
    Ok(ExecutionReport { results })
}
