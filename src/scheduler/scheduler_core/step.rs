//! 同步模式下一个批次的规划、执行与确认（设计文档 §4.3、§5、§7、§8）。
//!
//! 投机关闭：策略拿到的 `max_draft_tokens` 为 0，`Speculative` 选择一律降为 Normal，
//! 每个采样项恰好产出一个输出。

use std::{collections::HashMap, sync::mpsc::Sender, time::Instant};

use super::{
    FinishReason, SchedulerCore, SchedulerEvent, StepStats,
    builder::{LaneFilter, Planned, StepBuilder},
    core_loop::send,
    execute::run_batch,
    state::RequestRuntime,
};
use crate::scheduler::{
    execution::{
        DecodeMode, ExecutionBatch, ExecutionReport, RequestExecutionResult, SampleRequest,
        WorkItem,
    },
    types::{InterfaceError, InterfaceResult, PendingTokens, RequestId},
};

pub(super) enum StepOutcome {
    /// 执行并确认了一个非空批次。
    Executed,
    /// admission 与 running 都为空，需要等待命令。
    Idle,
}

impl SchedulerCore<'_> {
    /// 规划并执行一个批次。规划为空但有抢占或失败的请求时，在本步内重新规划。
    pub(super) fn step(&mut self, events: &Sender<SchedulerEvent>) -> InterfaceResult<StepOutcome> {
        let started = Instant::now();
        let mut stats = StepStats::default();
        // §8.1 保证有界推进；上限只防御违反合同的策略或 Cache，避免无限重试。
        let max_rounds = 2 * (self.state.running.len() + self.state.admission.len()) + 16;
        for _ in 0..max_rounds {
            if self.state.running.is_empty() && self.state.admission.is_empty() {
                return Ok(StepOutcome::Idle);
            }
            let (planned, progressed) = self.plan_lane(None, &mut stats, events)?;
            if !planned.is_empty() {
                self.execute(&planned, started, &mut stats, events)?;
                return Ok(StepOutcome::Executed);
            }
            if !progressed {
                return Err(
                    "policy error: nothing scheduled while runnable requests are pending".into(),
                );
            }
        }
        Err("scheduler made no progress: too many planning rounds in one step".into())
    }

    /// Both loops use the same budget validation, candidate selection, allocation
    /// and failure handling. An empty plan can still have made progress.
    pub(super) fn plan_lane(
        &mut self,
        filter: Option<LaneFilter<'_>>,
        stats: &mut StepStats,
        events: &Sender<SchedulerEvent>,
    ) -> InterfaceResult<(Vec<Planned>, bool)> {
        let (policy, cap) = match (&mut self.policies, &filter) {
            (super::Policies::Unified(policy), None) => (policy.as_mut(), None),
            (super::Policies::Pd(pd), Some(f)) => {
                let index = f.lane.index();
                (pd.lanes[index].as_mut(), Some(pd.caps[index]))
            }
            _ => return Err("scheduling policy and lane disagree".into()),
        };
        let budget = policy.budget();
        if budget.total_tokens == 0 || budget.max_requests == 0 || cap.is_some_and(|c| {
            budget.total_tokens > c.total_tokens || budget.max_requests > c.max_requests
                || budget.prefill_tokens > c.prefill_tokens || budget.decode_tokens > c.decode_tokens
        }) {
            return Err(format!("policy error: invalid budget {budget:?}").into());
        }
        let constraints = self.cache.constraints();
        let mut builder = StepBuilder::new(&mut self.state, self.cache.as_mut(), budget, constraints, 0);
        if let Some(filter) = filter {
            builder = builder.with_lane(filter);
        }
        policy.schedule(&mut builder);
        let out = builder.into_outcome();
        stats.candidates_visited += out.visited;
        stats.lookups += out.lookups;
        stats.preemptions += out.preemptions;
        if let Some(e) = out.error {
            return Err(e);
        }
        let progressed = out.preemptions > 0 || !out.failed.is_empty();
        for (id, reason) in out.failed {
            self.finish(id, FinishReason::Failed(reason), events)?;
        }
        Ok((out.planned, progressed))
    }

    /// 交给 runner 执行 → 校验 → 推进已计算数并登记前缀 → 发布。
    /// 槽位已在规划时逐个 allocate；任何一步失败都按 Core 级错误处理，
    /// 随后 release 全部请求，无需逐批回滚。
    fn execute(
        &mut self,
        planned: &[Planned],
        started: Instant,
        stats: &mut StepStats,
        events: &Sender<SchedulerEvent>,
    ) -> InterfaceResult<()> {
        let requests = &self.state.requests;
        let batch = ExecutionBatch {
            items: planned
                .iter()
                .map(|p| work_item(&requests[&p.request_id], p))
                .collect(),
        };
        let executing = Instant::now();
        let runner = self.runner.as_deref_mut().ok_or("scheduler has no synchronous runner")?;
        let report = run_batch(self.cache.as_mut(), runner, &batch)?;
        let done = Instant::now();
        stats.schedule_time = executing - started;
        stats.execute_time = done - executing;
        self.commit(planned, report, stats, events)
    }

    pub(super) fn commit(
        &mut self,
        planned: &[Planned],
        report: ExecutionReport,
        stats: &mut StepStats,
        events: &Sender<SchedulerEvent>,
    ) -> InterfaceResult<()> {
        validate(planned, &self.state.requests, &report)?;
        // 本批范围的 KV 已写入：推进已计算数，并交给 Cache 登记可复用前缀（§6）。
        for p in planned {
            let req = self
                .state
                .requests
                .get_mut(&p.request_id)
                .ok_or("internal: planned request has no state")?;
            req.computed = p.end;
            if req.checkpoint_hint.is_some_and(|hint| hint <= p.end) {
                req.checkpoint_hint = None;
            }
            let context = req.context();
            self.cache
                .cache_computed(p.request_id.0, &context.namespace.0, context.token_ids, p.end)?;
        }
        self.publish(planned, report, stats, events)
    }

    /// 追加已确认输出并发送事件；随后结束达到 stop / 长度的请求，最后发送 StepStats。
    fn publish(
        &mut self,
        planned: &[Planned],
        report: ExecutionReport,
        stats: &mut StepStats,
        events: &Sender<SchedulerEvent>,
    ) -> InterfaceResult<()> {
        let mut results: HashMap<RequestId, RequestExecutionResult> = report
            .results
            .into_iter()
            .map(|r| (r.request_id, r))
            .collect();
        let mut finished = Vec::new();
        for p in planned {
            let result = results
                .remove(&p.request_id)
                .ok_or("internal: validated report lost a result")?;
            stats.batch_requests += 1;
            stats.prefill_tokens += p.prefill;
            stats.decode_tokens += p.decode;
            stats.verified_tokens += result.verified_tokens;
            stats.accepted_tokens += result.accepted_tokens.len();

            let req = self
                .state
                .requests
                .get_mut(&p.request_id)
                .ok_or("internal: planned request has no state")?;
            let mut logprobs = result.logprobs.into_iter();
            for token_id in result.accepted_tokens {
                req.tokens.push(token_id);
                send(
                    events,
                    SchedulerEvent::Token {
                        request_id: p.request_id,
                        token_id,
                        logprobs: logprobs.next(),
                    },
                )?;
                if req.sampling.stop_token_ids.contains(&token_id) {
                    finished.push((p.request_id, FinishReason::StopToken));
                    break;
                } else if req.remaining_output() == 0 {
                    finished.push((p.request_id, FinishReason::Length));
                    break;
                }
            }
        }
        for (id, reason) in finished {
            self.finish(id, reason, events)?;
        }
        send(events, SchedulerEvent::StepStats(stats.clone()))
    }
}

pub(super) fn work_item<'a>(req: &'a RequestRuntime, p: &Planned) -> WorkItem<'a> {
    WorkItem {
        request_id: p.request_id,
        context: req.context(),
        pending_inputs: PendingTokens::NONE,
        token_range: p.start..p.end,
        sample: p.sample.then(|| SampleRequest {
            params: req.sampling.clone(),
            output_index: req.output_count(),
            remaining_output_tokens: req.remaining_output(),
            mode: DecodeMode::Normal,
        }),
    }
}

/// 确认前逐项校验 Worker 报告（§7）。同步、关投机时：不得 discarded，采样项恰好一个输出。
fn validate(
    planned: &[Planned],
    requests: &HashMap<RequestId, RequestRuntime>,
    report: &ExecutionReport,
) -> InterfaceResult<()> {
    if report.results.len() != planned.len() {
        return Err(format!(
            "worker report has {} results for a batch of {}",
            report.results.len(),
            planned.len()
        )
        .into());
    }
    let by_id: HashMap<RequestId, &RequestExecutionResult> =
        report.results.iter().map(|r| (r.request_id, r)).collect();
    for p in planned {
        let id = p.request_id;
        let r = by_id
            .get(&id)
            .ok_or_else(|| format!("worker report has no result for {id:?}"))?;
        let req = &requests[&id];
        let bad =
            |what: &str| -> InterfaceError { format!("worker report for {id:?}: {what}").into() };
        if r.discarded {
            return Err(bad("discarded in synchronous mode"));
        }
        if r.verified_tokens != p.end - p.start {
            return Err(bad("verified_tokens differs from the computed range"));
        }
        let expected = usize::from(p.sample);
        if r.accepted_tokens.len() != expected {
            return Err(bad("unexpected number of accepted tokens"));
        }
        match req.sampling.logprobs {
            None if !r.logprobs.is_empty() => return Err(bad("logprobs not requested")),
            Some(k) => {
                if r.logprobs.len() != r.accepted_tokens.len() {
                    return Err(bad("logprobs length differs from accepted_tokens"));
                }
                if r.logprobs.iter().any(|l| l.top.len() > k) {
                    return Err(bad("more top logprobs than requested"));
                }
            }
            None => {}
        }
    }
    Ok(())
}
