//! 同步模式下一个批次的规划、执行与提交（设计文档 §4.3、§5、§7、§8）。
//!
//! 投机关闭：策略拿到的 `max_draft_tokens` 为 0，`Speculative` 选择一律降为 Normal，
//! 每个采样项恰好产出一个输出。

use std::{
    collections::{HashMap, HashSet},
    sync::mpsc::Sender,
    time::Instant,
};

use super::{FinishReason, SchedulerCore, SchedulerEvent, StepStats, core_loop::send};
use crate::scheduler::{
    budget::BudgetLeft,
    cache::{
        CacheReservation, CommitFailure, ContextCacheManager, ReservationMiss, ReserveOutcome,
    },
    candidates::CandidateView,
    policy::{Budget, Candidate, PolicyInput, SchedulingDecision, WorkSelection},
    request::{QueueState, RequestRuntime},
    types::{InterfaceError, InterfaceResult, PendingTokens, RequestId},
    worker::{
        DecodeMode, ExecutionBatch, ExecutionReport, RequestExecutionResult, SampleRequest,
        WorkItem,
    },
};

/// 一个已截短、已扣账的工作项。
struct Planned {
    request_id: RequestId,
    start: usize,
    end: usize,
    /// end 追平已知序列时采样一个输出。
    sample: bool,
    prefill: usize,
    decode: usize,
}

pub(super) enum StepOutcome {
    /// 执行并提交了一个非空批次。
    Executed,
    /// admission 与 running 都为空，需要等待命令。
    Idle,
}

impl SchedulerCore<'_> {
    /// 规划并执行一个批次；reserve 失败、抢占或 lookup 请求错误后在本步内重新规划。
    pub(super) fn step(&mut self, events: &Sender<SchedulerEvent>) -> InterfaceResult<StepOutcome> {
        let started = Instant::now();
        let mut stats = StepStats::default();
        // §8.1 保证有界推进；上限只防御违反合同的策略或 Cache，避免无限重试。
        let max_rounds = 2 * (self.state.running.len() + self.state.admission.len()) + 16;
        for _ in 0..max_rounds {
            if self.state.running.is_empty() && self.state.admission.is_empty() {
                return Ok(StepOutcome::Idle);
            }
            let constraints = self.cache.constraints();
            let max_draft_tokens = if self.config.speculative {
                self.worker.capabilities().max_draft_tokens
            } else {
                0
            };
            let mut view = CandidateView::new(
                &self.state.requests,
                &self.state.running,
                &self.state.admission,
                self.cache.as_mut(),
            );
            let decision = self.policy.decide(PolicyInput {
                candidates: &mut view,
                cache_constraints: constraints,
                max_draft_tokens,
                capacity_blocked: self.state.capacity_blocked,
                inflight_batches: 0,
            });
            let outcome = view.into_outcome();
            stats.candidates_visited += outcome.visited;
            stats.lookups += outcome.lookups;
            if let Some(e) = outcome.backend_error {
                return Err(e);
            }
            let had_request_errors = !outcome.request_errors.is_empty();
            for (id, e) in outcome.request_errors {
                let reason = FinishReason::Failed(format!("context lookup failed: {e}"));
                self.finish(id, reason, events)?;
            }
            match decision {
                SchedulingDecision::Wait => {
                    if had_request_errors {
                        continue;
                    }
                    if self.state.running.is_empty() && self.state.admission.is_empty() {
                        return Ok(StepOutcome::Idle);
                    }
                    return Err("policy error: Wait while runnable requests are pending".into());
                }
                SchedulingDecision::Preempt(id) => {
                    if had_request_errors && !self.state.requests.contains_key(&id) {
                        // 受害者刚因 lookup 错误结束，容量已释放，直接重新规划。
                        continue;
                    }
                    self.preempt(id)?;
                    stats.preemptions += 1;
                }
                SchedulingDecision::Run { selections, budget } => {
                    let align = constraints.prefill_chunk_alignment;
                    let planned = plan(&selections, budget, &outcome.fetched, align)?;
                    if self.execute(&planned, started, &mut stats, events)? {
                        return Ok(StepOutcome::Executed);
                    }
                }
            }
        }
        Err("scheduler made no progress: too many planning rounds in one step".into())
    }

    /// reserve → launch → wait → 校验 → commit → 发布。
    /// 返回 false 表示 reserve Unavailable 已处理，调用方重新规划。
    fn execute(
        &mut self,
        planned: &[Planned],
        started: Instant,
        stats: &mut StepStats,
        events: &Sender<SchedulerEvent>,
    ) -> InterfaceResult<bool> {
        let requests = &self.state.requests;
        let batch = ExecutionBatch {
            items: planned
                .iter()
                .map(|p| work_item(&requests[&p.request_id], p))
                .collect(),
        };
        let reservation = match self.cache.reserve(&batch)? {
            ReserveOutcome::Ready(r) => r,
            ReserveOutcome::Unavailable { request_id, reason } => {
                if !planned.iter().any(|p| p.request_id == request_id) {
                    return Err(format!(
                        "reserve reported {request_id:?} which is not in the batch"
                    )
                    .into());
                }
                let alone = planned.len() == 1;
                self.on_unavailable(request_id, reason, alone, events)?;
                return Ok(false);
            }
        };
        let inflight = match self.worker.launch(&batch, &reservation) {
            Ok(h) => h,
            Err(e) => return Err(abort_with(self.cache.as_mut(), reservation, e)),
        };
        let launched = Instant::now();
        let waited = self.worker.wait(inflight);
        let done = Instant::now();
        let report = match waited.and_then(|r| validate(planned, requests, &r).map(|()| r)) {
            Ok(r) => r,
            Err(e) => return Err(abort_with(self.cache.as_mut(), reservation, e)),
        };
        if let Err(CommitFailure { error, reservation }) = self.cache.commit(reservation, &report) {
            return Err(abort_with(self.cache.as_mut(), reservation, error));
        }
        stats.schedule_time = launched - started;
        stats.execute_time = done - launched;
        stats.wait_time = done - launched;
        // 之前容量不足的请求已执行成功，不再阻碍后续准入或触发抢占。
        if planned
            .iter()
            .any(|p| Some(p.request_id) == self.state.capacity_blocked)
        {
            self.state.capacity_blocked = None;
        }
        self.publish(planned, report, stats, events)?;
        Ok(true)
    }

    fn on_unavailable(
        &mut self,
        id: RequestId,
        reason: ReservationMiss,
        alone_in_batch: bool,
        events: &Sender<SchedulerEvent>,
    ) -> InterfaceResult<()> {
        match reason {
            // 下一轮重新 lookup。
            ReservationMiss::PrefixChanged => Ok(()),
            // §8.1：批中只有它、running 中也没有别的请求可抢占，独占也放不下，
            // 按 Unsatisfiable 处理。
            ReservationMiss::NoCapacity
                if alone_in_batch && self.state.running.iter().all(|r| *r == id) =>
            {
                let reason = FinishReason::Failed("context does not fit in cache capacity".into());
                self.finish(id, reason, events)
            }
            ReservationMiss::NoCapacity => {
                self.state.capacity_blocked = Some(id);
                Ok(())
            }
            ReservationMiss::Unsatisfiable => {
                let reason = FinishReason::Failed("context exceeds cache capacity".into());
                self.finish(id, reason, events)
            }
        }
    }

    /// 抢占没有在途批次的 running 请求：release 后移到 admission 队首（§2）。
    fn preempt(&mut self, id: RequestId) -> InterfaceResult<()> {
        if self.state.requests.get(&id).map(|r| r.queue) != Some(QueueState::Running) {
            return Err(format!("policy error: preempt {id:?} which is not running").into());
        }
        self.cache.release(id)?;
        self.worker.release(id);
        self.state.unqueue(id);
        self.state.admission.push_front(id);
        if let Some(r) = self.state.requests.get_mut(&id) {
            r.queue = QueueState::Admission;
        }
        self.state.capacity_blocked = None;
        Ok(())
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

            // reserve 成功即准入：admission → running 尾部，保持准入顺序。
            if self.state.requests.get(&p.request_id).map(|r| r.queue)
                == Some(QueueState::Admission)
            {
                self.state.unqueue_from(QueueState::Admission, p.request_id);
                self.state.running.push_back(p.request_id);
            }
            let req = self
                .state
                .requests
                .get_mut(&p.request_id)
                .ok_or("internal: planned request has no state")?;
            req.queue = QueueState::Running;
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

/// 把策略选择截短、对齐并扣账成工作项；校验决定本身的合法性（§5）。
fn plan(
    selections: &[WorkSelection],
    budget: Budget,
    fetched: &HashMap<RequestId, Candidate>,
    align: usize,
) -> InterfaceResult<Vec<Planned>> {
    if budget.total_tokens == 0 || budget.max_requests == 0 {
        return Err(format!("policy error: invalid budget {budget:?}").into());
    }
    if selections.is_empty() {
        return Err("policy error: Run with no selections".into());
    }
    if selections.len() > budget.max_requests {
        return Err("policy error: more selections than budget.max_requests".into());
    }
    let mut left = BudgetLeft::new(budget);
    let mut seen = HashSet::new();
    let mut planned = Vec::with_capacity(selections.len());
    for s in selections {
        let Some(c) = fetched.get(&s.request_id) else {
            return Err(format!(
                "policy error: selected {:?} which was not fetched",
                s.request_id
            )
            .into());
        };
        if !seen.insert(s.request_id) {
            return Err(format!("policy error: {:?} selected twice", s.request_id).into());
        }
        if !c.schedulable {
            return Err(format!("policy error: selected unschedulable {:?}", s.request_id).into());
        }
        if s.max_tokens == 0 {
            return Err(
                format!("policy error: zero-length selection for {:?}", s.request_id).into(),
            );
        }
        // 投机关闭：策略的 decode_mode 被忽略，一律按 Normal 规划（SchedulerConfig::speculative）。
        let start = c.ready_tokens;
        let Some(end) = left.clamp_end(start, c.known_tokens, c.prompt_tokens, s.max_tokens, align)
        else {
            // 剩余预算得不到非空范围：本批跳过，不改变队列。
            continue;
        };
        let (prefill, decode) = left.charge(start, end, c.prompt_tokens);
        planned.push(Planned {
            request_id: s.request_id,
            start,
            end,
            sample: end == c.known_tokens,
            prefill,
            decode,
        });
    }
    if planned.is_empty() {
        return Err("policy error: Run produced an empty batch".into());
    }
    Ok(planned)
}

fn work_item<'a>(req: &'a RequestRuntime, p: &Planned) -> WorkItem<'a> {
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

/// commit 前逐项校验 Worker 报告（§7）。同步、关投机时：不得 discarded，采样项恰好一个输出。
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

/// abort 本批 reservation，返回原始错误（abort 也失败时一并带上）。
fn abort_with(
    cache: &mut dyn ContextCacheManager,
    reservation: CacheReservation,
    error: InterfaceError,
) -> InterfaceError {
    match cache.abort(reservation) {
        Ok(()) => error,
        Err(e) => format!("{error}; abort also failed: {e}").into(),
    }
}
