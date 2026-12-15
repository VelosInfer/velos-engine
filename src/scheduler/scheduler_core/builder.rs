//! Core 对 [`BatchBuilder`] 的实现：策略决定取哪些请求、按什么顺序选入；选入时
//! admission 请求先 lookup，再截短 → allocate（设计文档 §5.2）。

use std::collections::HashSet;

use super::{
    budget::{BudgetLeft, checkpoint_end},
    state::{CoreState, QueueState, RequestRuntime},
};
use crate::target::Lane;
use crate::kv_cache::{AllocateOutcome, CacheConstraints, ContextCache, PrefixHit};
use crate::scheduler::{
    policy::{BatchBuilder, Budget, Candidate, ScheduleOutcome, WorkSelection},
    types::{InterfaceError, PendingTokens, RequestId},
};

/// 一个已截短、已扣账、已分配槽位的工作项。
pub(super) struct Planned {
    pub(super) request_id: RequestId,
    pub(super) start: usize,
    pub(super) end: usize,
    /// end 追平已知序列时采样一个输出。
    pub(super) sample: bool,
    pub(super) prefill: usize,
    pub(super) decode: usize,
}

/// 构造器在策略返回后交给 Core 的结果。
#[derive(Default)]
pub(super) struct BuildOutcome {
    pub(super) planned: Vec<Planned>,
    /// 独占也放不下的请求及原因；Core 随后 release 并以 Failed 结束它们。
    pub(super) failed: Vec<(RequestId, String)>,
    /// 后端或策略错误：出现后不再返回候选，Core 丢弃本次规划并按 Core 级失败处理。
    pub(super) error: Option<InterfaceError>,
    pub(super) visited: usize,
    pub(super) lookups: usize,
    pub(super) preemptions: usize,
}

/// 绑定一次 `SchedulingPolicy::schedule` 的构造器。同步模式下没有在途批次。
///
/// 不限定两个队列的获取顺序，只保证：每个请求最多选入一次；被抢占的请求不再取出或
/// 选入；刚准入的请求不会再从 `next_running` 返回。
pub(super) struct StepBuilder<'a> {
    state: &'a mut CoreState,
    cache: &'a mut dyn ContextCache,
    left: BudgetLeft,
    initial: Budget,
    align: usize,
    checkpoint_align: Option<usize>,
    max_draft_tokens: usize,
    /// 两个队列各自的遍历位置；规划中请求移入、移出队列时同步修正。
    running_pos: usize,
    admission_pos: usize,
    fetched: HashSet<RequestId>,
    scheduled: HashSet<RequestId>,
    preempted: HashSet<RequestId>,
    out: BuildOutcome,
    lane: Option<LaneFilter<'a>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ChunkPolicy {
    PreferWhole,
    Chunked,
}

pub(super) struct LaneFilter<'a> {
    pub lane: Lane,
    pub inflight: &'a HashSet<RequestId>,
    pub reserved: &'a HashSet<RequestId>,
    pub chunking: ChunkPolicy,
}

impl Lane {
    pub(super) fn for_request(req: &RequestRuntime) -> Self {
        if req.computed >= req.prompt_len && req.tokens.len() - req.computed == 1 {
            Self::Decode
        } else {
            Self::Prefill
        }
    }
}

impl<'a> StepBuilder<'a> {
    pub(super) fn new(
        state: &'a mut CoreState,
        cache: &'a mut dyn ContextCache,
        budget: Budget,
        constraints: CacheConstraints,
        max_draft_tokens: usize,
    ) -> Self {
        Self {
            state,
            cache,
            left: BudgetLeft::new(budget),
            initial: budget,
            align: constraints.prefill_chunk_alignment,
            checkpoint_align: constraints.state_checkpoint_alignment,
            max_draft_tokens,
            running_pos: 0,
            admission_pos: 0,
            fetched: HashSet::new(),
            scheduled: HashSet::new(),
            preempted: HashSet::new(),
            out: BuildOutcome::default(),
            lane: None,
        }
    }

    pub(super) fn with_lane(mut self, lane: LaneFilter<'a>) -> Self {
        self.lane = Some(lane);
        self
    }

    fn running_eligible(&self, id: RequestId) -> bool {
        self.lane.as_ref().is_none_or(|filter| {
            !filter.inflight.contains(&id) && !filter.reserved.contains(&id) && Lane::for_request(&self.state.requests[&id]) == filter.lane
        })
    }

    pub(super) fn into_outcome(self) -> BuildOutcome {
        self.out
    }

    /// 记下第一个错误；之后所有调用都短路。
    fn fail(&mut self, error: impl Into<InterfaceError>) {
        if self.out.error.is_none() {
            self.out.error = Some(error.into());
        }
    }

    /// 把队列中的请求作为候选交给策略；不 lookup。
    fn fetch(&mut self, id: RequestId) -> Option<Candidate> {
        let Some(req) = self.state.requests.get(&id) else {
            self.fail(format!("internal: queued {id:?} has no request state"));
            return None;
        };
        let c = candidate(id, req);
        self.fetched.insert(id);
        self.out.visited += 1;
        Some(c)
    }

    /// 只对没有页表的 admission 请求调用。初版不缓存末位 logits，最后一个已知 token
    /// 总要重新计算，因此上限是 known - 1（§4.2）。
    fn lookup(&mut self, id: RequestId) -> Option<PrefixHit> {
        let req = self.state.requests.get(&id)?;
        let limit = req.tokens.len() - 1;
        self.out.lookups += 1;
        let context = req.context();
        let hit = self.cache.lookup(id.0, &context.namespace.0, context.token_ids, limit);
        if hit.tokens > limit {
            let tokens = hit.tokens;
            self.fail(format!(
                "lookup for {id:?} returned {tokens} tokens beyond the limit {limit}"
            ));
            return None;
        }
        if self
            .checkpoint_align
            .is_some_and(|align| hit.tokens % align != 0)
        {
            self.fail(format!(
                "lookup for {id:?} returned an unaligned state prefix"
            ));
            return None;
        }
        if let Some(hint) = hit.checkpoint_hint {
            if hint <= hit.tokens
                || hint > limit
                || !self.checkpoint_align.is_some_and(|align| hint % align == 0)
            {
                self.fail(format!(
                    "lookup for {id:?} returned invalid checkpoint hint {hint}"
                ));
                return None;
            }
        }
        Some(hit)
    }

    /// 从 running 移除并修正遍历位置。
    fn remove_running(&mut self, id: RequestId) {
        if let Some(i) = self.state.running.iter().position(|r| *r == id) {
            self.state.running.remove(i);
            if i < self.running_pos {
                self.running_pos -= 1;
            }
        }
    }

    /// 从 admission 移除并修正遍历位置。
    fn remove_admission(&mut self, id: RequestId) {
        if let Some(i) = self.state.admission.iter().position(|r| *r == id) {
            self.state.admission.remove(i);
            if i < self.admission_pos {
                self.admission_pos -= 1;
            }
        }
    }
}

fn candidate(id: RequestId, req: &RequestRuntime) -> Candidate {
    Candidate {
        request_id: id,
        prompt_tokens: req.prompt_len,
        known_tokens: req.tokens.len(),
        computed_tokens: req.computed,
        remaining_output_tokens: req.remaining_output(),
        inflight_batches: 0,
        pending_outputs: PendingTokens::NONE,
        schedulable: true,
    }
}

impl BatchBuilder for StepBuilder<'_> {
    fn has_room(&self) -> bool {
        self.out.error.is_none() && self.left.has_room()
    }

    fn max_draft_tokens(&self) -> usize {
        self.max_draft_tokens
    }

    fn next_running(&mut self) -> Option<Candidate> {
        if self.out.error.is_some() {
            return None;
        }
        // 本次准入的请求追加在 running 尾部，已在本批中，跳过。
        let id = loop {
            let id = *self.state.running.get(self.running_pos)?;
            self.running_pos += 1;
            if !self.scheduled.contains(&id) && self.running_eligible(id) {
                break id;
            }
        };
        self.fetch(id)
    }

    fn next_admission(&mut self) -> Option<Candidate> {
        if self.out.error.is_some() || self.lane.as_ref().is_some_and(|f| f.lane == Lane::Decode) {
            return None;
        }
        // 本次被抢占的请求插在队首、位于遍历位置之前，不会再取出。
        let id = *self.state.admission.get(self.admission_pos)?;
        self.admission_pos += 1;
        self.fetch(id)
    }

    fn schedule(&mut self, s: WorkSelection) -> ScheduleOutcome {
        let id = s.request_id;
        if self.out.error.is_some() || self.out.failed.iter().any(|(f, _)| *f == id) {
            return ScheduleOutcome::Failed;
        }
        let misuse = if self.preempted.contains(&id) {
            Some("after preempting it")
        } else if !self.fetched.contains(&id) {
            Some("which was not fetched")
        } else if self.scheduled.contains(&id) {
            Some("twice")
        } else if s.max_tokens == 0 {
            Some("with zero max_tokens")
        } else {
            None
        };
        if let Some(what) = misuse {
            self.fail(format!("policy error: selected {id:?} {what}"));
            return ScheduleOutcome::Failed;
        }
        let Some(req) = self.state.requests.get(&id) else {
            self.fail(format!("internal: selected {id:?} has no request state"));
            return ScheduleOutcome::Failed;
        };
        let (known, prompt, computed) = (req.tokens.len(), req.prompt_len, req.computed);
        let pending_checkpoint = req.checkpoint_hint;
        let admission = req.queue == QueueState::Admission;
        // 投机关闭：decode_mode 被忽略，一律按 Normal 规划（SchedulerConfig::speculative）。
        // admission 请求没有页表：在这里 lookup，紧接着 allocate，中间不夹其他分配，
        // 命中的前缀不会在采用前被驱逐；截不出范围时丢弃命中。
        let (start, hit, checkpoint_hint) = if admission {
            let Some(hit) = self.lookup(id) else {
                return ScheduleOutcome::Failed;
            };
            let checkpoint_hint = hit.checkpoint_hint;
            (hit.tokens, Some(hit), checkpoint_hint)
        } else {
            (computed, None, pending_checkpoint)
        };
        let Some(end) = self.left.clamp_end(start, known, prompt, s.max_tokens, self.align)
        else {
            return ScheduleOutcome::NoBudget;
        };
        // Preserve hard per-request limits even when the lane prefers whole prompts.
        let prefer_whole = self.lane.as_ref().is_some_and(|f| f.chunking == ChunkPolicy::PreferWhole);
        if prefer_whole && end < known && !self.out.planned.is_empty()
            && BudgetLeft::new(self.initial).clamp_end(start, known, prompt, s.max_tokens, self.align) == Some(known)
        {
            return ScheduleOutcome::NoBudget;
        }
        let whole_prefill = prefer_whole && end == known;
        let end = match self.checkpoint_align {
            Some(align) if !whole_prefill => checkpoint_end(start, end, known, prompt, align, checkpoint_hint),
            _ => end,
        };
        match self.cache.allocate(id.0, hit, end) {
            Err(e) => {
                self.fail(e);
                ScheduleOutcome::Failed
            }
            Ok(AllocateOutcome::Ready) => {
                let (prefill, decode) = self.left.charge(start, end, prompt);
                self.out.planned.push(Planned {
                    request_id: id,
                    start,
                    end,
                    sample: end == known,
                    prefill,
                    decode,
                });
                self.scheduled.insert(id);
                if admission {
                    // 分配成功即准入：admission → running 尾部，保持准入顺序（§2）。
                    self.remove_admission(id);
                    self.state.running.push_back(id);
                    if let Some(req) = self.state.requests.get_mut(&id) {
                        req.queue = QueueState::Running;
                        req.computed = start;
                        req.checkpoint_hint = checkpoint_hint;
                    }
                }
                ScheduleOutcome::Scheduled {
                    tokens: end - start,
                }
            }
            // §8.1：没有任何请求持有页表时仍放不下，即独占也放不下。
            Ok(AllocateOutcome::NoCapacity) if self.state.running.is_empty() => {
                let reason = "context does not fit in cache capacity".into();
                self.out.failed.push((id, reason));
                ScheduleOutcome::Failed
            }
            Ok(AllocateOutcome::NoCapacity) => ScheduleOutcome::NoCapacity,
            Ok(AllocateOutcome::Unsatisfiable) => {
                let reason = "context exceeds cache capacity".into();
                self.out.failed.push((id, reason));
                ScheduleOutcome::Failed
            }
        }
    }

    fn running_tail(&self) -> Option<RequestId> {
        if self.out.error.is_some() {
            return None;
        }
        // 同步模式下规划时没有在途批次，未选入本批的 running 请求都可抢占。
        let mut ids = self.state.running.iter().rev();
        if let Some(filter) = &self.lane {
            // Let active work complete before preempting over memory pressure.
            // With both lanes idle, either lane may release a waiting victim.
            if !filter.inflight.is_empty() {
                return None;
            }
        }
        ids.find(|id| !self.scheduled.contains(id)
            && self.lane.as_ref().is_none_or(|f| !f.reserved.contains(id))).copied()
    }

    fn preempt(&mut self, id: RequestId) -> bool {
        if self.out.error.is_some() {
            return false;
        }
        let running = self.state.requests.get(&id).map(|r| r.queue) == Some(QueueState::Running);
        if !running || self.scheduled.contains(&id) || self.lane.as_ref().is_some_and(|f| f.inflight.contains(&id) || f.reserved.contains(&id)) {
            self.fail(format!(
                "policy error: preempt {id:?} which is not an unscheduled running request"
            ));
            return false;
        }
        if let Err(e) = self.cache.release(id.0) {
            self.fail(e);
            return false;
        }
        self.remove_running(id);
        // 放回 admission 队首（§2），遍历位置随之后移，本次规划不再取出它。
        self.state.admission.push_front(id);
        self.admission_pos += 1;
        if let Some(req) = self.state.requests.get_mut(&id) {
            req.queue = QueueState::Admission;
            req.computed = 0;
            req.checkpoint_hint = None;
        }
        self.preempted.insert(id);
        self.out.preemptions += 1;
        true
    }
}
