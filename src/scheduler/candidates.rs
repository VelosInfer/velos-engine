//! Core 对 [`CandidateSource`] 的实现：按需 lookup，记录错误与统计（设计文档 §5.2、§5.3）。

use std::collections::{HashMap, VecDeque};

use super::{
    cache::{ContextCacheManager, LookupError},
    policy::{Candidate, CandidateSource},
    request::RequestRuntime,
    types::{InterfaceError, PendingTokens, RequestId},
};

/// 绑定一次 `decide` 的候选视图。同步模式下没有在途批次，在途字段恒为空。
pub(super) struct CandidateView<'a> {
    requests: &'a HashMap<RequestId, RequestRuntime>,
    running: &'a VecDeque<RequestId>,
    admission: &'a VecDeque<RequestId>,
    cache: &'a mut dyn ContextCacheManager,
    running_pos: usize,
    admission_pos: usize,
    outcome: LookupOutcome,
}

/// 视图在 `decide` 返回后交给 Core 的结果。
#[derive(Default)]
pub(super) struct LookupOutcome {
    /// 本次已交给策略的候选；`Run.selections` 只能引用这些请求。
    pub(super) fetched: HashMap<RequestId, Candidate>,
    /// 请求级 lookup 错误：这些请求已被跳过，Core 随后以 Failed 结束它们。
    pub(super) request_errors: Vec<(RequestId, InterfaceError)>,
    /// 后端级错误：出现后视图不再返回候选，Core 丢弃本次决定。
    pub(super) backend_error: Option<InterfaceError>,
    pub(super) visited: usize,
    pub(super) lookups: usize,
}

impl<'a> CandidateView<'a> {
    pub(super) fn new(
        requests: &'a HashMap<RequestId, RequestRuntime>,
        running: &'a VecDeque<RequestId>,
        admission: &'a VecDeque<RequestId>,
        cache: &'a mut dyn ContextCacheManager,
    ) -> Self {
        Self {
            requests,
            running,
            admission,
            cache,
            running_pos: 0,
            admission_pos: 0,
            outcome: LookupOutcome::default(),
        }
    }

    pub(super) fn into_outcome(self) -> LookupOutcome {
        self.outcome
    }

    /// lookup 一个请求。None 表示它被跳过（请求级错误）或后端已失败。
    fn fetch(&mut self, id: RequestId) -> Option<Candidate> {
        let Some(req) = self.requests.get(&id) else {
            self.outcome.backend_error =
                Some(format!("internal: queued {id:?} has no request state").into());
            return None;
        };
        let known = req.tokens.len();
        // 初版不缓存末位 logits，最后一个已知 token 总要重新计算（§4.2）。
        let limit = known - 1;
        self.outcome.lookups += 1;
        match self.cache.lookup(id, req.context(), limit) {
            Ok(coverage) if coverage.ready_tokens <= limit => {
                let candidate = Candidate {
                    request_id: id,
                    prompt_tokens: req.prompt_len,
                    known_tokens: known,
                    ready_tokens: coverage.ready_tokens,
                    remaining_output_tokens: req.remaining_output(),
                    inflight_batches: 0,
                    pending_outputs: PendingTokens::NONE,
                    schedulable: true,
                };
                self.outcome.visited += 1;
                self.outcome.fetched.insert(id, candidate);
                Some(candidate)
            }
            Ok(coverage) => {
                self.outcome.backend_error = Some(
                    format!(
                        "lookup for {id:?} returned ready_tokens {} beyond the limit {limit}",
                        coverage.ready_tokens
                    )
                    .into(),
                );
                None
            }
            Err(LookupError::Request(e)) => {
                self.outcome.request_errors.push((id, e));
                None
            }
            Err(LookupError::Backend(e)) => {
                self.outcome.backend_error = Some(e);
                None
            }
        }
    }
}

impl CandidateSource for CandidateView<'_> {
    fn next_running(&mut self) -> Option<Candidate> {
        while self.outcome.backend_error.is_none() {
            let id = *self.running.get(self.running_pos)?;
            self.running_pos += 1;
            if let Some(c) = self.fetch(id) {
                return Some(c);
            }
        }
        None
    }

    fn next_admission(&mut self) -> Option<Candidate> {
        while self.outcome.backend_error.is_none() {
            let id = *self.admission.get(self.admission_pos)?;
            self.admission_pos += 1;
            if let Some(c) = self.fetch(id) {
                return Some(c);
            }
        }
        None
    }

    fn running_tail(&self) -> Option<RequestId> {
        // 同步模式下规划时没有在途批次，尾部请求总可抢占。
        self.running.back().copied()
    }
}
