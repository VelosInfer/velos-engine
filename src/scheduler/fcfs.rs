//! 默认策略：running 优先 + admission FCFS + chunked prefill（设计文档 §5）。

use super::{
    budget::BudgetLeft,
    policy::{Budget, Candidate, PolicyInput, SchedulingDecision, SchedulingPolicy, WorkSelection},
    worker::DecodeMode,
};

/// 默认调度策略，持有固定的每批 [`Budget`]。
///
/// - 先按准入顺序为 running 中每个请求规划一段：稳态 decode 一个位置，或 prefill /
///   历史回放的一个 chunk；
/// - 预算有余时再按 admission 顺序准入（被抢占请求在队首）；
/// - 上次 reserve 容量不足的请求若在 running 中，抢占 running 尾部（可能就是它自己）；
///   若在 admission 中，本轮只准入排在它之前的请求，暂缓它及之后的新准入。
///
/// 只产生 [`DecodeMode::Normal`]；投机深度选择留待投机实现时加入。
#[derive(Clone, Debug)]
pub struct FcfsPolicy {
    budget: Budget,
}

impl FcfsPolicy {
    /// `total_tokens` 与 `max_requests` 须大于零，否则 Core 把它返回的决定判为非法。
    /// `prefill_tokens` 小于 Cache 的 prefill 对齐时，长 prompt 永远无法切出中间 chunk。
    pub fn new(budget: Budget) -> Self {
        Self { budget }
    }

    pub fn budget(&self) -> Budget {
        self.budget
    }
}

impl SchedulingPolicy for FcfsPolicy {
    fn decide(&mut self, input: PolicyInput<'_>) -> SchedulingDecision {
        let align = input.cache_constraints.prefill_chunk_alignment;
        let blocked = input.capacity_blocked;
        let mut left = BudgetLeft::new(self.budget);
        let mut selections = Vec::new();

        let mut blocked_is_running = false;
        while left.has_room() {
            let Some(c) = input.candidates.next_running() else {
                break;
            };
            blocked_is_running |= Some(c.request_id) == blocked;
            select(&mut left, &mut selections, &c, align);
        }
        if blocked_is_running && let Some(victim) = input.candidates.running_tail() {
            return SchedulingDecision::Preempt(victim);
        }

        while left.has_room() {
            let Some(c) = input.candidates.next_admission() else {
                break;
            };
            if Some(c.request_id) == blocked {
                // 暂缓它及之后的准入。本批为空时：有可抢占的 running 就腾出容量，
                // 否则单独尝试它，若仍放不下 Core 会按"独占也放不下"结束它（§8.1）。
                if selections.is_empty() {
                    if let Some(victim) = input.candidates.running_tail() {
                        return SchedulingDecision::Preempt(victim);
                    }
                    select(&mut left, &mut selections, &c, align);
                }
                break;
            }
            select(&mut left, &mut selections, &c, align);
        }

        if selections.is_empty() {
            SchedulingDecision::Wait
        } else {
            SchedulingDecision::Run {
                selections,
                budget: self.budget,
            }
        }
    }
}

/// 预算允许时选入候选并扣减计划预算；得不到非空范围则跳过。
fn select(left: &mut BudgetLeft, selections: &mut Vec<WorkSelection>, c: &Candidate, align: usize) {
    if !c.schedulable {
        return;
    }
    let start = c.ready_tokens;
    if let Some(end) = left.clamp_end(start, c.known_tokens, c.prompt_tokens, usize::MAX, align) {
        left.charge(start, end, c.prompt_tokens);
        selections.push(WorkSelection {
            request_id: c.request_id,
            max_tokens: end - start,
            decode_mode: DecodeMode::Normal,
        });
    }
}
