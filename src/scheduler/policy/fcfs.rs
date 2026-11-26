//! 默认策略：running 优先 + admission FCFS + chunked prefill（设计文档 §5）。

use super::{BatchBuilder, Budget, ScheduleOutcome, SchedulingPolicy, WorkSelection};
use crate::scheduler::{types::RequestId, execution::DecodeMode};

/// 默认调度策略，持有固定的每批 [`Budget`]；循环结构与 vLLM V1 `Scheduler.schedule` 相同。
/// 以下顺序与停止规则都是本策略的选择，[`BatchBuilder`] 不强制：
///
/// - 先按准入顺序为 running 中每个请求选入一段：稳态 decode 一个位置，或 prefill /
///   历史回放的一个 chunk。预算截不出范围的跳过，继续看下一个；
/// - 容量不足时抢占 running 尾部（可能就是它自己）后重试；
/// - 本步没有抢占时，再按 admission 顺序准入（被抢占请求在队首）；第一个因预算或容量
///   选不上的请求处停止，不让后面的请求越过它，也不再为后面的请求 lookup。
///   admission 请求不触发抢占。
///
/// 只产生 [`DecodeMode::Normal`]；投机深度选择留待投机实现时加入。
#[derive(Clone, Debug)]
pub struct FcfsPolicy {
    budget: Budget,
}

impl FcfsPolicy {
    /// `total_tokens` 与 `max_requests` 须大于零，否则 Core 把它判为非法。
    /// `prefill_tokens` 小于 Cache 的 prefill 对齐时，长 prompt 永远无法切出中间 chunk。
    pub fn new(budget: Budget) -> Self {
        Self { budget }
    }
}

impl SchedulingPolicy for FcfsPolicy {
    fn budget(&mut self) -> Budget {
        self.budget
    }

    fn schedule(&mut self, batch: &mut dyn BatchBuilder) {
        let mut preempted = false;
        while batch.has_room() {
            let Some(c) = batch.next_running() else {
                break;
            };
            if !c.schedulable {
                continue;
            }
            while batch.schedule(selection(c.request_id)) == ScheduleOutcome::NoCapacity {
                let Some(victim) = batch.running_tail() else {
                    break;
                };
                preempted |= batch.preempt(victim);
                if victim == c.request_id {
                    break;
                }
            }
        }
        // 与 vLLM 一致：本步发生过抢占时不准入，被抢占者留在 admission 队首。
        if preempted {
            return;
        }
        while batch.has_room() {
            let Some(c) = batch.next_admission() else {
                break;
            };
            match batch.schedule(selection(c.request_id)) {
                ScheduleOutcome::Scheduled { .. } | ScheduleOutcome::Failed => {}
                ScheduleOutcome::NoBudget | ScheduleOutcome::NoCapacity => break,
            }
        }
    }
}

/// 计算上限交给 Core 按剩余预算截短。
fn selection(request_id: RequestId) -> WorkSelection {
    WorkSelection {
        request_id,
        max_tokens: usize::MAX,
        decode_mode: DecodeMode::Normal,
    }
}
