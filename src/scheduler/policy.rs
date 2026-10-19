//! Policy 自己持有 Budget，并统一决定排序、切片和抢占。

use super::{cache::CacheConstraints, types::RequestId, worker::DecodeMode};

/// 每个执行批次的目标模型硬预算；投机按最大验证位置预扣，拒绝草稿也消耗预算。
/// 不统计缓存命中或 Worker 内部 draft 模型成本。
/// total、prefill、decode 是同时生效的上限，total 不要求等于后两者上限之和。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub total_tokens: usize,
    pub prefill_tokens: usize,
    pub decode_tokens: usize,
    pub max_requests: usize,
}

/// 一次 lookup 后的只读候选。ready_tokens 只是提示，reserve 最终确认。
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub request_id: RequestId,
    pub prompt_tokens: usize,
    /// prompt + 已确认输出；未采样的未来 token 不在此计数中。
    pub known_tokens: usize,
    pub ready_tokens: usize,
    pub remaining_output_tokens: usize,
}

pub struct PolicyInput<'a> {
    /// 保持准入顺序。
    pub running: &'a [Candidate],
    /// 新请求和被抢占请求，默认按入队顺序。
    pub admission: &'a [Candidate],
    /// 与策略自有 Budget 一起约束 prefill 切片，不暴露后端页表或布局。
    pub cache_constraints: CacheConstraints,
    /// 来自 WorkerExecutor::max_draft_tokens()；0 时策略只能得到普通执行。
    pub max_draft_tokens: usize,
    /// 上次 reserve 因容量不足失败的请求；可据此选择一个抢占受害者。
    /// None 不代表存在空闲物理容量。
    pub capacity_blocked: Option<RequestId>,
}

#[derive(Clone, Copy, Debug)]
pub struct WorkSelection {
    pub request_id: RequestId,
    /// 本项目标模型计算上限，包含已知 token 与草稿验证位置。
    /// Core 根据剩余 Budget 截短，优先保证已知范围，余量才用于投机。
    pub max_tokens: usize,
    /// Core 结合 Worker 能力、剩余输出量及 Budget 限制投机深度；不满足时降为 Normal。
    pub decode_mode: DecodeMode,
}

#[derive(Clone, Debug)]
pub enum SchedulingDecision {
    Run {
        /// 由策略对象根据自己的 Budget 配置产生的本批有效预算。
        selections: Vec<WorkSelection>,
        budget: Budget,
    },
    /// 仅选择 running 中的请求；Core 安全 release 后移回 admission。
    Preempt(RequestId),
    /// 当前没有可执行工作；只在确实需要新的 Engine 命令时返回。
    Wait,
}

pub trait SchedulingPolicy {
    /// 不访问 Cache / Worker，不修改权威请求状态。
    /// 策略使用自身的 Budget 配置生成 Run 决定；Core 负责合法范围、预算扣账及重复请求校验。
    /// 例如具体策略可以保存 `budget: Budget` 字段，并在每次决定中返回它或计算出的有效预算。
    fn decide(&mut self, input: PolicyInput<'_>) -> SchedulingDecision;
}
