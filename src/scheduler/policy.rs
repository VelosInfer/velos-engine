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

/// Core 提供的按需只读候选视图，绑定一次 `decide` 调用。
///
/// 每次 `next_*` 才对该请求调用一次 `ContextCacheGateway::lookup` 并构造 [`Candidate`]；
/// 策略预算用尽后停止获取，后续请求不会被 lookup。每个队列按顺序只遍历一次。
///
/// lookup 错误不交给策略：
/// - 单请求错误：Core 记下该请求并跳过，继续返回下一个候选；`decide` 返回后 Core
///   release 该请求并发送 `Finished { Failed }`，不影响其他请求。
/// - 后端错误：Core 记下错误，之后所有 `next_*` 返回 `None`；`decide` 返回后 Core
///   丢弃本次决定，按 Core 级失败处理。
///
/// 因此 `None` 可能表示队列取完，也可能表示后端已失败；策略无需区分。
pub trait CandidateSource {
    /// running 队列的下一个候选，保持准入顺序。
    fn next_running(&mut self) -> Option<Candidate>;

    /// admission 队列的下一个候选：先是被抢占请求（后抢占者在前），再按入队顺序的新请求。
    fn next_admission(&mut self) -> Option<Candidate>;

    /// running 队列尾部请求，供选择抢占受害者；不触发 lookup。
    fn running_tail(&self) -> Option<RequestId>;
}

pub struct PolicyInput<'a> {
    /// 按需候选；`Run.selections` 只能包含本次 `decide` 中已获取的候选。
    pub candidates: &'a mut dyn CandidateSource,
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
    /// 仅选择 running 中的请求；Core 安全 release 后移到 admission 队首。
    Preempt(RequestId),
    /// 当前没有可执行工作；只在确实需要新的 Engine 命令时返回。
    Wait,
}

pub trait SchedulingPolicy {
    /// 不直接访问 Cache / Worker，不修改权威请求状态；只通过 `input.candidates` 按需取候选。
    /// 策略边取边扣计划预算，total 用尽或 max_requests 已满时停止获取。
    /// 策略使用自身的 Budget 配置生成 Run 决定；Core 负责合法范围、预算扣账及重复请求校验。
    /// 选择未获取过的请求、抢占非 running 请求属于策略错误。
    /// 例如具体策略可以保存 `budget: Budget` 字段，并在每次决定中返回它或计算出的有效预算。
    fn decide(&mut self, input: PolicyInput<'_>) -> SchedulingDecision;
}
