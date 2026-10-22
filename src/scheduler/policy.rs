//! Policy 自己持有 Budget，并统一决定排序、切片和抢占。

use super::{
    cache::CacheConstraints,
    types::{PendingTokens, RequestId},
    worker::DecodeMode,
};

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
    /// prompt + 已确认输出；不含在途批次将产出的 token。
    pub known_tokens: usize,
    /// 有效前沿（已 commit）。有在途批次时，下一批起点由 Core 按在途前沿计算，
    /// 策略不必自行推算。
    pub ready_tokens: usize,
    /// 已扣除在途输出上限（`pending_outputs.max`）后的剩余输出数，可能为 0：
    /// 为 0 表示在途批次可能已用尽长度，本轮不应再选它。
    pub remaining_output_tokens: usize,
    /// 该请求尚未 wait 的在途批次数；同步模式恒为 0。
    pub inflight_batches: usize,
    /// 在途批次将产出的输出个数区间；同步模式恒为 [`PendingTokens::NONE`]。
    pub pending_outputs: PendingTokens,
    /// Core 是否允许本轮为它规划下一批。同步模式恒为 true。异步模式下为 false 的情况
    /// （设计文档 §4.5）：
    /// - 在途批次中有该请求的不采样项（prefill 中间 chunk），下一批无法接续；
    /// - 在途投机（`pending_outputs.min < max`）且 Worker 不支持 `optimistic_positions`，
    ///   该请求等前一批 wait 后再规划；
    /// - `remaining_output_tokens == 0`，在途批次可能已用尽输出长度；
    /// - 已判定结束（stop / 长度 / 取消），仅等在途批次清理（§2）。
    ///
    /// 均为暂时状态，不改变队列；相关在途批次 wait 后可能恢复为 true。
    /// 策略选择 `schedulable == false` 的候选属于策略错误。
    pub schedulable: bool,
}

/// Core 提供的按需只读候选视图，绑定一次 `decide` 调用。
///
/// 每次 `next_*` 才对该请求调用一次 `ContextCacheManager::lookup` 并构造 [`Candidate`]；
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
    /// 只返回没有在途批次的请求（从尾部向前找第一个），全部在途时为 None。
    fn running_tail(&self) -> Option<RequestId>;
}

pub struct PolicyInput<'a> {
    /// 按需候选；`Run.selections` 只能包含本次 `decide` 中已获取的候选。
    pub candidates: &'a mut dyn CandidateSource,
    /// 与策略自有 Budget 一起约束 prefill 切片，不暴露后端页表或布局。
    pub cache_constraints: CacheConstraints,
    /// 来自 WorkerCapabilities::max_draft_tokens；0 时策略只能得到普通执行。
    pub max_draft_tokens: usize,
    /// 上次 reserve 因容量不足失败的请求；可据此选择一个抢占受害者。
    /// None 不代表存在空闲物理容量。
    pub capacity_blocked: Option<RequestId>,
    /// 当前在途批次数（不含本次将规划的批次）；同步模式下规划时恒为 0。
    pub inflight_batches: usize,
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
    /// 仅选择 running 中且没有在途批次的请求；Core 安全 release 后移到 admission 队首。
    Preempt(RequestId),
    /// 当前没有可执行工作；只在确实需要新的 Engine 命令时返回。
    /// 异步模式下若仍有在途批次，Core 改为 wait 最早的在途批次，而不阻塞等命令。
    Wait,
}

pub trait SchedulingPolicy {
    /// 不直接访问 Cache / Worker，不修改权威请求状态；只通过 `input.candidates` 按需取候选。
    /// 策略边取边扣计划预算，total 用尽或 max_requests 已满时停止获取。
    /// 策略使用自身的 Budget 配置生成 Run 决定；Core 负责合法范围、预算扣账及重复请求校验。
    /// 选择未获取过或 `schedulable == false` 的请求、抢占非 running 或在途请求属于策略错误。
    /// 例如具体策略可以保存 `budget: Budget` 字段，并在每次决定中返回它或计算出的有效预算。
    fn decide(&mut self, input: PolicyInput<'_>) -> SchedulingDecision;
}
