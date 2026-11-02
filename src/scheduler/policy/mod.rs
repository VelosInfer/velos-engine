//! Policy 自己持有 Budget，决定取哪些请求、按什么顺序选入、切片上限与抢占（设计文档 §5）。

pub mod fcfs;

use super::{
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

/// 策略取得的只读候选。
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub request_id: RequestId,
    pub prompt_tokens: usize,
    /// prompt + 已确认输出；不含在途批次将产出的 token。
    pub known_tokens: usize,
    /// Core 记录的已计算数。running 请求即本项起点；admission 请求没有页表，恒为 0，
    /// 可复用前缀由 [`BatchBuilder::schedule`] 选入时 lookup。
    pub computed_tokens: usize,
    /// 已扣除在途输出上限（`pending_outputs.max`）后的剩余输出数，可能为 0：
    /// 为 0 表示在途批次可能已用尽长度，本轮不应再选它。
    pub remaining_output_tokens: usize,
    /// 该请求尚未 wait 的在途批次数；同步模式恒为 0。
    pub inflight_batches: usize,
    /// 在途批次将产出的输出个数区间；同步模式恒为 [`PendingTokens::NONE`]。
    pub pending_outputs: PendingTokens,
    /// Core 是否允许本轮为它规划下一批。同步模式恒为 true；异步模式下为 false 的情况
    /// 见设计文档 §4.5，均为暂时状态，不改变队列。选择 `false` 的候选属于策略错误。
    pub schedulable: bool,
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

/// [`BatchBuilder::schedule`] 的结果。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleOutcome {
    /// 已选入本批并分配好槽位，计算 `tokens` 个位置。
    Scheduled { tokens: usize },
    /// 剩余预算截不出非空范围；未分配，请求状态不变。
    NoBudget,
    /// 容量不足；未分配，请求状态不变。可抢占后重试，或停止选入。
    NoCapacity,
    /// 不要再选它：独占也放不下（本步结束后 Core 以 `Failed` 结束它），
    /// 或本次规划已因后端 / 策略错误作废（之后所有 `next_*` 返回 `None`）。
    Failed,
}

/// Core 为一个批次提供的构造器，绑定一次 [`SchedulingPolicy::schedule`] 调用。
///
/// 取候选不 lookup，只返回元数据；策略可以按任意顺序、交错地从两个队列获取，
/// 先取后选、排序后再选都可以。每个队列只顺序遍历一次。
/// 选入时 Core 一次做完：admission 请求 lookup → 按剩余 Budget 截短、对齐 → allocate
/// → 扣账，因此 lookup 结果不会在采用前因其他分配失效（与 vLLM V1 相同）。
///
/// Core 只保证：每个请求每步最多选入一次；本步被抢占的请求不再取出、不能再选入；
/// 本步准入的请求不会再从 `next_running` 返回。策略错误（选择未获取、已选入或已抢占的
/// 请求，零长度选择，抢占非法请求）使本次规划作废，策略返回后 run 以错误结束。
pub trait BatchBuilder {
    /// total 预算未用尽且 request 名额未满。
    fn has_room(&self) -> bool;

    /// 来自 `WorkerCapabilities::max_draft_tokens`；投机关闭时为 0。
    fn max_draft_tokens(&self) -> usize;

    /// running 队列的下一个请求，保持准入顺序；跳过本步准入的请求。
    fn next_running(&mut self) -> Option<Candidate>;

    /// admission 队列的下一个请求：先是被抢占请求（后抢占者在前），再按入队顺序的新请求；
    /// 跳过本步被抢占的请求。
    fn next_admission(&mut self) -> Option<Candidate>;

    /// 选入一个已取得的候选：admission 请求先 lookup；Core 截短、对齐、分配槽位并扣账，
    /// admission 请求分配成功即移入 running 尾部。
    fn schedule(&mut self, selection: WorkSelection) -> ScheduleOutcome;

    /// running 尾部尚未选入本批的请求（可能就是刚 `NoCapacity` 的候选自身），供选择抢占
    /// 受害者；不触发 lookup。
    fn running_tail(&self) -> Option<RequestId>;

    /// 抢占一个尚未选入本批的 running 请求：release 后放回 admission 队首，已计算数清零。
    /// 任何时候都可调用。返回 false 表示策略错误或后端错误，本次规划已作废。
    fn preempt(&mut self, request_id: RequestId) -> bool;
}

pub trait SchedulingPolicy {
    /// 本批有效 Budget，可以是固定配置或按内部状态计算；Core 每次规划前调用一次。
    fn budget(&mut self) -> Budget;

    /// 通过 `batch` 按需取候选、逐个选入、必要时抢占。不直接访问 Cache / Worker，
    /// 不修改权威请求状态。什么都不选入时，若本次没有抢占也没有请求失败，而 running /
    /// admission 仍非空，Core 视为策略错误。
    fn schedule(&mut self, batch: &mut dyn BatchBuilder);
}
