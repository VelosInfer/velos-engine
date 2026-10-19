//! Scheduler 拥有请求表、三个队列和执行循环；Engine 不调用 step。

use std::{
    sync::mpsc::{Receiver, Sender},
    time::Duration,
};

use super::{
    cache::ContextCacheGateway,
    policy::SchedulingPolicy,
    types::{GenerationRequest, InterfaceResult, RequestId, TokenId, TokenLogprobs},
    worker::WorkerExecutor,
};

#[derive(Clone, Debug)]
pub enum SchedulerCommand {
    Submit(GenerationRequest),
    /// 仅用于已接受且正在 blocked 队列等待 prompt 的请求。
    ProvidePrompt {
        request_id: RequestId,
        token_ids: Vec<TokenId>,
    },
    /// 在下一个 batch 边界生效，不打断正在执行的同步 batch；
    /// 最坏延迟约为一个 batch 的执行时间，可由策略 Budget 的 prefill_tokens 限制。
    Cancel(RequestId),
    /// 在当前同步批次结束后取消剩余请求并退出。
    Shutdown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FinishReason {
    StopToken,
    Length,
    Cancelled,
    Shutdown,
    Failed(String),
}

/// 每个已执行批次一条的调度指标，供 Engine 侧 Observability 汇总。
/// 只描述逻辑工作量和耗时，不含页表、显存等后端细节。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepStats {
    /// 本批执行的请求数。
    pub batch_requests: usize,
    /// 本批已知 token 中属于 prompt 的计算位置数。
    pub prefill_tokens: usize,
    /// 本批 prompt 之后的已知 token 计算位置数（decode 与历史回放）。
    pub decode_tokens: usize,
    /// Worker 报告的目标模型实际计算位置总数，含被拒绝的草稿验证位置。
    pub verified_tokens: usize,
    /// 本批确认并发布的输出 token 数。
    pub accepted_tokens: usize,
    /// 形成本批的所有决策轮次中，策略获取的候选数。
    pub candidates_visited: usize,
    /// 同上，Core 调用 lookup 的次数。
    pub lookups: usize,
    /// 形成本批之前发生的抢占次数。
    pub preemptions: usize,
    /// 从开始规划到 reserve 成功的耗时（含重新规划）。
    pub schedule_time: Duration,
    /// worker.execute 耗时。
    pub execute_time: Duration,
}

#[derive(Clone, Debug)]
pub enum SchedulerEvent {
    /// 只发布已经 cache commit 确认且已追加到逻辑历史的 token。
    /// 投机 accepted 序列按顺序拆成多个 Token 事件。
    Token {
        request_id: RequestId,
        token_id: TokenId,
        /// 仅在请求 `SamplingParams.logprobs` 为 Some 时存在。
        logprobs: Option<TokenLogprobs>,
    },
    /// 正常运行且清理成功时，每个已接受请求恰好一次。
    /// 同一请求的 Token 总在 Finished 之前；run Err 时由 Engine 结束未完成请求。
    Finished {
        request_id: RequestId,
        reason: FinishReason,
    },
    /// 拒绝 Submit / ProvidePrompt；不终止同 ID 的既有请求。
    CommandRejected {
        request_id: RequestId,
        message: String,
    },
    /// 每个成功 commit 的批次一条，在该批 Token / Finished 事件之后发送。
    StepStats(StepStats),
}

/// 初版：单进程、单 Worker、单 batch in flight、同步 Cache / Worker。
/// 依赖在执行线程创建；不要求 Engine 的 Model / Module 实现 Send。
/// runtime 生命周期允许 Worker 持有 Model<'runtime> 的权重借用。
///
/// 只有这一个实现，因此是具体类型而非 trait。请求表与三个队列为私有状态，
/// 随调度循环实现时加入（见 `docs/scheduler-design.md` §2）。
// 调度循环实现前，依赖字段只被构造、尚未读取。
#[allow(dead_code)]
pub struct SchedulerCore<'runtime> {
    cache: Box<dyn ContextCacheGateway + 'runtime>,
    worker: Box<dyn WorkerExecutor + 'runtime>,
    policy: Box<dyn SchedulingPolicy + 'runtime>,
}

impl<'runtime> SchedulerCore<'runtime> {
    /// 校验依赖给出的静态约束（如 prefill 对齐大于零），不合法时返回 Err。
    pub fn new(
        cache: Box<dyn ContextCacheGateway + 'runtime>,
        worker: Box<dyn WorkerExecutor + 'runtime>,
        policy: Box<dyn SchedulingPolicy + 'runtime>,
    ) -> InterfaceResult<Self> {
        if cache.constraints().prefill_chunk_alignment == 0 {
            return Err("CacheConstraints.prefill_chunk_alignment must be > 0".into());
        }
        Ok(Self {
            cache,
            worker,
            policy,
        })
    }

    /// Engine 通常在专用线程调用一次 run，通过标准库通道发送命令、接收事件。
    /// run 自己完成 lookup -> 策略 -> reserve -> execute -> commit -> 输出。
    /// 命令通道关闭等同 Shutdown；空闲时阻塞等待命令，不忙轮询。
    ///
    /// 调度循环尚未实现，当前直接返回 Err，不 panic。
    pub fn run(
        &mut self,
        commands: Receiver<SchedulerCommand>,
        events: Sender<SchedulerEvent>,
    ) -> InterfaceResult<()> {
        drop((commands, events));
        Err("SchedulerCore::run is not implemented yet (docs/scheduler-design.md §8)".into())
    }
}
