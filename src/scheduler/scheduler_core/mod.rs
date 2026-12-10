//! Scheduler 拥有请求表、三个队列、在途批次队列和执行循环；Engine 不调用 step。
//!
//! Core 的私有实现都在本目录的私有子模块里：
//! - `state`：请求表与三个队列；
//! - `core_loop`：命令处理、请求结束与失败清理；
//! - `step`：一个批次的规划、执行与提交；
//! - `execute`：把批次交给 `StepRunner`：核对页表、组装、执行、整理结果；
//! - `builder`：交给策略的 `BatchBuilder` 实现，选入时 lookup、截短、allocate；
//! - `budget`：本批剩余预算与已知范围截短。
//!
//! `core_loop` 与 `step` 作为子模块可以直接访问 [`SchedulerCore`] 的私有字段。

mod budget;
mod builder;
mod core_loop;
mod execute;
mod pd;
mod state;
mod step;

use std::{
    num::NonZeroUsize,
    sync::mpsc::{Receiver, RecvError, Sender, TryRecvError},
    time::Duration,
};

use super::{
    policy::SchedulingPolicy,
    types::{GenerationRequest, InterfaceResult, RequestId, TokenId, TokenLogprobs},
};
use crate::kv_cache::ContextCache;
use crate::runner::StepRunner;
pub(crate) use pd::{PdRunners, PdStreams};
use state::CoreState;

/// Core 的运行模式配置。默认同步。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// 同时在途（已 launch、未 wait）的批次上限。
    /// - 1：同步。launch 后立即 wait，行为与逐批执行完全一致，所有在途相关字段为空。
    /// - ≥ 2：异步流水线。wait 前一批时已规划并 launch 下一批，用 CPU 调度开销
    ///   覆盖 GPU 执行时间。尚未实现，`new` 对 ≥ 2 返回 Err。
    pub max_inflight_batches: NonZeroUsize,
    /// 投机解码开关，默认关闭。
    /// - 关闭：Core 交给策略的 `max_draft_tokens` 恒为 0，策略返回的 `Speculative`
    ///   一律降为 Normal，只有 Normal 项交给 runner。
    /// - 开启：投机路径尚未实现，`new` 对开启返回 Err。
    pub speculative: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_inflight_batches: NonZeroUsize::MIN,
            speculative: false,
        }
    }
}

impl SchedulerConfig {
    pub fn is_async(&self) -> bool {
        self.max_inflight_batches.get() > 1
    }
}

#[derive(Clone, Debug)]
pub enum SchedulerCommand {
    Submit(GenerationRequest),
    /// 仅用于已接受且正在 blocked 队列等待 prompt 的请求。
    ProvidePrompt {
        request_id: RequestId,
        token_ids: Vec<TokenId>,
    },
    /// 在下一个 batch 边界生效，不打断已 launch 的批次；该请求在途批次的结果被丢弃。
    /// 最坏延迟约为一个 batch 的执行时间，可由策略 Budget 的 prefill_tokens 限制。
    Cancel(RequestId),
    /// 不再规划新批次；等待全部在途批次结束后取消剩余请求并退出。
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
    /// 形成本批的所有规划轮次中，策略获取的候选数。
    pub candidates_visited: usize,
    /// 同上，Core 调用 lookup 的次数；只有 admission 请求会 lookup。
    pub lookups: usize,
    /// 形成本批之前发生的抢占次数。
    pub preemptions: usize,
    /// 本批中结果被标为 discarded 的请求数（仅异步模式可能非零）。
    pub discarded_requests: usize,
    /// 本批 launch 时的在途批次数（不含本批）；同步模式恒为 0。
    pub inflight_at_launch: usize,
    /// 从开始规划到 prepare 完成、launch 开始前的耗时（含重新规划）。
    pub schedule_time: Duration,
    /// 从 launch 开始到 wait 返回的耗时，包含同步 Worker 在 launch 内的执行。
    pub execute_time: Duration,
    /// wait 调用的耗时；同步 Worker 在 launch 中执行，不能单凭此值推断异步重叠。
    pub wait_time: Duration,
}

#[derive(Clone, Debug)]
pub enum SchedulerEvent {
    /// 只发布已经校验、计入已计算数且已追加到逻辑历史的 token。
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
    /// 每个成功执行的批次一条，在该批 Token / Finished 事件之后发送。
    StepStats(StepStats),
}

/// 单进程、单 runner、同步 Cache；在途批次数由 [`SchedulerConfig`] 决定（默认 1，即同步）。
/// 依赖在执行线程创建；不要求 Engine 的 Model / Module 实现 Send。
/// runtime 生命周期允许 runner 持有 Model<'runtime> 的权重借用。
///
/// 只有这一个实现，因此是具体类型而非 trait。请求表与三个队列为私有状态
/// （见 `docs/scheduler-design.md` §2、§8）；当前只实现同步、关投机的循环。
pub struct SchedulerCore<'runtime> {
    cache: Box<dyn ContextCache + 'runtime>,
    runner: Option<Box<dyn StepRunner + 'runtime>>,
    policy: Box<dyn SchedulingPolicy + 'runtime>,
    state: CoreState,
}

impl<'runtime> SchedulerCore<'runtime> {
    /// 校验依赖给出的静态约束，不合法时返回 Err：
    /// - prefill 对齐大于零；
    /// - 尚未实现的模式（异步流水线、投机开关打开）直接拒绝。
    pub fn new(
        config: SchedulerConfig,
        cache: Box<dyn ContextCache + 'runtime>,
        runner: Box<dyn StepRunner + 'runtime>,
        policy: Box<dyn SchedulingPolicy + 'runtime>,
    ) -> InterfaceResult<Self> {
        Self::with_runner(config, cache, Some(runner), policy)
    }

    pub(crate) fn new_partitioned(
        cache: Box<dyn ContextCache + 'runtime>,
        policy: Box<dyn SchedulingPolicy + 'runtime>,
    ) -> InterfaceResult<Self> {
        Self::with_runner(SchedulerConfig::default(), cache, None, policy)
    }

    fn with_runner(
        config: SchedulerConfig,
        cache: Box<dyn ContextCache + 'runtime>,
        runner: Option<Box<dyn StepRunner + 'runtime>>,
        policy: Box<dyn SchedulingPolicy + 'runtime>,
    ) -> InterfaceResult<Self> {
        let constraints = cache.constraints();
        if constraints.prefill_chunk_alignment == 0 {
            return Err("CacheConstraints.prefill_chunk_alignment must be > 0".into());
        }
        if let Some(align) = constraints.state_checkpoint_alignment {
            if align == 0 || align % constraints.prefill_chunk_alignment != 0 {
                return Err("CacheConstraints.state_checkpoint_alignment must be a positive multiple of prefill_chunk_alignment".into());
            }
        }
        if config.is_async() {
            return Err("async pipeline (max_inflight_batches > 1) is not implemented yet".into());
        }
        if config.speculative {
            return Err("speculative decoding is not implemented yet; keep SchedulerConfig::speculative = false".into());
        }
        Ok(Self {
            cache,
            runner,
            policy,
            state: CoreState::default(),
        })
    }

    /// Cache 的设备完成状态已无法确认：其存储必须保留，不得复用。
    /// 引擎停止后据此决定是否同样保留权重。
    pub fn poisoned(&self) -> bool {
        self.cache.poisoned()
    }

    /// Engine 通常在专用线程调用一次 run，通过标准库通道发送命令、接收事件。
    /// run 自己完成选批（admission lookup → allocate）-> prepare -> launch -> wait
    /// -> 推进已计算数 -> 输出。
    /// 命令通道关闭等同 Shutdown；没有在途批次且无可执行工作时阻塞等待命令，不忙轮询。
    ///
    /// 返回 Err 前尽力 release 全部活跃请求，并为清理成功者发送 `Finished { Failed }`。
    pub fn run(
        &mut self,
        mut commands: Receiver<SchedulerCommand>,
        events: Sender<SchedulerEvent>,
    ) -> InterfaceResult<()> {
        self.run_from(&mut commands, events)
    }

    /// 同 [`run`](Self::run)，命令取自任意 [`CommandSource`]。
    pub fn run_from(
        &mut self,
        commands: &mut dyn CommandSource,
        events: Sender<SchedulerEvent>,
    ) -> InterfaceResult<()> {
        let result = self.run_loop(commands, &events);
        if let Err(e) = &result {
            self.fail_all(&events, &e.to_string());
        }
        result
    }
}

/// 主循环读取命令的来源，语义同 [`Receiver`] 的 `try_recv` / `recv`。
///
/// 循环只在批次边界取命令，且取法（先非阻塞取尽，空闲时阻塞取一条）只由
/// Core 状态决定。因此两个状态相同的 Core 按同一结果序列取命令，就会做出
/// 相同的调度——张量并行的各 rank 由此保持一致。
pub trait CommandSource {
    fn try_recv(&mut self) -> Result<SchedulerCommand, TryRecvError>;
    fn recv(&mut self) -> Result<SchedulerCommand, RecvError>;
}

impl CommandSource for Receiver<SchedulerCommand> {
    fn try_recv(&mut self) -> Result<SchedulerCommand, TryRecvError> {
        Receiver::try_recv(self)
    }

    fn recv(&mut self) -> Result<SchedulerCommand, RecvError> {
        Receiver::recv(self)
    }
}
