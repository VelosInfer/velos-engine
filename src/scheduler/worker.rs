//! Worker 只执行已准备好的批次，不控制调度和缓存生命周期。
//!
//! 执行分为 [`WorkerExecutor::launch`] 与 [`WorkerExecutor::wait`] 两步：同步模式下
//! Core launch 后立即 wait；异步模式下 Core 在 wait 前一批的同时规划并 launch 下一批
//! （设计文档 §4.5、§7、§8）。

use std::{any::Any, ops::Range, sync::Arc};

use super::{
    cache::CacheView,
    types::{
        InterfaceResult, PendingTokens, RequestId, SamplingParams, TokenContext, TokenId,
        TokenLogprobs,
    },
};

/// Worker 的静态能力，Core 在构造时读取一次并据此校验配置。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorkerCapabilities {
    /// 可支持的投机深度，0 表示只支持 Normal。
    pub max_draft_tokens: usize,
    /// 支持 `WorkItem.pending_inputs` 非空：上一在途批次的输出留在设备上，
    /// 由 Worker 直接接入下一批输入。`max_inflight_batches > 1` 要求为 true。
    pub chained_inputs: bool,
    /// 支持 `pending_inputs.min < max`：按乐观位置规划、在设备上用实际接受数修正
    /// 位置 / 序列长度 / slot mapping。false 时 Core 不为在途投机请求规划下一批，
    /// 该请求退回逐批同步；依赖 attention 支持按长度上限 plan（§4.5）。
    pub optimistic_positions: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeMode {
    Normal,
    /// Worker 内部生成 draft 并由目标模型验证；不向 Core 暴露草稿。
    /// Core 下发时深度至少为 1，且该项为稳态 decode：计算范围恰为序列最后一个 token
    /// （可能是在途批次产出、尚未确认的 token）。
    Speculative {
        max_draft_tokens: usize,
    },
}

#[derive(Clone, Debug)]
pub struct SampleRequest {
    pub params: Arc<SamplingParams>,
    /// 规划时已确认的输出数。实际随机序列位置为 `output_index` 加上
    /// 在途输出的实际个数（由 Worker 在设备侧得知），见 §4.5。
    pub output_index: usize,
    /// 本请求剩余输出上限，大于零；有在途输出时按 `pending_inputs.max` 保守扣除。
    /// 返回序列还须截在首个 stop token（含）处。
    pub remaining_output_tokens: usize,
    /// 仅稳态 decode 可投机；prefill 和历史重算追平时使用 Normal。
    pub mode: DecodeMode,
}

#[derive(Clone, Debug)]
pub struct WorkItem<'a> {
    pub request_id: RequestId,
    /// 借用 Core 持有的已确认历史，只在 launch 调用期间有效；
    /// 不包含在途批次将产出的 token。
    pub context: TokenContext<'a>,
    /// 该请求在途批次将产出、本项需要作为输入的 token 个数区间。
    /// 同步模式恒为 [`PendingTokens::NONE`]。非空时本项必为稳态 decode，
    /// 这些 token 由 Worker 从自身设备侧状态接入，Core 不提供具体值。
    pub pending_inputs: PendingTokens,
    /// 计算位置的半开区间 [start, end)，按**乐观坐标**表示：
    /// 序列长度视为 `context.token_ids.len() + pending_inputs.max`。
    /// pending 非空时必为 `[L - 1, L)`，L 为乐观长度。
    /// 实际位置 = 乐观位置 − (`pending_inputs.max` − 实际在途输出数)，由 Worker 在设备侧修正。
    /// 后端决定前驱由历史 KV、窗口还是状态快照提供；初版只实现普通 KV。
    /// 投机时额外预留 end 之后最多 max_draft_tokens 个位置，由 Worker 填入草稿。
    pub token_range: Range<usize>,
    /// 仅追平序列（含在途 token）时生成新输出；Normal 一个，投机最多 1 + max_draft_tokens 个。
    pub sample: Option<SampleRequest>,
}

#[derive(Clone, Debug)]
pub struct ExecutionBatch<'a> {
    /// 非空，且每个 request_id 最多出现一次。
    pub items: Vec<WorkItem<'a>>,
}

#[derive(Clone, Debug)]
pub struct RequestExecutionResult {
    pub request_id: RequestId,
    /// 最终可追加的输出，包括接受的草稿及 replacement / bonus，已按长度和 stop 截断。
    /// 无 sample 时为空，Normal 恰好一个，投机为 1..=1 + max_draft_tokens 个。
    pub accepted_tokens: Vec<TokenId>,
    /// `SamplingParams.logprobs` 为 None 时为空；否则与 accepted_tokens 等长、一一对应。
    pub logprobs: Vec<TokenLogprobs>,
    /// 目标模型实际 forward 的位置数：已知范围长度 + 实际验证的草稿数。
    /// 被拒绝的位置也计入；不是 accepted_tokens.len()，不含 draft 模型成本。
    /// 投机结果须满足 1 <= accepted_tokens.len() <= verified_tokens <= 1 + 深度上限。
    pub verified_tokens: usize,
    /// 仅异步模式可能为 true：本项依赖的前一在途批次中该请求已结束（stop / 长度），
    /// 或该批被丢弃。此时 accepted_tokens / logprobs 为空、verified_tokens 仍计实际计算量，
    /// Core 不发布输出，也不把本项范围计入已计算数。
    pub discarded: bool,
}

#[derive(Clone, Debug)]
pub struct ExecutionReport {
    /// 成功意味着所有已知范围完整计算、投机验证正常完成；拒绝草稿不是执行失败。
    pub results: Vec<RequestExecutionResult>,
}

/// Worker 创建的在途批次句柄，只有同一 Worker 能解释其 payload。
/// 按值传给 [`WorkerExecutor::wait`]，由类型系统保证每个在途批次至多 wait 一次。
///
/// 等待放在 Worker 上而非句柄上：wait 时 Worker 可能需要更新 CPU 侧跨批状态
/// （如 ngram / suffix 等 CPU 草稿方法依赖上一批拷回的采样结果），需要 `&mut self`；
/// 句柄因此可以只是轻量标识，event 与 pinned 缓冲区由 Worker 自己管理和复用。
///
/// 失败清理路径上 Core 可能不经 wait 直接丢弃句柄。Drop 不得在设备仍可能访问
/// 相关缓冲区时释放或复用它们：句柄若持有资源须在 Drop 中先同步；若资源留在 Worker，
/// Worker 须在复用前自行确认该批已完成。
pub type InFlight = Box<dyn Any>;

pub trait WorkerExecutor {
    /// Worker 的静态能力，构造后不变。
    fn capabilities(&self) -> WorkerCapabilities;

    /// 派发一个批次。异步实现入队后返回；同步实现可以在这里执行完成，
    /// 再由 `wait` 交付结果。调用方不能用 launch 返回时刻作为执行起点。
    ///
    /// - `batch` / `view` 只在本调用期间借用：Worker 须在返回前把所需的
    ///   token、位置与 slot mapping 拷入自有（pinned / 设备）缓冲区。
    /// - `pending_inputs` 非空的项，从前一在途批次留在设备上的输出接入输入，并按
    ///   实际在途个数在设备上修正位置（§4.5）；Worker 按 request_id 维护这份跨批状态。
    /// - 前一在途批次中已结束的请求，本项结果标 `discarded`，不得写入可见 KV。
    /// - Err 表示没有派发任何工作；Core 按 Core 级错误处理。开始执行后的错误
    ///   必须放入句柄并由 `wait` 返回，同步实现也遵守这一约定。
    ///
    /// 采样验证必须保持目标模型分布（greedy 时保持其选择），不能直接确认草稿。
    /// 物理 block table / slot mapping 只在 Worker 与缓存后端内部解释。
    fn launch(&mut self, batch: &ExecutionBatch<'_>, view: &CacheView)
    -> InterfaceResult<InFlight>;

    /// 等待 `inflight` 完成并返回其报告。Core 按 launch 顺序（FIFO）调用；
    /// 传入非本 Worker 创建的句柄属于 Core 错误，Worker 返回 Err。
    ///
    /// 返回时该批 kernel、相关 pool.preserve D2D 拷贝以及对 KV 的访问都已结束；
    /// 若设备故障导致无法确认完成，后端必须隔离仍可能被访问的资源，禁止继续复用。
    /// 跨批的设备侧状态（接入下一批的输出、草稿）可以继续保留，CPU 侧跨批状态在此更新。
    /// 成功报告必须与 batch 逐请求一一对应；失败时整个批次不发布输出。
    fn wait(&mut self, inflight: InFlight) -> InterfaceResult<ExecutionReport>;

    /// 丢弃该请求的跨批设备侧状态（上一批输出、草稿、接受数）。
    /// Core 在请求被 release（结束、抢占、失败清理）后调用；无状态时为无操作。
    fn release(&mut self, request_id: RequestId);
}
