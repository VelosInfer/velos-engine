//! 一个批次的逻辑描述与执行结果：Core 规划出 [`ExecutionBatch`]，交给 `StepRunner`
//! 执行（见 `scheduler_core::execute`），再以 [`ExecutionReport`] 提交。
//!
//! 同步、只有 Normal 采样；异步流水线和投机解码尚未实现，Core 在构造时拒绝它们。

use std::{ops::Range, sync::Arc};

use super::types::{PendingTokens, RequestId, SamplingParams, TokenContext, TokenId, TokenLogprobs};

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
