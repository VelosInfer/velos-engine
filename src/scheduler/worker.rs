//! Worker 只执行已准备好的批次，不控制调度和缓存生命周期。

use std::{ops::Range, sync::Arc};

use super::{
    cache::CacheReservation,
    types::{InterfaceResult, RequestId, SamplingParams, TokenContext, TokenId, TokenLogprobs},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeMode {
    Normal,
    /// Worker 内部生成 draft 并由目标模型验证；不向 Core 暴露草稿。
    /// Core 下发时深度至少为 1，且已有输出、已知计算范围恰为最后一个 token。
    Speculative {
        max_draft_tokens: usize,
    },
}

#[derive(Clone, Debug)]
pub struct SampleRequest {
    pub params: Arc<SamplingParams>,
    /// 已确认输出数，用于确定本次采样在请求随机序列中的位置。
    pub output_index: usize,
    /// 本请求剩余输出上限，大于零；返回序列还须截在首个 stop token（含）处。
    pub remaining_output_tokens: usize,
    /// 仅稳态 decode 可投机；prefill 和历史重算追平时使用 Normal。
    pub mode: DecodeMode,
}

#[derive(Clone, Debug)]
pub struct WorkItem<'a> {
    pub request_id: RequestId,
    /// 借用 Core 持有的历史；批次存活期间 Core 不修改它。
    pub context: TokenContext<'a>,
    /// 已知 token 的半开区间 [start, end)，从可续算前沿 start 计算到 end。
    /// 后端决定前驱由历史 KV、窗口还是状态快照提供；初版只实现普通 KV。
    /// 投机时额外预留 end 之后最多 max_draft_tokens 个位置，由 Worker 填入草稿。
    pub token_range: Range<usize>,
    /// 仅追平已知 token 时生成新输出；Normal 一个，投机最多 1 + max_draft_tokens 个。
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
}

#[derive(Clone, Debug)]
pub struct ExecutionReport {
    /// 成功意味着所有已知范围完整计算、投机验证正常完成；拒绝草稿不是执行失败。
    pub results: Vec<RequestExecutionResult>,
}

pub trait WorkerExecutor {
    /// 此 Worker 配置可支持的投机深度，0 表示只支持 Normal。
    fn max_draft_tokens(&self) -> usize;

    /// 返回时本批 kernel 及相关 pool.preserve D2D 拷贝均已完成，KV 访问已停止。
    /// 成功报告必须与 batch 逐请求一一对应；失败时整个批次不发布输出。
    /// 采样验证必须保持目标模型分布（greedy 时保持其选择），不能直接确认草稿。
    /// 每次从已确认 context 开始，跨调用的 draft 状态须自行校验，不能复用失效草稿。
    /// 从句柄和 KvCachePool 事实构造 KvMeta / ForwardBatch；借用 Frame 的视图不出此调用。
    /// 物理 block table / slot mapping 只在 Worker 与缓存后端内部解释。
    fn execute(
        &mut self,
        batch: &ExecutionBatch<'_>,
        reservation: &CacheReservation,
    ) -> InterfaceResult<ExecutionReport>;
}
