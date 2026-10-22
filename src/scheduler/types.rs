//! Engine、Scheduler、Cache 与 Worker 共用的逻辑类型。

use std::{error::Error, sync::Arc};

pub type TokenId = u32;
pub type InterfaceError = Box<dyn Error + Send + Sync>;
pub type InterfaceResult<T> = Result<T, InterfaceError>;

/// Engine 在一个 SchedulerCore 生命周期内分配唯一 ID，不复用已结束请求的 ID。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);

/// Engine 保证命名空间隔离不同模型版本、adapter 和位置编码等 KV 语义。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CacheNamespace(pub String);

/// 已知 token 序列的借用视图：prompt + 已确认输出。
/// 历史由 Scheduler 以 `Vec` 持有并原地追加；视图只存在于一次 lookup，或一个批次的
/// reserve → execute → commit 期间，其间 Core 不修改历史，因此每步无需整段拷贝。
/// Cache 必须结合 namespace 与实际 token 前缀判定命中。
#[derive(Clone, Copy, Debug)]
pub struct TokenContext<'a> {
    pub namespace: &'a CacheNamespace,
    pub prompt_len: usize,
    pub token_ids: &'a [TokenId],
}

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub stop_token_ids: Arc<[TokenId]>,
    /// `Some(k)` 时为每个输出返回所选 token 及前 k 个候选的对数概率；
    /// `Some(0)` 只返回所选 token。`None` 不计算。
    pub logprobs: Option<usize>,
}

/// 单个已确认输出的对数概率。取自目标模型 logits 的 log_softmax，
/// 不含 temperature / top_p 处理；投机时同样来自目标模型，不来自 draft 模型。
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprobs {
    /// 所选 token 的对数概率。
    pub logprob: f32,
    /// 按概率降序的前 k 个候选，长度为 min(k, 词表大小)。
    pub top: Vec<(TokenId, f32)>,
}

/// Pending 只表示 Engine 尚未完成 prompt 准备，不表示缓存容量不足。
#[derive(Clone, Debug)]
pub enum PromptInput {
    /// Core 取得所有权，之后在其后原地追加输出，不再拷贝。
    Ready(Vec<TokenId>),
    Pending,
}

/// 某请求已派发但尚未 wait / commit 的批次将产生的 token 个数（闭区间 `[min, max]`）。
///
/// 同一组 token 既是在途批次的输出，也是下一批的输入，因此类型不带方向：
/// `Candidate.pending_outputs` 与 `WorkItem.pending_inputs` 取值相同。
///
/// 这些 token 由在途批次在设备上产出，Core 规划下一批时还不知道具体值与确切个数：
/// - 同步模式（`max_inflight_batches == 1`）或无在途批次：`[0, 0]`；
/// - 异步、上一批 Normal 采样：`[1, 1]`；
/// - 异步、上一批投机深度 k：`[1, 1 + k]`（乐观规划按 `max`，见设计文档 §4.5）；
/// - 上一批不采样（prefill 中间 chunk）：`[0, 0]`。
///
/// 多个在途批次时为各批区间之和。完整序列长度落在
/// `[known + min, known + max]`，其中 `known` 为已确认长度。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PendingTokens {
    pub min: usize,
    pub max: usize,
}

impl PendingTokens {
    pub const NONE: Self = Self { min: 0, max: 0 };

    /// 是否没有任何在途输出。
    pub fn is_none(self) -> bool {
        self.max == 0
    }

    /// 个数是否已确定（min == max），即下一批位置无需乐观假设。
    pub fn is_exact(self) -> bool {
        self.min == self.max
    }
}

#[derive(Clone, Debug)]
pub struct GenerationRequest {
    pub request_id: RequestId,
    pub namespace: CacheNamespace,
    pub prompt: PromptInput,
    pub max_new_tokens: usize,
    pub sampling: Arc<SamplingParams>,
}
