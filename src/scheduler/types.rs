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

/// Scheduler 保存的完整已知 token 序列：prompt + 已确认输出。
/// Cache 必须结合 namespace 与实际 token 前缀判定命中。
#[derive(Clone, Debug)]
pub struct TokenContext {
    pub namespace: CacheNamespace,
    pub prompt_len: usize,
    pub token_ids: Arc<[TokenId]>,
}

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub stop_token_ids: Arc<[TokenId]>,
}

/// Pending 只表示 Engine 尚未完成 prompt 准备，不表示缓存容量不足。
#[derive(Clone, Debug)]
pub enum PromptInput {
    Ready(Arc<[TokenId]>),
    Pending,
}

#[derive(Clone, Debug)]
pub struct GenerationRequest {
    pub request_id: RequestId,
    pub namespace: CacheNamespace,
    pub prompt: PromptInput,
    pub max_new_tokens: usize,
    pub sampling: Arc<SamplingParams>,
}
