//! Core 私有的请求运行时状态（设计文档 §2）。

use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

use crate::scheduler::types::{CacheNamespace, RequestId, SamplingParams, TokenContext, TokenId};

/// 请求表与三个队列。队列只保存 ID；每个非终态请求恰好在其中之一。
#[derive(Default)]
pub(super) struct CoreState {
    pub(super) requests: HashMap<RequestId, RequestRuntime>,
    /// 被抢占请求在队首（后抢占者在前），新请求按入队顺序在其后。
    pub(super) admission: VecDeque<RequestId>,
    /// 保持准入顺序。
    pub(super) running: VecDeque<RequestId>,
    /// 等待 Engine 提供 prompt。
    pub(super) blocked: VecDeque<RequestId>,
}

impl CoreState {
    pub(super) fn queue_mut(&mut self, queue: QueueState) -> &mut VecDeque<RequestId> {
        match queue {
            QueueState::Blocked => &mut self.blocked,
            QueueState::Admission => &mut self.admission,
            QueueState::Running => &mut self.running,
        }
    }

    /// 从请求当前所在的队列中移除它；不修改请求表。
    pub(super) fn unqueue(&mut self, id: RequestId) {
        if let Some(queue) = self.requests.get(&id).map(|r| r.queue) {
            self.unqueue_from(queue, id);
        }
    }

    pub(super) fn unqueue_from(&mut self, queue: QueueState, id: RequestId) {
        let q = self.queue_mut(queue);
        if let Some(pos) = q.iter().position(|r| *r == id) {
            q.remove(pos);
        }
    }
}

/// 请求所在队列；每个非终态请求恰好在其中之一。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum QueueState {
    Blocked,
    Admission,
    Running,
}

pub(super) struct RequestRuntime {
    pub(super) namespace: CacheNamespace,
    /// prompt + 已确认输出，原地追加；blocked 时为空。
    pub(super) tokens: Vec<TokenId>,
    pub(super) prompt_len: usize,
    /// 已计算 token 数（vLLM 的 `num_computed_tokens`）：`[0, computed)` 的 KV 已写入且可读。
    /// 由 Core 维护，不向 Cache 查询：admission 中恒为 0（没有页表），准入时设为采用的
    /// 前缀长度，每批执行成功后推进到该项 end，抢占时清零（§4.2）。
    pub(super) computed: usize,
    /// Cache 建议实际停步保存状态的位置；不参与有效前沿计算。
    pub(super) checkpoint_hint: Option<usize>,
    pub(super) max_new_tokens: usize,
    pub(super) sampling: Arc<SamplingParams>,
    pub(super) queue: QueueState,
}

impl RequestRuntime {
    pub(super) fn output_count(&self) -> usize {
        self.tokens.len() - self.prompt_len
    }

    /// 尚可生成的输出数；admission / running 中的请求恒大于零（用尽即结束）。
    pub(super) fn remaining_output(&self) -> usize {
        self.max_new_tokens - self.output_count()
    }

    pub(super) fn context(&self) -> TokenContext<'_> {
        TokenContext {
            namespace: &self.namespace,
            prompt_len: self.prompt_len,
            token_ids: &self.tokens,
        }
    }
}
