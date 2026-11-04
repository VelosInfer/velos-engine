//! 对接 velos-engine KvCacheManager / PrefixCache 的薄适配接口，不暴露物理布局。
//!
//! 与 vLLM V1 `KVCacheManager` 同构：已计算 token 数由 Scheduler 持有（设计文档 §4.2），
//! 本接口只把"查前缀、分配槽位、登记已计算前缀、释放"从 token 坐标转换成页表操作（§6）。

use std::any::Any;

use super::{
    types::{InterfaceResult, RequestId, TokenContext},
    worker::ExecutionBatch,
};

/// 一个批次的执行视图（如 block table / slot mapping），由 [`ContextCacheManager::prepare`]
/// 生成、借给 Worker launch；只有匹配的 Cache / Worker 适配器能解释 payload。
/// 只保存拥有所有权的数据，不持有 KV 资源：资源属于各请求的页表，丢弃视图不释放任何东西。
pub type CacheView = Box<dyn Any>;

#[derive(Clone, Copy, Debug)]
pub struct CacheConstraints {
    /// 大于零；未完成 prefill 的中间 chunk 结束位置须对此对齐。
    /// ContextCacheManager 从后端各池的 token 粒度派生，Scheduler 不接触 page。
    pub prefill_chunk_alignment: usize,
    /// 有状态缓存的 checkpoint 粒度；只在实际结束且对齐的位置保存状态。
    /// Some 时必须大于零且为 prefill 对齐的整数倍；None 不增加切分要求。
    pub state_checkpoint_alignment: Option<usize>,
}

/// [`ContextCacheManager::lookup`] 的结果，对应 vLLM `get_computed_blocks` 的返回值。
pub struct PrefixHit {
    /// 可直接采用的前缀长度：所有缓存类型都能从这里续算（prefix 树的 joint 前沿），
    /// 不是内容匹配长度；0 表示未命中。
    pub tokens: usize,
    /// 可选的后续 checkpoint 位置（例如内容匹配比 joint 更深的末端）。
    /// 必须大于 tokens、不超过 lookup 上限，并对齐 state_checkpoint_alignment。
    /// 只是停步建议，不表示这部分已经计算或持有任何资源。
    pub checkpoint_hint: Option<usize>,
    /// 交回 [`ContextCacheManager::allocate`] 采用的后端句柄（如匹配路径）。
    /// 不持有引用：丢弃即放弃这次命中。
    pub handle: Box<dyn Any>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AllocateOutcome {
    /// `[0, end)` 都已有槽位。
    Ready,
    /// 当前容量不足；释放其他请求（抢占）后可能满足。
    NoCapacity,
    /// 即使本请求独占全部可分配资源也放不下（如上下文超出 VA / 物理容量上限）。
    /// 重试或抢占都不会成功；Core 以 `Failed` 结束该请求，不交给策略抢占。
    Unsatisfiable,
}

/// token 坐标到页表操作的薄转换层，不维护有效前沿（已计算数归 Core，§4.2）：
///
/// | 方法 | 后端操作 | vLLM V1 |
/// | --- | --- | --- |
/// | `lookup` | 前缀匹配 | `get_computed_blocks` |
/// | `allocate` | `restore_from_match` + `allocate_tokens_page` | `allocate_slots` |
/// | `prepare` | 读页表，组装 block table / slot mapping | 调度输出中的 block ids |
/// | `cache_computed` | `PrefixCache::save_tokens` | `cache_blocks` |
/// | `release` | `release_tokens_page` | `free` |
///
/// 方法返回前完成自己发起的 D2D。同步模式下 Core 只在没有在途批次时调用
/// `allocate` / `cache_computed` / `release`，因此不需要 fence。
pub trait ContextCacheManager {
    fn constraints(&self) -> CacheConstraints;

    /// 只对没有页表的请求（admission 中）调用；返回不超过 `max_tokens` 的可采用前缀。
    /// 不加页面引用；允许切分索引节点和刷新 LRU。索引查询失败按未命中返回。
    /// Core 紧接着用它对同一请求调用 `allocate`，或丢弃它；两者之间不调用其他方法。
    fn lookup(
        &mut self,
        request_id: RequestId,
        context: TokenContext<'_>,
        max_tokens: usize,
    ) -> PrefixHit;

    /// 让请求页表覆盖 `[0, end)`。`hit` 只在首次分配时给出：先采用命中前缀，
    /// 再分配 `[hit.tokens, end)`；之后的调用只扩展已有页表。
    /// 先检查容量（可先驱逐前缀节点、reclaim），不够时返回 NoCapacity / Unsatisfiable，
    /// 不留下本次采用的前缀，也不影响已有页表已计算的部分和其他请求。
    /// 判定"独占也放不下"时返回 Unsatisfiable 而不是 NoCapacity，保证调度有界推进。
    fn allocate(
        &mut self,
        request_id: RequestId,
        hit: Option<PrefixHit>,
        end: usize,
    ) -> InterfaceResult<AllocateOutcome>;

    /// 为本批生成执行视图；各项页表已由 `allocate` 覆盖到 `token_range.end`。不分配。
    fn prepare(&mut self, batch: &ExecutionBatch<'_>) -> InterfaceResult<CacheView>;

    /// 本批执行成功后，登记该请求已计算的前缀 `[0, computed_tokens)` 供后续 lookup 复用
    /// （捕获 rolling 快照、以共享页替换重复页等）。何时实际写入索引由后端决定，
    /// 例如只在跨过新的整页边界时；拒绝的草稿与末位未计算的输出不在此范围内。
    fn cache_computed(
        &mut self,
        request_id: RequestId,
        context: TokenContext<'_>,
        computed_tokens: usize,
    ) -> InterfaceResult<()>;

    /// 解除请求页表持有（结束、抢占）；共享前缀节点继续持有自己的页面，
    /// 物理 unmap 由 ContextCacheManager 内部按需 reclaim。对没有页表的请求为无操作。
    fn release(&mut self, request_id: RequestId) -> InterfaceResult<()>;
}
