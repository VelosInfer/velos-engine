//! 对接 velos-engine KvCacheManager 的逻辑上下文接口，不暴露物理布局。

use std::{any::Any, error::Error, fmt};

use super::{
    types::{InterfaceError, InterfaceResult, RequestId, TokenContext},
    worker::{ExecutionBatch, ExecutionReport},
};

/// 同进程后端对象。只有匹配的 Cache / Worker 适配器可以解释内部 payload。
/// Scheduler 只持有、借给 Worker、交给 Cache；句柄绑定 reserve 时的整个批次。
/// 只保存拥有所有权的后端数据，不保存借用单次 forward Frame 的 KvMeta。
/// commit / abort 都按值消耗句柄，由类型系统保证每批恰好结束一次。
/// Drop 只销毁句柄对象，不能代替显式 commit / abort。
pub type CacheReservation = Box<dyn Any>;

#[derive(Clone, Copy, Debug)]
pub struct CacheConstraints {
    /// 大于零；未完成 prefill 的中间 chunk 结束位置须对此对齐。
    /// ContextCacheManager 从后端各池的 token 粒度派生，Scheduler 不接触 page。
    pub prefill_chunk_alignment: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct ContextCoverage {
    /// 所有缓存类型均可安全续算的位置；prefix 命中取可采用路径的 joint 前沿。
    /// 不是内容匹配长度，也不是 KvPageTable.tokens() 的已预留长度。
    /// lookup 不采用覆盖、不改变请求历史。
    pub ready_tokens: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReservationMiss {
    /// 当前容量不足；释放其他请求（抢占）后可能满足。
    NoCapacity,
    /// 共享候选路径已失效，重新 lookup 即可。
    PrefixChanged,
    /// 即使本请求独占全部可分配资源也无法满足（如上下文超出 VA / 物理容量上限）。
    /// 重试或抢占都不会成功；Core 以 `Failed` 结束该请求，不交给策略抢占。
    Unsatisfiable,
}

/// commit 失败时归还 reservation，使 Core 仍能调用 abort 清理本批资源。
#[derive(Debug)]
pub struct CommitFailure {
    pub error: InterfaceError,
    pub reservation: CacheReservation,
}

/// lookup 失败的影响范围。lookup 只读，不分配、不改页表，因此可按请求隔离。
///
/// 共享前缀路径查询失败不应作为错误返回：ContextCacheManager 应降级为未命中
/// （无自有页表时返回 `ready_tokens = 0`），只影响复用率，不影响正确性。
#[derive(Debug)]
pub enum LookupError {
    /// 仅该请求自有状态异常（例如其页表与有效前沿不一致）。
    /// Core release 该请求并以 `Failed` 结束它，其他请求继续调度。
    Request(InterfaceError),
    /// 后端整体不可用或内部状态损坏；Core 停止新执行，按 Core 级失败处理。
    Backend(InterfaceError),
}

impl fmt::Display for LookupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Request(e) => write!(f, "request lookup failed: {e}"),
            Self::Backend(e) => write!(f, "cache backend lookup failed: {e}"),
        }
    }
}

impl Error for LookupError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Request(e) | Self::Backend(e) => Some(e.as_ref()),
        }
    }
}

pub enum ReserveOutcome {
    Ready(CacheReservation),
    /// 本批没有派发、有效进度不前进；指出第一个无法满足的请求。
    /// ContextCacheManager 可释放本批请求的旧 KV 来清理分配，Core 必须重新 lookup。
    Unavailable {
        request_id: RequestId,
        reason: ReservationMiss,
    },
}

/// 方法返回前完成自己发起的 D2D；失败清理 / release / reclaim 前也须先等待相关访问结束。
///
/// 异步模式（`max_inflight_batches > 1`）下同一请求可能有多个在途批次，ContextCacheManager 为每个请求
/// 维护在途前沿（见设计文档 §4.2、§6.3）：
/// - reserve 推进在途前沿，lookup 对已有页表的请求仍只返回有效前沿 `ready_tokens`；
/// - commit 按 reserve 顺序（FIFO）调用，把对应批次的确认部分转为有效前沿；
/// - abort 倒序调用，退回对应批次的在途部分；
/// - release 只在该请求没有在途批次时由 Core 调用。
pub trait ContextCacheManager {
    fn constraints(&self) -> CacheConstraints;

    /// 检查 token 内容和 namespace；返回可实际采用且不超过 max_prefix_tokens 的前沿。
    /// 已持有页表时只返回自有 ready_tokens；无页表时才寻找共享路径。
    /// 必须选择满足上限的合法路径，不能将 joint 任意裁剪后假称可采用。
    /// 共享路径查询失败降级为未命中；只有自有状态异常或后端故障才返回 [`LookupError`]。
    /// Core 只在策略按需获取候选时调用，不对整个队列预先 lookup。
    fn lookup(
        &mut self,
        request_id: RequestId,
        context: TokenContext<'_>,
        max_prefix_tokens: usize,
    ) -> Result<ContextCoverage, LookupError>;

    /// 校验可续算前沿，为各请求采用 / 扩展 KvPageTable，再准备执行视图。
    /// 扩展前核对页表 tokens == 该请求的在途前沿（无在途批次时即 WorkItem.start）；
    /// 不符时返回 PrefixChanged，不能直接相减。
    /// Ready 只表示资源就绪，不代表 KV 已计算；本批资源保持到 commit / abort。
    /// Normal 预留到 token_range.end，投机预留到 end + max_draft_tokens（检查整数溢出）；
    /// token_range 为乐观坐标（§4.5），因此预留按上限，实际写入可更少。
    /// 不承诺 allocator 事务；Unavailable / Err 可清空本批请求 KV，不能发布输出。
    /// 清理覆盖 reserve 失败时各 pool 已分配但 tokens 尚未推进的页面。
    /// 写入不能破坏前缀缓存节点或其他请求所持有的共享数据。
    /// 判定"独占也放不下"时返回 Unsatisfiable，而不是 NoCapacity，保证调度有界推进。
    fn reserve(&mut self, batch: &ExecutionBatch<'_>) -> InterfaceResult<ReserveOutcome>;

    /// 接收 Core 校验后的完整报告，确认有效前缀，之后才允许 Core 发布 accepted_tokens。
    /// 这是 ContextCacheManager 的逻辑确认，不是 `KvCacheManager` API 或 VMM 的物理 commit。
    /// 以**实际坐标**计算：前序批次已 commit，本项实际起点已确定。
    /// 无 sample 时最多保留到 end；有 sample 时最多保留到 end + accepted_tokens.len() - 1。
    /// `discarded` 项不保留任何新 KV，其在途部分直接退回。
    /// 最后一个输出统一留待下轮计算，拒绝 / 多算尾部不得进入有效前沿或共享索引。
    /// 页表须截到有效前沿与仍在途批次所需范围之并；若后端暂不能截断，允许在无后续
    /// 在途批次时整请求 release 后重算，lookup 为准。
    /// 按值接收句柄：成功后句柄被消耗，不能再 commit / abort。
    /// 失败时通过 [`CommitFailure`] 归还句柄，Core 不追加输出并随后 abort；
    /// 不承诺恢复执行前的缓存状态。
    fn commit(
        &mut self,
        reservation: CacheReservation,
        report: &ExecutionReport,
    ) -> Result<(), CommitFailure>;

    /// 放弃本批结果，允许 release 本批请求的整个页表，清零有效前沿。
    /// Scheduler 保存的 prompt / 已确认输出不受影响；后续只能重新 lookup / 重算。
    /// 只能在尚未 launch 或对应 Worker wait 已返回后调用；有多个在途批次时由后往前调用。
    fn abort(&mut self, reservation: CacheReservation) -> InterfaceResult<()>;

    /// 解除请求页表持有；共享前缀节点可继续持有自己的页面。
    /// `KvCacheManager::release` 只归还引用，物理 unmap 由 ContextCacheManager 内部按需 reclaim。
    /// Core 只在该请求没有在途批次时调用；成功后再迁移队列 / 发布终态。
    /// 对没有页表的请求重复调用也成功。
    fn release(&mut self, request_id: RequestId) -> InterfaceResult<()>;
}
