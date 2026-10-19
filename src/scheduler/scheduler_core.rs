//! Scheduler 拥有请求表、三个队列和执行循环；Engine 不调用 step。

use std::sync::{
    Arc,
    mpsc::{Receiver, Sender},
};

use super::{
    cache::ContextCacheGateway,
    policy::SchedulingPolicy,
    types::{GenerationRequest, InterfaceResult, RequestId, TokenId},
    worker::WorkerExecutor,
};

#[derive(Clone, Debug)]
pub enum SchedulerCommand {
    Submit(GenerationRequest),
    /// 仅用于已接受且正在 blocked 队列等待 prompt 的请求。
    ProvidePrompt {
        request_id: RequestId,
        token_ids: Arc<[TokenId]>,
    },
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

#[derive(Clone, Debug)]
pub enum SchedulerEvent {
    /// 只发布已经 cache commit 确认且已追加到逻辑历史的 token。
    /// 投机 accepted 序列按顺序拆成多个 Token 事件。
    Token {
        request_id: RequestId,
        token_id: TokenId,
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
}

/// 初版：单进程、单 Worker、单 batch in flight、同步 Cache / Worker。
/// 依赖在执行线程创建；不要求 Engine 的 Model / Module 实现 Send。
/// runtime 生命周期允许 Worker 持有 Model<'runtime> 的权重借用。
/// 本 trait 只声明接口；后续具体类型负责保存依赖并实现循环。
pub trait SchedulerCore<'runtime> {
    fn new(
        cache: Box<dyn ContextCacheGateway + 'runtime>,
        worker: Box<dyn WorkerExecutor + 'runtime>,
        policy: Box<dyn SchedulingPolicy + 'runtime>,
    ) -> InterfaceResult<Self>
    where
        Self: Sized;

    /// Engine 通常在专用线程调用一次 run，通过标准库通道发送命令、接收事件。
    /// run 自己完成 lookup -> 策略 -> reserve -> execute -> commit -> 输出。
    /// 命令通道关闭等同 Shutdown；空闲时阻塞等待命令，不忙轮询。
    fn run(
        &mut self,
        commands: Receiver<SchedulerCommand>,
        events: Sender<SchedulerEvent>,
    ) -> InterfaceResult<()>;
}
