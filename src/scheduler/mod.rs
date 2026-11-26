//! 调度层：请求/批次/预算的逻辑合同与 SchedulerCore。
//!
//! 本模块只依赖下层的两个接口，不依赖它们的实现：[`ContextCache`](crate::kv_cache::ContextCache)
//! （按 token 坐标管理页表与前缀）和 [`StepRunner`](crate::runner::StepRunner)（一次执行一步）。
//! 具体实现由各自的模块给出（`KvContext`、`ModelRunner`），本模块不引用 `nn` / `hal_api`。
//! 详细语义见 `docs/scheduler-design.md`。
//!
//! 按参与方分模块，模块根放接口，实现放在子模块：
//! - `types`：Engine、Scheduler、Cache 与 Worker 共用的逻辑类型；
//! - `execution`：一个批次的逻辑描述（`ExecutionBatch`）与结果（`ExecutionReport`）；
//! - `policy`：调度策略接口；默认策略在 `policy::fcfs`；
//! - `scheduler_core`：SchedulerCore 及 Engine 侧的命令 / 事件类型；Core 的私有实现都在其子模块；
//! - `tests`：用假 Cache / Worker 经公共接口测试整个调度层。

#![forbid(unsafe_code)]

pub mod execution;
pub mod policy;
pub mod scheduler_core;
#[cfg(test)]
mod tests;
pub mod types;

pub use policy::{BatchBuilder, SchedulingPolicy, fcfs::FcfsPolicy};
pub use scheduler_core::*;
pub use types::PendingTokens;
