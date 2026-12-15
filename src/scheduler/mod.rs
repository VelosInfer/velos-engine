//! 调度层：请求/批次/预算的逻辑合同与 SchedulerCore。
//!
//! 调度器通过 [`ContextCache`](crate::kv_cache::ContextCache) 管理页表与前缀。
//! 普通模式使用 [`StepRunner`](crate::runner::StepRunner)，单卡 PD 模式通过两个
//! worker 在选定的 Stream 上执行。SM 分配策略位于 [`policy::pd`]。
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
