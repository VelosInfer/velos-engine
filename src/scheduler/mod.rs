//! 调度层：请求/批次/预算的逻辑合同与 SchedulerCore。
//!
//! 本模块只依赖标准库，不得引用 `kv_cache` / `nn` / `hal_api`。
//! Engine 侧通过 [`ContextCacheManager`] 与 [`WorkerExecutor`] 两个 trait
//! 的适配器接入（后续放在组合根，不在本模块内）。
//! 详细语义见 `docs/scheduler-design.md`。
//!
//! 按参与方分模块，模块根放接口，实现放在子模块：
//! - `types`：Engine、Scheduler、Cache 与 Worker 共用的逻辑类型；
//! - `cache` / `worker`：Core 调用的 ContextCacheManager / WorkerExecutor 接口，由 Engine 侧适配器实现；
//! - `policy`：调度策略接口；默认策略在 `policy::fcfs`；
//! - `scheduler_core`：SchedulerCore 及 Engine 侧的命令 / 事件类型；Core 的私有实现都在其子模块；
//! - `tests`：用假 Cache / Worker 经公共接口测试整个调度层。

#![forbid(unsafe_code)]

pub mod cache;
pub mod policy;
pub mod scheduler_core;
#[cfg(test)]
mod tests;
pub mod types;
pub mod worker;

pub use cache::ContextCacheManager;
pub use policy::{BatchBuilder, SchedulingPolicy, fcfs::FcfsPolicy};
pub use scheduler_core::*;
pub use types::PendingTokens;
pub use worker::{InFlight, WorkerCapabilities, WorkerExecutor};
