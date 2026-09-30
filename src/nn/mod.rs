//! Neural-net composition core + the reusable block pool.
//!
//! - [`Module`] is the one engine-side abstraction (module bodies call
//!   `hal_api::Executor` directly); [`Ctx`] is the ambient side context and
//!   [`Inputs`] the per-forward inputs.
//! - [`Model`] is an ordered stack of layers — a layer is just a `Module`, so
//!   the wiring inside it (norm, residual, sub-layer order) lives in the block.
//! - [`blocks`] is the **pool**: generic sub-blocks (MLP, `QkvPrepare`, the
//!   helpers) plus per-family namespaces (e.g. `blocks::qwen3`) that a model
//!   factory stacks.

pub mod blocks;
mod model;
mod module;
mod parallel;

pub use model::Model;
pub use module::{Ctx, Inputs, Module};
pub use parallel::ParallelSpec;
