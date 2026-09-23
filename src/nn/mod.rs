//! Neural-net composition core + the reusable block pool.
//!
//! - [`Module`] is the one engine-side abstraction (module bodies call
//!   `hal_api::Executor` directly); [`Ctx`] is the side context.
//! - [`Layer`] composes modules; [`Model`] composes layers.
//! - [`blocks`] is the **pool**: reusable sub-blocks (attention, MLP, …) that a
//!   model factory picks from and assembles.

pub mod blocks;
mod layer;
mod module;
mod parallel;

pub use layer::{Layer, Model};
pub use module::{Ctx, Module};
pub use parallel::ParallelSpec;
