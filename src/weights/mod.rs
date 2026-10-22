//! Weights: from a checkpoint to the device, and back to the engine's blocks.
//!
//! - [`Checkpoint`] reads a model directory's safetensors by name;
//! - [`WeightStore`] is where loading puts each resident tensor (the weight
//!   daemon's slab, or a `Vec` in tests); [`WeightLookup`] is how the engine
//!   finds them again, on the device, by the same names;
//! - [`components`] say *what* to read and how: each owns the weights of one
//!   piece of a model — which checkpoint tensors, how they are split over the
//!   ranks and fused, and the bundle the engine gets back. Each family
//!   assembles its model from them (e.g. `models::qwen3_5::weights`).

pub mod components;
mod checkpoint;
mod random;
mod store;

pub use checkpoint::{Checkpoint, HostTensor, TensorMeta, TensorView};
pub use random::store_random;
pub use store::{check_weights_meta, WeightLookup, WeightStore};

#[cfg(test)]
pub(crate) use checkpoint::write_safetensors;

use std::fmt;

/// A weight file that cannot be read, a tensor that is not where (or what) it
/// should be, or a split a component cannot make.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightError(pub String);

impl fmt::Display for WeightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "weights: {}", self.0)
    }
}

impl std::error::Error for WeightError {}

pub type WeightResult<T> = std::result::Result<T, WeightError>;
