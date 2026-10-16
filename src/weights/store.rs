//! The two ends of loading: where resident tensors go, and where the engine
//! finds them.

use hal_api::tensor::TensorRef;

use super::{HostTensor, WeightResult};

/// Receives each resident tensor as a component's `load` produces it —
/// already this rank's share, in the form the engine's block consumes.
pub trait WeightStore {
    fn push(&mut self, t: HostTensor) -> WeightResult<()>;
}

/// The engine's view of the resident tensors, on the device, by name.
pub trait WeightLookup {
    fn tensor(&self, name: &str) -> WeightResult<TensorRef<'_>>;
}
