//! Engine-side tensor memory management: activation arena + per-layer scratch,
//! built on the `hal_api` allocator. Excludes KV cache (separate pool).
//! Design memo: `docs/tensor-memory.md`.

mod arena;
mod device_buf;
mod dtype;
mod ring;

pub(crate) use arena::Staging;
pub(crate) use device_buf::DeviceBuf;
pub use arena::{AnyTensor, DeviceArena, Frame, LayerTrace, QuantTensor, Tensor};
pub use dtype::dtype_bytes;
pub use ring::ScratchRing;
