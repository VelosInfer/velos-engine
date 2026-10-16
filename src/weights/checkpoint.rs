//! Reading a checkpoint: safetensors files, either one `model.safetensors` or
//! shards listed by `model.safetensors.index.json`.

#![allow(unused_variables)] // interface skeleton: bodies are `todo!()`

use std::path::Path;

use hal_api::dtype::DType;

use super::WeightResult;

/// A tensor's name, element type and extents — everything but its bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

/// A tensor in host memory, row-major.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostTensor {
    pub meta: TensorMeta,
    pub data: Vec<u8>,
}

/// An opened model directory.
pub struct Checkpoint {
    // index: tensor name -> (shard file, dtype, shape, byte range)
}

impl Checkpoint {
    /// Opens `dir`: its index if present, else its single `model.safetensors`.
    pub fn open(dir: &Path) -> WeightResult<Self> {
        todo!()
    }

    /// Whether the checkpoint holds `name`.
    pub fn contains(&self, name: &str) -> bool {
        todo!()
    }

    /// `name`'s dtype and shape, without reading it.
    pub fn meta(&self, name: &str) -> WeightResult<TensorMeta> {
        todo!()
    }

    /// Reads `name` whole.
    pub fn read(&self, name: &str) -> WeightResult<HostTensor> {
        todo!()
    }
}
