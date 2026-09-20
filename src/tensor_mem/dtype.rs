//! Byte size of a `hal_api::DType` — needed to turn a shape into a byte count.
//! `hal_api::DType` doesn't expose this yet, so centralise it here; this is the
//! one spot to touch when a dtype is added.

use hal_api::dtype::DType;

/// Storage size of one element, in bytes.
pub fn dtype_bytes(dtype: DType) -> usize {
    match dtype {
        DType::F64 | DType::I64 | DType::U64 => 8,
        DType::F32 | DType::Tf32 | DType::I32 | DType::U32 => 4,
        DType::F16 | DType::Bf16 | DType::I16 | DType::U16 => 2,
        DType::F8E4M3 | DType::F8E5M2 | DType::I8 | DType::U8 | DType::Bool => 1,
        other => panic!("dtype_bytes: unsupported dtype {other:?}"),
    }
}
