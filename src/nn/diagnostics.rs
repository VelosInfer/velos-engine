//! Explicit, test-only value capture. Never installed as an OpTrace hook:
//! unlike metadata tracing this deliberately copies and drains the stream.
use std::cell::RefCell;
use hal_api::{DType, Result};
use crate::tensor_mem::{Frame, Tensor};
use super::Ctx;

type Captures = Vec<(&'static str, Vec<Vec<f32>>)>;
thread_local! { static VALUES: RefCell<Option<Captures>> = const { RefCell::new(None) }; }

pub fn begin() { VALUES.with(|v| *v.borrow_mut() = Some(Vec::new())); }
pub fn take() -> Captures { VALUES.with(|v| v.borrow_mut().take().unwrap_or_default()) }

pub(crate) fn fixed_rows(key: &str, rows: usize) -> usize {
    std::env::var(key).ok().and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| rows < v && v <= 32).unwrap_or(rows)
}

pub(crate) fn pad<'f>(input: hal_api::TensorRef<'_>, rows: usize, frame: &'f Frame<'_>, exec: &hal_api::Executor) -> Result<Tensor<'f>> {
    let count = input.desc.shape.dims[0];
    let width = input.desc.shape.dims[1];
    let out = frame.tensor(input.desc.dtype, &[rows, width]);
    let bytes = width * input.desc.dtype.size_bytes();
    exec.copy_d2d(out.ptr(), input.ptr, count * bytes)?;
    for i in count..rows {
        let mut dst = out.ptr(); dst.byte_offset += i * bytes;
        exec.copy_d2d(dst, input.ptr, bytes)?;
    }
    Ok(out)
}

pub(crate) fn capture(label: &'static str, tensor: &Tensor<'_>, frame: &Frame<'_>, ctx: &Ctx<'_>) -> Result<()> {
    if !VALUES.with(|v| v.borrow().is_some()) { return Ok(()); }
    let d = tensor.desc();
    assert_eq!(d.dtype, DType::Bf16);
    let width = d.shape.dims[1..d.shape.rank as usize].iter().product::<usize>();
    let elements = width * d.shape.dims[0];
    let pin = frame.pinned_scratch(elements * 2);
    if ctx.exec.is_sizing() { return Ok(()); }
    ctx.exec.copy_d2h(pin.workspace(), tensor.ptr(), elements * 2)?;
    ctx.exec.synchronize()?;
    // SAFETY: pinned host storage holds the completed tensor copy.
    let bits = unsafe { std::slice::from_raw_parts(pin.workspace().ptr.base as *const u16, elements) };
    let values = bits.chunks_exact(width).map(|row|
        row.iter().map(|b| f32::from_bits((*b as u32) << 16)).collect()).collect();
    VALUES.with(|v| v.borrow_mut().as_mut().unwrap().push((label, values)));
    Ok(())
}
