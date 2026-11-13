//! Fixed arithmetic tiles, independent of scheduler batch/chunk boundaries.
use hal_api::{DType, Executor, Result, TensorMut, TensorRef};
use crate::tensor_mem::{Frame, Tensor};

pub(crate) const ROWS: usize = 8;

pub(crate) fn row_tiles<'f>(
    input: TensorRef<'_>, width: usize, frame: &'f Frame<'_>, exec: &Executor,
    mut run: impl FnMut(TensorMut<'_>, TensorRef<'_>) -> Result<()>,
) -> Result<Tensor<'f>> {
    assert_eq!(input.desc.dtype, DType::Bf16);
    let count = input.desc.shape.dims[0];
    let input_width = input.desc.shape.dims[1];
    let mut out = frame.tensor(input.desc.dtype, &[count, width]);
    for start in (0..count).step_by(ROWS) {
        let rows = ROWS.min(count - start);
        let mut x = input;
        x.ptr.byte_offset += start * input_width * 2;
        x.desc.shape.dims[0] = rows;
        let mut y = out.as_mut();
        y.ptr.byte_offset += start * width * 2;
        y.desc.shape.dims[0] = rows;
        if rows == ROWS {
            run(y, x)?;
        } else {
            let padded = frame.tensor(DType::Bf16, &[ROWS, input_width]);
            exec.copy_d2d(padded.ptr(), x.ptr, rows * input_width * 2)?;
            // Filler rows are independent. Repeat valid data, never read
            // uninitialized arena bytes or affect routing for real rows.
            let mut filled = rows;
            while filled < ROWS {
                let copy = filled.min(ROWS - filled);
                let mut dst = padded.ptr();
                dst.byte_offset += filled * input_width * 2;
                exec.copy_d2d(dst, padded.ptr(), copy * input_width * 2)?;
                filled += copy;
            }
            let mut result = frame.tensor(DType::Bf16, &[ROWS, width]);
            run(result.as_mut(), padded.as_ref())?;
            exec.copy_d2d(y.ptr, result.ptr(), rows * width * 2)?;
        }
    }
    Ok(out)
}

#[cfg(all(test, feature = "backend-cpu"))]
mod tests {
    use super::*;
    use hal_api::backend::KernelBackend;
    use crate::tensor_mem::DeviceArena;

    #[test]
    fn fixed_tiles_preserve_rows_and_propagate_launch_failures() {
        let backend = hal_api_cpu::CpuBackend;
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
        for rows in [0, 1, 7, 8, 9, 16, 17, 32, 65] {
            let arena = DeviceArena::with_capacity(ctx.clone(), 64 * 1024).unwrap();
            let frame = arena.frame();
            let input = frame.tensor(DType::Bf16, &[rows, 3]);
            let expected: Vec<u16> = (0..rows * 3).map(|i| i as u16).collect();
            // CPU device allocation is host-addressable and exclusive here.
            unsafe { std::ptr::copy_nonoverlapping(expected.as_ptr(),
                (input.ptr().base + input.ptr().byte_offset as u64) as *mut u16, expected.len()); }
            let mut calls = 0;
            let result = row_tiles(input.as_ref(), 3, &frame, &exec, |out, input| {
                calls += 1;
                assert_eq!(input.desc.shape.dims[0], ROWS);
                assert_eq!(out.desc.shape.dims[0], ROWS);
                exec.copy_d2d(out.ptr, input.ptr, ROWS * 3 * 2)
            }).unwrap();
            exec.synchronize().unwrap();
            assert_eq!(calls, rows.div_ceil(ROWS));
            let actual = unsafe { std::slice::from_raw_parts(
                (result.ptr().base + result.ptr().byte_offset as u64) as *const u16, rows * 3) };
            assert_eq!(actual, expected);
            if rows > 0 {
                let result = row_tiles(input.as_ref(), 3, &frame, &exec, |_, _|
                    Err(hal_api::KernelError::InvalidArgument { op: "injected", detail: "launch".into() }));
                assert!(matches!(result, Err(hal_api::KernelError::InvalidArgument { op: "injected", .. })));
            }
        }
    }
}
