//! Seeding device tensors from host data through pinned staging.

use hal_api::Executor;
use hal_api::dtype::DType;
use hal_api::error::Result;

use crate::tensor_mem::{Frame, Staging, Tensor, dtype_bytes};

/// Allocates a device `[data.len()]` tensor of `dtype` from `frame` and seeds it
/// from `data` through a pinned buffer, returned so the caller keeps it in
/// scope. The stream must be synchronized before the frame drops. Under a
/// sizing dry run both buffers are only counted. `dtype` must describe `T`.
pub(crate) fn stage<'f, T: Copy>(
    frame: &'f Frame<'_>,
    exec: &Executor,
    dtype: DType,
    data: &[T],
) -> Result<(Tensor<'f>, Staging<'f>)> {
    debug_assert_eq!(dtype_bytes(dtype), core::mem::size_of::<T>());
    let mut dev = frame.tensor(dtype, &[data.len()]);
    let pin = frame.pinned_scratch(core::mem::size_of_val(data));
    exec.stage_h2d(dev.as_mut(), pin.workspace(), |host| {
        // SAFETY: `T: Copy` is plain data and `host` holds exactly `data`'s bytes.
        host.copy_from_slice(unsafe {
            core::slice::from_raw_parts(data.as_ptr() as *const u8, core::mem::size_of_val(data))
        });
        Ok(())
    })?;
    Ok((dev, pin))
}
