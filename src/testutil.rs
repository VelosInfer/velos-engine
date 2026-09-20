//! Backend-agnostic test helpers: move `f32` data between the host and a device
//! region via **host-pinned staging + stream copies**. Only the pinned buffer
//! (host-addressable on every backend by contract) is dereferenced on the host;
//! device pointers never are — so tests written with these pass on CPU and GPU
//! alike. See the backend-agnostic rule recorded in project memory.

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::memory::MemoryKind;
use hal_api::stream::Stream;
use hal_api::tensor::DevicePtr;

fn bytes(n: usize) -> usize {
    n * std::mem::size_of::<f32>()
}

/// Seed device region `dst` with `data`: stage through pinned host memory, then
/// `copy_h2d`. Synchronizes so the data is in place on return.
pub(crate) fn upload(ctx: &Arc<dyn DeviceContext>, stream: &dyn Stream, dst: DevicePtr, data: &[f32]) {
    let alloc = ctx.allocator();
    let staging = alloc.allocate(bytes(data.len()).max(1), 64, MemoryKind::HostPinned).unwrap();
    // SAFETY: HostPinned memory is host-addressable (its contract); `staging`
    // holds `data.len()` f32.
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), staging.ptr.base as *mut f32, data.len());
    }
    stream.copy_h2d(dst, staging.ptr, bytes(data.len())).unwrap();
    stream.synchronize().unwrap();
    unsafe { alloc.deallocate(staging).unwrap() };
}

/// Read `len` f32 back from device region `src`: `copy_d2h` into pinned host
/// memory, synchronize, then read.
pub(crate) fn download(ctx: &Arc<dyn DeviceContext>, stream: &dyn Stream, src: DevicePtr, len: usize) -> Vec<f32> {
    let alloc = ctx.allocator();
    let staging = alloc.allocate(bytes(len).max(1), 64, MemoryKind::HostPinned).unwrap();
    stream.copy_d2h(staging.ptr, src, bytes(len)).unwrap();
    stream.synchronize().unwrap();
    // SAFETY: as above; `staging` now holds `len` f32 copied from the device.
    let out = unsafe { std::slice::from_raw_parts(staging.ptr.base as *const f32, len).to_vec() };
    unsafe { alloc.deallocate(staging).unwrap() };
    out
}
