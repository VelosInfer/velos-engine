//! VelosInfer engine — coded against the `hal_api` interface, with the concrete
//! backend chosen by a cargo **feature** at the composition root.
//!
//! Engine logic (batching, scheduling, KV-cache policy, sampling, the model's
//! op wiring) depends only on `hal_api` and drives an
//! [`Executor`](hal_api::Executor); it never names a concrete backend. Which
//! backend runs is decided here, in [`register`], gated by feature:
//!
//! - `backend-cpu` (default) — the reference CPU backend (`hal_api_cpu`): real,
//!   correct, single-threaded. Light: depends only on `hal_api`, no CUDA/nvcc.
//! - `backend-cuda` — the CUDA backend (`hal_api_cuda`) with its `cuda` feature
//!   (driver plumbing via cudarc; `libcuda` is dlopen'd at run time, so the
//!   build needs no toolkit and a GPU-less host reports zero devices).
//! - `backend-cuda-flashinfer` — adds FlashInfer attention kernels (needs the
//!   prebuilt nvcc archive; see the kernel repo's `scripts/build_flashinfer.sh`).
//!
//! Switching to GPU is therefore a build-flag change, not a code change:
//! `--no-default-features --features backend-cuda`. [`register`] installs every
//! compiled-in backend; [`select_best`](hal_api::Registry::select_best) then
//! picks the highest-priority *available* one (CUDA outranks CPU when a driver
//! and device are present), so a build with both features auto-selects the GPU
//! and falls back to CPU otherwise.

use std::sync::Arc;

use hal_api::Registry;

pub mod memory;

#[cfg(not(any(feature = "backend-cpu", feature = "backend-cuda")))]
compile_error!(
    "enable at least one backend feature: `backend-cpu` (default) or `backend-cuda`"
);

/// Registers every compiled-in backend into the process-wide [`Registry`], so
/// the engine can `select_best()` a device to run on. Idempotent per backend
/// name (re-registering replaces the earlier entry).
pub fn register() {
    let registry = Registry::global();
    #[cfg(feature = "backend-cpu")]
    registry.register(Arc::new(hal_api_cpu::CpuPlugin));
    #[cfg(feature = "backend-cuda")]
    registry.register(Arc::new(hal_api_cuda::CudaPlugin));
    let _ = registry; // `registry` is unused only in the guarded no-backend case
}

/// End-to-end against **whichever backend the build selected** — via
/// [`register`] + [`select_best`](Registry::select_best), never naming one — so
/// the same test runs under `--features backend-cpu` or `backend-cuda`. Data is
/// staged through host-pinned memory and moved with stream copies (only the
/// pinned buffers are dereferenced on the host), so it is correct on a real GPU
/// too. Skips cleanly when the selected backend exposes no device on this host
/// or hasn't implemented the Norm group yet.
#[cfg(test)]
mod tests {
    use super::register;

    use core::marker::PhantomData;

    use hal_api::device::OpGroup;
    use hal_api::dtype::DType;
    use hal_api::memory::MemoryKind;
    use hal_api::shape::{Layout, Shape, MAX_RANK};
    use hal_api::tensor::{TensorDesc, TensorMut, TensorRef};
    use hal_api::{Executor, Registry};

    fn shape(dims: &[usize]) -> Shape {
        let mut s = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
        s.dims[..dims.len()].copy_from_slice(dims);
        s
    }

    fn desc(dims: &[usize]) -> TensorDesc {
        TensorDesc { dtype: DType::F32, shape: shape(dims), layout: Layout::Contiguous }
    }

    #[test]
    fn rms_norm_computes_on_the_selected_backend() {
        const ROWS: usize = 2;
        const HID: usize = 4;

        register();
        let Ok(backend) = Registry::global().select_best() else {
            eprintln!("no backend compiled in / available; skipping");
            return;
        };
        let Some(&device) = backend.devices().unwrap_or_default().first() else {
            eprintln!("backend `{}` exposes no device here; skipping", backend.name());
            return;
        };
        let ctx = backend.open(device).expect("selected device opens");
        if !ctx.capabilities().op_groups.contains(&OpGroup::Norm) {
            eprintln!("backend `{}` has no Norm group yet; skipping", backend.name());
            return;
        }

        let stream = ctx.default_stream().clone();
        let exec = Executor::new(ctx.clone(), stream.clone());

        // Host-pinned staging (host-addressable on every backend) + device
        // buffers (moved via the stream, never dereferenced on the host).
        let alloc = ctx.allocator();
        let bytes = |n: usize| n * std::mem::size_of::<f32>();
        let pin = |n| alloc.allocate(bytes(n), 64, MemoryKind::HostPinned).unwrap();
        let dev = |n| alloc.allocate(bytes(n), 64, MemoryKind::Device).unwrap();
        let (h_in, h_w, h_out) = (pin(ROWS * HID), pin(HID), pin(ROWS * HID));
        let (d_in, d_w, d_out) = (dev(ROWS * HID), dev(HID), dev(ROWS * HID));

        let input_vals = [1.0f32, 2.0, 3.0, 4.0, 2.0, 2.0, 2.0, 2.0];
        let weight_vals = [1.0f32, 1.0, 1.0, 1.0];
        unsafe {
            std::ptr::copy_nonoverlapping(input_vals.as_ptr(), h_in.ptr.base as *mut f32, ROWS * HID);
            std::ptr::copy_nonoverlapping(weight_vals.as_ptr(), h_w.ptr.base as *mut f32, HID);
        }
        stream.copy_h2d(d_in.ptr, h_in.ptr, bytes(ROWS * HID)).unwrap();
        stream.copy_h2d(d_w.ptr, h_w.ptr, bytes(HID)).unwrap();

        let input = TensorRef { ptr: d_in.ptr, desc: desc(&[ROWS, HID]), device, lifetime: PhantomData };
        let weight = TensorRef { ptr: d_w.ptr, desc: desc(&[HID]), device, lifetime: PhantomData };
        let out = TensorMut { ptr: d_out.ptr, desc: desc(&[ROWS, HID]), device, lifetime: PhantomData };
        let info = exec.rms_norm(out, input, weight, 1e-6).expect("rms_norm runs");
        assert!(info.variant.is_some(), "backend reports which variant ran");

        stream.copy_d2h(h_out.ptr, d_out.ptr, bytes(ROWS * HID)).unwrap();
        stream.synchronize().expect("work completes");

        // Compare to a plain-Rust reference of the same contract.
        let got = unsafe { std::slice::from_raw_parts(h_out.ptr.base as *const f32, ROWS * HID) };
        for r in 0..ROWS {
            let row = &input_vals[r * HID..(r + 1) * HID];
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / HID as f32 + 1e-6).sqrt();
            for i in 0..HID {
                let expected = row[i] * inv * weight_vals[i];
                assert!((got[r * HID + i] - expected).abs() < 1e-5, "{} vs {expected}", got[r * HID + i]);
            }
        }

        unsafe {
            for a in [h_in, h_w, h_out, d_in, d_w, d_out] {
                alloc.deallocate(a).unwrap();
            }
        }
    }
}
