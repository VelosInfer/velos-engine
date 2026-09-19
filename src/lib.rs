//! VelosInfer engine — coded against the `hal_api` interface and, during
//! development, running on the reference CPU backend (`hal_api_cpu`).
//!
//! Both crates are pulled in as **source via `path`** from the sibling
//! `velos-kernel` checkout (see `Cargo.toml`), so the engine builds and evolves
//! without the heavy backends: `hal_api_cpu` depends only on `hal_api`, never on
//! the CUDA backend, FlashInfer or nvcc. The CPU backend is a real,
//! correctness-first implementation — not a hand-written mock — which also means
//! the engine tracks the interface as it evolves (e.g. new `Kernels` op groups)
//! instead of chasing every new supertrait by hand.
//!
//! Discovery is the standard `hal_api` flow: [`register`] installs the CPU
//! plugin into the process-wide [`Registry`](hal_api::Registry); the engine then
//! `select_best`s a backend, opens a device, and drives it through an
//! [`Executor`](hal_api::Executor).

use std::sync::Arc;

use hal_api::Registry;
use hal_api_cpu::CpuPlugin;

/// Registers the reference CPU backend into the process-wide registry, so the
/// engine can `select_best()` (or `get("cpu")`) a device to run on.
///
/// Idempotent: registering the `"cpu"` name again replaces the earlier entry.
pub fn register() {
    Registry::global().register(Arc::new(CpuPlugin));
}

#[cfg(test)]
mod tests {
    use super::*;

    use core::marker::PhantomData;

    use hal_api::dtype::DType;
    use hal_api::memory::MemoryKind;
    use hal_api::shape::{Layout, Shape, MAX_RANK};
    use hal_api::tensor::{TensorDesc, TensorMut, TensorRef};
    use hal_api::{Executor, Registry};
    use hal_api_cpu::CpuPlugin;

    fn shape(dims: &[usize]) -> Shape {
        let mut s = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
        s.dims[..dims.len()].copy_from_slice(dims);
        s
    }

    fn desc(dims: &[usize]) -> TensorDesc {
        TensorDesc { dtype: DType::F32, shape: shape(dims), layout: Layout::Contiguous }
    }

    /// End-to-end over the *real* CPU backend: discover it, open a device, and
    /// run `rms_norm` on host memory, checking it actually normalises (not the
    /// identity a mock would have returned).
    #[test]
    fn cpu_backend_is_selectable_and_rms_norm_computes() {
        const ROWS: usize = 2;
        const HID: usize = 4;

        // A fresh registry (not the global one) so tests don't cross-talk.
        let registry = Registry::new();
        registry.register(Arc::new(CpuPlugin));
        let backend = registry.select_best().expect("cpu backend is available");
        assert_eq!(backend.name(), "cpu");

        let device = backend.devices().expect("cpu enumerates a device")[0];
        let ctx = backend.open(device).expect("cpu device opens");
        let stream = ctx.default_stream().clone();
        let exec = Executor::new(ctx.clone(), stream);

        // Real host buffers: input[2,4], weight[4], out[2,4].
        let bytes = |n: usize| n * std::mem::size_of::<f32>();
        let alloc = ctx.allocator();
        let in_a = alloc.allocate(bytes(ROWS * HID), 64, MemoryKind::Device).unwrap();
        let w_a = alloc.allocate(bytes(HID), 64, MemoryKind::Device).unwrap();
        let out_a = alloc.allocate(bytes(ROWS * HID), 64, MemoryKind::Device).unwrap();

        let input_vals = [1.0f32, 2.0, 3.0, 4.0, 2.0, 2.0, 2.0, 2.0];
        let weight_vals = [1.0f32, 1.0, 1.0, 1.0];
        unsafe {
            std::ptr::copy_nonoverlapping(input_vals.as_ptr(), in_a.ptr.base as *mut f32, ROWS * HID);
            std::ptr::copy_nonoverlapping(weight_vals.as_ptr(), w_a.ptr.base as *mut f32, HID);
        }

        let input = TensorRef { ptr: in_a.ptr, desc: desc(&[ROWS, HID]), device, lifetime: PhantomData };
        let weight = TensorRef { ptr: w_a.ptr, desc: desc(&[HID]), device, lifetime: PhantomData };
        let out = TensorMut { ptr: out_a.ptr, desc: desc(&[ROWS, HID]), device, lifetime: PhantomData };

        let info = exec.rms_norm(out, input, weight, 1e-6).expect("rms_norm runs");
        assert!(info.variant.is_some(), "cpu backend reports which variant ran");

        // Read back and compare to a plain-Rust reference of the same contract.
        let got = unsafe { std::slice::from_raw_parts(out_a.ptr.base as *const f32, ROWS * HID) };
        for r in 0..ROWS {
            let row = &input_vals[r * HID..(r + 1) * HID];
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / HID as f32 + 1e-6).sqrt();
            for i in 0..HID {
                let expected = row[i] * inv * weight_vals[i];
                assert!((got[r * HID + i] - expected).abs() < 1e-5, "{} vs {expected}", got[r * HID + i]);
            }
        }

        unsafe {
            alloc.deallocate(in_a).unwrap();
            alloc.deallocate(w_a).unwrap();
            alloc.deallocate(out_a).unwrap();
        }
    }
}
