//! Actual embedding/vocabulary math, including two-rank reconstruction.
#![cfg(feature = "backend-cpu")]
use std::sync::Arc;
use hal_api::{backend::KernelBackend, DType, Executor};
use hal_api_cpu::CpuBackend;
use velos_infer::tensor_mem::DeviceArena;

fn run(start: usize) -> (Vec<u16>, Vec<f32>) {
    let backend = CpuBackend;
    let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
    let stream = ctx.default_stream().clone();
    let exec = Executor::new(ctx.clone(), stream.clone());
    let arena = DeviceArena::with_capacity(ctx.clone(), 4096).unwrap();
    let frame = arena.frame();
    let table = frame.tensor(DType::Bf16, &[3, 2]);
    let ids = frame.tensor(DType::I32, &[5]);
    let local = frame.tensor(DType::Bf16, &[2, 3]);
    let mut out = frame.tensor(DType::Bf16, &[5, 2]);
    let mut logits = frame.tensor(DType::F32, &[2, 6]);
    // CPU device allocations are host-addressable; explicit fixture encoding.
    unsafe {
        let values = [0x3f80u16, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0];
        std::ptr::copy_nonoverlapping(values.as_ptr(), table.ptr().base as *mut u16, 6);
        std::ptr::copy_nonoverlapping([0i32, 2, 3, 5, 6].as_ptr(), (ids.ptr().base + ids.ptr().byte_offset as u64) as *mut i32, 5);
        std::ptr::copy_nonoverlapping(values.as_ptr(), (local.ptr().base + local.ptr().byte_offset as u64) as *mut u16, 6);
    }
    exec.embedding(out.as_mut(), ids.as_ref(), table.as_ref(), start).unwrap();
    exec.vocabulary_expand(logits.as_mut(), local.as_ref(), start).unwrap();
    stream.synchronize().unwrap();
    unsafe {
        (
            std::slice::from_raw_parts((out.ptr().base + out.ptr().byte_offset as u64) as *const u16, 10).to_vec(),
            std::slice::from_raw_parts((logits.ptr().base + logits.ptr().byte_offset as u64) as *const f32, 12).to_vec(),
        )
    }
}

#[test]
fn vocabulary_shards_reconstruct_global_ids_and_logits() {
    let (e0, l0) = run(0);
    let (e1, l1) = run(3);
    assert_eq!(e0, [0x3f80, 0x4000, 0x40a0, 0x40c0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(e1, [0, 0, 0, 0, 0x3f80, 0x4000, 0x40a0, 0x40c0, 0, 0]);
    assert_eq!(l0.iter().zip(l1).map(|(a, b)| a + b).collect::<Vec<_>>(), [1., 2., 3., 1., 2., 3., 4., 5., 6., 4., 5., 6.]);
}

#[test]
fn moe_routes_to_selected_expert_and_gates_shared_output() {
    let backend = CpuBackend;
    let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
    let stream = ctx.default_stream().clone();
    let exec = Executor::new(ctx.clone(), stream.clone());
    let arena = DeviceArena::with_capacity(ctx.clone(), 4096).unwrap();
    let frame = arena.frame();
    let put = |dims: &[usize], values: &[f32]| {
        let t = frame.tensor(DType::Bf16, dims);
        for (j, v) in values.iter().enumerate() {
            let rounded = hal_api::element::bf16::from_f32(*v);
            unsafe { *((t.ptr().base + t.ptr().byte_offset as u64) as *mut hal_api::element::bf16).add(j) = rounded; }
        }
        t
    };
    let input = put(&[2, 1], &[1., -1.]);
    let router = put(&[2, 1], &[1., -1.]);
    let gu = put(&[2, 2, 1], &[1., 1., 2., 1.]);
    let down = put(&[2, 1, 1], &[1., 1.]);
    let shared = put(&[2, 1], &[1., 1.]);
    let sd = put(&[1, 1], &[1.]);
    let sg = put(&[1, 1], &[0.]);
    let mut out = frame.tensor(DType::Bf16, &[2, 1]);
    let config = hal_api::moe::MoeConfig { hidden: 1, experts: 2, top_k: 1, intermediate: 1, max_rows: 2 };
    let mut recipe = exec.create_moe(config).unwrap();
    let weights = hal_api::moe::MoeWeights { router: router.as_ref(), expert_gate_up: gu.as_ref(), expert_down: down.as_ref(), shared_gate_up: shared.as_ref(), shared_down: sd.as_ref(), shared_gate: sg.as_ref() };
    let zero = hal_api::Workspace { ptr: hal_api::DevicePtr { base: 0, byte_offset: 0 }, size: 0, lifetime: std::marker::PhantomData };
    unsafe { exec.moe(&mut *recipe, out.as_mut(), input.as_ref(), weights, zero).unwrap(); }
    stream.synchronize().unwrap();
    let round = |x| hal_api::element::bf16::from_f32(x).to_f32();
    let expected = [
        round(round(1. / (1. + (-1f32).exp())) + round(round(1. / (1. + (-1f32).exp())) * 0.5)),
        round(round(2. / (1. + 2f32.exp())) + round(round(1. / (1. + 1f32.exp())) * 0.5)),
    ];
    let got = unsafe { std::slice::from_raw_parts((out.ptr().base + out.ptr().byte_offset as u64) as *const hal_api::element::bf16, 2) };
    assert_eq!(got.iter().map(|v| v.to_f32()).collect::<Vec<_>>(), expected);
    assert!(recipe.workspace_size(3).is_err());
    let foreign_stream = ctx.create_stream(hal_api::StreamPriority::Normal).unwrap();
    let other = Executor::new(ctx, foreign_stream);
    assert!(!Arc::ptr_eq(recipe.stream(), &stream) || unsafe { other.moe(&mut *recipe, out.as_mut(), input.as_ref(), weights, zero) }.is_err());
}
