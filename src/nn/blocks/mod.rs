//! The **block pool**: reusable sub-blocks a model factory assembles from.
//! Each is a [`Module`](crate::nn::Module) whose body issues real kernels via
//! `hal_api::Executor`. Add a block here to grow the pool.

mod attention;
mod mlp;
mod qkv_prepare;

pub use attention::AttentionModule;
pub use mlp::MlpModule;
pub use qkv_prepare::{QkvGate, QkvPrepare};

use hal_api::error::Result;
use hal_api::ops::collective::{Communicator, ReduceOp};
use hal_api::tensor::TensorRef;
use hal_api::Executor;

use crate::tensor_mem::{Frame, Tensor};

/// Materialises a (possibly strided) `view` into a fresh, **contiguous** arena
/// tensor — the engine-side preparation the kernel `Transform` group leaves to
/// its caller.
///
/// The kernel contract keeps view building pure metadata (`slice` / `permute` /
/// `as_strided` only rewrite the descriptor) and has `materialize` write into a
/// contiguous `out` the caller must already have described and allocated. That
/// is deliberate — strided support lives in exactly one op — but spelling it out
/// at every call site is noise. This folds both steps into one call: it derives
/// the pack target from `view` (`TensorDesc::contiguous()`), allocates it from
/// `frame`, and issues the repack. The result is gap-free row-major, so it feeds
/// the contiguous-only ops (norm / matmul / attention) directly.
///
/// `view` must name memory the backend can read — a tensor already in `frame`,
/// or a sub-view carved from one. The repack always runs, even when `view`
/// happens to be contiguous, because a fresh [`Tensor`] is the point; when you
/// already hold a contiguous `Tensor`, use it directly instead of paying for the
/// copy. The repack needs the backend's `Transform` group; an engine rules that
/// out at start-up via `Capabilities::op_groups` (see `OpGroup::Transform`).
pub(crate) fn contiguous<'f, 'a>(
    exec: &Executor,
    frame: &'f Frame<'a>,
    view: TensorRef<'_>,
) -> Result<Tensor<'f>> {
    let out = view.desc.contiguous();
    let rank = out.shape.rank as usize;
    let mut t = frame.tensor(out.dtype, &out.shape.dims[..rank]);
    exec.materialize(t.as_mut(), view)?;
    Ok(t)
}

/// RMSNorm into a fresh output of the same shape/dtype as `h` — the shared
/// pre-norm used by the blocks below.
pub(crate) fn rms_norm<'f, 'a>(
    exec: &Executor,
    frame: &'f Frame<'a>,
    h: &Tensor<'_>,
    weight: TensorRef<'_>,
    eps: f32,
) -> Result<Tensor<'f>> {
    let s = &h.desc().shape;
    let mut out = frame.tensor(h.desc().dtype, &s.dims[..s.rank as usize]);
    exec.rms_norm(out.as_mut(), h.as_ref(), weight, eps)?;
    Ok(out)
}

/// Row-parallel epilogue: sum partials across the tensor-parallel group via the
/// backend's `Collective` all-reduce.
///
/// In-place — `out` aliases `input` exactly (the reduction's documented
/// aliasing contract), so no extra buffer is allocated. Call sites insert this
/// only when `spec.tp > 1`, where a `comm` is guaranteed present.
pub(crate) fn all_reduce<'f>(
    exec: &Executor,
    comm: &dyn Communicator,
    mut h: Tensor<'f>,
) -> Result<Tensor<'f>> {
    let (out, input) = h.as_inout();
    exec.all_reduce(comm, out, input, ReduceOp::Sum)?;
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use hal_api::backend::DeviceContext;
    use hal_api::device::OpGroup;
    use hal_api::dtype::DType;
    use hal_api::shape::{DimRange, Layout};
    use hal_api::stream::Stream;
    use hal_api::{Executor, Registry};

    use crate::tensor_mem::DeviceArena;

    /// Opens the selected backend on a real arena-sized device, or `None` (with
    /// a note) when this host has no device or the backend lacks `Transform`.
    /// Backend-agnostic: the same test passes on CPU and GPU.
    fn open_ctx() -> Option<(Arc<dyn DeviceContext>, Arc<dyn Stream>)> {
        crate::register();
        let backend = Registry::global().select_best().ok()?;
        let device = *backend.devices().unwrap_or_default().first()?;
        let ctx = backend.open(device).ok()?;
        if !ctx.capabilities().op_groups.contains(&OpGroup::Transform) {
            eprintln!("backend has no Transform group; skipping");
            return None;
        }
        let stream = ctx.default_stream().clone();
        Some((ctx, stream))
    }

    /// `contiguous` on a `[ROWS, HIDDEN]` window offset `START` columns into a
    /// padded `[ROWS, WIDE]` buffer packs exactly the windowed values.
    #[test]
    fn contiguous_packs_a_strided_window() {
        const ROWS: usize = 4;
        const WIDE: usize = 8;
        const START: usize = 2;
        const HIDDEN: usize = 5;

        let Some((ctx, stream)) = open_ctx() else { return };
        let exec = Executor::new(ctx.clone(), stream.clone());
        let mut arena = DeviceArena::with_capacity(ctx.clone(), 1 << 16).unwrap();
        let frame = arena.frame();

        let base = frame.tensor(DType::F32, &[ROWS, WIDE]);
        let vals: Vec<f32> = (0..ROWS * WIDE).map(|i| i as f32).collect();
        crate::testutil::upload(&ctx, &*stream, base.ptr(), &vals);

        // A strided sub-view: `[ROWS, HIDDEN]`, stride `WIDE` between rows.
        let view = base.as_ref().slice(1, DimRange { start: START, end: START + HIDDEN });
        let packed = contiguous(&exec, &frame, view).expect("materialize runs");

        assert_eq!(packed.desc().layout, Layout::Contiguous, "helper returns contiguous memory");
        assert_eq!(&packed.desc().shape.dims[..2], &[ROWS, HIDDEN]);

        let got = crate::testutil::download(&ctx, &*stream, packed.ptr(), ROWS * HIDDEN);
        for r in 0..ROWS {
            for c in 0..HIDDEN {
                assert_eq!(got[r * HIDDEN + c], vals[r * WIDE + START + c], "row {r} col {c}");
            }
        }
    }

    /// The fused-QKV split `QkvPrepare` writes: carve `q` / `gate` / `k` / `v`
    /// out of a `[tokens, fused]` projection as strided views, then pack each.
    /// Exercises the non-interleaved gate split (query head = `2*head_dim`,
    /// first half `q`, second `gate`) that the block's view math encodes.
    #[test]
    fn contiguous_splits_a_fused_qkv_projection() {
        const TOKENS: usize = 3;
        const QO: usize = 2;
        const KV: usize = 1;
        const HD: usize = 2;
        let (q_size, kv_size) = (QO * HD, KV * HD);
        let q_part = 2 * q_size; // gate on: the query block is doubled
        let fused = q_part + 2 * kv_size;

        let Some((ctx, stream)) = open_ctx() else { return };
        let exec = Executor::new(ctx.clone(), stream.clone());
        let mut arena = DeviceArena::with_capacity(ctx.clone(), 1 << 16).unwrap();
        let frame = arena.frame();

        let qkv = frame.tensor(DType::F32, &[TOKENS, fused]);
        let vals: Vec<f32> = (0..TOKENS * fused).map(|i| i as f32).collect();
        crate::testutil::upload(&ctx, &*stream, qkv.ptr(), &vals);

        // Query heads are 2*HD wide: `[first HD | second HD]` per head.
        let base = qkv.as_ref();
        let q_view = base.as_strided(&[TOKENS, QO, HD], &[fused as isize, (2 * HD) as isize, 1]);
        let gate_view = base
            .slice(1, DimRange { start: HD, end: HD + 1 })
            .as_strided(&[TOKENS, QO, HD], &[fused as isize, (2 * HD) as isize, 1]);
        let k_view = base
            .slice(1, DimRange { start: q_part, end: q_part + kv_size })
            .as_strided(&[TOKENS, KV, HD], &[fused as isize, HD as isize, 1]);
        let v_view = base
            .slice(1, DimRange { start: q_part + kv_size, end: fused })
            .as_strided(&[TOKENS, KV, HD], &[fused as isize, HD as isize, 1]);

        let q = contiguous(&exec, &frame, q_view).expect("q packs");
        let gate = contiguous(&exec, &frame, gate_view).expect("gate packs");
        let k = contiguous(&exec, &frame, k_view).expect("k packs");
        let v = contiguous(&exec, &frame, v_view).expect("v packs");

        let q_got = crate::testutil::download(&ctx, &*stream, q.ptr(), TOKENS * QO * HD);
        let g_got = crate::testutil::download(&ctx, &*stream, gate.ptr(), TOKENS * QO * HD);
        let k_got = crate::testutil::download(&ctx, &*stream, k.ptr(), TOKENS * KV * HD);
        let v_got = crate::testutil::download(&ctx, &*stream, v.ptr(), TOKENS * KV * HD);
        for t in 0..TOKENS {
            for h in 0..QO {
                for d in 0..HD {
                    let at = t * fused + h * 2 * HD + d;
                    assert_eq!(q_got[(t * QO + h) * HD + d], vals[at], "q[{t},{h},{d}]");
                    assert_eq!(g_got[(t * QO + h) * HD + d], vals[at + HD], "gate[{t},{h},{d}]");
                }
            }
            for d in 0..HD {
                assert_eq!(k_got[t * HD + d], vals[t * fused + q_part + d], "k[{t},0,{d}]");
                assert_eq!(v_got[t * HD + d], vals[t * fused + q_part + kv_size + d], "v[{t},0,{d}]");
            }
        }
    }
}
