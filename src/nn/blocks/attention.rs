//! Attention block: pre-RMSNorm then a paged-prefill attention.

use core::marker::PhantomData;

use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::Workspace;
use hal_api::ops::attention::{KvLayout, PagedAttnWorkspace, PagedPrefillData, PagedPrefillShape, PagedRagged};
use hal_api::tensor::TensorRef;

use crate::nn::{Ctx, Module};
use crate::tensor_mem::{Frame, Tensor};

use super::{all_reduce, rms_norm};

/// Pre-RMSNorm then (mock) paged-prefill attention, producing `[tokens, hidden]`.
/// Builds a single-request paged batch; the CPU mock fills only the output, so
/// K/V and page tables are well-formed but unread.
pub struct AttentionModule<'w> {
    /// Pre-norm weight `[hidden]`.
    pub norm_w: TensorRef<'w>,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Query/output heads.
    pub qo_heads: u32,
    /// Key/value heads.
    pub kv_heads: u32,
    /// Per-head dimension.
    pub head_dim: u32,
    /// Tokens per KV page.
    pub page_size: u32,
}

impl Module for AttentionModule<'_> {
    fn forward<'f, 'a>(&self, h: Tensor<'f>, frame: &'f Frame<'a>, ctx: &Ctx<'_>) -> Result<Tensor<'f>> {
        let dims = h.desc().shape;
        let (tokens, hidden) = (dims.dims[0], dims.dims[1]);
        let n = rms_norm(ctx.exec, frame, &h, self.norm_w, self.eps)?;

        // Tensor-parallel: each rank owns a slice of the heads.
        let num_qo_heads = ctx.spec.shard(self.qo_heads as usize) as u32;
        let num_kv_heads = ctx.spec.shard(self.kv_heads as usize) as u32;

        let num_pages = 1usize;
        let shape = PagedPrefillShape {
            total_qo_rows: tokens as u32,
            batch_size: 1,
            num_qo_heads,
            num_kv_heads,
            head_dim: self.head_dim,
            page_size: self.page_size,
            causal: true,
        };
        let qo_host = [0i32, tokens as i32];
        let kvp_host = [0i32, num_pages as i32];
        let qo_indptr = frame.tensor(DType::I32, &[2]);
        let page_indptr = frame.tensor(DType::I32, &[2]);
        let page_indices = frame.tensor(DType::I32, &[num_pages]);
        let last_page_len = frame.tensor(DType::I32, &[1]);
        let ragged = PagedRagged {
            qo_indptr_host: &qo_host,
            kv_page_indptr_host: &kvp_host,
            qo_indptr: qo_indptr.ptr(),
            page_indptr: page_indptr.ptr(),
            page_indices: page_indices.ptr(),
            last_page_len: last_page_len.ptr(),
            page_size: self.page_size,
            layout: KvLayout::Nhd,
        };
        // Query the backend for the persistent scratch this shape needs, then
        // allocate it from the arena — so the sizing pass counts it too.
        let sizes = ctx.exec.prepare_paged_prefill_workspace_size(&shape, &ragged)?;
        let di = frame.tensor(DType::U8, &[sizes.device_int_bytes]);
        let df = frame.tensor(DType::U8, &[sizes.device_float_bytes]);
        let hi = frame.tensor(DType::U8, &[sizes.host_int_bytes]);
        let ws = PagedAttnWorkspace {
            device_int: Workspace { ptr: di.ptr(), size: sizes.device_int_bytes, lifetime: PhantomData },
            device_float: Workspace { ptr: df.ptr(), size: sizes.device_float_bytes, lifetime: PhantomData },
            host_int: Workspace { ptr: hi.ptr(), size: sizes.host_int_bytes, lifetime: PhantomData },
        };
        // Handle only; the plan's LaunchInfo (variant/timing) is unused here.
        let (prepared, _) = ctx.exec.prepare_paged_prefill(&shape, &ragged, ws)?;

        let kbuf = frame.tensor(DType::F32, &[tokens, hidden]);
        let vbuf = frame.tensor(DType::F32, &[tokens, hidden]);
        let mut out = frame.tensor(DType::F32, &[tokens, hidden]);
        let data = PagedPrefillData {
            q: n.as_ref(),
            q_stride_row: hidden as i64,
            q_stride_head: self.head_dim as i64,
            k: kbuf.as_ref(),
            v: vbuf.as_ref(),
            k_strides: [0, 0, 0],
            v_strides: [0, 0, 0],
            out: out.as_mut(),
            lse: None,
            sm_scale: 0.0,
        };
        ctx.exec.paged_prefill(&shape, &ragged, &data, &prepared)?;
        drop(data); // release the &mut borrow of `out` before returning it

        // Row-parallel out-proj epilogue: all-reduce across the tp group.
        let out = if ctx.spec.tp > 1 {
            all_reduce(ctx.exec, ctx.comm.expect("tp>1 requires a communicator in Ctx"), out)?
        } else {
            out
        };
        Ok(out)
    }

    fn name(&self) -> &str {
        "attention"
    }
}
