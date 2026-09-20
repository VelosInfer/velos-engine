//! Attention block: pre-RMSNorm then a paged-prefill attention.

use core::marker::PhantomData;

use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::Workspace;
use hal_api::ops::attention::{KvLayout, PagedAttnWorkspace, PagedPrefillData, PagedPrefillShape, PagedRagged};
use hal_api::tensor::{DevicePtr, TensorRef};

use crate::nn::{Ctx, Module};
use crate::tensor_mem::{Frame, Tensor};

use super::rms_norm;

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

        let num_pages = 1usize;
        let shape = PagedPrefillShape {
            total_qo_rows: tokens as u32,
            batch_size: 1,
            num_qo_heads: self.qo_heads,
            num_kv_heads: self.kv_heads,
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
        let zero = Workspace { ptr: DevicePtr { base: 0, byte_offset: 0 }, size: 0, lifetime: PhantomData };
        let ws = PagedAttnWorkspace { device_int: zero, device_float: zero, host_int: zero };
        let prepared = ctx.exec.prepare_paged_prefill(&shape, &ragged, ws)?;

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
        Ok(out)
    }

    fn name(&self) -> &str {
        "attention"
    }
}
