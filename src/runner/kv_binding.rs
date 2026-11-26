//! The runner's view of the KV cache: the per-layer kernel operands the
//! attention layers read, composed **once** from the [`KvCacheManager`]'s pools.
//!
//! A pool's addressing is fixed for its whole life — the VMM reserves the VA
//! range at construction and only maps physical memory underneath it — so the
//! operand of a (layer, part) never moves: `base + offset + page × page_stride`.
//! What changes per step is only *which* pages a batch touches, and that is
//! carried by the page tables in the step, not here. So the binding is built
//! when the runner is, and each forward just lends it to [`Inputs`](crate::nn::Inputs).
//!
//! The pools are told apart by their [`Family`]: the append pool backs the
//! full-attention K/V caches, the rolling one (state form, one cell per
//! sequence) backs the Gated DeltaNet conv window and recurrent state.

use core::marker::PhantomData;

use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::shape::{Layout as TensorLayout, MAX_RANK, Shape};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorRef};

use crate::config::{LayerKind, ModelConfig};
use crate::kv_cache::{Family, KvCacheManager, KvCachePool, LayoutKind, PartSpec, part_bytes};
use crate::nn::{LayerKv, LinearLayerState, ParallelSpec};

/// Every attention layer's cache operands, plus the pool indices a step's page
/// tables are read through.
///
/// The views are held as `'static` because they alias pool reservations, not a
/// Rust borrow: holding `&KvCacheManager` here would lock the scheduler out of
/// the `&mut` it needs for `reserve` / `release` between steps. They are only
/// ever lent out bounded by `&self`. The contract this leans on — and which the
/// type system does not check — is that the runner is rebuilt together with the
/// manager: a pool rebuilt with a larger reservation moves its base.
pub struct KvBinding {
    /// Index of the append pool among the manager's pools.
    append_pool: usize,
    /// Tokens per page of the append pool (= `DecoderConfig::page_size`).
    page_size: u32,
    /// One entry per full-attention layer, by `attn_index`.
    attn: Vec<LayerKv<'static>>,
    /// The state pool's binding; `None` for a model without linear attention.
    state: Option<StateBinding>,
}

/// The state pool side of [`KvBinding`].
struct StateBinding {
    /// Index of the state pool among the manager's pools.
    pool: usize,
    /// Slabs per layer pool — the pool's page capacity (one page = one slot).
    pool_size: u32,
    /// One entry per linear-attention layer, by `state_index`.
    layers: Vec<LinearLayerState<'static>>,
    /// Per linear layer, `(slot 0 address, slab bytes)` of the conv window and
    /// the recurrent state: slot `q`'s slab is at `base + q × bytes`.
    slabs: Vec<[(DevicePtr, usize); 2]>,
}

impl KvBinding {
    /// Compose the operands for `cfg`'s layers from `kv`'s pools, at this
    /// rank's head shard (`spec`) and activation dtype `act`.
    ///
    /// Panics when the pools do not match the model — a missing pool, a layer
    /// count, page size, part shape or dtype that disagrees, or a layout this
    /// binding cannot address. These are construction-time wiring errors, so
    /// they fail loudly once rather than producing wrong addresses every step.
    pub fn new(cfg: &ModelConfig, kv: &KvCacheManager, spec: ParallelSpec, act: DType, device: DeviceId) -> Self {
        let n_full = cfg.layers.iter().filter(|&&k| k == LayerKind::FullAttention).count();
        let n_linear = cfg.layers.iter().filter(|&&k| k == LayerKind::LinearAttention).count();
        let append_pool = find_pool(kv, Family::Append)
            .expect("the runner needs an append pool: the ragged page indices every forward builds come from it");
        let state_pool = find_pool(kv, Family::Rolling);

        let d = cfg.decoder;
        let (local_kv, hd) = (spec.shard(d.kv_heads as usize), d.head_dim as usize);
        let pool = &kv.pools()[append_pool];
        let s = pool.spec();
        assert_eq!(s.layers(), n_full, "append pool layers must equal the full-attention layers");
        assert_eq!(s.units_per_page(), d.page_size as usize, "append pool page size must equal page_size");
        let kv_part = PartSpec { shape: vec![local_kv, hd], dtype: act };
        assert_eq!(s.parts(), &[kv_part.clone(), kv_part], "append pool parts must be this rank's [K, V]");

        let elem = act.size_bytes();
        let rows = pool.capacity() * d.page_size as usize;
        let attn = (0..n_full)
            .map(|l| {
                let (k, k_strides) = kv_operand(pool, l, 0, act, device, rows, local_kv, hd, elem);
                let (v, v_strides) = kv_operand(pool, l, 1, act, device, rows, local_kv, hd, elem);
                LayerKv { k, v, k_strides, v_strides }
            })
            .collect();

        let state = (n_linear > 0).then(|| {
            let pool = state_pool.expect("linear-attention layers need a state (rolling) pool");
            StateBinding::new(&kv.pools()[pool], pool, n_linear, act, device)
        });

        Self { append_pool, page_size: d.page_size, attn, state }
    }

    /// Index of the append pool — the pool [`KvMeta::from_tables`](crate::nn::KvMeta)
    /// reads page indices from.
    pub fn append_pool(&self) -> usize {
        self.append_pool
    }

    /// Tokens per append page.
    pub fn page_size(&self) -> u32 {
        self.page_size
    }

    /// The full-attention layers' caches, for [`KvCacheInputs::layers`](crate::nn::KvCacheInputs).
    pub fn attn_layers(&self) -> &[LayerKv<'_>] {
        &self.attn
    }

    /// Index of the state pool, when the model has linear-attention layers.
    /// Reserves what graph padding rows need: a one-token page table, of which
    /// the append page is what they write their K/V to. Returns the table, which
    /// the caller keeps for as long as the runner lives (releasing it would hand
    /// the page to a real sequence), and the page's id for
    /// [`GraphConfig::padding_page`](crate::runner::GraphConfig).
    pub fn reserve_padding(&self, kv: &mut KvCacheManager) -> hal_api::error::Result<(crate::kv_cache::KvPageTable, u32)> {
        let mut table = kv.new_page_table();
        kv.allocate_tokens_page(&mut table, 1)?;
        let page = table.pages(self.append_pool)[0];
        Ok((table, page))
    }

    pub fn state_pool(&self) -> Option<usize> {
        self.state.as_ref().map(|s| s.pool)
    }

    /// Slabs in each linear layer's pool, for [`LinearAttnInputs::pool_size`](crate::nn::LinearAttnInputs).
    pub fn pool_size(&self) -> u32 {
        self.state.as_ref().map_or(0, |s| s.pool_size)
    }

    /// The linear-attention layers' state pools, for
    /// [`LinearAttnInputs::layers`](crate::nn::LinearAttnInputs) (empty without
    /// linear attention).
    pub fn linear_layers(&self) -> &[LinearLayerState<'_>] {
        self.state.as_ref().map_or(&[], |s| &s.layers)
    }

    /// Every `(address, bytes)` slab state slot `slot` owns, across all linear
    /// layers — what a fresh sequence's state is zeroed through.
    pub fn state_slabs(&self, slot: u32) -> impl Iterator<Item = (DevicePtr, usize)> + '_ {
        self.state.iter().flat_map(|s| s.slabs.iter()).flatten().map(move |&(base, bytes)| {
            (DevicePtr { byte_offset: base.byte_offset + slot as usize * bytes, ..base }, bytes)
        })
    }
}

impl StateBinding {
    /// Bind the state pool `pool` (index `index`) to `n_linear` Gated DeltaNet
    /// layers at this rank's part shapes.
    ///
    /// Panics when the pool's parts are not `[conv window, recurrent state]` at
    /// these widths, or when a slab is not dense: the kernels address slot `q`
    /// as `base + q × slab`, so a pool that pads its per-page stride (the
    /// layer-major layout rounds every region stride up to
    /// 256 bytes) cannot be described by a flat
    /// `[pool_size, …]` descriptor.
    fn new(pool: &KvCachePool, index: usize, n_linear: usize, act: DType, device: DeviceId) -> Self {
        let s = pool.spec();
        assert_eq!(s.family(), Family::Rolling, "the state pool must be a rolling pool");
        assert_eq!(s.units_per_page(), 1, "the state pool must hold one cell per page (state form)");
        assert_eq!(s.layers(), n_linear, "state pool layers must equal the linear-attention layers");
        // Shapes belong to the cache contract, so the runner can bind state
        // without pulling a model family's private config into ModelConfig.
        let [conv_part, ssm_part] = s.parts() else {
            panic!("state pool parts must be [conv, ssm]");
        };
        let [conv_dim, window] = conv_part.shape.as_slice() else {
            panic!("conv state shape must be [channels, window]");
        };
        let [value_heads, vd, kd] = ssm_part.shape.as_slice() else {
            panic!("recurrent state shape must be [value_heads, value_dim, key_dim]");
        };
        assert_eq!(conv_part.dtype, act, "conv state must use the activation dtype");
        assert_eq!(ssm_part.dtype, DType::F32, "recurrent state must be F32");
        assert!([*conv_dim, *window, *value_heads, *vd, *kd].iter().all(|&d| d > 0), "empty state shape");

        let cap = pool.capacity();
        let layout = pool.layout();
        let mut layers = Vec::with_capacity(n_linear);
        let mut slabs = Vec::with_capacity(n_linear);
        for l in 0..n_linear {
            let [conv, ssm] = [(0, conv_part), (1, ssm_part)].map(|(part, p)| {
                let op = layout.operand(l, part);
                let bytes = part_bytes(p);
                assert_eq!(
                    op.page_stride, bytes,
                    "state slab ({l}, {part}) is padded to {} bytes from {bytes}: the GDN kernels need \
                     dense slots — size the part to a multiple of the page alignment",
                    op.page_stride,
                );
                (pool.ptr(op.offset), bytes)
            });
            layers.push(LinearLayerState {
                conv: tensor_ref(conv.0, act, device, &[cap, *conv_dim, *window]),
                ssm: tensor_ref(ssm.0, DType::F32, device, &[cap, *value_heads, *vd, *kd]),
            });
            slabs.push([conv, ssm]);
        }
        Self { pool: index, pool_size: cap as u32, layers, slabs }
    }
}

/// The index of the first pool of family `f`.
fn find_pool(kv: &KvCacheManager, f: Family) -> Option<usize> {
    kv.pools().iter().position(|p| p.spec().family() == f)
}

/// One full-attention (layer, part)'s cache: a flat
/// `[rows, local_kv, head_dim]` descriptor at the part's region base, plus the
/// `[page, slot, head]` element strides `paged_prefill` actually addresses it
/// through. Pages are `page_stride` bytes apart — padding included — while a
/// slot is one dense `local_kv × head_dim` row (the NHD form `append_kv`
/// writes).
#[allow(clippy::too_many_arguments)]
fn kv_operand(
    pool: &KvCachePool,
    layer: usize,
    part: usize,
    act: DType,
    device: DeviceId,
    rows: usize,
    local_kv: usize,
    hd: usize,
    elem: usize,
) -> (TensorRef<'static>, [i64; 3]) {
    assert_eq!(
        pool.spec().layout(),
        LayoutKind::LayerMajor,
        "the KV binding addresses layer-major pools only (token-major strides are unverified on the kernels)",
    );
    let op = pool.layout().operand(layer, part);
    assert_eq!(op.page_stride % elem, 0, "page stride must be a whole number of elements");
    let strides = [(op.page_stride / elem) as i64, (local_kv * hd) as i64, hd as i64];
    (tensor_ref(pool.ptr(op.offset), act, device, &[rows, local_kv, hd]), strides)
}

/// A contiguous `dims` view of `dtype` at `ptr`.
///
/// `'static` because the memory is a pool reservation, not a Rust allocation —
/// see [`KvBinding`] for the contract that keeps it valid.
fn tensor_ref(ptr: DevicePtr, dtype: DType, device: DeviceId, dims: &[usize]) -> TensorRef<'static> {
    let mut strides = [0isize; MAX_RANK];
    let mut acc = 1isize;
    for i in (0..dims.len()).rev() {
        strides[i] = acc;
        acc *= dims[i] as isize;
    }
    let empty = TensorDesc { dtype, shape: Shape { rank: 0, dims: [0; MAX_RANK] }, layout: TensorLayout::Contiguous };
    let desc = empty.as_strided(dims, &strides[..dims.len()]).contiguous();
    TensorRef { ptr, desc, device, lifetime: PhantomData }
}
