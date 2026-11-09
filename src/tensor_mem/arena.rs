//! Bump-offset arena over one `hal_api` allocation, plus the `Frame` scope that
//! rewinds it and the `Tensor` handle it hands out.
//!
//! Safety model: `tensor(&self)` borrows its frame shared and the bump cursor is
//! `Cell` interior-mutable, so a frame cannot drop (rewind) while its tensors are
//! alive. Several frames may be open on one arena, but they are a stack: only the
//! youngest may allocate and they must drop youngest first (both checked at
//! runtime), otherwise a rewind would free memory an older frame still hands out.
//! Distinct tensors are distinct offsets (bump never overlaps), which is what
//! makes handing out `TensorMut` sound.
//!
//! The arena also owns a pinned host region, cut by its own cursor under the same
//! frame discipline ([`Frame::pinned_scratch`]). Frames know nothing about
//! streams: rewinding a frame makes its device and host bytes reusable at once,
//! so whoever queued asynchronous work that reads or writes them must have
//! synchronized before the frame drops.

use core::marker::PhantomData;
use std::cell::Cell;
use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::memory::{Allocation, MemoryKind, Workspace};
use hal_api::quant::{PackFormat, QuantGranularity, QuantScheme, QuantizedTensorMut, QuantizedTensorRef, ScaleLayout};
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorMut, TensorRef};

use super::dtype::dtype_bytes;

/// A tensor placed in an arena: a device pointer + descriptor, tied by lifetime
/// to the [`Frame`] it came from. Convert to `hal_api` views to feed kernels.
#[derive(Debug)]
pub struct Tensor<'a> {
    ptr: DevicePtr,
    desc: TensorDesc,
    device: DeviceId,
    _frame: PhantomData<&'a ()>,
}

impl Tensor<'_> {
    /// Read-only view for an operand.
    pub fn as_ref(&self) -> TensorRef<'_> {
        TensorRef { ptr: self.ptr, desc: self.desc, device: self.device, lifetime: PhantomData }
    }
    /// Writable view for an output. Exclusive by `&mut self`.
    pub fn as_mut(&mut self) -> TensorMut<'_> {
        TensorMut { ptr: self.ptr, desc: self.desc, device: self.device, lifetime: PhantomData }
    }
    /// Shape/dtype/layout descriptor.
    pub fn desc(&self) -> &TensorDesc {
        &self.desc
    }
    /// Device the bytes live on.
    pub fn device(&self) -> DeviceId {
        self.device
    }
    /// Backing pointer (base + byte offset within the slab).
    pub fn ptr(&self) -> DevicePtr {
        self.ptr
    }

    /// Views for an **in-place** op: an exclusive output and a read-only input
    /// over the *same* bytes. Only use for ops whose contract permits exact
    /// aliasing (e.g. `rms_norm`); partial overlap would be UB.
    ///
    /// Sound at the Rust level because both are owned descriptors (copies of
    /// ptr/desc), not references into `self`; they only share the `&mut self`
    /// lifetime, so `self` stays locked while they live. The device-memory
    /// aliasing is intended and upheld by the op's documented contract.
    pub fn as_inout(&mut self) -> (TensorMut<'_>, TensorRef<'_>) {
        let out = TensorMut { ptr: self.ptr, desc: self.desc, device: self.device, lifetime: PhantomData };
        let input = TensorRef { ptr: self.ptr, desc: self.desc, device: self.device, lifetime: PhantomData };
        (out, input)
    }
}

/// A quantized tensor placed in an arena: the packed payload and the block scales
/// as two arena tensors, plus the format metadata `hal_api` needs to read them.
/// Convert to `hal_api` views to feed kernels, like [`Tensor`].
#[derive(Debug)]
pub struct QuantTensor<'a> {
    packed: Tensor<'a>,
    scales: Tensor<'a>,
    scheme: QuantScheme,
    pack: PackFormat,
    scale_layout: ScaleLayout,
    logical_shape: Shape,
}

impl QuantTensor<'_> {
    /// Read-only view for an operand.
    pub fn as_ref(&self) -> QuantizedTensorRef<'_> {
        QuantizedTensorRef {
            packed: self.packed.as_ref(),
            scales: self.scales.as_ref(),
            zero_points: None,
            group_bias: None,
            scheme: self.scheme,
            pack: self.pack,
            scale_layout: self.scale_layout,
            logical_shape: self.logical_shape,
        }
    }
    /// Writable view for the destination of a quantize op. Exclusive by `&mut self`.
    pub fn as_mut(&mut self) -> QuantizedTensorMut<'_> {
        QuantizedTensorMut {
            packed: self.packed.as_mut(),
            scales: self.scales.as_mut(),
            zero_points: None,
            scheme: self.scheme,
            pack: self.pack,
            scale_layout: self.scale_layout,
            logical_shape: self.logical_shape,
        }
    }
    /// Logical (dequantized) extents.
    pub fn logical_shape(&self) -> &Shape {
        &self.logical_shape
    }
    /// Device the bytes live on.
    pub fn device(&self) -> DeviceId {
        self.packed.device
    }
}

/// Either kind of arena tensor, for code that holds both without caring which.
/// Kernels still take the concrete views: match to reach them.
#[derive(Debug)]
pub enum AnyTensor<'a> {
    Dense(Tensor<'a>),
    Quant(QuantTensor<'a>),
}

impl AnyTensor<'_> {
    /// Extents of the values the tensor represents: the shape itself for a dense
    /// tensor, the dequantized extents for a quantized one.
    pub fn logical_shape(&self) -> &Shape {
        match self {
            AnyTensor::Dense(t) => &t.desc.shape,
            AnyTensor::Quant(q) => q.logical_shape(),
        }
    }
    /// Device the bytes live on.
    pub fn device(&self) -> DeviceId {
        match self {
            AnyTensor::Dense(t) => t.device(),
            AnyTensor::Quant(q) => q.device(),
        }
    }
    /// The dense tensor, if this is one.
    pub fn as_dense(&self) -> Option<&Tensor<'_>> {
        match self {
            AnyTensor::Dense(t) => Some(t),
            AnyTensor::Quant(_) => None,
        }
    }
    /// The quantized tensor, if this is one.
    pub fn as_quant(&self) -> Option<&QuantTensor<'_>> {
        match self {
            AnyTensor::Quant(q) => Some(q),
            AnyTensor::Dense(_) => None,
        }
    }
}

impl<'a> From<Tensor<'a>> for AnyTensor<'a> {
    fn from(t: Tensor<'a>) -> Self {
        AnyTensor::Dense(t)
    }
}

impl<'a> From<QuantTensor<'a>> for AnyTensor<'a> {
    fn from(q: QuantTensor<'a>) -> Self {
        AnyTensor::Quant(q)
    }
}

/// What backs an arena's bytes.
enum Backing {
    /// Slabs owned from `ctx`'s allocator; freed once on drop. `pinned` is the
    /// host staging region, absent when none was requested.
    Real { ctx: Arc<dyn DeviceContext>, slab: Allocation, pinned: Option<Allocation> },
    /// No real memory: sizing/dry-run mode that only tracks the cursors.
    Counting,
}

/// A bump cursor with its high-water mark.
struct Cursor {
    at: Cell<usize>,
    high_water: Cell<usize>,
}

impl Cursor {
    fn new() -> Self {
        Self { at: Cell::new(0), high_water: Cell::new(0) }
    }

    /// Advances past `bytes` at `align`; returns the start offset.
    fn bump(&self, bytes: usize, align: usize, capacity: usize, what: &str) -> usize {
        let start = self.at.get().next_multiple_of(align);
        let end = start + bytes;
        assert!(end <= capacity, "{what} out of memory: need {end} bytes, capacity {capacity}");
        self.at.set(end);
        if end > self.high_water.get() {
            self.high_water.set(end);
        }
        start
    }
}

/// A bump allocator over one reserved device region (or a virtual counting
/// region), plus an optional pinned host region cut the same way.
pub struct DeviceArena {
    device: DeviceId,
    base: DevicePtr,
    capacity: usize,
    align: usize,
    cursor: Cursor,
    pinned_base: DevicePtr,
    pinned_capacity: usize,
    pinned_cursor: Cursor,
    backing: Backing,
    /// Number of open frames; only the youngest may allocate, because dropping
    /// it rewinds the cursors past anything an older frame took meanwhile.
    depth: Cell<usize>,
}

impl DeviceArena {
    /// Reserves `bytes` of device memory from `ctx`'s allocator, with no pinned
    /// host region. Freed on drop.
    pub fn with_capacity(ctx: Arc<dyn DeviceContext>, bytes: usize) -> Result<Self> {
        Self::with_pinned(ctx, bytes, 0)
    }

    /// Like [`with_capacity`](Self::with_capacity), plus `pinned_bytes` of pinned
    /// host memory for [`Frame::pinned_scratch`].
    pub fn with_pinned(ctx: Arc<dyn DeviceContext>, bytes: usize, pinned_bytes: usize) -> Result<Self> {
        let align = ctx.allocator().preferred_alignment();
        let slab = ctx.allocator().allocate(bytes.max(1), align, MemoryKind::Device)?;
        let pinned = if pinned_bytes == 0 {
            None
        } else {
            match ctx.allocator().allocate(pinned_bytes, align, MemoryKind::HostPinned) {
                Ok(p) => Some(p),
                Err(e) => {
                    // SAFETY: `slab` came from this allocator and is not used again.
                    let _ = unsafe { ctx.allocator().deallocate(slab) };
                    return Err(e);
                }
            }
        };
        let device = ctx.device();
        Ok(Self {
            device,
            base: slab.ptr,
            capacity: slab.size,
            align,
            cursor: Cursor::new(),
            pinned_base: pinned.map_or(DevicePtr { base: 0, byte_offset: 0 }, |p| p.ptr),
            pinned_capacity: pinned.map_or(0, |p| p.size),
            pinned_cursor: Cursor::new(),
            backing: Backing::Real { ctx, slab, pinned },
            depth: Cell::new(0),
        })
    }

    /// A counting arena: backs no memory, only records the high-water marks, for
    /// the shape-only sizing pass. `align` should match the target allocator's
    /// `preferred_alignment` so the measured peak matches a real run. Its pinned
    /// scratch has no host memory behind it: never write through it.
    pub fn counting(device: DeviceId, align: usize) -> Self {
        Self {
            device,
            base: DevicePtr { base: 0, byte_offset: 0 },
            capacity: usize::MAX,
            align: align.max(1),
            cursor: Cursor::new(),
            pinned_base: DevicePtr { base: 0, byte_offset: 0 },
            pinned_capacity: usize::MAX,
            pinned_cursor: Cursor::new(),
            backing: Backing::Counting,
            depth: Cell::new(0),
        }
    }

    /// Opens a scope; all tensors and pinned scratch allocated from it are freed
    /// when it drops.
    pub fn frame(&self) -> Frame<'_> {
        let depth = self.depth.get();
        self.depth.set(depth + 1);
        Frame {
            arena: self,
            mark: self.cursor.at.get(),
            pinned_mark: self.pinned_cursor.at.get(),
            depth,
        }
    }

    /// Peak device bytes ever in use: the number to size a real arena from.
    pub fn high_water(&self) -> usize {
        self.cursor.high_water.get()
    }

    /// Peak pinned host bytes ever in use.
    pub fn pinned_high_water(&self) -> usize {
        self.pinned_cursor.high_water.get()
    }

    /// Total reserved device bytes (`usize::MAX` for a counting arena).
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Total reserved pinned host bytes (`usize::MAX` for a counting arena).
    pub fn pinned_capacity(&self) -> usize {
        self.pinned_capacity
    }

    /// Device the arena serves.
    pub fn device(&self) -> DeviceId {
        self.device
    }

    /// Sub-allocates `bytes` at the aligned cursor; advances it. Shared `&self`
    /// (cursor is `Cell`) so many tensors can be taken from one frame.
    fn bump(&self, bytes: usize) -> DevicePtr {
        let start = self.cursor.bump(bytes, self.align, self.capacity, "arena");
        DevicePtr { base: self.base.base, byte_offset: self.base.byte_offset + start }
    }

    /// Pinned memory is host-addressable and callers use `base` as the host
    /// address, so the cut offset is folded into `base`.
    fn bump_pinned(&self, bytes: usize) -> DevicePtr {
        let start = self.pinned_cursor.bump(bytes, self.align, self.pinned_capacity, "pinned arena");
        DevicePtr { base: self.pinned_base.base + start as u64, byte_offset: self.pinned_base.byte_offset }
    }
}

impl Drop for DeviceArena {
    fn drop(&mut self) {
        if let Backing::Real { ctx, slab, pinned } = &self.backing {
            // SAFETY: both regions came from this ctx's allocator and are freed
            // exactly once here; no Frame/Tensor can still borrow them.
            unsafe {
                let _ = ctx.allocator().deallocate(*slab);
                if let Some(pinned) = pinned {
                    let _ = ctx.allocator().deallocate(*pinned);
                }
            }
        }
    }
}

/// A scope over a [`DeviceArena`]. On drop it rewinds both cursors to where the
/// frame started, a bulk free of every tensor and pinned buffer taken from it.
/// It does not synchronize: work queued against its memory must be complete by
/// then.
pub struct Frame<'a> {
    arena: &'a DeviceArena,
    mark: usize,
    pinned_mark: usize,
    depth: usize,
}

/// A window of the arena's pinned host region. Reading or writing it from the
/// host is only valid on a real arena.
pub(crate) struct Staging<'f> {
    workspace: Workspace<'f>,
}

impl Staging<'_> {
    pub(crate) fn workspace(&self) -> Workspace<'_> {
        Workspace {
            ptr: self.workspace.ptr,
            size: self.workspace.size,
            lifetime: PhantomData,
        }
    }
}

impl Frame<'_> {
    /// `bytes` of pinned host memory, valid until the frame drops. Copies queued
    /// from or into it must complete (synchronize) before then.
    pub(crate) fn pinned_scratch(&self, bytes: usize) -> Staging<'_> {
        self.assert_innermost();
        let ptr = self.arena.bump_pinned(bytes);
        Staging { workspace: Workspace { ptr, size: bytes, lifetime: PhantomData } }
    }

    fn assert_innermost(&self) {
        assert_eq!(
            self.depth + 1,
            self.arena.depth.get(),
            "allocation from a frame that has a younger frame still open"
        );
    }

    /// Allocates a contiguous tensor of `dtype` and `shape` in the arena.
    pub fn tensor(&self, dtype: DType, shape: &[usize]) -> Tensor<'_> {
        self.assert_innermost();
        let elems: usize = shape.iter().product();
        let ptr = self.arena.bump(elems * dtype_bytes(dtype));
        Tensor { ptr, desc: TensorDesc { dtype, shape: to_shape(shape), layout: Layout::Contiguous }, device: self.arena.device, _frame: PhantomData }
    }

    /// Allocates a tensor with the same dtype and shape as `other`.
    pub fn tensor_like(&self, other: &Tensor<'_>) -> Tensor<'_> {
        let s = &other.desc.shape;
        self.tensor(other.desc.dtype, &s.dims[..s.rank as usize])
    }

    /// Allocates a quantized tensor with dequantized extents `logical_shape`: the
    /// packed payload and its block scales, the latter sized for `scale_layout`.
    ///
    /// Only FP8 E4M3 with `Block` granularity over a 2-D shape is supported so
    /// far; anything else panics.
    pub fn quant_tensor(
        &self,
        scheme: QuantScheme,
        pack: PackFormat,
        scale_layout: ScaleLayout,
        logical_shape: &[usize],
    ) -> QuantTensor<'_> {
        let (dtype, num_scales) = match (scheme, logical_shape) {
            (QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows, cols } }, &[m, k]) => {
                (DType::F8E4M3, scale_layout.num_scales(m.div_ceil(rows), k.div_ceil(cols)))
            }
            _ => panic!("quant_tensor: unsupported scheme {scheme:?} for shape {logical_shape:?}"),
        };
        let packed = self.tensor(dtype, logical_shape);
        let scales = self.tensor(DType::F32, &[num_scales]);
        QuantTensor { packed, scales, scheme, pack, scale_layout, logical_shape: to_shape(logical_shape) }
    }
}

impl Drop for Frame<'_> {
    fn drop(&mut self) {
        assert!(
            self.arena.depth.get() == self.depth + 1 || std::thread::panicking(),
            "frames must be dropped youngest first"
        );
        self.arena.depth.set(self.depth);
        self.arena.cursor.at.set(self.mark);
        self.arena.pinned_cursor.at.set(self.pinned_mark);
    }
}

/// Builds a fixed-capacity `Shape` from a slice of extents.
fn to_shape(dims: &[usize]) -> Shape {
    assert!(dims.len() <= MAX_RANK, "rank {} exceeds MAX_RANK {MAX_RANK}", dims.len());
    let mut s = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
    s.dims[..dims.len()].copy_from_slice(dims);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    use hal_api::device::{DeviceKind, OpGroup};
    use hal_api::{Executor, Registry};

    fn open_ctx() -> Option<Arc<dyn DeviceContext>> {
        crate::register();
        let backend = Registry::global().select_best().ok()?;
        let device = *backend.devices().unwrap_or_default().first()?;
        backend.open(device).ok()
    }

    // Deterministic, no backend needed: a counting arena's offset/rewind math.
    #[test]
    fn counting_arena_offsets_align_rewind_and_track_high_water() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let arena = DeviceArena::counting(dev, 256);
        {
            let f = arena.frame();
            let a = f.tensor(DType::F32, &[4]); // 16 B at offset 0
            let b = f.tensor(DType::F32, &[8]); // 32 B, aligned up to 256
            assert_eq!(a.ptr().byte_offset, 0);
            assert_eq!(b.ptr().byte_offset, 256);
            assert_eq!(a.desc().shape.rank, 1);
        } // frame drops -> rewind
        assert_eq!(arena.high_water(), 256 + 32); // peak survives the rewind
        let f = arena.frame();
        let c = f.tensor(DType::F32, &[4]);
        assert_eq!(c.ptr().byte_offset, 0); // reused from the base
    }

    #[test]
    fn quant_tensor_sizes_scales_for_the_layout() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let scheme = QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows: 1, cols: 128 } };
        // 3 tokens x 256 -> a 3 x 2 block grid.
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let q = f.quant_tensor(scheme, PackFormat::Linear, ScaleLayout::RowMajor, &[3, 256]);
        let v = q.as_ref();
        assert_eq!(v.packed.desc.dtype, DType::F8E4M3);
        assert_eq!(v.scales.desc.shape.dims[0], 6);
        assert_eq!(v.logical_shape.dims[..2], [3, 256]);
        assert_eq!(arena.high_water(), 768 + 6 * 4);

        // TMA-aligned: tokens padded 3 -> 4, so 2 x 4 scales.
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let q = f.quant_tensor(scheme, PackFormat::Linear, ScaleLayout::MnMajorTmaAligned, &[3, 256]);
        assert_eq!(q.as_ref().scales.desc.shape.dims[0], 8);
    }

    #[test]
    fn any_tensor_reports_logical_shape_and_variant() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let scheme = QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows: 1, cols: 128 } };
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let dense: AnyTensor = f.tensor(DType::F32, &[2, 5]).into();
        let quant: AnyTensor = f.quant_tensor(scheme, PackFormat::Linear, ScaleLayout::RowMajor, &[3, 256]).into();
        assert_eq!(dense.logical_shape().dims[..2], [2, 5]);
        assert_eq!(quant.logical_shape().dims[..2], [3, 256]);
        assert_eq!(dense.device(), dev);
        assert_eq!(quant.device(), dev);
        assert!(dense.as_dense().is_some() && dense.as_quant().is_none());
        assert!(quant.as_quant().is_some() && quant.as_dense().is_none());
    }

    #[test]
    #[should_panic(expected = "unsupported scheme")]
    fn quant_tensor_rejects_unsupported_schemes() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let scheme = QuantScheme::Int8 { granularity: QuantGranularity::PerTensor };
        let _ = f.quant_tensor(scheme, PackFormat::Linear, ScaleLayout::RowMajor, &[3, 256]);
    }

    #[test]
    fn pinned_scratch_is_cut_by_its_own_cursor_and_rewinds_with_the_frame() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let first = f.pinned_scratch(10);
        assert_eq!(first.workspace().ptr.base, 0);
        for _ in 0..3 {
            let g = arena.frame();
            let a = g.pinned_scratch(10);
            assert_eq!(a.workspace().ptr.base, 256); // same slot every round
            let _ = g.tensor(DType::F32, &[4]);
        }
        assert_eq!(f.pinned_scratch(10).workspace().ptr.base, 256);
        assert_eq!(arena.pinned_high_water(), 256 + 10);
        assert_eq!(arena.high_water(), 16);
    }

    #[test]
    fn real_pinned_region_is_reused_across_frames() {
        let Some(ctx) = open_ctx() else { return };
        let arena = DeviceArena::with_pinned(ctx, 64, 1024).unwrap();
        assert!(arena.pinned_capacity() >= 1024);
        let mut seen = Vec::new();
        for round in 0u8..3 {
            let frame = arena.frame();
            let staging = frame.pinned_scratch(4);
            let ptr = staging.workspace().ptr;
            // SAFETY: freshly cut from a real pinned region of at least 4 bytes.
            unsafe { std::ptr::write_bytes(ptr.base as *mut u8, round, 4) };
            seen.push(ptr.base);
        }
        assert!(seen.windows(2).all(|w| w[0] == w[1]), "same host bytes every round");
        let frame = arena.frame();
        let (a, b) = (frame.pinned_scratch(4), frame.pinned_scratch(4));
        assert_ne!(a.workspace().ptr.base, b.workspace().ptr.base, "live buffers are distinct");
    }

    #[test]
    #[should_panic(expected = "pinned arena out of memory")]
    fn pinned_scratch_without_a_pinned_region_panics() {
        let Some(ctx) = open_ctx() else { panic!("pinned arena out of memory (no device)") };
        let arena = DeviceArena::with_capacity(ctx, 64).unwrap();
        let f = arena.frame();
        let _ = f.pinned_scratch(4);
    }

    #[test]
    fn younger_frame_rewinds_to_its_mark_and_keeps_older_tensors() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let older = f.tensor(DType::F32, &[4]); // offset 0
        for _ in 0..3 {
            let g = arena.frame();
            let a = g.tensor(DType::F32, &[4]);
            assert_eq!(a.ptr().byte_offset, 256); // same slot every round
        }
        assert_eq!(older.ptr().byte_offset, 0);
        let next = f.tensor(DType::F32, &[4]);
        assert_eq!(next.ptr().byte_offset, 256);
    }

    #[test]
    #[should_panic(expected = "younger frame still open")]
    fn older_frame_cannot_allocate_while_a_younger_one_is_open() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let arena = DeviceArena::counting(dev, 256);
        let f = arena.frame();
        let _g = arena.frame();
        let _ = f.tensor(DType::F32, &[4]);
    }

    #[test]
    #[should_panic(expected = "out of memory")]
    fn overflowing_a_capped_arena_panics() {
        let dev = DeviceId { kind: DeviceKind::Cpu, index: 0 };
        let mut arena = DeviceArena::counting(dev, 1);
        arena.capacity = 8; // simulate a tiny real slab
        let f = arena.frame();
        let _ = f.tensor(DType::F32, &[4]); // 16 B > 8 B -> panic
    }

    // In-place rms_norm over the *same* arena buffer via `as_inout`, on the real
    // backend. Skips where there's no device or the backend lacks the Norm group.
    #[test]
    fn as_inout_runs_rms_norm_in_place() {
        const HID: usize = 4;
        let Some(ctx) = open_ctx() else {
            eprintln!("no device on this host; skipping");
            return;
        };
        if !ctx.capabilities().op_groups.contains(&OpGroup::Norm) {
            eprintln!("backend has no Norm group; skipping");
            return;
        }
        let stream = ctx.default_stream().clone();
        let exec = Executor::new(ctx.clone(), stream.clone());
        let arena = DeviceArena::with_capacity(ctx.clone(), 4096).unwrap();

        let frame = arena.frame();
        let mut x = frame.tensor(DType::F32, &[HID]);
        let w = frame.tensor(DType::F32, &[HID]);

        // Backend-agnostic seed/read: staging + stream copies, no device deref.
        let xv = [1.0f32, 2.0, 3.0, 4.0];
        let wv = [1.0f32; HID];
        crate::testutil::upload(&ctx, &*stream, x.ptr(), &xv);
        crate::testutil::upload(&ctx, &*stream, w.ptr(), &wv);

        // out and input alias x exactly — the in-place path.
        let (out, input) = x.as_inout();
        exec.rms_norm(out, input, w.as_ref(), 1e-6).expect("rms_norm runs");

        let got = crate::testutil::download(&ctx, &*stream, x.ptr(), HID);
        let inv = 1.0 / (xv.iter().map(|v| v * v).sum::<f32>() / HID as f32 + 1e-6).sqrt();
        for i in 0..HID {
            assert!((got[i] - xv[i] * inv).abs() < 1e-5, "{} vs {}", got[i], xv[i] * inv);
        }
    }
}
