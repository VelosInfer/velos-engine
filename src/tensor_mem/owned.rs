//! Owned storage retained beyond an activation frame; all accesses use one stream.
use std::sync::Arc;
use hal_api::{DType, DevicePtr, TensorDesc, TensorRef};
use hal_api::backend::DeviceContext;
use hal_api::error::{KernelError, Result};
use hal_api::memory::{Allocation, MemoryKind};
use hal_api::shape::{Shape, Layout, MAX_RANK};
use hal_api::stream::Stream;

pub struct OwnedTensor {
    ctx: Arc<dyn DeviceContext>,
    stream: Arc<dyn Stream>,
    allocation: Option<Allocation>,
    desc: TensorDesc,
    shape: Vec<usize>,
}

impl OwnedTensor {
    pub fn new(ctx: Arc<dyn DeviceContext>, stream: Arc<dyn Stream>, dtype: DType, shape: &[usize]) -> Result<Self> {
        if stream.device() != ctx.device() || shape.is_empty() || shape.len() > MAX_RANK || shape.contains(&0) {
            return Err(KernelError::InvalidArgument { op: "OwnedTensor::new", detail: "invalid device or shape".into() });
        }
        let bytes = shape.iter().try_fold(dtype.size_bytes(), |n, d| n.checked_mul(*d))
            .ok_or_else(|| KernelError::InvalidArgument { op: "OwnedTensor::new", detail: "shape overflow".into() })?;
        let allocation = ctx.allocator().allocate(bytes, ctx.allocator().preferred_alignment(), MemoryKind::Device)?;
        let mut dims = [0; MAX_RANK];
        dims[..shape.len()].copy_from_slice(shape);
        Ok(Self { ctx, stream, allocation: Some(allocation),
            desc: TensorDesc { dtype, shape: Shape { rank: shape.len() as u8, dims }, layout: Layout::Contiguous },
            shape: shape.to_vec() })
    }

    pub(crate) fn ptr(&self) -> DevicePtr { self.allocation.as_ref().unwrap().ptr }
    pub fn as_ref(&self) -> TensorRef<'_> {
        TensorRef { ptr: self.ptr(), desc: self.desc, device: self.ctx.device(), lifetime: core::marker::PhantomData }
    }

    /// Export owned storage after completing its stream. Diagnostic/checkpoint
    /// callers pay for a host copy; normal speculative replay stays device-side.
    pub fn read_bytes(&self) -> Result<Vec<u8>> {
        let bytes = self.shape.iter().product::<usize>() * self.desc.dtype.size_bytes();
        let exec = hal_api::Executor::new(self.ctx.clone(), self.stream.clone());
        let pin = exec.pinned_scratch(bytes)?;
        self.stream.copy_d2h(pin.workspace().ptr, self.ptr(), bytes)?;
        self.stream.synchronize()?;
        let ptr = pin.workspace().ptr;
        Ok(unsafe { core::slice::from_raw_parts((ptr.base + ptr.byte_offset as u64) as *const u8, bytes) }.to_vec())
    }
}

impl crate::speculative::contracts::TensorLease for OwnedTensor {
    fn shape(&self) -> &[usize] { &self.shape }
    fn dtype(&self) -> DType { self.desc.dtype }
}

impl Drop for OwnedTensor {
    fn drop(&mut self) {
        if !self.stream.is_complete().unwrap_or(false) && self.stream.synchronize().is_err() {
            // Keep both allocation and device context alive when completion is
            // unknown. Reusing these bytes could corrupt another request.
            self.allocation.take();
            std::mem::forget(self.ctx.clone());
            std::mem::forget(self.stream.clone());
            eprintln!("owned tensor quarantined after failed stream drain");
            return;
        }
        if let Some(allocation) = self.allocation.take() {
            let _ = unsafe { self.ctx.allocator().deallocate(allocation) };
        }
    }
}
