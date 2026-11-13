//! Observe device allocations and inject copy/completion failures over real cache slabs.
mod common;

use std::{any::Any, path::Path, sync::{Arc, atomic::{AtomicBool, AtomicUsize, Ordering}}, time::Duration};
use hal_api::{DevicePtr, DType, KernelError, Registry, Result};
use hal_api::backend::{DeviceContext, Kernels};
use hal_api::device::{Capabilities, DeviceId, DeviceProperties};
use hal_api::memory::{Allocation, DeviceAllocator, IpcMemory, MemoryInfo, MemoryKind, VirtualMemory};
use hal_api::stream::{ComputePartition, Event, GraphCapture, Stream, StreamPriority};
use velos_infer::{models::family_from_file, nn::ParallelSpec,
    runner::{KvBinding, ModelRunner, RunnerConfig}, weight_daemon::WeightSlab,
    weights::{components::Placement, store_random}};

struct FaultStream {
    inner: Arc<dyn Stream>,
    copies: AtomicUsize,
    fail_copy: AtomicUsize,
    fail_sync: AtomicBool,
}

impl Stream for FaultStream {
    fn device(&self) -> DeviceId { self.inner.device() }
    fn priority(&self) -> StreamPriority { self.inner.priority() }
    fn synchronize(&self) -> Result<()> {
        if self.fail_sync.load(Ordering::SeqCst) {
            return Err(KernelError::InvalidArgument { op: "injected sync", detail: "unknown completion".into() });
        }
        self.inner.synchronize()
    }
    fn synchronize_timeout(&self, _: Duration) -> Result<()> { self.synchronize() }
    fn is_complete(&self) -> Result<bool> {
        if self.fail_sync.load(Ordering::SeqCst) { Ok(false) } else { self.inner.is_complete() }
    }
    fn record_event(&self) -> Result<Box<dyn Event>> { self.inner.record_event() }
    fn wait_event(&self, e: &dyn Event) -> Result<()> { self.inner.wait_event(e) }
    fn enqueue_host_callback(&self, cb: Box<dyn FnOnce() + Send + 'static>) -> Result<()> { self.inner.enqueue_host_callback(cb) }
    fn copy_h2d(&self, d: DevicePtr, s: DevicePtr, n: usize) -> Result<()> { self.inner.copy_h2d(d, s, n) }
    fn copy_d2h(&self, d: DevicePtr, s: DevicePtr, n: usize) -> Result<()> { self.inner.copy_d2h(d, s, n) }
    fn copy_d2d(&self, d: DevicePtr, s: DevicePtr, n: usize) -> Result<()> {
        let index = self.copies.fetch_add(1, Ordering::SeqCst) + 1;
        if index == self.fail_copy.load(Ordering::SeqCst) {
            return Err(KernelError::InvalidArgument { op: "injected copy", detail: "partial refresh".into() });
        }
        self.inner.copy_d2d(d, s, n)
    }
    fn as_any(&self) -> &dyn Any { self }
}

struct ObservedContext {
    inner: Arc<dyn DeviceContext>,
    stream: Arc<dyn Stream>,
    allocations: AtomicUsize,
}

impl DeviceAllocator for ObservedContext {
    fn device(&self) -> DeviceId { self.inner.device() }
    fn allocate(&self, size: usize, align: usize, kind: MemoryKind) -> Result<Allocation> {
        if kind == MemoryKind::Device { self.allocations.fetch_add(1, Ordering::SeqCst); }
        self.inner.allocator().allocate(size, align, kind)
    }
    unsafe fn deallocate(&self, allocation: Allocation) -> Result<()> {
        // The wrapper preserves the underlying allocator's ownership contract.
        unsafe { self.inner.allocator().deallocate(allocation) }
    }
    fn preferred_alignment(&self) -> usize { self.inner.allocator().preferred_alignment() }
    fn allocation_granularity(&self, kind: MemoryKind) -> usize { self.inner.allocator().allocation_granularity(kind) }
    fn memory_info(&self) -> Result<MemoryInfo> { self.inner.allocator().memory_info() }
}

impl DeviceContext for ObservedContext {
    fn device(&self) -> DeviceId { self.inner.device() }
    fn backend_name(&self) -> &'static str { self.inner.backend_name() }
    fn properties(&self) -> &DeviceProperties { self.inner.properties() }
    fn capabilities(&self) -> &Capabilities { self.inner.capabilities() }
    fn allocator(&self) -> &dyn DeviceAllocator { self }
    fn create_stream(&self, priority: StreamPriority) -> Result<Arc<dyn Stream>> { self.inner.create_stream(priority) }
    fn default_stream(&self) -> &Arc<dyn Stream> { &self.stream }
    fn graph_capture(&self) -> Option<&dyn GraphCapture> { self.inner.graph_capture() }
    fn virtual_memory(&self) -> Option<&dyn VirtualMemory> { self.inner.virtual_memory() }
    fn ipc_memory(&self) -> Option<&dyn IpcMemory> { self.inner.ipc_memory() }
    fn root_partition(&self) -> Option<&dyn ComputePartition> { self.inner.root_partition() }
    fn kernels(&self) -> &dyn Kernels { self.inner.kernels() }
    fn as_any(&self) -> &dyn Any { self }
}

#[test]
fn snapshots_reuse_allocations_and_reject_partial_or_uncompleted_refreshes() {
    velos_infer::register();
    let backend = Registry::global().select_best().unwrap();
    let inner = backend.open(backend.devices().unwrap()[0]).unwrap();
    let stream = Arc::new(FaultStream { inner: inner.default_stream().clone(),
        copies: AtomicUsize::new(0), fail_copy: AtomicUsize::new(0), fail_sync: AtomicBool::new(false) });
    let observed = Arc::new(ObservedContext { inner, stream: stream.clone(), allocations: AtomicUsize::new(0) });
    let ctx: Arc<dyn DeviceContext> = observed.clone();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json");
    let family = family_from_file(&path).unwrap();
    let config = family.config();
    let spec = ParallelSpec::single();
    let layout = family.get_weights_meta(&Placement { spec, tp_rank: 0, ep_rank: 0 }).unwrap();
    let mut weights = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
    store_random(&layout, &mut weights, 0x5eed).unwrap();
    weights.finish_loading();
    let lin = common::linear_config(&path, &config.decoder);
    let mut cache = common::cache_manager(&ctx, config, lin, spec, 8);
    let binding = KvBinding::new(config, &cache, spec, DType::Bf16, ctx.device());
    let runner = ModelRunner::new(ctx.clone(), family.build_model(&weights).unwrap(), config,
        &cache, RunnerConfig { spec, act: DType::Bf16, comm: None }).unwrap();
    let mut a = cache.new_page_table();
    let mut b = cache.new_page_table();
    cache.allocate_tokens_page(&mut a, 1).unwrap();
    cache.allocate_tokens_page(&mut b, 1).unwrap();
    let state = |table: &velos_infer::kv_cache::KvPageTable, value| {
        let slot = table.pages(binding.state_pool().unwrap())[0];
        binding.state_slabs(slot).map(|(ptr, bytes)| {
            let data = vec![value; bytes];
            common::upload(&ctx, &*stream, ptr, &data);
            data
        }).collect::<Vec<_>>()
    };
    let a_bytes = state(&a, 17);
    let b_bytes = state(&b, 29);
    let initial = observed.allocations.load(Ordering::SeqCst);
    let mut snapshot = None;
    runner.snapshot_state_into(&a, &mut snapshot).unwrap();
    let allocated = observed.allocations.load(Ordering::SeqCst);
    assert_eq!(allocated - initial, a_bytes.len(), "one allocation per state slab");
    assert_eq!(snapshot.as_ref().unwrap().read_bytes().unwrap(), a_bytes);
    for (table, expected) in [(&a, &a_bytes), (&b, &b_bytes), (&a, &a_bytes)] {
        runner.snapshot_state_into(table, &mut snapshot).unwrap();
        assert_eq!(snapshot.as_ref().unwrap().read_bytes().unwrap(), *expected);
        assert_eq!(observed.allocations.load(Ordering::SeqCst), allocated, "refresh must allocate no device buffers");
    }
    assert!(a_bytes.len() >= 2, "fixture must have multiple slabs to inject a partial refresh");
    stream.fail_copy.store(stream.copies.load(Ordering::SeqCst) + 2, Ordering::SeqCst);
    assert!(runner.snapshot_state_into(&b, &mut snapshot).is_err());
    assert!(snapshot.as_ref().unwrap().read_bytes().is_err());
    assert!(runner.restore_state(&a, snapshot.as_ref().unwrap()).is_err());
    assert!(runner.restore_state(&b, snapshot.as_ref().unwrap()).is_err());
    stream.fail_copy.store(0, Ordering::SeqCst);
    runner.snapshot_state_into(&a, &mut snapshot).unwrap();
    stream.fail_sync.store(true, Ordering::SeqCst);
    assert!(runner.snapshot_state_into(&b, &mut snapshot).is_err());
    stream.fail_sync.store(false, Ordering::SeqCst);
    assert!(snapshot.as_ref().unwrap().read_bytes().is_err(), "later completion cannot validate a failed refresh");
    assert!(runner.restore_state(&b, snapshot.as_ref().unwrap()).is_err());
    runner.snapshot_state_into(&b, &mut snapshot).unwrap();
    assert_eq!(snapshot.as_ref().unwrap().read_bytes().unwrap(), b_bytes);
    assert_eq!(observed.allocations.load(Ordering::SeqCst), allocated);
    let empty_table = cache.new_page_table();
    assert!(runner.snapshot_state_into(&empty_table, &mut snapshot).is_err());
    assert_eq!(snapshot.as_ref().unwrap().read_bytes().unwrap(), b_bytes, "validation errors do not modify storage");
    let other_ctx: Arc<dyn DeviceContext> = Arc::new(ObservedContext {
        inner: observed.inner.clone(), stream: observed.inner.default_stream().clone(),
        allocations: AtomicUsize::new(0),
    });
    let other_runner = ModelRunner::new(other_ctx, family.build_model(&weights).unwrap(), config,
        &cache, RunnerConfig { spec, act: DType::Bf16, comm: None }).unwrap();
    assert!(other_runner.snapshot_state_into(&b, &mut snapshot).is_err());
    assert!(other_runner.restore_state(&b, snapshot.as_ref().unwrap()).is_err());
    assert_eq!(snapshot.as_ref().unwrap().read_bytes().unwrap(), b_bytes);
    runner.restore_state(&b, snapshot.as_ref().unwrap()).unwrap();
    cache.release_tokens_page(&mut a);
    cache.release_tokens_page(&mut b);
}
