//! The whole path a request's weights take, through the crate's public API
//! only, in four stages:
//!
//! 1. **init** — pick a backend and device, check it can run the model;
//! 2. **config** — select the model family from `config.json`, open the
//!    checkpoint;
//! 3. **weights** — per rank: weight layout → device slab → weights in it
//!    (the daemon's side), then the start-up check and the model built over
//!    the slab (the engine's side);
//! 4. **execute** — a sizing dry run, then the real forward in exactly the
//!    measured memory.
//!
//! Weights come from VELOS_TEST_WEIGHTS (a BF16 checkpoint, every layer) or
//! the downloaded `.weight/qwen3.6-4layers`. Otherwise, a shrunk BF16 config
//! (`tests/fixtures/qwen3.5-tiny-bf16`) with random weights stored straight
//! from its layout, so the run needs no download. Runs at tp=1 and tp=2 (one
//! thread per rank, joined into a real collective group); the ranks of a run
//! must agree, and on real weights so must the two runs.

mod common;

use std::path::Path;
use std::sync::{Arc, Mutex};

use hal_api::backend::{DeviceContext, KernelBackend};
use hal_api::device::{DeviceId, OpGroup};
use hal_api::dtype::DType;
use hal_api::error::Result;
use hal_api::ops::collective::{CommId, Communicator};
use hal_api::stream::Stream;
use hal_api::tensor::TensorRef;
use hal_api::trace::{OpCall, OpTrace};
use hal_api::{Executor, Registry};

use common::{Rng, bf16, download, linear_config, real_checkpoint_dir, upload};
use velos_infer::config::{DecoderConfig, LayerKind};
use velos_infer::models::{ModelFamily, family_from_file};
use velos_infer::nn::blocks::GatedDeltaNetConfig;
use velos_infer::nn::{Ctx, ForwardBatch, LinearAttnInputs, LinearLayerState, Model, ParallelSpec};
use velos_infer::tensor_mem::{DeviceArena, Frame};
use velos_infer::weight_daemon::WeightSlab;
use velos_infer::weights::Checkpoint;
use velos_infer::weights::components::Placement;
use velos_infer::weights::store_random;

/// Tokens in the batch.
const T: usize = 4;

/// Op groups the forward needs.
const REQUIRED: [OpGroup; 9] = [
    OpGroup::Norm,
    OpGroup::Matmul,
    OpGroup::Attention,
    OpGroup::Position,
    OpGroup::Transform,
    OpGroup::Quant,
    OpGroup::Elementwise,
    OpGroup::LinearAttention,
    OpGroup::Moe,
];

#[test]
fn loads_and_runs_the_model_end_to_end() {
    // 1. init
    let Some(env) = init() else { return };
    // 2. config
    let setup = configure();

    // 3 + 4, once per tensor-parallel degree.
    let mut outputs: Vec<Vec<f32>> = Vec::new();
    for tp in [1, 2] {
        if tp > 1 && !env.collective {
            eprintln!("backend has no Collective group; skipping tp={tp}");
            continue;
        }
        outputs.push(run_tp(&env, &setup, tp));
    }

    // Sharding changes only the order partial sums are reduced in — checkable
    // when both runs shard the same (real) weights. Random resident tensors
    // are not shards of one model, so the mock run skips this.
    if setup.ckpt.is_some() && outputs.len() == 2 {
        let err = rel_l2(&outputs[1], &outputs[0]);
        eprintln!("tp=2 vs tp=1: relative L2 error {err:.2e}");
        assert!(err < 2e-2, "tp=2 vs tp=1: relative L2 error {err}");
    }
}

// ---- 1. init ------------------------------------------------------------------

/// The backend, its devices, and what they can do.
struct Env {
    backend: Arc<dyn KernelBackend>,
    devices: Vec<DeviceId>,
    /// A context on the first device, for capability and comm-id queries.
    probe: Arc<dyn DeviceContext>,
    collective: bool,
}

/// `None` (with a note) when there is no backend or device able to run the
/// forward.
fn init() -> Option<Env> {
    velos_infer::register();
    let Ok(backend) = Registry::global().select_best() else {
        eprintln!("no backend; skipping");
        return None;
    };
    let devices = backend.devices().unwrap_or_default();
    let Some(&first) = devices.first() else {
        eprintln!("no device; skipping");
        return None;
    };
    let probe = backend.open(first).unwrap();
    let groups = &probe.capabilities().op_groups;
    for g in REQUIRED {
        if !groups.contains(&g) {
            eprintln!("backend missing {g:?}; skipping");
            return None;
        }
    }
    let collective = groups.contains(&OpGroup::Collective);
    Some(Env { backend, devices, probe, collective })
}

// ---- 2. config ----------------------------------------------------------------

/// The model family, and the checkpoint when one is downloaded.
struct Setup {
    family: Box<dyn ModelFamily>,
    ckpt: Option<Checkpoint>,
    linear: GatedDeltaNetConfig,
    /// Linear-attention (GDN) layers, each with its own recurrent state.
    n_linear: usize,
}

fn configure() -> Setup {
    let dir = real_checkpoint_dir();
    let path = dir.as_ref().map(|d| d.join("config.json")).unwrap_or_else(|| {
        eprintln!("no checkpoint; using random weights on the tiny BF16 config");
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json")
    });
    let family = family_from_file(&path).unwrap();
    let n_linear = family.config().layers.iter().filter(|&&k| k == LayerKind::LinearAttention).count();
    let linear = linear_config(&path, &family.config().decoder);
    Setup { family, linear, n_linear, ckpt: dir.map(|d| Checkpoint::open(&d).unwrap()) }
}

// ---- one tensor-parallel run --------------------------------------------------

/// Runs every rank of `tp` on its own thread; returns rank 0's output after
/// checking every rank ended with the same one (row-parallel outputs are
/// all-reduced, so each rank holds the whole hidden state).
fn run_tp(env: &Env, setup: &Setup, tp: usize) -> Vec<f32> {
    let spec = ParallelSpec::tp(tp as u32);
    let comm_id = if tp > 1 {
        let provider = env.probe.comm_provider().expect("Collective implies a comm_provider");
        Some(provider.new_comm_id().unwrap())
    } else {
        None
    };

    let mut outputs: Vec<Vec<f32>> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for rank in 0..tp {
            let backend = env.backend.clone();
            let device = env.devices[rank % env.devices.len()];
            handles.push(scope.spawn(move || run_rank(backend, device, setup, spec, rank, comm_id)));
        }
        for handle in handles {
            outputs.push(handle.join().expect("rank thread panicked"));
        }
    });

    for rank in 1..tp {
        assert_eq!(outputs[rank], outputs[0], "tp={tp}: rank {rank} differs from rank 0");
    }
    outputs.swap_remove(0)
}

/// One rank, start to finish: init → weights → model → execute.
fn run_rank(
    backend: Arc<dyn KernelBackend>,
    device: DeviceId,
    setup: &Setup,
    spec: ParallelSpec,
    rank: usize,
    comm_id: Option<CommId>,
) -> Vec<f32> {
    let r = init_rank(backend, device, spec, rank, comm_id);
    let family = &*setup.family;

    let slab = load_weights(&r, family, setup.ckpt.as_ref());
    let model = build_model(&r, family, &slab);

    let decoder = family.config().decoder;
    let ops = Arc::new(OpNames::default());
    let out = execute(&r, &model, &decoder, setup, ops.clone());

    check_output(&r, &out);
    check_ops(&r, family.config(), setup.n_linear, &ops);
    out
}

/// What one rank runs with.
struct Rank {
    ctx: Arc<dyn DeviceContext>,
    stream: Arc<dyn Stream>,
    /// The TP group, when `tp > 1`.
    comm: Option<Arc<dyn Communicator>>,
    at: Placement,
}

/// Opens the rank's device and joins the TP group — first, so the ranks
/// rendezvous before any other work.
fn init_rank(
    backend: Arc<dyn KernelBackend>,
    device: DeviceId,
    spec: ParallelSpec,
    rank: usize,
    comm_id: Option<CommId>,
) -> Rank {
    let ctx = backend.open(device).unwrap();
    let comm = match comm_id {
        Some(id) => {
            let provider = ctx.comm_provider().expect("collective-capable backend");
            Some(provider.create_communicator(spec.tp as i32, rank as i32, &id).expect("join communicator"))
        }
        None => None,
    };
    let stream = ctx.default_stream().clone();
    Rank { ctx, stream, comm, at: Placement { spec, tp_rank: rank, ep_rank: 0 } }
}

// ---- 3. weights ---------------------------------------------------------------

/// The daemon's side: sizes a slab from the rank's layout, then fills it from
/// the checkpoint — or with random tensors when there is none.
fn load_weights(r: &Rank, family: &dyn ModelFamily, ckpt: Option<&Checkpoint>) -> WeightSlab {
    let layout = family.get_weights_meta(&r.at).unwrap();
    let mut slab = WeightSlab::allocate_for_weights(r.ctx.clone(), &layout).unwrap();
    match ckpt {
        Some(ckpt) => family.load_weights(ckpt, &r.at, &mut slab).unwrap(),
        None => store_random(&layout, &mut slab, 0x5eed).unwrap(),
    }
    slab.finish_loading();
    slab
}

/// The engine's side: checks the slab it was handed, then builds the model
/// over it.
fn build_model<'w>(r: &Rank, family: &dyn ModelFamily, slab: &'w WeightSlab) -> Model<'w> {
    family.check_weight_meta(&r.at, slab).unwrap();
    let model = family.build_model(slab).unwrap();
    assert_eq!(model.n_layers(), family.config().n_layers());
    model
}

// ---- 4. execute ---------------------------------------------------------------

/// Sizes the activations with a dry run, then runs the forward for real in
/// exactly that much memory. Returns the output hidden state.
fn execute(r: &Rank, model: &Model<'_>, d: &DecoderConfig, setup: &Setup, ops: Arc<OpNames>) -> Vec<f32> {
    let (linear, n_linear) = (setup.linear, setup.n_linear);
    // Batch data that outlives both passes: the positions, and the input
    // hidden state (the same on every rank).
    let persistent = DeviceArena::with_capacity(r.ctx.clone(), 4096).unwrap();
    let pframe = persistent.frame();
    let positions = pframe.tensor(DType::I32, &[T]);
    upload(&r.ctx, &*r.stream, positions.ptr(), &position_bytes());
    let input = random_hidden(T * d.hidden);

    // One executor drives both passes; only its sizing switch changes. The
    // hook records the ops of the real pass (sizing vetoes ops before it).
    let mut exec = Executor::new(r.ctx.clone(), r.stream.clone());
    exec.add_post_hook(ops);

    // Pass 1 — size: every op is a no-op against a counting arena.
    exec.set_sizing(true);
    let counting = DeviceArena::counting(r.ctx.device(), r.ctx.allocator().preferred_alignment());
    forward(r, &exec, model, d, linear, n_linear, &counting, &counting.frame(), positions.as_ref(), None)
        .expect("sizing dry run");
    let (bytes, pinned) = (counting.high_water(), counting.pinned_high_water());
    assert!(bytes > 0);

    // Pass 2 — run, in an arena of exactly the measured size.
    exec.set_sizing(false);
    let arena = DeviceArena::with_pinned(r.ctx.clone(), bytes, pinned).unwrap();
    let out = forward(r, &exec, model, d, linear, n_linear, &arena, &arena.frame(), positions.as_ref(), Some(&input))
        .expect("forward runs");
    assert_eq!(arena.high_water(), bytes, "[rank {}] the real run's peak is the measurement", r.at.tp_rank);
    assert_eq!(arena.pinned_high_water(), pinned, "[rank {}] and so is its pinned peak", r.at.tp_rank);
    out
}

/// One forward, as both passes run it. `input` is `None` in the dry run: its
/// arena has placeholder pointers, so no data may move.
fn forward(
    r: &Rank,
    exec: &Executor,
    model: &Model<'_>,
    d: &DecoderConfig,
    linear: GatedDeltaNetConfig,
    n_linear: usize,
    arena: &DeviceArena,
    frame: &Frame<'_>,
    positions: TensorRef<'_>,
    input: Option<&[u8]>,
) -> Result<Vec<f32>> {
    let cx = Ctx { exec, aux: None, spec: r.at.spec, comm: r.comm.as_deref(), capabilities: r.ctx.capabilities() };

    let hidden = frame.tensor(DType::Bf16, &[T, d.hidden]);
    if let Some(bytes) = input {
        upload(&r.ctx, &*r.stream, hidden.ptr(), bytes);
    }

    let w = linear.widths(r.at.spec);
    let slots = frame.tensor(DType::I32, &[1]);
    let states: Vec<_> = (0..n_linear)
        .map(|_| {
            let conv = frame.tensor(DType::Bf16, &[1, w.conv_dim, linear.conv_kernel - 1]);
            let ssm = frame.tensor(DType::F32, &[1, w.value_heads, linear.value_head_dim, linear.key_head_dim]);
            (conv, ssm)
        })
        .collect();
    if input.is_some() {
        upload(&r.ctx, &*r.stream, slots.ptr(), &0i32.to_le_bytes());
        for (conv, ssm) in &states {
            upload(&r.ctx, &*r.stream, conv.ptr(), &vec![0; w.conv_dim * (linear.conv_kernel - 1) * 2]);
            upload(
                &r.ctx,
                &*r.stream,
                ssm.ptr(),
                &vec![0; w.value_heads * linear.value_head_dim * linear.key_head_dim * 4],
            );
        }
    }
    let states: Vec<_> =
        states.iter().map(|(conv, ssm)| LinearLayerState { conv: conv.as_ref(), ssm: ssm.as_ref() }).collect();
    let batch = ForwardBatch::stub_single_request(frame, &cx, d, positions, T)?.with_linear(LinearAttnInputs {
        slots_host: &[0],
        slots: slots.ptr(),
        pool_size: 1,
        layers: &states,
    });
    batch.with_inputs(&cx, |inputs| {
        let out = model.forward(hidden, arena, &cx, inputs)?;
        assert_eq!(&out.desc().shape.dims[..2], &[T, d.hidden], "hidden shape preserved");
        if input.is_none() {
            return Ok(Vec::new());
        }
        let bytes = download(&r.ctx, &*r.stream, out.ptr(), T * d.hidden * 2);
        Ok(from_bf16(&bytes))
    })
}

// ---- checks -------------------------------------------------------------------

fn check_output(r: &Rank, out: &[f32]) {
    let rank = r.at.tp_rank;
    assert!(out.iter().all(|v| v.is_finite()), "[rank {rank}] output is finite");
    assert!(out.iter().any(|&v| v != 0.0), "[rank {rank}] output is not all zero");
}

/// The real pass issued the ops the model is made of.
fn check_ops(r: &Rank, c: &velos_infer::config::ModelConfig, n_linear: usize, ops: &OpNames) {
    let rank = r.at.tp_rank;
    let ops = ops.0.lock().unwrap();
    let count = |op| ops.iter().filter(|&&name| name == op).count();
    for op in [if c.quant.is_some() { "quant_gemm" } else { "gemm" }, "rope", "paged_prefill", "add"] {
        assert!(ops.contains(&op), "[rank {rank}] the forward issued `{op}`");
    }
    for op in ["causal_conv1d", "gated_delta_prefill", "rms_norm_gated"] {
        assert_eq!(count(op), n_linear, "[rank {rank}] each GDN layer issues {op}");
    }
    assert!(count("silu_and_mul") >= c.n_layers(), "[rank {rank}] every layer runs its MoE experts");
    if c.decoder.attn_output_gate {
        assert!(ops.contains(&"sigmoid_and_mul"), "[rank {rank}] gated attention: {ops:?}");
    }
    if r.at.spec.tp > 1 {
        assert!(ops.contains(&"all_reduce"), "[rank {rank}] tp>1 all-reduces: {ops:?}");
    }
}

/// Records the op name of everything the real pass issues.
#[derive(Default)]
struct OpNames(Mutex<Vec<&'static str>>);

impl OpTrace for OpNames {
    fn on_launch(&self, call: &OpCall<'_>) {
        self.0.lock().unwrap().push(call.op);
    }
}

// ---- data helpers -------------------------------------------------------------

/// Positions `0..T` as little-endian i32.
fn position_bytes() -> Vec<u8> {
    let mut bytes = Vec::with_capacity(T * 4);
    for p in 0..T as i32 {
        bytes.extend_from_slice(&p.to_le_bytes());
    }
    bytes
}

/// `n` BF16 values in `[-1, 1)`, from a fixed seed.
fn random_hidden(n: usize) -> Vec<u8> {
    let mut rng = Rng::new(7);
    let mut bytes = Vec::with_capacity(n * 2);
    for _ in 0..n {
        bytes.extend_from_slice(&bf16(rng.uniform(-1.0, 1.0)));
    }
    bytes
}

fn from_bf16(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for b in bytes.chunks_exact(2) {
        out.push(f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16));
    }
    out
}

fn rel_l2(got: &[f32], want: &[f32]) -> f32 {
    let (mut num, mut den) = (0.0f32, 0.0f32);
    for (g, w) in got.iter().zip(want) {
        num += (g - w) * (g - w);
        den += w * w;
    }
    (num / den.max(f32::MIN_POSITIVE)).sqrt()
}
