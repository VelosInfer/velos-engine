//! The engine core: brings up everything one rank needs to serve — weights,
//! model, KV cache, model runner — and runs the scheduler over them on a
//! dedicated `velos-engine` thread (cf. vLLM's `EngineCore`).
//!
//! ```text
//! SchedulerCommand ─→ SchedulerCore ─→ SchedulerEvent
//!                       │ FcfsPolicy
//!                       ├ KvContextCache ── KvCacheManager ─┐ shared page tables
//!                       └ RunnerWorker ──── ModelRunner ────┘
//! ```
//!
//! Under tensor parallelism (`spec.tp > 1`) the engine runs one such stack per
//! rank, each on its own thread and device: rank 0 on `velos-engine`, the
//! others on `velos-engine-tp<rank>`. The ranks are kept in lockstep as
//! described in [`tp`]; only rank 0 talks to the caller's channels.
//!
//! Nothing a rank builds is `Send` (the model borrows the weights, the cache
//! and worker share their tables through an `Rc`), so all of it is built on
//! that rank's thread; [`EngineCore::spawn`] returns once every rank's
//! bring-up has succeeded, or one has failed.

mod context_cache;
mod kv_specs;
pub(crate) mod resident;
mod tp;
mod worker;

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::thread::JoinHandle;

use hal_api::backend::DeviceContext;
use hal_api::dtype::DType;
use hal_api::{CommId, Communicator, Registry};

use crate::config::ModelConfig;
use crate::models::{ModelFamily, family_for};
use crate::nn::ParallelSpec;
use crate::nn::blocks::GatedDeltaNetConfig;
use crate::runner::{ModelRunner, RunnerConfig};
use crate::scheduler::policy::Budget;
use crate::scheduler::{CommandSource, FcfsPolicy, SchedulerCommand, SchedulerConfig, SchedulerCore, SchedulerEvent};
use crate::weight_daemon::{device_for, placements};
use crate::weights::components::Placement;

use context_cache::{KvContextCache, KvState, SharedKv};
use kv_specs::KvSizing;
use tp::{FollowerSource, LeaderSource, Peers, Rendezvous};
use worker::RunnerWorker;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError(pub String);

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "engine: {}", self.0)
    }
}

impl std::error::Error for EngineError {}

pub type EngineResult<T> = std::result::Result<T, EngineError>;

fn err(e: impl fmt::Display) -> EngineError {
    EngineError(e.to_string())
}

/// The longest context served when `max_model_len` is not set: the model's
/// own limit, capped so the default KV reservation stays modest.
pub const DEFAULT_MAX_MODEL_LEN: usize = 4096;

/// What the engine runs, and how big its batches and cache are. Sizes are
/// per rank: every tensor-parallel rank reserves the same cache for its shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    /// The model's `config.json`.
    pub config_path: PathBuf,
    /// Attach to a `vllm-weightd`'s published slabs (one per rank, loaded for
    /// the same `spec`); `None` → random weights.
    pub weights_dir: Option<PathBuf>,
    /// The parallel layout; the engine runs every rank of it in-process.
    /// Tensor parallelism only (`ep == 1`).
    pub spec: ParallelSpec,
    /// Longest prompt + output; `None` → the model's limit, at most
    /// [`DEFAULT_MAX_MODEL_LEN`].
    pub max_model_len: Option<usize>,
    /// Maximum resident requests and requests per batch. The default is vLLM's
    /// for the API server on large GPUs; cache pools reserve address space for
    /// it and map memory as sequences use it.
    pub max_num_seqs: usize,
    /// Token positions per batch.
    pub max_num_batched_tokens: usize,
    /// K/V tokens to reserve across all requests; `None` →
    /// `max_num_seqs * max_model_len`.
    pub kv_cache_tokens: Option<usize>,
    /// GDN prefix checkpoint slots in addition to active states. `None` uses
    /// `max_num_seqs`; `Some(0)` disables state snapshots but keeps Append dedup.
    pub prefix_state_slots: Option<usize>,
}

impl EngineConfig {
    /// Single rank, random weights, default sizes.
    pub fn new(config_path: PathBuf) -> Self {
        Self {
            config_path,
            weights_dir: None,
            spec: ParallelSpec::single(),
            max_model_len: None,
            max_num_seqs: 1024,
            max_num_batched_tokens: 8192,
            kv_cache_tokens: None,
            prefix_state_slots: None,
        }
    }
}

/// What the engine settled on during bring-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineInfo {
    pub max_model_len: usize,
}

/// A running engine: one thread per tensor-parallel rank, rank 0 first.
pub struct EngineCore {
    info: EngineInfo,
    ranks: Vec<JoinHandle<EngineResult<()>>>,
}

/// What one rank's scheduler reads its commands from and sends its events to.
struct Seat {
    rank: usize,
    commands: Box<dyn CommandSource + Send>,
    events: Sender<SchedulerEvent>,
    peers: Peers,
}

impl EngineCore {
    /// Brings the engine up — every rank on its own new thread — and starts
    /// the scheduler loop on `commands` / `events`. Returns once bring-up is
    /// done: `Err` if it failed on any rank (every rank thread has then
    /// exited).
    pub fn spawn(cfg: EngineConfig, commands: Receiver<SchedulerCommand>, events: Sender<SchedulerEvent>) -> EngineResult<Self> {
        if cfg.spec.tp == 0 || cfg.spec.ep != 1 {
            return Err(EngineError(format!("EngineCore supports tensor parallelism only (tp >= 1, ep = 1), not {:?}", cfg.spec)));
        }
        if cfg.max_num_seqs == 0 || cfg.max_num_batched_tokens == 0 {
            return Err(EngineError("max_num_seqs and max_num_batched_tokens must be > 0".into()));
        }
        let tp = cfg.spec.tp as usize;
        let (mut polls, mut reports, mut seats) = (Vec::new(), Vec::new(), Vec::new());
        for rank in 1..tp {
            let (poll_tx, poll_rx) = mpsc::channel();
            let (report_tx, report_rx) = mpsc::channel();
            let (events_tx, events_rx) = mpsc::channel();
            polls.push(poll_tx);
            reports.push(report_tx);
            seats.push(Seat {
                rank,
                commands: Box::new(FollowerSource::new(poll_rx, events_rx)),
                events: events_tx,
                peers: Peers::Follower(report_rx),
            });
        }
        let leader = Seat { rank: 0, commands: Box::new(LeaderSource::new(commands, polls)), events, peers: Peers::Leader(reports) };
        seats.insert(0, leader);

        let meet = Arc::new(Rendezvous::new(tp));
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let mut ready_tx = Some(ready_tx);
        // Every thread waits for `start`, so a failed spawn never strands the
        // ones already running in a bring-up phase.
        let mut starts = Vec::with_capacity(tp);
        let mut ranks = Vec::with_capacity(tp);
        for seat in seats {
            let rank = seat.rank;
            let (start_tx, start_rx) = mpsc::channel::<()>();
            let (cfg, meet, ready) = (cfg.clone(), meet.clone(), ready_tx.take());
            let name = if rank == 0 { "velos-engine".to_string() } else { format!("velos-engine-tp{rank}") };
            let spawned = std::thread::Builder::new().name(name).spawn(move || {
                start_rx.recv().map_err(|_| EngineError("engine bring-up aborted".into()))?;
                let mut ready = ready;
                // Releases the other ranks' bring-up even if this one panics.
                let _abort = AbortOnExit(&meet);
                let result = serve(&cfg, &meet, seat, &mut ready);
                if let (Err(e), Some(tx)) = (&result, ready) {
                    let _ = tx.send(Err(e.clone()));
                }
                if let Err(e) = &result {
                    tracing::error!(rank, error = %e, "engine stopped");
                }
                result
            });
            match spawned {
                Ok(handle) => {
                    starts.push(start_tx);
                    ranks.push(handle);
                }
                Err(e) => {
                    drop(starts);
                    let _ = join_all(ranks);
                    return Err(EngineError(format!("spawn engine rank {rank}: {e}")));
                }
            }
        }
        for start in starts {
            let _ = start.send(());
        }
        match ready_rx.recv() {
            Ok(Ok(info)) => Ok(Self { info, ranks }),
            Ok(Err(e)) => {
                let _ = join_all(ranks);
                Err(e)
            }
            Err(_) => Err(match join_all(ranks) {
                Err(e) => e,
                Ok(()) => EngineError("engine thread died during bring-up".into()),
            }),
        }
    }

    pub fn info(&self) -> EngineInfo {
        self.info
    }

    /// Waits for the scheduler loop to end (commands closed or `Shutdown`) on
    /// every rank.
    pub fn join(self) -> EngineResult<()> {
        join_all(self.ranks)
    }
}

/// Joins every rank thread, rank 0 first; the first failure in rank order.
fn join_all(ranks: Vec<JoinHandle<EngineResult<()>>>) -> EngineResult<()> {
    let mut result = Ok(());
    for (rank, handle) in ranks.into_iter().enumerate() {
        let r = handle.join().map_err(|_| EngineError(format!("engine rank {rank} panicked"))).and_then(|r| r);
        if result.is_ok() {
            result = r;
        }
    }
    result
}

struct AbortOnExit<'a>(&'a Rendezvous);

impl Drop for AbortOnExit<'_> {
    fn drop(&mut self) {
        self.0.abort();
    }
}
/// One rank's bring-up then its scheduler loop, all on the rank's thread.
/// Every fallible bring-up phase ends in `meet.agree`, so the ranks pass or
/// fail each one together. `ready` (rank 0's) is taken and answered once
/// bring-up succeeds.
fn serve(
    cfg: &EngineConfig,
    meet: &Rendezvous,
    seat: Seat,
    ready: &mut Option<SyncSender<EngineResult<EngineInfo>>>,
) -> EngineResult<()> {
    let Seat { rank, mut commands, events, peers } = seat;
    let (family, max_model_len, linear) = meet.agree(read_model(cfg))?;
    let c = family.config();
    let (at, ctx) = meet.agree(open_rank(cfg, rank, meet))?;
    let comm = meet.agree(join_group(cfg, &ctx, rank, meet))?;

    let weights = meet.agree(resident::load(ctx.clone(), &*family, at, cfg.weights_dir.as_deref()).map_err(err))?;
    let model = meet.agree(family.build_model(&*weights).map_err(err))?;
    let act = DType::Bf16;
    let sizing = KvSizing {
        tokens: match cfg.kv_cache_tokens {
            Some(tokens) => tokens,
            None => cfg.max_num_seqs.checked_mul(max_model_len).ok_or_else(|| EngineError("kv cache size overflow".into()))?,
        },
        seqs: cfg.max_num_seqs,
        snapshots: cfg.prefix_state_slots.unwrap_or(cfg.max_num_seqs),
    };
    let (manager, page_limits) = meet.agree(kv_specs::build(&ctx, c, linear, cfg.spec, act, sizing))?;
    let align = manager.segment_alignment();
    meet.agree(if cfg.max_num_batched_tokens < align {
        Err(EngineError(format!("max_num_batched_tokens {} is below the prefill alignment {align}", cfg.max_num_batched_tokens)))
    } else {
        Ok(())
    })?;
    let runner = meet.agree(ModelRunner::new(ctx, model, c, &manager, RunnerConfig { spec: cfg.spec, act, comm }).map_err(err))?;

    let kv: SharedKv = Rc::new(RefCell::new(KvState {
        manager,
        page_limits,
        entries: HashMap::new(),
        poisoned: false,
    }));
    let budget = Budget {
        total_tokens: cfg.max_num_batched_tokens,
        prefill_tokens: cfg.max_num_batched_tokens,
        decode_tokens: cfg.max_num_batched_tokens,
        max_requests: cfg.max_num_seqs,
    };
    let core = SchedulerCore::new(
        SchedulerConfig::default(),
        Box::new(KvContextCache::new(
            kv.clone(),
            sizing.seqs,
            sizing.snapshots,
        )),
        Box::new(RunnerWorker::new(runner, kv.clone(), peers)),
        Box::new(FcfsPolicy::new(budget)),
    );
    let mut core = meet.agree(core.map_err(err))?;

    tracing::info!(
        ?at,
        max_model_len,
        kv_tokens = sizing.tokens,
        max_num_seqs = cfg.max_num_seqs,
        prefix_state_slots = sizing.snapshots,
        source = if cfg.weights_dir.is_some() {
            "attached"
        } else {
            "random"
        },
        "engine ready",
    );
    if let Some(tx) = ready.take() {
        let _ = tx.send(Ok(EngineInfo { max_model_len }));
    }
    let result = core.run_from(&mut *commands, events).map_err(err);
    drop(core);
    // A failed device completion check cannot establish that kernels stopped
    // reading their weights or cache. Keep those allocations quarantined;
    // this engine has stopped and must never reuse them.
    let poisoned = kv.borrow().poisoned;
    if poisoned {
        std::mem::forget(weights);
        std::mem::forget(kv);
    }
    result
}

/// The model family, the context length served, and the linear-attention
/// shape, from `config.json`.
fn read_model(cfg: &EngineConfig) -> EngineResult<(Box<dyn ModelFamily>, usize, Option<GatedDeltaNetConfig>)> {
    let text = std::fs::read_to_string(&cfg.config_path)
        .map_err(|e| EngineError(format!("{}: {e}", cfg.config_path.display())))?;
    let family = family_for(&text).map_err(err)?;
    let c: &ModelConfig = family.config();
    let max_model_len = cfg
        .max_model_len
        .unwrap_or(DEFAULT_MAX_MODEL_LEN)
        .min(c.max_position_embeddings);
    if max_model_len < 2 {
        return Err(EngineError(format!("max_model_len {max_model_len} leaves no room for output")));
    }
    let linear = kv_specs::linear_config(&text, c)?;
    Ok((family, max_model_len, linear))
}

/// Opens `rank`'s device — one device per rank — and, on rank 0 under TP,
/// mints the communicator id the other ranks read after this phase.
fn open_rank(cfg: &EngineConfig, rank: usize, meet: &Rendezvous) -> EngineResult<(Placement, Arc<dyn DeviceContext>)> {
    crate::register();
    let backend = Registry::global()
        .select_best()
        .map_err(|e| EngineError(format!("no backend: {e:?}")))?;
    let devices = backend.devices().map_err(|e| EngineError(format!("enumerate devices: {e:?}")))?;
    if devices.len() < cfg.spec.tp as usize {
        return Err(EngineError(format!("tp={} needs one device per rank; backend `{}` has {}", cfg.spec.tp, backend.name(), devices.len())));
    }
    let at = placements(cfg.spec)[rank];
    let device = device_for(&*backend, &at).map_err(err)?;
    let ctx = backend
        .open(device)
        .map_err(|e| EngineError(format!("open device: {e:?}")))?;
    if cfg.spec.tp > 1 {
        let provider = ctx
            .comm_provider()
            .ok_or_else(|| EngineError(format!("tp={} needs collectives; backend `{}` has none", cfg.spec.tp, backend.name())))?;
        if rank == 0 {
            meet.set_comm_id(provider.new_comm_id().map_err(|e| EngineError(format!("communicator id: {e:?}")))?);
        }
    }
    Ok((at, ctx))
}

/// Joins `rank` to the TP group under rank 0's id; `None` at tp=1. Blocks
/// until every rank has joined.
fn join_group(cfg: &EngineConfig, ctx: &Arc<dyn DeviceContext>, rank: usize, meet: &Rendezvous) -> EngineResult<Option<Arc<dyn Communicator>>> {
    if cfg.spec.tp == 1 {
        return Ok(None);
    }
    let id: CommId = meet.comm_id().ok_or_else(|| EngineError("rank 0 published no communicator id".into()))?;
    let provider = ctx.comm_provider().ok_or_else(|| EngineError("backend lost its collectives".into()))?;
    provider
        .create_communicator(cfg.spec.tp as i32, rank as i32, &id)
        .map(Some)
        .map_err(|e| EngineError(format!("join tp group as rank {rank}: {e:?}")))
}
