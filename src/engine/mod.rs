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
//! Nothing it builds is `Send` (the model borrows the weights, the cache and
//! worker share their tables through an `Rc`), so all of it is built on the
//! engine thread itself; [`EngineCore::spawn`] returns once that bring-up has
//! succeeded or failed.

mod context_cache;
mod kv_specs;
pub(crate) mod resident;
mod worker;

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::thread::JoinHandle;

use hal_api::Registry;
use hal_api::dtype::DType;

use crate::models::family_for;
use crate::nn::ParallelSpec;
use crate::runner::{ModelRunner, RunnerConfig};
use crate::scheduler::policy::Budget;
use crate::scheduler::{FcfsPolicy, SchedulerCommand, SchedulerConfig, SchedulerCore, SchedulerEvent};
use crate::weight_daemon::{device_for, placements};

use context_cache::{KvContextCache, KvState};
use kv_specs::KvSizing;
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

/// What one rank's engine runs, and how big its batches and cache are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    /// The model's `config.json`.
    pub config_path: PathBuf,
    /// Attach to a `velos-weightd`'s published slab; `None` → random weights.
    pub weights_dir: Option<PathBuf>,
    pub spec: ParallelSpec,
    /// Which of [`placements`]`(spec)` this engine runs.
    pub rank: usize,
    /// Longest prompt + output; `None` → the model's limit, at most
    /// [`DEFAULT_MAX_MODEL_LEN`].
    pub max_model_len: Option<usize>,
    /// Maximum resident requests and requests per batch.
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
            rank: 0,
            max_model_len: None,
            max_num_seqs: 8,
            max_num_batched_tokens: 512,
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

/// A running engine thread.
pub struct EngineCore {
    info: EngineInfo,
    thread: JoinHandle<EngineResult<()>>,
}

impl EngineCore {
    /// Brings the engine up on a new thread and starts its scheduler loop on
    /// `commands` / `events`. Returns once bring-up is done: `Err` if it
    /// failed (the thread has then exited).
    pub fn spawn(cfg: EngineConfig, commands: Receiver<SchedulerCommand>, events: Sender<SchedulerEvent>) -> EngineResult<Self> {
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let thread = std::thread::Builder::new()
            .name("velos-engine".into())
            .spawn(move || {
                let mut ready = Some(ready_tx);
                let result = serve(&cfg, &mut ready, commands, events);
                if let (Err(e), Some(tx)) = (&result, ready) {
                    let _ = tx.send(Err(e.clone()));
                }
                if let Err(e) = &result {
                    tracing::error!(error = %e, "engine stopped");
                }
                result
            })
            .map_err(|e| EngineError(format!("spawn velos-engine: {e}")))?;
        match ready_rx.recv() {
            Ok(Ok(info)) => Ok(Self { info, thread }),
            Ok(Err(e)) => Err(e),
            Err(_) => Err(match thread.join() {
                Ok(Err(e)) => e,
                _ => EngineError("engine thread died during bring-up".into()),
            }),
        }
    }

    pub fn info(&self) -> EngineInfo {
        self.info
    }

    /// Waits for the scheduler loop to end (commands closed or `Shutdown`).
    pub fn join(self) -> EngineResult<()> {
        self.thread.join().map_err(|_| EngineError("engine thread panicked".into()))?
    }
}

/// Bring-up then the scheduler loop, all on the engine thread. `ready` is
/// taken and answered once bring-up succeeds.
fn serve(
    cfg: &EngineConfig,
    ready: &mut Option<SyncSender<EngineResult<EngineInfo>>>,
    commands: Receiver<SchedulerCommand>,
    events: Sender<SchedulerEvent>,
) -> EngineResult<()> {
    if cfg.spec != ParallelSpec::single() || cfg.rank != 0 {
        return Err(EngineError("EngineCore currently supports only tp=1, ep=1, rank=0; multi-rank execution needs a coordinated communicator".into()));
    }
    if cfg.max_num_seqs == 0 || cfg.max_num_batched_tokens == 0 {
        return Err(EngineError("max_num_seqs and max_num_batched_tokens must be > 0".into()));
    }
    let text = std::fs::read_to_string(&cfg.config_path)
        .map_err(|e| EngineError(format!("{}: {e}", cfg.config_path.display())))?;
    let family = family_for(&text).map_err(err)?;
    let c = family.config();
    let max_model_len = cfg
        .max_model_len
        .unwrap_or(DEFAULT_MAX_MODEL_LEN)
        .min(c.max_position_embeddings);
    if max_model_len < 2 {
        return Err(EngineError(format!("max_model_len {max_model_len} leaves no room for output")));
    }
    let linear = kv_specs::linear_config(&text, c)?;

    crate::register();
    let backend = Registry::global()
        .select_best()
        .map_err(|e| EngineError(format!("no backend: {e:?}")))?;
    let at = *placements(cfg.spec).get(cfg.rank).ok_or_else(|| {
        EngineError(format!(
            "rank {} is out of range for {:?}",
            cfg.rank, cfg.spec
        ))
    })?;
    let device = device_for(&*backend, &at).map_err(err)?;
    let ctx = backend
        .open(device)
        .map_err(|e| EngineError(format!("open device: {e:?}")))?;

    let weights =
        resident::load(ctx.clone(), &*family, at, cfg.weights_dir.as_deref()).map_err(err)?;
    let model = family.build_model(&*weights).map_err(err)?;
    let act = DType::Bf16;
    let sizing = KvSizing {
        tokens: match cfg.kv_cache_tokens {
            Some(tokens) => tokens,
            None => cfg.max_num_seqs.checked_mul(max_model_len).ok_or_else(|| EngineError("kv cache size overflow".into()))?,
        },
        seqs: cfg.max_num_seqs,
        snapshots: cfg.prefix_state_slots.unwrap_or(cfg.max_num_seqs),
    };
    let (manager, page_limits) = kv_specs::build(&ctx, c, linear, cfg.spec, act, sizing)?;
    let align = manager.segment_alignment();
    if cfg.max_num_batched_tokens < align {
        return Err(EngineError(format!("max_num_batched_tokens {} is below the prefill alignment {align}", cfg.max_num_batched_tokens)));
    }
    let runner = ModelRunner::new(
        ctx,
        model,
        c,
        &manager,
        RunnerConfig {
            spec: cfg.spec,
            act,
            comm: None,
        },
    )
    .map_err(err)?;

    let kv = Rc::new(RefCell::new(KvState {
        manager,
        page_limits,
        entries: HashMap::new(),
        poisoned: false,
    }));
    let budget = Budget {
        total_tokens: cfg.max_num_batched_tokens,
        prefill_tokens: cfg.max_num_batched_tokens,
        decode_tokens: cfg.max_num_seqs,
        max_requests: cfg.max_num_seqs,
    };
    let mut core = SchedulerCore::new(
        SchedulerConfig::default(),
        Box::new(KvContextCache::new(
            kv.clone(),
            sizing.seqs,
            sizing.snapshots,
        )),
        Box::new(RunnerWorker::new(runner, kv.clone())),
        Box::new(FcfsPolicy::new(budget)),
    )
    .map_err(err)?;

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
    let result = core.run(commands, events).map_err(err);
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
