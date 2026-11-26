//! The engine with `decode_graphs` on must generate what it does with them off.
//!
//! Four greedy requests of different lengths share a decode batch, so the graph
//! engine's decode steps run on padded buckets (4 requests on bucket 4, then
//! fewer as they finish). Both engines load the same random weights. Without a
//! backend that records graphs the flag is a no-op and the test still holds.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use hal_api::Registry;
use hal_api::device::OpGroup;
use velos_infer::server::{EngineConfig, EngineCore};
use velos_infer::scheduler::types::{CacheNamespace, GenerationRequest, PromptInput, RequestId, SamplingParams};
use velos_infer::scheduler::{SchedulerCommand, SchedulerEvent};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json")
}

fn runnable() -> bool {
    velos_infer::register();
    let Ok(backend) = Registry::global().select_best() else { return false };
    let Some(&device) = backend.devices().unwrap_or_default().first() else { return false };
    let ctx = backend.open(device).unwrap();
    let groups = [
        OpGroup::Norm,
        OpGroup::Matmul,
        OpGroup::Quant,
        OpGroup::Attention,
        OpGroup::Position,
        OpGroup::Transform,
        OpGroup::LinearAttention,
        OpGroup::Elementwise,
        OpGroup::Moe,
        OpGroup::Sampling,
    ];
    ctx.virtual_memory().is_some() && groups.iter().all(|g| ctx.capabilities().op_groups.contains(g))
}

/// Generates `lens.len()` greedy requests to completion, returning each one's
/// tokens and the wall time.
fn generate(decode_graphs: bool, lens: &[usize], outputs: usize) -> (HashMap<u64, Vec<u32>>, Duration) {
    let mut cfg = EngineConfig::new(fixture());
    cfg.max_num_seqs = 8;
    cfg.max_model_len = Some(256);
    cfg.decode_graphs = decode_graphs;
    cfg.kv_premap_fraction = 0.0;
    let (commands, commands_rx) = mpsc::channel();
    let (events_tx, events) = mpsc::channel();
    let engine = EngineCore::spawn(cfg, commands_rx, events_tx).unwrap();
    let start = Instant::now();
    for (id, &len) in lens.iter().enumerate() {
        let sampling = Arc::new(SamplingParams { temperature: 0.0, top_p: 1.0, seed: 0, stop_token_ids: Arc::from([]), logprobs: None });
        commands
            .send(SchedulerCommand::Submit(GenerationRequest {
                request_id: RequestId(id as u64),
                namespace: CacheNamespace("graphs".into()),
                prompt: PromptInput::Ready((1..=len as u32).collect()),
                max_new_tokens: outputs,
                sampling,
            }))
            .unwrap();
    }
    let (mut tokens, mut finished) = (HashMap::<u64, Vec<u32>>::new(), 0);
    while finished < lens.len() {
        match events.recv_timeout(Duration::from_secs(120)).expect("engine stalled") {
            SchedulerEvent::Token { request_id, token_id, .. } => tokens.entry(request_id.0).or_default().push(token_id),
            SchedulerEvent::Finished { .. } => finished += 1,
            SchedulerEvent::CommandRejected { request_id, message } => panic!("{request_id:?} rejected: {message}"),
            SchedulerEvent::StepStats(_) => {}
        }
    }
    let elapsed = start.elapsed();
    commands.send(SchedulerCommand::Shutdown).unwrap();
    engine.join().unwrap();
    (tokens, elapsed)
}

#[test]
fn decode_graphs_generate_what_eager_decode_does() {
    let _ = tracing_subscriber::fmt().with_test_writer().with_env_filter("warn,velos_infer::runner=info").try_init();
    if !runnable() {
        eprintln!("backend cannot run the model; skipping");
        return;
    }
    let lens = [5, 17, 3, 30];
    let (eager, t_eager) = generate(false, &lens, 24);
    let (graph, t_graph) = generate(true, &lens, 24);
    eprintln!("generated {} tokens per request: eager {t_eager:?}, graphs {t_graph:?}", 24);
    assert_eq!(eager.len(), lens.len());
    for id in 0..lens.len() as u64 {
        assert_eq!(eager[&id].len(), 24, "request {id}");
        assert_eq!(graph[&id], eager[&id], "request {id}");
    }
}

/// The graphs' padding row keeps a page and a state slot of every pool for the
/// engine's life. The pools are sized to hold them besides the requests, so a cache
/// that fits exactly one request of the longest context, with no spare state slot,
/// still starts and serves it.
#[test]
fn decode_graphs_leave_the_whole_cache_to_the_requests() {
    if !runnable() {
        eprintln!("backend cannot run the model; skipping");
        return;
    }
    let mut cfg = EngineConfig::new(fixture());
    cfg.max_num_seqs = 1;
    cfg.max_model_len = Some(32);
    cfg.kv_cache_tokens = Some(32); // two pages: one request of 32 tokens, nothing spare
    cfg.prefix_state_slots = Some(0); // one state slot: that request's
    cfg.decode_graphs = true;
    cfg.kv_premap_fraction = 0.0;
    let (commands, commands_rx) = mpsc::channel();
    let (events_tx, events) = mpsc::channel();
    let engine = EngineCore::spawn(cfg, commands_rx, events_tx).expect("an exactly fitting cache must start with graphs on");
    let sampling = Arc::new(SamplingParams { temperature: 0.0, top_p: 1.0, seed: 0, stop_token_ids: Arc::from([]), logprobs: None });
    commands
        .send(SchedulerCommand::Submit(GenerationRequest {
            request_id: RequestId(0),
            namespace: CacheNamespace("graphs".into()),
            prompt: PromptInput::Ready((1..=16).collect()),
            max_new_tokens: 16, // 16 + 16 fills the context
            sampling,
        }))
        .unwrap();
    let mut tokens = 0;
    loop {
        match events.recv_timeout(Duration::from_secs(120)).expect("engine stalled") {
            SchedulerEvent::Token { .. } => tokens += 1,
            SchedulerEvent::Finished { reason, .. } => {
                assert_eq!(format!("{reason:?}"), "Length");
                break;
            }
            SchedulerEvent::CommandRejected { request_id, message } => panic!("{request_id:?} rejected: {message}"),
            SchedulerEvent::StepStats(_) => {}
        }
    }
    assert_eq!(tokens, 16);
    commands.send(SchedulerCommand::Shutdown).unwrap();
    engine.join().unwrap();
}
