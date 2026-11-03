//! The engine core end to end on the tiny BF16 fixture (the MoE MLP has no
//! FP8 experts yet) with random weights: real
//! scheduler, KV cache and model runner, driven over the command / event
//! channels with token ids. Greedy draws on random weights, so this checks
//! the plumbing (lengths, finish reasons, determinism), not the numbers.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

use hal_api::Registry;
use hal_api::device::OpGroup;
use velos_infer::engine::{EngineConfig, EngineCore};
use velos_infer::scheduler::types::{CacheNamespace, GenerationRequest, PromptInput, RequestId, SamplingParams};
use velos_infer::scheduler::{FinishReason, SchedulerCommand, SchedulerEvent};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json")
}

/// Whether the selected backend can run the model at all.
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
    ];
    let ok = ctx.virtual_memory().is_some() && groups.iter().all(|g| ctx.capabilities().op_groups.contains(g));
    if !ok {
        eprintln!("backend `{}` cannot run the model; skipping", backend.name());
    }
    ok
}

struct Rig {
    commands: Sender<SchedulerCommand>,
    events: Receiver<SchedulerEvent>,
    engine: EngineCore,
}

fn rig(cfg: EngineConfig) -> Rig {
    let (commands, commands_rx) = mpsc::channel();
    let (events_tx, events) = mpsc::channel();
    let engine = EngineCore::spawn(cfg, commands_rx, events_tx).unwrap();
    Rig { commands, events, engine }
}

fn submit(rig: &Rig, id: u64, prompt_len: usize, max_new_tokens: usize, stop: &[u32]) {
    submit_in(rig, id, prompt_len, max_new_tokens, stop, "test");
}

fn submit_in(rig: &Rig, id: u64, prompt_len: usize, max_new_tokens: usize, stop: &[u32], namespace: &str) {
    let sampling = Arc::new(SamplingParams { temperature: 0.0, top_p: 1.0, seed: 0, stop_token_ids: Arc::from(stop), logprobs: Some(1) });
    let prompt = (1..=prompt_len as u32).collect();
    let req = GenerationRequest {
        request_id: RequestId(id),
        namespace: CacheNamespace(namespace.into()),
        prompt: PromptInput::Ready(prompt),
        max_new_tokens,
        sampling,
    };
    rig.commands.send(SchedulerCommand::Submit(req)).unwrap();
}

type Finished = HashMap<u64, (Vec<u32>, FinishReason)>;

/// Per request: its tokens and how it finished, once `n` requests have; and
/// how many preemptions the steps reported.
fn collect(rig: &Rig, n: usize) -> (Finished, usize) {
    let mut tokens: HashMap<u64, Vec<u32>> = HashMap::new();
    let (mut done, mut preemptions) = (HashMap::new(), 0);
    while done.len() < n {
        match rig.events.recv_timeout(Duration::from_secs(120)).expect("engine stalled") {
            SchedulerEvent::Token { request_id, token_id, logprobs } => {
                assert!(logprobs.is_some(), "logprobs were requested");
                tokens.entry(request_id.0).or_default().push(token_id);
            }
            SchedulerEvent::Finished { request_id, reason } => {
                done.insert(request_id.0, (tokens.remove(&request_id.0).unwrap_or_default(), reason));
            }
            SchedulerEvent::CommandRejected { request_id, message } => panic!("{request_id:?} rejected: {message}"),
            SchedulerEvent::StepStats(s) => preemptions += s.preemptions,
        }
    }
    (done, preemptions)
}

/// `id` ran to its length limit: `n` tokens, finished by `Length`.
fn assert_length(done: &Finished, id: u64, n: usize) {
    let (tokens, reason) = &done[&id];
    assert_eq!((tokens.len(), reason), (n, &FinishReason::Length), "request {id}: {tokens:?}");
}

fn shutdown(rig: Rig) {
    rig.commands.send(SchedulerCommand::Shutdown).unwrap();
    rig.engine.join().unwrap();
}

#[test]
fn chunked_prefill_then_decode_to_length_and_stop() {
    if !runnable() {
        return;
    }
    let mut cfg = EngineConfig::new(fixture());
    cfg.max_num_seqs = 4;
    // One page per batch: the 40-token prompt prefills in three chunks.
    cfg.max_num_batched_tokens = 16;
    let rig = rig(cfg);
    assert_eq!(rig.engine.info().max_model_len, 4096);
    submit(&rig, 1, 40, 4, &[]);
    submit(&rig, 2, 5, 3, &[]);
    submit(&rig, 3, 7, 10, &[]);
    let (done, _) = collect(&rig, 3);
    assert_length(&done, 1, 4);
    assert_length(&done, 2, 3);
    assert_length(&done, 3, 10);

    // Greedy is deterministic: the same prompt, stopping on its first token,
    // ends right there.
    let first = done[&3].0[0];
    submit(&rig, 4, 7, 10, &[first]);
    assert_eq!(collect(&rig, 1).0[&4], (vec![first], FinishReason::StopToken));
    shutdown(rig);
}

#[test]
fn a_full_cache_preempts_and_an_oversized_context_fails() {
    if !runnable() {
        return;
    }
    let mut cfg = EngineConfig::new(fixture());
    // Two K/V pages. Both 10-token prompts fit a page each and are admitted
    // together; decoding past 16 tokens needs a second page each, so one is
    // preempted and recomputed after the other. The 40-token prompt never fits.
    cfg.kv_cache_tokens = Some(32);
    let rig = rig(cfg);
    submit(&rig, 1, 10, 10, &[]);
    submit(&rig, 2, 10, 10, &[]);
    submit(&rig, 3, 40, 2, &[]);
    let (done, preemptions) = collect(&rig, 3);
    assert!(preemptions > 0, "decoding past the first page had to make room");
    assert_length(&done, 1, 10);
    assert_length(&done, 2, 10);
    // Same prompt, so the preempted one recomputed to the same tokens.
    assert_eq!(done[&1].0, done[&2].0);
    assert!(matches!(&done[&3], (t, FinishReason::Failed(_)) if t.is_empty()), "{:?}", done[&3]);

    // The cache is whole again afterwards: a new request runs.
    submit(&rig, 4, 9, 2, &[]);
    assert_length(&collect(&rig, 1).0, 4, 2);
    shutdown(rig);
}

#[test]
fn shutdown_finishes_what_is_left() {
    if !runnable() {
        return;
    }
    let rig = rig(EngineConfig::new(fixture()));
    submit(&rig, 1, 8, 1_000, &[]);
    // Wait for it to be running, then stop the engine under it.
    loop {
        if let SchedulerEvent::Token { .. } = rig.events.recv_timeout(Duration::from_secs(120)).unwrap() {
            break;
        }
    }
    rig.commands.send(SchedulerCommand::Shutdown).unwrap();
    let reason = loop {
        if let SchedulerEvent::Finished { reason, .. } = rig.events.recv_timeout(Duration::from_secs(120)).unwrap() {
            break reason;
        }
    };
    assert_eq!(reason, FinishReason::Shutdown);
    rig.engine.join().unwrap();
}

#[test]
fn bring_up_errors_are_reported() {
    if !runnable() {
        return;
    }
    let (_commands, commands_rx) = mpsc::channel();
    let (events_tx, _events) = mpsc::channel();
    let mut cfg = EngineConfig::new(fixture());
    cfg.max_num_batched_tokens = 8; // below the 16-token page
    let e = EngineCore::spawn(cfg, commands_rx, events_tx).err().expect("bring-up must fail");
    assert!(e.0.contains("alignment"), "{e}");
}

/// Consume through the final StepStats: Finished is published immediately
/// before it, so no previous request's accounting leaks into the next run.
fn measured_request(rig: &Rig, id: u64, namespace: &str) -> (Vec<u32>, usize) {
    submit_in(rig, id, 40, 3, &[], namespace);
    let (mut tokens, mut verified, mut finished) = (Vec::new(), 0, false);
    loop {
        match rig.events.recv_timeout(Duration::from_secs(120)).expect("engine stalled") {
            SchedulerEvent::Token { request_id, token_id, .. } => {
                assert_eq!(request_id, RequestId(id));
                tokens.push(token_id);
            }
            SchedulerEvent::Finished { request_id, reason } => {
                assert_eq!((request_id, reason), (RequestId(id), FinishReason::Length));
                finished = true;
            }
            SchedulerEvent::StepStats(stats) => {
                verified += stats.verified_tokens;
                if finished {
                    return (tokens, verified);
                }
            }
            SchedulerEvent::CommandRejected { message, .. } => panic!("{message}"),
        }
    }
}

#[test]
fn real_worker_reuses_hybrid_prefix_and_isolates_namespaces() {
    if !runnable() {
        return;
    }
    let mut cfg = EngineConfig::new(fixture());
    cfg.max_num_seqs = 1;
    cfg.prefix_state_slots = Some(2);
    let rig = rig(cfg);
    let (cold, cold_work) = measured_request(&rig, 1, "a");
    let (warm, warm_work) = measured_request(&rig, 2, "a");
    let (isolated, isolated_work) = measured_request(&rig, 3, "b");
    assert_eq!(cold, warm);
    assert_eq!(cold, isolated);
    assert_eq!((cold_work, warm_work, isolated_work), (42, 10, 42));
    shutdown(rig);
}

#[test]
fn zero_snapshot_budget_keeps_real_worker_running_without_false_hits() {
    if !runnable() {
        return;
    }
    let mut cfg = EngineConfig::new(fixture());
    cfg.prefix_state_slots = Some(0);
    let rig = rig(cfg);
    let (first, first_work) = measured_request(&rig, 1, "a");
    let (second, second_work) = measured_request(&rig, 2, "a");
    assert_eq!(first, second);
    assert_eq!((first_work, second_work), (42, 42));
    shutdown(rig);
}
