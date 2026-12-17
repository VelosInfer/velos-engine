//! The engine core end to end on the tiny BF16 fixture (the MoE MLP has no
//! FP8 experts yet) with random weights: real
//! scheduler, KV cache and model runner, driven over the command / event
//! channels with token ids. Checks request-local sampling, real logprobs,
//! lengths, finish reasons, prefix reuse and execution cleanup.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

use hal_api::Registry;
use hal_api::device::OpGroup;
use velos_infer::server::{EngineConfig, EngineCore};
use velos_infer::nn::ParallelSpec;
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
        OpGroup::Moe,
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

fn rig(mut cfg: EngineConfig) -> Rig {
    // These tests start many engines on a shared device: map nothing ahead.
    cfg.kv_premap_fraction = 0.0;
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
        match rig
            .events
            .recv_timeout(Duration::from_secs(120))
            .expect("engine stalled")
        {
            SchedulerEvent::Token { request_id, token_id, logprobs } => {
                let lp = logprobs.expect("logprobs were requested");
                assert!(
                    lp.logprob.is_finite() && lp.logprob < 0.0,
                    "real model logprob: {lp:?}"
                );
                assert_eq!(lp.top.len(), 1);
                assert!(lp.top[0].1 >= lp.logprob);
                tokens.entry(request_id.0).or_default().push(token_id);
            }
            SchedulerEvent::Finished { request_id, reason } => {
                done.insert(request_id.0, (tokens.remove(&request_id.0).unwrap_or_default(), reason));
            }
            SchedulerEvent::CommandRejected { request_id, message } => panic!("{request_id:?} rejected: {message}"),
            SchedulerEvent::StepStats(s) => {
                assert!(
                    s.execute_time > s.wait_time,
                    "synchronous model execution must be timed inside launch + wait"
                );
                preemptions += s.preemptions;
            }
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

/// Run explicitly on a free GPU to validate the device path behind the CPU
/// scheduler tests, including cuBLAS and the KV handoff between Green Contexts.
#[test]
#[ignore = "requires a single CUDA GPU with Green Context support and a matching PD table"]
fn green_context_pd_matches_eager_generation() {
    assert!(runnable());
    let backend = Registry::global().select_best().unwrap();
    let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
    let root = ctx.root_partition().expect("CUDA Green Context support is required");
    assert!(velos_infer::scheduler::policy::pd::partitions(root.compute_units()).is_some(), "missing PD table for GPU");
    drop(ctx);

    let mut cfg = EngineConfig::new(fixture());
    cfg.max_num_seqs = 4;
    cfg.max_model_len = Some(64);
    cfg.max_num_batched_tokens = 64;
    cfg.enable_prefix_caching = false;
    let baseline = rig(cfg.clone());
    submit(&baseline, 1, 8, 8, &[]);
    let mut expected = collect(&baseline, 1).0;
    submit(&baseline, 2, 40, 8, &[]);
    expected.extend(collect(&baseline, 1).0);
    shutdown(baseline);

    cfg.pd = true;
    use velos_infer::runner::ExecutionMode;
    for mode in [ExecutionMode::Eager, ExecutionMode::Graph] {
        cfg.mode = mode;
        let pd = rig(cfg.clone());
        submit(&pd, 1, 8, 8, &[]);
        submit(&pd, 2, 40, 8, &[]);
        let actual = collect(&pd, 2).0;
        assert_length(&actual, 1, 8);
        assert_length(&actual, 2, 8);
        assert_eq!(actual, expected, "PD {mode:?}");
        shutdown(pd);
    }
}

/// Each one-layer model must bring up only its own pool and keep its cache
/// across a chunk boundary and a subsequent decode.
#[test]
fn single_cache_models_prefill_and_decode() {
    if !runnable() {
        return;
    }
    for kind in ["full_attention", "linear_attention"] {
        let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(fixture()).unwrap()).unwrap();
        let decoder = &mut config["text_config"];
        decoder["layer_types"] = serde_json::json!([kind]);
        decoder["num_hidden_layers"] = 1.into();
        if kind == "full_attention" {
            decoder.as_object_mut().unwrap().retain(|field, _| !field.starts_with("linear_"));
        }
        let path = std::env::temp_dir().join(format!("velos-single-cache-{}-{kind}.json", std::process::id()));
        std::fs::write(&path, config.to_string()).unwrap();
        let mut cfg = EngineConfig::new(path.clone());
        cfg.max_model_len = Some(32);
        cfg.max_num_seqs = 1;
        cfg.max_num_batched_tokens = 16;
        let rig = rig(cfg);
        std::fs::remove_file(path).unwrap();
        submit(&rig, 1, 19, 3, &[]);
        assert_length(&collect(&rig, 1).0, 1, 3);
        shutdown(rig);
    }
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
    cfg.max_model_len = Some(32); // the cache must hold one request of the longest context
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

/// The runner executes at most `max_model_len` tokens of context. The cache here is
/// far larger, so only the limit refuses a longer one, and it does so for that
/// request alone: the others, and the engine, carry on.
#[test]
fn a_context_past_max_model_len_fails_alone() {
    if !runnable() {
        return;
    }
    let mut cfg = EngineConfig::new(fixture());
    cfg.max_model_len = Some(32); // 1024 sequences of this length fit the default cache
    let rig = rig(cfg);
    submit(&rig, 1, 40, 2, &[]); // the prompt alone is past the limit
    submit(&rig, 2, 30, 10, &[]); // decoding crosses it
    submit(&rig, 3, 10, 4, &[]);
    let (done, _) = collect(&rig, 3);
    assert!(matches!(&done[&1], (t, FinishReason::Failed(_)) if t.is_empty()), "{:?}", done[&1]);
    assert!(matches!(&done[&2], (t, FinishReason::Failed(_)) if !t.is_empty()), "{:?}", done[&2]);
    assert_length(&done, 3, 4);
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

/// A cache that cannot hold one request of the longest context is refused when the
/// engine starts, with the numbers, not when that request arrives.
#[test]
fn a_cache_too_small_for_the_longest_request_is_refused_at_start() {
    if !runnable() {
        return;
    }
    let (_commands, commands_rx) = mpsc::channel();
    let (events_tx, _events) = mpsc::channel();
    let mut cfg = EngineConfig::new(fixture());
    cfg.kv_cache_tokens = Some(32); // two pages, against a 4096-token context
    cfg.kv_premap_fraction = 0.0;
    let e = EngineCore::spawn(cfg, commands_rx, events_tx).err().expect("bring-up must fail");
    assert!(e.0.contains("max_model_len=4096") && e.0.contains("256"), "{e}");
}

#[test]
fn unsupported_parallel_layouts_fail_before_model_loading() {
    for spec in [ParallelSpec { tp: 0, ep: 1 }, ParallelSpec { tp: 1, ep: 2 }, ParallelSpec { tp: 2, ep: 2 }] {
        let (_commands, commands_rx) = mpsc::channel();
        let (events_tx, _events) = mpsc::channel();
        let mut cfg = EngineConfig::new(PathBuf::from("missing-config.json"));
        cfg.spec = spec;
        let e = EngineCore::spawn(cfg, commands_rx, events_tx)
            .err()
            .expect("layout must fail");
        assert!(e.0.contains("tensor parallelism only"), "{e}");
    }
}

fn sampled_request(id: u64, seed: u64, prompt_len: usize, outputs: usize) -> SchedulerCommand {
    SchedulerCommand::Submit(GenerationRequest {
        request_id: RequestId(id),
        namespace: CacheNamespace("sampled".into()),
        prompt: PromptInput::Ready((1..=prompt_len as u32).collect()),
        max_new_tokens: outputs,
        // A broad distribution makes the seed observable on random weights.
        sampling: Arc::new(SamplingParams {
            temperature: 10.0,
            top_p: 1.0,
            seed,
            stop_token_ids: Arc::from([]),
            logprobs: Some(1),
        }),
    })
}

fn sampling_supported() -> bool {
    let backend = Registry::global().select_best().unwrap();
    let device = backend.devices().unwrap()[0];
    backend
        .open(device)
        .unwrap()
        .capabilities()
        .op_groups
        .contains(&OpGroup::Sampling)
}

#[test]
fn request_seed_replays_after_prefix_reuse_and_other_sampling() {
    if !runnable() || !sampling_supported() {
        return;
    }
    let rig = rig(EngineConfig::new(fixture()));
    rig.commands.send(sampled_request(1, 42, 40, 6)).unwrap();
    let first = collect(&rig, 1).0.remove(&1).unwrap().0;
    rig.commands.send(sampled_request(2, 99, 40, 6)).unwrap();
    let other = collect(&rig, 1).0.remove(&2).unwrap().0;
    rig.commands.send(sampled_request(3, 42, 40, 6)).unwrap();
    let replay = collect(&rig, 1).0.remove(&3).unwrap().0;
    assert_eq!(
        first, replay,
        "warm prefix and intervening requests must not advance this request's RNG"
    );
    assert_ne!(first, other, "request seed must reach the sampler");
    shutdown(rig);
}

#[test]
fn request_seed_survives_preemption_and_history_replay() {
    if !runnable() || !sampling_supported() {
        return;
    }
    let mut cfg = EngineConfig::new(fixture());
    cfg.kv_cache_tokens = Some(32);
    cfg.max_model_len = Some(32); // the cache must hold one request of the longest context
    // Queue both before starting the engine, so they compete for two pages.
    let (commands, commands_rx) = mpsc::channel();
    let (events_tx, events) = mpsc::channel();
    commands.send(sampled_request(1, 42, 10, 10)).unwrap();
    commands.send(sampled_request(2, 42, 10, 10)).unwrap();
    let engine = EngineCore::spawn(cfg, commands_rx, events_tx).unwrap();
    let rig = Rig {
        commands,
        events,
        engine,
    };
    let (done, preemptions) = collect(&rig, 2);
    assert!(preemptions > 0);
    assert_length(&done, 1, 10);
    assert_length(&done, 2, 10);
    assert_eq!(
        done[&1].0, done[&2].0,
        "recomputing accepted history must not consume new draws"
    );
    shutdown(rig);
}

#[test]
fn cancel_releases_a_running_request_and_the_engine_continues() {
    if !runnable() {
        return;
    }
    let mut cfg = EngineConfig::new(fixture());
    cfg.max_num_seqs = 1;
    let rig = rig(cfg);
    submit(&rig, 1, 8, 1_000, &[]);
    loop {
        if let SchedulerEvent::Token { .. } = rig.events.recv_timeout(Duration::from_secs(120)).unwrap() {
            break;
        }
    }
    rig.commands
        .send(SchedulerCommand::Cancel(RequestId(1)))
        .unwrap();
    assert_eq!(collect(&rig, 1).0[&1].1, FinishReason::Cancelled);
    submit(&rig, 2, 8, 2, &[]);
    assert_length(&collect(&rig, 1).0, 2, 2);
    shutdown(rig);
}

#[test]
fn disconnected_event_receiver_stops_and_joins_the_engine() {
    if !runnable() {
        return;
    }
    let Rig {
        commands,
        events,
        engine,
    } = rig(EngineConfig::new(fixture()));
    drop(events);
    let SchedulerCommand::Submit(mut request) = sampled_request(1, 42, 8, 2) else {
        unreachable!()
    };
    Arc::make_mut(&mut request.sampling).temperature = 0.0;
    commands.send(SchedulerCommand::Submit(request)).unwrap();
    let error = engine
        .join()
        .expect_err("closed event receiver must stop the engine");
    assert!(error.0.contains("event"), "{error}");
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
    cfg.prefix_state_interval = 32; // The 40-token prompt crosses this checkpoint.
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
#[ignore = "requires a single CUDA GPU with Green Context support and a matching PD table"]
fn green_context_pd_reuses_state_inside_a_prompt_that_fits_the_budget() {
    assert!(runnable());
    let mut cfg = EngineConfig::new(fixture());
    cfg.pd = true;
    cfg.mode = velos_infer::runner::ExecutionMode::Graph;
    cfg.max_num_seqs = 4;
    cfg.max_model_len = Some(64);
    cfg.max_num_batched_tokens = 64;
    cfg.prefix_state_interval = 32;
    cfg.enable_prefix_caching = true;
    let rig = rig(cfg);
    let (cold, cold_work) = measured_request(&rig, 1, "a");
    let (warm, warm_work) = measured_request(&rig, 2, "a");
    let (isolated, isolated_work) = measured_request(&rig, 3, "b");
    assert_eq!(cold, warm);
    assert_eq!(cold, isolated);
    // 40 prompt tokens plus 2 decode steps. Only the warm request skips 32.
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

#[test]
fn disabled_prefix_cache_recomputes_without_reserving_snapshots() {
    if !runnable() {
        return;
    }
    let mut cfg = EngineConfig::new(fixture());
    cfg.max_num_seqs = 1;
    cfg.max_num_batched_tokens = 16;
    cfg.max_model_len = Some(64);
    cfg.kv_cache_tokens = Some(64);
    cfg.enable_prefix_caching = false;
    // This would overflow the pool's active + snapshot reservation if the
    // disabled cache still reserved the requested snapshots.
    cfg.prefix_state_slots = Some(usize::MAX);
    cfg.prefix_state_interval = 32;
    let rig = rig(cfg);
    let (first, first_work) = measured_request(&rig, 1, "same-model");
    let (second, second_work) = measured_request(&rig, 2, "same-model");
    assert_eq!(first, second);
    assert_eq!(first.len(), 3);
    assert_eq!((first_work, second_work), (42, 42));
    shutdown(rig);
}

/// Whether the backend can host `tp` ranks: a device each and collectives.
fn tp_runnable(tp: usize) -> bool {
    if !runnable() {
        return false;
    }
    let backend = Registry::global().select_best().unwrap();
    let devices = backend.devices().unwrap();
    let ok = devices.len() >= tp && backend.open(devices[0]).unwrap().comm_provider().is_some();
    if !ok {
        eprintln!("backend `{}` cannot host tp={tp}; skipping", backend.name());
    }
    ok
}

fn tp_config(tp: u32) -> EngineConfig {
    let mut cfg = EngineConfig::new(fixture());
    cfg.spec = ParallelSpec::tp(tp);
    cfg
}

/// Every rank of a tp=2 engine runs the scheduler, cache and runner over its
/// shard; the same mixes of chunked prefill, decode, preemption and prefix
/// reuse as on one rank must come out whole and repeatable.
#[test]
fn tensor_parallel_engine_schedules_like_a_single_rank() {
    if !tp_runnable(2) {
        return;
    }
    let mut cfg = tp_config(2);
    cfg.max_num_seqs = 4;
    cfg.max_num_batched_tokens = 16;
    let rig = rig(cfg);
    submit(&rig, 1, 40, 4, &[]);
    submit(&rig, 2, 5, 3, &[]);
    submit(&rig, 3, 7, 10, &[]);
    let (done, _) = collect(&rig, 3);
    assert_length(&done, 1, 4);
    assert_length(&done, 2, 3);
    assert_length(&done, 3, 10);
    let first = done[&3].0[0];
    submit(&rig, 4, 7, 10, &[first]);
    assert_eq!(collect(&rig, 1).0[&4], (vec![first], FinishReason::StopToken));
    shutdown(rig);

    // Two K/V pages per rank: one of the two requests is preempted and
    // recomputed, and must land on the same tokens as the other.
    let mut cfg = tp_config(2);
    cfg.kv_cache_tokens = Some(32);
    cfg.max_model_len = Some(32); // the cache must hold one request of the longest context
    let rig = self::rig(cfg);
    submit(&rig, 1, 10, 10, &[]);
    submit(&rig, 2, 10, 10, &[]);
    let (done, preemptions) = collect(&rig, 2);
    assert!(preemptions > 0);
    assert_eq!(done[&1].0, done[&2].0);
    assert_length(&done, 1, 10);
    shutdown(rig);
}

#[test]
fn tensor_parallel_engine_reuses_prefixes_and_replays_seeds() {
    if !tp_runnable(2) {
        return;
    }
    let mut cfg = tp_config(2);
    cfg.max_num_seqs = 1;
    cfg.prefix_state_slots = Some(2);
    cfg.prefix_state_interval = 32;
    let rig = rig(cfg);
    let (cold, cold_work) = measured_request(&rig, 1, "a");
    let (warm, warm_work) = measured_request(&rig, 2, "a");
    assert_eq!(cold, warm);
    assert_eq!((cold_work, warm_work), (42, 10));
    if sampling_supported() {
        rig.commands.send(sampled_request(3, 42, 40, 6)).unwrap();
        let first = collect(&rig, 1).0.remove(&3).unwrap().0;
        rig.commands.send(sampled_request(4, 99, 40, 6)).unwrap();
        let other = collect(&rig, 1).0.remove(&4).unwrap().0;
        rig.commands.send(sampled_request(5, 42, 40, 6)).unwrap();
        let replay = collect(&rig, 1).0.remove(&5).unwrap().0;
        assert_eq!(first, replay);
        assert_ne!(first, other);
    }
    shutdown(rig);
}

/// The same tp=2 engine twice yields the same tokens: the ranks' collectives
/// and the leader's report leave nothing to timing.
#[test]
fn tensor_parallel_engine_is_repeatable() {
    if !tp_runnable(2) {
        return;
    }
    let run = || {
        let rig = rig(tp_config(2));
        submit(&rig, 1, 23, 8, &[]);
        submit(&rig, 2, 3, 8, &[]);
        let done = collect(&rig, 2).0;
        shutdown(rig);
        (done[&1].0.clone(), done[&2].0.clone())
    };
    assert_eq!(run(), run());
}

#[test]
fn tensor_parallel_bring_up_errors_stop_every_rank() {
    if !tp_runnable(2) {
        return;
    }
    let spawn = |cfg| {
        let (_commands, commands_rx) = mpsc::channel();
        let (events_tx, _events) = mpsc::channel();
        EngineCore::spawn(cfg, commands_rx, events_tx).err().expect("bring-up must fail")
    };
    // The fixture's 4 attention heads do not divide over 3 ranks.
    if tp_runnable(3) {
        let e = spawn(tp_config(3));
        assert!(e.0.contains("cannot be split over 3 ranks"), "{e}");
    }
    // More ranks than devices.
    let e = spawn(tp_config(64));
    assert!(e.0.contains("one device per rank"), "{e}");
    // A phase every rank fails after the group formed.
    let mut cfg = tp_config(2);
    cfg.max_num_batched_tokens = 8;
    let e = spawn(cfg);
    assert!(e.0.contains("alignment"), "{e}");
}

/// Commands closed while ranks are idle: every rank shuts down and joins.
#[test]
fn tensor_parallel_engine_joins_every_rank_on_disconnect() {
    if !tp_runnable(2) {
        return;
    }
    let Rig { commands, events, engine } = rig(tp_config(2));
    submit_raw(&commands, 1, 8);
    loop {
        if let SchedulerEvent::Token { .. } = events.recv_timeout(Duration::from_secs(120)).unwrap() {
            break;
        }
    }
    drop(commands);
    engine.join().unwrap();
}

fn submit_raw(commands: &Sender<SchedulerCommand>, id: u64, prompt_len: usize) {
    let sampling = Arc::new(SamplingParams { temperature: 0.0, top_p: 1.0, seed: 0, stop_token_ids: Arc::from([]), logprobs: None });
    commands
        .send(SchedulerCommand::Submit(GenerationRequest {
            request_id: RequestId(id),
            namespace: CacheNamespace("raw".into()),
            prompt: PromptInput::Ready((1..=prompt_len as u32).collect()),
            max_new_tokens: 1_000,
            sampling,
        }))
        .unwrap();
}
