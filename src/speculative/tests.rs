use super::{
    reference::{CpuFixtureModel, FixtureState},
    *,
};
use crate::scheduler::{
    FcfsPolicy, FinishReason, SchedulerCommand, SchedulerConfig, SchedulerCore, SchedulerEvent, StepStats,
    cache::{ContextCacheManager, CacheView},
    policy::Budget,
    types::{
        CacheNamespace, GenerationRequest, InterfaceResult, PendingTokens, PromptInput, RequestId, SamplingParams,
        TokenContext,
    },
    worker::{
        DecodeMode, DraftTokens, ExecutionBatch, ExecutionReport, InFlight, RequestVersion, SampleRequest,
        ScheduledDraft, WorkItem, WorkerCapabilities, WorkerExecutor,
    },
};
use super::runtime::ReserveOutcome;
use std::{
    collections::HashMap,
    sync::{Arc, Mutex, mpsc},
    thread,
};

fn full_sort_logprobs(logits: &[f32], token: u32, k: usize) -> crate::scheduler::types::TokenLogprobs {
    let mut best = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[best] { best = i; }
    }
    let max = logits[best];
    let log_sum = logits.iter().map(|v| ((*v - max) as f64).exp()).sum::<f64>().ln();
    let mut indices: Vec<_> = (0..logits.len()).collect();
    indices.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    crate::scheduler::types::TokenLogprobs {
        logprob: ((logits[token as usize] - max) as f64 - log_sum) as f32,
        top: indices.into_iter().take(k).map(|i|
            (i as u32, ((logits[i] - max) as f64 - log_sum) as f32)).collect(),
    }
}

#[test]
fn target_logprobs_preserve_full_sort_values_and_ties() {
    let mut seed = 17u64;
    let random: Vec<_> = (0..4096).map(|_| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        // Quantized values deliberately put ties across the top-k boundary.
        (seed % 101) as f32 - 50.0
    }).collect();
    for logits in [vec![1.0], vec![1.0; 100], vec![0.0, -0.0, 0.0, -0.0],
        vec![1e30, 1e30, -1e30], vec![1000.0, 1001.0, 1001.0, f32::NEG_INFINITY], random] {
        for token in [0, logits.len() - 1] {
            for k in [0, 1, 3, logits.len() - 1, logits.len(), usize::MAX] {
                let actual = super::runtime::target_logprobs(&logits, token as u32, k);
                let expected = full_sort_logprobs(&logits, token as u32, k);
                assert_eq!(actual.logprob.to_bits(), expected.logprob.to_bits());
                let bits = |top: Vec<(u32, f32)>| top.into_iter().map(|(t, p)| (t, p.to_bits())).collect::<Vec<_>>();
                assert_eq!(bits(actual.top), bits(expected.top), "token={token}, k={k}");
            }
        }
    }
}

#[test]
#[ignore = "manual release-mode CPU microbenchmark; not an end-to-end performance test"]
fn target_logprobs_microbenchmark() {
    use std::{hint::black_box, time::Instant};
    assert!(!cfg!(debug_assertions), "run this benchmark with --release");
    let mut seed = 0x3141592653589793_u64;
    let logits: Vec<f32> = (0..248320).map(|_| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (((seed >> 32) as i32) as f32 / i32::MAX as f32) * 10.0
    }).collect();
    for quantized in [false, true] {
        let values = if quantized {
            logits.iter().map(|v| f32::from_bits(v.to_bits() & 0xffff0000)).collect::<Vec<_>>()
        } else { logits.clone() };
        let run = |optimized| {
            if optimized { super::runtime::target_logprobs(black_box(&values), black_box(0), black_box(3)) }
            else { full_sort_logprobs(black_box(&values), black_box(0), black_box(3)) }
        };
        assert_eq!(run(false), run(true));
        for _ in 0..3 { black_box(run(false)); black_box(run(true)); }
        let mut samples = [Vec::new(), Vec::new()];
        for iteration in 0..30 {
            for optimized in if iteration % 2 == 0 { [false, true] } else { [true, false] } {
                let start = Instant::now();
                black_box(run(optimized));
                samples[usize::from(optimized)].push(start.elapsed().as_secs_f64() * 1000.0);
            }
        }
        let median = |values: &mut Vec<f64>| {
            values.sort_by(f64::total_cmp);
            (values[14] + values[15]) / 2.0
        };
        let old_ms = median(&mut samples[0]);
        let new_ms = median(&mut samples[1]);
        println!("synthetic=true vocab=248320 k=3 bf16_widened={quantized} samples=30 old_ms={old_ms:.6} optimized_ms={new_ms:.6} ratio={:.3}", old_ms / new_ms);
    }
}

fn sampling(stops: &[u32]) -> Arc<SamplingParams> {
    Arc::new(SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        seed: 42,
        stop_token_ids: Arc::from(stops),
        logprobs: Some(4),
    })
}

fn request(id: u64, tokens: Vec<u32>, max_new: usize, stops: &[u32]) -> GenerationRequest {
    GenerationRequest {
        request_id: RequestId(id),
        namespace: CacheNamespace("fixture".into()),
        prompt: PromptInput::Ready(tokens),
        max_new_tokens: max_new,
        sampling: sampling(stops),
    }
}

struct CyclicProposer {
    depth: usize,
    bad_at: Option<usize>,
}
impl Proposer<FixtureState> for CyclicProposer {
    fn max_draft_tokens(&self) -> usize {
        self.depth
    }
    fn propose(&self, input: ProposalInput<'_, FixtureState>) -> InterfaceResult<Vec<u32>> {
        let mut t = *input.history.last().unwrap();
        let mut out: Vec<_> = (0..input.max_tokens)
            .map(|_| {
                t = (t + 1) % 4;
                t
            })
            .collect();
        if let Some(i) = self.bad_at
            && i < out.len()
        {
            out[i] = (out[i] + 2) % 4;
        }
        Ok(out)
    }
}

struct Run {
    events: Vec<SchedulerEvent>,
    snapshots: Vec<(RequestId, RequestVersion, Vec<u32>, FixtureState, usize)>,
    result: Result<(), String>,
}

fn run<P: Proposer<FixtureState> + Send + 'static>(
    proposer: P,
    spec: bool,
    budget: usize,
    capacity: usize,
    requests: Vec<GenerationRequest>,
) -> Run {
    let count = requests.len();
    let snapshots = Arc::new(Mutex::new(Vec::new()));
    let captures = snapshots.clone();
    let (cmd, commands) = mpsc::channel();
    let (events, rx) = mpsc::channel();
    for request in requests {
        cmd.send(SchedulerCommand::Submit(request)).unwrap();
    }
    let handle = thread::spawn(move || {
        let (mut cache, worker) = runtime(CpuFixtureModel, proposer, capacity);
        cache.observe(move |record| {
            captures.lock().unwrap().push((
                record.request_id,
                record.version,
                record.committed_tokens.to_vec(),
                record.state.clone(),
                record.reserved_end,
            ))
        });
        let mut scheduler = SchedulerCore::new(
            SchedulerConfig { speculative: spec, ..Default::default() },
            Box::new(cache),
            Box::new(worker),
            Box::new(FcfsPolicy::new(Budget {
                total_tokens: budget,
                prefill_tokens: budget,
                decode_tokens: budget,
                max_requests: 8,
            })),
        )
        .unwrap();
        scheduler.run(commands, events).map_err(|e| e.to_string())
    });
    let mut events = Vec::new();
    let mut finished = 0;
    while let Ok(event) = rx.recv() {
        if matches!(event, SchedulerEvent::Finished { .. }) {
            finished += 1;
        }
        events.push(event);
        if finished == count {
            let _ = cmd.send(SchedulerCommand::Shutdown);
        }
    }
    let result = handle.join().unwrap();
    let snapshots = Arc::try_unwrap(snapshots).unwrap().into_inner().unwrap();
    Run { events, snapshots, result }
}

fn outputs(r: &Run) -> HashMap<RequestId, Vec<(u32, crate::scheduler::types::TokenLogprobs)>> {
    let mut out = HashMap::new();
    for e in &r.events {
        if let SchedulerEvent::Token { request_id, token_id, logprobs } = e {
            out.entry(*request_id).or_insert_with(Vec::new).push((*token_id, logprobs.clone().unwrap()));
        }
    }
    out
}

fn stats(r: &Run) -> Vec<&StepStats> {
    r.events.iter().filter_map(|e| if let SchedulerEvent::StepStats(s) = e { Some(s) } else { None }).collect()
}

fn replay_check(r: &Run) {
    for (_, _, tokens, snapshot, reserved) in &r.snapshots {
        assert!(tokens.len() <= *reserved);
        let mut state = CpuFixtureModel.initial_state();
        for (position, &token) in tokens.iter().enumerate() {
            CpuFixtureModel.forward(&mut state, token, position).unwrap();
        }
        // Exact equality: rejected KV rows, conv values and delta updates cannot leak.
        assert_eq!(&state, snapshot);
    }
}

#[test]
fn acceptance_rejection_depths_budgets_and_mixed_requests_match_ordinary() {
    let requests = vec![request(1, vec![0, 1, 2, 3, 0, 1], 23, &[]), request(2, vec![2, 3], 17, &[])];
    let baseline = run(NgramProposer::new(3, 4), false, 64, 256, requests.clone());
    assert!(baseline.result.is_ok());
    for depth in 1..=4 {
        for budget in [1, 2, 3, 5, 8, 64] {
            for bad_at in [None, Some(0), Some(1), Some(3)] {
                let r = run(CyclicProposer { depth, bad_at }, true, budget, 256, requests.clone());
                assert!(r.result.is_ok(), "{:?}", r.result);
                assert_eq!(outputs(&r), outputs(&baseline), "depth={depth} budget={budget} bad={bad_at:?}");
                replay_check(&r);
                for s in stats(&r) {
                    assert!(s.verified_tokens <= budget);
                }
            }
        }
    }
}

#[test]
fn ngram_is_used_across_rounds_and_stop_is_inside_accepted_prefix() {
    let prompt = vec![0, 1, 2, 3, 0, 1];
    let r = run(NgramProposer::new(3, 4), true, 32, 128, vec![request(1, prompt.clone(), 25, &[])]);
    assert!(r.result.is_ok());
    assert!(stats(&r).iter().any(|s| s.accepted_tokens > 1));
    assert!(r.snapshots.iter().any(|(_, _, _, state, reserved)| state.kv.len() > 6 && *reserved > 6));
    replay_check(&r);
    let stops = run(CyclicProposer { depth: 4, bad_at: None }, true, 32, 128, vec![request(1, prompt, 25, &[0])]);
    assert!(stops.result.is_ok());
    assert_eq!(outputs(&stops)[&RequestId(1)].iter().map(|t| t.0).collect::<Vec<_>>(), [2, 3, 0]);
    assert!(stops.events.iter().any(|e| matches!(e, SchedulerEvent::Finished { reason: FinishReason::StopToken, .. })));
    replay_check(&stops);
}

#[test]
fn lookahead_capacity_failure_falls_back_without_losing_outputs() {
    let req = request(1, vec![0, 1, 2, 3, 0, 1], 5, &[3]);
    let ordinary = run(NgramProposer::new(3, 4), false, 32, 7, vec![req.clone()]);
    let spec = run(CyclicProposer { depth: 4, bad_at: None }, true, 32, 7, vec![req]);
    assert!(spec.result.is_ok());
    assert_eq!(outputs(&spec), outputs(&ordinary));
    assert!(spec.events.iter().any(|e| matches!(e, SchedulerEvent::Finished { reason: FinishReason::StopToken, .. })));
}

fn item<'a>(
    context: TokenContext<'a>,
    version: RequestVersion,
    range: std::ops::Range<usize>,
    draft: Option<&'a DraftTokens>,
) -> WorkItem<'a> {
    let depth = draft.map_or(0, |d| d.token_ids.len());
    WorkItem {
        request_id: RequestId(1),
        version,
        context,
        pending_inputs: PendingTokens::NONE,
        scheduled_draft: draft.map(|d| ScheduledDraft { proposal_id: d.proposal_id, token_ids: &d.token_ids }),
        next_draft_budget: 3,
        token_range: range,
        sample: Some(SampleRequest {
            params: sampling(&[]),
            output_index: 0,
            remaining_output_tokens: 20,
            mode: if depth == 0 { DecodeMode::Normal } else { DecodeMode::Speculative { max_draft_tokens: depth } },
        }),
    }
}

#[test]
fn uncommitted_state_is_invisible_modified_report_fails_and_abort_restores() {
    let (mut cache, mut worker) = runtime(CpuFixtureModel, CyclicProposer { depth: 3, bad_at: Some(1) }, 64);
    let namespace = CacheNamespace("fixture".into());
    let mut tokens = vec![0, 1];
    let v = RequestVersion { incarnation: 1, committed_epoch: 0 };
    let batch = ExecutionBatch {
        items: vec![item(TokenContext { namespace: &namespace, prompt_len: 2, token_ids: &tokens }, v, 0..2, None)],
    };
    let ReserveOutcome::Ready(reservation) = cache.reserve(&batch).unwrap() else { panic!() };
    let handle = worker.launch(&batch, &reservation).unwrap();
    let report = worker.wait(handle).unwrap();
    assert_eq!(cache.state(RequestId(1)), None);
    cache.commit(reservation, &report).unwrap();
    let state = cache.state(RequestId(1)).unwrap();
    tokens.extend(&report.results[0].accepted_tokens);
    let drafts = worker.take_draft_token_ids();
    let d = &drafts[0];
    let batch = ExecutionBatch {
        items: vec![item(
            TokenContext { namespace: &namespace, prompt_len: 2, token_ids: &tokens },
            d.version,
            2..3,
            Some(d),
        )],
    };
    let ReserveOutcome::Ready(reservation) = cache.reserve(&batch).unwrap() else { panic!() };
    let handle = worker.launch(&batch, &reservation).unwrap();
    let mut report = worker.wait(handle).unwrap();
    assert_eq!(cache.state(RequestId(1)), Some(state.clone()));
    report.results[0].accepted_tokens[0] ^= 1;
    let failure = cache.commit(reservation, &report).unwrap_err();
    assert!(failure.error.to_string().contains("report or staged state mismatch"));
    cache.abort(failure.reservation).unwrap();
    assert_eq!(cache.state(RequestId(1)), Some(state));
    assert_eq!(cache.stats().aborts, 1);
}

#[test]
fn stale_proposal_after_release_is_rejected_even_if_id_is_reused() {
    let (mut cache, mut worker) = runtime(CpuFixtureModel, CyclicProposer { depth: 3, bad_at: None }, 64);
    let ns = CacheNamespace("fixture".into());
    let mut tokens = vec![0, 1];
    let batch = ExecutionBatch {
        items: vec![item(
            TokenContext { namespace: &ns, prompt_len: 2, token_ids: &tokens },
            RequestVersion { incarnation: 1, committed_epoch: 0 },
            0..2,
            None,
        )],
    };
    let ReserveOutcome::Ready(r) = cache.reserve(&batch).unwrap() else { panic!() };
    let h = worker.launch(&batch, &r).unwrap();
    let report = worker.wait(h).unwrap();
    cache.commit(r, &report).unwrap();
    tokens.extend(&report.results[0].accepted_tokens);
    let d = worker.take_draft_token_ids().remove(0);
    cache.release(RequestId(1)).unwrap();
    worker.release(RequestId(1));
    let batch = ExecutionBatch {
        items: vec![item(
            TokenContext { namespace: &ns, prompt_len: 2, token_ids: &tokens },
            RequestVersion { incarnation: 2, committed_epoch: 0 },
            0..3,
            Some(&d),
        )],
    };
    let ReserveOutcome::Ready(r) = cache.reserve(&batch).unwrap() else { panic!() };
    assert!(worker.launch(&batch, &r).is_err());
    cache.abort(r).unwrap();
    assert_eq!(cache.state(RequestId(1)), None);
}

struct FailProposer;
impl Proposer<FixtureState> for FailProposer {
    fn max_draft_tokens(&self) -> usize {
        4
    }
    fn propose(&self, _: ProposalInput<'_, FixtureState>) -> InterfaceResult<Vec<u32>> {
        Err("injected proposer failure".into())
    }
}

#[test]
fn proposer_failure_aborts_batch_before_any_token_is_published() {
    let r = run(FailProposer, true, 32, 128, vec![request(1, vec![0, 1], 10, &[])]);
    assert!(r.result.as_ref().unwrap_err().contains("injected proposer failure"));
    assert!(outputs(&r).is_empty());
    assert!(r.snapshots.is_empty());
}

struct BadReport<W>(W);
impl<W: WorkerExecutor> WorkerExecutor for BadReport<W> {
    fn capabilities(&self) -> WorkerCapabilities {
        self.0.capabilities()
    }
    fn launch(
        &mut self,
        b: &ExecutionBatch<'_>,
        r: &CacheView,
    ) -> InterfaceResult<InFlight> {
        self.0.launch(b, r)
    }
    fn wait(&mut self, h: InFlight) -> InterfaceResult<ExecutionReport> {
        let mut r = self.0.wait(h)?;
        r.results[1] = r.results[0].clone();
        Ok(r)
    }
    fn release(&mut self, id: RequestId) {
        self.0.release(id);
    }
}

#[test]
fn scheduler_rejects_duplicate_result_before_cache_commit() {
    let (cache, worker) = runtime(CpuFixtureModel, NgramProposer::new(3, 4), 128);
    let (cmd, commands) = mpsc::channel();
    let (events, rx) = mpsc::channel();
    for id in [1, 2] {
        cmd.send(SchedulerCommand::Submit(request(id, vec![0, 1], 10, &[]))).unwrap();
    }
    let mut scheduler = SchedulerCore::new(
        Default::default(),
        Box::new(cache),
        Box::new(BadReport(worker)),
        Box::new(FcfsPolicy::new(Budget { total_tokens: 32, prefill_tokens: 32, decode_tokens: 32, max_requests: 8 })),
    )
    .unwrap();
    assert!(scheduler.run(commands, events).unwrap_err().to_string().contains("duplicate"));
    assert!(!rx.try_iter().any(|e| matches!(e, SchedulerEvent::Token { .. })));
}

#[test]
fn reserve_binds_inputs_and_sampling_recipe_and_foreign_handles_fail() {
    let (mut cache, mut worker) = runtime(
        CpuFixtureModel, CyclicProposer { depth: 3, bad_at: None }, 64,
    );
    let ns = CacheNamespace("fixture".into());
    let tokens = vec![0, 1];
    let batch = ExecutionBatch { items: vec![item(TokenContext {
        namespace: &ns, prompt_len: 2, token_ids: &tokens,
    }, RequestVersion { incarnation: 1, committed_epoch: 0 }, 0..2, None)] };
    let ReserveOutcome::Ready(r) = cache.reserve(&batch).unwrap() else { panic!() };
    let changed_tokens = vec![0, 3];
    let mut changed = batch.clone();
    changed.items[0].context.token_ids = &changed_tokens;
    assert!(worker.launch(&changed, &r).unwrap_err().to_string().contains("reserved identity"));
    let mut changed = batch.clone();
    changed.items[0].sample.as_mut().unwrap().params = sampling(&[0]);
    assert!(worker.launch(&changed, &r).unwrap_err().to_string().contains("reserved identity"));
    let (_, mut foreign) = runtime(CpuFixtureModel, NgramProposer::new(3, 4), 64);
    assert!(foreign.launch(&batch, &r).is_err());
    assert_eq!(cache.state(RequestId(1)), None);
    cache.abort(r).unwrap();
}

#[test]
fn worker_without_proposer_capability_cannot_enable_speculation() {
    let (cache, worker) = runtime(CpuFixtureModel, NgramProposer::new(3, 0), 64);
    let scheduler = SchedulerCore::new(
        SchedulerConfig { speculative: true, ..Default::default() },
        Box::new(cache), Box::new(worker), Box::new(FcfsPolicy::new(Budget {
            total_tokens: 32, prefill_tokens: 32, decode_tokens: 32, max_requests: 8,
        })),
    );
    assert!(scheduler.is_err());
}
