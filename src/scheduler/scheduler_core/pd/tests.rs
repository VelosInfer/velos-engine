
use super::*;
use crate::scheduler::policy::pd::{partitions, token_budgets};
use crate::scheduler::tests::fakes::{CacheState, FakeCache};
use crate::scheduler::types::{CacheNamespace, GenerationRequest, PromptInput, SamplingParams};
use crate::target::SplitId;
use std::sync::{Arc, Mutex};

fn submit(id: u64, tokens: usize, max_new_tokens: usize) -> SchedulerCommand {
    SchedulerCommand::Submit(GenerationRequest {
        request_id: RequestId(id),
        namespace: CacheNamespace("test".into()),
        prompt: PromptInput::Ready(vec![id as u32; tokens]),
        max_new_tokens,
        sampling: Arc::new(SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            seed: id,
            stop_token_ids: Arc::from([]),
            logprobs: None,
        }),
    })
}

fn output(job: &DispatchPlan) -> Result<StepOutput, StepError> {
    Ok(StepOutput {
        sampled: job
            .batch
            .seqs
            .iter()
            .map(|seq| {
                seq.sample.map(|sample| {
                    let rng = sample.rng.unwrap();
                    rng.seed as u32 * 100 + rng.output_index as u32
                })
            })
            .collect(),
        logprobs: vec![None; job.batch.seqs.len()],
    })
}

const SMALL: LayoutId = LayoutId::Split(SplitId(0));
const LARGE: LayoutId = LayoutId::Split(SplitId(1));

fn budget(tokens: usize, requests: usize) -> Budget {
    Budget { total_tokens: tokens, prefill_tokens: tokens, decode_tokens: tokens, max_requests: requests }
}

struct Rig {
    core: SchedulerCore<'static>,
    dispatch: Dispatch,
    events: Sender<SchedulerEvent>,
    _received: Receiver<SchedulerEvent>,
    p: Receiver<DispatchPlan>,
    d: Receiver<DispatchPlan>,
    cache: Arc<Mutex<CacheState>>,
}

impl Rig {
    fn new(p_budget: Budget, d_budget: Budget, capacity: usize) -> Self {
        let (p_tx, p) = mpsc::channel();
        let (d_tx, d) = mpsc::channel();
        let (_done_tx, done) = mpsc::channel();
        let (events, _received) = mpsc::channel();
        let cache = Arc::new(Mutex::new(CacheState { alignment: 4, capacity, ..Default::default() }));
        let core = SchedulerCore::new_partitioned(
            Box::new(FakeCache::new(cache.clone())),
            PdPolicies::fcfs(partitions(78).unwrap(), [p_budget, d_budget]),
        )
        .unwrap();
        let dispatch = Dispatch {
            jobs: [p_tx, d_tx],
            done,
            next_id: 0,
            state_pools: Vec::new(),
            active: [None, None],
            inflight: HashSet::new(),
            cancelled: HashSet::new(),
        };
        Self { core, dispatch, events, _received, p, d, cache }
    }

    fn add(&mut self, id: u64, tokens: usize, outputs: usize) {
        self.core.handle(submit(id, tokens, outputs), &self.events).unwrap();
    }

    fn step(&mut self) -> bool {
        self.core.dispatch_partition_steps(&mut self.dispatch, &self.events).unwrap()
    }

    fn finish(&mut self, job: DispatchPlan) {
        let done = Completion { id: job.id, target: job.target, result: output(&job), finished: Instant::now() };
        self.core.complete_partition(&mut self.dispatch, done, &self.events, false).unwrap();
    }

    fn prime(&mut self, n: u64) {
        for id in 1..=n {
            self.add(id, 4, 5);
        }
        assert!(self.step());
        let first = self.p.try_recv().unwrap();
        assert_eq!(first.batch.seqs.len(), n as usize);
        assert_eq!(first.target.layout, LayoutId::Full);
        self.finish(first);
    }
}

#[test]
fn h20_mixed_placements_from_completed_batches() {
    for bs in [1, 8, 9, 16, 32, 48, 63, 64, 65] {
        let mut r = Rig::new(budget(4 * bs, bs), budget(128, 128), 1024);
        r.prime(bs as u64);
        r.add(bs as u64 + 1, 4, 1);
        assert!(r.step());
        let decode = r.d.try_recv().unwrap();
        let prefill = r.p.try_recv().unwrap();
        assert_eq!(decode.batch.seqs.len(), bs);
        assert_eq!(prefill.target.layout, decode.target.layout);
        let LayoutId::Split(id) = decode.target.layout else { panic!("expected mixed layout") };
        let spec = partitions(78).unwrap().iter().find(|s| s.id == id).unwrap();
        let pair = (spec.prefill.sms, spec.decode.sms);
        assert_eq!(pair, if bs < 64 { (70, 8) } else { (62, 16) });
        eprintln!("planned BS {bs:2} => P/D {}/{}", pair.0, pair.1);
        r.finish(decode);
        r.finish(prefill);
    }
}

#[test]
fn h20_70_8_until_64_then_handoff_after_old_decode() {
    let mut r = Rig::new(budget(63 * 4, 63), budget(128, 128), 1024);
    r.prime(63);
    r.add(64, 4, 5);
    assert!(r.step());
    let old = r.d.try_recv().unwrap();
    let p = r.p.try_recv().unwrap();
    assert_eq!(old.batch.seqs.len(), 63);
    assert_eq!((old.target.layout, p.target.layout), (SMALL, SMALL));
    r.finish(p);
    r.add(65, 4, 1);
    assert!(r.step());
    let next = r.p.try_recv().unwrap();
    assert_eq!(next.target.layout, LARGE);
    assert!(r.d.try_recv().is_err());
    r.finish(old);
    assert!(r.step());
    let d = r.d.try_recv().unwrap();
    assert_eq!(d.batch.seqs.len(), 64);
    assert_eq!(d.target.layout, LARGE);
    r.finish(d);
    r.finish(next);
}

#[test]
fn actual_decode_budget_drives_layout_even_with_64_ready() {
    let mut r = Rig::new(budget(256, 64), budget(128, 128), 1024);
    r.prime(64);
    let Policies::Pd(pd) = &mut r.core.policies else { panic!() };
    pd.lanes[1] = Box::new(FcfsPolicy::new(budget(63, 63)));
    r.add(65, 4, 1);
    assert!(r.step());
    let d = r.d.try_recv().unwrap();
    assert_eq!(d.batch.seqs.len(), 63);
    assert_eq!(d.target.layout, SMALL);
    assert_eq!(r.p.try_recv().unwrap().target.layout, SMALL);
}

#[test]
fn no_kv_for_prefill_leaves_decode_on_full_card() {
    let mut r = Rig::new(budget(4, 1), budget(1, 1), 8);
    r.prime(1);
    r.add(2, 4, 1);
    assert!(r.step());
    assert!(r.p.try_recv().is_err());
    let d = r.d.try_recv().unwrap();
    assert_eq!(d.target.layout, LayoutId::Full);
    assert_eq!(r.cache.lock().unwrap().tables[&RequestId(1)], 5);
    r.finish(d);
}

#[test]
fn reserved_decode_is_not_a_preemption_victim() {
    let mut r = Rig::new(budget(4, 1), budget(1, 1), 10);
    r.prime(1);
    r.add(2, 8, 2);
    assert!(r.step());
    r.finish(r.p.try_recv().unwrap());
    r.finish(r.d.try_recv().unwrap());
    // P needs four more tokens. D has reserved the last token of capacity.
    assert!(r.step());
    assert!(r.p.try_recv().is_err());
    let d = r.d.try_recv().unwrap();
    assert_eq!(d.target.layout, LayoutId::Full);
    assert!(!r.cache.lock().unwrap().releases.contains(&RequestId(1)));
    r.finish(d);
}

#[test]
fn failed_second_send_keeps_the_first_batch_inflight() {
    let mut r = Rig::new(budget(4, 1), budget(1, 1), 16);
    r.prime(1);
    r.add(2, 4, 1);
    drop(r.p);
    assert!(r.core.dispatch_partition_steps(&mut r.dispatch, &r.events).is_err());
    let sent = r.d.try_recv().unwrap();
    assert_eq!(r.dispatch.inflight, HashSet::from([RequestId(1)]));
    assert_eq!(r.dispatch.active[1].as_ref().unwrap().id, sent.id);
    assert!(r.dispatch.active[0].is_none());
    assert!(r.cache.lock().unwrap().releases.is_empty());
}

#[test]
fn oversized_lane_budget_is_rejected_before_allocating() {
    let mut r = Rig::new(budget(4, 1), budget(1, 1), 16);
    let Policies::Pd(pd) = &mut r.core.policies else { panic!() };
    pd.lanes[0] = Box::new(FcfsPolicy::new(budget(8, 2)));
    r.add(1, 4, 1);
    assert!(r.core.dispatch_partition_steps(&mut r.dispatch, &r.events).is_err());
    assert!(r.cache.lock().unwrap().tables.is_empty());
}

#[test]
fn a_wrong_target_cannot_commit_even_with_the_right_batch_id() {
    let mut r = Rig::new(budget(4, 1), budget(1, 1), 8);
    r.add(1, 4, 1);
    r.step();
    let job = r.p.try_recv().unwrap();
    let done = Completion {
        id: job.id,
        target: TargetId { layout: SMALL, ..job.target },
        result: output(&job),
        finished: Instant::now(),
    };
    assert!(r.core.complete_partition(&mut r.dispatch, done, &r.events, false).is_err());
    assert!(r.core.poisoned());
}

#[test]
fn active_prefill_pins_decode_and_strict_transition_waits() {
    use RoundRoute::*;
    let mut pd = PdPolicies::fcfs(partitions(78).unwrap(), [budget(4, 1), budget(128, 128)]);
    for (old, new, bs) in [(SMALL, LARGE, 64), (LARGE, SMALL, 63)] {
        pd.transition = TransitionMode::AllowDecodeTail;
        assert_eq!(pd.route([Some(old), None], true, bs).unwrap(), Fixed(TargetId { lane: Lane::Decode, layout: old }));
        assert_eq!(
            pd.route([None, Some(old)], true, bs).unwrap(),
            Fixed(TargetId { lane: Lane::Prefill, layout: new })
        );
        pd.transition = TransitionMode::Strict;
        assert_eq!(pd.route([None, Some(old)], true, bs).unwrap(), Wait);
        assert_eq!(pd.route([None, Some(LayoutId::Full)], true, bs).unwrap(), Wait);
        assert_eq!(pd.route([Some(LayoutId::Full), None], true, bs).unwrap(), Wait);
        assert_eq!(pd.route([None, Some(old)], true, 0).unwrap(), Wait);
    }
}

#[test]
fn prefill_starts_during_full_decode_then_decode_joins_the_split() {
    let mut r = Rig::new(budget(4, 1), budget(2, 2), 64);
    r.prime(1);
    assert!(r.step());
    let solo = r.d.try_recv().unwrap();
    assert_eq!(solo.target.layout, LayoutId::Full);
    r.add(2, 8, 1);
    assert!(r.step());
    assert!(r.d.try_recv().is_err());
    r.finish(solo);
    for _ in 0..2 {
        assert!(r.step());
        let d = r.d.try_recv().unwrap();
        let p = r.p.try_recv().unwrap();
        assert_eq!((d.target.layout, p.target.layout), (SMALL, SMALL));
        r.finish(d);
        r.finish(p);
    }
    assert!(r.step());
    assert_eq!(r.d.try_recv().unwrap().target.layout, LayoutId::Full);
}

#[test]
fn decode_progresses_while_prefill_runs_and_cancel_holds_the_pages() {
    let cache = Arc::new(Mutex::new(CacheState { alignment: 4, capacity: 64, ..Default::default() }));
    let prefill_budget = Budget { total_tokens: 12, prefill_tokens: 12, decode_tokens: 12, max_requests: 2 };
    let decode_budget = Budget { total_tokens: 2, prefill_tokens: 0, decode_tokens: 2, max_requests: 2 };
    let (cmd, mut commands) = mpsc::channel();
    let (events, received) = mpsc::channel();
    let (entered, prefill_entered) = mpsc::channel();
    let (unblock, blocked) = mpsc::channel();
    cmd.send(submit(1, 8, 3)).unwrap();
    cmd.send(submit(2, 12, 3)).unwrap();
    let cache_for_core = cache.clone();
    let thread = std::thread::spawn(move || {
        let mut core = SchedulerCore::new_partitioned(
            Box::new(FakeCache::new(cache_for_core)),
            PdPolicies::fcfs(partitions(78).unwrap(), [prefill_budget, decode_budget]),
        )
        .unwrap();
        core.run_lanes(
            &mut commands,
            events,
            Vec::new(),
            move |job| {
                let input = &job.batch.seqs[0];
                if input.tokens[0] == 2 {
                    // Four tokens were already prefetched alongside request 1.
                    assert_eq!(input.tokens.len(), 8);
                    assert_eq!(input.table.tokens(), 12);
                    assert_eq!(job.target.layout, SMALL);
                    entered.send(()).unwrap();
                    blocked.recv_timeout(Duration::from_secs(5)).unwrap();
                } else {
                    assert_eq!(job.batch.seqs.iter().map(|s| s.tokens.len()).collect::<Vec<_>>(), [8, 4]);
                    assert!(job.batch.seqs[1].sample.is_none());
                    assert_eq!(job.target.layout, LayoutId::Full);
                }
                output(job)
            },
            |job| {
                assert!(job.batch.seqs.iter().all(|input| input.tokens.len() == 1 && input.table.tokens() > 8));
                assert_eq!(job.target.layout, SMALL);
                output(job)
            },
        )
    });
    prefill_entered.recv_timeout(Duration::from_secs(5)).unwrap();
    cmd.send(SchedulerCommand::Cancel(RequestId(2))).unwrap();
    let mut tokens = Vec::new();
    loop {
        match received.recv_timeout(Duration::from_secs(5)).unwrap() {
            SchedulerEvent::Token { request_id: RequestId(1), token_id, .. } => tokens.push(token_id),
            SchedulerEvent::Finished { request_id: RequestId(1), reason: FinishReason::Length } => break,
            SchedulerEvent::StepStats(_) => {}
            event => panic!("unexpected event while prefill is still running: {event:?}"),
        }
    }
    assert_eq!(tokens, [100, 101, 102]);
    assert_eq!(cache.lock().unwrap().tables.get(&RequestId(2)), Some(&12));
    unblock.send(()).unwrap();
    loop {
        match received.recv_timeout(Duration::from_secs(5)).unwrap() {
            SchedulerEvent::Finished { request_id: RequestId(2), reason: FinishReason::Cancelled } => break,
            SchedulerEvent::StepStats(_) => {}
            event => panic!("cancelled request published an event: {event:?}"),
        }
    }
    assert!(!cache.lock().unwrap().tables.contains_key(&RequestId(2)));
    cmd.send(SchedulerCommand::Shutdown).unwrap();
    thread.join().unwrap().unwrap();
}

#[test]
fn prefill_batches_different_prompt_lengths_alongside_decode() {
    let [p, d] = token_budgets(12);
    let mut r = Rig::new(p, d, 64);
    r.prime(1);
    r.add(2, 4, 3);
    r.add(3, 8, 3);
    assert!(r.step());
    let p = r.p.try_recv().unwrap();
    let d = r.d.try_recv().unwrap();
    assert_eq!((p.target.layout, d.target.layout), (SMALL, SMALL));
    assert_eq!(p.batch.seqs.iter().map(|s| s.tokens.len()).collect::<Vec<_>>(), [4, 8]);
    assert_eq!(d.batch.seqs.len(), 1);
    r.finish(p);
    r.finish(d);
    assert!(r.step());
    let next = r.d.try_recv().unwrap();
    assert_eq!(next.target.layout, LayoutId::Full);
    assert_eq!(next.batch.seqs.len(), 3);
    r.finish(next);
}

#[test]
fn pd_token_budget_packs_short_prompts_and_chunks_long_ones() {
    let [p, d] = token_budgets(8);
    let mut r = Rig::new(p, d, 64);
    for id in 1..=9 {
        r.add(id, 1, 1);
    }
    r.add(10, 12, 1);
    for expected in [vec![1; 8], vec![1, 4], vec![8]] {
        assert!(r.step());
        let p = r.p.try_recv().unwrap();
        assert_eq!(p.batch.seqs.iter().map(|s| s.tokens.len()).collect::<Vec<_>>(), expected);
        r.finish(p);
    }
    assert!(r.d.try_recv().is_err());
    assert!(r.cache.lock().unwrap().tables.is_empty());
}

#[test]
fn pd_uses_remaining_prefill_budget_even_if_next_prompt_fits_a_fresh_batch() {
    let [p, d] = token_budgets(16);
    let mut r = Rig::new(p, d, 64);
    r.add(1, 12, 1);
    r.add(2, 8, 1);
    assert!(r.step());
    let first = r.p.try_recv().unwrap();
    assert_eq!(first.batch.seqs.iter().map(|s| s.tokens.len()).collect::<Vec<_>>(), [12, 4]);
    assert!(first.batch.seqs[1].sample.is_none());
    r.finish(first);
    assert!(r.step());
    let second = r.p.try_recv().unwrap();
    assert_eq!(second.batch.seqs.len(), 1);
    assert_eq!(second.batch.seqs[0].tokens.len(), 4);
    assert!(second.batch.seqs[0].sample.is_some());
    r.finish(second);
    assert!(r.cache.lock().unwrap().tables.is_empty());
}

#[test]
fn pd_honors_checkpoint_hint_and_packs_another_prompt_in_the_same_step() {
    let [p, d] = token_budgets(16);
    let mut r = Rig::new(p, d, 64);
    {
        let mut cache = r.cache.lock().unwrap();
        cache.state_checkpoint_alignment = Some(8);
        cache.checkpoint_hints.insert(RequestId(1), 8);
    }
    r.add(1, 16, 1);
    r.add(2, 8, 1);
    assert!(r.step());
    let first = r.p.try_recv().unwrap();
    assert_eq!(first.batch.seqs.iter().map(|s| s.tokens.len()).collect::<Vec<_>>(), [8, 8]);
    assert!(first.batch.seqs[0].sample.is_none());
    r.finish(first);
    assert!(r.step());
    let second = r.p.try_recv().unwrap();
    assert_eq!(second.batch.seqs.len(), 1);
    assert_eq!(second.batch.seqs[0].tokens.len(), 8);
    assert!(second.batch.seqs[0].sample.is_some());
    r.finish(second);
    assert!(r.cache.lock().unwrap().tables.is_empty());
}
