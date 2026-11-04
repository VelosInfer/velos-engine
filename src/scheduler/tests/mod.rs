//! SchedulerCore 同步、关投机闭环的单元测试。

mod fakes;

use std::{
    num::NonZeroUsize,
    sync::{
        Arc, Mutex,
        mpsc::{self, Sender},
    },
    thread,
    time::Duration,
};

use fakes::{CacheState, FakeCache, FakeWorker, WorkerState, token_for};

use super::{
    BatchBuilder, FcfsPolicy, FinishReason, SchedulerCommand, SchedulerConfig, SchedulerCore,
    SchedulerEvent, SchedulingPolicy, StepStats,
    policy::{Budget, Candidate, ScheduleOutcome, WorkSelection},
    types::{
        CacheNamespace, GenerationRequest, InterfaceResult, PromptInput, RequestId, SamplingParams,
        TokenId,
    },
    worker::DecodeMode,
};

type CmdHook = Box<dyn FnMut(usize, &Sender<SchedulerCommand>) + Send>;

struct Setup {
    alignment: usize,
    state_checkpoint_alignment: Option<usize>,
    checkpoint_hints: Vec<(RequestId, usize)>,
    capacity: usize,
    budget: Budget,
    config: SchedulerConfig,
    fail_wait_at: Option<usize>,
    /// 每次 wait 时以批次序号调用，可在执行期间发送命令。
    hook: Option<CmdHook>,
    /// 以 `budget` 构造策略，替换默认的 [`FcfsPolicy`]。
    policy: Option<fn(Budget) -> Box<dyn SchedulingPolicy>>,
}

impl Default for Setup {
    fn default() -> Self {
        Self {
            alignment: 4,
            state_checkpoint_alignment: None,
            checkpoint_hints: Vec::new(),
            capacity: 1 << 20,
            budget: Budget {
                total_tokens: 64,
                prefill_tokens: 64,
                decode_tokens: 64,
                max_requests: 8,
            },
            config: SchedulerConfig::default(),
            fail_wait_at: None,
            hook: None,
            policy: None,
        }
    }
}

struct Outcome {
    result: RunResult,
    events: Vec<SchedulerEvent>,
    cache: Arc<Mutex<CacheState>>,
    worker: Arc<Mutex<WorkerState>>,
}

/// `run` 的返回值；按引用断言，不移出 Outcome。
struct RunResult(InterfaceResult<()>);

impl RunResult {
    fn unwrap(&self) {
        if let Err(e) = &self.0 {
            panic!("run failed: {e}");
        }
    }

    fn is_err(&self) -> bool {
        self.0.is_err()
    }
}

impl Outcome {
    fn tokens(&self, id: u64) -> Vec<TokenId> {
        self.events
            .iter()
            .filter_map(|e| match e {
                SchedulerEvent::Token {
                    request_id,
                    token_id,
                    ..
                } if request_id.0 == id => Some(*token_id),
                _ => None,
            })
            .collect()
    }

    fn finish(&self, id: u64) -> Option<FinishReason> {
        self.events.iter().find_map(|e| match e {
            SchedulerEvent::Finished { request_id, reason } if request_id.0 == id => {
                Some(reason.clone())
            }
            _ => None,
        })
    }

    fn stats(&self) -> Vec<StepStats> {
        self.events
            .iter()
            .filter_map(|e| match e {
                SchedulerEvent::StepStats(s) => Some(s.clone()),
                _ => None,
            })
            .collect()
    }

    fn rejected(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e, SchedulerEvent::CommandRejected { .. }))
            .count()
    }

    /// Worker 收到的各批 (request, range, sample)。
    fn batches(&self) -> Vec<Vec<(u64, std::ops::Range<usize>, bool)>> {
        self.worker
            .lock()
            .unwrap()
            .batches
            .iter()
            .map(|b| b.iter().map(|(id, r, s)| (id.0, r.clone(), *s)).collect())
            .collect()
    }
}

/// 先排入 `commands`，在执行线程运行 Core；收到 `finished` 个 Finished 后发送 Shutdown。
fn run(mut setup: Setup, commands: Vec<SchedulerCommand>, finished: usize) -> Outcome {
    let (cmd_tx, cmd_rx) = mpsc::channel();
    let (ev_tx, ev_rx) = mpsc::channel();
    for c in commands {
        cmd_tx.send(c).unwrap();
    }
    let cache = Arc::new(Mutex::new(CacheState {
        alignment: setup.alignment,
        state_checkpoint_alignment: setup.state_checkpoint_alignment,
        checkpoint_hints: setup.checkpoint_hints.into_iter().collect(),
        capacity: setup.capacity,
        ..CacheState::default()
    }));
    let worker = Arc::new(Mutex::new(WorkerState {
        fail_wait_at: setup.fail_wait_at,
        ..WorkerState::default()
    }));
    let hook = setup.hook.take().map(|mut h| {
        let tx = cmd_tx.clone();
        Box::new(move |seq| h(seq, &tx)) as fakes::Hook
    });
    let (c, w, budget, config, make_policy) = (
        cache.clone(),
        worker.clone(),
        setup.budget,
        setup.config,
        setup.policy,
    );
    let handle = thread::spawn(move || {
        let policy = match make_policy {
            Some(f) => f(budget),
            None => Box::new(FcfsPolicy::new(budget)),
        };
        let mut core = SchedulerCore::new(
            config,
            Box::new(FakeCache(c)),
            Box::new(FakeWorker { state: w, hook }),
            policy,
        )?;
        core.run(cmd_rx, ev_tx)
    });

    let mut events = Vec::new();
    let mut seen = 0;
    loop {
        match ev_rx.recv_timeout(Duration::from_secs(10)) {
            Ok(e) => {
                if matches!(e, SchedulerEvent::Finished { .. }) {
                    seen += 1;
                    if seen == finished {
                        let _ = cmd_tx.send(SchedulerCommand::Shutdown);
                    }
                }
                events.push(e);
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => panic!("scheduler hung; events: {events:?}"),
        }
    }
    let result = RunResult(handle.join().unwrap());
    Outcome {
        result,
        events,
        cache,
        worker,
    }
}

fn params(stop: &[TokenId], logprobs: Option<usize>) -> Arc<SamplingParams> {
    Arc::new(SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        seed: 0,
        stop_token_ids: stop.into(),
        logprobs,
    })
}

fn submit_with(
    id: u64,
    prompt: Vec<TokenId>,
    max_new: usize,
    ns: &str,
    p: Arc<SamplingParams>,
) -> SchedulerCommand {
    SchedulerCommand::Submit(GenerationRequest {
        request_id: RequestId(id),
        namespace: CacheNamespace(ns.into()),
        prompt: PromptInput::Ready(prompt),
        max_new_tokens: max_new,
        sampling: p,
    })
}

fn submit(id: u64, prompt_len: usize, max_new: usize) -> SchedulerCommand {
    // 按 ID 区分 prompt，避免不同请求意外命中共享前缀。
    let base = id as TokenId * 100;
    let prompt = (0..prompt_len as TokenId).map(|t| base + t).collect();
    submit_with(id, prompt, max_new, "m", params(&[], None))
}

fn outputs(id: u64, n: usize) -> Vec<TokenId> {
    (0..n).map(|i| token_for(RequestId(id), i)).collect()
}

#[test]
fn generates_until_length() {
    let o = run(Setup::default(), vec![submit(1, 5, 3)], 1);
    o.result.unwrap();
    assert_eq!(o.tokens(1), outputs(1, 3));
    assert_eq!(o.finish(1), Some(FinishReason::Length));
    assert_eq!(
        o.batches(),
        vec![
            vec![(1, 0..5, true)],
            vec![(1, 5..6, true)],
            vec![(1, 6..7, true)]
        ]
    );
    let stats = o.stats();
    assert_eq!(stats.len(), 3);
    assert_eq!((stats[0].prefill_tokens, stats[0].decode_tokens), (5, 0));
    assert_eq!((stats[1].prefill_tokens, stats[1].decode_tokens), (0, 1));
    assert_eq!((stats[0].batch_requests, stats[0].accepted_tokens), (1, 1));
    // 只有准入时 lookup 一次；running 请求的起点来自 Core 记录的已计算数。
    assert_eq!(
        stats.iter().map(|s| s.lookups).collect::<Vec<_>>(),
        [1, 0, 0]
    );
    // 结束时 Cache 与 Worker 都被 release。
    assert!(o.cache.lock().unwrap().releases.contains(&RequestId(1)));
    assert!(o.worker.lock().unwrap().releases.contains(&RequestId(1)));
}

#[test]
fn stop_token_ends_request_and_is_published() {
    let stop = token_for(RequestId(1), 1);
    let o = run(
        Setup::default(),
        vec![submit_with(
            1,
            vec![1, 2, 3],
            10,
            "m",
            params(&[stop], None),
        )],
        1,
    );
    o.result.unwrap();
    assert_eq!(o.tokens(1), outputs(1, 2));
    assert_eq!(o.finish(1), Some(FinishReason::StopToken));
}

#[test]
fn chunked_prefill_aligns_intermediate_chunks() {
    let setup = Setup {
        budget: Budget {
            total_tokens: 64,
            prefill_tokens: 6,
            decode_tokens: 64,
            max_requests: 8,
        },
        ..Setup::default()
    };
    let o = run(setup, vec![submit(1, 13, 1)], 1);
    o.result.unwrap();
    // prefill 预算 6 按对齐 4 截成 4；尾段 [8, 13) 离格并采样。
    assert_eq!(
        o.batches(),
        vec![
            vec![(1, 0..4, false)],
            vec![(1, 4..8, false)],
            vec![(1, 8..13, true)]
        ]
    );
    assert_eq!(o.tokens(1), outputs(1, 1));
    // 不采样的 chunk 也发 StepStats，但没有 Token。
    assert_eq!(
        o.stats()
            .iter()
            .map(|s| s.accepted_tokens)
            .collect::<Vec<_>>(),
        [0, 0, 1]
    );
}

#[test]
fn running_first_then_fcfs_admission_within_budget() {
    let setup = Setup {
        budget: Budget {
            total_tokens: 6,
            prefill_tokens: 8,
            decode_tokens: 8,
            max_requests: 8,
        },
        ..Setup::default()
    };
    let o = run(setup, vec![submit(1, 6, 2), submit(2, 6, 2)], 2);
    o.result.unwrap();
    let b = o.batches();
    // 第一批：1 整段 prefill 用尽 total，不再 lookup 2。
    assert_eq!(b[0], vec![(1, 0..6, true)]);
    assert_eq!(o.stats()[0].lookups, 1);
    // 第二批：running 的 1 先 decode（不 lookup）；2 剩 5 个预算，中间边界对齐到 4。
    assert_eq!(b[1], vec![(1, 6..7, true), (2, 0..4, false)]);
    assert_eq!(o.tokens(1), outputs(1, 2));
    assert_eq!(o.tokens(2), outputs(2, 2));
    assert_eq!(o.stats()[1].lookups, 1);
}

#[test]
fn admission_stops_at_first_request_over_budget() {
    let setup = Setup {
        budget: Budget {
            total_tokens: 64,
            prefill_tokens: 6,
            decode_tokens: 64,
            max_requests: 8,
        },
        ..Setup::default()
    };
    let o = run(
        setup,
        vec![submit(1, 10, 1), submit(2, 10, 1), submit(3, 10, 1)],
        3,
    );
    o.result.unwrap();
    // 1 切出 [0, 4) 后 prefill 只剩 2，对齐后 2 截不出范围：停在 2，不再 lookup 3。
    assert_eq!(o.batches()[0], vec![(1, 0..4, false)]);
    assert_eq!(o.stats()[0].lookups, 2);
    assert_eq!(o.stats()[0].candidates_visited, 2);
    for id in 1..=3 {
        assert_eq!(o.tokens(id), outputs(id, 1));
    }
}

#[test]
fn admission_waits_for_capacity_without_preemption() {
    let setup = Setup {
        capacity: 9,
        ..Setup::default()
    };
    let o = run(setup, vec![submit(1, 4, 3), submit(2, 6, 1)], 2);
    o.result.unwrap();
    let b = o.batches();
    // 1 准入后 2 放不下：2 留在 admission 队首，等 1 结束释放容量，不抢占 running。
    assert_eq!(b[0], vec![(1, 0..4, true)]);
    assert_eq!(b[3], vec![(2, 0..6, true)]);
    let stats = o.stats();
    assert_eq!(stats.iter().map(|s| s.preemptions).sum::<usize>(), 0);
    // 每批最多为 admission 队首 lookup 一次。
    assert!(stats.iter().all(|s| s.lookups <= 2));
    assert_eq!(
        stats.iter().map(|s| s.lookups).collect::<Vec<_>>(),
        [2, 1, 1, 1]
    );
    assert_eq!(o.tokens(1), outputs(1, 3));
    assert_eq!(o.tokens(2), outputs(2, 1));
}

#[test]
fn prefix_reuse_skips_cached_aligned_prefix() {
    let prompt: Vec<TokenId> = (1..=8).collect();
    let p = prompt.clone();
    let setup = Setup {
        hook: Some(Box::new(move |seq, tx| {
            if seq == 0 {
                tx.send(submit_with(2, p.clone(), 1, "m", params(&[], None)))
                    .unwrap();
                tx.send(submit_with(3, p.clone(), 1, "other", params(&[], None)))
                    .unwrap();
            }
        })),
        ..Setup::default()
    };
    let o = run(
        setup,
        vec![submit_with(1, prompt, 1, "m", params(&[], None))],
        3,
    );
    o.result.unwrap();
    let b = o.batches();
    assert_eq!(b[0], vec![(1, 0..8, true)]);
    // 上限 known - 1 = 7，对齐后复用 4；不同 namespace 不命中。
    assert_eq!(b[1], vec![(2, 4..8, true), (3, 0..8, true)]);
}

#[test]
fn preemption_recomputes_and_keeps_output_sequence() {
    let setup = Setup {
        capacity: 13,
        ..Setup::default()
    };
    let o = run(setup, vec![submit(1, 6, 4), submit(2, 6, 4)], 2);
    o.result.unwrap();
    assert_eq!(o.tokens(1), outputs(1, 4));
    assert_eq!(o.tokens(2), outputs(2, 4));
    assert_eq!(o.finish(2), Some(FinishReason::Length));
    let stats = o.stats();
    assert!(stats.iter().map(|s| s.preemptions).sum::<usize>() >= 1);
    // 2 被抢占后从复用的对齐前缀 4 开始，回放 prompt 尾部与已确认输出。
    let resumed = o
        .batches()
        .into_iter()
        .flatten()
        .filter(|(id, r, _)| *id == 2 && r.start == 4)
        .count();
    assert_eq!(resumed, 1);
}

#[test]
fn align_tail_checkpoint_is_reused_without_inventing_intermediate_states() {
    let prompt: Vec<TokenId> = (0..22).collect();
    let next_prompt = prompt.clone();
    let o = run(
        Setup {
            state_checkpoint_alignment: Some(4),
            hook: Some(Box::new(move |seq, tx| {
                if seq == 1 {
                    tx.send(submit_with(
                        2,
                        next_prompt.clone(),
                        1,
                        "m",
                        params(&[], None),
                    ))
                    .unwrap();
                }
            })),
            ..Setup::default()
        },
        vec![submit_with(1, prompt.clone(), 1, "m", params(&[], None))],
        2,
    );
    o.result.unwrap();
    assert_eq!(
        o.batches(),
        vec![
            vec![(1, 0..20, false)],
            vec![(1, 20..22, true)],
            vec![(2, 20..22, true)],
        ]
    );
    let cache = o.cache.lock().unwrap();
    assert!(
        cache
            .prefixes
            .contains(&(CacheNamespace("m".into()), prompt[..20].to_vec()))
    );
    assert!(
        !cache
            .prefixes
            .contains(&(CacheNamespace("m".into()), prompt[..16].to_vec()))
    );
    assert!(cache.tables.is_empty());
}

#[test]
fn checkpoint_hint_survives_budget_limited_steps_and_becomes_reusable() {
    let prompt: Vec<TokenId> = (0..20).collect();
    let next_prompt = prompt.clone();
    let o = run(
        Setup {
            state_checkpoint_alignment: Some(4),
            checkpoint_hints: vec![(RequestId(1), 12)],
            budget: Budget {
                total_tokens: 8,
                prefill_tokens: 8,
                ..Setup::default().budget
            },
            hook: Some(Box::new(move |seq, tx| {
                if seq == 2 {
                    tx.send(submit_with(
                        2,
                        next_prompt.clone(),
                        1,
                        "m",
                        params(&[], None),
                    ))
                    .unwrap();
                }
            })),
            ..Setup::default()
        },
        vec![submit_with(1, prompt, 1, "m", params(&[], None))],
        2,
    );
    o.result.unwrap();
    assert_eq!(
        o.batches(),
        vec![
            vec![(1, 0..8, false)],
            vec![(1, 8..12, false)],
            vec![(1, 12..20, true)],
            vec![(2, 12..20, true)],
        ]
    );
    assert_eq!(o.stats()[1].prefill_tokens, 4);
    assert!(o.cache.lock().unwrap().tables.is_empty());
}

#[test]
fn align_preemption_replays_history_and_preserves_output() {
    let o = run(
        Setup {
            capacity: 13,
            state_checkpoint_alignment: Some(4),
            ..Setup::default()
        },
        vec![submit(1, 6, 4), submit(2, 6, 4)],
        2,
    );
    o.result.unwrap();
    assert_eq!(o.tokens(1), outputs(1, 4));
    assert_eq!(o.tokens(2), outputs(2, 4));
    assert!(o.stats().iter().any(|s| s.preemptions > 0));
    assert!(o.cache.lock().unwrap().tables.is_empty());
}

#[test]
fn invalid_checkpoint_hints_fail_before_execution() {
    for hint in [0, 3, 20] {
        let o = run(
            Setup {
                state_checkpoint_alignment: Some(4),
                checkpoint_hints: vec![(RequestId(1), hint)],
                ..Setup::default()
            },
            vec![submit(1, 20, 1)],
            usize::MAX,
        );
        assert!(o.result.is_err());
        assert!(o.batches().is_empty());
        assert!(o.cache.lock().unwrap().tables.is_empty());
    }
}

#[test]
fn invalid_checkpoint_alignment_is_rejected() {
    for align in [0, 3] {
        let o = run(
            Setup {
                state_checkpoint_alignment: Some(align),
                ..Setup::default()
            },
            vec![submit(1, 20, 1)],
            usize::MAX,
        );
        assert!(o.result.is_err());
        assert!(o.batches().is_empty());
    }
}

#[test]
fn unsatisfiable_request_fails_alone() {
    let setup = Setup {
        capacity: 8,
        ..Setup::default()
    };
    let o = run(setup, vec![submit(1, 20, 1), submit(2, 3, 1)], 2);
    o.result.unwrap();
    assert!(matches!(o.finish(1), Some(FinishReason::Failed(_))));
    assert!(o.tokens(1).is_empty());
    assert_eq!(o.tokens(2), outputs(2, 1));
}

#[test]
fn worker_failure_fails_everyone() {
    let setup = Setup {
        fail_wait_at: Some(1),
        ..Setup::default()
    };
    let o = run(setup, vec![submit(1, 4, 5), submit(2, 4, 5)], usize::MAX);
    assert!(o.result.is_err());
    // 第一批的输出已发布；失败批次不发布任何 token。
    assert_eq!(o.tokens(1), outputs(1, 1));
    assert!(matches!(o.finish(1), Some(FinishReason::Failed(_))));
    assert!(matches!(o.finish(2), Some(FinishReason::Failed(_))));
    // 没有批次级回滚：Core 级失败后逐请求 release。
    let releases = &o.cache.lock().unwrap().releases;
    assert!(releases.contains(&RequestId(1)) && releases.contains(&RequestId(2)));
}

#[test]
fn cancel_takes_effect_at_batch_boundary() {
    let setup = Setup {
        hook: Some(Box::new(|seq, tx| {
            if seq == 1 {
                tx.send(SchedulerCommand::Cancel(RequestId(1))).unwrap();
            }
        })),
        ..Setup::default()
    };
    let o = run(setup, vec![submit(1, 4, 100)], 1);
    o.result.unwrap();
    // 第 1 批已在执行，其输出照常发布。
    assert_eq!(o.tokens(1), outputs(1, 2));
    assert_eq!(o.finish(1), Some(FinishReason::Cancelled));
}

#[test]
fn shutdown_finishes_remaining_requests() {
    let setup = Setup {
        hook: Some(Box::new(|seq, tx| {
            if seq == 0 {
                tx.send(SchedulerCommand::Shutdown).unwrap();
            }
        })),
        ..Setup::default()
    };
    let pending = SchedulerCommand::Submit(GenerationRequest {
        request_id: RequestId(2),
        namespace: CacheNamespace("m".into()),
        prompt: PromptInput::Pending,
        max_new_tokens: 1,
        sampling: params(&[], None),
    });
    let o = run(setup, vec![submit(1, 4, 100), pending], 2);
    o.result.unwrap();
    assert_eq!(o.tokens(1), outputs(1, 1));
    assert_eq!(o.finish(1), Some(FinishReason::Shutdown));
    assert_eq!(o.finish(2), Some(FinishReason::Shutdown));
}

#[test]
fn pending_prompt_waits_for_provide_prompt() {
    let pending = SchedulerCommand::Submit(GenerationRequest {
        request_id: RequestId(1),
        namespace: CacheNamespace("m".into()),
        prompt: PromptInput::Pending,
        max_new_tokens: 2,
        sampling: params(&[], None),
    });
    let provide = SchedulerCommand::ProvidePrompt {
        request_id: RequestId(1),
        token_ids: vec![5, 6, 7],
    };
    let o = run(Setup::default(), vec![pending, provide], 1);
    o.result.unwrap();
    assert_eq!(o.batches()[0], vec![(1, 0..3, true)]);
    assert_eq!(o.tokens(1), outputs(1, 2));
}

#[test]
fn invalid_commands_are_rejected() {
    let commands = vec![
        submit(1, 0, 1),
        submit(2, 3, 0),
        submit(3, 3, 1),
        submit(3, 3, 1),
        SchedulerCommand::ProvidePrompt {
            request_id: RequestId(3),
            token_ids: vec![1],
        },
        SchedulerCommand::ProvidePrompt {
            request_id: RequestId(9),
            token_ids: vec![1],
        },
        submit_with(
            4,
            vec![1],
            1,
            "m",
            Arc::new(SamplingParams {
                top_p: 0.0,
                ..(*params(&[], None)).clone()
            }),
        ),
        SchedulerCommand::Cancel(RequestId(42)),
    ];
    let o = run(Setup::default(), commands, 1);
    o.result.unwrap();
    assert_eq!(o.rejected(), 6);
    assert_eq!(o.tokens(3), outputs(3, 1));
}

#[test]
fn logprobs_follow_tokens_when_requested() {
    let o = run(
        Setup::default(),
        vec![submit_with(1, vec![1, 2], 2, "m", params(&[], Some(1)))],
        1,
    );
    o.result.unwrap();
    let with_logprobs = o
        .events
        .iter()
        .filter(
            |e| matches!(e, SchedulerEvent::Token { logprobs: Some(l), .. } if l.top.len() == 1),
        )
        .count();
    assert_eq!(with_logprobs, 2);
}

/// 把 FCFS 的每个选择都改成投机，验证开关关闭时 Worker 只收到 Normal。
struct AlwaysSpeculative(FcfsPolicy);

impl SchedulingPolicy for AlwaysSpeculative {
    fn budget(&mut self) -> Budget {
        self.0.budget()
    }

    fn schedule(&mut self, batch: &mut dyn BatchBuilder) {
        assert_eq!(batch.max_draft_tokens(), 0, "speculation is switched off");
        self.0.schedule(&mut Speculate(batch));
    }
}

/// 转交给 Core 的构造器，只把选择的 decode_mode 改成投机。
struct Speculate<'a>(&'a mut dyn BatchBuilder);

impl BatchBuilder for Speculate<'_> {
    fn has_room(&self) -> bool {
        self.0.has_room()
    }

    fn max_draft_tokens(&self) -> usize {
        self.0.max_draft_tokens()
    }

    fn next_running(&mut self) -> Option<Candidate> {
        self.0.next_running()
    }

    fn next_admission(&mut self) -> Option<Candidate> {
        self.0.next_admission()
    }

    fn schedule(&mut self, selection: WorkSelection) -> ScheduleOutcome {
        self.0.schedule(WorkSelection {
            decode_mode: DecodeMode::Speculative {
                max_draft_tokens: 4,
            },
            ..selection
        })
    }

    fn running_tail(&self) -> Option<RequestId> {
        self.0.running_tail()
    }

    fn preempt(&mut self, request_id: RequestId) -> bool {
        self.0.preempt(request_id)
    }
}

#[test]
fn speculative_selections_run_as_normal_when_switched_off() {
    let setup = Setup {
        policy: Some(|b| Box::new(AlwaysSpeculative(FcfsPolicy::new(b)))),
        ..Setup::default()
    };
    // FakeWorker 断言每个采样项都是 Normal。
    let o = run(setup, vec![submit(1, 3, 3)], 1);
    o.result.unwrap();
    assert_eq!(o.tokens(1), outputs(1, 3));
}

/// 计算上限交给 Core 按剩余预算截短。
fn select(request_id: RequestId) -> WorkSelection {
    WorkSelection {
        request_id,
        max_tokens: usize::MAX,
        decode_mode: DecodeMode::Normal,
    }
}

/// 先准入、再跑 running；`preempt_for_admission` 时为放不下的 admission 请求抢占
/// running 尾部。两个队列的先后与抢占时机都由策略决定，Core 不强制。
struct AdmissionFirst {
    budget: Budget,
    preempt_for_admission: bool,
}

impl SchedulingPolicy for AdmissionFirst {
    fn budget(&mut self) -> Budget {
        self.budget
    }

    fn schedule(&mut self, batch: &mut dyn BatchBuilder) {
        while batch.has_room() {
            let Some(c) = batch.next_admission() else {
                break;
            };
            while batch.schedule(select(c.request_id)) == ScheduleOutcome::NoCapacity {
                let victim = batch.running_tail().filter(|_| self.preempt_for_admission);
                let Some(victim) = victim else {
                    break;
                };
                assert!(batch.preempt(victim));
            }
        }
        // 本步准入的请求已在 running 尾部，next_running 不会再返回它们。
        while batch.has_room() {
            let Some(c) = batch.next_running() else {
                break;
            };
            batch.schedule(select(c.request_id));
        }
    }
}

#[test]
fn policy_may_admit_before_running() {
    let setup = Setup {
        budget: Budget {
            total_tokens: 8,
            prefill_tokens: 8,
            decode_tokens: 8,
            max_requests: 8,
        },
        hook: Some(Box::new(|seq, tx| {
            if seq == 0 {
                tx.send(submit(2, 6, 1)).unwrap();
            }
        })),
        policy: Some(|budget| {
            Box::new(AdmissionFirst {
                budget,
                preempt_for_admission: false,
            })
        }),
        ..Setup::default()
    };
    let o = run(setup, vec![submit(1, 4, 3)], 2);
    o.result.unwrap();
    let b = o.batches();
    assert_eq!(b[0], vec![(1, 0..4, true)]);
    // 2 先准入、用掉 6 个预算，running 的 1 再 decode；FCFS 会先 decode 1。
    assert_eq!(b[1], vec![(2, 0..6, true), (1, 4..5, true)]);
    assert_eq!(o.tokens(1), outputs(1, 3));
    assert_eq!(o.tokens(2), outputs(2, 1));
}

#[test]
fn policy_may_preempt_running_for_admission() {
    let setup = Setup {
        capacity: 9,
        hook: Some(Box::new(|seq, tx| {
            if seq == 0 {
                tx.send(submit(2, 6, 1)).unwrap();
            }
        })),
        policy: Some(|budget| {
            Box::new(AdmissionFirst {
                budget,
                preempt_for_admission: true,
            })
        }),
        ..Setup::default()
    };
    let o = run(setup, vec![submit(1, 4, 5)], 2);
    o.result.unwrap();
    let b = o.batches();
    assert_eq!(b[0], vec![(1, 0..4, true)]);
    // 2 放不下：抢占 running 的 1 腾出容量后准入；FCFS 会让 2 等 1 结束。
    assert_eq!(b[1], vec![(2, 0..6, true)]);
    assert_eq!(o.stats()[1].preemptions, 1);
    // 1 下一步从复用的对齐前缀 4 恢复，输出序列连续。
    assert_eq!(b[2], vec![(1, 4..5, true)]);
    assert_eq!(o.tokens(1), outputs(1, 5));
    assert_eq!(o.tokens(2), outputs(2, 1));
}

/// 第一批正常准入；之后抢占 running 中的请求，并试图在同一步把它重新选入。
struct ReadmitPreempted(Budget);

impl SchedulingPolicy for ReadmitPreempted {
    fn budget(&mut self) -> Budget {
        self.0
    }

    fn schedule(&mut self, batch: &mut dyn BatchBuilder) {
        let Some(c) = batch.next_running() else {
            while let Some(c) = batch.next_admission() {
                batch.schedule(select(c.request_id));
            }
            return;
        };
        assert!(batch.preempt(c.request_id));
        // 被抢占者已在 admission 队首，但本步不会再被取出。
        assert!(batch.next_admission().is_none());
        assert_eq!(
            batch.schedule(select(c.request_id)),
            ScheduleOutcome::Failed
        );
    }
}

#[test]
fn preempted_request_is_not_readmitted_in_the_same_step() {
    let setup = Setup {
        policy: Some(|b| Box::new(ReadmitPreempted(b))),
        ..Setup::default()
    };
    let o = run(setup, vec![submit(1, 4, 3)], usize::MAX);
    let RunResult(Err(e)) = &o.result else {
        panic!("re-selecting a preempted request must fail the run");
    };
    assert!(e.to_string().contains("after preempting it"), "{e}");
    assert_eq!(o.tokens(1), outputs(1, 1));
    assert!(matches!(o.finish(1), Some(FinishReason::Failed(_))));
}

#[test]
fn unimplemented_modes_are_rejected_at_construction() {
    let build = |config| {
        let cache = Arc::new(Mutex::new(CacheState {
            alignment: 1,
            ..CacheState::default()
        }));
        SchedulerCore::new(
            config,
            Box::new(FakeCache(cache)),
            Box::new(FakeWorker {
                state: Arc::default(),
                hook: None,
            }),
            Box::new(FcfsPolicy::new(Setup::default().budget)),
        )
        .map(|_| ())
    };
    assert!(build(SchedulerConfig::default()).is_ok());
    assert!(
        build(SchedulerConfig {
            speculative: true,
            ..SchedulerConfig::default()
        })
        .is_err()
    );
    assert!(
        build(SchedulerConfig {
            max_inflight_batches: NonZeroUsize::new(2).unwrap(),
            ..SchedulerConfig::default()
        })
        .is_err()
    );
}
