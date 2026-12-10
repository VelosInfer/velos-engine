//! Two independent workers share the scheduler's weights and KV reservations.
//! Only the coordinator owns page tables. A dispatched request keeps all of
//! its pages until the worker has returned from its stream completion check.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

use hal_api::stream::Stream;
use hal_api::tensor::DevicePtr;

use crate::kv_cache::KvPageTable;
use crate::runner::{ModelRunner, SamplingParams, SeqStep, StepError, StepOutput};
use crate::scheduler::execution::ExecutionBatch;
use crate::scheduler::policy::Budget;
use crate::scheduler::types::{InterfaceResult, RequestId, TokenId};

use super::builder::{Lane, LaneFilter, Planned, StepBuilder};
use super::core_loop::Flow;
use super::execute::{prepare_batch, report};
use super::step::work_item;
use super::{CommandSource, FinishReason, SchedulerCommand, SchedulerCore, SchedulerEvent, StepStats};

const COMMAND_POLL_INTERVAL: Duration = Duration::from_micros(200);

impl Lane {
    fn index(self) -> usize {
        match self {
            Self::Prefill => 0,
            Self::Decode => 1,
        }
    }
}

pub(crate) struct PdStreams {
    pub max_decode_batch: usize,
    pub decode_sms: u32,
    pub prefill_sms: u32,
    pub prefill: Arc<dyn Stream>,
    pub decode: Arc<dyn Stream>,
}

pub(crate) struct PdRunners<'a> {
    pub prefill: ModelRunner<'a>,
    pub decode: ModelRunner<'a>,
    pub streams: Vec<PdStreams>,
    pub idle_prefill: Option<Arc<dyn Stream>>,
    pub decode_on_idle_prefill: bool,
    pub prefill_budget: Budget,
    pub decode_budget: Budget,
}

struct Input {
    table: KvPageTable,
    tokens: Vec<TokenId>,
    sample: Option<SamplingParams>,
}

struct Job {
    input: Vec<Input>,
    clears: Vec<(DevicePtr, usize)>,
    stream: Arc<dyn Stream>,
}

struct Completion {
    lane: Lane,
    result: Result<StepOutput, StepError>,
    finished: Instant,
}

struct Inflight {
    plan: Vec<Planned>,
    stats: StepStats,
    started: Instant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Placement {
    FullPrefill,
    DecodeOnPrefill(usize),
    Split(usize),
}

fn worker(
    mut execute: impl FnMut(&Job) -> Result<StepOutput, StepError>,
    lane: Lane,
    jobs: Receiver<Job>,
    done: Sender<Completion>,
) {
    while let Ok(job) = jobs.recv() {
        // A panic could leave kernels or copies in flight. Keep the runner
        // alive and wake the coordinator so it can quarantine the cache.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| execute(&job)))
            .unwrap_or_else(|_| Err(hal_api::KernelError::DeviceLost {
                device: job.stream.device(), detail: "partitioned worker panicked during execution".into(),
            }.into()));
        if result.as_ref().is_err_and(StepError::device_lost) {
            // Neither its arena nor its streams are safe to destroy on this path.
            std::mem::forget(execute);
            let _ = done.send(Completion { lane, result, finished: Instant::now() });
            return;
        }
        let failed = result.is_err();
        if done.send(Completion { lane, result, finished: Instant::now() }).is_err() || failed {
            return;
        }
    }
}

fn run_job(runner: &mut ModelRunner<'_>, job: &Job) -> Result<StepOutput, StepError> {
    runner.use_partition_stream(&job.stream);
    let seqs: Vec<_> = job.input.iter().map(|input| SeqStep {
        table: &input.table, tokens: &input.tokens, sample: input.sample,
    }).collect();
    runner.execute_partitioned(&seqs, &job.clears)
}

impl SchedulerCore<'_> {
    pub(crate) fn run_partitioned(
        &mut self,
        commands: &mut dyn CommandSource,
        events: Sender<SchedulerEvent>,
        runners: PdRunners<'_>,
    ) -> InterfaceResult<()> {
        let PdRunners {
            mut prefill, mut decode, streams, idle_prefill, decode_on_idle_prefill, prefill_budget, decode_budget,
        } = runners;
        let state_pools = prefill.request_pools().collect();
        self.run_lanes(
            commands, events, streams, idle_prefill, decode_on_idle_prefill, [prefill_budget, decode_budget], state_pools,
            move |job| run_job(&mut prefill, job), move |job| run_job(&mut decode, job),
        )
    }

    fn run_lanes(
        &mut self,
        commands: &mut dyn CommandSource,
        events: Sender<SchedulerEvent>,
        streams: Vec<PdStreams>,
        idle_prefill: Option<Arc<dyn Stream>>,
        decode_on_idle_prefill: bool,
        budgets: [Budget; 2],
        state_pools: Vec<crate::kv_cache::PoolId>,
        prefill: impl FnMut(&Job) -> Result<StepOutput, StepError> + Send,
        decode: impl FnMut(&Job) -> Result<StepOutput, StepError> + Send,
    ) -> InterfaceResult<()> {
        let (prefill_tx, prefill_rx) = mpsc::channel();
        let (decode_tx, decode_rx) = mpsc::channel();
        let (done_tx, done) = mpsc::channel();
        let jobs = [prefill_tx, decode_tx];
        let idle_decode_bucket = if decode_on_idle_prefill {
            (0..streams.len()).max_by_key(|&bucket| streams[bucket].prefill_sms)
        } else {
            None
        };
        let result = std::thread::scope(|scope| {
            let prefill_done = done_tx.clone();
            let prefill_worker = std::thread::Builder::new().name("velos-prefill".into())
                .spawn_scoped(scope, move || worker(prefill, Lane::Prefill, prefill_rx, prefill_done))?;
            let decode_worker = match std::thread::Builder::new().name("velos-decode".into())
                .spawn_scoped(scope, move || worker(decode, Lane::Decode, decode_rx, done_tx))
            {
                Ok(worker) => worker,
                Err(error) => {
                    drop(jobs);
                    let _ = prefill_worker.join();
                    return Err(error.into());
                }
            };
            let mut dispatch = Dispatch {
                jobs, done, streams, idle_prefill, idle_decode_bucket, budgets, state_pools,
                active: [None, None], inflight: HashSet::new(), cancelled: HashSet::new(), placement: Placement::Split(0),
            };
            let result = self.partition_loop(commands, &events, &mut dispatch);
            // Closing the mailboxes drains both submissions before the cache and
            // weight owners can exit, including on a command or event error.
            drop(dispatch.jobs);
            let prefill_ok = prefill_worker.join().is_ok();
            let decode_ok = decode_worker.join().is_ok();
            self.cache.set_inflight(false);
            let uncertain = !prefill_ok || !decode_ok || dispatch.done.try_iter().any(|completion| {
                completion.result.as_ref().is_err_and(StepError::device_lost)
            });
            if uncertain {
                self.cache.poison();
                return Err("partitioned worker did not confirm device completion".into());
            }
            result
        });
        match &result {
            Ok(()) => self.shutdown(&events)?,
            Err(e) => self.fail_all(&events, &e.to_string()),
        }
        result
    }

    fn partition_loop(
        &mut self,
        commands: &mut dyn CommandSource,
        events: &Sender<SchedulerEvent>,
        dispatch: &mut Dispatch,
    ) -> InterfaceResult<()> {
        let mut stopping = false;
        loop {
            while !stopping {
                match commands.try_recv() {
                    Ok(SchedulerCommand::Cancel(id)) if dispatch.inflight.contains(&id) => {
                        dispatch.cancelled.insert(id);
                    }
                    Ok(command) => stopping = matches!(self.handle(command, events)?, Flow::Shutdown),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => stopping = true,
                }
            }
            while !dispatch.inflight.is_empty() {
                match dispatch.done.try_recv() {
                    Ok(completion) => self.complete_partition(dispatch, completion, events, stopping)?,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return Err("partitioned workers disconnected".into()),
                }
            }
            if stopping && dispatch.inflight.is_empty() {
                return Ok(());
            }
            if !stopping && self.dispatch_partition_steps(dispatch, events)? {
                continue;
            }
            if !dispatch.inflight.is_empty() {
                match dispatch.done.recv_timeout(COMMAND_POLL_INTERVAL) {
                    Ok(completion) => self.complete_partition(dispatch, completion, events, stopping)?,
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => return Err("partitioned workers disconnected".into()),
                }
            } else if self.state.running.is_empty() && self.state.admission.is_empty() {
                match commands.recv() {
                    Ok(command) => stopping = matches!(self.handle(command, events)?, Flow::Shutdown),
                    Err(_) => stopping = true,
                }
            } else {
                return Err("partitioned scheduler could not advance any request".into());
            }
        }
    }

    fn dispatch_partition_steps(&mut self, dispatch: &mut Dispatch, events: &Sender<SchedulerEvent>) -> InterfaceResult<bool> {
        let (mut decode_ready, mut prefill_ready) = (0, !self.state.admission.is_empty());
        for id in &self.state.running {
            if dispatch.cancelled.contains(id) {
                continue;
            }
            match Lane::for_request(&self.state.requests[id]) {
                Lane::Decode => decode_ready += 1,
                Lane::Prefill => prefill_ready = true,
            }
        }
        let decode_active = dispatch.active[Lane::Decode.index()].is_some();
        let prefill_active = dispatch.active[Lane::Prefill.index()].is_some();
        let desired = if decode_ready == 0 && !decode_active && dispatch.idle_prefill.is_some() {
            Placement::FullPrefill
        } else {
            let bucket = dispatch.streams.iter().position(|streams| decode_ready <= streams.max_decode_batch)
                .unwrap_or(dispatch.streams.len() - 1);
            if let Some(idle) = dispatch.idle_decode_bucket
                && decode_ready > 0 && !prefill_ready && !prefill_active
                && dispatch.streams[idle].prefill_sms > dispatch.streams[bucket].decode_sms
            {
                Placement::DecodeOnPrefill(idle)
            } else {
                Placement::Split(bucket)
            }
        };
        // Both workers must drain before changing layouts or handing a stream
        // to the other worker. While prefill is in flight, only decode can be
        // resubmitted on the current layout. Once it completes, drain the last
        // decode step before switching.
        if desired != dispatch.placement && dispatch.inflight.is_empty() {
            dispatch.placement = desired;
            match desired {
                Placement::FullPrefill => tracing::debug!("selected whole-device prefill"),
                Placement::DecodeOnPrefill(bucket) => tracing::debug!(
                    decode_ready, decode_sms = dispatch.streams[bucket].prefill_sms,
                    "selected idle prefill partition for decode",
                ),
                Placement::Split(bucket) => {
                    let pair = &dispatch.streams[bucket];
                    tracing::debug!(decode_ready, decode_sms = pair.decode_sms, prefill_sms = pair.prefill_sms, "selected Green Context partition");
                }
            }
        }
        if desired != dispatch.placement && !prefill_active {
            return Ok(false);
        }
        let mut progressed = false;
        for lane in [Lane::Decode, Lane::Prefill] {
            let index = lane.index();
            if dispatch.active[index].is_some() {
                continue;
            }
            let stream = match (dispatch.placement, lane) {
                (Placement::FullPrefill, Lane::Decode) => continue,
                (Placement::FullPrefill, Lane::Prefill) => dispatch.idle_prefill.as_ref().expect("whole-device stream configured"),
                (Placement::DecodeOnPrefill(_), Lane::Prefill) => continue,
                (Placement::DecodeOnPrefill(bucket), Lane::Decode) => &dispatch.streams[bucket].prefill,
                (Placement::Split(bucket), Lane::Prefill) => &dispatch.streams[bucket].prefill,
                (Placement::Split(bucket), Lane::Decode) => &dispatch.streams[bucket].decode,
            };
            let started = Instant::now();
            let budget = dispatch.budgets[index];
            let constraints = self.cache.constraints();
            let mut builder = StepBuilder::new(&mut self.state, self.cache.as_mut(), budget, constraints, 0)
                .with_lane(LaneFilter { lane, inflight: &dispatch.inflight, token_budget: budget.total_tokens });
            self.policy.schedule(&mut builder);
            let out = builder.into_outcome();
            if let Some(e) = out.error { return Err(e); }
            progressed |= out.preemptions > 0 || !out.failed.is_empty();
            for (id, reason) in out.failed {
                self.finish(id, FinishReason::Failed(reason), events)?;
            }
            if out.planned.is_empty() { continue; }
            let job = self.partition_job(&out.planned, &dispatch.state_pools, stream.clone())?;
            let stats = StepStats {
                candidates_visited: out.visited,
                lookups: out.lookups,
                preemptions: out.preemptions,
                schedule_time: started.elapsed(),
                inflight_at_launch: dispatch.active.iter().flatten().count(),
                ..Default::default()
            };
            let launched = Instant::now();
            dispatch.jobs[index].send(job).map_err(|_| "partitioned worker disconnected before launch")?;
            dispatch.inflight.extend(out.planned.iter().map(|item| item.request_id));
            self.cache.set_inflight(true);
            dispatch.active[index] = Some(Inflight { plan: out.planned, stats, started: launched });
            progressed = true;
        }
        Ok(progressed)
    }

    fn partition_job(&mut self, plan: &[Planned], pools: &[crate::kv_cache::PoolId], stream: Arc<dyn Stream>) -> InterfaceResult<Job> {
        let batch = ExecutionBatch { items: plan.iter().map(|p| work_item(&self.state.requests[&p.request_id], p)).collect() };
        let (kv, seqs) = prepare_batch(self.cache.as_mut(), &batch)?;
        let mut clears = Vec::new();
        for seq in &seqs {
            if seq.table.tokens() == seq.tokens.len() {
                for &pool in pools {
                    clears.extend(kv.private_page_slices(pool, seq.table.token_slot(pool, 0)?.page)?);
                }
            }
        }
        let input = seqs.iter().map(|seq| Input {
            table: seq.table.snapshot(), tokens: seq.tokens.to_vec(), sample: seq.sample,
        }).collect();
        Ok(Job { input, clears, stream })
    }

    fn complete_partition(
        &mut self, dispatch: &mut Dispatch, completion: Completion, events: &Sender<SchedulerEvent>, stopping: bool,
    ) -> InterfaceResult<()> {
        let mut active = dispatch.active[completion.lane.index()].take().ok_or("completion with no dispatched batch")?;
        let output = completion.result.map_err(|error| {
            if error.device_lost() { self.cache.poison(); }
            error
        })?;
        for item in &active.plan { dispatch.inflight.remove(&item.request_id); }
        self.cache.set_inflight(!dispatch.inflight.is_empty());
        if stopping { return Ok(()); }
        let batch = ExecutionBatch { items: active.plan.iter().map(|p| work_item(&self.state.requests[&p.request_id], p)).collect() };
        let mut report = report(&batch, output)?;
        for item in &active.plan {
            if dispatch.cancelled.remove(&item.request_id) {
                self.finish(item.request_id, FinishReason::Cancelled, events)?;
            }
        }
        active.plan.retain(|item| self.state.requests.contains_key(&item.request_id));
        report.results.retain(|result| self.state.requests.contains_key(&result.request_id));
        active.stats.execute_time = completion.finished.saturating_duration_since(active.started);
        self.commit(&active.plan, report, &mut active.stats, events)
    }
}

struct Dispatch {
    jobs: [Sender<Job>; 2],
    done: Receiver<Completion>,
    streams: Vec<PdStreams>,
    idle_prefill: Option<Arc<dyn Stream>>,
    idle_decode_bucket: Option<usize>,
    budgets: [Budget; 2],
    state_pools: Vec<crate::kv_cache::PoolId>,
    active: [Option<Inflight>; 2],
    inflight: HashSet<RequestId>,
    cancelled: HashSet<RequestId>,
    placement: Placement,
}

#[cfg(all(test, feature = "backend-cpu"))]
mod tests {
    use std::sync::Mutex;

    use hal_api::backend::KernelBackend;

    use super::*;
    use crate::scheduler::FcfsPolicy;
    use crate::scheduler::tests::fakes::{CacheState, FakeCache};
    use crate::scheduler::types::{CacheNamespace, GenerationRequest, PromptInput, SamplingParams};

    fn submit(id: u64, tokens: usize, max_new_tokens: usize) -> SchedulerCommand {
        SchedulerCommand::Submit(GenerationRequest {
            request_id: RequestId(id), namespace: CacheNamespace("test".into()),
            prompt: PromptInput::Ready(vec![id as u32; tokens]), max_new_tokens,
            sampling: Arc::new(SamplingParams {
                temperature: 0.0, top_p: 1.0, seed: id, stop_token_ids: Arc::from([]), logprobs: None,
            }),
        })
    }

    fn output(job: &Job) -> Result<StepOutput, StepError> {
        Ok(StepOutput {
            sampled: job.input.iter().map(|seq| seq.sample.map(|sample| {
                let rng = sample.rng.unwrap();
                rng.seed as u32 * 100 + rng.output_index as u32
            })).collect(),
            logprobs: vec![None; job.input.len()],
        })
    }

    #[test]
    fn decode_borrows_prefill_only_until_new_prefill_is_ready() {
        let backend = hal_api_cpu::CpuBackend;
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        let prefill = ctx.create_stream(hal_api::stream::StreamPriority::Normal).unwrap();
        let decode = ctx.create_stream(hal_api::stream::StreamPriority::Normal).unwrap();
        let streams = vec![PdStreams {
            max_decode_batch: usize::MAX, decode_sms: 8, prefill_sms: 70,
            prefill: prefill.clone(), decode: decode.clone(),
        }];
        let (prefill_tx, prefill_rx) = mpsc::channel();
        let (decode_tx, decode_rx) = mpsc::channel();
        let (_done_tx, done) = mpsc::channel();
        let (events, _received) = mpsc::channel();
        let prefill_budget = Budget { total_tokens: 4, prefill_tokens: 4, decode_tokens: 0, max_requests: 1 };
        let decode_budget = Budget { total_tokens: 2, prefill_tokens: 0, decode_tokens: 2, max_requests: 2 };
        let cache = Arc::new(Mutex::new(CacheState { alignment: 4, capacity: 64, ..Default::default() }));
        let mut core = SchedulerCore::new_partitioned(
            Box::new(FakeCache::new(cache)), Box::new(FcfsPolicy::new(prefill_budget)),
        ).unwrap();
        let mut dispatch = Dispatch {
            jobs: [prefill_tx, decode_tx], done, streams, idle_prefill: None, idle_decode_bucket: Some(0),
            budgets: [prefill_budget, decode_budget], state_pools: Vec::new(), active: [None, None],
            inflight: HashSet::new(), cancelled: HashSet::new(), placement: Placement::Split(0),
        };
        let completion = |lane, job: &Job| Completion { lane, result: output(job), finished: Instant::now() };

        core.handle(submit(1, 8, 5), &events).unwrap();
        for _ in 0..2 {
            assert!(core.dispatch_partition_steps(&mut dispatch, &events).unwrap());
            let job = prefill_rx.try_recv().unwrap();
            assert!(Arc::ptr_eq(&job.stream, &prefill));
            assert!(decode_rx.try_recv().is_err());
            core.complete_partition(&mut dispatch, completion(Lane::Prefill, &job), &events, false).unwrap();
        }
        assert!(core.dispatch_partition_steps(&mut dispatch, &events).unwrap());
        let borrowed = decode_rx.try_recv().unwrap();
        assert!(Arc::ptr_eq(&borrowed.stream, &prefill));
        assert!(prefill_rx.try_recv().is_err());

        core.handle(submit(2, 8, 1), &events).unwrap();
        assert!(!core.dispatch_partition_steps(&mut dispatch, &events).unwrap());
        assert!(prefill_rx.try_recv().is_err());
        core.complete_partition(&mut dispatch, completion(Lane::Decode, &borrowed), &events, false).unwrap();

        for _ in 0..2 {
            assert!(core.dispatch_partition_steps(&mut dispatch, &events).unwrap());
            let next_decode = decode_rx.try_recv().unwrap();
            let next_prefill = prefill_rx.try_recv().unwrap();
            assert!(Arc::ptr_eq(&next_decode.stream, &decode));
            assert!(Arc::ptr_eq(&next_prefill.stream, &prefill));
            core.complete_partition(&mut dispatch, completion(Lane::Decode, &next_decode), &events, false).unwrap();
            core.complete_partition(&mut dispatch, completion(Lane::Prefill, &next_prefill), &events, false).unwrap();
        }
        assert!(core.dispatch_partition_steps(&mut dispatch, &events).unwrap());
        assert!(Arc::ptr_eq(&decode_rx.try_recv().unwrap().stream, &prefill));
        assert!(prefill_rx.try_recv().is_err());
    }

    #[test]
    fn decode_progresses_while_prefill_runs_and_cancel_holds_the_pages() {
        let backend = hal_api_cpu::CpuBackend;
        let ctx = backend.open(backend.devices().unwrap()[0]).unwrap();
        let streams = [8, 16].into_iter().enumerate().map(|(i, decode_sms)| PdStreams {
            max_decode_batch: i, decode_sms, prefill_sms: 32 - decode_sms,
            prefill: ctx.create_stream(hal_api::stream::StreamPriority::Normal).unwrap(),
            decode: ctx.create_stream(hal_api::stream::StreamPriority::Normal).unwrap(),
        }).collect::<Vec<_>>();
        let decode_stream = streams[1].decode.clone();
        let full_stream = ctx.create_stream(hal_api::stream::StreamPriority::Normal).unwrap();
        let idle_prefill = Some(full_stream.clone());
        let split_prefill = streams[1].prefill.clone();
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
                Box::new(FakeCache::new(cache_for_core)), Box::new(FcfsPolicy::new(prefill_budget)),
            ).unwrap();
            core.run_lanes(
                &mut commands, events, streams, idle_prefill, false, [prefill_budget, decode_budget], Vec::new(),
                move |job| {
                    let input = &job.input[0];
                    assert_eq!(input.tokens.len(), if input.tokens[0] == 1 { 8 } else { 12 });
                    if input.tokens[0] == 2 {
                        assert!(Arc::ptr_eq(&job.stream, &split_prefill));
                        entered.send(()).unwrap();
                        blocked.recv_timeout(Duration::from_secs(5)).unwrap();
                    } else {
                        assert!(Arc::ptr_eq(&job.stream, &full_stream));
                    }
                    output(job)
                },
                |job| {
                    assert!(job.input.iter().all(|input| input.tokens.len() == 1 && input.table.tokens() > 8));
                    assert!(Arc::ptr_eq(&job.stream, &decode_stream));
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
}
