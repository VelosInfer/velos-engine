//! The coordinator owns KV, request state and layout transitions. Workers
//! receive only owned step inputs and the identity of a prebuilt target.
use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
use std::time::{Duration, Instant};

use crate::runner::{ModelRunner, PreparedBatch, PreparedSeq, StepError, StepOutput};
use crate::scheduler::FcfsPolicy;
use crate::scheduler::execution::ExecutionBatch;
use crate::scheduler::policy::pd::{DecodeLoad, PlacementPolicy, SplitSpec, TransitionMode};
use crate::scheduler::policy::{Budget, SchedulingPolicy};
use crate::scheduler::types::{InterfaceResult, RequestId};
use crate::target::{Lane, LayoutId, TargetId};

use super::builder::{ChunkPolicy, LaneFilter, Planned};
use super::core_loop::Flow;
use super::execute::{prepare_batch, report};
use super::step::work_item;
use super::{CommandSource, FinishReason, Policies, SchedulerCommand, SchedulerCore, SchedulerEvent, StepStats};

const COMMAND_POLL_INTERVAL: Duration = Duration::from_micros(200);

impl Lane {
    pub(super) fn index(self) -> usize {
        match self {
            Self::Prefill => 0,
            Self::Decode => 1,
            Self::Unified => unreachable!("unified jobs use the synchronous runner"),
        }
    }
}

pub(crate) struct PdPolicies<'a> {
    pub(super) lanes: [Box<dyn SchedulingPolicy + 'a>; 2],
    pub(super) caps: [Budget; 2],
    chunking: [ChunkPolicy; 2],
    splits: &'static [SplitSpec],
    transition: TransitionMode,
}

impl PdPolicies<'_> {
    pub(crate) fn fcfs(splits: &'static [SplitSpec], caps: [Budget; 2]) -> Self {
        Self {
            lanes: caps.map(|b| Box::new(FcfsPolicy::new(b)) as Box<dyn SchedulingPolicy>),
            caps,
            chunking: [ChunkPolicy::PreferWhole, ChunkPolicy::Chunked],
            splits,
            transition: TransitionMode::AllowDecodeTail,
        }
    }

    fn split(&self, load: DecodeLoad) -> InterfaceResult<LayoutId> {
        let spec = self.splits.select_split(load).ok_or_else(|| format!("no PD split matches {load:?}"))?;
        tracing::trace!(?load, split = ?spec.id, "selected mixed layout");
        Ok(LayoutId::Split(spec.id))
    }

    /// Decide whether planning is legal *before* allocating KV. A running
    /// prefill pins its paired decode target until the prefill completes.
    fn route(&self, active: [Option<LayoutId>; 2], p_ready: bool, d_demand: usize) -> InterfaceResult<RoundRoute> {
        use RoundRoute::*;
        Ok(match active {
            [None, None] => ChooseAfterBuild,
            [Some(layout @ LayoutId::Split(_)), None] if d_demand > 0 => Fixed(TargetId { lane: Lane::Decode, layout }),
            [None, Some(old)] if p_ready => {
                let cap = self.caps[Lane::Decode.index()];
                let Some(n) =
                    NonZeroUsize::new(d_demand.min(cap.max_requests).min(cap.total_tokens).min(cap.decode_tokens))
                else {
                    return Ok(Wait);
                };
                let layout = self.split(DecodeLoad::Forecast(n))?;
                if self.transition == TransitionMode::Strict && old != layout {
                    Wait
                } else {
                    Fixed(TargetId { lane: Lane::Prefill, layout })
                }
            }
            _ => Wait,
        })
    }

    /// A failed admission must not strand the other lane on a small split.
    fn bind_targets(&self, route: RoundRoute, decode: usize, prefill: bool) -> InterfaceResult<LayoutId> {
        match route {
            RoundRoute::Fixed(target) => Ok(target.layout),
            RoundRoute::ChooseAfterBuild => match (NonZeroUsize::new(decode), prefill) {
                (Some(n), true) => self.split(DecodeLoad::Planned(n)),
                _ => Ok(LayoutId::Full),
            },
            RoundRoute::Wait => Err("cannot bind a blocked PD lane".into()),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RoundRoute {
    Wait,
    Fixed(TargetId),
    ChooseAfterBuild,
}

pub(crate) struct PdRunners<'a> {
    pub prefill: ModelRunner<'a>,
    pub decode: ModelRunner<'a>,
}

struct DispatchPlan {
    id: u64,
    target: TargetId,
    batch: PreparedBatch,
}

struct Completion {
    id: u64,
    target: TargetId,
    result: Result<StepOutput, StepError>,
    finished: Instant,
}

struct Inflight {
    id: u64,
    target: TargetId,
    plan: Vec<Planned>,
    stats: StepStats,
    started: Instant,
}

struct Dispatch {
    jobs: [Sender<DispatchPlan>; 2],
    done: Receiver<Completion>,
    next_id: u64,
    state_pools: Vec<crate::kv_cache::PoolId>,
    active: [Option<Inflight>; 2],
    inflight: HashSet<RequestId>,
    cancelled: HashSet<RequestId>,
}

fn worker(
    mut execute: impl FnMut(&DispatchPlan) -> Result<StepOutput, StepError>,
    jobs: Receiver<DispatchPlan>,
    done: Sender<Completion>,
) {
    while let Ok(job) = jobs.recv() {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| execute(&job)))
            .unwrap_or_else(|_| Err(StepError::unconfirmed("partitioned worker panicked during execution")));
        let failed = result.is_err();
        let lost = result.as_ref().is_err_and(StepError::device_lost);
        let completion = Completion { id: job.id, target: job.target, result, finished: Instant::now() };
        if lost {
            // Neither arena nor streams can be freed until device completion is known.
            std::mem::forget(execute);
            let _ = done.send(completion);
            return;
        }
        if done.send(completion).is_err() || failed {
            return;
        }
    }
}

impl SchedulerCore<'_> {
    pub(crate) fn run_partitioned(
        &mut self,
        commands: &mut dyn CommandSource,
        events: Sender<SchedulerEvent>,
        runners: PdRunners<'_>,
    ) -> InterfaceResult<()> {
        let PdRunners { mut prefill, mut decode } = runners;
        let state_pools = prefill.request_pools().collect();
        self.run_lanes(
            commands,
            events,
            state_pools,
            move |job| prefill.execute_on(job.target, &job.batch),
            move |job| decode.execute_on(job.target, &job.batch),
        )
    }

    fn run_lanes(
        &mut self,
        commands: &mut dyn CommandSource,
        events: Sender<SchedulerEvent>,
        state_pools: Vec<crate::kv_cache::PoolId>,
        prefill: impl FnMut(&DispatchPlan) -> Result<StepOutput, StepError> + Send,
        decode: impl FnMut(&DispatchPlan) -> Result<StepOutput, StepError> + Send,
    ) -> InterfaceResult<()> {
        let (prefill_tx, prefill_rx) = mpsc::channel();
        let (decode_tx, decode_rx) = mpsc::channel();
        let (done_tx, done) = mpsc::channel();
        let jobs = [prefill_tx, decode_tx];
        let result = std::thread::scope(|scope| {
            let prefill_done = done_tx.clone();
            let prefill_worker = std::thread::Builder::new()
                .name("velos-prefill".into())
                .spawn_scoped(scope, move || worker(prefill, prefill_rx, prefill_done))?;
            let decode_worker = match std::thread::Builder::new()
                .name("velos-decode".into())
                .spawn_scoped(scope, move || worker(decode, decode_rx, done_tx))
            {
                Ok(worker) => worker,
                Err(error) => {
                    drop(jobs);
                    let _ = prefill_worker.join();
                    return Err(error.into());
                }
            };
            let mut dispatch = Dispatch {
                jobs,
                done,
                next_id: 0,
                state_pools,
                active: [None, None],
                inflight: HashSet::new(),
                cancelled: HashSet::new(),
            };
            let result = self.partition_loop(commands, &events, &mut dispatch);
            // Closing the mailboxes drains both submissions before the cache and
            // weight owners can exit, including on a command or event error.
            drop(dispatch.jobs);
            let prefill_ok = prefill_worker.join().is_ok();
            let decode_ok = decode_worker.join().is_ok();
            self.cache.set_inflight(false);
            let uncertain = !prefill_ok
                || !decode_ok
                || dispatch
                    .done
                    .try_iter()
                    .any(|completion| completion.result.as_ref().is_err_and(StepError::device_lost));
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
        let mut empty_rounds = 0;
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
                if dispatch.inflight.is_empty() {
                    empty_rounds += 1;
                    if empty_rounds > 2 * self.state.requests.len() + 16 {
                        return Err("partitioned scheduler exceeded the planning retry limit".into());
                    }
                } else {
                    empty_rounds = 0;
                }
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

    fn dispatch_partition_steps(
        &mut self,
        dispatch: &mut Dispatch,
        events: &Sender<SchedulerEvent>,
    ) -> InterfaceResult<bool> {
        let Policies::Pd(pd) = &self.policies else { return Err("expected PD policies".into()) };
        let active = dispatch.active.each_ref().map(|job| job.as_ref().map(|j| j.target.layout));
        if active.iter().all(Option::is_some) {
            return Ok(false);
        }
        let (mut d_demand, mut p_ready) = (0, !self.state.admission.is_empty());
        for id in &self.state.running {
            if dispatch.cancelled.contains(id) {
                continue;
            }
            // Include live D work in a forecast. Even cancelled work still holds its target.
            match Lane::for_request(&self.state.requests[id]) {
                Lane::Decode => d_demand += 1,
                Lane::Prefill => p_ready = true,
                Lane::Unified => unreachable!(),
            }
        }
        let route = pd.route(active, p_ready, d_demand)?;
        if route == RoundRoute::Wait {
            return Ok(false);
        }
        let chunking = pd.chunking;
        let mut reserved = HashSet::new();
        let mut planned = [None, None];
        let mut progressed = false;
        for (lane, ready) in [(Lane::Decode, d_demand > 0), (Lane::Prefill, p_ready)] {
            if !ready || matches!(route, RoundRoute::Fixed(t) if t.lane != lane) {
                continue;
            }
            let started = Instant::now();
            let mut stats = StepStats::default();
            let filter = LaneFilter {
                lane,
                inflight: &dispatch.inflight,
                reserved: &reserved,
                chunking: chunking[lane.index()],
            };
            let (plan, changed) = self.plan_lane(Some(filter), &mut stats, events)?;
            progressed |= changed;
            if !plan.is_empty() {
                // Only a second builder needs to consult reservations.
                if lane == Lane::Decode && p_ready && route == RoundRoute::ChooseAfterBuild {
                    reserved.extend(plan.iter().map(|p| p.request_id));
                }
                planned[lane.index()] = Some((plan, stats, started));
            }
        }
        let Policies::Pd(pd) = &self.policies else { unreachable!() };
        let decode = planned[Lane::Decode.index()].as_ref().map_or(0, |(p, _, _)| p.len());
        let layout = pd.bind_targets(route, decode, planned[Lane::Prefill.index()].is_some())?;
        // No command or completion can run between binding and submission.
        // A failed send exits through run_lanes, which drains the other worker.
        for lane in [Lane::Decode, Lane::Prefill] {
            let index = lane.index();
            let Some((plan, mut stats, started)) = planned[index].take() else { continue };
            let target = TargetId { lane, layout };
            let batch = self.prepare_partition(&plan, &dispatch.state_pools)?;
            let id = dispatch.next_id;
            dispatch.next_id = id.checked_add(1).ok_or("PD batch id exhausted")?;
            let launched = Instant::now();
            stats.schedule_time = launched - started;
            stats.inflight_at_launch = dispatch.active.iter().flatten().count();
            dispatch.jobs[index]
                .send(DispatchPlan { id, target, batch })
                .map_err(|_| "partitioned worker disconnected before launch")?;
            dispatch.inflight.extend(plan.iter().map(|item| item.request_id));
            self.cache.set_inflight(true);
            tracing::trace!(id, ?target, requests = plan.len(), "dispatched PD step");
            dispatch.active[index] = Some(Inflight { id, target, plan, stats, started: launched });
            progressed = true;
        }
        Ok(progressed)
    }

    fn prepare_partition(
        &mut self,
        plan: &[Planned],
        pools: &[crate::kv_cache::PoolId],
    ) -> InterfaceResult<PreparedBatch> {
        let batch =
            ExecutionBatch { items: plan.iter().map(|p| work_item(&self.state.requests[&p.request_id], p)).collect() };
        let (kv, seqs) = prepare_batch(self.cache.as_mut(), &batch)?;
        let mut clears = Vec::new();
        for seq in &seqs {
            if seq.table.tokens() == seq.tokens.len() {
                for &pool in pools {
                    clears.extend(kv.private_page_slices(pool, seq.table.token_slot(pool, 0)?.page)?);
                }
            }
        }
        let seqs = seqs
            .iter()
            .map(|seq| PreparedSeq { table: seq.table.snapshot(), tokens: seq.tokens.to_vec(), sample: seq.sample })
            .collect();
        Ok(PreparedBatch { seqs, clears })
    }

    fn complete_partition(
        &mut self,
        dispatch: &mut Dispatch,
        completion: Completion,
        events: &Sender<SchedulerEvent>,
        stopping: bool,
    ) -> InterfaceResult<()> {
        if completion.target.lane == Lane::Unified {
            self.cache.poison();
            return Err("unexpected unified completion in PD mode".into());
        }
        let slot = &mut dispatch.active[completion.target.lane.index()];
        if !slot.as_ref().is_some_and(|a| (a.id, a.target) == (completion.id, completion.target)) {
            self.cache.poison();
            return Err("PD completion did not match the active batch and target".into());
        }
        let mut active = slot.take().unwrap();
        let output = completion.result.map_err(|error| {
            if error.device_lost() {
                self.cache.poison();
            }
            error
        })?;
        for item in &active.plan {
            dispatch.inflight.remove(&item.request_id);
        }
        self.cache.set_inflight(!dispatch.inflight.is_empty());
        if stopping {
            return Ok(());
        }
        let batch = ExecutionBatch {
            items: active.plan.iter().map(|p| work_item(&self.state.requests[&p.request_id], p)).collect(),
        };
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

#[cfg(all(test, feature = "backend-cpu"))]
mod tests;
