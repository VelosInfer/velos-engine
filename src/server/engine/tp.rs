//! Keeping the tensor-parallel ranks of one engine in lockstep.
//!
//! Every rank runs a full replica of the engine — its own scheduler, KV cache
//! and model runner on its own device — and the replicas stay identical
//! because they see the same inputs in the same order (as SGLang's TP
//! schedulers do). Rank 0, the leader, owns the real command and event
//! channels; it forwards:
//!
//! - every command poll's result ([`Poll`]), so each follower's scheduler
//!   handles the same commands at the same batch boundaries and builds the same
//!   batches;
//! - every step's report ([`Report`]), so each follower accepts the leader's
//!   tokens even if its own draw were to differ, and the request histories (and
//!   with them prefix keys and stop decisions) cannot drift.
//!
//! The model's collectives run inside each rank's step, so the ranks also
//! meet once per step on the device side. Followers' events are discarded.

use std::sync::mpsc::{Receiver, RecvError, Sender, TryRecvError};
use std::sync::{Condvar, Mutex, MutexGuard};

use hal_api::CommId;

use crate::runner::{StepBatch, StepError, StepOutput, StepRunner};
use crate::scheduler::{CommandSource, SchedulerCommand, SchedulerEvent};

use super::{EngineError, EngineResult};

/// The result of one command poll by the leader's scheduler.
#[derive(Clone, Debug)]
pub(crate) enum Poll {
    Try(Result<SchedulerCommand, TryRecvError>),
    Wait(Result<SchedulerCommand, RecvError>),
}

/// The leader's outcome for one step, as followers receive it.
pub(crate) type Report = Result<StepOutput, StepError>;

/// The leader's command source: the real channel, with every poll's result
/// forwarded to the followers.
pub(crate) struct LeaderSource {
    commands: Receiver<SchedulerCommand>,
    followers: Vec<Sender<Poll>>,
}

impl LeaderSource {
    pub fn new(commands: Receiver<SchedulerCommand>, followers: Vec<Sender<Poll>>) -> Self {
        Self { commands, followers }
    }

    fn forward(&self, poll: Poll) {
        for f in &self.followers {
            // A follower that is gone has already failed; the leader notices
            // at its next collective, not here.
            let _ = f.send(poll.clone());
        }
    }
}

impl CommandSource for LeaderSource {
    fn try_recv(&mut self) -> Result<SchedulerCommand, TryRecvError> {
        let r = self.commands.try_recv();
        self.forward(Poll::Try(r.clone()));
        r
    }

    fn recv(&mut self) -> Result<SchedulerCommand, RecvError> {
        let r = self.commands.recv();
        self.forward(Poll::Wait(r.clone()));
        r
    }
}

/// A follower's command source: replays the leader's polls in order. The
/// leader going away reads as a closed channel, so the follower shuts down.
pub(crate) struct FollowerSource {
    polls: Receiver<Poll>,
    /// The follower scheduler's own events, drained and dropped on every poll
    /// (a poll follows every step, so at most one step's worth is queued).
    events: Receiver<SchedulerEvent>,
}

impl FollowerSource {
    pub fn new(polls: Receiver<Poll>, events: Receiver<SchedulerEvent>) -> Self {
        Self { polls, events }
    }

    fn next(&mut self) -> Option<Poll> {
        while self.events.try_recv().is_ok() {}
        self.polls.recv().ok()
    }
}

impl CommandSource for FollowerSource {
    fn try_recv(&mut self) -> Result<SchedulerCommand, TryRecvError> {
        match self.next() {
            Some(Poll::Try(r)) => r,
            Some(Poll::Wait(_)) => {
                tracing::error!("tp follower polled without blocking where the leader blocked; ranks diverged");
                Err(TryRecvError::Disconnected)
            }
            None => Err(TryRecvError::Disconnected),
        }
    }

    fn recv(&mut self) -> Result<SchedulerCommand, RecvError> {
        match self.next() {
            Some(Poll::Wait(r)) => r,
            Some(Poll::Try(_)) => {
                tracing::error!("tp follower blocked where the leader did not; ranks diverged");
                Err(RecvError)
            }
            None => Err(RecvError),
        }
    }
}

/// How a rank's worker relates to the others.
pub(crate) enum Peers {
    /// Rank 0: sends each step's report to every follower (none at tp=1).
    Leader(Vec<Sender<Report>>),
    /// Rank > 0: takes the leader's report in place of its own.
    Follower(Receiver<Report>),
}

/// A rank's runner, with the step's outcome agreed across the ranks: the leader
/// hands its own to the followers, a follower swaps its own for the leader's. The
/// scheduler above it sees one ordinary [`StepRunner`].
pub(crate) struct TpRunner<R> {
    inner: R,
    peers: Peers,
}

impl<R: StepRunner> TpRunner<R> {
    pub fn new(inner: R, peers: Peers) -> Self {
        Self { inner, peers }
    }
}

impl<R: StepRunner> StepRunner for TpRunner<R> {
    fn execute(&mut self, batch: &StepBatch<'_>) -> Result<StepOutput, StepError> {
        let own = self.inner.execute(batch);
        match &self.peers {
            Peers::Leader(followers) => {
                for f in followers {
                    let _ = f.send(own.clone());
                }
                own
            }
            Peers::Follower(leader) => {
                let leader = leader.recv().map_err(|_| StepError::new("tp leader is gone"))?;
                // This rank's own failure stands: its cache may be unusable.
                let own = own?;
                let leader = leader.map_err(|e| StepError::new(format!("tp leader: {e}")))?;
                if own.sampled != leader.sampled {
                    tracing::warn!(own = ?own.sampled, leader = ?leader.sampled, "tp follower drew other tokens than the leader; using the leader's");
                }
                Ok(leader)
            }
        }
    }
}

/// The bring-up meeting point of an engine's ranks. Each phase ends in
/// [`agree`](Self::agree), so a rank that fails makes every rank stop at the
/// same point instead of leaving the others blocked in a collective. A rank
/// thread that exits without reaching a phase (it panicked) calls
/// [`abort`](Self::abort), which releases the ranks waiting on it.
pub(crate) struct Rendezvous {
    ranks: usize,
    state: Mutex<Meeting>,
    arrived: Condvar,
}

#[derive(Default)]
struct Meeting {
    /// Ranks waiting in the current phase.
    waiting: usize,
    /// Completed phases.
    phase: u64,
    /// The first error a rank reported in the current phase.
    pending: Option<EngineError>,
    /// The failure of the last completed phase. A waiter reads it before the
    /// next phase can complete, since that one needs the waiter to arrive.
    outcome: Option<EngineError>,
    /// The smallest proposal of each value the ranks offered in the current phase,
    /// and of the last completed one ([`Rendezvous::agree_min`]).
    proposed: Option<Vec<usize>>,
    agreed: Option<Vec<usize>>,
    /// A rank thread has exited; no phase can complete any more.
    aborted: bool,
    /// The communicator id rank 0 minted, read by the others after a phase.
    comm_id: Option<CommId>,
}

impl Rendezvous {
    pub fn new(ranks: usize) -> Self {
        Self { ranks, state: Mutex::new(Meeting::default()), arrived: Condvar::new() }
    }

    fn lock(&self) -> MutexGuard<'_, Meeting> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Ends a bring-up phase: waits for every rank, then fails on all of them
    /// if any one failed (with that rank's error).
    pub fn agree<T>(&self, result: EngineResult<T>) -> EngineResult<T> {
        let mut s = self.lock();
        if let Err(e) = &result {
            s.pending.get_or_insert_with(|| e.clone());
        }
        let phase = s.phase;
        if !s.aborted {
            s.waiting += 1;
            if s.waiting == self.ranks {
                s.waiting = 0;
                s.phase += 1;
                s.outcome = s.pending.take();
                self.arrived.notify_all();
            }
            while s.phase == phase && !s.aborted {
                s = self.arrived.wait(s).unwrap_or_else(|p| p.into_inner());
            }
        }
        if s.phase != phase {
            return match &s.outcome {
                Some(e) => Err(e.clone()),
                None => result,
            };
        }
        let exited = EngineError("a tensor-parallel rank exited during bring-up".into());
        Err(s.pending.clone().unwrap_or(exited))
    }

    /// Ends a bring-up phase in which every rank proposes numbers (a size it can
    /// afford): all ranks return the smallest proposal of each, so they go on with
    /// the same value. A rank whose proposal failed fails them all, as in
    /// [`agree`](Self::agree).
    pub fn agree_min(&self, proposal: EngineResult<Vec<usize>>) -> EngineResult<Vec<usize>> {
        let mut s = self.lock();
        match &proposal {
            Err(e) => {
                s.pending.get_or_insert_with(|| e.clone());
            }
            Ok(own) => {
                s.proposed = Some(match s.proposed.take() {
                    Some(m) => m.iter().zip(own).map(|(a, b)| *a.min(b)).collect(),
                    None => own.clone(),
                });
            }
        }
        let phase = s.phase;
        if !s.aborted {
            s.waiting += 1;
            if s.waiting == self.ranks {
                s.waiting = 0;
                s.phase += 1;
                s.outcome = s.pending.take();
                s.agreed = s.proposed.take();
                self.arrived.notify_all();
            }
            while s.phase == phase && !s.aborted {
                s = self.arrived.wait(s).unwrap_or_else(|p| p.into_inner());
            }
        }
        if s.phase != phase {
            return match &s.outcome {
                Some(e) => Err(e.clone()),
                None => Ok(s.agreed.clone().unwrap_or_default()),
            };
        }
        let exited = EngineError("a tensor-parallel rank exited during bring-up".into());
        Err(s.pending.clone().unwrap_or(exited))
    }

    /// Releases every rank waiting in, or later entering, a phase. Harmless
    /// once bring-up is over.
    pub fn abort(&self) {
        self.lock().aborted = true;
        self.arrived.notify_all();
    }

    pub fn set_comm_id(&self, id: CommId) {
        self.lock().comm_id = Some(id);
    }

    pub fn comm_id(&self) -> Option<CommId> {
        self.lock().comm_id
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::mpsc;

    use super::*;
    use crate::scheduler::types::RequestId;

    #[test]
    fn a_follower_replays_the_leaders_polls() {
        let (tx, rx) = mpsc::channel();
        let (poll_tx, poll_rx) = mpsc::channel();
        let (events_tx, events_rx) = mpsc::channel();
        let mut leader = LeaderSource::new(rx, vec![poll_tx]);
        let mut follower = FollowerSource::new(poll_rx, events_rx);

        tx.send(SchedulerCommand::Cancel(RequestId(1))).unwrap();
        assert!(matches!(leader.try_recv(), Ok(SchedulerCommand::Cancel(RequestId(1)))));
        assert_eq!(leader.try_recv().unwrap_err(), TryRecvError::Empty);
        // A command sent after the leader's empty poll is not seen early.
        tx.send(SchedulerCommand::Shutdown).unwrap();
        events_tx.send(SchedulerEvent::Finished { request_id: RequestId(1), reason: crate::scheduler::FinishReason::Cancelled }).unwrap();
        assert!(matches!(follower.try_recv(), Ok(SchedulerCommand::Cancel(RequestId(1)))));
        assert_eq!(follower.try_recv().unwrap_err(), TryRecvError::Empty);
        assert!(follower.events.try_recv().is_err(), "follower events are drained");

        assert!(matches!(leader.recv(), Ok(SchedulerCommand::Shutdown)));
        assert!(matches!(follower.recv(), Ok(SchedulerCommand::Shutdown)));
        drop(leader);
        assert_eq!(follower.try_recv().unwrap_err(), TryRecvError::Disconnected);
    }

    #[test]
    fn a_mismatched_poll_ends_the_follower() {
        let (tx, rx) = mpsc::channel();
        let (poll_tx, poll_rx) = mpsc::channel();
        let (_events_tx, events_rx) = mpsc::channel();
        let mut leader = LeaderSource::new(rx, vec![poll_tx]);
        let mut follower = FollowerSource::new(poll_rx, events_rx);
        tx.send(SchedulerCommand::Shutdown).unwrap();
        leader.recv().unwrap();
        assert_eq!(follower.try_recv().unwrap_err(), TryRecvError::Disconnected);
    }

    #[test]
    fn one_failed_rank_fails_every_rank() {
        let meet = Arc::new(Rendezvous::new(3));
        let outcomes: Vec<_> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..3)
                .map(|rank| {
                    let meet = meet.clone();
                    s.spawn(move || {
                        let first = meet.agree(Ok::<_, EngineError>(rank));
                        let second = meet.agree(if rank == 2 { Err(EngineError("rank 2 broke".into())) } else { Ok(rank) });
                        (first, second)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (rank, (first, second)) in outcomes.into_iter().enumerate() {
            assert_eq!(first, Ok(rank));
            assert_eq!(second, Err(EngineError("rank 2 broke".into())));
        }
    }

    #[test]
    fn ranks_agree_on_the_smallest_proposal() {
        let meet = Arc::new(Rendezvous::new(3));
        let agreed: Vec<_> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..3usize)
                .map(|rank| {
                    let meet = meet.clone();
                    s.spawn(move || meet.agree_min(Ok(vec![100 - rank * 10, 5 + rank * 5])))
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for a in agreed {
            assert_eq!(a, Ok(vec![80, 5]));
        }
    }

    #[test]
    fn an_exited_rank_releases_the_waiting_ones() {
        let meet = Arc::new(Rendezvous::new(2));
        let waiter = {
            let meet = meet.clone();
            std::thread::spawn(move || meet.agree(Ok::<_, EngineError>(())))
        };
        meet.abort();
        assert!(waiter.join().unwrap().is_err());
        assert!(meet.agree(Ok::<_, EngineError>(())).is_err(), "no phase completes after an abort");
    }
}
