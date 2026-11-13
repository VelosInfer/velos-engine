use super::*;
use crate::scheduler::{cache::CacheView, worker::{ExecutionBatch, ExecutionReport, InFlight, WorkerCapabilities, WorkerExecutor}};

struct PostCommitWorker {
    inner: FakeWorker,
    cache: Arc<Mutex<CacheState>>,
    events: Arc<Mutex<mpsc::Receiver<SchedulerEvent>>>,
    observed: Arc<Mutex<Vec<SchedulerEvent>>>,
    commands: Sender<SchedulerCommand>,
    terminal: bool,
    fail: bool,
}

impl WorkerExecutor for PostCommitWorker {
    fn capabilities(&self) -> WorkerCapabilities { self.inner.capabilities() }
    fn launch(&mut self, batch: &ExecutionBatch<'_>, view: &CacheView) -> InterfaceResult<InFlight> {
        self.inner.launch(batch, view)
    }
    fn wait(&mut self, flight: InFlight) -> InterfaceResult<ExecutionReport> { self.inner.wait(flight) }
    fn prepare_drafts(&mut self) -> InterfaceResult<()> {
        let events: Vec<_> = self.events.lock().unwrap().try_iter().collect();
        assert_eq!(events.iter().filter(|e| matches!(e, SchedulerEvent::Token { .. })).count(), 1);
        assert!(!events.iter().any(|e| matches!(e, SchedulerEvent::StepStats(_))));
        assert_eq!(self.inner.state.lock().unwrap().releases.contains(&RequestId(1)), self.terminal);
        assert_eq!(self.cache.lock().unwrap().computed.contains_key(&RequestId(1)), !self.terminal);
        self.observed.lock().unwrap().extend(events);
        self.commands.send(SchedulerCommand::Shutdown).unwrap();
        if self.fail { Err("injected post-commit draft failure".into()) } else { Ok(()) }
    }
    fn release(&mut self, id: RequestId) { self.inner.release(id); }
}

#[test]
fn committed_tokens_precede_drafting_and_survive_draft_failure() {
    for (terminal, fail) in [(true, false), (false, false), (false, true)] {
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let (ev_tx, ev_rx) = mpsc::channel();
        let events = Arc::new(Mutex::new(ev_rx));
        let observed = Arc::new(Mutex::new(Vec::new()));
        let cache = Arc::new(Mutex::new(CacheState { alignment: 4, capacity: 64, ..CacheState::default() }));
        let state = Arc::new(Mutex::new(WorkerState::default()));
        cmd_tx.send(submit(1, 4, if terminal { 1 } else { 3 })).unwrap();
        let worker = PostCommitWorker { inner: FakeWorker { state: state.clone(), hook: None }, cache: cache.clone(),
            events: events.clone(), observed: observed.clone(), commands: cmd_tx, terminal, fail };
        let mut core = SchedulerCore::new(SchedulerConfig::default(), Box::new(FakeCache(cache.clone())),
            Box::new(worker), Box::new(FcfsPolicy::new(Setup::default().budget))).unwrap();
        assert_eq!(core.run(cmd_rx, ev_tx).is_err(), fail);
        let mut all = observed.lock().unwrap();
        all.extend(events.lock().unwrap().try_iter());
        let stats = all.iter().find_map(|e| match e { SchedulerEvent::StepStats(s) => Some(s), _ => None }).unwrap();
        assert!(stats.execute_time >= stats.draft_time);
        assert!(stats.draft_time > Duration::ZERO);
        assert_eq!(all.iter().filter(|e| matches!(e, SchedulerEvent::Token { .. })).count(), 1);
        assert!(all.iter().any(|e| matches!(e, SchedulerEvent::Finished { reason: FinishReason::Failed(_), .. })) == fail);
        assert!(cache.lock().unwrap().tables.is_empty());
        assert_eq!(state.lock().unwrap().releases, [RequestId(1)]);
    }
}
