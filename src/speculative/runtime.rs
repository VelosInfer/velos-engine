use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    rc::Rc,
};

use super::{ProposalInput, Proposer, TargetModel};
use crate::scheduler::{
    cache::{
        AllocateOutcome, CacheConstraints, CacheView, ContextCacheManager, PrefixHit,
    },
    types::{CacheNamespace, InterfaceResult, RequestId, TokenContext, TokenId, TokenLogprobs},
    worker::{
        DecodeMode, DraftTokens, ExecutionBatch, ExecutionReport, InFlight, RequestExecutionResult, RequestVersion,
        SampleRequest, WorkerCapabilities, WorkerExecutor,
    },
};

type CacheReservation = CacheView;
#[derive(Debug)]
pub(super) enum ReservationMiss { PrefixChanged, Unsatisfiable, NoCapacity }
pub(super) enum ReserveOutcome {
    Ready(CacheReservation),
    Unavailable { request_id: RequestId, reason: ReservationMiss },
}
#[cfg(test)]
#[derive(Debug)]
pub(super) struct CommitFailure {
    pub error: crate::scheduler::types::InterfaceError,
    pub reservation: CacheReservation,
}

#[derive(Clone, Debug, Default)]
pub struct RuntimeStats {
    pub commits: usize,
    pub aborts: usize,
    pub target_rows: usize,
    pub proposed_tokens: usize,
    pub selected_drafts: usize,
    pub accepted_drafts: usize,
}

/// Optional observer for numerical validation; state is already committed.
pub struct CommitRecord<'a, S> {
    pub request_id: RequestId,
    pub version: RequestVersion,
    pub query_start: usize,
    pub query_end: usize,
    pub reserved_end: usize,
    pub committed_tokens: &'a [TokenId],
    pub state: &'a S,
}

#[derive(Clone)]
struct Entry<S> {
    namespace: CacheNamespace,
    version: RequestVersion,
    tokens: Vec<TokenId>,
    state: S,
}

struct Slot<S> {
    id: RequestId,
    start: usize,
    end: usize,
    reserved_end: usize,
    sample: bool,
    input_tokens: Vec<TokenId>,
    proposal_id: Option<u64>,
    sampling: Option<SampleRequest>,
    next_draft_budget: usize,
    before: Entry<S>,
    staged: Option<Entry<S>>,
}

struct Pending<S> {
    id: u64,
    slots: Vec<Slot<S>>,
    report: Option<ExecutionReport>,
}

struct Shared<S> {
    capacity: usize,
    next_transaction: u64,
    entries: HashMap<RequestId, Entry<S>>,
    pending: Option<Pending<S>>,
    allocated: HashMap<RequestId, usize>,
    stats: RuntimeStats,
}

type SharedState<S> = Rc<RefCell<Shared<S>>>;
type Observer<S> = Box<dyn for<'a> FnMut(CommitRecord<'a, S>)>;

/// The existing ContextCacheManager owns all state publication.
pub struct TransactionalCache<S> {
    shared: SharedState<S>,
    initial: S,
    observer: Option<Observer<S>>,
}

pub struct TransactionalWorker<M: TargetModel, P> {
    shared: SharedState<M::State>,
    model: M,
    proposer: P,
    proposals: HashMap<RequestId, DraftTokens>,
    outgoing: Vec<DraftTokens>,
    next_proposal: u64,
}

/// Capacity counts target positions, including reserved verification lookahead.
pub fn runtime<M: TargetModel, P: Proposer<M::State>>(
    model: M,
    proposer: P,
    capacity: usize,
) -> (TransactionalCache<M::State>, TransactionalWorker<M, P>) {
    let initial = model.initial_state();
    let shared = Rc::new(RefCell::new(Shared {
        capacity,
        next_transaction: 0,
        entries: HashMap::new(),
        pending: None,
        allocated: HashMap::new(),
        stats: RuntimeStats::default(),
    }));
    let cache = TransactionalCache { shared: shared.clone(), initial, observer: None };
    let worker = TransactionalWorker {
        shared,
        model,
        proposer,
        proposals: HashMap::new(),
        outgoing: Vec::new(),
        next_proposal: 0,
    };
    (cache, worker)
}

impl<S: Clone> TransactionalCache<S> {
    pub fn observe(&mut self, observer: impl for<'a> FnMut(CommitRecord<'a, S>) + 'static) {
        self.observer = Some(Box::new(observer));
    }

    pub fn stats(&self) -> RuntimeStats {
        self.shared.borrow().stats.clone()
    }

    pub fn state(&self, id: RequestId) -> Option<S> {
        self.shared.borrow().entries.get(&id).map(|e| e.state.clone())
    }
}

struct ReservationKey {
    owner: usize,
    transaction: u64,
}
struct Done {
    owner: usize,
    report: ExecutionReport,
}

fn owner<S>(shared: &SharedState<S>) -> usize {
    Rc::as_ptr(shared) as usize
}

impl<S: Clone + 'static> ContextCacheManager for TransactionalCache<S> {
    fn constraints(&self) -> CacheConstraints {
        CacheConstraints { prefill_chunk_alignment: 1, state_checkpoint_alignment: None }
    }

    fn lookup(&mut self, _: RequestId, _: TokenContext<'_>, _: usize) -> PrefixHit {
        PrefixHit { tokens: 0, checkpoint_hint: None, handle: Box::new(()) }
    }

    fn allocate(&mut self, id: RequestId, _: Option<PrefixHit>, end: usize) -> InterfaceResult<AllocateOutcome> {
        let mut s = self.shared.borrow_mut();
        if end > s.capacity { return Ok(AllocateOutcome::Unsatisfiable); }
        let used = s.allocated.iter().filter(|(r, _)| **r != id).map(|(_, n)| *n).sum::<usize>();
        if used + end > s.capacity { return Ok(AllocateOutcome::NoCapacity); }
        s.allocated.insert(id, end);
        Ok(AllocateOutcome::Ready)
    }

    fn prepare(&mut self, batch: &ExecutionBatch<'_>) -> InterfaceResult<CacheView> {
        match self.reserve(batch)? {
            ReserveOutcome::Ready(view) => Ok(view),
            ReserveOutcome::Unavailable { request_id, reason } =>
                Err(format!("prepared allocation for {request_id:?} became invalid: {reason:?}").into()),
        }
    }

    fn cache_computed(&mut self, id: RequestId, ctx: TokenContext<'_>, computed: usize) -> InterfaceResult<()> {
        let mut s = self.shared.borrow_mut();
        let pending = s.pending.as_mut().ok_or("no staged transaction")?;
        let index = pending.slots.iter().position(|slot| slot.id == id).ok_or("no staged request")?;
        let slot = &pending.slots[index];
        let e = slot.staged.as_ref().ok_or("no completed state")?;
        if computed != e.tokens.len() || ctx.token_ids.get(..computed) != Some(e.tokens.as_slice()) {
            return Err("staged state does not match the committed frontier".into());
        }
        let mut slot = pending.slots.remove(index);
        let e = slot.staged.take().expect("validated");
        s.entries.insert(id, e);
        s.allocated.insert(id, computed);
        if let Some(observer) = self.observer.as_mut() {
            let e = &s.entries[&id];
            observer(CommitRecord { request_id: id, version: e.version,
                query_start: slot.start, query_end: slot.end, reserved_end: slot.reserved_end,
                committed_tokens: &e.tokens, state: &e.state });
        }
        if s.pending.as_ref().is_some_and(|p| p.slots.is_empty()) {
            s.pending = None;
            s.stats.commits += 1;
        }
        Ok(())
    }

    fn release(&mut self, id: RequestId) -> InterfaceResult<()> {
        let mut s = self.shared.borrow_mut();
        if s.pending.as_ref().is_some_and(|p| p.slots.iter().any(|slot| slot.id == id)) {
            s.pending = None;
            s.stats.aborts += 1;
        }
        s.entries.remove(&id);
        s.allocated.remove(&id);
        Ok(())
    }
}

impl<S: Clone + 'static> TransactionalCache<S> {
    /// Reference-only transaction seam for direct failure-injection tests.
    pub(super) fn reserve(&mut self, batch: &ExecutionBatch<'_>) -> InterfaceResult<ReserveOutcome> {
        let mut shared = self.shared.borrow_mut();
        if shared.pending.is_some() {
            return Err("a cache transaction is already pending".into());
        }
        if batch.items.is_empty() {
            return Err("empty cache reservation".into());
        }
        let mut seen = HashSet::new();
        let mut used: usize = shared.entries.values().map(|e| e.tokens.len()).sum();
        let mut slots = Vec::new();
        for item in &batch.items {
            if !seen.insert(item.request_id)
                || !item.pending_inputs.is_none()
                || item.token_range.start >= item.token_range.end
                || item.token_range.end > item.context.token_ids.len()
                || item.draft_len() > usize::MAX - item.token_range.end
            {
                return Err("invalid synchronous work item".into());
            }
            let before = shared.entries.get(&item.request_id).cloned().unwrap_or_else(|| Entry {
                namespace: item.context.namespace.clone(),
                version: item.version,
                tokens: Vec::new(),
                state: self.initial.clone(),
            });
            if before.version != item.version
                || before.namespace != *item.context.namespace
                || before.tokens != item.context.token_ids[..item.token_range.start]
            {
                return Ok(ReserveOutcome::Unavailable {
                    request_id: item.request_id,
                    reason: ReservationMiss::PrefixChanged,
                });
            }
            let end = item.reserved_end();
            let reason = if end > shared.capacity {
                Some(ReservationMiss::Unsatisfiable)
            } else {
                used = used
                    .checked_sub(before.tokens.len())
                    .and_then(|n| n.checked_add(end))
                    .ok_or("cache capacity arithmetic overflow")?;
                (used > shared.capacity).then_some(ReservationMiss::NoCapacity)
            };
            if let Some(reason) = reason {
                return Ok(ReserveOutcome::Unavailable { request_id: item.request_id, reason });
            }
            slots.push(Slot {
                id: item.request_id,
                start: item.token_range.start,
                end: item.token_range.end,
                reserved_end: end,
                sample: item.sample.is_some(),
                input_tokens: item.context.token_ids[item.token_range.clone()]
                    .iter()
                    .chain(item.scheduled_draft.map_or(&[][..], |d| d.token_ids))
                    .copied()
                    .collect(),
                proposal_id: item.scheduled_draft.map(|d| d.proposal_id),
                sampling: item.sample.clone(),
                next_draft_budget: item.next_draft_budget,
                before,
                staged: None,
            });
        }
        shared.next_transaction = shared.next_transaction.checked_add(1).ok_or("transaction ID overflow")?;
        let transaction = shared.next_transaction;
        shared.pending = Some(Pending { id: transaction, slots, report: None });
        Ok(ReserveOutcome::Ready(Box::new(ReservationKey { owner: owner(&self.shared), transaction })))
    }

    #[cfg(test)]
    pub(super) fn commit(&mut self, reservation: CacheReservation, report: &ExecutionReport) -> Result<(), CommitFailure> {
        let valid_key = reservation.downcast_ref::<ReservationKey>().is_some_and(|key| {
            key.owner == owner(&self.shared)
                && self.shared.borrow().pending.as_ref().is_some_and(|p| p.id == key.transaction)
        });
        if !valid_key {
            return Err(CommitFailure { error: "foreign or expired reservation".into(), reservation });
        }
        let mut shared = self.shared.borrow_mut();
        let p = shared.pending.as_ref().expect("validated key");
        if p.report.as_ref() != Some(report)
            || p.slots
                .iter()
                .any(|s| s.staged.as_ref().is_none_or(|e| e.tokens.len() < s.start || e.tokens.len() > s.reserved_end))
        {
            return Err(CommitFailure { error: "report or staged state mismatch".into(), reservation });
        }
        // No fallible operation after this boundary; all requests publish together.
        let mut p = shared.pending.take().expect("validated pending transaction");
        for slot in &mut p.slots {
            let e = slot.staged.take().expect("validated state");
            shared.entries.insert(slot.id, e);
        }
        // Observability runs only after every entry has been published.
        // (The single-threaded Rc/RefCell reference implementation is synchronous.)
        for slot in &p.slots {
            if let Some(observer) = self.observer.as_mut() {
                let e = &shared.entries[&slot.id];
                observer(CommitRecord {
                    request_id: slot.id,
                    version: e.version,
                    query_start: slot.start,
                    query_end: slot.end,
                    reserved_end: slot.reserved_end,
                    committed_tokens: &e.tokens,
                    state: &e.state,
                });
            }
        }
        shared.stats.commits += 1;
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn abort(&mut self, reservation: CacheReservation) -> InterfaceResult<()> {
        let key = reservation.downcast::<ReservationKey>().map_err(|_| "foreign reservation")?;
        let mut shared = self.shared.borrow_mut();
        if key.owner != owner(&self.shared) || shared.pending.as_ref().is_none_or(|p| p.id != key.transaction) {
            return Err("foreign or expired reservation".into());
        }
        shared.pending = None;
        shared.stats.aborts += 1;
        Ok(())
    }

}

impl<M: TargetModel, P: Proposer<M::State>> WorkerExecutor for TransactionalWorker<M, P> {
    fn capabilities(&self) -> WorkerCapabilities {
        WorkerCapabilities { max_draft_tokens: self.proposer.max_draft_tokens(), ..WorkerCapabilities::default() }
    }

    fn launch(&mut self, batch: &ExecutionBatch<'_>, reservation: &CacheReservation) -> InterfaceResult<InFlight> {
        let key = reservation.downcast_ref::<ReservationKey>().ok_or("foreign reservation")?;
        if key.owner != owner(&self.shared) {
            return Err("foreign reservation owner".into());
        }
        let mut shared = self.shared.borrow_mut();
        let p = shared.pending.as_ref().filter(|p| p.id == key.transaction).ok_or("expired reservation")?;
        if p.report.is_some() || p.slots.len() != batch.items.len() {
            return Err("reservation already executed or batch changed".into());
        }
        let mut staged = Vec::new();
        let mut results = Vec::new();
        let mut outgoing = Vec::new();
        let mut rows_count = 0;
        let mut selected = 0;
        let mut accepted_drafts = 0;
        for (item, slot) in batch.items.iter().zip(&p.slots) {
            if item.request_id != slot.id
                || item.version != slot.before.version
                || item.token_range != (slot.start..slot.end)
                || item.reserved_end() != slot.reserved_end
                || item.context.namespace != &slot.before.namespace
                || !item.context.token_ids.starts_with(&slot.before.tokens)
                || item.sample.is_some() != slot.sample
                || item.scheduled_draft.map(|d| d.proposal_id) != slot.proposal_id
                || item.sample != slot.sampling
                || item.next_draft_budget != slot.next_draft_budget
                || item.context.token_ids[item.token_range.clone()]
                    .iter()
                    .chain(item.scheduled_draft.map_or(&[][..], |d| d.token_ids))
                    .copied()
                    .ne(slot.input_tokens.iter().copied())
            {
                return Err("batch differs from reserved identity".into());
            }
            let drafts = item.scheduled_draft.map_or(&[][..], |d| d.token_ids);
            if let Some(sample) = &item.sample {
                if sample.params.temperature != 0.0 || sample.remaining_output_tokens == 0 {
                    return Err("V6 reference worker requires greedy sampling".into());
                }
                match sample.mode {
                    DecodeMode::Normal if !drafts.is_empty() => return Err("drafts in Normal mode".into()),
                    DecodeMode::Speculative { max_draft_tokens }
                        if drafts.is_empty()
                            || drafts.len() > max_draft_tokens
                            || drafts.len() > self.proposer.max_draft_tokens()
                            || item.token_range.len() != 1
                            || item.token_range.end != item.context.token_ids.len() =>
                    {
                        return Err("invalid speculative verification range".into());
                    }
                    _ => {}
                }
            } else if !drafts.is_empty() {
                return Err("drafts without sampling".into());
            }
            if let Some(d) = item.scheduled_draft {
                let held = self.proposals.get(&item.request_id).ok_or("missing proposer evidence")?;
                if held.version != item.version
                    || held.anchor_position != item.token_range.start
                    || held.proposal_id != d.proposal_id
                    || !held.token_ids.starts_with(d.token_ids)
                {
                    return Err("stale or modified proposal".into());
                }
            }
            let mut state = slot.before.state.clone();
            let mut rows = Vec::new();
            let mut checkpoints = Vec::new();
            let inputs = item.context.token_ids[item.token_range.clone()].iter().chain(drafts);
            for (offset, &token) in inputs.enumerate() {
                if token as usize >= self.model.vocab_size() {
                    return Err("input outside vocabulary".into());
                }
                let row = self.model.forward(&mut state, token, item.token_range.start + offset)?;
                if row.logits.len() != self.model.vocab_size()
                    || row.logits.is_empty()
                    || row.logits.iter().any(|v| !v.is_finite())
                    || row.hidden.iter().any(|v| !v.is_finite())
                {
                    return Err("target returned invalid logits or features".into());
                }
                rows.push(row);
                checkpoints.push(state.clone());
            }
            rows_count += rows.len();
            selected += drafts.len();
            let mut accepted_tokens = Vec::new();
            let mut logprobs = Vec::new();
            if let Some(sample) = &item.sample {
                let start_row = item.token_range.len() - 1;
                for j in 0..=drafts.len() {
                    let row = &rows[start_row + j];
                    let token = greedy(&row.logits);
                    accepted_tokens.push(token);
                    if let Some(k) = sample.params.logprobs {
                        logprobs.push(target_logprobs(&row.logits, token, k));
                    }
                    if sample.params.stop_token_ids.contains(&token)
                        || accepted_tokens.len() == sample.remaining_output_tokens
                        || j == drafts.len()
                        || token != drafts[j]
                    {
                        break;
                    }
                }
            }
            let retain_rows = if slot.sample { item.token_range.len() + accepted_tokens.len() - 1 } else { rows.len() };
            let state = checkpoints[retain_rows - 1].clone();
            let mut tokens = item.context.token_ids[..item.token_range.end].to_vec();
            let kept_drafts = accepted_tokens.len().saturating_sub(1);
            tokens.extend_from_slice(&accepted_tokens[..kept_drafts]);
            accepted_drafts += kept_drafts;
            let version = RequestVersion {
                incarnation: item.version.incarnation,
                committed_epoch: item.version.committed_epoch.checked_add(1).ok_or("epoch overflow")?,
            };
            if let Some(sample) = &item.sample
                && !sample.params.stop_token_ids.contains(accepted_tokens.last().expect("sampled output"))
            {
                let mut history = tokens.clone();
                history.push(*accepted_tokens.last().expect("sampled output"));
                let max_tokens = item
                    .next_draft_budget
                    .min(self.proposer.max_draft_tokens())
                    .min(sample.remaining_output_tokens.saturating_sub(accepted_tokens.len() + 1));
                if max_tokens > 0 {
                    let proposed = self.proposer.propose(ProposalInput {
                        history: &history,
                        state: &state,
                        target: &rows[retain_rows - 1],
                        max_tokens,
                    })?;
                    if proposed.len() > max_tokens || proposed.iter().any(|&t| t as usize >= self.model.vocab_size()) {
                        return Err("proposer exceeded budget or vocabulary".into());
                    }
                    if !proposed.is_empty() {
                        self.next_proposal = self.next_proposal.checked_add(1).ok_or("proposal ID overflow")?;
                        outgoing.push(DraftTokens {
                            request_id: item.request_id,
                            version,
                            anchor_position: history.len() - 1,
                            proposal_id: self.next_proposal,
                            token_ids: proposed,
                        });
                    }
                }
            }
            staged.push(Entry { namespace: slot.before.namespace.clone(), version, tokens, state });
            results.push(RequestExecutionResult {
                request_id: item.request_id,
                accepted_tokens,
                logprobs,
                verified_tokens: rows.len(),
                discarded: false,
            });
        }
        let report = ExecutionReport { results };
        let p = shared.pending.as_mut().expect("live transaction");
        for (slot, entry) in p.slots.iter_mut().zip(staged) {
            slot.staged = Some(entry);
        }
        p.report = Some(report.clone());
        shared.stats.target_rows += rows_count;
        shared.stats.selected_drafts += selected;
        shared.stats.accepted_drafts += accepted_drafts;
        shared.stats.proposed_tokens += outgoing.iter().map(|d| d.token_ids.len()).sum::<usize>();
        for item in &batch.items {
            self.proposals.remove(&item.request_id);
        }
        for d in &outgoing {
            self.proposals.insert(d.request_id, d.clone());
        }
        self.outgoing = outgoing;
        Ok(Box::new(Done { owner: owner(&self.shared), report }))
    }

    fn wait(&mut self, inflight: InFlight) -> InterfaceResult<ExecutionReport> {
        let done = inflight.downcast::<Done>().map_err(|_| "foreign in-flight handle")?;
        if done.owner != owner(&self.shared) {
            return Err("foreign in-flight owner".into());
        }
        Ok(done.report)
    }

    fn take_draft_token_ids(&mut self) -> Vec<DraftTokens> {
        std::mem::take(&mut self.outgoing)
    }

    fn release(&mut self, id: RequestId) {
        self.proposals.remove(&id);
        self.outgoing.retain(|d| d.request_id != id);
    }
}

fn greedy(logits: &[f32]) -> TokenId {
    let mut best = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as TokenId
}

pub(crate) fn target_logprobs(logits: &[f32], token: TokenId, k: usize) -> TokenLogprobs {
    let max = logits[greedy(logits) as usize];
    // Accumulate in F64 and subtract max before logsumexp, including for
    // the chosen token: a large common offset must not erase log probabilities.
    let log_sum = logits.iter().map(|v| ((*v - max) as f64).exp()).sum::<f64>().ln();
    let k = k.min(logits.len());
    let mut indices: Vec<_> = if k == 0 { Vec::new() } else { (0..logits.len()).collect() };
    let order = |&a: &usize, &b: &usize| logits[b].total_cmp(&logits[a]).then(a.cmp(&b));
    if k < indices.len() {
        indices.select_nth_unstable_by(k, order);
        indices.truncate(k);
    }
    indices.sort_unstable_by(order);
    TokenLogprobs {
        logprob: ((logits[token as usize] - max) as f64 - log_sum) as f32,
        top: indices.into_iter().take(k).map(|i| (i as TokenId, ((logits[i] - max) as f64 - log_sum) as f32)).collect(),
    }
}
