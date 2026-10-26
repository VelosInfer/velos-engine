//! 测试用的内存 ContextCacheManager 与确定性 Worker。

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
};

use crate::scheduler::{
    cache::{
        CacheConstraints, CacheReservation, CommitFailure, ContextCacheManager, ContextCoverage,
        LookupError, ReservationMiss, ReserveOutcome,
    },
    types::{CacheNamespace, InterfaceResult, RequestId, TokenContext, TokenId, TokenLogprobs},
    worker::{
        ExecutionBatch, ExecutionReport, InFlight, RequestExecutionResult, WorkerCapabilities,
        WorkerExecutor,
    },
};

/// 第 `output_index` 个输出的确定值，便于检查抢占重算后序列连续。
pub fn token_for(id: RequestId, output_index: usize) -> TokenId {
    id.0 as TokenId * 1000 + output_index as TokenId + 1
}

#[derive(Default)]
pub struct CacheState {
    pub alignment: usize,
    /// 所有请求自有页表 tokens 之和的上限；共享前缀不计容量。
    pub capacity: usize,
    /// request → (页表 tokens, 有效前沿)。
    pub tables: HashMap<RequestId, (usize, usize)>,
    /// 已捕获的对齐前缀。
    pub prefixes: HashSet<(CacheNamespace, Vec<TokenId>)>,
    pub fail_lookup: HashSet<RequestId>,
    pub releases: Vec<RequestId>,
    pub aborts: usize,
    pub commits: usize,
}

impl CacheState {
    fn used(&self) -> usize {
        self.tables.values().map(|(t, _)| t).sum()
    }
}

pub struct FakeCache(pub Arc<Mutex<CacheState>>);

/// reservation payload：本批 (request, start, end)。
struct Reserved(Vec<(RequestId, usize, usize)>);

impl ContextCacheManager for FakeCache {
    fn constraints(&self) -> CacheConstraints {
        CacheConstraints {
            prefill_chunk_alignment: self.0.lock().unwrap().alignment,
        }
    }

    fn lookup(
        &mut self,
        id: RequestId,
        ctx: TokenContext<'_>,
        max: usize,
    ) -> Result<ContextCoverage, LookupError> {
        let s = self.0.lock().unwrap();
        if s.fail_lookup.contains(&id) {
            return Err(LookupError::Request("injected lookup failure".into()));
        }
        if let Some(&(_, ready)) = s.tables.get(&id) {
            return Ok(ContextCoverage {
                ready_tokens: ready,
            });
        }
        let mut n = max - max % s.alignment;
        while n > 0
            && !s
                .prefixes
                .contains(&(ctx.namespace.clone(), ctx.token_ids[..n].to_vec()))
        {
            n -= s.alignment;
        }
        Ok(ContextCoverage { ready_tokens: n })
    }

    fn reserve(&mut self, batch: &ExecutionBatch<'_>) -> InterfaceResult<ReserveOutcome> {
        let mut s = self.0.lock().unwrap();
        let before = s.tables.clone();
        let mut reserved = Vec::new();
        let mut miss = None;
        for item in &batch.items {
            let (id, start, end) = (
                item.request_id,
                item.token_range.start,
                item.token_range.end,
            );
            let key = (
                item.context.namespace.clone(),
                item.context.token_ids[..start].to_vec(),
            );
            let table = match s.tables.get(&id) {
                Some(&(t, _)) => t,
                None if start == 0 || s.prefixes.contains(&key) => start,
                None => usize::MAX,
            };
            if table != start {
                miss = Some((id, ReservationMiss::PrefixChanged));
                break;
            }
            if end > s.capacity {
                miss = Some((id, ReservationMiss::Unsatisfiable));
                break;
            }
            if s.used() - s.tables.get(&id).map_or(0, |e| e.0) + end > s.capacity {
                miss = Some((id, ReservationMiss::NoCapacity));
                break;
            }
            s.tables.insert(id, (end, start));
            reserved.push((id, start, end));
        }
        if let Some((request_id, reason)) = miss {
            // 本假实现恢复 reserve 前的页表（合同也允许清空本批 KV，见 §6.2）。
            s.tables = before;
            return Ok(ReserveOutcome::Unavailable { request_id, reason });
        }
        let contexts: Vec<_> = batch
            .items
            .iter()
            .map(|i| (i.context.namespace.clone(), i.context.token_ids.to_vec()))
            .collect();
        Ok(ReserveOutcome::Ready(Box::new((
            Reserved(reserved),
            contexts,
        ))))
    }

    fn commit(
        &mut self,
        reservation: CacheReservation,
        _report: &ExecutionReport,
    ) -> Result<(), CommitFailure> {
        let (Reserved(items), contexts) = *reservation
            .downcast::<(Reserved, Vec<(CacheNamespace, Vec<TokenId>)>)>()
            .expect("foreign reservation");
        let mut s = self.0.lock().unwrap();
        s.commits += 1;
        let align = s.alignment;
        for ((id, _, end), (ns, tokens)) in items.into_iter().zip(contexts) {
            // Normal：有效前沿推进到 end（采样输出留待下轮计算）。
            s.tables.insert(id, (end, end));
            let mut n = align;
            while n <= end {
                s.prefixes.insert((ns.clone(), tokens[..n].to_vec()));
                n += align;
            }
        }
        Ok(())
    }

    fn abort(&mut self, reservation: CacheReservation) -> InterfaceResult<()> {
        let (Reserved(items), _) = *reservation
            .downcast::<(Reserved, Vec<(CacheNamespace, Vec<TokenId>)>)>()
            .map_err(|_| "foreign reservation")?;
        let mut s = self.0.lock().unwrap();
        s.aborts += 1;
        for (id, _, _) in items {
            s.tables.remove(&id);
        }
        Ok(())
    }

    fn release(&mut self, id: RequestId) -> InterfaceResult<()> {
        let mut s = self.0.lock().unwrap();
        s.tables.remove(&id);
        s.releases.push(id);
        Ok(())
    }
}

/// Worker 记录的一个工作项：(request, token_range, 是否采样)。
pub type Item = (RequestId, std::ops::Range<usize>, bool);

#[derive(Default)]
pub struct WorkerState {
    pub batches: Vec<Vec<Item>>,
    pub fail_wait_at: Option<usize>,
    pub releases: Vec<RequestId>,
}

pub type Hook = Box<dyn FnMut(usize) + Send>;

pub struct FakeWorker {
    pub state: Arc<Mutex<WorkerState>>,
    /// 每次 wait 时以批次序号调用，用于在执行期间发送命令。
    pub hook: Option<Hook>,
}

struct Launched {
    seq: usize,
    report: ExecutionReport,
}

impl WorkerExecutor for FakeWorker {
    fn capabilities(&self) -> WorkerCapabilities {
        WorkerCapabilities {
            max_draft_tokens: 4,
            ..WorkerCapabilities::default()
        }
    }

    fn launch(
        &mut self,
        batch: &ExecutionBatch<'_>,
        _reservation: &CacheReservation,
    ) -> InterfaceResult<InFlight> {
        let mut results = Vec::new();
        let mut items = Vec::new();
        for item in &batch.items {
            assert!(
                item.pending_inputs.is_none(),
                "sync mode has no pending inputs"
            );
            items.push((
                item.request_id,
                item.token_range.clone(),
                item.sample.is_some(),
            ));
            let (accepted_tokens, logprobs) = match &item.sample {
                None => (vec![], vec![]),
                Some(s) => {
                    assert_eq!(s.mode, crate::scheduler::worker::DecodeMode::Normal);
                    let tok = token_for(item.request_id, s.output_index);
                    let lp = s.params.logprobs.map(|k| TokenLogprobs {
                        logprob: -0.5,
                        top: vec![(tok, -0.5)].into_iter().take(k).collect(),
                    });
                    (vec![tok], lp.into_iter().collect())
                }
            };
            results.push(RequestExecutionResult {
                request_id: item.request_id,
                accepted_tokens,
                logprobs,
                verified_tokens: item.token_range.len(),
                discarded: false,
            });
        }
        let mut s = self.state.lock().unwrap();
        s.batches.push(items);
        Ok(Box::new(Launched {
            seq: s.batches.len() - 1,
            report: ExecutionReport { results },
        }))
    }

    fn wait(&mut self, inflight: InFlight) -> InterfaceResult<ExecutionReport> {
        let l = inflight
            .downcast::<Launched>()
            .map_err(|_| "foreign handle")?;
        if let Some(hook) = &mut self.hook {
            hook(l.seq);
        }
        if self.state.lock().unwrap().fail_wait_at == Some(l.seq) {
            return Err("injected device failure".into());
        }
        Ok(l.report)
    }

    fn release(&mut self, id: RequestId) {
        self.state.lock().unwrap().releases.push(id);
    }
}
