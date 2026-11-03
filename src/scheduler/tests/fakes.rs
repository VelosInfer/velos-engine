//! 测试用的内存 ContextCacheManager 与确定性 Worker。

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, Mutex},
};

use crate::scheduler::{
    cache::{AllocateOutcome, CacheConstraints, CacheView, ContextCacheManager, PrefixHit},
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
    pub state_checkpoint_alignment: Option<usize>,
    pub checkpoint_hints: HashMap<RequestId, usize>,
    /// 所有请求页表已分配 token 数之和的上限。
    pub capacity: usize,
    /// request → 页表已分配的 token 数。
    pub tables: HashMap<RequestId, usize>,
    /// request → Cache 观察到的已计算数（采用的前缀，或最近一次 cache_computed），
    /// prepare 时用来核对 Core 给出的起点。
    pub computed: HashMap<RequestId, usize>,
    /// 已登记的对齐前缀。
    pub prefixes: HashSet<(CacheNamespace, Vec<TokenId>)>,
    pub releases: Vec<RequestId>,
}

pub struct FakeCache(pub Arc<Mutex<CacheState>>);

impl ContextCacheManager for FakeCache {
    fn constraints(&self) -> CacheConstraints {
        let s = self.0.lock().unwrap();
        CacheConstraints {
            prefill_chunk_alignment: s.alignment,
            state_checkpoint_alignment: s.state_checkpoint_alignment,
        }
    }

    fn lookup(&mut self, id: RequestId, ctx: TokenContext<'_>, max: usize) -> PrefixHit {
        let s = self.0.lock().unwrap();
        assert!(
            !s.tables.contains_key(&id),
            "lookup for {id:?} which has a table"
        );
        let mut n = max - max % s.alignment;
        while n > 0
            && !s
                .prefixes
                .contains(&(ctx.namespace.clone(), ctx.token_ids[..n].to_vec()))
        {
            n -= s.alignment;
        }
        PrefixHit {
            tokens: n,
            checkpoint_hint: s.checkpoint_hints.get(&id).copied(),
            handle: Box::new(n),
        }
    }

    fn allocate(
        &mut self,
        id: RequestId,
        hit: Option<PrefixHit>,
        end: usize,
    ) -> InterfaceResult<AllocateOutcome> {
        let mut s = self.0.lock().unwrap();
        let table = s.tables.get(&id).copied();
        let current = match (table, hit) {
            (Some(_), Some(_)) => return Err("prefix hit for a request with a table".into()),
            (Some(t), None) => t,
            (None, Some(h)) => *h.handle.downcast::<usize>().map_err(|_| "foreign hit")?,
            (None, None) => 0,
        };
        let end = end.max(current);
        if end > s.capacity {
            return Ok(AllocateOutcome::Unsatisfiable);
        }
        let others: usize = s
            .tables
            .iter()
            .filter(|(r, _)| **r != id)
            .map(|e| e.1)
            .sum();
        if others + end > s.capacity {
            // 不留下本次采用的前缀。
            return Ok(AllocateOutcome::NoCapacity);
        }
        if table.is_none() {
            s.computed.insert(id, current);
        }
        s.tables.insert(id, end);
        Ok(AllocateOutcome::Ready)
    }

    fn prepare(&mut self, batch: &ExecutionBatch<'_>) -> InterfaceResult<CacheView> {
        let s = self.0.lock().unwrap();
        for item in &batch.items {
            let (id, range) = (item.request_id, &item.token_range);
            if s.tables.get(&id).copied().unwrap_or(0) < range.end {
                return Err(format!("{id:?}: slots not allocated up to {}", range.end).into());
            }
            let computed = s.computed.get(&id).copied();
            if computed != Some(range.start) {
                return Err(format!(
                    "{id:?}: starts at {} but computed {computed:?}",
                    range.start
                )
                .into());
            }
        }
        Ok(Box::new(()))
    }

    fn cache_computed(
        &mut self,
        id: RequestId,
        ctx: TokenContext<'_>,
        computed: usize,
    ) -> InterfaceResult<()> {
        let mut s = self.0.lock().unwrap();
        s.computed.insert(id, computed);
        if s.checkpoint_hints
            .get(&id)
            .is_some_and(|&hint| hint <= computed)
        {
            s.checkpoint_hints.remove(&id);
        }
        if let Some(align) = s.state_checkpoint_alignment {
            if computed % align == 0 {
                s.prefixes
                    .insert((ctx.namespace.clone(), ctx.token_ids[..computed].to_vec()));
            }
            return Ok(());
        }
        let align = s.alignment;
        let mut n = align;
        while n <= computed {
            s.prefixes
                .insert((ctx.namespace.clone(), ctx.token_ids[..n].to_vec()));
            n += align;
        }
        Ok(())
    }

    fn release(&mut self, id: RequestId) -> InterfaceResult<()> {
        let mut s = self.0.lock().unwrap();
        s.tables.remove(&id);
        s.computed.remove(&id);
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
        _view: &CacheView,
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
