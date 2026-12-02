//! 测试用的内存 ContextCache 与确定性 StepRunner。

use std::{
    collections::{HashMap, HashSet},
    ops::Range,
    sync::{Arc, Mutex},
};

use crate::kv_cache::{
    AllocateOutcome, CacheConstraints, CacheResult, ContextCache, KvCacheManager, KvPageTable, PrefixHit, Span,
};
use crate::runner::{StepBatch, StepError, StepOutput, StepRunner, TokenLogprobs};
use crate::scheduler::types::{CacheNamespace, RequestId, TokenId};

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
    /// 最近一次 prepare 的各项，与随后交给 runner 的各序列一一对应。
    pub pending: Vec<Span>,
    pub poisoned: bool,
}

pub struct FakeCache {
    manager: KvCacheManager,
    pub state: Arc<Mutex<CacheState>>,
    /// 页表本身（只有 token 数，没有页）；`CacheState::tables` 是同一份的计数。
    tables: HashMap<u64, KvPageTable>,
}

impl FakeCache {
    pub fn new(state: Arc<Mutex<CacheState>>) -> Self {
        Self { state, tables: HashMap::new(), manager: KvCacheManager::new(Vec::new()) }
    }
}

impl ContextCache for FakeCache {
    fn constraints(&self) -> CacheConstraints {
        let s = self.state.lock().unwrap();
        CacheConstraints {
            prefill_chunk_alignment: s.alignment,
            state_checkpoint_alignment: s.state_checkpoint_alignment,
        }
    }

    fn lookup(&mut self, key: u64, namespace: &str, tokens: &[u32], max: usize) -> PrefixHit {
        let id = RequestId(key);
        let s = self.state.lock().unwrap();
        assert!(!s.tables.contains_key(&id), "lookup for {id:?} which has a table");
        let ns = CacheNamespace(namespace.into());
        let mut n = max - max % s.alignment;
        while n > 0 && !s.prefixes.contains(&(ns.clone(), tokens[..n].to_vec())) {
            n -= s.alignment;
        }
        PrefixHit { tokens: n, checkpoint_hint: s.checkpoint_hints.get(&id).copied(), handle: Box::new(n) }
    }

    fn allocate(&mut self, key: u64, hit: Option<PrefixHit>, end: usize) -> CacheResult<AllocateOutcome> {
        let id = RequestId(key);
        let mut s = self.state.lock().unwrap();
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
        let others: usize = s.tables.iter().filter(|(r, _)| **r != id).map(|e| e.1).sum();
        if others + end > s.capacity {
            // 不留下本次采用的前缀。
            return Ok(AllocateOutcome::NoCapacity);
        }
        if table.is_none() {
            s.computed.insert(id, current);
        }
        s.tables.insert(id, end);
        self.tables.insert(key, KvPageTable::detached(end));
        Ok(AllocateOutcome::Ready)
    }

    fn prepare(&mut self, spans: &[Span]) -> CacheResult<()> {
        let mut s = self.state.lock().unwrap();
        for (key, range) in spans {
            let id = RequestId(*key);
            if s.tables.get(&id).copied().unwrap_or(0) < range.end {
                return Err(format!("{id:?}: slots not allocated up to {}", range.end).into());
            }
            let computed = s.computed.get(&id).copied();
            if computed != Some(range.start) {
                return Err(format!("{id:?}: starts at {} but computed {computed:?}", range.start).into());
            }
        }
        s.pending = spans.to_vec();
        Ok(())
    }

    fn manager(&self) -> &KvCacheManager {
        &self.manager
    }

    fn table(&self, key: u64) -> Option<&KvPageTable> {
        self.tables.get(&key)
    }

    fn cache_computed(&mut self, key: u64, namespace: &str, tokens: &[u32], computed: usize) -> CacheResult<()> {
        let id = RequestId(key);
        let mut s = self.state.lock().unwrap();
        s.computed.insert(id, computed);
        if s.checkpoint_hints.get(&id).is_some_and(|&hint| hint <= computed) {
            s.checkpoint_hints.remove(&id);
        }
        let ns = CacheNamespace(namespace.into());
        if let Some(align) = s.state_checkpoint_alignment {
            if computed % align == 0 {
                s.prefixes.insert((ns, tokens[..computed].to_vec()));
            }
            return Ok(());
        }
        let align = s.alignment;
        let mut n = align;
        while n <= computed {
            s.prefixes.insert((ns.clone(), tokens[..n].to_vec()));
            n += align;
        }
        Ok(())
    }

    fn release(&mut self, key: u64) -> CacheResult<()> {
        let id = RequestId(key);
        let mut s = self.state.lock().unwrap();
        s.tables.remove(&id);
        s.computed.remove(&id);
        s.releases.push(id);
        self.tables.remove(&key);
        Ok(())
    }

    fn poison(&mut self) {
        self.state.lock().unwrap().poisoned = true;
    }

    fn poisoned(&self) -> bool {
        self.state.lock().unwrap().poisoned
    }
}

/// Runner 记录的一个工作项：(request, token_range, 是否采样)。
pub type Item = (RequestId, Range<usize>, bool);

#[derive(Default)]
pub struct WorkerState {
    pub batches: Vec<Vec<Item>>,
    pub fail_at: Option<usize>,
}

pub type Hook = Box<dyn FnMut(usize) + Send>;

pub struct FakeRunner {
    pub state: Arc<Mutex<WorkerState>>,
    /// 与 [`FakeCache`] 共享：取回 prepare 记下的各项，知道每个序列是哪个请求。
    pub cache: Arc<Mutex<CacheState>>,
    /// 每次 execute 以批次序号调用，用于在执行期间发送命令。
    pub hook: Option<Hook>,
}

impl StepRunner for FakeRunner {
    fn execute(&mut self, batch: &StepBatch<'_>) -> Result<StepOutput, StepError> {
        let spans = self.cache.lock().unwrap().pending.clone();
        assert_eq!(spans.len(), batch.seqs.len(), "one span per sequence");
        let mut items = Vec::new();
        let mut out = StepOutput { sampled: Vec::new(), logprobs: Vec::new() };
        for ((key, range), seq) in spans.iter().zip(batch.seqs) {
            items.push((RequestId(*key), range.clone(), seq.sample.is_some()));
            assert_eq!(seq.tokens.len(), range.len(), "the runner gets the scheduled tokens");
            match &seq.sample {
                None => {
                    out.sampled.push(None);
                    out.logprobs.push(None);
                }
                Some(s) => {
                    let index = s.rng.expect("the scheduler gives every request its own stream").output_index;
                    let tok = token_for(RequestId(*key), index);
                    out.sampled.push(Some(tok));
                    out.logprobs
                        .push(s.logprobs.map(|k| TokenLogprobs { logprob: -0.5, top: vec![(tok, -0.5)].into_iter().take(k).collect() }));
                }
            }
        }
        let seq = {
            let mut s = self.state.lock().unwrap();
            s.batches.push(items);
            s.batches.len() - 1
        };
        if let Some(hook) = &mut self.hook {
            hook(seq);
        }
        if self.state.lock().unwrap().fail_at == Some(seq) {
            return Err(StepError::new("injected device failure"));
        }
        Ok(out)
    }
}
