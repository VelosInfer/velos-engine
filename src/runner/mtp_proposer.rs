//! Learned Qwen MTP with an independent append-only KV pool.
//! Align shifted (target feature at p, token at p+1) pairs at MTP position p.
use std::{collections::HashMap, sync::Arc};
use hal_api::{DType, backend::DeviceContext};
use crate::kv_cache::{AppendCacheSpec, CacheSpec, KvCacheManager, KvCachePool, KvPageTable, PartSpec, VmmManager, build_layout};
use crate::models::qwen3_5::mtp::MtpModel;
use crate::scheduler::types::{InterfaceResult, RequestId, TokenId};
use super::{ModelRunner, RunnerConfig, SeqStep, StepBatch, SamplingParams, NativeProposer, NativeProposalInput};

struct Entry {
    table: KvPageTable,
    cursor: usize,
    pending: Vec<(usize, Vec<f32>)>,
}

pub struct QwenMtpProposer<'w> {
    runner: ModelRunner<'w>,
    cache: KvCacheManager,
    entries: HashMap<RequestId, Entry>,
    max_draft: usize,
    max_len: usize,
}

impl<'w> QwenMtpProposer<'w> {
    pub fn new(ctx: Arc<dyn DeviceContext>, mtp: MtpModel<'w>, cfg: RunnerConfig,
        max_sequences: usize, max_len: usize, max_draft: usize) -> InterfaceResult<Self> {
        if max_sequences == 0 || max_len == 0 || !(1..=4).contains(&max_draft) {
            return Err("MTP requires nonzero capacity and depth 1..=4".into());
        }
        let d = mtp.config.decoder;
        let kv = PartSpec { shape: vec![cfg.spec.shard(d.kv_heads as usize), d.head_dim as usize], dtype: DType::Bf16 };
        let spec: Arc<dyn CacheSpec> = Arc::new(AppendCacheSpec::new(1, d.page_size as usize, 1, vec![kv.clone(), kv]));
        let pages = max_sequences.checked_mul((max_len + max_draft).div_ceil(d.page_size as usize)).ok_or("MTP capacity overflow")?;
        let bytes = build_layout(spec.layout(), spec.layers(), spec.parts(), spec.units_per_page(), 1).page_bytes();
        let pool = KvCachePool::new(spec, VmmManager::new(ctx.clone(), pages.checked_mul(bytes).ok_or("MTP bytes overflow")?, 1)?, ctx.default_stream().clone())?;
        let cache = KvCacheManager::new(vec![pool]);
        let runner = ModelRunner::new(ctx, mtp.model, &mtp.config, &cache, cfg)?.with_mtp_fusion(mtp.fusion);
        Ok(Self { runner, cache, entries: HashMap::new(), max_draft, max_len })
    }

    fn execute(&mut self, entry: &mut Entry, position: usize, tokens: &[TokenId], features: &[Vec<f32>], sample: bool) -> InterfaceResult<super::StepOutput> {
        if tokens.is_empty() || tokens.len() != features.len() || position != entry.table.tokens() {
            return Err("MTP shifted pair cursor mismatch".into());
        }
        if position + tokens.len() > self.max_len + self.max_draft { return Err("MTP context limit".into()); }
        let hidden: Vec<u8> = features.iter().flatten().flat_map(|v| ((v.to_bits() >> 16) as u16).to_ne_bytes()).collect();
        self.cache.allocate_tokens_page(&mut entry.table, tokens.len())?;
        Ok(self.runner.execute_mtp(&StepBatch { seqs: &[SeqStep {
            table: &entry.table, query_start: position, tokens, sample: sample.then(SamplingParams::greedy),
        }] }, &hidden)?)
    }

    fn run(&mut self, entry: &mut Entry, input: &NativeProposalInput<'_>) -> InterfaceResult<Vec<TokenId>> {
        if input.query_start < entry.cursor {
            return Err("MTP target query precedes committed pair cursor".into());
        }
        for (i, row) in input.committed_rows.iter().enumerate() {
            entry.pending.push((input.query_start + i, row.hidden.clone()));
        }
        // Roll back any unpublished draft tail before replacing it with real
        // shifted target-feature pairs. KV below the cursor stays immutable.
        self.cache.truncate_tokens_page(&mut entry.table, entry.cursor)?;
        let available = entry.pending.iter().take_while(|(p, _)| *p + 1 < input.history.len()).count();
        if available == 0 { return Ok(Vec::new()); }
        if entry.pending[..available].iter().enumerate().any(|(i, (p, _))| *p != entry.cursor + i) {
            return Err("MTP pending target feature gap".into());
        }
        let ids: Vec<_> = entry.pending[..available].iter().map(|(p, _)| input.history[*p+1]).collect();
        let features: Vec<_> = entry.pending[..available].iter().map(|(_, f)| f.clone()).collect();
        let limit = input.max_tokens.min(self.max_draft);
        let out = self.execute(entry, entry.cursor, &ids, &features, limit > 0)?;
        entry.cursor += available;
        entry.pending.drain(..available);
        if limit == 0 { return Ok(Vec::new()); }
        if entry.cursor + 1 != input.history.len() {
            return Err("MTP proposal needs the accepted frontier's unforwarded anchor".into());
        }
        let mut proposal = vec![out.sampled[0].ok_or("MTP missing sampled token")?];
        let mut hidden = out.rows.last().ok_or("MTP missing feature")?.hidden.clone();
        for i in 1..limit {
            let out = self.execute(entry, entry.cursor + i - 1, &[*proposal.last().unwrap()], &[hidden], true)?;
            proposal.push(out.sampled[0].ok_or("MTP missing sampled token")?);
            hidden = out.rows[0].hidden.clone();
        }
        // Scratch tail may be recomputed next round, and is never visible as
        // committed MTP history. The full-attention state is append-only.
        self.cache.truncate_tokens_page(&mut entry.table, entry.cursor)?;
        Ok(proposal)
    }
}

impl NativeProposer for QwenMtpProposer<'_> {
    fn max_draft_tokens(&self) -> usize { self.max_draft }
    fn requires_all_target_logits(&self) -> bool { false }
    fn requires_prompt_replay(&self) -> bool { true }
    fn propose(&mut self, input: NativeProposalInput<'_>) -> InterfaceResult<Vec<TokenId>> {
        let id = input.request_id;
        if input.query_start == 0 { self.release(id); }
        let mut entry = self.entries.remove(&id).unwrap_or_else(|| Entry {
            table: self.cache.new_page_table(), cursor: 0, pending: Vec::new(),
        });
        let result = self.run(&mut entry, &input);
        if result.is_ok() {
            self.entries.insert(id, entry);
        } else {
            self.cache.release_tokens_page(&mut entry.table);
            self.runner.sync()?;
        }
        result
    }
    fn release(&mut self, id: RequestId) {
        if let Some(mut entry) = self.entries.remove(&id) {
            self.cache.release_tokens_page(&mut entry.table);
        }
        let _ = self.runner.sync();
    }
}
