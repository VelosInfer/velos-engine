//! The activation arena, sized once from [`StepLimits`].
//!
//! Every step's temporaries (activations, attention plans, the logits, a
//! draw's operands) come from one arena. It is sized when the runner is built, for
//! the largest step the limits allow, and never regrown: a step beyond the limits
//! is refused ([`ModelRunner::check_limits`]), so nothing runs that the arena
//! could not hold, and a recorded graph's addresses never go stale.
//!
//! The size is measured, not computed: the real forward runs in sizing mode (no
//! launches) over a few synthetic steps against a counting arena, and the arena
//! takes the largest need of each region. Eager and graph steps share the arena
//! and so the measurement: a graph step is an eager step's stack and tail over a
//! smaller batch.
//!
//! Every workspace is charged [`WORKSPACE_FACTOR`] times while sizing (see there).
//!
//! The attention plan's scratch is also the exception to "the largest step needs the
//! most": the scheduler splits the KV of a request only when the batch has too few
//! tiles to occupy the device, so the largest batches need *no* float scratch and a
//! handful of small chunks over a long context need the most. It is therefore swept
//! separately, over a grid of batch shapes ([`plan_ceiling`]), and each synthetic step
//! is charged the ceiling in place of its own plan.
//!
//! No single step is the worst in every respect, so there are several:
//!
//! - a **prefill**: one sequence taking the step's whole token budget, over the
//!   longest context (activations, the attention plan of a long ragged query);
//! - a **decode**: as many sequences as the limits allow, one token each over the
//!   longest context (the plan's per-sequence tables, and a draw over every row);
//! - a **mix** of the two: one long chunk and the rest decoding.
//!
//! Each is measured with every sequence drawing and asking for logprobs, as all
//! greedy, all at a temperature (probabilities over the whole vocabulary) and both
//! at once, since the operands of a draw depend on which kinds it holds.

use hal_api::Executor;
use hal_api::error::Result;
use hal_api::ops::attention::{PagedAttnWorkspaceSizes, PagedGraphMode};
use hal_api::tensor::DevicePtr;

use super::{ModelRunner, SamplingParams, SeqStep, SequenceRng, StepBatch, StepLimits, StepRows};
use crate::config::DecoderConfig;
use crate::kv_cache::{KvCacheManager, KvPageTable};
use crate::nn::{KvMeta, ParallelSpec, PrefillPlan};
use crate::tensor_mem::DeviceArena;

/// How many times every workspace is charged while sizing. A workspace is whatever
/// an operator's backend says it needs (a GEMM's, a MoE permute's, a sampler's radix
/// state, the attention scheduler's), computed from a shape by code this crate does
/// not own, and in the scheduler's case from the lengths in a batch as well;
/// reserving twice makes a wrong reading of any of them cost memory, not a crash.
/// Activations and staging are shape times dtype and are counted exactly, and so are
/// the matrices a sampling kernel passes between its stages, which the HAL takes as
/// tensor operands. All workspaces are requested
/// through [`Frame::workspace`](crate::tensor_mem::Frame::workspace), which is where
/// the factor is applied, so an operator added later is covered without a word here.
pub(super) const WORKSPACE_FACTOR: usize = 2;

/// Added to the plan's int scratch ceiling: its largest value is under 100 KiB.
const INT_MARGIN: usize = 1 << 20;

/// The samplers a synthetic step's sequences use: all greedy, all tempered, or one
/// greedy among tempered ones.
#[derive(Clone, Copy)]
pub(super) enum SamplerMix {
    Greedy,
    Tempered,
    Mixed,
}

impl SamplerMix {
    /// The mixes of `n` sampled sequences that differ in what they allocate.
    pub(super) fn of(n: usize) -> &'static [SamplerMix] {
        match n {
            0 | 1 => &[SamplerMix::Greedy, SamplerMix::Tempered],
            _ => &[SamplerMix::Greedy, SamplerMix::Tempered, SamplerMix::Mixed],
        }
    }

    /// The parameters of `n` sampled sequences: all asking for logprobs, and the
    /// tempered ones disagreeing on every knob so that their per-row operands are
    /// staged too.
    pub(super) fn params(self, n: usize) -> Vec<SamplingParams> {
        let greedy = SamplingParams { logprobs: Some(1), ..SamplingParams::greedy() };
        let tempered = |i: usize| SamplingParams {
            temperature: 0.5 + 0.5 * (i % 2) as f32,
            top_k: 20 * (i % 2) as u32,
            top_p: 0.9 + 0.1 * (i % 2) as f32,
            rng: Some(SequenceRng { seed: i as u64, output_index: 0 }),
            logprobs: Some(1),
        };
        match self {
            Self::Greedy => vec![greedy; n],
            Self::Tempered => (0..n).map(tempered).collect(),
            Self::Mixed => (0..n).map(|i| if i == 0 { greedy } else { tempered(i) }).collect(),
        }
    }
}

/// The scratch the attention plan asks for a batch whose request `i` adds `qo[i]`
/// tokens to `kv[i]` held in all: host arithmetic, no launch. With `graph`, the
/// scratch a graph-stable plan reserves, which depends on the batch's shape alone.
fn plan_sizes(exec: &Executor, decoder: &DecoderConfig, spec: ParallelSpec, qo: &[usize], kv: &[usize], graph: bool) -> Result<PagedAttnWorkspaceSizes> {
    let ps = decoder.page_size as usize;
    let (mut qo_indptr, mut page_indptr, mut last) = (vec![0i32], vec![0i32], Vec::with_capacity(kv.len()));
    for (&q, &k) in qo.iter().zip(kv) {
        qo_indptr.push(qo_indptr[qo_indptr.len() - 1] + q as i32);
        page_indptr.push(page_indptr[page_indptr.len() - 1] + k.div_ceil(ps) as i32);
        last.push(((k.max(1) - 1) % ps + 1) as i32);
    }
    let rows = qo_indptr[qo_indptr.len() - 1] as usize;
    let nowhere = DevicePtr { base: 0, byte_offset: 0 };
    let meta = KvMeta::from_parts((qo_indptr, page_indptr, last), [nowhere; 4], ps as u32);
    let ragged = meta.ragged();
    let mode = graph.then_some(PagedGraphMode { uniform_q_len: 0 });
    let shape = PrefillPlan::shape_for(decoder, spec, &ragged, rows, mode);
    exec.prepare_paged_prefill_workspace_size(&shape, &ragged)
}

fn larger(a: PagedAttnWorkspaceSizes, b: PagedAttnWorkspaceSizes) -> PagedAttnWorkspaceSizes {
    PagedAttnWorkspaceSizes {
        device_int_bytes: a.device_int_bytes.max(b.device_int_bytes),
        device_float_bytes: a.device_float_bytes.max(b.device_float_bytes),
        host_int_bytes: a.host_int_bytes.max(b.host_int_bytes),
    }
}

/// The most plan scratch any batch within `limits` can need, found by sweeping
/// batch shapes: `s` requests each adding `q` tokens to a context at its longest
/// (the context is what makes a split worthwhile), and one long chunk among
/// single-token decodes. The float scratch peaks where the batch has barely too few
/// tiles to fill the device, so the sweep takes `s` and `q` in steps fine enough
/// to land there; it costs a few hundred host-side size calls, once.
pub(super) fn plan_ceiling(exec: &Executor, decoder: &DecoderConfig, spec: ParallelSpec, limits: StepLimits) -> Result<PagedAttnWorkspaceSizes> {
    let held = limits.max_context.max(1);
    let rows = limits.max_tokens.max(1);
    let max_seqs = limits.max_seqs.clamp(1, rows);
    let mut seqs: Vec<usize> = std::iter::successors(Some(1usize), |&n| n.checked_mul(2)).take_while(|&n| n < max_seqs).collect();
    seqs.push(max_seqs);
    let steps = [1usize, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024, 2048, 4096, 8192];
    let mut ceiling = PagedAttnWorkspaceSizes { device_int_bytes: 0, device_float_bytes: 0, host_int_bytes: 0 };
    for &s in &seqs {
        let per_seq = (rows / s).clamp(1, held);
        let widths = steps.iter().copied().filter(|&q| q <= per_seq).chain([per_seq]);
        for q in widths {
            ceiling = larger(ceiling, plan_sizes(exec, decoder, spec, &vec![q; s], &vec![held; s], false)?);
            if s > 1 {
                let mut qo = vec![1; s];
                qo[0] = q.min(rows - (s - 1)).min(held);
                ceiling = larger(ceiling, plan_sizes(exec, decoder, spec, &qo, &vec![held; s], false)?);
            }
        }
    }
    // The sweep reaches the float scratch's peak only to within the granularity of
    // its shapes. The peak itself is a function of the device and the heads alone: a
    // plan that splits has at most as many work items as the device has CTA slots,
    // each holding a tile of at most 64 rows (this head size). A graph-stable plan of
    // a small batch reserves exactly that, so it is the bound.
    for rows in [32usize, 64, 128] {
        ceiling = larger(ceiling, plan_sizes(exec, decoder, spec, &[rows], &[held.max(rows)], true)?);
    }
    // The int arrays are kilobytes and grow with the number of work items, which
    // the sweep reaches only roughly; they get a margin instead of a bound.
    ceiling.device_int_bytes += INT_MARGIN;
    ceiling.host_int_bytes += INT_MARGIN;
    Ok(ceiling)
}

impl<'w> ModelRunner<'w> {
    /// A counting arena for sizing: it charges every workspace [`WORKSPACE_FACTOR`]
    /// times over.
    pub(super) fn sizing_arena(&self) -> DeviceArena {
        DeviceArena::counting_with_workspace_factor(self.ctx.device(), self.ctx.allocator().preferred_alignment(), WORKSPACE_FACTOR)
    }

    /// Measures the largest step `self.limits` allows, eager and (with graphs) in
    /// graph mode, and allocates the arena for it. `kv` only supplies the shape of
    /// a page table. A graph step that cannot be measured turns graphs off.
    pub(super) fn size_arena(&mut self, kv: &KvCacheManager) -> Result<()> {
        self.exec.set_sizing(true);
        let eager = self.worst_step(kv);
        let graph = self.size_graph();
        self.exec.set_sizing(false);
        let (mut bytes, mut pinned) = eager?;
        match graph {
            Ok((b, p)) => (bytes, pinned) = (bytes.max(b), pinned.max(p)),
            Err(e) => {
                tracing::warn!(error = %e, "could not size the decode graph step; decode runs eagerly");
                if let Some(g) = self.graphs.as_mut() {
                    g.turn_off();
                }
            }
        }
        self.arena = Some(DeviceArena::with_pinned(self.ctx.clone(), bytes, pinned)?);
        Ok(())
    }

    /// The device and pinned bytes the largest eager step needs; the executor is in
    /// sizing mode.
    fn worst_step(&self, kv: &KvCacheManager) -> Result<(usize, usize)> {
        let l = self.limits;
        let held = l.max_context.max(1);
        let rows = l.max_tokens.max(1);
        // `(held, new)` of each sequence. A step cannot have more sequences than
        // token rows, nor a chunk longer than its context.
        let seqs = l.max_seqs.clamp(1, rows);
        let mut shapes: Vec<Vec<(usize, usize)>> = vec![vec![(held, rows.min(held))], vec![(held, 1); seqs]];
        if seqs > 1 {
            let mut mix = vec![(held, 1); seqs];
            mix[0].1 = (rows - (seqs - 1)).clamp(1, held);
            shapes.push(mix);
            // Every sequence on a long chunk, the rows shared out evenly: the most
            // token rows a step can have, all of them (as far as the contexts allow).
            let chunk = |i: usize| (rows / seqs + usize::from(i < rows % seqs)).clamp(1, held);
            shapes.push((0..seqs).map(|i| (held, chunk(i))).collect());
        }

        let ceiling = plan_ceiling(&self.exec, &self.decoder, self.spec, l)?;
        let (mut bytes, mut pinned) = (0, 0);
        for shape in &shapes {
            // A single long chunk draws once, at its end; a step of many sequences
            // draws once for each.
            let mixes: &[SamplerMix] = if shape.len() == 1 { &[SamplerMix::Tempered] } else { SamplerMix::of(shape.len()) };
            for &mix in mixes {
                let (b, p) = self.measure(kv, shape, mix, ceiling)?;
                bytes = bytes.max(b);
                pinned = pinned.max(p);
            }
        }
        Ok((bytes, pinned))
    }

    /// What one synthetic step of `shape` needs, every sequence sampling as `mix`
    /// says, with its attention plan scratch replaced by the ceiling no batch
    /// exceeds.
    fn measure(&self, kv: &KvCacheManager, shape: &[(usize, usize)], mix: SamplerMix, ceiling: PagedAttnWorkspaceSizes) -> Result<(usize, usize)> {
        let tables: Vec<KvPageTable> = shape.iter().map(|&(held, _)| kv.sizing_table(held)).collect();
        let tokens: Vec<Vec<u32>> = shape.iter().map(|&(_, new)| vec![0; new]).collect();
        let params = mix.params(shape.len());
        let seqs: Vec<SeqStep<'_>> = shape
            .iter()
            .enumerate()
            .map(|(i, _)| SeqStep { table: &tables[i], tokens: &tokens[i], sample: params.get(i).copied() })
            .collect();
        let rows = StepRows::build(&StepBatch { seqs: &seqs }, &self.binding)?;
        let counting = self.sizing_arena();
        let frame = counting.frame();
        self.eager_step(&counting, &frame, &rows)?;
        drop(frame);
        let (qo, held): (Vec<usize>, Vec<usize>) = shape.iter().map(|&(held, new)| (new, held)).unzip();
        let own = plan_sizes(&self.exec, &self.decoder, self.spec, &qo, &held, false)?;
        let device = |s: PagedAttnWorkspaceSizes| s.device_int_bytes + s.device_float_bytes;
        // The plan was charged WORKSPACE_FACTOR times its own size, ahead of the layers;
        // charging the ceiling instead grows the peak by the difference. Its two
        // device regions are each rounded up to the arena's alignment, which the
        // measured one already is and the replacement may add to.
        let align = self.ctx.allocator().preferred_alignment();
        Ok((
            counting.high_water() + (WORKSPACE_FACTOR * device(ceiling)).saturating_sub(WORKSPACE_FACTOR * device(own)) + 2 * align,
            counting.pinned_high_water() + (WORKSPACE_FACTOR * ceiling.host_int_bytes).saturating_sub(WORKSPACE_FACTOR * own.host_int_bytes) + align,
        ))
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use hal_api::Registry;

    use super::*;

    /// A small deterministic generator: the tests need variety, not quality.
    struct Rng(u64);

    impl Rng {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 % n as u64) as usize
        }
    }

    fn executor() -> Option<Executor> {
        crate::register();
        let backend = Registry::global().select_best().ok()?;
        if backend.name() != "cuda" {
            return None; // only FlashInfer's scheduler has a scratch that varies
        }
        let ctx = backend.open(*backend.devices().ok()?.first()?).ok()?;
        Some(Executor::new(ctx.clone(), ctx.default_stream().clone()))
    }

    fn decoder(qo_heads: u32, kv_heads: u32) -> DecoderConfig {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny-bf16/config.json");
        let mut d = crate::models::family_from_file(&path).unwrap().config().decoder;
        (d.qo_heads, d.kv_heads, d.head_dim) = (qo_heads, kv_heads, 256);
        d
    }

    /// The reason the plan scratch is swept: the largest batch needs none of the
    /// float scratch (it has tiles enough to fill the device and is not split),
    /// a few short requests over a long context need a good deal.
    #[test]
    fn the_largest_batch_is_not_the_one_with_the_most_plan_scratch() {
        let Some(exec) = executor() else { return };
        let (d, spec) = (decoder(16, 2), ParallelSpec::single());
        let limits = StepLimits { max_tokens: 8192, max_seqs: 256, max_context: 4096 };
        let largest = plan_sizes(&exec, &d, spec, &[4096, 4096], &[4096, 4096], false).unwrap();
        let few_short = plan_sizes(&exec, &d, spec, &[32], &[4096], false).unwrap();
        assert!(few_short.device_float_bytes > largest.device_float_bytes, "{few_short:?} vs {largest:?}");
        let ceiling = plan_ceiling(&exec, &d, spec, limits).unwrap();
        assert!(ceiling.device_float_bytes >= few_short.device_float_bytes);
    }

    /// No batch within the limits, however its lengths are distributed, needs more
    /// scratch than the ceiling the sweep found.
    #[test]
    fn no_batch_within_the_limits_needs_more_plan_scratch_than_the_ceiling() {
        let Some(exec) = executor() else { return };
        let spec = ParallelSpec::single();
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for (qo_heads, kv_heads) in [(16, 2), (32, 4), (8, 8), (24, 3)] {
            let d = decoder(qo_heads, kv_heads);
            for limits in [
                StepLimits { max_tokens: 8192, max_seqs: 1024, max_context: 4096 },
                StepLimits { max_tokens: 2048, max_seqs: 64, max_context: 8192 },
                StepLimits { max_tokens: 512, max_seqs: 8, max_context: 1024 },
            ] {
                let ceiling = plan_ceiling(&exec, &d, spec, limits).unwrap();
                for _ in 0..300 {
                    let seqs = 1 + rng.below(limits.max_seqs.min(limits.max_tokens));
                    let mut left = limits.max_tokens;
                    let (mut qo, mut kv) = (Vec::new(), Vec::new());
                    for i in 0..seqs {
                        // Mostly decodes and short chunks, some long ones.
                        let cap = (left - (seqs - i - 1)).min(limits.max_context);
                        let q = match rng.below(4) {
                            0 => 1,
                            1 => 1 + rng.below(8),
                            2 => 1 + rng.below(96),
                            _ => 1 + rng.below(cap),
                        }
                        .min(cap);
                        left -= q;
                        qo.push(q);
                        kv.push(q + rng.below(limits.max_context - q + 1));
                    }
                    let s = plan_sizes(&exec, &d, spec, &qo, &kv, false).unwrap();
                    assert!(
                        s.device_float_bytes <= ceiling.device_float_bytes
                            && s.device_int_bytes <= ceiling.device_int_bytes
                            && s.host_int_bytes <= ceiling.host_int_bytes,
                        "{qo_heads}/{kv_heads} heads, {limits:?}: {s:?} beyond {ceiling:?} for qo {qo:?} kv {kv:?}"
                    );
                }
            }
        }
    }
}
