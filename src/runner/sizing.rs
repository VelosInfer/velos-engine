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
//! The attention plan's scratch is the exception to "the largest step needs the most"
//! (see [`PlanSizes::ceiling`](crate::nn::PlanSizes::ceiling)), so every step, the
//! synthetic ones included, takes the bound the backend gives for any batch within
//! the limits, in place of the size its own batch would ask for.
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

use hal_api::error::Result;

use super::{StepForward, ModelRunner, SamplingParams, SeqStep, SequenceRng, StepRows};
use crate::kv_cache::{KvCacheManager, KvPageTable};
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
        // All recordings on a lane refer to this one allocation. Measure
        // every target before fixing addresses or recording any of them.
        let (mut bytes, mut pinned) = (0, 0);
        for index in 0..self.targets.len() {
            self.current = index;
            let stream = self.target().stream.clone();
            let _binding = stream.enter_context()?;
            self.target().exec.set_sizing(true);
            let eager = self.worst_step(kv);
            let graph = self.size_recordings();
            self.target().exec.set_sizing(false);
            let eager = eager?;
            bytes = bytes.max(eager.0).max(graph.0);
            pinned = pinned.max(eager.1).max(graph.1);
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

        let (mut bytes, mut pinned) = (0, 0);
        for shape in &shapes {
            // A single long chunk draws once, at its end; a step of many sequences
            // draws once for each.
            let mixes: &[SamplerMix] = if shape.len() == 1 { &[SamplerMix::Tempered] } else { SamplerMix::of(shape.len()) };
            for &mix in mixes {
                let (b, p) = self.measure(kv, shape, mix)?;
                bytes = bytes.max(b);
                pinned = pinned.max(p);
            }
        }
        Ok((bytes, pinned))
    }

    /// What one synthetic step of `shape` needs, every sequence sampling as `mix`
    /// says. Its attention plan takes the scratch bound no batch exceeds (see
    /// [`PlanSizes::ceiling`](crate::nn::PlanSizes::ceiling)), as every step does, so no batch is measured with
    /// less than the worst.
    fn measure(&self, kv: &KvCacheManager, shape: &[(usize, usize)], mix: SamplerMix) -> Result<(usize, usize)> {
        let tables: Vec<KvPageTable> = shape.iter().map(|&(held, _)| kv.sizing_table(held)).collect();
        let tokens: Vec<Vec<u32>> = shape.iter().map(|&(_, new)| vec![0; new]).collect();
        let params = mix.params(shape.len());
        let seqs: Vec<SeqStep<'_>> = shape
            .iter()
            .enumerate()
            .map(|(i, _)| SeqStep { table: &tables[i], tokens: &tokens[i], sample: params.get(i).copied() })
            .collect();
        let rows = StepRows::build(&seqs, &self.instance)?;
        let counting = self.sizing_arena();
        let frame = counting.frame();
        let meta = self.instance.prepare_cache_step(&rows.cache, &self.instance.layout(&rows.cache), None)?;
        self.forward_and_sample(
            &counting,
            &frame,
            &rows,
            &StepForward {
                slot: None,
                meta: &meta,
                segment_policy: crate::nn::replay_none,
            },
        )?;
        drop(frame);
        Ok((counting.high_water(), counting.pinned_high_water()))
    }
}
