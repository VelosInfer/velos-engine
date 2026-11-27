//! Leaf components: the ones that read checkpoint tensors and split them.
//!
//! A projection `P` is `{P}.weight` `[out, in]` in the checkpoint, plus
//! `{P}.weight_scale_inv` (BF16 block grid) when FP8; resident as `{P}.weight`
//! plus `{P}.weight_scale` (the grid split the same way as the weight, F32,
//! flat, row-major over the blocks). Splitting by rows splits the output
//! features (column-parallel), by columns the input features (row-parallel,
//! partials all-reduced). The scales keep their values: `weight_scale_inv` is
//! the multiplier that dequantizes (`w = q · s`, Hugging Face fine-grained FP8).
//!
//! Unquantized tensors (norms, the embedding table, plain projections) are BF16
//! in the checkpoints loaded here; `load_weights` refuses any other dtype, so `list_weights_meta`
//! — which reads nothing — is always what `load_weights` pushes.
//!
//! `load_weights` checks every source tensor first, then writes this rank's slice
//! straight from the mapped checkpoint ([`Checkpoint::view`]) into the
//! store's buffer ([`WeightStore::store_tensor`]) — one copy, no intermediate tensor,
//! and only the pages of the slice are read from disk.

use std::ops::Range;

use hal_api::dtype::DType;
use hal_api::quant::{PackFormat, QuantGranularity, QuantScheme, QuantizedTensorRef, ScaleLayout};
use hal_api::tensor::TensorRef;

use super::{join, Component};
use crate::nn::Placement;
use crate::config::QuantConfig;
use crate::nn::blocks::Weight;
use crate::tensor_mem::dtype_bytes;
use crate::weights::{Checkpoint, TensorMeta, TensorView, WeightError, WeightLookup, WeightResult, WeightStore};

/// dtype of every unquantized tensor.
const FLOAT: DType = DType::Bf16;

/// A norm weight `[dim]` at `{name}.weight`, whole on every rank.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Norm {
    /// Sub-name under the parent's prefix, e.g. `input_layernorm`.
    pub name: String,
    pub dim: usize,
}

/// How a [`Linear`] is split over the ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// Whole on every rank (e.g. the MoE router).
    Replicated,
    /// Output rows `1/tp` each (q/k/v, gate/up, lm_head).
    Column,
    /// Input columns `1/tp` each (o_proj, down_proj, out_proj).
    Row,
}

/// One dense projection `[out_features, in_features]` at `{name}`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Linear {
    /// Sub-name under the parent's prefix, e.g. `self_attn.o_proj`; the same
    /// in the checkpoint and resident.
    pub name: String,
    pub out_features: usize,
    pub in_features: usize,
    pub split: Split,
    /// `None`: plain float (BF16) in the checkpoint, whatever the model's
    /// quantization — e.g. the router or `in_proj_a/b`.
    pub quant: Option<QuantConfig>,
}

/// A run of output rows `[offset, offset + rows)` of the checkpoint projection
/// at `{name}` (under the parent's prefix).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinearPart {
    pub name: String,
    pub offset: usize,
    pub rows: usize,
}

/// Column-parallel projections fused into one resident projection: each rank
/// takes its share of every part, in order — `[q | k | v]`, `[gate | up]`,
/// or `[q | k | v | z]` where q, k, v are sections of one checkpoint tensor.
///
/// The parts naming one checkpoint tensor must tile it exactly (`[0, rows)`,
/// in order), which is what lets `load_weights` check its shape: a checkpoint whose
/// tensor is larger or smaller than the config implies is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergedLinear {
    /// Resident sub-name of the fused projection, e.g. `self_attn.qkv_proj`
    /// (the checkpoint has only the parts).
    pub name: String,
    pub in_features: usize,
    pub parts: Vec<LinearPart>,
    pub quant: Option<QuantConfig>,
}

/// The token embedding table `[vocab, hidden]` at `{name}.weight`, split by
/// vocabulary rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Embedding {
    /// Sub-name under the parent's prefix, e.g. `embed_tokens`.
    pub name: String,
    pub vocab: usize,
    pub hidden: usize,
}

impl Component for Norm {
    type Weights<'w> = TensorRef<'w>;

    fn check_weights(&self, _at: &Placement) -> WeightResult<()> {
        Ok(())
    }

    fn list_weights_meta(&self, _at: &Placement, dst: &str) -> Vec<TensorMeta> {
        vec![meta(join(dst, &format!("{}.weight", self.name)), FLOAT, vec![self.dim])]
    }

    fn load_weights(&self, ckpt: &Checkpoint, _at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        let name = format!("{}.weight", self.name);
        let v = view(ckpt, &join(src, &name), FLOAT, &[self.dim])?;
        out.store_tensor(meta(join(dst, &name), FLOAT, vec![self.dim]), &mut |d| d.copy_from_slice(v.data))
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<TensorRef<'w>> {
        w.lookup_tensor(&join(dst, &format!("{}.weight", self.name)))
    }
}

impl Component for Linear {
    type Weights<'w> = Weight<'w>;

    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        let (what, n) = match self.split {
            Split::Replicated => return Ok(()),
            Split::Column => ("output rows", self.out_features),
            Split::Row => ("input columns", self.in_features),
        };
        divisible(what, n, at)?;
        aligned(what, 0, n, at, self.quant)
    }

    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        let dst = join(dst, &self.name);
        let (o, i) = self.local(at);
        let mut v = vec![meta(join(&dst, "weight"), weight_dtype(self.quant), vec![o, i])];
        if let Some(n) = self.scale_len(at) {
            v.push(meta(join(&dst, "weight_scale"), DType::F32, vec![n]));
        }
        v
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.check_weights(at)?;
        let s = self.sources(ckpt, src)?;
        let dst = join(dst, &self.name);
        let (lo, li) = self.local(at);
        out.store_tensor(meta(join(&dst, "weight"), weight_dtype(self.quant), vec![lo, li]), &mut |d| {
            self.write_weight(&s, at, d);
        })?;
        if let Some(n) = self.scale_len(at) {
            out.store_tensor(meta(join(&dst, "weight_scale"), DType::F32, vec![n]), &mut |d| {
                self.write_scale(&s, at, d);
            })?;
        }
        Ok(())
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<Weight<'w>> {
        projection(w, &join(dst, &self.name), self.quant)
    }
}

/// A projection's checkpoint tensors, checked and mapped (nothing read yet).
pub(super) struct ProjSources<'c> {
    weight: TensorView<'c>,
    scale: Option<TensorView<'c>>,
}

impl Linear {
    /// This rank's `[out, in]`.
    fn local(&self, at: &Placement) -> (usize, usize) {
        let tp = tp(at);
        match self.split {
            Split::Replicated => (self.out_features, self.in_features),
            Split::Column => (self.out_features / tp, self.in_features),
            Split::Row => (self.out_features, self.in_features / tp),
        }
    }

    /// Elements of this rank's scale grid, `None` if unquantized.
    pub(super) fn scale_len(&self, at: &Placement) -> Option<usize> {
        let (lo, li) = self.local(at);
        block(self.quant).map(|b| lo.div_ceil(b) * li.div_ceil(b))
    }

    /// This rank's rows and columns of the weight (`unit` 1) or of its scale
    /// grid (`unit` the block edge).
    fn slice(&self, at: &Placement, unit: usize) -> (Range<usize>, Range<usize>) {
        let (o, i) = (self.out_features.div_ceil(unit), self.in_features.div_ceil(unit));
        let (lo, li) = self.local(at);
        let r = at.tp_rank;
        match self.split {
            Split::Replicated => (0..o, 0..i),
            Split::Column => (r * lo / unit..(r + 1) * lo / unit, 0..i),
            Split::Row => (0..o, r * li / unit..(r + 1) * li / unit),
        }
    }

    /// Checks and maps `{src}.{name}`'s weight (and scale grid).
    pub(super) fn sources<'c>(&self, ckpt: &'c Checkpoint, src: &str) -> WeightResult<ProjSources<'c>> {
        let src = join(src, &self.name);
        let (o, i) = (self.out_features, self.in_features);
        let weight = view(ckpt, &join(&src, "weight"), weight_dtype(self.quant), &[o, i])?;
        let scale = match block(self.quant) {
            Some(b) => Some(float_view(ckpt, &join(&src, "weight_scale_inv"), &[o.div_ceil(b), i.div_ceil(b)])?),
            None => None,
        };
        Ok(ProjSources { weight, scale })
    }

    /// Writes this rank's weight into the front of `d`; returns the bytes.
    pub(super) fn write_weight(&self, s: &ProjSources<'_>, at: &Placement, d: &mut [u8]) -> usize {
        let (rows, cols) = self.slice(at, 1);
        copy_rect(d, &s.weight, rows, cols, false)
    }

    /// Writes this rank's scale grid (F32) into the front of `d`; returns the
    /// bytes (none if unquantized).
    pub(super) fn write_scale(&self, s: &ProjSources<'_>, at: &Placement, d: &mut [u8]) -> usize {
        match (&s.scale, block(self.quant)) {
            (Some(g), Some(b)) => {
                let (rows, cols) = self.slice(at, b);
                copy_rect(d, g, rows, cols, true)
            }
            _ => 0,
        }
    }
}

impl Component for MergedLinear {
    type Weights<'w> = Weight<'w>;

    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        for (name, parts) in self.by_source() {
            let mut next = 0;
            for p in parts {
                if p.offset != next {
                    return Err(WeightError(format!("`{name}`: parts must tile it in order; one starts at row {}, expected {next}", p.offset)));
                }
                next += p.rows;
                let what = format!("`{name}` rows {}..{}", p.offset, p.offset + p.rows);
                divisible(&what, p.rows, at)?;
                aligned(&what, p.offset, p.rows, at, self.quant)?;
            }
        }
        Ok(())
    }

    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        let dst = join(dst, &self.name);
        let mut v = vec![meta(join(&dst, "weight"), weight_dtype(self.quant), vec![self.local_rows(at), self.in_features])];
        if let Some(n) = self.scale_len(at) {
            v.push(meta(join(&dst, "weight_scale"), DType::F32, vec![n]));
        }
        v
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.check_weights(at)?;
        let s = self.sources(ckpt, src)?;
        let dst = join(dst, &self.name);
        out.store_tensor(meta(join(&dst, "weight"), weight_dtype(self.quant), vec![self.local_rows(at), self.in_features]), &mut |d| {
            self.write_weight(&s, at, d);
        })?;
        if let Some(n) = self.scale_len(at) {
            out.store_tensor(meta(join(&dst, "weight_scale"), DType::F32, vec![n]), &mut |d| {
                self.write_scale(&s, at, d);
            })?;
        }
        Ok(())
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<Weight<'w>> {
        projection(w, &join(dst, &self.name), self.quant)
    }
}

impl MergedLinear {
    /// The checkpoint tensors the parts come from, in order of first use, each
    /// with its parts.
    fn by_source(&self) -> Vec<(&str, Vec<&LinearPart>)> {
        let mut out: Vec<(&str, Vec<&LinearPart>)> = Vec::new();
        for p in &self.parts {
            match out.iter_mut().find(|(n, _)| *n == p.name) {
                Some((_, ps)) => ps.push(p),
                None => out.push((&p.name, vec![p])),
            }
        }
        out
    }

    /// This rank's rows of the fused projection.
    pub(super) fn local_rows(&self, at: &Placement) -> usize {
        self.parts.iter().map(|p| p.rows / tp(at)).sum()
    }

    /// Elements of this rank's scale grid, `None` if unquantized.
    pub(super) fn scale_len(&self, at: &Placement) -> Option<usize> {
        block(self.quant).map(|b| self.parts.iter().map(|p| p.rows / tp(at) / b).sum::<usize>() * self.in_features.div_ceil(b))
    }

    /// Checks and maps every source tensor (each once) under `src`.
    pub(super) fn sources<'c>(&self, ckpt: &'c Checkpoint, src: &str) -> WeightResult<Vec<(String, ProjSources<'c>)>> {
        let i = self.in_features;
        self.by_source()
            .into_iter()
            .map(|(name, parts)| {
                let total: usize = parts.iter().map(|p| p.rows).sum();
                let whole = Linear { name: name.to_string(), out_features: total, in_features: i, split: Split::Replicated, quant: self.quant };
                Ok((name.to_string(), whole.sources(ckpt, src)?))
            })
            .collect()
    }

    /// First row of `p` this rank takes.
    fn first(&self, p: &LinearPart, at: &Placement) -> usize {
        p.offset + at.tp_rank * (p.rows / tp(at))
    }

    /// Writes this rank's rows of every part, in order, into the front of `d`;
    /// returns the bytes.
    pub(super) fn write_weight(&self, s: &[(String, ProjSources<'_>)], at: &Placement, d: &mut [u8]) -> usize {
        let mut n = 0;
        for p in &self.parts {
            let src = &s.iter().find(|(name, _)| *name == p.name).expect("every source is mapped").1;
            let first = self.first(p, at);
            n += copy_rect(&mut d[n..], &src.weight, first..first + p.rows / tp(at), 0..self.in_features, false);
        }
        n
    }

    /// Writes the matching rows of every part's scale grid (F32); returns the
    /// bytes (none if unquantized).
    pub(super) fn write_scale(&self, s: &[(String, ProjSources<'_>)], at: &Placement, d: &mut [u8]) -> usize {
        let Some(b) = block(self.quant) else { return 0 };
        let mut n = 0;
        for p in &self.parts {
            let src = &s.iter().find(|(name, _)| *name == p.name).expect("every source is mapped").1;
            let grid = src.scale.as_ref().expect("scales are mapped when quantized");
            let first = self.first(p, at) / b;
            n += copy_rect(&mut d[n..], grid, first..first + p.rows / tp(at) / b, 0..self.in_features.div_ceil(b), true);
        }
        n
    }
}

/// A per-head parameter vector `[heads]` at `{name}` (no `.weight`; e.g.
/// Gated DeltaNet's `A_log`), split by whole heads and stored as F32 — what
/// the gated-delta op takes. BF16 or F32 in the checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PerHead {
    pub name: String,
    pub heads: usize,
}

/// Depthwise causal-conv taps `[channels, 1, kernel]` at `{name}.weight`,
/// resident as `[channels/tp, kernel]` (BF16): this rank's channels of each
/// consecutive `sections` entry (q, k, v), restacked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Conv1d {
    pub name: String,
    pub sections: Vec<usize>,
    pub kernel: usize,
}

impl Component for PerHead {
    type Weights<'w> = TensorRef<'w>;

    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        divisible(&format!("`{}` heads", self.name), self.heads, at)
    }

    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        vec![meta(join(dst, &self.name), DType::F32, vec![self.heads / tp(at)])]
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.check_weights(at)?;
        let v = float_view(ckpt, &join(src, &self.name), &[self.heads])?;
        let n = self.heads / tp(at);
        out.store_tensor(meta(join(dst, &self.name), DType::F32, vec![n]), &mut |d| {
            copy_rect(d, &v, at.tp_rank * n..(at.tp_rank + 1) * n, 0..1, true);
        })
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<TensorRef<'w>> {
        w.lookup_tensor(&join(dst, &self.name))
    }
}

impl Component for Conv1d {
    type Weights<'w> = TensorRef<'w>;

    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        self.sections.iter().try_for_each(|&n| divisible(&format!("`{}` channels", self.name), n, at))
    }

    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        let channels = self.sections.iter().sum::<usize>() / tp(at);
        vec![meta(join(dst, &format!("{}.weight", self.name)), FLOAT, vec![channels, self.kernel])]
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.check_weights(at)?;
        let name = format!("{}.weight", self.name);
        let total: usize = self.sections.iter().sum();
        let v = view(ckpt, &join(src, &name), FLOAT, &[total, 1, self.kernel])?;
        let tp = tp(at);
        out.store_tensor(meta(join(dst, &name), FLOAT, vec![total / tp, self.kernel]), &mut |d| {
            let (mut start, mut n) = (0, 0);
            for &len in &self.sections {
                let first = start + at.tp_rank * (len / tp);
                n += copy_rect(&mut d[n..], &v, first..first + len / tp, 0..self.kernel, false);
                start += len;
            }
        })
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<TensorRef<'w>> {
        w.lookup_tensor(&join(dst, &format!("{}.weight", self.name)))
    }
}

impl Component for Embedding {
    type Weights<'w> = TensorRef<'w>;

    fn check_weights(&self, at: &Placement) -> WeightResult<()> {
        self.table().check_weights(at)
    }

    fn list_weights_meta(&self, at: &Placement, dst: &str) -> Vec<TensorMeta> {
        self.table().list_weights_meta(at, dst)
    }

    fn load_weights(&self, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, out: &mut dyn WeightStore) -> WeightResult<()> {
        self.table().load_weights(ckpt, at, src, dst, out)
    }

    fn lookup_weights<'w>(&self, w: &'w dyn WeightLookup, dst: &str) -> WeightResult<TensorRef<'w>> {
        w.lookup_tensor(&join(dst, &format!("{}.weight", self.name)))
    }
}

impl Embedding {
    /// The table is stored and split exactly like a vocabulary-parallel,
    /// unquantized projection.
    fn table(&self) -> Linear {
        Linear { name: self.name.clone(), out_features: self.vocab, in_features: self.hidden, split: Split::Column, quant: None }
    }
}

// ---- helpers --------------------------------------------------------------

pub(super) fn tp(at: &Placement) -> usize {
    at.spec.tp.max(1) as usize
}

pub(super) fn block(quant: Option<QuantConfig>) -> Option<usize> {
    quant.map(|QuantConfig::Fp8Block { block }| block)
}

pub(super) fn weight_dtype(quant: Option<QuantConfig>) -> DType {
    if quant.is_some() { DType::F8E4M3 } else { FLOAT }
}

pub(super) fn meta(name: String, dtype: DType, shape: Vec<usize>) -> TensorMeta {
    TensorMeta { name, dtype, shape }
}

/// `n` (heads, rows, …) must split evenly over the tensor-parallel ranks.
fn divisible(what: &str, n: usize, at: &Placement) -> WeightResult<()> {
    let tp = tp(at);
    if n % tp == 0 { Ok(()) } else { Err(WeightError(format!("{what}: {n} cannot be split over {tp} ranks"))) }
}

/// For FP8, every rank's share of `[offset, offset + n)` must start on a scale
/// block, or the scale grid cannot be split with it.
fn aligned(what: &str, offset: usize, n: usize, at: &Placement, quant: Option<QuantConfig>) -> WeightResult<()> {
    let Some(b) = block(quant) else { return Ok(()) };
    let share = n / tp(at);
    if offset % b == 0 && share % b == 0 {
        Ok(())
    } else {
        Err(WeightError(format!("{what}: a rank's {share} is not a multiple of the {b}-wide scale block")))
    }
}

/// `name` in place, insisting on `dtype` and `shape` (a config/checkpoint
/// mismatch must not load garbage). Reads no data.
fn view<'c>(ckpt: &'c Checkpoint, name: &str, dtype: DType, shape: &[usize]) -> WeightResult<TensorView<'c>> {
    let v = ckpt.view(name)?;
    if v.meta.dtype != dtype || v.meta.shape != shape {
        return Err(WeightError(format!("`{name}` is {:?} {:?}, the config implies {dtype:?} {shape:?}", v.meta.dtype, v.meta.shape)));
    }
    Ok(v)
}

/// A float tensor of `shape` in place, BF16 or F32 — scale grids and per-head
/// parameters, which are written out as F32.
fn float_view<'c>(ckpt: &'c Checkpoint, name: &str, shape: &[usize]) -> WeightResult<TensorView<'c>> {
    let v = ckpt.view(name)?;
    if v.meta.shape != shape {
        return Err(WeightError(format!("`{name}` has shape {:?}, the config implies {shape:?}", v.meta.shape)));
    }
    match v.meta.dtype {
        DType::Bf16 | DType::F32 => Ok(v),
        other => Err(WeightError(format!("`{name}` must be BF16 or F32, got {other:?}"))),
    }
}

/// Writes rows `rows` x columns `cols` of the 2-D `src` into the front of
/// `dst`, row after row, and returns the bytes written. A BF16 `src` that is a
/// scale grid is widened to F32 on the way (a BF16 is the high half of an F32),
/// so the caller tells which by `dst`'s element width: `widen` iff the
/// destination is F32 and the source BF16.
fn copy_rect(dst: &mut [u8], src: &TensorView<'_>, rows: Range<usize>, cols: Range<usize>, widen: bool) -> usize {
    let row_elems: usize = src.meta.shape[1..].iter().product();
    let es = dtype_bytes(src.meta.dtype);
    let widen = widen && src.meta.dtype == DType::Bf16;
    let out_row = cols.len() * if widen { 4 } else { es };
    for (k, r) in rows.clone().enumerate() {
        let s = &src.data[(r * row_elems + cols.start) * es..(r * row_elems + cols.end) * es];
        let d = &mut dst[k * out_row..(k + 1) * out_row];
        if widen {
            for (d, s) in d.chunks_exact_mut(4).zip(s.chunks_exact(2)) {
                d.copy_from_slice(&[0, 0, s[0], s[1]]);
            }
        } else {
            d.copy_from_slice(s);
        }
    }
    rows.len() * out_row
}

/// A projection resident as `{dst}.weight` (+ `{dst}.weight_scale` for FP8).
pub(super) fn projection<'w>(w: &'w dyn WeightLookup, dst: &str, quant: Option<QuantConfig>) -> WeightResult<Weight<'w>> {
    let packed = w.lookup_tensor(&join(dst, "weight"))?;
    let Some(b) = block(quant) else { return Ok(Weight::Float(packed)) };
    Ok(Weight::Fp8(QuantizedTensorRef {
        packed,
        scales: w.lookup_tensor(&join(dst, "weight_scale"))?,
        zero_points: None,
        group_bias: None,
        scheme: QuantScheme::Fp8E4M3 { granularity: QuantGranularity::Block { rows: b, cols: b } },
        pack: PackFormat::Linear,
        scale_layout: ScaleLayout::RowMajor,
        logical_shape: packed.desc.shape,
    }))
}
