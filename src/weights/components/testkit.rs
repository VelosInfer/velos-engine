//! Test kit for the components: synthetic checkpoints and an independent
//! reference (plain slicing of the checkpoint), shared by every component's
//! tests.

use std::path::{Path, PathBuf};

use hal_api::dtype::DType;

use super::linear::block;
use super::{Component, Conv1d, Embedding, Linear, MergedLinear, Norm, PerHead};
use crate::nn::Placement;
use crate::nn::ParallelSpec;
use crate::weights::{write_safetensors, Checkpoint, HostTensor, TensorMeta};

/// A checkpoint tensor to synthesize: name, dtype, shape.
pub(crate) type Source = (String, DType, Vec<usize>);

/// The checkpoint tensors a component reads under `src` — what a synthetic
/// checkpoint for it must hold.
pub(crate) trait Sources {
    fn ckpt_sources(&self, src: &str) -> Vec<Source>;
}

pub(crate) fn at(tp: usize, tp_rank: usize) -> Placement {
    Placement { spec: ParallelSpec::tp(tp as u32), tp_rank, ep_rank: 0 }
}

pub(crate) fn at_ep(tp: usize, tp_rank: usize, ep: usize, ep_rank: usize) -> Placement {
    Placement { spec: ParallelSpec { tp: tp as u32, ep: ep as u32 }, tp_rank, ep_rank }
}

/// `{prefix}.{rest}`, as the components join names.
pub(crate) fn name(prefix: &str, rest: &str) -> String {
    super::join(prefix, rest)
}

/// A single-file checkpoint holding `sources`, every tensor a distinct byte
/// pattern. FP8 bytes may decode to NaN: fine for byte checks, not for GEMMs.
pub(crate) fn checkpoint(tag: &str, sources: Vec<Source>) -> (PathBuf, Checkpoint) {
    let dir = std::env::temp_dir().join(format!("velos-comp-{}-{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let ts: Vec<HostTensor> = sources
        .into_iter()
        .enumerate()
        .map(|(salt, (name, dtype, shape))| {
            let n = shape.iter().product::<usize>() * crate::tensor_mem::dtype_bytes(dtype);
            let data = (0..n).map(|i| ((i * 7 + i / 97 + salt * 31) % 251) as u8).collect();
            HostTensor { meta: TensorMeta { name, dtype, shape }, data }
        })
        .collect();
    write_safetensors(&dir.join("model.safetensors"), &ts);
    let ckpt = Checkpoint::open(&dir).unwrap();
    (dir, ckpt)
}

/// The downloaded first four layers of Qwen3.6-35B-A3B-FP8 (git-ignored;
/// `None`, with a note, when absent).
pub(crate) fn real() -> Option<Checkpoint> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(".weight/qwen3.6-4layers");
    if dir.exists() {
        Some(Checkpoint::open(&dir).unwrap())
    } else {
        eprintln!("{} not generated; skipping", dir.display());
        None
    }
}

// ---- reference slicing ---------------------------------------------------

/// Rows `[r0, r1)` of a row-major tensor (any trailing dims).
pub(crate) fn ref_rows(t: &HostTensor, r0: usize, r1: usize) -> Vec<u8> {
    let row = t.data.len() / t.meta.shape[0];
    t.data[r0 * row..r1 * row].to_vec()
}

/// Columns `[c0, c1)` of every row of a 2-D tensor.
pub(crate) fn ref_cols(t: &HostTensor, c0: usize, c1: usize) -> Vec<u8> {
    let (r, c) = (t.meta.shape[0], t.meta.shape[1]);
    let es = t.data.len() / (r * c);
    (0..r).flat_map(|i| t.data[(i * c + c0) * es..(i * c + c1) * es].to_vec()).collect()
}

/// BF16 bytes widened to F32 bytes: little-endian, `[0, 0, lo, hi]`.
pub(crate) fn widen(bf16: Vec<u8>) -> Vec<u8> {
    bf16.chunks_exact(2).flat_map(|b| [0, 0, b[0], b[1]]).collect()
}

pub(crate) fn tensor(name: String, dtype: DType, shape: Vec<usize>, data: Vec<u8>) -> HostTensor {
    HostTensor { meta: TensorMeta { name, dtype, shape }, data }
}

/// Loads `c` at `at` and checks it against `layout` and `want`, tensor by
/// tensor (names, dtypes, shapes, bytes).
pub(crate) fn check_load<C: Component>(c: &C, ckpt: &Checkpoint, at: &Placement, src: &str, dst: &str, want: &[HostTensor]) {
    let mut got: Vec<HostTensor> = Vec::new();
    c.load_weights(ckpt, at, src, dst, &mut got).unwrap();
    let metas: Vec<TensorMeta> = got.iter().map(|t| t.meta.clone()).collect();
    assert_eq!(c.list_weights_meta(at, dst), metas, "layout is what load pushes");
    assert_eq!(metas, want.iter().map(|t| t.meta.clone()).collect::<Vec<_>>());
    for (g, w) in got.iter().zip(want) {
        assert!(g.data == w.data, "tp {}/{} ep {}/{}: `{}` bytes differ", at.tp_rank, at.spec.tp, at.ep_rank, at.spec.ep, g.meta.name);
    }
}

// ---- sources of the leaves -------------------------------------------------

/// `{prefix}.weight` `[rows, cols]` (+ its BF16 scale grid when quantized).
pub(crate) fn projection_sources(prefix: &str, rows: usize, cols: usize, b: Option<usize>) -> Vec<Source> {
    match b {
        Some(b) => vec![
            (name(prefix, "weight"), DType::F8E4M3, vec![rows, cols]),
            (name(prefix, "weight_scale_inv"), DType::Bf16, vec![rows.div_ceil(b), cols.div_ceil(b)]),
        ],
        None => vec![(name(prefix, "weight"), DType::Bf16, vec![rows, cols])],
    }
}

impl Sources for Norm {
    fn ckpt_sources(&self, src: &str) -> Vec<Source> {
        vec![(name(src, &format!("{}.weight", self.name)), DType::Bf16, vec![self.dim])]
    }
}

impl Sources for Linear {
    fn ckpt_sources(&self, src: &str) -> Vec<Source> {
        projection_sources(&name(src, &self.name), self.out_features, self.in_features, block(self.quant))
    }
}

impl Sources for MergedLinear {
    fn ckpt_sources(&self, src: &str) -> Vec<Source> {
        let mut names: Vec<&str> = Vec::new();
        for p in &self.parts {
            if !names.contains(&p.name.as_str()) {
                names.push(&p.name);
            }
        }
        names
            .into_iter()
            .flat_map(|n| {
                let rows = self.parts.iter().filter(|p| p.name == n).map(|p| p.rows).sum();
                projection_sources(&name(src, n), rows, self.in_features, block(self.quant))
            })
            .collect()
    }
}

impl Sources for Embedding {
    fn ckpt_sources(&self, src: &str) -> Vec<Source> {
        vec![(name(src, &format!("{}.weight", self.name)), DType::Bf16, vec![self.vocab, self.hidden])]
    }
}

impl Sources for PerHead {
    fn ckpt_sources(&self, src: &str) -> Vec<Source> {
        vec![(name(src, &self.name), DType::Bf16, vec![self.heads])]
    }
}

impl Sources for Conv1d {
    fn ckpt_sources(&self, src: &str) -> Vec<Source> {
        vec![(name(src, &format!("{}.weight", self.name)), DType::Bf16, vec![self.sections.iter().sum(), 1, self.kernel])]
    }
}
