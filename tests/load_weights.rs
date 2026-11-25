//! Loading weights the way the weight daemon and the engine use them, through
//! the crate's public API only — family-agnostic code that sees nothing but
//! `dyn ModelFamily`. The data is the downloaded first four layers of
//! Qwen3.6-35B-A3B-FP8 (`.weight/qwen3.6-4layers`, git-ignored; the test skips
//! when it is absent, or when no backend device is available).
//!
//! For each tensor-parallel rank of 2:
//!
//! 1. **daemon** — select the family from `config.json`, ask it for the
//!    rank's `get_weights_meta`, allocate the daemon's [`WeightSlab`] that
//!    fits it, and `load_weights` into it (each tensor staged through pinned
//!    host memory into the slab, recorded in its manifest entries);
//! 2. **engine** — the slab, as a `WeightLookup`, hands out device
//!    `TensorRef`s by name, and `check_weight_meta` confirms they are the
//!    model's: every tensor present at its dtype and shape, and the family's
//!    own lookup of the whole model resolving; `build_model` then assembles
//!    the model over the slab.
//!
//! Also checked: the slab holds exactly the layout, a slab missing a tensor or
//! loaded for another rank count is refused, and sampled tensors read back
//! from the device equal the checkpoint's slices.

mod common;

use hal_api::dtype::DType;
use hal_api::tensor::TensorRef;
use hal_api::Registry;

use common::real_checkpoint_dir;
use velos_infer::models::family_from_file;
use velos_infer::nn::ParallelSpec;
use velos_infer::weight_daemon::{ManifestEntry, WeightSlab};
use velos_infer::weights::components::Placement;
use velos_infer::weights::{Checkpoint, WeightError, WeightLookup, WeightResult};

#[test]
fn loads_and_checks_the_real_four_layer_model_per_rank() {
    let Some(dir) = real_checkpoint_dir() else {
        eprintln!(".weight/qwen3.6-4layers not generated; skipping");
        return;
    };
    velos_infer::register();
    let Ok(backend) = Registry::global().select_best() else { return };
    let Some(&device) = backend.devices().unwrap_or_default().first() else { return };
    let ctx = backend.open(device).unwrap();

    // Daemon and engine alike start from the checkpoint's own config.
    let family = family_from_file(&dir.join("config.json")).unwrap();
    let ckpt = Checkpoint::open(&dir).unwrap();

    const TP: usize = 2;
    let at = |tp: usize, rank| Placement { spec: ParallelSpec::tp(tp as u32), tp_rank: rank, ep_rank: 0 };
    for rank in 0..TP {
        let at = at(TP, rank);

        // ---- daemon: size the slab from the layout, then load into it.
        let layout = family.get_weights_meta(&at).unwrap();
        let mut slab = WeightSlab::allocate_for_weights(ctx.clone(), &layout).unwrap();
        family.load_weights(&ckpt, &at, &mut slab).unwrap();
        slab.finish_loading();
        assert_eq!(slab.resident_entries().len(), layout.len(), "every layout entry stored once");
        let expected: usize = layout.iter().map(|m| m.nbytes().next_multiple_of(WeightSlab::ALIGN)).sum();
        assert_eq!(slab.slab_bytes(), expected.next_multiple_of(WeightSlab::PAGE), "the slab holds the layout, rounded up to whole device pages");

        // ---- engine: the slab it was handed is this model's, at this rank.
        family.check_weight_meta(&at, &slab).unwrap();
        let err = family.check_weight_meta(&at_for_tp1(), &slab).unwrap_err().0;
        assert!(err.contains("the model expects"), "a slab loaded for 2 ranks is not one rank's: {err}");
        let model = family.build_model(&slab).unwrap();
        assert_eq!(model.n_layers(), family.config().n_layers(), "one block per layer");
        drop(model);

        // ---- the bytes on the device are the checkpoint's slices.
        let back = |name: &str| {
            let e = entry(&slab, name);
            slab.read_back_to_host(e.offset, e.meta.nbytes()).unwrap()
        };
        let rows = |name: &str, r0: usize, n: usize| {
            let v = ckpt.view(name).unwrap();
            let row = v.data.len() / v.meta.shape[0];
            v.data[r0 * row..(r0 + n) * row].to_vec()
        };
        let vocab = 248320 / TP;
        assert!(back("embed_tokens.weight") == rows("model.language_model.embed_tokens.weight", rank * vocab, vocab), "embedding rows");
        assert!(back("layers.3.self_attn.q_norm.weight") == rows("model.language_model.layers.3.self_attn.q_norm.weight", 0, 256));
        // q heads lead the fused projection: this rank's first q row is checkpoint row rank*4096.
        let qkv = back("layers.3.self_attn.qkv_proj.weight");
        assert!(qkv[..4096 * 2048] == rows("model.language_model.layers.3.self_attn.q_proj.weight", rank * 4096, 4096)[..]);
        // A_log, BF16 in the checkpoint, is resident as this rank's 16 heads in F32.
        let a_log: Vec<u8> = rows("model.language_model.layers.0.linear_attn.A_log", rank * 16, 16).chunks_exact(2).flat_map(|b| [0, 0, b[0], b[1]]).collect();
        assert_eq!(back("layers.0.linear_attn.A_log"), a_log);
        assert_eq!(entry(&slab, "layers.0.linear_attn.A_log").meta.dtype, DType::F32);

        // ---- a slab missing a tensor is refused, by name.
        let missing = "layers.2.mlp.experts.down_proj.weight";
        let err = family.check_weight_meta(&at, &Without { slab: &slab, name: missing }).unwrap_err().0;
        assert!(err.contains(missing), "{err}");
    }
}

/// One rank, no tensor parallelism.
fn at_for_tp1() -> Placement {
    Placement { spec: ParallelSpec::tp(1), tp_rank: 0, ep_rank: 0 }
}

/// The manifest entry the slab recorded for `name`.
fn entry<'a>(slab: &'a WeightSlab, name: &str) -> &'a ManifestEntry {
    for e in slab.resident_entries() {
        if e.meta.name == name {
            return e;
        }
    }
    panic!("no resident tensor `{name}`")
}

/// The slab as an engine would see it if the daemon had never stored `name`.
struct Without<'a> {
    slab: &'a WeightSlab,
    name: &'a str,
}

impl WeightLookup for Without<'_> {
    fn lookup_tensor(&self, name: &str) -> WeightResult<TensorRef<'_>> {
        if name == self.name {
            return Err(WeightError(format!("no resident tensor `{name}`")));
        }
        self.slab.lookup_tensor(name)
    }
}
