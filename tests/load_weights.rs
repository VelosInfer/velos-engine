//! Loading weights the way the weight daemon and the engine use them, through
//! the crate's public API only — family-agnostic code that sees nothing but
//! `dyn ModelFamily`. The data is the downloaded first four layers of
//! Qwen3.6-35B-A3B-FP8 (`.weight/qwen3.6-4layers`, git-ignored; the test skips
//! when it is absent, or when no backend device is available).
//!
//! For each tensor-parallel rank of 2:
//!
//! 1. **daemon** — select the family from `config.json`, ask it for the
//!    rank's `get_weights_meta`, allocate one device slab that fits it, and
//!    `load_weights` into a store that stages each tensor through pinned host
//!    memory into the slab, recording where it went (the manifest);
//! 2. **engine** — over that slab and manifest, a `WeightLookup` hands out
//!    device `TensorRef`s by name, and `check_weight_meta` confirms they are
//!    the model's: every tensor present at its dtype and shape, and the
//!    family's own lookup of the whole model resolving; `build_model` then
//!    assembles the model over the slab.
//!
//! Also checked: the slab holds exactly the layout, a slab missing a tensor or
//! loaded for another rank count is refused, and sampled tensors read back
//! from the device equal the checkpoint's slices.

mod common;

use hal_api::dtype::DType;
use hal_api::Registry;

use common::{aligned, real_checkpoint_dir, Slab};
use velos_infer::models::family_from_file;
use velos_infer::nn::ParallelSpec;
use velos_infer::weights::components::Placement;
use velos_infer::weights::Checkpoint;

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
        let mut slab = Slab::for_layout(ctx.clone(), &layout);
        family.load_weights(&ckpt, &at, &mut slab).unwrap();
        assert_eq!(slab.manifest.len(), layout.len(), "every layout entry stored once");
        assert_eq!(slab.used, layout.iter().map(|m| aligned(m.nbytes())).sum::<usize>(), "the slab holds exactly the layout");

        // ---- engine: the slab it was handed is this model's, at this rank.
        family.check_weight_meta(&at, &slab).unwrap();
        let err = family.check_weight_meta(&at_for_tp1(), &slab).unwrap_err().0;
        assert!(err.contains("the model expects"), "a slab loaded for 2 ranks is not one rank's: {err}");
        let model = family.build_model(&slab).unwrap();
        assert_eq!(model.n_layers(), family.config().n_layers(), "one block per layer");
        drop(model);

        // ---- the bytes on the device are the checkpoint's slices.
        let back = |name: &str| {
            let (m, offset) = &slab.manifest[name];
            slab.read_back(*offset, m.nbytes())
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
        assert_eq!(slab.manifest["layers.0.linear_attn.A_log"].0.dtype, DType::F32);

        // ---- a slab missing a tensor is refused, by name.
        slab.manifest.remove("layers.2.mlp.experts.down_proj.weight");
        let err = family.check_weight_meta(&at, &slab).unwrap_err().0;
        assert!(err.contains("layers.2.mlp.experts.down_proj.weight"), "{err}");
    }
}

/// One rank, no tensor parallelism.
fn at_for_tp1() -> Placement {
    Placement { spec: ParallelSpec::tp(1), tp_rank: 0, ep_rank: 0 }
}
