//! Where the server gets its weights: either random (standalone, no
//! checkpoint — for bringing the data path up without a daemon) or attached
//! to a running `vllm-weightd` (the real weights, mapped from its slab).
//!
//! Both produce a `dyn WeightLookup`, so everything downstream (the future
//! worker's `build_model` / forward) is identical either way. Held for the
//! process lifetime: a random slab stays allocated, an attached mapping stays
//! mapped (and the daemon must stay alive).

use std::path::Path;
use std::sync::Arc;

use hal_api::backend::DeviceContext;

use crate::models::ModelFamily;
use crate::weight_daemon::{attach, WeightSlab};
use crate::weights::{store_random, WeightLookup, WeightResult};
use crate::nn::Placement;

/// Seed for the standalone random weights — fixed so a run repeats. Each
/// rank offsets it by its index: with one seed, every tensor-parallel rank
/// would hold the same shard, so the gathered logits would repeat every
/// `V/tp` entries and tie exactly.
const RANDOM_SEED: u64 = 0x5eed;

/// Loads rank `at`'s weights on `ctx`'s device. `weights_dir` present →
/// attach to the daemon's published slab; absent → fill a fresh slab with
/// random values. Either way the result is validated against the family's
/// weights-meta before it is returned.
pub(crate) fn load(
    ctx: Arc<dyn DeviceContext>,
    family: &dyn ModelFamily,
    at: Placement,
    weights_dir: Option<&Path>,
) -> WeightResult<Box<dyn WeightLookup>> {
    match weights_dir {
        // `attach` checks the manifest and the weights-meta itself.
        Some(dir) => Ok(Box::new(attach(ctx, family, at, dir)?)),
        None => {
            let layout = family.get_weights_meta(&at)?;
            let mut slab = WeightSlab::allocate_for_weights(ctx, &layout)?;
            let rank = at.ep_rank * at.spec.tp as usize + at.tp_rank;
            store_random(&layout, &mut slab, RANDOM_SEED.wrapping_add(rank as u64))?;
            slab.finish_loading();
            family.check_weight_meta(&at, &slab)?;
            Ok(Box::new(slab))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use hal_api::Registry;

    use super::*;
    use crate::models::family_from_file;
    use crate::nn::ParallelSpec;
    use crate::weight_daemon::{LoadedRank, WeightSlab};

    fn fixture_config() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen3.5-tiny/config.json")
    }

    fn open_ctx() -> Option<Arc<dyn DeviceContext>> {
        crate::register();
        let backend = Registry::global().select_best().ok()?;
        let &device = backend.devices().unwrap_or_default().first()?;
        Some(backend.open(device).unwrap())
    }

    /// CUDA refuses to open an IPC handle inside the process that exported it, so
    /// the in-process publish/attach round trip runs on the CPU backend. The CUDA
    /// cross-process path is covered by velos-kernel's `tests/ipc_mem.rs`.
    fn open_in_process_ipc_ctx() -> Option<Arc<dyn DeviceContext>> {
        crate::register();
        let backend = Registry::global().get("cpu").ok()?;
        let &device = backend.devices().unwrap_or_default().first()?;
        Some(backend.open(device).unwrap())
    }

    /// Standalone: random weights fill a slab and validate against the model.
    #[test]
    fn random_source_loads_a_valid_lookup() {
        let Some(ctx) = open_ctx() else {
            eprintln!("no device; skipping");
            return;
        };
        let family = family_from_file(&fixture_config()).unwrap();
        let at = Placement { spec: ParallelSpec::tp(1), tp_rank: 0, ep_rank: 0 };
        let weights = load(ctx, &*family, at, None).unwrap();
        // The lookup resolves the whole model — build_model is the real proof.
        let model = family.build_model(&*weights, at).unwrap();
        assert_eq!(model.n_layers(), family.config().n_layers());
        assert_eq!(family.config().activation_dtype, None);
        assert_eq!(model.config.act, model.embed().desc.dtype);

        let mut doc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(fixture_config()).unwrap()).unwrap();
        doc["text_config"]["dtype"] = "float16".into();
        let family = crate::models::family_for(&doc.to_string()).unwrap();
        let error = family.build_model(&*weights, at).err().expect("FP16 config with a BF16 embedding");
        assert!(error.0.contains("F16") && error.0.contains("embed_tokens.weight dtype Bf16"), "{error}");
    }

    /// Attached: a slab published in-process is mapped back by `load`.
    #[test]
    fn attached_source_maps_a_published_slab() {
        let Some(ctx) = open_in_process_ipc_ctx() else {
            eprintln!("no device; skipping");
            return;
        };
        if ctx.ipc_memory().is_none() {
            eprintln!("backend has no IPC memory; skipping");
            return;
        }
        let family = family_from_file(&fixture_config()).unwrap();
        let at = Placement { spec: ParallelSpec::tp(1), tp_rank: 0, ep_rank: 0 };
        let dir = std::env::temp_dir().join(format!("vllm-server-resident-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Stand in for the daemon: random slab → export → publish.
        let meta = family.get_weights_meta(&at).unwrap();
        let mut slab = WeightSlab::allocate_for_weights(ctx.clone(), &meta).unwrap();
        store_random(&meta, &mut slab, 0x51ab).unwrap();
        let loaded = LoadedRank::export(slab, family.model_type(), at).unwrap();
        loaded.publish(&dir).unwrap();

        let weights = load(ctx, &*family, at, Some(&dir)).unwrap();
        let model = family.build_model(&*weights, at).unwrap();
        assert_eq!(model.n_layers(), family.config().n_layers());

        drop(model);
        drop(weights);
        drop(loaded);
        std::fs::remove_dir_all(&dir).ok();
    }
}
