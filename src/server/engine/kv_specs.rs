//! Allocate the pools declared by the built model, in PoolId order.

use std::sync::Arc;
use hal_api::backend::DeviceContext;

use crate::kv_cache::{CacheSpec, Family, KvCacheManager, KvCachePool, VmmManager, build_layout};
use crate::kv_cache::PoolId;
use super::{EngineError, EngineResult};

/// How much cache to reserve.
#[derive(Clone, Copy, Debug)]
pub(crate) struct KvSizing<'a> {
    /// K/V tokens across all sequences (rounded up to whole pages).
    pub tokens: usize,
    /// Sequences that can hold linear-attention state at once.
    pub seqs: usize,
    /// Additional whole-sequence states retained as prefix checkpoints.
    pub snapshots: usize,
    /// Pools that need a private page for each lane with captured writes.
    pub padding_pools: &'a [PoolId],
    pub padding_lanes: usize,
}

pub(crate) fn build(
    ctx: &Arc<dyn DeviceContext>,
    declared: &[Arc<dyn CacheSpec>],
    sizing: KvSizing,
    state_interval: usize,
) -> EngineResult<(KvCacheManager, Vec<usize>)> {
    let mut alignment = 1;
    for spec in declared {
        if spec.family() == Family::Append {
            alignment = crate::kv_cache::extend_alignment(alignment, spec.checkpoint_unit())
                .ok_or_else(|| EngineError("cache page alignment overflow".into()))?;
        }
    }
    let gap = state_interval.max(1).checked_next_multiple_of(alignment)
        .ok_or_else(|| EngineError("cache checkpoint interval overflow".into()))?;
    let mut pools = Vec::with_capacity(declared.len());
    let mut limits = Vec::with_capacity(declared.len());
    for (id, declaration) in declared.iter().enumerate() {
        let spec = declaration.clone().with_checkpoint_gap(gap);
        let pages = match spec.family() {
            Family::Append => Some(spec.pages_for(sizing.tokens)),
            Family::Rolling => sizing.seqs.checked_add(sizing.snapshots)
                .and_then(|slots| slots.checked_mul(spec.pages_for(usize::MAX))),
        };
        let padding = if sizing.padding_pools.contains(&PoolId(id)) { sizing.padding_lanes } else { 0 };
        let pages = pages.and_then(|n| n.checked_add(padding))
            .ok_or_else(|| EngineError("cache page count overflow".into()))?.max(1);
        let page_bytes = build_layout(spec.layout(), spec.layers(), spec.parts(), spec.units_per_page(), 1).page_bytes();
        let bytes = pages.checked_mul(page_bytes).ok_or_else(|| EngineError("cache reservation size overflow".into()))?;
        let vmm = VmmManager::new(ctx.clone(), bytes, 1).map_err(super::err)?;
        pools.push(KvCachePool::new(spec, vmm, ctx.default_stream().clone()).map_err(super::err)?);
        limits.push(pages);
    }
    Ok((KvCacheManager::new(pools), limits))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::family_for;
    use crate::models::qwen3_5::kv_binding::Qwen35CacheBinder;
    use crate::kv_cache::{AppendCacheSpec, RollingCacheSpec};
    use crate::nn::{CacheRows, ModelInstance, ParallelSpec, Placement};
    use hal_api::dtype::DType;
    use hal_api::Executor;

    fn pool_base() -> hal_api::tensor::DevicePtr {
        hal_api::tensor::DevicePtr { base: 0, byte_offset: 0 }
    }

    #[test]
    fn bind_uses_declared_pool_ids_and_rejects_incompatible_storage() {
        let Some(ctx) = crate::kv_cache::test_ctx() else { return };
        let family = family_for(include_str!("../../../tests/fixtures/qwen3.5-tiny-bf16/config.json")).unwrap();
        let at = Placement { spec: ParallelSpec::single(), tp_rank: 0, ep_rank: 0 };
        let weights = super::super::resident::load(ctx.clone(), &*family, at, None).unwrap();
        let model = || family.build_model(&*weights, at).unwrap();
        let mut built = model();
        let attn = built.padding_pools()[0];
        let state = PoolId(1);
        let sizing = KvSizing { tokens: 32, seqs: 2, snapshots: 0, padding_pools: &[attn], padding_lanes: 1 };

        let missing = KvCacheManager::new(Vec::new());
        let error = ModelInstance::bind(&ctx, model(), &missing).err().unwrap();
        assert!(error.to_string().contains("model declares 2 pools"));

        let mut wrong = built.cache_pools().to_vec();
        let mut core = wrong[attn.0].core().clone();
        core.parts[0].dtype = DType::F32;
        wrong[attn.0] = Arc::new(AppendCacheSpec { core });
        let (incompatible, _) = build(&ctx, &wrong, sizing, 16).unwrap();
        let error = ModelInstance::bind(&ctx, model(), &incompatible).err().unwrap();
        assert!(error.to_string().contains(&format!("pool {}", attn.0)));

        let mut interleaved = model();
        let mut core = interleaved.cache_pools()[state.0].core().clone();
        core.layout = crate::kv_cache::LayoutKind::TokenMajor;
        interleaved.pools[state.0] = Arc::new(RollingCacheSpec { core, checkpoint_gap: 0 });
        let (manager, _) = build(&ctx, interleaved.cache_pools(), sizing, 16).unwrap();
        let error = ModelInstance::bind(&ctx, interleaved, &manager).err().unwrap();
        assert!(error.to_string().contains("expected dense"));

        // Select the second of two identical rolling pools. Give their page
        // tables different slot numbers to exercise both addresses and indices.
        let duplicate = built.cache_pools()[state.0].clone();
        let selected = PoolId(built.pools.len());
        built.pools.push(duplicate);
        let binder = Qwen35CacheBinder {
            attention: (0..built.pools[attn.0].layers()).map(|l| (attn, l)).collect(),
            state: Some((selected, built.pools[selected.0].layers())),
        };
        built.step_cache = binder.step_spec();
        built.binder = Box::new(binder);
        let (mut manager, limits) = build(&ctx, built.cache_pools(), sizing, 16).unwrap();
        assert_eq!((limits[attn.0], limits[state.0], limits[selected.0]), (3, 2, 2));
        let instance = ModelInstance::bind(&ctx, built, &manager).unwrap();
        let (mut reserved, _) = instance.reserve_padding(&mut manager).unwrap();
        assert_eq!(manager.pools()[attn.0].allocated(), 1);
        assert_eq!(manager.pools()[selected.0].allocated(), 0);
        manager.reserve_pool_page(&mut reserved, selected.0).unwrap();
        let mut table = manager.new_page_table();
        manager.allocate_tokens_page(&mut table, 1).unwrap();
        let slot = table.pages(selected.0)[0];
        assert_ne!(slot, table.pages(state.0)[0]);
        let rows = instance.cache_rows(&[(&table, &[7])]).unwrap();
        let meta = instance.prepare_cache_step(&rows, &instance.layout(&rows), None).unwrap();
        let input = meta.input(pool_base(), ctx.device());
        assert_eq!(input.cache.request_slots(selected).unwrap().host, &[slot as i32]);
        let pool = &manager.pools()[selected.0];
        let operand = pool.layout().operand(0, 0);
        let expected = pool.ptr(operand.offset + slot as usize * operand.page_stride);
        assert_eq!(manager.page_slices(selected, slot)[0].0, expected);
        manager.release_tokens_page(&mut table);
        manager.release_tokens_page(&mut reserved);
    }

    #[test]
    fn concurrent_recording_lanes_reserve_distinct_pages_only_in_padding_pools() {
        let Some(ctx) = crate::kv_cache::test_ctx() else { return };
        let family = family_for(include_str!("../../../tests/fixtures/qwen3.5-tiny-bf16/config.json")).unwrap();
        let at = Placement { spec: ParallelSpec::single(), tp_rank: 0, ep_rank: 0 };
        let weights = super::super::resident::load(ctx.clone(), &*family, at, None).unwrap();
        let model = family.build_model(&*weights, at).unwrap();
        let attn = model.padding_pools()[0];
        let sizing = KvSizing { tokens: 32, seqs: 2, snapshots: 0, padding_pools: model.padding_pools(), padding_lanes: 2 };
        let (mut manager, limits) = build(&ctx, model.cache_pools(), sizing, 16).unwrap();
        assert_eq!(limits, [4, 2]);
        let instance = ModelInstance::bind(&ctx, model, &manager).unwrap();
        let (mut p, _) = instance.reserve_padding(&mut manager).unwrap();
        let (mut d, _) = instance.reserve_padding(&mut manager).unwrap();
        assert_ne!(p.pages(attn.0)[0], d.pages(attn.0)[0]);
        manager.release_tokens_page(&mut p);
        manager.release_tokens_page(&mut d);
    }

    #[test]
    fn write_only_pool_builds_token_slots_without_history_or_plans() {
        use crate::kv_cache::PartSpec;
        use crate::nn::StepCacheSpec;

        let Some(ctx) = crate::kv_cache::test_ctx() else { return };
        let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
        let family = family_for(include_str!("../../../tests/fixtures/qwen3.5-tiny-bf16/config.json")).unwrap();
        let at = Placement { spec: ParallelSpec::single(), tp_rank: 0, ep_rank: 0 };
        let weights = super::super::resident::load(ctx.clone(), &*family, at, None).unwrap();
        let id = PoolId(0);
        for pad_writes in [false, true] {
            let mut model = family.build_model(&*weights, at).unwrap();
            let part = PartSpec { shape: vec![8], dtype: DType::F32 };
            model.pools = vec![Arc::new(RollingCacheSpec::new(8, 4, 1, vec![part], 0))];
            model.step_cache = StepCacheSpec { token_slots: vec![id], ..Default::default() };
            if pad_writes { model.step_cache.padding_pages.push(id); }
            model.binder = Box::new(Qwen35CacheBinder::default());
            assert_eq!(model.step_cache.supports_graph_padding(), pad_writes);
            let sizing = KvSizing { tokens: 16, seqs: 2, snapshots: 0, padding_pools: model.padding_pools(), padding_lanes: 1 };
            let (mut manager, limits) = build(&ctx, model.cache_pools(), sizing, 1).unwrap();
            assert_eq!(limits[0], 4 + usize::from(pad_writes));
            let instance = ModelInstance::bind(&ctx, model, &manager).unwrap();
            assert!(instance.reserve_attention_plans(&ctx, &exec, 8, 2, 16, &[]).unwrap().is_empty());
            let (mut scratch, padding) = instance.reserve_padding(&mut manager).unwrap();
            assert_eq!(scratch.pages(id.0).len(), usize::from(pad_writes));
            let mut table = manager.new_page_table();
            manager.allocate_tokens_page(&mut table, 10).unwrap();
            let rows = instance.cache_rows(&[(&table, &[3, 4, 5])]).unwrap();
            let meta = instance.prepare_cache_step(&rows, &instance.layout(&rows), None).unwrap();
            let input = meta.input(pool_base(), ctx.device());
            assert!(input.cache.block_table(id).is_none());
            assert!(input.cache.request_slots(id).is_none());
            let offset = input.cache.token_slots(id).unwrap().ptr.byte_offset / 4;
            let pages = table.pages(id.0);
            // Positions 7, 8, 9 straddle the wrap of this two-page ring.
            assert_eq!(meta.ints()[offset..offset + 6], [pages[1] as i32, 3, pages[0] as i32, 0, pages[0] as i32, 1]);
            let padded = instance.prepare_cache_step(&rows, &instance.capture_layout(5, 2, 1, 16), Some(&padding));
            if pad_writes {
                let padded = padded.unwrap();
                let input = padded.input(pool_base(), ctx.device());
                let offset = input.cache.token_slots(id).unwrap().ptr.byte_offset / 4;
                let page = scratch.pages(id.0)[0] as i32;
                assert_eq!(padded.ints()[offset + 6..offset + 10], [page, 0, page, 1]);
            } else {
                assert!(padded.is_err());
            }
            manager.release_tokens_page(&mut table);
            manager.release_tokens_page(&mut scratch);
        }
    }

    /// A model with two compressed histories and one three-part state cell per request.
    #[test]
    fn compressed_pool_tables_and_declared_state_region() {
        use crate::kv_cache::PartSpec;
        use crate::nn::{BlockTableSpec, RequestSlotSpec, StepCacheSpec};

        let Some(ctx) = crate::kv_cache::test_ctx() else { return };
        let exec = Executor::new(ctx.clone(), ctx.default_stream().clone());
        let family = family_for(include_str!("../../../tests/fixtures/qwen3.5-tiny-bf16/config.json")).unwrap();
        let at = Placement { spec: ParallelSpec::single(), tp_rank: 0, ep_rank: 0 };
        let weights = super::super::resident::load(ctx.clone(), &*family, at, None).unwrap();
        let mut model = family.build_model(&*weights, at).unwrap();
        let part = PartSpec { shape: vec![8], dtype: DType::F32 };
        model.pools = vec![
            Arc::new(AppendCacheSpec::new(4, 16, 2, vec![part.clone()])),
            Arc::new(AppendCacheSpec::new(128, 128, 2, vec![part.clone(), part.clone()])),
            Arc::new(RollingCacheSpec::new(1, 1, 2, vec![part.clone(), part.clone(), part], 0)),
        ];
        let state = PoolId(2);
        model.binder = Box::new(Qwen35CacheBinder::default());
        model.step_cache = StepCacheSpec {
            token_slots: vec![PoolId(0), PoolId(1)],
            block_tables: vec![
                BlockTableSpec { pool: PoolId(0), prepare_attention: false },
                BlockTableSpec { pool: PoolId(1), prepare_attention: false },
            ],
            request_slots: vec![RequestSlotSpec { pool: state, padding_slot: -1 }],
            padding_pages: vec![PoolId(0), PoolId(1)],
        };
        let sizing = KvSizing { tokens: 32, seqs: 2, snapshots: 0, padding_pools: &[], padding_lanes: 0 };
        let (mut manager, _) = build(&ctx, model.cache_pools(), sizing, 1).unwrap();
        let instance = ModelInstance::bind(&ctx, model, &manager).unwrap();
        assert!(instance.reserve_attention_plans(&ctx, &exec, 8, 2, 32, &[]).unwrap().is_empty());
        let mut first = manager.new_page_table();
        let mut second = manager.new_page_table();
        manager.allocate_tokens_page(&mut first, 1).unwrap();
        manager.allocate_tokens_page(&mut second, 19).unwrap();
        let page = second.pages(state.0)[0];
        let pool = &manager.pools()[state.0];
        let expected = (0..6).map(|region| (pool.ptr((region * pool.capacity() + page as usize) * 32), 32)).collect::<Vec<_>>();
        assert_eq!(
            manager.page_slices(state, page),
            expected,
        );
        let rows = instance.cache_rows(&[(&second, &[7])]).unwrap();
        let meta = instance.prepare_cache_step(&rows, &instance.layout(&rows), None).unwrap();
        let input = meta.input(pool_base(), ctx.device());
        assert_eq!(input.cache.request_slots(state).unwrap().host, &[page as i32]);
        let c4 = input.cache.block_table(PoolId(0)).unwrap();
        let c128 = input.cache.block_table(PoolId(1)).unwrap();
        assert_eq!(c4.kv_page_indptr_host, [0, 2]);
        assert_eq!(c128.kv_page_indptr_host, [0, 1]);
        let data_at = |ptr: hal_api::tensor::DevicePtr, n| &meta.ints()[ptr.byte_offset / 4..ptr.byte_offset / 4 + n];
        assert_eq!(data_at(input.cache.token_slots(PoolId(0)).unwrap().ptr, 2), [second.pages(0)[1] as i32, 0]);
        assert_eq!(data_at(input.cache.token_slots(PoolId(1)).unwrap().ptr, 2), [second.pages(1)[0] as i32, 0]);
        let (mut scratch, padding) = instance.reserve_padding(&mut manager).unwrap();
        let bucket = instance.capture_layout(5, 2, 2, 32);
        let recording = instance.prepare_cache_step(&CacheRows::default(), &bucket, Some(&padding)).unwrap();
        let replay = instance.prepare_cache_step(&rows, &bucket, Some(&padding)).unwrap();
        let capture = recording.input(pool_base(), ctx.device());
        let live = replay.input(pool_base(), ctx.device());
        for i in 0..2 {
            let pool = PoolId(i);
            let before = capture.cache.block_table(pool).unwrap();
            let after = live.cache.block_table(pool).unwrap();
            assert_eq!(capture.cache.token_slots(pool).unwrap().ptr, live.cache.token_slots(pool).unwrap().ptr);
            assert_eq!(before.page_indices, after.page_indices);
            assert_eq!(before.page_indptr, after.page_indptr);
            assert_eq!(before.last_page_len, after.last_page_len);
            let offset = after.page_indices.byte_offset / 4;
            let real_pages = after.kv_page_indptr_host[1] as usize;
            assert_eq!(replay.ints()[offset..offset + real_pages], second.pages(i).iter().map(|&p| p as i32).collect::<Vec<_>>());
            assert_eq!(replay.ints()[offset + real_pages], scratch.pages(i)[0] as i32);
        }
        assert_eq!(live.cache.request_slots(state).unwrap().host, [page as i32, -1]);
        manager.release_tokens_page(&mut scratch);
        manager.release_tokens_page(&mut second);
        manager.release_tokens_page(&mut first);
    }

    #[test]
    fn attention_matches_across_layouts_and_multiple_block_tables() {
        use crate::kv_cache::LayoutKind;
        use crate::nn::Groups;
        use crate::runner::{
            ExecutionMode, ModelRunner, RunnerConfig, SamplingParams, SeqStep,
            StepBatch, StepLimits, StepRunner, StrategyConfig,
        };

        let Some(ctx) = crate::kv_cache::test_ctx() else { return };
        let mut config: serde_json::Value =
            serde_json::from_str(include_str!("../../../tests/fixtures/qwen3.5-tiny-bf16/config.json")).unwrap();
        config["text_config"]["layer_types"] = serde_json::json!(["full_attention", "full_attention"]);
        config["text_config"]["num_hidden_layers"] = 2.into();
        let family = family_for(&config.to_string()).unwrap();
        let at = Placement { spec: ParallelSpec::single(), tp_rank: 0, ep_rank: 0 };
        let weights = super::super::resident::load(ctx.clone(), &*family, at, None).unwrap();

        let run = |layout, split, mode| {
            let mut model = family.build_model(&*weights, at).unwrap();
            let id = model.padding_pools()[0];
            let mut core = model.cache_pools()[id.0].core().clone();
            core.layout = layout;
            let page_size = core.page_tokens;
            if split {
                core.layers = 1;
                let mut second = core.clone();
                second.page_tokens = page_size / 2;
                model.pools.push(Arc::new(AppendCacheSpec { core: second }));
                let binder = Qwen35CacheBinder { attention: vec![(id, 0), (PoolId(1), 0)], state: None };
                model.step_cache = binder.step_spec();
                model.binder = Box::new(binder);
            }
            model.pools[id.0] = Arc::new(AppendCacheSpec { core });
            let sizing = KvSizing { tokens: 3 * page_size, seqs: 1, snapshots: 0, padding_pools: model.padding_pools(), padding_lanes: 1 };
            let (mut kv, _) = build(&ctx, model.cache_pools(), sizing, 16).unwrap();
            let limits = StepLimits { max_tokens: page_size + 1, max_seqs: 1, max_context: 2 * page_size };
            let cfg = RunnerConfig { groups: Groups::default(), limits, strategies: StrategyConfig::for_mode(mode, limits) };
            let mut reserved = kv.new_page_table();
            if split { kv.reserve_pool_page(&mut reserved, 1).unwrap(); }
            let mut runner = ModelRunner::new(ctx.clone(), model, &mut kv, cfg).unwrap();
            let mut table = kv.new_page_table();
            let sample = Some(SamplingParams { logprobs: Some(4), ..SamplingParams::greedy() });
            let prompt: Vec<u32> = (0..=page_size).map(|p| (p % 64) as u32).collect();
            let mut outputs = Vec::new();
            for tokens in [prompt.as_slice(), &[7]] {
                kv.allocate_tokens_page(&mut table, tokens.len()).unwrap();
                if split { assert_ne!(table.pages(0)[0], table.pages(1)[0]); }
                outputs.push(runner.execute(&StepBatch { kv: &kv, seqs: &[SeqStep { table: &table, tokens, sample }] }).unwrap());
            }
            kv.release_tokens_page(&mut table);
            kv.release_tokens_page(&mut reserved);
            outputs
        };
        let baseline = run(LayoutKind::LayerMajor, false, ExecutionMode::Eager);
        assert_eq!(baseline, run(LayoutKind::TokenMajor, false, ExecutionMode::Eager));
        assert_eq!(baseline, run(LayoutKind::TokenMajor, true, ExecutionMode::Eager));
        if ctx.capabilities().features.graph_capture {
            assert_eq!(baseline, run(LayoutKind::TokenMajor, true, ExecutionMode::Graph));
        }
    }

}
