//! Realize each split once. The scheduler gets only checked layout IDs and
//! budgets. Each runner owns its full and partitioned execution resources.

use std::sync::Arc;

use hal_api::backend::DeviceContext;
use hal_api::stream::{Stream, StreamPriority};

use crate::device_config::{DeviceConfig, SplitSpec};
use crate::kv_cache::KvCacheManager;
use crate::nn::Model;
use crate::runner::{ExecutionMode, ModelRunner, StepLimits, StrategyConfig, TargetConfig};
use crate::scheduler::policy::pd::token_budgets;
use crate::scheduler::scheduler_core::{PdPolicies, PdRunners};
use crate::target::{Lane, LayoutId, TargetId};

use super::{EngineError, EngineResult, err};

struct LanePlan {
    limits: StepLimits,
    targets: Vec<TargetConfig>,
}

/// Physical capacity only. A batch cannot contain more sequences than
/// resident KV tables or token rows. Decode always has one row per sequence.
fn runner_limits(limits: StepLimits) -> [StepLimits; 2] {
    let max_seqs = limits.max_seqs.min(limits.max_tokens);
    let max_tokens = limits.max_tokens.min(max_seqs.saturating_mul(limits.max_context));
    [StepLimits { max_tokens, max_seqs, ..limits }, StepLimits { max_tokens: max_seqs, max_seqs, ..limits }]
}

/// Build each target's configuration once, before sizing the shared KV pools.
pub(super) struct Plan {
    prefill: LanePlan,
    decode: LanePlan,
    policies: PdPolicies<'static>,
}

impl Plan {
    pub(super) fn new(ctx: &dyn DeviceContext, limits: StepLimits, mode: ExecutionMode) -> EngineResult<Self> {
        let root = ctx
            .root_partition()
            .ok_or_else(|| EngineError("the selected device has no Green Context support".into()))?;
        let total = root.compute_units();
        let device = DeviceConfig::for_sms(total);
        if device.partitions.is_empty() {
            return Err(EngineError(format!("no PD policy for {total} SMs")));
        }
        let priority = StreamPriority::Normal;
        let full = [root.create_stream(priority).map_err(err)?, root.create_stream(priority).map_err(err)?];
        Self::build(device, limits, mode, full, |row| {
            let (d_part, p_part) = root.split_off(row.decode.sms).map_err(err)?;
            let actual = (p_part.compute_units(), d_part.compute_units());
            if actual != (row.prefill.sms, row.decode.sms) || actual.0.checked_add(actual.1) != Some(total) {
                return Err(EngineError(format!("cannot realize PD split {row:?}, driver returned {actual:?}")));
            }
            tracing::info!(?row, "Green Context PD split");
            Ok([p_part.create_stream(priority).map_err(err)?, d_part.create_stream(priority).map_err(err)?])
        })
    }

    fn build(
        device: &DeviceConfig,
        limits: StepLimits,
        mode: ExecutionMode,
        full: [Arc<dyn Stream>; 2],
        split_streams: impl Fn(&SplitSpec) -> EngineResult<[Arc<dyn Stream>; 2]>,
    ) -> EngineResult<Self> {
        let policies = PdPolicies::fcfs(device.partitions, token_budgets(limits.max_tokens));
        let [p, d] = runner_limits(limits);
        let mut prefill = LanePlan { limits: p, targets: Vec::new() };
        let mut decode = LanePlan { limits: d, targets: Vec::new() };
        let mut add = |layout, [ps, ds]: [Arc<dyn Stream>; 2], p_graph, d_graph| -> EngineResult<()> {
            for (lane, plan, stream, policy) in
                [(Lane::Prefill, &mut prefill, ps, p_graph), (Lane::Decode, &mut decode, ds, d_graph)]
            {
                let id = TargetId { lane, layout };
                let strategies = StrategyConfig::for_target(id, policy, mode, plan.limits).map_err(err)?;
                plan.targets.push(TargetConfig { id, stream, strategies });
            }
            Ok(())
        };
        add(LayoutId::Full, full, device.full.prefill, device.full.decode)?;
        for row in device.partitions {
            add(LayoutId::Split(row.id), split_streams(row)?, row.prefill.graph, row.decode.graph)?;
        }
        Ok(Self { prefill, decode, policies })
    }

    pub(super) fn padding_lanes(&self) -> usize {
        [&self.prefill, &self.decode]
            .into_iter()
            .filter(|lane| lane.targets.iter().any(|t| t.strategies.has_capture(lane.limits)))
            .count()
    }

    pub(super) fn runners<'w>(
        self,
        ctx: Arc<dyn DeviceContext>,
        kv: &mut KvCacheManager,
        prefill: Model<'w>,
        decode: Model<'w>,
    ) -> EngineResult<(PdRunners<'w>, PdPolicies<'static>)> {
        let prefill =
            ModelRunner::for_lane(ctx.clone(), prefill, kv, self.prefill.limits, self.prefill.targets).map_err(err)?;
        let decode = ModelRunner::for_lane(ctx, decode, kv, self.decode.limits, self.decode.targets).map_err(err)?;
        Ok((PdRunners { prefill, decode }, self.policies))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{kv_specs, resident};
    use super::*;
    use crate::device_config::{
        Buckets::{Disabled, Explicit},
        GraphPolicy,
    };
    use crate::models::family_for;
    use crate::nn::{ParallelSpec, Placement};
    use crate::runner::{PreparedBatch, PreparedSeq, SamplingParams};

    #[test]
    fn pd_runner_capacity_covers_the_token_budget_across_resident_requests() {
        let limits = StepLimits { max_tokens: 24, max_seqs: 4, max_context: 16 };
        let [p, d] = runner_limits(limits);
        assert_eq!((p.max_tokens, p.max_seqs), (24, 4));
        assert_eq!((d.max_tokens, d.max_seqs), (4, 4));
        let [p, d] = runner_limits(StepLimits { max_tokens: 2, ..limits });
        assert_eq!((p.max_tokens, p.max_seqs), (2, 2));
        assert_eq!((d.max_tokens, d.max_seqs), (2, 2));
        let [p, _] = runner_limits(StepLimits { max_tokens: 128, ..limits });
        assert_eq!((p.max_tokens, p.max_seqs), (64, 4));
    }

    #[test]
    fn padding_is_shared_across_targets_but_private_between_lanes() {
        let Some(ctx) = crate::kv_cache::test_ctx() else { return };
        let limits = StepLimits { max_tokens: 32, max_seqs: 2, max_context: 32 };
        let device = DeviceConfig::for_sms(78);
        let streams = || [ctx.default_stream().clone(), ctx.default_stream().clone()];
        let build = |mode| Plan::build(device, limits, mode, streams(), |_| Ok(streams())).unwrap();
        let mut plan = build(ExecutionMode::Graph);
        assert_eq!(plan.padding_lanes(), 1);
        assert_eq!(plan.decode.targets.len(), 3);
        let target = &mut plan.prefill.targets[1];
        let graph = GraphPolicy { full: Disabled, piecewise: Explicit(&[8]) };
        target.strategies = StrategyConfig::for_target(target.id, graph, ExecutionMode::Graph, limits).unwrap();
        assert_eq!(plan.padding_lanes(), 2);
        assert_eq!(build(ExecutionMode::Eager).padding_lanes(), 0);
    }

    #[test]
    fn prefill_runner_samples_two_prompts_in_one_eager_step() {
        let Some(ctx) = crate::kv_cache::test_ctx() else { return };
        let family = family_for(include_str!("../../../tests/fixtures/qwen3.5-tiny-bf16/config.json")).unwrap();
        let at = Placement { spec: ParallelSpec::single(), tp_rank: 0, ep_rank: 0 };
        let weights = resident::load(ctx.clone(), &*family, at, None).unwrap();
        let model = family.build_model(&*weights, at).unwrap();
        let [limits, _] = runner_limits(StepLimits { max_tokens: 24, max_seqs: 2, max_context: 16 });
        let id = TargetId { lane: Lane::Prefill, layout: LayoutId::Full };
        let strategies =
            StrategyConfig::for_target(id, DeviceConfig::for_sms(78).full.prefill, ExecutionMode::Graph, limits)
                .unwrap();
        assert!(!strategies.has_capture(limits));
        let target = TargetConfig { id, stream: ctx.create_stream(StreamPriority::Normal).unwrap(), strategies };
        let sizing = kv_specs::KvSizing {
            tokens: 32,
            seqs: 2,
            snapshots: 0,
            padding_pools: model.padding_pools(),
            padding_lanes: 0,
        };
        let (mut kv, _) = kv_specs::build(&ctx, model.cache_pools(), sizing, 16).unwrap();
        let mut runner = ModelRunner::for_lane(ctx, model, &mut kv, limits, vec![target]).unwrap();
        let mut batch = PreparedBatch { seqs: Vec::new(), clears: Vec::new() };
        for n in [10, 14] {
            let mut table = kv.new_page_table();
            kv.allocate_tokens_page(&mut table, n).unwrap();
            for pool in runner.request_pools() {
                batch.clears.extend(kv.private_page_slices(pool, table.token_slot(pool, 0).unwrap().page).unwrap());
            }
            batch.seqs.push(PreparedSeq { table, tokens: vec![n as u32; n], sample: Some(SamplingParams::greedy()) });
        }
        let output = runner.execute_on(id, &batch).unwrap();
        assert!(matches!(output.sampled.as_slice(), [Some(_), Some(_)]));
        for seq in &mut batch.seqs {
            kv.release_tokens_page(&mut seq.table);
        }
    }

    // CPU runs the same target selection and owned-batch path with ordinary
    // streams. On CUDA, require a real recording on every decode partition.
    #[test]
    fn same_shape_moves_between_full_and_split_targets() {
        let Some(ctx) = crate::kv_cache::test_ctx() else { return };
        let family = family_for(include_str!("../../../tests/fixtures/qwen3.5-tiny-bf16/config.json")).unwrap();
        let at = Placement { spec: ParallelSpec::single(), tp_rank: 0, ep_rank: 0 };
        let weights = resident::load(ctx.clone(), &*family, at, None).unwrap();
        let model = family.build_model(&*weights, at).unwrap();
        let sizing = kv_specs::KvSizing {
            tokens: 64,
            seqs: 2,
            snapshots: 0,
            padding_pools: model.padding_pools(),
            padding_lanes: 1,
        };
        let (mut kv, _) = kv_specs::build(&ctx, model.cache_pools(), sizing, 16).unwrap();
        let limits = StepLimits { max_tokens: 2, max_seqs: 2, max_context: 32 };
        let root = ctx.root_partition();
        let total = root.as_ref().map_or(78, |root| root.compute_units());
        let device = DeviceConfig::for_sms(total);
        let splits = device.partitions;
        if splits.is_empty() {
            return;
        }
        let id = |layout| TargetId { lane: Lane::Decode, layout };
        let mut runner = if root.is_some() {
            let p = family.build_model(&*weights, at).unwrap();
            Plan::new(&*ctx, limits, ExecutionMode::Graph)
                .unwrap()
                .runners(ctx.clone(), &mut kv, p, model)
                .unwrap()
                .0
                .decode
        } else {
            let streams = || std::array::from_fn(|_| ctx.create_stream(StreamPriority::Normal).unwrap());
            let plan = Plan::build(device, limits, ExecutionMode::Eager, streams(), |_| Ok(streams())).unwrap();
            ModelRunner::for_lane(ctx.clone(), model, &mut kv, plan.decode.limits, plan.decode.targets).unwrap()
        };

        let mut table = kv.new_page_table();
        kv.allocate_tokens_page(&mut table, 1).unwrap();
        let mut clears = Vec::new();
        for pool in runner.request_pools() {
            clears.extend(kv.private_page_slices(pool, table.token_slot(pool, 0).unwrap().page).unwrap());
        }
        let batch = PreparedBatch {
            seqs: vec![PreparedSeq {
                table: table.snapshot(),
                tokens: vec![7],
                sample: Some(SamplingParams::greedy()),
            }],
            clears,
        };
        let full = id(LayoutId::Full);
        let expected = runner.execute_on(full, &batch).unwrap();
        for target in splits.iter().map(|s| id(LayoutId::Split(s.id))).chain([full]) {
            if root.is_some() && ctx.capabilities().features.graph_capture {
                assert!(runner.has_recording(target, 1), "missing decode graph on {target:?}");
            }
            assert_eq!(runner.execute_on(target, &batch).unwrap().sampled, expected.sampled);
        }
        let foreign = TargetId { lane: Lane::Prefill, ..full };
        assert!(runner.execute_on(foreign, &batch).is_err());
        kv.release_tokens_page(&mut table);
    }
}
