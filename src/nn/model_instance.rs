//! A model as one rank runs it: the layer stack plus everything around it that
//! differs from model to model, so the runner (which only drives steps) never
//! names an operator or a cache layout.
//!
//! What a [`ModelInstance`] owns and does for a step:
//!
//! - the **cache binding** ([`KvBinding`](super::KvBinding)): which KV and state operands each layer
//!   reads, composed from the cache manager's pools for this model's layers;
//! - the **step inputs**: from the views of the packed step buffer ([`StepInput`]) it
//!   builds the attention batch, its plan scratch and the state the layers bind;
//! - the **embedding** of the token ids (a vocabulary-parallel gather under TP) and
//!   the **token check** against the embedding table.
//!
//! It is a concrete type today, since one family (Qwen3.5) exists; the methods are
//! the list a second family with other inputs (another cache layout, no recurrent
//! state, a different embedding) would implement behind a trait.

use hal_api::backend::DeviceContext;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::ops::attention::PagedGraphMode;
use hal_api::tensor::TensorRef;
use hal_api::Executor;

use super::blocks::all_reduce;
use super::{
    AttentionInputs, CacheRows, Ctx, Inputs, KvBinding, PrefillPlan, StepInput, TableSpec,
    Model, Padding, ParallelSpec, Placement, PlanSizes, PostProcess, ResidentPlan, SegmentPolicy, StepLayout, StepMeta,
};
use crate::config::DecoderConfig;
use crate::kv_cache::{Family, KvCacheManager, KvPageTable, PoolId};
use crate::tensor_mem::{Frame, Tensor};

/// What a [`ModelInstance`] is bound for.
#[derive(Clone, Copy)]
pub struct InstanceConfig {
    /// The model's common config: its layers and attention shape.
    pub decoder: DecoderConfig,
    /// This rank's place in the parallel layout.
    pub placement: Placement,
    /// Activation dtype, also the KV cache's.
    pub act: DType,
}

/// A model bound to one rank's cache and shape.
pub struct ModelInstance<'w> {
    model: Model<'w>,
    binding: Box<dyn KvBinding>,
    tables: Vec<TableSpec>,
    token_slots: Vec<TableSpec>,
    planned_tables: Vec<TableSpec>,
}

impl<'w> ModelInstance<'w> {
    /// Validates the model’s declared cache operands before preparing the shared state.
    pub fn bind(
        ctx: &std::sync::Arc<dyn DeviceContext>,
        model: Model<'w>,
        kv: &KvCacheManager,
    ) -> Result<Self> {
        kv.validate_storage(ctx.device(), model.cache_pools())?;
        let binding = model.binder.bind(&model.config, kv)?;
        let geometry = |pool: PoolId| -> Result<TableSpec> {
            let spec = model.pools.get(pool.0)
                .ok_or_else(|| invalid("ModelInstance::bind", format!("missing pool {}", pool.0)))?;
            let units = u32::try_from(spec.units_per_page())
                .map_err(|_| invalid("ModelInstance::bind", "page size overflow".into()))?;
            let page_tokens = spec.core().page_tokens;
            if units == 0 || page_tokens == 0 || page_tokens % units as usize != 0 {
                return Err(invalid("ModelInstance::bind", format!("invalid page geometry for pool {}", pool.0)));
            }
            Ok(TableSpec { pool, page_tokens, units_per_page: units })
        };
        let mut token_slots = Vec::new();
        for &pool in &model.step_cache.token_slots {
            let spec = geometry(pool)?;
            if token_slots.contains(&spec) {
                return Err(invalid("ModelInstance::bind", format!("duplicate token slot input for pool {}", pool.0)));
            }
            token_slots.push(spec);
        }
        let mut tables = Vec::new();
        let mut planned_tables = Vec::new();
        for table in &model.step_cache.block_tables {
            let spec = geometry(table.pool)?;
            if model.pools[table.pool.0].family() != Family::Append || tables.contains(&spec) {
                return Err(invalid("ModelInstance::bind", format!("invalid or duplicate history table for pool {}", table.pool.0)));
            }
            tables.push(spec);
            if table.prepare_attention {
                planned_tables.push(spec);
            }
        }
        for (i, &id) in model.padding_pools().iter().enumerate() {
            if id.0 >= model.pools.len() || model.padding_pools()[..i].contains(&id) {
                return Err(invalid("ModelInstance::bind", format!("invalid or duplicate padding pool {}", id.0)));
            }
        }
        let check_cell = |pool: PoolId| -> Result<()> {
            let spec = model.pools.get(pool.0).ok_or_else(|| invalid("ModelInstance::bind", format!("missing pool {}", pool.0)))?;
            if spec.units_per_page() != 1 || spec.pages_for(usize::MAX) != 1 {
                return Err(invalid("ModelInstance::bind", format!("pool {} must hold one cell per request", pool.0)));
            }
            Ok(())
        };
        for (i, slots) in model.step_cache.request_slots.iter().enumerate() {
            let pool = slots.pool;
            check_cell(pool)?;
            if model.step_cache.request_slots[..i].iter().any(|s| s.pool == pool) {
                return Err(invalid("ModelInstance::bind", format!("duplicate state slot table for pool {}", pool.0)));
            }
        }
        Ok(Self { model, binding, tables, planned_tables, token_slots })
    }

    pub(crate) fn reserve_attention_plans(
        &self, ctx: &std::sync::Arc<dyn DeviceContext>, exec: &Executor,
        rows: usize, seqs: usize, context: usize, captures: &[(usize, usize, PagedGraphMode)],
    ) -> Result<Vec<ResidentPlan>> {
        let mut plans = Vec::with_capacity(self.planned_tables.len());
        for table in &self.planned_tables {
            let config = &self.model.config;
            let mut decoder = config.decoder;
            decoder.page_size = table.units_per_page;
            let spec = config.placement.spec;
            let mut sizes = PlanSizes::ceiling(exec, &decoder, spec, rows, seqs, context)?;
            for &(tokens, requests, mode) in captures {
                let lengths: Vec<_> = (0..requests)
                    .map(|i| tokens / requests + usize::from(i < tokens % requests))
                    .collect();
                match PlanSizes::for_batch(exec, &decoder, spec, &lengths, &lengths, Some(mode)) {
                    Ok(fixed) => sizes.include(fixed),
                    Err(e) => tracing::warn!(pool = table.pool.0, rows = tokens, error = %e, "could not size captured attention plan"),
                }
            }
            plans.push(ResidentPlan::new(ctx, exec, sizes)?);
        }
        Ok(plans)
    }

    pub(crate) fn cache_rows<'a>(&self, seqs: &[(&'a KvPageTable, &'a [u32])]) -> Result<CacheRows<'a>> {
        CacheRows::new(seqs, self.model.pools.len())
    }

    pub(crate) fn layout(&self, rows: &CacheRows<'_>) -> StepLayout {
        rows.layout(&self.tables)
    }

    pub(crate) fn capture_layout(&self, rows: usize, seqs: usize, requests: usize, context: usize) -> StepLayout {
        let tables = self.tables.iter().map(|&spec| {
            let capacity = requests * context.div_ceil(spec.page_tokens) + rows.div_ceil(spec.page_tokens) + seqs;
            (spec, capacity)
        }).collect();
        StepLayout { rows, seqs, tables }
    }

    pub(crate) fn prepare_cache_step(&self, rows: &CacheRows<'_>, layout: &StepLayout, padding: Option<&Padding>) -> Result<StepMeta> {
        StepMeta::build(layout, &self.layout(rows), rows, &self.token_slots, &self.model.step_cache.request_slots, padding)
    }

    pub(crate) fn reserve_padding(&self, kv: &mut KvCacheManager) -> Result<(KvPageTable, Padding)> {
        let mut table = kv.new_page_table();
        let mut padding = Padding::default();
        for &pool in self.model.padding_pools() {
            match kv.reserve_pool_page(&mut table, pool.0) {
                Ok(page) => padding.pages.push((pool, page)),
                Err(err) => {
                    kv.release_tokens_page(&mut table);
                    return Err(err);
                }
            }
        }
        Ok((table, padding))
    }

    /// The final norm and `lm_head` that follow the stack.
    pub fn post(&self) -> &PostProcess<'w> {
        self.model.post()
    }

    /// The vocabulary the embedding table covers, across the `tp` ranks.
    pub fn vocab(&self, spec: ParallelSpec) -> usize {
        self.model.embed().desc.shape.dims[0] * spec.tp.max(1) as usize
    }

    /// Rejects a token id the embedding table has no row for, and a table that
    /// does not fit the activations. The ids are read on the device, which cannot
    /// report them, so this is the one place they are checked.
    pub fn check_tokens(&self, token_ids: &[u32], spec: ParallelSpec) -> Result<()> {
        const OP: &str = "ModelInstance::embed";
        let d = &self.model.embed().desc;
        let (local, width) = (d.shape.dims[0], d.shape.dims[1]);
        if d.dtype != self.model.config.act || width != self.model.config.decoder.hidden {
            return Err(invalid(
                OP,
                format!(
                    "embedding {:?} [{local}, {width}] does not match {:?} hidden {}",
                    d.dtype, self.model.config.act, self.model.config.decoder.hidden
                ),
            ));
        }
        let vocab = local * spec.tp.max(1) as usize;
        match token_ids.iter().find(|&&id| id as usize >= vocab) {
            Some(id) => Err(invalid(
                OP,
                format!("token id {id} is outside the {vocab}-entry vocabulary"),
            )),
            None => Ok(()),
        }
    }

    pub(crate) fn request_pools(&self) -> impl Iterator<Item = PoolId> + '_ {
        self.model.step_cache.request_slots.iter().map(|slot| slot.pool)
    }

    pub fn model(&self) -> &Model<'w> {
        &self.model
    }

    /// Returns the embedded tokens and bound inputs for one run of the layer stack.
    pub fn prepare_forward<'f, 'i>(
        &'i self,
        frame: &'f Frame<'_>,
        cx: &Ctx<'_>,
        input: StepInput<'i>,
        plans: &'i [ResidentPlan],
        segment_policy: SegmentPolicy,
        graph: Option<PagedGraphMode>,
    ) -> Result<(Tensor<'f>, Inputs<'i>)> {
        const OP: &str = "ModelInstance::prepare_forward";
        if self.planned_tables.len() != plans.len() {
            return Err(invalid(OP, "declared attention plans and workspaces disagree".into()));
        }
        let mut attention = Vec::with_capacity(plans.len());
        for (table, resident) in self.planned_tables.iter().zip(plans) {
            let pool = table.pool;
            let Some(ragged) = input.cache.block_table(pool) else {
                return Err(invalid(OP, format!("missing block table for pool {}", pool.0)));
            };
            let shape = PrefillPlan::shape_for(
                &self.model.config.decoder, cx.spec, &ragged, input.rows, graph,
            );
            let prepared = resident.prepare(cx.exec, &shape, &ragged)?;
            attention.push(AttentionInputs {
                pool: Some(pool),
                ragged,
                prefill: Some((shape, prepared)),
                slots: input.cache.token_slots(pool),
            });
        }
        let mut inputs = Inputs {
            positions: input.positions, queries: input.queries, qo_indptr: input.qo_indptr,
            graph, cache: input.cache, attention, linear: None, kv_layers: &[], segment_policy,
        };
        self.binding.bind_inputs(&mut inputs)?;
        let hidden = self.embed(frame, cx, input.token_ids, input.rows)?;
        Ok((hidden, inputs))
    }

    /// The layer stack's input, `[tokens, hidden]`.
    ///
    /// The tokens are embedded by a device-side gather over `views.token_ids`, so
    /// the launch does not depend on their values, and it runs every step, outside
    /// any graph. Under TP each rank holds a vocab slice: ids it lacks come out as
    /// zero rows, and the sum across ranks fills them in exactly.
    fn embed<'f>(
        &self,
        frame: &'f Frame<'_>,
        cx: &Ctx<'_>,
        token_ids: TensorRef<'_>,
        tokens: usize,
    ) -> Result<Tensor<'f>> {
        let exec = cx.exec;
        let embed = self.model.embed();
        let mut hidden = frame.tensor(self.model.config.act, &[tokens, self.model.config.decoder.hidden]);
        let tp = |op| {
            cx.groups
                .tp
                .ok_or_else(|| invalid(op, format!("tp={} without a communicator", cx.spec.tp)))
        };
        let first = match cx.spec.tp {
            0 | 1 => 0,
            _ => tp("ModelInstance::embed")?.rank() as usize * embed.desc.shape.dims[0],
        };
        exec.embedding(hidden.as_mut(), embed, token_ids, first as u32)?;
        if cx.spec.tp > 1 {
            all_reduce(exec, tp("ModelInstance::embed")?, hidden)
        } else {
            Ok(hidden)
        }
    }
}

fn invalid(op: &'static str, detail: String) -> KernelError {
    KernelError::InvalidArgument { op, detail }
}
