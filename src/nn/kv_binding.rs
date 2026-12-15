//! Model-selected cache resources and the views resolved for one device.
use hal_api::error::Result;

use super::{Inputs, InstanceConfig};
use crate::kv_cache::{KvCacheManager, PoolId};

/// Indices consumed by this model's segments in each step, keyed by pool.
#[derive(Default, Clone)]
pub struct StepCacheSpec {
    /// One physical (page, slot) pair per query token.
    pub token_slots: Vec<PoolId>,
    /// History pages per request, with valid units in the last page.
    pub block_tables: Vec<BlockTableSpec>,
    /// One physical cell per request.
    pub request_slots: Vec<RequestSlotSpec>,
    /// Pools requiring a private page for synthetic graph rows.
    pub padding_pages: Vec<PoolId>,
}

#[derive(Clone, Copy)]
pub struct BlockTableSpec {
    pub pool: PoolId,
    /// The consumer uses the backend's paged-attention scheduler for this table.
    pub prepare_attention: bool,
}

#[derive(Clone, Copy)]
pub struct RequestSlotSpec {
    pub pool: PoolId,
    pub padding_slot: i32,
}

impl StepCacheSpec {
    /// Recordings run once with an all-padding batch before they accept live rows.
    pub(crate) fn supports_graph_padding(&self) -> bool {
        self.token_slots.iter().chain(self.block_tables.iter().map(|t| &t.pool))
            .all(|id| self.padding_pages.contains(id))
    }
}

pub trait ModelCacheBinder: Send {
    fn bind(&self, config: &InstanceConfig, manager: &KvCacheManager) -> Result<Box<dyn KvBinding>>;
}

pub trait KvBinding: Send {
    /// Lend static views and this step's indices to the model's segments.
    fn bind_inputs<'a>(&'a self, inputs: &mut Inputs<'a>) -> Result<()>;
}
