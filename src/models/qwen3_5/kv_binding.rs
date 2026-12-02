//! Qwen declares the pool behind each attention layer and the GDN state operands.
use hal_api::error::{KernelError, Result};
use hal_api::ops::gated_delta::PAD_STATE_SLOT;

use crate::kv_cache::{Family, KvCacheManager, PoolId};
use crate::nn::{
    BlockTableSpec, RequestSlotSpec, Inputs, InstanceConfig, KvBinding, LayerKv, LinearAttnInputs, LinearLayerState,
    ModelCacheBinder, StepCacheSpec,
};

#[derive(Default)]
pub(crate) struct Qwen35CacheBinder {
    /// Full-attention ordinal -> (pool, layer within that pool).
    pub(crate) attention: Vec<(PoolId, usize)>,
    pub(crate) state: Option<(PoolId, usize)>,
}

impl Qwen35CacheBinder {
    pub(crate) fn step_spec(&self) -> StepCacheSpec {
        let mut spec = StepCacheSpec::default();
        for &(pool, _) in &self.attention {
            if spec.token_slots.contains(&pool) { continue; }
            spec.token_slots.push(pool);
            spec.block_tables.push(BlockTableSpec { pool, prepare_attention: true });
            spec.padding_pages.push(pool);
        }
        if let Some((pool, _)) = self.state {
            spec.request_slots.push(RequestSlotSpec { pool, padding_slot: PAD_STATE_SLOT });
        }
        spec
    }

}

struct Qwen35KvBinding {
    attention: Vec<LayerKv<'static>>,
    state: Option<(PoolId, Vec<LinearLayerState<'static>>)>,
}

impl ModelCacheBinder for Qwen35CacheBinder {
    fn bind(&self, config: &InstanceConfig, manager: &KvCacheManager) -> Result<Box<dyn KvBinding>> {
        let storage = |id: PoolId| {
            manager.pools().get(id.0).map(|pool| pool.spec()).ok_or_else(|| KernelError::InvalidArgument {
                op: "Qwen35CacheBinder::bind", detail: format!("missing pool {}", id.0),
            })
        };
        let mut attention = Vec::with_capacity(self.attention.len());
        for &(pool, layer) in &self.attention {
            let spec = storage(pool)?;
            if spec.family() != Family::Append || spec.core().ratio != 1 || spec.parts().len() != 2 {
                return Err(KernelError::InvalidArgument {
                    op: "Qwen35CacheBinder::bind", detail: format!("pool {} must hold K and V per token", pool.0),
                });
            }
            let key = manager.cache_part_address(pool, layer, 0)?;
            let value = manager.cache_part_address(pool, layer, 1)?;
            attention.push(LayerKv::from_parts(pool, key, value, config)?);
        }
        let mut state = None;
        if let Some((pool, count)) = self.state {
            let spec = storage(pool)?;
            if spec.family() != Family::Rolling || spec.core().ratio != 1 || spec.core().page_tokens != 1
                || spec.parts().len() != 2 || spec.layers() != count || count == 0
            {
                return Err(KernelError::InvalidArgument {
                    op: "Qwen35CacheBinder::bind", detail: format!("pool {} must hold one conv and SSM cell per request", pool.0),
                });
            }
            let mut layers = Vec::with_capacity(count);
            for layer in 0..count {
                let conv = manager.cache_part_address(pool, layer, 0)?;
                let ssm = manager.cache_part_address(pool, layer, 1)?;
                layers.push(LinearLayerState::from_parts(conv, ssm, config.act)?);
            }
            state = Some((pool, layers));
        }
        Ok(Box::new(Qwen35KvBinding { attention, state }))
    }
}

impl KvBinding for Qwen35KvBinding {
    fn bind_inputs<'a>(&'a self, inputs: &mut Inputs<'a>) -> Result<()> {
        inputs.kv_layers = &self.attention;
        if let Some((id, layers)) = &self.state {
            let slots = inputs.cache.request_slots(*id).ok_or_else(|| KernelError::InvalidArgument {
                op: "Qwen35KvBinding::bind_inputs", detail: format!("missing GDN request slots for pool {}", id.0),
            })?;
            inputs.linear = Some(LinearAttnInputs {
                slots_host: slots.host, slots: slots.device,
                pool_size: layers[0].conv.desc.shape.dims[0] as u32, layers,
            });
        }
        Ok(())
    }
}
