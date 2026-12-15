//! A lane shares its arena, padding and plan buffers across serial steps.
//! Stream, executor and recordings are selected as one indivisible target.
use super::*;
use hal_api::tensor::DevicePtr;

pub(crate) struct TargetConfig {
    pub id: TargetId,
    pub stream: Arc<dyn Stream>,
    pub strategies: StrategyConfig,
}

pub(super) struct ExecutionTarget {
    pub id: TargetId,
    // Release the recordings before their context-owning stream.
    pub strategies: StrategyTable,
    pub exec: Executor,
    pub stream: Arc<dyn Stream>,
}

impl ExecutionTarget {
    pub(super) fn build(ctx: &Arc<dyn DeviceContext>, configs: Vec<TargetConfig>) -> Result<Vec<Self>> {
        let first = configs.first().ok_or_else(|| invalid("runner.targets", "no execution targets".into()))?;
        let lane = first.id.lane;
        for (i, config) in configs.iter().enumerate() {
            if config.stream.device() != ctx.device()
                || config.id.lane != lane
                || configs[..i].iter().any(|other| other.id == config.id)
            {
                return Err(invalid("runner.targets", format!("invalid or duplicate target {:?}", config.id)));
            }
        }
        Ok(configs
            .into_iter()
            .map(|c| Self {
                id: c.id,
                strategies: StrategyTable::from_config(c.strategies),
                exec: Executor::new(ctx.clone(), c.stream.clone()),
                stream: c.stream,
            })
            .collect())
    }
}

pub(crate) struct PreparedSeq {
    pub table: KvPageTable,
    pub tokens: Vec<u32>,
    pub sample: Option<SamplingParams>,
}

pub(crate) struct PreparedBatch {
    pub seqs: Vec<PreparedSeq>,
    pub clears: Vec<(DevicePtr, usize)>,
}

impl<'w> ModelRunner<'w> {
    pub(crate) fn for_lane(
        ctx: Arc<dyn DeviceContext>,
        model: Model<'w>,
        kv: &mut KvCacheManager,
        limits: StepLimits,
        targets: Vec<TargetConfig>,
    ) -> Result<Self> {
        Self::build(ctx, model, kv, limits, Groups::default(), targets, None)
    }

    pub(super) fn target(&self) -> &ExecutionTarget {
        &self.targets[self.current]
    }

    pub(crate) fn execute_on(
        &mut self,
        id: TargetId,
        batch: &PreparedBatch,
    ) -> core::result::Result<StepOutput, StepError> {
        self.current = self
            .targets
            .iter()
            .position(|t| t.id == id)
            .ok_or_else(|| StepError::new(format!("unknown execution target {id:?}")))?;
        let stream = self.target().stream.clone();
        let _binding = stream.enter_context()?;
        let seqs: Vec<_> = batch
            .seqs
            .iter()
            .map(|seq| SeqStep { table: &seq.table, tokens: &seq.tokens, sample: seq.sample })
            .collect();
        self.run_seqs(&seqs, |_| {
            for &(dst, bytes) in &batch.clears {
                stream.memset_d8(dst, 0, bytes)?;
            }
            Ok(())
        })
        .map_err(StepError::from)
    }
}

#[cfg(test)]
impl ModelRunner<'_> {
    pub(crate) fn has_recording(&self, id: TargetId, bs: usize) -> bool {
        self.targets.iter().find(|t| t.id == id).is_some_and(|t| {
            t.strategies.entries.iter().any(|s| {
                s.spec.shape.max_requests == bs && s.slot.as_ref().is_some_and(|slot| slot.recording.is_some())
            })
        })
    }
}
