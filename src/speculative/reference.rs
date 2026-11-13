//! Small synthetic CPU model for reproducible V6 contract validation.
//! It executes embedding, causal convolution, delta-state updates and dense
//! logits. Its deterministic cyclic weights are fixtures, not Qwen checkpoints.

use crate::scheduler::types::{InterfaceResult, TokenId};
use super::{TargetModel, TargetRow};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FixtureState {
    pub kv: Vec<[f32; 4]>,
    pub conv: [f32; 3],
    pub delta: [f32; 4],
}

#[derive(Clone, Copy)]
pub struct CpuFixtureModel;

impl TargetModel for CpuFixtureModel {
    type State = FixtureState;
    fn vocab_size(&self) -> usize { 4 }
    fn initial_state(&self) -> FixtureState { FixtureState::default() }
    fn forward(&self, state: &mut FixtureState, token: TokenId, position: usize)
        -> InterfaceResult<TargetRow>
    {
        if token >= 4 || position != state.kv.len() {
            return Err("fixture token or position mismatch".into());
        }
        let mut embedding = [0.0f32; 4];
        embedding[token as usize] = 1.0;
        let conv = state.conv[0] * 0.2 + state.conv[1] * 0.3
            + state.conv[2] * 0.5 + token as f32 * 0.1;
        state.conv.rotate_left(1);
        state.conv[2] = token as f32 * 0.1;
        let mut hidden = [0.0f32; 4];
        for i in 0..4 {
            let key = embedding[i] + 0.125;
            let value = conv + embedding[(i + 1) % 4];
            state.delta[i] = 0.9 * state.delta[i] + 0.2 * key * (value - key * state.delta[i]);
            hidden[i] = embedding[i] + 0.1 * state.delta[i] + 0.01 * conv;
        }
        state.kv.push(hidden);
        let logits = (0..4).map(|out| {
            hidden.iter().enumerate().map(|(i, &h)| {
                let weight = if out == (i + 1) % 4 { 8.0 } else { -0.5 };
                weight * h
            }).sum()
        }).collect();
        Ok(TargetRow { hidden: hidden.to_vec(), logits })
    }
}
