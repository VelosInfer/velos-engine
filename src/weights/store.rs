//! The two ends of loading: where resident tensors go, and where the engine
//! finds them.

use std::collections::HashMap;

use hal_api::tensor::TensorRef;

use super::{HostTensor, TensorMeta, WeightError, WeightResult};

/// Receives each resident tensor as a component's `load_weights` produces it —
/// already this rank's share, in the form the engine's block consumes.
pub trait WeightStore {
    /// Stores resident tensor `meta`: calls `fill` once with a buffer of exactly
    /// `meta.nbytes()` bytes — the store's own destination (host memory here; a
    /// staging buffer bound for the device slab in the weight daemon) — for the
    /// caller to write the tensor into. Components write their slices straight
    /// from the mapped checkpoint into it, so no intermediate tensor is built.
    fn store_tensor(&mut self, meta: TensorMeta, fill: &mut dyn FnMut(&mut [u8])) -> WeightResult<()>;
}

/// The engine's view of the resident tensors, on the device, by name.
pub trait WeightLookup {
    fn lookup_tensor(&self, name: &str) -> WeightResult<TensorRef<'_>>;
}

/// Checks that every tensor of `meta` is in `w` with that dtype and shape.
pub fn check_weights_meta(meta: &[TensorMeta], w: &dyn WeightLookup) -> WeightResult<()> {
    for m in meta {
        let t = w.lookup_tensor(&m.name)?;
        let shape = &t.desc.shape.dims[..t.desc.shape.rank as usize];
        if t.desc.dtype != m.dtype || shape != m.shape.as_slice() {
            return Err(WeightError(format!(
                "resident `{}` is {:?} {shape:?}, the model expects {:?} {:?}",
                m.name, t.desc.dtype, m.dtype, m.shape
            )));
        }
    }
    Ok(())
}

/// Keeps the tensors in host memory, in order (tests, inspection). Refuses a
/// repeated name.
impl WeightStore for Vec<HostTensor> {
    fn store_tensor(&mut self, meta: TensorMeta, fill: &mut dyn FnMut(&mut [u8])) -> WeightResult<()> {
        if self.iter().any(|t| t.meta.name == meta.name) {
            return Err(WeightError(format!("`{}` stored twice", meta.name)));
        }
        let mut data = vec![0u8; meta.nbytes()];
        fill(&mut data);
        self.push(HostTensor { meta, data });
        Ok(())
    }
}

/// Resident tensors held in a plain map (tests, small tools).
impl WeightLookup for HashMap<String, TensorRef<'_>> {
    fn lookup_tensor(&self, name: &str) -> WeightResult<TensorRef<'_>> {
        self.get(name).copied().ok_or_else(|| WeightError(format!("no resident tensor `{name}`")))
    }
}

#[cfg(test)]
mod tests {
    use hal_api::dtype::DType;

    use super::*;

    fn meta(name: &str) -> TensorMeta {
        TensorMeta { name: name.into(), dtype: DType::U8, shape: vec![4] }
    }

    #[test]
    fn vec_store_fills_a_buffer_of_the_right_size_in_order() {
        let mut v: Vec<HostTensor> = Vec::new();
        let store: &mut dyn WeightStore = &mut v;
        store.store_tensor(meta("a"), &mut |d| d.copy_from_slice(&[1, 2, 3, 4])).unwrap();
        store.store_tensor(meta("b"), &mut |d| d.fill(9)).unwrap();
        assert!(store.store_tensor(meta("a"), &mut |_| {}).unwrap_err().0.contains("`a` stored twice"));
        assert_eq!(v.iter().map(|t| (t.meta.name.as_str(), t.data.clone())).collect::<Vec<_>>(), [
            ("a", vec![1, 2, 3, 4]),
            ("b", vec![9; 4])
        ]);
    }

    #[test]
    fn map_lookup_names_a_missing_tensor() {
        let map: HashMap<String, TensorRef<'_>> = HashMap::new();
        assert!(map.lookup_tensor("layers.0.x").unwrap_err().0.contains("`layers.0.x`"));
    }
}
