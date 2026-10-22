//! Random resident weights: fill a [`WeightStore`] with finite random values
//! of each tensor's dtype, for running a model with no checkpoint (a server
//! started standalone, or a test). The daemon's real loading path is
//! unaffected — this is just another producer into the same `WeightStore`.

use hal_api::dtype::DType;

use super::{TensorMeta, WeightResult, WeightStore};

/// A small deterministic generator (xorshift64*), so a run repeats.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform in `[lo, hi)`.
    fn uniform(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32)
    }
}

/// `x` as BF16 (truncated), little-endian.
fn bf16(x: f32) -> [u8; 2] {
    let b = x.to_bits().to_le_bytes();
    [b[2], b[3]]
}

/// Stores every tensor of `layout` into `out` with random, finite values of
/// its dtype — BF16 in `[-0.5, 0.5)`, F32 (block scales and the like) in
/// `[0.001, 0.01)`, FP8 E4M3 with magnitudes below 2. Deterministic in
/// `seed`. Panics on a dtype it has no fill for (the model asked for a
/// resident dtype this stand-in does not synthesise).
pub fn store_random(layout: &[TensorMeta], out: &mut dyn WeightStore, seed: u64) -> WeightResult<()> {
    let mut rng = Rng::new(seed);
    for meta in layout {
        let dtype = meta.dtype;
        out.store_tensor(meta.clone(), &mut |dst| match dtype {
            DType::Bf16 => {
                for b in dst.chunks_exact_mut(2) {
                    b.copy_from_slice(&bf16(rng.uniform(-0.5, 0.5)));
                }
            }
            DType::F32 => {
                for b in dst.chunks_exact_mut(4) {
                    b.copy_from_slice(&rng.uniform(0.001, 0.01).to_le_bytes());
                }
            }
            // Sign, 4 exponent bits, 3 mantissa bits: capping the exponent's
            // top bit keeps clear of NaN (S.1111.111) and of large values.
            DType::F8E4M3 => dst.iter_mut().for_each(|b| *b = (rng.next_u64() as u8) & 0b1011_1111),
            other => panic!("no random fill for {other:?} (`{}`)", meta.name),
        })?;
    }
    Ok(())
}
