//! The device-memory budget of one rank: what is fixed, what the KV cache may map,
//! and whether that is enough for the largest request.
//!
//! The order, which `serve` follows, is the point:
//!
//! 1. weights, then the activation arena (sized once for the step limits) and the
//!    resident plan and graph buffers: all allocated up front;
//! 2. the KV pools reserve address space only, so their size is a *cap on the
//!    physical they may map*, not memory held: what the device still has free, times
//!    `gpu_memory_utilization`, shared out over the pools ([`derive_limits`]);
//! 3. a share of the device ([`premap_bytes`]) is mapped ahead for each pool, so the
//!    first requests find physical already behind their pages; the rest is mapped
//!    when a request needs it;
//! 4. the caps must hold the largest request ([`check`]), or the engine does not
//!    start.

use std::fmt;

use hal_api::memory::MemoryInfo;

use super::{EngineError, EngineResult};
use crate::kv_cache::{Family, KvCacheManager};

const MIB: f64 = (1 << 20) as f64;

/// What the budget needs to know of one KV pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolFacts {
    /// A rolling (state) pool: one cell per sequence, a fixed number by config.
    pub rolling: bool,
    pub page_bytes: usize,
    /// Pages the configuration asked for, which is also all the address space
    /// reserved for it.
    pub limit: usize,
    /// Pages one request of the longest context holds.
    pub for_longest: usize,
    pub reserved: usize,
}

pub(crate) fn pool_facts(manager: &KvCacheManager, limits: &[usize], max_model_len: usize) -> Vec<PoolFacts> {
    manager
        .pools()
        .iter()
        .zip(limits)
        .map(|(pool, &limit)| PoolFacts {
            reserved: pool.allocated(),
            rolling: pool.spec().family() == Family::Rolling,
            page_bytes: pool.page_bytes(),
            limit,
            for_longest: pool.pages_for(max_model_len),
        })
        .collect()
}

/// The pages each pool may hand out: what the configuration asked for, at most what
/// `budget` (bytes) would map if this pool alone used it. The pools share the
/// device's physical memory, so their caps are not shares of it: physical one pool
/// gives back is what another maps next, and a pool that finds the device full
/// refuses the allocation (the scheduler then waits or preempts). With no budget
/// (the device does not say what is free, or the size was given outright) every
/// pool keeps what was asked.
pub(crate) fn derive_limits(pools: &[PoolFacts], budget: Option<u64>) -> Vec<usize> {
    pools
        .iter()
        .map(|p| match budget {
            Some(budget) => p.limit.min((budget / p.page_bytes.max(1) as u64) as usize),
            None => p.limit,
        })
        .collect()
}

/// Bytes to map ahead in each pool: `fraction` of the device's memory, at most the
/// pool's cap, and together at most `budget`. Nothing when the device's size is not
/// known.
pub(crate) fn premap_bytes(pools: &[PoolFacts], limits: &[usize], total: Option<u64>, fraction: f64, budget: Option<u64>) -> Vec<usize> {
    let Some(total) = total else { return vec![0; pools.len()] };
    let share = (total as f64 * fraction.clamp(0.0, 1.0)) as usize;
    let mut bytes: Vec<usize> = pools.iter().zip(limits).map(|(p, &l)| share.min(l.saturating_mul(p.page_bytes))).collect();
    if let Some(budget) = budget {
        let sum: u64 = bytes.iter().map(|&b| b as u64).sum();
        if sum > budget && sum > 0 {
            for b in &mut bytes {
                *b = (*b as f64 * budget as f64 / sum as f64) as usize;
            }
        }
    }
    bytes
}

/// The caps must hold one request of the longest context in every pool (and, when
/// graphs are on, the page their padding rows write), and the budget must
/// hold all the pools' share of it at once. Otherwise the engine could be started
/// and then refuse its largest request.
pub(crate) fn check(pools: &[PoolFacts], limits: &[usize], max_model_len: usize, budget: Option<u64>) -> EngineResult<()> {
    let mut together = 0u64;
    for (i, (p, &limit)) in pools.iter().zip(limits).enumerate() {
        let need = p.for_longest + p.reserved;
        if limit < need {
            return Err(EngineError(format!(
                "kv cache pool {i}: the memory budget allows {limit} pages ({:.0} MiB), one request of max_model_len={max_model_len} \
                 needs {need} ({:.0} MiB); lower max_model_len or max_num_seqs, or raise --gpu-memory-utilization",
                (limit * p.page_bytes) as f64 / MIB,
                (need * p.page_bytes) as f64 / MIB,
            )));
        }
        together += (need * p.page_bytes) as u64;
    }
    match budget {
        Some(budget) if together > budget => Err(EngineError(format!(
            "one request of max_model_len={max_model_len} needs {:.0} MiB of kv cache over all pools, the budget is {:.0} MiB; \
             lower max_model_len, or raise --gpu-memory-utilization",
            together as f64 / MIB,
            budget as f64 / MIB,
        ))),
        _ => Ok(()),
    }
}

/// What the device reports, when it reports something usable.
pub(crate) fn memory(info: hal_api::error::Result<MemoryInfo>) -> Option<MemoryInfo> {
    info.ok().filter(|m| m.total != u64::MAX && m.total > 0)
}

/// What a rank's memory looks like once planned, for the log.
pub(crate) struct Report {
    pub rank: usize,
    pub total: Option<u64>,
    pub free_before_arena: Option<u64>,
    pub free_after_fixed: Option<u64>,
    pub free_after_premap: Option<u64>,
    pub utilization: f64,
    pub budget: Option<u64>,
    pub arena: (usize, usize),
    pub graphs: (usize, usize),
    pub max_model_len: usize,
    pub pools: Vec<(PoolFacts, usize, usize)>,
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mib = |b: u64| format!("{:.0} MiB", b as f64 / MIB);
        let opt = |b: Option<u64>| b.map_or("unknown".into(), mib);
        writeln!(f, "rank {} device memory plan (total {}):", self.rank, opt(self.total))?;
        writeln!(f, "  free before the arena        {}", opt(self.free_before_arena))?;
        writeln!(f, "  activation arena             {} device + {} pinned", mib(self.arena.0 as u64), mib(self.arena.1 as u64))?;
        writeln!(f, "  plan and graph buffers       {} device + {} pinned", mib(self.graphs.0 as u64), mib(self.graphs.1 as u64))?;
        writeln!(f, "  free after the fixed parts   {}", opt(self.free_after_fixed))?;
        writeln!(f, "  kv budget                    {} ({:.0}% of that)", opt(self.budget), self.utilization * 100.0)?;
        for (i, (p, cap, mapped)) in self.pools.iter().enumerate() {
            writeln!(
                f,
                "  kv pool {i} ({}): page {:.2} MiB, address space {} pages, cap {cap} pages = {}, mapped ahead {}; one {}-token request needs {} pages",
                if p.rolling { "state" } else { "append" },
                p.page_bytes as f64 / MIB,
                p.limit,
                mib((cap * p.page_bytes) as u64),
                mib(*mapped as u64),
                self.max_model_len,
                p.for_longest,
            )?;
        }
        write!(f, "  free after mapping ahead     {}", opt(self.free_after_premap))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    fn pools() -> Vec<PoolFacts> {
        vec![
            PoolFacts { rolling: false, page_bytes: 2 << 20, limit: 100_000, for_longest: 256, reserved: 0 },
            PoolFacts { rolling: true, page_bytes: 64 << 20, limit: 40, for_longest: 1, reserved: 0 },
        ]
    }

    #[test]
    fn each_pool_is_capped_by_what_the_budget_would_map_for_it_alone() {
        // 10 GiB: 5120 pages of 2 MiB, 160 slots of 64 MiB, each over the other's use.
        assert_eq!(derive_limits(&pools(), Some(10 * GIB)), vec![5120, 40]);
        assert_eq!(derive_limits(&pools(), Some(GIB)), vec![512, 16]);
    }

    #[test]
    fn a_cap_never_exceeds_what_was_asked() {
        assert_eq!(derive_limits(&pools(), Some(1000 * GIB)), vec![100_000, 40]);
        assert_eq!(derive_limits(&pools(), None), vec![100_000, 40]);
    }

    #[test]
    fn the_caps_must_hold_one_longest_request() {
        let p = pools();
        assert!(check(&p, &[256, 40], 4096, None).is_ok());
        let mut padded = p.clone();
        padded[0].reserved = 1;
        let err = check(&padded, &[256, 40], 4096, None).unwrap_err(); // the graph padding page
        assert!(err.0.contains("pool 0") && err.0.contains("257"), "{err}");
        assert!(check(&p, &[300, 0], 4096, None).is_err(), "the state pool needs a slot");
    }

    #[test]
    fn the_budget_must_hold_one_longest_request_over_all_pools() {
        let p = pools(); // 256 pages of 2 MiB and one slot of 64 MiB: 576 MiB
        assert!(check(&p, &[256, 40], 4096, Some(1 * GIB)).is_ok());
        let err = check(&p, &[256, 40], 4096, Some(512 << 20)).unwrap_err();
        assert!(err.0.contains("576 MiB") && err.0.contains("512 MiB"), "{err}");
    }

    #[test]
    fn mapping_ahead_is_a_share_of_the_device_within_each_cap_and_the_budget() {
        let p = pools();
        let limits = vec![1000, 40]; // 2000 MiB and 2560 MiB
        // 2% of 96 GiB is about 1966 MiB: below the append cap, above nothing else.
        let bytes = premap_bytes(&p, &limits, Some(96 * GIB), 0.02, None);
        assert_eq!(bytes[0], (96.0 * GIB as f64 * 0.02) as usize);
        assert_eq!(bytes[1], bytes[0].min(40 * (64 << 20)));
        // A pool is never warmed past its cap.
        let small = premap_bytes(&p, &[10, 1], Some(96 * GIB), 0.5, None);
        assert_eq!(small, vec![10 * (2 << 20), 64 << 20]);
        // Together they fit the budget.
        let squeezed = premap_bytes(&p, &limits, Some(96 * GIB), 0.02, Some(1 * GIB));
        assert!(squeezed.iter().sum::<usize>() as u64 <= GIB);
        // An unknown device warms nothing.
        assert_eq!(premap_bytes(&p, &limits, None, 0.02, None), vec![0, 0]);
    }
}
