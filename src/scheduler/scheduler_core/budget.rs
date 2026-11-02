//! 本批剩余预算与已知范围截短，供 Core 在选入时扣账（设计文档 §4.3、§5）。

use crate::scheduler::policy::Budget;

/// 一个执行批次的剩余预算。按 §5 计费：`[start, end)` 中 prompt 内的位置记 prefill，
/// 其后的位置记 decode，两者之和记 total；每个工作项占一个 request 名额。
/// 投机草稿位置尚未计入（投机关闭时 k = 0）。
#[derive(Clone, Copy, Debug)]
pub(super) struct BudgetLeft {
    total: usize,
    prefill: usize,
    decode: usize,
    requests: usize,
}

impl BudgetLeft {
    pub(super) fn new(budget: Budget) -> Self {
        Self {
            total: budget.total_tokens,
            prefill: budget.prefill_tokens,
            decode: budget.decode_tokens,
            requests: budget.max_requests,
        }
    }

    /// 还能否再选入工作项：total 未用尽且 request 名额未满。
    pub(super) fn has_room(&self) -> bool {
        self.total > 0 && self.requests > 0
    }

    /// 在 `[start, known)` 内为一个工作项计算本批可执行的 end，不扣账。
    ///
    /// 同时受 `max_tokens` 与三项 token 预算约束；prompt 内的计算必须连续完成才能进入
    /// decode 部分。未完成 prompt 的中间边界（end < prompt）向下对齐到 `align`；
    /// prompt 尾段与 prompt 之后的回放允许离格。得不到非空范围时返回 None。
    pub(super) fn clamp_end(
        &self,
        start: usize,
        known: usize,
        prompt: usize,
        max_tokens: usize,
        align: usize,
    ) -> Option<usize> {
        if self.requests == 0 || start >= known || align == 0 {
            return None;
        }
        // 不越过 known，因此不会溢出。
        let mut end = start + (known - start).min(max_tokens).min(self.total);
        if start < prompt {
            let prefill_end = prompt.min(start.saturating_add(self.prefill));
            if end > prefill_end {
                end = if prefill_end < prompt {
                    prefill_end
                } else {
                    end.min(prompt.saturating_add(self.decode))
                };
            }
        } else {
            end = end.min(start.saturating_add(self.decode));
        }
        if end < prompt {
            end -= end % align;
        }
        (end > start).then_some(end)
    }

    /// 扣除 `[start, end)` 的计费并占用一个 request 名额，返回 `(prefill, decode)`。
    /// `end` 必须来自同一状态下的 [`Self::clamp_end`]。
    pub(super) fn charge(&mut self, start: usize, end: usize, prompt: usize) -> (usize, usize) {
        let (prefill, decode) = split_charge(start, end, prompt);
        self.total -= prefill + decode;
        self.prefill -= prefill;
        self.decode -= decode;
        self.requests -= 1;
        (prefill, decode)
    }
}

/// `[start, end)` 中属于 prompt 的位置数与其后的位置数。
pub(super) fn split_charge(start: usize, end: usize, prompt: usize) -> (usize, usize) {
    let prefill = end.min(prompt).saturating_sub(start);
    (prefill, end - start - prefill)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn left(total: usize, prefill: usize, decode: usize, requests: usize) -> BudgetLeft {
        BudgetLeft::new(Budget {
            total_tokens: total,
            prefill_tokens: prefill,
            decode_tokens: decode,
            max_requests: requests,
        })
    }

    #[test]
    fn full_prompt_fits() {
        assert_eq!(
            left(64, 64, 64, 1).clamp_end(0, 5, 5, usize::MAX, 4),
            Some(5)
        );
    }

    #[test]
    fn intermediate_chunk_is_aligned_down() {
        // prefill 预算 6，对齐 4：只能算到 4。
        assert_eq!(
            left(64, 6, 64, 1).clamp_end(0, 10, 10, usize::MAX, 4),
            Some(4)
        );
        // 尾段允许离格。
        assert_eq!(
            left(64, 6, 64, 1).clamp_end(4, 10, 10, usize::MAX, 4),
            Some(10)
        );
        // 对齐后为空则跳过。
        assert_eq!(left(64, 3, 64, 1).clamp_end(0, 10, 10, usize::MAX, 4), None);
    }

    #[test]
    fn decode_part_needs_completed_prompt() {
        // 回放：prompt 4，已知 8。prefill 够、decode 只剩 2。
        assert_eq!(
            left(64, 64, 2, 1).clamp_end(0, 8, 4, usize::MAX, 4),
            Some(6)
        );
        // prefill 不够完成 prompt 时，不进入 decode 部分。
        assert_eq!(
            left(64, 2, 64, 1).clamp_end(0, 8, 6, usize::MAX, 2),
            Some(2)
        );
        // prompt 之后的稳态 decode 只受 decode / total 约束。
        assert_eq!(left(1, 0, 64, 1).clamp_end(8, 9, 4, usize::MAX, 4), Some(9));
        assert_eq!(left(64, 64, 0, 1).clamp_end(8, 9, 4, usize::MAX, 4), None);
    }

    #[test]
    fn total_requests_and_max_tokens_limit() {
        assert_eq!(
            left(3, 64, 64, 1).clamp_end(0, 8, 8, usize::MAX, 1),
            Some(3)
        );
        assert_eq!(left(64, 64, 64, 1).clamp_end(0, 8, 8, 2, 1), Some(2));
        assert_eq!(left(64, 64, 64, 0).clamp_end(0, 8, 8, usize::MAX, 1), None);
    }

    #[test]
    fn charge_splits_prefill_and_decode() {
        let mut l = left(10, 10, 10, 2);
        assert_eq!(l.charge(2, 7, 4), (2, 3));
        assert_eq!((l.total, l.prefill, l.decode, l.requests), (5, 8, 7, 1));
        assert!(l.has_room());
    }
}
