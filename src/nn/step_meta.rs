//! Pack a batch's query rows and the model-declared pool indices into one upload.
//! Token destinations, history pages and request cells are packed independently.
//! Fixed capture capacities determine offsets independently of the live batch.

use core::marker::PhantomData;
use std::ops::Range;

use hal_api::device::DeviceId;
use hal_api::dtype::DType;
use hal_api::error::{KernelError, Result};
use hal_api::ops::attention::{KvLayout, PagedRagged};
use hal_api::shape::{Layout, MAX_RANK, Shape};
use hal_api::tensor::{DevicePtr, TensorDesc, TensorRef};

use crate::kv_cache::{KvPageTable, PoolId};
use super::RequestSlotSpec;

fn invalid(detail: impl Into<String>) -> KernelError {
    KernelError::InvalidArgument { op: "StepMeta", detail: detail.into() }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TableSpec {
    pub pool: PoolId,
    pub page_tokens: usize,
    pub units_per_page: u32,
}

#[derive(Default)]
pub struct CacheRows<'a> {
    tables: Vec<(&'a KvPageTable, usize)>,
    token_ids: Vec<u32>,
}

impl<'a> CacheRows<'a> {
    pub(crate) fn new(seqs: &[(&'a KvPageTable, &'a [u32])], pool_count: usize) -> Result<Self> {
        if seqs.is_empty() { return Err(invalid("empty batch")); }
        let mut rows = Self::default();
        for (i, &(table, ids)) in seqs.iter().enumerate() {
            if table.pool_count() != pool_count || ids.is_empty() || ids.len() > table.tokens() {
                return Err(invalid(format!("sequence {i}: incompatible page table or query length")));
            }
            rows.tables.push((table, ids.len()));
            rows.token_ids.extend_from_slice(ids);
        }
        Ok(rows)
    }

    pub fn token_ids(&self) -> &[u32] { &self.token_ids }
    pub fn tables(&self) -> &[(&'a KvPageTable, usize)] { &self.tables }

    pub(crate) fn layout(&self, specs: &[TableSpec]) -> StepLayout {
        let tables = specs.iter().map(|&spec| {
            let capacity = self.tables.iter().map(|(t, _)| t.tokens().div_ceil(spec.page_tokens)).sum();
            (spec, capacity)
        }).collect();
        StepLayout { rows: self.token_ids.len(), seqs: self.tables.len(), tables }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StepLayout {
    pub rows: usize,
    pub seqs: usize,
    pub tables: Vec<(TableSpec, usize)>,
}

impl StepLayout {
    pub(crate) fn padding_requests(&self, actual: &Self) -> Option<usize> {
        let spare = self.rows.checked_sub(actual.rows)?;
        let capacity = self.seqs.checked_sub(actual.seqs)?;
        let count = if actual.seqs == 0 || self.rows == self.seqs { capacity } else { usize::from(spare > 0) };
        if count > capacity || count > spare || (count == 0 && spare != 0) || self.tables.len() != actual.tables.len() {
            return None;
        }
        for ((spec, limit), (other, used)) in self.tables.iter().zip(&actual.tables) {
            if spec != other { return None; }
            let available = limit.checked_sub(*used)?;
            if count > 0 {
                let short = spare / count;
                let longer = spare % count;
                let pages = (count - longer) * short.div_ceil(spec.page_tokens) + longer * (short + 1).div_ceil(spec.page_tokens);
                if pages > available { return None; }
            }
        }
        Some(count)
    }
}

#[derive(Default, Clone)]
pub(crate) struct Padding {
    pub pages: Vec<(PoolId, u32)>,
}

fn padding_page(padding: Option<&Padding>, pool: PoolId) -> Result<u32> {
    padding.and_then(|p| p.pages.iter().find(|(id, _)| *id == pool))
        .map(|&(_, page)| page)
        .ok_or_else(|| invalid(format!("missing padding page for pool {}", pool.0)))
}

struct TableOffsets {
    spec: TableSpec,
    pages: Range<usize>,
    indptr: Range<usize>,
    last: Range<usize>,
}

pub(crate) struct StepMeta {
    ints: Vec<i32>,
    rows: usize,
    ids: Range<usize>,
    positions: Range<usize>,
    queries: Range<usize>,
    tables: Vec<TableOffsets>,
    token_slots: Vec<(PoolId, Range<usize>)>,
    request_slots: Vec<(PoolId, Range<usize>)>,
}

/// Reserve the bucket capacity while exposing only its live prefix.
fn region(ints: &mut Vec<i32>, capacity: usize, active: usize) -> Range<usize> {
    debug_assert!(active <= capacity);
    let start = ints.len();
    ints.resize(start + capacity.next_multiple_of(4), 0);
    start..start + active
}

impl TableOffsets {
    fn pack(
        ints: &mut Vec<i32>,
        layout: &StepLayout,
        spec: TableSpec,
        capacity: usize,
        rows: &CacheRows<'_>,
        lengths: &[usize],
        padding: Option<&Padding>,
    ) -> Result<Self> {
        let mut pages = region(ints, capacity, capacity);
        let indptr = region(ints, layout.seqs + 1, lengths.len() + 1);
        let last = region(ints, layout.seqs, lengths.len());
        let mut page_count = 0;
        let unit_tokens = spec.page_tokens / spec.units_per_page as usize;
        for (i, &len) in lengths.iter().enumerate() {
            let held;
            if i < rows.tables.len() {
                let table = rows.tables[i].0;
                held = table.tokens();
                let count = held.div_ceil(spec.page_tokens);
                let physical = table.pages(spec.pool.0).get(..count).ok_or_else(|| invalid("incomplete attention page table"))?;
                for &page in physical {
                    ints[pages.start + page_count] = page as i32;
                    page_count += 1;
                }
            } else {
                held = len;
                let page = padding_page(padding, spec.pool)?;
                let count = len.div_ceil(spec.page_tokens);
                ints[pages.start + page_count..pages.start + page_count + count].fill(page as i32);
                page_count += count;
            }
            ints[indptr.start + i + 1] = page_count as i32;
            ints[last.start + i] = (((held - 1) % spec.page_tokens) / unit_tokens + 1) as i32;
        }
        pages.end = pages.start + page_count;
        Ok(Self { spec, pages, indptr, last })
    }
}

fn pack_token_slots(
    ints: &mut Vec<i32>, spec: TableSpec, rows: &CacheRows<'_>, layout: &StepLayout,
    padding_lengths: &[usize], padding: Option<&Padding>,
) -> Result<Range<usize>> {
    let slots = region(ints, 2 * layout.rows, 2 * layout.rows);
    let mut dest = ints[slots.clone()].chunks_exact_mut(2);
    for &(table, len) in &rows.tables {
        for pos in table.tokens() - len..table.tokens() {
            let slot = table.token_slot(spec.pool, pos)?;
            dest.next().unwrap().copy_from_slice(&[slot.page as i32, slot.slot as i32]);
        }
    }
    if !padding_lengths.is_empty() {
        let page = padding_page(padding, spec.pool)?;
        let tokens_per_unit = spec.page_tokens / spec.units_per_page as usize;
        for &len in padding_lengths {
            for pos in 0..len {
                let slot = (pos % spec.page_tokens) / tokens_per_unit;
                dest.next().unwrap().copy_from_slice(&[page as i32, slot as i32]);
            }
        }
    }
    Ok(slots)
}

impl StepMeta {
    pub(crate) fn build(
        layout: &StepLayout, actual: &StepLayout, rows: &CacheRows<'_>,
        token_specs: &[TableSpec], request_specs: &[RequestSlotSpec], padding: Option<&Padding>,
    ) -> Result<Self> {
        let dummy = layout.padding_requests(actual).ok_or_else(|| invalid("batch does not fit the metadata layout"))?;
        let real = rows.tables.len();
        let active = real + dummy;
        let mut ints = Vec::new();
        let ids = region(&mut ints, layout.rows, layout.rows);
        let positions = region(&mut ints, layout.rows, layout.rows);
        let queries = region(&mut ints, layout.seqs + 1, active + 1);
        for (dst, &id) in ints[ids.clone()].iter_mut().zip(&rows.token_ids) {
            *dst = id as i32;
        }
        let mut row = 0;
        for &(table, new) in &rows.tables {
            for pos in table.tokens() - new..table.tokens() {
                ints[positions.start + row] = pos as i32;
                row += 1;
            }
        }
        let spare = layout.rows - row;
        let mut lengths: Vec<_> = rows.tables.iter().map(|&(_, new)| new).collect();
        for i in 0..dummy { lengths.push(spare / dummy + usize::from(i < spare % dummy)); }
        for (i, &len) in lengths.iter().enumerate() {
            ints[queries.start + i + 1] = ints[queries.start + i] + len as i32;
        }

        let mut token_slots = Vec::with_capacity(token_specs.len());
        for &spec in token_specs {
            let slots = pack_token_slots(&mut ints, spec, rows, layout, &lengths[real..], padding)?;
            token_slots.push((spec.pool, slots));
        }

        let mut tables = Vec::with_capacity(layout.tables.len());
        for &(spec, capacity) in &layout.tables {
            tables.push(TableOffsets::pack(&mut ints, layout, spec, capacity, rows, &lengths, padding)?);
        }

        let mut request_slots = Vec::with_capacity(request_specs.len());
        for &RequestSlotSpec { pool, padding_slot } in request_specs {
            let slots = region(&mut ints, layout.seqs, active);
            for (i, &(table, _)) in rows.tables.iter().enumerate() {
                ints[slots.start + i] = table.token_slot(pool, table.tokens() - 1)?.page as i32;
            }
            ints[slots.start + real..slots.end].fill(padding_slot);
            request_slots.push((pool, slots));
        }
        Ok(Self { ints, rows: layout.rows, ids, positions, queries, tables, token_slots, request_slots })
    }

    pub fn ints(&self) -> &[i32] { &self.ints }

    pub fn input(&self, base: DevicePtr, device: DeviceId) -> StepInput<'_> {
        let at = |r: &Range<usize>| DevicePtr { byte_offset: base.byte_offset + r.start * 4, ..base };
        let tensor = |r: &Range<usize>, dims: &[usize]| {
            let mut shape = Shape { rank: dims.len() as u8, dims: [0; MAX_RANK] };
            shape.dims[..dims.len()].copy_from_slice(dims);
            TensorRef { ptr: at(r), desc: TensorDesc { dtype: DType::I32, shape, layout: Layout::Contiguous }, device, lifetime: PhantomData }
        };
        let queries = &self.ints[self.queries.clone()];
        let qo_indptr = at(&self.queries);
        let block_tables = self.tables.iter().map(|t| BlockTable {
            pool: t.spec.pool,
            ragged: PagedRagged {
                qo_indptr_host: queries, qo_indptr, kv_page_indptr_host: &self.ints[t.indptr.clone()],
                kv_last_page_len_host: &self.ints[t.last.clone()], page_indptr: at(&t.indptr),
                page_indices: at(&t.pages), last_page_len: at(&t.last),
                page_size: t.spec.units_per_page, layout: KvLayout::Nhd,
            },
        }).collect();
        let token_slots = self.token_slots.iter().map(|(pool, r)| (*pool, tensor(r, &[self.rows, 2]))).collect();
        let request_slots = self.request_slots.iter().map(|(pool, r)| (*pool, RequestSlots { host: &self.ints[r.clone()], device: at(r) })).collect();
        StepInput { token_ids: tensor(&self.ids, &[self.rows]), positions: tensor(&self.positions, &[self.rows]),
            queries, qo_indptr, rows: self.rows, cache: CacheIndices { token_slots, block_tables, request_slots } }
    }
}

pub struct BlockTable<'a> {
    pub pool: PoolId,
    pub ragged: PagedRagged<'a>,
}

pub struct RequestSlots<'a> {
    pub host: &'a [i32],
    pub device: DevicePtr,
}

pub struct StepInput<'a> {
    pub token_ids: TensorRef<'a>,
    pub positions: TensorRef<'a>,
    pub queries: &'a [i32],
    pub qo_indptr: DevicePtr,
    pub rows: usize,
    pub cache: CacheIndices<'a>,
}

/// The pool-indexed arrays that segments can consume directly.
#[derive(Default)]
pub struct CacheIndices<'a> {
    pub(super) token_slots: Vec<(PoolId, TensorRef<'a>)>,
    pub(super) block_tables: Vec<BlockTable<'a>>,
    request_slots: Vec<(PoolId, RequestSlots<'a>)>,
}

impl<'a> CacheIndices<'a> {
    pub fn token_slots(&self, pool: PoolId) -> Option<TensorRef<'a>> {
        self.token_slots.iter().find(|(id, _)| *id == pool).map(|(_, slots)| *slots)
    }

    pub fn block_table(&self, pool: PoolId) -> Option<PagedRagged<'a>> {
        self.block_tables.iter().find(|t| t.pool == pool).map(|t| PagedRagged { ..t.ragged })
    }

    pub fn request_slots(&self, pool: PoolId) -> Option<&RequestSlots<'a>> {
        self.request_slots.iter().find(|(id, _)| *id == pool).map(|(_, slots)| slots)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(rows: usize, seqs: usize, capacities: [usize; 2]) -> StepLayout {
        let specs = [
            TableSpec { pool: PoolId(1), page_tokens: 2, units_per_page: 2 },
            TableSpec { pool: PoolId(0), page_tokens: 4, units_per_page: 4 },
        ];
        StepLayout { rows, seqs, tables: specs.into_iter().zip(capacities).collect() }
    }

    #[test]
    fn padding_checks_every_pool_capacity() {
        let slot = layout(9, 2, [5, 3]);
        let actual = layout(5, 1, [3, 2]);
        assert_eq!(slot.padding_requests(&actual), Some(1));
        assert_eq!(layout(9, 2, [4, 3]).padding_requests(&actual), None);
        assert_eq!(layout(9, 2, [5, 2]).padding_requests(&actual), None);
        let slot = layout(4, 4, [8, 8]);
        assert_eq!(slot.padding_requests(&layout(2, 2, [6, 6])), Some(2));
        assert_eq!(slot.padding_requests(&layout(3, 2, [6, 6])), None);
        let mixed = layout(8, 6, [16, 16]);
        assert_eq!(mixed.padding_requests(&layout(5, 2, [3, 2])), Some(1));
        assert_eq!(mixed.padding_requests(&layout(8, 3, [5, 3])), Some(0));
    }

    #[test]
    fn capture_packs_independent_aligned_tables_and_model_padding_slots() {
        let rows = CacheRows::default();
        let bucket = layout(9, 2, [5, 3]);
        let empty = layout(0, 0, [0, 0]);
        let padding = Padding { pages: vec![(PoolId(0), 41), (PoolId(1), 37)] };
        let states = [RequestSlotSpec { pool: PoolId(2), padding_slot: -1 }, RequestSlotSpec { pool: PoolId(3), padding_slot: -9 }];
        let token_specs = [bucket.tables[0].0, bucket.tables[1].0];
        let meta = StepMeta::build(&bucket, &empty, &rows, &token_specs, &states, Some(&padding)).unwrap();
        let data = |r: &Range<usize>| &meta.ints[r.clone()];
        assert_eq!(data(&meta.queries), [0, 5, 9]);
        let (a, b) = (&meta.tables[0], &meta.tables[1]);
        assert_eq!(data(&a.pages), [37; 5]);
        assert_eq!(data(&b.pages), [41; 3]);
        assert_eq!(data(&a.indptr), [0, 3, 5]);
        assert_eq!(data(&b.indptr), [0, 2, 3]);
        assert_eq!(data(&a.last), [1, 2]);
        assert_eq!(data(&b.last), [1, 4]);
        assert_eq!(&data(&meta.token_slots[0].1)[..6], [37, 0, 37, 1, 37, 0]);
        assert_eq!(&data(&meta.token_slots[1].1)[..6], [41, 0, 41, 1, 41, 2]);
        assert_eq!(data(&meta.request_slots[0].1), [-1; 2]);
        assert_eq!(data(&meta.request_slots[1].1), [-9; 2]);
        let mut regions = vec![&meta.ids, &meta.positions, &meta.queries];
        regions.extend(meta.token_slots.iter().map(|(_, r)| r));
        for t in &meta.tables { regions.extend([&t.pages, &t.indptr, &t.last]); }
        regions.extend(meta.request_slots.iter().map(|(_, r)| r));
        assert!(regions.iter().all(|r| r.start % 4 == 0));
        assert!(regions.windows(2).all(|p| p[0].end <= p[1].start));

        let history = StepMeta::build(&bucket, &empty, &rows, &[], &[], Some(&padding)).unwrap();
        assert_eq!(history.tables.len(), 2);
        assert!(history.token_slots.is_empty());
        assert!(history.request_slots.is_empty());

        let incomplete = Padding { pages: vec![(PoolId(1), 37)] };
        assert!(StepMeta::build(&bucket, &empty, &rows, &token_specs, &states, Some(&incomplete)).is_err());
    }
}
