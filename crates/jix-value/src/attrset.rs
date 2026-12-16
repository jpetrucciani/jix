use std::cell::Cell;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

use jix_arena::{ArenaSlice, BumpArena, StringId};

use crate::Value;
use crate::thunk::Thunk;
use crate::value::{AttrSetId, ThunkId};

/// Single key-value entry helper for constructing/iterating attrsets.
#[derive(Clone, Copy, Debug)]
pub struct AttrEntry {
    pub key: StringId,
    pub value: Value,
}

/// Threshold above which `AttrSet` switches from L1-cache-line linear scan
/// (`16 * 4 bytes = 64 bytes`!) to binary search over sorted `StringId`s.
pub const LINEAR_SCAN_THRESHOLD: usize = 16;

/// Threshold at or above which large static `AttrSet`s (`intern_key_slice`) get a
/// bump-allocated open-addressed FxHash index (`u32` slot indices, load factor <= 50%).
pub const HASH_INDEX_THRESHOLD: usize = 1024;

/// Minimum base length and maximum patch length for O(1) lazy Overlay `AttrSet`s (`base // patch`).
pub const OVERLAY_MIN_BASE: usize = 512;
pub const OVERLAY_MAX_PATCH: usize = 1024;
pub const MAX_OVERLAY_DEPTH: u16 = 24;

const OVERLAY_FLAG: u32 = 0x8000_0000;
const LAZY_FLAG: u32 = 0x4000_0000;
const SPECIAL_MASK: u32 = OVERLAY_FLAG | LAZY_FLAG;

#[inline(always)]
pub(crate) fn hash_string_id(k: StringId) -> u32 {
    let x = k.into_u32().wrapping_mul(0x9E37_79B1);
    x ^ (x >> 16)
}

/// Build an open-addressed FxHash table in `arena` mapping `StringId -> index in keys`.
/// Only used for huge static literals (`intern_key_slice`, `len >= HASH_INDEX_THRESHOLD`)
/// that are allocated once and probed repeatedly; dynamic attrsets avoid eager hash-build cost.
#[inline]
pub(crate) fn build_hash_table(
    arena: &BumpArena,
    keys: &[StringId],
) -> (Option<NonNull<u32>>, u32) {
    if keys.len() < HASH_INDEX_THRESHOLD || keys.len() >= 0x2000_0000 {
        return (None, 0);
    }
    let cap = keys.len().saturating_mul(2).next_power_of_two();
    let mask = (cap - 1) as u32;
    let slice = arena.alloc_slice_fill_with(cap, u32::MAX, |table| {
        let m = mask as usize;
        for (i, &k) in keys.iter().enumerate() {
            let mut slot = (hash_string_id(k) as usize) & m;
            while table[slot] != u32::MAX {
                slot = (slot + 1) & m;
            }
            table[slot] = i as u32;
        }
    });
    let (ptr, _) = slice.into_raw_parts();
    (Some(ptr), mask)
}

/// Probe a bump-allocated open-addressed FxHash table for `key`.
///
/// # Safety
/// `hash_ptr` must point to a valid table of length `hash_mask as usize + 1` built from `keys`
/// with at least one `u32::MAX` empty sentinel slot.
#[inline(always)]
pub(crate) unsafe fn probe_hash_table(
    keys: &[StringId],
    hash_ptr: NonNull<u32>,
    hash_mask: u32,
    key: StringId,
) -> Option<usize> {
    let mask = hash_mask as usize;
    let table = hash_ptr.as_ptr();
    let mut slot = (hash_string_id(key) as usize) & mask;
    loop {
        // SAFETY: `slot <= mask` and `table` has `mask + 1` initialized `u32` slots.
        let idx = unsafe { *table.add(slot) };
        if idx == u32::MAX {
            return None;
        }
        let i = idx as usize;
        // SAFETY: every non-MAX entry in `table` is a valid index `< keys.len()`.
        if unsafe { *keys.get_unchecked(i) } == key {
            return Some(i);
        }
        slot = (slot + 1) & mask;
    }
}

/// Shared immutable sorted key slice + optional O(1) hash index for attrsets sharing a shape
/// (`MakeStaticAttrSet`, `mapAttrs`, `zipAttrsWith`, key-preserving `//`).
#[derive(Clone, Copy, Debug)]
pub struct AttrKeyTable {
    pub keys: ArenaSlice<StringId>,
    pub hash_ptr: Option<NonNull<u32>>,
    pub hash_mask: u32,
}

// SAFETY: `AttrKeyTable` only references immutable bump-allocated key & hash arrays
// whose backing `BumpArena` stays alive and unmodified for the lifetime of the `ValueHeap`.
unsafe impl Send for AttrKeyTable {}
unsafe impl Sync for AttrKeyTable {}

impl AttrKeyTable {
    #[inline]
    pub fn empty() -> Self {
        Self {
            keys: ArenaSlice::empty(),
            hash_ptr: None,
            hash_mask: 0,
        }
    }

    #[inline]
    pub fn len(self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.keys.is_empty()
    }
}

/// Lazily materialized flat representation cached inside an `OverlayNode` on first
/// `attrset_keys`/`attrset_values` call (never touched by `attrset_get`/`FrozenHeap`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct MaterializedFlat {
    pub keys: ArenaSlice<StringId>,
    pub values: ArenaSlice<Value>,
    pub hash_ptr: Option<NonNull<u32>>,
    pub hash_mask: u32,
}

/// Bump-allocated O(1) overlay node representing `base // patch` without copying `base`.
///
/// `materialized` caches the flattened `MaterializedFlat` lock-freely via `AtomicPtr`
/// (pointing to a bump-allocated `MaterializedFlat` in `ValueHeap` or a retained `WorkerHeap`
/// arena), so BOTH single-threaded and parallel `WorkerHeap` readers share the exact same
/// materialized flat table without ever copying 30k-entry `pkgs` overlays twice!
#[derive(Debug)]
pub(crate) struct OverlayNode {
    pub base: AttrSetId,
    pub patch: AttrSetId,
    pub materialized: AtomicPtr<MaterializedFlat>,
}

const _: () = assert!(!std::mem::needs_drop::<OverlayNode>());

impl OverlayNode {
    #[inline]
    pub(crate) fn load_materialized(&self) -> Option<MaterializedFlat> {
        let ptr = self.materialized.load(Ordering::Acquire);
        if ptr.is_null() {
            None
        } else {
            // SAFETY: non-null pointers are published via Release from a live `BumpArena`.
            Some(unsafe { *ptr })
        }
    }

    /// Publish `flat` into `self.materialized` via CAS. Returns `(cached_flat, did_publish)`.
    #[inline]
    pub(crate) fn publish_materialized(
        &self,
        arena: &BumpArena,
        flat: MaterializedFlat,
    ) -> (MaterializedFlat, bool) {
        let b = arena.alloc(flat);
        let ptr = b.as_ptr().cast_mut();
        match self.materialized.compare_exchange(
            std::ptr::null_mut(),
            ptr,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => (flat, true),
            Err(existing) => (unsafe { *existing }, false),
        }
    }
}

/// Bump-allocated zero-instantiation lazy attrset node for giant generated files
/// (e.g. `hackage-packages.nix` = 18,000 bindings, `tlpdb.nix`, `python-packages.nix`).
///
/// Key `i` in `key_table.keys` maps to deferred `ChunkId = base_chunk_id + i`.
/// Individual `Thunk` objects are allocated ONLY on first access to key `i` and published
/// atomically into `slots_ptr[i]` (`0` = unmaterialized, non-zero = `Value::thunk(tid).to_bits()`),
/// making on-demand materialization 100% thread-safe across `ValueHeap` and `WorkerHeap`.
#[derive(Debug)]
pub(crate) struct LazyAttrSetNode {
    pub key_table: AttrKeyTable,
    pub base_chunk_id: u32,
    pub upvalues: ArenaSlice<Value>,
    pub with_stack: ArenaSlice<Value>,
    pub slots_ptr: NonNull<AtomicU64>,
    pub materialized: AtomicPtr<MaterializedFlat>,
}

const _: () = assert!(!std::mem::needs_drop::<LazyAttrSetNode>());
const _: () = assert!(
    std::mem::size_of::<AtomicU64>() == std::mem::size_of::<u64>()
        && std::mem::align_of::<AtomicU64>() == std::mem::align_of::<u64>()
);

impl LazyAttrSetNode {
    /// Look up `key` in the shared sorted/hashed `key_table`.
    #[inline(always)]
    pub(crate) fn lookup_idx(&self, key: StringId) -> Option<usize> {
        // SAFETY: `self.key_table.keys` lives in a live `BumpArena`.
        let keys = if self.key_table.keys.is_empty() {
            &[][..]
        } else {
            unsafe {
                std::slice::from_raw_parts(self.key_table.keys.as_ptr(), self.key_table.keys.len())
            }
        };
        if let Some(hp) = self.key_table.hash_ptr {
            // SAFETY: `hp` was built from `keys` with mask `self.key_table.hash_mask`.
            unsafe { probe_hash_table(keys, hp, self.key_table.hash_mask, key) }
        } else if keys.len() < LINEAR_SCAN_THRESHOLD {
            keys.iter().position(|&k| k == key)
        } else {
            keys.binary_search(&key).ok()
        }
    }

    /// Return the `Value` for slot `idx`, lazily allocating a single `Thunk` into `arena`
    /// and CAS-publishing it if not yet materialized. Returns `(value, did_publish_new_slot)`.
    #[inline]
    pub(crate) fn get_or_materialize_slot(&self, arena: &BumpArena, idx: usize) -> (Value, bool) {
        debug_assert!(idx < self.key_table.len());
        // SAFETY: `slots_ptr` points to `key_table.len()` valid `AtomicU64`s in a live arena.
        let slot = unsafe { &*self.slots_ptr.as_ptr().add(idx) };
        let bits = slot.load(Ordering::Acquire);
        if bits != 0 {
            return (Value::from_bits(bits), false);
        }
        self.materialize_slot_slow(arena, idx, slot)
    }

    #[cold]
    #[inline(never)]
    fn materialize_slot_slow(
        &self,
        arena: &BumpArena,
        idx: usize,
        slot: &AtomicU64,
    ) -> (Value, bool) {
        let chunk_id = self.base_chunk_id + (idx as u32);
        let thunk = if self.with_stack.is_empty() && self.upvalues.len() <= 2 {
            // SAFETY: `upvalues` lives in a live `BumpArena`.
            let uvs = if self.upvalues.is_empty() {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts(self.upvalues.as_ptr(), self.upvalues.len()) }
            };
            Thunk::new_inline(chunk_id, uvs)
        } else if self.with_stack.len() == 1 && self.upvalues.len() <= 1 {
            // SAFETY: `upvalues` and `with_stack` live in a live `BumpArena`.
            let uvs = if self.upvalues.is_empty() {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts(self.upvalues.as_ptr(), self.upvalues.len()) }
            };
            let with_env = unsafe { *self.with_stack.as_ptr() };
            Thunk::new_inline_with1(chunk_id, uvs, with_env)
        } else {
            Thunk::new(chunk_id, self.upvalues, self.with_stack)
        };
        let b = arena.alloc(thunk);
        // SAFETY: `b` points to a freshly arena-allocated `Thunk`.
        let tid = ThunkId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) });
        let new_val = Value::thunk(tid);
        let new_bits = new_val.to_bits();
        debug_assert_ne!(new_bits, 0);
        match slot.compare_exchange(0, new_bits, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => (new_val, true),
            Err(existing) => (Value::from_bits(existing), false),
        }
    }

    /// Materialize all slots into a contiguous `ArenaSlice<Value>` in `arena` (only when
    /// enumerating all values, e.g. `attrValues`, `mapAttrs`, or large `//` merge), caching the
    /// result lock-freely via `self.materialized` so repeated calls never reallocate!
    #[cold]
    #[inline(never)]
    pub(crate) fn materialize_all(&self, arena: &BumpArena) -> (MaterializedFlat, bool) {
        let cached = self.materialized.load(Ordering::Acquire);
        if !cached.is_null() {
            return (unsafe { *cached }, false);
        }
        let n = self.key_table.len();
        let mut any_published = false;
        // SAFETY: closure initializes all `n` slots before returning.
        let vals_slice = unsafe {
            arena.alloc_slice_uninit_with(n, |ptr: *mut Value| {
                for i in 0..n {
                    let (v, pubd) = self.get_or_materialize_slot(arena, i);
                    any_published |= pubd;
                    ptr.add(i).write(v);
                }
            })
        };
        let flat = MaterializedFlat {
            keys: self.key_table.keys,
            values: vals_slice,
            hash_ptr: self.key_table.hash_ptr,
            hash_mask: self.key_table.hash_mask,
        };
        let b = arena.alloc(flat);
        let ptr = b.as_ptr().cast_mut();
        match self.materialized.compare_exchange(
            std::ptr::null_mut(),
            ptr,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => (flat, true),
            Err(existing) => (unsafe { *existing }, any_published),
        }
    }
}

/// Zero-`HashMap`, 40-byte Struct-of-Arrays (SoA) attribute set stored directly in `BumpArena`.
///
/// Supports two representations in the same 40-byte, 8-byte-aligned footprint (including inline
/// `origin_slot` for `builtins.unsafeGetAttrPos`, eliminating the separate `Vec<AttrSetOrigin>`):
/// - **Flat** (`hash_mask_or_flag & OVERLAY_FLAG == 0`):
///   - `keys_or_overlay`: contiguous `StringId`-sorted `u32` slice (16 keys fit in ONE 64B cache line).
///   - `vals_ptr`: parallel 8-byte NaN-boxed `Value` slice.
///   - `hash_ptr` / `hash_mask`: optional open-addressed FxHash table for large static literals (`O(1)`).
/// - **Overlay** (`hash_mask_or_flag & OVERLAY_FLAG != 0`):
///   - `keys_or_overlay`: pointer to bump-allocated `OverlayNode` (`base // patch`).
///   - `len`: precomputed exact unique key count.
///   - `hash_mask_or_flag & !OVERLAY_FLAG`: overlay chain depth (`1..=MAX_OVERLAY_DEPTH`).
#[derive(Debug)]
#[repr(C)]
pub struct AttrSet {
    keys_or_overlay: NonNull<u8>,
    vals_ptr: NonNull<Value>,
    hash_ptr: Option<NonNull<u32>>,
    len: u32,
    hash_mask_or_flag: u32,
    origin_slot: Cell<u32>,
}

pub const ATTRSET_KEYS_OFFSET: i32 = std::mem::offset_of!(AttrSet, keys_or_overlay) as i32;
pub const ATTRSET_VALS_OFFSET: i32 = std::mem::offset_of!(AttrSet, vals_ptr) as i32;
pub const ATTRSET_LEN_OFFSET: i32 = std::mem::offset_of!(AttrSet, len) as i32;
pub const ATTRSET_FLAG_OFFSET: i32 = std::mem::offset_of!(AttrSet, hash_mask_or_flag) as i32;
pub const ATTRSET_SPECIAL_MASK: u32 = SPECIAL_MASK;

const _: () = assert!(std::mem::size_of::<AttrSet>() == 40);
const _: () = assert!(std::mem::align_of::<AttrSet>() == 8);
const _: () = assert!(!std::mem::needs_drop::<AttrSet>());

impl AttrSet {
    #[inline]
    pub fn empty() -> Self {
        Self {
            keys_or_overlay: NonNull::dangling(),
            vals_ptr: NonNull::dangling(),
            hash_ptr: None,
            len: 0,
            hash_mask_or_flag: 0,
            origin_slot: Cell::new(0),
        }
    }

    #[inline]
    pub fn flat(
        keys: ArenaSlice<StringId>,
        values: ArenaSlice<Value>,
        hash_ptr: Option<NonNull<u32>>,
        hash_mask: u32,
    ) -> Self {
        let (kptr, klen) = keys.into_raw_parts();
        let (vptr, vlen) = values.into_raw_parts();
        debug_assert_eq!(klen, vlen);
        debug_assert_eq!(hash_mask & SPECIAL_MASK, 0);
        Self {
            keys_or_overlay: kptr.cast::<u8>(),
            vals_ptr: vptr,
            hash_ptr,
            len: klen,
            hash_mask_or_flag: hash_mask,
            origin_slot: Cell::new(0),
        }
    }

    #[inline]
    pub(crate) fn overlay(node_ptr: NonNull<OverlayNode>, len: u32, depth: u16) -> Self {
        Self {
            keys_or_overlay: node_ptr.cast::<u8>(),
            vals_ptr: NonNull::dangling(),
            hash_ptr: None,
            len,
            hash_mask_or_flag: OVERLAY_FLAG | (depth as u32),
            origin_slot: Cell::new(0),
        }
    }

    #[inline]
    pub(crate) fn lazy(node_ptr: NonNull<LazyAttrSetNode>, len: u32) -> Self {
        Self {
            keys_or_overlay: node_ptr.cast::<u8>(),
            vals_ptr: NonNull::dangling(),
            hash_ptr: None,
            len,
            hash_mask_or_flag: LAZY_FLAG,
            origin_slot: Cell::new(0),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub(crate) fn origin_slot(&self) -> u32 {
        self.origin_slot.get()
    }

    #[inline(always)]
    pub(crate) fn set_origin_slot(&self, slot: u32) {
        self.origin_slot.set(slot);
    }

    #[inline(always)]
    pub(crate) fn is_flat(&self) -> bool {
        (self.hash_mask_or_flag & SPECIAL_MASK) == 0
    }

    #[inline(always)]
    pub(crate) fn is_overlay(&self) -> bool {
        (self.hash_mask_or_flag & OVERLAY_FLAG) != 0
    }

    #[inline(always)]
    pub(crate) fn is_lazy(&self) -> bool {
        (self.hash_mask_or_flag & LAZY_FLAG) != 0
    }

    #[inline(always)]
    pub(crate) fn overlay_depth(&self) -> u16 {
        if self.is_overlay() {
            (self.hash_mask_or_flag & !SPECIAL_MASK) as u16
        } else {
            0
        }
    }

    /// Return the `OverlayNode` reference for an Overlay `AttrSet`.
    ///
    /// # Safety
    /// `self.is_overlay()` must be true and `self` must belong to a live `BumpArena`.
    #[inline(always)]
    pub(crate) unsafe fn overlay_node<'a>(&self) -> &'a OverlayNode {
        debug_assert!(self.is_overlay());
        unsafe { self.keys_or_overlay.cast::<OverlayNode>().as_ref() }
    }

    /// Return the `LazyAttrSetNode` reference for a Lazy `AttrSet`.
    ///
    /// # Safety
    /// `self.is_lazy()` must be true and `self` must belong to a live `BumpArena`.
    #[inline(always)]
    pub(crate) unsafe fn lazy_node<'a>(&self) -> &'a LazyAttrSetNode {
        debug_assert!(self.is_lazy());
        unsafe { self.keys_or_overlay.cast::<LazyAttrSetNode>().as_ref() }
    }

    #[inline(always)]
    pub(crate) fn flat_keys_slice(&self) -> ArenaSlice<StringId> {
        debug_assert!(self.is_flat());
        // SAFETY: constructed from a valid `ArenaSlice<StringId>`.
        unsafe { ArenaSlice::from_raw_parts(self.keys_or_overlay.cast::<StringId>(), self.len) }
    }

    #[inline(always)]
    pub(crate) fn flat_values_slice(&self) -> ArenaSlice<Value> {
        debug_assert!(self.is_flat());
        // SAFETY: constructed from a valid `ArenaSlice<Value>`.
        unsafe { ArenaSlice::from_raw_parts(self.vals_ptr, self.len) }
    }

    #[inline(always)]
    pub(crate) fn flat_hash(&self) -> (Option<NonNull<u32>>, u32) {
        debug_assert!(self.is_flat());
        (self.hash_ptr, self.hash_mask_or_flag)
    }

    #[inline(always)]
    pub(crate) fn flat_keys_raw_addr(&self) -> u64 {
        debug_assert!(self.is_flat());
        self.keys_or_overlay.as_ptr() as usize as u64
    }

    #[inline(always)]
    pub(crate) fn flat_key_table(&self) -> AttrKeyTable {
        debug_assert!(self.is_flat());
        AttrKeyTable {
            keys: self.flat_keys_slice(),
            hash_ptr: self.hash_ptr,
            hash_mask: self.hash_mask_or_flag,
        }
    }
}

/// 8-byte-aligned bump-allocated `(StringId, ctx_id)` pair for strings with non-empty Nix context.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(8))]
pub(crate) struct CtxString {
    pub string_id: StringId,
    pub ctx_id: u32,
}

const _: () = assert!(std::mem::size_of::<CtxString>() == 8);
const _: () = assert!(std::mem::align_of::<CtxString>() == 8);

/// 16-byte bump-allocated non-interned long string (`> 128` bytes), bypassing `ThreadedRodeo`
/// while preserving arbitrary Nix string context IDs.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(8))]
pub(crate) struct ArenaString {
    pub ptr: NonNull<u8>,
    pub len: u32,
    pub ctx_id: u32,
}

const _: () = assert!(std::mem::size_of::<ArenaString>() == 16);
const _: () = assert!(std::mem::align_of::<ArenaString>() == 8);

/// Compact 24-byte runtime closure object (shrunk from 40B by packing `uv_len`/`ws_len`).
#[derive(Clone, Copy, Debug)]
pub struct Closure {
    pub chunk_id: u32,
    upvalues_len: u16,
    with_len: u16,
    upvalues_ptr: NonNull<Value>,
    with_ptr: NonNull<Value>,
}

const _: () = assert!(std::mem::size_of::<Closure>() == 24);

impl Closure {
    #[inline]
    pub fn new(chunk_id: u32, upvalues: ArenaSlice<Value>, with_stack: ArenaSlice<Value>) -> Self {
        let (upvalues_ptr, uv_len) = upvalues.into_raw_parts();
        let (with_ptr, ws_len) = with_stack.into_raw_parts();
        debug_assert!(uv_len <= u16::MAX as u32 && ws_len <= u16::MAX as u32);
        Self {
            chunk_id,
            upvalues_len: uv_len as u16,
            with_len: ws_len as u16,
            upvalues_ptr,
            with_ptr,
        }
    }

    #[inline]
    pub fn upvalues_slice(self) -> ArenaSlice<Value> {
        // SAFETY: constructed from a valid `ArenaSlice<Value>`.
        unsafe { ArenaSlice::from_raw_parts(self.upvalues_ptr, self.upvalues_len as u32) }
    }

    #[inline]
    pub fn with_stack_slice(self) -> ArenaSlice<Value> {
        // SAFETY: constructed from a valid `ArenaSlice<Value>`.
        unsafe { ArenaSlice::from_raw_parts(self.with_ptr, self.with_len as u32) }
    }
}

/// Partially applied curried builtin.
#[derive(Clone, Copy, Debug)]
pub struct PartialBuiltin {
    pub builtin_id: u16,
    pub args: ArenaSlice<Value>,
}
