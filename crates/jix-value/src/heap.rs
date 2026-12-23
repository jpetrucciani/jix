use std::cell::Cell;
use std::ptr::NonNull;
use std::slice;
use std::sync::atomic::{AtomicPtr, AtomicU64};

use jix_arena::{ArenaSlice, BumpArena, Interner, StringId};

use crate::attrset::{
    ArenaString, AttrEntry, AttrKeyTable, AttrSet, Closure, CtxString, LINEAR_SCAN_THRESHOLD,
    LazyAttrSetNode, MAX_OVERLAY_DEPTH, MaterializedFlat, OVERLAY_MAX_PATCH, OVERLAY_MIN_BASE,
    OverlayNode, PartialBuiltin, build_hash_table, probe_hash_table,
};
use crate::context::StringContextTable;
use crate::thunk::{ClaimOutcome, Thunk};
use crate::value::{
    ArenaStringId, AttrSetId, BigIntId, ClosureId, CtxStringId, ListId, PartialBuiltinId, PathId,
    ThunkId, Value,
};

/// Strings longer than this threshold bypass the global `ThreadedRodeo` interner and live
/// directly in `BumpArena` / `WorkerHeap` (eliminating hashing & contention on large build
/// scripts, `options.json`, `/etc` files, and `toJSON` / `concatStringsSep` outputs, while
/// still deduplicating repeated short/medium strings like store paths and compiler flags).
pub const ARENA_STR_THRESHOLD: usize = 512;

#[inline(always)]
unsafe fn arena_slice<'a, T>(s: ArenaSlice<T>) -> &'a [T] {
    if s.is_empty() {
        &[]
    } else {
        unsafe { slice::from_raw_parts(s.as_ptr(), s.len()) }
    }
}

#[inline(always)]
unsafe fn arena_str<'a>(s: ArenaSlice<u8>) -> &'a str {
    unsafe { std::str::from_utf8_unchecked(arena_slice(s)) }
}

/// Evaluation heap combining a `BumpArena` for zero-GC region allocation,
/// direct 8-byte-aligned bump-arena pointers inside NaN-boxed `Value`s (zero handle tables!),
/// compact SoA `AttrSet`s with O(1) lazy overlays, and an out-of-band `StringContextTable`.
pub struct ValueHeap {
    arena: BumpArena,
    /// Retained thread-local `BumpArena`s from parallel worker batches so all direct pointers
    /// allocated by workers remain valid for the lifetime of `ValueHeap`.
    worker_arenas: Vec<BumpArena>,
    pub contexts: StringContextTable,
    /// Reusable scratch buffers to avoid heap `Vec` malloc/free on `//`,
    /// `intersectAttrs`, and `removeAttrs`.
    scratch_keys: Vec<StringId>,
    scratch_vals: Vec<Value>,
    stats: HeapStats,
}

impl Default for ValueHeap {
    fn default() -> Self {
        Self::new()
    }
}

impl ValueHeap {
    pub fn new() -> Self {
        Self::with_capacity(64 * 1024)
    }

    pub fn with_capacity(arena_bytes: usize) -> Self {
        Self {
            arena: BumpArena::with_capacity(arena_bytes),
            worker_arenas: Vec::new(),
            contexts: StringContextTable::new(),
            scratch_keys: Vec::with_capacity(64),
            scratch_vals: Vec::with_capacity(64),
            stats: HeapStats::default(),
        }
    }

    /// Retain thread-local worker `BumpArena`s after a parallel evaluation batch so any direct
    /// pointers published into shared thunks remain valid until `self` is dropped.
    pub fn absorb_worker_arenas(&mut self, arenas: Vec<BumpArena>) {
        self.worker_arenas.extend(arenas);
    }

    #[inline(always)]
    fn push_attrset(&mut self, set: AttrSet) -> AttrSetId {
        self.stats.attrsets += 1;
        let b = self.arena.alloc(set);
        // SAFETY: `ArenaBox::as_ptr` is non-null and 8-byte aligned.
        AttrSetId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) })
    }

    #[inline(always)]
    fn push_thunk(&mut self, thunk: Thunk) -> ThunkId {
        self.stats.thunks += 1;
        let b = self.arena.alloc(thunk);
        ThunkId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) })
    }

    #[inline(always)]
    fn push_closure(&mut self, closure: Closure) -> ClosureId {
        self.stats.closures += 1;
        let b = self.arena.alloc(closure);
        ClosureId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) })
    }

    #[inline(always)]
    fn push_list_slice(&mut self, slice: ArenaSlice<Value>) -> ListId {
        self.stats.lists += 1;
        let b = self.arena.alloc(slice);
        ListId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) })
    }

    #[inline(always)]
    fn attrset_ref(&self, id: AttrSetId) -> &AttrSet {
        // SAFETY: `id` points to a live `AttrSet` in `self.arena` or `self.worker_arenas`.
        unsafe { &*id.as_ptr::<AttrSet>() }
    }

    #[inline(always)]
    fn thunk_ref(&self, id: ThunkId) -> &Thunk {
        // SAFETY: `id` points to a live `Thunk` in `self.arena` or `self.worker_arenas`.
        unsafe { &*id.as_ptr::<Thunk>() }
    }

    #[inline(always)]
    fn closure_ref(&self, id: ClosureId) -> &Closure {
        // SAFETY: `id` points to a live `Closure` in `self.arena` or `self.worker_arenas`.
        unsafe { &*id.as_ptr::<Closure>() }
    }

    // --- NaN-boxed Int & String helpers ---

    /// Construct a `Value` for any `i64` (inline 47-bit fast path; rare >47-bit boxed).
    #[inline]
    pub fn make_int(&mut self, n: i64) -> Value {
        if let Some(v) = Value::try_inline_int(n) {
            v
        } else {
            let b = self.arena.alloc(n);
            let id = BigIntId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) });
            Value::big_int(id)
        }
    }

    /// Extract full `i64` from a `Value` (inline fast path or boxed lookup).
    #[inline]
    pub fn get_int(&self, v: Value) -> Option<i64> {
        if let Some(n) = v.as_inline_int() {
            Some(n)
        } else {
            v.as_big_int().map(|id| unsafe { *id.as_ptr::<i64>() })
        }
    }

    /// Construct a string `Value` (inline fast path when `ctx_id == 0`).
    #[inline]
    pub fn make_string(&mut self, id: StringId, ctx_id: u32) -> Value {
        if ctx_id == 0 {
            Value::string_plain(id)
        } else {
            let b = self.arena.alloc(CtxString {
                string_id: id,
                ctx_id,
            });
            let cid =
                CtxStringId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) });
            Value::string_with_ctx(cid)
        }
    }

    /// Construct a string `Value` from `&str`: short strings (`<= 128` bytes) are interned
    /// in `Interner`; long strings (`> 128` bytes) are bump-allocated directly in `BumpArena`
    /// with ZERO interner hashing or lock contention!
    #[inline]
    pub fn make_str(&mut self, s: &str, ctx_id: u32, interner: &Interner) -> Value {
        if s.len() <= ARENA_STR_THRESHOLD {
            let sid = interner.intern(s);
            self.make_string(sid, ctx_id)
        } else {
            self.stats.arena_str_bytes += s.len();
            let slice = self.arena.alloc_str(s);
            let (ptr, len) = slice.into_raw_parts();
            let b = self.arena.alloc(ArenaString { ptr, len, ctx_id });
            let aid =
                ArenaStringId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) });
            Value::arena_string(aid)
        }
    }

    /// Extract `(&str, ctx_id)` from any string `Value` with ZERO interning!
    #[inline]
    pub fn get_str<'a>(&'a self, v: Value, interner: &'a Interner) -> Option<(&'a str, u32)> {
        if let Some(sid) = v.as_plain_string() {
            Some((interner.resolve(sid), 0))
        } else if let Some(cid) = v.as_ctx_string() {
            let cs = unsafe { *cid.as_ptr::<CtxString>() };
            Some((interner.resolve(cs.string_id), cs.ctx_id))
        } else if let Some(aid) = v.as_arena_string() {
            let a = unsafe { *aid.as_ptr::<ArenaString>() };
            let slice = unsafe { ArenaSlice::from_raw_parts(a.ptr, a.len) };
            Some((unsafe { arena_str(slice) }, a.ctx_id))
        } else {
            None
        }
    }

    /// Extract `(ArenaSlice<u8>, ctx_id)` if `v` is an arena-backed long string (`> 128` bytes).
    #[inline]
    pub fn get_arena_string(&self, v: Value) -> Option<(ArenaSlice<u8>, u32)> {
        v.as_arena_string().map(|aid| {
            let a = unsafe { *aid.as_ptr::<ArenaString>() };
            let slice = unsafe { ArenaSlice::from_raw_parts(a.ptr, a.len) };
            (slice, a.ctx_id)
        })
    }

    /// Extract `(StringId, ctx_id)` from any string `Value`, lazily interning only if `v` is
    /// an arena-backed long string (`> 128` bytes, e.g. when used as a dynamic attrset key).
    #[inline]
    pub fn get_string(&self, v: Value, interner: &Interner) -> Option<(StringId, u32)> {
        if let Some(sid) = v.as_plain_string() {
            Some((sid, 0))
        } else if let Some(cid) = v.as_ctx_string() {
            let cs = unsafe { *cid.as_ptr::<CtxString>() };
            Some((cs.string_id, cs.ctx_id))
        } else if let Some(aid) = v.as_arena_string() {
            let a = unsafe { *aid.as_ptr::<ArenaString>() };
            let slice = unsafe { ArenaSlice::from_raw_parts(a.ptr, a.len) };
            let s = unsafe { arena_str(slice) };
            Some((interner.intern(s), a.ctx_id))
        } else {
            None
        }
    }

    /// Replace the string context of `v` without copying or interning its bytes.
    #[inline]
    pub fn with_string_ctx(&mut self, v: Value, new_ctx_id: u32) -> Option<Value> {
        if let Some(sid) = v.as_plain_string() {
            Some(self.make_string(sid, new_ctx_id))
        } else if let Some(cid) = v.as_ctx_string() {
            let cs = unsafe { *cid.as_ptr::<CtxString>() };
            Some(self.make_string(cs.string_id, new_ctx_id))
        } else if let Some(aid) = v.as_arena_string() {
            let a = unsafe { *aid.as_ptr::<ArenaString>() };
            if a.ctx_id == new_ctx_id {
                return Some(v);
            }
            let b = self.arena.alloc(ArenaString {
                ptr: a.ptr,
                len: a.len,
                ctx_id: new_ctx_id,
            });
            let new_aid =
                ArenaStringId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) });
            Some(Value::arena_string(new_aid))
        } else {
            None
        }
    }

    /// Exact Nix string value equality (O(1) `StringId` comparison for interned strings;
    /// byte comparison when either string is arena-backed).
    #[inline]
    pub fn strings_equal(&self, a: Value, b: Value, interner: &Interner) -> bool {
        if let (Some(sa), Some(sb)) = (a.as_plain_string(), b.as_plain_string()) {
            return sa == sb;
        }
        let a_id = a.as_plain_string().or_else(|| {
            a.as_ctx_string()
                .map(|c| unsafe { (*c.as_ptr::<CtxString>()).string_id })
        });
        let b_id = b.as_plain_string().or_else(|| {
            b.as_ctx_string()
                .map(|c| unsafe { (*c.as_ptr::<CtxString>()).string_id })
        });
        if let (Some(sa), Some(sb)) = (a_id, b_id) {
            return sa == sb;
        }
        match (self.get_str(a, interner), self.get_str(b, interner)) {
            (Some((sa, _)), Some((sb, _))) => sa == sb,
            _ => false,
        }
    }

    // --- Paths ---

    pub fn alloc_path(&mut self, path: &str) -> PathId {
        let slice = self.arena.alloc_str(path);
        self.stats.paths += 1;
        let b = self.arena.alloc(slice);
        PathId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) })
    }

    #[inline]
    pub fn path(&self, id: PathId) -> &str {
        // SAFETY: `id` points to a live `ArenaSlice<u8>` allocated via `alloc_str`.
        let slice = unsafe { *id.as_ptr::<ArenaSlice<u8>>() };
        unsafe { arena_str(slice) }
    }

    // --- Lists ---

    pub fn alloc_list(&mut self, elems: &[Value]) -> ListId {
        self.stats.list_alloc_bytes += std::mem::size_of_val(elems);
        let slice = self.arena.alloc_slice_copy(elems);
        self.push_list_slice(slice)
    }

    /// Concatenate two lists (`l1 ++ l2`) directly into the arena (single copy, zero scratch buffer).
    pub fn alloc_list_concat(&mut self, l1: ListId, l2: ListId) -> ListId {
        let s1_handle = unsafe { *l1.as_ptr::<ArenaSlice<Value>>() };
        let s2_handle = unsafe { *l2.as_ptr::<ArenaSlice<Value>>() };
        if s1_handle.is_empty() {
            return l2;
        }
        if s2_handle.is_empty() {
            return l1;
        }
        // SAFETY: handles were allocated from live arenas.
        let s1 = unsafe { arena_slice(s1_handle) };
        let s2 = unsafe { arena_slice(s2_handle) };
        self.stats.list_concat_bytes += (s1.len() + s2.len()) * std::mem::size_of::<Value>();
        let slice = self.arena.alloc_slice_concat(s1, s2);
        self.push_list_slice(slice)
    }

    #[inline]
    pub fn list(&self, id: ListId) -> &[Value] {
        // SAFETY: `id` points to a live `ArenaSlice<Value>`.
        let slice = unsafe { *id.as_ptr::<ArenaSlice<Value>>() };
        unsafe { arena_slice(slice) }
    }

    /// Return `tail` of a non-empty list in `O(1)` with ZERO element copies or heap allocations!
    #[inline]
    pub fn alloc_list_tail(&mut self, id: ListId) -> Option<ListId> {
        let slice = unsafe { *id.as_ptr::<ArenaSlice<Value>>() };
        let tail = slice.slice_from(1)?;
        Some(self.push_list_slice(tail))
    }

    // --- SoA AttrSets (zero HashMap, zero Drop, O(1) lazy Overlays, direct bump pointers!) ---

    #[inline(always)]
    pub fn attrset_origin_slot(&self, id: AttrSetId) -> u32 {
        self.attrset_ref(id).origin_slot()
    }

    #[inline(always)]
    pub fn set_attrset_origin_slot(&self, id: AttrSetId, slot: u32) {
        self.attrset_ref(id).set_origin_slot(slot);
    }

    #[inline]
    fn ensure_flat(&self, set: &AttrSet) -> MaterializedFlat {
        if set.is_flat() {
            let (hash_ptr, hash_mask) = set.flat_hash();
            return MaterializedFlat {
                keys: set.flat_keys_slice(),
                values: set.flat_values_slice(),
                hash_ptr,
                hash_mask,
            };
        }
        if set.is_lazy() {
            // SAFETY: `set.is_lazy()` is true and `node` lives in a live arena.
            return unsafe { set.lazy_node() }.materialize_all(&self.arena).0;
        }
        self.materialize_overlay(set)
    }

    #[cold]
    #[inline(never)]
    fn materialize_overlay(&self, set: &AttrSet) -> MaterializedFlat {
        // SAFETY: `set.is_overlay()` is true and `node` was allocated in a live arena.
        let top_node = unsafe { set.overlay_node() };
        if let Some(flat) = top_node.load_materialized() {
            return flat;
        }

        // Collect overlay patches from newest to oldest until we hit a Flat/Lazy base or
        // an already-materialized intermediate overlay.
        let mut patches: [Option<AttrSetId>; MAX_OVERLAY_DEPTH as usize] =
            [None; MAX_OVERLAY_DEPTH as usize];
        let mut npatches = 0usize;
        let mut cur = set;
        let base_flat = loop {
            if cur.is_flat() {
                let (hash_ptr, hash_mask) = cur.flat_hash();
                break MaterializedFlat {
                    keys: cur.flat_keys_slice(),
                    values: cur.flat_values_slice(),
                    hash_ptr,
                    hash_mask,
                };
            }
            if cur.is_lazy() {
                break unsafe { cur.lazy_node() }.materialize_all(&self.arena).0;
            }
            let node = unsafe { cur.overlay_node() };
            if let Some(flat) = node.load_materialized() {
                break flat;
            }
            patches[npatches] = Some(node.patch);
            npatches += 1;
            cur = self.attrset_ref(node.base);
        };

        // SAFETY: `base_flat` slices were allocated from live arenas.
        let bk = unsafe { arena_slice(base_flat.keys) };
        let bv = unsafe { arena_slice(base_flat.values) };

        // Build deduplicated sorted patch list (newest patch wins on duplicate keys).
        let (pk_vec, pv_vec): (Vec<StringId>, Vec<Value>) = if npatches == 1 {
            let pset = self.attrset_ref(patches[0].unwrap());
            let pflat = self.ensure_flat(pset);
            let pk = unsafe { arena_slice(pflat.keys) };
            let pv = unsafe { arena_slice(pflat.values) };
            (pk.to_vec(), pv.to_vec())
        } else {
            let mut merged_patches: Vec<(StringId, u16, Value)> = Vec::new();
            // `patches[0]` is newest (layer = npatches), `patches[npatches - 1]` is oldest (layer = 1).
            for (idx, pid_opt) in patches[..npatches].iter().enumerate() {
                let pid = pid_opt.unwrap();
                let layer = (npatches - idx) as u16;
                let pset = self.attrset_ref(pid);
                let pflat = self.ensure_flat(pset);
                let pk = unsafe { arena_slice(pflat.keys) };
                let pv = unsafe { arena_slice(pflat.values) };
                for (&k, &v) in pk.iter().zip(pv.iter()) {
                    merged_patches.push((k, layer, v));
                }
            }
            // Sort by key ascending, then layer DESCENDING so the newest patch comes first.
            merged_patches.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
            let mut pk = Vec::with_capacity(merged_patches.len());
            let mut pv = Vec::with_capacity(merged_patches.len());
            for (k, _, v) in merged_patches {
                if pk.last() != Some(&k) {
                    pk.push(k);
                    pv.push(v);
                }
            }
            (pk, pv)
        };

        let target_len = set.len();
        let keys_unchanged = target_len == bk.len();
        let (keys_slice, vals_slice, hash_ptr, hash_mask) = if keys_unchanged {
            // All patch keys already exist in `base_flat`: single memcpy + patch in place + reuse keys & hash!
            let vals_slice = self.arena.alloc_slice_copy_with(bv, |dst| {
                let mut lo = 0usize;
                for (&k, &v) in pk_vec.iter().zip(pv_vec.iter()) {
                    let rel = bk[lo..]
                        .binary_search(&k)
                        .expect("overlay key exists in base");
                    let pos = lo + rel;
                    dst[pos] = v;
                    lo = pos + 1;
                }
            });
            (
                base_flat.keys,
                vals_slice,
                base_flat.hash_ptr,
                base_flat.hash_mask,
            )
        } else {
            // Merge sorted `bk`/`bv` and `pk_vec`/`pv_vec` directly into exact-sized arena slices.
            let mut out_k = Vec::with_capacity(target_len);
            let mut out_v = Vec::with_capacity(target_len);
            let (mut i, mut j) = (0usize, 0usize);
            while i < bk.len() && j < pk_vec.len() {
                if bk[i] < pk_vec[j] {
                    out_k.push(bk[i]);
                    out_v.push(bv[i]);
                    i += 1;
                } else if pk_vec[j] < bk[i] {
                    out_k.push(pk_vec[j]);
                    out_v.push(pv_vec[j]);
                    j += 1;
                } else {
                    out_k.push(pk_vec[j]);
                    out_v.push(pv_vec[j]);
                    i += 1;
                    j += 1;
                }
            }
            if i < bk.len() {
                out_k.extend_from_slice(&bk[i..]);
                out_v.extend_from_slice(&bv[i..]);
            }
            if j < pk_vec.len() {
                out_k.extend_from_slice(&pk_vec[j..]);
                out_v.extend_from_slice(&pv_vec[j..]);
            }
            debug_assert_eq!(out_k.len(), target_len);
            let keys_slice = self.arena.alloc_slice_copy(&out_k);
            let vals_slice = self.arena.alloc_slice_copy(&out_v);
            (keys_slice, vals_slice, None, 0)
        };

        let flat = MaterializedFlat {
            keys: keys_slice,
            values: vals_slice,
            hash_ptr,
            hash_mask,
        };
        let (cached, _) = top_node.publish_materialized(&self.arena, flat);
        cached
    }

    /// Allocate an attrset from unsorted entries. Sorts by `StringId` into SoA slices.
    pub fn alloc_attrset(&mut self, mut entries: Vec<AttrEntry>) -> AttrSetId {
        entries.sort_unstable_by_key(|e| e.key);
        self.alloc_attrset_sorted(&entries)
    }

    /// Allocate an attrset from already `StringId`-sorted `AttrEntry` slice (single copy into arena).
    pub fn alloc_attrset_sorted(&mut self, entries: &[AttrEntry]) -> AttrSetId {
        if entries.is_empty() {
            return self.push_attrset(AttrSet::empty());
        }
        let n = entries.len();
        // SAFETY: both closures initialize all `n` elements before returning.
        let keys_slice = unsafe {
            self.arena.alloc_slice_uninit_with(n, |ptr: *mut StringId| {
                for (i, e) in entries.iter().enumerate() {
                    ptr.add(i).write(e.key);
                }
            })
        };
        let vals_slice = unsafe {
            self.arena.alloc_slice_uninit_with(n, |ptr: *mut Value| {
                for (i, e) in entries.iter().enumerate() {
                    ptr.add(i).write(e.value);
                }
            })
        };
        self.push_attrset(AttrSet::flat(keys_slice, vals_slice, None, 0))
    }

    /// Intern a sorted key slice (+ optional O(1) hash index) into the arena once so repeated
    /// `MakeStaticAttrSet` executions share both keys AND hash table with zero copying.
    #[inline]
    pub fn intern_key_slice(&mut self, keys: &[StringId]) -> AttrKeyTable {
        let keys_slice = self.arena.alloc_slice_copy(keys);
        let (hash_ptr, hash_mask) = build_hash_table(&self.arena, keys);
        AttrKeyTable {
            keys: keys_slice,
            hash_ptr,
            hash_mask,
        }
    }

    /// Return the underlying immutable `AttrKeyTable` (keys + optional hash index) for sharing
    /// across attrsets with identical shapes (e.g. `builtins.mapAttrs`, `zipAttrsWith`).
    #[inline]
    pub fn attrset_keys_slice(&self, id: AttrSetId) -> AttrKeyTable {
        let set = self.attrset_ref(id);
        if set.is_flat() {
            return set.flat_key_table();
        }
        if set.is_lazy() {
            return unsafe { set.lazy_node() }.key_table;
        }
        let flat = self.materialize_overlay(set);
        AttrKeyTable {
            keys: flat.keys,
            hash_ptr: flat.hash_ptr,
            hash_mask: flat.hash_mask,
        }
    }

    /// Allocate a zero-instantiation lazy attrset backed by contiguous deferred `ChunkId`s
    /// (`base_chunk_id .. base_chunk_id + key_table.len()`), sharing ONE upvalue slice and
    /// materializing individual `Thunk`s on first attribute access.
    pub fn alloc_lazy_attrset(
        &mut self,
        key_table: AttrKeyTable,
        base_chunk_id: u32,
        upvalues: &[Value],
        with_stack: ArenaSlice<Value>,
    ) -> AttrSetId {
        let len = key_table.len();
        let uvs = self.arena.alloc_slice_copy(upvalues);
        let slots_raw = self.arena.alloc_slice_fill_with(len, 0u64, |_| {});
        let (slots_u64_ptr, _) = slots_raw.into_raw_parts();
        let node_box = self.arena.alloc(LazyAttrSetNode {
            key_table,
            base_chunk_id,
            upvalues: uvs,
            with_stack,
            slots_ptr: slots_u64_ptr.cast::<AtomicU64>(),
            materialized: AtomicPtr::new(std::ptr::null_mut()),
        });
        let node_ptr = unsafe { NonNull::new_unchecked(node_box.as_ptr().cast_mut()) };
        self.push_attrset(AttrSet::lazy(node_ptr, len as u32))
    }

    /// Allocate an attrset reusing an existing immutable `AttrKeyTable` (zero key copy & zero hash rebuild!).
    #[inline]
    pub fn alloc_attrset_with_keys(&mut self, keys: AttrKeyTable, values: &[Value]) -> AttrSetId {
        debug_assert_eq!(keys.len(), values.len());
        let vals_slice = self.arena.alloc_slice_copy(values);
        self.push_attrset(AttrSet::flat(
            keys.keys,
            vals_slice,
            keys.hash_ptr,
            keys.hash_mask,
        ))
    }

    /// Allocate an attrset reusing a sorted `AttrKeyTable`, reordering `values` by `perm`
    /// directly into the arena (single copy, zero scratch buffer).
    pub fn alloc_attrset_with_keys_permuted(
        &mut self,
        keys: AttrKeyTable,
        values: &[Value],
        perm: &[u16],
    ) -> AttrSetId {
        debug_assert_eq!(keys.len(), perm.len());
        // SAFETY: closure initializes all `perm.len()` elements before returning.
        let vals_slice = unsafe {
            self.arena
                .alloc_slice_uninit_with(perm.len(), |ptr: *mut Value| {
                    for (i, &src_idx) in perm.iter().enumerate() {
                        ptr.add(i).write(values[src_idx as usize]);
                    }
                })
        };
        self.push_attrset(AttrSet::flat(
            keys.keys,
            vals_slice,
            keys.hash_ptr,
            keys.hash_mask,
        ))
    }

    /// Direct zero-copy SoA attrset allocation from parallel `StringId`-sorted keys and values!
    #[inline]
    pub fn alloc_attrset_soa(&mut self, keys: &[StringId], values: &[Value]) -> AttrSetId {
        debug_assert_eq!(keys.len(), values.len());
        let keys_slice = self.arena.alloc_slice_copy(keys);
        let vals_slice = self.arena.alloc_slice_copy(values);
        self.push_attrset(AttrSet::flat(keys_slice, vals_slice, None, 0))
    }

    #[inline]
    pub fn attrset_keys(&self, id: AttrSetId) -> &[StringId] {
        let set = self.attrset_ref(id);
        if set.is_flat() {
            return unsafe { arena_slice(set.flat_keys_slice()) };
        }
        if set.is_lazy() {
            return unsafe { arena_slice(set.lazy_node().key_table.keys) };
        }
        let flat = self.materialize_overlay(set);
        unsafe { arena_slice(flat.keys) }
    }

    #[inline]
    pub fn attrset_values(&self, id: AttrSetId) -> &[Value] {
        let set = self.attrset_ref(id);
        if set.is_flat() {
            return unsafe { arena_slice(set.flat_values_slice()) };
        }
        if set.is_lazy() {
            let flat = unsafe { set.lazy_node() }.materialize_all(&self.arena).0;
            return unsafe { arena_slice(flat.values) };
        }
        let flat = self.materialize_overlay(set);
        unsafe { arena_slice(flat.values) }
    }

    /// Return a `Vec<AttrEntry>` snapshot (for builtins that mutate `self` while iterating).
    pub fn attrset_entries_vec(&self, id: AttrSetId) -> Vec<AttrEntry> {
        let set = self.attrset_ref(id);
        let flat = self.ensure_flat(set);
        let keys = unsafe { arena_slice(flat.keys) };
        let vals = unsafe { arena_slice(flat.values) };
        keys.iter()
            .zip(vals.iter())
            .map(|(&key, &value)| AttrEntry { key, value })
            .collect()
    }

    #[inline]
    pub fn attrset_len(&self, id: AttrSetId) -> usize {
        self.attrset_ref(id).len()
    }

    #[inline(always)]
    fn flat_get_with_idx(&self, set: &AttrSet, key: StringId) -> Option<(usize, Value)> {
        debug_assert!(set.is_flat());
        let keys = unsafe { arena_slice(set.flat_keys_slice()) };
        let vals = unsafe { arena_slice(set.flat_values_slice()) };
        let (hash_ptr, hash_mask) = set.flat_hash();
        if let Some(hp) = hash_ptr {
            // SAFETY: `hp` was built from `keys` with mask `hash_mask`.
            let idx = unsafe { probe_hash_table(keys, hp, hash_mask, key)? };
            return Some((idx, unsafe { *vals.get_unchecked(idx) }));
        }
        if keys.len() < LINEAR_SCAN_THRESHOLD {
            for (i, &k) in keys.iter().enumerate() {
                if k == key {
                    return Some((i, vals[i]));
                }
            }
            None
        } else {
            let idx = keys.binary_search(&key).ok()?;
            Some((idx, vals[idx]))
        }
    }

    #[inline]
    fn lazy_get_with_idx(&self, set: &AttrSet, key: StringId) -> Option<(usize, Value)> {
        debug_assert!(set.is_lazy());
        let node = unsafe { set.lazy_node() };
        let idx = node.lookup_idx(key)?;
        let (val, _) = node.get_or_materialize_slot(&self.arena, idx);
        Some((idx, val))
    }

    /// Lookup across an Overlay chain (supports Flat or Lazy base and Flat or Lazy patches!).
    #[inline]
    fn overlay_get<'a>(&'a self, mut set: &'a AttrSet, key: StringId) -> Option<Value> {
        while set.is_overlay() {
            // SAFETY: `set.is_overlay()` is true and `node` is immutable for `base`/`patch`.
            let node = unsafe { set.overlay_node() };
            let patch = self.attrset_ref(node.patch);
            let hit = if patch.is_flat() {
                self.flat_get_with_idx(patch, key).map(|(_, v)| v)
            } else if patch.is_lazy() {
                self.lazy_get_with_idx(patch, key).map(|(_, v)| v)
            } else {
                self.overlay_get(patch, key)
            };
            if let Some(v) = hit {
                return Some(v);
            }
            set = self.attrset_ref(node.base);
        }
        if set.is_lazy() {
            self.lazy_get_with_idx(set, key).map(|(_, v)| v)
        } else {
            self.flat_get_with_idx(set, key).map(|(_, v)| v)
        }
    }

    /// Zero-materialization key membership test (never allocates thunks inside `LazyAttrSet`s!).
    #[inline]
    pub fn attrset_contains_key(&self, id: AttrSetId, key: StringId) -> bool {
        let mut set = self.attrset_ref(id);
        while set.is_overlay() {
            let node = unsafe { set.overlay_node() };
            if self.attrset_contains_key(node.patch, key) {
                return true;
            }
            set = self.attrset_ref(node.base);
        }
        if set.is_lazy() {
            return unsafe { set.lazy_node() }.lookup_idx(key).is_some();
        }
        self.flat_get_with_idx(set, key).is_some()
    }

    /// Cache-line linear scan (< 16), binary search (16..), or O(1) hash probe for large static sets.
    #[inline]
    pub fn attrset_get_with_idx(&self, id: AttrSetId, key: StringId) -> Option<(usize, Value)> {
        let set = self.attrset_ref(id);
        if set.is_flat() {
            return self.flat_get_with_idx(set, key);
        }
        if set.is_lazy() {
            return self.lazy_get_with_idx(set, key);
        }
        let flat = self.materialize_overlay(set);
        let keys = unsafe { arena_slice(flat.keys) };
        let vals = unsafe { arena_slice(flat.values) };
        if let Some(hp) = flat.hash_ptr {
            let idx = unsafe { probe_hash_table(keys, hp, flat.hash_mask, key)? };
            Some((idx, vals[idx]))
        } else {
            let idx = keys.binary_search(&key).ok()?;
            Some((idx, vals[idx]))
        }
    }

    /// Fast inline-cached lookup: probes `hint_idx` first (1 `u32` compare!).
    #[inline]
    pub fn attrset_get_cached(
        &self,
        id: AttrSetId,
        key: StringId,
        hint_idx: usize,
    ) -> Option<(usize, Value)> {
        let set = self.attrset_ref(id);
        if set.is_flat() {
            let keys = unsafe { arena_slice(set.flat_keys_slice()) };
            if keys.get(hint_idx) == Some(&key) {
                let vals = unsafe { arena_slice(set.flat_values_slice()) };
                return Some((hint_idx, vals[hint_idx]));
            }
            return self.flat_get_with_idx(set, key);
        }
        self.attrset_get_with_idx(id, key)
    }

    /// 2-entry Polymorphic Inline Cache (PIC) lookup: probes two recent slot indices before
    /// falling back to O(1) hash probe / linear scan / binary search.
    #[inline]
    pub fn attrset_get_pic(
        &self,
        id: AttrSetId,
        key: StringId,
        ic: &mut (u16, u16),
    ) -> Option<Value> {
        let set = self.attrset_ref(id);
        if !set.is_flat() {
            return if set.is_lazy() {
                self.lazy_get_with_idx(set, key).map(|(_, v)| v)
            } else {
                self.overlay_get(set, key)
            };
        }
        let keys = unsafe { arena_slice(set.flat_keys_slice()) };
        let i0 = ic.0 as usize;
        if keys.get(i0) == Some(&key) {
            let vals = unsafe { arena_slice(set.flat_values_slice()) };
            return Some(vals[i0]);
        }
        let i1 = ic.1 as usize;
        if i1 != i0 && keys.get(i1) == Some(&key) {
            // Promote secondary hit to primary slot
            ic.1 = ic.0;
            ic.0 = i1 as u16;
            let vals = unsafe { arena_slice(set.flat_values_slice()) };
            return Some(vals[i1]);
        }
        let (idx, val) = self.flat_get_with_idx(set, key)?;
        if idx <= u16::MAX as usize {
            ic.1 = ic.0;
            ic.0 = idx as u16;
        }
        Some(val)
    }

    /// Zero-materialization key membership test with 2-entry PIC for flat attrsets
    /// (never allocates thunks inside `LazyAttrSet`s!).
    #[inline]
    pub fn attrset_contains_key_pic(
        &self,
        id: AttrSetId,
        key: StringId,
        ic: &mut (u16, u16),
    ) -> bool {
        let set = self.attrset_ref(id);
        if !set.is_flat() {
            return self.attrset_contains_key(id, key);
        }
        let keys = unsafe { arena_slice(set.flat_keys_slice()) };
        let i0 = ic.0 as usize;
        if keys.get(i0) == Some(&key) {
            return true;
        }
        let i1 = ic.1 as usize;
        if i1 != i0 && keys.get(i1) == Some(&key) {
            ic.1 = ic.0;
            ic.0 = i1 as u16;
            return true;
        }
        if let Some((idx, _)) = self.flat_get_with_idx(set, key) {
            if idx <= u16::MAX as usize {
                ic.1 = ic.0;
                ic.0 = idx as u16;
            }
            true
        } else {
            false
        }
    }

    #[inline]
    pub fn attrset_get(&self, id: AttrSetId, key: StringId) -> Option<Value> {
        let set = self.attrset_ref(id);
        if set.is_flat() {
            return self.flat_get_with_idx(set, key).map(|(_, v)| v);
        }
        if set.is_lazy() {
            return self.lazy_get_with_idx(set, key).map(|(_, v)| v);
        }
        self.overlay_get(set, key)
    }

    /// Return `(keys_ptr_addr, len, slot_or_u32_max)` for non-empty flat `AttrSet`s so Tier-1
    /// Value-JIT inline shape PICs can validate `(keys_ptr, len)` in native code without a C-ABI call.
    /// `slot == u32::MAX` encodes a cached negative hit (`key` is definitely absent from this shape).
    #[inline]
    pub fn attrset_flat_shape(&self, id: AttrSetId, key: StringId) -> Option<(u64, u32, u32)> {
        let set = self.attrset_ref(id);
        if !set.is_flat() || set.is_empty() {
            return None;
        }
        let idx = match self.flat_get_with_idx(set, key) {
            Some((i, _)) => i as u32,
            None => u32::MAX,
        };
        Some((set.flat_keys_raw_addr(), set.len() as u32, idx))
    }

    /// Merge two attrsets (`lhs // rhs`, right-biased).
    pub fn attrset_update(&mut self, lhs: AttrSetId, rhs: AttrSetId) -> AttrSetId {
        let lset = self.attrset_ref(lhs);
        let rset = self.attrset_ref(rhs);
        if lset.is_empty() {
            return rhs;
        }
        if rset.is_empty() {
            return lhs;
        }

        // O(1) Lazy Overlay fast path: `large_base // patch` (supports BOTH flat and lazy patches!)
        // Uses `attrset_contains_key` when either side is lazy so ZERO untouched thunks are materialized.
        if (rset.is_flat() || rset.is_lazy())
            && rset.len() <= OVERLAY_MAX_PATCH
            && lset.len() >= OVERLAY_MIN_BASE
            && lset.len() >= rset.len().saturating_mul(2)
            && lset.overlay_depth() < MAX_OVERLAY_DEPTH
        {
            let mut new_keys = 0u32;
            let mut all_identical = rset.is_flat() && !lset.is_lazy();
            if rset.is_flat() && !lset.is_lazy() {
                let rk = unsafe { arena_slice(rset.flat_keys_slice()) };
                let rv = unsafe { arena_slice(rset.flat_values_slice()) };
                for (&k, &v) in rk.iter().zip(rv.iter()) {
                    match self.attrset_get(lhs, k) {
                        Some(existing) => {
                            if !existing.identical(v) {
                                all_identical = false;
                            }
                        }
                        None => {
                            all_identical = false;
                            new_keys += 1;
                        }
                    }
                }
            } else {
                let rk = if rset.is_flat() {
                    unsafe { arena_slice(rset.flat_keys_slice()) }
                } else {
                    unsafe { arena_slice(rset.lazy_node().key_table.keys) }
                };
                for &k in rk {
                    if !self.attrset_contains_key(lhs, k) {
                        new_keys += 1;
                    }
                }
            }
            if all_identical {
                return lhs;
            }
            let new_len = (lset.len() as u32)
                .checked_add(new_keys)
                .expect("attrset length overflow");
            let depth = lset.overlay_depth() + 1;
            let node_box = self.arena.alloc(OverlayNode {
                base: lhs,
                patch: rhs,
                materialized: AtomicPtr::new(std::ptr::null_mut()),
            });
            let node_ptr = NonNull::new(node_box.as_ptr().cast_mut()).expect("non-null arena box");
            return self.push_attrset(AttrSet::overlay(node_ptr, new_len, depth));
        }

        let lflat = self.ensure_flat(lset);
        let rflat = self.ensure_flat(rset);
        let lk = unsafe { arena_slice(lflat.keys) };
        let rk = unsafe { arena_slice(rflat.keys) };
        let lv = unsafe { arena_slice(lflat.values) };
        let rv = unsafe { arena_slice(rflat.values) };
        self.stats.attrset_update_bytes += (lk.len() + rk.len()) * 12;

        // Fast path: single-key override on an existing key -> single direct memcpy + patch
        if rk.len() == 1 {
            let target = rk[0];
            let pos_opt = if let Some(hp) = lflat.hash_ptr {
                unsafe { probe_hash_table(lk, hp, lflat.hash_mask, target) }
            } else {
                lk.binary_search(&target).ok()
            };
            if let Some(pos) = pos_opt {
                if lv[pos].identical(rv[0]) {
                    return lhs;
                }
                let vals_slice = self.arena.alloc_slice_copy_with(lv, |dst| {
                    dst[pos] = rv[0];
                });
                return self.push_attrset(AttrSet::flat(
                    lflat.keys,
                    vals_slice,
                    lflat.hash_ptr,
                    lflat.hash_mask,
                ));
            }
        }

        // Fast path: small overlay (`rk.len() <= 64`) on a much larger base
        if rk.len() <= 64 && lk.len() >= rk.len() * 16 {
            let mut positions = [(0usize, false); 64];
            let mut lo = 0usize;
            let mut all_exist = true;
            for (j, &k) in rk.iter().enumerate() {
                match lk[lo..].binary_search(&k) {
                    Ok(rel) => {
                        let pos = lo + rel;
                        positions[j] = (pos, true);
                        lo = pos + 1;
                    }
                    Err(rel) => {
                        let pos = lo + rel;
                        positions[j] = (pos, false);
                        lo = pos;
                        all_exist = false;
                    }
                }
            }
            if all_exist {
                if positions[..rk.len()]
                    .iter()
                    .enumerate()
                    .all(|(j, &(pos, _))| lv[pos].identical(rv[j]))
                {
                    return lhs;
                }
                let vals_slice = self.arena.alloc_slice_copy_with(lv, |dst| {
                    for (j, &(pos, _)) in positions[..rk.len()].iter().enumerate() {
                        dst[pos] = rv[j];
                    }
                });
                return self.push_attrset(AttrSet::flat(
                    lflat.keys,
                    vals_slice,
                    lflat.hash_ptr,
                    lflat.hash_mask,
                ));
            }
            let cap = lk.len() + rk.len();
            self.scratch_keys.clear();
            self.scratch_vals.clear();
            self.scratch_keys.reserve(cap);
            self.scratch_vals.reserve(cap);
            let mut prev = 0usize;
            for (j, &(pos, existed)) in positions[..rk.len()].iter().enumerate() {
                if pos > prev {
                    self.scratch_keys.extend_from_slice(&lk[prev..pos]);
                    self.scratch_vals.extend_from_slice(&lv[prev..pos]);
                }
                self.scratch_keys.push(rk[j]);
                self.scratch_vals.push(rv[j]);
                prev = if existed { pos + 1 } else { pos };
            }
            if prev < lk.len() {
                self.scratch_keys.extend_from_slice(&lk[prev..]);
                self.scratch_vals.extend_from_slice(&lv[prev..]);
            }
            let keys_slice = self.arena.alloc_slice_copy(&self.scratch_keys);
            let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
            return self.push_attrset(AttrSet::flat(keys_slice, vals_slice, None, 0));
        }

        self.scratch_keys.clear();
        self.scratch_vals.clear();
        let cap = lk.len() + rk.len();
        self.scratch_keys.reserve(cap);
        self.scratch_vals.reserve(cap);

        let mut keys_unchanged = true;
        let (mut i, mut j) = (0, 0);
        while i < lk.len() && j < rk.len() {
            if lk[i] < rk[j] {
                self.scratch_keys.push(lk[i]);
                self.scratch_vals.push(lv[i]);
                i += 1;
            } else if rk[j] < lk[i] {
                keys_unchanged = false;
                self.scratch_keys.push(rk[j]);
                self.scratch_vals.push(rv[j]);
                j += 1;
            } else {
                self.scratch_keys.push(rk[j]);
                self.scratch_vals.push(rv[j]);
                i += 1;
                j += 1;
            }
        }
        if i < lk.len() {
            self.scratch_keys.extend_from_slice(&lk[i..]);
            self.scratch_vals.extend_from_slice(&lv[i..]);
        }
        if j < rk.len() {
            keys_unchanged = false;
            self.scratch_keys.extend_from_slice(&rk[j..]);
            self.scratch_vals.extend_from_slice(&rv[j..]);
        }

        let (keys_slice, hash_ptr, hash_mask) = if keys_unchanged {
            (lflat.keys, lflat.hash_ptr, lflat.hash_mask)
        } else {
            (self.arena.alloc_slice_copy(&self.scratch_keys), None, 0)
        };
        let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
        self.push_attrset(AttrSet::flat(keys_slice, vals_slice, hash_ptr, hash_mask))
    }

    /// Set intersection (`builtins.intersectAttrs a b`, values from `b`) using scratch buffers.
    pub fn attrset_intersect(&mut self, a: AttrSetId, b: AttrSetId) -> AttrSetId {
        if a == b {
            return b;
        }
        let aset = self.attrset_ref(a);
        let bset = self.attrset_ref(b);
        if aset.is_empty() || bset.is_empty() {
            return self.push_attrset(AttrSet::empty());
        }

        if aset.len().saturating_mul(16) < bset.len() {
            let aflat = self.ensure_flat(aset);
            let ak_len = aflat.keys.len();
            let b_len = bset.len();
            self.scratch_keys.clear();
            self.scratch_vals.clear();
            for i in 0..ak_len {
                let k = unsafe { *arena_slice(aflat.keys).get_unchecked(i) };
                if let Some(v) = self.attrset_get(b, k) {
                    self.scratch_keys.push(k);
                    self.scratch_vals.push(v);
                }
            }
            if self.scratch_keys.len() == b_len {
                return b;
            }
            let keys_slice = self.arena.alloc_slice_copy(&self.scratch_keys);
            let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
            return self.push_attrset(AttrSet::flat(keys_slice, vals_slice, None, 0));
        }

        if bset.len().saturating_mul(16) < aset.len() {
            let bflat = self.ensure_flat(bset);
            let bk_len = bflat.keys.len();
            self.scratch_keys.clear();
            self.scratch_vals.clear();
            for i in 0..bk_len {
                let k = unsafe { *arena_slice(bflat.keys).get_unchecked(i) };
                if self.attrset_get(a, k).is_some() {
                    let v = unsafe { *arena_slice(bflat.values).get_unchecked(i) };
                    self.scratch_keys.push(k);
                    self.scratch_vals.push(v);
                }
            }
            if self.scratch_keys.len() == bk_len {
                return b;
            }
            let keys_slice = self.arena.alloc_slice_copy(&self.scratch_keys);
            let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
            return self.push_attrset(AttrSet::flat(keys_slice, vals_slice, None, 0));
        }

        let aflat = self.ensure_flat(aset);
        let bflat = self.ensure_flat(bset);
        let ak = unsafe { arena_slice(aflat.keys) };
        let bk = unsafe { arena_slice(bflat.keys) };
        let bv = unsafe { arena_slice(bflat.values) };

        self.scratch_keys.clear();
        self.scratch_vals.clear();

        let (mut i, mut j) = (0, 0);
        while i < ak.len() && j < bk.len() {
            if ak[i] < bk[j] {
                i += 1;
            } else if bk[j] < ak[i] {
                j += 1;
            } else {
                self.scratch_keys.push(bk[j]);
                self.scratch_vals.push(bv[j]);
                i += 1;
                j += 1;
            }
        }
        if self.scratch_keys.len() == bk.len() {
            return b;
        }
        let keys_slice = self.arena.alloc_slice_copy(&self.scratch_keys);
        let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
        self.push_attrset(AttrSet::flat(keys_slice, vals_slice, None, 0))
    }

    /// Remove a list of keys (`builtins.removeAttrs set keys`) using scratch buffers.
    /// `remove_sorted` must be sorted ascending by `StringId`.
    pub fn attrset_remove_sorted(
        &mut self,
        aid: AttrSetId,
        remove_sorted: &[StringId],
    ) -> AttrSetId {
        if remove_sorted.is_empty() {
            return aid;
        }
        let set = self.attrset_ref(aid);
        if set.is_empty() {
            return aid;
        }
        let flat = self.ensure_flat(set);
        let keys = unsafe { arena_slice(flat.keys) };
        let vals = unsafe { arena_slice(flat.values) };

        self.scratch_keys.clear();
        self.scratch_vals.clear();
        self.scratch_keys.reserve(keys.len());
        self.scratch_vals.reserve(vals.len());

        let mut removed_any = false;
        if keys.len().saturating_mul(4) < remove_sorted.len() {
            let mut lo = 0usize;
            for (i, &k) in keys.iter().enumerate() {
                if lo >= remove_sorted.len() {
                    self.scratch_keys.extend_from_slice(&keys[i..]);
                    self.scratch_vals.extend_from_slice(&vals[i..]);
                    break;
                }
                match remove_sorted[lo..].binary_search(&k) {
                    Ok(rel) => {
                        removed_any = true;
                        lo += rel + 1;
                    }
                    Err(rel) => {
                        self.scratch_keys.push(k);
                        self.scratch_vals.push(vals[i]);
                        lo += rel;
                    }
                }
            }
            if !removed_any {
                return aid;
            }
        } else if remove_sorted.len() <= 32 && keys.len() >= remove_sorted.len() * 16 {
            let mut prev = 0usize;
            let mut lo = 0usize;
            for &rk in remove_sorted {
                if lo >= keys.len() {
                    break;
                }
                match keys[lo..].binary_search(&rk) {
                    Ok(rel) => {
                        let pos = lo + rel;
                        if pos > prev {
                            self.scratch_keys.extend_from_slice(&keys[prev..pos]);
                            self.scratch_vals.extend_from_slice(&vals[prev..pos]);
                        }
                        removed_any = true;
                        prev = pos + 1;
                        lo = pos + 1;
                    }
                    Err(rel) => {
                        lo += rel;
                    }
                }
            }
            if !removed_any {
                return aid;
            }
            if prev < keys.len() {
                self.scratch_keys.extend_from_slice(&keys[prev..]);
                self.scratch_vals.extend_from_slice(&vals[prev..]);
            }
        } else {
            let (mut i, mut j) = (0, 0);
            while i < keys.len() && j < remove_sorted.len() {
                if keys[i] < remove_sorted[j] {
                    self.scratch_keys.push(keys[i]);
                    self.scratch_vals.push(vals[i]);
                    i += 1;
                } else if remove_sorted[j] < keys[i] {
                    j += 1;
                } else {
                    removed_any = true;
                    i += 1;
                    j += 1;
                }
            }
            if !removed_any && j == remove_sorted.len() {
                return aid;
            }
            if i < keys.len() {
                self.scratch_keys.extend_from_slice(&keys[i..]);
                self.scratch_vals.extend_from_slice(&vals[i..]);
            }
            if !removed_any {
                return aid;
            }
        }
        let keys_slice = self.arena.alloc_slice_copy(&self.scratch_keys);
        let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
        self.push_attrset(AttrSet::flat(keys_slice, vals_slice, None, 0))
    }

    // --- Closures ---

    /// Intern a slice of `Value`s into the arena (used to share `with_stack` across thousands of thunks!).
    #[inline]
    pub fn intern_value_slice(&mut self, vals: &[Value]) -> ArenaSlice<Value> {
        self.arena.alloc_slice_copy(vals)
    }

    pub fn alloc_closure(
        &mut self,
        chunk_id: u32,
        upvalues: &[Value],
        with_stack: &[Value],
    ) -> ClosureId {
        let with_stack = self.arena.alloc_slice_copy(with_stack);
        self.alloc_closure_with_slice(chunk_id, upvalues, with_stack)
    }

    #[inline]
    pub fn alloc_closure_with_slice(
        &mut self,
        chunk_id: u32,
        upvalues: &[Value],
        with_stack: ArenaSlice<Value>,
    ) -> ClosureId {
        let upvalues = self.arena.alloc_slice_copy(upvalues);
        self.push_closure(Closure::new(chunk_id, upvalues, with_stack))
    }

    #[inline]
    pub fn closure_chunk(&self, id: ClosureId) -> u32 {
        self.closure_ref(id).chunk_id
    }

    #[inline]
    pub fn closure_upvalues(&self, id: ClosureId) -> &[Value] {
        let slice = self.closure_ref(id).upvalues_slice();
        unsafe { arena_slice(slice) }
    }

    #[inline]
    pub fn closure_with_stack(&self, id: ClosureId) -> &[Value] {
        let slice = self.closure_ref(id).with_stack_slice();
        unsafe { arena_slice(slice) }
    }

    // --- Thunks ---

    pub fn alloc_thunk(
        &mut self,
        chunk_id: u32,
        upvalues: &[Value],
        with_stack: &[Value],
    ) -> ThunkId {
        if with_stack.is_empty() {
            self.alloc_thunk_with_slice(chunk_id, upvalues, ArenaSlice::empty())
        } else if with_stack.len() == 1 && upvalues.len() <= 1 {
            self.push_thunk(Thunk::new_inline_with1(chunk_id, upvalues, with_stack[0]))
        } else {
            let with_stack = self.arena.alloc_slice_copy(with_stack);
            self.alloc_thunk_with_slice(chunk_id, upvalues, with_stack)
        }
    }

    /// Allocate a specialized 32-byte inline `call2(func, Value::string_plain(key), arg2)` thunk
    /// (for `builtins.mapAttrs` / `zipAttrsWith`) with ZERO arena slice allocations!
    #[inline]
    pub fn alloc_call2_str_thunk(
        &mut self,
        chunk_id: u32,
        func: Value,
        key: StringId,
        arg2: Value,
    ) -> ThunkId {
        self.push_thunk(Thunk::new_call2_str(chunk_id, func, key, arg2))
    }

    /// Allocate a specialized 32-byte inline `set.<key>` thunk (for `inherit (src) ...`)
    /// with ZERO compiled chunk and ZERO arena slice allocations!
    #[inline]
    pub fn alloc_select_attr_thunk(&mut self, chunk_id: u32, set: Value, key: StringId) -> ThunkId {
        self.push_thunk(Thunk::new_select_attr(chunk_id, set, key))
    }

    /// Initialize a placeholder thunk as a specialized inline `set.<key>` thunk.
    #[inline]
    pub fn init_select_attr_thunk(&self, id: ThunkId, chunk_id: u32, set: Value, key: StringId) {
        self.thunk_ref(id).init_select_attr(chunk_id, set, key);
    }

    #[inline]
    pub fn alloc_thunk_with_slice(
        &mut self,
        chunk_id: u32,
        upvalues: &[Value],
        with_stack: ArenaSlice<Value>,
    ) -> ThunkId {
        let thunk = if with_stack.is_empty() && upvalues.len() <= 2 {
            Thunk::new_inline(chunk_id, upvalues)
        } else if with_stack.len() == 1 && upvalues.len() <= 1 {
            let with_env = unsafe { arena_slice(with_stack)[0] };
            Thunk::new_inline_with1(chunk_id, upvalues, with_env)
        } else {
            let upvalues = self.arena.alloc_slice_copy(upvalues);
            Thunk::new(chunk_id, upvalues, with_stack)
        };
        self.push_thunk(thunk)
    }

    /// Allocate an uninitialized thunk handle for recursive `let`/`rec` bindings.
    pub fn alloc_placeholder_thunk(&mut self) -> ThunkId {
        self.push_thunk(Thunk::placeholder())
    }

    /// Initialize a placeholder thunk with its bytecode chunk and captured environment.
    pub fn init_thunk(
        &mut self,
        id: ThunkId,
        chunk_id: u32,
        upvalues: &[Value],
        with_stack: &[Value],
    ) {
        if with_stack.is_empty() {
            self.init_thunk_with_slice(id, chunk_id, upvalues, ArenaSlice::empty());
        } else if with_stack.len() == 1 && upvalues.len() <= 1 {
            self.thunk_ref(id)
                .init_inline_with1(chunk_id, upvalues, with_stack[0]);
        } else {
            let with_stack = self.arena.alloc_slice_copy(with_stack);
            self.init_thunk_with_slice(id, chunk_id, upvalues, with_stack);
        }
    }

    #[inline]
    pub fn init_thunk_with_slice(
        &mut self,
        id: ThunkId,
        chunk_id: u32,
        upvalues: &[Value],
        with_stack: ArenaSlice<Value>,
    ) {
        if with_stack.is_empty() && upvalues.len() <= 2 {
            self.thunk_ref(id).init_inline(chunk_id, upvalues);
        } else if with_stack.len() == 1 && upvalues.len() <= 1 {
            let with_env = unsafe { arena_slice(with_stack)[0] };
            self.thunk_ref(id)
                .init_inline_with1(chunk_id, upvalues, with_env);
        } else {
            let upvalues = self.arena.alloc_slice_copy(upvalues);
            self.thunk_ref(id).init_body(chunk_id, upvalues, with_stack);
        }
    }

    /// Safe thunk claim wrapper returning slices owned by `self`.
    #[inline]
    pub fn is_thunk_unevaluated(&self, id: ThunkId) -> bool {
        self.thunk_ref(id).state() == crate::thunk::ThunkState::Unevaluated
    }

    #[inline]
    pub fn try_claim_thunk(&self, id: ThunkId, tid: u64) -> ThunkClaim<'_> {
        let thunk = self.thunk_ref(id);
        match thunk.try_claim(tid) {
            ClaimOutcome::AlreadyEvaluated(v) => ThunkClaim::AlreadyEvaluated(v),
            ClaimOutcome::Claimed { chunk_id } => {
                let upvalues = thunk.upvalues();
                let with_stack = thunk.with_stack();
                ThunkClaim::Claimed {
                    chunk_id,
                    upvalues,
                    with_stack,
                }
            }
            ClaimOutcome::Cycle => ThunkClaim::Cycle,
            ClaimOutcome::Blackholed => ThunkClaim::Blackholed,
            ClaimOutcome::Contended { owner_tid } => ThunkClaim::Contended { owner_tid },
        }
    }

    #[inline]
    pub fn thunk_call2_str(&self, id: ThunkId) -> Option<(Value, StringId, Value)> {
        self.thunk_ref(id).call2_str_args()
    }

    #[inline]
    pub fn thunk_evaluated_value(&self, id: ThunkId) -> Option<Value> {
        self.thunk_ref(id).evaluated_value()
    }

    #[inline]
    pub fn thunk_select_attr(&self, id: ThunkId) -> Option<(Value, StringId)> {
        self.thunk_ref(id).select_attr_args()
    }

    #[inline]
    pub fn thunk_upvalue(&self, id: ThunkId, idx: usize) -> Value {
        self.thunk_ref(id).upvalue(idx)
    }

    #[inline]
    pub fn thunk_upvalues(&self, id: ThunkId) -> &[Value] {
        self.thunk_ref(id).upvalues()
    }

    #[inline]
    pub fn thunk_inline_upvalues(&self, id: ThunkId) -> Option<&[Value]> {
        self.thunk_ref(id).inline_upvalues()
    }

    #[inline]
    pub fn thunk_has_with_stack(&self, id: ThunkId) -> bool {
        self.thunk_ref(id).has_with_stack()
    }

    #[inline]
    pub fn thunk_with_stack(&self, id: ThunkId) -> &[Value] {
        self.thunk_ref(id).with_stack()
    }

    #[inline]
    pub fn finish_thunk(&self, id: ThunkId, val: Value) {
        self.thunk_ref(id).finish(val);
    }

    #[inline]
    pub fn reset_thunk_on_error(&self, id: ThunkId) {
        self.thunk_ref(id).reset_on_error();
    }

    /// Single-threaded non-atomic thunk claim fast path (`&mut self` proves no parallel workers!).
    #[inline]
    pub fn try_claim_thunk_unsync(&mut self, id: ThunkId, tid: u64) -> ThunkClaim<'_> {
        let thunk = self.thunk_ref(id);
        // SAFETY: `&mut self` proves exclusive access (no concurrent worker threads).
        match unsafe { thunk.try_claim_unsync(tid) } {
            ClaimOutcome::AlreadyEvaluated(v) => ThunkClaim::AlreadyEvaluated(v),
            ClaimOutcome::Claimed { chunk_id } => {
                let upvalues = thunk.upvalues();
                let with_stack = thunk.with_stack();
                ThunkClaim::Claimed {
                    chunk_id,
                    upvalues,
                    with_stack,
                }
            }
            ClaimOutcome::Cycle => ThunkClaim::Cycle,
            ClaimOutcome::Blackholed => ThunkClaim::Blackholed,
            ClaimOutcome::Contended { owner_tid } => ThunkClaim::Contended { owner_tid },
        }
    }

    /// Single-threaded non-atomic thunk finish fast path (`&mut self` proves exclusivity).
    #[inline]
    pub fn finish_thunk_unsync(&mut self, id: ThunkId, val: Value) {
        // SAFETY: `&mut self` proves exclusivity.
        unsafe { self.thunk_ref(id).finish_unsync(val) };
    }

    /// Single-threaded non-atomic thunk error-reset fast path (`&mut self` proves exclusivity).
    #[inline]
    pub fn reset_thunk_on_error_unsync(&mut self, id: ThunkId) {
        // SAFETY: `&mut self` proves exclusivity.
        unsafe { self.thunk_ref(id).reset_on_error_unsync() };
    }

    // --- Partial Builtins ---

    pub fn alloc_partial_builtin(&mut self, builtin_id: u16, args: &[Value]) -> PartialBuiltinId {
        let slice = self.arena.alloc_slice_copy(args);
        self.stats.partials += 1;
        let b = self.arena.alloc(PartialBuiltin {
            builtin_id,
            args: slice,
        });
        PartialBuiltinId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) })
    }

    #[inline]
    pub fn resolve_builtin(&self, v: Value) -> Option<(u16, Option<PartialBuiltinId>)> {
        if let Some(bid) = v.as_direct_builtin() {
            return Some((bid, None));
        }
        v.as_partial_builtin().map(|pid| {
            let pb = unsafe { &*pid.as_ptr::<PartialBuiltin>() };
            (pb.builtin_id, Some(pid))
        })
    }

    #[inline]
    pub fn partial_builtin_args(&self, id: PartialBuiltinId) -> &[Value] {
        let slice = unsafe { (&*id.as_ptr::<PartialBuiltin>()).args };
        unsafe { arena_slice(slice) }
    }

    /// Arena memory footprint in bytes (main arena + retained worker arenas).
    pub fn arena_bytes(&self) -> usize {
        self.arena.allocated_bytes()
            + self
                .worker_arenas
                .iter()
                .map(|a| a.allocated_bytes())
                .sum::<usize>()
    }

    /// Check out up to `max_count` previously retained worker `BumpArena`s for reuse in the next
    /// parallel batch (avoids allocating hundreds of fragmented arenas across batches).
    ///
    /// SAFETY invariant for callers: every checked-out arena MUST be returned via
    /// `absorb_worker_arenas` so pointers to prior batches' objects stay live!
    pub fn take_worker_arenas(&mut self, max_count: usize) -> Vec<BumpArena> {
        let take = self.worker_arenas.len().min(max_count);
        let split_at = self.worker_arenas.len() - take;
        self.worker_arenas.split_off(split_at)
    }

    /// Snapshot of object counts and arena footprint for profiling/reporting.
    pub fn stats(&self) -> HeapStats {
        let mut s = self.stats;
        s.arena_bytes = self.arena_bytes();
        if std::env::var_os("JIX_ARENA_DEBUG").is_some() {
            let main_mb = self.arena.allocated_bytes() as f64 / (1024.0 * 1024.0);
            let workers_mb: f64 = self
                .worker_arenas
                .iter()
                .map(|a| a.allocated_bytes())
                .sum::<usize>() as f64
                / (1024.0 * 1024.0);
            let mut per_worker: Vec<f64> = self
                .worker_arenas
                .iter()
                .map(|a| a.allocated_bytes() as f64 / (1024.0 * 1024.0))
                .collect();
            per_worker.sort_by(|a, b| b.partial_cmp(a).unwrap());
            per_worker.truncate(8);
            eprintln!(
                "[ARENA] total={:.2}MB (main={:.2}MB, workers={:.2}MB across {} arenas, top={:.1?})\n\
                 [ARENA] main breakdown: str={:.2}MB list_alloc={:.2}MB list_concat={:.2}MB attrset_update={:.2}MB overlay_mat={:.2}MB",
                s.arena_bytes as f64 / (1024.0 * 1024.0),
                main_mb,
                workers_mb,
                self.worker_arenas.len(),
                per_worker,
                s.arena_str_bytes as f64 / (1024.0 * 1024.0),
                s.list_alloc_bytes as f64 / (1024.0 * 1024.0),
                s.list_concat_bytes as f64 / (1024.0 * 1024.0),
                s.attrset_update_bytes as f64 / (1024.0 * 1024.0),
                s.overlay_mat_bytes as f64 / (1024.0 * 1024.0),
            );
        }
        s
    }
    /// Borrow a read-only `Sync` view of this heap for lock-free parallel thunk forcing.
    ///
    /// While `FrozenHeap<'_>` is alive, Rust's borrow checker prevents any mutable
    /// access (`&mut ValueHeap`) to the underlying `BumpArena`.
    #[inline]
    pub fn freeze(&self) -> FrozenHeap<'_> {
        FrozenHeap { heap: self }
    }
}

/// Read-only `Sync` view of `ValueHeap` safe to share across `rayon` worker threads.
///
/// Only exposes immutable slice/object readers and lock-free atomic `Thunk` transitions.
/// Because `&ValueHeap` is immutably borrowed for `'a`, no thread can call `BumpArena::alloc`
/// on the parent heap while workers run.
#[derive(Clone, Copy)]
pub struct FrozenHeap<'a> {
    heap: &'a ValueHeap,
}

// SAFETY: `FrozenHeap` only exposes immutable readers over completed bump allocations
// and atomic `Acquire`/`Release` transitions on `Thunk::state_and_owner`.
unsafe impl Sync for FrozenHeap<'_> {}
unsafe impl Send for FrozenHeap<'_> {}

impl<'a> FrozenHeap<'a> {
    #[inline]
    pub fn get_int(self, v: Value) -> Option<i64> {
        self.heap.get_int(v)
    }

    #[inline]
    pub fn get_str(self, v: Value, interner: &'a Interner) -> Option<(&'a str, u32)> {
        self.heap.get_str(v, interner)
    }

    #[inline]
    pub fn get_arena_string(self, v: Value) -> Option<(ArenaSlice<u8>, u32)> {
        self.heap.get_arena_string(v)
    }

    #[inline]
    pub fn get_string(self, v: Value, interner: &Interner) -> Option<(StringId, u32)> {
        self.heap.get_string(v, interner)
    }

    #[inline]
    pub fn strings_equal(self, a: Value, b: Value, interner: &Interner) -> bool {
        self.heap.strings_equal(a, b, interner)
    }

    #[inline]
    pub fn path(self, id: PathId) -> &'a str {
        self.heap.path(id)
    }

    #[inline]
    pub fn list(self, id: ListId) -> &'a [Value] {
        self.heap.list(id)
    }

    #[inline]
    pub fn attrset_len(self, id: AttrSetId) -> usize {
        self.heap.attrset_len(id)
    }

    #[inline]
    pub fn attrset_get(self, id: AttrSetId, key: StringId) -> Option<Value> {
        let mut set = self.heap.attrset_ref(id);
        while set.is_overlay() {
            let node = unsafe { set.overlay_node() };
            if let Some(v) = self.attrset_get(node.patch, key) {
                return Some(v);
            }
            set = self.heap.attrset_ref(node.base);
        }
        if set.is_lazy() {
            // Read-only `FrozenHeap` cannot allocate new lazy thunks into parent's `!Sync` arena.
            // Callers on worker threads use `WorkerHeap::attrset_get` which allocates into the
            // worker's thread-local `BumpArena` and CAS-publishes safely.
            let node = unsafe { set.lazy_node() };
            let idx = node.lookup_idx(key)?;
            let bits = unsafe { &*node.slots_ptr.as_ptr().add(idx) }
                .load(std::sync::atomic::Ordering::Acquire);
            return (bits != 0).then(|| Value::from_bits(bits));
        }
        self.heap.flat_get_with_idx(set, key).map(|(_, v)| v)
    }

    #[inline]
    pub fn resolve_builtin(self, v: Value) -> Option<(u16, Option<PartialBuiltinId>)> {
        self.heap.resolve_builtin(v)
    }

    #[inline]
    pub fn partial_builtin_args(self, id: PartialBuiltinId) -> &'a [Value] {
        self.heap.partial_builtin_args(id)
    }

    #[inline]
    pub fn closure_chunk(self, id: ClosureId) -> u32 {
        self.heap.closure_chunk(id)
    }

    #[inline]
    pub fn closure_upvalues(self, id: ClosureId) -> &'a [Value] {
        self.heap.closure_upvalues(id)
    }

    #[inline]
    pub fn closure_with_stack(self, id: ClosureId) -> &'a [Value] {
        self.heap.closure_with_stack(id)
    }

    #[inline]
    pub fn try_claim_thunk(self, id: ThunkId, tid: u64) -> ThunkClaim<'a> {
        self.heap.try_claim_thunk(id, tid)
    }

    #[inline]
    pub fn thunk_upvalue(self, id: ThunkId, idx: usize) -> Value {
        self.heap.thunk_upvalue(id, idx)
    }

    #[inline]
    pub fn thunk_upvalues(self, id: ThunkId) -> &'a [Value] {
        self.heap.thunk_upvalues(id)
    }

    #[inline]
    pub fn thunk_inline_upvalues(self, id: ThunkId) -> Option<&'a [Value]> {
        self.heap.thunk_inline_upvalues(id)
    }

    #[inline]
    pub fn thunk_has_with_stack(self, id: ThunkId) -> bool {
        self.heap.thunk_has_with_stack(id)
    }

    #[inline]
    pub fn thunk_with_stack(self, id: ThunkId) -> &'a [Value] {
        self.heap.thunk_with_stack(id)
    }

    #[inline]
    pub fn thunk_call2_str(self, id: ThunkId) -> Option<(Value, StringId, Value)> {
        self.heap.thunk_call2_str(id)
    }

    #[inline]
    pub fn thunk_select_attr(self, id: ThunkId) -> Option<(Value, StringId)> {
        self.heap.thunk_select_attr(id)
    }

    #[inline]
    pub fn finish_thunk(self, id: ThunkId, val: Value) {
        self.heap.finish_thunk(id, val);
    }

    #[inline]
    pub fn reset_thunk_on_error(self, id: ThunkId) {
        self.heap.reset_thunk_on_error(id);
    }
}

/// Thread-local bump-allocating heap for a `rayon` `ParWorker`.
///
/// Owns a private `BumpArena` and holds a read-only `FrozenHeap<'a>` view of the parent heap.
/// Because every `Value` handle is a direct 8-byte-aligned bump pointer, objects allocated in
/// `WorkerHeap` can be published directly into shared `Thunk`s via `finish_thunk` with ZERO
/// ID remapping! Retain the returned `BumpArena`s via `ValueHeap::absorb_worker_arenas` after
/// the parallel batch completes.
pub struct WorkerHeap<'a> {
    arena: BumpArena,
    frozen: FrozenHeap<'a>,
    published_lazy_slot: Cell<bool>,
    scratch_keys: Vec<StringId>,
    scratch_vals: Vec<Value>,
}

impl<'a> WorkerHeap<'a> {
    pub fn new(frozen: FrozenHeap<'a>) -> Self {
        Self::with_arena(frozen, BumpArena::with_capacity(64 * 1024))
    }

    pub fn with_arena(frozen: FrozenHeap<'a>, arena: BumpArena) -> Self {
        Self {
            arena,
            frozen,
            published_lazy_slot: Cell::new(false),
            scratch_keys: Vec::with_capacity(64),
            scratch_vals: Vec::with_capacity(64),
        }
    }

    #[inline]
    pub fn has_published_lazy_slots(&self) -> bool {
        self.published_lazy_slot.get()
    }

    #[inline]
    pub fn into_arena(self) -> BumpArena {
        self.arena
    }

    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.arena.allocated_bytes()
    }

    #[inline(always)]
    fn push_attrset(&self, set: AttrSet) -> AttrSetId {
        let b = self.arena.alloc(set);
        AttrSetId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) })
    }

    #[inline(always)]
    fn push_thunk(&self, thunk: Thunk) -> ThunkId {
        let b = self.arena.alloc(thunk);
        ThunkId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) })
    }

    #[inline(always)]
    fn push_closure(&self, closure: Closure) -> ClosureId {
        let b = self.arena.alloc(closure);
        ClosureId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) })
    }

    #[inline(always)]
    fn push_list_slice(&self, slice: ArenaSlice<Value>) -> ListId {
        let b = self.arena.alloc(slice);
        ListId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) })
    }

    #[inline(always)]
    fn attrset_ref(&self, id: AttrSetId) -> &AttrSet {
        unsafe { &*id.as_ptr::<AttrSet>() }
    }

    // --- Primitive & String/Int/List/Closure/Thunk readers (work on parent + worker ptrs!) ---

    #[inline]
    pub fn make_int(&self, n: i64) -> Value {
        if let Some(v) = Value::try_inline_int(n) {
            v
        } else {
            let b = self.arena.alloc(n);
            let id = BigIntId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) });
            Value::big_int(id)
        }
    }

    #[inline]
    pub fn get_int(&self, v: Value) -> Option<i64> {
        self.frozen.get_int(v)
    }

    #[inline]
    pub fn make_string(&self, id: StringId, ctx_id: u32) -> Value {
        if ctx_id == 0 {
            Value::string_plain(id)
        } else {
            let b = self.arena.alloc(CtxString {
                string_id: id,
                ctx_id,
            });
            let cid =
                CtxStringId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) });
            Value::string_with_ctx(cid)
        }
    }

    #[inline]
    pub fn make_str(&self, s: &str, ctx_id: u32, interner: &Interner) -> Value {
        if s.len() <= ARENA_STR_THRESHOLD {
            let sid = interner.intern(s);
            self.make_string(sid, ctx_id)
        } else {
            let slice = self.arena.alloc_str(s);
            let (ptr, len) = slice.into_raw_parts();
            let b = self.arena.alloc(ArenaString { ptr, len, ctx_id });
            let aid =
                ArenaStringId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) });
            Value::arena_string(aid)
        }
    }

    #[inline]
    pub fn get_str<'s>(&'s self, v: Value, interner: &'s Interner) -> Option<(&'s str, u32)> {
        if let Some(sid) = v.as_plain_string() {
            Some((interner.resolve(sid), 0))
        } else if let Some(cid) = v.as_ctx_string() {
            let cs = unsafe { *cid.as_ptr::<CtxString>() };
            Some((interner.resolve(cs.string_id), cs.ctx_id))
        } else if let Some(aid) = v.as_arena_string() {
            let a = unsafe { *aid.as_ptr::<ArenaString>() };
            let slice = unsafe { ArenaSlice::from_raw_parts(a.ptr, a.len) };
            Some((unsafe { arena_str(slice) }, a.ctx_id))
        } else {
            None
        }
    }

    #[inline]
    pub fn get_arena_string(&self, v: Value) -> Option<(ArenaSlice<u8>, u32)> {
        self.frozen.get_arena_string(v)
    }

    #[inline]
    pub fn get_string(&self, v: Value, interner: &Interner) -> Option<(StringId, u32)> {
        self.frozen.get_string(v, interner)
    }

    #[inline]
    pub fn with_string_ctx(&self, v: Value, new_ctx_id: u32) -> Option<Value> {
        if let Some(sid) = v.as_plain_string() {
            Some(self.make_string(sid, new_ctx_id))
        } else if let Some(cid) = v.as_ctx_string() {
            let cs = unsafe { *cid.as_ptr::<CtxString>() };
            Some(self.make_string(cs.string_id, new_ctx_id))
        } else if let Some(aid) = v.as_arena_string() {
            let a = unsafe { *aid.as_ptr::<ArenaString>() };
            if a.ctx_id == new_ctx_id {
                return Some(v);
            }
            let b = self.arena.alloc(ArenaString {
                ptr: a.ptr,
                len: a.len,
                ctx_id: new_ctx_id,
            });
            let new_aid =
                ArenaStringId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) });
            Some(Value::arena_string(new_aid))
        } else {
            None
        }
    }

    #[inline]
    pub fn strings_equal(&self, a: Value, b: Value, interner: &Interner) -> bool {
        self.frozen.strings_equal(a, b, interner)
    }

    #[inline]
    pub fn path(&self, id: PathId) -> &str {
        let slice = unsafe { *id.as_ptr::<ArenaSlice<u8>>() };
        unsafe { arena_str(slice) }
    }

    #[inline]
    pub fn alloc_path(&self, path: &str) -> PathId {
        let slice = self.arena.alloc_str(path);
        let b = self.arena.alloc(slice);
        PathId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) })
    }

    #[inline]
    pub fn list(&self, id: ListId) -> &[Value] {
        let slice = unsafe { *id.as_ptr::<ArenaSlice<Value>>() };
        unsafe { arena_slice(slice) }
    }

    #[inline]
    pub fn alloc_list(&self, elems: &[Value]) -> ListId {
        let slice = self.arena.alloc_slice_copy(elems);
        self.push_list_slice(slice)
    }

    #[inline]
    pub fn alloc_list_concat(&self, l1: ListId, l2: ListId) -> ListId {
        let s1_handle = unsafe { *l1.as_ptr::<ArenaSlice<Value>>() };
        let s2_handle = unsafe { *l2.as_ptr::<ArenaSlice<Value>>() };
        if s1_handle.is_empty() {
            return l2;
        }
        if s2_handle.is_empty() {
            return l1;
        }
        let s1 = unsafe { arena_slice(s1_handle) };
        let s2 = unsafe { arena_slice(s2_handle) };
        let slice = self.arena.alloc_slice_concat(s1, s2);
        self.push_list_slice(slice)
    }

    #[inline]
    pub fn alloc_list_tail(&self, id: ListId) -> Option<ListId> {
        let slice = unsafe { *id.as_ptr::<ArenaSlice<Value>>() };
        let tail = slice.slice_from(1)?;
        Some(self.push_list_slice(tail))
    }

    // --- AttrSets (read-only on parent overlays, allocating into worker arena!) ---

    #[inline]
    pub fn attrset_origin_slot(&self, id: AttrSetId) -> u32 {
        self.attrset_ref(id).origin_slot()
    }

    /// Mark an attrset allocated by this worker as having a worker-local `AttrSetOrigin`
    /// (`u32::MAX` sentinel) so sibling/parent workers calling `unsafeGetAttrPos` know not to
    /// mistake it for an originless frozen attrset (`slot == 0`) before origins are merged!
    #[inline]
    pub fn mark_attrset_worker_origin(&self, id: AttrSetId) {
        self.attrset_ref(id).set_origin_slot(u32::MAX);
    }

    #[inline]
    pub fn attrset_len(&self, id: AttrSetId) -> usize {
        self.frozen.attrset_len(id)
    }

    #[inline]
    pub fn attrset_get(&self, id: AttrSetId, key: StringId) -> Option<Value> {
        let mut set = self.attrset_ref(id);
        while set.is_overlay() {
            let node = unsafe { set.overlay_node() };
            if let Some(v) = self.attrset_get(node.patch, key) {
                return Some(v);
            }
            set = self.attrset_ref(node.base);
        }
        if set.is_lazy() {
            let node = unsafe { set.lazy_node() };
            let idx = node.lookup_idx(key)?;
            let (val, pubd) = node.get_or_materialize_slot(&self.arena, idx);
            if pubd {
                self.published_lazy_slot.set(true);
            }
            return Some(val);
        }
        self.frozen.heap.flat_get_with_idx(set, key).map(|(_, v)| v)
    }

    #[inline]
    pub fn attrset_contains_key(&self, id: AttrSetId, key: StringId) -> bool {
        let mut set = self.attrset_ref(id);
        while set.is_overlay() {
            let node = unsafe { set.overlay_node() };
            if self.attrset_contains_key(node.patch, key) {
                return true;
            }
            set = self.attrset_ref(node.base);
        }
        if set.is_lazy() {
            return unsafe { set.lazy_node() }.lookup_idx(key).is_some();
        }
        self.frozen.heap.flat_get_with_idx(set, key).is_some()
    }

    /// Lock-free overlay materialization into THIS worker's `self.arena`, caching the result
    /// atomically into `OverlayNode::materialized` via CAS so repeated calls across ALL workers
    /// and the main thread hit the cache in O(1) with ZERO repeated copies!
    #[cold]
    #[inline(never)]
    fn materialize_overlay_readonly(&self, set: &AttrSet) -> MaterializedFlat {
        let top_node = unsafe { set.overlay_node() };
        if let Some(flat) = top_node.load_materialized() {
            return flat;
        }
        let mut patches: [Option<AttrSetId>; MAX_OVERLAY_DEPTH as usize] =
            [None; MAX_OVERLAY_DEPTH as usize];
        let mut npatches = 0usize;
        let mut cur = set;
        let base_flat = loop {
            if cur.is_flat() {
                let (hash_ptr, hash_mask) = cur.flat_hash();
                break MaterializedFlat {
                    keys: cur.flat_keys_slice(),
                    values: cur.flat_values_slice(),
                    hash_ptr,
                    hash_mask,
                };
            }
            if cur.is_lazy() {
                let (flat, pubd) = unsafe { cur.lazy_node() }.materialize_all(&self.arena);
                if pubd {
                    self.published_lazy_slot.set(true);
                }
                break flat;
            }
            let node = unsafe { cur.overlay_node() };
            if let Some(flat) = node.load_materialized() {
                break flat;
            }
            patches[npatches] = Some(node.patch);
            npatches += 1;
            cur = self.attrset_ref(node.base);
        };

        let bk = unsafe { arena_slice(base_flat.keys) };
        let bv = unsafe { arena_slice(base_flat.values) };

        let (pk_vec, pv_vec): (Vec<StringId>, Vec<Value>) = if npatches == 1 {
            let pset = self.attrset_ref(patches[0].unwrap());
            let pflat = self.ensure_flat_readonly(pset);
            let pk = unsafe { arena_slice(pflat.keys) };
            let pv = unsafe { arena_slice(pflat.values) };
            (pk.to_vec(), pv.to_vec())
        } else {
            let mut merged_patches: Vec<(StringId, u16, Value)> = Vec::new();
            for (idx, pid_opt) in patches[..npatches].iter().enumerate() {
                let pid = pid_opt.unwrap();
                let layer = (npatches - idx) as u16;
                let pset = self.attrset_ref(pid);
                let pflat = self.ensure_flat_readonly(pset);
                let pk = unsafe { arena_slice(pflat.keys) };
                let pv = unsafe { arena_slice(pflat.values) };
                for (&k, &v) in pk.iter().zip(pv.iter()) {
                    merged_patches.push((k, layer, v));
                }
            }
            merged_patches.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
            let mut pk = Vec::with_capacity(merged_patches.len());
            let mut pv = Vec::with_capacity(merged_patches.len());
            for (k, _, v) in merged_patches {
                if pk.last() != Some(&k) {
                    pk.push(k);
                    pv.push(v);
                }
            }
            (pk, pv)
        };

        let target_len = set.len();
        let flat = if target_len == bk.len() {
            let vals_slice = self.arena.alloc_slice_copy_with(bv, |dst| {
                let mut lo = 0usize;
                for (&k, &v) in pk_vec.iter().zip(pv_vec.iter()) {
                    let rel = bk[lo..]
                        .binary_search(&k)
                        .expect("overlay key exists in base");
                    let pos = lo + rel;
                    dst[pos] = v;
                    lo = pos + 1;
                }
            });
            MaterializedFlat {
                keys: base_flat.keys,
                values: vals_slice,
                hash_ptr: base_flat.hash_ptr,
                hash_mask: base_flat.hash_mask,
            }
        } else {
            let mut out_k = Vec::with_capacity(target_len);
            let mut out_v = Vec::with_capacity(target_len);
            let (mut i, mut j) = (0usize, 0usize);
            while i < bk.len() && j < pk_vec.len() {
                if bk[i] < pk_vec[j] {
                    out_k.push(bk[i]);
                    out_v.push(bv[i]);
                    i += 1;
                } else if pk_vec[j] < bk[i] {
                    out_k.push(pk_vec[j]);
                    out_v.push(pv_vec[j]);
                    j += 1;
                } else {
                    out_k.push(pk_vec[j]);
                    out_v.push(pv_vec[j]);
                    i += 1;
                    j += 1;
                }
            }
            if i < bk.len() {
                out_k.extend_from_slice(&bk[i..]);
                out_v.extend_from_slice(&bv[i..]);
            }
            if j < pk_vec.len() {
                out_k.extend_from_slice(&pk_vec[j..]);
                out_v.extend_from_slice(&pv_vec[j..]);
            }
            MaterializedFlat {
                keys: self.arena.alloc_slice_copy(&out_k),
                values: self.arena.alloc_slice_copy(&out_v),
                hash_ptr: None,
                hash_mask: 0,
            }
        };
        let (cached, pubd) = top_node.publish_materialized(&self.arena, flat);
        if pubd {
            self.published_lazy_slot.set(true);
        }
        cached
    }

    #[inline]
    fn ensure_flat_readonly(&self, set: &AttrSet) -> MaterializedFlat {
        if set.is_flat() {
            let (hash_ptr, hash_mask) = set.flat_hash();
            MaterializedFlat {
                keys: set.flat_keys_slice(),
                values: set.flat_values_slice(),
                hash_ptr,
                hash_mask,
            }
        } else if set.is_lazy() {
            let (flat, pubd) = unsafe { set.lazy_node() }.materialize_all(&self.arena);
            if pubd {
                self.published_lazy_slot.set(true);
            }
            flat
        } else {
            self.materialize_overlay_readonly(set)
        }
    }

    #[inline]
    pub fn attrset_keys_readonly(&self, id: AttrSetId) -> &[StringId] {
        let set = self.attrset_ref(id);
        if set.is_flat() {
            return unsafe { arena_slice(set.flat_keys_slice()) };
        }
        if set.is_lazy() {
            return unsafe { arena_slice(set.lazy_node().key_table.keys) };
        }
        let flat = self.materialize_overlay_readonly(set);
        unsafe { arena_slice(flat.keys) }
    }

    #[inline]
    pub fn intern_key_slice(&self, sorted_keys: &[StringId]) -> AttrKeyTable {
        let keys = self.arena.alloc_slice_copy(sorted_keys);
        let (hash_ptr, hash_mask) = build_hash_table(&self.arena, sorted_keys);
        AttrKeyTable {
            keys,
            hash_ptr,
            hash_mask,
        }
    }

    pub fn alloc_lazy_attrset(
        &self,
        key_table: AttrKeyTable,
        base_chunk_id: u32,
        upvalues: &[Value],
        with_stack: ArenaSlice<Value>,
    ) -> AttrSetId {
        let len = key_table.len();
        let uvs = self.arena.alloc_slice_copy(upvalues);
        let slots_raw = self.arena.alloc_slice_fill_with(len, 0u64, |_| {});
        let (slots_u64_ptr, _) = slots_raw.into_raw_parts();
        let node_box = self.arena.alloc(LazyAttrSetNode {
            key_table,
            base_chunk_id,
            upvalues: uvs,
            with_stack,
            slots_ptr: slots_u64_ptr.cast::<AtomicU64>(),
            materialized: AtomicPtr::new(std::ptr::null_mut()),
        });
        let node_ptr = unsafe { NonNull::new_unchecked(node_box.as_ptr().cast_mut()) };
        self.push_attrset(AttrSet::lazy(node_ptr, len as u32))
    }

    #[inline]
    pub fn attrset_flat_slices(&self, id: AttrSetId) -> (AttrKeyTable, &[StringId], &[Value]) {
        let set = self.attrset_ref(id);
        let flat = self.ensure_flat_readonly(set);
        let table = AttrKeyTable {
            keys: flat.keys,
            hash_ptr: flat.hash_ptr,
            hash_mask: flat.hash_mask,
        };
        let ks = unsafe { arena_slice(flat.keys) };
        let vs = unsafe { arena_slice(flat.values) };
        (table, ks, vs)
    }

    #[inline]
    pub fn alloc_attrset_with_keys(&self, keys: AttrKeyTable, values: &[Value]) -> AttrSetId {
        debug_assert_eq!(keys.len(), values.len());
        let vals_slice = self.arena.alloc_slice_copy(values);
        self.push_attrset(AttrSet::flat(
            keys.keys,
            vals_slice,
            keys.hash_ptr,
            keys.hash_mask,
        ))
    }

    pub fn alloc_attrset_with_keys_permuted(
        &self,
        keys: AttrKeyTable,
        values: &[Value],
        perm: &[u16],
    ) -> AttrSetId {
        debug_assert_eq!(keys.len(), perm.len());
        // SAFETY: closure initializes all `perm.len()` elements before returning.
        let vals_slice = unsafe {
            self.arena
                .alloc_slice_uninit_with(perm.len(), |ptr: *mut Value| {
                    for (i, &src_idx) in perm.iter().enumerate() {
                        ptr.add(i).write(values[src_idx as usize]);
                    }
                })
        };
        self.push_attrset(AttrSet::flat(
            keys.keys,
            vals_slice,
            keys.hash_ptr,
            keys.hash_mask,
        ))
    }

    #[inline]
    pub fn alloc_attrset_soa(&self, keys: &[StringId], values: &[Value]) -> AttrSetId {
        debug_assert_eq!(keys.len(), values.len());
        let keys_slice = self.arena.alloc_slice_copy(keys);
        let vals_slice = self.arena.alloc_slice_copy(values);
        self.push_attrset(AttrSet::flat(keys_slice, vals_slice, None, 0))
    }

    pub fn alloc_attrset(&self, mut entries: Vec<AttrEntry>) -> AttrSetId {
        entries.sort_unstable_by_key(|e| e.key);
        self.alloc_attrset_sorted(&entries)
    }

    pub fn alloc_attrset_sorted(&self, entries: &[AttrEntry]) -> AttrSetId {
        if entries.is_empty() {
            return self.push_attrset(AttrSet::empty());
        }
        let n = entries.len();
        let keys_slice = unsafe {
            self.arena.alloc_slice_uninit_with(n, |ptr: *mut StringId| {
                for (i, e) in entries.iter().enumerate() {
                    ptr.add(i).write(e.key);
                }
            })
        };
        let vals_slice = unsafe {
            self.arena.alloc_slice_uninit_with(n, |ptr: *mut Value| {
                for (i, e) in entries.iter().enumerate() {
                    ptr.add(i).write(e.value);
                }
            })
        };
        self.push_attrset(AttrSet::flat(keys_slice, vals_slice, None, 0))
    }

    pub fn attrset_update(&mut self, lhs: AttrSetId, rhs: AttrSetId) -> AttrSetId {
        let lset = self.attrset_ref(lhs);
        let rset = self.attrset_ref(rhs);
        if lset.is_empty() {
            return rhs;
        }
        if rset.is_empty() {
            return lhs;
        }
        if (rset.is_flat() || rset.is_lazy())
            && rset.len() <= OVERLAY_MAX_PATCH
            && lset.len() >= OVERLAY_MIN_BASE
            && lset.len() >= rset.len().saturating_mul(2)
            && lset.overlay_depth() < MAX_OVERLAY_DEPTH
        {
            let mut new_keys = 0u32;
            let mut all_identical = rset.is_flat() && !lset.is_lazy();
            if rset.is_flat() && !lset.is_lazy() {
                let rk = unsafe { arena_slice(rset.flat_keys_slice()) };
                let rv = unsafe { arena_slice(rset.flat_values_slice()) };
                for (&k, &v) in rk.iter().zip(rv.iter()) {
                    match self.attrset_get(lhs, k) {
                        Some(existing) => {
                            if !existing.identical(v) {
                                all_identical = false;
                            }
                        }
                        None => {
                            all_identical = false;
                            new_keys += 1;
                        }
                    }
                }
            } else {
                let rk = if rset.is_flat() {
                    unsafe { arena_slice(rset.flat_keys_slice()) }
                } else {
                    unsafe { arena_slice(rset.lazy_node().key_table.keys) }
                };
                for &k in rk {
                    if !self.attrset_contains_key(lhs, k) {
                        new_keys += 1;
                    }
                }
            }
            if all_identical {
                return lhs;
            }
            let new_len = (lset.len() as u32) + new_keys;
            let depth = lset.overlay_depth() + 1;
            let node_box = self.arena.alloc(OverlayNode {
                base: lhs,
                patch: rhs,
                materialized: AtomicPtr::new(std::ptr::null_mut()),
            });
            let node_ptr = NonNull::new(node_box.as_ptr().cast_mut()).expect("non-null arena box");
            return self.push_attrset(AttrSet::overlay(node_ptr, new_len, depth));
        }

        let lflat = self.ensure_flat_readonly(lset);
        let rflat = self.ensure_flat_readonly(rset);
        let lk = unsafe { arena_slice(lflat.keys) };
        let rk = unsafe { arena_slice(rflat.keys) };
        let lv = unsafe { arena_slice(lflat.values) };
        let rv = unsafe { arena_slice(rflat.values) };

        self.scratch_keys.clear();
        self.scratch_vals.clear();
        self.scratch_keys.reserve(lk.len() + rk.len());
        self.scratch_vals.reserve(lk.len() + rk.len());

        let mut keys_unchanged = true;
        let (mut i, mut j) = (0, 0);
        while i < lk.len() && j < rk.len() {
            if lk[i] < rk[j] {
                self.scratch_keys.push(lk[i]);
                self.scratch_vals.push(lv[i]);
                i += 1;
            } else if rk[j] < lk[i] {
                keys_unchanged = false;
                self.scratch_keys.push(rk[j]);
                self.scratch_vals.push(rv[j]);
                j += 1;
            } else {
                self.scratch_keys.push(rk[j]);
                self.scratch_vals.push(rv[j]);
                i += 1;
                j += 1;
            }
        }
        if i < lk.len() {
            self.scratch_keys.extend_from_slice(&lk[i..]);
            self.scratch_vals.extend_from_slice(&lv[i..]);
        }
        if j < rk.len() {
            keys_unchanged = false;
            self.scratch_keys.extend_from_slice(&rk[j..]);
            self.scratch_vals.extend_from_slice(&rv[j..]);
        }
        let (keys_slice, hash_ptr, hash_mask) = if keys_unchanged {
            (lflat.keys, lflat.hash_ptr, lflat.hash_mask)
        } else {
            (self.arena.alloc_slice_copy(&self.scratch_keys), None, 0)
        };
        let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
        self.push_attrset(AttrSet::flat(keys_slice, vals_slice, hash_ptr, hash_mask))
    }

    pub fn attrset_intersect(&mut self, a: AttrSetId, b: AttrSetId) -> AttrSetId {
        if a == b {
            return b;
        }
        let aset = self.attrset_ref(a);
        let bset = self.attrset_ref(b);
        if aset.is_empty() || bset.is_empty() {
            return self.push_attrset(AttrSet::empty());
        }
        if aset.len().saturating_mul(16) < bset.len() {
            let aflat = self.ensure_flat_readonly(aset);
            let ak_len = aflat.keys.len();
            let b_len = bset.len();
            self.scratch_keys.clear();
            self.scratch_vals.clear();
            for i in 0..ak_len {
                let k = unsafe { *arena_slice(aflat.keys).get_unchecked(i) };
                if let Some(v) = self.attrset_get(b, k) {
                    self.scratch_keys.push(k);
                    self.scratch_vals.push(v);
                }
            }
            if self.scratch_keys.len() == b_len {
                return b;
            }
            let ks = self.arena.alloc_slice_copy(&self.scratch_keys);
            let vs = self.arena.alloc_slice_copy(&self.scratch_vals);
            return self.push_attrset(AttrSet::flat(ks, vs, None, 0));
        }
        let aflat = self.ensure_flat_readonly(aset);
        let bflat = self.ensure_flat_readonly(bset);
        let ak = unsafe { arena_slice(aflat.keys) };
        let bk = unsafe { arena_slice(bflat.keys) };
        let bv = unsafe { arena_slice(bflat.values) };
        self.scratch_keys.clear();
        self.scratch_vals.clear();
        let (mut i, mut j) = (0, 0);
        while i < ak.len() && j < bk.len() {
            if ak[i] < bk[j] {
                i += 1;
            } else if bk[j] < ak[i] {
                j += 1;
            } else {
                self.scratch_keys.push(bk[j]);
                self.scratch_vals.push(bv[j]);
                i += 1;
                j += 1;
            }
        }
        if self.scratch_keys.len() == bk.len() {
            return b;
        }
        let ks = self.arena.alloc_slice_copy(&self.scratch_keys);
        let vs = self.arena.alloc_slice_copy(&self.scratch_vals);
        self.push_attrset(AttrSet::flat(ks, vs, None, 0))
    }

    pub fn attrset_remove_sorted(
        &mut self,
        aid: AttrSetId,
        remove_sorted: &[StringId],
    ) -> AttrSetId {
        if remove_sorted.is_empty() {
            return aid;
        }
        let set = self.attrset_ref(aid);
        if set.is_empty() {
            return aid;
        }
        let flat = self.ensure_flat_readonly(set);
        let keys = unsafe { arena_slice(flat.keys) };
        let vals = unsafe { arena_slice(flat.values) };
        self.scratch_keys.clear();
        self.scratch_vals.clear();
        let mut removed_any = false;
        let (mut i, mut j) = (0, 0);
        while i < keys.len() && j < remove_sorted.len() {
            if keys[i] < remove_sorted[j] {
                self.scratch_keys.push(keys[i]);
                self.scratch_vals.push(vals[i]);
                i += 1;
            } else if remove_sorted[j] < keys[i] {
                j += 1;
            } else {
                removed_any = true;
                i += 1;
                j += 1;
            }
        }
        if !removed_any && j == remove_sorted.len() {
            return aid;
        }
        if i < keys.len() {
            self.scratch_keys.extend_from_slice(&keys[i..]);
            self.scratch_vals.extend_from_slice(&vals[i..]);
        }
        if !removed_any {
            return aid;
        }
        let ks = self.arena.alloc_slice_copy(&self.scratch_keys);
        let vs = self.arena.alloc_slice_copy(&self.scratch_vals);
        self.push_attrset(AttrSet::flat(ks, vs, None, 0))
    }

    // --- Closures, Thunks, PartialBuiltins ---

    #[inline]
    pub fn intern_value_slice(&self, vals: &[Value]) -> ArenaSlice<Value> {
        self.arena.alloc_slice_copy(vals)
    }

    #[inline]
    pub fn alloc_closure_with_slice(
        &self,
        chunk_id: u32,
        upvalues: &[Value],
        with_stack: ArenaSlice<Value>,
    ) -> ClosureId {
        let upvalues = self.arena.alloc_slice_copy(upvalues);
        self.push_closure(Closure::new(chunk_id, upvalues, with_stack))
    }

    #[inline]
    pub fn closure_chunk(&self, id: ClosureId) -> u32 {
        self.frozen.closure_chunk(id)
    }

    #[inline]
    pub fn closure_upvalues(&self, id: ClosureId) -> &[Value] {
        let slice = unsafe { (&*id.as_ptr::<Closure>()).upvalues_slice() };
        unsafe { arena_slice(slice) }
    }

    #[inline]
    pub fn closure_with_stack(&self, id: ClosureId) -> &[Value] {
        let slice = unsafe { (&*id.as_ptr::<Closure>()).with_stack_slice() };
        unsafe { arena_slice(slice) }
    }

    #[inline]
    pub fn alloc_thunk_with_slice(
        &self,
        chunk_id: u32,
        upvalues: &[Value],
        with_stack: ArenaSlice<Value>,
    ) -> ThunkId {
        let thunk = if with_stack.is_empty() && upvalues.len() <= 2 {
            Thunk::new_inline(chunk_id, upvalues)
        } else if with_stack.len() == 1 && upvalues.len() <= 1 {
            let with_env = unsafe { arena_slice(with_stack)[0] };
            Thunk::new_inline_with1(chunk_id, upvalues, with_env)
        } else {
            let upvalues = self.arena.alloc_slice_copy(upvalues);
            Thunk::new(chunk_id, upvalues, with_stack)
        };
        self.push_thunk(thunk)
    }

    #[inline]
    pub fn alloc_placeholder_thunk(&self) -> ThunkId {
        self.push_thunk(Thunk::placeholder())
    }

    #[inline]
    pub fn init_thunk_with_slice(
        &self,
        id: ThunkId,
        chunk_id: u32,
        upvalues: &[Value],
        with_stack: ArenaSlice<Value>,
    ) {
        let thunk = unsafe { &*id.as_ptr::<Thunk>() };
        if with_stack.is_empty() && upvalues.len() <= 2 {
            thunk.init_inline(chunk_id, upvalues);
        } else if with_stack.len() == 1 && upvalues.len() <= 1 {
            let with_env = unsafe { arena_slice(with_stack)[0] };
            thunk.init_inline_with1(chunk_id, upvalues, with_env);
        } else {
            let upvalues = self.arena.alloc_slice_copy(upvalues);
            thunk.init_body(chunk_id, upvalues, with_stack);
        }
    }

    #[inline]
    pub fn alloc_call2_str_thunk(
        &self,
        chunk_id: u32,
        func: Value,
        key: StringId,
        arg2: Value,
    ) -> ThunkId {
        self.push_thunk(Thunk::new_call2_str(chunk_id, func, key, arg2))
    }

    #[inline]
    pub fn alloc_select_attr_thunk(&self, chunk_id: u32, set: Value, key: StringId) -> ThunkId {
        self.push_thunk(Thunk::new_select_attr(chunk_id, set, key))
    }

    #[inline]
    pub fn init_select_attr_thunk(&self, id: ThunkId, chunk_id: u32, set: Value, key: StringId) {
        unsafe { (&*id.as_ptr::<Thunk>()).init_select_attr(chunk_id, set, key) };
    }

    #[inline]
    pub fn alloc_partial_builtin(&self, builtin_id: u16, args: &[Value]) -> PartialBuiltinId {
        let slice = self.arena.alloc_slice_copy(args);
        let b = self.arena.alloc(PartialBuiltin {
            builtin_id,
            args: slice,
        });
        PartialBuiltinId::from_ptr(unsafe { NonNull::new_unchecked(b.as_ptr().cast_mut()) })
    }

    #[inline]
    pub fn resolve_builtin(&self, v: Value) -> Option<(u16, Option<PartialBuiltinId>)> {
        self.frozen.resolve_builtin(v)
    }

    #[inline]
    pub fn partial_builtin_args(&self, id: PartialBuiltinId) -> &[Value] {
        let slice = unsafe { (&*id.as_ptr::<PartialBuiltin>()).args };
        unsafe { arena_slice(slice) }
    }

    #[inline]
    pub fn is_thunk_unevaluated(&self, id: ThunkId) -> bool {
        unsafe { &*id.as_ptr::<Thunk>() }.state() == crate::thunk::ThunkState::Unevaluated
    }

    #[inline]
    pub fn try_claim_thunk(&self, id: ThunkId, tid: u64) -> ThunkClaim<'_> {
        let thunk = unsafe { &*id.as_ptr::<Thunk>() };
        match thunk.try_claim(tid) {
            ClaimOutcome::AlreadyEvaluated(v) => ThunkClaim::AlreadyEvaluated(v),
            ClaimOutcome::Claimed { chunk_id } => ThunkClaim::Claimed {
                chunk_id,
                upvalues: thunk.upvalues(),
                with_stack: thunk.with_stack(),
            },
            ClaimOutcome::Cycle => ThunkClaim::Cycle,
            ClaimOutcome::Blackholed => ThunkClaim::Blackholed,
            ClaimOutcome::Contended { owner_tid } => ThunkClaim::Contended { owner_tid },
        }
    }

    #[inline]
    pub fn thunk_upvalue(&self, id: ThunkId, idx: usize) -> Value {
        unsafe { (&*id.as_ptr::<Thunk>()).upvalue(idx) }
    }

    #[inline]
    pub fn thunk_upvalues(&self, id: ThunkId) -> &[Value] {
        unsafe { (&*id.as_ptr::<Thunk>()).upvalues() }
    }

    #[inline]
    pub fn thunk_has_with_stack(&self, id: ThunkId) -> bool {
        unsafe { (&*id.as_ptr::<Thunk>()).has_with_stack() }
    }

    #[inline]
    pub fn thunk_with_stack(&self, id: ThunkId) -> &[Value] {
        unsafe { (&*id.as_ptr::<Thunk>()).with_stack() }
    }

    #[inline]
    pub fn thunk_call2_str(&self, id: ThunkId) -> Option<(Value, StringId, Value)> {
        unsafe { (&*id.as_ptr::<Thunk>()).call2_str_args() }
    }

    #[inline]
    pub fn thunk_evaluated_value(&self, id: ThunkId) -> Option<Value> {
        unsafe { (&*id.as_ptr::<Thunk>()).evaluated_value() }
    }

    #[inline]
    pub fn thunk_select_attr(&self, id: ThunkId) -> Option<(Value, StringId)> {
        unsafe { (&*id.as_ptr::<Thunk>()).select_attr_args() }
    }

    #[inline]
    pub fn finish_thunk(&self, id: ThunkId, val: Value) {
        unsafe { (&*id.as_ptr::<Thunk>()).finish(val) };
    }

    #[inline]
    pub fn reset_thunk_on_error(&self, id: ThunkId) {
        unsafe { (&*id.as_ptr::<Thunk>()).reset_on_error() };
    }

    #[inline]
    pub fn wait_on_contended_thunk(
        &self,
        id: ThunkId,
        my_tid: u64,
        owner_tid: u64,
        wait_graph: &crate::ThunkWaitGraph,
        max_wait: std::time::Duration,
    ) -> crate::SpeculativeWaitOutcome {
        let thunk = unsafe { &*id.as_ptr::<Thunk>() };
        wait_graph.wait_or_detect_cycle_speculative(my_tid, owner_tid, thunk, max_wait)
    }

    #[inline]
    pub fn notify_thunk_if_awaited(
        &self,
        id: ThunkId,
        my_tid: u64,
        wait_graph: &crate::ThunkWaitGraph,
    ) {
        let thunk = unsafe { &*id.as_ptr::<Thunk>() };
        wait_graph.notify_thunk_if_awaited(my_tid, thunk);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HeapStats {
    pub arena_bytes: usize,
    pub paths: usize,
    pub lists: usize,
    pub attrsets: usize,
    pub closures: usize,
    pub thunks: usize,
    pub partials: usize,
    pub arena_str_bytes: usize,
    pub list_alloc_bytes: usize,
    pub list_concat_bytes: usize,
    pub attrset_update_bytes: usize,
    pub overlay_mat_bytes: usize,
}

/// Safe view of a thunk claim outcome with lifetime-bound slices.
#[derive(Debug)]
pub enum ThunkClaim<'a> {
    AlreadyEvaluated(Value),
    Claimed {
        chunk_id: u32,
        upvalues: &'a [Value],
        with_stack: &'a [Value],
    },
    Cycle,
    Blackholed,
    Contended {
        owner_tid: u64,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::ContextElement;
    use jix_arena::Interner;

    #[test]
    fn value_nan_boxing_8_bytes_and_roundtrips() {
        assert_eq!(std::mem::size_of::<Value>(), 8);
        let mut heap = ValueHeap::new();
        assert!(Value::null().is_null());
        assert_eq!(Value::bool(true).as_bool(), Some(true));
        assert_eq!(Value::bool(false).as_bool(), Some(false));

        // Inline 47-bit signed ints (positive, negative, boundaries)
        for n in [
            0,
            1,
            -1,
            42,
            -42,
            i32::MIN as i64,
            i32::MAX as i64,
            crate::SMALL_INT_MIN,
            crate::SMALL_INT_MAX,
        ] {
            let v = heap.make_int(n);
            assert_eq!(v.as_inline_int(), Some(n));
            assert_eq!(heap.get_int(v), Some(n));
        }
        // Full 64-bit boxed ints (beyond i47)
        for n in [
            i64::MIN,
            i64::MAX,
            crate::SMALL_INT_MIN - 1,
            crate::SMALL_INT_MAX + 1,
        ] {
            let v = heap.make_int(n);
            assert_eq!(v.as_inline_int(), None);
            assert_eq!(heap.get_int(v), Some(n));
        }

        // Floats including negative zero, infinities, NaN
        for f in [0.0, -0.0, 3.25, -1e100, f64::INFINITY, f64::NEG_INFINITY] {
            let v = Value::float(f);
            assert_eq!(v.as_float(), Some(f));
        }
        assert!(Value::float(f64::NAN).as_float().unwrap().is_nan());
    }

    #[test]
    fn attrset_soa_small_large_and_update() {
        let interner = Interner::new();
        let mut heap = ValueHeap::new();

        let ka = interner.intern("a");
        let kb = interner.intern("b");
        let kc = interner.intern("c");

        let s1 = heap.alloc_attrset(vec![
            AttrEntry {
                key: kb,
                value: Value::int_inline(2),
            },
            AttrEntry {
                key: ka,
                value: Value::int_inline(1),
            },
        ]);
        let s2 = heap.alloc_attrset(vec![
            AttrEntry {
                key: kb,
                value: Value::int_inline(20),
            },
            AttrEntry {
                key: kc,
                value: Value::int_inline(30),
            },
        ]);
        let merged = heap.attrset_update(s1, s2);

        assert_eq!(heap.get_int(heap.attrset_get(merged, ka).unwrap()), Some(1));
        assert_eq!(
            heap.get_int(heap.attrset_get(merged, kb).unwrap()),
            Some(20)
        );
        assert_eq!(
            heap.get_int(heap.attrset_get(merged, kc).unwrap()),
            Some(30)
        );

        // Large attrset (>= 16 keys) uses binary search on SoA keys
        let mut large_entries = Vec::new();
        let mut keys = Vec::new();
        for i in 0..64 {
            let k = interner.intern(&format!("key_{i}"));
            keys.push(k);
            large_entries.push(AttrEntry {
                key: k,
                value: Value::int_inline(i),
            });
        }
        let large = heap.alloc_attrset(large_entries);
        for (i, &k) in keys.iter().enumerate() {
            assert_eq!(
                heap.get_int(heap.attrset_get(large, k).unwrap()),
                Some(i as i64)
            );
        }
    }

    #[test]
    fn attrset_hash_index_and_lazy_overlay_chains() {
        let interner = Interner::new();
        let mut heap = ValueHeap::new();

        // Build a 600-key base attrset (>= OVERLAY_MIN_BASE & >= HASH_INDEX_THRESHOLD)
        let mut base_entries = Vec::with_capacity(600);
        let mut base_keys = Vec::with_capacity(600);
        for i in 0..600 {
            let k = interner.intern(&format!("pkg_{i}"));
            base_keys.push(k);
            base_entries.push(AttrEntry {
                key: k,
                value: Value::int_inline(i),
            });
        }
        let base = heap.alloc_attrset(base_entries);
        assert_eq!(heap.attrset_len(base), 600);
        for (i, &k) in base_keys.iter().enumerate() {
            assert_eq!(
                heap.get_int(heap.attrset_get(base, k).unwrap()),
                Some(i as i64)
            );
        }

        // No-op overlay returns identical AttrSetId
        let noop_patch = heap.alloc_attrset(vec![AttrEntry {
            key: base_keys[10],
            value: Value::int_inline(10),
        }]);
        assert_eq!(heap.attrset_update(base, noop_patch), base);

        // Stack 14 overlays (crossing MAX_OVERLAY_DEPTH = 12), overriding existing keys and adding new ones
        let mut cur = base;
        let mut extra_keys = Vec::new();
        for layer in 0..14i64 {
            let new_k = interner.intern(&format!("extra_{layer}"));
            extra_keys.push(new_k);
            let patch = heap.alloc_attrset(vec![
                AttrEntry {
                    key: base_keys[0],
                    value: Value::int_inline(1000 + layer),
                },
                AttrEntry {
                    key: base_keys[layer as usize + 1],
                    value: Value::int_inline(2000 + layer),
                },
                AttrEntry {
                    key: new_k,
                    value: Value::int_inline(3000 + layer),
                },
            ]);
            cur = heap.attrset_update(cur, patch);
            assert_eq!(heap.attrset_len(cur), 600 + (layer as usize) + 1);
            // Check overlay lookups before materialization
            assert_eq!(
                heap.get_int(heap.attrset_get(cur, base_keys[0]).unwrap()),
                Some(1000 + layer)
            );
            assert_eq!(
                heap.get_int(heap.attrset_get(cur, new_k).unwrap()),
                Some(3000 + layer)
            );
            // FrozenHeap lookup on unmaterialized overlay
            let frozen = heap.freeze();
            assert_eq!(
                frozen.get_int(frozen.attrset_get(cur, base_keys[0]).unwrap()),
                Some(1000 + layer)
            );
            assert_eq!(
                frozen.get_int(frozen.attrset_get(cur, base_keys[500]).unwrap()),
                Some(500)
            );
        }

        // Small intersect with large overlay
        let small = heap.alloc_attrset(vec![
            AttrEntry {
                key: base_keys[0],
                value: Value::null(),
            },
            AttrEntry {
                key: extra_keys[5],
                value: Value::null(),
            },
            AttrEntry {
                key: interner.intern("missing"),
                value: Value::null(),
            },
        ]);
        let inter = heap.attrset_intersect(small, cur);
        assert_eq!(heap.attrset_len(inter), 2);
        assert_eq!(
            heap.get_int(heap.attrset_get(inter, base_keys[0]).unwrap()),
            Some(1013)
        );
        assert_eq!(
            heap.get_int(heap.attrset_get(inter, extra_keys[5]).unwrap()),
            Some(3005)
        );

        // Materialize an intermediate overlay via attrset_keys / attrset_values and verify full parity
        let mid_patch = heap.alloc_attrset(vec![
            AttrEntry {
                key: base_keys[0],
                value: Value::int_inline(9999),
            },
            AttrEntry {
                key: interner.intern("brand_new"),
                value: Value::int_inline(7777),
            },
        ]);
        let ov = heap.attrset_update(base, mid_patch);
        assert_eq!(heap.attrset_len(ov), 601);
        let ks = heap.attrset_keys(ov);
        let vs = heap.attrset_values(ov);
        assert_eq!(ks.len(), 601);
        assert_eq!(vs.len(), 601);
        assert!(ks.windows(2).all(|w| w[0] < w[1]));
        let pos0 = ks.binary_search(&base_keys[0]).unwrap();
        assert_eq!(heap.get_int(vs[pos0]), Some(9999));
        let pos_new = ks.binary_search(&interner.intern("brand_new")).unwrap();
        assert_eq!(heap.get_int(vs[pos_new]), Some(7777));
    }

    #[test]
    fn thunk_lifecycle_and_cycle_detection() {
        let mut heap = ValueHeap::new();
        let t = heap.alloc_thunk(7, &[Value::int_inline(99)], &[]);

        match heap.try_claim_thunk(t, 1) {
            ThunkClaim::Claimed {
                chunk_id, upvalues, ..
            } => {
                assert_eq!(chunk_id, 7);
                assert_eq!(upvalues[0].as_inline_int(), Some(99));
            }
            other => panic!("expected Claimed, got {other:?}"),
        }

        assert!(matches!(heap.try_claim_thunk(t, 1), ThunkClaim::Cycle));
        assert!(matches!(heap.try_claim_thunk(t, 1), ThunkClaim::Blackholed));

        heap.reset_thunk_on_error(t);
        assert!(matches!(
            heap.try_claim_thunk(t, 1),
            ThunkClaim::Claimed { .. }
        ));
        heap.finish_thunk(t, Value::int_inline(123));

        match heap.try_claim_thunk(t, 1) {
            ThunkClaim::AlreadyEvaluated(v) => assert_eq!(v.as_inline_int(), Some(123)),
            other => panic!("expected AlreadyEvaluated, got {other:?}"),
        }
    }

    #[test]
    fn string_context_dedup_and_merge() {
        let interner = Interner::new();
        let mut heap = ValueHeap::new();
        let p1 = interner.intern("/nix/store/aaa-foo");
        let p2 = interner.intern("/nix/store/bbb-bar");

        let c1 = heap.contexts.single(ContextElement::Plain(p1));
        let c2 = heap.contexts.single(ContextElement::Plain(p2));
        let c1_dup = heap.contexts.single(ContextElement::Plain(p1));
        assert_eq!(c1, c1_dup);
        assert_eq!(heap.contexts.merge(0, c1), c1);
        assert_eq!(heap.contexts.merge(c1, 0), c1);
        assert_eq!(heap.contexts.merge(c1, c1), c1);

        let merged = heap.contexts.merge(c1, c2);
        assert_eq!(heap.contexts.get(merged).len(), 2);

        // Verify NaN-boxed plain vs ctx vs arena long string roundtrip
        let plain = heap.make_string(p1, 0);
        assert_eq!(plain.as_plain_string(), Some(p1));
        assert_eq!(heap.get_string(plain, &interner), Some((p1, 0)));

        let with_ctx = heap.make_string(p1, merged);
        assert_eq!(with_ctx.as_plain_string(), None);
        assert_eq!(heap.get_string(with_ctx, &interner), Some((p1, merged)));

        let long_text = "x".repeat(600);
        let long_plain = heap.make_str(&long_text, 0, &interner);
        assert!(long_plain.as_arena_string().is_some());
        assert_eq!(
            heap.get_str(long_plain, &interner),
            Some((long_text.as_str(), 0))
        );
        assert_eq!(interner.get(&long_text), None);
        let long_ctx = heap.with_string_ctx(long_plain, merged).unwrap();
        assert_eq!(
            heap.get_str(long_ctx, &interner),
            Some((long_text.as_str(), merged))
        );
        let interned_same = Value::string_plain(interner.intern(&long_text));
        assert!(heap.strings_equal(long_plain, interned_same, &interner));
        assert!(heap.strings_equal(long_ctx, interned_same, &interner));
    }

    #[test]
    fn thunk_inline_upvalues_zero_one_two_and_out_of_line() {
        let interner = Interner::new();
        let mut heap = ValueHeap::new();

        // 0, 1, 2 upvalues with empty with_stack => stored inline inside 32-byte Thunk
        let t0 = heap.alloc_thunk(10, &[], &[]);
        let t1 = heap.alloc_thunk(11, &[Value::int_inline(101)], &[]);
        let t2 = heap.alloc_thunk(12, &[Value::int_inline(201), Value::int_inline(202)], &[]);
        // 3 upvalues => out-of-line arena slice
        let t3 = heap.alloc_thunk(
            13,
            &[
                Value::int_inline(301),
                Value::int_inline(302),
                Value::int_inline(303),
            ],
            &[],
        );
        // 1 upvalue + 1 with_env => inline (`INLINE_WITH1_FLAG`)
        let tw1 = heap.alloc_thunk(14, &[Value::int_inline(401)], &[Value::int_inline(999)]);
        // 1 upvalue + 2 with_envs => out-of-line
        let tw2 = heap.alloc_thunk(
            15,
            &[Value::int_inline(501)],
            &[Value::int_inline(998), Value::int_inline(999)],
        );
        // Specialized inline call2_str thunk (`mapAttrs` fast path)
        let key_sid = interner.intern("hello");
        let tc2 =
            heap.alloc_call2_str_thunk(1, Value::int_inline(777), key_sid, Value::int_inline(888));

        assert_eq!(heap.thunk_inline_upvalues(t0).map(<[Value]>::len), Some(0));
        assert_eq!(heap.thunk_inline_upvalues(t1).map(<[Value]>::len), Some(1));
        assert_eq!(heap.thunk_inline_upvalues(t2).map(<[Value]>::len), Some(2));
        assert!(heap.thunk_inline_upvalues(t3).is_none());
        assert_eq!(heap.thunk_inline_upvalues(tw1).map(<[Value]>::len), Some(1));
        assert!(heap.thunk_inline_upvalues(tw2).is_none());

        assert!(!heap.thunk_has_with_stack(t0));
        assert!(!heap.thunk_has_with_stack(t2));
        assert!(!heap.thunk_has_with_stack(t3));
        assert!(heap.thunk_has_with_stack(tw1));
        assert!(heap.thunk_has_with_stack(tw2));
        assert!(!heap.thunk_has_with_stack(tc2));

        assert_eq!(heap.thunk_upvalue(t1, 0).as_inline_int(), Some(101));
        assert_eq!(heap.thunk_upvalue(t2, 0).as_inline_int(), Some(201));
        assert_eq!(heap.thunk_upvalue(t2, 1).as_inline_int(), Some(202));
        assert_eq!(heap.thunk_upvalue(t3, 2).as_inline_int(), Some(303));
        assert_eq!(heap.thunk_upvalue(tw1, 0).as_inline_int(), Some(401));
        assert_eq!(heap.thunk_with_stack(tw1)[0].as_inline_int(), Some(999));
        assert_eq!(heap.thunk_upvalue(tw2, 0).as_inline_int(), Some(501));
        assert_eq!(heap.thunk_with_stack(tw2).len(), 2);

        // Verify call2_str inline thunk extraction + upvalue(idx) + claim + reset
        let (f, k, a2) = heap.thunk_call2_str(tc2).expect("call2_str args");
        assert_eq!(f.as_inline_int(), Some(777));
        assert_eq!(k, key_sid);
        assert_eq!(a2.as_inline_int(), Some(888));
        assert_eq!(heap.thunk_upvalue(tc2, 0).as_inline_int(), Some(777));
        assert_eq!(heap.thunk_upvalue(tc2, 1).as_plain_string(), Some(key_sid));
        assert_eq!(heap.thunk_upvalue(tc2, 2).as_inline_int(), Some(888));
        assert!(matches!(
            heap.try_claim_thunk_unsync(tc2, 1),
            ThunkClaim::Claimed { chunk_id: 1, .. }
        ));
        heap.reset_thunk_on_error_unsync(tc2);
        assert_eq!(heap.thunk_call2_str(tc2).map(|(_, k, _)| k), Some(key_sid));

        // Placeholder initialized inline + error reset preserves inline upvalues
        let ph = heap.alloc_placeholder_thunk();
        heap.init_thunk(ph, 20, &[Value::int_inline(7), Value::int_inline(8)], &[]);
        assert_eq!(heap.thunk_inline_upvalues(ph).map(<[Value]>::len), Some(2));
        match heap.try_claim_thunk_unsync(ph, 1) {
            ThunkClaim::Claimed {
                chunk_id,
                upvalues,
                with_stack,
            } => {
                assert_eq!(chunk_id, 20);
                assert_eq!(upvalues.len(), 2);
                assert_eq!(upvalues[0].as_inline_int(), Some(7));
                assert_eq!(upvalues[1].as_inline_int(), Some(8));
                assert!(with_stack.is_empty());
            }
            other => panic!("expected Claimed, got {other:?}"),
        }
        heap.reset_thunk_on_error_unsync(ph);
        assert_eq!(heap.thunk_upvalue(ph, 0).as_inline_int(), Some(7));
        assert_eq!(heap.thunk_upvalue(ph, 1).as_inline_int(), Some(8));
        assert!(matches!(
            heap.try_claim_thunk_unsync(ph, 1),
            ThunkClaim::Claimed { chunk_id: 20, .. }
        ));
        heap.finish_thunk_unsync(ph, Value::int_inline(15));
        assert!(matches!(
            heap.try_claim_thunk_unsync(ph, 1),
            ThunkClaim::AlreadyEvaluated(v) if v.as_inline_int() == Some(15)
        ));

        // Placeholder initialized out-of-line
        let ph2 = heap.alloc_placeholder_thunk();
        heap.init_thunk(
            ph2,
            21,
            &[
                Value::int_inline(1),
                Value::int_inline(2),
                Value::int_inline(3),
            ],
            &[Value::int_inline(42)],
        );
        assert!(heap.thunk_inline_upvalues(ph2).is_none());
        assert_eq!(heap.thunk_upvalue(ph2, 2).as_inline_int(), Some(3));
        assert_eq!(heap.thunk_with_stack(ph2)[0].as_inline_int(), Some(42));
    }
}
