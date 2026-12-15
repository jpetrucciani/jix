use jix_arena::{ArenaSlice, BumpArena, StringId};

use crate::attrset::{AttrEntry, AttrSet, Closure, LINEAR_SCAN_THRESHOLD, PartialBuiltin};
use crate::context::StringContextTable;
use crate::thunk::{ClaimOutcome, Thunk};
use crate::value::{
    AttrSetId, BigIntId, ClosureId, CtxStringId, ListId, PartialBuiltinId, PathId, ThunkId, Value,
};

const THUNK_SLAB_SHIFT: usize = 12;
const THUNK_SLAB_SIZE: usize = 1 << THUNK_SLAB_SHIFT; // 4096 * 32B = 128 KiB per slab
const THUNK_SLAB_MASK: usize = THUNK_SLAB_SIZE - 1;

/// Fixed-block slab for 32-byte `Thunk` objects (128 KiB per block).
///
/// Eliminates the 8-byte-per-thunk `Vec<ArenaBox<Thunk>>` pointer table (~128 MB on `voyager`),
/// removes one pointer indirection on every `force`/`LoadUpvalue`, avoids `Vec` doubling
/// copies, and keeps every `Thunk` address immovable for the lifetime of `ValueHeap`.
struct ThunkSlab {
    slabs: Vec<Vec<Thunk>>,
    len: usize,
}

impl ThunkSlab {
    fn new() -> Self {
        Self {
            slabs: Vec::new(),
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, thunk: Thunk) -> ThunkId {
        let id = ThunkId(self.len as u32);
        if self.slabs.last().is_none_or(|s| s.len() == THUNK_SLAB_SIZE) {
            let mut slab = Vec::with_capacity(THUNK_SLAB_SIZE);
            slab.push(thunk);
            self.slabs.push(slab);
        } else {
            self.slabs.last_mut().unwrap().push(thunk);
        }
        self.len += 1;
        id
    }

    #[inline]
    fn get(&self, id: ThunkId) -> &Thunk {
        let idx = id.0 as usize;
        &self.slabs[idx >> THUNK_SLAB_SHIFT][idx & THUNK_SLAB_MASK]
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }
}

/// Evaluation heap combining a `BumpArena` for zero-GC region allocation,
/// compact SoA `AttrSet`s with zero `HashMap` drop overhead,
/// handle tables for safe `#![forbid(unsafe_code)]` access from `jix-vm`,
/// and an out-of-band `StringContextTable`.
pub struct ValueHeap {
    arena: BumpArena,
    pub contexts: StringContextTable,
    big_ints: Vec<i64>,
    ctx_strings: Vec<(StringId, u32)>,
    paths: Vec<ArenaSlice<u8>>,
    lists: Vec<ArenaSlice<Value>>,
    attrsets: Vec<AttrSet>,
    closures: Vec<Closure>,
    thunks: ThunkSlab,
    partials: Vec<PartialBuiltin>,
    /// Reusable scratch buffers to avoid heap `Vec` malloc/free on `//`, `++`,
    /// `intersectAttrs`, `removeAttrs`, and `alloc_attrset_sorted`.
    scratch_keys: Vec<StringId>,
    scratch_vals: Vec<Value>,
}

impl Default for ValueHeap {
    fn default() -> Self {
        Self::new()
    }
}

impl ValueHeap {
    pub fn new() -> Self {
        Self {
            arena: BumpArena::new(),
            contexts: StringContextTable::new(),
            big_ints: Vec::new(),
            ctx_strings: Vec::new(),
            paths: Vec::new(),
            lists: Vec::new(),
            attrsets: Vec::new(),
            closures: Vec::new(),
            thunks: ThunkSlab::new(),
            partials: Vec::new(),
            scratch_keys: Vec::with_capacity(64),
            scratch_vals: Vec::with_capacity(64),
        }
    }

    pub fn with_capacity(arena_bytes: usize) -> Self {
        Self {
            arena: BumpArena::with_capacity(arena_bytes),
            contexts: StringContextTable::new(),
            big_ints: Vec::new(),
            ctx_strings: Vec::new(),
            paths: Vec::new(),
            lists: Vec::new(),
            attrsets: Vec::new(),
            closures: Vec::new(),
            thunks: ThunkSlab::new(),
            partials: Vec::new(),
            scratch_keys: Vec::with_capacity(64),
            scratch_vals: Vec::with_capacity(64),
        }
    }

    // --- NaN-boxed Int & String helpers ---

    /// Construct a `Value` for any `i64` (inline 47-bit fast path; rare >47-bit boxed).
    #[inline]
    pub fn make_int(&mut self, n: i64) -> Value {
        if let Some(v) = Value::try_inline_int(n) {
            v
        } else {
            let id = BigIntId(self.big_ints.len() as u32);
            self.big_ints.push(n);
            Value::big_int(id)
        }
    }

    /// Extract full `i64` from a `Value` (inline fast path or boxed lookup).
    #[inline]
    pub fn get_int(&self, v: Value) -> Option<i64> {
        if let Some(n) = v.as_inline_int() {
            Some(n)
        } else {
            v.as_big_int().map(|id| self.big_ints[id.0 as usize])
        }
    }

    /// Construct a string `Value` (inline fast path when `ctx_id == 0`).
    #[inline]
    pub fn make_string(&mut self, id: StringId, ctx_id: u32) -> Value {
        if ctx_id == 0 {
            Value::string_plain(id)
        } else {
            let cid = CtxStringId(self.ctx_strings.len() as u32);
            self.ctx_strings.push((id, ctx_id));
            Value::string_with_ctx(cid)
        }
    }

    /// Extract `(StringId, ctx_id)` from a string `Value`.
    #[inline]
    pub fn get_string(&self, v: Value) -> Option<(StringId, u32)> {
        if let Some(sid) = v.as_plain_string() {
            Some((sid, 0))
        } else {
            v.as_ctx_string()
                .map(|cid| self.ctx_strings[cid.0 as usize])
        }
    }

    // --- Paths ---

    pub fn alloc_path(&mut self, path: &str) -> PathId {
        let slice = self.arena.alloc_str(path);
        let id = PathId(self.paths.len() as u32);
        self.paths.push(slice);
        id
    }

    #[inline]
    pub fn path(&self, id: PathId) -> &str {
        let slice = self.paths[id.0 as usize];
        // SAFETY: `slice` was allocated via `self.arena.alloc_str`.
        unsafe { self.arena.get_str(slice) }
    }

    // --- Lists ---

    pub fn alloc_list(&mut self, elems: &[Value]) -> ListId {
        let slice = self.arena.alloc_slice_copy(elems);
        let id = ListId(self.lists.len() as u32);
        self.lists.push(slice);
        id
    }

    /// Concatenate two lists (`l1 ++ l2`) using the reusable scratch buffer (zero heap `Vec` allocs).
    pub fn alloc_list_concat(&mut self, l1: ListId, l2: ListId) -> ListId {
        let s1_handle = self.lists[l1.0 as usize];
        let s2_handle = self.lists[l2.0 as usize];
        if s1_handle.is_empty() {
            return l2;
        }
        if s2_handle.is_empty() {
            return l1;
        }
        self.scratch_vals.clear();
        // SAFETY: handles were allocated from `self.arena`.
        let s1 = unsafe { self.arena.get_slice(s1_handle) };
        let s2 = unsafe { self.arena.get_slice(s2_handle) };
        self.scratch_vals.reserve(s1.len() + s2.len());
        self.scratch_vals.extend_from_slice(s1);
        self.scratch_vals.extend_from_slice(s2);
        let slice = self.arena.alloc_slice_copy(&self.scratch_vals);
        let id = ListId(self.lists.len() as u32);
        self.lists.push(slice);
        id
    }

    #[inline]
    pub fn list(&self, id: ListId) -> &[Value] {
        let slice = self.lists[id.0 as usize];
        // SAFETY: `slice` was allocated from `self.arena`.
        unsafe { self.arena.get_slice(slice) }
    }

    /// Return `tail` of a non-empty list in `O(1)` with ZERO element copies or heap allocations!
    #[inline]
    pub fn alloc_list_tail(&mut self, id: ListId) -> Option<ListId> {
        let slice = self.lists[id.0 as usize];
        let tail = slice.slice_from(1)?;
        let tail_id = ListId(self.lists.len() as u32);
        self.lists.push(tail);
        Some(tail_id)
    }

    // --- SoA AttrSets (zero HashMap, zero Drop, shared immutable key slices!) ---

    /// Allocate an attrset from unsorted entries. Sorts by `StringId` into SoA slices.
    pub fn alloc_attrset(&mut self, mut entries: Vec<AttrEntry>) -> AttrSetId {
        entries.sort_unstable_by_key(|e| e.key);
        self.alloc_attrset_sorted(&entries)
    }

    /// Allocate an attrset from already `StringId`-sorted `AttrEntry` slice (reusing scratch buffers).
    pub fn alloc_attrset_sorted(&mut self, entries: &[AttrEntry]) -> AttrSetId {
        if entries.is_empty() {
            let id = AttrSetId(self.attrsets.len() as u32);
            self.attrsets.push(AttrSet {
                keys: ArenaSlice::empty(),
                values: ArenaSlice::empty(),
            });
            return id;
        }
        self.scratch_keys.clear();
        self.scratch_vals.clear();
        self.scratch_keys.reserve(entries.len());
        self.scratch_vals.reserve(entries.len());
        for e in entries {
            self.scratch_keys.push(e.key);
            self.scratch_vals.push(e.value);
        }
        let keys_slice = self.arena.alloc_slice_copy(&self.scratch_keys);
        let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
        let id = AttrSetId(self.attrsets.len() as u32);
        self.attrsets.push(AttrSet {
            keys: keys_slice,
            values: vals_slice,
        });
        id
    }

    /// Intern a sorted key slice into the arena once so repeated `MakeStaticAttrSet` executions
    /// can share the exact `ArenaSlice<StringId>` with zero key copying.
    #[inline]
    pub fn intern_key_slice(&mut self, keys: &[StringId]) -> ArenaSlice<StringId> {
        self.arena.alloc_slice_copy(keys)
    }

    /// Return the underlying immutable `ArenaSlice<StringId>` for sharing across attrsets
    /// with identical shapes (e.g. `builtins.mapAttrs`, key-preserving `//`).
    #[inline]
    pub fn attrset_keys_slice(&self, id: AttrSetId) -> ArenaSlice<StringId> {
        self.attrsets[id.0 as usize].keys
    }

    /// Allocate an attrset reusing an existing immutable `ArenaSlice<StringId>` (zero key copy!).
    #[inline]
    pub fn alloc_attrset_with_keys(
        &mut self,
        keys: ArenaSlice<StringId>,
        values: &[Value],
    ) -> AttrSetId {
        debug_assert_eq!(keys.len(), values.len());
        let vals_slice = self.arena.alloc_slice_copy(values);
        let id = AttrSetId(self.attrsets.len() as u32);
        self.attrsets.push(AttrSet {
            keys,
            values: vals_slice,
        });
        id
    }

    /// Allocate an attrset reusing a sorted `ArenaSlice<StringId>`, reordering `values` by `perm`
    /// (used for L1.5 cached `MakeStaticAttrSet` chunks when session `StringId` order differs).
    pub fn alloc_attrset_with_keys_permuted(
        &mut self,
        keys: ArenaSlice<StringId>,
        values: &[Value],
        perm: &[u16],
    ) -> AttrSetId {
        debug_assert_eq!(keys.len(), perm.len());
        self.scratch_vals.clear();
        self.scratch_vals.reserve(perm.len());
        for &src_idx in perm {
            self.scratch_vals.push(values[src_idx as usize]);
        }
        let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
        let id = AttrSetId(self.attrsets.len() as u32);
        self.attrsets.push(AttrSet {
            keys,
            values: vals_slice,
        });
        id
    }

    /// Direct zero-copy SoA attrset allocation from parallel `StringId`-sorted keys and values!
    #[inline]
    pub fn alloc_attrset_soa(&mut self, keys: &[StringId], values: &[Value]) -> AttrSetId {
        debug_assert_eq!(keys.len(), values.len());
        let keys_slice = self.arena.alloc_slice_copy(keys);
        let vals_slice = self.arena.alloc_slice_copy(values);
        let id = AttrSetId(self.attrsets.len() as u32);
        self.attrsets.push(AttrSet {
            keys: keys_slice,
            values: vals_slice,
        });
        id
    }

    #[inline]
    pub fn attrset_keys(&self, id: AttrSetId) -> &[StringId] {
        let set = self.attrsets[id.0 as usize];
        // SAFETY: `set.keys` was allocated from `self.arena`.
        unsafe { self.arena.get_slice(set.keys) }
    }

    #[inline]
    pub fn attrset_values(&self, id: AttrSetId) -> &[Value] {
        let set = self.attrsets[id.0 as usize];
        // SAFETY: `set.values` was allocated from `self.arena`.
        unsafe { self.arena.get_slice(set.values) }
    }

    /// Return a `Vec<AttrEntry>` snapshot (for builtins that mutate `self` while iterating).
    pub fn attrset_entries_vec(&self, id: AttrSetId) -> Vec<AttrEntry> {
        let keys = self.attrset_keys(id);
        let vals = self.attrset_values(id);
        keys.iter()
            .zip(vals.iter())
            .map(|(&key, &value)| AttrEntry { key, value })
            .collect()
    }

    #[inline]
    pub fn attrset_len(&self, id: AttrSetId) -> usize {
        self.attrsets[id.0 as usize].len()
    }

    /// Cache-line linear scan (< 16 keys) or branchless binary search (>= 16 keys) over `u32` keys.
    #[inline]
    pub fn attrset_get_with_idx(&self, id: AttrSetId, key: StringId) -> Option<(usize, Value)> {
        let set = self.attrsets[id.0 as usize];
        // SAFETY: `set.keys` and `set.values` were allocated from `self.arena` with equal lengths.
        let keys = unsafe { self.arena.get_slice(set.keys) };
        let vals = unsafe { self.arena.get_slice(set.values) };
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

    /// Fast inline-cached lookup: probes `hint_idx` first (1 `u32` compare!).
    #[inline]
    pub fn attrset_get_cached(
        &self,
        id: AttrSetId,
        key: StringId,
        hint_idx: usize,
    ) -> Option<(usize, Value)> {
        let set = self.attrsets[id.0 as usize];
        // SAFETY: `set.keys` and `set.values` were allocated from `self.arena`.
        let keys = unsafe { self.arena.get_slice(set.keys) };
        if keys.get(hint_idx) == Some(&key) {
            let vals = unsafe { self.arena.get_slice(set.values) };
            return Some((hint_idx, vals[hint_idx]));
        }
        self.attrset_get_with_idx(id, key)
    }

    /// 2-entry Polymorphic Inline Cache (PIC) lookup: probes two recent slot indices before
    /// falling back to linear scan / binary search. Handles 2-shape polymorphic Nix sites
    /// (such as `lib/modules.nix` and `nixpkgs` overlays) without cache thrashing.
    #[inline]
    pub fn attrset_get_pic(
        &self,
        id: AttrSetId,
        key: StringId,
        ic: &mut (u16, u16),
    ) -> Option<Value> {
        let set = self.attrsets[id.0 as usize];
        // SAFETY: `set.keys` and `set.values` were allocated from `self.arena`.
        let keys = unsafe { self.arena.get_slice(set.keys) };
        let i0 = ic.0 as usize;
        if keys.get(i0) == Some(&key) {
            let vals = unsafe { self.arena.get_slice(set.values) };
            return Some(vals[i0]);
        }
        let i1 = ic.1 as usize;
        if i1 != i0 && keys.get(i1) == Some(&key) {
            // Promote secondary hit to primary slot
            ic.1 = ic.0;
            ic.0 = i1 as u16;
            let vals = unsafe { self.arena.get_slice(set.values) };
            return Some(vals[i1]);
        }
        let (idx, val) = self.attrset_get_with_idx(id, key)?;
        if idx <= u16::MAX as usize {
            ic.1 = ic.0;
            ic.0 = idx as u16;
        }
        Some(val)
    }

    #[inline]
    pub fn attrset_get(&self, id: AttrSetId, key: StringId) -> Option<Value> {
        self.attrset_get_with_idx(id, key).map(|(_, v)| v)
    }

    /// Merge two attrsets (`lhs // rhs`, right-biased) in O(n + m) with ZERO heap `Vec`
    /// allocations, reusing `lhs.keys` when `rhs` adds no new keys!
    pub fn attrset_update(&mut self, lhs: AttrSetId, rhs: AttrSetId) -> AttrSetId {
        let lset = self.attrsets[lhs.0 as usize];
        let rset = self.attrsets[rhs.0 as usize];
        if lset.is_empty() {
            return rhs;
        }
        if rset.is_empty() {
            return lhs;
        }
        // SAFETY: slices were allocated from `self.arena`.
        let lk = unsafe { self.arena.get_slice(lset.keys) };
        let rk = unsafe { self.arena.get_slice(rset.keys) };
        let lv = unsafe { self.arena.get_slice(lset.values) };
        let rv = unsafe { self.arena.get_slice(rset.values) };

        // Fast path: single-key override on an existing key (e.g. `pkgs // { foo = bar; }`)
        // -> single memcpy of values + ZERO key allocation!
        if rk.len() == 1 {
            let target = rk[0];
            if let Ok(pos) = lk.binary_search(&target) {
                if lv[pos].identical(rv[0]) {
                    return lhs;
                }
                self.scratch_vals.clear();
                self.scratch_vals.extend_from_slice(lv);
                self.scratch_vals[pos] = rv[0];
                let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
                let id = AttrSetId(self.attrsets.len() as u32);
                self.attrsets.push(AttrSet {
                    keys: lset.keys,
                    values: vals_slice,
                });
                return id;
            }
        }

        // Fast path: small overlay (`rk.len() <= 64`) on a much larger base (`prev // overlay`),
        // e.g. nixpkgs overlays on 30k-key `pkgs`: binary-search `rk` in narrowing `lk[lo..]`
        // and bulk-memcpy chunks instead of a 30k-iteration 3-way branch loop!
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
                // Single memcpy of values + patch overridden slots + ZERO key allocation!
                self.scratch_vals.clear();
                self.scratch_vals.extend_from_slice(lv);
                for (j, &(pos, _)) in positions[..rk.len()].iter().enumerate() {
                    self.scratch_vals[pos] = rv[j];
                }
                let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
                let id = AttrSetId(self.attrsets.len() as u32);
                self.attrsets.push(AttrSet {
                    keys: lset.keys,
                    values: vals_slice,
                });
                return id;
            }
            // Chunked memcpy of untouched ranges in `lk`/`lv` interleaved with `rk`/`rv`.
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
            let id = AttrSetId(self.attrsets.len() as u32);
            self.attrsets.push(AttrSet {
                keys: keys_slice,
                values: vals_slice,
            });
            return id;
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
                // Right-hand side overrides left-hand side.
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

        let keys_slice = if keys_unchanged {
            lset.keys
        } else {
            self.arena.alloc_slice_copy(&self.scratch_keys)
        };
        let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
        let id = AttrSetId(self.attrsets.len() as u32);
        self.attrsets.push(AttrSet {
            keys: keys_slice,
            values: vals_slice,
        });
        id
    }

    /// Set intersection (`builtins.intersectAttrs a b`, values from `b`) using scratch buffers.
    pub fn attrset_intersect(&mut self, a: AttrSetId, b: AttrSetId) -> AttrSetId {
        if a == b {
            return b;
        }
        let aset = self.attrsets[a.0 as usize];
        let bset = self.attrsets[b.0 as usize];
        if aset.is_empty() || bset.is_empty() {
            let id = AttrSetId(self.attrsets.len() as u32);
            self.attrsets.push(AttrSet {
                keys: ArenaSlice::empty(),
                values: ArenaSlice::empty(),
            });
            return id;
        }
        // SAFETY: slices were allocated from `self.arena`.
        let ak = unsafe { self.arena.get_slice(aset.keys) };
        let bk = unsafe { self.arena.get_slice(bset.keys) };
        let bv = unsafe { self.arena.get_slice(bset.values) };

        self.scratch_keys.clear();
        self.scratch_vals.clear();

        if ak.len().saturating_mul(16) < bk.len() {
            // `callPackage` hot path: small `fargs` (~8 keys) intersected with huge `pkgs` (~30k keys).
            // O(|a| log |b|) narrowing binary search instead of scanning all 30k keys!
            let mut lo = 0usize;
            for &k in ak {
                if lo >= bk.len() {
                    break;
                }
                match bk[lo..].binary_search(&k) {
                    Ok(rel) => {
                        let pos = lo + rel;
                        self.scratch_keys.push(k);
                        self.scratch_vals.push(bv[pos]);
                        lo = pos + 1;
                    }
                    Err(rel) => {
                        lo += rel;
                    }
                }
            }
        } else if bk.len().saturating_mul(16) < ak.len() {
            let mut lo = 0usize;
            for (j, &k) in bk.iter().enumerate() {
                if lo >= ak.len() {
                    break;
                }
                match ak[lo..].binary_search(&k) {
                    Ok(rel) => {
                        self.scratch_keys.push(k);
                        self.scratch_vals.push(bv[j]);
                        lo += rel + 1;
                    }
                    Err(rel) => {
                        lo += rel;
                    }
                }
            }
        } else {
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
        }
        if self.scratch_keys.len() == bk.len() {
            return b;
        }
        let keys_slice = self.arena.alloc_slice_copy(&self.scratch_keys);
        let vals_slice = self.arena.alloc_slice_copy(&self.scratch_vals);
        let id = AttrSetId(self.attrsets.len() as u32);
        self.attrsets.push(AttrSet {
            keys: keys_slice,
            values: vals_slice,
        });
        id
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
        let set = self.attrsets[aid.0 as usize];
        if set.is_empty() {
            return aid;
        }
        // SAFETY: slices were allocated from `self.arena`.
        let keys = unsafe { self.arena.get_slice(set.keys) };
        let vals = unsafe { self.arena.get_slice(set.values) };

        self.scratch_keys.clear();
        self.scratch_vals.clear();
        self.scratch_keys.reserve(keys.len());
        self.scratch_vals.reserve(vals.len());

        let mut removed_any = false;
        if keys.len().saturating_mul(4) < remove_sorted.len() {
            // Small attrset (e.g. 10-key drv attrs) with large removal list (~50 keys in make-derivation):
            // binary-search each attr key in narrowing `remove_sorted[lo..]`.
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
            // Removing a few keys from a huge attrset: binary-search + chunked memcpy!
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
        let id = AttrSetId(self.attrsets.len() as u32);
        self.attrsets.push(AttrSet {
            keys: keys_slice,
            values: vals_slice,
        });
        id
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
        let id = ClosureId(self.closures.len() as u32);
        self.closures
            .push(Closure::new(chunk_id, upvalues, with_stack));
        id
    }

    #[inline]
    pub fn closure_chunk(&self, id: ClosureId) -> u32 {
        self.closures[id.0 as usize].chunk_id
    }

    #[inline]
    pub fn closure_upvalues(&self, id: ClosureId) -> &[Value] {
        let slice = self.closures[id.0 as usize].upvalues_slice();
        // SAFETY: `slice` was allocated from `self.arena`.
        unsafe { self.arena.get_slice(slice) }
    }

    #[inline]
    pub fn closure_with_stack(&self, id: ClosureId) -> &[Value] {
        let slice = self.closures[id.0 as usize].with_stack_slice();
        // SAFETY: `slice` was allocated from `self.arena`.
        unsafe { self.arena.get_slice(slice) }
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
            self.thunks
                .push(Thunk::new_inline_with1(chunk_id, upvalues, with_stack[0]))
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
        self.thunks
            .push(Thunk::new_call2_str(chunk_id, func, key, arg2))
    }

    /// Allocate a specialized 32-byte inline `set.<key>` thunk (for `inherit (src) ...`)
    /// with ZERO compiled chunk and ZERO arena slice allocations!
    #[inline]
    pub fn alloc_select_attr_thunk(&mut self, chunk_id: u32, set: Value, key: StringId) -> ThunkId {
        self.thunks.push(Thunk::new_select_attr(chunk_id, set, key))
    }

    /// Initialize a placeholder thunk as a specialized inline `set.<key>` thunk.
    #[inline]
    pub fn init_select_attr_thunk(&self, id: ThunkId, chunk_id: u32, set: Value, key: StringId) {
        self.thunks.get(id).init_select_attr(chunk_id, set, key);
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
            // SAFETY: `with_stack` was allocated from `self.arena` and has len == 1.
            let with_env = unsafe { self.arena.get_slice(with_stack)[0] };
            Thunk::new_inline_with1(chunk_id, upvalues, with_env)
        } else {
            let upvalues = self.arena.alloc_slice_copy(upvalues);
            Thunk::new(chunk_id, upvalues, with_stack)
        };
        self.thunks.push(thunk)
    }

    /// Allocate an uninitialized thunk handle for recursive `let`/`rec` bindings.
    pub fn alloc_placeholder_thunk(&mut self) -> ThunkId {
        self.thunks.push(Thunk::placeholder())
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
            self.thunks
                .get(id)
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
            self.thunks.get(id).init_inline(chunk_id, upvalues);
        } else if with_stack.len() == 1 && upvalues.len() <= 1 {
            // SAFETY: `with_stack` was allocated from `self.arena` and has len == 1.
            let with_env = unsafe { self.arena.get_slice(with_stack)[0] };
            self.thunks
                .get(id)
                .init_inline_with1(chunk_id, upvalues, with_env);
        } else {
            let upvalues = self.arena.alloc_slice_copy(upvalues);
            self.thunks
                .get(id)
                .init_body(chunk_id, upvalues, with_stack);
        }
    }

    /// Safe thunk claim wrapper returning slices owned by `self`.
    #[inline]
    pub fn try_claim_thunk(&self, id: ThunkId, tid: u64) -> ThunkClaim<'_> {
        let thunk = self.thunks.get(id);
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
            ClaimOutcome::Contended { .. } => ThunkClaim::Contended,
        }
    }

    #[inline]
    pub fn thunk_call2_str(&self, id: ThunkId) -> Option<(Value, StringId, Value)> {
        self.thunks.get(id).call2_str_args()
    }

    #[inline]
    pub fn thunk_select_attr(&self, id: ThunkId) -> Option<(Value, StringId)> {
        self.thunks.get(id).select_attr_args()
    }

    #[inline]
    pub fn thunk_upvalue(&self, id: ThunkId, idx: usize) -> Value {
        self.thunks.get(id).upvalue(idx)
    }

    #[inline]
    pub fn thunk_upvalues(&self, id: ThunkId) -> &[Value] {
        self.thunks.get(id).upvalues()
    }

    #[inline]
    pub fn thunk_inline_upvalues(&self, id: ThunkId) -> Option<&[Value]> {
        self.thunks.get(id).inline_upvalues()
    }

    #[inline]
    pub fn thunk_has_with_stack(&self, id: ThunkId) -> bool {
        self.thunks.get(id).has_with_stack()
    }

    #[inline]
    pub fn thunk_with_stack(&self, id: ThunkId) -> &[Value] {
        self.thunks.get(id).with_stack()
    }

    #[inline]
    pub fn finish_thunk(&self, id: ThunkId, val: Value) {
        self.thunks.get(id).finish(val);
    }

    #[inline]
    pub fn reset_thunk_on_error(&self, id: ThunkId) {
        self.thunks.get(id).reset_on_error();
    }

    /// Single-threaded non-atomic thunk claim fast path (`&mut self` proves no parallel workers!).
    #[inline]
    pub fn try_claim_thunk_unsync(&mut self, id: ThunkId, tid: u64) -> ThunkClaim<'_> {
        let thunk = self.thunks.get(id);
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
            ClaimOutcome::Contended { .. } => ThunkClaim::Contended,
        }
    }

    /// Single-threaded non-atomic thunk finish fast path (`&mut self` proves exclusivity).
    #[inline]
    pub fn finish_thunk_unsync(&mut self, id: ThunkId, val: Value) {
        // SAFETY: `&mut self` proves exclusivity.
        unsafe { self.thunks.get(id).finish_unsync(val) };
    }

    /// Single-threaded non-atomic thunk error-reset fast path (`&mut self` proves exclusivity).
    #[inline]
    pub fn reset_thunk_on_error_unsync(&mut self, id: ThunkId) {
        // SAFETY: `&mut self` proves exclusivity.
        unsafe { self.thunks.get(id).reset_on_error_unsync() };
    }

    // --- Partial Builtins ---

    pub fn alloc_partial_builtin(&mut self, builtin_id: u16, args: &[Value]) -> PartialBuiltinId {
        let slice = self.arena.alloc_slice_copy(args);
        let id = PartialBuiltinId(self.partials.len() as u32);
        self.partials.push(PartialBuiltin {
            builtin_id,
            args: slice,
        });
        id
    }

    #[inline]
    pub fn partial_builtin_args(&self, id: PartialBuiltinId) -> &[Value] {
        let slice = self.partials[id.0 as usize].args;
        // SAFETY: `slice` was allocated from `self.arena`.
        unsafe { self.arena.get_slice(slice) }
    }

    /// Arena memory footprint in bytes.
    pub fn arena_bytes(&self) -> usize {
        self.arena.allocated_bytes()
    }

    /// Snapshot of object counts and arena footprint for profiling/reporting.
    pub fn stats(&self) -> HeapStats {
        HeapStats {
            arena_bytes: self.arena.allocated_bytes(),
            paths: self.paths.len(),
            lists: self.lists.len(),
            attrsets: self.attrsets.len(),
            closures: self.closures.len(),
            thunks: self.thunks.len(),
            partials: self.partials.len(),
        }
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
    pub fn get_string(self, v: Value) -> Option<(StringId, u32)> {
        self.heap.get_string(v)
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
        self.heap.attrsets[id.0 as usize].len()
    }

    #[inline]
    pub fn attrset_get(self, id: AttrSetId, key: StringId) -> Option<Value> {
        self.heap.attrset_get(id, key)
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

#[derive(Clone, Copy, Debug, Default)]
pub struct HeapStats {
    pub arena_bytes: usize,
    pub paths: usize,
    pub lists: usize,
    pub attrsets: usize,
    pub closures: usize,
    pub thunks: usize,
    pub partials: usize,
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
    Contended,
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

        // Verify NaN-boxed plain vs ctx string roundtrip
        let plain = heap.make_string(p1, 0);
        assert_eq!(plain.as_plain_string(), Some(p1));
        assert_eq!(heap.get_string(plain), Some((p1, 0)));

        let with_ctx = heap.make_string(p1, merged);
        assert_eq!(with_ctx.as_plain_string(), None);
        assert_eq!(heap.get_string(with_ctx), Some((p1, merged)));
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
