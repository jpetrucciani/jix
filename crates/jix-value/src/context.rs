use std::cmp::Ordering;
use std::collections::BTreeSet;

use jix_arena::{FxHashMap, StringId};

/// A single Nix string context element tracking build-time store dependencies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ContextElement {
    /// Plain store path dependency (e.g. from interpolating a path literal).
    Plain(StringId),
    /// Output of a derivation (`!<output>!<drv_path>`).
    DrvOutput {
        drv_path: StringId,
        output: StringId,
    },
    /// All outputs of a derivation (`=<drv_path>`).
    AllDrvOutputs(StringId),
}

/// Out-of-band interned table of Nix string contexts.
///
/// Context ID `0` is reserved for the empty context so strings without contexts
/// pay zero memory and lookup overhead.
#[derive(Default, Debug)]
pub struct StringContextTable {
    entries: Vec<Vec<ContextElement>>,
    dedup: FxHashMap<Vec<ContextElement>, u32>,
    single_dedup: FxHashMap<ContextElement, u32>,
    merge_cache: FxHashMap<(u32, u32), u32>,
    scratch: Vec<ContextElement>,
}

impl StringContextTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// Intern a set of context elements, returning `0` if empty or a non-zero ID.
    pub fn intern(&mut self, elements: BTreeSet<ContextElement>) -> u32 {
        if elements.is_empty() {
            return 0;
        }
        if elements.len() == 1 {
            return self.single(*elements.iter().next().unwrap());
        }
        let vec: Vec<ContextElement> = elements.into_iter().collect();
        self.intern_sorted(vec)
    }

    /// Read-only fast lookup for a single context element (used under shared `RwLock::read()`).
    #[inline]
    pub fn try_get_single(&self, elem: ContextElement) -> Option<u32> {
        self.single_dedup.get(&elem).copied()
    }

    /// Intern a single context element (O(1) FxHashMap hit, zero Vec alloc on hit).
    #[inline]
    pub fn single(&mut self, elem: ContextElement) -> u32 {
        if let Some(&id) = self.single_dedup.get(&elem) {
            return id;
        }
        let vec = vec![elem];
        let id = self.intern_sorted(vec);
        self.single_dedup.insert(elem, id);
        id
    }

    fn intern_sorted(&mut self, vec: Vec<ContextElement>) -> u32 {
        if vec.is_empty() {
            return 0;
        }
        if let Some(&id) = self.dedup.get(&vec) {
            return id;
        }
        let id = (self.entries.len() as u32) + 1;
        if vec.len() == 1 {
            self.single_dedup.insert(vec[0], id);
        }
        self.dedup.insert(vec.clone(), id);
        self.entries.push(vec);
        id
    }

    /// Retrieve context elements for a context ID (`0` returns `&[]`).
    #[inline]
    pub fn get(&self, id: u32) -> &[ContextElement] {
        if id == 0 {
            return &[];
        }
        self.entries
            .get((id - 1) as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Read-only fast lookup for merging two context IDs (used under shared `RwLock::read()`).
    #[inline]
    pub fn try_get_merge(&self, a: u32, b: u32) -> Option<u32> {
        if a == 0 {
            return Some(b);
        }
        if b == 0 || a == b {
            return Some(a);
        }
        let key = if a < b { (a, b) } else { (b, a) };
        self.merge_cache.get(&key).copied()
    }

    /// Merge two string context IDs with O(1) fast paths, pair memoization, and
    /// zero-allocation two-pointer sorted merge (no `BTreeSet`!).
    #[inline]
    pub fn merge(&mut self, a: u32, b: u32) -> u32 {
        if a == 0 {
            return b;
        }
        if b == 0 || a == b {
            return a;
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&cached) = self.merge_cache.get(&key) {
            return cached;
        }
        self.merge_slow(key.0, key.1)
    }

    #[inline(never)]
    fn merge_slow(&mut self, a: u32, b: u32) -> u32 {
        let sa = self
            .entries
            .get((a - 1) as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let sb = self
            .entries
            .get((b - 1) as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        self.scratch.clear();
        self.scratch.reserve(sa.len() + sb.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < sa.len() && j < sb.len() {
            match sa[i].cmp(&sb[j]) {
                Ordering::Less => {
                    self.scratch.push(sa[i]);
                    i += 1;
                }
                Ordering::Greater => {
                    self.scratch.push(sb[j]);
                    j += 1;
                }
                Ordering::Equal => {
                    self.scratch.push(sa[i]);
                    i += 1;
                    j += 1;
                }
            }
        }
        if i < sa.len() {
            self.scratch.extend_from_slice(&sa[i..]);
        }
        if j < sb.len() {
            self.scratch.extend_from_slice(&sb[j..]);
        }

        let merged = if self.scratch.len() == sa.len() {
            a
        } else if self.scratch.len() == sb.len() {
            b
        } else if let Some(&existing) = self.dedup.get(&self.scratch) {
            existing
        } else {
            let owned = self.scratch.clone();
            let id = (self.entries.len() as u32) + 1;
            self.dedup.insert(owned.clone(), id);
            self.entries.push(owned);
            id
        };
        self.merge_cache.insert((a, b), merged);
        merged
    }

    /// Merge many context IDs.
    pub fn merge_many(&mut self, ids: &[u32]) -> u32 {
        let mut acc = 0u32;
        for &id in ids {
            acc = self.merge(acc, id);
        }
        acc
    }
}
