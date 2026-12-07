use std::collections::{BTreeSet, HashMap};

use jix_arena::StringId;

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
    dedup: HashMap<Vec<ContextElement>, u32>,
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
        let vec: Vec<ContextElement> = elements.into_iter().collect();
        self.intern_sorted(vec)
    }

    /// Intern a single context element.
    pub fn single(&mut self, elem: ContextElement) -> u32 {
        self.intern_sorted(vec![elem])
    }

    fn intern_sorted(&mut self, vec: Vec<ContextElement>) -> u32 {
        if vec.is_empty() {
            return 0;
        }
        if let Some(&id) = self.dedup.get(&vec) {
            return id;
        }
        let id = (self.entries.len() as u32) + 1;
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

    /// Merge two string context IDs with O(1) fast paths for empty or equal contexts.
    #[inline]
    pub fn merge(&mut self, a: u32, b: u32) -> u32 {
        if a == 0 {
            return b;
        }
        if b == 0 || a == b {
            return a;
        }
        let mut set = BTreeSet::new();
        for &e in self.get(a) {
            set.insert(e);
        }
        for &e in self.get(b) {
            set.insert(e);
        }
        self.intern(set)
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
