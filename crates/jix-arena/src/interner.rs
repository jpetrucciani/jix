use std::collections::{HashMap, HashSet};
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::num::{NonZeroU32, NonZeroUsize};

use lasso::{Capacity, Key, MemoryLimits, Spur, ThreadedRodeo};

/// Fast non-cryptographic FxHash (`rustc-hash` algorithm) — 1 multiply per word instead of
/// 16-round SipHash; ideal for short Nix identifiers, 4-byte `StringId`s, and `ThreadedRodeo`.
#[derive(Clone, Copy, Default)]
pub struct FxHasher {
    hash: u64,
}

const FX_K: u64 = 0x517cc1b727220a95;

impl FxHasher {
    #[inline]
    fn add_to_hash(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let w = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add_to_hash(w);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let w = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            self.add_to_hash(w);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let w = u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64;
            self.add_to_hash(w);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add_to_hash(b as u64);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(i as u64);
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher { hash: 0 }
    }
}

pub type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub type FxHashSet<K> = HashSet<K, FxBuildHasher>;

/// Compact 32-bit identifier for an interned string.
///
/// Uses `lasso::Spur` (`NonZeroU32`), so `Option<StringId>` is also 4 bytes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct StringId(Spur);

impl StringId {
    /// Pack into a raw non-zero `u32` for compact storage in `Value`.
    #[inline]
    pub fn into_u32(self) -> u32 {
        self.0.into_inner().get()
    }

    /// Reconstruct from a raw non-zero `u32` previously returned by `into_u32`.
    #[inline]
    pub fn from_u32(raw: u32) -> Option<Self> {
        let nz = NonZeroU32::new(raw)?;
        Spur::try_from_usize((nz.get() - 1) as usize).map(Self)
    }

    /// Zero-based dense index of this interned string.
    #[inline]
    pub fn index(self) -> usize {
        self.0.into_usize()
    }
}

impl fmt::Debug for StringId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "StringId({})", self.into_u32())
    }
}

/// Thread-safe global string interner.
///
/// Interns attribute names and Nix strings so equality and attrset lookups
/// compare 32-bit `StringId` values instead of byte slices.
pub struct Interner {
    rodeo: ThreadedRodeo<Spur, FxBuildHasher>,
}

impl Default for Interner {
    fn default() -> Self {
        Self::new()
    }
}

impl Interner {
    pub fn new() -> Self {
        // Pre-size for realistic Nix/nixpkgs workloads to avoid DashMap bucket resize storms,
        // and lift lasso's 64 MiB default arena cap so large NixOS evaluations & parallel workers
        // never fail allocation.
        let cap = Capacity::new(16_384, NonZeroUsize::new(512 * 1024).unwrap());
        let limits = MemoryLimits::for_memory_usage(usize::MAX);
        Self {
            rodeo: ThreadedRodeo::with_capacity_memory_limits_and_hasher(
                cap,
                limits,
                FxBuildHasher,
            ),
        }
    }

    /// Intern `s` and return its unique `StringId`.
    #[inline]
    pub fn intern(&self, s: &str) -> StringId {
        StringId(self.rodeo.get_or_intern(s))
    }

    /// Look up `s` without inserting it.
    #[inline]
    pub fn get(&self, s: &str) -> Option<StringId> {
        self.rodeo.get(s).map(StringId)
    }

    /// Resolve a `StringId` back to its `&str`.
    #[inline]
    pub fn resolve(&self, id: StringId) -> &str {
        self.rodeo.resolve(&id.0)
    }

    /// Number of interned strings.
    #[inline]
    pub fn len(&self) -> usize {
        self.rodeo.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rodeo.is_empty()
    }
}

impl fmt::Debug for Interner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Interner")
            .field("len", &self.rodeo.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intern_roundtrip_and_u32_packing() {
        let interner = Interner::new();
        let a = interner.intern("hello");
        let b = interner.intern("world");
        let a2 = interner.intern("hello");

        assert_eq!(a, a2);
        assert_ne!(a, b);
        assert_eq!(interner.resolve(a), "hello");
        assert_eq!(interner.resolve(b), "world");
        assert_eq!(interner.get("missing"), None);
        assert_eq!(interner.get("world"), Some(b));

        let raw = a.into_u32();
        let unpacked = StringId::from_u32(raw).expect("valid raw id");
        assert_eq!(unpacked, a);
        assert_eq!(interner.resolve(unpacked), "hello");

        let raw_b = b.into_u32();
        assert_eq!(StringId::from_u32(raw_b), Some(b));
        assert_eq!(StringId::from_u32(0), None);
    }

    #[test]
    fn size_and_niche() {
        assert_eq!(std::mem::size_of::<StringId>(), 4);
        assert_eq!(std::mem::size_of::<Option<StringId>>(), 4);
    }
}
