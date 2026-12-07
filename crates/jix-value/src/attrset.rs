use std::ptr::NonNull;

use jix_arena::{ArenaSlice, StringId};

use crate::Value;

/// Single key-value entry helper for constructing/iterating attrsets.
#[derive(Clone, Copy, Debug)]
pub struct AttrEntry {
    pub key: StringId,
    pub value: Value,
}

/// Threshold above which `AttrSet` switches from L1-cache-line linear scan
/// (`16 * 4 bytes = 64 bytes`!) to binary search over sorted `StringId`s.
pub const LINEAR_SCAN_THRESHOLD: usize = 16;

/// Zero-`HashMap`, Struct-of-Arrays (SoA) attribute set stored in `BumpArena`.
///
/// - `keys`: contiguous `StringId`-sorted `u32` slice (16 keys fit in ONE 64-byte L1 cache line).
/// - `values`: parallel 8-byte NaN-boxed `Value` slice.
/// - Zero per-attrset heap allocations, zero `Drop` cost!
#[derive(Clone, Copy, Debug)]
pub struct AttrSet {
    pub keys: ArenaSlice<StringId>,
    pub values: ArenaSlice<Value>,
}

const _: () = assert!(!std::mem::needs_drop::<AttrSet>());

impl AttrSet {
    #[inline]
    pub fn len(self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.keys.is_empty()
    }
}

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
