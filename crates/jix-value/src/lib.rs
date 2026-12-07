// Audited unsafe crate — see SPEC.md

mod attrset;
mod context;
mod heap;
mod thunk;
mod value;

pub use attrset::{AttrEntry, AttrSet, Closure, PartialBuiltin};
pub use context::{ContextElement, StringContextTable};
pub use heap::{FrozenHeap, HeapStats, ThunkClaim, ValueHeap};
pub use thunk::{ClaimOutcome, Thunk, ThunkState, ThunkWaitGraph, WaitDecision};
pub use value::{
    AttrSetId, BigIntId, ClosureId, CtxStringId, ListId, PartialBuiltinId, PathId, SMALL_INT_MAX,
    SMALL_INT_MIN, ThunkId, Value, ValueTag,
};
