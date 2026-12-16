// Audited unsafe crate — see SPEC.md

mod attrset;
mod context;
mod heap;
mod thunk;
mod value;

pub use attrset::{
    ATTRSET_FLAG_OFFSET, ATTRSET_KEYS_OFFSET, ATTRSET_LEN_OFFSET, ATTRSET_SPECIAL_MASK,
    ATTRSET_VALS_OFFSET, AttrEntry, AttrKeyTable, AttrSet, Closure, PartialBuiltin,
};
pub use context::{ContextElement, StringContextTable};
pub use heap::{ARENA_STR_THRESHOLD, FrozenHeap, HeapStats, ThunkClaim, ValueHeap, WorkerHeap};
pub use thunk::{
    ClaimOutcome, SpeculativeWaitOutcome, THUNK_RESULT_OFFSET, THUNK_STATE_OFFSET, Thunk,
    ThunkState, ThunkWaitGraph, WaitDecision,
};
pub use value::{
    ArenaStringId, AttrSetId, BigIntId, ClosureId, CtxStringId, ListId, PartialBuiltinId, PathId,
    SMALL_INT_MAX, SMALL_INT_MIN, ThunkId, VALUE_PAYLOAD_MASK, VALUE_TAG_PREFIX_ATTRSET,
    VALUE_TAG_PREFIX_BIG_INT, VALUE_TAG_PREFIX_BOOL, VALUE_TAG_PREFIX_BUILTIN,
    VALUE_TAG_PREFIX_CLOSURE, VALUE_TAG_PREFIX_CTX_STRING, VALUE_TAG_PREFIX_LIST,
    VALUE_TAG_PREFIX_LONG_STRING, VALUE_TAG_PREFIX_NULL, VALUE_TAG_PREFIX_PARTIAL_BUILTIN,
    VALUE_TAG_PREFIX_PATH, VALUE_TAG_PREFIX_PLAIN_STRING, VALUE_TAG_PREFIX_SMALL_INT,
    VALUE_TAG_PREFIX_THUNK, VALUE_TAG_SHIFT, Value, ValueTag,
};
