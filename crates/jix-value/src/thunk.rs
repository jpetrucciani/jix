use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use jix_arena::{ArenaSlice, StringId};
use parking_lot::{Condvar, Mutex};

use crate::Value;

/// Lock-free thunk lifecycle state (formally verified in `tla/ThunkForce.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum ThunkState {
    Unevaluated = 0,
    Evaluating = 1,
    Evaluated = 2,
    Blackhole = 3,
}

const STATE_MASK: u64 = 0b11;
const OWNER_SHIFT: u32 = 2;

#[inline]
const fn pack_state_owner(state: ThunkState, owner_tid: u64) -> u64 {
    debug_assert!(
        (matches!(state, ThunkState::Evaluating) && owner_tid != 0)
            || (!matches!(state, ThunkState::Evaluating) && owner_tid == 0)
    );
    (owner_tid << OWNER_SHIFT) | (state as u64)
}

#[inline]
const fn unpack_state(word: u64) -> ThunkState {
    match word & STATE_MASK {
        0 => ThunkState::Unevaluated,
        1 => ThunkState::Evaluating,
        2 => ThunkState::Evaluated,
        _ => ThunkState::Blackhole,
    }
}

#[inline]
const fn unpack_owner(word: u64) -> u64 {
    word >> OWNER_SHIFT
}

/// Outcome of attempting to claim a thunk for evaluation.
#[derive(Clone, Copy, Debug)]
pub enum ClaimOutcome {
    /// Thunk is already in WHNF; use the cached value directly (fast path).
    AlreadyEvaluated(Value),
    /// Current thread won the atomic claim and must evaluate the thunk body.
    Claimed { chunk_id: u32 },
    /// Current thread already owns this thunk -> infinite recursion cycle detected.
    Cycle,
    /// Thunk was previously blackholed due to a cycle.
    Blackholed,
    /// Another thread (`owner_tid`) is currently evaluating this thunk.
    Contended { owner_tid: u64 },
}

/// Mode flags packed into the top 4 bits of `ThunkBody::with_len_and_flags`:
/// - `INLINE_UV_FLAG` (`0x8000`): `with_stack` is empty; `0..=2` upvalues live inline in `env.inline_uvs`.
/// - `INLINE_CALL2_STR_FLAG` (`0x4000`): specialized inline `call2_thunk(func, StringId(key), arg2)`
///   (used by `builtins.mapAttrs` / `zipAttrsWith`): `chunk_id` stores `key.into_u32()`,
///   `upvalues_len` stores `call2_chunk_id as u16`, and `env.inline_uvs` stores `[func, arg2]`.
/// - `INLINE_WITH1_FLAG` (`0x2000`): `with_stack.len() == 1` (`env.inline_uvs[1]`) and `0..=1` upvalues
///   (`env.inline_uvs[0]`), zero arena slice allocation for `with pkgs; { ... }` thunks.
/// - `INLINE_SELECT_ATTR_FLAG` (`0x1000`): specialized inline `set.<key>` thunk (for `inherit (src) ...`):
///   `chunk_id` stores `key.into_u32()`, `upvalues_len` stores `select_attr_chunk_id as u16`,
///   and `env.inline_uvs[0]` stores `set` — zero compiled chunk, zero `exec_loop`!
/// - Otherwise (all 4 bits 0): out-of-line arena slices in `env.out_of_line`, `with_len = with_len_and_flags`.
const INLINE_UV_FLAG: u16 = 0x8000;
const INLINE_CALL2_STR_FLAG: u16 = 0x4000;
const INLINE_WITH1_FLAG: u16 = 0x2000;
const INLINE_SELECT_ATTR_FLAG: u16 = 0x1000;
const INLINE_ANY_MASK: u16 =
    INLINE_UV_FLAG | INLINE_CALL2_STR_FLAG | INLINE_WITH1_FLAG | INLINE_SELECT_ATTR_FLAG;
const WITH_LEN_MASK: u16 = 0x0FFF;

#[derive(Clone, Copy)]
struct OutOfLineEnv {
    upvalues_ptr: NonNull<Value>,
    with_ptr: NonNull<Value>,
}

/// 16-byte environment payload: either two arena pointers (`upvalues_ptr`, `with_ptr`)
/// or 0..=2 inline `Value` upvalues (zero heap allocation, zero pointer chasing!).
#[derive(Clone, Copy)]
union ThunkEnv {
    out_of_line: OutOfLineEnv,
    inline_uvs: [Value; 2],
}

/// Compact body fields of a `Thunk`: packs `(chunk_id: u32, uv_len: u16, ws_len_flags: u16)`
/// plus a 16-byte `ThunkEnv` (24 bytes total).
#[derive(Clone, Copy)]
struct ThunkBody {
    chunk_id: u32,
    upvalues_len: u16,
    with_len_and_flags: u16,
    env: ThunkEnv,
}

/// Union overlaying `body` (live while `Unevaluated` / `Evaluating`) and `result`
/// (live once `Evaluated`), keeping `size_of::<Thunk>() == 32` bytes (exact half cache-line!).
#[derive(Clone, Copy)]
union ThunkPayload {
    body: ThunkBody,
    result: Value,
}

/// Heap-allocated lazy thunk with a formally verified single-word packed
/// `AtomicU64` `(owner_tid << 2 | state)` state machine (`tla/ThunkForce.tla`).
///
/// Packing state and owner into a single atomic word guarantees `OwnerConsistency`
/// (`state == Evaluating <=> owner != 0`) with zero torn windows.
#[repr(C)]
pub struct Thunk {
    state_and_owner: AtomicU64,
    payload: UnsafeCell<ThunkPayload>,
}

const _: () = assert!(std::mem::size_of::<Thunk>() == 32);
const _: () = assert!(std::mem::offset_of!(Thunk, state_and_owner) == 0);
const _: () = assert!(std::mem::offset_of!(Thunk, payload) == 8);

/// Byte offset of `Thunk::state_and_owner` for Tier-1 JIT inline thunk loads.
pub const THUNK_STATE_OFFSET: i32 = 0;
/// Byte offset of `Thunk::payload` (`result` when `(state & 3) == 2`) for Tier-1 JIT inline loads.
pub const THUNK_RESULT_OFFSET: i32 = 8;

// SAFETY: Access to `payload` (`body` before `Evaluated`, `result` once `Evaluated`)
// is strictly synchronized by `state_and_owner` Acquire/Release atomic transitions
// (or exclusive `&mut ValueHeap` access on the single-threaded fast path).
unsafe impl Send for Thunk {}
unsafe impl Sync for Thunk {}

#[inline]
fn pack_inline_uvs(upvalues: &[Value]) -> [Value; 2] {
    debug_assert!(upvalues.len() <= 2);
    let mut inline_uvs = [Value::null(), Value::null()];
    if let Some(&v0) = upvalues.first() {
        inline_uvs[0] = v0;
    }
    if let Some(&v1) = upvalues.get(1) {
        inline_uvs[1] = v1;
    }
    inline_uvs
}

impl Thunk {
    /// Create a new unevaluated thunk with arena-allocated upvalues / `with_stack`.
    pub fn new(chunk_id: u32, upvalues: ArenaSlice<Value>, with_stack: ArenaSlice<Value>) -> Self {
        let (upvalues_ptr, uv_len) = upvalues.into_raw_parts();
        let (with_ptr, ws_len) = with_stack.into_raw_parts();
        if uv_len == 0 && ws_len == 0 {
            return Self::new_inline(chunk_id, &[]);
        }
        debug_assert!(uv_len <= u16::MAX as u32 && ws_len <= WITH_LEN_MASK as u32);
        Self {
            state_and_owner: AtomicU64::new(pack_state_owner(ThunkState::Unevaluated, 0)),
            payload: UnsafeCell::new(ThunkPayload {
                body: ThunkBody {
                    chunk_id,
                    upvalues_len: uv_len as u16,
                    with_len_and_flags: ws_len as u16,
                    env: ThunkEnv {
                        out_of_line: OutOfLineEnv {
                            upvalues_ptr,
                            with_ptr,
                        },
                    },
                },
            }),
        }
    }

    /// Create a new unevaluated thunk storing 0..=2 upvalues directly inline (zero arena slice alloc).
    #[inline]
    pub fn new_inline(chunk_id: u32, upvalues: &[Value]) -> Self {
        let inline_uvs = pack_inline_uvs(upvalues);
        Self {
            state_and_owner: AtomicU64::new(pack_state_owner(ThunkState::Unevaluated, 0)),
            payload: UnsafeCell::new(ThunkPayload {
                body: ThunkBody {
                    chunk_id,
                    upvalues_len: upvalues.len() as u16,
                    with_len_and_flags: INLINE_UV_FLAG,
                    env: ThunkEnv { inline_uvs },
                },
            }),
        }
    }

    /// Create a specialized inline 32-byte thunk for `call2(func, Value::string_plain(key), arg2)`
    /// (`builtins.mapAttrs` / `zipAttrsWith`), storing all 3 arguments inline with ZERO arena slice alloc!
    #[inline]
    pub fn new_call2_str(chunk_id: u32, func: Value, key: StringId, arg2: Value) -> Self {
        debug_assert!(chunk_id <= u16::MAX as u32);
        Self {
            state_and_owner: AtomicU64::new(pack_state_owner(ThunkState::Unevaluated, 0)),
            payload: UnsafeCell::new(ThunkPayload {
                body: ThunkBody {
                    chunk_id: key.into_u32(),
                    upvalues_len: chunk_id as u16,
                    with_len_and_flags: INLINE_CALL2_STR_FLAG,
                    env: ThunkEnv {
                        inline_uvs: [func, arg2],
                    },
                },
            }),
        }
    }

    /// Create a specialized inline 32-byte thunk for `set.<key>` (`inherit (src) ...`),
    /// eliminating per-attribute compiled chunks and `exec_loop` dispatch!
    #[inline]
    pub fn new_select_attr(chunk_id: u32, set: Value, key: StringId) -> Self {
        debug_assert!(chunk_id <= u16::MAX as u32);
        Self {
            state_and_owner: AtomicU64::new(pack_state_owner(ThunkState::Unevaluated, 0)),
            payload: UnsafeCell::new(ThunkPayload {
                body: ThunkBody {
                    chunk_id: key.into_u32(),
                    upvalues_len: chunk_id as u16,
                    with_len_and_flags: INLINE_SELECT_ATTR_FLAG,
                    env: ThunkEnv {
                        inline_uvs: [set, Value::null()],
                    },
                },
            }),
        }
    }

    /// Create an inline 32-byte thunk storing 0..=1 upvalues plus 1 `with` env directly inline.
    #[inline]
    pub fn new_inline_with1(chunk_id: u32, upvalues: &[Value], with_env: Value) -> Self {
        debug_assert!(upvalues.len() <= 1);
        let uv0 = upvalues.first().copied().unwrap_or(Value::null());
        Self {
            state_and_owner: AtomicU64::new(pack_state_owner(ThunkState::Unevaluated, 0)),
            payload: UnsafeCell::new(ThunkPayload {
                body: ThunkBody {
                    chunk_id,
                    upvalues_len: upvalues.len() as u16,
                    with_len_and_flags: INLINE_WITH1_FLAG,
                    env: ThunkEnv {
                        inline_uvs: [uv0, with_env],
                    },
                },
            }),
        }
    }

    /// Create an uninitialized placeholder thunk for mutually recursive `let`/`rec` bindings.
    pub fn placeholder() -> Self {
        Self::new_inline(u32::MAX, &[])
    }

    /// Initialize the body of a placeholder thunk with out-of-line arena slices prior to publication.
    pub fn init_body(
        &self,
        chunk_id: u32,
        upvalues: ArenaSlice<Value>,
        with_stack: ArenaSlice<Value>,
    ) {
        debug_assert_eq!(self.state(), ThunkState::Unevaluated);
        let (upvalues_ptr, uv_len) = upvalues.into_raw_parts();
        let (with_ptr, ws_len) = with_stack.into_raw_parts();
        if uv_len == 0 && ws_len == 0 {
            self.init_inline(chunk_id, &[]);
            return;
        }
        debug_assert!(uv_len <= u16::MAX as u32 && ws_len <= WITH_LEN_MASK as u32);
        // SAFETY: Called only on a freshly allocated Unevaluated placeholder before
        // any concurrent claim can observe it.
        unsafe {
            *self.payload.get() = ThunkPayload {
                body: ThunkBody {
                    chunk_id,
                    upvalues_len: uv_len as u16,
                    with_len_and_flags: ws_len as u16,
                    env: ThunkEnv {
                        out_of_line: OutOfLineEnv {
                            upvalues_ptr,
                            with_ptr,
                        },
                    },
                },
            };
        }
    }

    /// Initialize the body of a placeholder thunk with 0..=2 inline upvalues and empty `with_stack`.
    #[inline]
    pub fn init_inline(&self, chunk_id: u32, upvalues: &[Value]) {
        debug_assert_eq!(self.state(), ThunkState::Unevaluated);
        let inline_uvs = pack_inline_uvs(upvalues);
        // SAFETY: Called only on a freshly allocated Unevaluated placeholder before
        // any concurrent claim can observe it.
        unsafe {
            *self.payload.get() = ThunkPayload {
                body: ThunkBody {
                    chunk_id,
                    upvalues_len: upvalues.len() as u16,
                    with_len_and_flags: INLINE_UV_FLAG,
                    env: ThunkEnv { inline_uvs },
                },
            };
        }
    }

    /// Initialize the body of a placeholder thunk with 0..=1 inline upvalues and 1 inline `with` env.
    #[inline]
    pub fn init_inline_with1(&self, chunk_id: u32, upvalues: &[Value], with_env: Value) {
        debug_assert_eq!(self.state(), ThunkState::Unevaluated);
        debug_assert!(upvalues.len() <= 1);
        let uv0 = upvalues.first().copied().unwrap_or(Value::null());
        // SAFETY: Called only on a freshly allocated Unevaluated placeholder before
        // any concurrent claim can observe it.
        unsafe {
            *self.payload.get() = ThunkPayload {
                body: ThunkBody {
                    chunk_id,
                    upvalues_len: upvalues.len() as u16,
                    with_len_and_flags: INLINE_WITH1_FLAG,
                    env: ThunkEnv {
                        inline_uvs: [uv0, with_env],
                    },
                },
            };
        }
    }

    /// Initialize a placeholder thunk as a specialized inline `set.<key>` thunk.
    #[inline]
    pub fn init_select_attr(&self, chunk_id: u32, set: Value, key: StringId) {
        debug_assert_eq!(self.state(), ThunkState::Unevaluated);
        debug_assert!(chunk_id <= u16::MAX as u32);
        // SAFETY: Called only on a freshly allocated Unevaluated placeholder before publication.
        unsafe {
            *self.payload.get() = ThunkPayload {
                body: ThunkBody {
                    chunk_id: key.into_u32(),
                    upvalues_len: chunk_id as u16,
                    with_len_and_flags: INLINE_SELECT_ATTR_FLAG,
                    env: ThunkEnv {
                        inline_uvs: [set, Value::null()],
                    },
                },
            };
        }
    }

    #[inline]
    pub fn state(&self) -> ThunkState {
        unpack_state(self.state_and_owner.load(Ordering::Acquire))
    }

    #[inline]
    pub fn owner_tid(&self) -> u64 {
        unpack_owner(self.state_and_owner.load(Ordering::Acquire))
    }

    #[inline]
    pub fn is_inline(&self) -> bool {
        debug_assert!(self.state() != ThunkState::Evaluated);
        // SAFETY: `body` is live and immutable until `finish()` transitions to `Evaluated`.
        unsafe { ((*self.payload.get()).body.with_len_and_flags & INLINE_ANY_MASK) != 0 }
    }

    /// If this is a specialized inline `call2(func, StringId(key), arg2)` thunk, return its 3 args.
    #[inline]
    pub fn call2_str_args(&self) -> Option<(Value, StringId, Value)> {
        debug_assert!(self.state() != ThunkState::Evaluated);
        // SAFETY: `body` is live and immutable until `finish()` transitions to `Evaluated`.
        unsafe {
            let b = &(*self.payload.get()).body;
            if (b.with_len_and_flags & INLINE_CALL2_STR_FLAG) != 0 {
                let key = StringId::from_u32(b.chunk_id)?;
                Some((b.env.inline_uvs[0], key, b.env.inline_uvs[1]))
            } else {
                None
            }
        }
    }

    /// If this is a specialized inline `set.<key>` thunk, return `(set, key)`.
    #[inline]
    pub fn select_attr_args(&self) -> Option<(Value, StringId)> {
        debug_assert!(self.state() != ThunkState::Evaluated);
        // SAFETY: `body` is live and immutable until `finish()` transitions to `Evaluated`.
        unsafe {
            let b = &(*self.payload.get()).body;
            if (b.with_len_and_flags & INLINE_SELECT_ATTR_FLAG) != 0 {
                let key = StringId::from_u32(b.chunk_id)?;
                Some((b.env.inline_uvs[0], key))
            } else {
                None
            }
        }
    }

    #[inline]
    pub fn upvalues(&self) -> &[Value] {
        debug_assert!(self.state() != ThunkState::Evaluated);
        // SAFETY: `body` (and any referenced arena slice) is live and immutable until
        // `finish()` transitions to `Evaluated`.
        unsafe {
            let b = &(*self.payload.get()).body;
            let wf = b.with_len_and_flags;
            if (wf & (INLINE_UV_FLAG | INLINE_WITH1_FLAG)) != 0 {
                std::slice::from_raw_parts(b.env.inline_uvs.as_ptr(), b.upvalues_len as usize)
            } else if (wf & INLINE_CALL2_STR_FLAG) != 0 {
                // Specialized `call2_str` thunks pack `[func, arg2]` inline and `key` in `chunk_id`;
                // callers should use `call2_str_args()` or `upvalue(idx)`.
                std::slice::from_raw_parts(b.env.inline_uvs.as_ptr(), 2)
            } else if (wf & INLINE_SELECT_ATTR_FLAG) != 0 {
                std::slice::from_raw_parts(b.env.inline_uvs.as_ptr(), 1)
            } else {
                let len = b.upvalues_len as usize;
                if len == 0 {
                    &[]
                } else {
                    std::slice::from_raw_parts(b.env.out_of_line.upvalues_ptr.as_ptr(), len)
                }
            }
        }
    }

    #[inline]
    pub fn inline_upvalues(&self) -> Option<&[Value]> {
        debug_assert!(self.state() != ThunkState::Evaluated);
        // SAFETY: `body` is live and immutable until `finish()` transitions to `Evaluated`.
        unsafe {
            let b = &(*self.payload.get()).body;
            if (b.with_len_and_flags & (INLINE_UV_FLAG | INLINE_WITH1_FLAG)) != 0 {
                Some(std::slice::from_raw_parts(
                    b.env.inline_uvs.as_ptr(),
                    b.upvalues_len as usize,
                ))
            } else {
                None
            }
        }
    }

    #[inline]
    pub fn upvalue(&self, idx: usize) -> Value {
        debug_assert!(self.state() != ThunkState::Evaluated);
        // SAFETY: `body` is live and immutable until `finish()` transitions to `Evaluated`.
        unsafe {
            let b = &(*self.payload.get()).body;
            let wf = b.with_len_and_flags;
            if (wf & (INLINE_UV_FLAG | INLINE_WITH1_FLAG)) != 0 {
                assert!(
                    idx < b.upvalues_len as usize,
                    "thunk upvalue index {idx} out of bounds (len={})",
                    b.upvalues_len
                );
                b.env.inline_uvs[idx]
            } else if (wf & INLINE_CALL2_STR_FLAG) != 0 {
                match idx {
                    0 => b.env.inline_uvs[0],
                    1 => Value::string_plain(
                        StringId::from_u32(b.chunk_id).expect("valid StringId in call2_str thunk"),
                    ),
                    2 => b.env.inline_uvs[1],
                    _ => panic!("call2_str thunk upvalue index {idx} out of bounds (len=3)"),
                }
            } else if (wf & INLINE_SELECT_ATTR_FLAG) != 0 {
                match idx {
                    0 => b.env.inline_uvs[0],
                    _ => panic!("select_attr thunk upvalue index {idx} out of bounds (len=1)"),
                }
            } else {
                assert!(
                    idx < b.upvalues_len as usize,
                    "thunk upvalue index {idx} out of bounds (len={})",
                    b.upvalues_len
                );
                *b.env.out_of_line.upvalues_ptr.as_ptr().add(idx)
            }
        }
    }

    #[inline]
    pub fn has_with_stack(&self) -> bool {
        debug_assert!(self.state() != ThunkState::Evaluated);
        // SAFETY: `body` is live and immutable until `finish()` transitions to `Evaluated`.
        unsafe {
            let wf = (*self.payload.get()).body.with_len_and_flags;
            if (wf & INLINE_WITH1_FLAG) != 0 {
                true
            } else if (wf & (INLINE_UV_FLAG | INLINE_CALL2_STR_FLAG | INLINE_SELECT_ATTR_FLAG)) != 0
            {
                false
            } else {
                (wf & WITH_LEN_MASK) != 0
            }
        }
    }

    #[inline]
    pub fn with_stack(&self) -> &[Value] {
        debug_assert!(self.state() != ThunkState::Evaluated);
        // SAFETY: `with_stack` is live and immutable until `finish()` transitions to `Evaluated`.
        unsafe {
            let b = &(*self.payload.get()).body;
            let wf = b.with_len_and_flags;
            if (wf & INLINE_WITH1_FLAG) != 0 {
                std::slice::from_raw_parts(&b.env.inline_uvs[1], 1)
            } else if (wf & (INLINE_UV_FLAG | INLINE_CALL2_STR_FLAG | INLINE_SELECT_ATTR_FLAG)) != 0
            {
                &[]
            } else {
                let len = (wf & WITH_LEN_MASK) as usize;
                if len == 0 {
                    &[]
                } else {
                    std::slice::from_raw_parts(b.env.out_of_line.with_ptr.as_ptr(), len)
                }
            }
        }
    }

    #[inline]
    unsafe fn body_chunk_id(&self) -> u32 {
        // SAFETY: Caller guarantees `payload.body` is live.
        let b = unsafe { &(*self.payload.get()).body };
        if (b.with_len_and_flags & (INLINE_CALL2_STR_FLAG | INLINE_SELECT_ATTR_FLAG)) != 0 {
            b.upvalues_len as u32
        } else {
            b.chunk_id
        }
    }

    /// Single-threaded fast-path claim using `Relaxed` load/store (zero `lock cmpxchg`!).
    ///
    /// # Safety
    /// Caller must guarantee exclusive access to the heap (no concurrent worker threads
    /// accessing this thunk), e.g. by holding `&mut ValueHeap`.
    #[inline]
    pub unsafe fn try_claim_unsync(&self, tid: u64) -> ClaimOutcome {
        debug_assert!(
            tid != 0 && (tid >> 62) == 0,
            "thread ID must be non-zero 62-bit"
        );
        let word = self.state_and_owner.load(Ordering::Relaxed);
        match unpack_state(word) {
            ThunkState::Evaluated => {
                // SAFETY: `Evaluated` guarantees `payload.result` is initialized.
                let val = unsafe { (*self.payload.get()).result };
                ClaimOutcome::AlreadyEvaluated(val)
            }
            ThunkState::Unevaluated => {
                self.state_and_owner.store(
                    pack_state_owner(ThunkState::Evaluating, tid),
                    Ordering::Relaxed,
                );
                // SAFETY: `Unevaluated` guarantees `payload.body` is initialized.
                let chunk_id = unsafe { self.body_chunk_id() };
                ClaimOutcome::Claimed { chunk_id }
            }
            ThunkState::Evaluating => {
                self.state_and_owner.store(
                    pack_state_owner(ThunkState::Blackhole, 0),
                    Ordering::Relaxed,
                );
                ClaimOutcome::Cycle
            }
            ThunkState::Blackhole => ClaimOutcome::Blackholed,
        }
    }

    /// Single-threaded fast-path result publication (zero `Release` fence!).
    ///
    /// # Safety
    /// Caller must guarantee exclusive access to the heap and that state is `Evaluating`.
    #[inline]
    pub unsafe fn finish_unsync(&self, val: Value) {
        debug_assert!(!val.is_thunk(), "thunk result must be forced to WHNF");
        // SAFETY: Exclusive access while transitioning `Evaluating -> Evaluated`.
        unsafe {
            *self.payload.get() = ThunkPayload { result: val };
        }
        self.state_and_owner.store(
            pack_state_owner(ThunkState::Evaluated, 0),
            Ordering::Relaxed,
        );
    }

    /// Single-threaded fast-path reset on catchable error.
    ///
    /// # Safety
    /// Caller must guarantee exclusive access to the heap and that `finish` was not called.
    #[inline]
    pub unsafe fn reset_on_error_unsync(&self) {
        self.state_and_owner.store(
            pack_state_owner(ThunkState::Unevaluated, 0),
            Ordering::Relaxed,
        );
    }

    /// Attempt to read the cached value or atomically claim ownership to evaluate this thunk.
    /// Maps directly to `ClaimAtomic` / `DetectSelfCycle` in `tla/ThunkForce.tla`.
    #[inline]
    pub fn try_claim(&self, tid: u64) -> ClaimOutcome {
        debug_assert!(
            tid != 0 && (tid >> 62) == 0,
            "thread ID must be non-zero 62-bit"
        );

        let word = self.state_and_owner.load(Ordering::Acquire);
        let state = unpack_state(word);

        // Fast path: already evaluated -> zero locks, single Acquire load.
        if state == ThunkState::Evaluated {
            // SAFETY: `Evaluated` is published with `Release` after writing `result`.
            let val = unsafe { (*self.payload.get()).result };
            return ClaimOutcome::AlreadyEvaluated(val);
        }

        if state == ThunkState::Unevaluated {
            let desired = pack_state_owner(ThunkState::Evaluating, tid);
            match self.state_and_owner.compare_exchange(
                pack_state_owner(ThunkState::Unevaluated, 0),
                desired,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    // SAFETY: Body fields are immutable once published until `finish()`.
                    let chunk_id = unsafe { self.body_chunk_id() };
                    return ClaimOutcome::Claimed { chunk_id };
                }
                Err(cur) => {
                    return self.handle_non_unevaluated(cur, tid);
                }
            }
        }

        self.handle_non_unevaluated(word, tid)
    }

    #[inline]
    fn handle_non_unevaluated(&self, word: u64, tid: u64) -> ClaimOutcome {
        match unpack_state(word) {
            ThunkState::Evaluated => {
                // SAFETY: `Evaluated` is published with `Release` after writing `result`.
                let val = unsafe { (*self.payload.get()).result };
                ClaimOutcome::AlreadyEvaluated(val)
            }
            ThunkState::Blackhole => ClaimOutcome::Blackholed,
            ThunkState::Unevaluated => {
                // Lost a race to a reset_on_error; caller can retry or treat as contended.
                ClaimOutcome::Contended { owner_tid: 0 }
            }
            ThunkState::Evaluating => {
                let owner = unpack_owner(word);
                if owner == tid {
                    // Self-cycle detected: atomically transition `(Evaluating, tid) -> (Blackhole, 0)`.
                    let _ = self.state_and_owner.compare_exchange(
                        word,
                        pack_state_owner(ThunkState::Blackhole, 0),
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    );
                    ClaimOutcome::Cycle
                } else {
                    ClaimOutcome::Contended { owner_tid: owner }
                }
            }
        }
    }

    /// Atomically blackhole a contended thunk on cross-thread cycle detection.
    #[inline]
    pub fn mark_blackhole_if_evaluating(&self, expected_owner: u64) -> bool {
        self.state_and_owner
            .compare_exchange(
                pack_state_owner(ThunkState::Evaluating, expected_owner),
                pack_state_owner(ThunkState::Blackhole, 0),
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Publish the evaluated WHNF result and atomically transition `(Evaluating, tid) -> (Evaluated, 0)`.
    /// Maps directly to `FinishThunk` in `tla/ThunkForce.tla`.
    #[inline]
    pub fn finish(&self, val: Value) {
        debug_assert!(!val.is_thunk(), "thunk result must be forced to WHNF");
        // SAFETY: Only the owning thread calls `finish` while state is `Evaluating`.
        unsafe {
            *self.payload.get() = ThunkPayload { result: val };
        }
        self.state_and_owner.store(
            pack_state_owner(ThunkState::Evaluated, 0),
            Ordering::Release,
        );
    }

    /// Return the cached WHNF result if this thunk has already been evaluated (zero side effects).
    #[inline]
    pub fn evaluated_value(&self) -> Option<Value> {
        let word = self.state_and_owner.load(Ordering::Acquire);
        if unpack_state(word) == ThunkState::Evaluated {
            // SAFETY: `Evaluated` is published with `Release` after writing `result`.
            Some(unsafe { (*self.payload.get()).result })
        } else {
            None
        }
    }

    /// Reset a thunk back to `(Unevaluated, 0)` when evaluation unwinds with a catchable error
    /// (e.g. inside `builtins.tryEval`).
    /// Maps directly to `ResetOnError` in `tla/ThunkForce.tla`.
    #[inline]
    pub fn reset_on_error(&self) {
        self.state_and_owner.store(
            pack_state_owner(ThunkState::Unevaluated, 0),
            Ordering::Release,
        );
    }
}

/// Cross-thread waits-for cycle detector & waiter coordinator (slow path only).
///
/// Formally verified in `tla/ThunkForce.tla` (`WaitOnThunk` / `DetectCrossThreadCycle`).
/// Never touched on the uncontended fast path.
#[inline(always)]
fn thunk_bloom_bit(thunk: &Thunk) -> u64 {
    let addr = (thunk as *const Thunk as usize) >> 5; // Thunk is 32 bytes
    let h = addr.wrapping_mul(0x9E37_79B9_7F4A_7C15_usize);
    1u64 << ((h >> 58) & 63)
}

#[derive(Default)]
pub struct ThunkWaitGraph {
    inner: Mutex<WaitGraphInner>,
    cond: Condvar,
    /// Bitmask of `owner_tid & 63` values that at least one worker is currently parked on.
    waiter_owner_mask: AtomicU64,
    /// 64-bit Bloom filter of `Thunk` pointers currently being waited on.
    waiter_thunk_bloom: AtomicU64,
}

struct WaitGraphInner {
    /// Maps waiting thread ID -> `(thunk_id, owner_tid_observed)`.
    waiting_on: HashMap<u64, (u32, u64)>,
    owner_counts: [u32; 64],
    thunk_counts: [u32; 64],
}

impl Default for WaitGraphInner {
    fn default() -> Self {
        Self {
            waiting_on: HashMap::new(),
            owner_counts: [0; 64],
            thunk_counts: [0; 64],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitDecision {
    /// Safe to park; woken up once thunk state changed.
    Woken,
    /// Waiting would form a cross-thread deadlock cycle -> caller must raise `InfiniteRecursion`.
    CycleDetected,
}

/// Outcome of a bounded speculative wait on a contended thunk inside a `ParWorker`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculativeWaitOutcome {
    /// Thunk state or owner changed; caller should retry `try_claim`.
    Woken,
    /// Waiting would form a cross-thread waits-for cycle; caller must bail cleanly
    /// without blackholing so the main thread handles any genuine cycle deterministically.
    CycleDetected,
    /// Bounded wait elapsed before the owner finished.
    TimedOut,
}

impl ThunkWaitGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Wait until `thunk` leaves `(Evaluating, owner_tid)` OR immediately detect a
    /// transitive cross-thread waits-for cycle (`NoWaitCycle` invariant).
    pub fn wait_or_detect_cycle(
        &self,
        my_tid: u64,
        thunk_id: u32,
        owner_tid: u64,
        thunk: &Thunk,
    ) -> WaitDecision {
        let mut guard = self.inner.lock();

        // Re-check thunk state under lock before parking to avoid lost wakeups.
        let word = thunk.state_and_owner.load(Ordering::Acquire);
        if unpack_state(word) != ThunkState::Evaluating || unpack_owner(word) != owner_tid {
            return WaitDecision::Woken;
        }

        // Check transitive waits-for chain: owner_tid -> ... -> my_tid?
        let mut cursor = owner_tid;
        let mut hops = 0usize;
        while let Some(&(_, next_owner)) = guard.waiting_on.get(&cursor) {
            if next_owner == my_tid {
                // Cross-thread cycle detected! Blackhole thunk and wake all waiters.
                thunk.mark_blackhole_if_evaluating(owner_tid);
                self.cond.notify_all();
                return WaitDecision::CycleDetected;
            }
            cursor = next_owner;
            hops += 1;
            if hops > guard.waiting_on.len() + 1 {
                break;
            }
        }

        let owner_slot = (owner_tid & 63) as usize;
        let owner_bit = 1u64 << owner_slot;
        let t_bit = thunk_bloom_bit(thunk);
        let t_slot = t_bit.trailing_zeros() as usize;
        guard.owner_counts[owner_slot] += 1;
        guard.thunk_counts[t_slot] += 1;
        self.waiter_owner_mask.fetch_or(owner_bit, Ordering::SeqCst);
        self.waiter_thunk_bloom.fetch_or(t_bit, Ordering::SeqCst);
        guard.waiting_on.insert(my_tid, (thunk_id, owner_tid));
        while {
            let w = thunk.state_and_owner.load(Ordering::Acquire);
            unpack_state(w) == ThunkState::Evaluating && unpack_owner(w) == owner_tid
        } {
            self.cond.wait(&mut guard);
        }
        guard.waiting_on.remove(&my_tid);
        guard.owner_counts[owner_slot] -= 1;
        if guard.owner_counts[owner_slot] == 0 {
            self.waiter_owner_mask
                .fetch_and(!owner_bit, Ordering::Relaxed);
        }
        guard.thunk_counts[t_slot] -= 1;
        if guard.thunk_counts[t_slot] == 0 {
            self.waiter_thunk_bloom.fetch_and(!t_bit, Ordering::Relaxed);
        }
        WaitDecision::Woken
    }

    /// Bounded speculative wait on a contended thunk owned by another parallel worker.
    ///
    /// Preserves the `NoWaitCycle` invariant from `tla/ThunkForce.tla` without blackholing
    /// the thunk on cycle detection, so speculative workers can always bail cleanly to
    /// deterministic main-thread evaluation.
    pub fn wait_or_detect_cycle_speculative(
        &self,
        my_tid: u64,
        owner_tid: u64,
        thunk: &Thunk,
        max_wait: Duration,
    ) -> SpeculativeWaitOutcome {
        // Brief user-space spin before taking the wait-graph Mutex / parking in the kernel:
        // most contended Nix thunks finish in <1-3 us, avoiding thousands of futex context switches.
        for _ in 0..32 {
            let word = thunk.state_and_owner.load(Ordering::Acquire);
            if unpack_state(word) != ThunkState::Evaluating || unpack_owner(word) != owner_tid {
                return SpeculativeWaitOutcome::Woken;
            }
            std::hint::spin_loop();
        }

        let mut guard = self.inner.lock();

        let word = thunk.state_and_owner.load(Ordering::Acquire);
        if unpack_state(word) != ThunkState::Evaluating || unpack_owner(word) != owner_tid {
            return SpeculativeWaitOutcome::Woken;
        }

        // Check transitive waits-for chain: owner_tid -> ... -> my_tid?
        let mut cursor = owner_tid;
        let mut hops = 0usize;
        while let Some(&(_, next_owner)) = guard.waiting_on.get(&cursor) {
            if next_owner == my_tid {
                return SpeculativeWaitOutcome::CycleDetected;
            }
            cursor = next_owner;
            hops += 1;
            if hops > guard.waiting_on.len() + 1 {
                return SpeculativeWaitOutcome::CycleDetected;
            }
        }

        // Dekker pair with `notify_thunk_if_awaited`: publish `(owner_bit, thunk_bit)` with
        // SeqCst BEFORE re-checking `thunk.state_and_owner` so no wakeup can be lost.
        let owner_slot = (owner_tid & 63) as usize;
        let owner_bit = 1u64 << owner_slot;
        let t_bit = thunk_bloom_bit(thunk);
        let t_slot = t_bit.trailing_zeros() as usize;
        guard.owner_counts[owner_slot] += 1;
        guard.thunk_counts[t_slot] += 1;
        self.waiter_owner_mask.fetch_or(owner_bit, Ordering::SeqCst);
        self.waiter_thunk_bloom.fetch_or(t_bit, Ordering::SeqCst);
        guard.waiting_on.insert(my_tid, (0, owner_tid));
        let deadline = Instant::now() + max_wait;
        let mut outcome = SpeculativeWaitOutcome::Woken;
        while {
            let w = thunk.state_and_owner.load(Ordering::Acquire);
            unpack_state(w) == ThunkState::Evaluating && unpack_owner(w) == owner_tid
        } {
            let now = Instant::now();
            if now >= deadline {
                outcome = SpeculativeWaitOutcome::TimedOut;
                break;
            }
            let wait_res = self.cond.wait_for(&mut guard, deadline - now);
            if wait_res.timed_out() {
                let w = thunk.state_and_owner.load(Ordering::Acquire);
                if unpack_state(w) == ThunkState::Evaluating && unpack_owner(w) == owner_tid {
                    outcome = SpeculativeWaitOutcome::TimedOut;
                }
                break;
            }
        }
        guard.waiting_on.remove(&my_tid);
        guard.owner_counts[owner_slot] -= 1;
        if guard.owner_counts[owner_slot] == 0 {
            self.waiter_owner_mask
                .fetch_and(!owner_bit, Ordering::Relaxed);
        }
        guard.thunk_counts[t_slot] -= 1;
        if guard.thunk_counts[t_slot] == 0 {
            self.waiter_thunk_bloom.fetch_and(!t_bit, Ordering::Relaxed);
        }
        outcome
    }

    /// Wake any threads parked on thunks after `finish`, `reset_on_error`, or blackholing.
    #[inline]
    pub fn notify_all(&self) {
        let _guard = self.inner.lock();
        self.cond.notify_all();
    }

    /// Lock-free targeted wakeup: ONLY acquires the mutex and signals the condvar when a
    /// waiter is actually parked on `(my_tid, thunk)` — eliminating futex storms!
    ///
    /// Must be called strictly AFTER `thunk.finish(...)` or `thunk.reset_on_error()`.
    #[inline]
    pub fn notify_thunk_if_awaited(&self, my_tid: u64, thunk: &Thunk) {
        let owner_bit = 1u64 << (my_tid & 63);
        let t_bit = thunk_bloom_bit(thunk);
        std::sync::atomic::fence(Ordering::SeqCst);
        if (self.waiter_owner_mask.load(Ordering::Relaxed) & owner_bit) != 0
            && (self.waiter_thunk_bloom.load(Ordering::Relaxed) & t_bit) != 0
        {
            let _guard = self.inner.lock();
            self.cond.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_word_atomic_packing_invariants() {
        let t = Thunk::new(5, ArenaSlice::empty(), ArenaSlice::empty());
        assert_eq!(t.state(), ThunkState::Unevaluated);
        assert_eq!(t.owner_tid(), 0);

        assert!(matches!(
            t.try_claim(1),
            ClaimOutcome::Claimed { chunk_id: 5, .. }
        ));
        assert_eq!(t.state(), ThunkState::Evaluating);
        assert_eq!(t.owner_tid(), 1);

        // Contended from thread 2 reports exact owner_tid == 1
        assert!(matches!(
            t.try_claim(2),
            ClaimOutcome::Contended { owner_tid: 1 }
        ));

        // Reset on catchable error restores (Unevaluated, 0) atomically
        t.reset_on_error();
        assert_eq!(t.state(), ThunkState::Unevaluated);
        assert_eq!(t.owner_tid(), 0);

        // Re-claim from thread 2 and finish
        assert!(matches!(t.try_claim(2), ClaimOutcome::Claimed { .. }));
        t.finish(Value::int_inline(77));
        assert_eq!(t.state(), ThunkState::Evaluated);
        assert_eq!(t.owner_tid(), 0);
        match t.try_claim(1) {
            ClaimOutcome::AlreadyEvaluated(v) => assert_eq!(v.as_inline_int(), Some(77)),
            other => panic!("expected AlreadyEvaluated, got {other:?}"),
        }
    }

    #[test]
    fn cross_thread_cycle_detection_prevents_deadlock() {
        use std::sync::Arc;
        use std::thread;

        let t1 = Arc::new(Thunk::new(1, ArenaSlice::empty(), ArenaSlice::empty()));
        let t2 = Arc::new(Thunk::new(2, ArenaSlice::empty(), ArenaSlice::empty()));
        let wg = Arc::new(ThunkWaitGraph::new());

        // Thread 1 owns k1, Thread 2 owns k2
        assert!(matches!(t1.try_claim(1), ClaimOutcome::Claimed { .. }));
        assert!(matches!(t2.try_claim(2), ClaimOutcome::Claimed { .. }));

        let t1_c = Arc::clone(&t1);
        let wg_c = Arc::clone(&wg);
        let handle = thread::spawn(move || {
            // Thread 2 waits on k1 (owned by Thread 1)
            wg_c.wait_or_detect_cycle(2, 1, 1, &t1_c)
        });

        // Give Thread 2 time to register in wait graph
        while wg.inner.lock().waiting_on.is_empty() {
            thread::yield_now();
        }

        // Now Thread 1 tries to wait on k2 (owned by Thread 2) -> MUST detect cycle immediately!
        let d1 = wg.wait_or_detect_cycle(1, 2, 2, &t2);
        assert_eq!(d1, WaitDecision::CycleDetected);
        assert_eq!(t2.state(), ThunkState::Blackhole);

        // Thread 1 finishes/aborts k1 so Thread 2 wakes up cleanly
        t1.reset_on_error();
        wg.notify_all();
        assert_eq!(handle.join().unwrap(), WaitDecision::Woken);
    }

    #[test]
    fn emit_everystate_conform_trace() {
        // Exercises ClaimAtomic, ResetOnError, ClaimAtomic, FinishThunk, and DetectSelfCycle
        // on real `Thunk` instances and writes a JSONL trace verifiable by `everystate conform`.
        let k1 = Thunk::new(1, ArenaSlice::empty(), ArenaSlice::empty());
        let k2 = Thunk::new(2, ArenaSlice::empty(), ArenaSlice::empty());

        let state_str = |s: ThunkState| match s {
            ThunkState::Unevaluated => "Unevaluated",
            ThunkState::Evaluating => "Evaluating",
            ThunkState::Evaluated => "Evaluated",
            ThunkState::Blackhole => "Blackhole",
        };
        let owner_str = |o: u64| match o {
            1 => "t1",
            2 => "t2",
            _ => "None",
        };

        let mut lines = Vec::new();
        let mut record = |action: Option<&str>, k1: &Thunk, k2: &Thunk| {
            let act_part = match action {
                Some(a) => format!(r#""action":"{a}","#),
                None => String::new(),
            };
            lines.push(format!(
                r#"{{{act_part}"state":{{"state":{{"k1":"{}","k2":"{}"}},"owner":{{"k1":"{}","k2":"{}"}}}}}}"#,
                state_str(k1.state()),
                state_str(k2.state()),
                owner_str(k1.owner_tid()),
                owner_str(k2.owner_tid()),
            ));
        };

        // Initial state
        record(None, &k1, &k2);

        // t1 claims k1
        assert!(matches!(k1.try_claim(1), ClaimOutcome::Claimed { .. }));
        record(Some("ClaimAtomic"), &k1, &k2);

        // t1 encounters catchable error -> resets k1
        k1.reset_on_error();
        record(Some("ResetOnError"), &k1, &k2);

        // t2 claims k1 and finishes it
        assert!(matches!(k1.try_claim(2), ClaimOutcome::Claimed { .. }));
        record(Some("ClaimAtomic"), &k1, &k2);

        k1.finish(Value::int_inline(42));
        record(Some("FinishThunk"), &k1, &k2);

        // t1 claims k2, then re-enters k2 -> self-cycle -> Blackhole
        assert!(matches!(k2.try_claim(1), ClaimOutcome::Claimed { .. }));
        record(Some("ClaimAtomic"), &k1, &k2);

        assert!(matches!(k2.try_claim(1), ClaimOutcome::Cycle));
        record(Some("DetectSelfCycle"), &k1, &k2);

        // Write trace into workspace `tla/thunk_trace.jsonl` if running in repo
        let trace_path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tla/thunk_trace.jsonl");
        std::fs::write(&trace_path, lines.join("\n") + "\n").expect("write thunk_trace.jsonl");
    }
}
