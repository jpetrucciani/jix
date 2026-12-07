use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use jix_arena::ArenaSlice;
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
    Claimed {
        chunk_id: u32,
        upvalues: ArenaSlice<Value>,
        with_stack: ArenaSlice<Value>,
    },
    /// Current thread already owns this thunk -> infinite recursion cycle detected.
    Cycle,
    /// Thunk was previously blackholed due to a cycle.
    Blackholed,
    /// Another thread (`owner_tid`) is currently evaluating this thunk.
    Contended { owner_tid: u64 },
}

/// Compact body fields of a `Thunk`: packs `(chunk_id: u32, uv_len: u16, ws_len: u16)`
/// into a single 8-byte word (24 bytes total).
#[derive(Clone, Copy)]
struct ThunkBody {
    chunk_id: u32,
    upvalues_len: u16,
    with_len: u16,
    upvalues_ptr: NonNull<Value>,
    with_ptr: NonNull<Value>,
}

/// Union overlaying `body` (live while `Unevaluated` / `Evaluating`) and `result`
/// (live once `Evaluated`), shrinking `size_of::<Thunk>()` from 40 bytes to 32 bytes
/// (exact half cache-line!).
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
pub struct Thunk {
    state_and_owner: AtomicU64,
    payload: UnsafeCell<ThunkPayload>,
}

const _: () = assert!(std::mem::size_of::<Thunk>() == 32);

// SAFETY: Access to `payload` (`body` before `Evaluated`, `result` once `Evaluated`)
// is strictly synchronized by `state_and_owner` Acquire/Release atomic transitions
// (or exclusive `&mut ValueHeap` access on the single-threaded fast path).
unsafe impl Send for Thunk {}
unsafe impl Sync for Thunk {}

impl Thunk {
    /// Create a new unevaluated thunk with a known body.
    pub fn new(chunk_id: u32, upvalues: ArenaSlice<Value>, with_stack: ArenaSlice<Value>) -> Self {
        let (upvalues_ptr, uv_len) = upvalues.into_raw_parts();
        let (with_ptr, ws_len) = with_stack.into_raw_parts();
        debug_assert!(uv_len <= u16::MAX as u32 && ws_len <= u16::MAX as u32);
        Self {
            state_and_owner: AtomicU64::new(pack_state_owner(ThunkState::Unevaluated, 0)),
            payload: UnsafeCell::new(ThunkPayload {
                body: ThunkBody {
                    chunk_id,
                    upvalues_len: uv_len as u16,
                    with_len: ws_len as u16,
                    upvalues_ptr,
                    with_ptr,
                },
            }),
        }
    }

    /// Create an uninitialized placeholder thunk for mutually recursive `let`/`rec` bindings.
    pub fn placeholder() -> Self {
        Self::new(u32::MAX, ArenaSlice::empty(), ArenaSlice::empty())
    }

    /// Initialize the body of a placeholder thunk prior to publication/forcing.
    pub fn init_body(
        &self,
        chunk_id: u32,
        upvalues: ArenaSlice<Value>,
        with_stack: ArenaSlice<Value>,
    ) {
        debug_assert_eq!(self.state(), ThunkState::Unevaluated);
        let (upvalues_ptr, uv_len) = upvalues.into_raw_parts();
        let (with_ptr, ws_len) = with_stack.into_raw_parts();
        debug_assert!(uv_len <= u16::MAX as u32 && ws_len <= u16::MAX as u32);
        // SAFETY: Called only on a freshly allocated Unevaluated placeholder before
        // any concurrent claim can observe it.
        unsafe {
            *self.payload.get() = ThunkPayload {
                body: ThunkBody {
                    chunk_id,
                    upvalues_len: uv_len as u16,
                    with_len: ws_len as u16,
                    upvalues_ptr,
                    with_ptr,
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
    pub fn upvalues_slice(&self) -> ArenaSlice<Value> {
        debug_assert!(self.state() != ThunkState::Evaluated);
        // SAFETY: Upvalues are live and immutable until `finish()` transitions to `Evaluated`.
        unsafe {
            let b = (*self.payload.get()).body;
            ArenaSlice::from_raw_parts(b.upvalues_ptr, b.upvalues_len as u32)
        }
    }

    #[inline]
    pub fn with_stack_slice(&self) -> ArenaSlice<Value> {
        debug_assert!(self.state() != ThunkState::Evaluated);
        // SAFETY: `with_stack` is live and immutable until `finish()` transitions to `Evaluated`.
        unsafe {
            let b = (*self.payload.get()).body;
            ArenaSlice::from_raw_parts(b.with_ptr, b.with_len as u32)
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
                let (chunk_id, upvalues, with_stack) = unsafe {
                    let b = (*self.payload.get()).body;
                    (
                        b.chunk_id,
                        ArenaSlice::from_raw_parts(b.upvalues_ptr, b.upvalues_len as u32),
                        ArenaSlice::from_raw_parts(b.with_ptr, b.with_len as u32),
                    )
                };
                ClaimOutcome::Claimed {
                    chunk_id,
                    upvalues,
                    with_stack,
                }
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
                    let (chunk_id, upvalues, with_stack) = unsafe {
                        let b = (*self.payload.get()).body;
                        (
                            b.chunk_id,
                            ArenaSlice::from_raw_parts(b.upvalues_ptr, b.upvalues_len as u32),
                            ArenaSlice::from_raw_parts(b.with_ptr, b.with_len as u32),
                        )
                    };
                    return ClaimOutcome::Claimed {
                        chunk_id,
                        upvalues,
                        with_stack,
                    };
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
#[derive(Default)]
pub struct ThunkWaitGraph {
    inner: Mutex<WaitGraphInner>,
    cond: Condvar,
}

#[derive(Default)]
struct WaitGraphInner {
    /// Maps waiting thread ID -> `(thunk_id, owner_tid_observed)`.
    waiting_on: HashMap<u64, (u32, u64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitDecision {
    /// Safe to park; woken up once thunk state changed.
    Woken,
    /// Waiting would form a cross-thread deadlock cycle -> caller must raise `InfiniteRecursion`.
    CycleDetected,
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

        guard.waiting_on.insert(my_tid, (thunk_id, owner_tid));
        while {
            let w = thunk.state_and_owner.load(Ordering::Acquire);
            unpack_state(w) == ThunkState::Evaluating && unpack_owner(w) == owner_tid
        } {
            self.cond.wait(&mut guard);
        }
        guard.waiting_on.remove(&my_tid);
        WaitDecision::Woken
    }

    /// Wake any threads parked on thunks after `finish`, `reset_on_error`, or blackholing.
    #[inline]
    pub fn notify_all(&self) {
        let _guard = self.inner.lock();
        self.cond.notify_all();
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
