# Formal Verification Report (`everystate` / TLA+)

This document records the implicit state machine audit, TLA+ models, broken-mutation counterexamples, code fixes, and runtime trace-conformance checks (`everystate conform`) performed on `jix`.

---

## 1. Audited State Machines

An audit of the codebase identified three stateful concurrency / correctness-critical protocols:

|  #  | State Machine                                                      | Crate / File                                                        | Risk                                                                                          | Outcome                                                                                                                                                                      |
| :-: | :----------------------------------------------------------------- | :------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|  1  | **Lock-Free Parallel `Thunk` Lifecycle & Cross-Thread Wait Graph** | [`crates/jix-value/src/thunk.rs`](../crates/jix-value/src/thunk.rs) | **Critical** (data races, torn state/owner reads, cross-thread deadlock)                      | **Found 2 real design bugs**, fixed via single-word packed `AtomicU64` + `ThunkWaitGraph`, verified in [`tla/ThunkForce.tla`](../tla/ThunkForce.tla) + `everystate conform`. |
|  2  | **VFS-Traced Persistent Evaluation Cache (`redb`)**                | [`crates/jix-cache/src/lib.rs`](../crates/jix-cache/src/lib.rs)     | **High** (stale cache poisoning on mid-evaluation file edits)                                 | Designed & verified `HashAtRead = TRUE` protocol in [`tla/EvalCache.tla`](../tla/EvalCache.tla) before implementation + `everystate conform`.                                |
|  3  | **Lexical `with_stack` Frame Isolation**                           | [`crates/jix-vm/src/vm.rs`](../crates/jix-vm/src/vm.rs)             | **High** (discovered during `nixpkgs` stress test: caller `with` leak caused $O(2^N)$ blowup) | Fixed with per-frame `with_base` isolation + added differential regression test in [`crates/jix-cli/tests/differential.rs`](../crates/jix-cli/tests/differential.rs).        |

---

## 2. Model 1: `tla/ThunkForce.tla` (Lock-Free Parallel Thunk Forcing)

### Code Mapping

- `ClaimAtomic(p, k)` → `Thunk::try_claim` single-word `AtomicU64` CAS `(Unevaluated, 0) -> (Evaluating, tid)`
- `FinishThunk(p, k)` → `Thunk::finish` (writes `result`, releases `(Evaluated, 0)`, wakes waiters)
- `ResetOnError(p, k)` → `Thunk::reset_on_error` (catchable `builtins.tryEval` unwind resets to `(Unevaluated, 0)`, wakes waiters)
- `DetectSelfCycle(p, k)` → `Thunk::try_claim` (`owner == tid` transitions to `(Blackhole, 0)`)
- `WaitOnThunk(p, k)` / `DetectCrossThreadCycle(p, k)` → `ThunkWaitGraph::wait_or_detect_cycle`

### Properties Checked

- **`TypeOK`** — All variables stay within domain.
- **`OwnerConsistency`** — `(state[k] = "Evaluating") <=> (owner[k] # "None")`.
- **`EvaluatedHasResult`** — `state[k] = "Evaluated" => resultWritten[k]`.
- **`AtMostOneCompletion`** — `\A k \in Thunks : completions[k] <= 1`.
- **`NoStrandedWaiter`** — No thread ever waits on a non-`Evaluating` thunk.
- **`NoWaitCycle`** — No transitive waits-for cycle exists among threads.
- **`CHECK_DEADLOCK TRUE`** — No reachable non-terminal state has zero enabled transitions.

### Model-Checking & Mutation-Kill Results

| Configuration                                                             | Bounds                       | Flags                                                     |  Exit  | States Generated | Distinct States | Depth | Verdict                                                                                                                    |
| :------------------------------------------------------------------------ | :--------------------------- | :-------------------------------------------------------- | :----: | ---------------: | --------------: | :---: | :------------------------------------------------------------------------------------------------------------------------- |
| [`tla/ThunkForce.cfg`](../tla/ThunkForce.cfg)                             | 2 threads, 2 thunks, 1 reset | `AtomicClaim=TRUE`, `DetectCrossThreadCycles=TRUE`        | **0**  |              325 |              90 |   7   | **PASS (all invariants + deadlock-free)**                                                                                  |
| [`tla/ThunkForce3x3.cfg`](../tla/ThunkForce3x3.cfg)                       | 3 threads, 3 thunks, 1 reset | `AtomicClaim=TRUE`, `DetectCrossThreadCycles=TRUE`        | **0**  |           18,863 |           3,024 |  10   | **PASS (all invariants + deadlock-free)**                                                                                  |
| [`tla/ThunkForceBrokenTwoStep.cfg`](../tla/ThunkForceBrokenTwoStep.cfg)   | 2 threads, 2 thunks          | `AtomicClaim=FALSE` _(original Phase 1 two-atomic code)_  | **12** |                2 |               2 |   2   | **CAUGHT BUG: `OwnerConsistency` violated** (`ClaimTwoStepBegin` leaves `state[k1]="Evaluating"` with `owner[k1]="None"`)  |
| [`tla/ThunkForceBrokenDeadlock.cfg`](../tla/ThunkForceBrokenDeadlock.cfg) | 2 threads, 2 thunks          | `DetectCrossThreadCycles=FALSE` _(naive self-only check)_ | **12** |              149 |              61 |   5   | **CAUGHT BUG: `NoWaitCycle` violated** (`t1` owns `k1`, `t2` owns `k2`, `t2` waits on `k1`, `t1` waits on `k2` → deadlock) |

### Fix Applied & Runtime Trace Conformance (`everystate conform`)

1. Replaced separate `state: AtomicU8` + `owner_tid: AtomicU64` in [`crates/jix-value/src/thunk.rs`](../crates/jix-value/src/thunk.rs) with a **single-word packed `AtomicU64`** (`(owner_tid << 2) | state`), making `OwnerConsistency` hold by construction.
2. Added `ThunkWaitGraph` (`parking_lot::Mutex` + `Condvar` slow path only) implementing transitive waits-for cycle detection before parking, verified by unit test `cross_thread_cycle_detection_prevents_deadlock`.
3. Recorded live transitions from real `Thunk` instances (`emit_everystate_conform_trace` → `tla/thunk_trace.jsonl`) and verified conformance:
   ```text
   $ everystate conform -trace tla/thunk_trace.jsonl tla/ThunkForce.tla
   Trace conforms: 7 observations matched; the recorded run is a behaviour of ThunkForce.
   ```

---

## 3. Model 2: `tla/EvalCache.tla` (VFS-Traced Persistent Evaluation Cache)

### Code Mapping

- `ReadFile(f)` → `TracedVfs::read_to_string` / `read_bytes` (SHA-256 hashes the exact bytes returned to the evaluator)
- `ModifyFile(f)` → Concurrent external file edit on disk during evaluation
- `CommitCache` → `EvalCache::commit` (stores `CacheEntry` with read-time hashes in `redb`)
- `CacheLookup` → `EvalCache::lookup` (validates every recorded file/dir/exists dependency before returning hit)

### Properties Checked

- **`TypeOK`** — Type invariant.
- **`NoStaleCacheHit`** — `lastLookupStale = FALSE` (cache lookup never returns a result computed from stale file versions).
- **`CacheEntrySound`** — `cachePresent => (cacheKey = cacheVal)` (stored dependency fingerprint always equals the exact file versions evaluated).

### Model-Checking & Mutation-Kill Results

| Configuration                                           | Bounds              | Flags                                           |  Exit  | States Generated | Distinct States | Depth | Verdict                                                                                                                                                            |
| :------------------------------------------------------ | :------------------ | :---------------------------------------------- | :----: | ---------------: | --------------: | :---: | :----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`tla/EvalCache.cfg`](../tla/EvalCache.cfg)             | 2 files, 2 versions | `HashAtRead=TRUE`                               | **0**  |              217 |              87 |  10   | **PASS (`NoStaleCacheHit` + `CacheEntrySound`)**                                                                                                                   |
| [`tla/EvalCacheBroken.cfg`](../tla/EvalCacheBroken.cfg) | 2 files, 2 versions | `HashAtRead=FALSE` _(hash disk at commit time)_ | **12** |               52 |              33 |   6   | **CAUGHT BUG: `CacheEntrySound` violated** (`ReadFile(f1@v1)` → `ModifyFile(f1->v2)` → `ReadFile(f2@v1)` → `CommitCache` stores stale result under key `(v2, v1)`) |

### Runtime Trace Conformance (`everystate conform`)

Unit test `cache_prevents_stale_hit_on_mid_eval_edit_and_emits_conform_trace` in [`crates/jix-cache/src/lib.rs`](../crates/jix-cache/src/lib.rs) executes an actual mid-evaluation file modification on disk against `redb`, asserts the cache refuses the stale entry, emits `tla/cache_trace.jsonl`, and passes:

```text
$ everystate conform -trace tla/cache_trace.jsonl tla/EvalCache.tla
Trace conforms: 7 observations matched; the recorded run is a behaviour of EvalCache.
```

---

## 4. Assumptions, Bounds, and Scope

- **Finite bounds:** `ThunkForce` was exhaustively verified up to 3 threads × 3 thunks × 1 catchable reset (3,024 distinct states); `EvalCache` up to 2 files × 2 versions (87 distinct states).
- **Store path immutability assumption:** `EvalCache::lookup` assumes files under `/nix/store/` are immutable once created (verified via existence check); all workspace files outside `/nix/store/` are re-hashed with SHA-256 on lookup.
- **Not modeled in TLA+:** Weak memory reordering below C++11/Rust Acquire/Release (relied on Rust's `Ordering::AcqRel`/`Acquire`/`Release` memory model) and Cranelift JIT codegen correctness (covered by differential testing against `nix-instantiate` with `--features jit`).

## 5. Rerun All Verification Checks

```bash
everystate tla/ThunkForce.tla
everystate -workers auto -config tla/ThunkForce3x3.cfg tla/ThunkForce.tla
everystate -config tla/ThunkForceBrokenTwoStep.cfg tla/ThunkForce.tla   # expected exit 12
everystate -config tla/ThunkForceBrokenDeadlock.cfg tla/ThunkForce.tla  # expected exit 12
everystate tla/EvalCache.tla
everystate -config tla/EvalCacheBroken.cfg tla/EvalCache.tla            # expected exit 12
cargo test -p jix-value -p jix-cache
everystate conform -trace tla/thunk_trace.jsonl tla/ThunkForce.tla
everystate conform -trace tla/cache_trace.jsonl tla/EvalCache.tla
```
