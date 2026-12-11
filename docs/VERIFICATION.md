# Formal Verification Report (`everystate` / TLA+)

This document records the implicit state machine audit, TLA+ models, broken-mutation counterexamples, code fixes, and runtime trace-conformance checks (`everystate conform`) performed on `jix`.

---

## 1. Audited State Machines

Implicit state-machine audits identified fifteen concurrency / correctness-critical protocols across the evaluator, daemon, caches, fleet, profiles, LSP, and CLI:

|  #  | State Machine                                                      | Crate / File                                                                          | Risk                                                                                          | Outcome                                                                                                                                                                                                                 |
| :-: | :----------------------------------------------------------------- | :------------------------------------------------------------------------------------ | :-------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|  1  | **Lock-Free Parallel `Thunk` Lifecycle & Cross-Thread Wait Graph** | [`crates/jix-value/src/thunk.rs`](../crates/jix-value/src/thunk.rs)                   | **Critical** (data races, torn state/owner reads, cross-thread deadlock)                      | **Found 2 real design bugs**, fixed via single-word packed `AtomicU64` + `ThunkWaitGraph`, verified in [`tla/ThunkForce.tla`](../tla/ThunkForce.tla) + `everystate conform`.                                            |
|  2  | **VFS-Traced Persistent Evaluation Cache (`redb`) & L2 Context Key Isolation** | [`crates/jix-cache/src/lib.rs`](../crates/jix-cache/src/lib.rs), `main.rs`, `nix_compat.rs` | **High** (stale cache poisoning on mid-eval edits; cross-directory / cross-flag L2 key collisions) | Verified `HashAtRead = TRUE` + `IncludeContextInKey = TRUE` (`NoCrossContextCacheHit`) in [`tla/EvalCache.tla`](../tla/EvalCache.tla) + `everystate conform`; fixed `jix eval --cache` and `jix fmt --cache` L2 keys. |
|  3  | **Lexical `with_stack` Frame Isolation**                           | [`crates/jix-vm/src/vm.rs`](../crates/jix-vm/src/vm.rs)                               | **High** (discovered during `nixpkgs` stress test: caller `with` leak caused $O(2^N)$ blowup) | Fixed with per-frame `with_base` isolation + added differential regression test in [`crates/jix-cli/tests/differential.rs`](../crates/jix-cli/tests/differential.rs).                                                   |
|  4  | **Concurrent S3/R2 Binary Cache Push & Bounded OS Pipe I/O**       | [`crates/jix-cli/src/push.rs`](../crates/jix-cli/src/push.rs)                         | **Critical** (64 KiB pipe buffer deadlock hanging CI shards; dangling `.narinfo` pointers)    | **Confirmed pipe deadlock + verified NAR-before-narinfo ordering**, fixed via `pipe_stdin_and_wait` + streaming `curl -T -` + retries, verified in [`tla/BinaryCachePush.tla`](../tla/BinaryCachePush.tla).             |
|  5  | **Nix-less Locked-Flake Virtual Store Cache & L2 Validation**      | [`crates/jix-vm/src/flake.rs`](../crates/jix-vm/src/flake.rs), `jix-cache`            | **High** (corrupt/partial tarball visible to concurrent runners; stale L2 hit after eviction) | Verified NAR-hash-before-atomic-rename & virtual-store L2 existence checks in [`tla/FlakeSourceCache.tla`](../tla/FlakeSourceCache.tla).                                                                                |
|  6  | **Resident `jix daemon` (`jixd`) Session Isolation**               | [`crates/jix-vm/src/vm.rs`](../crates/jix-vm/src/vm.rs), `flake.rs`, `eval_daemon.rs` | **High** (cross-request `-I`/`--option`/`--override-input` leak; `DevEnv --impure` dropped)   | **Found 3 real isolation bugs**, fixed via `base_config`/`base_nix_path` snapshot restore, `flake_cache` override bypass, and `DevEnv` `allow_impure`, verified in [`tla/DaemonSession.tla`](../tla/DaemonSession.tla). |
|  7  | **Live `nix-daemon` `BuildProgressRenderer` State Machine**        | [`crates/jix-vm/src/daemon.rs`](../crates/jix-vm/src/daemon.rs)                       | **Medium** (failed `--keep-going` builds counted as `✓ built`; stale TUI rows on error)       | **Found 3 real accounting bugs**, fixed failed-build detection, `left` subtraction, duplicate-ID guard, and `on_finish` cleanup, verified in [`tla/BuildProgress.tla`](../tla/BuildProgress.tla).                       |
|  8  | **Concurrent `JIX_L15_CACHE_URL` Remote Bootstrap**                | [`crates/jix-vm/src/vm.rs`](../crates/jix-vm/src/vm.rs), `jix-cache`                  | **High** (concurrent `redb` write lock races; marker written before valid DB commit)          | **Found concurrent bootstrap race**, fixed with exclusive `O_CREAT                                                                                                                                                      | O_EXCL` lockfile + commit-before-marker ordering, verified in [`tla/L15CacheBootstrap.tla`](../tla/L15CacheBootstrap.tla). |
|  9  | **`PushProgressTracker` Concurrent Upload State Machine**          | [`crates/jix-cli/src/push.rs`](../crates/jix-cli/src/push.rs)                         | **Medium** (failed worker upload left ghost active row in TTY bar & missed `path_failed`)     | **Found active-upload leak on error**, fixed with RAII `ActiveUploadGuard` + `on_path_failed`, verified in [`tla/PushProgress.tla`](../tla/PushProgress.tla).                                                           |
| 10  | **Fleet Per-Host Deploy, Health Check & Action-Aware Rollback**    | [`crates/jix-cli/src/fleet.rs`](../crates/jix-cli/src/fleet.rs), `deploy.rs`          | **High** (`--action test`/`boot` rollback mutated wrong target state; rollback ran unmutated) | **Found 3 real rollback bugs**, fixed via `build_rollback_commands_for_action` + `mutated` guard, verified in [`tla/FleetDeploy.tla`](../tla/FleetDeploy.tla).                                                         |
| 11  | **Batched `nix-daemon` Closure Upload (`wopAddMultipleToStore`)**  | [`crates/jix-vm/src/daemon.rs`](../crates/jix-vm/src/daemon.rs), `push.rs`            | **High** (unsorted batch dependency violation; wrong source-hash registration on push)        | Verified topological batching, partial-drop retry convergence, and exact path preservation in [`tla/BatchStoreUpload.tla`](../tla/BatchStoreUpload.tla).                                                               |
| 12  | **Concurrent `jix profile` Mutations, GC Roots & `wipe-history`**  | [`crates/jix-cli/src/profile.rs`](../crates/jix-cli/src/profile.rs)                   | **High** (concurrent `add`/`upgrade` lost updates & gen collisions; ignored `add_indirect_root` + GC race) | **Found 3 real concurrency & GC-root bugs**, fixed via kernel `flock` + reload-under-lock + fail-loud `add_indirect_root` on open daemon `tempRoot` session, verified in [`tla/ProfileOps.tla`](../tla/ProfileOps.tla). |
| 13  | **LSP 3-Thread Debounced Diagnostics & `didClose` Pipeline**       | [`crates/jix-cli/src/lsp.rs`](../crates/jix-cli/src/lsp.rs)                           | **High** (multi-URI debounce drop; TOCTOU stale diagnostics published after `didClose`)       | **Found 2 real bugs**, fixed via per-URI `BTreeMap` coalescing + atomic `doc_versions` check under `writer` lock, verified in [`tla/LspDiagnostics.tla`](../tla/LspDiagnostics.tla).                                  |
| 14  | **Parallel `flake check --no-build` Worker Pool & L1.5 Flush**     | [`crates/jix-cli/src/ci_jobs.rs`](../crates/jix-cli/src/ci_jobs.rs)                   | **Medium** (fail-fast skipped tasks omitted from progress; failed flake VM stole `flushed_l15`) | **Found 2 real bugs**, fixed via `Acquire`/`Release` cancel + progress accounting on skip + healthy-VM-only `flushed_l15`, verified in [`tla/FlakeCheckPool.tla`](../tla/FlakeCheckPool.tla).                         |
| 15  | **Concurrent `.direnv/jix-gcroots/` Pinning & Stale Pruning**      | [`crates/jix-cli/src/devenv.rs`](../crates/jix-cli/src/devenv.rs), `gc_cmd.rs`        | **Medium** (prune-before-add zero-root GC gap; non-atomic unlink+symlink `EEXIST` drop)       | **Found 2 real bugs**, fixed via per-dir `flock` + atomic temp-symlink `rename` + register-indirect-root-before-prune, verified in [`tla/DevEnvGcRoots.tla`](../tla/DevEnvGcRoots.tla).                             |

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

## 3. Model 2: `tla/EvalCache.tla` (VFS-Traced Persistent Evaluation Cache & L2 Context Isolation)

### Code Mapping

- `StartEval(c)` → `build_eval_l2_key` (`crates/jix-cli/src/main.rs`) & `build_fmt_l2_key` (`crates/jix-cli/src/nix_compat.rs`) qualifying keys with canonical `cwd`, `--override-input`, `--impure`, `-I`, `--arg`/`--argstr`, `--option`, `--apply`, and `NIX_PATH`
- `ReadFile(f)` → `TracedVfs::read_to_string` / `read_bytes` (SHA-256 hashes the exact bytes returned to the evaluator)
- `ModifyFile(f)` → Concurrent external file edit on disk during evaluation
- `CommitCache` → `EvalCache::commit` (stores `CacheEntry` with read-time hashes + context key)
- `CacheLookup(c)` → `EvalCache::lookup` (validates context key and every recorded file/dir/exists dependency before returning hit)

### Properties Checked

- **`TypeOK`** — Type invariant.
- **`NoStaleCacheHit`** — `lastLookupStale = FALSE` (cache lookup never returns a result computed from stale file versions).
- **`NoCrossContextCacheHit`** — `lastLookupCrossCtx = FALSE` (cache lookup in context `c` never hits an entry produced in another working directory or flag context `c' # c`).
- **`CacheEntrySound`** — `cachePresent => (cacheKey = cacheVal /\ cacheKeyCtx = cacheValCtx)` (stored dependency fingerprint and context always equal the exact evaluated versions & context).

### Model-Checking & Mutation-Kill Results

| Configuration                                                 | Bounds                           | Flags                                                  |  Exit  | States Generated | Distinct States | Depth | Verdict                                                                                                                                                            |
| :------------------------------------------------------------ | :------------------------------- | :----------------------------------------------------- | :----: | ---------------: | --------------: | :---: | :----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`tla/EvalCache.cfg`](../tla/EvalCache.cfg)                   | 2 files, 2 contexts, 2 versions  | `HashAtRead=TRUE`, `IncludeContextInKey=TRUE`          | **0**  |              931 |             268 |  10   | **PASS (`NoStaleCacheHit` + `NoCrossContextCacheHit` + `CacheEntrySound`)**                                                                                        |
| [`tla/EvalCacheBroken.cfg`](../tla/EvalCacheBroken.cfg)       | 2 files, 2 contexts, 2 versions  | `HashAtRead=FALSE` _(hash disk at commit time)_        | **12** |               97 |              60 |   6   | **CAUGHT BUG: `CacheEntrySound` violated** (`ReadFile(f1@v1)` → `ModifyFile(f1->v2)` → `ReadFile(f2@v1)` → `CommitCache` stores stale result under key `(v2, v1)`) |
| [`tla/EvalCacheBrokenKey.cfg`](../tla/EvalCacheBrokenKey.cfg) | 2 files, 2 contexts, 2 versions  | `IncludeContextInKey=FALSE` _(cwd/flags omitted)_      | **12** |              105 |              64 |   6   | **CAUGHT BUG: `NoCrossContextCacheHit` violated** (`CommitCache` in `c1` → `CacheLookup(c2)` returns `c1`'s cached result under relative key `.#default`)          |

### Runtime Trace Conformance (`everystate conform`)

Unit test `cache_prevents_stale_hit_on_mid_eval_edit_and_emits_conform_trace` in [`crates/jix-cache/src/lib.rs`](../crates/jix-cache/src/lib.rs) executes an actual mid-evaluation file modification on disk against `redb`, asserts the cache refuses the stale entry, emits `tla/cache_trace.jsonl`, and passes:

```text
$ everystate conform -trace tla/cache_trace.jsonl tla/EvalCache.tla
Trace conforms: 7 observations matched; the recorded run is a behaviour of EvalCache.
```

---

## 4. Model 3: `tla/BinaryCachePush.tla` (`jix push` Concurrent S3/R2 Uploads & Bounded Pipes)

### Code Mapping

- `HeadHit(w)` / `HeadMiss(w)` → `s3_head_exists` checking `<hash>.narinfo` before uploading
- `PipeWriteStdin(w)` / `PipeChildProcess(w)` / `PipeReadStdout(w)` → `compress_nar_bytes` & `s3_put_object` (`pipe_stdin_and_wait` concurrent scoped thread vs pre-v0.2.5 sequential `stdin.write_all` + `wait_with_output`)
- `PutFirstOk(w)` / `PutSecondOk(w)` → NAR upload (`nar/<file_hash>.nar.zst`) followed strictly by `.narinfo` upload (`<hash>.narinfo`) with bounded retries

### Properties Checked

- **`NoDanglingNarInfo`** — No external reader ever observes a `.narinfo` referencing a NAR object missing from the bucket, even under concurrent CI shards and retries.
- **`NoPipeDeadlock`** — Bounded OS pipe buffers never deadlock (`~(pipeInFull[w] /\ pipeOutFull[w] /\ ~ConcurrentPipe)`).

### Model-Checking & Mutation-Kill Results

| Configuration                                                               | Bounds                      | Flags                                         |  Exit  | States Generated | Distinct States | Depth | Verdict                                                                                                             |
| :-------------------------------------------------------------------------- | :-------------------------- | :-------------------------------------------- | :----: | ---------------: | --------------: | :---: | :------------------------------------------------------------------------------------------------------------------ |
| [`tla/BinaryCachePush.cfg`](../tla/BinaryCachePush.cfg)                     | 2 workers, `MaxRetries = 1` | `UploadNarFirst=TRUE`, `ConcurrentPipe=TRUE`  | **0**  |            3,465 |           1,273 |  19   | **PASS (`NoDanglingNarInfo` + `NoPipeDeadlock`)**                                                                   |
| [`tla/BinaryCachePushBroken.cfg`](../tla/BinaryCachePushBroken.cfg)         | 2 workers, `MaxRetries = 1` | `UploadNarFirst=FALSE`, `ConcurrentPipe=TRUE` | **12** |               26 |              20 |   6   | **CAUGHT BUG: `NoDanglingNarInfo` violated** (reader fetches `.narinfo` before `nar/<hash>` exists in bucket)       |
| [`tla/BinaryCachePushBrokenPipe.cfg`](../tla/BinaryCachePushBrokenPipe.cfg) | 2 workers, `MaxRetries = 1` | `UploadNarFirst=TRUE`, `ConcurrentPipe=FALSE` | **12** |                5 |               5 |   5   | **CAUGHT BUG: `NoPipeDeadlock` violated** (parent blocks writing `stdin` while `zstd` blocks on full `stdout` pipe) |

---

## 5. Model 4: `tla/FlakeSourceCache.tla` (Nix-less Virtual Store & L2 Cache Validation)

### Code Mapping

- `DownloadValid(p)` / `DownloadCorrupt(p)` → parallel `curl` + `tar` extraction into private `.tmp-<pid>-<seq>` staging dir
- `VerifyOk(p)` / `VerifyMismatch(p)` → SHA-256 NAR verification against `flake.lock`'s `locked.narHash` before atomic `rename` into `<cache_dir>/flake-sources/<hash>-source`
- `EvictFlakeCache` / `LookupL2` → `EvalCache::lookup` calling `path_exists_with_virtual_store` across `/nix/store` and `<cache_dir>/flake-sources/`

### Properties Checked

- **`NoCorruptVisibleSource`** — `<cache_dir>/flake-sources/<hash>-source` is never visible with corrupt or unverified bytes.
- **`NoStaleL2OnEviction`** — L2 lookup never returns a hit if the referenced store root has been evicted from both `/nix/store` and `<cache_dir>/flake-sources/`.

### Model-Checking & Mutation-Kill Results

| Configuration                                                         | Bounds      | Flags                                                         |  Exit  | States Generated | Distinct States | Depth | Verdict                                                                                             |
| :-------------------------------------------------------------------- | :---------- | :------------------------------------------------------------ | :----: | ---------------: | --------------: | :---: | :-------------------------------------------------------------------------------------------------- |
| [`tla/FlakeSourceCache.cfg`](../tla/FlakeSourceCache.cfg)             | 2 processes | `VerifyBeforeRename=TRUE`, `CheckVirtualStoreOnLookup=TRUE`   | **0**  |              509 |             157 |  13   | **PASS (`NoCorruptVisibleSource` + `NoStaleL2OnEviction`)**                                         |
| [`tla/FlakeSourceCacheBroken.cfg`](../tla/FlakeSourceCacheBroken.cfg) | 2 processes | `VerifyBeforeRename=FALSE`, `CheckVirtualStoreOnLookup=FALSE` | **12** |                9 |               9 |   3   | **CAUGHT BUG: `NoCorruptVisibleSource` violated** (concurrent reader mounts corrupt staging rename) |

---

## 6. Model 5: `tla/DaemonSession.tla` (Resident `jix daemon` Request Isolation)

### Code Mapping

- `AcceptRequest` → `Vm::reset_for_next_request` restoring snapshotted `base_config` + `base_nix_path` and clearing `pending_drvs` / `pending_store_paths` / `pending_text_files`
- `EvalFlake` → `eval_flake_dir_with_inputs` bypassing `vm.flake_cache` whenever `flake_input_overrides` is non-empty
- `EvalDevEnv` → `DaemonRequest::DevEnv` setting `vm.allow_impure = impure` and never caching failed dev-env evaluations

### Properties Checked

- **`NoCrossRequestLeak`** — Clean requests never observe `-I` or `--option` mutations from earlier requests.
- **`NoOverriddenFlakePoison`** — Clean requests never receive an overridden flake cached by an earlier `--override-input` request.
- **`ImpureMatchesRequest`** — `DevEnv` evaluations always execute with `vm.allow_impure == req.impure`.
- **`NoErrorDevEnvCached`** — Failed `DevEnv` evaluations never commit to the dev-env cache.

### Model-Checking & Mutation-Kill Results

| Configuration                                                   | Bounds                        | Flags                                                                              |  Exit  | States Generated | Distinct States | Depth | Verdict                                                                                                            |
| :-------------------------------------------------------------- | :---------------------------- | :--------------------------------------------------------------------------------- | :----: | ---------------: | --------------: | :---: | :----------------------------------------------------------------------------------------------------------------- |
| [`tla/DaemonSession.cfg`](../tla/DaemonSession.cfg)             | All request flag combinations | `ResetNixPathAndConfig=TRUE`, `SkipCacheOnOverride=TRUE`, `ApplyDevEnvImpure=TRUE` | **0**  |            6,329 |             312 |   6   | **PASS (all 4 isolation invariants)**                                                                              |
| [`tla/DaemonSessionBroken.cfg`](../tla/DaemonSessionBroken.cfg) | Pre-v0.2.5 bug model          | All 3 flags `FALSE`                                                                | **12** |               69 |              67 |   3   | **CAUGHT 3 REAL BUGS** (`ImpureMatchesRequest`, `NoCrossRequestLeak`, `NoOverriddenFlakePoison` — fixed in v0.2.5) |

---

## 7. Model 6: `tla/BuildProgress.tla` (`BuildProgressRenderer` State Machine)

### Code Mapping

- `StartBuild` / `FinishBuildOk` / `FinishBuildFail` → `BuildProgressRenderer::on_start_activity`, `on_result` (`RES_PROGRESS`), and `on_stop_activity` (`seen_build_failed` / `seen_fetch_failed` tracking)
- `StartSub` / `StartNestedCopy` → deduplicating nested `ACT_COPY_PATH` rows under active `ACT_SUBSTITUTE`
- `FinishAll` → `BuildProgressRenderer::on_finish` clearing `active` and `file_transfers`

### Properties Checked

- **`NoDuplicateCopyRow`** — Nested `ACT_COPY_PATH` never double-counts active fetches.
- **`FailedNeverCountedBuilt`** — Failed builds under `--keep-going` never increment `builtCount` or print `✓ built`.
- **`ProgressBoundsSound`** — `builtDone + builtFailed <= builtTotal` and `left == 0` when all builds conclude.
- **`CleanAfterFinish`** — `activeBuilds`, `activeFetches`, and `renderedLines` are all empty/zero after `on_finish(is_error)`.

### Model-Checking & Mutation-Kill Results

| Configuration                                                   | Bounds               | Flags                                                                                                        |  Exit  | States Generated | Distinct States | Depth | Verdict                                                                                                                            |
| :-------------------------------------------------------------- | :------------------- | :----------------------------------------------------------------------------------------------------------- | :----: | ---------------: | --------------: | :---: | :--------------------------------------------------------------------------------------------------------------------------------- |
| [`tla/BuildProgress.cfg`](../tla/BuildProgress.cfg)             | 2 builds × trackOnly | `CheckFailedOnStop=TRUE`, `SubtractFailedInLeft=TRUE`, `ClearActiveOnFinish=TRUE`, `ClearTrackOnlyOnFinish=TRUE` | **0**  |            3,370 |           1,126 |  14   | **PASS (all 6 accounting, substituter-stat & `track_only` teardown invariants)**                                                   |
| [`tla/BuildProgressBroken.cfg`](../tla/BuildProgressBroken.cfg) | Pre-fix bug model    | All 4 flags `FALSE`                                                                                          | **12** |               10 |              10 |   3   | **CAUGHT 4 REAL BUGS** (`FailedNeverCountedBuilt`, `ProgressBoundsSound`, `CleanAfterFinish` incl. `track_only` leak)              |

---

## 8. Models 7 & 8: `tla/L15CacheBootstrap.tla` & `tla/PushProgress.tla`

| Configuration                                                           | Bounds             | Flags                                               |  Exit  | States Generated | Distinct States | Depth | Verdict                                                                                     |
| :---------------------------------------------------------------------- | :----------------- | :-------------------------------------------------- | :----: | ---------------: | --------------: | :---: | :------------------------------------------------------------------------------------------ |
| [`tla/L15CacheBootstrap.cfg`](../tla/L15CacheBootstrap.cfg)             | 2 concurrent procs | `UseLockfile=TRUE`, `WriteMarkerAfterCommit=TRUE`   | **0**  |               60 |              38 |   8   | **PASS (`SingleWriterImport`, `MarkerImpliesValidDb`, `NoCorruptDb`, `LockReleasedAtEnd`)** |
| [`tla/L15CacheBootstrapBroken.cfg`](../tla/L15CacheBootstrapBroken.cfg) | 2 concurrent procs | `UseLockfile=FALSE`, `WriteMarkerAfterCommit=FALSE` | **12** |               10 |               9 |   4   | **CAUGHT BUG: `MarkerImpliesValidDb` / `SingleWriterImport` violated**                      |
| [`tla/PushProgress.cfg`](../tla/PushProgress.cfg)                       | 2 concurrent paths | `ClearActiveOnFail=TRUE` (RAII `ActiveUploadGuard`) | **0**  |               59 |              34 |   6   | **PASS (`ActiveClearedOnExit`, `AccountingSound`, `CleanAfterFinish`)**                     |
| [`tla/PushProgressBroken.cfg`](../tla/PushProgressBroken.cfg)           | 2 concurrent paths | `ClearActiveOnFail=FALSE` (pre-guard leak)          | **12** |                9 |               9 |   3   | **CAUGHT BUG: `ActiveClearedOnExit` violated** (failed upload stays stuck in `active`)      |

---

## 9. Models 9 & 10: `tla/FleetDeploy.tla` & `tla/BatchStoreUpload.tla`

| Configuration                                                           | Bounds                           | Flags                                                                                  |  Exit  | States Generated | Distinct States | Depth | Verdict                                                                                                                    |
| :---------------------------------------------------------------------- | :------------------------------- | :------------------------------------------------------------------------------------- | :----: | ---------------: | --------------: | :---: | :------------------------------------------------------------------------------------------------------------------------- |
| [`tla/FleetDeploy.cfg`](../tla/FleetDeploy.cfg)                         | 2 concurrent hosts × 4 actions   | `GuardNonActivating=TRUE`, `ActionAwareRollback=TRUE`, `SkipRollbackIfUnmutated=TRUE`  | **0**  |            3,039 |           1,440 |  15   | **PASS (all 8 safety invariants + `EventuallyAllFinish` liveness)**                                                        |
| [`tla/FleetDeployBroken.cfg`](../tla/FleetDeployBroken.cfg)             | Pre-v0.3.6 bug model             | All 3 flags `FALSE`                                                                    | **12** |              158 |             138 |   4   | **CAUGHT 3 REAL BUGS** (`NoRollbackWhenUnmutated`, `TestNeverTouchesBootProfile`, `BootNeverRestartsLiveSystem` — fixed in v0.3.6) |
| [`tla/BatchStoreUpload.cfg`](../tla/BatchStoreUpload.cfg)               | 4-node DAG, `MaxBatch=2`, 2 retr | `TopoOrder=TRUE`, `PreserveInputAddressedPath=TRUE`                                    | **0**  |              186 |             123 |  12   | **PASS (all 6 safety invariants + `EventuallyTerminates` liveness)**                                                       |
| [`tla/BatchStoreUploadBroken.cfg`](../tla/BatchStoreUploadBroken.cfg)   | Unsorted / `wopAddToStore` bug   | `TopoOrder=FALSE`, `PreserveInputAddressedPath=FALSE`                                  | **12** |               13 |              13 |   3   | **CAUGHT BUG: `NoBatchReferencesMissingDep` / `DoneImpliesTargetValid` violated**                                          |

---

## 10. Models 11–14: `ProfileOps`, `LspDiagnostics`, `FlakeCheckPool`, and `DevEnvGcRoots`

| Configuration                                                           | Bounds                           | Flags                                                                       |  Exit  | States Generated | Distinct States | Depth | Verdict                                                                                                                                      |
| :---------------------------------------------------------------------- | :------------------------------- | :-------------------------------------------------------------------------- | :----: | ---------------: | --------------: | :---: | :------------------------------------------------------------------------------------------------------------------------------------------- |
| [`tla/ProfileOps.cfg`](../tla/ProfileOps.cfg)                           | 2 actors + `WipeHistory` + GC    | `UseProfileLock=TRUE`, `RegisterRootBeforeSwitch=TRUE`                      | **0**  |               41 |              35 |  12   | **PASS (`NoGenNumberCollision`, `NoLostUpdates`, `CurrentLinkNeverDangling`, `LiveProfileRooted`, `EventuallyAllFinish`)**                   |
| [`tla/ProfileOpsBroken.cfg`](../tla/ProfileOpsBroken.cfg)               | Unlocked / silent root error     | `UseProfileLock=FALSE`, `RegisterRootBeforeSwitch=FALSE`                    | **12** |               26 |              20 |   6   | **CAUGHT BUG: `LiveProfileRooted` / `NoLostUpdates` / `NoGenNumberCollision` violated**                                                      |
| [`tla/LspDiagnostics.cfg`](../tla/LspDiagnostics.cfg)                   | 2 open URIs × 2 edits + `Close`  | `CoalescePerUri=TRUE`, `AtomicVersionCheckUnderWriter=TRUE`                 | **0**  |              393 |             168 |   9   | **PASS (`NoStaleDiagnosticsAfterClose`, `NoStaleVersionOverwrite`, `NoDroppedOpenFileDiag`, `EventuallyAllOpenFilesUpToDate`)**              |
| [`tla/LspDiagnosticsBroken.cfg`](../tla/LspDiagnosticsBroken.cfg)       | Single-slot debounce / TOCTOU    | `CoalescePerUri=FALSE`, `AtomicVersionCheckUnderWriter=FALSE`               | **12** |              141 |              91 |   6   | **CAUGHT BUG: `NoDroppedOpenFileDiag` & `NoStaleDiagnosticsAfterClose` violated**                                                            |
| [`tla/FlakeCheckPool.cfg`](../tla/FlakeCheckPool.cfg)                   | 2 workers × 3 tasks (fail-fast)  | `RecordSkippedInProgress=TRUE`, `FlushOnlyHealthyVm=TRUE`                   | **0**  |            1,375 |             805 |  12   | **PASS (`NoDuplicateTaskResult`, `EveryTaskAccountedAtEnd`, `HealthyCacheFlushed`, `EventuallyAllWorkersDone`)**                             |
| [`tla/FlakeCheckPoolBroken.cfg`](../tla/FlakeCheckPoolBroken.cfg)       | Uncounted skips / failed flush   | `RecordSkippedInProgress=FALSE`, `FlushOnlyHealthyVm=FALSE`                 | **12** |            1,450 |             977 |  12   | **CAUGHT BUG: `EveryTaskAccountedAtEnd` & `HealthyCacheFlushed` violated**                                                                   |
| [`tla/DevEnvGcRoots.cfg`](../tla/DevEnvGcRoots.cfg)                     | 2 concurrent shells + old root   | `UseGcDirLock=TRUE`, `AtomicReplaceAndAddBeforePrune=TRUE`                  | **0**  |               19 |              17 |   9   | **PASS (`NoEexistDrop`, `NoZeroRootGap`, `LastWriterRootsProtected`, `EventuallyAllDone`)**                                                  |
| [`tla/DevEnvGcRootsBroken.cfg`](../tla/DevEnvGcRootsBroken.cfg)         | Prune-first / unlink+symlink     | `UseGcDirLock=FALSE`, `AtomicReplaceAndAddBeforePrune=FALSE`                | **12** |                4 |               4 |   3   | **CAUGHT BUG: `NoZeroRootGap` / `NoEexistDrop` / `LastWriterRootsProtected` violated**                                                       |

---

## 11. Assumptions, Bounds, and Scope

- **Finite bounds:** `ThunkForce` was exhaustively verified up to 3 threads × 3 thunks × 1 catchable reset (3,024 distinct states); `EvalCache` up to 2 files × 2 versions (87 distinct states); `BinaryCachePush` up to 2 concurrent shards × 1 retry (1,273 distinct states); `FlakeSourceCache` up to 2 concurrent fetchers (157 distinct states); `DaemonSession` across all Eval/DevEnv flag combinations (312 distinct states); `BuildProgress` up to 2 concurrent builds + nested substitute/copy (59 distinct states); `FleetDeploy` up to 2 concurrent hosts × 4 actions × health/rollback combinations (1,440 distinct states); `BatchStoreUpload` across a 4-node diamond DAG with all 6 closed initial remote states, `MaxBatch = 2`, and 2 retries (123 distinct states).
- **Store path immutability assumption:** `EvalCache::lookup` assumes files under `/nix/store/` (and verified `<cache_dir>/flake-sources/<hash>-source` virtual mounts) are immutable once created (verified via existence check); all workspace files outside `/nix/store/` are re-hashed with SHA-256 on lookup.
- **Not modeled in TLA+:** Weak memory reordering below C++11/Rust Acquire/Release (relied on Rust's `Ordering::AcqRel`/`Acquire`/`Release` memory model) and Cranelift JIT codegen correctness (covered by differential testing against `nix-instantiate` with `--features jit`).

## 12. Rerun All Verification Checks

```bash
everystate tla/ThunkForce.tla
everystate -workers auto -config tla/ThunkForce3x3.cfg tla/ThunkForce.tla
everystate -config tla/ThunkForceBrokenTwoStep.cfg tla/ThunkForce.tla     # expected exit 12
everystate -config tla/ThunkForceBrokenDeadlock.cfg tla/ThunkForce.tla    # expected exit 12
everystate tla/EvalCache.tla
everystate -config tla/EvalCacheBroken.cfg tla/EvalCache.tla              # expected exit 12
everystate tla/BinaryCachePush.tla
everystate -config tla/BinaryCachePushBroken.cfg tla/BinaryCachePush.tla      # expected exit 12
everystate -config tla/BinaryCachePushBrokenPipe.cfg tla/BinaryCachePush.tla  # expected exit 12
everystate tla/FlakeSourceCache.tla
everystate -config tla/FlakeSourceCacheBroken.cfg tla/FlakeSourceCache.tla    # expected exit 12
everystate tla/DaemonSession.tla
everystate -config tla/DaemonSessionBroken.cfg tla/DaemonSession.tla          # expected exit 12
everystate tla/BuildProgress.tla
everystate -config tla/BuildProgressBroken.cfg tla/BuildProgress.tla          # expected exit 12
everystate tla/L15CacheBootstrap.tla
everystate -config tla/L15CacheBootstrapBroken.cfg tla/L15CacheBootstrap.tla  # expected exit 12
everystate tla/PushProgress.tla
everystate -config tla/PushProgressBroken.cfg tla/PushProgress.tla            # expected exit 12
everystate -workers auto tla/FleetDeploy.tla
everystate -config tla/FleetDeployBroken.cfg tla/FleetDeploy.tla              # expected exit 12
everystate -workers auto tla/BatchStoreUpload.tla
everystate -config tla/BatchStoreUploadBroken.cfg tla/BatchStoreUpload.tla    # expected exit 12
everystate -workers auto tla/ProfileOps.tla
everystate -config tla/ProfileOpsBroken.cfg tla/ProfileOps.tla                # expected exit 12
everystate -workers auto tla/LspDiagnostics.tla
everystate -config tla/LspDiagnosticsBroken.cfg tla/LspDiagnostics.tla        # expected exit 12
everystate -workers auto tla/FlakeCheckPool.tla
everystate -config tla/FlakeCheckPoolBroken.cfg tla/FlakeCheckPool.tla        # expected exit 12
everystate -workers auto tla/DevEnvGcRoots.tla
everystate -config tla/DevEnvGcRootsBroken.cfg tla/DevEnvGcRoots.tla          # expected exit 12
cargo test -p jix-value -p jix-cache -p jix-vm -p jix-cli
everystate conform -trace tla/thunk_trace.jsonl tla/ThunkForce.tla
everystate conform -trace tla/cache_trace.jsonl tla/EvalCache.tla
```
