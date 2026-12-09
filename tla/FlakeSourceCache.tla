------------------------- MODULE FlakeSourceCache -------------------------
\* Formal TLA+ specification of Nix-less locked-flake virtual store caching & L2 validation.
\* Maps to:
\*   - crates/jix-vm/src/flake.rs (`fetch_and_unpack_archive_to_virtual_store`, `try_resolve_local_or_cached`)
\*   - crates/jix-cache/src/lib.rs (`EvalCache::lookup`, `EvalCache::commit`, `path_exists_with_virtual_store`)
\*
\* Promises:
\*   1. NoCorruptVisibleSource: `<cache_dir>/flake-sources/<hash>-source` is NEVER visible
\*      with corrupt or unverified bytes, even under concurrent fetches and truncated downloads.
\*   2. NoStaleL2OnEviction: An L2 cache lookup NEVER returns a cached result when the
\*      referenced store root has been evicted from both `/nix/store` and `<cache_dir>/flake-sources/`.
\*
\* Run verified fixed model:
\*   everystate tla/FlakeSourceCache.tla
\* Run broken mutation (rename before NAR verify, or L2 lookup ignores virtual store):
\*   everystate -config tla/FlakeSourceCacheBroken.cfg tla/FlakeSourceCache.tla

EXTENDS Naturals

CONSTANTS
    Procs,                    \* e.g. {p1, p2}
    VerifyBeforeRename,       \* TRUE = check NAR hash before atomic rename (flake.rs); FALSE = broken
    CheckVirtualStoreOnLookup \* TRUE = path_exists_with_virtual_store (jix-cache); FALSE = broken

VARIABLES
    \* Shared filesystem state
    nixStorePresent,          \* BOOLEAN: whether `/nix/store/<hash>-source` exists natively
    flakeCacheState,          \* "Absent" | "Valid" | "Corrupt"
    l2Committed,              \* BOOLEAN: whether L2 entry referencing `/nix/store/<hash>-source` exists
    \* Per-process fetcher state
    pState,                   \* [Procs -> {"Idle", "Downloaded", "Verified", "Mounted", "Failed"}]
    pPayloadValid,            \* [Procs -> BOOLEAN] whether this process's temp download is valid or corrupt
    \* Violation latches
    staleL2Hit                \* BOOLEAN: set TRUE if L2 lookup hits while source is absent everywhere

vars == <<nixStorePresent, flakeCacheState, l2Committed, pState, pPayloadValid, staleL2Hit>>

Init ==
    /\ nixStorePresent = FALSE
    /\ flakeCacheState = "Absent"
    /\ l2Committed = FALSE
    /\ pState = [p \in Procs |-> "Idle"]
    /\ pPayloadValid = [p \in Procs |-> TRUE]
    /\ staleL2Hit = FALSE

\* Fast Tier 1 hit: process finds already-committed `<cache_dir>/flake-sources/<hash>-source`.
MountCached(p) ==
    /\ pState[p] = "Idle"
    /\ flakeCacheState # "Absent"
    /\ pState' = [pState EXCEPT ![p] = "Mounted"]
    /\ UNCHANGED <<nixStorePresent, flakeCacheState, l2Committed, pPayloadValid, staleL2Hit>>

\* Process downloads tarball into private `.tmp-<pid>-<seq>` (may be valid or corrupt/truncated).
DownloadValid(p) ==
    /\ pState[p] = "Idle"
    /\ flakeCacheState = "Absent"
    /\ pState' = [pState EXCEPT ![p] = "Downloaded"]
    /\ pPayloadValid' = [pPayloadValid EXCEPT ![p] = TRUE]
    /\ UNCHANGED <<nixStorePresent, flakeCacheState, l2Committed, staleL2Hit>>

DownloadCorrupt(p) ==
    /\ pState[p] = "Idle"
    /\ flakeCacheState = "Absent"
    /\ pState' = [pState EXCEPT ![p] = "Downloaded"]
    /\ pPayloadValid' = [pPayloadValid EXCEPT ![p] = FALSE]
    /\ UNCHANGED <<nixStorePresent, flakeCacheState, l2Committed, staleL2Hit>>

\* Verify unpacked tree's SHA-256 NAR hash against `flake.lock`'s `locked.narHash`.
VerifyOk(p) ==
    /\ pState[p] = "Downloaded"
    /\ VerifyBeforeRename = TRUE
    /\ pPayloadValid[p] = TRUE
    /\ pState' = [pState EXCEPT ![p] = "Verified"]
    /\ UNCHANGED <<nixStorePresent, flakeCacheState, l2Committed, pPayloadValid, staleL2Hit>>

VerifyMismatch(p) ==
    /\ pState[p] = "Downloaded"
    /\ VerifyBeforeRename = TRUE
    /\ pPayloadValid[p] = FALSE
    /\ pState' = [pState EXCEPT ![p] = "Failed"]
    /\ UNCHANGED <<nixStorePresent, flakeCacheState, l2Committed, pPayloadValid, staleL2Hit>>

\* Atomic `std::fs::rename(unpacked_root, final_dir)`:
\* First writer wins; concurrent loser sees `final_dir.exists()` and mounts the winner's valid tree.
AtomicRenameCommit(p) ==
    /\ IF VerifyBeforeRename THEN pState[p] = "Verified" ELSE pState[p] = "Downloaded"
    /\ flakeCacheState' =
        IF flakeCacheState = "Absent"
        THEN (IF pPayloadValid[p] THEN "Valid" ELSE "Corrupt")
        ELSE flakeCacheState
    /\ pState' = [pState EXCEPT ![p] = "Mounted"]
    /\ UNCHANGED <<nixStorePresent, l2Committed, pPayloadValid, staleL2Hit>>

\* Process with mounted source finishes eval and atomically commits L2 cache entry.
CommitL2(p) ==
    /\ pState[p] = "Mounted"
    /\ l2Committed' = TRUE
    /\ pState' = [pState EXCEPT ![p] = "Idle"]
    /\ UNCHANGED <<nixStorePresent, flakeCacheState, pPayloadValid, staleL2Hit>>

\* External cache eviction (`rm -rf <cache_dir>/flake-sources/<hash>-source`).
EvictFlakeSource ==
    /\ flakeCacheState # "Absent"
    /\ flakeCacheState' = "Absent"
    /\ UNCHANGED <<nixStorePresent, l2Committed, pState, pPayloadValid, staleL2Hit>>

\* Warm `EvalCache::lookup`: checks `path_exists_with_virtual_store` when fixed, or skips check when broken.
LookupL2 ==
    /\ l2Committed = TRUE
    /\ LET sourceExists == nixStorePresent \/ (flakeCacheState # "Absent")
           hits == IF CheckVirtualStoreOnLookup THEN sourceExists ELSE TRUE
       IN staleL2Hit' = (hits /\ ~sourceExists)
    /\ UNCHANGED <<nixStorePresent, flakeCacheState, l2Committed, pState, pPayloadValid>>

\* Failed process resets to Idle (e.g. next invocation retries).
RetryAfterFail(p) ==
    /\ pState[p] = "Failed"
    /\ pState' = [pState EXCEPT ![p] = "Idle"]
    /\ UNCHANGED <<nixStorePresent, flakeCacheState, l2Committed, pPayloadValid, staleL2Hit>>

Next ==
    \/ \E p \in Procs :
        \/ MountCached(p)
        \/ DownloadValid(p)
        \/ DownloadCorrupt(p)
        \/ VerifyOk(p)
        \/ VerifyMismatch(p)
        \/ AtomicRenameCommit(p)
        \/ CommitL2(p)
        \/ RetryAfterFail(p)
    \/ EvictFlakeSource
    \/ LookupL2

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ nixStorePresent \in BOOLEAN
    /\ flakeCacheState \in {"Absent", "Valid", "Corrupt"}
    /\ l2Committed \in BOOLEAN
    /\ pState \in [Procs -> {"Idle", "Downloaded", "Verified", "Mounted", "Failed"}]
    /\ pPayloadValid \in [Procs -> BOOLEAN]
    /\ staleL2Hit \in BOOLEAN

\* Core Safety Promise 1: Corrupt/unverified sources NEVER appear at `flake-sources/<hash>-source`.
NoCorruptVisibleSource == flakeCacheState # "Corrupt"

\* Core Safety Promise 2: L2 lookup NEVER returns a hit when the source root is gone everywhere.
NoStaleL2OnEviction == staleL2Hit = FALSE

=============================================================================
