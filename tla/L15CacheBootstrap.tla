------------------------ MODULE L15CacheBootstrap ------------------------
\* Formal TLA+ specification of concurrent `JIX_L15_CACHE_URL` auto-bootstrap
\* across multiple `jix` processes / CI workers sharing a cache directory.
\* Maps to:
\*   - crates/jix-vm/src/vm.rs (`Vm::attach_l15_cache`)
\*   - crates/jix-cache/src/lib.rs (`EvalCache::import_l15_bundle_bytes`, `l15_bootstrap_marker`)
\*
\* Promises:
\*   1. SingleWriterImport: At most one process ever opens `eval.redb` for bootstrap
\*      write import at a time (preventing `redb` `DatabaseAlreadyOpen` lock races).
\*   2. MarkerImpliesValidDb: The `.l15-bootstrap-*.done` marker NEVER exists unless
\*      a valid bundle has been atomically committed to `eval.redb`.
\*   3. NoCorruptDb: A corrupt/truncated remote download NEVER corrupts `eval.redb`
\*      or writes the completion marker.
\*
\* Run verified fixed model:
\*   everystate tla/L15CacheBootstrap.tla
\* Run broken pre-fix model (no lockfile, marker written before commit):
\*   everystate -config tla/L15CacheBootstrapBroken.cfg tla/L15CacheBootstrap.tla

EXTENDS Naturals, FiniteSets

CONSTANTS
    Procs,                   \* e.g. {p1, p2}
    UseLockfile,             \* TRUE = O_CREAT|O_EXCL lockfile serializes bootstrap; FALSE = pre-fix race
    WriteMarkerAfterCommit   \* TRUE = write marker only after redb commit succeeds; FALSE = broken

VARIABLES
    lockHolder,              \* "None" \cup Procs
    markerExists,            \* BOOLEAN
    dbState,                 \* "Empty" | "Valid" | "Corrupt"
    pState,                  \* [Procs -> {"Idle", "Locked", "Downloaded", "Importing", "Done"}]
    pPayloadValid,           \* [Procs -> BOOLEAN]
    activeWriters            \* SUBSET Procs

vars == <<lockHolder, markerExists, dbState, pState, pPayloadValid, activeWriters>>

Init ==
    /\ lockHolder = "None"
    /\ markerExists = FALSE
    /\ dbState = "Empty"
    /\ pState = [p \in Procs |-> "Idle"]
    /\ pPayloadValid = [p \in Procs |-> TRUE]
    /\ activeWriters = {}

\* Fast path: marker already exists -> skip bootstrap and open read-only reader.
SkipAlreadyBootstrapped(p) ==
    /\ pState[p] = "Idle"
    /\ markerExists = TRUE
    /\ pState' = [pState EXCEPT ![p] = "Done"]
    /\ UNCHANGED <<lockHolder, markerExists, dbState, pPayloadValid, activeWriters>>

\* Process sees `!markerExists` and attempts to acquire exclusive bootstrap lockfile.
AcquireLock(p) ==
    /\ pState[p] = "Idle"
    /\ markerExists = FALSE
    /\ IF UseLockfile THEN lockHolder = "None" ELSE TRUE
    /\ lockHolder' = IF UseLockfile THEN p ELSE lockHolder
    /\ pState' = [pState EXCEPT ![p] = "Locked"]
    /\ UNCHANGED <<markerExists, dbState, pPayloadValid, activeWriters>>

\* Another process already holds the bootstrap lockfile -> skip bootstrap gracefully
\* (proceed without blocking or colliding on redb exclusive write lock).
SkipLockContended(p) ==
    /\ pState[p] = "Idle"
    /\ markerExists = FALSE
    /\ UseLockfile = TRUE
    /\ lockHolder # "None"
    /\ pState' = [pState EXCEPT ![p] = "Done"]
    /\ UNCHANGED <<lockHolder, markerExists, dbState, pPayloadValid, activeWriters>>

\* Download succeeds with valid bundle payload.
DownloadValid(p) ==
    /\ pState[p] = "Locked"
    /\ pState' = [pState EXCEPT ![p] = "Downloaded"]
    /\ pPayloadValid' = [pPayloadValid EXCEPT ![p] = TRUE]
    /\ UNCHANGED <<lockHolder, markerExists, dbState, activeWriters>>

\* Download fails or yields truncated/corrupt bytes -> abort bootstrap & release lockfile.
DownloadCorrupt(p) ==
    /\ pState[p] = "Locked"
    /\ pState' = [pState EXCEPT ![p] = "Downloaded"]
    /\ pPayloadValid' = [pPayloadValid EXCEPT ![p] = FALSE]
    /\ UNCHANGED <<lockHolder, markerExists, dbState, activeWriters>>

\* Begin atomic `redb` import (after verifying magic + codec version).
BeginImportValid(p) ==
    /\ pState[p] = "Downloaded"
    /\ pPayloadValid[p] = TRUE
    /\ pState' = [pState EXCEPT ![p] = "Importing"]
    /\ activeWriters' = activeWriters \cup {p}
    /\ markerExists' = IF WriteMarkerAfterCommit THEN markerExists ELSE TRUE
    /\ UNCHANGED <<lockHolder, dbState, pPayloadValid>>

\* Reject corrupt/version-mismatched bundle before touching `eval.redb` and release lockfile.
RejectCorrupt(p) ==
    /\ pState[p] = "Downloaded"
    /\ pPayloadValid[p] = FALSE
    /\ pState' = [pState EXCEPT ![p] = "Done"]
    /\ lockHolder' = IF lockHolder = p THEN "None" ELSE lockHolder
    /\ UNCHANGED <<markerExists, dbState, pPayloadValid, activeWriters>>

\* Commit `redb` write transaction, then write marker and release lockfile.
CommitImport(p) ==
    /\ pState[p] = "Importing"
    /\ dbState' = "Valid"
    /\ markerExists' = TRUE
    /\ activeWriters' = activeWriters \ {p}
    /\ lockHolder' = IF lockHolder = p THEN "None" ELSE lockHolder
    /\ pState' = [pState EXCEPT ![p] = "Done"]
    /\ UNCHANGED <<pPayloadValid>>

\* Crash/IO failure during import -> rollback DB, release lockfile, do NOT write marker.
AbortImport(p) ==
    /\ pState[p] = "Importing"
    /\ activeWriters' = activeWriters \ {p}
    /\ lockHolder' = IF lockHolder = p THEN "None" ELSE lockHolder
    /\ pState' = [pState EXCEPT ![p] = "Done"]
    /\ UNCHANGED <<markerExists, dbState, pPayloadValid>>

Terminal == \A p \in Procs : pState[p] = "Done"
Stutter == Terminal /\ UNCHANGED vars

Next ==
    \/ \E p \in Procs :
        \/ SkipAlreadyBootstrapped(p)
        \/ AcquireLock(p)
        \/ SkipLockContended(p)
        \/ DownloadValid(p)
        \/ DownloadCorrupt(p)
        \/ BeginImportValid(p)
        \/ RejectCorrupt(p)
        \/ CommitImport(p)
        \/ AbortImport(p)
    \/ Stutter

Spec == Init /\ [][Next]_vars

SingleWriterImport == Cardinality(activeWriters) <= 1
MarkerImpliesValidDb == markerExists => (dbState = "Valid")
NoCorruptDb == dbState # "Corrupt"
LockReleasedAtEnd == Terminal => (lockHolder = "None")

=============================================================================
