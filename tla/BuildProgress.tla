--------------------------- MODULE BuildProgress ---------------------------
\* Formal TLA+ specification of `BuildProgressRenderer` (`nix-daemon` STDERR activity state machine,
\* including v0.3.9 `BuildProgressMode` per-substituter stats and `track_only` teardown).
\* Maps to: crates/jix-vm/src/daemon.rs (`BuildProgressRenderer::on_start_activity`,
\*          `on_stop_activity`, `on_result`, `on_finish`, `progress_totals`).
\*
\* Promises:
\*   1. NoDuplicateCopyRow: Nested `ACT_COPY_PATH` under an active `ACT_SUBSTITUTE` never
\*      adds a duplicate active row or double-counts fetches.
\*   2. FailedNeverCountedBuilt: A failed build under `--keep-going` NEVER increments
\*      `builtCount` (so failed derivations are never printed as `✓ built` or counted as succeeded).
\*   3. ProgressBoundsSound: Displayed `builtDone + builtFailed <= builtTotal`, and when all
\*      expected builds conclude (succeeded + failed = total), `left == 0`.
\*   4. SubstituterStatsSound: `subPaths <= fetchedCount` and `subBytes <= completedBytes`
\*      (failed substitutes never inflate `subPaths`, and transfer bytes never exceed totals).
\*   5. CleanAfterFinish: After `on_finish(is_error)` (in BOTH normal and `track_only` modes!),
\*      `activeBuilds`, `activeFetches`, `transferOrigins`, and `renderedLines` are all empty/zero.
\*
\* Run verified fixed model:
\*   everystate tla/BuildProgress.tla
\* Run pre-fix bug model (catches failed-build counting, stale active tasks, & track_only leak):
\*   everystate -config tla/BuildProgressBroken.cfg tla/BuildProgress.tla

EXTENDS Naturals, FiniteSets

CONSTANTS
    Builds,                     \* e.g. {b1, b2}
    CheckFailedOnStop,          \* TRUE = check builds_progress.failed > seen_build_failed; FALSE = v0.2.3 bug
    SubtractFailedInLeft,       \* TRUE = left = total - (done + failed); FALSE = v0.2.3 bug
    ClearActiveOnFinish,        \* TRUE = clear active & file_transfers on finish; FALSE = v0.2.3 bug
    ClearTrackOnlyOnFinish      \* TRUE = on_finish clears state even when !enabled && track_only; FALSE = v0.3.9 bug

VARIABLES
    \* Daemon ground truth
    daemonRunning,              \* SUBSET Builds
    daemonSucceeded,            \* SUBSET Builds
    daemonFailed,               \* SUBSET Builds
    subActive,                  \* BOOLEAN: whether an ACT_SUBSTITUTE is currently active
    transferActive,             \* BOOLEAN: whether a non-narinfo ACT_FILE_TRANSFER is active
    trackOnly,                  \* BOOLEAN: whether renderer is in `track_only && !enabled` mode (`jix fleet`)
    \* Renderer state (`BuildProgressRenderer`)
    activeBuilds,               \* SUBSET Builds
    activeFetches,              \* 0..2 (count of active fetch rows; >1 means duplicate copy row)
    transferOrigins,            \* 0..1 (entries in `file_transfer_origins`)
    builtCount,                 \* 0..Cardinality(Builds)
    fetchedCount,               \* 0..2
    subPaths,                   \* 0..2 (`substituter_stats` total paths)
    completedBytes,             \* 0..2 (`completed_download_bytes` units)
    subBytes,                   \* 0..2 (`substituter_stats` total bytes units)
    seenFailed,                 \* 0..Cardinality(Builds)
    progDone,                   \* 0..Cardinality(Builds)
    progExpected,               \* 0..Cardinality(Builds)
    progFailed,                 \* 0..Cardinality(Builds)
    renderedLines,              \* 0..1 (0 = cleared, 1 = dashboard drawn)
    finished                    \* BOOLEAN

vars == <<daemonRunning, daemonSucceeded, daemonFailed, subActive, transferActive, trackOnly,
          activeBuilds, activeFetches, transferOrigins, builtCount, fetchedCount, subPaths,
          completedBytes, subBytes, seenFailed, progDone, progExpected, progFailed,
          renderedLines, finished>>

N == Cardinality(Builds)
Max(a, b) == IF a >= b THEN a ELSE b
SatSub(a, b) == IF a >= b THEN a - b ELSE 0

Init ==
    /\ daemonRunning = {}
    /\ daemonSucceeded = {}
    /\ daemonFailed = {}
    /\ subActive = FALSE
    /\ transferActive = FALSE
    /\ trackOnly \in BOOLEAN
    /\ activeBuilds = {}
    /\ activeFetches = 0
    /\ transferOrigins = 0
    /\ builtCount = 0
    /\ fetchedCount = 0
    /\ subPaths = 0
    /\ completedBytes = 0
    /\ subBytes = 0
    /\ seenFailed = 0
    /\ progDone = 0
    /\ progExpected = N
    /\ progFailed = 0
    /\ renderedLines = 0
    /\ finished = FALSE

\* Daemon starts `ACT_BUILD` for build `b`.
StartBuild(b) ==
    /\ ~finished
    /\ b \notin (daemonRunning \cup daemonSucceeded \cup daemonFailed)
    /\ daemonRunning' = daemonRunning \cup {b}
    /\ activeBuilds' = activeBuilds \cup {b}
    /\ renderedLines' = IF trackOnly THEN 0 ELSE 1
    /\ UNCHANGED <<daemonSucceeded, daemonFailed, subActive, transferActive, trackOnly,
                   activeFetches, transferOrigins, builtCount, fetchedCount, subPaths,
                   completedBytes, subBytes, seenFailed, progDone, progExpected, progFailed, finished>>

\* Daemon finishes `b` successfully (`RES_PROGRESS(done+1)` then `STDERR_STOP_ACTIVITY(b)`).
FinishBuildOk(b) ==
    /\ ~finished
    /\ b \in daemonRunning
    /\ daemonRunning' = daemonRunning \ {b}
    /\ daemonSucceeded' = daemonSucceeded \cup {b}
    /\ progDone' = Cardinality(daemonSucceeded) + 1
    /\ activeBuilds' = activeBuilds \ {b}
    /\ builtCount' = builtCount + 1
    /\ renderedLines' = IF trackOnly \/ (activeBuilds' = {} /\ activeFetches = 0) THEN 0 ELSE 1
    /\ UNCHANGED <<daemonFailed, subActive, transferActive, trackOnly, activeFetches,
                   transferOrigins, fetchedCount, subPaths, completedBytes, subBytes,
                   seenFailed, progExpected, progFailed, finished>>

\* Daemon fails `b` (under `--keep-going`): `RES_PROGRESS(done, expected, running, failed+1)`
\* followed by `STDERR_STOP_ACTIVITY(b)`.
FinishBuildFail(b) ==
    /\ ~finished
    /\ b \in daemonRunning
    /\ daemonRunning' = daemonRunning \ {b}
    /\ daemonFailed' = daemonFailed \cup {b}
    /\ progFailed' = Cardinality(daemonFailed) + 1
    /\ activeBuilds' = activeBuilds \ {b}
    /\ IF CheckFailedOnStop /\ (Cardinality(daemonFailed) + 1 > seenFailed)
       THEN /\ seenFailed' = seenFailed + 1
            /\ UNCHANGED builtCount
       ELSE /\ builtCount' = builtCount + 1
            /\ UNCHANGED seenFailed
    /\ renderedLines' = IF trackOnly \/ (activeBuilds' = {} /\ activeFetches = 0) THEN 0 ELSE 1
    /\ UNCHANGED <<daemonSucceeded, subActive, transferActive, trackOnly, activeFetches,
                   transferOrigins, fetchedCount, subPaths, completedBytes, subBytes,
                   progDone, progExpected, finished>>

\* Daemon starts `ACT_SUBSTITUTE`.
StartSubstitute ==
    /\ ~finished
    /\ ~subActive
    /\ fetchedCount < 2
    /\ subActive' = TRUE
    /\ activeFetches' = activeFetches + 1
    /\ renderedLines' = IF trackOnly THEN 0 ELSE 1
    /\ UNCHANGED <<daemonRunning, daemonSucceeded, daemonFailed, transferActive, trackOnly,
                   activeBuilds, transferOrigins, builtCount, fetchedCount, subPaths,
                   completedBytes, subBytes, seenFailed, progDone, progExpected, progFailed, finished>>

\* Daemon starts nested `ACT_COPY_PATH` with parent = active `ACT_SUBSTITUTE`:
\* deduplicated by `on_start_activity`.
StartNestedCopyPath ==
    /\ ~finished
    /\ subActive
    /\ UNCHANGED vars

\* Daemon starts a NAR `ACT_FILE_TRANSFER` under an active substitute.
StartFileTransfer ==
    /\ ~finished
    /\ subActive
    /\ ~transferActive
    /\ completedBytes < 2
    /\ transferActive' = TRUE
    /\ transferOrigins' = 1
    /\ UNCHANGED <<daemonRunning, daemonSucceeded, daemonFailed, subActive, trackOnly,
                   activeBuilds, activeFetches, builtCount, fetchedCount, subPaths,
                   completedBytes, subBytes, seenFailed, progDone, progExpected, progFailed,
                   renderedLines, finished>>

\* Daemon finishes `ACT_FILE_TRANSFER` (`on_stop_activity` credits bytes + clears origin).
StopFileTransfer ==
    /\ ~finished
    /\ transferActive
    /\ transferActive' = FALSE
    /\ transferOrigins' = 0
    /\ completedBytes' = completedBytes + 1
    /\ subBytes' = subBytes + 1
    /\ UNCHANGED <<daemonRunning, daemonSucceeded, daemonFailed, subActive, trackOnly,
                   activeBuilds, activeFetches, builtCount, fetchedCount, subPaths,
                   seenFailed, progDone, progExpected, progFailed, renderedLines, finished>>

\* Substitute finishes cleanly (increments `fetchedCount` and `subPaths`).
StopSubstituteOk ==
    /\ ~finished
    /\ subActive
    /\ ~transferActive
    /\ subActive' = FALSE
    /\ activeFetches' = SatSub(activeFetches, 1)
    /\ fetchedCount' = fetchedCount + 1
    /\ subPaths' = subPaths + 1
    /\ renderedLines' = IF trackOnly \/ (activeBuilds = {} /\ activeFetches' = 0) THEN 0 ELSE 1
    /\ UNCHANGED <<daemonRunning, daemonSucceeded, daemonFailed, transferActive, trackOnly,
                   activeBuilds, transferOrigins, builtCount, completedBytes, subBytes,
                   seenFailed, progDone, progExpected, progFailed, finished>>

\* Substitute fails (does NOT increment `fetchedCount` or `subPaths`).
StopSubstituteFail ==
    /\ ~finished
    /\ subActive
    /\ ~transferActive
    /\ subActive' = FALSE
    /\ activeFetches' = SatSub(activeFetches, 1)
    /\ renderedLines' = IF trackOnly \/ (activeBuilds = {} /\ activeFetches' = 0) THEN 0 ELSE 1
    /\ UNCHANGED <<daemonRunning, daemonSucceeded, daemonFailed, transferActive, trackOnly,
                   activeBuilds, transferOrigins, builtCount, fetchedCount, subPaths,
                   completedBytes, subBytes, seenFailed, progDone, progExpected, progFailed, finished>>

\* Build finishes cleanly once all builds have concluded (succeeded or failed).
FinishOk ==
    /\ ~finished
    /\ daemonRunning = {}
    /\ ~subActive
    /\ ~transferActive
    /\ Cardinality(daemonSucceeded) + Cardinality(daemonFailed) = N
    /\ finished' = TRUE
    /\ renderedLines' = 0
    /\ LET shouldClear == ClearActiveOnFinish /\ (~trackOnly \/ ClearTrackOnlyOnFinish)
       IN /\ activeBuilds' = IF shouldClear THEN {} ELSE activeBuilds
          /\ activeFetches' = IF shouldClear THEN 0 ELSE activeFetches
          /\ transferOrigins' = IF shouldClear THEN 0 ELSE transferOrigins
    /\ UNCHANGED <<daemonRunning, daemonSucceeded, daemonFailed, subActive, transferActive,
                   trackOnly, builtCount, fetchedCount, subPaths, completedBytes, subBytes,
                   seenFailed, progDone, progExpected, progFailed>>

\* Fatal daemon error aborts while tasks or file transfers may still be active!
FinishError ==
    /\ ~finished
    /\ (activeBuilds # {} \/ activeFetches > 0 \/ transferOrigins > 0)
    /\ finished' = TRUE
    /\ renderedLines' = 0
    /\ LET shouldClear == ClearActiveOnFinish /\ (~trackOnly \/ ClearTrackOnlyOnFinish)
       IN /\ activeBuilds' = IF shouldClear THEN {} ELSE activeBuilds
          /\ activeFetches' = IF shouldClear THEN 0 ELSE activeFetches
          /\ transferOrigins' = IF shouldClear THEN 0 ELSE transferOrigins
    /\ UNCHANGED <<daemonRunning, daemonSucceeded, daemonFailed, subActive, transferActive,
                   trackOnly, builtCount, fetchedCount, subPaths, completedBytes, subBytes,
                   seenFailed, progDone, progExpected, progFailed>>

DoneStutter ==
    /\ finished
    /\ UNCHANGED vars

Next ==
    \/ \E b \in Builds : StartBuild(b) \/ FinishBuildOk(b) \/ FinishBuildFail(b)
    \/ StartSubstitute \/ StartNestedCopyPath \/ StartFileTransfer \/ StopFileTransfer
    \/ StopSubstituteOk \/ StopSubstituteFail
    \/ FinishOk \/ FinishError
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ daemonRunning \subseteq Builds
    /\ daemonSucceeded \subseteq Builds
    /\ daemonFailed \subseteq Builds
    /\ subActive \in BOOLEAN
    /\ transferActive \in BOOLEAN
    /\ trackOnly \in BOOLEAN
    /\ activeBuilds \subseteq Builds
    /\ activeFetches \in 0..2
    /\ transferOrigins \in 0..1
    /\ builtCount \in 0..N
    /\ fetchedCount \in 0..2
    /\ subPaths \in 0..2
    /\ completedBytes \in 0..2
    /\ subBytes \in 0..2
    /\ seenFailed \in 0..N
    /\ progDone \in 0..N
    /\ progExpected \in 0..N
    /\ progFailed \in 0..N
    /\ renderedLines \in 0..1
    /\ finished \in BOOLEAN

BuiltDoneDisplay == Max(progDone, builtCount)
BuiltLeftDisplay ==
    IF SubtractFailedInLeft
    THEN SatSub(progExpected, BuiltDoneDisplay + progFailed)
    ELSE SatSub(progExpected, BuiltDoneDisplay)

NoDuplicateCopyRow == activeFetches <= 1

FailedNeverCountedBuilt == builtCount <= Cardinality(daemonSucceeded)

ProgressBoundsSound ==
    /\ BuiltDoneDisplay + progFailed <= progExpected
    /\ (Cardinality(daemonSucceeded) + Cardinality(daemonFailed) = N) => (BuiltLeftDisplay = 0)

SubstituterStatsSound ==
    /\ subPaths <= fetchedCount
    /\ subBytes <= completedBytes

CleanAfterFinish ==
    finished =>
        /\ activeBuilds = {}
        /\ activeFetches = 0
        /\ transferOrigins = 0
        /\ renderedLines = 0

=============================================================================
