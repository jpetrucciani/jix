--------------------------- MODULE BuildProgress ---------------------------
\* Formal TLA+ specification of `BuildProgressRenderer` (`nix-daemon` STDERR activity state machine).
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
\*   4. CleanAfterFinish: After `on_finish(is_error)`, `activeBuilds` and `activeFetches` are
\*      empty and `renderedLines == 0` (even on fatal build errors).
\*
\* Run verified fixed model:
\*   everystate tla/BuildProgress.tla
\* Run pre-fix v0.2.3 bug model (catches failed-build counting & stale active tasks on error):
\*   everystate -config tla/BuildProgressBroken.cfg tla/BuildProgress.tla

EXTENDS Naturals, FiniteSets

CONSTANTS
    Builds,                 \* e.g. {b1, b2}
    CheckFailedOnStop,      \* TRUE = check builds_progress.failed > seen_build_failed; FALSE = v0.2.3 bug
    SubtractFailedInLeft,   \* TRUE = left = total - (done + failed); FALSE = v0.2.3 bug
    ClearActiveOnFinish     \* TRUE = clear active & file_transfers on finish; FALSE = v0.2.3 bug

VARIABLES
    \* Daemon ground truth
    daemonRunning,          \* SUBSET Builds
    daemonSucceeded,        \* SUBSET Builds
    daemonFailed,           \* SUBSET Builds
    subActive,              \* BOOLEAN: whether an ACT_SUBSTITUTE is currently active
    \* Renderer state (`BuildProgressRenderer`)
    activeBuilds,           \* SUBSET Builds
    activeFetches,          \* 0..2 (count of active fetch rows; >1 means duplicate copy row)
    builtCount,             \* 0..Cardinality(Builds)
    seenFailed,             \* 0..Cardinality(Builds)
    progDone,               \* 0..Cardinality(Builds)
    progExpected,           \* 0..Cardinality(Builds)
    progFailed,             \* 0..Cardinality(Builds)
    renderedLines,          \* 0..1 (0 = cleared, 1 = dashboard drawn)
    finished                \* BOOLEAN

vars == <<daemonRunning, daemonSucceeded, daemonFailed, subActive,
          activeBuilds, activeFetches, builtCount, seenFailed,
          progDone, progExpected, progFailed, renderedLines, finished>>

N == Cardinality(Builds)
Max(a, b) == IF a >= b THEN a ELSE b
SatSub(a, b) == IF a >= b THEN a - b ELSE 0

Init ==
    /\ daemonRunning = {}
    /\ daemonSucceeded = {}
    /\ daemonFailed = {}
    /\ subActive = FALSE
    /\ activeBuilds = {}
    /\ activeFetches = 0
    /\ builtCount = 0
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
    /\ renderedLines' = 1
    /\ UNCHANGED <<daemonSucceeded, daemonFailed, subActive, activeFetches,
                   builtCount, seenFailed, progDone, progExpected, progFailed, finished>>

\* Daemon finishes `b` successfully (`RES_PROGRESS(done+1)` then `STDERR_STOP_ACTIVITY(b)`).
FinishBuildOk(b) ==
    /\ ~finished
    /\ b \in daemonRunning
    /\ daemonRunning' = daemonRunning \ {b}
    /\ daemonSucceeded' = daemonSucceeded \cup {b}
    /\ progDone' = Cardinality(daemonSucceeded) + 1
    /\ activeBuilds' = activeBuilds \ {b}
    /\ builtCount' = builtCount + 1
    /\ renderedLines' = IF activeBuilds' = {} /\ activeFetches = 0 THEN 0 ELSE 1
    /\ UNCHANGED <<daemonFailed, subActive, activeFetches, seenFailed,
                   progExpected, progFailed, finished>>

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
    /\ renderedLines' = IF activeBuilds' = {} /\ activeFetches = 0 THEN 0 ELSE 1
    /\ UNCHANGED <<daemonSucceeded, subActive, activeFetches, progDone, progExpected, finished>>

\* Daemon starts `ACT_SUBSTITUTE`.
StartSubstitute ==
    /\ ~finished
    /\ ~subActive
    /\ subActive' = TRUE
    /\ activeFetches' = activeFetches + 1
    /\ renderedLines' = 1
    /\ UNCHANGED <<daemonRunning, daemonSucceeded, daemonFailed, activeBuilds,
                   builtCount, seenFailed, progDone, progExpected, progFailed, finished>>

\* Daemon starts nested `ACT_COPY_PATH` with parent = active `ACT_SUBSTITUTE`:
\* deduplicated by `on_start_activity` (`daemon.rs:1276`).
StartNestedCopyPath ==
    /\ ~finished
    /\ subActive
    /\ UNCHANGED vars

StopSubstitute ==
    /\ ~finished
    /\ subActive
    /\ subActive' = FALSE
    /\ activeFetches' = SatSub(activeFetches, 1)
    /\ renderedLines' = IF activeBuilds = {} /\ activeFetches' = 0 THEN 0 ELSE 1
    /\ UNCHANGED <<daemonRunning, daemonSucceeded, daemonFailed, activeBuilds,
                   builtCount, seenFailed, progDone, progExpected, progFailed, finished>>

\* Build finishes cleanly once all builds have concluded (succeeded or failed).
FinishOk ==
    /\ ~finished
    /\ daemonRunning = {}
    /\ ~subActive
    /\ Cardinality(daemonSucceeded) + Cardinality(daemonFailed) = N
    /\ finished' = TRUE
    /\ renderedLines' = 0
    /\ activeBuilds' = IF ClearActiveOnFinish THEN {} ELSE activeBuilds
    /\ activeFetches' = IF ClearActiveOnFinish THEN 0 ELSE activeFetches
    /\ UNCHANGED <<daemonRunning, daemonSucceeded, daemonFailed, subActive,
                   builtCount, seenFailed, progDone, progExpected, progFailed>>

\* Fatal daemon error aborts while tasks may still be in `activeBuilds` / `activeFetches`!
FinishError ==
    /\ ~finished
    /\ (activeBuilds # {} \/ activeFetches > 0)
    /\ finished' = TRUE
    /\ renderedLines' = 0
    /\ activeBuilds' = IF ClearActiveOnFinish THEN {} ELSE activeBuilds
    /\ activeFetches' = IF ClearActiveOnFinish THEN 0 ELSE activeFetches
    /\ UNCHANGED <<daemonRunning, daemonSucceeded, daemonFailed, subActive,
                   builtCount, seenFailed, progDone, progExpected, progFailed>>

DoneStutter ==
    /\ finished
    /\ UNCHANGED vars

Next ==
    \/ \E b \in Builds : StartBuild(b) \/ FinishBuildOk(b) \/ FinishBuildFail(b)
    \/ StartSubstitute \/ StartNestedCopyPath \/ StopSubstitute
    \/ FinishOk \/ FinishError
    \/ DoneStutter

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ daemonRunning \subseteq Builds
    /\ daemonSucceeded \subseteq Builds
    /\ daemonFailed \subseteq Builds
    /\ subActive \in BOOLEAN
    /\ activeBuilds \subseteq Builds
    /\ activeFetches \in 0..2
    /\ builtCount \in 0..N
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

CleanAfterFinish ==
    finished => (activeBuilds = {} /\ activeFetches = 0 /\ renderedLines = 0)

=============================================================================
