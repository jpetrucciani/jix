--------------------------- MODULE PushProgress ---------------------------
\* Formal TLA+ specification of `PushProgressTracker` concurrent upload state machine.
\* Maps to: crates/jix-cli/src/push.rs (`PushProgressTracker`, `ActiveUploadGuard`,
\*          `on_path_cached`, `on_path_uploading`, `on_path_uploaded`, `on_path_failed`, `on_finish`).
\*
\* Promises:
\*   1. ActiveClearedOnExit: Once a path finishes (uploaded OR failed), it NEVER remains
\*      in `active` (preventing stuck ghost uploads in the TTY bar when a worker errors).
\*   2. AccountingSound: `checked = cached + uploaded + failed` and `checked <= Cardinality(Paths)`.
\*   3. CleanAfterFinish: After `on_finish(is_error)`, `active` is empty and `ttyDrawn = FALSE`.
\*
\* Run verified fixed model:
\*   everystate tla/PushProgress.tla
\* Run broken pre-fix model (failed upload leaves path in `active`):
\*   everystate -config tla/PushProgressBroken.cfg tla/PushProgress.tla

EXTENDS Naturals, FiniteSets

CONSTANTS
    Paths,            \* e.g. {p1, p2}
    ClearActiveOnFail \* TRUE = ActiveUploadGuard / on_path_failed; FALSE = pre-fix leak

VARIABLES
    pState,           \* [Paths -> {"Pending", "Uploading", "Cached", "Uploaded", "Failed"}]
    active,           \* SUBSET Paths
    checked,          \* 0..Cardinality(Paths)
    cached,           \* 0..Cardinality(Paths)
    uploaded,         \* 0..Cardinality(Paths)
    failed,           \* 0..Cardinality(Paths)
    ttyDrawn,         \* BOOLEAN
    finished          \* BOOLEAN

vars == <<pState, active, checked, cached, uploaded, failed, ttyDrawn, finished>>

N == Cardinality(Paths)

Init ==
    /\ pState = [p \in Paths |-> "Pending"]
    /\ active = {}
    /\ checked = 0
    /\ cached = 0
    /\ uploaded = 0
    /\ failed = 0
    /\ ttyDrawn = TRUE
    /\ finished = FALSE

PathCached(p) ==
    /\ ~finished
    /\ pState[p] = "Pending"
    /\ pState' = [pState EXCEPT ![p] = "Cached"]
    /\ checked' = checked + 1
    /\ cached' = cached + 1
    /\ ttyDrawn' = TRUE
    /\ UNCHANGED <<active, uploaded, failed, finished>>

StartUpload(p) ==
    /\ ~finished
    /\ pState[p] = "Pending"
    /\ pState' = [pState EXCEPT ![p] = "Uploading"]
    /\ active' = active \cup {p}
    /\ ttyDrawn' = TRUE
    /\ UNCHANGED <<checked, cached, uploaded, failed, finished>>

FinishUploadOk(p) ==
    /\ ~finished
    /\ pState[p] = "Uploading"
    /\ pState' = [pState EXCEPT ![p] = "Uploaded"]
    /\ active' = active \ {p}
    /\ checked' = checked + 1
    /\ uploaded' = uploaded + 1
    /\ ttyDrawn' = TRUE
    /\ UNCHANGED <<cached, failed, finished>>

FinishUploadFail(p) ==
    /\ ~finished
    /\ pState[p] = "Uploading"
    /\ pState' = [pState EXCEPT ![p] = "Failed"]
    /\ active' = IF ClearActiveOnFail THEN (active \ {p}) ELSE active
    /\ checked' = IF ClearActiveOnFail THEN checked + 1 ELSE checked
    /\ failed' = IF ClearActiveOnFail THEN failed + 1 ELSE failed
    /\ ttyDrawn' = TRUE
    /\ UNCHANGED <<cached, uploaded, finished>>

FinishAll ==
    /\ ~finished
    /\ \A p \in Paths : pState[p] \in {"Cached", "Uploaded", "Failed"}
    /\ finished' = TRUE
    /\ active' = IF ClearActiveOnFail THEN {} ELSE active
    /\ ttyDrawn' = FALSE
    /\ UNCHANGED <<pState, checked, cached, uploaded, failed>>

Stutter == finished /\ UNCHANGED vars

Next ==
    \/ \E p \in Paths :
        \/ PathCached(p)
        \/ StartUpload(p)
        \/ FinishUploadOk(p)
        \/ FinishUploadFail(p)
    \/ FinishAll
    \/ Stutter

Spec == Init /\ [][Next]_vars

ActiveClearedOnExit ==
    \A p \in Paths : (pState[p] \in {"Cached", "Uploaded", "Failed"}) => (p \notin active)

AccountingSound ==
    /\ checked = cached + uploaded + failed
    /\ checked <= N

CleanAfterFinish ==
    finished => (active = {} /\ ~ttyDrawn)

=============================================================================
