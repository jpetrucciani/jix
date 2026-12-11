--------------------------- MODULE LspDiagnostics ---------------------------
\* Formal TLA+ specification of the `jix lsp` 3-thread diagnostics & close pipeline.
\* Maps to: crates/jix-cli/src/lsp.rs (`run_lsp` stdin reader thread, debounced
\*          diagnostics worker thread, and main `didOpen`/`didChange`/`didClose` loop).
\*
\* Promises:
\*   1. NoStaleDiagnosticsAfterClose: Once `didClose` publishes empty diagnostics (`[]`)
\*      for a URI, no stale in-flight background evaluation for an earlier version of that
\*      URI ever publishes non-empty diagnostics afterward.
\*   2. NoStaleVersionOverwrite: For any open URI, published diagnostic versions never
\*      regress backward.
\*   3. EveryOpenFileEventuallyGetsLatestDiag (liveness): Every open file that receives
\*      edits eventually gets diagnostics published for its latest version — even when
\*      two different files are edited within the same 200ms debounce window!
\*
\* Run verified fixed model:
\*   everystate -workers auto tla/LspDiagnostics.tla
\* Run pre-fix bug model (catches multi-URI drop & post-didClose stale publish!):
\*   everystate -config tla/LspDiagnosticsBroken.cfg tla/LspDiagnostics.tla

EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS
    Uris,                           \* e.g. {f1, f2}
    MaxEdits,                       \* e.g. 2 (total edits across all URIs)
    CoalescePerUri,                 \* TRUE = per-URI BTreeMap coalescing; FALSE = single-slot `job = newer` bug
    AtomicVersionCheckUnderWriter   \* TRUE = re-check doc_versions while holding writer lock; FALSE = TOCTOU bug

VARIABLES
    \* Shared `doc_versions` map (incremented immediately by stdin reader on didChange/didClose)
    docVer,                         \* [Uris -> 0..MaxEdits+2]
    isOpen,                         \* [Uris -> BOOLEAN] (main loop open state)
    editsLeft,                      \* 0..MaxEdits
    \* Channel `diag_rx` (bounded sequence of `[uri |-> u, ver |-> v]`)
    diagQueue,
    \* Debounce worker local state
    workerState,                    \* "Idle" | "Computing" | "CheckedVer"
    workerBatch,                    \* [Uris -> 0..MaxEdits+2] (0 = not in batch)
    workerCurUri,                   \* Uris \cup {"None"}
    workerCurVer,                   \* 0..MaxEdits+2
    \* Client-visible published diagnostics state
    publishedVer,                   \* [Uris -> 0..MaxEdits+2] (0 = cleared / none)
    publishedAfterClose,            \* BOOLEAN
    versionRegressed                \* BOOLEAN

vars == <<docVer, isOpen, editsLeft, diagQueue, workerState, workerBatch,
          workerCurUri, workerCurVer, publishedVer, publishedAfterClose, versionRegressed>>

MaxVer == MaxEdits + 2

Init ==
    /\ docVer = [u \in Uris |-> 1]
    /\ isOpen = [u \in Uris |-> TRUE]
    /\ editsLeft = MaxEdits
    /\ diagQueue = <<>>
    /\ workerState = "Idle"
    /\ workerBatch = [u \in Uris |-> 0]
    /\ workerCurUri = "None"
    /\ workerCurVer = 0
    /\ publishedVer = [u \in Uris |-> 1]
    /\ publishedAfterClose = FALSE
    /\ versionRegressed = FALSE

\* User edits open file `u`: stdin reader bumps `docVer[u]`, main loop enqueues live diag job.
EditFile(u) ==
    /\ isOpen[u]
    /\ editsLeft > 0
    /\ LET nv == docVer[u] + 1
       IN /\ docVer' = [docVer EXCEPT ![u] = nv]
          /\ diagQueue' = Append(diagQueue, [uri |-> u, ver |-> nv])
    /\ editsLeft' = editsLeft - 1
    /\ UNCHANGED <<isOpen, workerState, workerBatch, workerCurUri, workerCurVer,
                   publishedVer, publishedAfterClose, versionRegressed>>

\* User closes file `u`: stdin reader bumps `docVer[u]`, main loop acquires `writer` lock
\* and publishes `diagnostics: []` (`publishedVer'[u] = 0`).
CloseFile(u) ==
    /\ isOpen[u]
    /\ isOpen' = [isOpen EXCEPT ![u] = FALSE]
    /\ docVer' = [docVer EXCEPT ![u] = docVer[u] + 1]
    /\ publishedVer' = [publishedVer EXCEPT ![u] = 0]
    /\ UNCHANGED <<editsLeft, diagQueue, workerState, workerBatch, workerCurUri,
                   workerCurVer, publishedAfterClose, versionRegressed>>

\* Helper: fold `diagQueue` into a per-URI latest-version map (`CoalescePerUri = TRUE`).
RECURSIVE FoldQueue(_, _)
FoldQueue(q, acc) ==
    IF Len(q) = 0 THEN acc
    ELSE LET h == Head(q)
         IN FoldQueue(Tail(q), [acc EXCEPT ![h.uri] = h.ver])

\* Debounce worker wakes up and drains `diagQueue`!
\* - Fixed (`CoalescePerUri = TRUE`): preserves latest version per URI in `workerBatch`.
\* - Broken (`CoalescePerUri = FALSE`): keeps ONLY the very last item (`job = newer`), dropping other URIs!
WorkerDrainQueue ==
    /\ workerState = "Idle"
    /\ Len(diagQueue) > 0
    /\ IF CoalescePerUri
       THEN workerBatch' = FoldQueue(diagQueue, workerBatch)
       ELSE LET last == diagQueue[Len(diagQueue)]
            IN workerBatch' = [u \in Uris |-> IF u = last.uri THEN last.ver ELSE 0]
    /\ diagQueue' = <<>>
    /\ UNCHANGED <<docVer, isOpen, editsLeft, workerState, workerCurUri, workerCurVer,
                   publishedVer, publishedAfterClose, versionRegressed>>

\* Worker picks one URI from `workerBatch` to evaluate.
WorkerStartCompute(u) ==
    /\ workerState = "Idle"
    /\ workerBatch[u] > 0
    /\ workerBatch' = [workerBatch EXCEPT ![u] = 0]
    /\ IF docVer[u] = workerBatch[u]
       THEN /\ workerCurUri' = u
            /\ workerCurVer' = workerBatch[u]
            /\ workerState' = "Computing"
       ELSE \* Already superseded before compute
            /\ UNCHANGED <<workerCurUri, workerCurVer, workerState>>
    /\ UNCHANGED <<docVer, isOpen, editsLeft, diagQueue,
                   publishedVer, publishedAfterClose, versionRegressed>>

\* Broken path (`~AtomicVersionCheckUnderWriter`): worker checks `docVer` BEFORE acquiring `writer` lock!
WorkerCheckVerUnlocked ==
    /\ ~AtomicVersionCheckUnderWriter
    /\ workerState = "Computing"
    /\ IF docVer[workerCurUri] = workerCurVer
       THEN /\ workerState' = "CheckedVer"
            /\ UNCHANGED <<workerCurUri, workerCurVer>>
       ELSE /\ workerState' = "Idle"
            /\ workerCurUri' = "None"
            /\ workerCurVer' = 0
    /\ UNCHANGED <<docVer, isOpen, editsLeft, diagQueue, workerBatch,
                   publishedVer, publishedAfterClose, versionRegressed>>

\* Broken publish after unlocked version check: `didClose` or newer edit may have interleaved!
WorkerPublishUnlocked ==
    /\ ~AtomicVersionCheckUnderWriter
    /\ workerState = "CheckedVer"
    /\ LET u == workerCurUri
           v == workerCurVer
       IN /\ publishedAfterClose' = (publishedAfterClose \/ (~isOpen[u]))
          /\ versionRegressed' = (versionRegressed \/ (isOpen[u] /\ v < publishedVer[u]))
          /\ publishedVer' = [publishedVer EXCEPT ![u] = v]
    /\ workerState' = "Idle"
    /\ workerCurUri' = "None"
    /\ workerCurVer' = 0
    /\ UNCHANGED <<docVer, isOpen, editsLeft, diagQueue, workerBatch>>

\* Fixed path (`AtomicVersionCheckUnderWriter = TRUE`): check `docVer[u] = workerCurVer`
\* atomically WHILE holding `writer` lock immediately before writing `publishDiagnostics`!
WorkerPublishAtomic ==
    /\ AtomicVersionCheckUnderWriter
    /\ workerState = "Computing"
    /\ LET u == workerCurUri
           v == workerCurVer
       IN IF docVer[u] = v
          THEN /\ publishedAfterClose' = (publishedAfterClose \/ (~isOpen[u]))
               /\ versionRegressed' = (versionRegressed \/ (isOpen[u] /\ v < publishedVer[u]))
               /\ publishedVer' = [publishedVer EXCEPT ![u] = v]
          ELSE UNCHANGED <<publishedAfterClose, versionRegressed, publishedVer>>
    /\ workerState' = "Idle"
    /\ workerCurUri' = "None"
    /\ workerCurVer' = 0
    /\ UNCHANGED <<docVer, isOpen, editsLeft, diagQueue, workerBatch>>

IdleDone ==
    /\ (editsLeft = 0 \/ (\A u \in Uris : ~isOpen[u]))
    /\ Len(diagQueue) = 0
    /\ workerState = "Idle"
    /\ \A u \in Uris : workerBatch[u] = 0
    /\ UNCHANGED vars

Next ==
    \/ \E u \in Uris : EditFile(u) \/ CloseFile(u) \/ WorkerStartCompute(u)
    \/ WorkerDrainQueue
    \/ WorkerCheckVerUnlocked
    \/ WorkerPublishUnlocked
    \/ WorkerPublishAtomic
    \/ IdleDone

Fairness ==
    /\ WF_vars(WorkerDrainQueue)
    /\ \A u \in Uris : WF_vars(WorkerStartCompute(u))
    /\ WF_vars(WorkerCheckVerUnlocked)
    /\ WF_vars(WorkerPublishUnlocked)
    /\ WF_vars(WorkerPublishAtomic)

Spec == Init /\ [][Next]_vars /\ Fairness

TypeOK ==
    /\ \A u \in Uris : docVer[u] \in 0..MaxVer
    /\ \A u \in Uris : isOpen[u] \in BOOLEAN
    /\ editsLeft \in 0..MaxEdits
    /\ workerState \in {"Idle", "Computing", "CheckedVer"}
    /\ \A u \in Uris : workerBatch[u] \in 0..MaxVer
    /\ workerCurUri \in (Uris \cup {"None"})
    /\ workerCurVer \in 0..MaxVer
    /\ \A u \in Uris : publishedVer[u] \in 0..MaxVer
    /\ publishedAfterClose \in BOOLEAN
    /\ versionRegressed \in BOOLEAN

NoStaleDiagnosticsAfterClose == ~publishedAfterClose

NoStaleVersionOverwrite == ~versionRegressed

\* Safety + liveness: once all edits finish and queues drain, every open file MUST have
\* received diagnostics for its latest `docVer` (catches multi-URI coalescing drops!).
NoDroppedOpenFileDiag ==
    (editsLeft = 0 /\ Len(diagQueue) = 0 /\ workerState = "Idle" /\ (\A u \in Uris : workerBatch[u] = 0))
    => (\A u \in Uris : isOpen[u] => publishedVer[u] = docVer[u])

EventuallyAllOpenFilesUpToDate ==
    <>(\A u \in Uris : isOpen[u] => publishedVer[u] = docVer[u])

=============================================================================
