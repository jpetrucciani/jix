--------------------------- MODULE BatchStoreUpload ---------------------------
\* Formal TLA+ specification of jix's batched `nix-daemon` closure uploader:
\*   - `wopQueryValidPaths (31)` single-RTT remote validity check
\*   - topological post-order sorting (`ensure_drv_closures_uploaded` / `topo_sort_store_paths`)
\*   - chunked `wopAddMultipleToStore (44)` streaming with bounded batch sizes
\*   - partial remote store states, mid-batch SSH disconnects, and clean retry convergence
\*
\* Maps to:
\*   - crates/jix-vm/src/daemon.rs (`query_valid_paths`, `add_multiple_to_store_with_opts`,
\*     `ensure_drv_closures_uploaded`)
\*   - crates/jix-cli/src/push.rs (`topo_sort_store_paths`, `push_via_daemon_with_status`)
\*
\* DAG modeled (4-node diamond + root):
\*   root (p1) -> {p2, p3}, p2 -> {p4}, p3 -> {p4}, p4 -> {}
\*
\* Promises:
\*   1. RemoteStoreClosedUnderDeps: At every step (including after mid-batch SSH drops),
\*      every path valid in `remoteStore` has all its dependencies valid in `remoteStore`.
\*   2. NoBatchReferencesMissingDep: Every batch sent via `wopAddMultipleToStore` satisfies
\*      topological closure — every item's dependencies are either already in `remoteStore`
\*      or strictly earlier in the same batch.
\*   3. BatchSizeBounded: Every batch has 1 <= Len(batch) <= MaxBatch.
\*   4. NoDuplicateUploadWithinAttempt: Within one upload attempt (after `wopQueryValidPaths`),
\*      no path already known valid on remote is ever sent in a batch.
\*   5. DoneImpliesTargetValid: When phase = "Done", root `p1` and its entire closure are
\*      valid in `remoteStore` under their exact built store paths (not mismatched source hashes).
\*   6. EventuallyTerminates: Under bounded retries and fair steps, the uploader always
\*      reaches "Done" or "Failed" (no deadlock or livelock).
\*
\* Run verified fixed model:
\*   everystate tla/BatchStoreUpload.tla
\* Run broken model (unsorted batches or pre-0.3.6 wrong-hash `wopAddToStore` bug):
\*   everystate -config tla/BatchStoreUploadBroken.cfg tla/BatchStoreUpload.tla

EXTENDS FiniteSets, Naturals, Sequences

CONSTANTS
    MaxBatch,                   \* e.g. 2 (forces multi-batch splitting across 4-node DAG)
    MaxRetries,                 \* e.g. 2 (models SSH drops + clean reconnects)
    TopoOrder,                  \* TRUE = post-order topological sort; FALSE = root-first bug
    PreserveInputAddressedPath  \* TRUE = wopAddMultipleToStore; FALSE = pre-0.3.6 wopAddToStore bug

Nodes == {"p1", "p2", "p3", "p4"}

\* Dependency edges: p1 depends on p2 & p3; p2 & p3 depend on p4; p4 is a leaf.
Deps(n) ==
    IF n = "p1" THEN {"p2", "p3"}
    ELSE IF n = "p2" THEN {"p4"}
    ELSE IF n = "p3" THEN {"p4"}
    ELSE {}

\* All valid initial remote store subsets (closed under dependencies).
ClosedSubsets == { S \in SUBSET Nodes : \A x \in S : Deps(x) \subseteq S }

\* Canonical ordering of all nodes: post-order (leaf first) vs broken root-first order.
OrderedAll ==
    IF TopoOrder THEN <<"p4", "p2", "p3", "p1">>
    ELSE <<"p1", "p2", "p3", "p4">>

\* Filter a sequence keeping only elements in set `S` (preserving relative order).
RECURSIVE FilterSeq(_, _)
FilterSeq(seq, S) ==
    IF seq = <<>> THEN <<>>
    ELSE IF Head(seq) \in S
         THEN <<Head(seq)>> \o FilterSeq(Tail(seq), S)
         ELSE FilterSeq(Tail(seq), S)

SetOfSeq(seq) == { seq[i] : i \in 1..Len(seq) }

Min(a, b) == IF a <= b THEN a ELSE b

VARIABLES
    phase,             \* "QueryValid" | "ReadyBatch" | "InFlight" | "Done" | "Failed"
    remoteStore,       \* SUBSET Nodes: paths validly registered under their exact store paths
    wrongHashPaths,    \* SUBSET Nodes: paths uploaded under wrong source-hash (pre-0.3.6 bug)
    knownValid,        \* SUBSET Nodes: snapshot returned by `wopQueryValidPaths`
    remaining,         \* Seq(Nodes): ordered missing paths left to send in this attempt
    inFlightBatch,     \* Seq(Nodes): current `wopAddMultipleToStore` batch on the wire
    sentInAttempt,     \* SUBSET Nodes: paths uploaded so far in this attempt
    retries,           \* 0..MaxRetries
    depViolation,      \* BOOLEAN latch: a batch referenced a missing dependency
    dupViolation       \* BOOLEAN latch: a batch re-uploaded an already-known-valid path

vars == <<
    phase, remoteStore, wrongHashPaths, knownValid, remaining,
    inFlightBatch, sentInAttempt, retries, depViolation, dupViolation
>>

\* Check that every item `batch[i]` has all its `Deps` either in `remoteStore` or in `batch[1..i-1]`.
BatchSatisfiesDeps(batch, store) ==
    \A i \in 1..Len(batch) :
        \A d \in Deps(batch[i]) :
            (d \in store) \/ (\E j \in 1..(i - 1) : batch[j] = d)

Init ==
    /\ phase = "QueryValid"
    /\ remoteStore \in ClosedSubsets
    /\ wrongHashPaths = {}
    /\ knownValid = {}
    /\ remaining = <<>>
    /\ inFlightBatch = <<>>
    /\ sentInAttempt = {}
    /\ retries = 0
    /\ depViolation = FALSE
    /\ dupViolation = FALSE

\* Step 1: Single-RTT `wopQueryValidPaths (31)` returns the exact set of valid remote paths.
QueryValidPaths ==
    /\ phase = "QueryValid"
    /\ knownValid' = remoteStore
    /\ LET missing == Nodes \ remoteStore
           ord == FilterSeq(OrderedAll, missing)
       IN /\ remaining' = ord
          /\ phase' = IF ord = <<>> THEN "Done" ELSE "ReadyBatch"
    /\ inFlightBatch' = <<>>
    /\ sentInAttempt' = {}
    /\ UNCHANGED <<remoteStore, wrongHashPaths, retries, depViolation, dupViolation>>

\* Step 2: Slice next bounded batch (`1..MaxBatch`) and stream via `wopAddMultipleToStore (44)`.
SendBatch ==
    /\ phase = "ReadyBatch"
    /\ Len(remaining) > 0
    /\ LET k == Min(MaxBatch, Len(remaining))
           batch == SubSeq(remaining, 1, k)
           rest  == SubSeq(remaining, k + 1, Len(remaining))
           batchSet == SetOfSeq(batch)
       IN /\ inFlightBatch' = batch
          /\ remaining' = rest
          /\ depViolation' = (depViolation \/ ~BatchSatisfiesDeps(batch, remoteStore))
          /\ dupViolation' = (dupViolation \/ ((batchSet \cap (knownValid \cup sentInAttempt)) # {}))
          /\ sentInAttempt' = sentInAttempt \cup batchSet
          /\ phase' = "InFlight"
    /\ UNCHANGED <<remoteStore, wrongHashPaths, knownValid, retries>>

\* Step 3a: Remote daemon atomically verifies & commits the framed batch (`STDERR_LAST`).
BatchCommitOk ==
    /\ phase = "InFlight"
    /\ LET batchSet == SetOfSeq(inFlightBatch)
       IN IF PreserveInputAddressedPath
          THEN /\ remoteStore' = remoteStore \cup batchSet
               /\ UNCHANGED wrongHashPaths
          ELSE /\ UNCHANGED remoteStore
               /\ wrongHashPaths' = wrongHashPaths \cup batchSet
    /\ inFlightBatch' = <<>>
    /\ phase' = IF remaining = <<>> THEN "Done" ELSE "ReadyBatch"
    /\ UNCHANGED <<knownValid, remaining, sentInAttempt, retries, depViolation, dupViolation>>

\* Step 3b: SSH drops mid-batch. The daemon may have committed a prefix `0..m` of `inFlightBatch`
\* (strictly in order!) before closing the socket. Client retries with a fresh `wopQueryValidPaths`
\* if retries remain, otherwise fails cleanly.
BatchDropMidStream ==
    /\ phase = "InFlight"
    /\ \E m \in 0..Len(inFlightBatch) :
         LET committed == IF m = 0 THEN {} ELSE SetOfSeq(SubSeq(inFlightBatch, 1, m))
         IN IF PreserveInputAddressedPath
            THEN /\ remoteStore' = remoteStore \cup committed
                 /\ UNCHANGED wrongHashPaths
            ELSE /\ UNCHANGED remoteStore
                 /\ wrongHashPaths' = wrongHashPaths \cup committed
    /\ inFlightBatch' = <<>>
    /\ remaining' = <<>>
    /\ IF retries < MaxRetries
       THEN /\ retries' = retries + 1
            /\ phase' = "QueryValid"
       ELSE /\ UNCHANGED retries
            /\ phase' = "Failed"
    /\ UNCHANGED <<knownValid, sentInAttempt, depViolation, dupViolation>>

Terminal ==
    /\ phase \in {"Done", "Failed"}
    /\ UNCHANGED vars

Next ==
    \/ QueryValidPaths
    \/ SendBatch
    \/ BatchCommitOk
    \/ BatchDropMidStream
    \/ Terminal

Spec ==
    Init /\ [][Next]_vars
    /\ WF_vars(QueryValidPaths)
    /\ WF_vars(SendBatch)
    /\ WF_vars(BatchCommitOk \/ BatchDropMidStream)

\* ==================== Safety Invariants ====================

TypeOK ==
    /\ phase \in {"QueryValid", "ReadyBatch", "InFlight", "Done", "Failed"}
    /\ remoteStore \subseteq Nodes
    /\ wrongHashPaths \subseteq Nodes
    /\ knownValid \subseteq Nodes
    /\ sentInAttempt \subseteq Nodes
    /\ retries \in 0..MaxRetries
    /\ depViolation \in BOOLEAN
    /\ dupViolation \in BOOLEAN

RemoteStoreClosedUnderDeps ==
    \A x \in remoteStore : Deps(x) \subseteq remoteStore

NoBatchReferencesMissingDep == ~depViolation

NoDuplicateUploadWithinAttempt == ~dupViolation

BatchSizeBounded ==
    (phase = "InFlight") => (Len(inFlightBatch) >= 1 /\ Len(inFlightBatch) <= MaxBatch)

DoneImpliesTargetValid ==
    (phase = "Done") => (remoteStore = Nodes /\ wrongHashPaths = {})

\* ==================== Liveness ====================

EventuallyTerminates == <>(phase \in {"Done", "Failed"})

=============================================================================
