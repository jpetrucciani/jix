---------------------------- MODULE ThunkForce ----------------------------
\* Formal TLA+ specification of jix's lock-free parallel thunk forcing protocol.
\* Maps to: crates/jix-value/src/thunk.rs (`Thunk::try_claim`, `finish`, `reset_on_error`, `WaitGraph`).
\*
\* Run verified fixed model:
\*   everystate tla/ThunkForce.tla
\* Run broken mutation #1 (two-step CAS + owner_tid store race, original Phase 1 code):
\*   everystate -config tla/ThunkForceBrokenTwoStep.cfg tla/ThunkForce.tla
\* Run broken mutation #2 (naive waiting without cross-thread cycle detection):
\*   everystate -config tla/ThunkForceBrokenDeadlock.cfg tla/ThunkForce.tla

EXTENDS Naturals, FiniteSets

CONSTANTS
    Threads,                   \* e.g. {t1, t2}
    Thunks,                    \* e.g. {k1, k2}
    AtomicClaim,               \* TRUE = single-word packed AtomicU64; FALSE = separate AtomicU8 + AtomicU64
    DetectCrossThreadCycles    \* TRUE = wait-graph cycle check before parking; FALSE = self-only check

VARIABLES
    state,          \* [Thunks -> {"Unevaluated", "Evaluating", "Evaluated", "Blackhole"}]
    owner,          \* [Thunks -> Threads \cup {"None"}]
    resultWritten,  \* [Thunks -> BOOLEAN]
    waiting,        \* [Threads -> Thunks \cup {"None"}]
    pendingOwner,   \* [Threads -> Thunks \cup {"None"}] (only non-"None" in broken two-step mode)
    completions,    \* [Thunks -> 0..2] (counts FinishThunk publications)
    resets          \* 0..MaxResets (bounds catchable tryEval error resets for finiteness)

vars == <<state, owner, resultWritten, waiting, pendingOwner, completions, resets>>

MaxResets == 1

\* Helper: Does thread `p` transitively wait on thread `target` through the current waits-for graph?
\* For 2-3 threads, 3 hops covers every possible simple path without recursion limits.
NextThread(p) ==
    IF waiting[p] = "None" THEN "None" ELSE owner[waiting[p]]

ReachesThread(start, target) ==
    LET h1 == IF start = "None" THEN "None" ELSE NextThread(start)
        h2 == IF h1 = "None" THEN "None" ELSE NextThread(h1)
        h3 == IF h2 = "None" THEN "None" ELSE NextThread(h2)
    IN target \in {start, h1, h2, h3}

\* Would making thread `p` wait on thunk `k` (currently owned by `owner[k]`) create a cycle?
WouldCycle(p, k) ==
    owner[k] # "None" /\ ReachesThread(owner[k], p)

Init ==
    /\ state = [k \in Thunks |-> "Unevaluated"]
    /\ owner = [k \in Thunks |-> "None"]
    /\ resultWritten = [k \in Thunks |-> FALSE]
    /\ waiting = [p \in Threads |-> "None"]
    /\ pendingOwner = [p \in Threads |-> "None"]
    /\ completions = [k \in Thunks |-> 0]
    /\ resets = 0

\* --- Action 1a (Fixed): Single-word packed AtomicU64 CAS(Unevaluated -> (Evaluating, p)) ---
\* Maps to: Thunk::try_claim (single-word compare_exchange on state_and_owner).
ClaimAtomic(p, k) ==
    /\ AtomicClaim = TRUE
    /\ waiting[p] = "None"
    /\ pendingOwner[p] = "None"
    /\ state[k] = "Unevaluated"
    /\ state' = [state EXCEPT ![k] = "Evaluating"]
    /\ owner' = [owner EXCEPT ![k] = p]
    /\ UNCHANGED <<resultWritten, waiting, pendingOwner, completions, resets>>

\* --- Action 1b/1c (Broken two-step): CAS(state: Unevaluated -> Evaluating), THEN store owner_tid ---
\* Models the original Phase 1 non-atomic split in thunk.rs lines 136-143.
ClaimTwoStepBegin(p, k) ==
    /\ AtomicClaim = FALSE
    /\ waiting[p] = "None"
    /\ pendingOwner[p] = "None"
    /\ state[k] = "Unevaluated"
    /\ state' = [state EXCEPT ![k] = "Evaluating"]
    /\ pendingOwner' = [pendingOwner EXCEPT ![p] = k]
    /\ UNCHANGED <<owner, resultWritten, waiting, completions, resets>>

ClaimTwoStepFinish(p, k) ==
    /\ AtomicClaim = FALSE
    /\ pendingOwner[p] = k
    /\ owner' = [owner EXCEPT ![k] = p]
    /\ pendingOwner' = [pendingOwner EXCEPT ![p] = "None"]
    /\ UNCHANGED <<state, resultWritten, waiting, completions, resets>>

\* --- Action 2: Owner writes WHNF result, publishes Evaluated, wakes all waiters ---
\* Maps to: Thunk::finish.
FinishThunk(p, k) ==
    /\ waiting[p] = "None"
    /\ pendingOwner[p] = "None"
    /\ state[k] = "Evaluating"
    /\ owner[k] = p
    /\ state' = [state EXCEPT ![k] = "Evaluated"]
    /\ owner' = [owner EXCEPT ![k] = "None"]
    /\ resultWritten' = [resultWritten EXCEPT ![k] = TRUE]
    /\ waiting' = [q \in Threads |-> IF waiting[q] = k THEN "None" ELSE waiting[q]]
    /\ completions' = [completions EXCEPT ![k] = @ + 1]
    /\ UNCHANGED <<pendingOwner, resets>>

\* --- Action 3: Catchable error unwind (e.g. inside `builtins.tryEval`) resets thunk and wakes waiters ---
\* Maps to: Thunk::reset_on_error.
ResetOnError(p, k) ==
    /\ resets < MaxResets
    /\ waiting[p] = "None"
    /\ pendingOwner[p] = "None"
    /\ state[k] = "Evaluating"
    /\ owner[k] = p
    /\ state' = [state EXCEPT ![k] = "Unevaluated"]
    /\ owner' = [owner EXCEPT ![k] = "None"]
    /\ waiting' = [q \in Threads |-> IF waiting[q] = k THEN "None" ELSE waiting[q]]
    /\ resets' = resets + 1
    /\ UNCHANGED <<resultWritten, pendingOwner, completions>>

\* --- Action 4: Self-cycle detection (`owner[k] == p`) transitions to Blackhole and wakes waiters ---
\* Maps to: Thunk::try_claim returning ClaimOutcome::Cycle.
DetectSelfCycle(p, k) ==
    /\ waiting[p] = "None"
    /\ pendingOwner[p] = "None"
    /\ state[k] = "Evaluating"
    /\ owner[k] = p
    /\ state' = [state EXCEPT ![k] = "Blackhole"]
    /\ owner' = [owner EXCEPT ![k] = "None"]
    /\ waiting' = [q \in Threads |-> IF waiting[q] = k THEN "None" ELSE waiting[q]]
    /\ UNCHANGED <<resultWritten, pendingOwner, completions, resets>>

\* --- Action 5: Thread `p` hits thunk `k` owned by another thread and parks (or detects cross-thread cycle) ---
\* Maps to: WaitGraph::try_wait_or_detect_cycle.
WaitOnThunk(p, k) ==
    /\ waiting[p] = "None"
    /\ pendingOwner[p] = "None"
    /\ state[k] = "Evaluating"
    /\ owner[k] # "None"
    /\ owner[k] # p
    /\ (DetectCrossThreadCycles => ~WouldCycle(p, k))
    /\ waiting' = [waiting EXCEPT ![p] = k]
    /\ UNCHANGED <<state, owner, resultWritten, pendingOwner, completions, resets>>

\* --- Action 6: Cross-thread cycle detected -> abort waiting and blackhole `k` (and wake waiters) ---
\* Maps to: WaitGraph::try_wait_or_detect_cycle returning CycleDetected.
DetectCrossThreadCycle(p, k) ==
    /\ DetectCrossThreadCycles = TRUE
    /\ waiting[p] = "None"
    /\ pendingOwner[p] = "None"
    /\ state[k] = "Evaluating"
    /\ owner[k] # "None"
    /\ owner[k] # p
    /\ WouldCycle(p, k)
    /\ state' = [state EXCEPT ![k] = "Blackhole"]
    /\ owner' = [owner EXCEPT ![k] = "None"]
    /\ waiting' = [q \in Threads |-> IF waiting[q] = k THEN "None" ELSE waiting[q]]
    /\ UNCHANGED <<resultWritten, pendingOwner, completions, resets>>

\* --- Terminal stuttering when all thunks are terminal (Evaluated or Blackhole) and no thread waits ---
Done ==
    /\ \A k \in Thunks : state[k] \in {"Evaluated", "Blackhole"}
    /\ \A p \in Threads : waiting[p] = "None" /\ pendingOwner[p] = "None"
    /\ UNCHANGED vars

Next ==
    \/ \E p \in Threads, k \in Thunks :
        \/ ClaimAtomic(p, k)
        \/ ClaimTwoStepBegin(p, k)
        \/ ClaimTwoStepFinish(p, k)
        \/ FinishThunk(p, k)
        \/ ResetOnError(p, k)
        \/ DetectSelfCycle(p, k)
        \/ WaitOnThunk(p, k)
        \/ DetectCrossThreadCycle(p, k)
    \/ Done

Spec == Init /\ [][Next]_vars

\* ======================= SAFETY INVARIANTS =======================

TypeOK ==
    /\ state \in [Thunks -> {"Unevaluated", "Evaluating", "Evaluated", "Blackhole"}]
    /\ owner \in [Thunks -> Threads \cup {"None"}]
    /\ resultWritten \in [Thunks -> BOOLEAN]
    /\ waiting \in [Threads -> Thunks \cup {"None"}]
    /\ pendingOwner \in [Threads -> Thunks \cup {"None"}]
    /\ completions \in [Thunks -> 0..2]
    /\ resets \in 0..MaxResets

\* Promise 1: Evaluating thunks ALWAYS have an owner, and non-Evaluating thunks NEVER have one.
OwnerConsistency ==
    \A k \in Thunks :
        (state[k] = "Evaluating") <=> (owner[k] # "None")

\* Promise 2: Every Evaluated thunk has a published WHNF result.
EvaluatedHasResult ==
    \A k \in Thunks :
        (state[k] = "Evaluated") => resultWritten[k]

\* Promise 3: A thunk's result is finalized at most once (single-evaluation guarantee).
AtMostOneCompletion ==
    \A k \in Thunks : completions[k] <= 1

\* Promise 4: No thread can ever be stuck waiting on a thunk that is not Evaluating.
NoStrandedWaiter ==
    \A p \in Threads :
        (waiting[p] # "None") => (state[waiting[p]] = "Evaluating")

\* Promise 5: No waits-for cycle can ever exist among threads (deadlock-freedom).
NoWaitCycle ==
    \A p \in Threads :
        (waiting[p] # "None") => ~ReachesThread(owner[waiting[p]], p)

=============================================================================
