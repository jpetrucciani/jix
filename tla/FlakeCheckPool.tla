--------------------------- MODULE FlakeCheckPool ---------------------------
\* Formal TLA+ specification of the parallel `jix flake check --no-build` worker pool.
\* Maps to: crates/jix-cli/src/ci_jobs.rs (`run_flake_check` scoped thread pool with
\*          `next_unit`, `cancel`, `flushed_l15`, `CheckProgress`, and `collected`).
\*
\* Promises:
\*   1. NoDuplicateTaskResult: Each task is evaluated/skipped and collected at most once.
\*   2. EveryTaskAccountedAtEnd: When all workers exit, every task has an exact result
\*      (passed, failed, or skipped) and `progressDone == NumTasks`.
\*   3. HealthyCacheFlushed: If at least one worker initialized a healthy warm `Vm`
\*      (`fl_res.is_ok()`), a failed-init worker NEVER steals the one-shot `flushed_l15`
\*      flag and prevents the healthy VM from flushing L1.5 bytecode cache.
\*   4. EventuallyAllWorkersDone: Under weak fairness, all workers always terminate.
\*
\* Run verified fixed model:
\*   everystate -workers auto tla/FlakeCheckPool.tla
\* Run pre-fix bug model (catches skipped progress drift & failed-VM stealing `flushed_l15`):
\*   everystate -config tla/FlakeCheckPoolBroken.cfg tla/FlakeCheckPool.tla

EXTENDS Naturals, FiniteSets

CONSTANTS
    Workers,                    \* e.g. {w1, w2}
    NumTasks,                   \* e.g. 3 (1 task per unit for max interleaving)
    KeepGoing,                  \* FALSE = fail-fast cancellation
    RecordSkippedInProgress,    \* TRUE = skipped tasks advance progressDone; FALSE = pre-fix bug
    FlushOnlyHealthyVm          \* TRUE = only healthy Vm sets flushed_l15; FALSE = pre-fix bug

VARIABLES
    nextUnit,                   \* 1..(NumTasks + 1)
    cancel,                     \* BOOLEAN
    flushedL15,                 \* BOOLEAN
    flushedHealthy,             \* BOOLEAN (TRUE iff a healthy VM actually performed the L1.5 flush)
    anyHealthyVm,               \* BOOLEAN (TRUE iff any worker ever had a healthy VM)
    progressDone,               \* 0..NumTasks
    resultCount,                \* [1..NumTasks -> 0..2]
    \* Per-worker state
    wState,                     \* [Workers -> {"Pull", "InitVm", "RunTask", "Done"}]
    wUnit,                      \* [Workers -> 0..NumTasks]
    wVm                         \* [Workers -> {"None", "Ok", "Err"}]

vars == <<nextUnit, cancel, flushedL15, flushedHealthy, anyHealthyVm,
          progressDone, resultCount, wState, wUnit, wVm>>

Tasks == 1..NumTasks

Init ==
    /\ nextUnit = 1
    /\ cancel = FALSE
    /\ flushedL15 = FALSE
    /\ flushedHealthy = FALSE
    /\ anyHealthyVm = FALSE
    /\ progressDone = 0
    /\ resultCount = [t \in Tasks |-> 0]
    /\ wState = [w \in Workers |-> "Pull"]
    /\ wUnit = [w \in Workers |-> 0]
    /\ wVm = [w \in Workers |-> "None"]

\* Worker pulls next work unit (`next_unit.fetch_add(1)`).
PullUnit(w) ==
    /\ wState[w] = "Pull"
    /\ IF nextUnit <= NumTasks
       THEN /\ wUnit' = [wUnit EXCEPT ![w] = nextUnit]
            /\ nextUnit' = nextUnit + 1
            /\ wState' = [wState EXCEPT ![w] = "InitVm"]
            /\ UNCHANGED <<flushedL15, flushedHealthy>>
       ELSE \* Pool drained -> optional final L1.5 flush and exit!
            /\ wState' = [wState EXCEPT ![w] = "Done"]
            /\ IF wVm[w] # "None"
                  /\ (~FlushOnlyHealthyVm \/ wVm[w] = "Ok")
                  /\ ~flushedL15
               THEN /\ flushedL15' = TRUE
                    /\ flushedHealthy' = (flushedHealthy \/ (wVm[w] = "Ok"))
               ELSE UNCHANGED <<flushedL15, flushedHealthy>>
            /\ UNCHANGED <<nextUnit, wUnit>>
    /\ UNCHANGED <<cancel, anyHealthyVm, progressDone, resultCount, wVm>>

\* Worker initializes `Vm` if `wVm[w] = "None"` and not cancelled.
\* Models both healthy flake eval (`Ok`) and transient/flake-load failure (`Err`).
InitVmOk(w) ==
    /\ wState[w] = "InitVm"
    /\ IF wVm[w] = "None" /\ (KeepGoing \/ ~cancel)
       THEN /\ wVm' = [wVm EXCEPT ![w] = "Ok"]
            /\ anyHealthyVm' = TRUE
       ELSE UNCHANGED <<wVm, anyHealthyVm>>
    /\ wState' = [wState EXCEPT ![w] = "RunTask"]
    /\ UNCHANGED <<nextUnit, cancel, flushedL15, flushedHealthy, progressDone, resultCount, wUnit>>

InitVmErr(w) ==
    /\ wState[w] = "InitVm"
    /\ wVm[w] = "None"
    /\ (KeepGoing \/ ~cancel)
    /\ wVm' = [wVm EXCEPT ![w] = "Err"]
    /\ wState' = [wState EXCEPT ![w] = "RunTask"]
    /\ UNCHANGED <<nextUnit, cancel, flushedL15, flushedHealthy, anyHealthyVm,
                   progressDone, resultCount, wUnit>>

\* Task skipped due to fail-fast `cancel`.
SkipTask(w) ==
    /\ wState[w] = "RunTask"
    /\ ~KeepGoing /\ cancel
    /\ LET t == wUnit[w]
       IN /\ resultCount' = [resultCount EXCEPT ![t] = @ + 1]
          /\ progressDone' = IF RecordSkippedInProgress THEN progressDone + 1 ELSE progressDone
    /\ wState' = [wState EXCEPT ![w] = "Pull"]
    /\ UNCHANGED <<nextUnit, cancel, flushedL15, flushedHealthy, anyHealthyVm, wUnit, wVm>>

\* Task runs and passes (only when `wVm[w] = "Ok"` and not skipped).
RunTaskPass(w) ==
    /\ wState[w] = "RunTask"
    /\ (KeepGoing \/ ~cancel)
    /\ wVm[w] = "Ok"
    /\ LET t == wUnit[w]
       IN /\ resultCount' = [resultCount EXCEPT ![t] = @ + 1]
          /\ progressDone' = progressDone + 1
    \* Unit 1 models an isolated heavy host unit that drops its VM after running!
    /\ IF wUnit[w] = 1
       THEN /\ wVm' = [wVm EXCEPT ![w] = "None"]
            /\ IF ~flushedL15
               THEN /\ flushedL15' = TRUE
                    /\ flushedHealthy' = TRUE
               ELSE UNCHANGED <<flushedL15, flushedHealthy>>
       ELSE UNCHANGED <<wVm, flushedL15, flushedHealthy>>
    /\ wState' = [wState EXCEPT ![w] = "Pull"]
    /\ UNCHANGED <<nextUnit, cancel, anyHealthyVm, wUnit>>

\* Task runs and fails (either task eval error or `wVm[w] = "Err"`).
RunTaskFail(w) ==
    /\ wState[w] = "RunTask"
    /\ (KeepGoing \/ ~cancel)
    /\ wVm[w] \in {"Ok", "Err"}
    /\ LET t == wUnit[w]
       IN /\ resultCount' = [resultCount EXCEPT ![t] = @ + 1]
          /\ progressDone' = progressDone + 1
          /\ cancel' = IF ~KeepGoing THEN TRUE ELSE cancel
    \* Heavy host unit 1 drops VM immediately after running — broken model flushes even on `wVm = "Err"`!
    /\ IF wUnit[w] = 1
       THEN /\ wVm' = [wVm EXCEPT ![w] = "None"]
            /\ IF (~FlushOnlyHealthyVm \/ wVm[w] = "Ok") /\ ~flushedL15
               THEN /\ flushedL15' = TRUE
                    /\ flushedHealthy' = (flushedHealthy \/ (wVm[w] = "Ok"))
               ELSE UNCHANGED <<flushedL15, flushedHealthy>>
       ELSE UNCHANGED <<wVm, flushedL15, flushedHealthy>>
    /\ wState' = [wState EXCEPT ![w] = "Pull"]
    /\ UNCHANGED <<nextUnit, anyHealthyVm, wUnit>>

AllWorkersDone == \A w \in Workers : wState[w] = "Done"

DoneStutter ==
    /\ AllWorkersDone
    /\ UNCHANGED vars

Next ==
    \/ \E w \in Workers :
        PullUnit(w) \/ InitVmOk(w) \/ InitVmErr(w) \/ SkipTask(w) \/ RunTaskPass(w) \/ RunTaskFail(w)
    \/ DoneStutter

Fairness ==
    \A w \in Workers :
        /\ WF_vars(PullUnit(w))
        /\ WF_vars(InitVmOk(w))
        /\ WF_vars(SkipTask(w))
        /\ WF_vars(RunTaskPass(w))
        /\ WF_vars(RunTaskFail(w))

Spec == Init /\ [][Next]_vars /\ Fairness

TypeOK ==
    /\ nextUnit \in 1..(NumTasks + 1)
    /\ cancel \in BOOLEAN
    /\ flushedL15 \in BOOLEAN
    /\ flushedHealthy \in BOOLEAN
    /\ anyHealthyVm \in BOOLEAN
    /\ progressDone \in 0..NumTasks
    /\ \A t \in Tasks : resultCount[t] \in 0..2
    /\ \A w \in Workers : wState[w] \in {"Pull", "InitVm", "RunTask", "Done"}
    /\ \A w \in Workers : wUnit[w] \in 0..NumTasks
    /\ \A w \in Workers : wVm[w] \in {"None", "Ok", "Err"}

NoDuplicateTaskResult ==
    \A t \in Tasks : resultCount[t] <= 1

EveryTaskAccountedAtEnd ==
    AllWorkersDone =>
        /\ (\A t \in Tasks : resultCount[t] = 1)
        /\ progressDone = NumTasks

HealthyCacheFlushed ==
    (AllWorkersDone /\ anyHealthyVm) => flushedHealthy

EventuallyAllWorkersDone == <>(AllWorkersDone)

=============================================================================
