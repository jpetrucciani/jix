-------------------------- MODULE BinaryCachePush --------------------------
\* Formal TLA+ specification of `jix push` S3/R2 concurrent binary cache upload protocol.
\* Maps to: crates/jix-cli/src/push.rs (`push_via_s3`, `s3_head_exists`, `s3_put_object`,
\*          `compress_nar_bytes`, `pipe_stdin_and_wait`).
\*
\* Promises:
\*   1. NoDanglingNarInfo: A `<hash>.narinfo` object in the bucket NEVER references a
\*      `nar/<file_hash>` object that does not already exist in the bucket, even when
\*      multiple CI shards upload the same store path concurrently with different
\*      compressors, retries, or mid-upload crashes.
\*   2. NoPipeDeadlock: Concurrent stdin-writer + stdout-reader piping (`pipe_stdin_and_wait`)
\*      never deadlocks on bounded OS pipe buffers (whereas sequential write-then-wait does).
\*
\* Run verified fixed model:
\*   everystate tla/BinaryCachePush.tla
\* Run broken mutation (narinfo uploaded before NAR, or sequential pipe write):
\*   everystate -config tla/BinaryCachePushBroken.cfg tla/BinaryCachePush.tla

EXTENDS Naturals, FiniteSets

CONSTANTS
    Workers,          \* e.g. {w1, w2} (two concurrent CI shards pushing the same store path)
    MaxRetries,       \* e.g. 2
    UploadNarFirst,   \* TRUE = upload NAR then .narinfo (push.rs); FALSE = broken order
    ConcurrentPipe    \* TRUE = pipe_stdin_and_wait scoped thread; FALSE = sequential write-then-wait

VARIABLES
    \* S3/R2 bucket state for one store path `<hash>` (each worker produces its own file hash `w`)
    narObjects,       \* SUBSET Workers: set of `nar/<w>.nar.zst` objects durable in bucket
    narinfoTarget,    \* "None" \cup Workers: which `nar/<w>` object `<hash>.narinfo` currently points to
    \* Per-worker upload state machine
    wState,           \* [Workers -> {"Init", "PipeCompress", "Head", "PutFirst", "PutSecond", "Done", "Failed"}]
    wRetries,         \* [Workers -> 0..MaxRetries]
    \* Bounded 1-slot OS pipe model for zstd/curl compression step
    pipeInFull,       \* [Workers -> BOOLEAN]
    pipeOutFull,      \* [Workers -> BOOLEAN]
    pipeDone,         \* [Workers -> BOOLEAN]
    \* External reader (e.g. another CI shard running `nix build` / `jix build`)
    readerSawDangling \* BOOLEAN: set TRUE if a reader ever reads `.narinfo` whose NAR is missing

vars == <<narObjects, narinfoTarget, wState, wRetries, pipeInFull, pipeOutFull, pipeDone, readerSawDangling>>

WorkerStates == {"Init", "PipeCompress", "Head", "PutFirst", "PutSecond", "Done", "Failed"}

Init ==
    /\ narObjects = {}
    /\ narinfoTarget = "None"
    /\ wState = [w \in Workers |-> "Init"]
    /\ wRetries = [w \in Workers |-> 0]
    /\ pipeInFull = [w \in Workers |-> FALSE]
    /\ pipeOutFull = [w \in Workers |-> FALSE]
    /\ pipeDone = [w \in Workers |-> FALSE]
    /\ readerSawDangling = FALSE

\* Worker starts `s3_head_exists(<hash>.narinfo)` (`push.rs:push_via_s3`).
HeadHit(w) ==
    /\ wState[w] = "Init"
    /\ narinfoTarget # "None"
    /\ wState' = [wState EXCEPT ![w] = "Done"]
    /\ UNCHANGED <<narObjects, narinfoTarget, wRetries, pipeInFull, pipeOutFull, pipeDone, readerSawDangling>>

HeadMiss(w) ==
    /\ wState[w] = "Init"
    /\ narinfoTarget = "None"
    /\ wState' = [wState EXCEPT ![w] = "PipeCompress"]
    /\ UNCHANGED <<narObjects, narinfoTarget, wRetries, pipeInFull, pipeOutFull, pipeDone, readerSawDangling>>

\* Bounded-pipe compression model (`compress_nar_bytes` + `pipe_stdin_and_wait`):
\* Parent feeds stdin chunk (blocks if pipeInFull is TRUE; in broken sequential mode,
\* parent never drains stdout until stdin finishes, so once pipeInFull /\ pipeOutFull it deadlocks!).
PipeWriteStdin(w) ==
    /\ wState[w] = "PipeCompress"
    /\ ~pipeDone[w]
    /\ ~pipeInFull[w]
    /\ pipeInFull' = [pipeInFull EXCEPT ![w] = TRUE]
    /\ UNCHANGED <<narObjects, narinfoTarget, wState, wRetries, pipeOutFull, pipeDone, readerSawDangling>>

\* Child (`zstd`) consumes stdin and fills stdout buffer.
PipeChildProcess(w) ==
    /\ wState[w] = "PipeCompress"
    /\ pipeInFull[w]
    /\ ~pipeOutFull[w]
    /\ pipeInFull' = [pipeInFull EXCEPT ![w] = FALSE]
    /\ pipeOutFull' = [pipeOutFull EXCEPT ![w] = TRUE]
    /\ UNCHANGED <<narObjects, narinfoTarget, wState, wRetries, pipeDone, readerSawDangling>>

\* Parent drains stdout concurrently ONLY when ConcurrentPipe = TRUE!
PipeDrainStdout(w) ==
    /\ wState[w] = "PipeCompress"
    /\ ConcurrentPipe = TRUE
    /\ pipeOutFull[w]
    /\ pipeOutFull' = [pipeOutFull EXCEPT ![w] = FALSE]
    /\ pipeDone' = [pipeDone EXCEPT ![w] = TRUE]
    /\ wState' = [wState EXCEPT ![w] = "PutFirst"]
    /\ UNCHANGED <<narObjects, narinfoTarget, wRetries, pipeInFull, readerSawDangling>>

\* First S3 PUT (`nar/<w>.nar.zst` when UploadNarFirst = TRUE; `<hash>.narinfo` when FALSE).
PutFirstOk(w) ==
    /\ wState[w] = "PutFirst"
    /\ IF UploadNarFirst
       THEN /\ narObjects' = narObjects \cup {w}
            /\ UNCHANGED narinfoTarget
       ELSE /\ narinfoTarget' = w
            /\ UNCHANGED narObjects
    /\ wState' = [wState EXCEPT ![w] = "PutSecond"]
    /\ wRetries' = [wRetries EXCEPT ![w] = 0]
    /\ UNCHANGED <<pipeInFull, pipeOutFull, pipeDone, readerSawDangling>>

\* Transient 429/503/timeout on first PUT: retry with fresh SigV4 timestamp up to MaxRetries.
PutFirstRetry(w) ==
    /\ wState[w] = "PutFirst"
    /\ wRetries[w] < MaxRetries
    /\ wRetries' = [wRetries EXCEPT ![w] = @ + 1]
    /\ UNCHANGED <<narObjects, narinfoTarget, wState, pipeInFull, pipeOutFull, pipeDone, readerSawDangling>>

\* Permanent failure or runner cancellation during first PUT.
PutFirstFail(w) ==
    /\ wState[w] = "PutFirst"
    /\ wState' = [wState EXCEPT ![w] = "Failed"]
    /\ UNCHANGED <<narObjects, narinfoTarget, wRetries, pipeInFull, pipeOutFull, pipeDone, readerSawDangling>>

\* Second S3 PUT (`<hash>.narinfo` when UploadNarFirst = TRUE; `nar/<w>.nar.zst` when FALSE).
PutSecondOk(w) ==
    /\ wState[w] = "PutSecond"
    /\ IF UploadNarFirst
       THEN /\ narinfoTarget' = w
            /\ UNCHANGED narObjects
       ELSE /\ narObjects' = narObjects \cup {w}
            /\ UNCHANGED narinfoTarget
    /\ wState' = [wState EXCEPT ![w] = "Done"]
    /\ UNCHANGED <<wRetries, pipeInFull, pipeOutFull, pipeDone, readerSawDangling>>

PutSecondRetry(w) ==
    /\ wState[w] = "PutSecond"
    /\ wRetries[w] < MaxRetries
    /\ wRetries' = [wRetries EXCEPT ![w] = @ + 1]
    /\ UNCHANGED <<narObjects, narinfoTarget, wState, pipeInFull, pipeOutFull, pipeDone, readerSawDangling>>

\* Worker crashes/times out between first PUT and second PUT (e.g. CI job cancelled).
PutSecondFail(w) ==
    /\ wState[w] = "PutSecond"
    /\ wState' = [wState EXCEPT ![w] = "Failed"]
    /\ UNCHANGED <<narObjects, narinfoTarget, wRetries, pipeInFull, pipeOutFull, pipeDone, readerSawDangling>>

\* External Nix/jix reader fetches `<hash>.narinfo` and immediately checks its referenced NAR.
ReaderFetch ==
    /\ narinfoTarget # "None"
    /\ readerSawDangling' = (narinfoTarget \notin narObjects)
    /\ UNCHANGED <<narObjects, narinfoTarget, wState, wRetries, pipeInFull, pipeOutFull, pipeDone>>

\* Terminal stutter once all workers have finished (Done or Failed).
AllFinished ==
    /\ \A w \in Workers : wState[w] \in {"Done", "Failed"}
    /\ UNCHANGED vars

Next ==
    \/ \E w \in Workers :
        \/ HeadHit(w) \/ HeadMiss(w)
        \/ PipeWriteStdin(w) \/ PipeChildProcess(w) \/ PipeDrainStdout(w)
        \/ PutFirstOk(w) \/ PutFirstRetry(w) \/ PutFirstFail(w)
        \/ PutSecondOk(w) \/ PutSecondRetry(w) \/ PutSecondFail(w)
    \/ ReaderFetch
    \/ AllFinished

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ narObjects \subseteq Workers
    /\ narinfoTarget \in ({"None"} \cup Workers)
    /\ wState \in [Workers -> WorkerStates]
    /\ wRetries \in [Workers -> 0..MaxRetries]
    /\ pipeInFull \in [Workers -> BOOLEAN]
    /\ pipeOutFull \in [Workers -> BOOLEAN]
    /\ pipeDone \in [Workers -> BOOLEAN]
    /\ readerSawDangling \in BOOLEAN

\* Core Safety Promise 1: Bucket NEVER contains a `.narinfo` pointing to a missing NAR.
NoDanglingNarInfo ==
    /\ (narinfoTarget # "None") => (narinfoTarget \in narObjects)
    /\ readerSawDangling = FALSE

\* Core Safety Promise 2: No worker ever hits the bounded-pipe stdin+stdout deadlock.
NoPipeDeadlock ==
    \A w \in Workers :
        ~(wState[w] = "PipeCompress" /\ pipeInFull[w] /\ pipeOutFull[w] /\ ~ConcurrentPipe)

=============================================================================
