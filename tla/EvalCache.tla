---------------------------- MODULE EvalCache ----------------------------
\* Formal TLA+ specification of jix-cache's VFS-traced persistent evaluation cache.
\* Maps to: crates/jix-cache/src/lib.rs (`TracedVfs::read_file`, `EvalCache::commit`, `EvalCache::lookup`).
\*
\* Promise: A cache lookup NEVER returns a result computed from stale file contents,
\* even when files are modified externally while an evaluation is in progress.
\*
\* Run verified fixed model (hash-at-read):
\*   everystate tla/EvalCache.tla
\* Run broken mutation (hash-at-commit):
\*   everystate -config tla/EvalCacheBroken.cfg tla/EvalCache.tla

EXTENDS Naturals

CONSTANTS
    Files,          \* e.g. {f1, f2}
    MaxVersion,     \* e.g. 2
    HashAtRead      \* TRUE = hash exact bytes read during eval; FALSE = re-hash disk files at commit time

VARIABLES
    diskVer,        \* [Files -> 1..MaxVersion] current version on disk
    evalPhase,      \* "Idle" | "Running"
    readVer,        \* [Files -> 0..MaxVersion] actual version observed by in-flight eval (0 = unread)
    recordedHash,   \* [Files -> 0..MaxVersion] hash stored in the eval's VFS dependency trace
    cachePresent,   \* BOOLEAN: whether a cache entry exists in redb
    cacheKey,       \* [Files -> 0..MaxVersion] dependency fingerprint stored in redb
    cacheVal,       \* [Files -> 0..MaxVersion] the true file versions the cached result was computed from
    lastLookupStale \* BOOLEAN: set TRUE if a cache lookup ever hits with a stale result

vars == <<diskVer, evalPhase, readVer, recordedHash, cachePresent, cacheKey, cacheVal, lastLookupStale>>

Init ==
    /\ diskVer = [f \in Files |-> 1]
    /\ evalPhase = "Idle"
    /\ readVer = [f \in Files |-> 0]
    /\ recordedHash = [f \in Files |-> 0]
    /\ cachePresent = FALSE
    /\ cacheKey = [f \in Files |-> 0]
    /\ cacheVal = [f \in Files |-> 0]
    /\ lastLookupStale = FALSE

\* External editor modifies file `f` on disk at any time.
ModifyFile(f) ==
    /\ diskVer[f] < MaxVersion
    /\ diskVer' = [diskVer EXCEPT ![f] = @ + 1]
    /\ UNCHANGED <<evalPhase, readVer, recordedHash, cachePresent, cacheKey, cacheVal, lastLookupStale>>

\* Begin a cold evaluation.
StartEval ==
    /\ evalPhase = "Idle"
    /\ evalPhase' = "Running"
    /\ readVer' = [f \in Files |-> 0]
    /\ recordedHash' = [f \in Files |-> 0]
    /\ UNCHANGED <<diskVer, cachePresent, cacheKey, cacheVal, lastLookupStale>>

\* Evaluator reads file `f` through TracedVfs.
\* Fixed (HashAtRead = TRUE): hashes the exact bytes returned to the evaluator.
\* Broken (HashAtRead = FALSE): only records that `f` was read; hashes disk at commit time.
ReadFile(f) ==
    /\ evalPhase = "Running"
    /\ readVer[f] = 0
    /\ readVer' = [readVer EXCEPT ![f] = diskVer[f]]
    /\ recordedHash' = IF HashAtRead
                       THEN [recordedHash EXCEPT ![f] = diskVer[f]]
                       ELSE recordedHash
    /\ UNCHANGED <<diskVer, evalPhase, cachePresent, cacheKey, cacheVal, lastLookupStale>>

\* Evaluator finishes after reading all files and commits to redb.
CommitCache ==
    /\ evalPhase = "Running"
    /\ \A f \in Files : readVer[f] > 0
    /\ evalPhase' = "Idle"
    /\ cachePresent' = TRUE
    /\ cacheKey' = IF HashAtRead THEN recordedHash ELSE diskVer
    /\ cacheVal' = readVer
    /\ UNCHANGED <<diskVer, readVer, recordedHash, lastLookupStale>>

\* Warm CLI invocation checks redb cache against current disk file hashes.
CacheLookup ==
    /\ cachePresent = TRUE
    /\ IF cacheKey = diskVer
       THEN lastLookupStale' = (cacheVal # diskVer)
       ELSE UNCHANGED lastLookupStale
    /\ UNCHANGED <<diskVer, evalPhase, readVer, recordedHash, cachePresent, cacheKey, cacheVal>>

Next ==
    \/ \E f \in Files : ModifyFile(f) \/ ReadFile(f)
    \/ StartEval
    \/ CommitCache
    \/ CacheLookup

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ diskVer \in [Files -> 1..MaxVersion]
    /\ evalPhase \in {"Idle", "Running"}
    /\ readVer \in [Files -> 0..MaxVersion]
    /\ recordedHash \in [Files -> 0..MaxVersion]
    /\ cachePresent \in BOOLEAN
    /\ cacheKey \in [Files -> 0..MaxVersion]
    /\ cacheVal \in [Files -> 0..MaxVersion]
    /\ lastLookupStale \in BOOLEAN

\* Core Safety Promise: Cache lookup NEVER returns a result computed from stale file versions.
NoStaleCacheHit == lastLookupStale = FALSE

\* Stronger structural invariant: Stored cache key always matches the true evaluated versions.
CacheEntrySound == cachePresent => (cacheKey = cacheVal)

=============================================================================
