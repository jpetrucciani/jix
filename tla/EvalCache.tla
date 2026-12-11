---------------------------- MODULE EvalCache ----------------------------
\* Formal TLA+ specification of jix-cache's VFS-traced persistent evaluation cache
\* and CLI L2 cache key isolation (`jix eval --cache`, `jix fmt --cache`, `devenv`).
\* Maps to:
\*   - crates/jix-cache/src/lib.rs (`TracedVfs::read_file`, `EvalCache::commit`, `EvalCache::lookup`)
\*   - crates/jix-cli/src/main.rs (`build_eval_l2_key`)
\*   - crates/jix-cli/src/nix_compat.rs (`build_fmt_l2_key`)
\*
\* Promises:
\*   1. A cache lookup NEVER returns a result computed from stale file contents,
\*      even when files are modified externally while an evaluation is in progress.
\*   2. A cache lookup in evaluation context `c` (cwd, --override-input, --impure,
\*      --arg/--argstr, -I, --option, NIX_PATH) NEVER hits an entry produced in a
\*      different context `c' # c`.
\*
\* Run verified fixed model (hash-at-read + context-qualified L2 key):
\*   everystate tla/EvalCache.tla
\* Run broken mutation 1 (hash-at-commit):
\*   everystate -config tla/EvalCacheBroken.cfg tla/EvalCache.tla
\* Run broken mutation 2 (cwd/flag omitted from L2 key):
\*   everystate -config tla/EvalCacheBrokenKey.cfg tla/EvalCache.tla

EXTENDS Naturals

CONSTANTS
    Files,                \* e.g. {f1, f2}
    Contexts,             \* e.g. {c1, c2} (distinct cwd / CLI flag contexts)
    MaxVersion,           \* e.g. 2
    HashAtRead,           \* TRUE = hash exact bytes read during eval; FALSE = re-hash disk files at commit time
    IncludeContextInKey   \* TRUE = L2 key includes canonical cwd + flags; FALSE = relative key only

VARIABLES
    diskVer,              \* [Files -> 1..MaxVersion] current version on disk
    evalPhase,            \* "Idle" | "Running"
    evalCtx,              \* Contexts: active evaluation's context (cwd + CLI flags)
    readVer,              \* [Files -> 0..MaxVersion] actual version observed by in-flight eval (0 = unread)
    recordedHash,         \* [Files -> 0..MaxVersion] hash stored in the eval's VFS dependency trace
    cachePresent,         \* BOOLEAN: whether a cache entry exists
    cacheKey,             \* [Files -> 0..MaxVersion] dependency fingerprint stored in entry
    cacheKeyCtx,          \* Contexts: context encoded in the cache key (if IncludeContextInKey)
    cacheVal,             \* [Files -> 0..MaxVersion] the true file versions the cached result was computed from
    cacheValCtx,          \* Contexts: the true context the cached result was computed in
    lastLookupStale,      \* BOOLEAN: set TRUE if a cache lookup ever hits with a stale file version
    lastLookupCrossCtx    \* BOOLEAN: set TRUE if a cache lookup ever hits an entry from a different context

vars == <<diskVer, evalPhase, evalCtx, readVer, recordedHash, cachePresent,
          cacheKey, cacheKeyCtx, cacheVal, cacheValCtx, lastLookupStale, lastLookupCrossCtx>>

AnyCtx == CHOOSE c \in Contexts : TRUE

Init ==
    /\ diskVer = [f \in Files |-> 1]
    /\ evalPhase = "Idle"
    /\ evalCtx = AnyCtx
    /\ readVer = [f \in Files |-> 0]
    /\ recordedHash = [f \in Files |-> 0]
    /\ cachePresent = FALSE
    /\ cacheKey = [f \in Files |-> 0]
    /\ cacheKeyCtx = AnyCtx
    /\ cacheVal = [f \in Files |-> 0]
    /\ cacheValCtx = AnyCtx
    /\ lastLookupStale = FALSE
    /\ lastLookupCrossCtx = FALSE

\* External editor modifies file `f` on disk at any time.
ModifyFile(f) ==
    /\ diskVer[f] < MaxVersion
    /\ diskVer' = [diskVer EXCEPT ![f] = @ + 1]
    /\ UNCHANGED <<evalPhase, evalCtx, readVer, recordedHash, cachePresent,
                   cacheKey, cacheKeyCtx, cacheVal, cacheValCtx, lastLookupStale, lastLookupCrossCtx>>

\* Begin a cold evaluation in context `c` (cwd + CLI overrides).
StartEval(c) ==
    /\ evalPhase = "Idle"
    /\ evalPhase' = "Running"
    /\ evalCtx' = c
    /\ readVer' = [f \in Files |-> 0]
    /\ recordedHash' = [f \in Files |-> 0]
    /\ UNCHANGED <<diskVer, cachePresent, cacheKey, cacheKeyCtx, cacheVal, cacheValCtx,
                   lastLookupStale, lastLookupCrossCtx>>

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
    /\ UNCHANGED <<diskVer, evalPhase, evalCtx, cachePresent, cacheKey, cacheKeyCtx,
                   cacheVal, cacheValCtx, lastLookupStale, lastLookupCrossCtx>>

\* Evaluator finishes after reading all files and commits to the L2 cache.
CommitCache ==
    /\ evalPhase = "Running"
    /\ \A f \in Files : readVer[f] > 0
    /\ evalPhase' = "Idle"
    /\ cachePresent' = TRUE
    /\ cacheKey' = IF HashAtRead THEN recordedHash ELSE diskVer
    /\ cacheKeyCtx' = evalCtx
    /\ cacheVal' = readVer
    /\ cacheValCtx' = evalCtx
    /\ UNCHANGED <<diskVer, evalCtx, readVer, recordedHash, lastLookupStale, lastLookupCrossCtx>>

\* Warm CLI invocation in context `c` checks L2 cache against key + current disk file hashes.
\* Fixed (IncludeContextInKey = TRUE): lookup matches only when `cacheKeyCtx = c`.
\* Broken (IncludeContextInKey = FALSE): lookup ignores `c` (e.g. relative `.#default` key).
CacheLookup(c) ==
    /\ cachePresent = TRUE
    /\ LET keyMatches == IF IncludeContextInKey
                         THEN (cacheKeyCtx = c /\ cacheKey = diskVer)
                         ELSE (cacheKey = diskVer)
       IN IF keyMatches
          THEN /\ lastLookupStale' = (cacheVal # diskVer)
               /\ lastLookupCrossCtx' = (cacheValCtx # c)
          ELSE UNCHANGED <<lastLookupStale, lastLookupCrossCtx>>
    /\ UNCHANGED <<diskVer, evalPhase, evalCtx, readVer, recordedHash, cachePresent,
                   cacheKey, cacheKeyCtx, cacheVal, cacheValCtx>>

Next ==
    \/ \E f \in Files : ModifyFile(f) \/ ReadFile(f)
    \/ \E c \in Contexts : StartEval(c) \/ CacheLookup(c)
    \/ CommitCache

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ diskVer \in [Files -> 1..MaxVersion]
    /\ evalPhase \in {"Idle", "Running"}
    /\ evalCtx \in Contexts
    /\ readVer \in [Files -> 0..MaxVersion]
    /\ recordedHash \in [Files -> 0..MaxVersion]
    /\ cachePresent \in BOOLEAN
    /\ cacheKey \in [Files -> 0..MaxVersion]
    /\ cacheKeyCtx \in Contexts
    /\ cacheVal \in [Files -> 0..MaxVersion]
    /\ cacheValCtx \in Contexts
    /\ lastLookupStale \in BOOLEAN
    /\ lastLookupCrossCtx \in BOOLEAN

\* Core Safety Promise 1: Cache lookup NEVER returns a result computed from stale file versions.
NoStaleCacheHit == lastLookupStale = FALSE

\* Core Safety Promise 2: Cache lookup NEVER returns a result computed in another cwd / flag context.
NoCrossContextCacheHit == lastLookupCrossCtx = FALSE

\* Stronger structural invariant: Stored cache key always matches the true evaluated versions & context.
CacheEntrySound == cachePresent => (cacheKey = cacheVal /\ cacheKeyCtx = cacheValCtx)

=============================================================================
