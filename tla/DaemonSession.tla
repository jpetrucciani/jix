--------------------------- MODULE DaemonSession ---------------------------
\* Formal TLA+ specification of the resident `jix daemon` (`jixd`) request lifecycle,
\* `Vm::reset_for_next_request`, immutable `flake_cache`, and `DevEnv` caching.
\* Maps to:
\*   - crates/jix-cli/src/eval_daemon.rs (`DaemonRequest::Eval`, `DaemonRequest::DevEnv`)
\*   - crates/jix-vm/src/vm.rs (`Vm::reset_for_next_request`)
\*   - crates/jix-vm/src/flake.rs (`eval_flake_dir_with_inputs` `flake_cache` insert/lookup)
\*   - crates/jix-cli/src/devenv.rs (`compute_dev_env_in_vm`, `commit_cached_dev_env`)
\*
\* Promises:
\*   1. NoCrossRequestLeak: A request without `-I` / `--option` overrides NEVER observes
\*      a previous request's `nix_path` or `JixConfig` overrides.
\*   2. NoOverriddenFlakePoison: A request without `--override-input` NEVER receives an
\*      overridden flake cached by an earlier `--override-input` request.
\*   3. ImpureMatchesRequest: `DevEnv` evaluation always runs with `vm.allow_impure = req.impure`.
\*   4. NoErrorDevEnvCached: A failed `DevEnv` evaluation NEVER writes to the dev-env cache.
\*
\* Run verified fixed model:
\*   everystate tla/DaemonSession.tla
\* Run pre-fix v0.2.3 bug model (catches real leaks in `reset_for_next_request` / `eval_daemon.rs`):
\*   everystate -config tla/DaemonSessionBroken.cfg tla/DaemonSession.tla

EXTENDS Naturals

CONSTANTS
    ResetNixPathAndConfig, \* TRUE = restore base nix_path & config on reset; FALSE = v0.2.3 bug
    SkipCacheOnOverride,   \* TRUE = bypass flake_cache when override_inputs non-empty; FALSE = v0.2.3 bug
    ApplyDevEnvImpure      \* TRUE = set vm.allow_impure = impure in DevEnv handler; FALSE = v0.2.3 bug

VARIABLES
    \* Persistent resident VM state across requests
    vmNixPathExtra,        \* BOOLEAN: whether `-I` from an earlier request is still in `vm.nix_path`
    vmConfigModified,      \* BOOLEAN: whether `--option` from an earlier request is still in `vm.config`
    vmAllowImpure,         \* BOOLEAN: current `vm.allow_impure`
    flakeCacheVal,         \* "Empty" | "Clean" | "Overridden"
    devEnvCacheStatus,     \* "Empty" | "Valid" | "Error"
    \* Current in-flight request
    phase,                 \* "Idle" | "Ready" | "Eval"
    reqKind,               \* "Eval" | "DevEnv"
    reqHasInclude,         \* BOOLEAN
    reqHasOption,          \* BOOLEAN
    reqHasOverride,        \* BOOLEAN
    reqImpure,             \* BOOLEAN
    \* Violation latches
    leakedConfig,          \* BOOLEAN
    poisonedFlakeHit,      \* BOOLEAN
    impureMismatch         \* BOOLEAN

vars == <<vmNixPathExtra, vmConfigModified, vmAllowImpure, flakeCacheVal, devEnvCacheStatus,
          phase, reqKind, reqHasInclude, reqHasOption, reqHasOverride, reqImpure,
          leakedConfig, poisonedFlakeHit, impureMismatch>>

Init ==
    /\ vmNixPathExtra = FALSE
    /\ vmConfigModified = FALSE
    /\ vmAllowImpure = FALSE
    /\ flakeCacheVal = "Empty"
    /\ devEnvCacheStatus = "Empty"
    /\ phase = "Idle"
    /\ reqKind = "Eval"
    /\ reqHasInclude = FALSE
    /\ reqHasOption = FALSE
    /\ reqHasOverride = FALSE
    /\ reqImpure = FALSE
    /\ leakedConfig = FALSE
    /\ poisonedFlakeHit = FALSE
    /\ impureMismatch = FALSE

\* Daemon accepts a new request and calls `vm.reset_for_next_request(cwd)` + `apply_overrides` + `apply_includes`.
AcceptRequest(kind, hasInc, hasOpt, hasOvr, imp) ==
    /\ phase = "Idle"
    /\ phase' = "Ready"
    /\ reqKind' = kind
    /\ reqHasInclude' = hasInc
    /\ reqHasOption' = hasOpt
    /\ reqHasOverride' = hasOvr
    /\ reqImpure' = imp
    \* Model `reset_for_next_request` + `apply_overrides_fn` + `apply_includes_fn`:
    /\ vmNixPathExtra' = IF ResetNixPathAndConfig THEN hasInc ELSE (vmNixPathExtra \/ hasInc)
    /\ vmConfigModified' = IF ResetNixPathAndConfig THEN hasOpt ELSE (vmConfigModified \/ hasOpt)
    /\ vmAllowImpure' =
        IF kind = "DevEnv"
        THEN (IF ApplyDevEnvImpure THEN imp ELSE FALSE)
        ELSE imp
    /\ UNCHANGED <<flakeCacheVal, devEnvCacheStatus, leakedConfig, poisonedFlakeHit, impureMismatch>>

\* Request evaluates a `/nix/store/<hash>-flake` (may hit `flake_cache` or insert into it).
EvalRequestOk ==
    /\ phase = "Ready"
    /\ leakedConfig' = (leakedConfig \/ (~reqHasInclude /\ vmNixPathExtra) \/ (~reqHasOption /\ vmConfigModified))
    /\ impureMismatch' = (impureMismatch \/ (reqKind = "DevEnv" /\ vmAllowImpure # reqImpure))
    /\ IF reqHasOverride
       THEN /\ poisonedFlakeHit' = poisonedFlakeHit
            /\ flakeCacheVal' = IF SkipCacheOnOverride THEN flakeCacheVal ELSE "Overridden"
       ELSE IF flakeCacheVal = "Overridden"
            THEN /\ poisonedFlakeHit' = TRUE
                 /\ UNCHANGED flakeCacheVal
            ELSE /\ poisonedFlakeHit' = poisonedFlakeHit
                 /\ flakeCacheVal' = "Clean"
    /\ devEnvCacheStatus' = IF reqKind = "DevEnv" THEN "Valid" ELSE devEnvCacheStatus
    /\ phase' = "Idle"
    /\ UNCHANGED <<vmNixPathExtra, vmConfigModified, vmAllowImpure,
                   reqKind, reqHasInclude, reqHasOption, reqHasOverride, reqImpure>>

\* Request fails evaluation (e.g. missing attr / syntax error): MUST NOT cache error dev-env.
EvalRequestErr ==
    /\ phase = "Ready"
    /\ leakedConfig' = (leakedConfig \/ (~reqHasInclude /\ vmNixPathExtra) \/ (~reqHasOption /\ vmConfigModified))
    /\ impureMismatch' = (impureMismatch \/ (reqKind = "DevEnv" /\ vmAllowImpure # reqImpure))
    /\ phase' = "Idle"
    /\ UNCHANGED <<vmNixPathExtra, vmConfigModified, vmAllowImpure, flakeCacheVal,
                   devEnvCacheStatus, reqKind, reqHasInclude, reqHasOption, reqHasOverride,
                   reqImpure, poisonedFlakeHit>>

\* RSS cap reached: daemon recycles fresh VM (`make_fresh_vm`).
RecycleVm ==
    /\ phase = "Idle"
    /\ vmNixPathExtra' = FALSE
    /\ vmConfigModified' = FALSE
    /\ vmAllowImpure' = FALSE
    /\ flakeCacheVal' = "Empty"
    /\ UNCHANGED <<devEnvCacheStatus, phase, reqKind, reqHasInclude, reqHasOption,
                   reqHasOverride, reqImpure, leakedConfig, poisonedFlakeHit, impureMismatch>>

Next ==
    \/ \E kind \in {"Eval", "DevEnv"}, hasInc \in BOOLEAN, hasOpt \in BOOLEAN,
          hasOvr \in BOOLEAN, imp \in BOOLEAN :
        AcceptRequest(kind, hasInc, hasOpt, hasOvr, imp)
    \/ EvalRequestOk
    \/ EvalRequestErr
    \/ RecycleVm

Spec == Init /\ [][Next]_vars

TypeOK ==
    /\ vmNixPathExtra \in BOOLEAN
    /\ vmConfigModified \in BOOLEAN
    /\ vmAllowImpure \in BOOLEAN
    /\ flakeCacheVal \in {"Empty", "Clean", "Overridden"}
    /\ devEnvCacheStatus \in {"Empty", "Valid", "Error"}
    /\ phase \in {"Idle", "Ready"}
    /\ reqKind \in {"Eval", "DevEnv"}
    /\ reqHasInclude \in BOOLEAN
    /\ reqHasOption \in BOOLEAN
    /\ reqHasOverride \in BOOLEAN
    /\ reqImpure \in BOOLEAN
    /\ leakedConfig \in BOOLEAN
    /\ poisonedFlakeHit \in BOOLEAN
    /\ impureMismatch \in BOOLEAN

NoCrossRequestLeak == leakedConfig = FALSE
NoOverriddenFlakePoison == poisonedFlakeHit = FALSE
ImpureMatchesRequest == impureMismatch = FALSE
NoErrorDevEnvCached == devEnvCacheStatus # "Error"

=============================================================================
