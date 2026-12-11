--------------------------- MODULE FleetDeploy ---------------------------
\* Formal TLA+ specification of `jix fleet apply` per-host deployment,
\* activation, health-check, and `--rollback-on-fail` state machine.
\*
\* Maps to:
\*   - crates/jix-cli/src/fleet.rs (`execute_fleet_apply`, `deploy_single_fleet_host`)
\*   - crates/jix-cli/src/rebuild.rs (`build_remote_system_activation_commands`)
\*   - crates/jix-cli/src/deploy.rs (`build_rollback_commands`)
\*
\* Promises:
\*   1. NeverActivateBeforeStoreReady: A host never sets its profile or runs
\*      `switch-to-configuration` before its target system path is valid on target.
\*   2. NonActivatingNeverMutates: Non-activating actions (`build` / `dry-build`)
\*      NEVER modify the boot profile, live system, or trigger a rollback.
\*   3. TestNeverTouchesBootProfile: `--action test` NEVER modifies `/nix/var/nix/profiles/system`
\*      (even on failure + rollback).
\*   4. BootNeverRestartsLiveSystem: `--action boot` NEVER switches/restarts the
\*      live running system (even on failure + rollback).
\*   5. RollbackRestoresCleanState: Whenever rollback succeeds, both `bootProfile`
\*      and `liveSystem` are back at `"old"`.
\*   6. SuccessImpliesVerifiedTarget: A host reports `outcome = "ok"` only when
\*      target is valid in store, action effects succeeded, and any health check passed.
\*   7. EventuallyAllFinish: Every host eventually terminates (no stuck states).
\*
\* Run verified fixed model:
\*   everystate tla/FleetDeploy.tla
\* Run broken model (reproduces pre-fix action-unaware rollback & rollback-when-unmutated):
\*   everystate -config tla/FleetDeployBroken.cfg tla/FleetDeploy.tla

EXTENDS FiniteSets, Naturals

CONSTANTS
    Hosts,                    \* e.g. {h1, h2}
    GuardNonActivating,       \* TRUE = never run health-check or rollback for non-activating actions
    ActionAwareRollback,      \* TRUE = rollback matches action (boot->boot, test->test, switch->switch); FALSE = always Switch
    SkipRollbackIfUnmutated   \* TRUE = skip rollback if profile & live were not mutated; FALSE = always roll back on act fail

Actions == {"switch", "boot", "test", "build"}
Phases  == {
    "Init",
    "StoreSync",
    "SetProfile",
    "Activate",
    "HealthCheck",
    "RollbackProfile",
    "RollbackActivate",
    "Done"
}

VARIABLES
    action,          \* global deploy action chosen for this `jix fleet apply` run
    healthEnabled,   \* BOOLEAN: whether `--health-cmd` is configured
    rollbackEnabled, \* BOOLEAN: whether `--rollback-on-fail` is enabled
    phase,           \* [Hosts -> Phases]
    storeHasTarget,  \* [Hosts -> BOOLEAN]
    bootProfile,     \* [Hosts -> {"old", "new"}]
    liveSystem,      \* [Hosts -> {"old", "new", "partial"}]
    mutated,         \* [Hosts -> BOOLEAN] whether any mutating step succeeded on host
    healthPassed,    \* [Hosts -> BOOLEAN]
    rollbackState,   \* [Hosts -> {"none", "ok", "failed"}]
    outcome,         \* [Hosts -> {"pending", "ok", "failed"}]
    invalidActOrder  \* BOOLEAN violation latch

vars == <<
    action, healthEnabled, rollbackEnabled,
    phase, storeHasTarget, bootProfile, liveSystem,
    mutated, healthPassed, rollbackState, outcome, invalidActOrder
>>

UpdatesProfile(act) == act \in {"switch", "boot"}
SwitchesLive(act)   == act \in {"switch", "test"}

Init ==
    /\ action \in Actions
    /\ healthEnabled \in BOOLEAN
    /\ rollbackEnabled \in BOOLEAN
    /\ phase = [h \in Hosts |-> "Init"]
    /\ storeHasTarget = [h \in Hosts |-> FALSE]
    /\ bootProfile = [h \in Hosts |-> "old"]
    /\ liveSystem = [h \in Hosts |-> "old"]
    /\ mutated = [h \in Hosts |-> FALSE]
    /\ healthPassed = [h \in Hosts |-> FALSE]
    /\ rollbackState = [h \in Hosts |-> "none"]
    /\ outcome = [h \in Hosts |-> "pending"]
    /\ invalidActOrder = FALSE

\* Phase 1 start: `deploy_single_fleet_host` begins build-on-target or closure push.
StartStoreSync(h) ==
    /\ phase[h] = "Init"
    /\ phase' = [phase EXCEPT ![h] = "StoreSync"]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, storeHasTarget, bootProfile,
                   liveSystem, mutated, healthPassed, rollbackState, outcome, invalidActOrder>>

\* Phase 1 ok: target system closure is now valid on host `h` (via `buildOnTarget` or `push`).
StoreSyncOk(h) ==
    /\ phase[h] = "StoreSync"
    /\ storeHasTarget' = [storeHasTarget EXCEPT ![h] = TRUE]
    /\ phase' = [phase EXCEPT ![h] =
         IF UpdatesProfile(action) THEN "SetProfile" ELSE "Activate"]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, bootProfile, liveSystem,
                   mutated, healthPassed, rollbackState, outcome, invalidActOrder>>

\* Phase 1 fail: build or push failed -> host terminates failed without activating.
StoreSyncFail(h) ==
    /\ phase[h] = "StoreSync"
    /\ phase' = [phase EXCEPT ![h] = "Done"]
    /\ outcome' = [outcome EXCEPT ![h] = "failed"]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, storeHasTarget, bootProfile,
                   liveSystem, mutated, healthPassed, rollbackState, invalidActOrder>>

\* Phase 2a ok: `nix-env -p /nix/var/nix/profiles/system --set <new>` succeeds.
SetProfileOk(h) ==
    /\ phase[h] = "SetProfile"
    /\ invalidActOrder' = (invalidActOrder \/ ~storeHasTarget[h])
    /\ bootProfile' = [bootProfile EXCEPT ![h] = "new"]
    /\ mutated' = [mutated EXCEPT ![h] = TRUE]
    /\ phase' = [phase EXCEPT ![h] = "Activate"]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, storeHasTarget, liveSystem,
                   healthPassed, rollbackState, outcome>>

\* Phase 2a fail: `nix-env --set` failed before mutating the profile.
SetProfileFail(h) ==
    /\ phase[h] = "SetProfile"
    /\ outcome' = [outcome EXCEPT ![h] = "failed"]
    /\ IF rollbackEnabled /\ (~SkipRollbackIfUnmutated \/ mutated[h])
       THEN phase' = [phase EXCEPT ![h] = "RollbackProfile"]
       ELSE phase' = [phase EXCEPT ![h] = "Done"]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, storeHasTarget, bootProfile,
                   liveSystem, mutated, healthPassed, rollbackState, invalidActOrder>>

\* Phase 2b ok: `<new>/bin/switch-to-configuration <action>` succeeds (no-op for `build`).
ActivateOk(h) ==
    /\ phase[h] = "Activate"
    /\ invalidActOrder' = (invalidActOrder \/ ~storeHasTarget[h])
    /\ liveSystem' = [liveSystem EXCEPT ![h] =
         IF SwitchesLive(action) THEN "new" ELSE liveSystem[h]]
    /\ mutated' = [mutated EXCEPT ![h] =
         IF action = "build" THEN mutated[h] ELSE TRUE]
    /\ IF healthEnabled /\ (~GuardNonActivating \/ action # "build")
       THEN /\ phase' = [phase EXCEPT ![h] = "HealthCheck"]
            /\ UNCHANGED outcome
       ELSE /\ phase' = [phase EXCEPT ![h] = "Done"]
            /\ outcome' = [outcome EXCEPT ![h] = "ok"]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, storeHasTarget, bootProfile,
                   healthPassed, rollbackState>>

\* Phase 2b fail: `<new>/bin/switch-to-configuration <action>` failed (possibly partially applied).
ActivateFail(h) ==
    /\ phase[h] = "Activate"
    /\ action # "build"
    /\ liveSystem' = [liveSystem EXCEPT ![h] =
         IF SwitchesLive(action) THEN "partial" ELSE liveSystem[h]]
    /\ mutated' = [mutated EXCEPT ![h] = TRUE]
    /\ outcome' = [outcome EXCEPT ![h] = "failed"]
    /\ LET shouldRollback == rollbackEnabled
           nextPhase ==
             IF ~shouldRollback THEN "Done"
             ELSE IF ActionAwareRollback /\ action = "test" THEN "RollbackActivate"
             ELSE "RollbackProfile"
       IN phase' = [phase EXCEPT ![h] = nextPhase]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, storeHasTarget, bootProfile,
                   healthPassed, rollbackState, invalidActOrder>>

\* Phase 3 ok: `--health-cmd` passed.
HealthCheckOk(h) ==
    /\ phase[h] = "HealthCheck"
    /\ healthPassed' = [healthPassed EXCEPT ![h] = TRUE]
    /\ outcome' = [outcome EXCEPT ![h] = "ok"]
    /\ phase' = [phase EXCEPT ![h] = "Done"]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, storeHasTarget, bootProfile,
                   liveSystem, mutated, rollbackState, invalidActOrder>>

\* Phase 3 fail: `--health-cmd` failed -> optionally trigger rollback.
HealthCheckFail(h) ==
    /\ phase[h] = "HealthCheck"
    /\ outcome' = [outcome EXCEPT ![h] = "failed"]
    /\ LET shouldRollback ==
             /\ rollbackEnabled
             /\ (~GuardNonActivating \/ action # "build")
             /\ (~SkipRollbackIfUnmutated \/ mutated[h])
           nextPhase ==
             IF ~shouldRollback THEN "Done"
             ELSE IF ActionAwareRollback /\ action = "test" THEN "RollbackActivate"
             ELSE "RollbackProfile"
       IN phase' = [phase EXCEPT ![h] = nextPhase]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, storeHasTarget, bootProfile,
                   liveSystem, mutated, healthPassed, rollbackState, invalidActOrder>>

\* Phase 4a ok: rollback restores `/nix/var/nix/profiles/system` to `"old"`.
RollbackProfileOk(h) ==
    /\ phase[h] = "RollbackProfile"
    /\ bootProfile' = [bootProfile EXCEPT ![h] = "old"]
    /\ phase' = [phase EXCEPT ![h] = "RollbackActivate"]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, storeHasTarget, liveSystem,
                   mutated, healthPassed, rollbackState, outcome, invalidActOrder>>

\* Phase 4a fail: rollback `nix-env --set` failed.
RollbackProfileFail(h) ==
    /\ phase[h] = "RollbackProfile"
    /\ rollbackState' = [rollbackState EXCEPT ![h] = "failed"]
    /\ phase' = [phase EXCEPT ![h] = "Done"]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, storeHasTarget, bootProfile,
                   liveSystem, mutated, healthPassed, outcome, invalidActOrder>>

\* Phase 4b ok: rollback runs `<old>/bin/switch-to-configuration <rollbackAction>`.
\* When `ActionAwareRollback = FALSE`, rollback unconditionally runs `switch` (restarting
\* live services even on `boot` or `dry-activate`!).
RollbackActivateOk(h) ==
    /\ phase[h] = "RollbackActivate"
    /\ LET rbSwitchesLive ==
             IF ActionAwareRollback THEN SwitchesLive(action) ELSE TRUE
       IN liveSystem' = [liveSystem EXCEPT ![h] =
             IF rbSwitchesLive THEN "old" ELSE liveSystem[h]]
    /\ rollbackState' = [rollbackState EXCEPT ![h] = "ok"]
    /\ phase' = [phase EXCEPT ![h] = "Done"]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, storeHasTarget, bootProfile,
                   mutated, healthPassed, outcome, invalidActOrder>>

\* Phase 4b fail: rollback `switch-to-configuration` failed.
RollbackActivateFail(h) ==
    /\ phase[h] = "RollbackActivate"
    /\ rollbackState' = [rollbackState EXCEPT ![h] = "failed"]
    /\ phase' = [phase EXCEPT ![h] = "Done"]
    /\ UNCHANGED <<action, healthEnabled, rollbackEnabled, storeHasTarget, bootProfile,
                   liveSystem, mutated, healthPassed, outcome, invalidActOrder>>

\* Terminal stutter once every host is Done.
AllDone ==
    /\ \A h \in Hosts : phase[h] = "Done"
    /\ UNCHANGED vars

Next ==
    \/ \E h \in Hosts :
         \/ StartStoreSync(h)
         \/ StoreSyncOk(h)
         \/ StoreSyncFail(h)
         \/ SetProfileOk(h)
         \/ SetProfileFail(h)
         \/ ActivateOk(h)
         \/ ActivateFail(h)
         \/ HealthCheckOk(h)
         \/ HealthCheckFail(h)
         \/ RollbackProfileOk(h)
         \/ RollbackProfileFail(h)
         \/ RollbackActivateOk(h)
         \/ RollbackActivateFail(h)
    \/ AllDone

Spec ==
    Init /\ [][Next]_vars
    /\ \A h \in Hosts :
         /\ WF_vars(StartStoreSync(h))
         /\ WF_vars(StoreSyncOk(h) \/ StoreSyncFail(h))
         /\ WF_vars(SetProfileOk(h) \/ SetProfileFail(h))
         /\ WF_vars(ActivateOk(h) \/ ActivateFail(h))
         /\ WF_vars(HealthCheckOk(h) \/ HealthCheckFail(h))
         /\ WF_vars(RollbackProfileOk(h) \/ RollbackProfileFail(h))
         /\ WF_vars(RollbackActivateOk(h) \/ RollbackActivateFail(h))

\* ==================== Safety Invariants ====================

TypeOK ==
    /\ action \in Actions
    /\ healthEnabled \in BOOLEAN
    /\ rollbackEnabled \in BOOLEAN
    /\ phase \in [Hosts -> Phases]
    /\ storeHasTarget \in [Hosts -> BOOLEAN]
    /\ bootProfile \in [Hosts -> {"old", "new"}]
    /\ liveSystem \in [Hosts -> {"old", "new", "partial"}]
    /\ mutated \in [Hosts -> BOOLEAN]
    /\ healthPassed \in [Hosts -> BOOLEAN]
    /\ rollbackState \in [Hosts -> {"none", "ok", "failed"}]
    /\ outcome \in [Hosts -> {"pending", "ok", "failed"}]
    /\ invalidActOrder \in BOOLEAN

NeverActivateBeforeStoreReady == ~invalidActOrder

\* Non-activating actions (`build` / `dry-build`) MUST NEVER mutate profile, live system, or roll back!
NonActivatingNeverMutates ==
    (action = "build") =>
        \A h \in Hosts :
            /\ bootProfile[h] = "old"
            /\ liveSystem[h] = "old"
            /\ rollbackState[h] = "none"
            /\ phase[h] \notin {"HealthCheck", "RollbackProfile", "RollbackActivate"}

\* `--action test` MUST NEVER modify `/nix/var/nix/profiles/system` (even during rollback).
TestNeverTouchesBootProfile ==
    (action = "test") =>
        \A h \in Hosts :
            /\ bootProfile[h] = "old"
            /\ phase[h] # "RollbackProfile"

\* `--action boot` MUST NEVER modify live running services (even during rollback).
BootNeverRestartsLiveSystem ==
    (action = "boot") =>
        \A h \in Hosts :
            /\ liveSystem[h] = "old"
            /\ (phase[h] = "RollbackActivate" => ActionAwareRollback)

\* No wasted rollback when nothing on the host was actually mutated.
NoRollbackWhenUnmutated ==
    \A h \in Hosts :
        (phase[h] \in {"RollbackProfile", "RollbackActivate"} \/ rollbackState[h] # "none")
            => mutated[h]

\* Whenever rollback completes cleanly, both boot profile and live system are restored to "old".
RollbackRestoresCleanState ==
    \A h \in Hosts :
        (rollbackState[h] = "ok") =>
            (bootProfile[h] = "old" /\ liveSystem[h] = "old")

\* A host reports `outcome = "ok"` iff target is in store, expected state applied, and health passed.
SuccessImpliesVerifiedTarget ==
    \A h \in Hosts :
        (outcome[h] = "ok") =>
            /\ storeHasTarget[h]
            /\ (UpdatesProfile(action) => bootProfile[h] = "new")
            /\ (SwitchesLive(action) => liveSystem[h] = "new")
            /\ ((healthEnabled /\ action # "build") => healthPassed[h])

\* ==================== Liveness ====================

EventuallyAllFinish == <>(\A h \in Hosts : phase[h] = "Done")

=============================================================================
