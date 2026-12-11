----------------------------- MODULE ProfileOps -----------------------------
\* Formal TLA+ specification of `jix profile` generation mutations, GC-root
\* registration, rollback, and `wipe-history`.
\* Maps to: crates/jix-cli/src/profile.rs (`run_add`, `run_remove`, `run_upgrade`,
\*          `create_and_switch_generation`, `run_rollback`, `run_wipe_history`).
\*
\* Promises:
\*   1. NoLostUpdates: Two concurrent `jix profile add` processes adding distinct
\*      packages NEVER overwrite each other's manifest entries; when both finish,
\*      both packages are present in the live profile manifest.
\*   2. NoGenNumberCollision: Concurrent profile mutations never overwrite the same
\*      `profile-<N>-link` with different store paths.
\*   3. CurrentLinkNeverDangling: The active `profile` symlink always points to an
\*      existing `profile-<N>-link` whose store object has not been garbage-collected.
\*   4. LiveProfileRooted: Whenever `profile` points to generation `g`, `g`'s store
\*      path is protected by an indirect GC root registered with `nix-daemon`.
\*
\* Run verified fixed model:
\*   everystate -workers auto tla/ProfileOps.tla
\* Run pre-fix unlocked model (catches lost updates, gen collision & dangling link):
\*   everystate -config tla/ProfileOpsBroken.cfg tla/ProfileOps.tla

EXTENDS Naturals, FiniteSets

CONSTANTS
    Actors,                     \* e.g. {a1, a2}
    UseProfileLock,             \* TRUE = flock serializes reload+commit+rollback+wipe; FALSE = unlocked bug
    RegisterRootBeforeSwitch    \* TRUE = fail-loud add_indirect_root before switching profile symlink; FALSE = ignored/late

VARIABLES
    \* On-disk profile filesystem & nix-daemon store state
    lockHolder,                 \* "None" \cup Actors \cup {"Wipe"}
    genExists,                  \* SUBSET (1..MaxGen) (which `profile-<N>-link` files currently exist)
    genManifest,                \* [1..MaxGen -> SUBSET Actors] (manifest package set stored at gen N)
    currentGen,                 \* 0..MaxGen (0 = empty profile before first generation)
    maxGenSeen,                 \* 0..MaxGen (for collision tracking)
    genCollision,               \* BOOLEAN
    tempRootedGens,             \* SUBSET (1..MaxGen) (held by open nix-daemon session tempRoots during commit)
    rootedGens,                 \* SUBSET (1..MaxGen) (gens registered via wopAddIndirectRoot)
    gcCollectedGens,            \* SUBSET (1..MaxGen) (unrooted store paths deleted by nix-collect-garbage)
    \* Per-actor local state (`run_add`)
    pc,                         \* [Actors -> {"Idle", "Locked", "Read", "LinkWritten", "Rooted", "Done"}]
    readManifest,               \* [Actors -> SUBSET Actors]
    chosenGen,                  \* [Actors -> 0..MaxGen]
    \* Wipe-history state
    wipeDone                    \* BOOLEAN

vars == <<lockHolder, genExists, genManifest, currentGen, maxGenSeen, genCollision,
          tempRootedGens, rootedGens, gcCollectedGens, pc, readManifest, chosenGen, wipeDone>>

MaxGen == Cardinality(Actors) + 1
Gens == 1..MaxGen

MaxExistingGen ==
    IF genExists = {} THEN 0 ELSE CHOOSE m \in genExists : \A x \in genExists : m >= x

Init ==
    /\ lockHolder = "None"
    /\ genExists = {}
    /\ genManifest = [g \in Gens |-> {}]
    /\ currentGen = 0
    /\ maxGenSeen = 0
    /\ genCollision = FALSE
    /\ tempRootedGens = {}
    /\ rootedGens = {}
    /\ gcCollectedGens = {}
    /\ pc = [a \in Actors |-> "Idle"]
    /\ readManifest = [a \in Actors |-> {}]
    /\ chosenGen = [a \in Actors |-> 0]
    /\ wipeDone = FALSE

\* Step 1: Actor `a` acquires profile lock (or skips locking in the broken model).
AcquireLock(a) ==
    /\ pc[a] = "Idle"
    /\ IF UseProfileLock
       THEN /\ lockHolder = "None"
            /\ lockHolder' = a
       ELSE UNCHANGED lockHolder
    /\ pc' = [pc EXCEPT ![a] = "Locked"]
    /\ UNCHANGED <<genExists, genManifest, currentGen, maxGenSeen, genCollision, tempRootedGens,
                   rootedGens, gcCollectedGens, readManifest, chosenGen, wipeDone>>

\* Step 2: Actor `a` reloads current `manifest.json` and scans `max_gen`.
ReadCurrentManifest(a) ==
    /\ pc[a] = "Locked"
    /\ readManifest' = [readManifest EXCEPT ![a] =
            IF currentGen = 0 \/ currentGen \notin genExists
            THEN {}
            ELSE genManifest[currentGen]]
    /\ chosenGen' = [chosenGen EXCEPT ![a] = MaxExistingGen + 1]
    /\ pc' = [pc EXCEPT ![a] = "Read"]
    /\ UNCHANGED <<lockHolder, genExists, genManifest, currentGen, maxGenSeen, genCollision,
                   tempRootedGens, rootedGens, gcCollectedGens, wipeDone>>

\* Step 3: Actor `a` uploads merged profile via `wopAddToStore` (daemon holds a `tempRoot`
\* for the open connection!) and writes `profile-<next>-link`.
WriteGenLink(a) ==
    /\ pc[a] = "Read"
    /\ chosenGen[a] \in Gens
    /\ LET g == chosenGen[a]
           newManifest == readManifest[a] \cup {a}
       IN /\ genCollision' = (genCollision \/ (g \in genExists))
          /\ genExists' = genExists \cup {g}
          /\ genManifest' = [genManifest EXCEPT ![g] = newManifest]
          /\ maxGenSeen' = IF g > maxGenSeen THEN g ELSE maxGenSeen
          /\ tempRootedGens' = tempRootedGens \cup {g}
          /\ gcCollectedGens' = gcCollectedGens \ {g}
    /\ pc' = [pc EXCEPT ![a] = "LinkWritten"]
    /\ UNCHANGED <<lockHolder, currentGen, rootedGens, readManifest, chosenGen, wipeDone>>

\* Step 4: Register indirect GC root via `wopAddIndirectRoot` on the SAME open daemon session.
\* In broken mode (`~RegisterRootBeforeSwitch`), registration can fail silently and be skipped.
RegisterRoot(a) ==
    /\ pc[a] = "LinkWritten"
    /\ rootedGens' = rootedGens \cup {chosenGen[a]}
    /\ pc' = [pc EXCEPT ![a] = "Rooted"]
    /\ UNCHANGED <<lockHolder, genExists, genManifest, currentGen, maxGenSeen, genCollision,
                   tempRootedGens, gcCollectedGens, readManifest, chosenGen, wipeDone>>

SkipRootOnIgnoredError(a) ==
    /\ ~RegisterRootBeforeSwitch
    /\ pc[a] = "LinkWritten"
    /\ pc' = [pc EXCEPT ![a] = "Rooted"]
    /\ UNCHANGED <<lockHolder, genExists, genManifest, currentGen, maxGenSeen, genCollision,
                   tempRootedGens, rootedGens, gcCollectedGens, readManifest, chosenGen, wipeDone>>

\* Step 5: Atomically switch `profile -> profile-<next>-link`, close daemon session (releasing `tempRoot`),
\* and release profile flock.
SwitchProfileAndRelease(a) ==
    /\ pc[a] = "Rooted"
    /\ currentGen' = chosenGen[a]
    /\ tempRootedGens' = tempRootedGens \ {chosenGen[a]}
    /\ lockHolder' = IF lockHolder = a THEN "None" ELSE lockHolder
    /\ pc' = [pc EXCEPT ![a] = "Done"]
    /\ UNCHANGED <<genExists, genManifest, maxGenSeen, genCollision, rootedGens,
                   gcCollectedGens, readManifest, chosenGen, wipeDone>>

\* Concurrent `jix profile wipe-history`: deletes all non-current `profile-<N>-link` symlinks.
\* Under `UseProfileLock`, waits for exclusive lock so it cannot delete an in-flight generation
\* before `SwitchProfileAndRelease` finishes!
WipeHistory ==
    /\ ~wipeDone
    /\ currentGen > 0
    /\ (UseProfileLock => lockHolder = "None")
    /\ genExists' = genExists \cap {currentGen}
    /\ rootedGens' = rootedGens \cap {currentGen}
    /\ wipeDone' = TRUE
    /\ UNCHANGED <<lockHolder, genManifest, currentGen, maxGenSeen, genCollision,
                   tempRootedGens, gcCollectedGens, pc, readManifest, chosenGen>>

\* Concurrent `nix-collect-garbage`: collects any generation whose store object has neither
\* a permanent indirect root nor an active daemon session `tempRoot`.
RunNixGc(g) ==
    /\ g \in genExists
    /\ g \notin rootedGens
    /\ g \notin tempRootedGens
    /\ gcCollectedGens' = gcCollectedGens \cup {g}
    /\ UNCHANGED <<lockHolder, genExists, genManifest, currentGen, maxGenSeen, genCollision,
                   tempRootedGens, rootedGens, pc, readManifest, chosenGen, wipeDone>>

AllDone == \A a \in Actors : pc[a] = "Done"

DoneStutter ==
    /\ AllDone
    /\ UNCHANGED vars

Next ==
    \/ \E a \in Actors :
        \/ AcquireLock(a)
        \/ ReadCurrentManifest(a)
        \/ WriteGenLink(a)
        \/ RegisterRoot(a)
        \/ SkipRootOnIgnoredError(a)
        \/ SwitchProfileAndRelease(a)
    \/ WipeHistory
    \/ \E g \in Gens : RunNixGc(g)
    \/ DoneStutter

Fairness ==
    \A a \in Actors :
        /\ WF_vars(AcquireLock(a))
        /\ WF_vars(ReadCurrentManifest(a))
        /\ WF_vars(WriteGenLink(a))
        /\ WF_vars(RegisterRoot(a))
        /\ WF_vars(SwitchProfileAndRelease(a))

Spec == Init /\ [][Next]_vars /\ Fairness

TypeOK ==
    /\ lockHolder \in ({"None", "Wipe"} \cup Actors)
    /\ genExists \subseteq Gens
    /\ \A g \in Gens : genManifest[g] \subseteq Actors
    /\ currentGen \in (0..MaxGen)
    /\ maxGenSeen \in (0..MaxGen)
    /\ genCollision \in BOOLEAN
    /\ tempRootedGens \subseteq Gens
    /\ rootedGens \subseteq Gens
    /\ gcCollectedGens \subseteq Gens
    /\ \A a \in Actors : pc[a] \in {"Idle", "Locked", "Read", "LinkWritten", "Rooted", "Done"}
    /\ \A a \in Actors : readManifest[a] \subseteq Actors
    /\ \A a \in Actors : chosenGen[a] \in (0..MaxGen)
    /\ wipeDone \in BOOLEAN

NoGenNumberCollision == ~genCollision

NoLostUpdates ==
    AllDone => (currentGen > 0 /\ genManifest[currentGen] = Actors)

CurrentLinkNeverDangling ==
    currentGen > 0 => (currentGen \in genExists /\ currentGen \notin gcCollectedGens)

LiveProfileRooted ==
    currentGen > 0 => (currentGen \in rootedGens)

EventuallyAllFinish == <>(AllDone)

=============================================================================
