--------------------------- MODULE DevEnvGcRoots ----------------------------
\* Formal TLA+ specification of concurrent `.direnv/jix-gcroots/` pinning & pruning.
\* Maps to: crates/jix-cli/src/devenv.rs (`write_gc_root_symlinks` & `add_indirect_root`
\*          during `jix print-dev-env` / `jix develop`).
\*
\* Promises:
\*   1. NoUnrootedLinkMissing: When a shell creates/replaces a GC root symlink, concurrent
\*      shells NEVER cause `EEXIST` drop or unlink-window disappearance so an active shell's
\*      store path loses its indirect GC root.
\*   2. NoZeroRootGapDuringUpdate: Updating a devShell from generation `g1` to `g2` NEVER
\*      leaves `gc_dir` empty of indirect roots (add-before-prune ordering prevents GC from
\*      collecting the active devShell during a shell reload).
\*   3. LastWriterRootsProtected: Once all concurrent shells finish, the latest shell's
\*      devShell store path is present in `gc_dir` AND registered as a live indirect GC root.
\*
\* Run verified fixed model:
\*   everystate -workers auto tla/DevEnvGcRoots.tla
\* Run pre-fix unlocked prune-first / unlink-then-symlink model:
\*   everystate -config tla/DevEnvGcRootsBroken.cfg tla/DevEnvGcRoots.tla

EXTENDS Naturals, FiniteSets

CONSTANTS
    Shells,                         \* e.g. {s1, s2} (each pins its own store path = its ID)
    UseGcDirLock,                   \* TRUE = flock on `.jix-gcroots.lock`; FALSE = unlocked bug
    AtomicReplaceAndAddBeforePrune  \* TRUE = atomic symlink+rename, register root BEFORE prune; FALSE = pre-fix bug

VARIABLES
    lockHolder,                     \* "None" \cup Shells
    dirLinks,                       \* SUBSET (Shells \cup {"old"}) (symlinks currently present in `.direnv/jix-gcroots/`)
    daemonRoots,                    \* SUBSET (Shells \cup {"old"}) (registered indirect roots in nix-daemon)
    eexistDropped,                  \* BOOLEAN (TRUE if non-atomic unlink+symlink hit EEXIST and skipped add_indirect_root)
    zeroRootGap,                    \* BOOLEAN (TRUE if dirLinks became empty while updating from "old")
    lastFinisher,                   \* "None" \cup Shells
    pc                              \* [Shells -> {"Idle", "Locked", "Pruned", "LinkUnlinked", "Linked", "Rooted", "Done"}]

vars == <<lockHolder, dirLinks, daemonRoots, eexistDropped, zeroRootGap, lastFinisher, pc>>

AllPaths == Shells \cup {"old"}

Init ==
    /\ lockHolder = "None"
    /\ dirLinks = {"old"}
    /\ daemonRoots = {"old"}
    /\ eexistDropped = FALSE
    /\ zeroRootGap = FALSE
    /\ lastFinisher = "None"
    /\ pc = [s \in Shells |-> "Idle"]

AcquireLock(s) ==
    /\ pc[s] = "Idle"
    /\ IF UseGcDirLock
       THEN /\ lockHolder = "None"
            /\ lockHolder' = s
       ELSE UNCHANGED lockHolder
    /\ pc' = [pc EXCEPT ![s] = "Locked"]
    /\ UNCHANGED <<dirLinks, daemonRoots, eexistDropped, zeroRootGap, lastFinisher>>

\* Broken order: prune stale symlinks BEFORE creating/rooting new symlinks!
BrokenPruneFirst(s) ==
    /\ ~AtomicReplaceAndAddBeforePrune
    /\ pc[s] = "Locked"
    /\ dirLinks' = dirLinks \cap {s}
    /\ daemonRoots' = daemonRoots \cap dirLinks'
    /\ zeroRootGap' = (zeroRootGap \/ (dirLinks' = {}))
    /\ pc' = [pc EXCEPT ![s] = "Pruned"]
    /\ UNCHANGED <<lockHolder, eexistDropped, lastFinisher>>

\* Broken non-atomic unlink-then-symlink (`remove_file(&link)` followed by `symlink(&target, &link)`):
BrokenUnlinkExisting(s) ==
    /\ ~AtomicReplaceAndAddBeforePrune
    /\ pc[s] = "Pruned"
    /\ dirLinks' = dirLinks \ {s}
    /\ pc' = [pc EXCEPT ![s] = "LinkUnlinked"]
    /\ UNCHANGED <<lockHolder, daemonRoots, eexistDropped, zeroRootGap, lastFinisher>>

BrokenSymlinkCreate(s) ==
    /\ ~AtomicReplaceAndAddBeforePrune
    /\ pc[s] = "LinkUnlinked"
    /\ IF s \in dirLinks
       THEN \* EEXIST race! Link already created by another shell -> broken code skips `created.push`!
            /\ eexistDropped' = TRUE
            /\ pc' = [pc EXCEPT ![s] = "Done"]
            /\ lastFinisher' = s
            /\ lockHolder' = IF lockHolder = s THEN "None" ELSE lockHolder
            /\ UNCHANGED dirLinks
       ELSE /\ dirLinks' = dirLinks \cup {s}
            /\ pc' = [pc EXCEPT ![s] = "Linked"]
            /\ UNCHANGED <<eexistDropped, lastFinisher, lockHolder>>
    /\ UNCHANGED <<daemonRoots, zeroRootGap>>

\* Fixed path: atomic temp-symlink + `rename` (never fails EEXIST, never creates missing-link gap),
\* then register `add_indirect_root` BEFORE pruning stale symlinks!
FixedAtomicCreateLink(s) ==
    /\ AtomicReplaceAndAddBeforePrune
    /\ pc[s] = "Locked"
    /\ dirLinks' = dirLinks \cup {s}
    /\ pc' = [pc EXCEPT ![s] = "Linked"]
    /\ UNCHANGED <<lockHolder, daemonRoots, eexistDropped, zeroRootGap, lastFinisher>>

RegisterIndirectRoot(s) ==
    /\ pc[s] = "Linked"
    /\ IF s \in dirLinks
       THEN daemonRoots' = daemonRoots \cup {s}
       ELSE UNCHANGED daemonRoots \* If another unlocked shell pruned `s`, `add_indirect_root` fails ENOENT!
    /\ pc' = [pc EXCEPT ![s] = IF AtomicReplaceAndAddBeforePrune THEN "Rooted" ELSE "Done"]
    /\ IF ~AtomicReplaceAndAddBeforePrune
       THEN /\ lastFinisher' = s
            /\ lockHolder' = IF lockHolder = s THEN "None" ELSE lockHolder
       ELSE UNCHANGED <<lastFinisher, lockHolder>>
    /\ UNCHANGED <<dirLinks, eexistDropped, zeroRootGap>>

\* Fixed path: prune stale symlinks ONLY AFTER new symlink is atomically in place AND rooted!
FixedPruneAfterRootAndRelease(s) ==
    /\ AtomicReplaceAndAddBeforePrune
    /\ pc[s] = "Rooted"
    /\ dirLinks' = dirLinks \cap {s}
    /\ daemonRoots' = daemonRoots \cap dirLinks'
    /\ zeroRootGap' = (zeroRootGap \/ (dirLinks' = {}))
    /\ lastFinisher' = s
    /\ lockHolder' = IF lockHolder = s THEN "None" ELSE lockHolder
    /\ pc' = [pc EXCEPT ![s] = "Done"]
    /\ UNCHANGED eexistDropped

AllDone == \A s \in Shells : pc[s] = "Done"

DoneStutter ==
    /\ AllDone
    /\ UNCHANGED vars

Next ==
    \/ \E s \in Shells :
        \/ AcquireLock(s)
        \/ BrokenPruneFirst(s)
        \/ BrokenUnlinkExisting(s)
        \/ BrokenSymlinkCreate(s)
        \/ FixedAtomicCreateLink(s)
        \/ RegisterIndirectRoot(s)
        \/ FixedPruneAfterRootAndRelease(s)
    \/ DoneStutter

Fairness ==
    \A s \in Shells :
        /\ WF_vars(AcquireLock(s))
        /\ WF_vars(BrokenPruneFirst(s))
        /\ WF_vars(BrokenUnlinkExisting(s))
        /\ WF_vars(BrokenSymlinkCreate(s))
        /\ WF_vars(FixedAtomicCreateLink(s))
        /\ WF_vars(RegisterIndirectRoot(s))
        /\ WF_vars(FixedPruneAfterRootAndRelease(s))

Spec == Init /\ [][Next]_vars /\ Fairness

TypeOK ==
    /\ lockHolder \in ({"None"} \cup Shells)
    /\ dirLinks \subseteq AllPaths
    /\ daemonRoots \subseteq AllPaths
    /\ eexistDropped \in BOOLEAN
    /\ zeroRootGap \in BOOLEAN
    /\ lastFinisher \in ({"None"} \cup Shells)
    /\ \A s \in Shells : pc[s] \in {"Idle", "Locked", "Pruned", "LinkUnlinked", "Linked", "Rooted", "Done"}

NoEexistDrop == ~eexistDropped

NoZeroRootGap == ~zeroRootGap

LastWriterRootsProtected ==
    AllDone => (lastFinisher \in dirLinks /\ lastFinisher \in daemonRoots)

EventuallyAllDone == <>(AllDone)

=============================================================================
