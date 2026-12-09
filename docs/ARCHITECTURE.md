# Architecture Deep-Dive

## Workspace Crate Layout

```text
jix/
├── Cargo.toml
├── flake.nix
├── nix/
│   ├── nixos-module.nix        # NixOS module (`programs.jix`)
│   └── hm-module.nix           # Home-Manager module (`programs.jix`)
├── tla/
│   ├── ThunkForce.tla          # Lock-free parallel thunk forcing + cross-thread wait graph
│   ├── EvalCache.tla           # HashAtRead VFS-traced persistent evaluation cache
│   ├── BinaryCachePush.tla     # Concurrent S3/R2 NAR-before-narinfo uploads & bounded pipes
│   ├── FlakeSourceCache.tla    # Nix-less virtual store atomic commit & L2 cache validation
│   ├── DaemonSession.tla       # Resident `jixd` request isolation & override cache bypass
│   └── BuildProgress.tla       # Live `nix-daemon` STDERR activity & failure accounting
└── crates/
    ├── jix-arena/              # [unsafe allowed] Cache-friendly bump arenas & FxHash string interner
    ├── jix-value/              # [unsafe allowed] 8-byte NaN-boxed Value, SoA AttrSet, atomic Thunk
    ├── jix-syntax/             # [#![forbid(unsafe_code)]] Zero-copy flat-arena lexer, parser, spans
    ├── jix-ir/                 # [#![forbid(unsafe_code)]] Desugaring, strictness analysis, superinstructions, codec v5
    ├── jix-vm/                 # [#![forbid(unsafe_code)]] Register VM, 120+ builtins, flakes, virtual store, nix-daemon 1.35
    ├── jix-cache/              # [#![forbid(unsafe_code)]] TracedVfs, redb L1.5 bytecode/readDir store, zero-write L2 cache
    ├── jix-jit/                # [unsafe allowed, optional] Tier 1 Cranelift JIT (`--features jit`)
    └── jix-cli/                # [#![forbid(unsafe_code)]] Flake CLI, dev-env/direnv, jixd, LSP, REPL, push, comma, profiler
```

## Core Data Structures & Execution Engine

### 1. 8-Byte IEEE-754 NaN-Boxed `Value` (`jix-value`)

Every Nix value fits in a single 64-bit word (`size_of::<Value>() == 8`):

- Inline 47-bit signed integers, booleans, `null`, `BuiltinId`, and context-free `StringId`s require zero heap allocation.
- Heap-backed values (`AttrSet`, `List`, `Closure`, `Thunk`, `Path`, context-bearing strings, large ints) store compact arena pointers inside quiet-NaN payload bits.
- Packed `Thunk` (`40 bytes`) and `Closure` (`24 bytes`) maximize L1/L2 cache density across large `nixpkgs` evaluations.

### 2. Zero-`HashMap` Struct-of-Arrays `AttrSet`

`AttrSet` stores sorted `StringId` keys and parallel `Value` arrays (`12 bytes/entry`, 16 keys per L1 cache line) with zero `HashMap` allocations and zero `Drop` cost:

- `u32` binary search on keys and linear two-pointer `intersectAttrs` / `//` merges.
- Shared immutable `ArenaSlice<StringId>` key arrays across `MakeStaticAttrSet`, `mapAttrs`, and key-preserving `//` updates.
- Uniform/side-table provenance tracking preserves `builtins.unsafeGetAttrPos` across `builtins.listToAttrs` (`lib.mapAttrs'`, `lib.genAttrs`).

### 3. Lock-Free `Thunk` State Machine (`tla/ThunkForce.tla`)

Each `Thunk` packs its 2-bit state and 62-bit owner thread ID into a **single `AtomicU64`** (`(owner_tid << 2) | state`):

```rust
#[repr(u8)]
pub enum ThunkState {
    Unevaluated = 0,
    Evaluating = 1,
    Evaluated = 2,
    Blackhole = 3,
}
```

- **Fast path:** `Acquire` load sees `Evaluated` → returns cached `Value` directly with zero locks.
- **Claim path:** Single-word CAS `(Unevaluated, 0) -> (Evaluating, tid)` eliminates torn state/owner reads by construction; `finish` publishes `result` with `Release` and wakes waiters.
- **Cycle detection:** Self-reentrancy (`owner == tid`) transitions to `Blackhole`; cross-thread contention uses `ThunkWaitGraph` transitive cycle detection before parking so parallel evaluation (`rayon` `ParWorker`) cannot deadlock.

### 4. Register Bytecode VM, Superinstructions & Optional Cranelift JIT (`jix-ir`, `jix-vm`, `jix-jit`)

- **Fixed-width 16-byte register instructions (`Op`)** with 13 data-driven superinstructions (`CallBuiltin1/2/3` with `O(1)` `BUILTIN_LUT`, `MakeThunk12`/`InitThunk12`/`MakeClosure12`, `MakeThunkCaptures`/`InitThunkCaptures`/`MakeClosureCaptures`, `LoadUpvalueAttrSelect`, `AttrSelectForce`, `HasAttr`, `AllocThunks`), `Op::TailCall` true TCO, and sound parameter strictness inference (`is_param_strict`).
- **Optional Tier 1 Cranelift JIT (`--features jit`):** Compiles hot pure-integer/recursive closures (`HOT_JIT_THRESHOLD = 32`) lazily to native machine code (callable from both the main VM and `rayon` workers).

### 5. Multi-Tier Caching & Nix-less Virtual Store (`jix-cache`, `jix-vm`)

1. **L1.5 (`redb` bytecode + `readDir` cache, `codec` v5):** Persists compiled chunks (varint + delta-span encoded) and directory listings keyed on immutable `/nix/store/` paths so cold processes skip parsing/compiling `nixpkgs`.
2. **L2 (lock-free zero-write eval & dev-env cache, `tla/EvalCache.tla`):** `TracedVfs` SHA-256 hashes workspace files at read time (`HashAtRead = TRUE`); cache hits perform zero disk writes, zero `fsync`s, and zero exclusive locks (~1.7–2.8 ms end-to-end). Entries are version-scoped to `CARGO_PKG_VERSION`.
3. **Resident Warm Daemon (`jix daemon` / `jixd`, `tla/DaemonSession.tla`):** Keeps immutable `/nix/store/` imports, evaluated flakes, and bytecode hot in RAM across commands while restoring snapshotted base config/`NIX_PATH`, bypassing `flake_cache` on `--override-input`, and evicting mutable workspace files between requests.
4. **Nix-less Locked-Flake Virtual Store (`JIX_NO_NIX=1`, `tla/FlakeSourceCache.tla`):** Wraps `flake.lock` inputs in lazy thunks (`BuiltinId::LazyFlakeInput`), fetches locked `github`/`gitlab`/`sourcehut`/`tarball`/`git` sources directly via `curl`/`tar`/`git`, verifies SHA-256 NAR hashes before atomic rename into `<cache_dir>/flake-sources/<hash>-source`, and mounts them transparently at `/nix/store/<hash>-source` so pure evaluations work with zero Nix installation while producing 100% identical `.drv` hashes.

### 6. Native `nix-daemon` Worker Protocol 1.35 & Binary Cache Push

- Speaks Nix worker protocol 1.35 (`0x0123`) directly over local `unix://` sockets and remote `ssh-ng://` tunnels (`wopQueryPathInfo`, `wopQueryMissing`, `wopEnsurePath`, `wopAddToStore` for both recursive NARs and flat `fixed:sha256` files, `wopAddTextToStore`, `wopAddIndirectRoot`, `wopBuildPaths`, `wopCollectGarbage`), decoding structured `STDERR_*` activity events into the live `nom`-style TUI (`tla/BuildProgress.tla`).
- `jix push` streams NAR compression and S3/R2/Cachix uploads concurrently via `pipe_stdin_and_wait` (`std::thread::scope`, `tla/BinaryCachePush.tla`), signs `.narinfo`s in pure Rust (RFC 8032 Ed25519), and retries transient HTTP errors with fresh SigV4 timestamps.
