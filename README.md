# `jix` — Blazing-Fast Rust Nix Evaluator, Flake CLI & Dev-Env Engine

`jix` is a high-performance, drop-in Nix evaluator and flake-native CLI written in Rust with **100% binary-cache hash parity** (`drvPath` and `outPath` match upstream Nix bit-for-bit). It reuses your existing local or remote `nix-daemon` (`unix://` and `ssh-ng://`), enables `flakes` and `nix-command` by default, and adds modern daily-driver superpowers that upstream Nix doesn't have.

> **Why `jix`?** **J**acobi's **J**IT / **J**iffy N**ix** — built to make Nix evaluation finish in a jiffy.

---

## Highlights & Real-World Performance

Benchmarked with **`jix 0.2.5`** (`--release --features jit`) on `x86_64-linux` against **upstream Nix 2.34.9** evaluating real-world `github:jpetrucciani/nix` flake targets (`uv2nix`, `nixpkgs` overlays, `overlayDelta`, full `nix-darwin` & NixOS systems — all **8/8 verified bit-for-bit identical** across cold, warm L1.5, `--daemon`, `--cache`, and Nix-less `JIX_NO_NIX=1`):

| Workload                                              |  Nix 2.34.9 |                `jix` (cold) |               `jix` (warm L1.5) | `jix --cache` _(warm L2)_ |
| ----------------------------------------------------- | ----------: | --------------------------: | ------------------------------: | ------------------------: |
| `getFlake` (locked inputs)                            |    695.3 ms |         **4.3 ms** _(162×)_ |             **4.0 ms** _(174×)_ |      **2.28 ms** _(305×)_ |
| `pkgs.hello.outPath`                                  |  1,276.5 ms |      **158.5 ms** _(8.05×)_ |          **159.6 ms** _(8.00×)_ |      **2.67 ms** _(478×)_ |
| `pkgs.zaddy.zaddyPlugins`                             |    872.2 ms |       **99.1 ms** _(8.80×)_ |          **110.8 ms** _(7.87×)_ |      **3.12 ms** _(280×)_ |
| `lib.overlayDelta.x86_64-linux` (`unsafeGetAttrPos`)  |    922.6 ms |      **118.5 ms** _(7.79×)_ |          **116.9 ms** _(7.89×)_ |      **2.75 ms** _(335×)_ |
| `pkgs.vllm.drvPath` (`uv2nix`)                        |  4,446.5 ms |      **786.5 ms** _(5.65×)_ |          **825.9 ms** _(5.38×)_ |    **3.69 ms** _(1,205×)_ |
| `lib.customPackageDrvPaths` (all custom packages)     | 11,791.1 ms |    **3,667.5 ms** _(3.21×)_ |        **2,886.3 ms** _(4.09×)_ |    **4.28 ms** _(2,755×)_ |
| macOS `nix-darwin` `pluto` `system.drvPath`           |  9,876.4 ms |    **3,238.0 ms** _(3.05×)_ |        **3,387.8 ms** _(2.92×)_ |    **3.80 ms** _(2,599×)_ |
| Full NixOS `voyager` `toplevel.drvPath`               | 13,168.0 ms |    **4,808.2 ms** _(2.74×)_ |        **4,421.2 ms** _(2.98×)_ |    **3.68 ms** _(3,578×)_ |
| Nix-less `JIX_NO_NIX=1` (`cfg#hello.outPath`)         |  1,276.5 ms |                           — | **156.2 ms** _(8.17×, no Nix!)_ |                         — |
| Dev-env (`default.nix` vs `nix-shell`)                |  6,503.8 ms |    **4,093.3 ms** _(1.59×)_ |                               — |    **2.53 ms** _(2,566×)_ |
| `jix diff-closures /run/current-system`               |           — | **425.7 ms** _(native BFS)_ |                               — |                         — |
| `jix which jq` (`nix-index-database` + `comma-flake`) |           — |  **9.92 ms** _(redb index)_ |                               — |                         — |
| `jix lint` (`flake.nix`, `default.nix`, `nix/`)       |           — |    **3.00 ms** _(AST lint)_ |                               — |                         — |

- **Binary cache parity**: 100% identical `drvPath` & `outPath` hashes — your builds share `/nix/store`, `cache.nixos.org`, R2/S3, and Cachix seamlessly with upstream Nix users.
- **Conformance & formal verification**: **498 / 498** upstream Lix (`functional2/lang`) + Snix/Tvix (`nix_tests`, `snix_tests`) language conformance tests passing in `0.22s`, differential tests against `nix-instantiate`, and **6 exhaustively model-checked TLA+ specs** (`everystate`).
- **Zero-write L2 cache**: Lock-free atomic L2 cache hits perform **zero disk writes, zero `fsync`s, and zero exclusive locks** (safe for parallel invocations and immune to disk I/O stalls).

---

## Installing

### Standalone Pre-Built Binaries (Zero Nix Closure — Fast CI & Linux/macOS)

PGO-optimized, fully static `musl` Linux binaries (`x86_64-linux`, `aarch64-linux` — zero dynamic library dependencies) and `aarch64-darwin` binaries are published on every tag to **[GitHub Releases](https://github.com/jpetrucciani/jix/releases)** and Cloudflare R2 (`static.g7c.us`):

```bash
# Linux x86_64 (static musl, ~200 ms download, zero Nix required!)
VER=$(curl -fsSL https://static.g7c.us/jix/latest)
curl -fsSL "https://static.g7c.us/jix/${VER}/bin/x86_64-linux/jix" -o ~/.local/bin/jix
chmod +x ~/.local/bin/jix
```

### From this flake (`github:jpetrucciani/jix`)

```bash
# Try it immediately
nix run github:jpetrucciani/jix -- --help

# Install into your profile
nix profile install github:jpetrucciani/jix
```

Or add it as a flake input (`inputs.jix.url = "github:jpetrucciani/jix";`) and use `jix.packages.${system}.default` (or `jix.packages.${system}.jix-pgo` for Profile-Guided Optimized builds), `jix.overlays.default`, **`jix.nixosModules.default`**, or **`jix.homeManagerModules.default`** (which install `jix` + `jix-lsp` + `jix-comma`, hook `use jix` into `direnv`, optionally install `,` via `programs.jix.comma.enable = true;`, and optionally run an always-warm `jixd` user service via systemd / launchd!).

### From [`jpetrucciani/nix`](https://github.com/jpetrucciani/nix)

`jix` (and pre-built `jix-static`) are packaged live in [`github:jpetrucciani/nix`](https://github.com/jpetrucciani/nix):

```bash
nix run github:jpetrucciani/nix#jix -- --help
nix profile install github:jpetrucciani/nix#jix
```

Both Nix packages bundle the `direnv` hook at `${pkgs.jix}/share/jix-direnv/direnvrc` (just like `nix-direnv`), so you can source it directly in `~/.config/direnv/direnvrc` or Home Manager (`programs.direnv.stdlib`):

```bash
source ${pkgs.jix}/share/jix-direnv/direnvrc
```

### From source (Cargo)

```bash
# Release build with optional Tier 1 Cranelift JIT enabled
cargo build --release -p jix-cli --features jit

# Binary is at ./target/release/jix
```

---

## Killer Features Over Upstream Nix

> See **[docs/FEATURES.md](docs/FEATURES.md)** for the full hands-on guide, sample outputs, and setup tips for every feature below.

### 1. Instant `direnv` Drop-In Replacement (`use jix` & `use nix`)

`jix print-dev-env --cache` evaluates flakes (`.#devShells.<sys>.default`), `shell.nix`, and `default.nix` (handling `pkgs.mkShell`, `pkgs.buildEnv`, `inputsFrom`, `packages`, `buildInputs`, `nativeBuildInputs`, transitive `nix-support/propagated-build-inputs`, `env`, `PKG_CONFIG_PATH`, `PYTHONPATH`, `NIX_CFLAGS_COMPILE`, `NIX_LDFLAGS`, and `shellHook`), realizes any missing inputs via `nix-daemon` with live `nom`-style progress on `stderr` during cache misses (set `JIX_QUIET=1` to silence), **pins GC-safe indirect roots** in `.direnv/jix-gcroots/` via `wopAddIndirectRoot`, routes post-edit cache misses through warm `jixd` when running, and caches the resulting bash environment in the lock-free L2 cache (**~1.8 ms** silent cache hit — zero lag on `cd`!).

**Setup once:**

```bash
mkdir -p ~/.config/direnv/lib
jix direnv-rc > ~/.config/direnv/lib/jix.sh
```

**Use in any `.envrc`:**

```bash
use jix                      # auto-detects shell.nix, flake.nix, or default.nix
use jix || use nix           # try jix, fall back cleanly to `use nix` on error
use jix .# || use flake      # try jix flake devShell, fall back cleanly to `use flake`
use jix .#dev                # explicit flake devShell (`devShells.<sys>.dev`)
use jix default.nix
```

**Team-safe `.envrc` (works even on machines without `jix` installed):**

```bash
if declare -F use_jix >/dev/null 2>&1; then
  use jix || use nix         # or: use jix .# || use flake
else
  use nix                    # or: use flake
fi
```

**Want existing `.envrc` files with `use nix` or `use flake` to try `jix` automatically (and fall back cleanly to upstream `use_nix` / `use_flake` on any error)?**

```bash
export JIX_OVERRIDE_DIRENV=1
```

With `JIX_OVERRIDE_DIRENV=1`, `use nix` and `use flake` transparently delegate to `jix print-dev-env --cache` with automatic `watch_file` tracking for `flake.nix`, `flake.lock`, `shell.nix`, `default.nix`, and GC-safe validation of all realized `/nix/store/` paths.

You can also enter shells directly from the CLI, or realize/push an entire devShell closure for CI binary caching in one command:

```bash
jix develop --cache                 # auto-detects shell.nix / flake.nix / default.nix
jix develop --cache -c cargo test   # run a command inside the cached devShell
jix build --dev                     # realize full devShell closure into ./result (<1 ms manifest)
jix push --dev --to s3://my-cache   # realize & push full devShell closure to S3/R2/Cachix/ssh-ng
```

---

### 2. Resident Warm Evaluator Server (`jix daemon` / `jix eval --daemon`)

Even brand-new, **never-before-seen** expressions against `nixpkgs` normally pay an ~850–1,800 ms `nixpkgs` bootstrap tax on every CLI invocation. `jix daemon` (`jixd`) keeps immutable `/nix/store/` imports, evaluated flakes, NAR hashes, and compiled bytecode hot in RAM across commands while automatically evicting mutable workspace files between requests:

```bash
# Start manually (optional — `--daemon` auto-spawns if not running!)
jix daemon start --prewarm

# Brand-new uncached expressions against warm nixpkgs run in ~3–5 ms!
jix eval --daemon --stats -E '(builtins.getFlake ".").legacyPackages.x86_64-linux.hello.outPath'

# Inspect RAM cache stats or stop
jix daemon status
jix daemon stop
```

Set `use-daemon = true` in `~/.config/jix/jix.conf` to enable it automatically.

---

### 3. Built-In Evaluator Profiler & Flamegraphs (`--profile` / `--flamegraph`)

Zero overhead when disabled; full visibility when hunting slow evaluations or NixOS module blowups:

```bash
# Top 20 slowest files, functions/thunks, and derivations right in your terminal
jix eval --profile .#myPackage.outPath

# Export collapsed stacks (for flamegraph.pl / inferno)
jix eval --flamegraph eval.folded .#myPackage.outPath

# Export native Speedscope JSON (drag-and-drop into https://www.speedscope.app)
jix eval --flamegraph eval.json .#myPackage.outPath
```

---

### 4. Semantic Derivation Diff (`jix why-changed` / `jix drv-diff`)

Instantly answers _"Why did my derivation hash change?"_ in a single shared VM (evaluating `nixpkgs` only once!) without needing to materialize `.drv`s to `/nix/store`:

```bash
jix why-changed \
  --expr-a '(import <nixpkgs> {}).hello' \
  --expr-b '((import <nixpkgs> {}).hello).overrideAttrs { MY_FLAG = "changed"; }'

# Also works with flake installables or /nix/store/*.drv paths:
jix drv-diff .#pkgA .#pkgB
```

Recursively walks `inputDrvs`, `inputSrcs`, `builder`, `args`, and `env` — filtering out cascading store-path hash renames to pinpoint the exact root cause.

---

### 5. Pre-Build Binary Cache Preview (`jix cache-status`)

Before kicking off a huge build, check what's already in `/nix/store`, what will download from binary caches (with exact download & unpacked MB sizes), and what will actually compile locally:

```bash
jix cache-status nixpkgs#hello
jix cache-status --json --substituter https://my-org.cachix.org .#default
```

Example output:

```text
jix cache-status (792 total outputs in closure)
  ✓ Local (/nix/store):        68 path(s)
  ↓ Remote binary cache:      724 path(s) (1603.9 MB download / 3901.6 MB unpacked)
  ⚙ Will build locally:         0 path(s)
```

---

### 6. True Multi-Core `jix flake check` & `jix eval-jobs` (`nix-eval-jobs` Built-In)

Evaluate all flake checks or package matrices in parallel across CPU cores:

```bash
# Evaluate & build all checks.<system>.* in parallel across 8 workers
jix flake check -j 8 .

# Eval-only check (no builds)
jix flake check --no-build -j 8 .

# Built-in `nix-eval-jobs` replacement emitting NDJSON per derivation
jix eval-jobs -j 8 .#packages.x86_64-linux
```

---

### 7. Rust-Grade Diagnostics (`ariadne` Spans, "Did You Mean?", Cycle Diagrams)

- **Fuzzy attribute & argument hints**: `attribute 'helo' missing` → `Help: did you mean 'hello'?`
- **Infinite recursion cycle visualizer**: renders the unwound cycle ring (`┌─▶ ... └─▶ ...`) with file & line locations.
- **Smart trace filtering**: collapses noisy internal `/nix/store/.../lib/` frames by default; pass `--show-trace` to expand everything.

---

### 8. Interactive `jix repl` & Integrated `jix lsp` (with Live Evaluated Hover!)

- **`jix repl` & `jix eval --debugger`**: Persistent warm VM REPL with **Tab completion** (commands, file paths, builtins, keywords, local bindings, and live dotted attrsets like `pkgs.lib.<Tab>`), persistent history, `x = expr` bindings, `:l <nixpkgs>`, `:lf .`, `:b`, and `:diff a | b`; plus **`jix eval --debugger`** to drop straight into an interactive frame-inspector (`:bt`, `:up`, `:down`, `:locals`, `:p <expr>`) on any runtime error or infinite recursion (zero overhead when off).
- **`jix lsp` (also installed as `jix-lsp`)**: Built-in JSON-RPC 2.0 Nix Language Server over stdio powered by `jix-syntax`, `jix-ir`, and warm `jixd` (with a 15s TTL cache & `$/cancelRequest`) — providing real-time parse, compile, **`jix lint`**, and **missing/unexpected/misspelled call-argument diagnostics with one-click `codeAction` quick-fixes**, **120+ Nix builtin docs**, **live NixOS & Home-Manager option autocomplete/hover**, **flake DSL & `jpetrucciani/hex` spell support** (auto-resolving `{ hex, ... }:` via flake inputs + `.jix-lsp.toml` overrides, chasing local `let` aliases, completing call-site `{ ... }` function args via `builtins.functionArgs`, jumping to definitions via `unsafeGetAttrPos`, and **live Kubernetes YAML hover previews** on `hex` `.build { ... }` / `toYAMLDoc` calls!), **full semantic tokens (`semanticTokens/full`)** (preserving sub-language syntax injections inside `'' ... ''` indented strings while highlighting `${ ... }` Nix interpolations), **workspace-wide cross-file `references` & `rename`** (with safe `inherit` expansion), `inlayHint`, flake input go-to-definition (`flake.nix` ↔ `flake.lock`), document formatting, workspace symbols, and **live evaluated hover**. Nix packages bundle a `jix-lsp` symlink for zero-wrapper VS Code (`"nix.serverPath": "jix-lsp"`) and Zed integration — see [docs/FEATURES.md](docs/FEATURES.md).

---

### 9. Dependency-Aware Live Watch Mode (`jix watch`)

Automatically discovers the **exact** mutable local files read by your Nix evaluation via `TracedVfs` (ignoring immutable `/nix/store/`), watches them, and re-runs cleanly on every save:

```bash
jix watch eval .#myAttr --json
jix watch build .#myPkg
jix watch check . --no-build -j 4
```

---

### 10. Pre-Build Closure Bloat & Dependency Explorer (`jix size` & `jix why-depends`)

Inspect closure bloat and trace dependency chains **before downloading or building anything**, combining `.drv` DAG traversal with local store sizes and remote `.narinfo` sizes:

```bash
# Trace shortest dependency chain(s) in ~225 ms without building:
jix why-depends nixpkgs#hello glibc

# Ranked closure size bar chart (or `--json`):
jix size --top 15 nixpkgs#hello
```

---

### 11. Built-In Nix Static & Perf Linter (`jix lint`)

Fast AST-based linter (`~2 ms` per repo) with `ariadne` source spans and `--json` / `--deny-warnings` CI modes:

```bash
jix lint .
jix lint --deny-warnings --json flake.nix default.nix
```

Built-in rules: `unused-let-binding`, `unused-lambda-param`, `redundant-rec`, `unpinned-fetcher`, `perf-store-path-interp` (catches accidental `${pkgs.path}` / `${./.}` full-directory NAR copies!), and `empty-let`.

---

### 12. Daily-Driver NixOS, CI & Store Superpowers (`rebuild`, `diff-closures`, `gc`, `search`, `log`, `edit`, `jix-comma`, Nix-less Eval, Live `nom` TUI)

- **Nix-less Locked-Flake Pure Evaluation (`JIX_NO_NIX=1`)**: Evaluates locked flakes (`flake.lock`) and `builtins.fetchTarball` / `builtins.fetchurl` on bare CI runners with **zero Nix installation** — wrapping unused inputs in lazy thunks, fetching & NAR-verifying sources into `<cache_dir>/flake-sources/`, and mounting them virtually at `/nix/store/<hash>-source` with 100% bit-for-bit `.drv` hash parity.
- **Multi-target & Classic `jix build`**: Evaluates `.#a .#b .#c`, `-f <file> <attr...>` (automatically unpacking lists/attrsets), or `--dev` in a single shared VM, deduplicates `.drv` uploads, builds in parallel inside one unified live `nom` TUI (`done/total`, `N left`, live `[buildPhase]` badges, `--keep-going` failure tracking, `-L`/`--print-build-logs`, `--dry-run`), and writes `result`, `result-1`, `result-2`... symlinks.
- **`jix rebuild [switch|boot|test|build|dry-build] --flake .#<host> [--target-host user@host] [--darwin] [--plan]`**: Full local or remote NixOS & macOS `nix-darwin` rebuild workflow with 100% bit-for-bit `toplevel` hash parity, unified pre-flight `--plan` (`cache-status` + `diff-closures`), live `nom` TUI build, automatic failure log extraction, parallel `ssh-ng://` remote closure push, post-build `diff-closures`, and `switch-to-configuration` / `darwin-rebuild`.
- **`jix diff-closures [old] <new>`**: `nvd`/`dix`-style closure package version diff (`[A]`/`[R]`/`[U]`/`[D]`/`[C]` + unpacked size delta) walked natively via `nix-daemon`.
- **`jix log <target>` + Automatic Failure Diagnosis**: Reads local `/nix/var/log/nix/drvs/` logs (plain/`.bz2`/`.gz`, `nix log` fallback) with `--tail N`, and automatically prints the failing Nix phase + highlighted root error lines when a build fails.
- **`jix search <query>`**: Sub-15ms fuzzy package search backed by a persistent locked-flake index with instant `/nix/store` presence indicators.
- **`jix gc --analyze` / `jix gc --tui` & `jix size --tui`**: Ranks every GC root (including `.direnv/jix-gcroots/` & system profiles) by total & **unique reclaimable GB**, flags broken/stale roots, supports safe `--keep-generations N` / `--older-than Nd` / `--dry-run` pruning, and includes an interactive `ncdu`-style TUI for both GC roots and closure bloat!
- **`jix edit <installable>`**: Jumps straight to a package or flake attribute's exact file & line in `$EDITOR` via `meta.position` / `unsafeGetAttrPos` (`--print` for scripting).
- **`jix deploy` (Multi-Host Fleet Deploy)**: Evaluates multiple NixOS / `nix-darwin` hosts in a single shared VM, displays a unified fleet `diff-closures` matrix, pushes closures in parallel over `ssh-ng://`, and activates with `--health-cmd` checks and automatic `--rollback-on-fail`.
- **`jix generations [list|diff|rollback]`**: Inspects system/user profile generations, diffs any two generations natively via `diff-closures`, and rolls back cleanly.
- **`jix which <cmd>` & `jix , <cmd>` (`jix-comma` / `,`)**: Native `comma` powered by `nix-index-database` + custom `comma-flake` (default `github:jpetrucciani/nix`) in a compiled `<1 ms` `redb` B-tree (~56k+ commands), with **zero-eval direct binary-cache substitution** via `wopEnsurePath` and a built-in interactive `-c`/`--choose` picker with sticky choices.
- **Native Parallel `jix flake lock` / `jix flake update`** & **`jix push <target> --to <ssh-ng://|s3://|cachix://>`**: Parallel GitHub/GitLab/SourceHut/tarball input locking with rev/age diff tables & `--why-changed`, plus streaming deadlock-free `ssh-ng://`, S3/R2/MinIO (full `s3://` query param & `$POG_URI` / `nixcache` parity, connect/stall timeouts, exponential-backoff retries, **pure-Rust RFC 8032 Ed25519 `.narinfo` signing**), and `cachix://` pushes (including `./result*`, `/nix/store/...`, and `--dev`).

---

### 13. Drop-In Nix CLI, Remote Daemons & Configuration

`jix` supports standard Nix CLI flags and configuration files out of the box:

- **Commands**: `jix eval` (with `--debugger`, `--apply`), `jix build` (multi-target, `-f`, `--dev`, `-k`, `--dry-run`, `-L`), `jix run`, `jix shell`, `jix develop`, `jix print-dev-env`, `jix rebuild` (with `--target-host`, `--darwin`, `--plan`), `jix deploy`, `jix generations`, `jix which` / `jix ,` (`jix-comma`), `jix diff-closures`, `jix log`, `jix search`, `jix gc` (native `wopCollectGarbage` + `--analyze` / `--tui`) / `jix store roots`, `jix edit`, `jix flake show|metadata|check|lock|update`, `jix repl`, `jix lsp` (`jix-lsp`), `jix watch`, `jix lint`, `jix size` / `bloat`, `jix why-depends`, `jix push` / `copy` (with `--dev`), `jix eval-jobs`, `jix drv-diff` / `why-changed`, `jix cache-status`, `jix daemon`, `jix direnv-rc`, `jix completions` (with dynamic `.#<Tab>` flake attribute completion).
- **Standard flags**: `--impure`, `--apply EXPR`, `--no-write-lock-file`, `-k`/`--keep-going`, `--dry-run`, `-L`/`--print-build-logs`, `-f`/`--file`, `--arg NAME EXPR`, `--argstr NAME VAL`, `--option KEY VAL`, `--override-input INPUT REF`, `--store URI`, `--show-trace`, `-I prefix=path`, `--strict`, `--json`, `--raw`, `--stats`.
- **Remote Nix daemons**: Speaks native Nix worker protocol 1.35 (`0x0123`) over local Unix sockets (`daemon`, `unix:///...`) AND remote SSH (`--store ssh-ng://user@host[:port]`, `NIX_REMOTE=ssh-ng://...`).
- **Fast daemon-backed store path lookups**: Uses `wopQueryPathInfo (26)` to look up NAR hashes of existing `/nix/store/` paths (e.g. `${pkgs.path}`) in ~0.2 ms instead of re-walking 200+ MB on disk, and direct `flake.lock` / pinned `fetchTarball` / `fetchurl` resolution with zero subprocess spawns when already in `/nix/store` or `<cache_dir>/flake-sources/`.
- **Configuration precedence**: `/etc/nix/nix.conf` → `~/.config/nix/nix.conf` → `NIX_CONFIG` → `/etc/nix/jix.conf` → `~/.config/jix/jix.conf` → `NIX_REMOTE` / `JIX_CACHE_DIR` / `JIX_NO_NIX` / `JIX_COMMA_FLAKE` / `JIX_PUSH_URI` / `POG_URI`.

Example `~/.config/jix/jix.conf`:

```ini
cache = true
l15-cache = true
use-daemon = false
# comma-flake = github:jpetrucciani/nix
# default-nixpkgs = /nix/store/...-source
```

---

## Architecture & Formal Verification

| Crate                             | Purpose                                                                                                                             | Safety                    |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- | ------------------------- |
| [`jix-arena`](crates/jix-arena)   | Cache-friendly bump allocator & multi-threaded `FxHash` string interner                                                             | Audited `unsafe`          |
| [`jix-value`](crates/jix-value)   | 8-byte NaN-boxed `Value`, SoA `AttrSet`, single-word atomic lock-free `Thunk` (`tla/ThunkForce.tla`)                                | Audited `unsafe`          |
| [`jix-syntax`](crates/jix-syntax) | Zero-copy flat-arena Nix lexer & recursive-descent parser                                                                           | `#![forbid(unsafe_code)]` |
| [`jix-ir`](crates/jix-ir)         | Register bytecode compiler, 13 superinstructions, strictness analysis, compact v5 varint/delta-span L1.5 codec                      | `#![forbid(unsafe_code)]` |
| [`jix-cache`](crates/jix-cache)   | Formally verified `HashAtRead` VFS tracer (`tla/EvalCache.tla`), lock-free zero-write L2 cache & lazy `redb` L1.5 store             | `#![forbid(unsafe_code)]` |
| [`jix-jit`](crates/jix-jit)       | Optional Tier 1 Cranelift native JIT compiler (`--features jit`)                                                                    | Audited `unsafe`          |
| [`jix-vm`](crates/jix-vm)         | Register VM, 120+ builtins, lazy flakes, virtual store (`tla/FlakeSourceCache.tla`), `nix-daemon` 1.35 (`tla/BuildProgress.tla`)    | `#![forbid(unsafe_code)]` |
| [`jix-cli`](crates/jix-cli)       | Flake CLI, `direnv`/`print-dev-env`, `jixd` (`tla/DaemonSession.tla`), streaming `push` (`tla/BinaryCachePush.tla`), `comma`, `lsp` | `#![forbid(unsafe_code)]` |

Six concurrency and protocol state machines are exhaustively model-checked with [`everystate`](docs/VERIFICATION.md) (TLA+) — see [CHANGELOG.md](CHANGELOG.md), [docs/FEATURES.md](docs/FEATURES.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md), and [docs/VERIFICATION.md](docs/VERIFICATION.md) for release notes, hands-on guides, deep technical details, and TLA+ proofs.

## License

MIT — see [LICENSE](LICENSE).
