# `jix` Killer Features Guide

Beyond matching upstream Nix 2.34's `drvPath` & `outPath` hashes bit-for-bit at 2×–3,600× speed, `jix` ships a suite of daily-driver Nix workflows built right into the single binary.

---

## Table of Contents

1. [Instant `direnv` Integration (`use jix`, `use nix`, `use flake`)](#1-instant-direnv-integration)
2. [Live `nom`-Style Build Progress (`jix build`)](#2-live-nom-style-build-progress)
3. [Interactive `jix repl` with Tab Completion & History](#3-interactive-jix-repl-with-tab-completion--history)
4. [Shell Tab Completions (`jix completions`)](#4-shell-tab-completions)
5. [Resident Warm Evaluator Daemon (`jix daemon` / `jixd`)](#5-resident-warm-evaluator-daemon)
6. [Pre-Build Binary Cache Preview (`jix cache-status`)](#6-pre-build-binary-cache-preview)
7. [Pre-Build Closure Bloat & Dependency Explorer (`jix size` & `jix why-depends`)](#7-pre-build-closure-bloat--dependency-explorer)
8. [Semantic Derivation Diff (`jix why-changed` / `jix drv-diff`)](#8-semantic-derivation-diff)
9. [Smart `jix flake update --why-changed`](#9-smart-jix-flake-update---why-changed)
10. [Multi-Core `jix flake check -j` & Built-In `jix eval-jobs`](#10-multi-core-jix-flake-check--j--jix-eval-jobs)
11. [Dependency-Aware Live Watch Mode (`jix watch`)](#11-dependency-aware-live-watch-mode)
12. [Integrated Nix Language Server (`jix lsp`) with Live Hover](#12-integrated-nix-language-server-with-live-hover)
13. [Static & Performance Linter (`jix lint`)](#13-static--performance-linter)
14. [Evaluator Profiler & Flamegraphs (`--profile` / `--flamegraph`)](#14-evaluator-profiler--flamegraphs)
15. [Parallel Store Pusher (`jix push`) & Remote `ssh-ng://` Daemons](#15-parallel-store-pusher--remote-daemons)
16. [Rust-Grade Diagnostics & Configuration](#16-rust-grade-diagnostics--configuration)

---

## 1. Instant `direnv` Integration

`jix print-dev-env --cache` evaluates flakes (`.#devShells.<system>.default`), `shell.nix`, and `default.nix` (`pkgs.mkShell`, `pkgs.buildEnv`, `inputsFrom`, `packages`, `buildInputs`, `nativeBuildInputs`, transitive `propagated-build-inputs`, `env`, `PKG_CONFIG_PATH`, `PYTHONPATH`, `NIX_CFLAGS_COMPILE`, `NIX_LDFLAGS`, and `shellHook`), realizes missing inputs through `nix-daemon`, and caches the resulting bash environment in a lock-free atomic L2 cache (**~1.8 ms** on warm hit with zero disk writes).

### Setup

If installed via Nix (`github:jpetrucciani/jix` or `github:jpetrucciani/nix`), the hook is bundled at `${pkgs.jix}/share/jix-direnv/direnvrc`:

```bash
# In ~/.config/direnv/direnvrc (or Home Manager programs.direnv.stdlib)
source ${pkgs.jix}/share/jix-direnv/direnvrc
```

Or install manually from any `jix` binary:

```bash
mkdir -p ~/.config/direnv/lib
jix direnv-rc > ~/.config/direnv/lib/jix.sh
```

### Usage in `.envrc`

```bash
use jix                      # auto-detects shell.nix, flake.nix, or default.nix
use jix || use nix           # fallback to upstream `use nix` on any error
use jix .# || use flake      # flake devShell with fallback to `use flake`
use jix .#dev                # explicit devShell attribute
use jix default.nix          # explicit file
```

### Zero-Edit Drop-In Override for Existing Repos

Export `JIX_OVERRIDE_DIRENV=1` in your shell environment to make existing `.envrc` files using `use nix` or `use flake` automatically try `jix` first and fall back seamlessly to upstream `use_nix` / `use_flake` on any error:

```bash
export JIX_OVERRIDE_DIRENV=1
```

You can also enter cached shells directly without `direnv`:

```bash
jix develop --cache
jix develop --cache -c cargo test
```

---

## 2. Live `nom`-Style Build Progress

`jix build` (and `:b` inside `jix repl`) speaks Nix worker protocol 1.35 directly to `nix-daemon` and decodes structured daemon activity events (`STDERR_START_ACTIVITY`, `STDERR_STOP_ACTIVITY`, `STDERR_RESULT` `SetPhase` & `BuildLogLine`) into clean, `nix-output-monitor`-style progress output on `stderr` automatically — no wrapper pipe needed!

### What It Looks Like

```text
  ↓ fetching bash-5.2p37...
  ✓ fetched bash-5.2p37 (0.41s)
  ⚙ building my-app-0.1.0...
    ↳ my-app-0.1.0: unpackPhase
    ↳ my-app-0.1.0: buildPhase
    │ Compiling my-app v0.1.0
    ↳ my-app-0.1.0: installPhase
  ✓ built my-app-0.1.0 (1.84s)
```

> **Note:** If the target's output path is already valid in `/nix/store`, `jix build` takes an instant fast path (`wopIsValidPath`) and skips calling the daemon, so you won't see build progress lines for already-cached derivations.

### Try It Live Right Now

Run a quick uncached test derivation to see live build phases and streaming logs in action:

```bash
jix build --no-link --print-out-paths -E '
  let p = import <nixpkgs> {};
  in p.runCommand "jix-nom-demo" {} "
    echo step 1: configuring...
    sleep 1
    echo step 2: compiling...
    sleep 1
    echo done > $out
  "
'
```

Or build an uncached `stdenv.mkDerivation` package (e.g. `jix build .#myPackage`) to see live `unpackPhase` / `configurePhase` / `buildPhase` / `installPhase` transitions.

---

## 3. Interactive `jix repl` with Tab Completion & History

`jix repl` runs a persistent warm `Vm` with full readline line editing, persistent history (`~/.local/share/jix/repl_history`), matching-bracket highlighting, inline history hints, and **context-aware Tab completion**:

- **REPL commands**: `:<Tab>` or `:d<Tab>` completes `:l`, `:lf`, `:env`, `:p`, `:t`, `:a`, `:b`, `:diff`, `:?`, `:q`
- **File paths**: `:l ./<Tab>` and `:lf <Tab>` complete directories, `.nix` files, and `<nixpkgs>`
- **Globals, builtins & keywords**: `bui<Tab>` → `builtins`, plus every variable bound with `x = ...`, `:l`, or `:lf`
- **Live dotted attrsets**: `builtins.<Tab>`, `pkgs.lib.<Tab>`, `flake.packages.x86_64-linux.<Tab>` walk the live attrset spine in microseconds and complete matching keys (automatically quoting keys with spaces or special characters!)

### Commands Inside `jix repl`

```text
jix-repl> :lf .                          # load flake outputs + `flake` into scope
jix-repl> :l <nixpkgs>                   # load nixpkgs attributes into scope
jix-repl> x = { a = 1; b = { c = 2; }; } # bind variable
jix-repl> x.b.<Tab>                      # completes `c`
jix-repl> :env                           # list bound REPL variables
jix-repl> :p x                           # deeply evaluate & print
jix-repl> :t hello                       # print value type
jix-repl> :a builtins                    # list attribute names
jix-repl> :b hello                       # build derivation via nix-daemon (live nom output)
jix-repl> :diff hello | hello.overrideAttrs { FOO = "1"; }  # in-session semantic drv diff
```

Non-TTY / piped stdin (`echo '1 + 1' | jix repl`) automatically falls back to a clean line reader for scripting.

---

## 4. Shell Tab Completions

Generate tab completions for `bash`, `zsh`, `fish`, `elvish`, or `powershell`:

```bash
# Bash
jix completions bash > ~/.local/share/bash-completion/completions/jix

# Zsh (place in a directory on $fpath)
jix completions zsh > ~/.zfunc/_jix

# Fish
jix completions fish > ~/.config/fish/completions/jix.fish
```

When installed from the Nix flake (`github:jpetrucciani/jix`) or `github:jpetrucciani/nix`, bash, zsh, and fish completions are installed automatically into `$out/share/`.

---

## 5. Resident Warm Evaluator Daemon

`jix daemon` (`jixd`) keeps immutable `/nix/store/` imports, evaluated flakes, NAR hashes, and compiled bytecode hot in RAM over a Unix socket (`$XDG_RUNTIME_DIR/jixd.sock`), while evicting mutable workspace files between requests.

```bash
# Start manually (optional — `--daemon` auto-spawns if not running)
jix daemon start --prewarm

# Set a custom RSS auto-recycle ceiling (default: 2048 MiB; 0 disables)
jix daemon start --max-rss-mb 2048

# Evaluate brand-new expressions in ~2-5 ms against warm nixpkgs
jix eval --daemon --stats -E '(builtins.getFlake ".").legacyPackages.x86_64-linux.hello.outPath'

# Inspect RSS, uptime, cached imports/flakes, and request count
jix daemon status
jix daemon stop
```

Set `use-daemon = true` in `~/.config/jix/jix.conf` to route `jix eval` through `jixd` automatically.

---

## 6. Pre-Build Binary Cache Preview

Before kicking off a large build, see what is already local, what will substitute from binary caches (with download & unpacked sizes), and what must compile locally:

```bash
jix cache-status nixpkgs#hello
jix cache-status --substituter https://my-org.cachix.org .#default
jix cache-status --json .#default
```

```text
jix cache-status (792 total outputs in closure)
  ✓ Local (/nix/store):        68 path(s)
  ↓ Remote binary cache:      724 path(s) (1603.9 MB download / 3901.6 MB unpacked)
  ⚙ Will build locally:         0 path(s)
```

---

## 7. Pre-Build Closure Bloat & Dependency Explorer

Inspect closure sizes and dependency chains **before downloading or building anything**, walking the `.drv` DAG and combining local store metadata with remote `.narinfo` sizes:

```bash
# Shortest dependency chain(s) from a derivation to a dependency needle
jix why-depends nixpkgs#hello glibc

# Top-N largest outputs in the closure (alias: `jix bloat`)
jix size --top 15 nixpkgs#hello
jix size --json .#default
```

---

## 8. Semantic Derivation Diff

Pinpoint why two derivations produce different hashes in a single shared VM (evaluating `nixpkgs` only once!) without needing to materialize `.drv` files to `/nix/store`:

```bash
# Alias: `jix drv-diff`
jix why-changed \
  --expr-a '(import <nixpkgs> {}).hello' \
  --expr-b '((import <nixpkgs> {}).hello).overrideAttrs { MY_FLAG = "changed"; }'

# Compare flake installables, .nix files, or /nix/store/*.drv paths
jix why-changed .#pkgA .#pkgB --max-depth 8
```

Filters out cascading store-path hash renames to highlight the exact `env`, `args`, `builder`, `inputSrcs`, or `inputDrvs` root cause.

---

## 9. Smart `jix flake update --why-changed`

Snapshot your target derivation before running `nix flake update`, re-evaluate afterward, and print a semantic derivation diff so you see **exactly what will rebuild and why** before committing `flake.lock`:

```bash
jix flake update --why-changed .#default
jix flake update --why-changed .#nixosConfigurations.myhost.config.system.build.toplevel nixpkgs
```

---

## 10. Multi-Core `jix flake check -j` & `jix eval-jobs`

Evaluate flake checks or package matrices across CPU cores using warm per-worker VMs:

```bash
# Evaluate & build all checks.<system>.* in parallel
jix flake check -j 8 .

# Eval-only check (no builds)
jix flake check --no-build -j 8 .

# Built-in `nix-eval-jobs` replacement emitting one NDJSON line per derivation
jix eval-jobs -j 8 .#packages.x86_64-linux
```

---

## 11. Dependency-Aware Live Watch Mode

`jix watch` records the **exact** mutable local files read by your evaluation via `TracedVfs` (ignoring immutable `/nix/store/`), watches only those dependencies, and re-runs on every save:

```bash
jix watch eval .#myAttr --json
jix watch build .#myPkg
jix watch check . --no-build -j 4
jix watch --interval-ms 150 eval -E 'import ./expr.nix'
```

---

## 12. Integrated Nix Language Server with Live Hover

`jix lsp` runs a JSON-RPC 2.0 Nix Language Server over `stdio` powered by `jix-syntax` and `jix-ir`:

- Real-time parse & compile diagnostics with exact spans
- Completions for builtins, globals, keywords, and local bindings
- Document symbols & go-to-definition (local bindings and relative `.nix` imports)
- **Live evaluated hover**: when `jix daemon` (`jixd`) is running, hovering expressions evaluates them in ~2–5 ms to show real types, `version`, `meta.description`, and `outPath` (with instant static fallback when offline)

Configure your editor (Neovim `lspconfig`, Helix, Zed, VS Code) to launch `jix lsp` for `.nix` files.

---

## 13. Static & Performance Linter

Fast AST-based Nix linter (`~2 ms` per repo) with `ariadne` source spans and CI modes:

```bash
jix lint .
jix lint --deny-warnings --json flake.nix default.nix
```

Built-in rules:

| Rule                     | Catches                                                                            |
| ------------------------ | ---------------------------------------------------------------------------------- |
| `unused-let-binding`     | Dead `let` bindings never referenced in the body                                   |
| `unused-lambda-param`    | Unused function parameters (respects `_` prefix)                                   |
| `redundant-rec`          | `rec { ... }` sets whose attributes never reference each other                     |
| `unpinned-fetcher`       | `fetchTarball` / `fetchGit` / `fetchurl` calls without a `sha256` / `hash` / `rev` |
| `perf-store-path-interp` | Accidental `${pkgs.path}` / `${./.}` full-directory NAR copies in strings          |
| `empty-let`              | Empty `let in ...` blocks                                                          |

---

## 14. Evaluator Profiler & Flamegraphs

Zero overhead when disabled; full visibility when hunting slow evaluations or NixOS module blowups:

```bash
# Terminal summary: top 20 slowest files, functions/thunks, and derivations
jix eval --profile .#myPackage.outPath

# Collapsed stacks for flamegraph.pl / inferno
jix eval --flamegraph eval.folded .#myPackage.outPath

# Native Speedscope JSON (drag-and-drop into https://www.speedscope.app)
jix eval --flamegraph eval.json .#myPackage.outPath
```

---

## 15. Parallel Store Pusher & Remote Daemons

Push closures directly to remote stores over native worker protocol 1.35 (`wopIsValidPath` + parallel `wopAddToStore`):

```bash
# Alias: `jix copy`
jix push .#myPackage --to ssh-ng://builder@host
jix push .#myPackage --no-deps --to unix:///nix/var/nix/daemon-socket/socket
```

Any command (`eval`, `build`, `develop`, `repl`, `cache-status`) also accepts `--store ssh-ng://user@host[:port]` or `NIX_REMOTE=ssh-ng://...`.

---

## 16. Rust-Grade Diagnostics & Configuration

- **Fuzzy suggestions**: `attribute 'helo' missing` → `Help: did you mean 'hello'?`
- **Cycle visualizer**: infinite recursion errors render the unwound cycle ring (`┌─▶ ... └─▶ ...`) with file & line spans.
- **Smart trace filtering**: collapses noisy `/nix/store/.../lib/` frames by default; pass `--show-trace` for full traces.
- **Config precedence**: `/etc/nix/nix.conf` → `~/.config/nix/nix.conf` → `NIX_CONFIG` → `/etc/nix/jix.conf` → `~/.config/jix/jix.conf` → env vars (`NIX_REMOTE`, `JIX_CACHE_DIR`).

Example `~/.config/jix/jix.conf`:

```ini
cache = true
l15-cache = true
use-daemon = false
# default-nixpkgs = /nix/store/...-source
```
