# `jix` Killer Features Guide

Beyond matching upstream Nix 2.34's `drvPath` & `outPath` hashes bit-for-bit at 2×–3,600× speed, `jix` ships a suite of daily-driver Nix workflows built right into the single binary.

---

## Table of Contents

1. [Instant `direnv` Integration (`use jix`, GC-Safe Roots, `jixd` Miss Acceleration)](#1-instant-direnv-integration)
2. [Live `nom`-Style ANSI TUI Build Dashboard (`jix build`)](#2-live-nom-style-build-progress)
3. [Closure Package Version Diff (`jix diff-closures`) & `jix rebuild`](#3-closure-diff--jix-rebuild)
4. [Interactive `jix repl` with Tab Completion & History](#4-interactive-jix-repl-with-tab-completion--history)
5. [Dynamic Shell Tab Completions (`jix completions`)](#5-shell-tab-completions)
6. [Resident Warm Evaluator Daemon (`jix daemon` / `jixd`)](#6-resident-warm-evaluator-daemon)
7. [Pre-Build Binary Cache Preview (`jix cache-status`)](#7-pre-build-binary-cache-preview)
8. [Pre-Build Closure Bloat & Dependency Explorer (`jix size` & `jix why-depends`)](#8-pre-build-closure-bloat--dependency-explorer)
9. [Semantic Derivation Diff (`jix why-changed` / `jix drv-diff`)](#9-semantic-derivation-diff)
10. [Smart `jix flake update --why-changed`](#10-smart-jix-flake-update---why-changed)
11. [Multi-Core `jix flake check -j` & Built-In `jix eval-jobs`](#11-multi-core-jix-flake-check--j--jix-eval-jobs)
12. [Dependency-Aware Live Watch Mode (`jix watch`)](#12-dependency-aware-live-watch-mode)
13. [Integrated Nix Language Server (`jix lsp`) with 120 Builtin Docs, Formatting & Live Hover](#13-integrated-nix-language-server-with-live-hover)
14. [Static & Performance Linter (`jix lint`)](#14-static--performance-linter)
15. [Evaluator Profiler & Flamegraphs (`--profile` / `--flamegraph`)](#15-evaluator-profiler--flamegraphs)
16. [Parallel Binary Cache Pusher (`jix push`) & Remote Daemons](#16-parallel-binary-cache-pusher-jix-push--remote-daemons)
17. [Nix-less Locked-Flake Evaluation (`JIX_NO_NIX=1`) & Static `musl` CI Binaries](#17-nix-less-locked-flake-evaluation-jix_no_nix1--static-musl-ci-binaries)
18. [Daily-Driver Commands (`deploy`, `generations`, `which`/`,`/`jix-comma`, `log`, `search`, `gc`, `edit`, `eval --debugger`)](#18-daily-driver-commands-deploy-generations-whichjix-comma-log-search-gc-edit-eval---debugger-remote-rebuild)
19. [Rust-Grade Diagnostics & Configuration](#19-rust-grade-diagnostics--configuration)

---

## 1. Instant `direnv` Integration

`jix print-dev-env --cache` evaluates flakes (`.#devShells.<system>.default`), `shell.nix`, and `default.nix` (`pkgs.mkShell`, `pkgs.buildEnv`, `inputsFrom`, `packages`, `buildInputs`, `nativeBuildInputs`, transitive `propagated-build-inputs`, `env`, `PKG_CONFIG_PATH`, `PYTHONPATH`, `NIX_CFLAGS_COMPILE`, `NIX_LDFLAGS`, and `shellHook`), realizes missing inputs through `nix-daemon`, **pins GC-safe indirect roots** in `.direnv/jix-gcroots/` via `wopAddIndirectRoot` (pruning stale roots on rebuild so `nix-collect-garbage` never deletes cached shells), and caches the resulting bash environment in a lock-free atomic L2 cache (**~1.8 ms** on warm hit with zero disk writes).

On an L2 cache miss (after editing `default.nix` or `flake.nix`), passing `--daemon` (or simply having `jix daemon` running) routes the evaluation through the warm resident `jixd` VM, turning post-edit reloads from seconds into milliseconds!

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

You can also enter cached shells directly without `direnv`, or build/push an entire devShell closure for CI & binary caching in one command:

```bash
jix develop --cache
jix develop --cache -c cargo test

# Realize the full devShell closure (buildInputs, paths, shellHook & env refs)
# into a <1ms store manifest symlinked at ./result:
jix build --dev

# Realize and push the entire devShell runtime closure straight to S3/R2/Cachix/ssh-ng:
jix push --dev --to s3://my-nix-cache
```

Evaluation errors inside `buildInputs`, `paths`, `shellHook`, or `env` fail immediately with full `file:line` stack traces rather than caching partial environments, allowing `use jix || use nix` to fall back cleanly.

---

## 2. Live `nom`-Style Build Progress

`jix build` (and `:b` inside `jix repl`, plus `jix rebuild`) speaks Nix worker protocol 1.35 directly to `nix-daemon` and decodes structured daemon activity events (`STDERR_START_ACTIVITY`, `STDERR_STOP_ACTIVITY`, `STDERR_RESULT` `SetPhase`, `ResProgress`, `ResSetExpected`, and `BuildLogLine`) into an **in-place multi-line ANSI TUI dashboard** on TTY `stderr` (animated spinner, elapsed time, `done/total` and `N left` progress counters, live `[configurePhase]` / `[buildPhase]` / `[installPhase]` badges, failure tracking under `--keep-going`, and width-truncated log tails), and automatically falls back to clean zero-ANSI plain lines when piped.

Supports multi-target batches in a single shared VM (`jix build .#a .#b .#c`), classic `-f <file> <attr...>` (automatically unpacking lists/attrsets of derivations like `jix build -f . buildInputs`), `--dev`, `-k`/`--keep-going`, `--dry-run` (via native `wopQueryMissing`), `-L`/`--print-build-logs`, and `--no-write-lock-file`.

### What It Looks Like

```text
  ✓ fetched bash-5.2p37 (0.41s)
  ⠋ jix build [00:02] · ⚙ active 1 · ✓ built 0/2 · ↓ fetched 1/1 · 2 left
  └─ ⚙ my-app-0.1.0 [buildPhase] (1.8s)
     ↳ Compiling my-app v0.1.0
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

## 3. Closure Diff & `jix rebuild`

### `jix diff-closures` (`nvd` / `dix`-Style Package Version Diff)

Walks full runtime closures natively via `nix-daemon` (`wopQueryPathInfo` BFS with exact NAR sizes), parses store-path `(pname, version)` pairs, and prints Added `[A]`, Removed `[R]`, Upgraded `[U]`, Downgraded `[D]`, Changed `[C]`, and Rebuilt package deltas plus unpacked closure size diff:

```bash
# Compare two system profiles, derivations, or flake installables:
jix diff-closures /run/current-system ./result

# Omit the first argument to diff `/run/current-system` against a target:
jix diff-closures ./result
jix diff-closures --json /run/current-system ./result
```

### `jix rebuild` (Fast All-in-One NixOS Rebuild)

Combines fast `jix` evaluation (100% bit-for-bit NixOS `toplevel` hash parity!), optional pre-build `why-changed` derivation diff & `cache-status` preview, live `nom` TUI build, post-build `diff-closures` package summary, and `switch-to-configuration` activation:

```bash
# Evaluate, preview cache, build with live TUI, and show package version diff (no activation):
jix rebuild build --flake . --cache-status

# Full switch with pre-build derivation diff & post-build package diff:
jix rebuild switch --flake .#voyager --diff --cache-status

# Dry-run: evaluate + diff + print exact activation commands without touching the system:
jix rebuild switch --flake . --dry-run
```

Supports `switch`, `boot`, `test`, `build` (default), and `dry-build`, hostname auto-detection for `--flake .`, `--no-activate`, `--sudo` / `--no-sudo`, `--cache`, and `--daemon`.

---

## 4. Interactive `jix repl` with Tab Completion & History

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

## 5. Shell Tab Completions

Generate tab completions for `bash`, `zsh`, `fish`, `elvish`, or `powershell` — including **dynamic live flake attribute completion** (`jix build .#<Tab>`, `jix eval .#packages.x86_64-linux.<Tab>`, `jix rebuild switch --flake .#<Tab>`) backed by `jix __complete-attr` (routing through warm `jixd` when running, falling back to lazy local attrset-spine evaluation):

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

## 6. Resident Warm Evaluator Daemon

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

## 7. Pre-Build Binary Cache Preview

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

## 8. Pre-Build Closure Bloat & Dependency Explorer

Inspect closure sizes and dependency chains **before downloading or building anything**, walking the `.drv` DAG and combining local store metadata with remote `.narinfo` sizes:

```bash
# Shortest dependency chain(s) from a derivation to a dependency needle
jix why-depends nixpkgs#hello glibc

# Top-N largest outputs in the closure (alias: `jix bloat`)
jix size --top 15 nixpkgs#hello
jix size --json .#default
```

---

## 9. Semantic Derivation Diff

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

## 10. Native Parallel `jix flake lock` & `jix flake update`

Resolve GitHub, GitLab, SourceHut, and tarball inputs in parallel via `rayon` + `curl`, compute pure-Rust NAR hashes, register sources directly via `nix-daemon`, print a clean rev/age diff table, and optionally pair with `--why-changed` to see **exactly what will rebuild and why** before committing `flake.lock`:

```bash
jix flake lock .
jix flake update --dry-run .
jix flake update --why-changed .#default
jix flake update --why-changed .#nixosConfigurations.myhost.config.system.build.toplevel nixpkgs
```

---

## 11. Multi-Core `jix flake check -j` & `jix eval-jobs`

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

## 12. Dependency-Aware Live Watch Mode

`jix watch` records the **exact** mutable local files read by your evaluation via `TracedVfs` (ignoring immutable `/nix/store/`), watches only those dependencies, and re-runs on every save using a **persistent warm in-process `Vm`** (or `--daemon` via `jixd`) so immutable `/nix/store/` imports stay hot in RAM across edits:

```bash
jix watch eval .#myAttr --json
jix watch --daemon eval .#myAttr --json
jix watch build .#myPkg
jix watch check . --no-build -j 4
jix watch --interval-ms 150 eval -E 'import ./expr.nix'
```

---

## 13. Integrated Nix Language Server with Live Hover

`jix lsp` runs a JSON-RPC 2.0 Nix Language Server over `stdio` powered by `jix-syntax` and `jix-ir`:

- **Real-time parse, compile, `jix lint` & call-argument diagnostics** with exact spans and **one-click `textDocument/codeAction` quick-fixes** (`redundant-rec`, `unused-let-binding`, `empty-let`, `unused-lambda-param`, plus live missing required args & fuzzy misspelled-arg fixes for local lambdas and `hex`/flake callees!)
- **IDE refactoring, semantic highlighting & inlay hints**: `textDocument/semanticTokens/full` (preserving sub-language syntax injections like bash/yaml/python inside `'' ... ''` indented strings while still highlighting `${ ... }` Nix interpolations), workspace-wide cross-file `textDocument/references` & `textDocument/rename` (following `import` edges with shadowing awareness & safe `inherit` expansion), `textDocument/inlayHint` (`let` type hints), and a 15s TTL `jixd` cache with `$/cancelRequest` support
- **120+ Builtin hover & completion docs**: Nix type signatures, concise descriptions, and examples for `builtins.<name>` and top-level builtins (`import`, `map`, `derivation`, `fetchTarball`, etc.)
- **Live NixOS & Home-Manager option autocomplete, hover & declaration jumps**: queries `nixosConfigurations.<host>.options` & `homeConfigurations` via warm `jixd` across dotted paths, nested attrsets, `lib.mkIf`/`lib.mkMerge`, and `home-manager.users.<user>`
- **Flake DSL & `jpetrucciani/hex` spell support (with Live K8s YAML Hover Preview!)**: detects top-level `{ hex, pkgs, lib, config, ... }:` params, resolves `hex` automatically via `packages.<sys>.deps.hex` or `inputs.hex.packages.<sys>.deps.hex`, chases local `let`/`inherit` aliases (`let g = hex.k8s.gateway-api; in g.http.<Tab>`), completes call-site `{ ... }` function arguments via `builtins.functionArgs`, jumps to definitions via `unsafeGetAttrPos`, and **renders live Kubernetes YAML manifests in hover** when hovering `(g.http.build { ... })`, `(e.envoy_proxy.build { ... })`, `(hex.toYAMLDoc { ... })`, or local `hex` wrappers!
- **Flake input jump-to-definition**: jumps from `inputs.<name>` or `outputs = { self, <name>, ... }:` in any `.nix` file to `flake.nix`, and from `flake.nix` declarations directly to the matching resolved node in `flake.lock`
- **Document formatting (`textDocument/formatting`)**: delegates to `nixfmt` / `nixpkgs-fmt` / `alejandra` when on `PATH`, with a clean built-in fallback
- **Workspace-wide symbol search (`workspace/symbol`)**: indexes `.nix` files across the workspace for instant cross-file navigation
- **Live evaluated hover**: when `jix daemon` (`jixd`) is running, hovering expressions evaluates them in ~2–5 ms to show real types, `functionArgs` signatures, `version`, `meta.description`, and `outPath` (with instant static fallback when offline)

Optional `.jix-lsp.toml` at your repo root customizes flake parameter bindings (even for standalone `hex` spells or custom DSLs):

```toml
flake = "."
host = "voyager"

[bindings]
hex = "github:jpetrucciani/hex#packages.<sys>.deps.hex"
```

Configure your editor to launch `jix lsp` (or the bundled `jix-lsp` symlink) for `.nix` files:

**Zed (`~/.config/zed/settings.json`):**

```json
{
  "languages": {
    "Nix": {
      "language_servers": ["nixd", "!nil"]
    }
  },
  "lsp": {
    "nixd": {
      "binary": {
        "path": "jix",
        "arguments": ["lsp"]
      }
    }
  }
}
```

**VS Code (`settings.json` with `jnoortheen.nix-ide`):**

```json
{
  "nix.enableLanguageServer": true,
  "nix.serverPath": "jix-lsp"
}
```

---

## 14. Static & Performance Linter

Fast AST-based Nix linter (`~2 ms` per repo) with `ariadne` source spans and CI modes:

```bash
jix lint .
jix lint --deny-warnings --json flake.nix default.nix
```

Built-in rules (shared with `jix lsp`):

| Rule                     | Severity | Catches                                                                            |
| ------------------------ | -------- | ---------------------------------------------------------------------------------- |
| `unused-let-binding`     | warning  | Dead `let` bindings, including transitively dead binding chains                    |
| `unused-lambda-param`    | warning  | Unused single-arg or `{ ... }:` function parameters (respects `_` prefix)          |
| `unused-at-param`        | warning  | Unused `args@{ ... }:` pattern bindings                                            |
| `unused-flake-input`     | warning  | `flake.nix` inputs declared in `inputs` but not referenced in `outputs`            |
| `unreachable-branch`     | warning  | Dead `if true`, `if false`, and `lib.mkIf false { ... }` branches                  |
| `redundant-rec`          | warning  | `rec { ... }` sets whose attributes never reference each other                     |
| `unpinned-fetcher`       | warning  | `fetchTarball` / `fetchGit` / `fetchurl` calls without a `sha256` / `hash` / `rev` |
| `placeholder-hash`       | warning  | Placeholder hashes (`lib.fakeHash`, `""`, `sha256-AAAA...`) in FOD attributes      |
| `nested-with`            | warning  | Nested `with a; with b; ...` blocks with ambiguous attribute resolution            |
| `impure-search-path`     | warning  | Impure `<nixpkgs>` search paths used inside a flake repository                     |
| `legacy-let`             | warning  | Deprecated `let { body = ...; }` syntax                                            |
| `perf-store-path-interp` | warning  | Accidental `${pkgs.path}` / `${./.}` full-directory NAR copies in strings          |
| `empty-let`              | warning  | Empty `let in ...` blocks                                                          |
| `shadowed-variable`      | hint     | Lexical shadowing of outer `let`/parameter bindings (advisory)                     |

---

## 15. Evaluator Profiler & Flamegraphs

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

## 16. Parallel Binary Cache Pusher (`jix push`) & Remote Daemons

Push closures directly to S3, Cloudflare R2, MinIO, Cachix, or remote `ssh-ng://` stores with **pure-Rust RFC 8032 Ed25519 `.narinfo` signing** (zero `nix` subprocesses), streaming compression/upload (deadlock-free on multi-gigabyte closures), connect/stall timeouts, and exponential-backoff retries with fresh SigV4 timestamps:

```bash
# Alias: `jix copy` — accepts flake targets, ./result* symlinks, /nix/store/... paths, -f <file>, or --dev
jix push .#myPackage --to ssh-ng://builder@host
jix push ./result --to "s3://my-nix-cache?profile=cloudflare&endpoint=https://acct.r2.cloudflarestorage.com&compression=zstd&secret-key=/path/to/cache.sec"
jix push --dev --to cachix://my-cache

# When --to is omitted, automatically reads $JIX_PUSH_URI or $POG_URI (drop-in `nixcache` compatibility):
jix push ./result
```

Any command (`eval`, `build`, `develop`, `repl`, `cache-status`) also accepts `--store ssh-ng://user@host[:port]` or `NIX_REMOTE=ssh-ng://...`.

---

## 17. Nix-less Locked-Flake Evaluation (`JIX_NO_NIX=1`) & Static `musl` CI Binaries

On bare Linux/macOS CI runners with **no Nix installation** (no `nix` binary, no `/nix/store`, no `nix-daemon` — or explicitly forced via `JIX_NO_NIX=1`), `jix` can evaluate locked flakes (`flake.lock`) and `builtins.fetchTarball` / `builtins.fetchurl` purely in userspace:

- **Lazy `flake.lock` inputs**: unused flake inputs are wrapped in lazy thunks and never fetched or evaluated.
- **Verified virtual store mounts**: fetches locked `github`, `gitlab`, `sourcehut`, `tarball`, and `git` inputs directly via `curl` + `tar`/`unzip`/`git` (honoring `access-tokens` / `GITHUB_TOKEN` / `GITLAB_TOKEN`), cryptographically verifies SHA-256 NAR hashes before atomic commit into `<cache_dir>/flake-sources/<hash>-source`, and mounts them transparently at `/nix/store/<hash>-source` so every `.drv` hash matches upstream Nix bit-for-bit.
- **Drop-in CI flags**: `jix eval --apply <EXPR>`, `--no-write-lock-file`, and static `musl` Linux binaries (`x86_64-linux`, `aarch64-linux`) + `aarch64-darwin` published on GitHub Releases and `https://static.g7c.us/jix/latest` boot in ~200 ms with zero Nix closure.

```bash
# Pure evaluation on a runner with zero Nix installed:
JIX_NO_NIX=1 jix eval --json .#lib.customPackageDrvPaths.x86_64-linux
```

---

## 18. Daily-Driver Commands (`deploy`, `generations`, `which`/`,`/`jix-comma`, `log`, `search`, `gc`, `edit`, `eval --debugger`, Remote `rebuild`)

```bash
# Multi-target parallel build in one shared VM + unified live nom TUI
jix build .#pkgA .#pkgB .#pkgC

# Multi-host NixOS / nix-darwin fleet deployment (single shared VM + unified diff matrix + rollback)
jix deploy --flake . web1 web2 --dry-run
jix deploy --flake . web1=root@10.0.0.1 web2=root@10.0.0.2 --parallel --health-cmd "systemctl is-system-running" --rollback-on-fail

# Interactive profile generation browser & native closure diff
jix generations list
jix generations diff 41 42
jix generations rollback --dry-run

# Native comma / nix-index-database + custom flake (`comma-flake`, default `github:jpetrucciani/nix`)
# Zero-eval binary-cache substitution via wopEnsurePath, interactive `-c` chooser, `<1 ms` redb index
jix which jq
jix which -u ripgrep             # refresh index from nix-index-database + comma-flake
jix , jq --version               # or `jix-comma jq --version` / `, jq --version`
jix , -c rg --version            # interactive package picker (remembers sticky choice)

# Build logs & automatic failure phase/error extraction
jix log nixpkgs#hello --tail 50
jix log /nix/store/...-foo.drv --raw

# Sub-15ms fuzzy package search (persistent locked-flake index + local /nix/store badges)
jix search ripgrep --flake nixpkgs --limit 10

# Smart GC disk-space analyzer (native wopCollectGarbage), interactive ncdu-style TUI, & safe pruning
jix gc --analyze
jix gc --tui
jix size --tui nixpkgs#hello
jix store roots --json
jix gc --keep-generations 5 --older-than 14d --dry-run

# Open exact source file & line in $EDITOR
jix edit nixpkgs#hello
jix edit --print .#default

# Remote NixOS / macOS nix-darwin deployment & unified pre-flight plan
jix rebuild switch --flake .#server --target-host root@server
jix rebuild switch --flake .#macbook --darwin
jix rebuild switch --flake .#voyager --plan

# NixOS / Home-Manager module (auto-starts warm jixd + direnv + jix-lsp + optional `,`)
# In flake.nix: inputs.jix.nixosModules.default  or  inputs.jix.homeManagerModules.default
# programs.jix = {
#   enable = true;
#   overrideDirenv = true;
#   daemon.enable = true;
#   comma = { enable = true; flake = "github:jpetrucciani/nix"; };
# };

# Interactive stack-frame debugger on evaluation errors
jix eval --debugger .#brokenAttr
# inside jix-dbg>: :bt | :up | :down | :frame 2 | :locals | :p expr | :q
```

---

## 19. Rust-Grade Diagnostics & Configuration

- **Fuzzy suggestions**: `attribute 'helo' missing` → `Help: did you mean 'hello'?`
- **Cycle visualizer**: infinite recursion errors render the unwound cycle ring (`┌─▶ ... └─▶ ...`) with file & line spans.
- **Smart trace filtering**: collapses noisy `/nix/store/.../lib/` frames by default; pass `--show-trace` for full traces.
- **Config precedence**: `/etc/nix/nix.conf` → `~/.config/nix/nix.conf` → `NIX_CONFIG` → `/etc/nix/jix.conf` → `~/.config/jix/jix.conf` → env vars (`NIX_REMOTE`, `JIX_CACHE_DIR`, `JIX_NO_NIX`, `JIX_COMMA_FLAKE`, `JIX_PUSH_URI`, `POG_URI`).

Example `~/.config/jix/jix.conf`:

```ini
cache = true
l15-cache = true
use-daemon = false
# comma-flake = github:jpetrucciani/nix
# default-nixpkgs = /nix/store/...-source
```

---

## 20. Fleet Manager, Interactive TUIs, `fix-hash`, `sbom`/`audit`, & `^out` Output Selectors (`v0.3.x`)

```bash
# Colmena-compatible hive.nix & NixOS/nix-darwin flake.fleet manager (eval, build, apply, exec, status --tui)
jix fleet eval -f ./hive.nix --on avalon,estero
jix fleet eval --flake ~/cfg --on voyager,styx                 # NixOS + nix-darwin (`flake.fleet` metadata)
jix fleet build -f ./hive.nix --on @home --dry-run
jix fleet apply -f ./hive.nix --on avalon --rollback-on-fail   # diff-closures matrix + [y/N/d] + live streaming UI
jix fleet apply --flake ~/cfg --on @darwin                     # cross-OS buildOnTarget or local allowLocalDeployment
jix fleet apply -f ./hive.nix --on @home -y --action switch    # non-interactive auto-approve
jix fleet exec -f ./hive.nix --on avalon,estero -- uptime      # fast metadata-only parallel SSH / local exec
jix fleet status -f ./hive.nix --tui                           # live drift, reboot-needed & health TUI

# Interactive TUIs (zero external deps, #![forbid(unsafe_code)])
jix generations --tui [--dry-run]
jix diff-closures --tui /run/current-system ./result
jix eval --profile --tui .#myPkg.outPath
jix search --tui [query]
jix log --tui [target]
jix options --tui [--daemon]
jix flake inputs --tui                                         # duplicate input & `.follows` inspector
jix bloat --tui                                                # auto-resolves ./result, flake, or /run/current-system

# Automatic FOD hash updater (chains src.hash -> cargoHash / vendorHash)
jix fix-hash .#myPkg
jix fix-hash --dry-run -f ./pkg.nix

# CycloneDX 1.5 / SPDX 2.3 SBOM & live OSV.dev CVE scanner
jix sbom /run/current-system --format cyclonedx -o system.cdx.json
jix audit /run/current-system --fail-on high

# Nix ^out / ^bin,lib / ^* output selectors on build & push
jix build .#skopeo^out nixpkgs#openssl^bin,dev .#myPkg^*
jix push .#skopeo^out --to s3://my-bucket

# Zero-waste PR/CI diff (only uncached changed outputs)
jix flake diff origin/main . --uncached --build
```

---

## 21. `jix profile` & Full Upstream `nix` CLI Conformance (`v0.4.0`)

`jix` is a full drop-in replacement for the upstream `nix` CLI — including `nix profile` (`manifest.json` v3 bidirectional parity), `jix fmt` (L2-cached `formatter.<system>` + `nixpkgs-fmt`/`nixfmt` fallback), parallel Ed25519 `jix store verify`, and all store/hash/NAR/registry/flake commands:

```bash
# User profiles (100% compatible with ~/.nix-profile & nix profile, zero buildEnv derivation)
jix profile list [--json]
jix profile add nixpkgs#hello nixpkgs#ripgrep^bin,man
jix profile upgrade --all [--dry-run]
jix profile remove hello
jix profile history && jix profile diff-closures
jix profile rollback [--to 42]
jix profile wipe-history --older-than 30d

# Formatting, store inspection, hashing, derivations, keys, NARs, config & registries
jix fmt --check .
jix path-info -rSh --json --json-format 2 /run/current-system
jix hash file Cargo.toml && jix hash path ./src && jix hash convert --to nix32 sha256-...
jix derivation show -r .#default
jix copy --to s3://my-cache ./result
jix key generate-secret --key-name cache-1 | jix key convert-secret-to-public
jix nar pack ./result > out.nar && jix nar ls -R out.nar && jix nar cat out.nar /bin/hello
jix config show --json && jix config check
jix registry list && jix registry add myflake github:owner/repo

# Parallel store verification, reproducibility rebuilds, stdin builds, expanded flake show
jix store verify -r /run/current-system
jix store verify --sigs-needed 1 --trusted-public-keys cache-1:... ./result
jix build --rebuild .#default
printf '%s\n' .#a .#b | jix build --stdin --no-link
jix flake show --all-systems --legacy --json .
jix flake init -t templates#default && jix flake new -t templates#default ./my-proj

# Bottom-up semantic rebuild root-cause analyzer (blast radius + uncached count + source content diffs)
jix why-rebuild .#myPkg
jix why-rebuild --tui .#myPkg
jix why-rebuild --base origin/main --markdown .#nixosConfigurations.voyager
jix why-rebuild --base origin/main --json .#nixosConfigurations.voyager
```
