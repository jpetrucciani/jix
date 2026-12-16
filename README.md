<p align="center">
  <img src="docs/public/jix.svg" alt="jix" width="140" />
</p>

<h1 align="center">jix</h1>

<p align="center">
  <a href="https://jix.gemologic.dev">Docs</a> ·
  <a href="#install">Install</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="docs/FEATURES.md">Features</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="docs/VERIFICATION.md">Verification</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

A Nix evaluator, flake CLI, and dev-env tool written in Rust. `drvPath` and `outPath` match upstream Nix bit-for-bit, so it shares `/nix/store` and binary caches (`cache.nixos.org`, S3/R2, Cachix) with existing Nix installs.

`jix` talks directly to your local or remote `nix-daemon` (`unix://`, `ssh-ng://`), enables `flakes` and `nix-command` by default, and includes an LSP, linter, binary-cache uploader, `direnv` integration, and store/GC TUI in a single binary.

## Overview

- **Evaluator & caches:** Parallel multi-core register bytecode VM (`ParWorker` with parallel `import`, `derivationStrict`, `builtins.path`/`filterSource`, `toJSON`, list/attrset combinators, and `curried2` fusion), optional Cranelift Value-JIT with inline monomorphic shape PICs (`--features jit`), zero-copy `fromTOML`, a persistent `redb` L1.5 bytecode/`readDir` cache with store-root LRU & stale-codec auto-GC (`jix cache gc`), a lock-free zero-write L2 eval cache (`--cache`), and an optional resident warm daemon (`jix daemon`).
- **Native `builtins.jix.*` extensions (safe upstream-Nix fallback):** 21 pure deterministic Rust builtins namespaced under `builtins.jix` — YAML 1.2 single & multi-doc (`toYAML`, `toYAMLDoc`, `toYAMLDocs`, `fromYAML`, `fromYAMLDocs`), `toTOML`/`fromTOML`, RFC 4180 CSV (`fromCSV`, `fromCSVRows`, `toCSV`), INI & `.env` (`fromINI`, `toINI`, `fromEnv`), `toJSONPretty`, Base64/Hex/URL codecs, `globMatch`, and lazy `deepMerge` — usable via `builtins.jix.toYAML or fallback` with zero top-level `builtins` pollution.
- **Nix-less locked-flake eval (`JIX_NO_NIX=1`):** Evaluates locked flakes and pinned `fetchTarball`/`fetchurl` without a local Nix install or external binaries (even `PATH=""`), using in-process Rust HTTP (`rustls`) + pure-Rust `.tar.zst`/`.tar.gz`/`.tar` unpacking and virtual `/nix/store/<hash>-source` mounts.
- **`direnv` & dev shells:** `jix print-dev-env --cache` and `jix develop --cache` handle flakes, `shell.nix`, and `default.nix` (`mkShell` and `buildEnv`), pin indirect GC roots in `.direnv/jix-gcroots/`, and return cached shells in ~2 ms. `jix build --dev` and `jix push --dev` realize and cache a full devShell closure.
- **Parallel builds, checks & pushing:** Multi-target `jix build` (with a live `nom`-style TUI, `--keep-going`, `-L`, `--dry-run`), parallel `jix flake check --no-build` and `jix eval-jobs`, `jix flake archive --to <uri>`, and parallel `jix push` to `s3://`, `file://`, `cachix://`, and `ssh-ng://` with live progress, `--json`, and Ed25519 `.narinfo` signing.
- **System & store tools:** full `nix` CLI conformance (`jix profile`, `jix fmt`, `jix path-info`, `jix hash`, `jix derivation show`, `jix copy`, `jix key`, `jix nar`, `jix config`, `jix registry`, `jix store`, `jix flake init/new/prefetch/clone/info`, `jix run` `apps.<sys>`, `jix build --json`, `jix eval --write-to`), plus `jix rebuild` (NixOS and `nix-darwin`, local or `--target-host`, with `--plan`), `jix fleet` (Colmena-compatible `hive.nix` & NixOS/`nix-darwin` `flake.fleet` `eval`/`build`/`apply`/`exec`/`status --tui`) & `jix deploy`, `jix diff-closures --tui`, `jix generations --tui`, `jix gc --tui` / `jix size --tui` (`ncdu`-style store and GC-root explorers with `why-depends` & reverse refs), `jix options --tui` (NixOS/Darwin/HM option explorer with `--daemon`), `jix sbom` (CycloneDX 1.5 / SPDX 2.3) & `jix audit` (live OSV.dev CVE scan), `jix graph` (`tree`/`mermaid`/`dot`/`json` drv & `--modules` graphs), `jix why-depends`, `jix cache-status`, `jix log --tui`, `jix edit`, `jix search --tui`, and `jix ,` (`jix-comma`).
- **Debugging, profiling & editor tooling:** `jix why-rebuild` (bottom-up root-cause & blast-radius rebuild analyzer with `inputSrcs` content/byte diffs and uncached counts), `jix fix-hash` (auto-patch FOD hashes in `.nix` files), `jix flake inputs --tui` (duplicate lockfile & `.follows` inspector), `jix eval --profile --tui` / `--flamegraph` (folded or Speedscope JSON), `jix eval --debugger`, `jix why-changed` / `jix drv-diff`, `jix repl`, `jix lint`, `jix watch`, and `jix lsp` (`jix-lsp`) with diagnostics, semantic tokens, NixOS/`nix-darwin`/Home Manager options, and live evaluated hover.
- **Verification:** 498/498 upstream Lix + Snix/Tvix language conformance tests passing, differential tests against `nix-instantiate`, and 14 TLA+ state-machine specs checked with `everystate` ([docs/VERIFICATION.md](docs/VERIFICATION.md)).

## Benchmarks

### `v0.5.0` Highlights (`jix 0.5.0` vs `jix 0.4.2` & Nix 2.34.9)

Measured on `x86_64-linux` (`--release --features jit`, median end-to-end process wall time) with **100% bit-for-bit identical output & `.drv` hashes**:

| Workload | Nix 2.34.9 | `jix 0.4.2` | **`jix 0.5.0`** | Speedup vs Nix |
| :--- | ---: | ---: | ---: | ---: |
| Full NixOS `voyager` `toplevel.drvPath` *(cold, no cache)* | 12,102.2 ms | 3,410.7 ms | **1,979.0 ms** *(1,891.9 min L1.5)* | **6.12×** |
| Heavy `buildEnv` (`medable/ops/default.nix`, warm tb, L2 miss) | 17,677.9 ms | — | **1,535.7 ms** *(1,379.1 min)* | **11.5×–12.8×** |
| `jix` `buildEnv` (`default.nix`, warm tb, warm L1.5, L2 miss) | 5,048.4 ms | ~3,600 ms | **986.3 ms** *(941.7 min; ~2.6 ms L2)* | **5.12×–5.36×** |
| `nixpkgs-hello-outPath` *(cold, no cache)* | 204.9 ms | 117.7 ms | **121.5 ms** | **1.69×** |
| `nixpkgs-python3-outPath` *(cold, no cache)* | 220.6 ms | 131.9 ms | **141.3 ms** | **1.56×** |

### 4-Way Evaluator Comparison (Nix 2.34.9 vs Lix 2.95.4 vs Snix vs `jix`)

Measured on `x86_64-linux` against **Nix 2.34.9**, **Lix 2.95.4**, and **Snix** (`2de54893`, `--release --features mimalloc`) — every workload verified bit-for-bit identical:

### Core Language & `nixpkgs` (`nix-instantiate` / `snix-eval` / `jix eval`)

| Benchmark | Nix 2.34.9 | Lix 2.95.4 | Snix (HEAD) | `jix` Cold _(no cache)_ | `jix --cache` _(L2)_ | Cold Speedup _(vs Nix / Lix / Snix)_ |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `fib-30` | 259.4 ms | 244.6 ms | 3,770.3 ms | **13.4 ms** | **11.1 ms** | **19.4×** / **18.3×** / **282×** |
| `list-pipeline` | 34.1 ms | 28.2 ms | 41.8 ms | **5.9 ms** | **5.4 ms** | **5.8×** / **4.8×** / **7.1×** |
| `nixpkgs-lib` | 43.2 ms | 38.6 ms | 32.6 ms | **9.5 ms** | **3.7 ms** | **4.6×** / **4.1×** / **3.4×** |
| `nixpkgs-hello-outPath` | 210.0 ms | 208.4 ms | 724.9 ms | **138.9 ms** | **3.8 ms** | **1.5×** / **1.5×** / **5.2×** |
| `nixpkgs-ripgrep-outPath` | 375.9 ms | 375.3 ms | 1,302.4 ms | **230.4 ms** | **7.9 ms** | **1.6×** / **1.6×** / **5.7×** |
| `nixpkgs-python3-outPath` | 500.2 ms | 501.6 ms | 2,069.3 ms | **349.6 ms** | **7.7 ms** | **1.4×** / **1.4×** / **5.9×** |

### Real-World Flakes, NixOS & `nix-darwin` (`github:jpetrucciani/nix`)

| Workload | Nix 2.34.9 | Lix 2.95.4 | `jix` Cold | `jix` Warm L1.5 | `jix --cache` _(L2)_ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `cfg#hello.outPath` | 1,168.8 ms | 1,279.8 ms | **218.3 ms** _(5.4×)_ | **215.8 ms** _(5.4×)_ | **5.2 ms** _(226×)_ |
| `cfg#lib.overlayDelta.x86_64-linux` | 815.4 ms | 810.7 ms | **108.2 ms** _(7.5×)_ | **101.0 ms** _(8.1×)_ | **4.7 ms** _(174×)_ |
| `cfg#lib.customPackageDrvPaths` | 20,443.8 ms | 21,610.9 ms | **4,680.2 ms** _(4.4×)_ | **4,476.2 ms** _(4.6×)_ | **5.8 ms** _(3,519×)_ |
| NixOS `terra` `toplevel.drvPath` (GRUB+ZFS) | 12,158.5 ms | 19,238.1 ms | **6,076.0 ms** _(2.0×)_ | **5,055.1 ms** _(2.4×)_ | **5.2 ms** _(2,338×)_ |
| NixOS `voyager` `toplevel.drvPath` | 10,444.8 ms | 17,543.8 ms | **3,934.3 ms** _(2.7×)_ | **3,923.8 ms** _(2.7×)_ | **5.5 ms** _(1,889×)_ |
| macOS `nix-darwin` `pluto` `system.drvPath` | 7,942.9 ms | 14,274.4 ms | **2,732.0 ms** _(2.9×)_ | **2,752.6 ms** _(2.9×)_ | **4.9 ms** _(1,628×)_ |
| `flake check --no-build` (`~/cfg`) | 12,168.5 ms | 14,624.7 ms | **7,107.5 ms** _(1.7×)_ | **7,408.6 ms** _(1.6×)_ | — |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for methodology, full 4-way results, and generational history.

## Install

### Prebuilt binaries (Linux static `musl` & Apple Silicon macOS)

PGO-built static binaries (`x86_64-linux`, `aarch64-linux`, `aarch64-darwin`) are published on each tag to [GitHub Releases](https://github.com/jpetrucciani/jix/releases) and `static.g7c.us`:

```bash
VER=$(curl -fsSL https://static.g7c.us/jix/latest)
curl -fsSL "https://static.g7c.us/jix/${VER}/bin/x86_64-linux/jix" -o ~/.local/bin/jix
chmod +x ~/.local/bin/jix
```

### Nix flake

```bash
nix run github:jpetrucciani/jix -- --help
nix profile install github:jpetrucciani/jix
```

Flake outputs include `packages.<system>.default`, `packages.<system>.jix-pgo`, `overlays.default`, `nixosModules.default`, and `homeManagerModules.default` (which wire up `jix`, `jix-lsp`, `jix-comma`, the `direnv` hook, optional `,` via `programs.jix.comma.enable = true`, and an optional `jixd` user service).

`jix` and `jix-static` are also packaged in [`github:jpetrucciani/nix`](https://github.com/jpetrucciani/nix).

### From source

```bash
cargo build --release -p jix-cli --features jit
```

## direnv

Install the stdlib hook once (or source `${pkgs.jix}/share/jix-direnv/direnvrc` in `programs.direnv.stdlib`):

```bash
mkdir -p ~/.config/direnv/lib
jix direnv-rc > ~/.config/direnv/lib/jix.sh
```

Then in `.envrc`:

```bash
use jix                      # auto-detects shell.nix, flake.nix, or default.nix
use jix || use nix           # fall back to upstream nix on error
use jix .#dev                # explicit flake devShell
```

Set `export JIX_OVERRIDE_DIRENV=1` in your shell to let existing `use nix` and `use flake` `.envrc` files try `jix` first and fall back to upstream on error.

## Common Commands

```bash
# Eval, build, and shells
jix eval --raw .#packages.x86_64-linux.default.outPath
jix build .#pkgA .#pkgB --keep-going -L
jix build --dev && jix push --dev --to s3://my-bucket
jix develop --cache -c cargo test

# CI & binary caches
jix flake check --no-build -j 8 .
jix flake diff main . --why --json
jix flake update -i
jix flake archive --to s3://my-bucket .
jix push --progress=auto -j 8 --to s3://my-bucket .#default
jix cache export nixpkgs.jixl15.gz --flake . --input nixpkgs
jix cache import https://example.com/nixpkgs.jixl15.gz
jix cache gc --dry-run          # preview dead roots, stale codecs & LRU eviction
jix cache gc                    # prune & compact eval.redb (default 512 MiB cap)

# Inspect, debug, and clean up
jix why-rebuild --base origin/main .#default
jix why-rebuild --tui .#default
jix why-changed .#pkgA .#pkgB
jix options services.caddy --flake .#voyager
jix graph .#default --format mermaid
jix graph --modules .#nixosConfigurations.voyager --focus zfs
jix cache-status .#default
jix bloat --tui                 # auto-resolves ./result, local flake, or /run/current-system
jix gc --tui
jix generations --tui
jix options --tui
jix search --tui
jix log --tui
jix eval --profile --tui .#myPkg.outPath
jix eval --debugger -E '...'
jix lint --deny-warnings .
jix watch check . --no-build -j 4

# System management & comma
jix rebuild switch --flake .#voyager --plan
jix diff-closures --tui /run/current-system ./result
jix , jq --version
```

Full usage examples and flags are in [docs/FEATURES.md](docs/FEATURES.md).

## Configuration

Precedence: `/etc/nix/nix.conf` → `~/.config/nix/nix.conf` → `NIX_CONFIG` → `/etc/nix/jix.conf` → `~/.config/jix/jix.conf` → env (`NIX_REMOTE`, `JIX_CACHE_DIR`, `JIX_L15_CACHE_URL`, `JIX_NO_NIX`, `JIX_BUILD_PROGRESS`, `JIX_QUIET`, `JIX_COMMA_FLAKE`, `JIX_PUSH_URI`, `JIX_PUSH_SECRET_KEY_FILE`, `POG_URI`).

Example `~/.config/jix/jix.conf`:

```ini
cache = true
l15-cache = true
use-daemon = false
# build-progress = auto # auto | plain | summary | full-summary | quiet | verbose
# l15-cache-url = https://static.g7c.us/jix/nixpkgs-l15.jixl15.gz
# comma-flake = github:jpetrucciani/nix
```

## Architecture

| Crate                             | Purpose                                                                                            | Safety                    |
| --------------------------------- | -------------------------------------------------------------------------------------------------- | ------------------------- |
| [`jix-arena`](crates/jix-arena)   | Bump allocator and multi-threaded `FxHash` string interner                                         | Audited `unsafe`          |
| [`jix-value`](crates/jix-value)   | 8-byte NaN-boxed `Value`, SoA `AttrSet`, single-word atomic lock-free `Thunk`                      | Audited `unsafe`          |
| [`jix-syntax`](crates/jix-syntax) | Zero-copy flat-arena Nix lexer and recursive-descent parser                                        | `#![forbid(unsafe_code)]` |
| [`jix-ir`](crates/jix-ir)         | Register bytecode compiler, 13 superinstructions, strictness analysis, compact v5 L1.5 codec       | `#![forbid(unsafe_code)]` |
| [`jix-cache`](crates/jix-cache)   | `HashAtRead` VFS tracer, zero-write L2 cache, lazy `redb` L1.5 store                               | `#![forbid(unsafe_code)]` |
| [`jix-jit`](crates/jix-jit)       | Optional Tier 1 Cranelift JIT (`--features jit`)                                                   | Audited `unsafe`          |
| [`jix-vm`](crates/jix-vm)         | Register VM, 120+ builtins, lazy flakes, virtual store, `nix-daemon` 1.35 (`unix://`, `ssh-ng://`) | `#![forbid(unsafe_code)]` |
| [`jix-cli`](crates/jix-cli)       | CLI, `direnv`, `jixd`, `push`, `flake archive`/`check`, `rebuild`/`deploy`, `comma`, `gc`, `lsp`   | `#![forbid(unsafe_code)]` |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/VERIFICATION.md](docs/VERIFICATION.md) for internals and TLA+ models.

## License

MIT — see [LICENSE](LICENSE).
