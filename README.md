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

- **Evaluator & caches:** Register bytecode VM with an optional Cranelift JIT (`--features jit`), a persistent `redb` L1.5 bytecode/`readDir` cache keyed on immutable `/nix/store` paths, a lock-free zero-write L2 eval cache (`--cache`), and an optional resident warm daemon (`jix daemon`).
- **Nix-less locked-flake eval (`JIX_NO_NIX=1`):** Evaluates locked flakes and pinned `fetchTarball`/`fetchurl` without a local Nix install or external binaries (even `PATH=""`), using in-process Rust HTTP (`rustls`) + pure-Rust `.tar.zst`/`.tar.gz`/`.tar` unpacking and virtual `/nix/store/<hash>-source` mounts.
- **`direnv` & dev shells:** `jix print-dev-env --cache` and `jix develop --cache` handle flakes, `shell.nix`, and `default.nix` (`mkShell` and `buildEnv`), pin indirect GC roots in `.direnv/jix-gcroots/`, and return cached shells in ~2 ms. `jix build --dev` and `jix push --dev` realize and cache a full devShell closure.
- **Parallel builds, checks & pushing:** Multi-target `jix build` (with a live `nom`-style TUI, `--keep-going`, `-L`, `--dry-run`), parallel `jix flake check --no-build` and `jix eval-jobs`, `jix flake archive --to <uri>`, and parallel `jix push` to `s3://`, `file://`, `cachix://`, and `ssh-ng://` with live progress, `--json`, and Ed25519 `.narinfo` signing.
- **System & store tools:** full `nix` CLI conformance (`jix profile`, `jix fmt`, `jix path-info`, `jix hash`, `jix derivation show`, `jix copy`, `jix key`, `jix nar`, `jix config`, `jix registry`, `jix store`, `jix flake init/new/prefetch/clone/info`, `jix run` `apps.<sys>`, `jix build --json`, `jix eval --write-to`), plus `jix rebuild` (NixOS and `nix-darwin`, local or `--target-host`, with `--plan`), `jix fleet` (Colmena-compatible `hive.nix` & NixOS/`nix-darwin` `flake.fleet` `eval`/`build`/`apply`/`exec`/`status --tui`) & `jix deploy`, `jix diff-closures --tui`, `jix generations --tui`, `jix gc --tui` / `jix size --tui` (`ncdu`-style store and GC-root explorers with `why-depends` & reverse refs), `jix options --tui` (NixOS/Darwin/HM option explorer with `--daemon`), `jix sbom` (CycloneDX 1.5 / SPDX 2.3) & `jix audit` (live OSV.dev CVE scan), `jix graph` (`tree`/`mermaid`/`dot`/`json` drv & `--modules` graphs), `jix why-depends`, `jix cache-status`, `jix log --tui`, `jix edit`, `jix search --tui`, and `jix ,` (`jix-comma`).
- **Debugging, profiling & editor tooling:** `jix why-rebuild` (bottom-up root-cause & blast-radius rebuild analyzer with `inputSrcs` content/byte diffs and uncached counts), `jix fix-hash` (auto-patch FOD hashes in `.nix` files), `jix flake inputs --tui` (duplicate lockfile & `.follows` inspector), `jix eval --profile --tui` / `--flamegraph` (folded or Speedscope JSON), `jix eval --debugger`, `jix why-changed` / `jix drv-diff`, `jix repl`, `jix lint`, `jix watch`, and `jix lsp` (`jix-lsp`) with diagnostics, semantic tokens, NixOS/`nix-darwin`/Home Manager options, and live evaluated hover.
- **Verification:** 498/498 upstream Lix + Snix/Tvix language conformance tests passing, differential tests against `nix-instantiate`, and 14 TLA+ state-machine specs checked with `everystate` ([docs/VERIFICATION.md](docs/VERIFICATION.md)).

## Benchmarks

Measured with `jix 0.2.5` (`--release --features jit`) on `x86_64-linux` against Nix 2.34.9 on `github:jpetrucciani/nix` targets (`uv2nix`, overlays, `nix-darwin`, NixOS — all verified bit-for-bit identical):

| Workload                                              |  Nix 2.34.9 |                `jix` (cold) |              `jix` (warm L1.5) | `jix --cache` _(warm L2)_ |
| ----------------------------------------------------- | ----------: | --------------------------: | -----------------------------: | ------------------------: |
| `getFlake` (locked inputs)                            |    695.3 ms |         **4.3 ms** _(162×)_ |            **4.0 ms** _(174×)_ |      **2.28 ms** _(305×)_ |
| `pkgs.hello.outPath`                                  |  1,276.5 ms |      **158.5 ms** _(8.05×)_ |         **159.6 ms** _(8.00×)_ |      **2.67 ms** _(478×)_ |
| `pkgs.zaddy.zaddyPlugins`                             |    872.2 ms |       **99.1 ms** _(8.80×)_ |         **110.8 ms** _(7.87×)_ |      **3.12 ms** _(280×)_ |
| `lib.overlayDelta.x86_64-linux` (`unsafeGetAttrPos`)  |    922.6 ms |      **118.5 ms** _(7.79×)_ |         **116.9 ms** _(7.89×)_ |      **2.75 ms** _(335×)_ |
| `pkgs.vllm.drvPath` (`uv2nix`)                        |  4,446.5 ms |      **786.5 ms** _(5.65×)_ |         **825.9 ms** _(5.38×)_ |    **3.69 ms** _(1,205×)_ |
| `lib.customPackageDrvPaths` (all custom packages)     | 11,791.1 ms |    **3,667.5 ms** _(3.21×)_ |       **2,886.3 ms** _(4.09×)_ |    **4.28 ms** _(2,755×)_ |
| macOS `nix-darwin` `pluto` `system.drvPath`           |  9,876.4 ms |    **3,238.0 ms** _(3.05×)_ |       **3,387.8 ms** _(2.92×)_ |    **3.80 ms** _(2,599×)_ |
| Full NixOS `voyager` `toplevel.drvPath`               | 13,168.0 ms |    **4,808.2 ms** _(2.74×)_ |       **4,421.2 ms** _(2.98×)_ |    **3.68 ms** _(3,578×)_ |
| Nix-less `JIX_NO_NIX=1` (`cfg#hello.outPath`)         |  1,276.5 ms |                           — | **156.2 ms** _(8.17×, no Nix)_ |                         — |
| Dev-env (`default.nix` vs `nix-shell`)                |  6,503.8 ms |    **4,093.3 ms** _(1.59×)_ |                              — |    **2.53 ms** _(2,566×)_ |
| `jix diff-closures /run/current-system`               |           — | **425.7 ms** _(native BFS)_ |                              — |                         — |
| `jix which jq` (`nix-index-database` + `comma-flake`) |           — |  **9.92 ms** _(redb index)_ |                              — |                         — |
| `jix lint` (`flake.nix`, `default.nix`, `nix/`)       |           — |    **3.00 ms** _(AST lint)_ |                              — |                         — |

See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for methodology and full results.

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

# Inspect, debug, and clean up
jix why-rebuild --base origin/main .#default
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
