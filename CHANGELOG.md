# Changelog

All notable changes to `jix` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.4] - 2026-12-07

### Added

- **First-Class NixOS & Home-Manager Modules** (`nix/nixos-module.nix`, `nix/hm-module.nix`, exported as `nixosModules.{default,jix}` and `homeManagerModules.{default,jix}` in `flake.nix`):
  - One-line `programs.jix.enable = true;` installs `jix` + `jix-lsp` + shell completions, wires `use jix` into `direnv` (with optional `overrideDirenv = true`), renders `/etc/nix/jix.conf` / `~/.config/jix/jix.conf`, and manages an always-warm `jixd` background daemon (`systemd.user.services.jixd` on Linux, `launchd.agents.jixd` on macOS).
- **Next-Level `jix-lsp` IDE Superpowers**:
  - **Live Missing, Unexpected & Misspelled Argument Diagnostics** (`source: "jix-lsp"`) for both local pattern lambdas and external flake / `jpetrucciani/hex` calls (`(hex.k8s.services.build { ... })`, `(g.http.build { ... })`), complete with Damerau-Levenshtein `"did you mean ...?"` suggestions and preferred one-click `textDocument/codeAction` quick-fixes.
  - **15s TTL `jixd` Eval Cache & `$/cancelRequest` Hygiene**: Sub-millisecond repeated hover/completions/diagnostics with automatic invalidation on `flake.nix` / `flake.lock` / `.jix-lsp.toml` save and bounded socket timeouts.
  - **IDE Refactoring & Inlay Hints**: `textDocument/references` (respecting lexical shadowing), `textDocument/prepareRename` & `textDocument/rename` (cleanly expanding `inherit` bindings so Nix semantics stay valid), and `textDocument/inlayHint` for `let` binding types.
- **Interactive `ncdu`-Style TUI (`jix gc --tui` & `jix size --tui` / `jix bloat --tui`)**:
  - Zero-new-dependency raw-terminal ANSI explorer (`nix::sys::termios`, `#![forbid(unsafe_code)]`, graceful non-TTY fallback) for marking & pruning GC roots by unique reclaimable size (`Space` / `s` / `d`) and drilling down into store closure references (`Enter` / `Backspace`).
- **Direct S3 / R2 / MinIO & Cachix Binary Cache Push (`jix push`)**:
  - Native `s3://<bucket>[/<prefix>]` push (pure-Rust NAR serializer, `zstd`/`xz`/uncompressed, `.narinfo` + optional `--secret-key-file` signing, AWS SigV4 via `sha2`, `--endpoint`, `--region`, `--dry-run`) and `cachix://<cache>` push (`CACHIX_AUTH_TOKEN` + `--dry-run`).
- **macOS (`aarch64-darwin`) Support & Automated GitHub Releases**:
  - `jix rebuild --darwin` (and automatic `darwinConfigurations.<host>` detection on macOS) for `nix-darwin` systems.
  - Added `macos-14` (`aarch64-darwin`) CI job to `.github/workflows/ci.yml` and automated `.github/workflows/release.yml` building Linux `x86_64`/`aarch64` + macOS `aarch64` release tarballs (`jix`, `jix-lsp`, `direnvrc`, completions) with `SHA256SUMS.txt` and `CHANGELOG.md` notes on `v*` tags.

### Performance

- **Inline-Upvalue 32-Byte `Thunk` + Fixed-Block `ThunkSlab`**:
  - Kept `size_of::<Thunk>() == 32` while packing 3 zero-alloc inline modes (`INLINE_UV` for 0–2 upvalues, `INLINE_CALL2_STR` for `mapAttrs`/`zipAttrsWith`, and `INLINE_WITH1` for 1-upvalue + 1-`with` thunks), plus an immovable 128 KiB block-allocated `ThunkSlab` eliminating the ~128 MB pointer table and double indirection.
  - **Halved arena RAM (`-50%`)**: `voyager` arena drops from **`2,048 MB → 1,024 MB`** (`-222 MB` MaxRSS) and `cfg#ALL 104 pog scripts` drops from **`512 MB → 256 MB`**!
- **Zero-Syscall `import_cache` + Fast `/nix/store/` Path Resolution + Flat-Pool Compilation**:
  - Added `raw_import_cache` before `canonicalize()`, parent-directory-cached `fast_canonicalize_entry`, zero-syscall L1.5 `/nix/store/` fast paths, and shared `CompilerScratch` flat-pool compilation (`compile_flat_into` / `decode_program_into`).
  - **Full NixOS `voyager` (`18,443` drvs)**: **`4.25 s` cold (`-16.3%` vs `0.1.3`)** and **`3.99 s` L1.5 warm (`-20.9%` vs `0.1.3`, under 4 seconds!)** with 100% bit-for-bit hash parity.
  - **`cfg#hello.outPath` (cold)**: `-39.5%` vs `0.1.3`; **`cfg#ALL 104 pog scripts` (cold)**: `-24.8%` vs `0.1.3`.

## [0.1.3] - 2026-12-07

### Added

- **Multi-Target `jix build`**: `jix build .#a .#b .#c ...` evaluates all installables in a single shared VM, deduplicates `.drv` uploads across shared deps, submits all builds in one parallel `WOP_BUILD_PATHS` call inside a unified live `nom` TUI, and writes `result`, `result-1`, `result-2`... symlinks.
- **`jix log <target>` & Automatic Failure Diagnosis**: Reads build logs directly from `/nix/var/log/nix/drvs/` (plain, `.bz2`, `.gz`, with `nix log` fallback), supports `--tail N` and `--raw`, and automatically extracts the failing Nix phase + highlighted error lines whenever `jix build` or `jix rebuild` fails.
- **Sub-15ms `jix search <query>`**: Persistent package index keyed by locked flake/`nixpkgs` store path + system, fast token/fuzzy scoring across attr/pname/version/description, and instant local `/nix/store` presence indicators (`--flake`, `--limit`, `--json`, `--refresh`).
- **Smart Disk-Space GC Analyzer (`jix gc --analyze` & `jix store roots`)**: Walks `/nix/var/nix/gcroots/auto/`, `.direnv/jix-gcroots/`, and system/user profiles via `nix-daemon` `query_closure`, ranks roots by total & **unique reclaimable bytes**, flags stale/broken roots, and supports safe `--keep-generations N`, `--older-than Nd`, and `--dry-run` pruning.
- **`jix edit <installable>`**: Resolves `meta.position` / `builtins.unsafeGetAttrPos` via warm `jixd` (or local VM) and jumps straight to the file & line in `$EDITOR` (with `--print` mode).
- **`jix rebuild --target-host user@host` & `--plan` / `--dry-run`**: Remote NixOS deployment (local eval → remote `/run/current-system` closure diff via `ssh-ng://` → parallel runtime closure push → remote `switch-to-configuration`) plus unified pre-flight `--plan` combining `cache-status` + `diff-closures`.
- **`jix-lsp` Superpowers (Flakes, `jpetrucciani/hex`, NixOS/HM Options & Lint Quick-Fixes)**:
  - Unified flake parameter binding supporting `{ hex, pkgs, lib, config, ... }:` (auto-resolving `jpetrucciani/hex` spells via `packages.<sys>.deps.hex` / `inputs.hex.packages.<sys>.deps.hex`, plus optional `.jix-lsp.toml` `[bindings]` overrides for standalone files).
  - Local `let` & `inherit` alias chasing (even mid-keystroke on incomplete buffers: `let g = hex.k8s.gateway-api; in g.http.<Tab>`).
  - Call-site `{ ... }` function-argument completions via `builtins.functionArgs` (clearly marking required vs optional `? default` args).
  - Live NixOS & Home-Manager option completions, hover docs (`type`, `default`, `description`), and declaration go-to-definition via warm `jixd`.
  - Real-time `jix lint` diagnostics (`source: "jix-lint"`) + `textDocument/codeAction` quick-fixes for `redundant-rec`, `unused-let-binding`, `empty-let`, and `unused-lambda-param`.
- **Interactive Eval Debugger (`jix eval --debugger`)**: Zero overhead when disabled; drops into `jix-dbg> ` on runtime errors or infinite recursion with `:bt`, `:up` / `:down` / `:frame N`, `:locals` / `:env`, `:p <expr>` (evaluates expressions in the selected frame's captured scope), and tab completion.

### Performance

- **`Op::MatchFormals` Superinstruction**: Compiles pattern lambdas (`{ a, b ? ..., ... }:`) into a single `StringId`-sorted `Constant::FormalTable` (`codec` v4 with automatic L1.5 re-sort) executing one $O(N + M)$ merge scan (with shrinking-window binary search for large `ellipsis` calls and zero-thunk pure-literal defaults).
- **Flat VM-Wide Bytecode & Span Pool**: Replaces per-chunk `Vec<Op>` / `Vec<Span>` indexing in `exec_loop` and `ParWorker` with flat contiguous `code_pool` / `span_pool` plus pre-allocated singleton empty list/attrset fast paths.
- **Full NixOS `voyager` (`18,425` drvs, true cold)**: **-13% faster (`4.84 s → 4.29 s`, 3.35× faster than Nix 2.34.9)** with **-48.6% fewer list allocations (`2.57M → 1.32M`)**, **-11.3% fewer thunks**, and **-10.2% fewer attrsets** (100% bit-for-bit hash parity).

### Fixed

- Added a 125ms scoped background ticker thread in `nix-daemon` `process_stderr` so the live `nom` build TUI spinner and elapsed timers keep ticking smoothly during silent build phases (e.g. Rust fat-LTO linking).
- Fixed Nix `ActivityType` mapping (`108` = `actSubstitute`, ignoring `102..=104` top-level container activities like `actBuilds`) to eliminate phantom blank `↓` lines in the TUI tree.

## [0.1.2] - 2026-12-07

### Added

- **Full NixOS System Parity**: Bit-for-bit `drvPath` & `outPath` parity across full NixOS configurations (verified on a 18,425-derivation `nixosConfigurations.<host>.config.system.build.toplevel.drvPath`).
- **Live `nom`-Style Build TUI**: Real-time ANSI build dashboard during `jix build` / `jix rebuild` showing active builds, downloads, throughput, and build logs (with automatic plain-text fallback on non-TTY pipes).
- **`jix rebuild` & `jix diff-closures`**: Native NixOS rebuild driver (`switch` / `boot` / `test` / `build` / `dry-activate`) with automatic before/after closure diffs powered by a native `nix-daemon` closure BFS (`jix diff-closures`).
- **Richer `jix lsp` + Bundled `jix-lsp` Binary**:
  - Hover and completion docs for 120+ Nix builtins with signatures and examples.
  - Flake input go-to-definition (`flake.nix` ↔ `flake.lock`), document formatting (`textDocument/formatting`), and workspace-wide symbol search (`workspace/symbol`).
  - BusyBox `argv[0]` dispatch (`jix-lsp`) and `$out/bin/jix-lsp -> jix` symlink in Nix derivations for zero-wrapper VS Code and Zed setup.
- **Dynamic Flake Attribute Tab Completions**: Hidden `jix __complete-attr` helper wired into bash/fish/zsh completion scripts for live `.#<Tab>` completions via warm `jixd`.
- **GC-Safe `use jix` Indirect Roots & Live Progress**: `jix print-dev-env` / `use jix` pins realized devShell paths under `.direnv/jix-gcroots/` via `nix-daemon` `wopAddIndirectRoot`, routes cache misses through warm `jixd`, and streams live evaluation + `[k/N]` `nom`-style build progress to `stderr` on cache misses while staying completely silent on `~1–2 ms` warm L2 hits (`JIX_QUIET=1` silences misses too).
- **Warm `jixd` Routing**: Automatic warm daemon support for `jix print-dev-env --daemon`, `jix develop --daemon`, and `jix watch` (plus a persistent warm in-process `Vm` in `jix watch`).

### Performance

- **Full NixOS `voyager` (`18,425` drvs, true cold)**: `4.26 s` vs Nix 2.34.9 `10.16 s` (**2.39× faster**, down from `11.33 s` on first parity).
- **`cfg#hello.outPath` (true cold)**: `145.6 ms` vs Nix 2.34.9 `676.0 ms` (**4.64× faster**).
- **`cfg#ALL 104 pog scripts` (true cold)**: `1.30 s` vs Nix 2.34.9 `3.74 s` (**2.86× faster**).
- **`--profile` Overhead**: **14× faster** (`voyager --profile` drops from ~72.5 s to `5.13 s` via zero-alloc `enter_chunk` and lazy label formatting).
- **VM & Engine Optimizations**:
  - 32-byte union `Thunk` (`40B → 32B`, half cache-line) + unsynced single-threaded `Vm::force` (eliminating ~12.4M `lock cmpxchg` barriers per NixOS eval).
  - Direct `call1`/`call2` thunk fast paths in `Vm::force`, 2-entry Polymorphic Inline Caches (PICs), broadened Tier 1 Cranelift JIT (division, up to 4 int upvalues, bool predicates, curried 2-arg functions), and zero-init numeric fast paths in `foldl'` / `sort`.
  - Compiled `Regex` cache for `builtins.match` / `builtins.split`, packed 8-byte `AttrSetOrigin`, and zero-clone derivation ATerm serialization.
  - $O(N \log M)$ narrowing binary search in `builtins.intersectAttrs`, zero-alloc fast paths in `builtins.zipAttrsWith`, cached sorted key lists in `builtins.removeAttrs`, galloping `attrset_update` (`//`), $O(N)$ `builtins.genericClosure`, $O(1)$ zero-copy `builtins.tail`, and inline string/bool `==` / `!=` fast paths.
  - Smarter thunk elision for small pure/lexical lists & static attrsets and pattern lambdas.
  - `mimalloc` global allocator + `lto = "fat"` release builds.

### Fixed

- Normalized `..` path segments (e.g. `Cargo.toml/../.`) in `extract_fs_path` to prevent `ENOTDIR` in `crane/lib/mkDummySrc.nix`.
- Propagated `AttrSetOrigin` across `//`, `removeAttrs`, and `intersectAttrs` so `builtins.unsafeGetAttrPos` matches upstream NixOS module evaluation order.
- Enforced `pure_eval` with flake-root allowlisting during flake evaluation (with `--impure` / `--option pure-eval false` escape hatch).

## [0.1.1] - 2026-12-06

### Added

- Shell tab completions (`jix completions bash|zsh|fish|elvish|powershell`) bundled into Nix derivations via `installShellFiles`.
- Interactive `jix repl` tab completion for commands, builtins, keywords, file paths, local bindings, and live dotted attrsets (`pkgs.lib.<Tab>`).
- MIT license, `docs/FEATURES.md`, and `jfmt` formatting integration in `default.nix`.

## [0.1.0] - 2026-12-06

### Added

- Initial release of `jix`: Rust Nix evaluator with 100% `drvPath`/`outPath` binary-cache parity, native `nix-daemon` client (`unix://` & `ssh-ng://`), lock-free L2 & L1.5 eval caches, `jix daemon` (`jixd`), `use jix` direnv hook, `jix repl`, `jix lsp`, `jix watch`, `jix lint`, `jix why-changed`, `jix cache-status`, `jix size`, `jix why-depends`, `jix flake check`, `jix eval-jobs`, and built-in `--profile` / `--flamegraph`.
