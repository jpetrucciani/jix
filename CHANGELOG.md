# Changelog

All notable changes to `jix` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
