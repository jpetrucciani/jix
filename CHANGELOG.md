# Changelog

All notable changes to `jix` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.3] - 2026-12-27

### Fixed

- **Parallel Value-JIT `2^D` Bail Amplification & OOM (`ParWorker` & `Vm`)** (`crates/jix-vm/src/parallel.rs`, `crates/jix-vm/src/vm.rs`):
  - Fixed a severe OOM bug where a `ParWorker` bail (e.g., `fetchurl`, `tryEval`, or thunk contention) at depth `D` inside a chain of nested Value-JIT frames caused every enclosing frame to fall back to `run_chunk`, amplifying a single bail into `O(2^D)` re-executions (previously exploding to 69 GB RSS on `customPackageDrvPaths` with `JIX_THREADS > 1`, now completing in ~3.3–3.7s under 2 GB).
  - Replaced `Option<Value>` with a 3-state `ParValJitResult::{NotApplicable, Value, Bailed}` in `ParWorker` so Value-JIT bails propagate immediately in `O(D)` without re-executing via `run_chunk`, and added a `val_jit_in_fallback` guard on the main-thread `Vm` fallback path to prevent nested JIT re-entry during error unwinding.
  - Switched `ValueJitHost::jit_has_attr` on both `Vm` and `ParWorker` to zero-thunk `attrset_contains_key`.
- **Tier-1 Integer JIT Threshold Mismatch on `Op::Call`** (`crates/jix-vm/src/vm.rs`):
  - Aligned `Op::Call`'s fast-frame delegation threshold from `64` to `HOT_JIT_THRESHOLD` (`16`) and accepted both `16` and `17` in `try_call_int_jit`, restoring Tier-1 integer JIT compilation on recursive numeric functions (`fib-30` **`56.8 ms → 6.93 ms`**, **37.2× faster than Nix**; `parallel-fanout` **`9.01 ms → 6.28 ms`**, **11.7× faster than Nix**).
- **`jix lsp` UTF-8 Panic in `textDocument/documentColor` & Stuck `Warming flake in jixd` Progress** (`crates/jix-cli/src/lsp_indicators.rs`, `crates/jix-cli/src/lsp.rs`, `crates/jix-cli/src/eval_daemon.rs`):
  - Fixed a char-boundary panic in `scan_colors_in_string_span` when any Nix string contained multi-byte UTF-8 characters (matching `http://`/`https://` URL prefixes on raw bytes and guarding string slices with `.get(...)`), which previously crashed `jix lsp` on startup and left editors like Zed stuck on `Warming flake in jixd`.
  - Ignored incoming JSON-RPC client responses (e.g., replies to `window/workDoneProgress/create` and `client/registerCapability`) instead of echoing bogus `{"result": null}` responses back to the client.
  - Moved background `jixd` autostart and `window/workDoneProgress/create` from `initialize` to `initialized` (per LSP 3.17), added `window/workDoneProgress/create` for `workspace/executeCommand` progress tokens, bounded `Ping` readiness polling with `send_request_with_timeout` so `$/progress` `end` is guaranteed within 30s, and reaped spawned `jixd` children to prevent `<defunct>` zombies.
  - Fixed `**Live (jixd):**` hover previews on shadowed `let` bindings to evaluate the lexically resolved `sym.rhs_expr` instead of picking an earlier same-named attr inside a `with` attrset.

## [0.5.2] - 2026-12-23

### Added

- **Local Binary-Cache & Key Forwarding for Remote `ssh-ng://` / `jix fleet` (`buildOnTarget`)** (`crates/jix-vm/src/config.rs`, `crates/jix-vm/src/daemon.rs`, `crates/jix-cli/src/fleet.rs`, `crates/jix-cli/src/main.rs`, `docs/fleet.md`, `docs/configuration.md`):
  - Automatically forwards locally configured `substituters` and `trusted-public-keys` to remote `ssh-ng://` Nix daemons via `wopSetOptions` (`extra-substituters` / `extra-trusted-public-keys`) so `deployment.buildOnTarget = true` uses your local binary caches even on a brand-new NixOS box before its first apply.
  - Detects untrusted non-root remote daemon handshakes (`remote_trusted == Some(false)`) when custom local caches are configured and automatically retries with non-interactive `sudo -n nix-daemon --stdio`, falling back cleanly with a stderr note if passwordless `sudo` is unavailable.
  - Added `--no-forward-caches` across `jix fleet` commands, `forward-substituters` / `forward-caches` in `jix.conf` / `--option` (default `true`), and a `(forwarding N local cache(s))` progress indicator.

### Performance

- **Capped 4 MiB Inline `BumpArena` & 8-Thread Default `eval_pool()`** (`crates/jix-arena/src/bump.rs`, `crates/jix-vm/src/parallel.rs`, `Cargo.toml`):
  - Replaced `bumpalo` (removing the dependency) with an audited inline `BumpArena` capping chunk growth at 4 MiB (64 KiB → 4 MiB, exact-sized chunks for > 2 MiB allocations), cutting RSS by up to **−500 MB** (`jix/default.nix` `1,090 MB → 590 MB`), arena memory by **−23% to −27%**, and kernel `sys` time by **−30% to −56%**.
  - Lowered the default `eval_pool()` cap from 16 to 8 threads (`JIX_THREADS` / `RAYON_NUM_THREADS` still override) to avoid oversubscription contention.
- **Relaxed Lazy-Aware Overlay AttrSets & Zero-Thunk Membership Checks** (`crates/jix-value/src/attrset.rs`, `crates/jix-value/src/heap.rs`, `crates/jix-vm/src/vm.rs`, `crates/jix-vm/src/exec_builtin.rs`, `crates/jix-vm/src/parallel.rs`):
  - Relaxed overlay attrset thresholds (`OVERLAY_MIN_BASE: 512 → 128`, `OVERLAY_MAX_PATCH: 1024 → 4096`, `MAX_OVERLAY_DEPTH: 24 → 48`) and extended `OverlayNode` to support `LazyAttrSet` patches.
  - Added zero-materialization `attrset_contains_key` / `attrset_contains_key_pic` for `Op::HasAttr` and `builtins.hasAttr` so membership probes on lazy attrsets allocate zero thunks.
- **Single-Scan L1.5 Store-Root `readDir` Preloading & `fromTOML`/`fromJSON` Memoization** (`crates/jix-cache/src/lib.rs`, `crates/jix-vm/src/vm.rs`, `crates/jix-vm/src/exec_builtin.rs`, `crates/jix-vm/src/parallel.rs`):
  - Added `L15Reader::preload_readdir_prefix` (one `redb` B-tree range scan per `/nix/store/<root>`) with persistent in-memory `Vm::readdir_cache` retention, and memoized pure `fromTOML`/`fromJSON` parses for strings ≥ 256 bytes.
- **Parallel Sampling, `nixpkgs/lib` Combinator Idioms & Value-JIT Coverage** (`crates/jix-vm/src/exec_builtin.rs`, `crates/jix-vm/src/vm.rs`, `crates/jix-vm/src/parallel.rs`, `crates/jix-jit/src/value_jit.rs`, `scripts/pgo-train.nix`):
  - Improved `ZipAttrsWith` and `CatAttrs` parallel work sampling (`i < 4 || (i & 7) == 0`) so leading stub modules don't suppress parallelizing heavier modules.
  - Added load-time `ChunkIdiom` fast paths for `lib.id`, `lib.const`, `lib.optional`, `lib.optionalString`, and `lib.optionalAttrs` preserving exact Nix laziness and error semantics.
  - Lowered Value-JIT thresholds (`VALUE_JIT_THRESHOLD: 3,000 → 1,500`, min chunk ops `8 → 5`) and expanded `scripts/pgo-train.nix`.
  - Benchmarks vs `v0.5.1` (`--option cache false`, 100% exact Nix parity): NixOS `voyager` warm L1.5 **`3,038 ms → 2,110 ms` (−30.6%, 1.44×)**, cold **`3,138 ms → 2,674 ms` (−14.8%)**; `jix/default.nix` `buildEnv` **`1,389 ms → 1,189 ms` (−14.4%, −500 MB RSS)**; cold `hello.drvPath` **`181 ms → 162 ms` (−10.2%)**.

## [0.5.1] - 2026-12-16

### Added

- **`jixd` Prometheus `/metrics`, JSON `/stats`, Idle Compaction & Selective Local Invalidation** (`crates/jix-cli/src/eval_daemon.rs`, `crates/jix-vm/src/config.rs`, `crates/jix-vm/src/vm.rs`, `crates/jix-cli/src/main.rs`):
  - Added `--metrics-listen <ADDR>` on `jix daemon start` (also configurable via `metrics-listen` in `jix.conf`, `--option metrics-listen`, or `JIX_METRICS_LISTEN`) serving Prometheus text exposition at `GET /metrics` (`jixd_requests_total`, `jixd_cache_hits_total{tier}`, `jixd_eval_duration_seconds` histogram, `jixd_rss_bytes`, `jixd_arena_bytes`, `jixd_chunks_loaded`, `jixd_vm_recycles_total`, `jixd_l15_compactions_total`, `jixd_local_invalidations_total`, `jixd_eval_drvs_total`), JSON at `GET /stats`, and `GET /healthz` using stdlib `TcpListener` (zero new deps).
  - Upgraded `jix daemon status` to display the active Prometheus URL and live per-tier cache hit counters (`warm_ram`, `l15_bc`, `l15_rd`, `l2`, invalidations, compactions).
  - Added automatic `eval.redb` compaction on `jixd` shutdown/VM recycle and selective transitive local-file invalidation so edits to local `.nix` files evict only affected mutable dependents while keeping `/nix/store/` and untouched local imports warm in RAM.
- **Parallel Binary Cache Puller (`jix pull`)** (`crates/jix-cli/src/pull.rs`, `crates/jix-vm/src/nar.rs`, `crates/jix-vm/src/config.rs`):
  - Added `jix pull --from <URI> [TARGETS...]` supporting `https://`, `http://`, `file:///`, `s3://`, and `cachix://`, `--dev`, `--dry-run`, `--json`, and `-j`/`--jobs`.
  - Performs parallel `.narinfo` BFS closure discovery, RFC 8032 Ed25519 signature verification against `--trusted-public-keys` and `nix.conf` (`--no-verify` opt-out), parallel `.nar.{zst,gz,xz,bz2}` decompression, SHA-256 `FileHash`/`NarHash` verification, topological dependency ordering, and batched `nix-daemon` upload.
- **Portable `jix-builtins` Nixpkgs Overlay** (`nix/jix-builtins-overlay.nix`, `flake.nix`):
  - Exported `overlays.jix-builtins` and `lib.jixOverlay` in `flake.nix`, providing `pkgs.jixLib` across all `builtins.jix.*` extensions with pure-Nix fallbacks on upstream Nix and transparent `pkgs.lib.recursiveUpdate` acceleration under `jix`.
- **`builtins.fetchClosure` & Content-Addressed Derivations** (`crates/jix-ir/src/bytecode.rs`, `crates/jix-vm/src/builtins.rs`, `crates/jix-vm/src/exec_builtin.rs`, `crates/jix-vm/src/vm.rs`):
  - Implemented `builtins.fetchClosure` with local-store / virtual-mount fast paths, remote closure fetch + NAR SHA-256 verification, and `ContextElement::Plain`.
  - Implemented floating CA derivations (`__contentAddressed = true`) and deferred downstream derivations with byte-for-byte ATerm, `drvPath`, and `outPath` parity against upstream Nix (`--extra-experimental-features ca-derivations`).
- **Built-in Developer Experience Suite (`jix test`, `jix bench`, `jix doc`, `jix doctor`)** (`crates/jix-cli/src/test_cmd.rs`, `crates/jix-cli/src/bench_cmd.rs`, `crates/jix-cli/src/doc_cmd.rs`, `crates/jix-cli/src/doctor.rs`):
  - **`jix test`:** Parallel `nix-unit` / `lib.debug.runTests`-compatible Nix unit-test runner with auto-discovery, `-E`/`--expr`, `{ expr; expected; }`, `{ expr; expectedError = { type?; msg?; }; }`, boolean `test*` assertions, colored recursive structural diffs, `--filter`, `--fail-fast`, `--watch`, `--json`, and `--junit <path>`.
  - **`jix bench`:** Warmup + multi-run evaluator benchmarker (`median`, `min`, `max`, `stddev`) with `--compare-nix` (side-by-side upstream Nix speedup + `EXACT` parity check), `--base <git-ref>` worktree comparison, `--profile-diff`, `--max-regression <pct>` CI gate, and `--json`.
  - **`jix doc <query>`:** Instant offline documentation reader for `builtins.*`, all 22 `builtins.jix.*` extensions (with upstream-Nix fallback snippets), RFC 145 `/** ... */` `nixpkgs/lib` comments (`--file`/`--dir`), and `--flake` option lookup.
  - **`jix doctor`:** One-command health check for runtime/JIT/thread pool, `nix-daemon` latency, `eval.redb` size/dead roots/stale codecs, `jixd` status, `flake.lock` duplicate `nixpkgs` audit, binary cache substituter RTT (`--offline` supported), `direnv` integration, and signing-key permissions.
- **`jix lsp` Extensions & Eval-Perf Hints** (`crates/jix-cli/src/lsp.rs`, `crates/jix-cli/src/lsp_indicators.rs`):
  - Added hover & completion documentation for `builtins.jix` and all `builtins.jix.*` native extensions (including safe upstream-Nix `or` fallback snippets).
  - Added clickable `📊 Profile` (`jix.profileTarget`) and `🔍 Why-Rebuild` (`jix.whyRebuildTarget`) Code Lenses & `workspace/executeCommand` handlers.
  - Added static eval-performance hint diagnostics for `reimport-nixpkgs` (re-instantiating `nixpkgs` inside a module/overlay) and `ifd-yaml-shell` (`runCommand` invoking `yq` / Python YAML shells).

### Performance

- **Multi-Threaded Value-JIT (`ParWorker`) & `aarch64` Audit** (`crates/jix-jit/src/value_jit.rs`, `crates/jix-jit/src/lib.rs`, `crates/jix-vm/src/parallel.rs`):
  - Added AAPCS64 `Uext` annotations on `i8`/`i16` C-ABI args/returns and acquire `atomic_load` (`LDAR`) for `Thunk::state_and_owner` for `aarch64` soundness.
  - Enabled race-free read-only inline Shape PIC execution inside `ParWorker` threads (`−13.5%` to `−18.1%` on parallel Value-JIT compute fanout) and added inline WHNF fast paths for unary/binary builtins (`is*`, `typeOf`, `length`, `hasAttr`, `seq`).
- **Transparent `nixpkgs` `lib.strings.hasPrefix` & `hasSuffix` Fast Paths** (`crates/jix-vm/src/vm.rs`, `crates/jix-vm/src/parallel.rs`):
  - Added load-time symbolic `ChunkIdiom` recognition for both classic and modern `nixpkgs` 23.05+ (`if isPath pref then throw ... else ...`) `hasPrefix` and `hasSuffix` definitions (2-arg direct calls and partial application), preserving exact Nix evaluation order and path error messages (**2.21× faster** on 100k 2-arg calls, **1.64× faster** on 200k partial calls, **−9.2%** on cold `hello.drvPath`).

### Fixed

- **Lazy-Attrset IFD Realization Failure under `record_drvs = false`** (`crates/jix-cli/src/main.rs`, `crates/jix-cli/src/nix_compat.rs`, `crates/jix-cli/src/ci_jobs.rs`, `crates/jix-cli/src/test_cmd.rs`, `crates/jix-cli/src/doc_cmd.rs`, `crates/jix-vm/src/error.rs`):
  - Fixed `IFD realization of '/nix/store/...drv' requires derivation recording` when `jix eval --strict`, `--json`, `--raw`, or `--write-to` evaluated an attrset to WHNF under `record_drvs = false` and triggered IFD (`builtins.readFile` / `import` on a never-built `.drv`) during deep forcing/rendering.
  - Moved evaluation and output rendering into a single retryable pass in `jix eval`, added the same automatic `record_drvs = true` fallback to `jix flake check --no-build` and `jix test`, and added VM, CI-safe CLI, and live differential regression tests.

## [0.5.0] - 2026-12-16

### Added

- **Native `builtins.jix.*` Pure Extension Namespace** (`crates/jix-vm/src/jix_builtins.rs`, `crates/jix-vm/src/builtins.rs`, `crates/jix-vm/src/vm.rs`, `crates/jix-vm/src/parallel.rs`, `docs/eval-and-daemon.md`):
  - Exposes 21 pure, deterministic, `#![forbid(unsafe_code)]`, zero-dependency Rust builtins strictly under `builtins.jix` (never polluting top-level `builtins` or `__*` globals so `builtins.jix.<fn> or fallback` remains 100% compatible with upstream Nix):
    - **YAML 1.2 (single & multi-document):** `toYAML`, `toYAMLDoc`, `toYAMLDocs`, `fromYAML`, `fromYAMLDocs` (proper top-level `---`/`...` stream framing that never splits inside `|`/`>` block scalars, anchors `&a`/`*a`, merge keys `<<:`, flow syntax, comments; 100 K8s manifests round-trip in ~2 ms eval / `7.55 ms` end-to-end).
    - **TOML, JSON, CSV, INI & `.env`:** `toTOML`, `fromTOML` (symmetry alias of zero-copy `builtins.fromTOML`), `toJSONPretty`, `fromCSV`, `fromCSVRows`, `toCSV` (RFC 4180), `fromINI`, `toINI`, `fromEnv`.
    - **Encodings & Utilities:** `toBase64`, `fromBase64` (standard + URL-safe), `toHex`, `fromHex`, `urlEncode`, `urlDecode`, `globMatch` (`*`, `**`, `?`, `[a-z]`/`[!0-9]`), 100% lazy `deepMerge` (matching `lib.recursiveUpdate`, also parallel-safe inside `ParWorker`), and `builtins.jix.version`.
- **Cranelift Value-JIT with Monomorphic Inline Shape PICs** (`crates/jix-jit/src/value_jit.rs`, `crates/jix-value/src/attrset.rs`, `crates/jix-vm/src/vm.rs`):
  - Compiles hot general Nix functions (`VALUE_JIT_THRESHOLD = 3_000`, up to 512 ops / 96 regs, including recursive `let`, dynamic attrsets/selects, pattern formals, and curried-2 calls) to native x86_64 machine code using 16-byte `#[repr(C)]` `AttrSet` inline shape PICs `(keys_ptr, len, idx)` with negative-hit (`u32::MAX`) caching.
- **Store-Root LRU, Stale-Codec Pruning & Bounded Auto-GC for `eval.redb`** (`crates/jix-cache/src/lib.rs`, `crates/jix-vm/src/config.rs`, `crates/jix-cli/src/main.rs`, `docs/configuration.md`):
  - Added `root_lru_l15_v1` tracking per `/nix/store/<hash>-<name>` root inside `commit_l15_batch` (zero overhead on warm reads), automatic stale IR codec blob pruning, and a configurable `l15-max-size-mb` cap (default **512 MiB**) that opportunistically prunes dead roots, stale codecs, and oldest LRU roots down to 70% high-watermark.
  - Upgraded `jix cache gc` (`prune`) with `--max-size-mb <MB>`, stale-codec & LRU reporting, and unconditional `redb` compaction on non-dry runs.

### Changed

- **Full Multi-Core Parallel Evaluator (`ParWorker`) & Bounded Thread Pool** (`crates/jix-vm/src/parallel.rs`, `crates/jix-vm/src/exec_builtin.rs`, `crates/jix-vm/src/vm.rs`, `crates/jix-value/src/context.rs`):
  - Expanded parallel evaluation to `import`, `derivationStrict`, `builtins.path`/`filterSource`/`storePath`, `readDir`, `toJSON`, `concatStringsSep`, `concatMap`, `filter`, `partition`, `groupBy`, `Op::ConcatStrings`, `curried2` fusion, local/cached `LazyFlakeInput`, and parallel L1.5 bytecode/`readDir` cache reads & writes (achieving 88–98% L1.5 hit rates on heavy workloads).
  - Replaced global 48-thread Rayon fan-out with a dedicated bounded `eval_pool()` (`min(cores, 16)`, `JIX_THREADS` override, 16 MB stacks), reused worker `BumpArena`s (`take_worker_arenas(64)`), switched `ParSharedState::contexts` to `RwLock<StringContextTable>` with read-only fast lookups (`try_get_single`/`try_get_merge`), added spin-before-park in `ThunkWaitGraph`, and replaced retained `SourceFile` text with compact O(log L) ASCII `line_starts`.
  - Benchmarks vs `v0.4.2` & Nix 2.34.9 (100% bit-for-bit parity): cold NixOS `voyager` `.drv` **`3,410.7 ms → 1,979.0 ms`** (**1.72× faster vs `0.4.2`, 6.12× vs Nix**); `jix` `buildEnv` warm-tarball/L1.5 **`986.3 ms` median (`941.7 ms` min, 5.12× vs Nix)**; heavy `medable/ops` `buildEnv` **`1,535.7 ms` median (`1,379.1 ms` min, 11.5–12.8× vs Nix)**.
- **Zero-Copy `builtins.fromTOML` Parser** (`crates/jix-vm/src/toml.rs`, `crates/jix-vm/src/exec_builtin.rs`, `crates/jix-vm/src/parallel.rs`):
  - Rewrote TOML parsing with zero-copy `Cow<'a, str>` byte scanning, flat indexed `TomlTable` arena + O(1) cursor, and direct VM/worker `Value` construction bypassing `serde_json::Value` (`oxalica/lib/rust-bin.nix` **`322.3 ms → 199.6 ms`, −38%**).
- **Smart L1.5 Cache Defaults & Fast String Primitives** (`crates/jix-vm/src/vm.rs`, `crates/jix-vm/src/exec_builtin.rs`, `crates/jix-cli/src/main.rs`):
  - Gated L1.5 bytecode writes to `.nix` files `>= 2 KB` (`L15_MIN_SOURCE_BYTES = 2048`), auto-attached existing `eval.redb` in standalone `jix eval`, flushed `stdout` explicitly before L1.5/L2 commits, and added zero-alloc fast paths for plain-string `builtins.substring` and `builtins.stringLength`.

### Fixed

- **Heavy `buildEnv` & `ParWorker` Edge Cases** (`crates/jix-vm/src/parallel.rs`, `crates/jix-vm/src/exec_builtin.rs`, `crates/jix-cli/src/devenv.rs`):
  - Fixed `medable/ops/default.nix` evaluation compatibility and eliminated `ParWorker` bails on `StringLength`/`Substring` path coercions, `nix_path` `<nix/...>` virtual imports, filtered `builtins.path`, and `unsafeGetAttrPos` foreign attrset origins.
  - Outlined heavy list/string builtins (`filter`, `concatMap`, `partition`, `groupBy`, `concatStringsSep`) to keep debug stack frames compact and prevented `__structuredAttrs` single-dep derivations from over-speculating onto workers.

## [0.4.2] - 2026-12-14

### Added

- **Rich `jix lsp` Visual Indicators, Code Lenses, Color Swatches & Live Package Meta Warnings** (`crates/jix-cli/src/lsp_indicators.rs`, `crates/jix-cli/src/lsp.rs`, `crates/jix-cli/src/lsp_extras.rs`, `docs/debugging-and-lsp.md`):
  - **Clickable Code Lenses (`textDocument/codeLens`):** Renders **`⚡ Auto-update <attr> with jix fix-hash`** above placeholder hashes (`lib.fakeHash`, `""`, `sha256-AAAA...`) and **`▶ Eval` / `🔨 Build`** lenses on `flake.nix` outputs (`jix.evalTarget` / `jix.buildTarget` with `$/progress` reporting).
  - **Inline Color Swatches (`textDocument/documentColor` & `colorPresentation`):** Interactive editor color pickers for hex (`#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`) and `rgb(...)`/`rgba(...)` strings across Nix strings and indented `'' ... ''` config blocks.
  - **Live nixpkgs `meta` Warnings (via `jixd`):** Batched diagnostics flagging `meta.broken` (with `Deprecated` strikethrough), `meta.insecure` / `meta.knownVulnerabilities`, and `meta.unfree` packages referenced via `pkgs.<name>` or `with pkgs; [ ... ]`.
  - **Static Nix Safety & Dead-Code Diagnostics + `inlayHint/resolve`:** Added `nested-with`, `impure-search-path` (inside flake repos), deprecated `legacy-let` (`let { body = ...; }`), `placeholder-hash`, `unused-flake-input`, `unreachable-branch` (`if true`/`if false`/`mkIf false`), `unused-at-param`, single-arg `unused-lambda-param`, `shadowed-variable`, transitive dead `let` binding chains, and lazy `inlayHint/resolve` tooltips (including nested-`with` origin hints).
- **`jix lint` CLI Parity with LSP Safety & Dead-Code Rules** (`crates/jix-cli/src/lint.rs`, `crates/jix-cli/src/lsp.rs`):
  - Unified `jix lint` with the static indicator analyzer (`nested-with`, `impure-search-path`, `legacy-let`, `placeholder-hash`, `unused-flake-input`, `unreachable-branch`, `unused-at-param`, single-arg `unused-lambda-param`, transitive dead `let` chains, and advisory `shadowed-variable` hints rendered with `ariadne` Advice spans that don't fail `--deny-warnings`).
- **Interactive `jix why-rebuild --tui` & PR-Comment `--markdown`** (`crates/jix-cli/src/why_rebuild.rs`, `docs/debugging-and-lsp.md`):
  - **`--markdown` (`--md`):** Formats GitHub/GitLab PR-comment Markdown with an impact summary table, ranked root-cause overview, collapsible `<details>` blocks, fenced `diff` snippets, `lib.fileset` hints, and shortest invalidation chains.
  - **`--tui`:** Zero-dependency interactive split-pane root-cause explorer (`j`/`k`/`↑`/`↓` navigate, `J`/`K` scroll detail, `/` live search, `s` cycle sort by uncached / blast-radius / name, `Enter` expand full chain, `e` jump straight to changed local source files in `$EDITOR`, with graceful plain-text fallback when non-TTY).
- **4-Way Evaluator Benchmark Suite (Nix 2.34.9 vs Lix 2.95.4 vs Snix vs `jix`)** (`docs/BENCHMARKS.md`, `README.md`):
  - Added end-to-end 4-way benchmarks across core language, `nixpkgs`, NixOS, `nix-darwin`, and `flake check --no-build`.

### Performance

- **Eliminated L1.5 `redb` `fsync` Tax & Made `L15Reader` Lazy** (`crates/jix-cache/src/lib.rs`):
  - Added a 100%-safe `NoSyncFileBackend` wrapping `redb::backends::FileBackend` (preserving exclusive file locking and lock-free `pread`/`pwrite` while skipping `fdatasync`/`F_FULLFSYNC` on the regenerable L1.5 bytecode/`readDir` cache, with automatic corruption recovery).
  - Made `L15Reader` lazily open `eval.redb` on first `/nix/store/` query (skipping open/mmap completely on pure expressions and nonexistent cold databases).
  - Warm L1.5 evaluation is now consistently faster than cold across real NixOS & `nix-darwin` workloads (`voyager` `3.72s` vs `4.96s` cold, `terra` `4.97s` vs `7.85s` cold, `pluto` `2.40s` vs `2.57s` cold, and `flake check --no-build` `8.05s` vs `10.97s` cold — eliminating the previous +300 ms `fsync` regression).
- **Cold `nixpkgs` & NixOS Evaluator Optimizations** (`crates/jix-vm/src/exec_builtin.rs`, `crates/jix-vm/src/vm.rs`):
  - Memoized `builtins.functionArgs` per `ChunkId` (`function_args_cache`) and reused singleton empty attrsets/lists — eliminating `param.clone()`, `Vec` allocation, sorting, and heap allocation across thousands of `callPackageWith` calls.
  - Added zero-regex fast paths in `builtins.match` for the two hottest NixOS/nixpkgs patterns (`[a-zA-Z_][a-zA-Z0-9_'-]*` and `<(.*)>`, called 300k+ times per NixOS config) plus a general SIMD `is_match` fast path for zero-capture regexes.
  - Pooled scratch buffers in `builtins.attrNames`, `builtins.attrValues`, and `builtins.removeAttrs` with zero-work empty fast paths.
  - Optimized `exec_derivation_strict` ATerm hashing with a 2 KiB buffered `Sha256AtermSink`, zero-UTF-8-revalidation escaping, pre-interned `__ignoreNulls`/`drvPath` symbols, and tail reuse between `final_aterm` and `modulo_hash` (`nixpkgs-python3-outPath` cold improved `349.6 ms → 284.8 ms`, **−18.5%**).
- **7-Part Cold-Eval VM, Compiler, Lazy-AttrSet & Cranelift JIT Speedup** (`crates/jix-ir/`, `crates/jix-value/`, `crates/jix-jit/`, `crates/jix-vm/`, `crates/jix-cli/`):
  - **Fused 2-Arg Curried Calls & Inline `SelectAttr` Thunks (`Op::Call2`, `Op::TailCall2`, `Op::MakeSelectThunk`, `Op::InitSelectThunk`):** Detects `a: b: body` curried closures (`Curried2Plan`) to fuse `f a b`, `mapAttrs`, `zipAttrsWith`, `foldl'`, `sort`, and `__functor` in one frame with O(1)-space in-place 2-arg tail recursion (**−44.8% closures** on NixOS `voyager`: `2.45M → 1.35M`, **−55.1%** on `customPackageDrvPaths`: `2.22M → 996k`); replaces `inherit (src) ...;` thunk chunks with inline 32-byte `SelectAttr` thunks.
  - **Lazy On-Demand Compilation of Giant Static Attrsets (`>= 128` entries):** Defers unforced entries in `all-packages.nix`, `python-packages.nix`, and `hackage-packages.nix` (including non-`rec` attrsets with `inherit`s, using conservative per-entry bitmask capture filtering so entries capture 0–2 inline upvalues), cutting compiled chunks by **−26.8%** on NixOS `voyager` (`476k → 349k`) and **−49.5%** on `customPackageDrvPaths` (`221k → 112k`).
  - **Zero-ATerm `derivationStrict` Mode for Pure Eval:** `jix eval` and `jix flake check --no-build` hash `.drv` ATerms directly without retaining 17k–37k full ATerm strings in `pending_drvs`, with transparent automatic IFD fallback (`RuntimeErrorKind::NeedsDrvRecording`).
  - **Compact 12-Byte `Op` Bytecode (`−25%` bytecode RAM, codec v7):** Narrowed `TryAttrSelect`/`SelectAttrOrJump` offsets to `i16` (`size_of::<Op>() <= 12`).
  - **Expanded Zero-Thunk Analysis:** Depth-2 cheap nested lists/attrsets, direct `MakeClosure` for non-recursive `let` lambdas, and direct `MakeSelectThunk` for outer-var `let inherit (lib) ...;`.
  - **Speculative Parallel Read+Parse (`rayon`):** Pre-parses large lists (`>= 24`) of uncached immutable `/nix/store/*.nix` paths (such as NixOS `modules-list.nix`) across CPU cores while preserving exact `TracedVfs` tracking.
  - **Re-Ignited Cranelift JIT & Fast VM Loop:** Fixed `jix-jit` and `foldl'`/`sort` curried-2 detection to read directly from flat `code_pool` slices + match `Op::MakeClosure12`, lowered `HOT_JIT_THRESHOLD` (`32 → 16`), dropped duplicate `Chunk::code` retention, and stopped shrinking/re-zeroing `reg_stack` on `TailCall`/`TailCall2`. Across the 3-way suite vs `jix 0.4.1` and `nix 2.34.9`: **`flake check --no-build` −22.2%** (`8.99s → 6.99s`, 2.7× vs nix), **`customPackageDrvPaths` −16.7%** (`4.98s → 4.15s`, 7.8× vs nix), **`darwinConfigurations.pluto` −13.8%** (`2.61s → 2.25s`, 5.7× vs nix), **`nixosConfigurations.terra` −8.3%** (`4.42s → 4.05s`, 3.7× vs nix), and **`nixosConfigurations.voyager` −5.6% cold / −13.5% L1.5** (`3.65s` / `3.55s`, 5.4× vs nix), with 15/15 exact output & `.drv` parity against `nix 2.34.9`.

## [0.4.1] - 2026-12-12

### Added

- **Semantic Rebuild Root-Cause Analyzer (`jix why-rebuild`)** (`crates/jix-cli/src/why_rebuild.rs`, `crates/jix-cli/src/main.rs`, `crates/jix-cli/src/flake_diff.rs`):
  - Diffs two derivation DAGs in memory (zero builds, zero store writes) and flips top-down `nix-diff` trees upside down into **leaf root causes ranked by blast radius** (`invalidated_drvs` and parallel binary-cache `uncached_drvs`) with shortest invalidation chains (`root → ... → target`).
  - Pairs upgraded `inputDrvs` and `inputSrcs` by parsed `pname` (e.g. `openssl-3.4.0` → `openssl-3.4.1`) and strips cascading store-path hash renames from `env`, `args`, and `builder` so only true root-cause derivations are blamed.
  - Diffs actual `inputSrcs` file and directory contents (in-memory `pending_text_files` / `pending_store_paths`, `virtual_store_mounts`, or `/nix/store`) down to line diffs, executable bit flips, or exact first differing byte offsets on binaries, and flags non-code files (`README.md`, `result`, `flake.lock`) invalidating unfiltered `./.` sources.
  - Zero-friction defaults: `jix why-rebuild .#pkg` auto-compares against git `HEAD` (dirty) or `HEAD~1` (clean); supports `--base <ref|./result|/run/current-system>`, `--top`, `--no-cache-check`, `--extra-substituter`, `--no-chains`, and `--json`.
- **Flake `fleet` Metadata, Safe Local Deployments, Cross-OS `buildOnTarget`, & Remote macOS `nix-darwin` Support** (`crates/jix-cli/src/fleet.rs`, `crates/jix-cli/src/rebuild.rs`, `crates/jix-cli/src/deploy.rs`, `crates/jix-vm/src/daemon.rs`, `docs/fleet.md`):
  - Added support for top-level `flake.fleet.{defaults, <host>}` metadata in `--flake` fleets with lazy `@tag` filtering and `jix fleet exec` fast paths (skipping `nixosConfigurations`/`darwinConfigurations` evaluation for hosts declared in `flake.fleet`).
  - Added auto cross-OS `buildOnTarget = true` default when deploying between Linux and macOS (`nixosConfigurations` ↔ `darwinConfigurations`) unless overridden via `buildOnTarget = false` or `--local-build`.
  - Added safe `allowLocalDeployment` handling (probing, building, activating, and executing locally when OS/host matches, while safely marking `targetHost = null` nodes `local-only` from other hosts).
  - Honored custom `deployment.privilegeEscalationCommand` across local & remote activation and action-aware rollbacks (`rebuild.rs`, `deploy.rs`, `fleet.rs`).
  - Wrapped remote `ssh-ng://` `nix-daemon --stdio` invocations in `sh -c` with `/run/current-system/sw/bin` and `/nix/var/nix/profiles/default/bin` appended to `PATH` so stock macOS `sshd` and non-POSIX login shells (e.g. `fish`) work out of the box without editing remote shell configs.

## [0.4.0] - 2026-12-11

### Added

- **Full `jix profile` Support (`nix profile`-Compatible `manifest.json` v3)** (`crates/jix-cli/src/profile.rs`, `crates/jix-vm/src/daemon.rs`, `crates/jix-vm/src/flake.rs`):
  - Drop-in replacement for `nix profile`: `list [--json]`, `add` (`install` alias), `remove` (`--regex`, `--all`), `upgrade` (`--all`, `--dry-run`), `history`, `diff-closures`, `rollback [--to N]`, and `wipe-history [--older-than <dur>]`.
  - Pure-Rust symlink-farm merge (honoring `meta.priority`, `meta.outputsToInstall`, and `nix-support/propagated-user-env-packages`) uploaded directly via `wopAddToStore (7)` with exact runtime `references` (zero `buildEnv` derivation), 100% interoperable with existing `~/.nix-profile` / `$XDG_STATE_HOME/nix/profiles/profile` symlinks and generations.
  - Supports explicit `flake:` scheme refs (`flake:j#gh`), `^out`/`^bin,man` output selectors, and advisory `flock` concurrency control with fail-loud indirect GC root registration on the open daemon session.
- **Full Upstream `nix` CLI Conformance Suite** (`crates/jix-cli/src/nix_compat.rs`, `crates/jix-cli/src/ed25519.rs`, `crates/jix-cli/src/main.rs`, `crates/jix-vm/src/daemon.rs`, `crates/jix-vm/src/flake.rs`):
  - **`jix fmt` / `jix formatter`:** Evaluates and L2-caches `<flake>#formatter.<system>` (~3 ms warm) with automatic fallback to `nixpkgs-fmt` / `nixfmt` / `alejandra`.
  - **`jix store verify` + Pure-Rust Ed25519 Verification:** Implemented RFC 8032 §5.1.3/§5.1.7 point decompression and signature verification (`#![forbid(unsafe_code)]`) in `ed25519.rs`. `jix store verify [-r] [--sigs-needed N] [--trusted-public-keys ...] [--no-contents] [--no-trust]` verifies on-disk NAR SHA-256 hashes and Ed25519 signatures / `ultimate` status in parallel across CPU cores via `rayon`.
  - **`jix path-info`:** Native pipelined `nix-daemon` queries (`-r`, `-s`, `-S`, `-h`, `--sigs`, `--derivation`, `--stdin`, `--json`, `--json-format 1|2`).
  - **`jix hash`:** O(1)-RAM streaming `file`, `path`, `convert`, `to-sri`, `to-base32`, `to-base64`, and `to-base16` (`md5`, `sha1`, `sha256`, `sha512`).
  - **`jix derivation show [-r]`**, **`jix copy`** (`--from`, `--to`, `--no-check-sigs`, `--no-deps`, `--dry-run`, `--json`), **`jix key`** (`generate-secret`, `convert-secret-to-public`), **`jix nar`** (`pack`/`dump-path`, O(1)-RAM `ls`, `cat`), **`jix config`** (`show`, `check`), and **`jix registry`** (`list`, `add`, `remove`, `pin` with advisory `flock`).
  - **Extended `jix store`:** `add`/`add-path`, `add-file`, `delete`, `gc`, `diff-closures`, `dump-path`, `cat`, fast direct-FS `ls`, `sign`, `verify`, `prefetch-file`, `path-from-hash-part` (`wopQueryPathFromHashPart (29)`), and `optimise` (`wopOptimiseStore (34)`).
  - **Extended `jix flake`:** Upgraded `jix flake show` with `--all-systems`, `--legacy`, nested Nix-compatible output trees, and structured `--json`; added `init`, `new`, `prefetch`, `prefetch-inputs`, `clone`, `info` alias, `metadata --json`, and built-in global registry fallbacks for `templates`, `bundlers`, and `nix`.
  - **Drop-in flags & selectors:** Added `jix build --rebuild` (`--check`, daemon `bmCheck = 2`), `jix build --stdin`, `jix build --json`, `jix eval --write-to`, `jix run` `apps.<system>` support, and global Nix flags (`--extra-experimental-features`, `-q`/`--quiet`, `-v`/`--verbose`, `--debug`, `--log-format`, `--offline`, `--refresh`, `--no-update-lock-file`, `--commit-lock-file`, `--recreate-lock-file`, `--accept-flake-config`, `--max-jobs`, `--cores`, `--builders`, `--substituters`, `--extra-substituters`) with `--offline` & `--refresh` wired end-to-end into `jix-vm`.
- **Expanded TLA+ Formal Verification Suite (14 Specs, 17 Broken-Mutation Checks, 2 Trace Conformance Checks)** (`tla/`, `docs/VERIFICATION.md`):
  - Added and exhaustively verified `ProfileOps.tla`, `LspDiagnostics.tla`, `FlakeCheckPool.tla`, and `DevEnvGcRoots.tla`; extended `BuildProgress.tla` (v0.3.9 `substituter_stats` & `track_only`) and `EvalCache.tla` (`IncludeContextInKey` / `NoCrossContextCacheHit` + `EvalCacheBrokenKey.cfg`).

### Fixed

- **State-Machine & Concurrency Bugs Caught by TLA+ Formal Audit:**
  - **`jix profile`:** Fixed concurrent `add`/`upgrade` lost updates, generation-number collisions, and swallowed `add_indirect_root` GC-window errors (`crates/jix-cli/src/profile.rs`).
  - **`jix lsp`:** Fixed multi-URI debounce drops (per-URI `BTreeMap` coalescing) and TOCTOU stale diagnostics published after `didClose` (`crates/jix-cli/src/lsp.rs`).
  - **`jix flake check --no-build`:** Fixed uncounted fail-fast skips in `CheckProgress` and failed-VM `flushed_l15` theft (`crates/jix-cli/src/ci_jobs.rs`).
  - **`direnv` GC roots:** Fixed prune-before-add zero-root GC gap and non-atomic `unlink`+`symlink` `EEXIST` race with per-dir `flock`, atomic temp-symlink `rename`, and dot-file skip in `gc_cmd.rs` (`crates/jix-cli/src/devenv.rs`, `crates/jix-cli/src/gc_cmd.rs`).
  - **`BuildProgressRenderer`:** Fixed `on_finish` early return in `track_only` mode and failed-count totals in `Summary`/`FullSummary` (`crates/jix-vm/src/daemon.rs`).
- **L2 Eval Cache Cross-Directory & Cross-Flag Key Collision** (`crates/jix-cli/src/main.rs`, `crates/jix-cli/src/nix_compat.rs`):
  - Included canonical `cwd`, `--override-input`, `--impure`, `-I`, `--arg`/`--argstr`, `--option`, `--apply`, and `NIX_PATH` in `jix eval --cache` and `jix fmt --cache` keys so distinct repos/flags using relative `.#...` refs never collide.
- **Global CLI Option Forwarding (`apply_cli_overrides`)** (`crates/jix-cli/src/main.rs`):
  - Replaced a stale manual `match` in `apply_cli_overrides` with `vm.config.apply_option(k, v)` so `--offline`, `--refresh`, `-q`/`--quiet`, `-v`/`--verbose`, `--log-format`, and all `--option` settings propagate consistently to `eval`, `build`, `run`, and `flake` subcommands.

## [0.3.9] - 2026-12-11

### Added

- **Configurable Daemon Build/Fetch Progress Modes (`JIX_BUILD_PROGRESS`, `JIX_QUIET`, `jix.conf`)** (`crates/jix-vm/src/config.rs`, `crates/jix-vm/src/daemon.rs`, `docs/configuration.md`):
  - Added `BuildProgressMode` (`auto`, `plain`, `summary`, `full-summary` / `full_summary`, `quiet` / `none` / `silent`, `verbose`), configurable via `build-progress = ...` in `jix.conf` (or `--option build-progress ...`) and overridden by `JIX_QUIET=1` or `JIX_BUILD_PROGRESS`.
  - **`summary` mode:** Silent during fetches/builds (still prints `✗ failed ...` on error), emitting a single compact summary line with total packages, built/fetched counts, downloaded bytes, cache hit %, and elapsed time.
  - **`full-summary` mode:** Prints totals + cache hit %, total downloads + throughput + cache query count, per-substituter path counts and bytes, top 5 slowest builds, and top 5 slowest fetches (≥ 0.5s).
  - **`quiet` mode (`JIX_QUIET=1` / `JIX_BUILD_PROGRESS=quiet`):** Completely silent on stderr on success across `jix build`, `jix run`, `jix develop`, `jix shell`, `jix print-dev-env`, `jix rebuild`, and `jix deploy`.

### Changed

- **Cleaner Default CI / Non-TTY Build Output** (`crates/jix-vm/src/daemon.rs`):
  - `auto` and `plain` modes now suppress noisy `querying info about ...` (`ACT_QUERY_PATH_INFO`) and `.narinfo` download lines by default (use `JIX_BUILD_PROGRESS=verbose` when debugging substituter queries).

## [0.3.8] - 2026-12-10

### Fixed

- **Exact Runtime-vs-Runtime Closure Diffs Across `jix fleet`, `jix deploy`, `jix rebuild`, and `jix diff-closures`** (`crates/jix-cli/src/fleet.rs`, `crates/jix-cli/src/deploy.rs`, `crates/jix-cli/src/rebuild.rs`, `crates/jix-cli/src/closure_diff.rs`, `crates/jix-cli/src/main.rs`):
  - Fixed a bug where `jix fleet apply` (and `jix deploy` / `jix rebuild --plan` / `jix diff-closures`) fell back to diffing a host's live runtime closure against an unbuilt build-time `.drv` DAG (falsely showing thousands of `.tar.xz`/`-go-modules`/`-vendor`/`-devdoc` build inputs and `+6 GiB` of compilers as added runtime packages).
  - `jix fleet apply` and `jix deploy` (non-`--dry-run`) now realize derivations first (zero mutation to host profiles or services), fetch the exact realized runtime closure (including from the remote target host in the same 1-RTT SSH probe for `deployment.buildOnTarget = true` hosts), show an exact runtime-vs-runtime `nvd` diff before prompting, and skip the duplicate build upon approval.
  - `jix fleet status`, `jix fleet apply --dry-run`, `jix deploy --dry-run`, and `jix rebuild --plan` check both local and remote realized stores and cleanly report `not built yet` when unbuilt instead of mixing `.drv` DAGs into runtime diffs.
  - `jix diff-closures` now tracks `ResolvedClosureKind` (`Runtime` vs `BuildDrvDag`) and refuses apples-to-oranges diffs between a realized runtime closure and an unbuilt `.drv` DAG with an actionable hint (`jix build ...` or pass two `.drv` paths).

## [0.3.7] - 2026-12-10

### Fixed

- **Eliminated Real `/nix/store/...` Literals from Unit Tests (Nix FOD Source Fetch Compatibility)** (`crates/jix-cli/src/fleet.rs`, `crates/jix-cli/src/devenv.rs`, `crates/jix-cli/src/ed25519.rs`, `crates/jix-cli/src/push.rs`, `crates/jix-cache/src/lib.rs`, `crates/jix-vm/src/daemon.rs`):
  - Replaced real `/nix/store/<hash>-...` literals in unit tests (notably `glibc-2.44-57` in `fleet.rs`) with synthetic `0000...` / `cccc...` nixbase32 hashes (and split the `ed25519` ground-truth test vector with `concat!`) so `fetchFromGitHub` fixed-output source derivations never fail with `fixed-output derivations must not reference store paths`.

## [0.3.6] - 2026-12-10

### Added

- **Batched Nix Daemon Protocol (`wopQueryValidPaths (31)` + `wopAddMultipleToStore (44)`)** (`crates/jix-vm/src/daemon.rs`, `crates/jix-vm/src/nar.rs`, `crates/jix-vm/src/lib.rs`, `crates/jix-cli/src/push.rs`):
  - Replaced serial per-`.drv` `wopIsValidPath` / `wopAddTextToStore` round-trips with a single-RTT `wopQueryValidPaths (31)` validity check and topological batched `wopAddMultipleToStore (44)` streaming (up to 512 items / 8 MiB per batch, 64 KiB coalesced frames, `dont_check_sigs = 0` for self-verifying CA `.drv`s and `inputSrcs`). Cuts `deployment.buildOnTarget = true` `.drv` upload over Tailscale/WAN from ~8,000 RTTs (~500s+) to ~9 RTTs (~1–3s cold, ~150 ms incremental) with exact `uploaded/total` progress reporting, and also accelerates cold local `jix build` and `jix build --dry-run`.
  - Automatically uploads missing local `/nix/store` CA sources (`fetchTarball`/`fetchurl`/flake inputs) and propagates `virtual_store_mounts` into `PendingBuildSnapshot` for `buildOnTarget = true` fleet workers.
  - Upgraded `NixDaemonClient::query_closure` and added `query_path_infos` with 64-way pipelined `wopQueryPathInfo (26)` BFS waves (~60× faster over `ssh-ng://`).
- **TLA+ Formal Verification for Fleet Deploys & Batched Uploads** (`tla/FleetDeploy.tla`, `tla/BatchStoreUpload.tla`, `docs/VERIFICATION.md`):
  - Added and exhaustively checked `FleetDeploy.tla` (3,039 states / 1,440 distinct states) and `BatchStoreUpload.tla` (186 states / 123 distinct states) with `everystate` (+ broken mutation configs catching real bugs with exit 12).

### Fixed

- **Security-First Non-Interactive SSH Handling & Host-Key Prompt Fix** (`crates/jix-vm/src/daemon.rs`, `crates/jix-cli/src/fleet.rs`, `crates/jix-cli/src/rebuild.rs`, `crates/jix-cli/src/deploy.rs`):
  - Enforced `-o BatchMode=yes` and `-o ConnectTimeout` (without overriding `StrictHostKeyChecking`, honoring `~/.ssh/config`) on all `ssh-ng://` and concurrent fleet/probe SSH invocations so OpenSSH never opens `/dev/tty` for interactive host-key prompts (which previously hung `jix fleet build` and stranded duplicate `0s` spinner blocks).
  - Surfaces a copy-pasteable verification hint (`hint: verify host key with 'ssh <target>' once or configure StrictHostKeyChecking in ~/.ssh/config`) whenever SSH fails with `Host key verification failed`.
- **Client-Build + Push (`buildOnTarget = false` / `jix push --to ssh-ng://`) Correctness & Speed** (`crates/jix-cli/src/push.rs`, `crates/jix-cli/src/fleet.rs`):
  - Fixed `push_via_daemon` using `wopAddToStore` (which re-hashed built paths as content-addressed sources instead of registering built input-addressed `/nix/store/<hash>-<name>` outputs). Now uses 1-RTT `wopQueryValidPaths (31)` + topologically sorted `wopAddMultipleToStore (44)` preserving full `PathInfo` (`deriver`, `narHash`, `references`, `registrationTime`, `ultimate`, `sigs`, `ca`, plus optional Ed25519 signing via `--secret-key-file` / `JIX_PUSH_SECRET_KEY_FILE`), streams live MiB/path progress inside `FleetProgress`, and adds a `trusted-users` hint on permission errors.
- **Single-RTT Remote Closure Probing in `jix fleet status` / `jix fleet apply`** (`crates/jix-cli/src/fleet.rs`):
  - Folded `nix path-info -r -s "$cur" || nix-store -qR "$cur"` directly into the existing single SSH probe round-trip (with `ssh-ng://` fallback), eliminating an extra SSH handshake and ~1,500 serial `wopQueryPathInfo` RTTs (~90s → ~0.25s over Tailscale).
- **Action-Aware, Mutation-Guarded Rollback in `jix fleet apply` & `jix deploy`** (`crates/jix-cli/src/deploy.rs`, `crates/jix-cli/src/fleet.rs`):
  - Fixed three rollback bugs caught by `tla/FleetDeploy.tla`: rollback now matches the deploy action (`switch` → `switch`, `boot` → `boot` without restarting live services, `test` → `test` without touching `/nix/var/nix/profiles/system`, non-activating actions → none), skips rollback if `nix-env --set` failed before mutating the host, and skips health-checks on non-activating actions.

## [0.3.5] - 2026-12-10

### Fixed

- **Upstream-Nix Parity for `jix flake update` & `jix flake lock`** (`crates/jix-cli/src/flake_update.rs`, `crates/jix-vm/src/http.rs`):
  - **Child `flake.lock` transitive preservation:** `jix flake update` (and `jix flake update -i`) now updates only `root`'s direct non-follows inputs instead of re-resolving transitive child dependencies against upstream HEAD. Unchanged/pinned parents (e.g. `nix2container`, `pog`) keep their transitive pins untouched; when a direct input *does* update, `sync_child_flake_lock` reads that child flake's own `flake.lock` straight from its archive and recursively syncs non-follows children (preserving `follows` overrides, forking shared nodes instead of mutating untouched parents, and supporting explicit slash-paths like `jix flake update nix2container/nixpkgs`).
  - **Channel & tarball `rev` / `Last-Modified` preservation:** Added manual redirect-chain HTTP helpers (`head_with_metadata`, `get_to_file_with_metadata_retry`) and RFC 8288 `parse_link_immutable` to capture intermediate `302` `Link: <...>; rel="immutable"` headers (`channels.nixos.org` → `releases.nixos.org`), extract `rev` & `lastModified`, parse RFC 7231/850/asctime `Last-Modified` headers (with archive mtime fallback), short-circuit unchanged channel tarballs via `HEAD` with zero download, and never drop `rev` or overwrite `lastModified` when unchanged.
  - **`flake.nix` edit/removal sync & pure-Rust unpack:** Syncs edited input URLs (e.g. branch bumps or pinned revs), `follows` changes, `flake = false` toggles, and removed inputs from `flake.nix` into `flake.lock` (pruning unreachable nodes), resolves brand-new indirect registry inputs natively, and unpacks `.tar.zst`/`.tar.gz`/`.tar` archives via pure-Rust `extract_archive_to_dir`.
  - **Canonical `flake.lock` JSON key ordering:** Recursively sorts all `flake.lock` JSON object keys alphabetically (`lastModified`, `narHash`, `owner`, `repo`, `rev`, `type`, `url`, ...) to match upstream Nix and eliminate diff noise on untouched nodes.
- **Flake Registry `/<ref>` Preservation & Global Fallback** (`crates/jix-vm/src/flake.rs`, `crates/jix-vm/src/lib.rs`):
  - `lookup_registry_target` now preserves `/<ref>` and `?query` overrides across user (`~/.config/nix/registry.json`), system (`/etc/nix/registry.json`), cached global (`~/.cache/nix/flake-registry.json`), and built-in global registry defaults — skipping local `path:` entries when a `/<ref>` override is explicitly requested (e.g. `nixpkgs/nixos-25.05`).
- **Local Git Flake `self` Metadata (`rev`, `shortRev`, `dirtyRev`, `dirtyShortRev`, `lastModified`)** (`crates/jix-vm/src/flake.rs`):
  - Local Git flake directories (`.` / `git+file://`) now populate `rev` + `shortRev` + commit `lastModified` on clean working trees, and omit `rev` while exposing `dirtyRev` (`<sha>-dirty`) + `dirtyShortRev` (`<sha7>-dirty`) on dirty working trees, matching upstream Nix 2.19+. Explicit `path:` refs continue to omit Git revisions while setting `lastModified` from the directory/flake mtime instead of `0` (`19700101000000`).
- **CI Formatting & Clippy Fixes** (`crates/jix-cli/src/lsp.rs`, `crates/jix-cli/src/lsp_extras.rs`):
  - Fixed `rustfmt` diffs and `clippy::cloned_ref_to_slice_refs` errors on Rust 1.100+.

## [0.3.4] - 2026-12-10

### Added

- **Full-Featured `jix lsp` Diagnostics, Type & Module Validation, and Quick-Fixes** (`crates/jix-cli/src/lsp.rs`, `crates/jix-cli/src/lsp_extras.rs`):
  - Multi-error `undefined-variable` detection across the entire file with Damerau–Levenshtein fuzzy `"did you mean ..."` quick-fixes.
  - Static operator/condition `type-mismatch` checks, `duplicate-attr` key detection, `missing-path` broken relative path checks, and `missing-flake-input` validation against `flake.nix` with fuzzy quick-fixes.
  - Live batched NixOS / `nix-darwin` / Home Manager module option validation via `jixd` (`unknown-option` with fuzzy suggestions, `option-type-mismatch` against NixOS module option types, and `deprecated-option` with LSP `Deprecated` strikethrough tag, cleanly skipping dynamic `attrsOf`/submodule entries).
  - Statix/deadnix-style LSP hints and quick-fixes: `unused-ellipsis-param` (Hint), `manual-inherit`, `bool-comparison`, and `redundant-if-bool`, plus LSP `Unnecessary` (faded) tags on unused bindings/parameters.
  - One-click **`Fix with jix fix-hash`** code action and `workspace/executeCommand` (`jix.fixHash`) handler on placeholder hashes (`lib.fakeHash`, `sha256-AAAA...`, `""`).
- **Rich Hover, `with pkgs;`, Offline Dotted Completions & IDE Navigation in `jix lsp`** (`crates/jix-cli/src/lsp.rs`, `crates/jix-cli/src/lsp_extras.rs`):
  - Full **`with <env>;` support** for hover, go-to-definition, and completions (both static local/imported attrsets, `with builtins;`, and live `jixd` scopes like `with pkgs; [ rip<Tab> ]` with lexical-shadowing accuracy and mid-edit unclosed-list fallback).
  - **Offline static dotted completions** for local nested attrsets (`cfg.`, `cfg.server.`), formal parameter defaults, and cross-file `import ./lib.nix` exports — repairing trailing `.` syntax mid-edit without shifting offsets.
  - **Hierarchical `textDocument/documentSymbol`** outline and breadcrumbs with nested `children`, accurate `SymbolKind`s, inferred type `detail`, and `lib.mkIf`/`lib.mkMerge` unwrapping.
  - Rich static hover with inferred types, `#` and RFC 145 `/** ... */` docblocks (both local and upstream `nixpkgs.lib.*` via `unsafeGetAttrPos`), RHS snippets, parameter defaults, and cross-file `import ./lib.nix` member hover & go-to-definition.
  - Added `textDocument/documentHighlight`, `textDocument/signatureHelp` (curried builtins & pattern lambdas), relative filesystem path completions (`./<Tab>`, `../<Tab>`), NixOS/HM option value completions (`bool`, `enum`, `nullOr`), clickable `documentLink`s, `foldingRange`, `selectionRange`, and `flake.nix` lock-revision inlay hints.
- **LSP Protocol Polish & Automatic Idle-Timed `jixd` Auto-Start** (`crates/jix-cli/src/lsp.rs`, `crates/jix-cli/src/lsp_extras.rs`, `crates/jix-cli/src/eval_daemon.rs`, `crates/jix-cli/src/main.rs`):
  - Added `--idle-timeout <SECS>` to `jix daemon start` and non-blocking `jixd` auto-start on `jix lsp` initialization (30-minute idle timeout, `JIX_LSP_NO_DAEMON=1` opt-out, zero duplicate spawns during warmup).
  - Upgraded to **incremental document sync** (`textDocumentSync.change: 2`) with sequential UTF-16 ranged edit application (plus full-doc fallback).
  - Added async stdin dispatch with true `$/cancelRequest` (`-32800 RequestCancelled`), debounced (200 ms) background live diagnostics on edits, `$/progress` warmup reporting, dynamic `workspace/didChangeWatchedFiles` registration on `initialized`, `workspace.workspaceFolders` capability, and `initializationOptions` / `workspace/didChangeConfiguration` runtime settings (`flake`, `host`, `homeUser`, `bindings`, `formatter`, `inlayHints`, `lint`, `autoStartDaemon`).

### Fixed

- **LSP Warmup Cache Reliability & Documentation** (`crates/jix-cli/src/lsp.rs`, `docs/debugging-and-lsp.md`):
  - Split `jixd` query outcomes into `Value` / `EvalEmpty` / `Unavailable` so daemon warmup or transient timeouts are never negative-cached for 15 seconds.
  - Updated `docs/debugging-and-lsp.md` with Zed (`!nil` override), auto-started `jixd` behavior, and the `[bindings]` `.jix-lsp.toml` schema.

## [0.3.3] - 2026-12-10

### Added

- **Live Per-Host Build Progress in `jix fleet build` & `jix fleet apply`** (`crates/jix-vm/src/daemon.rs`, `crates/jix-vm/src/lib.rs`, `crates/jix-cli/src/fleet.rs`):
  - Added `track_only` compact status tracking (`BuildProgressRenderer::format_compact_status`) and `build_derivation_with_store_progress` / `build_derivations_with_store_progress` so each host row streams live Nix daemon build activity (`connecting to ssh-ng://...` → `checking store...` → `uploading derivations (N drvs, M sources)...` → `[2/5 built · 8/10 fetched] building <pkg> [phase] · <log>`, plus `(+N)` when multiple derivations build in parallel, and `Already built "..."` when cached).

### Fixed

- **Zero-Flicker Synchronized Output & Cursor Stability Across Fleet, Build, Push, Flake Check & TUIs** (`crates/jix-vm/src/daemon.rs`, `crates/jix-cli/src/fleet.rs`, `crates/jix-cli/src/tui_explore.rs`, `crates/jix-cli/src/push.rs`, `crates/jix-cli/src/ci_jobs.rs`, `crates/jix-cli/src/deploy.rs`):
  - Piped `ssh-ng://` child `stderr` into a bounded background ring buffer instead of `Stdio::inherit()`, eliminating stranded/duplicate spinner blocks when SSH connects while surfacing captured SSH stderr in handshake/I/O errors.
  - Switched `FleetProgress`, `BuildProgressRenderer` (`jix build`), and `RawTerminal::draw` (all 10 interactive TUIs) to single atomic **Synchronized Output** (`\x1b[?2026h` … `\x1b[?2026l`) writes with per-line `\x1b[2K` and trailing `\x1b[J`, eliminating blank-frame jiggle and keypress flash.
  - Cached terminal width in `FleetProgress` (refreshed at most every 2s instead of forking `stty` 8×/sec), added `/dev/tty` `stty size` fallback in `jix build`'s `detect_terminal_width()`, sanitized ANSI/newlines out of status strings, and clamped single-line progress bars in `jix push` and `jix flake check` using UTF-8-safe width truncation.
  - Added `push::run_push_runtime_closure_quiet` and wired it into parallel `jix fleet apply` and `jix deploy` closure pushes so concurrent hosts never fight over `stderr`, and emitted `jix fleet apply` eval status before starting the active spinner so NixOS module `warning:` traces never collide with it.

## [0.3.2] - 2026-12-09

### Fixed

- **C/C++, CMake & Nix Wrapper Parity in `jix print-dev-env` / `direnv`** (`crates/jix-cli/src/devenv.rs`):
  - Extracted Nix wrapper host-role activation variables (`NIX_CC_WRAPPER_TARGET_HOST_*`, `NIX_BINTOOLS_WRAPPER_TARGET_HOST_*`, `NIX_PKG_CONFIG_WRAPPER_TARGET_HOST_*`) from `nix-support/setup-hook` so wrapped `clang`/`gcc`/`ld`/`pkg-config` actively consume `NIX_CFLAGS_COMPILE`, `NIX_LDFLAGS`, and `PKG_CONFIG_PATH`, and exported `NIX_BINTOOLS` and `NIX_STORE=/nix/store` (enabling automatic Nix store `rpath` injection on direct `.so` links) while preferring `clang`/`clang++` or `gcc`/`g++` paths for `CC`/`CXX`.
  - Exported full CMake search paths (`NIXPKGS_CMAKE_PREFIX_PATH`, `CMAKE_INCLUDE_PATH`, `CMAKE_LIBRARY_PATH`, `CMAKE_FRAMEWORK_PATH`, plus `-iframework` in `NIX_CFLAGS_COMPILE` and non-symlink `lib64/` support) so both config-mode (`GTest`, `nlohmann_json`, `absl`, `protobuf`, etc.) and module-mode (`FindOpenSSL`, `FindZLIB`, etc.) CMake packages resolve cleanly, while filtering `lib/` directories to actual library artifacts.
  - Traversed `propagated-host-host-deps`, `propagated-target-target-deps` (e.g. `clang-wrapper`'s `compiler-rt-libc-dev`), and `propagated-user-env-packages`, included `stdenv.cc` on `pkgs.mkShell` / `stdenv.mkDerivation` shells (when non-null, without pulling in `stdenv`'s `initialPath` `coreutils`), skipped leaking `mkShell`'s dummy `buildPhase`, and bumped `DEVENV_CACHE_KEY_PREFIX` to `jix-env:v4:`.

### Changed

- **Logo & VitePress Theme Refresh** (`docs/public/jix.svg`, `docs/.vitepress/theme/custom.css`, `README.md`):
  - Updated the `jix` SVG logo, added the centered logo/links header to `README.md`, and refreshed the VitePress docs site palette to violet/indigo with gradient hero styling.

## [0.3.1] - 2026-12-09

### Added

- **Nix Output Selector Support (`^out`, `^bin,lib`, `^*`)** (`crates/jix-vm/src/flake.rs`, `crates/jix-cli/src/main.rs`):
  - Added `OutputSpec` (`Default`, `Names(Vec<String>)`, `All`) and `split_output_spec` (preserving quoted attribute names containing `^`, e.g. `.#"foo^bar"`), and updated `parse_installable` to strip trailing `^<outputs>` selectors cleanly.
  - Full support across `jix build` and `jix push` for flake installables (`.#skopeo^out`, `nixpkgs#openssl^bin,dev`, `.#myPkg^*`), `-f <file>` attribute targets (`jix build -f . skopeo^out`), and direct `/nix/store/<hash>-<name>.drv^out` paths.
- **Expanded VitePress & Markdown Documentation** (`docs/fleet.md`, `docs/.vitepress/config.mts`, `docs/builds-and-caches.md`, `docs/flakes-and-ci.md`, `docs/system-and-store.md`, `docs/FEATURES.md`):
  - Added a dedicated [Fleet Manager Guide](docs/fleet.md) in the VitePress sidebar covering zero-migration Colmena `hive.nix` compatibility, `--on` selectors, Terraform-style `apply` confirm flow, live streaming UI, `exec`, and `status --tui`.
  - Expanded documentation for `jix fix-hash`, `jix flake inputs --tui`, `jix sbom` / `jix audit`, `^out` output selectors, and the full `v0.3.x` tour in `docs/FEATURES.md`.

## [0.3.0] - 2026-12-09

### Added

- **Zero-Migration Colmena-Compatible Fleet Manager (`jix fleet`)** (`crates/jix-cli/src/fleet.rs`):
  - Evaluates existing Colmena `hive.nix` files unmodified (`meta.nixpkgs`, `meta.nodeNixpkgs`, `meta.specialArgs`, `defaults`, per-node modules, lazy cross-node `nodes`, and `deployment.{targetHost, targetUser, targetPort, buildOnTarget, tags, allowLocalDeployment, privilegeEscalationCommand, keys}`) alongside flake `nixosConfigurations` / `darwinConfigurations`, all inside a single shared `Vm`.
  - Lazy `--on` subset selection supporting names, globs (`*`/`?`), `@tags`, and `!` negations (unselected nodes are never evaluated when no `@tag` selector is present; with `@tag`, only `deployment.tags` is evaluated before forcing `system.build.toplevel`).
  - Five subcommands:
    - `jix fleet eval` — evaluates selected nodes and shows targets, build mode (`remote`/`local`), tags, and `.drv` paths (`--json`).
    - `jix fleet build` — honors `deployment.buildOnTarget = true` via parallel native `ssh-ng://` remote daemon builds or batched local builds (`--dry-run`, `--local-build`, `--build-on-target`).
    - `jix fleet apply` — Terraform-style workflow: probes remote `/run/current-system` closures in parallel, prints the `nvd`-style `diff-closures` matrix, prompts `[y/N/d(iff)]` (or skips with `-y` / `--auto-approve` / `--yes`), pipelines parallel builds + streaming SSH activation/health checks + `--rollback-on-fail` inside a Colmena-style live multi-line progress view (`FleetProgress` with sticky summary header, permanent `✓`/`✗` milestones, and live spinning per-host systemd lines).
    - `jix fleet exec -- <cmd...>` — parallel SSH execution with color-coded `[host]` prefixes (`--json`) using a fast metadata-only eval that skips `system.build.toplevel`.
    - `jix fleet status [--tui]` — live fleet drift, reboot-needed (booted vs current kernel), uptime, and store free-space dashboard with an interactive `--tui` (`j`/`k`, `f` filter `all`/`drifted`/`reboot-needed`, `/` search, `d` full `nvd` diff, `a` apply selected host, `r` refresh).
- **Seven New & Upgraded Interactive TUIs (`#![forbid(unsafe_code)]`, zero new crates)** (`crates/jix-cli/src/tui_views.rs`, `crates/jix-cli/src/tui_explore.rs`, `crates/jix-vm/src/profiler.rs`):
  - `jix generations --tui [--dry-run]` — generation time-machine with live `diff-closures` preview, rollback (`r`), and multi-select pruning (`Space` + `d`).
  - `jix diff-closures --tui <A> <B>` — upgrade auditor with size-delta/name sort (`s`), change filter (`f`), live search (`/`), and inline runtime `why-depends` chain (`w`).
  - `jix eval --profile --tui` — in-terminal flame explorer across Files / Functions / Derivations (`Tab`), sort (`s`), search (`/`), and `$EDITOR` jump (`e`) to the exact `file:line`.
  - `jix search --tui [query]` — `<5 ms` fuzzy package browser with split-pane preview, `/nix/store` badge, run (`r`), shell (`s`), and print (`Enter`).
  - `jix log --tui [target]` — build-failure post-mortem browser over `/nix/var/log/nix/drvs/` (with `.bz2` support), phase filter (`f`), error-line jump (`e`/`n`), raw/parsed toggle (`p`), and search (`/`).
  - `jix options --tui` — fuzzy NixOS / `nix-darwin` / Home Manager option explorer with split-pane preview (`/` search, `e` open in `$EDITOR`, `Enter` print) and `--daemon` support for ~6 ms repeat queries.
  - `jix flake inputs [--tui]` (`crates/jix-cli/src/flake_inputs.rs`) — `<5 ms` `flake.lock` inspector that detects duplicate revisions (including `releases.nixos.org` tarballs vs `github:NixOS/nixpkgs`), shows input ages, generates copy-pastable `.follows` fixes (`f`), filters duplicates (`d`), and updates selected root inputs (`u`).
  - Upgraded `jix bloat --tui` / `jix size --tui` with inline shortest `why-depends` chain (`w`), reverse references (`r`), and live search (`/`).
- **Automatic FOD Hash Updater (`jix fix-hash`)** (`crates/jix-cli/src/fix_hash.rs`, `crates/jix-vm/src/daemon.rs`):
  - Builds via native `nix-daemon`, captures fixed-output derivation hash mismatches (`specified:`/`wanted:` + `got:`), locates the exact `.nix` file & line via `--path` → `meta.position` → `TracedVfs`, patches it atomically in place (handling literal hashes, `lib.fakeHash`, `lib.fakeSha256`, `""`, `cargoHash`, `vendorHash`, `npmDepsHash`, `pnpmDepsHash`, `outputHash`), and loops cleanly for chained FODs (`--dry-run`, `--max-rounds`, `--json`).
- **Instant SBOM & Live CVE Scanner (`jix sbom` & `jix audit`)** (`crates/jix-cli/src/sbom.rs`, `crates/jix-vm/src/http.rs`):
  - Generates valid **CycloneDX 1.5** and **SPDX 2.3** JSON SBOMs (with deduplicated multi-output components and dependency graphs) or a terminal table from realized store closures or pre-build `.drv` DAGs.
  - `jix audit` scans closures against **OSV.dev** (`/v1/querybatch` + parallel `/v1/vulns/<id>`) over in-process `rustls` HTTPS, deduplicates `GHSA`/`PYSEC` aliases by CVE, reports `SEVERITY` and `FIXED IN` versions, and supports `--fail-on low|medium|high|critical`, `--offline`, and `--json`.
- **Zero-Waste PR/CI Flake Diff (`jix flake diff --uncached [--build]`)** (`crates/jix-cli/src/flake_diff.rs`, `crates/jix-cli/src/cache_status.rs`):
  - Probes `/nix/store` and configured binary caches in parallel to filter added/changed outputs down to only uncached derivations, with `--build` to build only what isn't cached.
- **`jix size` / `jix bloat` / `jix sbom` / `jix audit` Auto-Resolution & Direct Store Paths** (`crates/jix-cli/src/bloat.rs`, `crates/jix-cli/src/main.rs`):
  - Automatically resolves `./result` → local flake/`default.nix` → `/run/current-system` when no target is passed, resolves explicit symlink targets (`./result/`, `/run/current-system`, profiles) directly without invoking Nix, and supports realized `/nix/store/...` runtime closures across `--tui`, table, and `--json`.
- **`jix lsp` `darwinConfigurations` Support** (`crates/jix-cli/src/lsp.rs`):
  - Added `darwinConfigurations` option completion, hover documentation, and declaration go-to-definition alongside `nixosConfigurations` and `homeConfigurations`.

### Changed

- **Warm Persistent `jixd` Local-Flake Caching & `--prewarm-flake`** (`crates/jix-cli/src/eval_daemon.rs`, `crates/jix-vm/src/vm.rs`):
  - Tracks mutable workspace paths via `TracedVfs` stat fingerprints (`MutableCacheState`) to keep local `flake_cache` & `import_cache` hot in RAM across requests whenever zero tracked files or options changed (invalidating immediately on any edit, creation, deletion, or flag change).
  - Added `--prewarm-flake <REF>` to `jix daemon start` and `--daemon` to `jix options` (repeat `jix options --daemon` drops from ~687 ms to ~6.3 ms; repeat NixOS `voyager` eval without L2 drops from 3.66 s to ~9.3 ms).
- **VM & Cranelift JIT Performance** (`crates/jix-jit/src/lib.rs`, `crates/jix-vm/src/vm.rs`, `crates/jix-vm/src/exec_builtin.rs`, `crates/jix-vm/src/format.rs`):
  - Extended 1-arg int/bool Cranelift JIT compilation (`is_int1_candidate` + `try_get_int1_jit`) to `builtins.filter`, `builtins.all`, and `builtins.any` (3.9× faster than upstream Nix on 100k-int predicates).
  - Added VM scratch-buffer pooling (`ConcatLists`, `GenList`, `Filter`, `Map`, `MapAttrs`) and stack-array k-way `zipAttrsWith` (~91k fewer arena allocations on full NixOS `voyager` evaluation: `4.23 s → 3.58 s`).

### Fixed

- **Exact `.drv` Hash Preservation Across `jixd` Resets (`drv_modulo_cache`)** (`crates/jix-vm/src/vm.rs`, `crates/jix-vm/src/exec_builtin.rs`):
  - Added an immutable content-addressed `drv_path -> modulo_hash` cache on `Vm` that persists across `jixd` request resets so derivations depending on already-forced cached derivations always compute bit-for-bit identical `drvPath` hashes.
- **Relative Flake Resolution Against `vm.base_dir` in `jixd`** (`crates/jix-vm/src/flake.rs`):
  - `resolve_local_dir` now joins relative paths (like `.` or `./sub`) against `vm.base_dir` instead of the daemon process's startup working directory.
- **`jix options` Derivation Check** (`crates/jix-cli/src/options_cmd.rs`):
  - Replaced non-existent `builtins.isDerivation` with `builtins.isAttrs v && (v.type or null) == "derivation"`.

## [0.2.10] - 2026-12-09

### Changed

- **Zero-Buffer Streaming `file://` Archive Push & Single-Pass Compressed Hashing** (`crates/jix-cli/src/push.rs`):
  - Generalized `stream_serialize_and_compress_nar_into` to compute both `NarHash`/`NarSize` and `FileHash`/`FileSize` on the fly during compression (eliminating the serial post-compression SHA-256 pass on `s3://`, `cachix://`, and `file://` pushes).
  - `push_via_file_cache` now streams compressed NAR payloads directly into `nar/.nar.<pid>.<seq>.tmp` (with RAII cleanup on error) and atomically renames before committing `.narinfo`, cutting cold `file://` archive peak RAM by ~5× (`393 MB → 78 MB`) and speeding up cold `path:` archives by ~1.6× (`1.60s → 1.00s`).
- **Skip Redundant `nix-daemon` Uploads for Already-Valid `path:` Flake Roots & Streaming `nar.rs`** (`crates/jix-vm/src/flake.rs`, `crates/jix-vm/src/nar.rs`):
  - Streamed regular files through a reusable 64 KiB buffer in `crates/jix-vm/src/nar.rs` instead of `std::fs::read` per file.
  - `ensure_dir_in_local_store` now computes the store path via `compute_nar_store_path_filtered` and checks `is_valid_path` before streaming to `nix-daemon`, making warm `path:` `jix flake archive` runs **5.6× faster** (`0.63s → 0.11s`) with **16× less RAM** (`335 MB → 21 MB`).
- **Persistent Cache for Immutable `rev`/`narHash`-Pinned `builtins.fetchGit` / `prefetch_flake_url`** (`crates/jix-vm/src/flake.rs`):
  - Added in-process memoization and lock-free atomic per-URL JSON caching under `<cache_dir>/prefetch/` for 40/64-hex `rev`-pinned and `narHash`-pinned prefetch URLs (verified against `store_path.exists()`), eliminating repeated `nix flake prefetch` subprocess spawns (~2× faster on `fetchGit`-backed `uv2nix` derivations).
- **Priority-Scheduled & Shared-`pkgs` Batched `jix flake check`** (`crates/jix-cli/src/ci_jobs.rs`):
  - Schedules isolated `nixosConfigurations` first at `t = 0`, spreads `checks.*` across up to 4 round-robin batches, coalesces light shared-`pkgs` outputs (`packages`, `devShells`, `formatter`, `apps`, etc.) into warm-VM batches, caps default workers cleanly, persists L1.5 bytecode from the first finished worker, and reclaims each NixOS host's `Vm` immediately after evaluation to keep `-j 4` CI runner memory bounded (~1.3×–1.5× faster end-to-end).
- **`x86-64-v3` Vectorization for Static Linux Releases** (`.github/workflows/release.yml`):
  - Enabled `-C target-cpu=x86-64-v3` (AVX2/BMI2) across both PGO stages for `x86_64-unknown-linux-musl` release binaries.

## [0.2.9] - 2026-12-09

### Fixed

- **Exact `builtins.toXML` Empty-Tag Parity (GRUB / NixOS `.drv` Parity)** (`crates/jix-vm/src/format.rs`, `crates/jix-cli/tests/differential.rs`):
  - Changed empty `<list>` and `<attrs>` in `builtins.toXML` from self-closing `<list />` / `<attrs />` to upstream Nix's `<list>\n  </list>` and `<attrs>\n  </attrs>` format, fixing the 27-byte `grub-config.xml.drv` difference for 100% byte-for-byte NixOS GRUB host `.drv` parity.

### Changed

- **Single-Pass Streaming NAR Serialization & Multi-Threaded Compression in `jix push` / `jix flake archive`** (`crates/jix-cli/src/push.rs`):
  - Replaced the 2-pass full-NAR `Vec<u8>` buffer + per-file `std::fs::read` allocation pipeline with `stream_serialize_and_compress_nar`: streams file contents via a reusable 64 KiB buffer directly into `HashingWriter<BufWriter<ChildStdin>>` so SHA-256 hashing and compression run concurrently with zero full-NAR RAM buffering.
  - Updated `zstd` to explicit level 3 with 4 threads (`-3 -T4`) and `xz` to multi-threaded (`-T0`) for faster cold `file://` and S3/R2 archives.

## [0.2.8] - 2026-12-09

### Added

- **Native In-Process Rust HTTP/HTTPS Client (`ureq` 3 + `rustls` + `ring` + `webpki-roots`)** (`crates/jix-vm/src/http.rs`, `crates/jix-vm/src/flake.rs`, `crates/jix-vm/src/vm.rs`, `crates/jix-cli/src/{push,cache_status,bloat,flake_update,which_cmd,main}.rs`):
  - Replaced **all** external `curl` subprocess calls across `jix` with a shared in-process pooled Rust HTTP/HTTPS client with embedded Mozilla root certificates (`webpki-roots`) and zero OpenSSL/`cmake` build dependencies (full `x86_64`/`aarch64` static `musl` & macOS compatibility).
  - `JIX_NO_NIX=1` locked-flake evaluation now works with zero external binaries — even with `PATH=""` inside `FROM scratch` containers.
  - `jix push` (`s3://`, `cachix://`) now uploads directly from memory with exact `Content-Length`, zero temporary upload files, zero `fork+exec` overhead, and persistent TCP/TLS keep-alive connection pooling across `HEAD` and `PUT` requests.
- **`jix flake diff <base> [target]` (PR Impact Analyzer)** (`crates/jix-cli/src/flake_diff.rs`):
  - Compares `packages`, `checks`, `devShells`, `nixosConfigurations`, and `darwinConfigurations` between two git refs (e.g. `main` vs dirty working tree `.`, materialized cleanly via `git archive` + pure-Rust `tar`) or flake refs inside a single shared VM.
  - Classifies `added`, `removed`, `changed`, and `unchanged` outputs, supports `--why` (`--why-changed`) for inline root-cause `.drv` diffs, `--only`, `--system`, and `--json` for selective CI sharding.
- **`jix options [query]` (NixOS / `nix-darwin` / Home Manager Option Explorer)** (`crates/jix-cli/src/options_cmd.rs`):
  - Auto-detects the local host's flake configuration (or takes `-F .#nixosConfigurations.<host>`), uses smart dotted prefix descent into `cfg.options`, and displays type, default, **current evaluated value**, description, and declaration path — with `--value-only`, `--json`, and `--edit` to jump straight to `$EDITOR`.
- **Interactive Flake Input Picker (`jix flake update -i` / `--interactive`)** (`crates/jix-cli/src/flake_update.rs`, `crates/jix-cli/src/tui_explore.rs`):
  - Fetches latest upstream revisions, age deltas, and commit summaries in parallel without touching `flake.lock`, then opens an interactive TUI checklist (`Space` toggle, `a` all outdated, `n` clear, `Enter` apply — composable with `--why-changed`).
- **Dependency & NixOS Module Import Graphs (`jix graph [target]`)** (`crates/jix-cli/src/graph_cmd.rs`):
  - Renders build-time `.drv` DAGs, runtime store reference closures (`--runtime`), or NixOS/Darwin/Home-Manager module declarations (`--modules`) in Unicode `tree`, `mermaid` (`flowchart LR`), Graphviz `dot`, or `json`, with `--depth` and `--focus <substr>` path filtering.
- **Upgraded Realistic PGO Training Workload** (`scripts/pgo-train.nix`, `.github/workflows/release.yml`, `flake.nix`):
  - Consolidated `release.yml` and `flake.nix` onto a shared pure-Nix PGO training suite exercising 6-layer `extend` overlays, 300-module `mkIf`/`mkMerge`/`mkDefault`/`mkForce` evaluation, `genericClosure` DAG traversal, 40-deep `builtins.derivation` hashing + string context propagation, `with`/`tryEval`/`unsafeGetAttrPos`/`__curPos`, and `jix lint`.

### Fixed

- **`inherit (__curPos) file;` Compilation & L1.5 Codec Bump (`v6`)** (`crates/jix-ir/src/compiler.rs`, `crates/jix-ir/src/codec.rs`):
  - Fixed `compile_lazy` emitting `Op::LoadGlobal("__curPos")` instead of `Op::LoadCurPos` for `inherit (__curPos) ...;`, `{ pos = __curPos; }`, and `[ __curPos ]` (unblocking `jix flake check --no-build` on NixOS ZFS configurations such as `nixos/modules/tasks/filesystems/zfs.nix:716`).
  - Bumped `BYTECODE_CODEC_VERSION` (`5 → 6`) so previously cached L1.5 bytecode automatically recompiles cleanly.

## [0.2.7] - 2026-12-09

### Added

- **Native Live Progress, Batched HTTP/2 `HEAD` Checks & Machine-Readable Output for `jix push`** (`crates/jix-cli/src/push.rs`, `crates/jix-cli/src/main.rs`):
  - Added `--progress=auto|tty|plain|json|none` and `-j`/`--jobs <N>` (up to 32 workers) on `jix push` and `jix flake archive`: live ANSI TTY progress bar on `stderr` showing checked/total, uploaded/cached counts, MB & MB/s throughput, elapsed time, and active largest upload; periodic zero-ANSI CI lines in `plain` mode; and structured NDJSON events (`closure_resolved`, `path_cached`, `path_uploading`, `path_uploaded`, `path_failed`, `summary`) in `json` mode across `s3://`, `file://`, `cachix://`, and `ssh-ng://`/`unix://`.
  - Added `--json` and `--no-truncate` to `jix push` (never truncating `--dry-run` path lists) and throughput (`MB/s` / `avg_mb_per_sec`) to final summaries.
  - Batched S3/R2 `HEAD` existence checks (`curl --next`, 16 keys per reused TCP/TLS/HTTP2 connection) and deferred `wopQueryPathInfo` lazily to missing paths only, dramatically speeding up incremental pushes.
- **Local `file://` Binary Cache URI Support in `jix push`** (`crates/jix-cli/src/push.rs`):
  - Supports `file:///path/to/cache[?compression=zstd|xz|none&secret-key=/path/to/key]` with parallel atomic writes (NAR committed before `.narinfo`), `nix-cache-info`, pure-Rust Ed25519 signing, dry-run, and live progress.
- **Secret Hygiene & Env Signing Config for `jix push`** (`crates/jix-cli/src/push.rs`):
  - Added `JIX_PUSH_SECRET_KEY_FILE` env var fallback (`--secret-key-file` > `JIX_PUSH_SECRET_KEY_FILE` > URI `?secret-key=`).
  - Redacted sensitive URI query parameters (`secret-key`, `token`, `aws-secret-access-key`, `password`, `auth`) as `***` in printed summaries, dry-run output, JSON, and progress logs.
- **Portable Shareable L1.5 Bytecode Cache (`jix cache info|export|import|gc` & Remote Read-Through)** (`crates/jix-cache/src/lib.rs`, `crates/jix-ir/src/codec.rs`, `crates/jix-vm/src/config.rs`, `crates/jix-vm/src/vm.rs`, `crates/jix-cli/src/main.rs`):
  - Exposed `BYTECODE_CODEC_VERSION` (`v5`); immutable `/nix/store/` L1.5 entries remain keyed strictly on store path + codec version (immune to `jix` patch releases and local repo edits).
  - Added `jix cache info`, `jix cache export <bundle.jixl15.gz> [--filter <substr> | --flake <ref> --input <name>]`, `jix cache import <path-or-https-url>` (auto-gzip export, auto-gzip/zstd/raw import, safe codec-version guard), and `jix cache gc` / `prune` (prunes dead GC'd `/nix/store/` roots + stale L2 files and compacts `eval.redb`).
  - Added `l15-cache-url` (`jix.conf` / `--option l15-cache-url`) and `JIX_L15_CACHE_URL` env var with lockfile-serialized one-shot CI bootstrap (`tla/L15CacheBootstrap.tla`), and shared lock-free `Arc<EvalCache>` across parallel `rayon` workers in `jix flake check` and `jix eval-jobs`.
- **Full-Schema Parallel `jix flake check --no-build` & `jix flake archive --to <URI>`** (`crates/jix-cli/src/ci_jobs.rs`, `crates/jix-cli/src/flake_archive.rs`, `crates/jix-vm/src/flake.rs`):
  - Upgraded `jix flake check` to validate full upstream flake output schemas in parallel (`checks.<sys>.*`, `packages.<sys>.*`, `devShells.<sys>.*`, `apps.<sys>.*`, `formatter.<sys>`, `overlays.*`, `nixosModules`/`homeManagerModules`/`darwinModules`/`flakeModules`, `templates.*`, `nixosConfigurations.*`) with `--all-systems`, `--checks-only`, `--only <sections>`, `-k`/`--keep-going`, `--json`, streaming live TTY/CI progress, and shared-flake per-worker VMs (evaluating the root flake ONCE per worker instead of per output!).
  - Added `jix flake archive [flake_ref] [--to s3://...|file://...|cachix://...|ssh-ng://...] [--json] [--dry-run] [--progress ...] [-j N]` archiving Git-tracked flake roots + all transitive locked inputs via `jix push`'s uploader & signing pipeline.
- **Zero-Dependency Pure-Rust `.tar.zst` / `.tar.gz` / `.tar` Unpacking in `JIX_NO_NIX=1`** (`crates/jix-vm/src/flake.rs`):
  - Added pure-Rust `tar` + `flate2` (`rust_backend`) + `ruzstd` archive extraction (magic-byte detected, preserving executable bits & symlinks, safe against read-only dir modes) so `jix-static` unpacks `nixexprs.tar.zst` and GitHub/GitLab `.tar.gz` archives in minimal containers with zero `tar` or `zstd` binaries on `PATH`.
- **Upgraded Interactive `jix gc --tui` (`--no-gc` / Unlink-Only, Filter/Search, `AGE`, Project Grouping)** (`crates/jix-cli/src/tui_explore.rs`, `crates/jix-cli/src/gc_cmd.rs`, `crates/jix-cli/src/main.rs`):
  - Added `u` (unlink marked GC root symlinks **without** running store GC) alongside `d` (unlink + GC), plus `--no-gc` / `--unlink-only` CLI flags on `jix gc`.
  - Added `f` filter cycling (`all` → `projects` → `stale/broken`), `/` live text search (`Enter` applies, `Esc` clears), an `AGE` column (`42d`), and `p` project directory grouping (collapsing multiple `.direnv/jix-gcroots/*` and `result*` symlinks per repo into a single row with combined reclaimable bytes).
- **Searchable VitePress Documentation Site** (`docs/`, `.github/workflows/docs.yml`):
  - Added a VitePress docs site with local full-text search, dedicated guides (Getting Started, `direnv` & Shells, Eval/Daemon/Caches, Builds & Push, Flakes & CI, System/Store/GC TUI, Comma & Search, Debugging & LSP, Configuration & Modules, Architecture, Benchmarks, TLA+ Verification), and GitHub Pages auto-deploy workflow.
- **Formal TLA+ Verification (`everystate`)** (`tla/L15CacheBootstrap.tla`, `tla/PushProgress.tla`):
  - Exhaustively model-checked concurrent `JIX_L15_CACHE_URL` lockfile bootstrap (`SingleWriterImport`, `MarkerImpliesValidDb`, `NoCorruptDb`, `LockReleasedAtEnd`) and `PushProgressTracker` RAII `ActiveUploadGuard` error teardown (`ActiveClearedOnExit`, `AccountingSound`, `CleanAfterFinish`), fixing both concurrent bootstrap write races and active-upload leaks on worker errors.

## [0.2.6] - 2026-12-09

### Fixed

- **Cloudflare R2 / S3 HTTP 400 on Multi-MB `jix push` Uploads** (`crates/jix-cli/src/push.rs`):
  - Replaced `curl -T - -H "Content-Length: <len>"` in `s3_put_object` (which caused `curl` to send both `Transfer-Encoding: chunked` and `Content-Length` simultaneously, triggering immediate HTTP 400 rejections and `EPIPE` from Cloudflare R2) with an RAII `TempUploadFile` + `--upload-file <path>` so `curl` stats the file and sends a single native `Content-Length` header with zero chunked framing and zero stdin pipe races (also applied to `cachix_upload_artifact` via `--data-binary @<path>`).
  - Replaced `-o /dev/null` with `-w "\n%{http_code}"` so non-2xx S3/R2/Cachix XML/JSON error bodies are surfaced cleanly in diagnostics, and stopped retrying fatal 4xx responses (`400`/`401`/`403`/`404`).
  - Added local-TCP integration tests verifying exact wire `Content-Length` (no `Transfer-Encoding` or `Expect`) for 256 KiB and 0-byte uploads and immediate HTTP 400 XML body surfacing.

## [0.2.5] - 2026-12-09

### Added

- **Formal TLA+ Verification Suite (`everystate`)** (`tla/BinaryCachePush.tla`, `tla/FlakeSourceCache.tla`, `tla/DaemonSession.tla`, `tla/BuildProgress.tla`):
  - Exhaustively model-checked 4 new specs (plus broken-mutation `.cfg`s confirming counterexamples) covering concurrent S3/R2 binary cache pushes + bounded OS pipes, concurrent Nix-less `flake-sources` atomic commits + L2 eviction, resident `jix daemon` request isolation, and `BuildProgressRenderer` failure/error state transitions.

### Fixed

- **`jix push` Hang on Large S3/R2/Cachix Closures & Streaming Hardening** (`crates/jix-cli/src/push.rs`, `crates/jix-cli/src/lsp.rs`):
  - Fixed a deterministic OS pipe buffer deadlock in `compress_nar_bytes`, `s3_put_object`, `cachix_*`, and external LSP formatting where writing >64 KiB to `zstd` / `curl` `stdin` before draining `stdout`/`stderr` blocked indefinitely on large derivations (e.g. Python closures, `hermes-agent`, `jet-terminal`); stdin is now written concurrently via `std::thread::scope` (`pipe_stdin_and_wait`).
  - Switched `s3_put_object` to streaming `curl -T -` with explicit `Content-Length` and disabled `Expect: 100-continue` (eliminating double-buffering inside `curl` and R2 `100-continue` stalls), added connect/low-speed stall timeouts (`--connect-timeout 15`, `--speed-time 60 --speed-limit 1024`, `--max-time 30` on HEAD), added 3-attempt exponential backoff retries on transient HTTP `408`/`429`/`5xx` and network errors with fresh SigV4 timestamps, and capped per-worker `zstd` threads to `-T2`.
- **Resident `jix daemon` Isolation & `DevEnv --impure` Propagation** (`crates/jix-vm/src/vm.rs`, `crates/jix-vm/src/flake.rs`, `crates/jix-cli/src/eval_daemon.rs` — discovered via `tla/DaemonSession.tla`):
  - Snapshotted `base_config` and `base_nix_path` at `Vm::new()` and restored both (plus cleared per-request `pending_drvs` / `pending_store_paths` / `pending_text_files`) inside `Vm::reset_for_next_request` so `-I` and `--option` overrides never leak across daemon requests.
  - Bypassed `vm.flake_cache` reads/writes whenever `flake_input_overrides` (`--override-input`) is non-empty so overridden flakes never poison subsequent clean requests.
  - Applied `vm.allow_impure = impure` in `DaemonRequest::DevEnv` (previously only hashed into the cache key).
- **Accurate Failed-Build Progress & Clean Error Teardown** (`crates/jix-vm/src/daemon.rs` — discovered via `tla/BuildProgress.tla`):
  - Tracked failed builds/fetches in `BuildProgressRenderer::on_stop_activity` so builds failing under `--keep-going` render `✗ failed <pkg>` instead of incrementing `built_count` / printing `✓ built`, subtracted failed counts from remaining (`left`) totals, guarded against duplicate activity IDs, and cleared `active` + `file_transfers` in `on_finish`.

## [0.2.4] - 2026-12-08

### Added

- **Lazy `flake.lock` Inputs & Direct Cold-CI Fetching** (`crates/jix-vm/src/flake.rs`, `crates/jix-vm/src/builtins.rs`, `crates/jix-vm/src/exec_builtin.rs`, `crates/jix-vm/src/vm.rs`):
  - Locked `flake.lock` inputs (both root and transitive sub-flake inputs) are now wrapped in lazy thunks (`BuiltinId::LazyFlakeInput`), matching upstream Nix so unused inputs (e.g. `home-manager`, `nixos-hardware`, `nix-darwin`, or secondary `nixpkgs` pins) are never fetched or evaluated.
  - Added Tier 0 (`/nix/store/<hash>-<name>`) and Tier 1 (`<cache_dir>/flake-sources/<hash>-<name>`) zero-subprocess fast paths plus direct `curl` + SHA-256 verification to `builtins.fetchurl`, eliminating redundant `nix-prefetch-url` subprocesses on both warm and cold stores.
  - Preferred direct `curl` + `tar` + NAR-verified fetching into `<cache_dir>/flake-sources/` before falling back to `nix flake prefetch` / `nix-prefetch-url`, cutting cold Linux/macOS CI startup overhead and caching fetched inputs automatically inside `~/.cache/jix/flake-sources/`.

### Fixed

- **Upload Flat `builtins.path { recursive = false; ... }` & `builtins.fetchurl` Paths to `nix-daemon`** (`crates/jix-vm/src/daemon.rs`, `crates/jix-vm/src/exec_builtin.rs`):
  - Registered flat-hashed `builtins.path { recursive = false; }` (and direct `builtins.fetchurl`) store paths in `pending_store_paths` (`recursive: false`) and updated `NixDaemonClient::add_path_to_store` (`wopAddToStore (7)`) to stream raw flat file bytes with `"fixed:sha256"` (and canonical NAR streams with `"fixed:r:sha256"` for recursive paths), fixing `jix build` / `jix run` on cold `/nix/store` for derivations referencing flat patch files (e.g. `nix2container` / `foundry`).
  - Also taught `ensure_pending_ref` to upload missing `virtual_store_mounts` inputs during `jix build` / `jix run` / `--dry-run`.
- **Accurate Non-Overlapping `drv` & `fetch` Stats (`--stats`)** (`crates/jix-vm/src/vm.rs`, `crates/jix-vm/src/exec_builtin.rs`, `crates/jix-cli/src/main.rs`):
  - Stopped double-counting nested recursive `derivationStrict` calls in `profile.drv_ns` (`drv_depth` guard) and added dedicated `fetch=<ms>(<count>)` reporting so `--stats` clearly separates derivation evaluation time from network/prefetch wait.

## [0.2.3] - 2026-12-08

### Added

- **Nix-less Locked-Flake Pure Evaluation** (`crates/jix-vm/src/flake.rs`, `crates/jix-vm/src/vm.rs`, `crates/jix-vm/src/exec_builtin.rs`, `crates/jix-cache/src/lib.rs`, `crates/jix-vm/src/config.rs`):
  - Evaluates locked flakes (`flake.lock`) and `builtins.fetchTarball` on bare Linux/macOS CI runners with **zero Nix installation** (no `nix` binary, no `/nix/store`, no `nix-daemon`, or explicitly forced via `JIX_NO_NIX=1`).
  - Fetches locked `github`, `gitlab`, `sourcehut`, `tarball`, and `git` inputs via `curl` + `tar`/`unzip` (or shallow `git`), honoring `nix.conf` `access-tokens` / `GITHUB_TOKEN` / `GITLAB_TOKEN`, cryptographically verifies the unpacked tree's SHA-256 NAR hash against `flake.lock`'s `locked.narHash`, and stores sources atomically under `<cache_dir>/flake-sources/<hash>-source`.
  - Registers virtual `/nix/store/<hash>-source` mounts in `Vm` so logical store paths, relative imports, `builtins.readDir`, `builtins.filterSource`, `builtins.unsafeGetAttrPos`, L1.5 bytecode/`readDir` caches, L2 validation, and every `.drv` hash remain **100% bit-for-bit identical** to native Nix.
- **Static `musl` Linux Release Binaries & `static.g7c.us` R2 Publishing** (`.github/workflows/release.yml`):
  - Builds PGO-optimized, fully statically linked (`+crt-static`, `mimalloc`, `--features jit`) Linux release binaries for `x86_64-unknown-linux-musl` and `aarch64-unknown-linux-musl` (verified with zero dynamic library dependencies) alongside `aarch64-apple-darwin`.
  - Publishes raw binaries (`jix/<version>/bin/{x86_64-linux,aarch64-linux,aarch64-darwin}/jix` + `.sha256`) and atomic `jix/latest` pointer to Cloudflare R2 (`static.g7c.us`) when R2 secrets are configured.
- **Drop-In Nix CLI Flags (`jix eval` & `jix build`)** (`crates/jix-cli/src/main.rs`, `crates/jix-vm/src/daemon.rs`, `crates/jix-vm/src/config.rs`):
  - `jix eval --apply <EXPR>`: evaluates a Nix function expression and applies it to the evaluated value (included in L2 cache keys).
  - Global `--no-write-lock-file`: accepted across `eval`, `build`, `develop`, `print-dev-env`, and `flake` subcommands for seamless drop-in compatibility with existing Nix scripts.
  - `jix build -k` / `--keep-going`: forwards `keepGoing = true` to `nix-daemon` via `wopSetOptions (19)`.
  - `jix build --dry-run`: implements native `wopQueryMissing (40)` and reports derivations to build and paths/sizes to fetch without building or writing `./result`.
  - `jix build -L` / `--print-build-logs`: streams full `pkg> <line>` build logs to stderr alongside the live progress dashboard (`verboseBuild = 1`).

### Fixed

- **`builtins.fetchGit` String Context Parity** (`crates/jix-vm/src/exec_builtin.rs`):
  - Attached `ContextElement::Plain` to `outPath` returned by `builtins.fetchGit` (matching `builtins.fetchTree` and upstream Nix), restoring 100% byte-for-byte `.drv` hash parity on `uv2nix` git-dependency derivations (e.g. `semble`).
- **`builtins.unsafeGetAttrPos` on `builtins.listToAttrs`** (`crates/jix-vm/src/vm.rs`, `crates/jix-vm/src/exec_builtin.rs`):
  - Preserves each element's `value` source position on attrsets constructed via `builtins.listToAttrs` (`lib.mapAttrs'`, `lib.genAttrs`, etc.) using zero-alloc uniform provenance for homogeneous lists and a compact side table for mixed-origin lists, matching upstream Nix on `overlayDelta` / `overlay-diff`.
- **Version-Scoped L2 Eval Cache & `--option enable-cache` Respect** (`crates/jix-cache/src/lib.rs`, `crates/jix-cli/src/main.rs`):
  - Scoped `EvalCache::make_key` with `CARGO_PKG_VERSION` so upgrading `jix` automatically invalidates stale L2 entries from older evaluator versions, and applied `--option` overrides before checking `cfg.enable_cache` in `jix eval`.

## [0.2.2] - 2026-12-08

### Added

- **One-Command DevShell Closure Caching (`jix build --dev` & `jix push --dev`)** (`crates/jix-cli/src/devenv.rs`, `crates/jix-cli/src/main.rs`, `crates/jix-cli/src/push.rs`):
  - `jix build --dev [target]` realizes the full devShell closure (`buildInputs`, `nativeBuildInputs`, `paths`, `packages`, `inputsFrom`, `propagatedBuildInputs`, plus `shellHook` & env-var refs like `_UV_SITE` and `busybox`) and registers a `<1 ms` closure manifest in `/nix/store/<hash>-jix-dev-env-<name>` via `wopAddTextToStore`, symlinked to `./result` — working identically for `default.nix` (`buildEnv`), `shell.nix` (`mkShell`), and flakes (`devShells.<sys>.default`) with zero build time and zero symlink collisions.
  - `jix push --dev [target]` realizes and pushes the entire devShell runtime closure straight to S3, Cloudflare R2, Cachix, or `ssh-ng://` in one command.
  - `jix push` now accepts multiple targets including `./result*` symlinks and `/nix/store/...` paths directly (zero Nix evaluation needed), and falls back to `$JIX_PUSH_URI` / `$POG_URI` when `--to` is omitted.
- **Full Nix `s3://` URI & R2/S3 Credentials Parity (`jix push`)** (`crates/jix-cli/src/push.rs`):
  - Parses all upstream Nix / `nixcache` (`POG_URI`) query parameters on `s3://` URIs: `region`, `endpoint` (including bare hosts with default `https://` or `?scheme=`), `profile`, `secret-key` (percent-decoded), and `compression` (`zstd`, `xz`, `none`).
  - Resolves AWS & Cloudflare R2 credentials from both environment variables (`AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN` / `aws-vault`) and `$AWS_SHARED_CREDENTIALS_FILE` / `~/.aws/credentials` (respecting `?profile=` and `AWS_PROFILE`), plus `$AWS_CONFIG_FILE` / `~/.aws/config` region fallback.
- **Classic `jix build -f <file> <attr...>` & List/Attrset Targets** (`crates/jix-cli/src/main.rs`):
  - Supports `jix build -f . buildInputs`, `jix build -f default.nix scripts`, and `jix push -f . ...`, automatically unpacking lists and attrsets of derivations into one unified parallel build/push batch.

### Fixed

- **Live `jix build` Progress Totals, Remaining Count & Phase Badges** (`crates/jix-vm/src/daemon.rs`):
  - Wired `nix-daemon` `actBuilds` (`104`), `actCopyPaths` (`103`), `actRealise` (`102`), `resProgress` (`105`), `resSetExpected` (`106`), and `actFileTransfer` (`101`) into `BuildProgressRenderer`, displaying `✓ built done/total · ↓ fetched done/total (MiB) · N left` (and `[done/total, N left]` in plain non-TTY mode) while smoothing out CppNix's transient `+1` spike on build completion.
  - Fixed `RES_SET_PHASE` ID (`104`, was mistakenly checked as `106`), restoring live `[configurePhase]` / `[buildPhase]` / `[installPhase]` badges on active builds.
  - Deduplicated nested `actCopyPath` (`100`) rows under active `actSubstitute` (`108`) activities and bumped `wopSetOptions` verbosity to `lvlInfo` (`3`).
- **Strict DevShell Error Propagation & Rich Diagnostics** (`crates/jix-cli/src/devenv.rs`, `crates/jix-cli/src/diagnostics.rs`, `crates/jix-cli/src/main.rs`):
  - Stopped silently swallowing evaluation errors inside `buildInputs`, `paths`, `drvAttrs`, `inputsFrom`, `shellHook`, `env`, or `val.drvPath` during `jix print-dev-env` / `jix develop`; errors now fail immediately with `file:line` + stack frames (`diagnostics::format_eval_error`), never cache a partial env, and let `use_nix` / `use_flake` fall back cleanly.
  - Prevented flake `devShells.<sys>.default` evaluation errors from being masked by fallback `attribute 'packages' missing` errors, made `jixd` fast-fail on dev-env errors, added `drvAttrs.chosenOutputs` support, and bumped `DEVENV_CACHE_KEY_PREFIX` to `jix-env:v3:`.

## [0.2.1] - 2026-12-08

### Added

- **Native `,` / `jix-comma` Powered by `nix-index-database` & Custom Flakes** (`crates/jix-cli/src/which_cmd.rs`, `crates/jix-vm/src/daemon.rs`, `crates/jix-vm/src/config.rs`):
  - Pure-Rust `NIXI` v1 `frcode` parser downloading `index-<system>-small` (~1.8 MB) from `nix-community/nix-index-database` plus indexing `packages.<system>` from `comma-flake` (default `github:jpetrucciani/nix`, overridable via `comma-flake = ...` in `jix.conf`, `JIX_COMMA_FLAKE`, or `--flake`) into a compiled `<cache_dir>/comma-index.redb` B-tree (~56k+ commands, `<1 ms` lookups).
  - Native `NixDaemonClient::ensure_path` (`wopEnsurePath`, opcode 10) for **zero-eval direct binary-cache substitution** of exact store paths recorded in `nix-index-database` / `comma-flake` (skip with `--pinned`).
  - Built-in zero-dependency raw-TTY interactive package chooser (`-c`/`--choose`, `#![forbid(unsafe_code)]`) with sticky remembered choices per command in `comma_choices_v1`.
  - BusyBox `argv[0]` dispatch for `jix-comma` / `,` with full `comma` CLI parity (`-u`/`--update`, `-c`/`--choose`, `-p`/`--package`, `-e`/`--empty`, `--flake`, `--pinned`, `--no-substitute`), plus `jix which -u <cmd>` and local meta-env store filtering (`home-manager-path`, `system-path`, `profile`).
- **Collision-Free Packaging & Opt-In `,` Module Option** (`flake.nix`, `.github/workflows/release.yml`, `nix/nixos-module.nix`, `nix/hm-module.nix`):
  - Bundled `$out/bin/jix-comma -> jix` alongside `jix-lsp` (zero collision with upstream `comma`).
  - Added opt-in `programs.jix.comma.enable` (default `false`, installs `bin/, -> jix`) and `programs.jix.comma.flake` to both NixOS and Home-Manager modules.

### Fixed

- **`jix-lsp` Sub-Syntax Highlighting in `'' ... ''` Indented Strings** (`crates/jix-cli/src/lsp.rs`):
  - Stopped emitting `"string"` semantic tokens over the literal body of Nix `'' ... ''` indented strings so Zed (`tree-sitter-nix` `injections.scm`) and VS Code TextMate sub-language injections (bash, yaml, python, json, etc.) are never clobbered, while continuing to highlight Nix expressions inside `${ ... }` interpolations.
- **Multi-Target `jix build` Summary** (`crates/jix-cli/src/main.rs`):
  - Prints a clear multi-target summary line showing both realized and already-cached store targets (e.g. `✓ 9 targets ready (1 realized, 8 already in /nix/store) → result..result-8`).

## [0.2.0] - 2026-12-08

### Added

- **Native Parallel `jix flake lock` & `jix flake update`** (`crates/jix-cli/src/flake_update.rs`):
  - Resolves GitHub, GitLab, SourceHut, and tarball inputs in parallel via `rayon` + `curl`, computes SHA-256 NAR hashes in pure Rust (`jix_vm::nar`), registers sources directly into `/nix/store` via `NixDaemonClient::add_path_to_store`, writes canonical `flake.lock` v7 JSON, and prints a clean rev/age diff table (`--dry-run`, `--why-changed`, zero `nix` subprocess calls on the common path).
- **Native Daemon Garbage Collection (`wopCollectGarbage`)**:
  - Implemented Nix worker protocol opcode `20` (`wopCollectGarbage` + `GcAction`) directly in `NixDaemonClient` (`crates/jix-vm/src/daemon.rs`), powering `jix gc` dead-path collection natively with graceful `nix-store --gc` fallback.
- **Multi-Host Fleet Deployment (`jix deploy`)** (`crates/jix-cli/src/deploy.rs`):
  - Evaluates all target NixOS & `nix-darwin` hosts (`nixosConfigurations.*` / `darwinConfigurations.*`) in a **single shared VM** (loading `nixpkgs` once!), renders a unified fleet `diff-closures` matrix, pushes missing runtime closures over parallel `ssh-ng://`, and activates hosts with `--health-cmd` verification, automatic `--rollback-on-fail`, `--parallel`, and `--dry-run` / `--plan`.
- **Interactive Generation Browser (`jix generations`)** (`crates/jix-cli/src/generations.rs`):
  - `jix generations [list|diff|rollback]` parses `/nix/var/nix/profiles/system-*-link` (and custom `--profile` paths), shows creation timestamps, kernel/NixOS versions, and closure deltas between any two generations via native `diff-closures`, and switches/rolls back cleanly (`--dry-run` supported).
- **Instant Binary Lookup & Runner (`jix which` & `jix ,` / `jix comma`)** (`crates/jix-cli/src/which_cmd.rs`):
  - `comma` / `nix-index`-style command lookup backed by a persistent cached `bin/` index (~2.9 ms warm hits), finding which package provides a binary (`jix which jq`) or executing it on the fly without installing (`jix , jq --version`).
- **`jix-lsp` v0.2.0 IDE Superpowers** (`crates/jix-cli/src/lsp.rs`):
  - **Live `jpetrucciani/hex` Kubernetes YAML Hover Preview**: Hovering `(g.http.build { ... })`, `(e.envoy_proxy.build { ... })`, `(hex.toYAMLDoc { ... })`, or local `hex` wrappers evaluates the call via the cached warm `jixd` session and renders readable YAML manifests directly inside the hover popup!
  - **Semantic Syntax Highlighting (`textDocument/semanticTokens/full`)**: Full AST-driven semantic token classification for parameters, local bindings, attrset keys, builtins, paths, strings, and operators.
  - **Workspace-Wide Cross-File `references` & `rename`**: Follows `import ./foo.nix` edges across workspace `.nix` files so find-references and rename span imported modules cleanly.
- **Pure-Rust Zero-Dep RFC 8032 Ed25519 `.narinfo` Signing** (`crates/jix-cli/src/ed25519.rs`, `push.rs`):
  - Constant-time pure-Rust RFC 8032 Ed25519 signing using existing `sha2::Sha512` (verified bit-for-bit against RFC 8032 test vectors 1–3 and upstream `nix store sign`), eliminating the `nix` subprocess from `jix push --secret-key-file`.
- **Profile-Guided Optimization (PGO) Packaging & CI** (`flake.nix`, `.github/workflows/release.yml`):
  - Added `packages.<system>.jix-pgo` (and `overlays.default.jix-pgo`) 4-stage sandboxed PGO build in `flake.nix`, plus automated LLVM PGO generate/train/merge/use builds across all 3 release targets (`x86_64-linux`, `aarch64-linux`, `aarch64-darwin`) in GitHub Releases.

### Performance

- **13 Data-Driven Bytecode Superinstructions (`jix-ir` + `jix-vm`, `codec` v5)**:
  - Added `CallBuiltin1`/`2`/`3` (with O(1) `BUILTIN_LUT` dispatch), `MakeThunk12`/`InitThunk12`/`MakeClosure12`, `MakeThunkCaptures`/`InitThunkCaptures`/`MakeClosureCaptures`, `LoadUpvalueAttrSelect`, `AttrSelectForce`, `HasAttr`, and `AllocThunks` — preserving `size_of::<Op>() == 16` while shrinking `Vm::exec_loop` codegen by **`-9.8%`** (`39.3 KiB → 35.5 KiB`).
  - Added lock-free `Op::MatchFormals` and superinstruction execution in `ParWorker` (`crates/jix-vm/src/parallel.rs`).
  - Cut `PartialBuiltin` allocations by **`-43.78%`** (`1.58M → 887k`) and thunks by **`-196k`** on full NixOS `voyager` eval.
  - Interleaved A/B speedups vs `v0.1.4` (`--release --features jit`, 100% bit-for-bit hash parity): **`cfg#ALL 104 pog scripts` `-9.35%`**, **`cfg#hello.outPath` `-4.07%`**, and full NixOS **`voyager` (`18,443` drvs) `-2.43%` cold / `-1.88%` L1.5 warm**.

### Fixed

- **Next-Level Dev-Env & Shell Parity (`jix print-dev-env`, `jix develop`, `use jix`)**:
  - Parsed `__structuredAttrs = true` (`__json`) in `devenv.rs` so custom env vars (`NIXUP`, `uvEnvVars`, etc.) and `shellHook` on `pkgs.buildEnv.overrideAttrs` are properly exported.
  - Realized & GC-rooted string-context and `/nix/store/` dependencies referenced in `shellHook` and exported env vars (e.g. `${pkgs.busybox}/bin/tr` in `exportFilterPath` or `${_UV_SITE}`) without polluting `$PATH`, and switched missing-input realization to a **single parallel batch `WOP_BUILD_PATHS`** call with proper error propagation (no more silent `0 store paths`).
  - Auto-emitted `watch_file` for every transitive local file recorded by `TracedVfs`, preserved exact user-declared `PATH` ordering (instead of store-hash alphabetical order), discovered multi-output `meta.outputsToInstall` / sibling `bin` outputs, populated `CMAKE_PREFIX_PATH` / `XDG_DATA_DIRS` / `ACLOCAL_PATH` / `MANPATH` / `GI_TYPELIB_PATH` / `NIX_CC` / `CC` / `CXX` / `JAVA_HOME` / macOS `SDKROOT` + safe `setup-hook` exports, and included CLI overrides/`NIX_PATH` in the versioned `jix-env:v2:` L2 cache key.
  - Upgraded `jix develop` to execute `shellHook` and export all dev-env variables before `exec`ing `$SHELL` (`fish`/`zsh`/`bash`) or `-c`, added `-p`/`--packages`, `-i`/`--ignore-environment`, `-k`/`--keep`, `-u`/`--unset`, `jix print-dev-env --json`, and full flag forwarding (`use nix -p ...`, `use flake --impure`) in `direnv-rc`.
- **GitHub Actions macOS Runner**: Updated `.github/workflows/{ci,release}.yml` from retired `macos-14` to `macos-latest`.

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
