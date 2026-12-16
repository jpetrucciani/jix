# Evaluation, Daemon & Caches

`jix` layers four caching tiers on top of a fast register bytecode VM so both cold evaluations and repeated daily/CI invocations finish quickly.

## `jix eval`

`jix eval` supports standard flake installables, files, and inline expressions:

```bash
# Flake attribute
jix eval --raw .#packages.x86_64-linux.default.outPath

# Inline expression
jix eval --json -E 'builtins.map (x: x * x) [1 2 3 4]'

# File + attribute + function transform
jix eval -f default.nix --apply builtins.attrNames --json

# Pass arguments and impure environment
jix eval --impure --argstr system x86_64-linux -f ./expr.nix
```

### Common `eval` flags

| Flag                              | Description                                                      |
| --------------------------------- | ---------------------------------------------------------------- |
| `--raw`                           | Print string output without Nix quoting                          |
| `--json`                          | Serialize output as JSON (implies strict evaluation)             |
| `--strict`                        | Recursively force all thunks in the result                       |
| `--impure`                        | Allow impure builtins (`currentTime`, `getEnv`, `currentSystem`) |
| `--apply EXPR`                    | Apply a Nix function to the evaluated value before printing      |
| `-E` / `--expr EXPR`              | Evaluate an inline Nix expression                                |
| `-f` / `--file PATH`              | Evaluate a Nix file                                              |
| `--arg NAME EXPR`                 | Pass an evaluated Nix argument to a top-level function           |
| `--argstr NAME VAL`               | Pass a string argument to a top-level function                   |
| `--override-input IN REF`         | Temporarily override a flake input                               |
| `--no-write-lock-file`            | Do not modify `flake.lock`                                       |
| `--cache`                         | Enable the zero-write L2 evaluation result cache                 |
| `--daemon`                        | Route evaluation through resident `jixd` (auto-spawns if needed) |
| `--profile` / `--flamegraph FILE` | Profile evaluation or emit `.folded` / Speedscope `.json`        |
| `--debugger`                      | Drop into interactive frame debugger on runtime error            |
| `--stats`                         | Print phase timing & cache hit/miss breakdown to `stderr`        |
| `--show-trace`                    | Show full unfiltered evaluation stack trace                      |

## Three-Tier Caching Architecture

### L1.5 — Persistent Bytecode & `readDir` Cache (`eval.redb`)

- Stored in `<cache_dir>/eval.redb` (defaults to `~/.cache/jix/eval.redb`).
- Immutable `/nix/store/` entries are keyed strictly by **store path + bytecode codec version** (`v9`), so editing local repo files never invalidates cached `nixpkgs` bytecode.
- **Parallel & smart-sized (`v0.5.0`)**: `ParWorker` threads read and populate L1.5 concurrently (90–98% hit rate across NixOS & heavy `buildEnv` evals). Files smaller than **2 KB** skip L1.5 serialization since parallel parse+compile is faster than a `redb` lookup and avoids DB bloat.
- **Standalone warm attach**: enabled by default (`l15-cache = true`), and `jix eval` automatically attaches an existing `eval.redb` even without `--cache`.
- **Bounded size & store-root LRU auto-GC**: defaults to **512 MiB** (`l15-max-size-mb` in `jix.conf` / `--option`). When `eval.redb` exceeds the cap during a commit, `jix` automatically prunes dead `/nix/store/` roots, stale IR codec blobs, and oldest-used store roots (tracked in `root_lru_l15_v1` with zero overhead on warm reads) down to 70% of the cap.

### L2 — Zero-Write Result Cache (`--cache`)

- Tracks every file read during evaluation using a formally verified `HashAtRead` VFS tracer (`tla/EvalCache.tla`).
- Cache hits perform **zero disk writes, zero `fsync`s, and zero exclusive locks**, making parallel invocations safe and immune to disk I/O contention.
- Validates that all referenced `/nix/store/` outputs still exist before returning a cached dev-env or derivation result.
- Enable per-command with `--cache` or globally via `cache = true` in `jix.conf`.

### Resident Warm Daemon (`jix daemon` / `jixd`)

Even a brand-new, never-seen expression against `nixpkgs` normally pays an ~800–1,500 ms `nixpkgs` bootstrap tax on each process start. `jixd` keeps immutable `/nix/store/` imports, evaluated flakes, NAR hashes, and compiled bytecode warm in RAM across invocations — and uses VFS stat fingerprinting to **also keep local workspace flakes hot in RAM** whenever zero tracked local files changed, invalidating automatically on the next edit, file creation, or option change.

```bash
# Start manually (optional — `--daemon` auto-spawns on demand)
jix daemon start --prewarm

# Pre-warm a specific flake or NixOS option tree on startup so even the first query is instant
jix daemon start --prewarm-flake .#nixosConfigurations.voyager.options

# Run an uncached expression or option lookup against warm RAM state (~5–30 ms)
jix eval --daemon --stats -E '(builtins.getFlake ".").legacyPackages.x86_64-linux.hello.outPath'
jix options --daemon services.caddy

# Inspect memory/cache stats or stop
jix daemon status
jix daemon stop
```

Set `use-daemon = true` in `~/.config/jix/jix.conf` to use `jixd` automatically. Session isolation across requests (`-I`, `--option`, `--override-input`, `--impure`) is formally verified in `tla/DaemonSession.tla`.

## Shareable L1.5 Cache Bundles (`jix cache`)

You can export the immutable `/nix/store/` entries from your local L1.5 cache into a compact portable `.jixl15.gz` bundle and share it across CI runners or machines:

```bash
# Inspect local L1.5 & L2 cache stats
jix cache info --json

# Export only the locked nixpkgs input from a flake
jix cache export nixpkgs-l15.jixl15.gz --flake . --input nixpkgs

# Export by substring filter
jix cache export store-l15.jixl15.gz --filter "-source"

# Import from a local file or HTTPS URL
jix cache import nixpkgs-l15.jixl15.gz
jix cache import https://static.g7c.us/jix/nixpkgs-l15.jixl15.gz

# Preview dead /nix/store roots, stale codec blobs, and LRU evictions without modifying disk
jix cache gc --dry-run

# Prune dead roots, stale codecs, and oldest LRU roots (default 512 MiB cap) & compact eval.redb
jix cache gc

# Override the size cap (in MiB), or pass 0 to disable LRU cap and only prune dead roots + stale codecs
jix cache gc --max-size-mb 256
jix cache gc --max-size-mb 0
```

### Automatic remote bootstrap (`JIX_L15_CACHE_URL`)

Set `JIX_L15_CACHE_URL` (or `l15-cache-url = ...` in `jix.conf`) to automatically download and import a pre-warmed L1.5 bundle once per machine/runner cache directory:

```bash
export JIX_L15_CACHE_URL="https://static.g7c.us/jix/nixpkgs-l15.jixl15.gz"
```

Concurrent processes coordinate with an exclusive `O_CREAT|O_EXCL` lockfile and only write the bootstrap marker after `eval.redb` commits (`tla/L15CacheBootstrap.tla`).

## Nix-less Locked-Flake Evaluation (`JIX_NO_NIX=1`)

For bare CI containers or machines without Nix installed, `JIX_NO_NIX=1` evaluates locked flakes (`flake.lock`) and pinned `builtins.fetchTarball` / `builtins.fetchurl` without touching `nix-daemon` or `/nix/store`:

```bash
JIX_NO_NIX=1 jix eval --raw .#packages.x86_64-linux.default.drvPath
```

How it works:

- Unused flake inputs are wrapped in lazy thunks and never fetched.
- Needed locked inputs are downloaded over in-process Rust HTTPS (`ureq` + `rustls` + embedded `webpki-roots`), unpacked **100% in pure Rust** (`.tar.zst`, `.tar.gz`, `.tar` — zero external binaries required, works even with `PATH=""`), verified against their locked NAR hash, stored atomically in `<cache_dir>/flake-sources/`, and mounted virtually at `/nix/store/<hash>-source`.
- Produces bit-for-bit identical `.drvPath` and `outPath` values to upstream Nix.
- Verified against concurrent runner races and L2 eviction in `tla/FlakeSourceCache.tla`.

## Native Extensions (`builtins.jix.*`)

`jix` exposes 21 pure, deterministic Rust builtins strictly under the **`builtins.jix`** namespace (never polluting top-level `builtins` or `__*` globals), so code can feature-detect `jix` and fall back cleanly when evaluated by upstream Nix:

```nix
let
  jix = builtins.jix or { };
  toYAML = jix.toYAML or (lib.generators.toYAML { });
  deepMerge = jix.deepMerge or lib.recursiveUpdate;
in
  toYAML (deepMerge { a.x = 1; } { a.y = 2; })
```

| Category | Builtins | Notes |
| --- | --- | --- |
| **YAML 1.2** | `toYAML`, `toYAMLDoc`, `toYAMLDocs`, `fromYAML`, `fromYAMLDocs` | Full multi-doc Kubernetes stream parser (handles `---`/`...` markers safely without breaking inside block scalars `\|`/`>`, anchors `&a`/`*a`, merge keys `<<:`, flow collections). `fromYAML` rejects multi-doc input and points to `fromYAMLDocs`. |
| **TOML & JSON** | `toTOML`, `fromTOML`, `toJSONPretty` | Zero-copy `fromTOML` symmetry alias + deterministic TOML v1.0 & 2-space pretty JSON serializers. |
| **CSV / INI / `.env`** | `fromCSV`, `fromCSVRows`, `toCSV`, `fromINI`, `toINI`, `fromEnv` | RFC 4180 CSV (quoted commas, escaped `""`, embedded newlines), INI sections, and `.env` parsing (`export`, quotes, comments). |
| **Encodings & Utils** | `toBase64`, `fromBase64`, `toHex`, `fromHex`, `urlEncode`, `urlDecode`, `globMatch`, `deepMerge`, `version` | Standard & URL-safe base64, RFC 3986 URL codec, `*`/`**`/`?`/`[a-z]` globs, and 100% lazy `deepMerge` (matching `lib.recursiveUpdate`, also parallel-safe inside `ParWorker`). |
