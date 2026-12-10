# Builds & Binary Cache Push

## `jix build`

`jix build` evaluates one or more installables in a single shared VM, deduplicates `.drv` uploads, and builds them in parallel via `nix-daemon` inside a unified `nom`-style TUI showing `done/total`, `N left`, active phase badges (`[buildPhase]`, `[checkPhase]`), and failure tracking.

```bash
# Single or multiple flake targets (writes ./result, ./result-1, ./result-2, ...)
jix build .#pkgA .#pkgB .#pkgC

# Nix output selectors (`^out`, `^bin,lib`, `^*`) on flakes, `-f` attrs, or `.drv` paths
jix build .#skopeo^out
jix build nixpkgs#openssl^bin,dev
jix build .#myPkg^*
jix build /nix/store/...-skopeo.drv^out
jix push .#skopeo^out --to s3://my-bucket

# Classic Nix file (automatically unpacks lists and attrsets of derivations)
jix build -f default.nix buildInputs
jix build -f default.nix skopeo^out

# Realize an entire devShell / default.nix closure into ./result
jix build --dev

# Standard CI flags
jix build .#a .#b --keep-going -L --no-link --print-out-paths
jix build .#a --dry-run
jix build .#a -o ./my-out-link
```

### Build flags

| Flag                        | Description                                              |
| --------------------------- | -------------------------------------------------------- |
| `-o` / `--out-link PATH`    | Output symlink prefix (default: `result`)                |
| `--no-link`                 | Do not create `result` symlinks                          |
| `--print-out-paths`         | Print realized store paths to `stdout`                   |
| `-k` / `--keep-going`       | Continue building remaining targets after a failure      |
| `-L` / `--print-build-logs` | Stream full build logs to `stderr`                       |
| `--dry-run`                 | Show what would be fetched or built without building     |
| `-f` / `--file PATH`        | Build attributes from a `.nix` file                      |
| `--dev`                     | Realize the full devShell / `default.nix` closure        |
| `--no-write-lock-file`      | Do not update `flake.lock`                               |
| `--store URI`               | Build on a local or remote daemon (`ssh-ng://user@host`) |

When a build fails, `jix` automatically reads the failing derivation's log and prints the failing Nix phase and highlighted error lines.

## `jix log`

Inspect build logs directly from `/nix/var/log/nix/drvs/` (supporting plain, `.bz2`, and `.gz`, with `nix log` fallback):

```bash
jix log .#myPkg
jix log /nix/store/...-myPkg.drv --tail 80
```

## `jix cache-status`

Preview what is already local, what will download from binary caches (with download and unpacked MB sizes), and what will compile locally — before starting a build:

```bash
jix cache-status .#default
jix cache-status --json --substituter https://cache.g7c.us .#default
```

Example output:

```text
jix cache-status (792 total outputs in closure)
  ✓ Local (/nix/store):        68 path(s)
  ↓ Remote binary cache:      724 path(s) (1603.9 MB download / 3901.6 MB unpacked)
  ⚙ Will build locally:         0 path(s)
```

## `jix push` (Parallel Binary Cache Uploader)

`jix push` (alias `jix copy`) uploads store paths, flake targets, or devShell closures (`--dev`) to S3/Cloudflare R2, local `file://` binary caches, Cachix, or remote `ssh-ng://` stores.

```bash
# Push a flake output closure to S3 / Cloudflare R2
jix push --to "s3://my-bucket?endpoint=https://...r2.cloudflarestorage.com&compression=zstd" .#default

# Push using $JIX_PUSH_URI or $POG_URI with secret key from env
export JIX_PUSH_SECRET_KEY_FILE=/run/secrets/nix-cache-key.sec
jix push -j 8 --progress=auto .#pkgA .#pkgB

# Push directly to a local file:// binary cache
jix push --to "file:///srv/nix-cache?compression=zstd" --secret-key-file ./cache.sec /nix/store/...-hello

# Push an entire devShell closure
jix push --dev --to "$POG_URI"

# Push to Cachix or remote ssh-ng:// host
jix push --to cachix://my-cache .#default
jix push --to ssh-ng://builder@host .#default
```

### Supported URI schemes

- `s3://<bucket>[?endpoint=...&region=...&profile=...&compression=zstd|xz|none&secret-key=...]`
  - Batches existence `HEAD` checks (`16` per reused HTTP/2 connection) and queries local path metadata lazily only for missing paths.
  - Signs `.narinfo` records in pure Rust (RFC 8032 Ed25519), uploads `.nar.*` **before** `.narinfo` (verified in `tla/BinaryCachePush.tla`), and uses exact `Content-Length` uploads for Cloudflare R2 compatibility.
- `file:///path/to/cache[?compression=zstd|xz|none&secret-key=...]`
  - Writes `nix-cache-info`, atomic `.nar.*` before `.narinfo`, and optional Ed25519 signatures.
- `cachix://<cache-name>` — Uses `CACHIX_AUTH_TOKEN` (or `~/.config/cachix/cachix.dhall`).
- `ssh-ng://[user@]host[:port]` — Streams missing store paths over native Nix worker protocol.

### Live progress, JSON & dry-run

```bash
# Auto progress: TTY bar with MB/s & active uploads; periodic lines in CI
jix push --progress=auto --to "$POG_URI" .#default

# Machine-readable NDJSON event stream
# Events: closure_resolved, path_cached, path_uploading, path_uploaded, path_failed, summary
jix push --progress=json --to "$POG_URI" .#default

# Dry-run without truncation (or as JSON)
jix push --dry-run --no-truncate --to "$POG_URI" .#default
jix push --dry-run --json --to "$POG_URI" .#default
```

### Secret hygiene & precedence

Signing key resolution order:

1. `--secret-key-file /path/to/key`
2. `JIX_PUSH_SECRET_KEY_FILE` environment variable
3. `?secret-key=/path/to/key` query parameter in the destination URI

Sensitive query parameters (`secret-key`, `token`, `aws-secret-access-key`, `password`, `auth`) are automatically masked as `***` in all terminal output, error messages, and JSON summaries so CI logs stay clean.
