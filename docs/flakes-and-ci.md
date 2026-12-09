# Flakes & CI Workflows

`jix` implements native flake subcommands plus multi-core CI evaluation, cache archiving, and zero-Nix locked-flake evaluation.

## Flake Subcommands

```bash
jix flake show .
jix flake metadata . --json
jix flake lock
jix flake update
jix flake update nixpkgs --why-changed
jix flake check --no-build -j 8 .
jix flake archive --to "$POG_URI" .
```

### `jix flake check`

Evaluates and validates flake outputs in parallel across CPU cores with full upstream Nix output schema coverage (`checks`, `packages`, `devShells`, `apps`, `formatter`, `overlays`, `nixosModules`, `homeManagerModules`, `darwinModules`, `flakeModules`, `templates`, `nixosConfigurations`):

```bash
# Eval-only parallel check across 8 workers (streams progress on TTY and CI)
jix flake check --no-build -j 8 .

# Check all systems (not just current system) and continue on failure
jix flake check --no-build --all-systems --keep-going .

# Restrict to specific schema sections
jix flake check --no-build --checks-only .
jix flake check --no-build --only checks,packages,formatter --json .
```

All workers share a single lock-free `EvalCache` and pre-loaded flake context, avoiding repeated `nixpkgs` parsing across threads.

### `jix flake archive`

Copies a flake's source tree (only Git-tracked files for Git flakes, skipping `.git/` and `target/`) and **all** transitive locked input trees (`flake.lock`) to your binary cache via `jix push`:

```bash
# Archive flake + all locked inputs to S3 / R2 / file:// / Cachix / ssh-ng://
jix flake archive --to "$POG_URI" .

# Dry-run or JSON output
jix flake archive --dry-run --json --to "$POG_URI" .
jix flake archive --to "file:///srv/nix-cache" -j 8 --progress=plain .
```

If `--to` is omitted, `jix flake archive` ensures the root flake and all locked inputs exist in your local Nix store and prints the archive tree JSON (matching `nix flake archive --json`).

### `jix flake lock` & `jix flake update` (with `-i` Interactive Picker)

Resolves flake inputs in parallel over GitHub/GitLab/tarball APIs, writes `flake.lock` atomically, prints a commit rev & age diff table, and optionally runs `--why-changed` to show which derivations actually changed before/after the update:

```bash
jix flake update
jix flake update -i                             # interactive TUI checklist with commit summaries
jix flake update -i --why-changed               # pick inputs in TUI, then diff rebuild impact
jix flake update nixpkgs --why-changed .#default
```

In interactive mode (`-i`), `jix` fetches latest revisions, age deltas, and commit summaries in parallel without touching `flake.lock`, pre-selects outdated inputs, and lets you toggle selections (`Space`, `a` all outdated, `n` clear, `Enter` apply, `q`/`Esc` cancel).

### `jix flake diff` (PR Impact Analyzer)

Compare flake outputs across two git refs (e.g., `main` vs current working tree `.`) or two flake references in a single shared VM:

```bash
# Compare current working tree against main (git ref materialized via git archive)
jix flake diff main

# Include inline `why-changed` root-cause diffs on changed derivations
jix flake diff origin/main . --why

# Restrict sections and emit JSON for selective CI sharding
jix flake diff origin/main . --only packages,nixosConfigurations --json
```

## `jix eval-jobs` (`nix-eval-jobs` Built-In)

Evaluates an attrset of derivations in parallel across worker threads and emits NDJSON (one line per derivation with `attr`, `drvPath`, `outputs`, `system`, `name`, or `error`):

```bash
jix eval-jobs -j 8 .#packages.x86_64-linux
jix eval-jobs -j 8 --gc-roots-dir ./gc-roots .#checks.x86_64-linux
```

## Fast CI Recipes

### 1. Zero-Nix pure-eval job (GitHub Actions)

Skip installing Nix completely for metadata, lint, or matrix-planning jobs:

```yaml
jobs:
  plan:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Install static jix (~200 ms)
        run: |
          VER=$(curl -fsSL https://static.g7c.us/jix/latest)
          curl -fsSL "https://static.g7c.us/jix/${VER}/bin/x86_64-linux/jix" -o /usr/local/bin/jix
          chmod +x /usr/local/bin/jix
      - name: Lint & compute build matrix without Nix
        env:
          JIX_NO_NIX: '1'
          JIX_L15_CACHE_URL: https://static.g7c.us/jix/nixpkgs-l15.jixl15.gz
        run: |
          jix lint --deny-warnings .
          jix eval --json .#lib.ciTargets.x86_64-linux > targets.json
```

### 2. Warm L1.5 cache across matrix jobs

Export a single `nixpkgs` L1.5 bytecode bundle once per `flake.lock` update and let every matrix runner bootstrap it in ~1 second:

```bash
# In your publish / warmup job:
jix eval --raw .#packages.x86_64-linux.default.drvPath >/dev/null
jix cache export nixpkgs-l15.jixl15.gz --flake . --input nixpkgs
# Upload nixpkgs-l15.jixl15.gz to R2 / S3 / static hosting

# In every downstream CI job:
export JIX_L15_CACHE_URL="https://static.g7c.us/jix/nixpkgs-l15.jixl15.gz"
jix flake check --no-build -j 8 .
```

### 3. Build, cache, and archive in one pipeline

```bash
jix build --keep-going -L --no-link --print-out-paths .#pkgA .#pkgB > out-paths.txt
jix push --progress=plain -j 8 --to "$POG_URI" $(cat out-paths.txt)
jix flake archive --progress=plain -j 8 --to "$POG_URI" .
```
