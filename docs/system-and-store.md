# System, Store & GC TUI

## `jix gc` & Interactive `jix gc --tui`

`jix gc` discovers GC roots across `/nix/var/nix/gcroots/auto/` (resolving indirect symlinks back to their readable project paths like `~/dev/old-proj/result`), `.direnv/jix-gcroots/`, `/nix/var/nix/profiles/`, and `~/.local/state/nix/profiles/`. For every root, it queries closure sizes from `nix-daemon` and computes both **total closure size** and **unique reclaimable bytes**.

### Interactive `ncdu`-style GC explorer (`jix gc --tui`)

```bash
# Explore all GC roots interactively
jix gc --tui

# Dry-run preview mode (never deletes files or runs GC)
jix gc --tui --dry-run

# Unlink-only default (never triggers store GC)
jix gc --tui --no-gc
```

#### Keybindings

| Key                 | Action                                                                                |
| ------------------- | ------------------------------------------------------------------------------------- |
| `j` / `k` / `↑` `↓` | Move selection cursor                                                                 |
| `g` / `G`           | Jump to top / bottom (`Home` / `End`, `PgUp` / `PgDn` also supported)                 |
| `Space`             | Toggle mark on selected root (or all roots in a grouped project directory)            |
| `u`                 | **Unlink-only:** remove marked symlinks without running store GC (`[y/Enter]`)        |
| `d`                 | **Unlink + GC:** remove marked symlinks and run native `nix-daemon` GC                |
| `p`                 | **Group by project directory:** collapse `.direnv/jix-gcroots/*` + `result*` per repo |
| `f`                 | **Filter cycle:** `all` → `projects` (auto & direnv only) → `stale/broken`            |
| `/`                 | **Live text search** (`Enter` applies filter, `Esc` clears search)                    |
| `s`                 | Toggle sort order between **unique reclaimable** and **total closure** bytes          |
| `q` / `Esc`         | Clear active search (first `Esc`), or quit                                            |

In grouped mode (`p`), all roots inside a repo (e.g., `/home/user/dev/old-ops/ (5 roots)`) collapse into a single row showing their **exact combined unique reclaimable bytes** (including store paths shared only among that project's roots) and oldest root age. Pressing `Space` marks all of them at once, and `u` unlinks them cleanly without waiting for a full store GC.

### Non-interactive `jix gc` & `jix store roots`

```bash
# Ranked read-only report (with UNIQUE, CLOSURE, AGE, STATUS, ROOT)
jix gc --analyze
jix store roots --json

# Safe policy-based pruning
jix gc --keep-generations 5 --older-than 30d --dry-run
jix gc --keep-generations 5 --older-than 30d --no-gc   # unlink symlinks only
jix gc --keep-generations 5 --older-than 30d           # unlink + native daemon GC
```

## Pre-Build & Realized Closure Bloat Explorer (`jix size` / `jix bloat` & `jix why-depends`)

Inspect closure size and trace dependency chains **before downloading or building anything** (combining `.drv` DAG traversal with local store sizes and remote `.narinfo` sizes), or inspect any realized store path or symlink directly via `nix-daemon`.

When invoked with no target (`jix bloat --tui` / `jix size`), `jix` auto-resolves:
1. `./result` (if it exists and resolves into `/nix/store/...`)
2. `.#default` / `default.nix` in the current directory
3. `/run/current-system` (when outside a project or when a flake has no `.#default`, such as a NixOS config repo)

Explicit symlink targets like `./result/`, `/run/current-system`, or `/nix/var/nix/profiles/system` are also resolved straight into `/nix/store/...` without evaluating Nix.

```bash
# Auto-resolve ./result, local flake, or /run/current-system
jix bloat --tui
jix size

# Explicit symlink, store path, or flake installable
jix bloat --tui ./result/
jix bloat --tui /run/current-system
jix bloat --tui nixpkgs#hello

# Non-interactive ranked top-N size report or JSON
jix size --top 20 /run/current-system
jix size --json ./result
jix size --top 20 .#default

# Trace shortest dependency chain(s)
jix why-depends nixpkgs#hello glibc
```

Inside `jix bloat --tui`:

- `Enter` / `l`: drill into a path's direct references
- `r`: drill into **reverse references** ("which paths in this closure depend on this?")
- `w`: toggle the inline shortest **`why-depends` chain** from the root closure
- `/`: live substring search across the current view (`Esc` clears)
- `s`: toggle sort between **self** and **closure** size
- `Backspace` / `h`: navigate back up the breadcrumb trail

## `jix rebuild` (NixOS & `nix-darwin`)

Full local and remote rebuild workflow with bit-for-bit `toplevel` hash parity, unified pre-flight `--plan` (`cache-status` + `diff-closures`), live `nom` TUI build, automatic failure log extraction, parallel `ssh-ng://` closure push, and post-build `diff-closures`:

```bash
# Local NixOS switch with pre-flight plan
jix rebuild switch --flake .#voyager --plan

# Local macOS nix-darwin switch (auto-detected on macOS, or pass --darwin)
jix rebuild switch --flake .#pluto --darwin

# Remote host deployment over SSH
jix rebuild switch --flake .#prod-01 --target-host root@prod-01 --plan

# Build / test / boot / dry-build modes
jix rebuild build --flake .#voyager
jix rebuild test --flake .#voyager
```

## `jix fleet` & `jix deploy` (Colmena-Compatible `hive.nix` & Flake Fleet Manager)

Zero-migration fleet manager that evaluates existing Colmena `hive.nix` files unmodified (`meta.nixpkgs`, `defaults`, per-node modules, `deployment.{targetHost, targetUser, targetPort, buildOnTarget, tags, allowLocalDeployment, privilegeEscalationCommand}`) as well as flake `nixosConfigurations` / `darwinConfigurations` (with optional top-level `flake.fleet.{defaults, <host>}` metadata, lazy `@tag`/`exec` fast-paths, safe `allowLocalDeployment`, and auto cross-OS Linux ↔ macOS `buildOnTarget`), all inside a single shared `Vm`. See the dedicated [Fleet Manager Guide](/fleet) for full `hive.nix` & `flake.fleet` schemas, macOS/`nix-darwin` notes, `--on` syntax, Terraform-style confirm flow, and TUI keybindings.

```bash
# Evaluate selected hosts (`--on` supports names, globs, `@tags`, and `!` negations)
jix fleet eval -f ./hive.nix --on avalon,estero
jix fleet eval --flake ~/cfg --on voyager,styx                # NixOS + nix-darwin in one VM

# Build (honors `buildOnTarget = true` via native `ssh-ng://`, auto-defaulted cross-OS)
jix fleet build -f ./hive.nix --on avalon
jix fleet build -f ./hive.nix --dry-run

# Terraform-style apply: shows `diff-closures` matrix, prompts `[y/N/d(iff)]`, then builds & switches
jix fleet apply -f ./hive.nix --on avalon --rollback-on-fail
jix fleet apply --flake ~/cfg --on @darwin                    # cross-OS Linux -> macOS or local Mac
jix fleet apply -f ./hive.nix --on @home -y --action boot     # `-y` / `--auto-approve` skips prompt

# Live drift, reboot-needed, uptime & closure-diff dashboard (table, `--json`, or `--tui`)
jix fleet status -f ./hive.nix --tui
jix fleet status --flake ~/cfg --tui

# Fast parallel SSH / local execution across selected nodes (skips system eval with `flake.fleet`)
jix fleet exec -f ./hive.nix --on avalon,estero -- uptime
jix fleet exec --flake ~/cfg --on @server -- uptime
```

Direct flake multi-host deployment is also available via `jix deploy`:

```bash
jix deploy --flake . \
  --hosts voyager=root@voyager,neptune=root@neptune \
  --health-cmd "systemctl is-system-running --wait" \
  --rollback-on-fail
```

## `jix options` (NixOS / `nix-darwin` / Home Manager Option Explorer)

Explore options directly from your flake's evaluated configuration — auto-detecting the local hostname in `nixosConfigurations` / `darwinConfigurations` / `homeConfigurations` (or targeting one explicitly with `-F`) — with fast dotted prefix descent so targeted queries don't force all 20,000+ NixOS options:

```bash
# Interactive fuzzy-search TUI with split-pane preview (`/` search, `e` open in $EDITOR, `Enter` print)
jix options --tui
jix options --tui services -F .#voyager

# Direct CLI queries (add `--daemon` for instant repeat queries via warm `jixd`)
jix options services.caddy
jix options --daemon services.caddy.enable -F .#voyager --value-only
jix options programs.git --json
jix options services.caddy.enable --edit        # jump straight to declaration in $EDITOR
```

## `jix graph` (Dependency & Module Import Graphs)

Render build-time `.drv` dependency graphs, runtime store closures (`--runtime`), or NixOS/Darwin/Home-Manager module declarations (`--modules`) in Unicode `tree`, `mermaid`, `dot`, or `json`:

```bash
# Derivation DAG as Unicode tree (depth 3)
jix graph .#default

# Mermaid flowchart focused on paths leading to openssl
jix graph .#default --format mermaid --focus openssl

# Runtime store references via nix-daemon
jix graph --runtime /run/current-system --depth 2

# NixOS module declaration graph focused on ZFS
jix graph --modules .#nixosConfigurations.voyager --focus zfs
```

## `jix profile` (`nix profile`-Compatible User Profiles)

Drop-in replacement for upstream `nix profile` — 100% interoperable with existing `~/.nix-profile` / `$XDG_STATE_HOME/nix/profiles/profile` symlinks, `profile-<N>-link` generations, indirect GC roots, and `manifest.json` version 3 (also reads legacy v2 array manifests and preserves unknown fields).

Instead of running a `buildEnv` derivation, `jix profile` merges the symlink farm in pure Rust (keeping single-provider subdirectories as direct symlinks, recursively merging shared directories by priority, honoring `meta.priority`, `meta.outputsToInstall`, and `nix-support/propagated-user-env-packages`) and uploads it directly to `nix-daemon` via `wopAddToStore` with exact runtime `references`.

```bash
# List installed packages (human-readable or exact `nix profile list --json` schema)
jix profile list
jix profile list --json

# Add flake installables (with optional ^outputs selector) or direct store paths (`install` alias supported)
jix profile add nixpkgs#hello nixpkgs#ripgrep^bin,man
jix profile add --priority 4 flake:j#gh
jix profile add --profile /tmp/test-profile /nix/store/...-pkg

# Upgrade selected packages or all flake-backed packages in one shared VM + batched build
jix profile upgrade gh
jix profile upgrade --all
jix profile upgrade --all --dry-run

# Remove by element name, store path, regex, or --all
jix profile remove hello
jix profile remove --regex '^python'
jix profile remove --all

# History, closure diffs, rollback, and pruning
jix profile history
jix profile diff-closures
jix profile rollback
jix profile rollback --to 42
jix profile wipe-history --older-than 30d --dry-run
```

## Upstream `nix` CLI Conformance Commands

`jix` implements drop-in native replacements for the rest of the `nix` CLI (including global flags `--extra-experimental-features`, `-q`/`--quiet`, `-v`/`--verbose`, `--log-format`, `--offline`, `--refresh`, `--max-jobs`, `--cores`, `--builders`, `--substituters`, `--extra-substituters`):

```bash
# Formatting (evaluates & L2-caches `formatter.<system>` in ~3ms warm; falls back to nixpkgs-fmt/nixfmt)
jix fmt --check .
jix fmt .

# Store path inspection (native pipelined nix-daemon queries, JSON v1 & v2)
jix path-info -rSh /run/current-system
jix path-info --json --json-format 2 ./result

# Pure-Rust cryptographic hashing (md5, sha1, sha256, sha512; SRI, nix32, base64, base16)
jix hash file Cargo.toml
jix hash path ./src
jix hash convert --to nix32 sha256-...

# Derivation inspection, store copy, keys, NAR archives, config, and flake registries
jix derivation show -r .#default
jix copy --to s3://my-cache ./result
jix key generate-secret --key-name cache.example.org-1 | jix key convert-secret-to-public
jix nar pack ./result > out.nar && jix nar ls -R out.nar
jix config show --json && jix config check
jix registry list && jix registry add myflake github:owner/repo

# Extended `jix store` & `jix flake` subcommands
jix store add ./src && jix store path-from-hash-part <32-char-hash> && jix store optimise
jix store sign -k cache.sec -r ./result
jix store verify -r ./result                               # NAR integrity + pure-Rust Ed25519 signature verification
jix store verify --sigs-needed 1 --trusted-public-keys cache-1:... ./result
jix store prefetch-file --json https://example.org/file.tar.gz
jix build --rebuild .#default                              # reproducibility check via nix-daemon bmCheck (`--check` alias)
printf '%s\n' .#a .#b | jix build --stdin --no-link
jix flake show --all-systems --legacy --json .
jix flake init -t templates#default
jix flake new -t templates#default ./my-project
jix flake prefetch --json github:NixOS/nixpkgs
jix flake info --json .
```

## `jix diff-closures` & `jix generations`

`nvd`/`dix`-style closure diff walked natively via `nix-daemon`, plus interactive TUIs for auditing upgrades and managing profile generations:

```bash
# Interactive closure upgrade auditor (`s` sort by delta/name, `f` filter added/removed/changed, `/` search, `w` inline why-depends)
jix diff-closures --tui /run/current-system ./result

# Non-interactive diff
jix diff-closures /run/current-system ./result

# Interactive generation time-machine (live diff preview vs current/previous, `r` rollback, `Space`+`d` prune)
jix generations --tui
jix generations --tui --dry-run

# Inspect, diff, or roll back system / user profile generations
jix generations list
jix generations diff 140 142
jix generations rollback
```

## `jix sbom` & `jix audit` (CycloneDX/SPDX SBOM & Live OSV.dev CVE Scan)

Walk any realized store closure (via native `nix-daemon`) or pre-build `.drv` DAG — auto-resolving `./result` → local flake → `/run/current-system` when no target is passed — to generate industry-standard SBOMs or scan for live vulnerabilities via OSV.dev:

- **Deduplicated components & PURLs:** Parses Nix store names, collapses multi-output splits (`-bin`, `-lib`, `-dev`, `-man`) into one component per `(pname, version)`, builds `pkg:pypi/...`, `pkg:gem/...`, `pkg:generic/linux@...`, and `pkg:nix/...` PURLs, and includes component dependency graphs.
- **Fast batch OSV.dev scanning (`jix audit`):** Sends chunked `POST /v1/querybatch` requests (up to 500 packages per POST) over in-process `rustls` HTTPS, fetches advisory details in parallel, deduplicates `GHSA`/`PYSEC` aliases by canonical `CVE-*` ID, displays `SEVERITY` and `FIXED IN` versions, and supports `--fail-on` for CI gates.

```bash
# Generate CycloneDX 1.5 or SPDX 2.3 JSON SBOM (table on TTY, CycloneDX when piped or `-o`)
jix sbom /run/current-system --format cyclonedx -o system.cdx.json
jix sbom ./result --format spdx -o app.spdx.json
jix sbom .#default

# Live CVE audit via OSV.dev batch API (in-process rustls HTTPS)
jix audit /run/current-system
jix audit ./result --fail-on high       # non-zero exit in CI if HIGH/CRITICAL CVEs exist
jix audit --offline --json .#default    # closure inventory without network access
```
