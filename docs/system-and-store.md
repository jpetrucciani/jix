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

## Pre-Build Closure Bloat Explorer (`jix size --tui` & `jix why-depends`)

Inspect closure size and trace dependency chains **before downloading or building anything**, combining `.drv` DAG traversal with local store sizes and remote `.narinfo` sizes:

```bash
# Interactive ncdu-style closure explorer (Enter / l drills into references, Backspace / h goes back)
jix size --tui .#default
jix bloat --tui nixpkgs#hello

# Non-interactive ranked top-N size report or JSON
jix size --top 20 .#default
jix size --json .#default

# Trace shortest dependency chain(s)
jix why-depends nixpkgs#hello glibc
```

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

## `jix deploy` (Multi-Host Fleet Deploy)

Evaluates multiple NixOS / `nix-darwin` hosts in a single shared VM, displays a unified fleet `diff-closures` matrix, pushes closures in parallel over `ssh-ng://`, and activates with optional health checks and automatic rollback:

```bash
jix deploy --flake . \
  --hosts voyager=root@voyager,neptune=root@neptune \
  --health-cmd "systemctl is-system-running --wait" \
  --rollback-on-fail
```

## `jix options` (NixOS / `nix-darwin` / Home Manager Option Explorer)

Explore options directly from your flake's evaluated configuration — auto-detecting the local hostname in `nixosConfigurations` / `darwinConfigurations` / `homeConfigurations` (or targeting one explicitly with `-F`) — with fast dotted prefix descent so targeted queries don't force all 20,000+ NixOS options:

```bash
jix options services.caddy
jix options services.caddy.enable -F .#voyager --value-only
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

## `jix diff-closures` & `jix generations`

`nvd`/`dix`-style closure diff walked natively via `nix-daemon`:

```bash
# Diff current system against a new build
jix diff-closures /run/current-system ./result

# Inspect, diff, or roll back system / user profile generations
jix generations list
jix generations diff 140 142
jix generations rollback
```
