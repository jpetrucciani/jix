# direnv & Dev Shells

`jix` provides a drop-in replacement for `nix-direnv`, `nix develop`, and `nix-shell` that evaluates both flake `devShells` and classic `shell.nix` / `default.nix` files (`pkgs.mkShell` and `pkgs.buildEnv`), pins GC-safe indirect roots, and caches the resulting environment in the lock-free L2 cache (~2 ms on warm `cd`).

## Setting Up `direnv`

### Standalone install

```bash
mkdir -p ~/.config/direnv/lib
jix direnv-rc > ~/.config/direnv/lib/jix.sh
```

### Nix / Home Manager

Every Nix package of `jix` bundles `${pkgs.jix}/share/jix-direnv/direnvrc`:

```nix
programs.direnv.stdlib = ''
  source ${pkgs.jix}/share/jix-direnv/direnvrc
'';
```

Or enable `programs.jix.direnvIntegration = true;` (default `true`) and optionally `programs.jix.overrideDirenv = true;` in `jix.homeManagerModules.default` or `jix.nixosModules.default`.

## Using `use jix` in `.envrc`

```bash
use jix                      # auto-detects shell.nix, flake.nix, or default.nix
use jix || use nix           # fall back cleanly to upstream `use nix` on error
use jix .# || use flake      # try flake devShell, fall back to `use flake`
use jix .#dev                # explicit devShells.<system>.dev
use jix default.nix          # explicit classic Nix file
```

### Team-safe `.envrc`

Works on machines with or without `jix` installed:

```bash
if declare -F use_jix >/dev/null 2>&1; then
  use jix || use nix
else
  use nix
fi
```

### Transparently accelerating existing `use nix` / `use flake`

Set `JIX_OVERRIDE_DIRENV=1` in your shell profile to let `jix` handle existing `.envrc` files without editing them:

```bash
export JIX_OVERRIDE_DIRENV=1
```

When enabled, `use nix` and `use flake` delegate to `jix print-dev-env --cache` with automatic `watch_file` registration and clean fallback to upstream `use_nix` / `use_flake` if `jix` exits non-zero.

## What `jix print-dev-env` Handles

- Flakes (`devShells.<system>.default`, named devShells, or arbitrary derivations).
- Classic `shell.nix` and `default.nix`, including `pkgs.mkShell` and modified `pkgs.buildEnv` expressions (automatically unwrapping `buildEnv`'s `paths` / `buildInputs` and propagating `env` + `shellHook`).
- `packages`, `nativeBuildInputs`, `buildInputs`, `inputsFrom`, transitive `nix-support/propagated-build-inputs`, `PKG_CONFIG_PATH`, `PYTHONPATH`, `NIX_CFLAGS_COMPILE`, `NIX_LDFLAGS`, custom `env` attributes, and `shellHook`.
- **GC-safe indirect roots:** Every realized store path is pinned in `.direnv/jix-gcroots/` via `wopAddIndirectRoot` so `nix-collect-garbage` never deletes an active dev environment out from under your cached shell.
- **Live build progress:** On a cache miss, missing derivations are realized via `nix-daemon` with a live `nom`-style progress view on `stderr` (set `JIX_QUIET=1` to silence).
- **Warm daemon handoff:** If `jix daemon` (`jixd`) is running, post-edit cache misses automatically evaluate through the warm daemon.

## Interactive Shells (`jix develop` & `jix shell`)

```bash
# Enter the devShell (auto-detects shell.nix / flake.nix / default.nix)
jix develop --cache

# Run a single command inside the devShell
jix develop --cache -c cargo test

# Explicit target
jix develop .#dev -c pytest

# Temporary shell with ad-hoc packages (like `nix shell`)
jix shell nixpkgs#jq nixpkgs#ripgrep -c jq --version
```

## Realizing & Caching Dev Environments (`--dev`)

If you use `default.nix` (`buildEnv`) or flake `devShells` and want to build or push the entire dev-env closure to a binary cache (instead of `nix build -f . buildInputs`), use `--dev`:

```bash
# Realize the full devShell / default.nix closure and link ./result
jix build --dev

# Realize and push the full devShell closure to S3/R2/Cachix/ssh-ng
jix push --dev --to "$POG_URI"

# Target a specific file or flake devShell
jix build --dev -f shell.nix
jix push --dev .#ci --to s3://my-bucket
```

`jix build --dev` builds all dev-env inputs in parallel and writes a tiny manifest symlink (`./result`) referencing every store path in the environment so standard `nix copy` / `jix push` workflows pick up the whole closure cleanly.
