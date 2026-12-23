# Configuration & Modules

## Configuration Precedence

Settings are loaded in order (later entries override earlier ones):

1. `/etc/nix/nix.conf`
2. `~/.config/nix/nix.conf`
3. `NIX_CONFIG` environment variable
4. `/etc/nix/jix.conf`
5. `~/.config/jix/jix.conf`
6. `JIX_*` / `NIX_REMOTE` / `POG_URI` environment variables
7. CLI flags (`--option KEY VAL`, `--store URI`, `--override-input`, etc.)

## `jix.conf` Reference

Example `~/.config/jix/jix.conf`:

```ini
# Enable zero-write L2 eval cache by default
cache = true

# Enable persistent redb L1.5 bytecode & readDir cache (default: true)
l15-cache = true

# Max size (MiB) of eval.redb before automatic dead-root, stale-codec & store-root LRU eviction (default: 512; 0 = unlimited)
l15-max-size-mb = 512

# Auto-route evaluations through resident jixd daemon (default: false)
use-daemon = false

# Forward local substituters & trusted-public-keys to remote ssh-ng:// daemons (default: true)
forward-substituters = true

# Daemon build/fetch progress mode (default: auto)
# auto | plain | summary | full-summary | quiet | verbose
# build-progress = summary

# Optional remote L1.5 bytecode bundle URL to bootstrap automatically once
# l15-cache-url = https://static.g7c.us/jix/nixpkgs-l15.jixl15.gz

# Custom flake for `jix ,` (comma) & `jix which` (default: github:jpetrucciani/nix)
# comma-flake = github:jpetrucciani/nix

# Optional default <nixpkgs> store path
# default-nixpkgs = /nix/store/...-source

# Standard nix.conf keys are also honored:
# substituters = https://cache.nixos.org https://cache.g7c.us
# extra-substituters = https://nix-community.cachix.org
# trusted-public-keys = ...
# access-tokens = github.com=...
```

## Environment Variables

| Variable                   | Description                                                                   |
| -------------------------- | ----------------------------------------------------------------------------- |
| `JIX_CACHE_DIR`            | Override cache directory (default: `~/.cache/jix` or `$XDG_CACHE_HOME/jix`)   |
| `JIX_THREADS`              | Override parallel evaluation thread pool size (default: `min(cores, 8)`)      |
| `JIX_L15_CACHE_URL`        | Remote `.jixl15.gz` URL for automatic one-time L1.5 cache bootstrap           |
| `JIX_NO_NIX`               | Set to `1` for pure-Rust Nix-less locked-flake evaluation                     |
| `JIX_OVERRIDE_DIRENV`      | Set to `1` so `use nix` and `use flake` delegate to `jix` with safe fallback  |
| `JIX_BUILD_PROGRESS`       | Daemon build/fetch output mode: `auto` (default, no `.narinfo` spam), `plain`, `summary`, `full-summary` (per-substituter stats & slowest builds), `quiet`, `verbose` |
| `JIX_QUIET`                | Set to `1` to silence `jix-env:` and `nix-daemon` build/fetch progress output |
| `JIX_COMMA_FLAKE`          | Flake reference indexed by `jix ,` / `jix which`                              |
| `JIX_PUSH_URI` / `POG_URI` | Default binary cache destination URI for `jix push` and `jix flake archive`   |
| `JIX_PUSH_SECRET_KEY_FILE` | Path to Nix Ed25519 signing key for `jix push` / `jix flake archive`          |
| `CACHIX_AUTH_TOKEN`        | Auth token for `cachix://` pushes                                             |
| `NIX_REMOTE`               | Daemon store URI (`daemon`, `unix:///...`, `ssh-ng://user@host[:port]`)       |
| `NIX_CONFIG`               | Additional `nix.conf`-style `key = value` lines                               |

## Remote Nix Daemons (`ssh-ng://`)

`jix` speaks Nix worker protocol 1.35 directly over local Unix sockets and remote SSH daemons, automatically forwarding your local `substituters` and `trusted-public-keys` (`forward-substituters = true`; disable via `--option forward-substituters false` or `jix fleet --no-forward-caches`):

```bash
jix build --store ssh-ng://builder@remote-host .#default
NIX_REMOTE=ssh-ng://builder@remote-host jix eval --raw .#default.outPath
```

## NixOS & Home Manager Modules

Both `jix.nixosModules.default` and `jix.homeManagerModules.default` expose `programs.jix`:

```nix
programs.jix = {
  enable = true;
  package = pkgs.jix;             # or pkgs.jix-static / jix.packages.${system}.jix-pgo

  direnvIntegration = true;       # source share/jix-direnv/direnvrc in direnv stdlib
  overrideDirenv = false;         # set JIX_OVERRIDE_DIRENV=1 in session variables
  comma = {
    enable = false;               # install `,` wrapper pointing at `jix`
    flake = "github:jpetrucciani/nix";
  };
  daemon = {
    enable = false;               # run resident `jixd` via systemd user service / launchd
    prewarm = true;               # pre-warm nixpkgs on startup
    maxRssMb = 2048;              # RSS limit for warm daemon
  };

  settings = {
    cache = true;
    l15-cache = true;
  };
};
```

## Shell Completions

`jix completions` generates completion scripts for `bash`, `zsh`, and `fish`, including dynamic flake attribute completion (`.#<Tab>`, `nixpkgs#<Tab>`):

```bash
jix completions zsh > ~/.zfunc/_jix
jix completions bash > ~/.local/share/bash-completion/completions/jix
jix completions fish > ~/.config/fish/completions/jix.fish
```
