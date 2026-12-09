# Getting Started

`jix` is a Rust Nix evaluator and flake-native CLI that produces the exact same `.drv` and `/nix/store` output hashes as upstream Nix. It talks directly to your existing `nix-daemon` over `unix://` or `ssh-ng://` and enables `flakes` and `nix-command` by default.

## Install

### Prebuilt static binaries (Linux & macOS)

PGO-built static `musl` Linux binaries (`x86_64-linux`, `aarch64-linux`) and Apple Silicon macOS binaries (`aarch64-darwin`) are published on every release to [GitHub Releases](https://github.com/jpetrucciani/jix/releases) and `static.g7c.us`.

```bash
# Linux x86_64 (static musl — zero dynamic dependencies)
VER=$(curl -fsSL https://static.g7c.us/jix/latest)
curl -fsSL "https://static.g7c.us/jix/${VER}/bin/x86_64-linux/jix" -o ~/.local/bin/jix
chmod +x ~/.local/bin/jix
```

For `aarch64-linux` or `aarch64-darwin`, substitute the system segment in the URL. Every binary has a matching `.sha256` file alongside it.

### Nix flake

Try it immediately or install it into your profile:

```bash
nix run github:jpetrucciani/jix -- --help
nix profile install github:jpetrucciani/jix
```

Flake outputs:

| Output                       | Description                                                                        |
| ---------------------------- | ---------------------------------------------------------------------------------- |
| `packages.<system>.default`  | Standard release build with `jix`, `jix-lsp`, `jix-comma`, and `share/jix-direnv/` |
| `packages.<system>.jix-pgo`  | Profile-guided optimized build                                                     |
| `overlays.default`           | Adds `jix` to `pkgs`                                                               |
| `nixosModules.default`       | System-wide NixOS module (`programs.jix.*`)                                        |
| `homeManagerModules.default` | Home Manager module (`programs.jix.*`, `direnv`, `comma`, `jixd` user service)     |

### From `jpetrucciani/nix`

Both source-built `jix` and prebuilt `jix-static` are packaged in `github:jpetrucciani/nix`:

```bash
nix profile install github:jpetrucciani/nix#jix-static
```

### NixOS & Home Manager

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    jix.url = "github:jpetrucciani/jix";
  };

  outputs = { nixpkgs, home-manager, jix, ... }: {
    homeConfigurations.me = home-manager.lib.homeManagerConfiguration {
      pkgs = nixpkgs.legacyPackages.x86_64-linux;
      modules = [
        jix.homeManagerModules.default
        {
          programs.jix = {
            enable = true;
            direnvIntegration = true;   # hooks `use jix` into direnv
            overrideDirenv = false;     # set true for JIX_OVERRIDE_DIRENV=1
            comma.enable = false;       # set true to install `,` wrapper
            daemon.enable = false;      # set true for always-warm jixd service
          };
        }
      ];
    };
  };
}
```

See [Configuration & Modules](/configuration) for every module option.

### From source (Cargo)

```bash
cargo build --release -p jix-cli --features jit
# Binary is at ./target/release/jix
```

The optional `jit` feature enables the Tier 1 Cranelift JIT compiler. Without it, `jix` builds with pure-Rust bytecode execution (which also compiles cleanly for static `musl` targets).

## First Steps

1. **Check version and daemon connectivity:**

   ```bash
   jix --version
   jix eval --raw 'builtins.currentSystem'
   ```

2. **Evaluate a flake target and inspect timings:**

   ```bash
   jix eval --stats --raw nixpkgs#hello.outPath
   ```

3. **Set up shell completions** (includes dynamic `.#<Tab>` flake attribute completion):

   ```bash
   # zsh
   jix completions zsh > ~/.zfunc/_jix

   # bash
   jix completions bash > ~/.local/share/bash-completion/completions/jix

   # fish
   jix completions fish > ~/.config/fish/completions/jix.fish
   ```

4. **Hook into `direnv`:** See [direnv & Dev Shells](/direnv-and-shells).

## Compatibility with Upstream Nix

- **Store & binary caches:** `drvPath` and `outPath` match upstream Nix bit-for-bit, so builds share `/nix/store`, `cache.nixos.org`, R2/S3, and Cachix seamlessly.
- **Daemon protocol:** Speaks Nix worker protocol 1.35 directly over `/nix/var/nix/daemon-socket/socket` or `--store ssh-ng://user@host`.
- **Standard flags:** Supports `--impure`, `--apply`, `--no-write-lock-file`, `--keep-going`/`-k`, `--dry-run`, `-L`/`--print-build-logs`, `-f`/`--file`, `--arg`, `--argstr`, `--option`, `--override-input`, `--store`, `--show-trace`, `-I`, `--strict`, `--json`, `--raw`.
- **Nix-less mode:** Setting `JIX_NO_NIX=1` lets `jix eval` evaluate locked flakes and pinned fetchers with zero Nix installation.
