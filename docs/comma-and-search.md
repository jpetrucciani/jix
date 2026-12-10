# Comma, Which & Search

`jix` includes a built-in native replacement for [`comma`](https://github.com/nix-community/comma) (`jix ,` / `jix-comma`), fast binary lookup (`jix which`), fuzzy flake package search (`jix search`), and jump-to-definition (`jix edit`).

## `jix ,` (`jix-comma`) & `jix which`

Run any command without installing it first:

```bash
# Run a binary directly via jix comma
jix , jq --version
jix , cowsay "hello from jix"

# If installed as `,` (via Home Manager `programs.jix.comma.enable = true` or symlink)
, jq --version

# Interactive package picker when multiple packages provide a command (remembers sticky choice)
, -c fd --help

# Find which packages provide a command (<10 ms from local redb index)
jix which jq
jix which --json rg
```

### How it stays fast

1. **Compiled `redb` B-tree index:** Compiles `nix-index-database` plus your configured `comma-flake` (default `github:jpetrucciani/nix`) into a local `redb` index covering 56,000+ commands for sub-10 ms lookups.
2. **Zero-eval direct substitution:** When the resolved store path is already known in the index or binary cache, `jix ,` substitutes it directly via `nix-daemon` (`wopEnsurePath`) without evaluating `nixpkgs` at all.
3. **Custom flake support:** Configure `comma-flake` in `~/.config/jix/jix.conf` or `JIX_COMMA_FLAKE` so your personal overlays and custom packages are indexed alongside upstream `nixpkgs`:

```ini
# ~/.config/jix/jix.conf
comma-flake = github:jpetrucciani/nix
```

To expose `,` directly on `PATH` in Home Manager:

```nix
programs.jix = {
  enable = true;
  comma.enable = true; # default false to avoid clobbering existing nix-community/comma
};
```

## `jix search`

Sub-15 ms fuzzy package search backed by a persistent locked-flake index with instant `/nix/store` presence indicators and an interactive split-pane TUI:

```bash
# Interactive <5ms fuzzy browser (`/` or type to filter, `r` run, `s` shell, `Enter` print)
jix search --tui
jix search --tui ripgrep

# Non-interactive CLI search
jix search ripgrep
jix search --flake .# zaddy
jix search --refresh --limit 25 postgres
jix search --json jq
```

## `jix edit`

Jump directly to a package or flake attribute's source file and line number in `$EDITOR` (using `meta.position` and `builtins.unsafeGetAttrPos`):

```bash
jix edit nixpkgs#hello
jix edit .#packages.x86_64-linux.default

# Print `<file>:<line>` instead of launching $EDITOR (great for scripts)
jix edit --print .#packages.x86_64-linux.default
```
