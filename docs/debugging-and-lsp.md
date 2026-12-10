# Debugging, Profiling & LSP

## Semantic Derivation Diff (`jix why-changed` / `jix drv-diff`)

Answers _"Why did my derivation hash change?"_ inside a single shared VM (evaluating `nixpkgs` only once), without writing `.drv` files to `/nix/store`. It recursively diffs `inputDrvs`, `inputSrcs`, `builder`, `args`, and `env` while filtering out cascading store-path hash renames to highlight the root cause:

```bash
jix why-changed .#pkgA .#pkgB

jix why-changed \
  --expr-a '(import <nixpkgs> {}).hello' \
  --expr-b '((import <nixpkgs> {}).hello).overrideAttrs { MY_FLAG = "changed"; }'

# Also works directly on /nix/store/*.drv paths
jix drv-diff /nix/store/aaa-foo.drv /nix/store/bbb-foo.drv
```

## Evaluator Profiler & Flamegraphs (`--profile` / `--flamegraph`)

Zero runtime overhead when disabled; full visibility when tracking down slow NixOS modules or quadratic list folds:

```bash
# Interactive in-terminal flame explorer (`Tab` Files/Functions/Derivations, `s` sort self/total/calls, `/` search, `e` jump to $EDITOR)
jix eval --profile --tui .#myPkg.outPath

# Top 20 slowest files, thunks/functions, and derivations in your terminal
jix eval --profile .#myPkg.outPath

# Export collapsed stacks (for flamegraph.pl / inferno)
jix eval --flamegraph eval.folded .#myPkg.outPath

# Export native Speedscope JSON (drag-and-drop into https://www.speedscope.app)
jix eval --flamegraph eval.json .#myPkg.outPath
```

## Build Failure Post-Mortem Browser (`jix log --tui`)

Browse recent local derivation build logs from `/nix/var/log/nix/drvs/` (decompressing `.bz2` logs transparently) with phase filtering and direct error jumps:

```bash
# Browse recent build logs interactively (`f` cycle phase, `e`/`n` jump to next error, `/` live search, `p` toggle raw/parsed)
jix log --tui

# Jump straight into a specific package or .drv build log
jix log --tui .#myPkg
jix log .#myPkg --errors-only
```

## Interactive Post-Mortem Debugger (`jix eval --debugger`)

Drop straight into an interactive stack-frame inspector on any evaluation error or infinite recursion (zero overhead when off):

```bash
jix eval --debugger .#brokenPackage
```

Inside the debugger prompt:

- `:bt` — show the call stack with file and line numbers
- `:up` / `:down` — move between stack frames
- `:locals` — inspect local bindings in the current frame
- `:p <expr>` — evaluate an arbitrary Nix expression in the current frame's scope
- `:q` — exit

## Interactive REPL (`jix repl`)

Persistent warm VM REPL with Tab completion (commands, paths, builtins, keywords, local bindings, and live dotted attrsets like `pkgs.lib.<Tab>`) and persistent history:

```bash
jix repl
```

Useful REPL commands: `:l <nixpkgs>`, `:lf .`, `:b <drv>`, `:p <expr>`, `:diff a | b`, `:t <expr>`, `x = expr`.

## Static & Performance Linter (`jix lint`)

Fast AST-based linter (~2–3 ms per repository) with `ariadne` source spans and CI modes:

```bash
jix lint .
jix lint --deny-warnings --json flake.nix default.nix
```

Built-in rules:

| Rule                     | What it catches                                                        |
| ------------------------ | ---------------------------------------------------------------------- |
| `unused-let-binding`     | Unused `let` bindings                                                  |
| `unused-lambda-param`    | Unused function parameters (prefix with `_` to silence)                |
| `redundant-rec`          | `rec { ... }` attrsets that don't reference their own attributes       |
| `unpinned-fetcher`       | Unpinned `fetchTarball` / `fetchGit` / `fetchurl` calls without a hash |
| `perf-store-path-interp` | Accidental `${pkgs.path}` or `${./.}` full-directory NAR copies        |
| `empty-let`              | Empty `let in expr` blocks                                             |

## Dependency-Aware Watch Mode (`jix watch`)

Discovers the exact mutable local files read during evaluation via `TracedVfs` (ignoring immutable `/nix/store/`), watches them, and re-runs cleanly on every save:

```bash
jix watch eval .#myAttr --json
jix watch build .#myPkg
jix watch check . --no-build -j 4
```

## Integrated Nix Language Server (`jix lsp` / `jix-lsp`)

`jix lsp` (also installed as a `jix-lsp` symlink in Nix packages) is a JSON-RPC 2.0 Nix Language Server over stdio powered by `jix-syntax`, `jix-ir`, and warm `jixd`:

- **Diagnostics & quick-fixes:** Real-time parse, compile, `jix lint`, and missing/unexpected/misspelled function call-argument diagnostics with one-click `codeAction` quick-fixes.
- **Semantic tokens (`semanticTokens/full`):** Full semantic highlighting that preserves sub-language syntax injections (e.g., bash, YAML, Python) inside indented `'' ... ''` strings while highlighting `${ ... }` Nix interpolations.
- **NixOS, `nix-darwin` & Home Manager options:** Autocomplete, hover documentation, and declaration go-to-definition across `nixosConfigurations`, `darwinConfigurations`, and `homeConfigurations`.
- **Live evaluated hover & `jpetrucciani/hex` support:** Evaluates hover previews via warm `jixd` (15 s TTL cache + `$/cancelRequest`), resolves `{ hex, ... }:` spells via flake inputs or `.jix-lsp.toml`, chases local `let` aliases, completes call-site `{ ... }` args via `builtins.functionArgs`, jumps to definitions via `unsafeGetAttrPos`, and renders **live Kubernetes YAML hover previews** on `hex` `.build { ... }` / `toYAMLDoc` calls.
- **Refactoring & navigation:** Workspace-wide cross-file `references` and `rename` (with safe `inherit` expansion), `inlayHint`, `flake.nix` ↔ `flake.lock` input go-to-definition, document formatting, and workspace symbols.

### Editor setup

**VS Code** (with Nix IDE extension):

```json
{
  "nix.enableLanguageServer": true,
  "nix.serverPath": "jix-lsp"
}
```

**Zed** (`~/.config/zed/settings.json`):

```json
{
  "lsp": {
    "nil": {
      "binary": {
        "path": "jix-lsp"
      }
    }
  }
}
```

**Neovim** (`nvim-lspconfig` / `vim.lsp.config`):

```lua
vim.lsp.config('jix_lsp', {
  cmd = { 'jix', 'lsp' },
  filetypes = { 'nix' },
  root_markers = { 'flake.nix', 'default.nix', '.git' },
})
vim.lsp.enable('jix_lsp')
```

### Optional `.jix-lsp.toml`

Override flake or `hex` resolution per repository if needed:

```toml
[hex]
flake = "github:jpetrucciani/hex"
```
