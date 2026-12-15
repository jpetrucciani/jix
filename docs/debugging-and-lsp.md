# Debugging, Profiling & LSP

## Semantic Rebuild Root-Cause Analyzer (`jix why-rebuild`)

Answers _"Why did this flake bump or edit trigger a rebuild?"_ before building anything — flipping traditional top-down `nix-diff` output upside down into a **bottom-up list of root causes ranked by blast radius and uncached impact**:

- **Zero-friction defaults:** `jix why-rebuild .#myPkg` automatically compares against git `HEAD` (when dirty) or `HEAD~1` (when clean); `jix why-rebuild` with no args compares `./result` (or git `HEAD`) against `.#default` or the local NixOS/`nix-darwin` host config; two args accept any mix of `.drv`, `./result`, `/run/current-system`, flake installables, or `.nix` files.
- **Version-aware pairing & noise filtering:** Pairs upgraded dependencies by parsed `pname` (e.g. `openssl-3.4.0` → `openssl-3.4.1`) and strips cascading store-path hash renames so only the real leaf root causes are blamed.
- **In-memory `inputSrcs` content & byte diffs:** Diffs paired `inputSrcs` files and directories (from in-memory `pending_text_files` / `pending_store_paths`, `virtual_store_mounts`, or `/nix/store`) down to changed lines, executable bit flips, or exact first differing byte offsets on binaries — and flags non-code files (`README.md`, `result`, `flake.lock`) polluting unfiltered `./.` sources.
- **Binary-cache blast radius:** Probes local `/nix/store` and configured substituters in parallel to show how many invalidated derivations are **uncached** alongside the shortest invalidation chain (`root → ... → target`).

```bash
# Auto-compare working tree against HEAD (or HEAD~1 if clean)
jix why-rebuild .#myPkg

# Interactive split-pane TUI explorer (`j/k` navigate, `J/K` scroll detail, `/` search, `s` sort, `e` open in $EDITOR)
jix why-rebuild --tui .#myPkg

# Compare against a specific branch/commit or realized symlink
jix why-rebuild --base origin/main .#nixosConfigurations.voyager
jix why-rebuild ./result .#myPkg

# GitHub/GitLab PR-comment Markdown with collapsible <details> root-cause diffs
jix why-rebuild --base origin/main --markdown .#default

# Machine-readable JSON for CI tooling (skip cache probes with --no-cache-check)
jix why-rebuild --base origin/main --json .#default
```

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

Built-in rules (shared with `jix lsp`):

| Rule                     | Severity | What it catches                                                                |
| ------------------------ | -------- | ------------------------------------------------------------------------------ |
| `unused-let-binding`     | warning  | Unused `let` bindings, including transitively dead binding chains              |
| `unused-lambda-param`    | warning  | Unused single-arg or `{ ... }:` function parameters (prefix `_` to silence)    |
| `unused-at-param`        | warning  | Unused `args@{ ... }:` pattern bindings                                        |
| `unused-flake-input`     | warning  | `flake.nix` inputs declared in `inputs` but never referenced in `outputs`      |
| `unreachable-branch`     | warning  | Dead `if true`, `if false`, and `lib.mkIf false { ... }` branches              |
| `redundant-rec`          | warning  | `rec { ... }` attrsets that don't reference their own attributes               |
| `unpinned-fetcher`       | warning  | Unpinned `fetchTarball` / `fetchGit` / `fetchurl` calls without a hash         |
| `placeholder-hash`       | warning  | Placeholder hashes (`lib.fakeHash`, `""`, `sha256-AAAA...`) in FOD attributes  |
| `nested-with`            | warning  | Nested `with a; with b; ...` blocks where attribute lookup can be ambiguous    |
| `impure-search-path`     | warning  | Impure `<nixpkgs>` search paths used inside a flake repository                 |
| `legacy-let`             | warning  | Deprecated `let { body = ...; }` syntax                                        |
| `perf-store-path-interp` | warning  | Accidental `${pkgs.path}` or `${./.}` full-directory NAR copies                |
| `empty-let`              | warning  | Empty `let in expr` blocks                                                     |
| `shadowed-variable`      | hint     | Lexical shadowing of outer `let`/parameter bindings (advisory; won't fail CI)  |

## Dependency-Aware Watch Mode (`jix watch`)

Discovers the exact mutable local files read during evaluation via `TracedVfs` (ignoring immutable `/nix/store/`), watches them, and re-runs cleanly on every save:

```bash
jix watch eval .#myAttr --json
jix watch build .#myPkg
jix watch check . --no-build -j 4
```

## Integrated Nix Language Server (`jix lsp` / `jix-lsp`)

`jix lsp` (also installed as a `jix-lsp` symlink in Nix packages) is a JSON-RPC 2.0 Nix Language Server over stdio powered by `jix-syntax`, `jix-ir`, and warm `jixd` (auto-started in the background with a 30-minute idle timeout when an editor launches `jix lsp`; set `JIX_LSP_NO_DAEMON=1` to disable):

- **Diagnostics, dimming & quick-fixes:** Real-time parse, multi-error `undefined-variable` (with fuzzy "did you mean" fixes), static operator/condition `type-mismatch`, `missing-flake-input`, `duplicate-attr` (with clickable `relatedInformation` jump to first definition), `missing-path`, `jix lint` (including transitive dead `let` chains) + statix/deadnix-style hints (`unused-lambda-param`, `unused-ellipsis-param`, `unused-at-param`, `unused-flake-input`, `unreachable-branch`, `manual-inherit`, `bool-comparison`, `redundant-if-bool`, `shadowed-variable`) with dimmed `Unnecessary` tags, Nix safety warnings (`nested-with`, `impure-search-path` inside flakes, deprecated `legacy-let` with strikethrough, `placeholder-hash` on `lib.fakeHash`/`""`), live batched NixOS/`nix-darwin`/Home Manager option validation (`unknown-option`, `option-type-mismatch`, `deprecated-option` with strikethrough), live batched nixpkgs `meta.broken` / `meta.insecure` / `meta.unfree` warnings, missing/unexpected/misspelled call-site argument diagnostics, and one-click `codeAction` quick-fixes including **`Fix with jix fix-hash`** (`jix.fixHash`).
- **Clickable Code Lenses & inline color swatches:** `textDocument/codeLens` renders clickable **`⚡ Auto-update <attr> with jix fix-hash`** links right above placeholder hashes and **`▶ Eval` / `🔨 Build`** lenses on `flake.nix` outputs (`jix.evalTarget` / `jix.buildTarget` with `$/progress` reporting); `textDocument/documentColor` & `colorPresentation` render interactive color picker swatches for hex (`#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`) and `rgb(...)`/`rgba(...)` strings across themes and `'' ... ''` config blocks.
- **Semantic tokens (`semanticTokens/full`):** Full semantic highlighting that preserves sub-language syntax injections (e.g., bash, YAML, Python) inside indented `'' ... ''` strings while highlighting `${ ... }` Nix interpolations.
- **NixOS, `nix-darwin` & Home Manager options:** Autocomplete (including `bool`, `enum`, and `nullOr` option values), hover documentation, declaration go-to-definition, and live option validation across `nixosConfigurations`, `darwinConfigurations`, and `homeConfigurations`.
- **Rich static + live hover, `with pkgs;` & `jpetrucciani/hex` support:** Static hover & completions work offline for local nested attrsets (`cfg.`, `cfg.server.`), cross-file `import ./lib.nix` exports, `with` scopes, relative `./` / `../` paths, `#` and RFC 145 `/** ... */` docblocks, inferred types, RHS snippets, and parameter defaults. With `jixd`, evaluates live hover previews (15 s TTL cache without negative-caching warmup timeouts), enriches `nixpkgs.lib.*` / `with pkgs;` hovers with upstream RFC 145 docblocks, resolves `{ hex, ... }:` spells via flake inputs or `.jix-lsp.toml`, chases local `let` aliases, completes call-site `{ ... }` args via `builtins.functionArgs`, jumps to definitions via `unsafeGetAttrPos`, and renders **live Kubernetes YAML hover previews** on `hex` `.build { ... }` / `toYAMLDoc` calls.
- **IDE navigation, refactoring & protocol polish:** Lexically scoped local, `with`, nested attrset, cross-file `import ./lib.nix`, and `flake.nix` ↔ `flake.lock` go-to-definition; workspace-wide cross-file `references` and `rename` (with safe `inherit` expansion); `documentHighlight`; `signatureHelp`; hierarchical `documentSymbol` outline & breadcrumbs; `foldingRange`; `selectionRange`; clickable `documentLink`s; `inlayHint` + lazy `inlayHint/resolve` tooltips (`let` types, `flake.nix` lock-revision/date/`narHash` details, and nested-`with` origin hints); incremental sync (`change: 2`); async `$/cancelRequest` + debounced background diagnostics; `$/progress` warmup & command reporting; dynamic `didChangeWatchedFiles` registration; `initializationOptions` / `didChangeConfiguration` settings (`flake`, `host`, `homeUser`, `formatter`, `inlayHints`, `codeLens`, `colorSwatches`, `lint`, `autoStartDaemon`, `bindings`); and document formatting.

### Editor setup

**VS Code & Cursor** (with `jnoortheen.nix-ide`):

```json
{
  "nix.enableLanguageServer": true,
  "nix.serverPath": "jix-lsp"
}
```

**Zed** (`~/.config/zed/settings.json`):

```json
{
  "languages": {
    "Nix": {
      "language_servers": ["nixd", "!nil"]
    }
  },
  "lsp": {
    "nixd": {
      "binary": {
        "path": "jix",
        "arguments": ["lsp"]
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

Override flake, host, or custom parameter bindings per repository if needed:

```toml
flake = "."
host = "voyager"

[bindings]
hex = "github:jpetrucciani/hex#packages.<sys>.deps.hex"
```
