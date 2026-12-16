---
layout: home

hero:
  name: jix
  text: Fast Rust Nix evaluator & flake CLI
  tagline: Bit-for-bit binary-cache hash parity with upstream Nix, paired with fast direnv shells, parallel S3/R2 cache pushing, an LSP, a linter, comma, and an ncdu-style GC TUI in one static binary.
  image:
    src: /jix.svg
    alt: jix
  actions:
    - theme: brand
      text: Get Started
      link: /getting-started
    - theme: alt
      text: CI & Binary Caches
      link: /flakes-and-ci
    - theme: alt
      text: View on GitHub
      link: https://github.com/jpetrucciani/jix

features:
  - icon: ⚡
    title: 5–12× Faster Cold, ~2 ms Cached
    details: Multi-core parallel bytecode VM, Cranelift Value-JIT with inline shape PICs, zero-copy TOML, native builtins.jix.* extensions, auto-GC'd redb L1.5 cache, zero-write L2 eval cache, and resident warm daemon (jixd).
    link: /eval-and-daemon
    linkText: Eval, daemon & caches
  - icon: 📦
    title: 100% Binary-Cache Hash Parity
    details: drvPath and outPath match upstream Nix bit-for-bit across nixpkgs, uv2nix, nix-darwin, and NixOS. Reuses your local or remote ssh-ng:// nix-daemon directly.
    link: /BENCHMARKS
    linkText: See benchmarks
  - icon: 🐚
    title: ~2 ms direnv & Dev Shells
    details: Drop-in use jix (or JIX_OVERRIDE_DIRENV=1 for use nix / use flake) supporting mkShell, buildEnv, GC-safe indirect roots, and jix build --dev / push --dev.
    link: /direnv-and-shells
    linkText: Set up direnv
  - icon: 🚀
    title: Built for CI & Binary Caches
    details: Parallel jix push (S3/R2, file://, Cachix, ssh-ng://) with live progress and Ed25519 signing, parallel flake check --no-build, flake archive --to, shareable L1.5 cache bundles, and Nix-less JIX_NO_NIX=1 eval.
    link: /flakes-and-ci
    linkText: CI & caching guide
  - icon: 🧹
    title: System, Profiles, Fleet & Store TUI
    details: Full nix profile & CLI conformance (fmt, path-info, hash, store verify, copy, nar, registry), Colmena-compatible hive.nix & NixOS/nix-darwin flake.fleet manager, rebuilds with --plan, diff-closures --tui, ncdu-style jix gc --tui, and jix size --tui.
    link: /system-and-store
    linkText: System & store tools
  - icon: 🔍
    title: LSP, Linter, Profiler & Debugger
    details: Built-in jix-lsp with NixOS/Home Manager options and live evaluated hover, AST linter, Speedscope flamegraphs, interactive --debugger, why-changed drv diffs, and jix , (comma).
    link: /debugging-and-lsp
    linkText: Editor & debugging tools
---

### Quick Install

```bash
# Static musl Linux x86_64 binary (~200 ms download, zero Nix closure)
VER=$(curl -fsSL https://static.g7c.us/jix/latest)
curl -fsSL "https://static.g7c.us/jix/${VER}/bin/x86_64-linux/jix" -o ~/.local/bin/jix
chmod +x ~/.local/bin/jix

# Or with Nix
nix profile install github:jpetrucciani/jix
```

### Daily Commands at a Glance

```bash
jix eval --raw .#packages.x86_64-linux.default.outPath
jix build .#pkgA .#pkgB --keep-going -L
jix profile add nixpkgs#ripgrep && jix profile upgrade --all
jix fmt --check .
jix store verify -r /run/current-system
jix push --progress=auto -j 8 --to s3://my-bucket .#default
jix flake check --no-build -j 8 .
jix flake archive --to s3://my-bucket .
jix fleet apply -f ./hive.nix --on avalon
jix why-changed .#pkgA .#pkgB
jix gc --tui
jix rebuild switch --flake .#voyager --plan
jix , jq --version
```

[Read the Getting Started guide →](/getting-started)
