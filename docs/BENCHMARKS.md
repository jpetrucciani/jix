# `jix` Generational Performance Report

> **Baseline Reference:** Vanilla `nix-instantiate --eval --strict` (`Nix 2.34.9`) on Linux `x86_64` against real `/etc/nixpkgs-path` (`27.05pre`).
>
> **Methodology:** End-to-end wall-clock process execution time via [scripts/bench.py](../scripts/bench.py) (1 warmup + 5 timed runs, reporting median ms and speedup ratio `nix_ms / jix_ms`). Every benchmark asserts output equivalence with vanilla Nix.

---

## Optimization Generations Overview

| Generation                                                   | Key Changes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| :----------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Gen 0 (Baseline)**                                         | 16-byte tagged `Value`, `HashMap`-indexed `AttrSet`, single-threaded register bytecode VM, basic WHNF strictness.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| **Gen 1 (Compiler Opts)**                                    | Sound parameter strictness inference (`is_param_strict`) eliminating thunks on strict call sites (`fib`, builtins), `Op::TailCall` true TCO frame reuse, compile-time constant folding, direct-slot static attrset compilation (50% fewer regs/`Move`s), inline unboxed `Int`/`Bool` VM fast paths.                                                                                                                                                                                                                                                                                                                         |
| **Gen 2 (NaN-Boxing & SoA)**                                 | **8-byte IEEE-754 NaN-boxed `Value`** (inline 47-bit signed ints + zero-ctx `StringId`, 2× cache density), **Zero-`HashMap` Struct-of-Arrays (SoA) `AttrSet`** (16 keys = 1 L1 cache line, `u32` binary search, linear two-pointer `intersectAttrs`, zero `Drop` cost), lazy `span` loads in `exec_loop`.                                                                                                                                                                                                                                                                                                                   |
| **Gen 3 (Parallel + Pools + Cache)**                         | Flat `FnState` locals + precomputed `base_globals`, flat `ic_table` (eliminating ~30k `Vec` allocs), thin LTO (`codegen-units = 1`), formally verified `FrozenHeap` + `rayon` lock-free parallel thunk forcing (`ThunkForce.tla`), and formally verified VFS-traced `redb` L2 eval cache (`EvalCache.tla`, `--cache`).                                                                                                                                                                                                                                                                                                      |
| **Gen 4 (Optional Cranelift JIT)**                           | Feature-gated Tier 1 Cranelift JIT (`jix-jit`, `--features jit`) compiling hot pure-integer/recursive closures (`HOT_JIT_THRESHOLD = 32`) to native x86_64 machine code (also callable from `rayon` workers), zero-clone `LoadConst`, pre-reserved `Ast` vectors, batch CLI fast-exit.                                                                                                                                                                                                                                                                                                                                      |
| **Gen 5 (Cold `nixpkgs` Stack Opts)**                        | Zero-dependency `FxHasher`/`FxBuildHasher` on `ThreadedRodeo` (16k pre-sized) + compiler/VM maps, packed **40B `Thunk`** (56B→40B) & **24B `Closure`** (40B→24B), shared immutable `ArenaSlice<StringId>` keys (`MakeStaticAttrSet`, `mapAttrs`, key-preserving `//`), shared `with_stack` arena slices, `[Value; 4]` stack builtin args, zero-alloc scratch buffers (`//`, `++`, `intersectAttrs`, `removeAttrs`), zero-`String`-alloc `readDir`/`attrNames`/`attrValues`, `O(n+m)` `CheckNoExtraAttrs`, flat static attrset compilation + empty `{}`/`[]` WHNF elimination, `Arc<str>` source map, lazy `JitEngine` init. |
| **v0.2.5 (Superinstructions + Lazy Flakes + Zero-Write L2)** | 13 data-driven bytecode superinstructions (`CallBuiltin1/2/3` + `O(1)` `BUILTIN_LUT`, `MakeThunk12`/`MakeClosure12`, `LoadUpvalueAttrSelect`, `AttrSelectForce`, `HasAttr`, `AllocThunks`), compact `codec` v5 L1.5 bytecode/readDir store, lock-free zero-write atomic L2 cache, lazy `flake.lock` input thunks (`BuiltinId::LazyFlakeInput`), direct `curl`+NAR virtual-store fetching, and 6-spec `everystate` TLA+ verified concurrency/isolation.                                                                                                                                                                      |
| **v0.2.10 – v0.3.0 (Streaming Archives + Smart Scheduling + VM Scratch Pools)** | Pure-Rust pooled HTTP (`ureq 3` + `rustls`), zero-buffer single-pass streaming `file://` archives (5×–16× less RAM), `is_valid_path` fast path on `path:` flake roots (5.6× faster warm archive), persistent cache for immutable `rev`-pinned `fetchGit`, priority-scheduled & shared-`pkgs` batched `jix flake check`, `x86-64-v3` static musl PGO builds, and stack-array k-way `zipAttrsWith` + pooled VM scratch buffers. |
| **v0.5.0 (Parallel Eval + Value-JIT + Shape PICs + Zero-Copy TOML + Parallel L1.5)** | Full multi-core `ParWorker` (parallel `import`, `derivationStrict`, `builtins.path`/`filterSource`/`storePath`, `readDir`, `toJSON`, `concatMap`/`filter`/`partition`/`groupBy`/`concatStringsSep`, `curried2` fusion, bounded `eval_pool()`, `RwLock<StringContextTable>`, worker arena pooling), Cranelift Value-JIT with 16-byte monomorphic inline shape PICs, zero-copy `fromTOML`, parallel L1.5 cache with `>= 2 KB` threshold + store-root LRU/stale-codec auto-GC, and 21 native `builtins.jix.*` extensions. |

---

## Table 1: Speedup Ratio vs Vanilla Nix (`nix_ms / jix_ms`, higher is better)

_(Each generation was benchmarked side-by-side against `nix-instantiate 2.34.9` in the same run, normalizing out any host CPU frequency scaling.)_

| Benchmark               | Gen 0 (Baseline) | Gen 1 (Compiler) | Gen 2 (NaN-Box + SoA) | Gen 3 Cold (Parallel) | Gen 4 Cold (JIT) | Gen 5 Cold (Full Stack) | v0.2.5 Cold (No Cache) | v0.2.5 Warm (`--cache`) |
| :---------------------- | ---------------: | ---------------: | --------------------: | --------------------: | ---------------: | ----------------------: | ---------------------: | ----------------------: |
| `fib-25`                |            1.33× |            4.27× |                 6.43× |                 4.83× |       **25.67×** |                  23.42× |                 10.49× |              **20.46×** |
| `list-pipeline`         |            4.47× |            6.81× |                 6.96× |                 5.75× |            6.10× |                   5.87× |                  6.37× |              **10.78×** |
| `attrset-heavy`         |            6.41× |            6.37× |             **9.73×** |                 7.60× |            7.03× |                   8.00× |                  4.85× |               **8.67×** |
| `string-json`           |            8.36× |            7.67× |                 5.74× |                 8.52× |            6.77× |                   9.07× |                  6.48× |              **10.27×** |
| `nixpkgs-lib`           |            5.65× |            3.96× |                 5.51× |                 4.70× |            4.31× |                   5.04× |                  3.46× |              **10.89×** |
| `nixpkgs-evalModules`   |            2.97× |            4.02× |                 4.40× |                 3.18× |            3.76× |                   3.81× |                  3.05× |              **11.37×** |
| `nixpkgs-hello-name`    |            0.81× |            0.90× |                 1.31× |                 1.45× |            1.60× |                   1.74× |              **1.80×** |              **73.92×** |
| `nixpkgs-hello-outPath` |            0.61× |            0.74× |                 1.03× |                 1.07× |            1.08× |                   1.34× |              **1.71×** |              **79.82×** |
| `parallel-fanout`       |            0.98× |            3.33× |                 3.53× |                 7.55× |            7.84× |                   9.29× |                  6.68× |              **30.69×** |

---

## Table 2: Absolute End-to-End Median Wall Time (ms, lower is better)

| Benchmark               | Vanilla Nix 2.34.9 | Gen 0 (Baseline) | Gen 5 Cold (Full Stack) | v0.2.5 Cold (No Cache) | v0.2.5 Warm (`--cache`) | Warm Speedup vs Nix |
| :---------------------- | -----------------: | ---------------: | ----------------------: | ---------------------: | ----------------------: | ------------------: |
| `fib-25`                |           47.62 ms |         37.11 ms |                 1.81 ms |                4.54 ms |             **2.36 ms** |          **20.46×** |
| `list-pipeline`         |           25.74 ms |          6.18 ms |                 3.52 ms |                4.04 ms |             **2.33 ms** |          **10.78×** |
| `attrset-heavy`         |           23.06 ms |          4.27 ms |                 2.48 ms |                4.75 ms |             **2.62 ms** |           **8.67×** |
| `string-json`           |           23.94 ms |          3.34 ms |                 2.23 ms |                3.69 ms |             **2.32 ms** |          **10.27×** |
| `nixpkgs-lib`           |           27.64 ms |          5.26 ms |                 4.65 ms |                7.99 ms |             **2.73 ms** |          **10.89×** |
| `nixpkgs-evalModules`   |           30.98 ms |         10.64 ms |                 6.36 ms |               10.16 ms |             **2.43 ms** |          **11.37×** |
| `nixpkgs-hello-name`    |          129.55 ms |        167.79 ms |                66.06 ms |               72.01 ms |             **1.74 ms** |          **73.92×** |
| `nixpkgs-hello-outPath` |          239.44 ms |        395.56 ms |               139.40 ms |          **139.91 ms** |             **2.80 ms** |          **79.82×** |
| `parallel-fanout`       |           79.72 ms |         84.45 ms |                 7.38 ms |               11.93 ms |             **2.62 ms** |          **30.69×** |

> **JIT Compute Showcase (`fib 30`):**
> `jix eval --strict --option cache false --option l15-cache false -E 'let fib = n: if n <= 1 then n else fib (n - 1) + fib (n - 2); in fib 30'`
>
> - **Vanilla Nix 2.34.9:** `290.10 ms`
> - **`jix 0.2.5` (JIT Cold, no cache):** `6.76 ms` (**42.9× faster than vanilla Nix!**)

---

## Table 3: Memory & Arena Footprint (`nixpkgs-hello-outPath`)

| Metric                                       | Gen 0 (16B `Value` + `HashMap` `AttrSet`) | Gen 5 (8B NaN-Boxed `Value` + SoA + Packed `Thunk`/`Closure`) |     Delta |
| :------------------------------------------- | ----------------------------------------: | ------------------------------------------------------------: | --------: |
| `size_of::<Value>()`                         |                                  16 bytes |                                                   **8 bytes** |  **−50%** |
| `size_of::<Thunk>()`                         |                                  56 bytes |                                                  **40 bytes** |  **−29%** |
| `size_of::<Closure>()`                       |                                  40 bytes |                                                  **24 bytes** |  **−40%** |
| `AttrSet` per-entry overhead                 |            24 B + ~32 B `HashMap` (~56 B) | **12 B** (`4B StringId + 8B Value`, 0 `HashMap`, shared keys) |  **−79%** |
| `BumpArena` footprint (`hello.outPath`)      |                                 128.00 MB |                                                  **64.00 MB** |  **−50%** |
| Teardown (`Drop`) overhead (`hello.outPath`) |          ~157 ms (60,530 `HashMap` frees) |                  **< 1 ms** (zero `HashMap`s + fast CLI exit) | **−99%+** |

---

## Table 4: Real-World Flake, NixOS, Darwin & Nix-less Benchmarks (`v0.2.5` vs Nix 2.34.9)

Evaluated against [`github:jpetrucciani/nix`](https://github.com/jpetrucciani/nix) (`x86_64-linux`, `jix 0.2.5 --release --features jit` vs upstream `nix 2.34.9`, median wall-clock ms). Every workload asserted **100% bit-for-bit identical output** (`outPath`, `drvPath`, or JSON) across cold, warm L1.5, `--daemon`, `--cache`, and `JIX_NO_NIX=1`:

| Workload                                      |  Nix 2.34.9 |  `jix` Cold (No Cache) |        `jix` Warm L1.5 | `jix --daemon` _(mutable flake)_ | `jix --cache` _(warm L2)_ | Parity |
| :-------------------------------------------- | ----------: | ---------------------: | ---------------------: | -------------------------------: | ------------------------: | :----: |
| `getFlake` (locked inputs)                    |    695.3 ms |      **4.3 ms** (162×) |      **4.0 ms** (174×) |                **3.6 ms** (193×) |        **2.28 ms** (305×) | EXACT  |
| `pkgs.hello.outPath`                          |  1,276.5 ms |   **158.5 ms** (8.05×) |   **159.6 ms** (8.00×) |             **118.9 ms** (10.7×) |        **2.67 ms** (478×) | EXACT  |
| `pkgs.zaddy.zaddyPlugins`                     |    872.2 ms |    **99.1 ms** (8.80×) |   **110.8 ms** (7.87×) |              **72.1 ms** (12.1×) |        **3.12 ms** (280×) | EXACT  |
| `lib.overlayDelta.x86_64-linux`               |    922.6 ms |   **118.5 ms** (7.79×) |   **116.9 ms** (7.89×) |               **97.9 ms** (9.4×) |        **2.75 ms** (335×) | EXACT  |
| `pkgs.vllm.drvPath` (`uv2nix`)                |  4,446.5 ms |   **786.5 ms** (5.65×) |   **825.9 ms** (5.38×) |             **746.9 ms** (5.95×) |      **3.69 ms** (1,205×) | EXACT  |
| `lib.customPackageDrvPaths` (all custom pkgs) | 11,791.1 ms | **3,667.5 ms** (3.21×) | **2,886.3 ms** (4.09×) |                                — |      **4.28 ms** (2,755×) | EXACT  |
| macOS `nix-darwin` `pluto` `system.drvPath`   |  9,876.4 ms | **3,238.0 ms** (3.05×) | **3,387.8 ms** (2.92×) |                                — |      **3.80 ms** (2,599×) | EXACT  |
| Full NixOS `voyager` `toplevel.drvPath`       | 13,168.0 ms | **4,808.2 ms** (2.74×) | **4,421.2 ms** (2.98×) |                                — |      **3.68 ms** (3,578×) | EXACT  |
| Nix-less `JIX_NO_NIX=1` (`cfg#hello.outPath`) |  1,276.5 ms |                      — |   **156.2 ms** (8.17×) |                                — |                         — | EXACT  |
| Dev-env (`default.nix` vs `nix-shell`)        |  6,503.8 ms | **4,093.3 ms** (1.59×) |                      — |                                — |      **2.53 ms** (2,566×) |   —    |

---

## Table 5: Real-World Flake Check, Archive & Parity Benchmarks (`v0.2.10+` vs Nix 2.34.9)

Measured on `voyager` (`x86_64-linux`) against `~/cfg` (`150` flake outputs across `10` NixOS hosts, `117` custom packages including `uv2nix`, and `22` locked archive inputs):

| Workload | Nix 2.34.9 | `jix` (`0.2.10+`) | Speedup vs Nix | Notes / Parity |
| :-- | --: | --: | --: | :-- |
| `nixosConfigurations.terra` `.drv` (GRUB + ZFS) | 11.33s | **4.82s** | **2.35×** | 100% byte-for-byte `.drv` match |
| `nixosConfigurations.polaris` `.drv` | 14.89s | **3.72s** (warm L1.5) | **4.00×** | 100% byte-for-byte `.drv` match |
| `lib.customPackageDrvPaths` (117 pkgs, warm L1.5) | 9.17s | **1.76s** (`0.004s` L2) | **5.21×** (>2,200× L2) | 117/117 exact `.drv` match |
| `flake check --no-build` (150 outputs) | 10.89s (warm) | **6.64s** (warm) / **7.06s** (cold) | **1.64×** | 150/150 PASS |
| `flake archive --to file://` (`path:`, 22 paths, 142 MB) | 2.80s cold / 0.53s warm | **1.00s** cold / **0.11s** warm | **2.80× cold / 4.8× warm** | 78 MB / 21 MB peak RSS, 22/22 narinfos |
| `flake archive --to file://` (`.`, Git-filtered, 97 MB) | 2.14s cold / 0.055s warm | **0.87s** cold / **0.014s** warm | **2.46× cold / 3.9× warm** | 69 MB / 19 MB peak RSS |

---

## Table 6: 4-Way Evaluator Comparison (`jix 0.4.1` vs Nix 2.34.9 vs Lix 2.95.4 vs Snix)

Measured side-by-side on `voyager` (`x86_64-linux`), median end-to-end process wall-clock time (1 warmup + 3–5 runs, clean temp `JIX_CACHE_DIR`). **Snix** was built from `git.snix.dev/snix/snix` (`2de54893`, `--release --no-default-features --features mimalloc`); **Lix** is `nixpkgs#lix` (`2.95.4`); **`jix 0.4.1`** is `--release --features jit`. Every benchmark asserted exact output parity with Nix 2.34.9.

### Core Language & `nixpkgs` (`nix-instantiate` / `snix-eval` / `jix eval`)

| Benchmark | Nix 2.34.9 | Lix 2.95.4 | Snix (HEAD) | `jix 0.4.1` Cold _(no cache)_ | `jix` L2 (`--cache`) | `jix` Cold Speedup _(vs Nix / Lix / Snix)_ |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `fib-25` | 42.48 ms | 36.57 ms | 297.62 ms | **3.00 ms** | **2.44 ms** | **14.2×** / **12.2×** / **99.2×** |
| `fib-30` | 259.40 ms | 244.59 ms | 3,770.30 ms | **13.37 ms** | **11.08 ms** | **19.4×** / **18.3×** / **282.0×** |
| `list-pipeline` | 34.08 ms | 28.20 ms | 41.78 ms | **5.88 ms** | **5.38 ms** | **5.8×** / **4.8×** / **7.1×** |
| `attrset-heavy` | 30.56 ms | 28.75 ms | 34.23 ms | **7.01 ms** | **4.66 ms** | **4.4×** / **4.1×** / **4.9×** |
| `string-json` | 41.56 ms | 25.55 ms | 24.62 ms | **5.98 ms** | **5.27 ms** | **6.9×** / **4.3×** / **4.1×** |
| `parallel-fanout` | 106.36 ms | 93.28 ms | 830.00 ms | **15.92 ms** | **4.29 ms** | **6.7×** / **5.9×** / **52.1×** |
| `nixpkgs-lib` | 43.18 ms | 38.56 ms | 32.56 ms | **9.46 ms** | **3.70 ms** | **4.6×** / **4.1×** / **3.4×** |
| `nixpkgs-evalModules` | 32.91 ms | 27.91 ms | 45.14 ms | **11.15 ms** | **3.45 ms** | **3.0×** / **2.5×** / **4.0×** |
| `nixpkgs-hello-name` | 159.40 ms | 180.33 ms | 263.71 ms | **69.95 ms** | **3.35 ms** | **2.3×** / **2.6×** / **3.8×** |
| `nixpkgs-hello-outPath` | 210.00 ms | 208.35 ms | 724.86 ms | **138.90 ms** | **3.76 ms** | **1.51×** / **1.50×** / **5.22×** |
| `nixpkgs-ripgrep-outPath` | 375.91 ms | 375.28 ms | 1,302.41 ms | **230.39 ms** | **7.89 ms** | **1.63×** / **1.63×** / **5.65×** |
| `nixpkgs-python3-outPath` | 500.20 ms | 501.61 ms | 2,069.32 ms | **349.61 ms** | **7.68 ms** | **1.43×** / **1.43×** / **5.92×** |

### Real-World Flakes, NixOS & `nix-darwin` (`~/cfg`, 100% Bit-for-Bit Parity)

_(Snix does not yet implement flakes / `builtins.getFlake`.)_

| Workload (`~/cfg`) | Nix 2.34.9 | Lix 2.95.4 | `jix 0.4.1` Cold | `jix` Warm L1.5 | `jix` Warm L2 | Best Cold/L1.5 Speedup _(vs Nix / Lix)_ |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `cfg#hello.outPath` | 1,168.79 ms | 1,279.76 ms | **218.31 ms** | **215.84 ms** | **5.18 ms** | **5.4×** / **5.9×** _(L2: 226×)_ |
| `cfg#lib.overlayDelta.x86_64-linux` | 815.40 ms | 810.73 ms | **108.20 ms** | **100.96 ms** | **4.69 ms** | **8.1×** / **8.0×** _(L2: 174×)_ |
| `cfg#lib.customPackageDrvPaths` | 20,443.84 ms | 21,610.93 ms | **4,680.21 ms** | **4,476.15 ms** | **5.81 ms** | **4.6×** / **4.8×** _(L2: 3,519×)_ |
| `cfg#nixosConfigurations.terra` `.drv` | 12,158.50 ms | 19,238.08 ms | **6,076.00 ms** | **5,055.11 ms** | **5.20 ms** | **2.4×** / **3.8×** _(L2: 2,338×)_ |
| `cfg#nixosConfigurations.voyager` `.drv` | 10,444.78 ms | 17,543.81 ms | **3,934.29 ms** | **3,923.79 ms** | **5.53 ms** | **2.7×** / **4.5×** _(L2: 1,889×)_ |
| `cfg#darwinConfigurations.pluto` `.drv` | 7,942.89 ms | 14,274.37 ms | **2,731.95 ms** | **2,752.59 ms** | **4.88 ms** | **2.9×** / **5.2×** _(L2: 1,628×)_ |
| `flake check --no-build` (`~/cfg`) | 12,168.47 ms | 14,624.65 ms | **7,107.50 ms** | **7,408.60 ms** | — | **1.71×** / **2.06×** |

---

## Table 7: `v0.5.0` vs `v0.4.2` & Upstream Nix 2.34.9 (Full Parallel Evaluator + Value-JIT + Parallel L1.5)

Measured on `voyager` (`x86_64-linux`, AMD Ryzen Threadripper 9960X), median end-to-end process wall-clock time (`jix 0.5.0 --release --features jit` vs `jix 0.4.2` and upstream `nix 2.34.9`). Every single workload asserted **100% bit-for-bit identical output & `.drv` hashes** against upstream Nix:

| Workload | Nix 2.34.9 | `jix 0.4.2` | **`jix 0.5.0`** | Gain vs `0.4.2` | Speedup vs Nix | Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | :----: |
| Full NixOS `voyager` `toplevel.drvPath` *(cold, no cache)* | 12,102.2 ms | 3,410.7 ms | **1,979.0 ms** *(1,891.9 min L1.5)* | **1.72× (−42%)** | **6.12×** | EXACT |
| Heavy `buildEnv` (`medable/ops/default.nix`, warm tb, L2 miss) | 17,677.9 ms | *(error)* | **1,535.7 ms** *(1,379.1 min)* | **Fixed** | **11.5×–12.8×** | EXACT |
| `jix` `buildEnv` (`default.nix`, warm tb, warm L1.5, L2 miss) | 5,048.4 ms | ~3,600 ms | **986.3 ms** *(941.7 min; ~2.6 ms L2)* | **Sub-1s median** | **5.12×–5.36×** | EXACT |
| `jix` `buildEnv` (`default.nix`, cold tarball, no cache) | 5,048.4 ms | 3,632.2 ms | **3,232.1 ms** | **1.12× (−400 ms)** | **1.56×** | EXACT |
| `oxalica/lib/rust-bin.nix` *(zero-copy TOML)* | — | 322.3 ms | **199.6 ms** | **1.61× (−123 ms)** | — | EXACT |
| `nixpkgs-hello-outPath` *(cold, no cache)* | 204.9 ms | 117.7 ms | **121.5 ms** | ~flat | **1.69×** | EXACT |
| `nixpkgs-python3-outPath` *(cold, no cache)* | 220.6 ms | 131.9 ms | **141.3 ms** | ~flat | **1.56×** | EXACT |
| `nixpkgs-evalModules` *(cold, no cache)* | 23.5 ms | 8.3 ms | **9.1 ms** | ~flat | **2.58×** | EXACT |
| `attrset-heavy` *(cold, no cache)* | 20.1 ms | 4.2 ms | **4.6 ms** *(3.5 peak)* | ~flat | **4.39×** | EXACT |
| `builtins.jix` 100 K8s docs (`toYAMLDocs` + `fromYAMLDocs`) | *(needs IFD)* | — | **7.55 ms** *(~2 ms eval)* | **New** | — | — |

---

## Reproducing Benchmarks

```bash
# Standalone parallel bytecode VM (zero Cranelift dependency)
cargo build --release -p jix-cli
python3 scripts/bench.py cold_standalone

# With optional Tier 1 Cranelift JIT enabled
cargo build --release -p jix-cli --features jit
python3 scripts/bench.py cold_jit

# Warm persistent VFS-traced L2 cache (`redb`)
JIX_CACHE_DIR=/tmp/jix-bench-cache python3 scripts/bench.py warm_cache --cache
```

Raw per-generation JSON snapshots are archived in [`benchmarks/`](../benchmarks/).
