# `jix` Generational Performance Report

> **Baseline Reference:** Vanilla `nix-instantiate --eval --strict` (`Nix 2.34.9`) on Linux `x86_64` against real `/etc/nixpkgs-path` (`27.05pre`).
>
> **Methodology:** End-to-end wall-clock process execution time via [scripts/bench.py](../scripts/bench.py) (1 warmup + 5 timed runs, reporting median ms and speedup ratio `nix_ms / jix_ms`). Every benchmark asserts output equivalence with vanilla Nix.

---

## Optimization Generations Overview

| Generation                            | Key Changes                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| :------------------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Gen 0 (Baseline)**                  | 16-byte tagged `Value`, `HashMap`-indexed `AttrSet`, single-threaded register bytecode VM, basic WHNF strictness.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| **Gen 1 (Compiler Opts)**             | Sound parameter strictness inference (`is_param_strict`) eliminating thunks on strict call sites (`fib`, builtins), `Op::TailCall` true TCO frame reuse, compile-time constant folding, direct-slot static attrset compilation (50% fewer regs/`Move`s), inline unboxed `Int`/`Bool` VM fast paths.                                                                                                                                                                                                                                                                                                                         |
| **Gen 2 (NaN-Boxing & SoA)**          | **8-byte IEEE-754 NaN-boxed `Value`** (inline 47-bit signed ints + zero-ctx `StringId`, 2× cache density), **Zero-`HashMap` Struct-of-Arrays (SoA) `AttrSet`** (16 keys = 1 L1 cache line, `u32` binary search, linear two-pointer `intersectAttrs`, zero `Drop` cost), lazy `span` loads in `exec_loop`.                                                                                                                                                                                                                                                                                                                   |
| **Gen 3 (Parallel + Pools + Cache)**  | Flat `FnState` locals + precomputed `base_globals`, flat `ic_table` (eliminating ~30k `Vec` allocs), thin LTO (`codegen-units = 1`), formally verified `FrozenHeap` + `rayon` lock-free parallel thunk forcing (`ThunkForce.tla`), and formally verified VFS-traced `redb` L2 eval cache (`EvalCache.tla`, `--cache`).                                                                                                                                                                                                                                                                                                      |
| **Gen 4 (Optional Cranelift JIT)**    | Feature-gated Tier 1 Cranelift JIT (`jix-jit`, `--features jit`) compiling hot pure-integer/recursive closures (`HOT_JIT_THRESHOLD = 32`) to native x86_64 machine code (also callable from `rayon` workers), zero-clone `LoadConst`, pre-reserved `Ast` vectors, batch CLI fast-exit.                                                                                                                                                                                                                                                                                                                                      |
| **Gen 5 (Cold `nixpkgs` Stack Opts)** | Zero-dependency `FxHasher`/`FxBuildHasher` on `ThreadedRodeo` (16k pre-sized) + compiler/VM maps, packed **40B `Thunk`** (56B→40B) & **24B `Closure`** (40B→24B), shared immutable `ArenaSlice<StringId>` keys (`MakeStaticAttrSet`, `mapAttrs`, key-preserving `//`), shared `with_stack` arena slices, `[Value; 4]` stack builtin args, zero-alloc scratch buffers (`//`, `++`, `intersectAttrs`, `removeAttrs`), zero-`String`-alloc `readDir`/`attrNames`/`attrValues`, `O(n+m)` `CheckNoExtraAttrs`, flat static attrset compilation + empty `{}`/`[]` WHNF elimination, `Arc<str>` source map, lazy `JitEngine` init. |

---

## Table 1: Speedup Ratio vs Vanilla Nix (`nix_ms / jix_ms`, higher is better)

_(Each generation was benchmarked side-by-side against `nix-instantiate 2.34.9` in the same run, normalizing out any host CPU frequency scaling.)_

| Benchmark               | Gen 0 (Baseline) | Gen 1 (Compiler) | Gen 2 (NaN-Box + SoA) | Gen 3 Cold (Parallel) | Gen 4 Cold (JIT) | Gen 5 Cold (Full Stack) | Gen 5 Warm (`--cache`) |
| :---------------------- | ---------------: | ---------------: | --------------------: | --------------------: | ---------------: | ----------------------: | ---------------------: |
| `fib-25`                |            1.33× |            4.27× |                 6.43× |                 4.83× |       **25.67×** |              **23.42×** |                  9.55× |
| `list-pipeline`         |            4.47× |            6.81× |             **6.96×** |                 5.75× |            6.10× |                   5.87× |                  5.28× |
| `attrset-heavy`         |            6.41× |            6.37× |             **9.73×** |                 7.60× |            7.03× |               **8.00×** |                  5.61× |
| `string-json`           |            8.36× |            7.67× |                 5.74× |                 8.52× |            6.77× |               **9.07×** |                  5.46× |
| `nixpkgs-lib`           |            5.65× |            3.96× |                 5.51× |                 4.70× |            4.31× |               **5.04×** |              **6.38×** |
| `nixpkgs-evalModules`   |            2.97× |            4.02× |                 4.40× |                 3.18× |            3.76× |               **3.81×** |              **5.06×** |
| `nixpkgs-hello-name`    |            0.81× |            0.90× |                 1.31× |                 1.45× |            1.60× |               **1.74×** |             **23.68×** |
| `nixpkgs-hello-outPath` |            0.61× |            0.74× |                 1.03× |                 1.07× |            1.08× |               **1.34×** |             **36.29×** |
| `parallel-fanout`       |            0.98× |            3.33× |                 3.53× |                 7.55× |            7.84× |               **9.29×** |             **21.11×** |

---

## Table 2: Absolute End-to-End Median Wall Time (ms, lower is better)

| Benchmark               | Vanilla Nix 2.34.9 | Gen 0 (Baseline) | Gen 4 Cold (JIT) | Gen 5 Cold (Full Stack) | Gen 5 Warm (`--cache`) | Gen 0 → Gen 5 Cold Improvement |
| :---------------------- | -----------------: | ---------------: | ---------------: | ----------------------: | ---------------------: | -----------------------------: |
| `fib-25`                |           42.32 ms |         37.11 ms |          1.77 ms |             **1.81 ms** |                4.12 ms |              **20.50× faster** |
| `list-pipeline`         |           20.68 ms |          6.18 ms |          3.96 ms |             **3.52 ms** |                4.17 ms |               **1.76× faster** |
| `attrset-heavy`         |           19.86 ms |          4.27 ms |          3.35 ms |             **2.48 ms** |                3.85 ms |               **1.72× faster** |
| `string-json`           |           20.24 ms |          3.34 ms |          3.22 ms |             **2.23 ms** |                3.93 ms |               **1.50× faster** |
| `nixpkgs-lib`           |           23.42 ms |          5.26 ms |          5.94 ms |             **4.65 ms** |            **3.70 ms** |               **1.13× faster** |
| `nixpkgs-evalModules`   |           24.23 ms |         10.64 ms |          7.04 ms |             **6.36 ms** |            **4.82 ms** |               **1.67× faster** |
| `nixpkgs-hello-name`    |          114.95 ms |        167.79 ms |         72.92 ms |            **66.06 ms** |            **4.74 ms** |               **2.54× faster** |
| `nixpkgs-hello-outPath` |          186.52 ms |        395.56 ms |        183.66 ms |           **139.40 ms** |            **5.29 ms** |               **2.84× faster** |
| `parallel-fanout`       |           68.56 ms |         84.45 ms |          9.60 ms |             **7.38 ms** |            **3.45 ms** |              **11.44× faster** |

> **JIT Compute Showcase (`fib 30`):**
> `jix diff -E 'let fib = n: if n <= 1 then n else fib (n - 1) + fib (n - 2); in fib 30'`
>
> - **Vanilla Nix 2.34.9:** `269.76 ms`
> - **`jix` (Gen 4 JIT Cold):** `3.69 ms` (**73.1× faster than vanilla Nix!**)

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
