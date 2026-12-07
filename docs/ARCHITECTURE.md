# Architecture Deep-Dive (Phase 1–2)

## Workspace Crate Layout

```text
jix/
├── Cargo.toml
├── flake.nix
├── tla/
│   └── ThunkForce.tla        # TLA+ model of lock-free parallel thunk forcing
└── crates/
    ├── jix-arena/            # [unsafe allowed] Thread-local bump arenas & string interning
    ├── jix-value/            # [unsafe allowed] Compact Value, Thunk, AttrSet, StringContext
    ├── jix-syntax/           # [#![forbid(unsafe_code)]] Zero-copy lexer, parser, spans
    ├── jix-ir/               # [#![forbid(unsafe_code)]] Desugaring, strictness analysis, bytecode emitter
    ├── jix-vm/               # [#![forbid(unsafe_code)]] Register bytecode VM, builtins, parallel scheduler
    ├── jix-cache/            # [#![forbid(unsafe_code)]] VFS tracing, redb eval cache, shell cache, lazy NAR/tar
    ├── jix-jit/              # [unsafe allowed, optional] Cranelift JIT backend
    └── jix-cli/              # [#![forbid(unsafe_code)]] CLI, profiler, diffing, streaming .drv, replay
```

## Core Data Structures

### 1. Compact `Value` (Phase 1: 16-byte Tagged Enum -> Phase 2: 8-byte NaN-boxed)

Starting with a 16-byte `#[repr(C)]` tagged enum in Phase 1 keeps debugging simple and Miri-clean, with a clean abstraction boundary in `jix-value` to swap to 8-byte NaN-boxing in Phase 2:

```rust
#[derive(Clone, Copy)]
#[repr(u8)]
pub enum ValueTag {
    Null = 0,
    Bool = 1,
    Int = 2,
    Float = 3,
    String = 4,      // Interned StringId (u32) + optional context bit
    Path = 5,        // Arena pointer to normalized path
    List = 6,        // Arena pointer to &[Value]
    AttrSet = 7,     // Arena pointer to AttrSet
    Closure = 8,     // Arena pointer to Closure
    Thunk = 9,       // Arena pointer to Thunk
    Builtin = 10,    // BuiltinId (u16)
}
```

### 2. Lock-Free `Thunk` State Machine

```rust
#[repr(u8)]
pub enum ThunkState {
    Unevaluated = 0,
    Evaluating = 1,
    Evaluated = 2,
    Blackhole = 3,
}
```

- **Fast Path:** `state.load(Ordering::Acquire) == Evaluated` -> read cached `Value` directly, zero locks.
- **Claim Path:** `compare_exchange(Unevaluated, Evaluating, AcqRel, Acquire)` -> record owner thread ID, evaluate body, store `Value`, `state.store(Evaluated, Release)`, wake waiters.
- **Cycle Detection:** If `state == Evaluating` and `owner_tid == current_tid`, transition to `Blackhole` and raise an infinite recursion diagnostic.
- **Contention Path:** If `state == Evaluating` and `owner_tid != current_tid`, yield to work-stealing scheduler or park until `Evaluated`.

### 3. Register-Based Bytecode ISA (Starter Set)

- `LoadConst(dst, const_idx)`
- `Move(dst, src)`
- `MakeThunk(dst, chunk_id, upvalues_start, upvalues_len)`
- `Force(dst, src)` — no-op if `src` is already WHNF
- `Add / Sub / Mul / Div(dst, lhs, rhs)` — strict, unboxed fast path
- `AttrSelect(dst, set, interned_key, ic_slot)` — inline-cached lookup
- `AttrUpdate(dst, lhs, rhs)` — `//` operator
- `Call(dst, callee, arg)`
- `Jump / JumpIfFalse(cond, offset)`
- `Return(src)`
