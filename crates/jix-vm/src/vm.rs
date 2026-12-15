use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use jix_arena::{ArenaSlice, FxHashMap, FxHashSet, Interner, StringId};
use jix_cache::{EvalCache, L15Reader, TracedVfs};
use jix_ir::{
    AttrKeyStep, CaptureSource, Chunk, ChunkId, CompilerScratch, Constant, DeferredChunkDesc,
    DynAttrEntry, FlatCompiledChunks, FormalDefault, Op, compile_deferred_expr_into,
    compile_flat_into_opts, decode_program_into, default_globals, encode_flat_program,
};
use jix_syntax::{Ast, Span, parse};
use jix_value::{
    AttrEntry, AttrSetId, ClosureId, ContextElement, ListId, ThunkClaim, ThunkId, Value, ValueHeap,
    ValueTag,
};
use rayon::prelude::*;

use crate::builtins::{BuiltinId, DERIVATION_NIX, FETCHURL_NIX};
use crate::config::JixConfig;
use crate::daemon::{PendingDrv, PendingStorePath, PendingTextFile};
use crate::debug::DebugFrame;
use crate::error::{EvalError, RuntimeErrorKind, StackFrameInfo};
use crate::exec_builtin::resolve_search_entry;
use crate::format::{format_nix_value, value_to_json};
use crate::parallel::parallel_force_thunks;
use crate::profiler::EvalProfiler;
use crate::source::{SourceId, SourceMap};

/// O(1) compile-time lookup table mapping raw `u16` builtin IDs to `BuiltinId`
/// (replaces the O(106) linear scan in `BuiltinId::from_u16` on every builtin call).
const BUILTIN_LUT: [Option<BuiltinId>; 128] = {
    let mut lut = [None; 128];
    let mut i = 0;
    while i < BuiltinId::ALL.len() {
        let b = BuiltinId::ALL[i];
        lut[b as usize] = Some(b);
        i += 1;
    }
    lut[BuiltinId::Derivation as usize] = Some(BuiltinId::Derivation);
    lut[BuiltinId::LazyFlakeInput as usize] = Some(BuiltinId::LazyFlakeInput);
    lut
};

#[inline(always)]
pub(crate) fn builtin_from_u16_fast(raw: u16) -> Option<BuiltinId> {
    BUILTIN_LUT.get(raw as usize).copied().flatten()
}

// Compile-time guarantee for the branchless `Op::CallBuiltin1` `builtin <= 7` tag fast path.
const _: () = {
    assert!(ValueTag::Null as u16 == BuiltinId::IsNull as u16);
    assert!(ValueTag::Bool as u16 == BuiltinId::IsBool as u16);
    assert!(ValueTag::Int as u16 == BuiltinId::IsInt as u16);
    assert!(ValueTag::Float as u16 == BuiltinId::IsFloat as u16);
    assert!(ValueTag::String as u16 == BuiltinId::IsString as u16);
    assert!(ValueTag::Path as u16 == BuiltinId::IsPath as u16);
    assert!(ValueTag::List as u16 == BuiltinId::IsList as u16);
    assert!(ValueTag::AttrSet as u16 == BuiltinId::IsAttrs as u16);
};

#[derive(Clone, Copy)]
pub(crate) enum FrameUpvalues {
    None,
    Closure(ClosureId),
    Thunk(ThunkId),
    /// Stack-fused upvalues stored at `vm.fused_upvalues[start..]` for a zero-alloc
    /// curried 2-arg call `((outer arg1) arg2)` whose `with_stack` comes from `outer_cid`.
    Fused(usize, ClosureId),
}

/// Precomputed fusion descriptor for a curried 2-arg outer lambda (`a: b: body`) whose
/// entire body allocates an inner closure and returns it, allowing `call_value2` /
/// `Op::Call2` / `Op::TailCall2` to skip the outer frame AND intermediate `Closure` alloc!
#[derive(Clone, Debug)]
struct Curried2Plan {
    inner_chunk: ChunkId,
    /// Capture sources for `inner_chunk`: bit 15 (`0x8000`) = outer closure upvalue `src & 0x7FFF`,
    /// otherwise `0` = outer param `arg1`.
    sources: Box<[u16]>,
}

fn detect_curried2_plan(ch: &Chunk, code: &[Op]) -> Option<Curried2Plan> {
    if !matches!(ch.param, Some(jix_ir::ParamSpec::Simple(_))) {
        return None;
    }
    match code {
        [
            Op::MakeClosure12 {
                dst,
                chunk: inner,
                cap0,
                cap1,
            },
            Op::Return { src },
        ] if dst == src => {
            let valid = |c: u16| (c & 0x8000) != 0 || c == 0;
            if !valid(*cap0) {
                return None;
            }
            if *cap1 == 0xFFFF {
                Some(Curried2Plan {
                    inner_chunk: *inner,
                    sources: Box::new([*cap0]),
                })
            } else if valid(*cap1) {
                Some(Curried2Plan {
                    inner_chunk: *inner,
                    sources: Box::new([*cap0, *cap1]),
                })
            } else {
                None
            }
        }
        [
            Op::MakeClosure {
                dst,
                chunk: inner,
                upvalues_start,
                upvalues_len,
            },
            Op::Return { src },
        ] if dst == src => {
            if *upvalues_len == 0 {
                Some(Curried2Plan {
                    inner_chunk: *inner,
                    sources: Box::new([]),
                })
            } else if *upvalues_len == 1 && *upvalues_start == 0 {
                Some(Curried2Plan {
                    inner_chunk: *inner,
                    sources: Box::new([0]),
                })
            } else {
                None
            }
        }
        [
            Op::Move { dst: u, src: 0 },
            Op::MakeClosure {
                dst,
                chunk: inner,
                upvalues_start,
                upvalues_len: 1,
            },
            Op::Return { src },
        ] if dst == src && u == upvalues_start => Some(Curried2Plan {
            inner_chunk: *inner,
            sources: Box::new([0]),
        }),
        [
            Op::MakeClosureCaptures {
                dst,
                chunk: inner,
                plan_const,
            },
            Op::Return { src },
        ] if dst == src => {
            let Constant::CapturePlan(plan) = ch.constants.get(*plan_const as usize)? else {
                return None;
            };
            let mut sources = Vec::with_capacity(plan.len());
            for &cap in plan {
                match cap {
                    CaptureSource::Local(0) => sources.push(0),
                    CaptureSource::Upvalue(u) if u < 0x8000 => sources.push(0x8000 | u),
                    _ => return None,
                }
            }
            Some(Curried2Plan {
                inner_chunk: *inner,
                sources: sources.into_boxed_slice(),
            })
        }
        _ => None,
    }
}

/// Compact 8-byte bit-packed provenance of an `AttrSet` for `builtins.unsafeGetAttrPos`.
///
/// Encoding:
/// - `0`: `None`
/// - low 3 bits `0b100`: `UniformValueAttr { sample_elem: bits 3..35 }` (`listToAttrs` where every element shares the same `value` pos)
/// - low 3 bits `0b000` (non-zero): `PerKeyValueAttr { slot_plus_1: bits 3..35 }` (mixed-origin `listToAttrs` side table)
/// - low 2 bits `0b01`: `Static { chunk_id: bits 32..64, keys_const: bits 2..32 }`
/// - low 3 bits `0b010`: `FunctionArgs { chunk_id: bits 32..64 }`
/// - low 3 bits `0b110`: `Derived { parent: bits 32..64 }` (`removeAttrs` / `intersectAttrs` / `mapAttrs`)
/// - low 2 bits `0b11`: `Update { left: bits 2..33 (31 bits), right: bits 33..64 (31 bits) }`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttrSetOrigin(u64);

impl AttrSetOrigin {
    pub(crate) const NONE: Self = Self(0);

    #[inline]
    pub(crate) fn static_lit(chunk_id: ChunkId, keys_const: u32) -> Self {
        debug_assert!(keys_const < (1 << 30));
        Self(((chunk_id as u64) << 32) | (((keys_const as u64) & 0x3FFF_FFFF) << 2) | 0b01)
    }

    #[inline]
    pub(crate) fn function_args(chunk_id: ChunkId) -> Self {
        Self(((chunk_id as u64) << 32) | 0b010)
    }

    #[inline]
    pub(crate) fn derived(parent: AttrSetId) -> Self {
        Self(((parent.0 as u64) << 32) | 0b110)
    }

    #[inline]
    pub(crate) fn uniform_value_attr(sample_elem: AttrSetId) -> Self {
        Self(((sample_elem.0 as u64) << 3) | 0b100)
    }

    #[inline]
    pub(crate) fn per_key_value_attr(slot: u32) -> Self {
        Self((slot as u64 + 1) << 3)
    }

    #[inline]
    pub(crate) fn update(left: AttrSetId, right: AttrSetId) -> Self {
        if left.0 >= (1 << 31) || right.0 >= (1 << 31) {
            return Self::NONE;
        }
        Self(((right.0 as u64) << 33) | ((left.0 as u64) << 2) | 0b11)
    }

    #[inline]
    pub(crate) fn is_none(self) -> bool {
        self.0 == 0
    }
}

#[derive(Clone)]
enum KeySliceEntry {
    Uninit,
    Sorted(ArenaSlice<StringId>),
    Permuted {
        keys: ArenaSlice<StringId>,
        perm: Box<[u16]>,
    },
}

/// Lightweight per-file phase breakdown counters (negligible overhead; ~200 files/eval).
#[derive(Clone, Copy, Debug, Default)]
pub struct VmProfile {
    pub files_loaded: u32,
    pub io_ns: u64,
    pub parse_ns: u64,
    pub compile_ns: u64,
    pub readdir_calls: u32,
    pub readdir_ns: u64,
    pub drv_calls: u32,
    pub drv_ns: u64,
    pub fetch_calls: u32,
    pub fetch_ns: u64,
    pub update_calls: u32,
    pub update_ns: u64,
    pub l15_bc_hits: u32,
    pub l15_rd_hits: u32,
}

/// Pre-interned well-known Nix attribute and type names (zero `ThreadedRodeo` lookups on hot paths).
#[derive(Clone, Copy, Debug)]
pub(crate) struct WellKnownSyms {
    pub functor: StringId,
    pub name: StringId,
    pub value: StringId,
    pub success: StringId,
    pub right: StringId,
    pub wrong: StringId,
    pub out_path: StringId,
    pub to_string: StringId,
    pub ty_null: StringId,
    pub ty_bool: StringId,
    pub ty_int: StringId,
    pub ty_float: StringId,
    pub ty_string: StringId,
    pub ty_path: StringId,
    pub ty_list: StringId,
    pub ty_set: StringId,
    pub ty_lambda: StringId,
    pub dir_directory: StringId,
    pub dir_regular: StringId,
    pub dir_symlink: StringId,
    pub dir_unknown: StringId,
    pub ignore_nulls: StringId,
    pub dunder_ignore_nulls: StringId,
    pub structured_attrs: StringId,
    pub r#type: StringId,
    pub derivation: StringId,
    pub outputs: StringId,
    pub out: StringId,
    pub drv_path: StringId,
    pub output_name: StringId,
    pub all: StringId,
    pub drv_attrs: StringId,
    pub start_set: StringId,
    pub operator: StringId,
    pub key: StringId,
    pub pat_nix_ident: StringId,
    pub pat_angle_placeholder: StringId,
}

impl WellKnownSyms {
    fn new(interner: &Interner) -> Self {
        Self {
            functor: interner.intern("__functor"),
            name: interner.intern("name"),
            value: interner.intern("value"),
            success: interner.intern("success"),
            right: interner.intern("right"),
            wrong: interner.intern("wrong"),
            out_path: interner.intern("outPath"),
            to_string: interner.intern("__toString"),
            ty_null: interner.intern("null"),
            ty_bool: interner.intern("bool"),
            ty_int: interner.intern("int"),
            ty_float: interner.intern("float"),
            ty_string: interner.intern("string"),
            ty_path: interner.intern("path"),
            ty_list: interner.intern("list"),
            ty_set: interner.intern("set"),
            ty_lambda: interner.intern("lambda"),
            dir_directory: interner.intern("directory"),
            dir_regular: interner.intern("regular"),
            dir_symlink: interner.intern("symlink"),
            dir_unknown: interner.intern("unknown"),
            ignore_nulls: interner.intern("ignoreNulls"),
            dunder_ignore_nulls: interner.intern("__ignoreNulls"),
            structured_attrs: interner.intern("__structuredAttrs"),
            r#type: interner.intern("type"),
            derivation: interner.intern("derivation"),
            outputs: interner.intern("outputs"),
            out: interner.intern("out"),
            drv_path: interner.intern("drvPath"),
            output_name: interner.intern("outputName"),
            all: interner.intern("all"),
            drv_attrs: interner.intern("drvAttrs"),
            start_set: interner.intern("startSet"),
            operator: interner.intern("operator"),
            key: interner.intern("key"),
            pat_nix_ident: interner.intern("[a-zA-Z_][a-zA-Z0-9_'-]*"),
            pat_angle_placeholder: interner.intern("<(.*)>"),
        }
    }

    #[inline]
    pub fn type_name_sym(self, tag: ValueTag) -> StringId {
        match tag {
            ValueTag::Null => self.ty_null,
            ValueTag::Bool => self.ty_bool,
            ValueTag::Int => self.ty_int,
            ValueTag::Float => self.ty_float,
            ValueTag::String => self.ty_string,
            ValueTag::Path => self.ty_path,
            ValueTag::List => self.ty_list,
            ValueTag::AttrSet => self.ty_set,
            ValueTag::Closure | ValueTag::Builtin => self.ty_lambda,
            ValueTag::Thunk => self.ty_null,
        }
    }
}

/// Backing host directory for an immutable `/nix/store/<hash>-<name>` path fetched
/// directly by `jix` without requiring `/nix/store` or `nix-daemon` (Nix-less flake eval).
#[derive(Clone, Debug)]
pub struct VirtualStoreMount {
    /// Canonical host directory or file backing this store root (e.g. `<cache_dir>/flake-sources/<hash>-source`).
    pub host_root: PathBuf,
    /// Pre-verified lowercase SHA-256 NAR hex digest, when known (avoids re-hashing 200 MB trees
    /// on `"${pkgs.path}"`).
    pub nar_sha256_hex: Option<String>,
    /// `true` for recursive NAR trees (`fixed:r:sha256`), `false` for flat files (`fixed:sha256`, e.g. `fetchurl`).
    pub recursive: bool,
}

/// Resolution of a logical filesystem or `/nix/store/...` path against `virtual_store_mounts`
/// and un-uploaded `pending_store_paths` (preserving `builtins.path` / `filterSource` allow-lists).
pub(crate) enum ResolvedStorePath<'s, 'p> {
    /// Not remapped: access the path directly on the host filesystem.
    Direct(&'p Path),
    /// Remapped to an immutable `virtual_store_mounts` host path (Nix-less flake/fetch cache).
    VirtualMount(PathBuf),
    /// Remapped to an un-uploaded `pending_store_paths` host path.
    /// When `allowed` is `Some(set)`, only descendant host paths in `set` exist under the root.
    Pending {
        host_path: PathBuf,
        allowed: Option<&'s BTreeSet<PathBuf>>,
    },
    /// A subpath inside a filtered `pending_store_paths` root that was excluded by its filter.
    FilteredOut,
}

/// Register-based Nix bytecode VM with flat IC table, VFS tracing, and
/// lock-free parallel thunk forcing.
pub struct Vm {
    pub interner: Interner,
    pub heap: ValueHeap,
    pub sources: SourceMap,
    pub chunks: Vec<Chunk>,
    /// Flat VM-wide contiguous bytecode & span pools (eliminates double indirection
    /// `&self.chunks[chunk_id].code[pc]` in `exec_loop` and frees per-chunk Vecs).
    code_pool: Vec<Op>,
    span_pool: Vec<Span>,
    /// Per-chunk `(code_start, code_end)` byte-pool ranges indexed by `ChunkId`.
    chunk_code_range: Vec<(u32, u32)>,
    /// Compact per-chunk `(num_regs, source_id)` table for cache-hot frame setup & tail calls.
    chunk_regs_source: Vec<(u16, SourceId)>,
    /// Per-chunk precomputed curried-2 fusion plan (`a: b: body`) for zero-closure `call_value2`.
    chunk_curried2: Vec<Option<Curried2Plan>>,
    /// Reusable stack of fused upvalues backing `FrameUpvalues::Fused(start, outer_cid)`.
    fused_upvalues: Vec<Value>,
    /// Deferred lazily-compiled chunks inside giant static attrsets (`all-packages.nix`,
    /// `hackage-packages.nix`, `python-packages.nix`), compiled on first `Vm::force()`.
    deferred_chunks: FxHashMap<ChunkId, DeferredChunkDesc>,
    /// Speculatively pre-read & pre-parsed immutable `/nix/store/` `.nix` files populated
    /// in parallel across `rayon` workers when large module path lists are constructed.
    preparsed_files: FxHashMap<PathBuf, (String, Arc<Ast>)>,
    /// Pre-allocated singleton empty list `[]` and empty attrset `{}` for zero-alloc fast paths.
    empty_list: Value,
    empty_attrset: Value,
    pub profile: VmProfile,
    pub config: JixConfig,
    /// Snapshot of initial `JixConfig` restored by `reset_for_next_request` (`tla/DaemonSession.tla`).
    base_config: JixConfig,
    pub(crate) syms: WellKnownSyms,
    /// Single flat 2-entry polymorphic inline-cache array indexed by `chunk_ic_base[chunk_id] + ic_slot`
    /// (4 bytes/slot, zero per-chunk Vec allocations).
    ic_table: Vec<(u16, u16)>,
    chunk_ic_base: Vec<usize>,
    /// Direct-mapped 2-entry PIC table for `Op::TryAttrSelect` (`a.b or c`, `a ? b`) fitting in 8 KiB L1 cache.
    try_ic: Box<[(u16, u16); 2048]>,
    /// Flat per-constant cache of arena-interned `ArenaSlice<StringId>` for `Op::MakeStaticAttrSet`
    /// so repeated evaluations of static `{ ... }` literals copy ZERO key bytes!
    key_slice_cache: Vec<KeySliceEntry>,
    chunk_const_base: Vec<usize>,
    base_globals: FxHashSet<StringId>,
    globals: FxHashMap<StringId, Value>,
    pub(crate) reg_stack: Vec<Value>,
    with_stack: Vec<Value>,
    with_base: usize,
    /// Cached arena slice for `with_stack[with_base..]` so thousands of thunks inside
    /// `with pkgs; { ... }` share ONE `ArenaSlice<Value>` with zero arena copying!
    with_slice_cache: Option<ArenaSlice<Value>>,
    nix_path: Vec<(String, PathBuf)>,
    /// Snapshot of initial `nix_path` restored by `reset_for_next_request` (`tla/DaemonSession.tla`).
    base_nix_path: Vec<(String, PathBuf)>,
    pub(crate) base_dir: PathBuf,
    pub(crate) thread_id: u64,
    /// Cached chunks for synthetic helper thunks (e.g. lazy `map` / `mapAttrs` / `inherit (src)` thunks).
    pub(crate) call1_thunk_chunk: ChunkId,
    pub(crate) call2_thunk_chunk: ChunkId,
    pub(crate) select_attr_thunk_chunk: ChunkId,
    /// Cache of imported file evaluations by canonical path (when no extra scopedImport vars).
    import_cache: FxHashMap<PathBuf, Value>,
    /// Zero-syscall cache of imported file evaluations by raw input path (checked BEFORE `canonicalize()`).
    raw_import_cache: FxHashMap<PathBuf, Value>,
    /// Cache of canonicalized paths and `is_dir` flags (parent-cached to avoid repeated `lstat` walks).
    canon_path_cache: FxHashMap<PathBuf, (PathBuf, bool)>,
    /// Reusable compiler scratch pools shared across all compiled files in this VM session.
    compiler_scratch: CompilerScratch,
    /// Cache of evaluated flakes by canonical directory path.
    pub(crate) flake_cache: FxHashMap<PathBuf, Value>,
    /// Loaded `flake.lock` registries backing lazy per-input thunks (`BuiltinId::LazyFlakeInput`).
    pub(crate) flake_locks: Vec<crate::flake::FlakeLockState>,
    /// Current nesting depth of `exec_derivation_strict` (prevents double-counting `profile.drv_ns`).
    pub(crate) drv_depth: u32,
    /// CLI `--override-input <name> <flake-ref>` overrides.
    pub flake_input_overrides: BTreeMap<String, String>,
    /// Optional lexical `scopedImport` global overrides attached per-chunk (zero overhead when empty).
    pub(crate) chunk_scopes: Vec<Option<Rc<FxHashMap<StringId, Value>>>>,
    /// Optional per-`AttrSetId` origin metadata for `builtins.unsafeGetAttrPos`.
    pub(crate) attrset_origins: Vec<AttrSetOrigin>,
    /// Side table for mixed-origin `builtins.listToAttrs` attrsets (maps key -> element `{name; value;}` AttrSetId).
    pub(crate) list_to_attrs_origins: Vec<Box<[(StringId, AttrSetId)]>>,
    /// Compiled regex cache keyed by `(pattern_sid, anchored)` for `builtins.match` / `builtins.split`.
    pub(crate) regex_cache: FxHashMap<(StringId, bool), std::sync::Arc<regex::Regex>>,
    /// Memoized `builtins.functionArgs` attrsets keyed by `ChunkId` (eliminates `param.clone()`,
    /// `Vec<AttrEntry>`, sorting, and heap allocation across thousands of `callPackageWith` calls).
    pub(crate) function_args_cache: FxHashMap<ChunkId, AttrSetId>,
    /// Cached sorted `StringId` lists for repeated `builtins.removeAttrs` calls (e.g. `make-derivation`).
    pub(crate) remove_attrs_list_cache: FxHashMap<ListId, Box<[StringId]>>,
    /// Reusable scratch `String` for `Op::ConcatStrings` and `ConcatStringsSep` (taken/restored for reentrancy).
    pub(crate) str_scratch: String,
    /// Re-entrancy-safe pools of scratch `Vec<Value>` / `Vec<StringId>` reused across hot builtins
    /// (`zipAttrsWith`, `mapAttrs`, `concatLists`, `genList`, `attrNames`) to avoid millions of
    /// short-lived allocator round-trips before copying into the bump arena.
    pub(crate) scratch_val_pool: Vec<Vec<Value>>,
    pub(crate) scratch_key_pool: Vec<Vec<StringId>>,
    /// True during flake evaluation unless `allow_impure` (`--impure`) is set.
    pub pure_eval: bool,
    /// Set by `--impure` to allow filesystem probes outside `/nix/store/` and flake roots.
    pub allow_impure: bool,
    /// Local flake source directories allowed during pure evaluation.
    pub allowed_pure_roots: Vec<PathBuf>,
    /// When `true` (default), `derivationStrict` retains full `.drv` ATerms in `pending_drvs`
    /// for `jix build` / `why-rebuild` / IFD. Pure read-only evaluators (`jix eval`, `flake check
    /// --no-build`) set this to `false` to skip ~100–150 MB of ATerm allocations and hash straight
    /// into a reusable scratch buffer.
    pub record_drvs: bool,
    /// Reusable ATerm tail buffer used when `record_drvs == false` (zero per-drv `String` allocs).
    pub(crate) aterm_tail_scratch: String,
    /// Recorded `.drv` ATerms evaluated in this VM session (for `jix build` via `nix-daemon`).
    pub pending_drvs: FxHashMap<String, PendingDrv>,
    /// Content-addressed immutable `drv_path -> modulo_hash` cache preserved across `jixd`
    /// requests so derivations depending on already-forced cached derivations compute exact hashes.
    pub(crate) drv_modulo_cache: FxHashMap<String, String>,
    /// Recorded `builtins.toFile` artifacts (for `jix build` via `nix-daemon`).
    pub pending_text_files: FxHashMap<String, PendingTextFile>,
    /// Cache of NAR-hashed `(fs_path, custom_name) -> /nix/store/...` paths (avoids re-hashing
    /// files like `source-stdenv.sh` / `default-builder.sh` 782 times per nixpkgs eval!).
    pub(crate) nar_path_cache: FxHashMap<(PathBuf, Option<String>), String>,
    /// Map from NAR store path -> source filesystem path (and optional filter allow-list)
    /// for `jix build` `wopAddToStore` upload if missing from `/nix/store`.
    pub pending_store_paths: FxHashMap<String, PendingStorePath>,
    /// Virtual `/nix/store/<hash>-<name>` mounts backed by `<cache_dir>/flake-sources/<hash>-<name>`
    /// for Nix-less locked-flake pure evaluation (preserves exact `/nix/store/...` paths & `.drv` hashes).
    pub virtual_store_mounts: FxHashMap<String, VirtualStoreMount>,
    /// Optional VFS file/dir read tracer for persistent `jix-cache` (`--cache`).
    pub vfs_trace: Option<TracedVfs>,
    /// Optional L1.5 persistent immutable `/nix/store/` bytecode & `readDir` cache reader.
    pub(crate) l15_reader: Option<L15Reader>,
    pub(crate) l15_pending_bc: Vec<(String, Vec<u8>)>,
    pub(crate) l15_pending_rd: Vec<(String, Vec<(String, u8)>)>,
    /// Optional low-overhead profiler & flamegraph recorder (`--profile` / `--flamegraph`).
    pub profiler: Option<EvalProfiler>,
    /// Enable interactive debugger call-frame capture (`jix eval --debugger`).
    pub debug_mode: bool,
    /// Live VM call frames tracked only while `debug_mode == true`.
    pub debug_frames: Vec<DebugFrame>,
    /// Captured call stack preserved on runtime error while `debug_mode == true`.
    pub last_debug_trace: Vec<DebugFrame>,
    /// Per-chunk call counter for optional Tier 1 Cranelift JIT profiling.
    #[cfg(feature = "jit")]
    call_counts: Vec<u32>,
    /// Optional Tier 1 Cranelift JIT compiler (lazily initialized on first hot function!).
    #[cfg(feature = "jit")]
    pub(crate) jit: Option<jix_jit::JitEngine>,
    #[cfg(feature = "jit")]
    jit_init_attempted: bool,
}

impl Default for Vm {
    fn default() -> Self {
        Self::new()
    }
}

impl Vm {
    pub fn new() -> Self {
        let config = JixConfig::load();
        let base_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("/"));
        let interner = Interner::new();
        let base_globals = default_globals(&interner);
        let syms = WellKnownSyms::new(&interner);
        let mut nix_path = parse_nix_path_env();
        // Append any `nix-path` entries configured in `nix.conf` that aren't already present
        for entry in &config.nix_path {
            if let Some((prefix, path)) = entry.split_once('=') {
                if !nix_path.iter().any(|(p, _)| p == prefix) {
                    nix_path.push((prefix.to_owned(), PathBuf::from(path)));
                }
            } else {
                nix_path.push((String::new(), PathBuf::from(entry)));
            }
        }
        let base_config = config.clone();
        let base_nix_path = nix_path.clone();
        let mut heap = ValueHeap::new();
        let empty_list = Value::list(heap.alloc_list(&[]));
        let empty_attrset = Value::attrset(heap.alloc_attrset_sorted(&[]));
        let mut vm = Self {
            interner,
            heap,
            sources: SourceMap::new(),
            chunks: Vec::new(),
            code_pool: Vec::new(),
            span_pool: Vec::new(),
            chunk_code_range: Vec::new(),
            chunk_regs_source: Vec::new(),
            chunk_curried2: Vec::new(),
            fused_upvalues: Vec::with_capacity(64),
            deferred_chunks: FxHashMap::default(),
            preparsed_files: FxHashMap::default(),
            empty_list,
            empty_attrset,
            profile: VmProfile::default(),
            config,
            base_config,
            syms,
            ic_table: Vec::new(),
            chunk_ic_base: Vec::new(),
            try_ic: Box::new([(0, 0); 2048]),
            key_slice_cache: Vec::new(),
            chunk_const_base: Vec::new(),
            base_globals,
            globals: FxHashMap::default(),
            reg_stack: Vec::with_capacity(4096),
            with_stack: Vec::new(),
            with_base: 0,
            with_slice_cache: None,
            nix_path,
            base_nix_path,
            base_dir,
            thread_id: 1,
            call1_thunk_chunk: 0,
            call2_thunk_chunk: 0,
            select_attr_thunk_chunk: 0,
            import_cache: FxHashMap::default(),
            raw_import_cache: FxHashMap::default(),
            canon_path_cache: FxHashMap::default(),
            compiler_scratch: CompilerScratch::new(),
            flake_cache: FxHashMap::default(),
            flake_locks: Vec::new(),
            drv_depth: 0,
            flake_input_overrides: BTreeMap::new(),
            chunk_scopes: Vec::new(),
            attrset_origins: Vec::new(),
            list_to_attrs_origins: Vec::new(),
            regex_cache: FxHashMap::default(),
            function_args_cache: FxHashMap::default(),
            remove_attrs_list_cache: FxHashMap::default(),
            str_scratch: String::with_capacity(256),
            scratch_val_pool: Vec::with_capacity(8),
            scratch_key_pool: Vec::with_capacity(8),
            pure_eval: false,
            allow_impure: false,
            allowed_pure_roots: Vec::new(),
            record_drvs: true,
            aterm_tail_scratch: String::new(),
            pending_drvs: FxHashMap::default(),
            drv_modulo_cache: FxHashMap::default(),
            pending_text_files: FxHashMap::default(),
            nar_path_cache: FxHashMap::default(),
            pending_store_paths: FxHashMap::default(),
            virtual_store_mounts: FxHashMap::default(),
            vfs_trace: None,
            l15_reader: None,
            l15_pending_bc: Vec::new(),
            l15_pending_rd: Vec::new(),
            profiler: None,
            debug_mode: false,
            debug_frames: Vec::new(),
            last_debug_trace: Vec::new(),
            #[cfg(feature = "jit")]
            call_counts: Vec::new(),
            #[cfg(feature = "jit")]
            jit: None,
            #[cfg(feature = "jit")]
            jit_init_attempted: false,
        };
        vm.init_helper_chunks();
        vm.init_globals();
        vm
    }

    #[inline]
    pub(crate) fn empty_list_val(&self) -> Value {
        self.empty_list
    }

    #[inline]
    pub(crate) fn empty_attrset_val(&self) -> Value {
        self.empty_attrset
    }

    #[inline]
    pub(crate) fn take_scratch_vals(&mut self, min_cap: usize) -> Vec<Value> {
        match self.scratch_val_pool.pop() {
            Some(mut v) => {
                v.clear();
                if v.capacity() < min_cap {
                    v.reserve(min_cap);
                }
                v
            }
            None => Vec::with_capacity(min_cap),
        }
    }

    #[inline]
    pub(crate) fn return_scratch_vals(&mut self, mut v: Vec<Value>) {
        if self.scratch_val_pool.len() < 16 && v.capacity() <= 8192 {
            v.clear();
            self.scratch_val_pool.push(v);
        }
    }

    #[inline]
    pub(crate) fn take_scratch_keys(&mut self, min_cap: usize) -> Vec<StringId> {
        match self.scratch_key_pool.pop() {
            Some(mut v) => {
                v.clear();
                if v.capacity() < min_cap {
                    v.reserve(min_cap);
                }
                v
            }
            None => Vec::with_capacity(min_cap),
        }
    }

    #[inline]
    pub(crate) fn return_scratch_keys(&mut self, mut v: Vec<StringId>) {
        if self.scratch_key_pool.len() < 16 && v.capacity() <= 8192 {
            v.clear();
            self.scratch_key_pool.push(v);
        }
    }

    pub fn enable_vfs_tracing(&mut self) {
        self.vfs_trace = Some(TracedVfs::new());
    }

    pub fn take_vfs_trace(&mut self) -> Option<TracedVfs> {
        self.vfs_trace.take()
    }

    pub fn enable_profiling(&mut self) {
        self.profiler = Some(EvalProfiler::with_stacks(false));
    }

    pub fn enable_profiling_with_stacks(&mut self, collect_stacks: bool) {
        self.profiler = Some(EvalProfiler::with_stacks(collect_stacks));
    }

    pub fn take_profiler(&mut self) -> Option<EvalProfiler> {
        self.profiler.take()
    }

    pub fn cached_import_count(&self) -> usize {
        self.import_cache.len()
    }

    pub fn cached_flake_count(&self) -> usize {
        self.flake_cache.len()
    }

    /// Bind a global variable in this VM (used by interactive `jix repl` bindings like `x = 1`).
    pub fn define_global(&mut self, name: &str, val: Value) {
        let sym = self.interner.intern(name);
        self.globals.insert(sym, val);
        if !self.base_globals.contains(&sym) {
            self.base_globals.insert(sym);
        }
    }

    /// Return all currently bound global identifier names (builtins + REPL bindings), sorted.
    pub fn global_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .globals
            .keys()
            .map(|&sym| self.interner.resolve(sym).to_owned())
            .collect();
        names.sort_unstable();
        names
    }

    /// Walk a dotted global attribute path (e.g. `&["builtins"]` or `&["pkgs", "lib", "strings"]`)
    /// and return sorted attribute names if the resolved value is an attrset.
    /// Non-fatal: returns an empty vec on any missing attribute or evaluation error.
    pub fn attrset_keys_at_path(&mut self, segments: &[&str]) -> Vec<String> {
        let Some((&first, rest)) = segments.split_first() else {
            return Vec::new();
        };
        let Some(first_sym) = self.interner.get(first) else {
            return Vec::new();
        };
        let Some(&initial) = self.globals.get(&first_sym) else {
            return Vec::new();
        };
        let Ok(mut cur) = self.force(initial) else {
            return Vec::new();
        };
        for &seg in rest {
            let Some(aid) = cur.as_attrset() else {
                return Vec::new();
            };
            let Some(sym) = self.interner.get(seg) else {
                return Vec::new();
            };
            let Some(next) = self.heap.attrset_get(aid, sym) else {
                return Vec::new();
            };
            let Ok(forced) = self.force(next) else {
                return Vec::new();
            };
            cur = forced;
        }
        let Some(aid) = cur.as_attrset() else {
            return Vec::new();
        };
        let mut keys: Vec<String> = self
            .heap
            .attrset_keys(aid)
            .iter()
            .map(|&k| self.interner.resolve(k).to_owned())
            .collect();
        keys.sort_unstable();
        keys
    }

    /// Reset transient per-request state for the resident eval server (`jix daemon`),
    /// preserving all immutable `/nix/store/` `import_cache`, `flake_cache`, `nar_path_cache`,
    /// and compiled chunks hot in RAM while evicting mutable workspace entries.
    pub fn reset_for_next_request(&mut self, cwd: PathBuf) {
        self.reset_for_next_request_keep_mutable(cwd);
        self.import_cache.retain(|p, _| {
            is_immutable_store_path(p) || p.to_str().is_some_and(|s| s.starts_with("<nix/"))
        });
        self.raw_import_cache.retain(|p, _| {
            is_immutable_store_path(p) || p.to_str().is_some_and(|s| s.starts_with("<nix/"))
        });
        self.canon_path_cache
            .retain(|k, (v, _)| is_immutable_store_path(k) && is_immutable_store_path(v));
        self.flake_cache.retain(|p, _| is_immutable_store_path(p));
        self.nar_path_cache
            .retain(|(p, _), _| is_immutable_store_path(p));
    }

    /// Reset transient per-request execution stacks/config while ALSO preserving mutable
    /// workspace `flake_cache` and `import_cache` entries. ONLY safe when the caller (`jixd`)
    /// has verified via `TracedVfs` stat fingerprints that zero mutable local files changed!
    pub fn reset_for_next_request_keep_mutable(&mut self, cwd: PathBuf) {
        self.base_dir = cwd;
        self.config = self.base_config.clone();
        self.nix_path = self.base_nix_path.clone();
        self.reg_stack.clear();
        self.fused_upvalues.clear();
        self.with_stack.clear();
        self.with_base = 0;
        self.with_slice_cache = None;
        self.flake_input_overrides.clear();
        self.pure_eval = false;
        self.allow_impure = false;
        self.allowed_pure_roots.clear();
        self.pending_drvs.clear();
        self.pending_text_files.clear();
        self.pending_store_paths.clear();
        self.vfs_trace = None;
        self.profiler = None;
        self.debug_frames.clear();
        self.last_debug_trace.clear();
        self.drv_depth = 0;
        self.profile = VmProfile::default();
    }

    /// Return all mutable (non-`/nix/store/`) local paths currently cached in `nar_path_cache`
    /// so `jixd` can include them in its staleness fingerprint checks.
    pub fn mutable_nar_paths(&self) -> Vec<PathBuf> {
        self.nar_path_cache
            .keys()
            .filter(|(p, _)| !is_immutable_store_path(p))
            .map(|(p, _)| p.clone())
            .collect()
    }

    /// Clear transient execution stacks between independent attribute selections on the SAME
    /// already-evaluated flake snapshot (keeping `flake_cache`, `import_cache`, and forced
    /// thunks warm across parallel worker tasks in `jix flake check` / `jix eval-jobs`).
    pub fn clear_exec_stacks(&mut self) {
        self.reg_stack.clear();
        self.fused_upvalues.clear();
        self.with_stack.clear();
        self.with_base = 0;
        self.with_slice_cache = None;
        self.debug_frames.clear();
        self.drv_depth = 0;
    }

    /// Attach an L1.5 immutable `/nix/store/` bytecode & `readDir` cache reader.
    pub fn attach_l15_cache(&mut self, cache: &EvalCache) {
        if let Some(ref url) = self.config.l15_cache_url {
            let marker = cache.l15_bootstrap_marker(url, jix_ir::BYTECODE_CODEC_VERSION);
            if !marker.exists() {
                // Serialize concurrent multi-process bootstrap via exclusive `O_CREAT|O_EXCL`
                // lockfile (`tla/L15CacheBootstrap.tla`). Clean up stale locks >5 min old.
                let lock_path = cache.l15_bootstrap_lock(url, jix_ir::BYTECODE_CODEC_VERSION);
                if let Ok(meta) = std::fs::metadata(&lock_path)
                    && let Ok(modified) = meta.modified()
                    && modified.elapsed().is_ok_and(|d| d.as_secs() > 300)
                {
                    let _ = std::fs::remove_file(&lock_path);
                }
                if std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&lock_path)
                    .is_ok()
                {
                    struct LockGuard(PathBuf);
                    impl Drop for LockGuard {
                        fn drop(&mut self) {
                            let _ = std::fs::remove_file(&self.0);
                        }
                    }
                    let _guard = LockGuard(lock_path);
                    if !marker.exists() {
                        let bytes_opt = if url.starts_with("http://") || url.starts_with("https://")
                        {
                            crate::http::get_bytes(
                                url,
                                &[],
                                Some(std::time::Duration::from_secs(60)),
                            )
                            .ok()
                            .filter(|r| (200..300).contains(&r.status))
                            .map(|r| r.body)
                        } else {
                            let local = url.strip_prefix("file://").unwrap_or(url.as_str());
                            std::fs::read(local).ok()
                        };
                        if let Some(bytes) = bytes_opt
                            && let Ok(stats) = cache
                                .import_l15_bundle_bytes(&bytes, jix_ir::BYTECODE_CODEC_VERSION)
                            && !stats.skipped_version_mismatch
                        {
                            let _ = std::fs::write(&marker, b"ok\n");
                        }
                    }
                }
            }
        }
        self.l15_reader = cache.open_l15_reader();
    }

    /// Flush any newly compiled `/nix/store/` bytecode & `readDir` entries into `redb` in ONE txn.
    pub fn flush_l15_cache(&mut self, cache: &EvalCache) {
        // Release the open `redb::ReadTransaction` BEFORE starting write transactions
        // (and before `std::mem::forget(vm)`) so `redb` can reclaim MVCC pages cleanly!
        self.l15_reader = None;
        if !self.l15_pending_bc.is_empty() || !self.l15_pending_rd.is_empty() {
            let _ = cache.commit_l15_batch(&self.l15_pending_bc, &self.l15_pending_rd);
            self.l15_pending_bc.clear();
            self.l15_pending_rd.clear();
        }
    }

    /// Return the configured `NIX_PATH` search entries.
    pub fn nix_path(&self) -> &[(String, PathBuf)] {
        &self.nix_path
    }

    /// Resolve `NIX_PATH`'s `nixpkgs=` entry (or `jix.conf`'s `default-nixpkgs`) to its canonical path.
    pub fn default_nixpkgs_path(&self) -> Option<PathBuf> {
        for (prefix, path) in &self.nix_path {
            if prefix == "nixpkgs" {
                return Some(path.canonicalize().unwrap_or_else(|_| path.clone()));
            }
        }
        self.config
            .default_nixpkgs
            .as_ref()
            .map(|p| p.canonicalize().unwrap_or_else(|_| p.clone()))
    }

    /// Realize any derivation referenced in `ctx` when performing Import From Derivation (IFD).
    pub(crate) fn ensure_ifd_realized(
        &self,
        ctx: u32,
        target_path: &Path,
        span: Span,
        source_id: SourceId,
    ) -> Result<(), EvalError> {
        if ctx == 0 || target_path.exists() {
            return Ok(());
        }
        let elems = self.heap.contexts.get(ctx);
        for &el in elems {
            if let ContextElement::DrvOutput { drv_path, output } = el {
                if !self.config.allow_import_from_derivation {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!(
                            "cannot build '{}' during evaluation because 'allow-import-from-derivation' is disabled",
                            self.interner.resolve(drv_path)
                        ),
                        source_id,
                        span,
                    ));
                }
                let dp = self.interner.resolve(drv_path);
                if !self.record_drvs
                    && !self.pending_drvs.contains_key(dp)
                    && !Path::new(dp).exists()
                {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::NeedsDrvRecording,
                        format!("IFD realization of '{dp}' requires derivation recording"),
                        source_id,
                        span,
                    ));
                }
                let out_name = self.interner.resolve(output);
                let expected = self
                    .pending_drvs
                    .get(dp)
                    .and_then(|d| d.outputs.get(out_name))
                    .map(String::as_str)
                    .unwrap_or("");
                crate::daemon::build_derivation_via_daemon(self, dp, out_name, expected, false)
                    .map_err(|e| {
                        EvalError::runtime(
                            RuntimeErrorKind::IoError,
                            format!("IFD realization of '{dp}' failed: {e}"),
                            source_id,
                            span,
                        )
                    })?;
            }
        }
        Ok(())
    }

    /// Mount a verified immutable `/nix/store/<hash>-<name>` directory backed by a local host path
    /// (e.g. `<cache_dir>/flake-sources/<hash>-source`) for Nix-less pure evaluation.
    pub fn mount_virtual_store_path(
        &mut self,
        store_root: String,
        host_root: PathBuf,
        nar_sha256_hex: Option<String>,
    ) {
        let canon_host = host_root.canonicalize().unwrap_or(host_root);
        self.virtual_store_mounts.insert(
            store_root,
            VirtualStoreMount {
                host_root: canon_host,
                nar_sha256_hex,
                recursive: true,
            },
        );
    }

    /// Mount a verified flat-hashed `/nix/store/<hash>-<name>` file backed by a local host file
    /// (e.g. `<cache_dir>/flake-sources/<hash>-<name>` from `builtins.fetchurl`).
    pub fn mount_virtual_store_file(&mut self, store_root: String, host_file: PathBuf) {
        let canon_host = host_file.canonicalize().unwrap_or(host_file);
        self.virtual_store_mounts.insert(
            store_root,
            VirtualStoreMount {
                host_root: canon_host,
                nar_sha256_hex: None,
                recursive: false,
            },
        );
    }

    /// Allocate a lazy thunk that evaluates locked `flake.lock` node `(lock_id, node_idx)` on
    /// first force (matching upstream Nix's lazy flake inputs so unused inputs are never fetched).
    pub(crate) fn make_lazy_flake_input_thunk(&mut self, lock_id: usize, node_idx: usize) -> Value {
        let encoded = ((lock_id as i64) << 24) | ((node_idx as i64) & 0x00ff_ffff);
        let tid = self.heap.alloc_thunk(
            self.call1_thunk_chunk,
            &[
                Value::builtin(BuiltinId::LazyFlakeInput as u16),
                Value::int_inline(encoded),
            ],
            &[],
        );
        Value::thunk(tid)
    }

    /// Resolve a logical `/nix/store/<hash>-<name>[/subpath]` path against `virtual_store_mounts`
    /// and un-uploaded `pending_store_paths`, strictly enforcing any `allowed_files` filter set
    /// recorded by `builtins.path` / `builtins.filterSource`.
    ///
    /// Fast path: zero syscalls and zero allocations when both maps are empty or the prefix
    /// does not match `/nix/store/`.
    pub(crate) fn resolve_store_path<'s, 'p>(
        &'s self,
        path: &'p Path,
    ) -> ResolvedStorePath<'s, 'p> {
        if self.virtual_store_mounts.is_empty() && self.pending_store_paths.is_empty() {
            return ResolvedStorePath::Direct(path);
        }
        if let Some(s) = path.to_str()
            && let Some(rest) = s.strip_prefix("/nix/store/")
        {
            let (root_name, raw_sub) = match rest.split_once('/') {
                Some((r, sub)) => (r, Some(sub)),
                None => (rest, None),
            };
            let subpath = raw_sub
                .map(|sub| sub.trim_matches('/'))
                .filter(|sub| !sub.is_empty());
            let store_root = &s[.."/nix/store/".len() + root_name.len()];
            if let Some(mount) = self.virtual_store_mounts.get(store_root) {
                let host_path = match subpath {
                    Some(sub) => mount.host_root.join(sub),
                    None => mount.host_root.clone(),
                };
                return ResolvedStorePath::VirtualMount(host_path);
            }
            if let Some(pending) = self.pending_store_paths.get(store_root)
                && (crate::flake::no_nix_mode() || std::fs::symlink_metadata(store_root).is_err())
            {
                let host_path = match subpath {
                    Some(sub) => {
                        let joined = pending.fs_path.join(sub);
                        if sub.contains("//") || sub.split('/').any(|c| c == "." || c == "..") {
                            PathBuf::from(normalize_path_str(&joined.to_string_lossy()))
                        } else {
                            joined
                        }
                    }
                    None => pending.fs_path.clone(),
                };
                if let Some(ref allowed) = pending.allowed_files {
                    if subpath.is_some() && !allowed.contains(&host_path) {
                        return ResolvedStorePath::FilteredOut;
                    }
                    return ResolvedStorePath::Pending {
                        host_path,
                        allowed: Some(allowed),
                    };
                }
                return ResolvedStorePath::Pending {
                    host_path,
                    allowed: None,
                };
            }
        }
        ResolvedStorePath::Direct(path)
    }

    /// Canonicalize `path` while preserving logical `/nix/store/<hash>-<name>/...` prefixes for
    /// virtually mounted and pending store roots (so relative imports, `unsafeGetAttrPos`,
    /// L1.5 cache keys, and `builtins.toString` remain 100% bit-for-bit identical to `/nix/store`).
    pub(crate) fn canonicalize_logical_entry(&mut self, path: &Path) -> (PathBuf, bool) {
        if (!self.virtual_store_mounts.is_empty() || !self.pending_store_paths.is_empty())
            && let Some(s) = path.to_str()
            && let Some(rest) = s.strip_prefix("/nix/store/")
        {
            let (root_name, raw_sub) = match rest.split_once('/') {
                Some((r, sub)) => (r, Some(sub)),
                None => (rest, None),
            };
            let subpath = raw_sub
                .map(|sub| sub.trim_matches('/'))
                .filter(|sub| !sub.is_empty());
            let store_root = &s[.."/nix/store/".len() + root_name.len()];
            if let Some(mount) = self.virtual_store_mounts.get(store_root) {
                let host_root = mount.host_root.clone();
                let store_root_owned = store_root.to_owned();
                let host_path = match subpath {
                    Some(sub) => host_root.join(sub),
                    None => host_root.clone(),
                };
                let (canon_host, is_dir) = self.fast_canonicalize_entry(&host_path);
                if let Ok(rel) = canon_host.strip_prefix(&host_root) {
                    let logical = if rel.as_os_str().is_empty() {
                        PathBuf::from(store_root_owned)
                    } else {
                        Path::new(&store_root_owned).join(rel)
                    };
                    return (logical, is_dir);
                }
                return (canon_host, is_dir);
            }
            if let Some(pending) = self.pending_store_paths.get(store_root)
                && (crate::flake::no_nix_mode() || std::fs::symlink_metadata(store_root).is_err())
            {
                let host_root = pending.fs_path.clone();
                let host_path = match subpath {
                    Some(sub) => {
                        let joined = host_root.join(sub);
                        if sub.contains("//") || sub.split('/').any(|c| c == "." || c == "..") {
                            PathBuf::from(normalize_path_str(&joined.to_string_lossy()))
                        } else {
                            joined
                        }
                    }
                    None => host_root.clone(),
                };
                if let Some(ref allowed) = pending.allowed_files
                    && subpath.is_some()
                    && !allowed.contains(&host_path)
                {
                    return (path.to_path_buf(), false);
                }
                let store_root_owned = store_root.to_owned();
                let (canon_root, _) = self.fast_canonicalize_entry(&host_root);
                let (canon_host, is_dir) = self.fast_canonicalize_entry(&host_path);
                if let Ok(rel) = canon_host.strip_prefix(&canon_root) {
                    let logical = if rel.as_os_str().is_empty() {
                        PathBuf::from(store_root_owned)
                    } else {
                        Path::new(&store_root_owned).join(rel)
                    };
                    return (logical, is_dir);
                }
                return (canon_host, is_dir);
            }
        }
        self.fast_canonicalize_entry(path)
    }

    /// Parent-directory-cached `canonicalize()` + `is_dir()` resolver.
    ///
    /// For clean absolute paths (no `.`/`..`/`//`), caches every canonicalized ancestor
    /// directory and checks the leaf with a single `lstat` (`symlink_metadata`) instead of
    /// 8-12 repeated `lstat` syscalls per file, falling back to `std::fs::canonicalize()`
    /// on any symlink or non-clean path.
    pub(crate) fn fast_canonicalize_entry(&mut self, path: &Path) -> (PathBuf, bool) {
        if let Some(hit) = self.canon_path_cache.get(path) {
            return hit.clone();
        }
        if path == Path::new("/") {
            return (PathBuf::from("/"), true);
        }
        if let Some(s) = path.to_str()
            && is_clean_abs_path(s)
            && let (Some(parent), Some(file_name)) = (path.parent(), path.file_name())
        {
            let (canon_parent, parent_is_dir) = self.fast_canonicalize_entry(parent);
            if parent_is_dir {
                let candidate = canon_parent.join(file_name);
                if let Ok(meta) = std::fs::symlink_metadata(&candidate)
                    && !meta.file_type().is_symlink()
                {
                    let is_dir = meta.is_dir();
                    if candidate != path {
                        self.canon_path_cache
                            .insert(candidate.clone(), (candidate.clone(), is_dir));
                    }
                    self.canon_path_cache
                        .insert(path.to_path_buf(), (candidate.clone(), is_dir));
                    return (candidate, is_dir);
                }
            }
        }
        match path.canonicalize() {
            Ok(canon) => {
                let is_dir = canon.is_dir();
                if canon != path {
                    self.canon_path_cache
                        .insert(canon.clone(), (canon.clone(), is_dir));
                }
                self.canon_path_cache
                    .insert(path.to_path_buf(), (canon.clone(), is_dir));
                (canon, is_dir)
            }
            Err(_) => {
                let is_dir = path.is_dir();
                (path.to_path_buf(), is_dir)
            }
        }
    }

    pub(crate) fn vfs_read_to_string(&mut self, path: &Path) -> std::io::Result<String> {
        let (target, is_virtual_store) = match self.resolve_store_path(path) {
            ResolvedStorePath::FilteredOut => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("path '{}' does not exist", path.display()),
                ));
            }
            ResolvedStorePath::VirtualMount(host) => (Cow::Owned(host), true),
            ResolvedStorePath::Pending { host_path, .. } => (Cow::Owned(host_path), false),
            ResolvedStorePath::Direct(p) => (Cow::Borrowed(p), false),
        };
        if is_virtual_store {
            let text = std::fs::read_to_string(&*target)?;
            if let Some(ref mut vfs) = self.vfs_trace {
                vfs.record_immutable_store_file(path);
            }
            Ok(text)
        } else if let Some(ref mut vfs) = self.vfs_trace {
            vfs.read_to_string(&target)
        } else {
            std::fs::read_to_string(&*target)
        }
    }

    pub(crate) fn vfs_read_bytes(&mut self, path: &Path) -> std::io::Result<Vec<u8>> {
        let (target, is_virtual_store) = match self.resolve_store_path(path) {
            ResolvedStorePath::FilteredOut => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("path '{}' does not exist", path.display()),
                ));
            }
            ResolvedStorePath::VirtualMount(host) => (Cow::Owned(host), true),
            ResolvedStorePath::Pending { host_path, .. } => (Cow::Owned(host_path), false),
            ResolvedStorePath::Direct(p) => (Cow::Borrowed(p), false),
        };
        if is_virtual_store {
            let bytes = std::fs::read(&*target)?;
            if let Some(ref mut vfs) = self.vfs_trace {
                vfs.record_immutable_store_file(path);
            }
            Ok(bytes)
        } else if let Some(ref mut vfs) = self.vfs_trace {
            vfs.read_bytes(&target)
        } else {
            std::fs::read(&*target)
        }
    }

    pub(crate) fn vfs_path_exists(&mut self, path: &Path) -> bool {
        let (target, is_virtual_store) = match self.resolve_store_path(path) {
            ResolvedStorePath::FilteredOut => return false,
            ResolvedStorePath::VirtualMount(host) => (Cow::Owned(host), true),
            ResolvedStorePath::Pending { host_path, .. } => (Cow::Owned(host_path), false),
            ResolvedStorePath::Direct(p) => (Cow::Borrowed(p), false),
        };
        if is_virtual_store {
            let exists = target.exists();
            if let Some(ref mut vfs) = self.vfs_trace {
                vfs.record_immutable_store_exists(path, exists);
            }
            exists
        } else if let Some(ref mut vfs) = self.vfs_trace {
            vfs.path_exists(&target)
        } else {
            target.exists()
        }
    }

    pub(crate) fn vfs_read_dir(&mut self, path: &Path) -> std::io::Result<Vec<(String, String)>> {
        enum ReadDirAction<'p> {
            Virtual(PathBuf),
            Filtered(Vec<(String, String)>),
            Host(Cow<'p, Path>),
        }
        let action = match self.resolve_store_path(path) {
            ResolvedStorePath::FilteredOut => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("path '{}' does not exist", path.display()),
                ));
            }
            ResolvedStorePath::VirtualMount(host) => ReadDirAction::Virtual(host),
            ResolvedStorePath::Pending {
                host_path,
                allowed: Some(allow_set),
            } => ReadDirAction::Filtered(read_dir_entries_filtered(&host_path, Some(allow_set))?),
            ResolvedStorePath::Pending {
                host_path,
                allowed: None,
            } => ReadDirAction::Host(Cow::Owned(host_path)),
            ResolvedStorePath::Direct(p) => ReadDirAction::Host(Cow::Borrowed(p)),
        };
        match action {
            ReadDirAction::Virtual(host) => {
                let entries = read_dir_entries_filtered(&host, None)?;
                if let Some(ref mut vfs) = self.vfs_trace {
                    vfs.record_immutable_store_dir(path);
                }
                Ok(entries)
            }
            ReadDirAction::Filtered(entries) => Ok(entries),
            ReadDirAction::Host(p) => {
                if let Some(ref mut vfs) = self.vfs_trace {
                    vfs.read_dir_entries(&p)
                } else {
                    read_dir_entries_filtered(&p, None)
                }
            }
        }
    }

    pub fn add_search_path(&mut self, prefix: String, path: PathBuf) {
        self.nix_path.insert(0, (prefix, path));
    }

    pub fn set_base_dir(&mut self, dir: PathBuf) {
        self.base_dir = dir;
        self.raw_import_cache.retain(|p, _| p.is_absolute());
        self.canon_path_cache.retain(|p, _| p.is_absolute());
    }

    fn init_helper_chunks(&mut self) {
        let synthetic_src = self.sources.add("<builtin>", None, String::new());
        let span = Span::default();

        // call1_thunk_chunk: returns (upvalue[0] upvalue[1])
        let id1 = self.chunks.len() as ChunkId;
        let mut c1 = Chunk::new(id1, synthetic_src, span);
        c1.num_regs = 2;
        c1.num_upvalues = 2;
        c1.emit(Op::LoadUpvalue { dst: 0, idx: 0 }, span);
        c1.emit(Op::LoadUpvalue { dst: 1, idx: 1 }, span);
        c1.emit(
            Op::Call {
                dst: 0,
                callee: 0,
                arg: 1,
            },
            span,
        );
        c1.emit(Op::Return { src: 0 }, span);
        let c1_start = self.code_pool.len() as u32;
        self.code_pool.extend_from_slice(&c1.code);
        self.span_pool.extend_from_slice(&c1.spans);
        let c1_end = self.code_pool.len() as u32;
        self.chunk_code_range.push((c1_start, c1_end));
        self.chunk_regs_source.push((c1.num_regs, c1.source_id));
        self.chunk_curried2.push(None);
        c1.code = Vec::new();
        c1.spans = Vec::new();
        self.chunks.push(c1);
        self.chunk_ic_base.push(self.ic_table.len());
        self.chunk_const_base.push(self.key_slice_cache.len());
        #[cfg(feature = "jit")]
        self.call_counts.push(0);
        self.call1_thunk_chunk = id1;

        // call2_thunk_chunk: returns ((upvalue[0] upvalue[1]) upvalue[2])
        let id2 = self.chunks.len() as ChunkId;
        let mut c2 = Chunk::new(id2, synthetic_src, span);
        c2.num_regs = 3;
        c2.num_upvalues = 3;
        c2.emit(Op::LoadUpvalue { dst: 0, idx: 0 }, span);
        c2.emit(Op::LoadUpvalue { dst: 1, idx: 1 }, span);
        c2.emit(
            Op::Call {
                dst: 0,
                callee: 0,
                arg: 1,
            },
            span,
        );
        c2.emit(Op::LoadUpvalue { dst: 2, idx: 2 }, span);
        c2.emit(
            Op::Call {
                dst: 0,
                callee: 0,
                arg: 2,
            },
            span,
        );
        c2.emit(Op::Return { src: 0 }, span);
        let c2_start = self.code_pool.len() as u32;
        self.code_pool.extend_from_slice(&c2.code);
        self.span_pool.extend_from_slice(&c2.spans);
        let c2_end = self.code_pool.len() as u32;
        self.chunk_code_range.push((c2_start, c2_end));
        self.chunk_regs_source.push((c2.num_regs, c2.source_id));
        self.chunk_curried2.push(None);
        c2.code = Vec::new();
        c2.spans = Vec::new();
        self.chunks.push(c2);
        self.chunk_ic_base.push(self.ic_table.len());
        self.chunk_const_base.push(self.key_slice_cache.len());
        #[cfg(feature = "jit")]
        self.call_counts.push(0);
        self.call2_thunk_chunk = id2;

        // select_attr_thunk_chunk: sentinel chunk for native inline `set.<key>` thunks (`inherit (src) ...`).
        let id3 = self.chunks.len() as ChunkId;
        let c3 = Chunk::new(id3, synthetic_src, span);
        let c3_pos = self.code_pool.len() as u32;
        self.chunk_code_range.push((c3_pos, c3_pos));
        self.chunk_regs_source.push((0, c3.source_id));
        self.chunk_curried2.push(None);
        self.chunks.push(c3);
        self.chunk_ic_base.push(self.ic_table.len());
        self.chunk_const_base.push(self.key_slice_cache.len());
        #[cfg(feature = "jit")]
        self.call_counts.push(0);
        self.select_attr_thunk_chunk = id3;
    }

    fn init_globals(&mut self) {
        // Basic constants
        let k_true = self.interner.intern("true");
        let k_false = self.interner.intern("false");
        let k_null = self.interner.intern("null");
        self.globals.insert(k_true, Value::bool(true));
        self.globals.insert(k_false, Value::bool(false));
        self.globals.insert(k_null, Value::null());

        let mut builtins_entries: Vec<AttrEntry> = Vec::with_capacity(BuiltinId::ALL.len() + 10);
        builtins_entries.push(AttrEntry {
            key: k_true,
            value: Value::bool(true),
        });
        builtins_entries.push(AttrEntry {
            key: k_false,
            value: Value::bool(false),
        });
        builtins_entries.push(AttrEntry {
            key: k_null,
            value: Value::null(),
        });

        for &bid in BuiltinId::ALL {
            let name = bid.name();
            let sym = self.interner.intern(name);
            let val = Value::builtin(bid as u16);
            builtins_entries.push(AttrEntry {
                key: sym,
                value: val,
            });

            // Register legacy `__<name>` global aliases
            let dunder = self.interner.intern(&format!("__{name}"));
            self.globals.insert(dunder, val);
        }

        // Builtin metadata attributes
        let current_sys = detect_current_system();
        let sys_val = Value::string_plain(self.interner.intern(&current_sys));
        let ver_val = Value::string_plain(self.interner.intern("2.24.0-jix"));
        let lang_ver = Value::int_inline(6);
        let store_dir = Value::string_plain(self.interner.intern("/nix/store"));
        let now_secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let cur_time = self.heap.make_int(now_secs);

        // `builtins.nixPath`
        let prefix_sym = self.interner.intern("prefix");
        let path_sym = self.interner.intern("path");
        let nix_path_items: Vec<Value> = self
            .nix_path
            .iter()
            .map(|(pref, p)| {
                let pref_v = Value::string_plain(self.interner.intern(pref));
                let path_v = Value::string_plain(self.interner.intern(&p.to_string_lossy()));
                Value::attrset(self.heap.alloc_attrset(vec![
                    AttrEntry {
                        key: prefix_sym,
                        value: pref_v,
                    },
                    AttrEntry {
                        key: path_sym,
                        value: path_v,
                    },
                ]))
            })
            .collect();
        let nix_path_val = Value::list(self.heap.alloc_list(&nix_path_items));

        for (name, val) in [
            ("currentSystem", sys_val),
            ("currentTime", cur_time),
            ("nixVersion", ver_val),
            ("langVersion", lang_ver),
            ("storeDir", store_dir),
            ("nixPath", nix_path_val),
        ] {
            let sym = self.interner.intern(name);
            builtins_entries.push(AttrEntry {
                key: sym,
                value: val,
            });
            let dunder = self.interner.intern(&format!("__{name}"));
            self.globals.insert(dunder, val);
        }

        // Top-level global functions available without `builtins.` prefix
        for bid in [
            BuiltinId::Abort,
            BuiltinId::BaseNameOf,
            BuiltinId::DerivationStrict,
            BuiltinId::DirOf,
            BuiltinId::FetchGit,
            BuiltinId::FetchTarball,
            BuiltinId::FetchTree,
            BuiltinId::FromTOML,
            BuiltinId::Import,
            BuiltinId::IsNull,
            BuiltinId::Map,
            BuiltinId::Placeholder,
            BuiltinId::RemoveAttrs,
            BuiltinId::ScopedImport,
            BuiltinId::Throw,
            BuiltinId::ToString,
        ] {
            let sym = self.interner.intern(bid.name());
            self.globals.insert(sym, Value::builtin(bid as u16));
        }

        // Create `builtins` attrset first (without self-ref and `derivation`, then add both)
        let builtins_sym = self.interner.intern("builtins");
        let temp_set = self.heap.alloc_attrset(builtins_entries.clone());
        self.globals.insert(builtins_sym, Value::attrset(temp_set));

        // Native Rust `derivation` wrapper (semantically identical to `<nix/derivation.nix>`,
        // zero interpreted wrapper overhead & single-pass attrset construction!).
        let drv_fn = Value::builtin(BuiltinId::Derivation as u16);
        let drv_sym = self.interner.intern("derivation");
        self.globals.insert(drv_sym, drv_fn);
        builtins_entries.push(AttrEntry {
            key: drv_sym,
            value: drv_fn,
        });

        // Finalize `builtins` with self-reference (`builtins.builtins`) via a lazy thunk!
        let self_thunk = self.heap.alloc_placeholder_thunk();
        builtins_entries.push(AttrEntry {
            key: builtins_sym,
            value: Value::thunk(self_thunk),
        });
        let final_builtins = Value::attrset(self.heap.alloc_attrset(builtins_entries));
        self.heap.finish_thunk(self_thunk, final_builtins);
        self.globals.insert(builtins_sym, final_builtins);
    }

    /// Evaluate a Nix expression string and return its WHNF `Value`.
    pub fn eval_str(&mut self, src: &str) -> Result<Value, EvalError> {
        self.eval_str_named("<string>", src)
    }

    pub fn eval_str_named(&mut self, name: &str, src: &str) -> Result<Value, EvalError> {
        if self.debug_mode && self.debug_frames.is_empty() {
            self.last_debug_trace.clear();
        }
        let source_id = self.sources.add(name, None, src.to_owned());
        let chunk_id = self.compile_source(source_id, &[], None)?;
        let val = self.run_chunk(chunk_id, FrameUpvalues::None, None)?;
        self.force(val)
    }

    /// Evaluate a Nix file on disk and return its WHNF `Value`.
    pub fn eval_file(&mut self, path: &Path) -> Result<Value, EvalError> {
        if self.debug_mode && self.debug_frames.is_empty() {
            self.last_debug_trace.clear();
        }
        let (canon, is_dir) = self.canonicalize_logical_entry(path);
        let file_path = if is_dir {
            let d = canon.join("default.nix");
            self.canonicalize_logical_entry(&d).0
        } else {
            canon
        };
        let text = self.vfs_read_to_string(&file_path).map_err(|e| {
            EvalError::runtime(
                RuntimeErrorKind::IoError,
                format!("cannot read '{}': {e}", file_path.display()),
                0,
                Span::default(),
            )
        })?;
        let source_id = self.sources.add(
            file_path.to_string_lossy().into_owned(),
            Some(file_path),
            text,
        );
        let chunk_id = self.compile_source(source_id, &[], None)?;
        let val = self.run_chunk(chunk_id, FrameUpvalues::None, None)?;
        self.force(val)
    }

    pub(crate) fn import_file(
        &mut self,
        path: &Path,
        extra_scope: &[(StringId, Value)],
        span: Span,
        caller_source_id: SourceId,
    ) -> Result<Value, EvalError> {
        // Ultra-fast zero-syscall cache hit by raw path (checked BEFORE `canonicalize()` / `stat`!).
        if extra_scope.is_empty()
            && let Some(&cached) = self.raw_import_cache.get(path)
        {
            return self.force(cached);
        }

        // Handle built-in virtual `<nix/...>` files (upstream Nix corepkgs).
        if let Some(s) = path.to_str()
            && let Some(virtual_src) = match s {
                "<nix/fetchurl.nix>" => Some(FETCHURL_NIX),
                "<nix/derivation.nix>" => Some(DERIVATION_NIX),
                _ => None,
            }
        {
            if extra_scope.is_empty()
                && let Some(&cached) = self.import_cache.get(path)
            {
                self.raw_import_cache.insert(path.to_path_buf(), cached);
                return self.force(cached);
            }
            let val = self.eval_str_named(s, virtual_src)?;
            if extra_scope.is_empty() {
                self.import_cache.insert(path.to_path_buf(), val);
                self.raw_import_cache.insert(path.to_path_buf(), val);
            }
            return Ok(val);
        }

        let was_pending_remapped = match self.resolve_store_path(path) {
            ResolvedStorePath::FilteredOut => {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!(
                        "cannot import '{}': No such file or directory",
                        path.display()
                    ),
                    caller_source_id,
                    span,
                ));
            }
            ResolvedStorePath::Pending { .. } => true,
            ResolvedStorePath::VirtualMount(_) | ResolvedStorePath::Direct(_) => false,
        };

        // Zero-syscall L1.5 fast path for immutable `/nix/store/` paths (both real `/nix/store/`
        // and verified Nix-less virtual store mounts!): an L1.5 entry is only written under
        // a canonical `/nix/store/` path, so a hit proves canonicality & existence with 0 syscalls!
        if extra_scope.is_empty()
            && !was_pending_remapped
            && let Some(ref reader) = self.l15_reader
            && let Some(s) = path.to_str()
            && s.starts_with("/nix/store/")
            && is_clean_abs_path(s)
        {
            let direct_hit = if s.ends_with(".nix") {
                reader.get_bytecode(s).map(|blob| (s.to_owned(), blob))
            } else {
                let candidate = format!("{s}/default.nix");
                reader
                    .get_bytecode(&candidate)
                    .map(|blob| (candidate, blob))
            };
            if let Some((canon_str, blob)) = direct_hit {
                let canon = PathBuf::from(&canon_str);
                if let Some(&cached) = self.import_cache.get(&canon) {
                    self.raw_import_cache.insert(path.to_path_buf(), cached);
                    return self.force(cached);
                }
                let source_id = self
                    .sources
                    .add(canon_str, Some(canon.clone()), String::new());
                let base_chunk_id = self.chunks.len() as ChunkId;
                if let Some(flat) = decode_program_into(
                    &blob,
                    base_chunk_id,
                    source_id,
                    &self.interner,
                    &mut self.code_pool,
                    &mut self.span_pool,
                ) {
                    if let Some(ref mut vfs) = self.vfs_trace {
                        vfs.record_immutable_store_file(&canon);
                    }
                    self.profile.l15_bc_hits += 1;
                    self.profile.files_loaded += 1;
                    let chunk_id = self.load_flat_chunks(flat);
                    let val = self
                        .run_chunk(chunk_id, FrameUpvalues::None, None)
                        .and_then(|v| self.force(v))?;
                    self.import_cache.insert(canon, val);
                    self.raw_import_cache.insert(path.to_path_buf(), val);
                    return Ok(val);
                }
            }
        }

        let (canon_or_dir, is_dir) = self.canonicalize_logical_entry(path);
        let canon = if is_dir {
            let d = canon_or_dir.join("default.nix");
            if was_pending_remapped
                && matches!(self.resolve_store_path(&d), ResolvedStorePath::FilteredOut)
            {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("cannot import '{}': No such file or directory", d.display()),
                    caller_source_id,
                    span,
                ));
            }
            self.canonicalize_logical_entry(&d).0
        } else {
            canon_or_dir
        };

        if extra_scope.is_empty()
            && !was_pending_remapped
            && let Some(&cached) = self.import_cache.get(&canon)
        {
            self.raw_import_cache.insert(path.to_path_buf(), cached);
            return self.force(cached);
        }

        let canon_str = canon.to_string_lossy().into_owned();
        let is_immutable_store =
            extra_scope.is_empty() && !was_pending_remapped && canon_str.starts_with("/nix/store/");

        // L1.5 persistent bytecode cache fast path for immutable `/nix/store/` files
        // (including symlinked `NIX_PATH` entries like `/etc/nixpkgs-path`!): skips I/O, parse, AND compile!
        let chunk_id = if is_immutable_store
            && let Some(ref reader) = self.l15_reader
            && let Some(blob) = reader.get_bytecode(&canon_str)
        {
            let source_id = self
                .sources
                .add(canon_str.clone(), Some(canon.clone()), String::new());
            let base_chunk_id = self.chunks.len() as ChunkId;
            if let Some(flat) = decode_program_into(
                &blob,
                base_chunk_id,
                source_id,
                &self.interner,
                &mut self.code_pool,
                &mut self.span_pool,
            ) {
                if let Some(ref mut vfs) = self.vfs_trace {
                    vfs.record_immutable_store_file(&canon);
                }
                self.profile.l15_bc_hits += 1;
                self.profile.files_loaded += 1;
                self.load_flat_chunks(flat)
            } else {
                // Corrupt/version-mismatched blob: fall through to fresh compile.
                let t_io = std::time::Instant::now();
                let text = self.vfs_read_to_string(&canon).map_err(|e| {
                    EvalError::runtime(
                        RuntimeErrorKind::IoError,
                        format!("cannot import '{}': {e}", canon.display()),
                        caller_source_id,
                        span,
                    )
                })?;
                self.profile.io_ns += t_io.elapsed().as_nanos() as u64;
                self.profile.files_loaded += 1;
                let source_id = self
                    .sources
                    .add(canon_str.clone(), Some(canon.clone()), text);
                self.compile_source(source_id, &[], Some(canon_str))?
            }
        } else {
            let preparsed = if is_immutable_store {
                self.preparsed_files
                    .remove(path)
                    .or_else(|| self.preparsed_files.remove(&canon))
            } else {
                None
            };
            let (source_id, preparsed_ast) = if let Some((text, ast)) = preparsed {
                if let Some(ref mut vfs) = self.vfs_trace {
                    vfs.record_immutable_store_file(&canon);
                }
                self.profile.files_loaded += 1;
                let sid = self
                    .sources
                    .add(canon_str.clone(), Some(canon.clone()), text);
                (sid, Some(ast))
            } else {
                let t_io = std::time::Instant::now();
                let text = self.vfs_read_to_string(&canon).map_err(|e| {
                    EvalError::runtime(
                        RuntimeErrorKind::IoError,
                        format!("cannot import '{}': {e}", canon.display()),
                        caller_source_id,
                        span,
                    )
                })?;
                self.profile.io_ns += t_io.elapsed().as_nanos() as u64;
                self.profile.files_loaded += 1;
                let sid = self
                    .sources
                    .add(canon_str.clone(), Some(canon.clone()), text);
                (sid, None)
            };
            let extra_names: Vec<StringId> = extra_scope.iter().map(|&(k, _)| k).collect();
            let cache_key = if is_immutable_store && self.l15_reader.is_some() {
                Some(canon_str)
            } else {
                None
            };
            let base_chunk_before = self.chunks.len();
            let cid = match preparsed_ast {
                Some(ast) => self.compile_parsed_source(source_id, ast, &extra_names, cache_key)?,
                None => self.compile_source(source_id, &extra_names, cache_key)?,
            };
            if !extra_scope.is_empty() {
                let mut scope_map = FxHashMap::default();
                for &(k, v) in extra_scope {
                    scope_map.insert(k, v);
                }
                let rc = Rc::new(scope_map);
                if self.chunk_scopes.len() < self.chunks.len() {
                    self.chunk_scopes.resize(self.chunks.len(), None);
                }
                for slot in &mut self.chunk_scopes[base_chunk_before..self.chunks.len()] {
                    *slot = Some(Rc::clone(&rc));
                }
            }
            cid
        };

        let val = self
            .run_chunk(chunk_id, FrameUpvalues::None, None)
            .and_then(|v| self.force(v))?;
        if extra_scope.is_empty() && !was_pending_remapped {
            self.import_cache.insert(canon, val);
            self.raw_import_cache.insert(path.to_path_buf(), val);
        }
        Ok(val)
    }

    pub(crate) fn compile_source(
        &mut self,
        source_id: SourceId,
        extra_globals: &[StringId],
        l15_cache_key: Option<String>,
    ) -> Result<ChunkId, EvalError> {
        let (ast, parse_ns) = {
            let text = &self.sources.get(source_id).unwrap().text;
            let t_parse = std::time::Instant::now();
            let ast = parse(text).map_err(|err| EvalError::Parse { err, source_id })?;
            let parse_ns = t_parse.elapsed().as_nanos() as u64;
            (Arc::new(ast), parse_ns)
        };
        self.profile.parse_ns += parse_ns;
        self.compile_parsed_source(source_id, ast, extra_globals, l15_cache_key)
    }

    fn compile_parsed_source(
        &mut self,
        source_id: SourceId,
        ast: Arc<Ast>,
        extra_globals: &[StringId],
        l15_cache_key: Option<String>,
    ) -> Result<ChunkId, EvalError> {
        let base_chunk_id = self.chunks.len() as ChunkId;
        let allow_lazy = extra_globals.is_empty();
        let (flat, comp_ns) = {
            let text = &self.sources.get(source_id).unwrap().text;
            let t_comp = std::time::Instant::now();
            let flat = compile_flat_into_opts(
                &ast,
                text,
                &self.interner,
                source_id,
                base_chunk_id,
                &self.base_globals,
                extra_globals,
                allow_lazy,
                &mut self.compiler_scratch,
                &mut self.code_pool,
                &mut self.span_pool,
            )
            .map_err(|err| EvalError::Compile { err, source_id })?;
            let comp_ns = t_comp.elapsed().as_nanos() as u64;
            (flat, comp_ns)
        };
        self.profile.compile_ns += comp_ns;

        if !flat.deferred.is_empty() {
            // Retain `Arc<Ast>` so deferred attrset thunks can compile on demand on first force.
            // Skip L1.5 serialization for lazy files — on-demand compilation only touches forced
            // attributes (~0.1 ms) and avoids writing thousands of unused chunks into `eval.redb`.
            self.sources.set_ast(source_id, ast);
        } else if let Some(key) = l15_cache_key {
            let blob = encode_flat_program(
                &flat,
                &self.code_pool,
                &self.span_pool,
                base_chunk_id,
                &self.interner,
            );
            self.l15_pending_bc.push((key, blob));
        }

        Ok(self.load_flat_chunks(flat))
    }

    fn compile_deferred_chunk(&mut self, chunk_id: ChunkId) -> Result<(), EvalError> {
        let Some(desc) = self.deferred_chunks.remove(&chunk_id) else {
            return Ok(());
        };
        let (ast, text) = {
            let sf = self
                .sources
                .get(desc.source_id)
                .expect("deferred chunk source must exist");
            (
                Arc::clone(
                    sf.ast
                        .as_ref()
                        .expect("deferred chunk source must retain Arc<Ast>"),
                ),
                Arc::clone(&sf.text),
            )
        };
        let next_chunk_id = self.chunks.len() as ChunkId;
        let t_comp = std::time::Instant::now();
        let flat = compile_deferred_expr_into(
            &ast,
            &text,
            &self.interner,
            &desc,
            next_chunk_id,
            &self.base_globals,
            &mut self.compiler_scratch,
            &mut self.code_pool,
            &mut self.span_pool,
        )
        .map_err(|err| EvalError::Compile {
            err,
            source_id: desc.source_id,
        })?;
        self.profile.compile_ns += t_comp.elapsed().as_nanos() as u64;

        let mut chunks_iter = flat.chunks.into_iter();
        let mut ranges_iter = flat.code_ranges.into_iter();
        if let (Some(root_ch), Some(root_range)) = (chunks_iter.next(), ranges_iter.next()) {
            let idx = chunk_id as usize;
            let plan = detect_curried2_plan(
                &root_ch,
                &self.code_pool[root_range.0 as usize..root_range.1 as usize],
            );
            self.chunk_code_range[idx] = root_range;
            self.chunk_regs_source[idx] = (root_ch.num_regs, root_ch.source_id);
            self.chunk_curried2[idx] = plan;

            let ic_len = root_ch.num_ic_slots as usize;
            let ic_base = self.ic_table.len();
            self.chunk_ic_base[idx] = ic_base;
            self.ic_table.resize(ic_base + ic_len, (0, 0));

            let const_len = root_ch.constants.len();
            let const_base = self.key_slice_cache.len();
            self.chunk_const_base[idx] = const_base;
            self.key_slice_cache
                .resize(const_base + const_len, KeySliceEntry::Uninit);

            self.chunks[idx] = root_ch;
        }

        // Append any nested sub-chunks compiled inside this attribute's expression.
        for (ch, range) in chunks_iter.zip(ranges_iter) {
            let plan =
                detect_curried2_plan(&ch, &self.code_pool[range.0 as usize..range.1 as usize]);
            self.chunk_code_range.push(range);
            self.chunk_regs_source.push((ch.num_regs, ch.source_id));
            self.chunk_curried2.push(plan);

            let ic_len = ch.num_ic_slots as usize;
            let ic_base = self.ic_table.len();
            self.chunk_ic_base.push(ic_base);
            self.ic_table.resize(ic_base + ic_len, (0, 0));

            let const_len = ch.constants.len();
            let const_base = self.key_slice_cache.len();
            self.chunk_const_base.push(const_base);
            self.key_slice_cache
                .resize(const_base + const_len, KeySliceEntry::Uninit);

            #[cfg(feature = "jit")]
            self.call_counts.push(0);
            self.chunks.push(ch);
        }
        for sub_desc in flat.deferred {
            self.deferred_chunks.insert(sub_desc.chunk_id, sub_desc);
        }
        Ok(())
    }

    fn load_flat_chunks(&mut self, flat: FlatCompiledChunks) -> ChunkId {
        let num_chunks = flat.chunks.len();
        self.chunks.reserve(num_chunks);
        self.chunk_code_range.reserve(num_chunks);
        self.chunk_regs_source.reserve(num_chunks);
        self.chunk_curried2.reserve(num_chunks);
        self.chunk_ic_base.reserve(num_chunks);
        self.chunk_const_base.reserve(num_chunks);
        let mut total_ic = 0usize;
        let mut total_consts = 0usize;
        for c in &flat.chunks {
            total_ic += c.num_ic_slots as usize;
            total_consts += c.constants.len();
        }
        self.ic_table.reserve(total_ic);
        self.key_slice_cache.reserve(total_consts);
        for (ch, range) in flat.chunks.into_iter().zip(flat.code_ranges) {
            let plan =
                detect_curried2_plan(&ch, &self.code_pool[range.0 as usize..range.1 as usize]);
            self.chunk_code_range.push(range);
            self.chunk_regs_source.push((ch.num_regs, ch.source_id));
            self.chunk_curried2.push(plan);

            let ic_len = ch.num_ic_slots as usize;
            let ic_base = self.ic_table.len();
            self.chunk_ic_base.push(ic_base);
            self.ic_table.resize(ic_base + ic_len, (0, 0));

            let const_len = ch.constants.len();
            let const_base = self.key_slice_cache.len();
            self.chunk_const_base.push(const_base);
            self.key_slice_cache
                .resize(const_base + const_len, KeySliceEntry::Uninit);

            #[cfg(feature = "jit")]
            self.call_counts.push(0);
            self.chunks.push(ch);
        }
        for desc in flat.deferred {
            self.deferred_chunks.insert(desc.chunk_id, desc);
        }
        flat.root_chunk
    }

    /// Call a Nix function value with an attribute set constructed from `(name, Value)` pairs
    /// (used for CLI `--arg` / `--argstr` application).
    pub fn call_with_attr_args(
        &mut self,
        callee: Value,
        args: Vec<(String, Value)>,
    ) -> Result<Value, EvalError> {
        let entries: Vec<AttrEntry> = args
            .into_iter()
            .map(|(k, v)| AttrEntry {
                key: self.interner.intern(&k),
                value: v,
            })
            .collect();
        let arg_set = Value::attrset(self.heap.alloc_attrset(entries));
        let res = self.call_value(callee, arg_set, Span::default(), 0)?;
        self.force(res)
    }

    /// Call a Nix function with an empty attrset `{}` (used by `jix print-dev-env` / `shell.nix`).
    pub fn call_with_empty_set(&mut self, callee: Value) -> Result<Value, EvalError> {
        self.call_with_attr_args(callee, Vec::new())
    }

    /// Apply a Nix function to a single argument value and force the result (used by `jix eval --apply`).
    pub fn apply_value(&mut self, callee: Value, arg: Value) -> Result<Value, EvalError> {
        let res = self.call_value(callee, arg, Span::default(), 0)?;
        self.force(res)
    }

    /// Format a value as Nix syntax (set `strict = true` for `--strict` deep evaluation).
    pub fn format_value(&mut self, val: Value, strict: bool) -> Result<String, EvalError> {
        format_nix_value(self, val, strict)
    }

    /// Serialize a value to JSON string (matches `nix-instantiate --eval --json --strict`).
    pub fn format_json(&mut self, val: Value) -> Result<String, EvalError> {
        let (jv, _) = value_to_json(self, val, Span::default(), 0)?;
        serde_json::to_string(&jv).map_err(|e| {
            EvalError::runtime(RuntimeErrorKind::Other, e.to_string(), 0, Span::default())
        })
    }

    /// Force a `Value` to Weak Head Normal Form (WHNF) via the single-threaded unsync
    /// `Thunk` fast path (zero `lock cmpxchg` atomic barriers while `&mut self` is held).
    #[inline]
    pub fn force(&mut self, mut val: Value) -> Result<Value, EvalError> {
        while let Some(tid) = val.as_thunk() {
            let (chunk_id, call1_pair) = match self.heap.try_claim_thunk_unsync(tid, self.thread_id)
            {
                ThunkClaim::AlreadyEvaluated(v) => return Ok(v),
                ThunkClaim::Claimed {
                    chunk_id, upvalues, ..
                } => {
                    if chunk_id == self.call1_thunk_chunk {
                        (chunk_id, (upvalues[0], upvalues[1]))
                    } else {
                        (chunk_id, (Value::null(), Value::null()))
                    }
                }
                ThunkClaim::Cycle | ThunkClaim::Blackholed => {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::InfiniteRecursion,
                        "infinite recursion encountered",
                        0,
                        Span::default(),
                    ));
                }
                ThunkClaim::Contended => {
                    unreachable!(
                        "single-threaded Phase 1 VM cannot encounter cross-thread contention"
                    )
                }
            };

            let eval_res = if chunk_id == self.call1_thunk_chunk {
                self.call_value(call1_pair.0, call1_pair.1, Span::default(), 0)
            } else if chunk_id == self.call2_thunk_chunk {
                let (func, arg1, arg2) =
                    if let Some((func, key_sid, arg2)) = self.heap.thunk_call2_str(tid) {
                        (func, Value::string_plain(key_sid), arg2)
                    } else {
                        let uvs = self.heap.thunk_upvalues(tid);
                        (uvs[0], uvs[1], uvs[2])
                    };
                self.call_value2(func, arg1, arg2, Span::default(), 0)
            } else if chunk_id == self.select_attr_thunk_chunk {
                let (set_val, key_sid) = self
                    .heap
                    .thunk_select_attr(tid)
                    .expect("select_attr_thunk_chunk expects INLINE_SELECT_ATTR_FLAG");
                match self.expect_attrset(set_val, Span::default(), 0) {
                    Ok(aid) => match self.heap.attrset_get(aid, key_sid) {
                        Some(v) => Ok(v),
                        None => Err(EvalError::runtime(
                            RuntimeErrorKind::MissingAttribute,
                            format!("attribute '{}' missing", self.interner.resolve(key_sid)),
                            0,
                            Span::default(),
                        )),
                    },
                    Err(e) => Err(e),
                }
            } else {
                let (cs, ce) = self.chunk_code_range[chunk_id as usize];
                if cs == ce
                    && self.deferred_chunks.contains_key(&chunk_id)
                    && let Err(e) = self.compile_deferred_chunk(chunk_id)
                {
                    self.heap.reset_thunk_on_error_unsync(tid);
                    return Err(e);
                }
                self.run_chunk(chunk_id, FrameUpvalues::Thunk(tid), None)
            };

            match eval_res {
                Ok(v) => {
                    let whnf = if v.is_thunk() {
                        match self.force(v) {
                            Ok(w) => w,
                            Err(e) => {
                                self.heap.reset_thunk_on_error_unsync(tid);
                                if self.debug_mode {
                                    self.debug_record_thunk_unwind(chunk_id);
                                }
                                return Err(e);
                            }
                        }
                    } else {
                        v
                    };
                    self.heap.finish_thunk_unsync(tid, whnf);
                    val = whnf;
                }
                Err(mut e) => {
                    self.heap.reset_thunk_on_error_unsync(tid);
                    if let EvalError::Runtime {
                        kind: RuntimeErrorKind::InfiniteRecursion,
                        ref mut source_id,
                        ref mut span,
                        ..
                    } = e
                    {
                        let ch = &self.chunks[chunk_id as usize];
                        if *source_id == 0 && *span == Span::default() {
                            *source_id = ch.source_id;
                            *span = ch.span;
                        }
                        let desc = match ch.name {
                            Some(sym) => {
                                format!("while evaluating '{}'", self.interner.resolve(sym))
                            }
                            None => "while evaluating a thunk".into(),
                        };
                        e.push_trace(StackFrameInfo {
                            description: desc,
                            source_id: ch.source_id,
                            span: ch.span,
                        });
                    }
                    return Err(e);
                }
            }
        }
        Ok(val)
    }

    /// Deeply force a `Value` (lists and attrsets recursively), sparking parallel
    /// lock-free `rayon` evaluation for independent list element thunks while
    /// guarding against cyclic structures (matching CppNix `forceValueDeep`).
    pub fn deep_force(&mut self, val: Value) -> Result<Value, EvalError> {
        let mut visited_sets = FxHashSet::default();
        let mut visited_lists = FxHashSet::default();
        self.deep_force_rec(val, &mut visited_sets, &mut visited_lists)
    }

    fn deep_force_rec(
        &mut self,
        val: Value,
        visited_sets: &mut FxHashSet<AttrSetId>,
        visited_lists: &mut FxHashSet<ListId>,
    ) -> Result<Value, EvalError> {
        let val = self.force(val)?;
        match val.tag() {
            ValueTag::List => {
                let lid = val.as_list().unwrap();
                if !visited_lists.insert(lid) {
                    return Ok(val);
                }
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                if items.len() >= 4 {
                    // Warm shared outer thunks (e.g. recursive closures) on element 0 first,
                    // then speculatively force remaining unevaluated thunks in parallel!
                    self.deep_force_rec(items[0], visited_sets, visited_lists)?;
                    let pending_thunks: Vec<ThunkId> =
                        items[1..].iter().filter_map(|v| v.as_thunk()).collect();
                    if pending_thunks.len() >= 2 {
                        let frozen = self.heap.freeze();
                        parallel_force_thunks(
                            frozen,
                            &self.chunks,
                            &self.code_pool,
                            &self.chunk_code_range,
                            &self.globals,
                            self.empty_list,
                            self.empty_attrset,
                            &pending_thunks,
                            #[cfg(feature = "jit")]
                            self.jit.as_ref(),
                        );
                    }
                    for &item in &items[1..] {
                        self.deep_force_rec(item, visited_sets, visited_lists)?;
                    }
                } else {
                    for item in items {
                        self.deep_force_rec(item, visited_sets, visited_lists)?;
                    }
                }
            }
            ValueTag::AttrSet => {
                let aid = val.as_attrset().unwrap();
                if !visited_sets.insert(aid) {
                    return Ok(val);
                }
                let vals: Vec<Value> = self.heap.attrset_values(aid).to_vec();
                if vals.len() >= 32 {
                    self.deep_force_rec(vals[0], visited_sets, visited_lists)?;
                    self.speculative_parallel_force_values(&vals[1..], 32);
                    for &v in &vals[1..] {
                        self.deep_force_rec(v, visited_sets, visited_lists)?;
                    }
                } else {
                    for v in vals {
                        self.deep_force_rec(v, visited_sets, visited_lists)?;
                    }
                }
            }
            _ => {}
        }
        Ok(val)
    }

    /// Speculatively evaluate unevaluated thunks in `vals` in parallel across `rayon` workers
    /// when enough thunks are present to amortize thread-pool wakeup.
    /// Speculatively read + parse large lists of immutable `/nix/store/` `.nix` module paths
    /// (e.g. `nixos/modules/module-list.nix`, `home-manager/modules/modules.nix`) in parallel
    /// across CPU cores via `rayon` before `lib/modules.nix` imports them sequentially.
    #[inline(never)]
    fn maybe_speculative_preparse_list(&mut self, reg_start: usize, len: usize) {
        let mut to_parse: Vec<(PathBuf, PathBuf)> = Vec::new();
        for &v in &self.reg_stack[reg_start..reg_start + len] {
            let Some(pid) = v.as_path() else {
                continue;
            };
            let pstr = self.heap.path(pid);
            if !pstr.ends_with(".nix") || !pstr.starts_with("/nix/store/") {
                continue;
            }
            let p = Path::new(pstr);
            if self.raw_import_cache.contains_key(p) || self.preparsed_files.contains_key(p) {
                continue;
            }
            let host = match self.resolve_store_path(p) {
                ResolvedStorePath::Direct(dp) => dp.to_path_buf(),
                ResolvedStorePath::VirtualMount(vp) => vp,
                ResolvedStorePath::Pending { .. } | ResolvedStorePath::FilteredOut => continue,
            };
            to_parse.push((p.to_path_buf(), host));
        }
        if to_parse.len() < 24 {
            return;
        }
        // Skip speculative parsing if L1.5 bytecode cache is already warm for this module list.
        if let Some(ref reader) = self.l15_reader
            && let Some((first_logical, _)) = to_parse.first()
            && let Some(first_str) = first_logical.to_str()
            && reader.get_bytecode(first_str).is_some()
        {
            return;
        }
        let t0 = std::time::Instant::now();
        let parsed: Vec<(PathBuf, String, Arc<Ast>)> = to_parse
            .into_par_iter()
            .filter_map(|(logical, host)| {
                let text = std::fs::read_to_string(&host).ok()?;
                let ast = parse(&text).ok()?;
                Some((logical, text, Arc::new(ast)))
            })
            .collect();
        self.profile.parse_ns += t0.elapsed().as_nanos() as u64;
        self.preparsed_files.reserve(parsed.len());
        for (logical, text, ast) in parsed {
            self.preparsed_files.insert(logical, (text, ast));
        }
    }

    pub(crate) fn speculative_parallel_force_values(&self, vals: &[Value], min_thunks: usize) {
        if vals.len() < min_thunks {
            return;
        }
        let pending_thunks: Vec<ThunkId> = vals.iter().filter_map(|v| v.as_thunk()).collect();
        if pending_thunks.len() >= min_thunks {
            let frozen = self.heap.freeze();
            parallel_force_thunks(
                frozen,
                &self.chunks,
                &self.code_pool,
                &self.chunk_code_range,
                &self.globals,
                self.empty_list,
                self.empty_attrset,
                &pending_thunks,
                #[cfg(feature = "jit")]
                self.jit.as_ref(),
            );
        }
    }

    #[inline]
    pub(crate) fn chunk_code(&self, chunk_id: ChunkId) -> &[Op] {
        let (s, e) = self.chunk_code_range[chunk_id as usize];
        &self.code_pool[s as usize..e as usize]
    }

    #[cfg(feature = "jit")]
    pub(crate) fn try_get_int1_jit(
        &mut self,
        func: Value,
    ) -> Option<(jix_jit::CompiledIntFn, [i64; jix_jit::MAX_JIT_INT_UPVALS])> {
        let cid = func.as_closure()?;
        if !self.heap.closure_with_stack(cid).is_empty() {
            return None;
        }
        let chunk_id = self.heap.closure_chunk(cid);
        let compiled = if let Some(cached) = self.jit.as_ref().and_then(|j| j.get(chunk_id)) {
            cached
        } else {
            let (cs, ce) = self.chunk_code_range[chunk_id as usize];
            let code = &self.code_pool[cs as usize..ce as usize];
            let chunk = &self.chunks[chunk_id as usize];
            if !jix_jit::JitEngine::is_int1_candidate_code(chunk, code) {
                return None;
            }
            if !self.jit_init_attempted {
                self.jit_init_attempted = true;
                self.jit = jix_jit::JitEngine::new().ok();
            }
            let jit = self.jit.as_mut()?;
            jit.try_compile_code(&self.chunks[chunk_id as usize], code)?
        };
        if let Some(self_idx) = compiled.self_upvalue_idx {
            let upvals = self.heap.closure_upvalues(cid);
            if upvals.get(self_idx as usize).and_then(|v| v.as_closure()) != Some(cid) {
                return None;
            }
        }
        let mut int_upvals = [0i64; jix_jit::MAX_JIT_INT_UPVALS];
        let n_up = compiled.num_int_upvalues as usize;
        for (slot, &uv_idx) in compiled.int_upvalue_indices[..n_up].iter().enumerate() {
            let uv = *self.heap.closure_upvalues(cid).get(uv_idx as usize)?;
            let forced = self.force(uv).ok()?;
            int_upvals[slot] = forced.as_inline_int()?;
        }
        Some((compiled, int_upvals))
    }

    #[cfg(feature = "jit")]
    pub(crate) fn try_get_curried2_jit(&mut self, func: Value) -> Option<jix_jit::CompiledInt2Fn> {
        let cid = func.as_closure()?;
        if !self.heap.closure_with_stack(cid).is_empty()
            || !self.heap.closure_upvalues(cid).is_empty()
        {
            return None;
        }
        let outer_id = self.heap.closure_chunk(cid);
        if let Some(cached) = self.jit.as_ref().and_then(|j| j.get_curried2(outer_id)) {
            return Some(cached);
        }
        let (os, oe) = self.chunk_code_range[outer_id as usize];
        let outer_code = &self.code_pool[os as usize..oe as usize];
        let outer = &self.chunks[outer_id as usize];
        let code_pool = &self.code_pool;
        let ranges = &self.chunk_code_range;
        let get_code = |id: ChunkId| {
            ranges
                .get(id as usize)
                .map(|&(s, e)| &code_pool[s as usize..e as usize])
        };
        // Cheap static shape guard: NEVER initialize Cranelift for non-numeric nixpkgs combinators!
        if !jix_jit::JitEngine::is_curried2_candidate_code(
            outer,
            outer_code,
            &self.chunks,
            get_code,
        ) {
            return None;
        }
        if !self.jit_init_attempted {
            self.jit_init_attempted = true;
            self.jit = jix_jit::JitEngine::new().ok();
        }
        let jit = self.jit.as_mut()?;
        jit.try_compile_curried2_code(outer, outer_code, &self.chunks, get_code)
    }

    pub(crate) fn make_call_thunk(
        &mut self,
        func: Value,
        arg: Value,
        _span: Span,
        _source_id: SourceId,
    ) -> Value {
        let tid = self
            .heap
            .alloc_thunk(self.call1_thunk_chunk, &[func, arg], &[]);
        Value::thunk(tid)
    }

    pub(crate) fn make_call2_thunk(
        &mut self,
        func: Value,
        arg1: Value,
        arg2: Value,
        _span: Span,
        _source_id: SourceId,
    ) -> Value {
        let tid = if let Some(key_sid) = arg1.as_plain_string() {
            self.heap
                .alloc_call2_str_thunk(self.call2_thunk_chunk, func, key_sid, arg2)
        } else {
            self.heap
                .alloc_thunk(self.call2_thunk_chunk, &[func, arg1, arg2], &[])
        };
        Value::thunk(tid)
    }

    /// Core register bytecode dispatch loop.
    pub(crate) fn run_chunk(
        &mut self,
        chunk_id: ChunkId,
        frame_upvalues: FrameUpvalues,
        arg: Option<Value>,
    ) -> Result<Value, EvalError> {
        let (num_regs_u16, source_id) = self.chunk_regs_source[chunk_id as usize];
        let num_regs = num_regs_u16 as usize;
        let base = self.reg_stack.len();
        self.reg_stack.resize(base + num_regs, Value::null());
        if let Some(a) = arg
            && num_regs > 0
        {
            self.reg_stack[base] = a;
        }

        // Lexical `with` isolation: a closure/thunk ONLY sees the `with` scopes
        // captured at its definition site, never the caller's `with` scopes.
        let saved_with_base = self.with_base;
        let saved_with_len = self.with_stack.len();
        let saved_with_cache = self.with_slice_cache;
        let fused_cleanup_len = match frame_upvalues {
            FrameUpvalues::Fused(start, _) => start,
            _ => self.fused_upvalues.len(),
        };
        self.with_base = saved_with_len;
        self.with_slice_cache = None;
        match frame_upvalues {
            FrameUpvalues::None => {}
            FrameUpvalues::Closure(cid) | FrameUpvalues::Fused(_, cid) => {
                let ws = self.heap.closure_with_stack(cid);
                if !ws.is_empty() {
                    self.with_stack.extend_from_slice(ws);
                }
            }
            FrameUpvalues::Thunk(tid) => {
                if self.heap.thunk_has_with_stack(tid) {
                    let ws = self.heap.thunk_with_stack(tid);
                    self.with_stack.extend_from_slice(ws);
                }
            }
        }

        let profiling = self.profiler.is_some();
        if let Some(ref mut prof) = self.profiler {
            prof.enter_chunk(chunk_id, source_id);
        }
        let saved_debug_len = if self.debug_mode {
            self.debug_enter_frame(
                chunk_id,
                source_id,
                base,
                matches!(frame_upvalues, FrameUpvalues::None),
            )
        } else {
            0
        };
        let result = self.exec_loop(chunk_id, source_id, base, frame_upvalues, fused_cleanup_len);
        if self.debug_mode {
            self.debug_exit_frame(&result, saved_debug_len);
        }
        if profiling && let Some(ref mut prof) = self.profiler {
            prof.exit_chunk();
        }

        self.with_stack.truncate(saved_with_len);
        self.with_base = saved_with_base;
        self.with_slice_cache = saved_with_cache;
        self.fused_upvalues.truncate(fused_cleanup_len);
        self.reg_stack.truncate(base);
        result
    }

    #[inline]
    fn current_with_slice(&mut self) -> ArenaSlice<Value> {
        if self.with_base >= self.with_stack.len() {
            return ArenaSlice::empty();
        }
        if let Some(cached) = self.with_slice_cache {
            return cached;
        }
        let s = self
            .heap
            .intern_value_slice(&self.with_stack[self.with_base..]);
        self.with_slice_cache = Some(s);
        s
    }

    fn exec_loop(
        &mut self,
        mut chunk_id: ChunkId,
        mut source_id: SourceId,
        base: usize,
        mut frame_upvalues: FrameUpvalues,
        fused_tail_base: usize,
    ) -> Result<Value, EvalError> {
        let mut pc: usize = self.chunk_code_range[chunk_id as usize].0 as usize;
        let mut tail_calls: u32 = 0;
        const MAX_TAIL_CALLS: u32 = 250_000;

        loop {
            let op = self.code_pool[pc];
            let op_pc = pc;
            pc += 1;

            match op {
                Op::LoadNull { dst } => {
                    self.reg_stack[base + dst as usize] = Value::null();
                }
                Op::LoadBool { dst, val } => {
                    self.reg_stack[base + dst as usize] = Value::bool(val);
                }
                Op::LoadInt { dst, val } => {
                    self.reg_stack[base + dst as usize] = Value::int_inline(val as i64);
                }
                Op::LoadConst { dst, idx } => {
                    let v = match &self.chunks[chunk_id as usize].constants[idx as usize] {
                        &Constant::Int(n) => self.heap.make_int(n),
                        &Constant::Float(f) => Value::float(f),
                        &Constant::String(sid) => Value::string_plain(sid),
                        &Constant::Path { text, is_home } => {
                            let raw = self.interner.resolve(text).to_owned();
                            let resolved = self.resolve_path_literal(&raw, is_home, source_id);
                            Value::path(self.heap.alloc_path(&resolved))
                        }
                        &Constant::SearchPath(target_sid) => {
                            let span = self.span_pool[op_pc];
                            let target = self.interner.resolve(target_sid).to_owned();
                            let found = self.resolve_search_path(&target, span, source_id)?;
                            Value::path(self.heap.alloc_path(&found))
                        }
                        Constant::KeyList(_)
                        | Constant::DynAttrPlan(_)
                        | Constant::FormalTable(_)
                        | Constant::CapturePlan(_) => {
                            unreachable!("non-value constant loaded via LoadConst")
                        }
                    };
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::LoadGlobal { dst, name } => {
                    let scoped = if !self.chunk_scopes.is_empty()
                        && let Some(Some(scope)) = self.chunk_scopes.get(chunk_id as usize)
                    {
                        scope.get(&name).copied()
                    } else {
                        None
                    };
                    let v = match scoped.or_else(|| self.globals.get(&name).copied()) {
                        Some(v) => v,
                        None => {
                            let span = self.span_pool[op_pc];
                            return Err(EvalError::runtime(
                                RuntimeErrorKind::UndefinedVariable,
                                format!("undefined variable '{}'", self.interner.resolve(name)),
                                source_id,
                                span,
                            ));
                        }
                    };
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::LoadCurPos { dst } => {
                    let span = self.span_pool[op_pc];
                    let pos = self.make_pos_attrset(source_id, span);
                    self.reg_stack[base + dst as usize] = pos;
                }
                Op::LoadUpvalue { dst, idx } => {
                    let v = match frame_upvalues {
                        FrameUpvalues::Closure(cid) => {
                            self.heap.closure_upvalues(cid)[idx as usize]
                        }
                        FrameUpvalues::Thunk(tid) => self.heap.thunk_upvalue(tid, idx as usize),
                        FrameUpvalues::Fused(start, _) => self.fused_upvalues[start + idx as usize],
                        FrameUpvalues::None => unreachable!("LoadUpvalue without closure/thunk"),
                    };
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::Move { dst, src } => {
                    self.reg_stack[base + dst as usize] = self.reg_stack[base + src as usize];
                }

                // --- Thunks & Closures ---
                Op::MakeThunk {
                    dst,
                    chunk,
                    upvalues_start,
                    upvalues_len,
                } => {
                    let ws = self.current_with_slice();
                    let s = base + upvalues_start as usize;
                    let uvs = &self.reg_stack[s..s + upvalues_len as usize];
                    let tid = self.heap.alloc_thunk_with_slice(chunk, uvs, ws);
                    self.reg_stack[base + dst as usize] = Value::thunk(tid);
                }
                Op::AllocThunk { dst } => {
                    let tid = self.heap.alloc_placeholder_thunk();
                    self.reg_stack[base + dst as usize] = Value::thunk(tid);
                }
                Op::InitThunk {
                    thunk,
                    chunk,
                    upvalues_start,
                    upvalues_len,
                } => {
                    let ws = self.current_with_slice();
                    let tid = self.reg_stack[base + thunk as usize]
                        .as_thunk()
                        .expect("InitThunk expects placeholder thunk");
                    let s = base + upvalues_start as usize;
                    let uvs = &self.reg_stack[s..s + upvalues_len as usize];
                    self.heap.init_thunk_with_slice(tid, chunk, uvs, ws);
                }
                Op::MakeClosure {
                    dst,
                    chunk,
                    upvalues_start,
                    upvalues_len,
                } => {
                    let ws = self.current_with_slice();
                    let s = base + upvalues_start as usize;
                    let uvs = &self.reg_stack[s..s + upvalues_len as usize];
                    let cid = self.heap.alloc_closure_with_slice(chunk, uvs, ws);
                    self.reg_stack[base + dst as usize] = Value::closure(cid);
                }
                Op::Force { dst, src } => {
                    let v = self.reg_stack[base + src as usize];
                    let forced = if v.is_thunk() { self.force(v)? } else { v };
                    self.reg_stack[base + dst as usize] = forced;
                }

                // --- Arithmetic & Logic (inline NaN-boxed i47 fast paths) ---
                Op::Add { dst, lhs, rhs } => {
                    let a = self.reg_stack[base + lhs as usize];
                    let b = self.reg_stack[base + rhs as usize];
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int())
                        && let Some(sum) = x.checked_add(y)
                        && let Some(v) = Value::try_inline_int(sum)
                    {
                        self.reg_stack[base + dst as usize] = v;
                    } else {
                        let span = self.span_pool[op_pc];
                        let res = self.op_add(a, b, span, source_id)?;
                        self.reg_stack[base + dst as usize] = res;
                    }
                }
                Op::Sub { dst, lhs, rhs } => {
                    let a = self.reg_stack[base + lhs as usize];
                    let b = self.reg_stack[base + rhs as usize];
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int())
                        && let Some(diff) = x.checked_sub(y)
                        && let Some(v) = Value::try_inline_int(diff)
                    {
                        self.reg_stack[base + dst as usize] = v;
                    } else {
                        let span = self.span_pool[op_pc];
                        let res = self.op_sub(a, b, span, source_id)?;
                        self.reg_stack[base + dst as usize] = res;
                    }
                }
                Op::Mul { dst, lhs, rhs } => {
                    let a = self.reg_stack[base + lhs as usize];
                    let b = self.reg_stack[base + rhs as usize];
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int())
                        && let Some(prod) = x.checked_mul(y)
                        && let Some(v) = Value::try_inline_int(prod)
                    {
                        self.reg_stack[base + dst as usize] = v;
                    } else {
                        let span = self.span_pool[op_pc];
                        let res = self.op_mul(a, b, span, source_id)?;
                        self.reg_stack[base + dst as usize] = res;
                    }
                }
                Op::Div { dst, lhs, rhs } => {
                    let span = self.span_pool[op_pc];
                    let a = self.reg_stack[base + lhs as usize];
                    let b = self.reg_stack[base + rhs as usize];
                    let res = self.op_div(a, b, span, source_id)?;
                    self.reg_stack[base + dst as usize] = res;
                }
                Op::Neg { dst, src } => {
                    let v = self.force(self.reg_stack[base + src as usize])?;
                    let res = match v.tag() {
                        ValueTag::Int => {
                            let n = self.heap.get_int(v).unwrap();
                            let neg = n.checked_neg().ok_or_else(|| {
                                let span = self.span_pool[op_pc];
                                EvalError::runtime(
                                    RuntimeErrorKind::Other,
                                    "integer overflow in negation",
                                    source_id,
                                    span,
                                )
                            })?;
                            self.heap.make_int(neg)
                        }
                        ValueTag::Float => Value::float(-v.as_float().unwrap()),
                        _ => {
                            let span = self.span_pool[op_pc];
                            return Err(self.type_err("a number", v, span, source_id));
                        }
                    };
                    self.reg_stack[base + dst as usize] = res;
                }
                Op::Not { dst, src } => {
                    let v = self.reg_stack[base + src as usize];
                    let b = match v.as_bool() {
                        Some(b) => b,
                        None => {
                            let span = self.span_pool[op_pc];
                            self.expect_bool(v, span, source_id)?
                        }
                    };
                    self.reg_stack[base + dst as usize] = Value::bool(!b);
                }
                Op::Eq { dst, lhs, rhs } => {
                    let a = self.reg_stack[base + lhs as usize];
                    let b = self.reg_stack[base + rhs as usize];
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int()) {
                        self.reg_stack[base + dst as usize] = Value::bool(x == y);
                    } else if let (Some(sa), Some(sb)) = (a.as_plain_string(), b.as_plain_string())
                    {
                        self.reg_stack[base + dst as usize] = Value::bool(sa == sb);
                    } else if let (Some(ba), Some(bb)) = (a.as_bool(), b.as_bool()) {
                        self.reg_stack[base + dst as usize] = Value::bool(ba == bb);
                    } else {
                        let span = self.span_pool[op_pc];
                        let eq = self.values_equal(a, b, span, source_id)?;
                        self.reg_stack[base + dst as usize] = Value::bool(eq);
                    }
                }
                Op::Neq { dst, lhs, rhs } => {
                    let a = self.reg_stack[base + lhs as usize];
                    let b = self.reg_stack[base + rhs as usize];
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int()) {
                        self.reg_stack[base + dst as usize] = Value::bool(x != y);
                    } else if let (Some(sa), Some(sb)) = (a.as_plain_string(), b.as_plain_string())
                    {
                        self.reg_stack[base + dst as usize] = Value::bool(sa != sb);
                    } else if let (Some(ba), Some(bb)) = (a.as_bool(), b.as_bool()) {
                        self.reg_stack[base + dst as usize] = Value::bool(ba != bb);
                    } else {
                        let span = self.span_pool[op_pc];
                        let eq = self.values_equal(a, b, span, source_id)?;
                        self.reg_stack[base + dst as usize] = Value::bool(!eq);
                    }
                }
                Op::Lt { dst, lhs, rhs } => {
                    let a = self.reg_stack[base + lhs as usize];
                    let b = self.reg_stack[base + rhs as usize];
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int()) {
                        self.reg_stack[base + dst as usize] = Value::bool(x < y);
                    } else {
                        let span = self.span_pool[op_pc];
                        let ord = self.compare_values(a, b, span, source_id)?;
                        self.reg_stack[base + dst as usize] = Value::bool(ord == Ordering::Less);
                    }
                }
                Op::Le { dst, lhs, rhs } => {
                    let a = self.reg_stack[base + lhs as usize];
                    let b = self.reg_stack[base + rhs as usize];
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int()) {
                        self.reg_stack[base + dst as usize] = Value::bool(x <= y);
                    } else {
                        let span = self.span_pool[op_pc];
                        let ord = self.compare_values(a, b, span, source_id)?;
                        self.reg_stack[base + dst as usize] = Value::bool(ord != Ordering::Greater);
                    }
                }
                Op::Gt { dst, lhs, rhs } => {
                    let a = self.reg_stack[base + lhs as usize];
                    let b = self.reg_stack[base + rhs as usize];
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int()) {
                        self.reg_stack[base + dst as usize] = Value::bool(x > y);
                    } else {
                        let span = self.span_pool[op_pc];
                        let ord = self.compare_values(a, b, span, source_id)?;
                        self.reg_stack[base + dst as usize] = Value::bool(ord == Ordering::Greater);
                    }
                }
                Op::Ge { dst, lhs, rhs } => {
                    let a = self.reg_stack[base + lhs as usize];
                    let b = self.reg_stack[base + rhs as usize];
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int()) {
                        self.reg_stack[base + dst as usize] = Value::bool(x >= y);
                    } else {
                        let span = self.span_pool[op_pc];
                        let ord = self.compare_values(a, b, span, source_id)?;
                        self.reg_stack[base + dst as usize] = Value::bool(ord != Ordering::Less);
                    }
                }

                // --- Strings & Paths ---
                Op::ConcatStrings { dst, start, len } => {
                    let mut buf = std::mem::take(&mut self.str_scratch);
                    buf.clear();
                    let mut ctx = 0u32;
                    let mut err = None;
                    for i in 0..len as usize {
                        let v = self.reg_stack[base + start as usize + i];
                        if let Some(sid) = v.as_plain_string() {
                            buf.push_str(self.interner.resolve(sid));
                        } else if let Some((sid, pctx)) = self.heap.get_string(v) {
                            buf.push_str(self.interner.resolve(sid));
                            ctx = self.heap.contexts.merge(ctx, pctx);
                        } else {
                            let span = self.span_pool[op_pc];
                            match self.coerce_to_string(v, false, span, source_id) {
                                Ok((part, pctx)) => {
                                    buf.push_str(&part);
                                    ctx = self.heap.contexts.merge(ctx, pctx);
                                }
                                Err(e) => {
                                    err = Some(e);
                                    break;
                                }
                            }
                        }
                    }
                    if let Some(e) = err {
                        if buf.capacity() <= 4096 {
                            self.str_scratch = buf;
                        }
                        return Err(e);
                    }
                    let sid = self.interner.intern(&buf);
                    if buf.capacity() <= 4096 {
                        self.str_scratch = buf;
                    }
                    self.reg_stack[base + dst as usize] = self.heap.make_string(sid, ctx);
                }
                Op::ConcatPaths {
                    dst,
                    start,
                    len,
                    is_home,
                } => {
                    let v = self.exec_concat_paths(base, op_pc, source_id, start, len, is_home)?;
                    self.reg_stack[base + dst as usize] = v;
                }

                // --- Lists ---
                Op::MakeList { dst, start, len } => {
                    if len == 0 {
                        self.reg_stack[base + dst as usize] = self.empty_list;
                    } else {
                        let s = base + start as usize;
                        if len >= 24 {
                            self.maybe_speculative_preparse_list(s, len as usize);
                        }
                        let lid = self.heap.alloc_list(&self.reg_stack[s..s + len as usize]);
                        self.reg_stack[base + dst as usize] = Value::list(lid);
                    }
                }
                Op::ListConcat { dst, lhs, rhs } => {
                    let lv = self.reg_stack[base + lhs as usize];
                    let rv = self.reg_stack[base + rhs as usize];
                    let l1 = match lv.as_list() {
                        Some(id) => id,
                        None => {
                            let span = self.span_pool[op_pc];
                            self.expect_list(lv, span, source_id)?
                        }
                    };
                    let l2 = match rv.as_list() {
                        Some(id) => id,
                        None => {
                            let span = self.span_pool[op_pc];
                            self.expect_list(rv, span, source_id)?
                        }
                    };
                    let lid = self.heap.alloc_list_concat(l1, l2);
                    self.reg_stack[base + dst as usize] = Value::list(lid);
                }

                // --- AttrSets (Zero-copy SoA + cached immutable key slices!) ---
                Op::MakeStaticAttrSet {
                    dst,
                    keys_const,
                    vals_start,
                    len,
                } => {
                    if len == 0 {
                        self.reg_stack[base + dst as usize] = self.empty_attrset;
                        continue;
                    }
                    let cache_idx = self.chunk_const_base[chunk_id as usize] + keys_const as usize;
                    if matches!(self.key_slice_cache[cache_idx], KeySliceEntry::Uninit) {
                        let keys =
                            match &self.chunks[chunk_id as usize].constants[keys_const as usize] {
                                Constant::KeyList(ks) => ks.as_slice(),
                                _ => unreachable!(),
                            };
                        let is_sorted = keys.windows(2).all(|w| w[0] < w[1]);
                        if is_sorted {
                            let interned = self.heap.intern_key_slice(keys);
                            self.key_slice_cache[cache_idx] = KeySliceEntry::Sorted(interned);
                        } else {
                            // Relocated L1.5 cached chunk whose session StringId order differs:
                            // compute sorted key slice + value permutation once!
                            let mut pairs: Vec<(StringId, u16)> = keys
                                .iter()
                                .enumerate()
                                .map(|(i, &k)| (k, i as u16))
                                .collect();
                            pairs.sort_unstable_by_key(|&(k, _)| k);
                            let sorted_keys: Vec<StringId> =
                                pairs.iter().map(|&(k, _)| k).collect();
                            let perm: Box<[u16]> = pairs.iter().map(|&(_, idx)| idx).collect();
                            let interned = self.heap.intern_key_slice(&sorted_keys);
                            self.key_slice_cache[cache_idx] = KeySliceEntry::Permuted {
                                keys: interned,
                                perm,
                            };
                        }
                    }
                    let s = base + vals_start as usize;
                    let vals = &self.reg_stack[s..s + len as usize];
                    let aid = match &self.key_slice_cache[cache_idx] {
                        KeySliceEntry::Sorted(ks) => self.heap.alloc_attrset_with_keys(*ks, vals),
                        KeySliceEntry::Permuted { keys, perm } => self
                            .heap
                            .alloc_attrset_with_keys_permuted(*keys, vals, perm),
                        KeySliceEntry::Uninit => unreachable!(),
                    };
                    if self
                        .sources
                        .get(source_id)
                        .and_then(|f| f.path.as_ref())
                        .is_some()
                    {
                        self.record_attrset_origin(
                            aid,
                            AttrSetOrigin::static_lit(chunk_id, keys_const),
                        );
                    }
                    self.reg_stack[base + dst as usize] = Value::attrset(aid);
                }
                Op::MakeDynAttrSet {
                    dst,
                    plan_const,
                    regs_start,
                    regs_len,
                } => {
                    let v = self.exec_make_dyn_attrset(
                        chunk_id, base, source_id, plan_const, regs_start, regs_len,
                    )?;
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::AttrSelect {
                    dst,
                    set,
                    key,
                    ic_slot,
                } => {
                    let sv = self.reg_stack[base + set as usize];
                    let aid = match sv.as_attrset() {
                        Some(id) => id,
                        None => {
                            let span = self.span_pool[op_pc];
                            self.expect_attrset(sv, span, source_id)?
                        }
                    };
                    let ic_idx = self.chunk_ic_base[chunk_id as usize] + ic_slot as usize;
                    match self
                        .heap
                        .attrset_get_pic(aid, key, &mut self.ic_table[ic_idx])
                    {
                        Some(val) => {
                            self.reg_stack[base + dst as usize] = val;
                        }
                        None => return Err(self.missing_attr_err(aid, key, op_pc, source_id)),
                    }
                }
                Op::AttrSelectDyn { dst, set, key } => {
                    let v = self.exec_attr_select_dyn(base, op_pc, source_id, set, key)?;
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::TryAttrSelect {
                    dst,
                    set,
                    key,
                    on_missing,
                } => {
                    let sv = self.reg_stack[base + set as usize];
                    let set_val = if sv.is_thunk() { self.force(sv)? } else { sv };
                    if let Some(aid) = set_val.as_attrset() {
                        let tic_idx = ((op_pc >> 11) ^ op_pc) & 2047;
                        if let Some(val) =
                            self.heap
                                .attrset_get_pic(aid, key, &mut self.try_ic[tic_idx])
                        {
                            self.reg_stack[base + dst as usize] = val;
                        } else {
                            pc = (pc as isize + on_missing as isize) as usize;
                        }
                    } else {
                        pc = (pc as isize + on_missing as isize) as usize;
                    }
                }
                Op::TryAttrSelectDyn {
                    dst,
                    set,
                    key,
                    on_missing,
                } => {
                    let sv = self.reg_stack[base + set as usize];
                    let set_val = if sv.is_thunk() { self.force(sv)? } else { sv };
                    if let Some(aid) = set_val.as_attrset() {
                        let span = self.span_pool[op_pc];
                        let (key_sid, _) = self.expect_string(
                            self.reg_stack[base + key as usize],
                            span,
                            source_id,
                        )?;
                        if let Some(val) = self.heap.attrset_get(aid, key_sid) {
                            self.reg_stack[base + dst as usize] = val;
                        } else {
                            pc = (pc as isize + on_missing as isize) as usize;
                        }
                    } else {
                        pc = (pc as isize + on_missing as isize) as usize;
                    }
                }
                Op::AttrUpdate { dst, lhs, rhs } => {
                    let lv = self.reg_stack[base + lhs as usize];
                    let rv = self.reg_stack[base + rhs as usize];
                    let l = match lv.as_attrset() {
                        Some(id) => id,
                        None => {
                            let span = self.span_pool[op_pc];
                            self.expect_attrset(lv, span, source_id)?
                        }
                    };
                    let r = match rv.as_attrset() {
                        Some(id) => id,
                        None => {
                            let span = self.span_pool[op_pc];
                            self.expect_attrset(rv, span, source_id)?
                        }
                    };
                    let merged = self.heap.attrset_update(l, r);
                    if merged != l
                        && merged != r
                        && (self.has_attrset_origin(l) || self.has_attrset_origin(r))
                    {
                        self.record_attrset_origin(merged, AttrSetOrigin::update(l, r));
                    }
                    self.profile.update_calls += 1;
                    self.reg_stack[base + dst as usize] = Value::attrset(merged);
                }

                // --- Dynamic `with` scope ---
                Op::PushWith { env } => {
                    let v = self.reg_stack[base + env as usize];
                    self.with_stack.push(v);
                    self.with_slice_cache = None;
                }
                Op::PopWith => {
                    self.with_stack.pop();
                    self.with_slice_cache = None;
                }
                Op::ResolveWith { dst, name } => {
                    let mut found = None;
                    let top = self.with_stack.len();
                    for idx in (self.with_base..top).rev() {
                        let env = self.with_stack[idx];
                        let aid = match env.as_attrset() {
                            Some(id) => id,
                            None => {
                                let span = self.span_pool[op_pc];
                                let id = self.expect_attrset(env, span, source_id)?;
                                // Cache forced attrset back into the with_stack slot so subsequent
                                // lookups in the same `with` block skip `force()` completely!
                                self.with_stack[idx] = Value::attrset(id);
                                self.with_slice_cache = None;
                                id
                            }
                        };
                        if let Some(v) = self.heap.attrset_get(aid, name) {
                            found = Some(v);
                            break;
                        }
                    }
                    match found {
                        Some(v) => self.reg_stack[base + dst as usize] = v,
                        None => {
                            let span = self.span_pool[op_pc];
                            return Err(EvalError::runtime(
                                RuntimeErrorKind::UndefinedVariable,
                                format!("undefined variable '{}'", self.interner.resolve(name)),
                                source_id,
                                span,
                            ));
                        }
                    }
                }

                // --- Pattern Lambda Checks ---
                Op::CheckAttrSet { src } => {
                    let sv = self.reg_stack[base + src as usize];
                    let v = if sv.is_thunk() { self.force(sv)? } else { sv };
                    if v.tag() != ValueTag::AttrSet {
                        let span = self.span_pool[op_pc];
                        return Err(self.type_err("a set", v, span, source_id));
                    }
                }
                Op::CheckNoExtraAttrs { set, allowed_const } => {
                    self.exec_check_no_extra_attrs(
                        chunk_id,
                        base,
                        op_pc,
                        source_id,
                        set,
                        allowed_const,
                    )?;
                }
                Op::RequireAttr { dst, set, key } => {
                    let aid = self.reg_stack[base + set as usize].as_attrset().unwrap();
                    match self.heap.attrset_get(aid, key) {
                        Some(v) => self.reg_stack[base + dst as usize] = v,
                        None => {
                            let span = self.span_pool[op_pc];
                            return Err(EvalError::runtime(
                                RuntimeErrorKind::MissingAttribute,
                                format!(
                                    "function called without required argument '{}'",
                                    self.interner.resolve(key)
                                ),
                                source_id,
                                span,
                            ));
                        }
                    }
                }
                Op::SelectAttrOrJump {
                    dst,
                    set,
                    key,
                    on_missing,
                } => {
                    let aid = self.reg_stack[base + set as usize].as_attrset().unwrap();
                    match self.heap.attrset_get(aid, key) {
                        Some(v) => self.reg_stack[base + dst as usize] = v,
                        None => {
                            pc = (pc as isize + on_missing as isize) as usize;
                        }
                    }
                }
                Op::MatchFormals {
                    set,
                    table_const,
                    ellipsis,
                } => {
                    self.exec_match_formals(chunk_id, base, op_pc, set, table_const, ellipsis)?;
                }

                // --- Control Flow & Calls ---
                Op::Jump { offset } => {
                    pc = (pc as isize + offset as isize) as usize;
                }
                Op::JumpIfFalse { cond, offset } => {
                    let v = self.reg_stack[base + cond as usize];
                    let b = match v.as_bool() {
                        Some(b) => b,
                        None => {
                            let span = self.span_pool[op_pc];
                            self.expect_bool(v, span, source_id)?
                        }
                    };
                    if !b {
                        pc = (pc as isize + offset as isize) as usize;
                    }
                }
                Op::JumpIfTrue { cond, offset } => {
                    let v = self.reg_stack[base + cond as usize];
                    let b = match v.as_bool() {
                        Some(b) => b,
                        None => {
                            let span = self.span_pool[op_pc];
                            self.expect_bool(v, span, source_id)?
                        }
                    };
                    if b {
                        pc = (pc as isize + offset as isize) as usize;
                    }
                }
                Op::Call { dst, callee, arg } => {
                    let f = self.reg_stack[base + callee as usize];
                    let a = self.reg_stack[base + arg as usize];
                    let span = self.span_pool[op_pc];
                    let res = self.call_value(f, a, span, source_id)?;
                    self.reg_stack[base + dst as usize] = res;
                }
                Op::TailCall { callee, arg } => {
                    let fv = self.reg_stack[base + callee as usize];
                    let f = if fv.is_thunk() { self.force(fv)? } else { fv };
                    let a = self.reg_stack[base + arg as usize];
                    if let Some(cid) = f.as_closure() {
                        tail_calls += 1;
                        if tail_calls > MAX_TAIL_CALLS {
                            let span = self.span_pool[op_pc];
                            return Err(EvalError::runtime(
                                RuntimeErrorKind::InfiniteRecursion,
                                "infinite recursion encountered (max tail call depth exceeded)",
                                source_id,
                                span,
                            ));
                        }
                        let next_chunk = self.heap.closure_chunk(cid);
                        let (next_regs_u16, next_source_id) =
                            self.chunk_regs_source[next_chunk as usize];
                        if self.debug_mode {
                            let call_span = self.span_pool[op_pc];
                            self.debug_on_tail_call(next_chunk, next_source_id, call_span);
                        }
                        let next_regs = next_regs_u16 as usize;
                        if self.reg_stack.len() < base + next_regs {
                            self.reg_stack.resize(base + next_regs, Value::null());
                        }
                        if next_regs > 0 {
                            self.reg_stack[base] = a;
                        }
                        self.with_stack.truncate(self.with_base);
                        self.with_slice_cache = None;
                        let ws = self.heap.closure_with_stack(cid);
                        if !ws.is_empty() {
                            self.with_stack.extend_from_slice(ws);
                        }
                        chunk_id = next_chunk;
                        source_id = next_source_id;
                        frame_upvalues = FrameUpvalues::Closure(cid);
                        pc = self.chunk_code_range[next_chunk as usize].0 as usize;
                    } else {
                        let span = self.span_pool[op_pc];
                        return self.call_value(f, a, span, source_id);
                    }
                }
                Op::Call2 {
                    dst,
                    callee,
                    arg1,
                    arg2,
                } => {
                    let f = self.reg_stack[base + callee as usize];
                    let a1 = self.reg_stack[base + arg1 as usize];
                    let a2 = self.reg_stack[base + arg2 as usize];
                    let span = self.span_pool[op_pc];
                    let res = self.call_value2(f, a1, a2, span, source_id)?;
                    self.reg_stack[base + dst as usize] = res;
                }
                Op::TailCall2 { callee, arg1, arg2 } => {
                    let fv = self.reg_stack[base + callee as usize];
                    let f = if fv.is_thunk() { self.force(fv)? } else { fv };
                    let a1 = self.reg_stack[base + arg1 as usize];
                    let a2 = self.reg_stack[base + arg2 as usize];
                    if !self.debug_mode
                        && let Some(cid) = f.as_closure()
                        && let outer_chunk = self.heap.closure_chunk(cid)
                        && let Some(ref plan) = self.chunk_curried2[outer_chunk as usize]
                    {
                        tail_calls += 1;
                        if tail_calls > MAX_TAIL_CALLS {
                            let span = self.span_pool[op_pc];
                            return Err(EvalError::runtime(
                                RuntimeErrorKind::InfiniteRecursion,
                                "infinite recursion encountered (max tail call depth exceeded)",
                                source_id,
                                span,
                            ));
                        }
                        let inner_chunk = plan.inner_chunk;
                        let outer_uvs = self.heap.closure_upvalues(cid);
                        self.fused_upvalues.truncate(fused_tail_base);
                        self.fused_upvalues.reserve(plan.sources.len());
                        for &src in &plan.sources {
                            let v = if (src & 0x8000) != 0 {
                                outer_uvs[(src & 0x7FFF) as usize]
                            } else {
                                a1
                            };
                            self.fused_upvalues.push(v);
                        }
                        let (next_regs_u16, next_source_id) =
                            self.chunk_regs_source[inner_chunk as usize];
                        let next_regs = next_regs_u16 as usize;
                        if self.reg_stack.len() < base + next_regs {
                            self.reg_stack.resize(base + next_regs, Value::null());
                        }
                        if next_regs > 0 {
                            self.reg_stack[base] = a2;
                        }
                        self.with_stack.truncate(self.with_base);
                        self.with_slice_cache = None;
                        let ws = self.heap.closure_with_stack(cid);
                        if !ws.is_empty() {
                            self.with_stack.extend_from_slice(ws);
                        }
                        chunk_id = inner_chunk;
                        source_id = next_source_id;
                        frame_upvalues = FrameUpvalues::Fused(fused_tail_base, cid);
                        pc = self.chunk_code_range[inner_chunk as usize].0 as usize;
                    } else {
                        let span = self.span_pool[op_pc];
                        return self.call_value2(f, a1, a2, span, source_id);
                    }
                }
                Op::MakeSelectThunk { dst, set, key } => {
                    let set_val = self.reg_stack[base + set as usize];
                    let tid = self.heap.alloc_select_attr_thunk(
                        self.select_attr_thunk_chunk,
                        set_val,
                        key,
                    );
                    self.reg_stack[base + dst as usize] = Value::thunk(tid);
                }
                Op::InitSelectThunk { thunk, set, key } => {
                    let tid = self.reg_stack[base + thunk as usize]
                        .as_thunk()
                        .expect("InitSelectThunk expects placeholder thunk");
                    let set_val = self.reg_stack[base + set as usize];
                    self.heap.init_select_attr_thunk(
                        tid,
                        self.select_attr_thunk_chunk,
                        set_val,
                        key,
                    );
                }
                Op::Assert { cond } => {
                    let v = self.reg_stack[base + cond as usize];
                    let b = match v.as_bool() {
                        Some(b) => b,
                        None => {
                            let span = self.span_pool[op_pc];
                            self.expect_bool(v, span, source_id)?
                        }
                    };
                    if !b {
                        let span = self.span_pool[op_pc];
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::AssertionFailed,
                            "assertion failed",
                            source_id,
                            span,
                        ));
                    }
                }
                Op::Return { src } => {
                    return Ok(self.reg_stack[base + src as usize]);
                }

                // --- Superinstructions ---
                Op::CallBuiltin1 { dst, builtin, arg } => {
                    let v = self.reg_stack[base + arg as usize];
                    // Ultra-hot branchless fast path for WHNF type predicates (0..=7 match
                    // `ValueTag` discriminants 1-to-1!), `isFunction` (8), `typeOf` (9), `length` (32).
                    if !self.debug_mode && !v.is_thunk() {
                        if builtin <= 7 {
                            self.reg_stack[base + dst as usize] =
                                Value::bool((v.tag() as u16) == builtin);
                            continue;
                        } else if builtin == 8 {
                            self.reg_stack[base + dst as usize] = Value::bool(v.is_function());
                            continue;
                        } else if builtin == 9 {
                            self.reg_stack[base + dst as usize] =
                                Value::string_plain(self.syms.type_name_sym(v.tag()));
                            continue;
                        } else if builtin == 32
                            && let Some(lid) = v.as_list()
                        {
                            self.reg_stack[base + dst as usize] =
                                Value::int_inline(self.heap.list(lid).len() as i64);
                            continue;
                        }
                    }
                    let res = self.exec_direct_builtin(builtin, &[v], op_pc, source_id)?;
                    self.reg_stack[base + dst as usize] = res;
                }
                Op::CallBuiltin2 {
                    dst,
                    builtin,
                    arg1,
                    arg2,
                } => {
                    let a1 = self.reg_stack[base + arg1 as usize];
                    let a2 = self.reg_stack[base + arg2 as usize];
                    // Inline fast paths for `hasAttr` (53) & `seq` (23) when operands are WHNF.
                    if !self.debug_mode {
                        if builtin == 53
                            && let (Some(key), Some(aid)) = (a1.as_plain_string(), a2.as_attrset())
                        {
                            self.reg_stack[base + dst as usize] =
                                Value::bool(self.heap.attrset_get(aid, key).is_some());
                            continue;
                        } else if builtin == 23 && !a1.is_thunk() && !a2.is_thunk() {
                            self.reg_stack[base + dst as usize] = a2;
                            continue;
                        }
                    }
                    let res = self.exec_direct_builtin(builtin, &[a1, a2], op_pc, source_id)?;
                    self.reg_stack[base + dst as usize] = res;
                }
                Op::CallBuiltin3 {
                    dst,
                    builtin,
                    arg1,
                    arg2,
                    arg3,
                } => {
                    let a1 = self.reg_stack[base + arg1 as usize];
                    let a2 = self.reg_stack[base + arg2 as usize];
                    let a3 = self.reg_stack[base + arg3 as usize];
                    let res = self.exec_direct_builtin(builtin, &[a1, a2, a3], op_pc, source_id)?;
                    self.reg_stack[base + dst as usize] = res;
                }
                Op::MakeThunkCaptures {
                    dst,
                    chunk,
                    plan_const,
                } => {
                    let tid = self.exec_make_thunk_captures(
                        chunk_id,
                        base,
                        frame_upvalues,
                        chunk,
                        plan_const,
                    );
                    self.reg_stack[base + dst as usize] = Value::thunk(tid);
                }
                Op::InitThunkCaptures {
                    thunk,
                    chunk,
                    plan_const,
                } => {
                    let tid = self.reg_stack[base + thunk as usize]
                        .as_thunk()
                        .expect("InitThunkCaptures expects placeholder thunk");
                    self.exec_init_thunk_captures(
                        chunk_id,
                        base,
                        frame_upvalues,
                        tid,
                        chunk,
                        plan_const,
                    );
                }
                Op::MakeClosureCaptures {
                    dst,
                    chunk,
                    plan_const,
                } => {
                    let cid = self.exec_make_closure_captures(
                        chunk_id,
                        base,
                        frame_upvalues,
                        chunk,
                        plan_const,
                    );
                    self.reg_stack[base + dst as usize] = Value::closure(cid);
                }
                Op::LoadUpvalueAttrSelect {
                    dst,
                    uv_idx,
                    key,
                    ic_slot,
                    force,
                } => {
                    let sv = match frame_upvalues {
                        FrameUpvalues::Closure(cid) => {
                            self.heap.closure_upvalues(cid)[uv_idx as usize]
                        }
                        FrameUpvalues::Thunk(tid) => self.heap.thunk_upvalue(tid, uv_idx as usize),
                        FrameUpvalues::Fused(start, _) => {
                            self.fused_upvalues[start + uv_idx as usize]
                        }
                        FrameUpvalues::None => {
                            unreachable!("LoadUpvalueAttrSelect without closure/thunk")
                        }
                    };
                    let aid = match sv.as_attrset() {
                        Some(id) => id,
                        None => {
                            let span = self.span_pool[op_pc];
                            self.expect_attrset(sv, span, source_id)?
                        }
                    };
                    let ic_idx = self.chunk_ic_base[chunk_id as usize] + ic_slot as usize;
                    match self
                        .heap
                        .attrset_get_pic(aid, key, &mut self.ic_table[ic_idx])
                    {
                        Some(val) => {
                            let out = if force && val.is_thunk() {
                                self.force(val)?
                            } else {
                                val
                            };
                            self.reg_stack[base + dst as usize] = out;
                        }
                        None => return Err(self.missing_attr_err(aid, key, op_pc, source_id)),
                    }
                }
                Op::AttrSelectForce {
                    dst,
                    set,
                    key,
                    ic_slot,
                } => {
                    let sv = self.reg_stack[base + set as usize];
                    let aid = match sv.as_attrset() {
                        Some(id) => id,
                        None => {
                            let span = self.span_pool[op_pc];
                            self.expect_attrset(sv, span, source_id)?
                        }
                    };
                    let ic_idx = self.chunk_ic_base[chunk_id as usize] + ic_slot as usize;
                    match self
                        .heap
                        .attrset_get_pic(aid, key, &mut self.ic_table[ic_idx])
                    {
                        Some(val) => {
                            let out = if val.is_thunk() {
                                self.force(val)?
                            } else {
                                val
                            };
                            self.reg_stack[base + dst as usize] = out;
                        }
                        None => return Err(self.missing_attr_err(aid, key, op_pc, source_id)),
                    }
                }
                Op::HasAttr {
                    dst,
                    set,
                    key,
                    ic_slot,
                } => {
                    let sv = self.reg_stack[base + set as usize];
                    let set_val = if sv.is_thunk() { self.force(sv)? } else { sv };
                    let has = if let Some(aid) = set_val.as_attrset() {
                        let ic_idx = self.chunk_ic_base[chunk_id as usize] + ic_slot as usize;
                        self.heap
                            .attrset_get_pic(aid, key, &mut self.ic_table[ic_idx])
                            .is_some()
                    } else {
                        false
                    };
                    self.reg_stack[base + dst as usize] = Value::bool(has);
                }
                Op::AllocThunks { start, len } => {
                    let s = base + start as usize;
                    for i in 0..len as usize {
                        let tid = self.heap.alloc_placeholder_thunk();
                        self.reg_stack[s + i] = Value::thunk(tid);
                    }
                }
                Op::MakeThunk12 {
                    dst,
                    chunk,
                    cap0,
                    cap1,
                } => {
                    let tid = self.exec_make_thunk12(base, frame_upvalues, chunk, cap0, cap1);
                    self.reg_stack[base + dst as usize] = Value::thunk(tid);
                }
                Op::InitThunk12 {
                    thunk,
                    chunk,
                    cap0,
                    cap1,
                } => {
                    let tid = self.reg_stack[base + thunk as usize]
                        .as_thunk()
                        .expect("InitThunk12 expects placeholder thunk");
                    self.exec_init_thunk12(base, frame_upvalues, tid, chunk, cap0, cap1);
                }
                Op::MakeClosure12 {
                    dst,
                    chunk,
                    cap0,
                    cap1,
                } => {
                    let cid = self.exec_make_closure12(base, frame_upvalues, chunk, cap0, cap1);
                    self.reg_stack[base + dst as usize] = Value::closure(cid);
                }
            }
        }
    }

    #[inline(never)]
    fn exec_concat_paths(
        &mut self,
        base: usize,
        op_pc: usize,
        source_id: SourceId,
        start: u16,
        len: u16,
        is_home: bool,
    ) -> Result<Value, EvalError> {
        let span = self.span_pool[op_pc];
        let mut buf = String::new();
        for i in 0..len as usize {
            let v = self.reg_stack[base + start as usize + i];
            let (part, ctx) = self.coerce_to_string_opts(v, false, false, span, source_id)?;
            if ctx != 0 {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::Other,
                    "a string that refers to a store path cannot be appended to a path",
                    source_id,
                    span,
                ));
            }
            buf.push_str(&part);
        }
        let resolved = self.resolve_path_literal(&buf, is_home, source_id);
        let pid = self.heap.alloc_path(&resolved);
        Ok(Value::path(pid))
    }

    #[inline(never)]
    fn exec_make_dyn_attrset(
        &mut self,
        chunk_id: ChunkId,
        base: usize,
        source_id: SourceId,
        plan_const: u32,
        regs_start: u16,
        regs_len: u16,
    ) -> Result<Value, EvalError> {
        let plan: Vec<DynAttrEntry> =
            match &self.chunks[chunk_id as usize].constants[plan_const as usize] {
                Constant::DynAttrPlan(p) => p.clone(),
                _ => unreachable!(),
            };
        let s = base + regs_start as usize;
        let window: Vec<Value> = self.reg_stack[s..s + regs_len as usize].to_vec();
        let aid = self.build_dynamic_attrset(&plan, &window, source_id)?;
        Ok(Value::attrset(aid))
    }

    #[inline(never)]
    fn exec_attr_select_dyn(
        &mut self,
        base: usize,
        op_pc: usize,
        source_id: SourceId,
        set: u16,
        key: u16,
    ) -> Result<Value, EvalError> {
        let span = self.span_pool[op_pc];
        let aid = self.expect_attrset(self.reg_stack[base + set as usize], span, source_id)?;
        let (key_sid, _) =
            self.expect_string(self.reg_stack[base + key as usize], span, source_id)?;
        match self.heap.attrset_get(aid, key_sid) {
            Some(val) => Ok(val),
            None => Err(self.missing_attr_err(aid, key_sid, op_pc, source_id)),
        }
    }

    #[inline(never)]
    fn exec_check_no_extra_attrs(
        &self,
        chunk_id: ChunkId,
        base: usize,
        op_pc: usize,
        source_id: SourceId,
        set: u16,
        allowed_const: u32,
    ) -> Result<(), EvalError> {
        let aid = self.reg_stack[base + set as usize].as_attrset().unwrap();
        let allowed = match &self.chunks[chunk_id as usize].constants[allowed_const as usize] {
            Constant::KeyList(ks) => ks.as_slice(),
            _ => unreachable!(),
        };
        let keys = self.heap.attrset_keys(aid);
        let mut j = 0;
        for &k in keys {
            while j < allowed.len() && allowed[j] < k {
                j += 1;
            }
            if j >= allowed.len() || allowed[j] != k {
                let span = self.span_pool[op_pc];
                let bad = self.interner.resolve(k).to_owned();
                let mut err = EvalError::runtime(
                    RuntimeErrorKind::TypeError,
                    format!("function called with unexpected argument '{bad}'"),
                    source_id,
                    span,
                );
                if let Some(suggestion) =
                    suggest_closest(&bad, allowed.iter().map(|&s| self.interner.resolve(s)))
                {
                    err = err.with_hint(format!("did you mean '{suggestion}'?"));
                }
                return Err(err);
            }
            j += 1;
        }
        Ok(())
    }

    #[inline(never)]
    fn exec_make_thunk12(
        &mut self,
        base: usize,
        frame_upvalues: FrameUpvalues,
        chunk: ChunkId,
        cap0: u16,
        cap1: u16,
    ) -> ThunkId {
        let ws = self.current_with_slice();
        let parent_uvs: &[Value] = match frame_upvalues {
            FrameUpvalues::Closure(cid) => self.heap.closure_upvalues(cid),
            FrameUpvalues::Thunk(tid) => self.heap.thunk_upvalues(tid),
            FrameUpvalues::Fused(start, _) => &self.fused_upvalues[start..],
            FrameUpvalues::None => &[],
        };
        let v0 = if (cap0 & 0x8000) == 0 {
            self.reg_stack[base + cap0 as usize]
        } else {
            parent_uvs[(cap0 & 0x7FFF) as usize]
        };
        if cap1 == 0xFFFF {
            self.heap.alloc_thunk_with_slice(chunk, &[v0], ws)
        } else {
            let v1 = if (cap1 & 0x8000) == 0 {
                self.reg_stack[base + cap1 as usize]
            } else {
                parent_uvs[(cap1 & 0x7FFF) as usize]
            };
            self.heap.alloc_thunk_with_slice(chunk, &[v0, v1], ws)
        }
    }

    #[inline(never)]
    fn exec_init_thunk12(
        &mut self,
        base: usize,
        frame_upvalues: FrameUpvalues,
        tid: ThunkId,
        chunk: ChunkId,
        cap0: u16,
        cap1: u16,
    ) {
        let ws = self.current_with_slice();
        let parent_uvs: &[Value] = match frame_upvalues {
            FrameUpvalues::Closure(cid) => self.heap.closure_upvalues(cid),
            FrameUpvalues::Thunk(ptid) => self.heap.thunk_upvalues(ptid),
            FrameUpvalues::Fused(start, _) => &self.fused_upvalues[start..],
            FrameUpvalues::None => &[],
        };
        let v0 = if (cap0 & 0x8000) == 0 {
            self.reg_stack[base + cap0 as usize]
        } else {
            parent_uvs[(cap0 & 0x7FFF) as usize]
        };
        if cap1 == 0xFFFF {
            self.heap.init_thunk_with_slice(tid, chunk, &[v0], ws);
        } else {
            let v1 = if (cap1 & 0x8000) == 0 {
                self.reg_stack[base + cap1 as usize]
            } else {
                parent_uvs[(cap1 & 0x7FFF) as usize]
            };
            self.heap.init_thunk_with_slice(tid, chunk, &[v0, v1], ws);
        }
    }

    #[inline(never)]
    fn exec_make_closure12(
        &mut self,
        base: usize,
        frame_upvalues: FrameUpvalues,
        chunk: ChunkId,
        cap0: u16,
        cap1: u16,
    ) -> ClosureId {
        let ws = self.current_with_slice();
        let parent_uvs: &[Value] = match frame_upvalues {
            FrameUpvalues::Closure(cid) => self.heap.closure_upvalues(cid),
            FrameUpvalues::Thunk(tid) => self.heap.thunk_upvalues(tid),
            FrameUpvalues::Fused(start, _) => &self.fused_upvalues[start..],
            FrameUpvalues::None => &[],
        };
        let v0 = if (cap0 & 0x8000) == 0 {
            self.reg_stack[base + cap0 as usize]
        } else {
            parent_uvs[(cap0 & 0x7FFF) as usize]
        };
        if cap1 == 0xFFFF {
            self.heap.alloc_closure_with_slice(chunk, &[v0], ws)
        } else {
            let v1 = if (cap1 & 0x8000) == 0 {
                self.reg_stack[base + cap1 as usize]
            } else {
                parent_uvs[(cap1 & 0x7FFF) as usize]
            };
            self.heap.alloc_closure_with_slice(chunk, &[v0, v1], ws)
        }
    }

    #[cold]
    #[inline(never)]
    fn missing_attr_err(
        &self,
        aid: AttrSetId,
        key: StringId,
        op_pc: usize,
        source_id: SourceId,
    ) -> EvalError {
        let span = self.span_pool[op_pc];
        let missing = self.interner.resolve(key).to_owned();
        let mut err = EvalError::runtime(
            RuntimeErrorKind::MissingAttribute,
            format!("attribute '{missing}' missing"),
            source_id,
            span,
        );
        if let Some(suggestion) = self.suggest_attr_key(aid, &missing) {
            err = err.with_hint(format!("did you mean '{suggestion}'?"));
        }
        err
    }

    /// Out-of-line direct builtin invocation for `CallBuiltin1`/`CallBuiltin2`/`CallBuiltin3`,
    /// preserving exact `debug_mode` spans and error stack frames without bloating `exec_loop`.
    #[inline(never)]
    fn exec_direct_builtin(
        &mut self,
        raw_id: u16,
        args: &[Value],
        op_pc: usize,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let span = self.span_pool[op_pc];
        if self.debug_mode {
            self.debug_update_call_span(source_id, span);
        }
        let bid = builtin_from_u16_fast(raw_id).expect("valid builtin id");
        self.exec_builtin(bid, args, span, source_id)
            .map_err(|mut e| {
                e.push_trace(StackFrameInfo {
                    description: format!("while calling builtin '{}'", bid.name()),
                    source_id,
                    span,
                });
                e
            })
    }

    /// Out-of-line upvalue gather + `alloc_thunk_with_slice` for `Op::MakeThunkCaptures`.
    #[inline(never)]
    fn exec_make_thunk_captures(
        &mut self,
        chunk_id: ChunkId,
        base: usize,
        frame_upvalues: FrameUpvalues,
        target_chunk: ChunkId,
        plan_const: u32,
    ) -> ThunkId {
        let ws = self.current_with_slice();
        let mut stack_buf = [Value::null(); 8];
        let mut heap_buf: Vec<Value> = Vec::new();
        let len = self.gather_captures(
            chunk_id,
            base,
            frame_upvalues,
            plan_const,
            &mut stack_buf,
            &mut heap_buf,
        );
        let uvs = if len <= stack_buf.len() {
            &stack_buf[..len]
        } else {
            &heap_buf[..]
        };
        self.heap.alloc_thunk_with_slice(target_chunk, uvs, ws)
    }

    /// Out-of-line upvalue gather + `init_thunk_with_slice` for `Op::InitThunkCaptures`.
    #[inline(never)]
    fn exec_init_thunk_captures(
        &mut self,
        chunk_id: ChunkId,
        base: usize,
        frame_upvalues: FrameUpvalues,
        tid: ThunkId,
        target_chunk: ChunkId,
        plan_const: u32,
    ) {
        let ws = self.current_with_slice();
        let mut stack_buf = [Value::null(); 8];
        let mut heap_buf: Vec<Value> = Vec::new();
        let len = self.gather_captures(
            chunk_id,
            base,
            frame_upvalues,
            plan_const,
            &mut stack_buf,
            &mut heap_buf,
        );
        let uvs = if len <= stack_buf.len() {
            &stack_buf[..len]
        } else {
            &heap_buf[..]
        };
        self.heap.init_thunk_with_slice(tid, target_chunk, uvs, ws);
    }

    /// Out-of-line upvalue gather + `alloc_closure_with_slice` for `Op::MakeClosureCaptures`.
    #[inline(never)]
    fn exec_make_closure_captures(
        &mut self,
        chunk_id: ChunkId,
        base: usize,
        frame_upvalues: FrameUpvalues,
        target_chunk: ChunkId,
        plan_const: u32,
    ) -> ClosureId {
        let ws = self.current_with_slice();
        let mut stack_buf = [Value::null(); 8];
        let mut heap_buf: Vec<Value> = Vec::new();
        let len = self.gather_captures(
            chunk_id,
            base,
            frame_upvalues,
            plan_const,
            &mut stack_buf,
            &mut heap_buf,
        );
        let uvs = if len <= stack_buf.len() {
            &stack_buf[..len]
        } else {
            &heap_buf[..]
        };
        self.heap.alloc_closure_with_slice(target_chunk, uvs, ws)
    }

    #[inline(always)]
    fn gather_captures(
        &self,
        chunk_id: ChunkId,
        base: usize,
        frame_upvalues: FrameUpvalues,
        plan_const: u32,
        stack_buf: &mut [Value; 8],
        heap_buf: &mut Vec<Value>,
    ) -> usize {
        let plan = match &self.chunks[chunk_id as usize].constants[plan_const as usize] {
            Constant::CapturePlan(p) => p.as_slice(),
            _ => unreachable!(),
        };
        let parent_uvs: &[Value] = match frame_upvalues {
            FrameUpvalues::Closure(cid) => self.heap.closure_upvalues(cid),
            FrameUpvalues::Thunk(tid) => self.heap.thunk_upvalues(tid),
            FrameUpvalues::Fused(start, _) => &self.fused_upvalues[start..],
            FrameUpvalues::None => &[],
        };
        let len = plan.len();
        if len <= stack_buf.len() {
            for (slot, &src) in stack_buf[..len].iter_mut().zip(plan.iter()) {
                *slot = match src {
                    CaptureSource::Local(r) => self.reg_stack[base + r as usize],
                    CaptureSource::Upvalue(idx) => parent_uvs[idx as usize],
                };
            }
        } else {
            heap_buf.reserve(len);
            for &src in plan {
                heap_buf.push(match src {
                    CaptureSource::Local(r) => self.reg_stack[base + r as usize],
                    CaptureSource::Upvalue(idx) => parent_uvs[idx as usize],
                });
            }
        }
        len
    }

    /// Out-of-line implementation of `Op::MatchFormals` so `exec_loop` keeps a minimal
    /// stack frame and hot instruction-cache footprint across deep recursive calls.
    #[inline(never)]
    fn exec_match_formals(
        &mut self,
        chunk_id: ChunkId,
        base: usize,
        op_pc: usize,
        set: u16,
        table_const: u32,
        ellipsis: bool,
    ) -> Result<(), EvalError> {
        let sv = self.reg_stack[base + set as usize];
        let v = if sv.is_thunk() {
            let forced = self.force(sv)?;
            self.reg_stack[base + set as usize] = forced;
            forced
        } else {
            sv
        };
        let Some(aid) = v.as_attrset() else {
            let source_id = self.chunk_regs_source[chunk_id as usize].1;
            let span = self.span_pool[op_pc];
            return Err(self.type_err("a set", v, span, source_id));
        };

        let empties = (self.empty_list, self.empty_attrset);
        let mut missing_thunk_buf = [0u16; 64];
        let mut missing_thunk_count = 0usize;
        let mut unexpected_key: Option<StringId> = None;
        let mut missing_req: Option<StringId> = None;

        #[inline(always)]
        fn fill_missing_default(
            reg_stack: &mut [Value],
            base: usize,
            dst_reg: u16,
            default: FormalDefault,
            empties: (Value, Value),
            missing_thunk_buf: &mut [u16; 64],
            missing_thunk_count: &mut usize,
        ) {
            match default {
                FormalDefault::Required => {}
                FormalDefault::Thunk(flag_reg) => {
                    reg_stack[base + flag_reg as usize] = Value::bool(true);
                    if *missing_thunk_count < missing_thunk_buf.len() {
                        missing_thunk_buf[*missing_thunk_count] = dst_reg;
                    }
                    *missing_thunk_count += 1;
                }
                FormalDefault::Null => {
                    reg_stack[base + dst_reg as usize] = Value::null();
                }
                FormalDefault::Bool(b) => {
                    reg_stack[base + dst_reg as usize] = Value::bool(b);
                }
                FormalDefault::Int(n) => {
                    reg_stack[base + dst_reg as usize] = Value::int_inline(n as i64);
                }
                FormalDefault::String(s) => {
                    reg_stack[base + dst_reg as usize] = Value::string_plain(s);
                }
                FormalDefault::EmptyList => {
                    reg_stack[base + dst_reg as usize] = empties.0;
                }
                FormalDefault::EmptyAttrSet => {
                    reg_stack[base + dst_reg as usize] = empties.1;
                }
            }
        }

        {
            let keys = self.heap.attrset_keys(aid);
            let vals = self.heap.attrset_values(aid);
            let table = match &self.chunks[chunk_id as usize].constants[table_const as usize] {
                Constant::FormalTable(t) => t.as_slice(),
                _ => unreachable!(),
            };

            if ellipsis && keys.len() > table.len().saturating_mul(4) + 16 {
                // Large attrset (e.g. `pkgs`) passed to a small `{ lib, ... }:` lambda:
                // shrinking-window binary search avoids scanning thousands of ignored keys.
                let mut lo = 0usize;
                for entry in table {
                    match keys[lo..].binary_search(&entry.name) {
                        Ok(rel) => {
                            let idx = lo + rel;
                            self.reg_stack[base + entry.dst_reg as usize] = vals[idx];
                            if let FormalDefault::Thunk(flag_reg) = entry.default {
                                self.reg_stack[base + flag_reg as usize] = Value::bool(false);
                            }
                            lo = idx + 1;
                        }
                        Err(rel) => {
                            lo += rel;
                            if matches!(entry.default, FormalDefault::Required) {
                                missing_req = Some(entry.name);
                                break;
                            }
                            fill_missing_default(
                                &mut self.reg_stack,
                                base,
                                entry.dst_reg,
                                entry.default,
                                empties,
                                &mut missing_thunk_buf,
                                &mut missing_thunk_count,
                            );
                        }
                    }
                }
            } else {
                // Cache-linear O(N + M) sorted two-pointer merge over `keys` and `table`.
                let mut i = 0usize;
                let mut j = 0usize;
                let n = keys.len();
                let m = table.len();
                while i < n && j < m {
                    let k = keys[i];
                    let entry = table[j];
                    match k.cmp(&entry.name) {
                        Ordering::Equal => {
                            self.reg_stack[base + entry.dst_reg as usize] = vals[i];
                            if let FormalDefault::Thunk(flag_reg) = entry.default {
                                self.reg_stack[base + flag_reg as usize] = Value::bool(false);
                            }
                            i += 1;
                            j += 1;
                        }
                        Ordering::Less => {
                            if !ellipsis {
                                unexpected_key = Some(k);
                                break;
                            }
                            i += 1;
                        }
                        Ordering::Greater => {
                            if matches!(entry.default, FormalDefault::Required) {
                                if missing_req.is_none() {
                                    missing_req = Some(entry.name);
                                }
                                if ellipsis {
                                    break;
                                }
                            } else {
                                fill_missing_default(
                                    &mut self.reg_stack,
                                    base,
                                    entry.dst_reg,
                                    entry.default,
                                    empties,
                                    &mut missing_thunk_buf,
                                    &mut missing_thunk_count,
                                );
                            }
                            j += 1;
                        }
                    }
                }
                if unexpected_key.is_none() && !ellipsis && i < n {
                    unexpected_key = Some(keys[i]);
                }
                if unexpected_key.is_none() && missing_req.is_none() {
                    while j < m {
                        let entry = table[j];
                        if matches!(entry.default, FormalDefault::Required) {
                            missing_req = Some(entry.name);
                            break;
                        }
                        fill_missing_default(
                            &mut self.reg_stack,
                            base,
                            entry.dst_reg,
                            entry.default,
                            empties,
                            &mut missing_thunk_buf,
                            &mut missing_thunk_count,
                        );
                        j += 1;
                    }
                }
            }
        }

        if let Some(k) = unexpected_key {
            return Err(self.match_formals_unexpected_err(chunk_id, op_pc, table_const, k));
        }
        if let Some(req) = missing_req {
            return Err(self.match_formals_missing_err(chunk_id, op_pc, req));
        }
        if missing_thunk_count > 0 {
            if missing_thunk_count <= missing_thunk_buf.len() {
                for &dst_reg in &missing_thunk_buf[..missing_thunk_count] {
                    let tid = self.heap.alloc_placeholder_thunk();
                    self.reg_stack[base + dst_reg as usize] = Value::thunk(tid);
                }
            } else if let Constant::FormalTable(table) =
                &self.chunks[chunk_id as usize].constants[table_const as usize]
            {
                for entry in table {
                    if let FormalDefault::Thunk(flag_reg) = entry.default
                        && self.reg_stack[base + flag_reg as usize].as_bool() == Some(true)
                    {
                        let tid = self.heap.alloc_placeholder_thunk();
                        self.reg_stack[base + entry.dst_reg as usize] = Value::thunk(tid);
                    }
                }
            }
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn match_formals_unexpected_err(
        &self,
        chunk_id: ChunkId,
        op_pc: usize,
        table_const: u32,
        k: StringId,
    ) -> EvalError {
        let source_id = self.chunk_regs_source[chunk_id as usize].1;
        let span = self.span_pool[op_pc];
        let bad = self.interner.resolve(k).to_owned();
        let mut err = EvalError::runtime(
            RuntimeErrorKind::TypeError,
            format!("function called with unexpected argument '{bad}'"),
            source_id,
            span,
        );
        if let Constant::FormalTable(table) =
            &self.chunks[chunk_id as usize].constants[table_const as usize]
            && let Some(suggestion) =
                suggest_closest(&bad, table.iter().map(|e| self.interner.resolve(e.name)))
        {
            err = err.with_hint(format!("did you mean '{suggestion}'?"));
        }
        err
    }

    #[cold]
    #[inline(never)]
    fn match_formals_missing_err(
        &self,
        chunk_id: ChunkId,
        op_pc: usize,
        req: StringId,
    ) -> EvalError {
        let source_id = self.chunk_regs_source[chunk_id as usize].1;
        let span = self.span_pool[op_pc];
        EvalError::runtime(
            RuntimeErrorKind::MissingAttribute,
            format!(
                "function called without required argument '{}'",
                self.interner.resolve(req)
            ),
            source_id,
            span,
        )
    }

    pub(crate) fn call_value(
        &mut self,
        callee: Value,
        arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        if self.debug_mode {
            self.debug_update_call_span(source_id, span);
        }
        let callee = if callee.is_thunk() {
            self.force(callee)?
        } else {
            callee
        };
        match callee.tag() {
            ValueTag::Closure => {
                let cid = callee.as_closure().unwrap();
                let chunk_id = self.heap.closure_chunk(cid);

                // Optional Tier 1 Cranelift JIT hot-path dispatch (lazily initialized on first hot fn!).
                #[cfg(feature = "jit")]
                if !self.debug_mode
                    && let Some(arg_int) = arg.as_inline_int()
                {
                    const HOT_JIT_THRESHOLD: u32 = 16;
                    let cnt = &mut self.call_counts[chunk_id as usize];
                    *cnt = cnt.saturating_add(1);
                    if *cnt >= HOT_JIT_THRESHOLD {
                        let compiled = if *cnt == HOT_JIT_THRESHOLD {
                            let (cs, ce) = self.chunk_code_range[chunk_id as usize];
                            let code = &self.code_pool[cs as usize..ce as usize];
                            let ch = &self.chunks[chunk_id as usize];
                            if jix_jit::JitEngine::is_jit_candidate_code(ch, code) {
                                if !self.jit_init_attempted {
                                    self.jit_init_attempted = true;
                                    self.jit = jix_jit::JitEngine::new().ok();
                                }
                                self.jit.as_mut().and_then(|j| j.try_compile_code(ch, code))
                            } else {
                                None
                            }
                        } else {
                            self.jit.as_ref().and_then(|j| j.get(chunk_id))
                        };
                        if let Some(cfn) = compiled {
                            let self_ok = match cfn.self_upvalue_idx {
                                None => true,
                                Some(uv_idx) => {
                                    let uv = self.heap.closure_upvalues(cid)[uv_idx as usize];
                                    let resolved = if uv.is_thunk() { self.force(uv)? } else { uv };
                                    resolved.as_closure() == Some(cid)
                                }
                            };
                            if self_ok {
                                let mut int_upvals = [0i64; jix_jit::MAX_JIT_INT_UPVALS];
                                let mut upvals_ok = true;
                                for i in 0..cfn.num_int_upvalues as usize {
                                    let uv_idx = cfn.int_upvalue_indices[i] as usize;
                                    let uv = self.heap.closure_upvalues(cid)[uv_idx];
                                    let forced = if uv.is_thunk() { self.force(uv)? } else { uv };
                                    if let Some(n) = forced.as_inline_int() {
                                        int_upvals[i] = n;
                                    } else {
                                        upvals_ok = false;
                                        break;
                                    }
                                }
                                if upvals_ok
                                    && let Some(res) = jix_jit::JitEngine::call_int_with_upvals(
                                        cfn,
                                        arg_int,
                                        &int_upvals[..cfn.num_int_upvalues as usize],
                                    )
                                {
                                    return Ok(if cfn.returns_bool {
                                        Value::bool(res != 0)
                                    } else {
                                        Value::int_inline(res)
                                    });
                                }
                            }
                        }
                    }
                }

                self.run_chunk(chunk_id, FrameUpvalues::Closure(cid), Some(arg))
                    .map_err(|mut e| {
                        e.push_trace(StackFrameInfo {
                            description: "while calling a function".into(),
                            source_id,
                            span,
                        });
                        e
                    })
            }
            ValueTag::Builtin => {
                let (raw_id, partial_opt) = callee.as_builtin().unwrap();
                let bid = builtin_from_u16_fast(raw_id).expect("valid builtin id");
                // Stack-allocated argument array (max Nix builtin arity is 3 -> ZERO Vec mallocs!).
                let mut args_buf = [Value::null(); 4];
                let mut n = 0usize;
                if let Some(pid) = partial_opt {
                    let prev = self.heap.partial_builtin_args(pid);
                    n = prev.len();
                    args_buf[..n].copy_from_slice(prev);
                }
                args_buf[n] = arg;
                n += 1;
                if n < bid.arity() {
                    let pid = self.heap.alloc_partial_builtin(raw_id, &args_buf[..n]);
                    Ok(Value::partial_builtin(raw_id, pid))
                } else {
                    self.exec_builtin(bid, &args_buf[..n], span, source_id)
                        .map_err(|mut e| {
                            e.push_trace(StackFrameInfo {
                                description: format!("while calling builtin '{}'", bid.name()),
                                source_id,
                                span,
                            });
                            e
                        })
                }
            }
            ValueTag::AttrSet => {
                // Nix functor protocol: `{ __functor = self: x: ...; }`
                let aid = callee.as_attrset().unwrap();
                if let Some(functor) = self.heap.attrset_get(aid, self.syms.functor) {
                    self.call_value2(functor, callee, arg, span, source_id)
                } else {
                    Err(EvalError::runtime(
                        RuntimeErrorKind::TypeError,
                        "attempt to call something which is not a function but a set",
                        source_id,
                        span,
                    ))
                }
            }
            _ => Err(EvalError::runtime(
                RuntimeErrorKind::TypeError,
                format!(
                    "attempt to call something which is not a function but a {}",
                    callee.type_name()
                ),
                source_id,
                span,
            )),
        }
    }

    /// Fused 2-argument curried call `((callee arg1) arg2)`.
    ///
    /// When `callee` is a curried 2-arg closure (`a: b: body`) or a >=2-arg builtin,
    /// skips the outer frame and intermediate `Closure` / `PartialBuiltin` heap allocation!
    pub(crate) fn call_value2(
        &mut self,
        callee: Value,
        arg1: Value,
        arg2: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        if self.debug_mode {
            let partial = self.call_value(callee, arg1, span, source_id)?;
            return self.call_value(partial, arg2, span, source_id);
        }
        let callee = if callee.is_thunk() {
            self.force(callee)?
        } else {
            callee
        };
        match callee.tag() {
            ValueTag::Closure => {
                let cid = callee.as_closure().unwrap();
                let outer_chunk = self.heap.closure_chunk(cid);
                if let Some(ref plan) = self.chunk_curried2[outer_chunk as usize] {
                    let inner_chunk = plan.inner_chunk;
                    let fused_base = self.fused_upvalues.len();
                    let outer_uvs = self.heap.closure_upvalues(cid);
                    self.fused_upvalues.reserve(plan.sources.len());
                    for &src in &plan.sources {
                        let v = if (src & 0x8000) != 0 {
                            outer_uvs[(src & 0x7FFF) as usize]
                        } else {
                            arg1
                        };
                        self.fused_upvalues.push(v);
                    }
                    // `run_chunk` always truncates `self.fused_upvalues` back to `fused_base`.
                    return self
                        .run_chunk(
                            inner_chunk,
                            FrameUpvalues::Fused(fused_base, cid),
                            Some(arg2),
                        )
                        .map_err(|mut e| {
                            e.push_trace(StackFrameInfo {
                                description: "while calling a function".into(),
                                source_id,
                                span,
                            });
                            e
                        });
                }
                let partial = self.call_value(callee, arg1, span, source_id)?;
                self.call_value(partial, arg2, span, source_id)
            }
            ValueTag::Builtin => {
                let (raw_id, partial_opt) = callee.as_builtin().unwrap();
                let bid = builtin_from_u16_fast(raw_id).expect("valid builtin id");
                let arity = bid.arity();
                let mut args_buf = [Value::null(); 4];
                let mut n = 0usize;
                if let Some(pid) = partial_opt {
                    let prev = self.heap.partial_builtin_args(pid);
                    n = prev.len();
                    args_buf[..n].copy_from_slice(prev);
                }
                if n + 2 == arity {
                    args_buf[n] = arg1;
                    args_buf[n + 1] = arg2;
                    return self
                        .exec_builtin(bid, &args_buf[..arity], span, source_id)
                        .map_err(|mut e| {
                            e.push_trace(StackFrameInfo {
                                description: format!("while calling builtin '{}'", bid.name()),
                                source_id,
                                span,
                            });
                            e
                        });
                }
                if n + 2 < arity {
                    args_buf[n] = arg1;
                    args_buf[n + 1] = arg2;
                    let pid = self.heap.alloc_partial_builtin(raw_id, &args_buf[..n + 2]);
                    return Ok(Value::partial_builtin(raw_id, pid));
                }
                // `n + 1 == arity`: builtin returns a function which is then called with `arg2`.
                let partial = self.call_value(callee, arg1, span, source_id)?;
                self.call_value(partial, arg2, span, source_id)
            }
            _ => {
                let partial = self.call_value(callee, arg1, span, source_id)?;
                self.call_value(partial, arg2, span, source_id)
            }
        }
    }

    // --- Arithmetic, Comparison, Equality, Coercion ---

    pub(crate) fn op_add(
        &mut self,
        lhs: Value,
        rhs: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let a = self.force(lhs)?;
        let b = self.force(rhs)?;
        match (a.tag(), b.tag()) {
            (ValueTag::Int, ValueTag::Int) => {
                let res = self
                    .heap
                    .get_int(a)
                    .unwrap()
                    .checked_add(self.heap.get_int(b).unwrap())
                    .ok_or_else(|| {
                        EvalError::runtime(
                            RuntimeErrorKind::Other,
                            "integer overflow in addition",
                            source_id,
                            span,
                        )
                    })?;
                Ok(self.heap.make_int(res))
            }
            (ValueTag::Float, ValueTag::Float) => {
                Ok(Value::float(a.as_float().unwrap() + b.as_float().unwrap()))
            }
            (ValueTag::Int, ValueTag::Float) => Ok(Value::float(
                self.heap.get_int(a).unwrap() as f64 + b.as_float().unwrap(),
            )),
            (ValueTag::Float, ValueTag::Int) => Ok(Value::float(
                a.as_float().unwrap() + self.heap.get_int(b).unwrap() as f64,
            )),
            (ValueTag::Path, ValueTag::String | ValueTag::Path | ValueTag::AttrSet) => {
                let p1 = self.heap.path(a.as_path().unwrap()).to_owned();
                let (p2, ctx) = self.coerce_to_string_opts(b, false, false, span, source_id)?;
                if ctx != 0 {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        "a string that refers to a store path cannot be appended to a path",
                        source_id,
                        span,
                    ));
                }
                let combined = normalize_path_str(&format!("{p1}{p2}"));
                Ok(Value::path(self.heap.alloc_path(&combined)))
            }
            (ValueTag::String, ValueTag::String) => {
                let (sid1, c1) = self.heap.get_string(a).unwrap();
                let (sid2, c2) = self.heap.get_string(b).unwrap();
                let s1 = self.interner.resolve(sid1);
                let s2 = self.interner.resolve(sid2);
                let mut combined = String::with_capacity(s1.len() + s2.len());
                combined.push_str(s1);
                combined.push_str(s2);
                let sid = self.interner.intern(&combined);
                let ctx = self.heap.contexts.merge(c1, c2);
                Ok(self.heap.make_string(sid, ctx))
            }
            (
                ValueTag::String | ValueTag::AttrSet,
                ValueTag::String | ValueTag::Path | ValueTag::AttrSet,
            ) => {
                let (s1, c1) = self.coerce_to_string(a, false, span, source_id)?;
                let (s2, c2) = self.coerce_to_string(b, false, span, source_id)?;
                let mut combined = String::with_capacity(s1.len() + s2.len());
                combined.push_str(&s1);
                combined.push_str(&s2);
                let sid = self.interner.intern(&combined);
                let ctx = self.heap.contexts.merge(c1, c2);
                Ok(self.heap.make_string(sid, ctx))
            }
            _ => Err(EvalError::runtime(
                RuntimeErrorKind::TypeError,
                format!("cannot add {} and {}", a.type_name(), b.type_name()),
                source_id,
                span,
            )),
        }
    }

    pub(crate) fn op_sub(
        &mut self,
        lhs: Value,
        rhs: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let a = self.force(lhs)?;
        let b = self.force(rhs)?;
        match (a.tag(), b.tag()) {
            (ValueTag::Int, ValueTag::Int) => {
                let res = self
                    .heap
                    .get_int(a)
                    .unwrap()
                    .checked_sub(self.heap.get_int(b).unwrap())
                    .ok_or_else(|| {
                        EvalError::runtime(
                            RuntimeErrorKind::Other,
                            "integer overflow in subtraction",
                            source_id,
                            span,
                        )
                    })?;
                Ok(self.heap.make_int(res))
            }
            (ValueTag::Float, ValueTag::Float) => {
                Ok(Value::float(a.as_float().unwrap() - b.as_float().unwrap()))
            }
            (ValueTag::Int, ValueTag::Float) => Ok(Value::float(
                self.heap.get_int(a).unwrap() as f64 - b.as_float().unwrap(),
            )),
            (ValueTag::Float, ValueTag::Int) => Ok(Value::float(
                a.as_float().unwrap() - self.heap.get_int(b).unwrap() as f64,
            )),
            _ => Err(EvalError::runtime(
                RuntimeErrorKind::TypeError,
                format!("cannot subtract {} from {}", b.type_name(), a.type_name()),
                source_id,
                span,
            )),
        }
    }

    pub(crate) fn op_mul(
        &mut self,
        lhs: Value,
        rhs: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let a = self.force(lhs)?;
        let b = self.force(rhs)?;
        match (a.tag(), b.tag()) {
            (ValueTag::Int, ValueTag::Int) => {
                let res = self
                    .heap
                    .get_int(a)
                    .unwrap()
                    .checked_mul(self.heap.get_int(b).unwrap())
                    .ok_or_else(|| {
                        EvalError::runtime(
                            RuntimeErrorKind::Other,
                            "integer overflow in multiplication",
                            source_id,
                            span,
                        )
                    })?;
                Ok(self.heap.make_int(res))
            }
            (ValueTag::Float, ValueTag::Float) => {
                Ok(Value::float(a.as_float().unwrap() * b.as_float().unwrap()))
            }
            (ValueTag::Int, ValueTag::Float) => Ok(Value::float(
                self.heap.get_int(a).unwrap() as f64 * b.as_float().unwrap(),
            )),
            (ValueTag::Float, ValueTag::Int) => Ok(Value::float(
                a.as_float().unwrap() * self.heap.get_int(b).unwrap() as f64,
            )),
            _ => Err(EvalError::runtime(
                RuntimeErrorKind::TypeError,
                format!("cannot multiply {} and {}", a.type_name(), b.type_name()),
                source_id,
                span,
            )),
        }
    }

    pub(crate) fn op_div(
        &mut self,
        lhs: Value,
        rhs: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let a = self.force(lhs)?;
        let b = self.force(rhs)?;
        match (a.tag(), b.tag()) {
            (ValueTag::Int, ValueTag::Int) => {
                let d = self.heap.get_int(b).unwrap();
                if d == 0 {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::DivisionByZero,
                        "division by zero",
                        source_id,
                        span,
                    ));
                }
                let res = self
                    .heap
                    .get_int(a)
                    .unwrap()
                    .checked_div(d)
                    .ok_or_else(|| {
                        EvalError::runtime(
                            RuntimeErrorKind::Other,
                            "integer overflow in division",
                            source_id,
                            span,
                        )
                    })?;
                Ok(self.heap.make_int(res))
            }
            (ValueTag::Float, ValueTag::Float) => {
                let d = b.as_float().unwrap();
                if d == 0.0 {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::DivisionByZero,
                        "division by zero",
                        source_id,
                        span,
                    ));
                }
                Ok(Value::float(a.as_float().unwrap() / d))
            }
            (ValueTag::Int, ValueTag::Float) => {
                let d = b.as_float().unwrap();
                if d == 0.0 {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::DivisionByZero,
                        "division by zero",
                        source_id,
                        span,
                    ));
                }
                Ok(Value::float(self.heap.get_int(a).unwrap() as f64 / d))
            }
            (ValueTag::Float, ValueTag::Int) => {
                let d = self.heap.get_int(b).unwrap();
                if d == 0 {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::DivisionByZero,
                        "division by zero",
                        source_id,
                        span,
                    ));
                }
                Ok(Value::float(a.as_float().unwrap() / d as f64))
            }
            _ => Err(EvalError::runtime(
                RuntimeErrorKind::TypeError,
                format!("cannot divide {} by {}", a.type_name(), b.type_name()),
                source_id,
                span,
            )),
        }
    }

    /// Deep Nix structural equality (`==`).
    pub(crate) fn values_equal(
        &mut self,
        lhs: Value,
        rhs: Value,
        _span: Span,
        _source_id: SourceId,
    ) -> Result<bool, EvalError> {
        self.values_equal_inner(lhs, rhs, false)
    }

    /// Nested Nix equality (with WHNF pointer equality, as used by `builtins.elem`).
    pub(crate) fn values_equal_nested(
        &mut self,
        lhs: Value,
        rhs: Value,
    ) -> Result<bool, EvalError> {
        self.values_equal_inner(lhs, rhs, true)
    }

    fn values_equal_inner(
        &mut self,
        lhs: Value,
        rhs: Value,
        nested: bool,
    ) -> Result<bool, EvalError> {
        let a = self.force(lhs)?;
        let b = self.force(rhs)?;
        // Inside compound structures (lists/attrsets/`builtins.elem`), identical WHNF values
        // (including closures, lists, attrsets) short-circuit to `true` without recursing!
        if nested
            && a.identical(b)
            && (a.tag() != ValueTag::Float || !a.as_float().unwrap().is_nan())
        {
            return Ok(true);
        }
        match (a.tag(), b.tag()) {
            (ValueTag::Null, ValueTag::Null) => Ok(true),
            (ValueTag::Bool, ValueTag::Bool) => Ok(a.as_bool() == b.as_bool()),
            (ValueTag::Int, ValueTag::Int) => Ok(self.heap.get_int(a) == self.heap.get_int(b)),
            (ValueTag::Float, ValueTag::Float) => {
                Ok(a.as_float().unwrap() == b.as_float().unwrap())
            }
            (ValueTag::Int, ValueTag::Float) => {
                Ok((self.heap.get_int(a).unwrap() as f64) == b.as_float().unwrap())
            }
            (ValueTag::Float, ValueTag::Int) => {
                Ok(a.as_float().unwrap() == (self.heap.get_int(b).unwrap() as f64))
            }
            // String equality ignores string context!
            (ValueTag::String, ValueTag::String) => {
                Ok(self.heap.get_string(a).unwrap().0 == self.heap.get_string(b).unwrap().0)
            }
            (ValueTag::Path, ValueTag::Path) => {
                Ok(self.heap.path(a.as_path().unwrap()) == self.heap.path(b.as_path().unwrap()))
            }
            (ValueTag::List, ValueTag::List) => {
                let l1 = a.as_list().unwrap();
                let l2 = b.as_list().unwrap();
                if nested && l1 == l2 {
                    return Ok(true);
                }
                let len = self.heap.list(l1).len();
                if len != self.heap.list(l2).len() {
                    return Ok(false);
                }
                for i in 0..len {
                    let x = self.heap.list(l1)[i];
                    let y = self.heap.list(l2)[i];
                    if !self.values_equal_inner(x, y, true)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            (ValueTag::AttrSet, ValueTag::AttrSet) => {
                let s1 = a.as_attrset().unwrap();
                let s2 = b.as_attrset().unwrap();
                if nested && s1 == s2 {
                    return Ok(true);
                }
                // Nix derivation equality rule: if both attrsets have `type == "derivation"`
                // and both have `outPath`, compare only their `outPath`s.
                if let (Some(t1), Some(t2)) = (
                    self.heap.attrset_get(s1, self.syms.r#type),
                    self.heap.attrset_get(s2, self.syms.r#type),
                ) {
                    let t1_f = self.force(t1)?;
                    let t2_f = self.force(t2)?;
                    if self.heap.get_string(t1_f).map(|(s, _)| s) == Some(self.syms.derivation)
                        && self.heap.get_string(t2_f).map(|(s, _)| s) == Some(self.syms.derivation)
                        && let (Some(o1), Some(o2)) = (
                            self.heap.attrset_get(s1, self.syms.out_path),
                            self.heap.attrset_get(s2, self.syms.out_path),
                        )
                    {
                        return self.values_equal_inner(o1, o2, true);
                    }
                }
                // Fast key-slice comparison before comparing values!
                if self.heap.attrset_keys(s1) != self.heap.attrset_keys(s2) {
                    return Ok(false);
                }
                let len = self.heap.attrset_len(s1);
                for i in 0..len {
                    let x = self.heap.attrset_values(s1)[i];
                    let y = self.heap.attrset_values(s2)[i];
                    if !self.values_equal_inner(x, y, true)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            // Top-level functions are never equal in Nix (nested identical closures were
            // already handled by `nested && a.identical(b)` above).
            (ValueTag::Closure | ValueTag::Builtin, ValueTag::Closure | ValueTag::Builtin) => {
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    /// Nix ordering (`<`, `<=`, `>`, `>=`, `builtins.lessThan`).
    pub(crate) fn compare_values(
        &mut self,
        lhs: Value,
        rhs: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Ordering, EvalError> {
        let a = self.force(lhs)?;
        let b = self.force(rhs)?;
        match (a.tag(), b.tag()) {
            (ValueTag::Int, ValueTag::Int) => Ok(self
                .heap
                .get_int(a)
                .unwrap()
                .cmp(&self.heap.get_int(b).unwrap())),
            (ValueTag::Float, ValueTag::Float) => Ok(a
                .as_float()
                .unwrap()
                .partial_cmp(&b.as_float().unwrap())
                .unwrap_or(Ordering::Equal)),
            (ValueTag::Int, ValueTag::Float) => Ok((self.heap.get_int(a).unwrap() as f64)
                .partial_cmp(&b.as_float().unwrap())
                .unwrap_or(Ordering::Equal)),
            (ValueTag::Float, ValueTag::Int) => Ok(a
                .as_float()
                .unwrap()
                .partial_cmp(&(self.heap.get_int(b).unwrap() as f64))
                .unwrap_or(Ordering::Equal)),
            (ValueTag::String, ValueTag::String) => {
                let s1 = self.interner.resolve(self.heap.get_string(a).unwrap().0);
                let s2 = self.interner.resolve(self.heap.get_string(b).unwrap().0);
                Ok(s1.cmp(s2))
            }
            (ValueTag::Path, ValueTag::Path) => {
                let p1 = self.heap.path(a.as_path().unwrap());
                let p2 = self.heap.path(b.as_path().unwrap());
                Ok(p1.cmp(p2))
            }
            (ValueTag::List, ValueTag::List) => {
                let l1 = a.as_list().unwrap();
                let l2 = b.as_list().unwrap();
                let n1 = self.heap.list(l1).len();
                let n2 = self.heap.list(l2).len();
                let min_n = n1.min(n2);
                for i in 0..min_n {
                    let x = self.heap.list(l1)[i];
                    let y = self.heap.list(l2)[i];
                    if x.identical(y) {
                        continue;
                    }
                    let xf = self.force(x)?;
                    let yf = self.force(y)?;
                    if xf.identical(yf)
                        && (xf.tag() != ValueTag::Float || !xf.as_float().unwrap().is_nan())
                    {
                        continue;
                    }
                    let ord = self.compare_values(xf, yf, span, source_id)?;
                    if ord != Ordering::Equal {
                        return Ok(ord);
                    }
                }
                Ok(n1.cmp(&n2))
            }
            _ => Err(EvalError::runtime(
                RuntimeErrorKind::TypeError,
                format!("cannot compare {} with {}", a.type_name(), b.type_name()),
                source_id,
                span,
            )),
        }
    }

    /// Compute (and cache) the `/nix/store/<nar-hash>-<name>` store path and plain string context
    /// for a filesystem path coerced to a string or passed to `builtins.path`.
    pub(crate) fn path_to_store_string(
        &mut self,
        fs_path: &Path,
        custom_name: Option<&str>,
        span: Span,
        source_id: SourceId,
    ) -> Result<(String, u32), EvalError> {
        let store_name = crate::nar::store_name_for_path(fs_path, custom_name);
        enum PathResolution {
            Pending(PathBuf, Option<BTreeSet<PathBuf>>),
            VirtualMount(PathBuf),
            Direct,
        }
        let res = match self.resolve_store_path(fs_path) {
            ResolvedStorePath::FilteredOut => {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("path '{}' does not exist", fs_path.display()),
                    source_id,
                    span,
                ));
            }
            ResolvedStorePath::Pending { host_path, allowed } => {
                PathResolution::Pending(host_path, allowed.cloned())
            }
            ResolvedStorePath::VirtualMount(host_path) => PathResolution::VirtualMount(host_path),
            ResolvedStorePath::Direct(_) => PathResolution::Direct,
        };
        if let PathResolution::Pending(host_path, allowed_owned) = res {
            let store_path = crate::nar::compute_nar_store_path_filtered(
                &host_path,
                Some(&store_name),
                allowed_owned.as_ref(),
            )
            .map_err(|e| {
                EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("cannot hash path '{}': {e}", fs_path.display()),
                    source_id,
                    span,
                )
            })?;
            if let Some(ref mut vfs) = self.vfs_trace
                && !is_immutable_store_path(&host_path)
            {
                if let Some(ref allow_set) = allowed_owned {
                    if allow_set.len() <= 256 {
                        for f in allow_set {
                            if std::fs::symlink_metadata(f).is_ok_and(|m| m.file_type().is_file()) {
                                let _ = vfs.read_bytes(f);
                            }
                        }
                    }
                } else if std::fs::symlink_metadata(&host_path)
                    .is_ok_and(|m| m.file_type().is_file())
                {
                    let _ = vfs.read_bytes(&host_path);
                }
            }
            self.pending_store_paths.insert(
                store_path.clone(),
                PendingStorePath {
                    fs_path: host_path,
                    name: store_name,
                    allowed_files: allowed_owned,
                    recursive: true,
                },
            );
            let sid = self.interner.intern(&store_path);
            let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
            return Ok((store_path, ctx));
        }

        let cache_key = (fs_path.to_path_buf(), custom_name.map(str::to_owned));
        let store_path = if let Some(cached) = self.nar_path_cache.get(&cache_key) {
            cached.clone()
        } else {
            // Zero-I/O fast path when coercing a top-level virtually-mounted store root (e.g.
            // `"${pkgs.path}"` on a Nix-less runner): reuse the pre-verified `nar_sha256_hex`!
            let (computed, host_path) = if let Some(s) = fs_path.to_str()
                && let Some(mount) = self.virtual_store_mounts.get(s)
                && let Some(ref hex) = mount.nar_sha256_hex
            {
                (
                    crate::builtins::make_store_path("/nix/store", "source", hex, &store_name),
                    mount.host_root.clone(),
                )
            } else {
                let host = match res {
                    PathResolution::VirtualMount(h) => h,
                    PathResolution::Direct => fs_path.to_path_buf(),
                    PathResolution::Pending(_, _) => unreachable!(),
                };
                let computed = crate::nar::compute_nar_store_path(&host, Some(&store_name))
                    .map_err(|e| {
                        EvalError::runtime(
                            RuntimeErrorKind::IoError,
                            format!("cannot hash path '{}': {e}", fs_path.display()),
                            source_id,
                            span,
                        )
                    })?;
                (computed, host)
            };
            if let Some(ref mut vfs) = self.vfs_trace
                && !is_immutable_store_path(&host_path)
                && !is_immutable_store_path(fs_path)
                && std::fs::symlink_metadata(&host_path).is_ok_and(|m| m.file_type().is_file())
            {
                let _ = vfs.read_bytes(&host_path);
            }
            self.nar_path_cache.insert(cache_key, computed.clone());
            self.pending_store_paths.insert(
                computed.clone(),
                PendingStorePath {
                    fs_path: host_path,
                    name: store_name,
                    allowed_files: None,
                    recursive: true,
                },
            );
            computed
        };
        let sid = self.interner.intern(&store_path);
        let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
        Ok((store_path, ctx))
    }

    /// Compute `/nix/store/<nar-hash>-<name>` for a predicate-filtered directory tree
    /// (`builtins.filterSource` or `builtins.path { filter = ...; }`).
    pub(crate) fn path_to_store_string_filtered(
        &mut self,
        fs_path: &Path,
        custom_name: Option<&str>,
        allowed: BTreeSet<PathBuf>,
        span: Span,
        source_id: SourceId,
    ) -> Result<(String, u32), EvalError> {
        let store_name = crate::nar::store_name_for_path(fs_path, custom_name);
        let host_path = match self.resolve_store_path(fs_path) {
            ResolvedStorePath::FilteredOut => {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("path '{}' does not exist", fs_path.display()),
                    source_id,
                    span,
                ));
            }
            ResolvedStorePath::Direct(p) => p.to_path_buf(),
            ResolvedStorePath::VirtualMount(h)
            | ResolvedStorePath::Pending { host_path: h, .. } => h,
        };
        let store_path = crate::nar::compute_nar_store_path_filtered(
            &host_path,
            Some(&store_name),
            Some(&allowed),
        )
        .map_err(|e| {
            EvalError::runtime(
                RuntimeErrorKind::IoError,
                format!("cannot hash filtered path '{}': {e}", fs_path.display()),
                source_id,
                span,
            )
        })?;
        if let Some(ref mut vfs) = self.vfs_trace
            && !is_immutable_store_path(&host_path)
        {
            if std::fs::symlink_metadata(&host_path).is_ok_and(|m| m.file_type().is_file()) {
                let _ = vfs.read_bytes(&host_path);
            } else if allowed.len() <= 256 {
                for f in &allowed {
                    if std::fs::symlink_metadata(f).is_ok_and(|m| m.file_type().is_file()) {
                        let _ = vfs.read_bytes(f);
                    }
                }
            }
        }
        self.pending_store_paths.insert(
            store_path.clone(),
            PendingStorePath {
                fs_path: host_path,
                name: store_name,
                allowed_files: Some(allowed),
                recursive: true,
            },
        );
        let sid = self.interner.intern(&store_path);
        let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
        Ok((store_path, ctx))
    }

    /// Nix string coercion (defaults to `copy_to_store = !coerce_more`, i.e., interpolation copies
    /// paths to `/nix/store` via NAR hash, while `builtins.toString` keeps raw paths).
    pub(crate) fn coerce_to_string(
        &mut self,
        val: Value,
        coerce_more: bool,
        span: Span,
        source_id: SourceId,
    ) -> Result<(String, u32), EvalError> {
        self.coerce_to_string_opts(val, coerce_more, !coerce_more, span, source_id)
    }

    /// Nix string coercion with explicit `copy_to_store` control:
    /// - `coerce_more = false, copy_to_store = true`: `"${x}"`, `"a" + ./b`, `toJSON`.
    /// - `coerce_more = true, copy_to_store = true`: `derivationStrict` env attrs.
    /// - `coerce_more = true, copy_to_store = false`: `builtins.toString`.
    pub(crate) fn coerce_to_string_opts(
        &mut self,
        val: Value,
        coerce_more: bool,
        copy_to_store: bool,
        span: Span,
        source_id: SourceId,
    ) -> Result<(String, u32), EvalError> {
        let v = self.force(val)?;
        match v.tag() {
            ValueTag::String => {
                let (sid, ctx) = self.heap.get_string(v).unwrap();
                Ok((self.interner.resolve(sid).to_owned(), ctx))
            }
            ValueTag::Path => {
                let p = self.heap.path(v.as_path().unwrap()).to_owned();
                if copy_to_store {
                    let fs_path = Path::new(&p);
                    let exists = match self.resolve_store_path(fs_path) {
                        ResolvedStorePath::FilteredOut => {
                            return Err(EvalError::runtime(
                                RuntimeErrorKind::IoError,
                                format!("path '{}' does not exist", p),
                                source_id,
                                span,
                            ));
                        }
                        ResolvedStorePath::Direct(dp) => std::fs::symlink_metadata(dp).is_ok(),
                        ResolvedStorePath::VirtualMount(hp)
                        | ResolvedStorePath::Pending { host_path: hp, .. } => {
                            std::fs::symlink_metadata(&hp).is_ok()
                        }
                    };
                    if exists {
                        return self.path_to_store_string(fs_path, None, span, source_id);
                    }
                    if !p.starts_with("/nix/store/") && !p.starts_with('<') {
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::IoError,
                            format!("path '{}' does not exist", p),
                            source_id,
                            span,
                        ));
                    }
                }
                Ok((p, 0))
            }
            ValueTag::AttrSet => {
                let aid = v.as_attrset().unwrap();
                if let Some(f) = self.heap.attrset_get(aid, self.syms.to_string) {
                    let res = self.call_value(f, v, span, source_id)?;
                    return self.coerce_to_string_opts(
                        res,
                        coerce_more,
                        copy_to_store,
                        span,
                        source_id,
                    );
                }
                if let Some(op) = self.heap.attrset_get(aid, self.syms.out_path) {
                    return self.coerce_to_string_opts(
                        op,
                        coerce_more,
                        copy_to_store,
                        span,
                        source_id,
                    );
                }
                Err(EvalError::runtime(
                    RuntimeErrorKind::TypeError,
                    "cannot coerce a set to a string",
                    source_id,
                    span,
                ))
            }
            ValueTag::Int if coerce_more => Ok((self.heap.get_int(v).unwrap().to_string(), 0)),
            ValueTag::Float if coerce_more => Ok((format!("{:.6}", v.as_float().unwrap()), 0)),
            ValueTag::Bool if coerce_more => Ok((
                if v.as_bool().unwrap() {
                    "1".to_owned()
                } else {
                    String::new()
                },
                0,
            )),
            ValueTag::Null if coerce_more => Ok((String::new(), 0)),
            ValueTag::List if coerce_more => {
                let lid = v.as_list().unwrap();
                let len = self.heap.list(lid).len();
                let mut out = String::new();
                let mut ctx = 0u32;
                for i in 0..len {
                    let item = self.heap.list(lid)[i];
                    if i > 0 {
                        out.push(' ');
                    }
                    let (part, pctx) =
                        self.coerce_to_string_opts(item, true, copy_to_store, span, source_id)?;
                    out.push_str(&part);
                    ctx = self.heap.contexts.merge(ctx, pctx);
                }
                Ok((out, ctx))
            }
            _ => Err(EvalError::runtime(
                RuntimeErrorKind::TypeError,
                format!("cannot coerce {} to a string", v.type_name()),
                source_id,
                span,
            )),
        }
    }

    // --- Dynamic AttrSet Builder (recursive merging + null-key skipping) ---

    fn build_dynamic_attrset(
        &mut self,
        plan: &[DynAttrEntry],
        window: &[Value],
        source_id: SourceId,
    ) -> Result<AttrSetId, EvalError> {
        enum Node {
            Leaf(Value),
            Map(BTreeMap<StringId, Node>),
        }

        fn insert(
            vm: &mut Vm,
            map: &mut BTreeMap<StringId, Node>,
            keys: &[StringId],
            val: Value,
            span: Span,
            source_id: SourceId,
        ) -> Result<(), EvalError> {
            let k = keys[0];
            if keys.len() == 1 {
                match map.get_mut(&k) {
                    None => {
                        map.insert(k, Node::Leaf(val));
                        Ok(())
                    }
                    Some(Node::Map(existing_sub)) => {
                        // Merging an explicit attrset literal into an existing nested path
                        let forced = vm.force(val)?;
                        if let Some(aid) = forced.as_attrset() {
                            for e in vm.heap.attrset_entries_vec(aid) {
                                insert(vm, existing_sub, &[e.key], e.value, span, source_id)?;
                            }
                            Ok(())
                        } else {
                            Err(EvalError::runtime(
                                RuntimeErrorKind::DuplicateAttribute,
                                format!("attribute '{}' already defined", vm.interner.resolve(k)),
                                source_id,
                                span,
                            ))
                        }
                    }
                    Some(Node::Leaf(_)) => Err(EvalError::runtime(
                        RuntimeErrorKind::DuplicateAttribute,
                        format!("attribute '{}' already defined", vm.interner.resolve(k)),
                        source_id,
                        span,
                    )),
                }
            } else {
                // Convert existing leaf attrset into a Map if needed (`a = { b = 1; }; a.c = 2;`)
                if let Some(Node::Leaf(existing_val)) = map.get(&k) {
                    let forced = vm.force(*existing_val)?;
                    if let Some(aid) = forced.as_attrset() {
                        let mut sub = BTreeMap::new();
                        for e in vm.heap.attrset_entries_vec(aid) {
                            sub.insert(e.key, Node::Leaf(e.value));
                        }
                        map.insert(k, Node::Map(sub));
                    } else {
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::DuplicateAttribute,
                            format!("attribute '{}' already defined", vm.interner.resolve(k)),
                            source_id,
                            span,
                        ));
                    }
                }
                let entry = map.entry(k).or_insert_with(|| Node::Map(BTreeMap::new()));
                if let Node::Map(sub) = entry {
                    insert(vm, sub, &keys[1..], val, span, source_id)
                } else {
                    unreachable!()
                }
            }
        }

        fn finalize(vm: &mut Vm, map: BTreeMap<StringId, Node>) -> AttrSetId {
            let mut entries = Vec::with_capacity(map.len());
            for (key, node) in map {
                let value = match node {
                    Node::Leaf(v) => v,
                    Node::Map(sub) => Value::attrset(finalize(vm, sub)),
                };
                entries.push(AttrEntry { key, value });
            }
            vm.heap.alloc_attrset(entries)
        }

        let mut root: BTreeMap<StringId, Node> = BTreeMap::new();
        for entry in plan {
            let mut keys = Vec::with_capacity(entry.path.len());
            let mut skip_null = false;
            for step in &entry.path {
                match *step {
                    AttrKeyStep::Static(sym) => keys.push(sym),
                    AttrKeyStep::Dynamic(off) => {
                        let kv = self.force(window[off as usize])?;
                        if kv.is_null() {
                            // Nix quirk: `{ ${null} = 1; }` silently skips the attribute!
                            skip_null = true;
                            break;
                        }
                        let (sym, _) = self.expect_string(kv, entry.span, source_id)?;
                        keys.push(sym);
                    }
                }
            }
            if skip_null {
                continue;
            }
            let val = window[entry.val_offset as usize];
            insert(self, &mut root, &keys, val, entry.span, source_id)?;
        }

        Ok(finalize(self, root))
    }

    // --- Path Resolution ---

    fn resolve_path_literal(&self, raw: &str, is_home: bool, source_id: SourceId) -> String {
        if is_home {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/".to_owned());
            let rest = raw.strip_prefix('~').unwrap_or(raw);
            return normalize_path_str(&format!("{home}{rest}"));
        }
        if raw.starts_with('/') {
            normalize_path_str(raw)
        } else {
            let base = self.sources.base_dir(source_id, &self.base_dir);
            let joined = base.join(raw);
            normalize_path_str(&joined.to_string_lossy())
        }
    }

    fn resolve_search_path(
        &self,
        target: &str,
        span: Span,
        source_id: SourceId,
    ) -> Result<String, EvalError> {
        if matches!(target, "nix/fetchurl.nix" | "nix/derivation.nix") {
            return Ok(format!("<{target}>"));
        }
        for (prefix, base) in &self.nix_path {
            if let Some(found) = resolve_search_entry(prefix, &base.to_string_lossy(), target) {
                return Ok(found);
            }
        }
        Err(EvalError::runtime(
            RuntimeErrorKind::Thrown,
            format!("file '{target}' was not found in the Nix search path"),
            source_id,
            span,
        ))
    }

    #[inline]
    pub(crate) fn is_path_allowed_in_pure_eval(&self, path: &Path) -> bool {
        if path.starts_with("/nix/store") {
            return true;
        }
        self.allowed_pure_roots
            .iter()
            .any(|root| path.starts_with(root))
    }

    #[inline]
    pub(crate) fn has_attrset_origin(&self, aid: AttrSetId) -> bool {
        !self
            .attrset_origins
            .get(aid.0 as usize)
            .copied()
            .unwrap_or(AttrSetOrigin::NONE)
            .is_none()
    }

    pub(crate) fn attrset_origin(&self, aid: AttrSetId) -> AttrSetOrigin {
        self.attrset_origins
            .get(aid.0 as usize)
            .copied()
            .unwrap_or(AttrSetOrigin::NONE)
    }

    pub(crate) fn record_attrset_origin(&mut self, aid: AttrSetId, origin: AttrSetOrigin) {
        let idx = aid.0 as usize;
        if self.attrset_origins.len() <= idx {
            self.attrset_origins.resize(idx + 1, AttrSetOrigin::NONE);
        }
        self.attrset_origins[idx] = origin;
    }

    pub(crate) fn make_pos_attrset(&mut self, source_id: SourceId, span: Span) -> Value {
        let (file_name, line, column) = if let Some(file) = self.sources.get(source_id) {
            let owned;
            let text: &str = if file.text.is_empty()
                && let Some(ref p) = file.path
                && let Ok(s) = std::fs::read_to_string(p)
            {
                owned = s;
                &owned
            } else {
                file.text.as_ref()
            };
            let byte_off = (span.start as usize).min(text.len());
            let prefix = &text[..byte_off];
            let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
            let last_nl = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
            let col = prefix[last_nl..].chars().count() + 1;
            (file.name.clone(), line as i64, col as i64)
        } else {
            ("<unknown>".to_owned(), 1, 1)
        };
        let entries = vec![
            AttrEntry {
                key: self.interner.intern("column"),
                value: self.heap.make_int(column),
            },
            AttrEntry {
                key: self.interner.intern("file"),
                value: Value::string_plain(self.interner.intern(&file_name)),
            },
            AttrEntry {
                key: self.interner.intern("line"),
                value: self.heap.make_int(line),
            },
        ];
        Value::attrset(self.heap.alloc_attrset(entries))
    }

    pub(crate) fn lookup_attr_pos(&mut self, mut aid: AttrSetId, mut key: StringId) -> Value {
        for _ in 0..256 {
            let raw = self
                .attrset_origins
                .get(aid.0 as usize)
                .copied()
                .unwrap_or(AttrSetOrigin::NONE)
                .0;
            if raw == 0 {
                return Value::null();
            }
            match raw & 0b11 {
                0b00 => {
                    if (raw & 0b100) != 0 {
                        // Uniform `listToAttrs`: all entries inherited `value` position from `sample_elem`
                        aid = AttrSetId((raw >> 3) as u32);
                        key = self.syms.value;
                    } else {
                        // Heterogeneous `listToAttrs`: look up per-key element AttrSetId
                        let slot = ((raw >> 3) - 1) as usize;
                        let Some(table) = self.list_to_attrs_origins.get(slot) else {
                            return Value::null();
                        };
                        let Some(&(_, elem_aid)) = table.iter().find(|&&(k, _)| k == key) else {
                            return Value::null();
                        };
                        aid = elem_aid;
                        key = self.syms.value;
                    }
                }
                0b11 => {
                    let left = AttrSetId(((raw >> 2) & 0x7FFF_FFFF) as u32);
                    let right = AttrSetId((raw >> 33) as u32);
                    aid = if self.heap.attrset_get(right, key).is_some() {
                        right
                    } else {
                        left
                    };
                }
                0b10 if (raw & 0b100) != 0 => {
                    aid = AttrSetId((raw >> 32) as u32);
                }
                0b01 => {
                    let chunk_id = (raw >> 32) as ChunkId;
                    let keys_const = ((raw >> 2) & 0x3FFF_FFFF) as u32;
                    let ch = &self.chunks[chunk_id as usize];
                    let source_id = ch.source_id;
                    if self
                        .sources
                        .get(source_id)
                        .and_then(|f| f.path.as_ref())
                        .is_none()
                    {
                        return Value::null();
                    }
                    let found_span = if let Some(Constant::KeyList(ks)) =
                        ch.constants.get(keys_const as usize)
                        && let Some(pos_idx) = ks.iter().position(|&k| k == key)
                        && let Some((_, spans)) =
                            ch.key_spans.iter().find(|&&(c, _)| c == keys_const)
                    {
                        spans.get(pos_idx).copied()
                    } else {
                        None
                    };
                    return match found_span {
                        Some(sp) => self.make_pos_attrset(source_id, sp),
                        None => Value::null(),
                    };
                }
                0b10 => {
                    let chunk_id = (raw >> 32) as ChunkId;
                    let ch = &self.chunks[chunk_id as usize];
                    let source_id = ch.source_id;
                    if self
                        .sources
                        .get(source_id)
                        .and_then(|f| f.path.as_ref())
                        .is_none()
                    {
                        return Value::null();
                    }
                    let found_span =
                        if let Some(jix_ir::ParamSpec::Pattern { formals, .. }) = &ch.param {
                            formals.iter().find(|f| f.name == key).map(|f| f.span)
                        } else {
                            None
                        };
                    return match found_span {
                        Some(sp) => self.make_pos_attrset(source_id, sp),
                        None => Value::null(),
                    };
                }
                _ => return Value::null(),
            }
        }
        Value::null()
    }

    // --- Type Expectation Helpers ---

    pub(crate) fn type_err(
        &self,
        expected: &str,
        got: Value,
        span: Span,
        source_id: SourceId,
    ) -> EvalError {
        EvalError::runtime(
            RuntimeErrorKind::TypeError,
            format!("expected {expected}, got {}", got.type_name()),
            source_id,
            span,
        )
    }

    pub(crate) fn expect_bool(
        &mut self,
        val: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<bool, EvalError> {
        let v = self.force(val)?;
        v.as_bool()
            .ok_or_else(|| self.type_err("a boolean", v, span, source_id))
    }

    pub(crate) fn expect_int(
        &mut self,
        val: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<i64, EvalError> {
        let v = self.force(val)?;
        self.heap
            .get_int(v)
            .ok_or_else(|| self.type_err("an integer", v, span, source_id))
    }

    pub fn expect_string(
        &mut self,
        val: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<(StringId, u32), EvalError> {
        let v = self.force(val)?;
        self.heap
            .get_string(v)
            .ok_or_else(|| self.type_err("a string", v, span, source_id))
    }

    pub(crate) fn expect_string_owned(
        &mut self,
        val: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<(String, u32), EvalError> {
        let (sid, ctx) = self.expect_string(val, span, source_id)?;
        Ok((self.interner.resolve(sid).to_owned(), ctx))
    }

    pub(crate) fn expect_list(
        &mut self,
        val: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<ListId, EvalError> {
        let v = self.force(val)?;
        v.as_list()
            .ok_or_else(|| self.type_err("a list", v, span, source_id))
    }

    pub(crate) fn expect_attrset(
        &mut self,
        val: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<AttrSetId, EvalError> {
        let v = self.force(val)?;
        v.as_attrset()
            .ok_or_else(|| self.type_err("a set", v, span, source_id))
    }

    fn suggest_attr_key(&self, aid: AttrSetId, missing: &str) -> Option<String> {
        let keys = self.heap.attrset_keys(aid);
        // Cap fuzzy scan so huge attrsets like `pkgs` (25k keys) remain instant (<1 ms).
        if keys.len() > 2048 {
            return None;
        }
        suggest_closest(missing, keys.iter().map(|&k| self.interner.resolve(k)))
    }
}

/// Find the closest candidate string within a small Levenshtein edit distance (<= 2 or 3).
fn suggest_closest<'a>(needle: &str, candidates: impl Iterator<Item = &'a str>) -> Option<String> {
    if needle.is_empty() || needle.len() > 48 {
        return None;
    }
    let max_dist = if needle.len() <= 4 {
        1
    } else if needle.len() <= 8 {
        2
    } else {
        3
    };
    let mut best: Option<(&'a str, usize)> = None;
    for cand in candidates {
        if cand == needle || cand.len().abs_diff(needle.len()) > max_dist {
            continue;
        }
        let d = levenshtein(needle, cand);
        if d <= max_dist && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((cand, d));
        }
    }
    best.map(|(s, _)| s.to_owned())
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a = a.as_bytes();
    let b = b.as_bytes();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

pub(crate) fn read_dir_entries_filtered(
    dir: &Path,
    allowed: Option<&BTreeSet<PathBuf>>,
) -> std::io::Result<Vec<(String, String)>> {
    let rd = std::fs::read_dir(dir)?;
    let mut entries = Vec::new();
    for entry in rd {
        let entry = entry?;
        if let Some(allow_set) = allowed
            && !allow_set.contains(&entry.path())
        {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let ft = entry.file_type()?;
        let kind = if ft.is_dir() {
            "directory"
        } else if ft.is_symlink() {
            "symlink"
        } else if ft.is_file() {
            "regular"
        } else {
            "unknown"
        };
        entries.push((name, kind.to_owned()));
    }
    entries.sort_unstable();
    Ok(entries)
}

/// Normalize a POSIX/Nix path (resolves `.` and `..`, collapses redundant slashes).
#[inline]
fn is_clean_abs_path(s: &str) -> bool {
    s.starts_with('/')
        && !s.ends_with('/')
        && !s.contains("//")
        && !s.split('/').any(|c| c == "." || c == "..")
}

#[inline]
pub(crate) fn is_immutable_store_path(p: &Path) -> bool {
    p.to_str()
        .is_some_and(|s| s.starts_with("/nix/store/") && !s.contains(".."))
}

pub(crate) fn normalize_path_str(p: &str) -> String {
    let is_abs = p.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in p.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if !parts.is_empty() && *parts.last().unwrap() != ".." {
                    parts.pop();
                } else if !is_abs {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    if is_abs {
        if parts.is_empty() {
            "/".to_owned()
        } else {
            format!("/{}", parts.join("/"))
        }
    } else if parts.is_empty() {
        ".".to_owned()
    } else {
        parts.join("/")
    }
}

fn parse_nix_path_env() -> Vec<(String, PathBuf)> {
    let mut out = Vec::new();
    if let Ok(val) = std::env::var("NIX_PATH") {
        for entry in val.split(':') {
            if entry.is_empty() {
                continue;
            }
            if let Some((prefix, path)) = entry.split_once('=') {
                out.push((prefix.to_owned(), PathBuf::from(path)));
            } else {
                out.push((String::new(), PathBuf::from(entry)));
            }
        }
    }
    out
}

pub fn detect_current_system() -> String {
    let arch = match std::env::consts::ARCH {
        "x86_64" => "x86_64",
        "aarch64" => "aarch64",
        "x86" => "i686",
        other => other,
    };
    let os = match std::env::consts::OS {
        "linux" => "linux",
        "macos" => "darwin",
        "windows" => "windows",
        other => other,
    };
    format!("{arch}-{os}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_fmt(expr: &str) -> String {
        let mut vm = Vm::new();
        let val = vm
            .eval_str(expr)
            .unwrap_or_else(|e| panic!("eval failed for `{expr}`: {e}"));
        vm.format_value(val, true).unwrap()
    }

    #[test]
    fn eval_arithmetic_and_logic() {
        assert_eq!(eval_fmt("1 + 2 * 3"), "7");
        assert_eq!(eval_fmt("(-5) / 2"), "-2");
        assert_eq!(eval_fmt("1 + 2.5"), "3.5");
        assert_eq!(eval_fmt("true && false || !false"), "true");
        assert_eq!(eval_fmt("false -> (throw \"nope\")"), "true");
        assert_eq!(eval_fmt("1 == 1.0 && \"a\" != \"b\""), "true");
    }

    #[test]
    fn eval_laziness_and_recursion() {
        assert_eq!(eval_fmt("let x = throw \"boom\"; y = 42; in y"), "42");
        assert_eq!(
            eval_fmt("let fib = n: if n <= 1 then n else fib (n - 1) + fib (n - 2); in fib 10"),
            "55"
        );
        assert_eq!(eval_fmt("rec { a = b + 1; b = c * 2; c = 20; }.a"), "41");
    }

    #[test]
    fn eval_pattern_lambdas_and_defaults() {
        assert_eq!(eval_fmt("({ a ? b + 1, b ? 2 }: a) {}"), "3");
        assert_eq!(eval_fmt("({ a ? b + 1, b ? 2 }: a) { b = 10; }"), "11");
        assert_eq!(
            eval_fmt("({ a, ... } @ args: args.a + args.extra) { a = 1; extra = 9; }"),
            "10"
        );
        assert_eq!(
            eval_fmt("builtins.functionArgs ({ a, b ? 1, ... }: a)"),
            "{ a = false; b = true; }"
        );
        // Inline literal defaults (null, bool, int, string, [], {}) + null override
        assert_eq!(
            eval_fmt(
                "({ a ? null, b ? false, c ? true, d ? 7, e ? \"ok\", f ? [], g ? {} }: [ a b c d e f g ]) {}"
            ),
            "[ null false true 7 \"ok\" [ ] { } ]"
        );
        assert_eq!(
            eval_fmt("({ a ? 1, b ? \"x\" }: [ a b ]) { a = null; b = null; }"),
            "[ null null ]"
        );
        // Lexical shadowing of null/true/false must disable inline constant optimization
        assert_eq!(eval_fmt("let null = 99; in ({ a ? null }: a) {}"), "99");
        assert_eq!(eval_fmt("({ a ? null, null ? 7 }: a) {}"), "7");
        assert_eq!(eval_fmt("({ a ? true, ... }@true: a.x) { x = 5; }"), "5");
        // Large attrset passed to small ellipsis lambda (binary-search fast path)
        let big_set = (0..80)
            .map(|i| format!("k{i} = {i};"))
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            eval_fmt(&format!(
                "({{ k5, k77, missing ? 42, ... }}: k5 + k77 + missing) {{ {big_set} }}"
            )),
            "124"
        );
        // >64 missing non-trivial thunk defaults (overflow past stack buffer)
        let many_formals = (0..72)
            .map(|i| format!("p{i} ? (1 + {i})"))
            .collect::<Vec<_>>()
            .join(", ");
        assert_eq!(
            eval_fmt(&format!("({{ {many_formals} }}: p0 + p71) {{}}")),
            "73"
        );
        // Unexpected argument error + fuzzy hint + priority over missing required argument
        let mut vm = Vm::new();
        let err = vm
            .eval_str("({ alpha, beta }: alpha + beta) { alph = 1; }")
            .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("unexpected argument 'alph'"), "got: {msg}");
        if let EvalError::Runtime { hint, .. } = &err {
            assert_eq!(hint.as_deref(), Some("did you mean 'alpha'?"));
        } else {
            panic!("expected runtime error, got {err:?}");
        }
        // Missing required argument error
        let err = vm
            .eval_str("({ alpha, beta ? 1, ... }: alpha + beta) { extra = 2; }")
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("without required argument 'alpha'"),
            "got: {err}"
        );
    }

    #[test]
    fn eval_with_and_attrsets() {
        assert_eq!(eval_fmt("with { x = 1; }; with { y = 2; }; x + y"), "3");
        assert_eq!(
            eval_fmt("with { true = 99; x = 1; }; [ true x ]"),
            "[ true 1 ]"
        );
        assert_eq!(
            eval_fmt("{ a.b = 1; a.c = 2; }"),
            "{ a = { b = 1; c = 2; }; }"
        );
        assert_eq!(
            eval_fmt("let k = \"x\"; in { ${k} = 1; ${null} = 2; }"),
            "{ x = 1; }"
        );
        assert_eq!(
            eval_fmt("({ a = 1; b = 2; } // { b = 20; c = 3; })"),
            "{ a = 1; b = 20; c = 3; }"
        );
        assert_eq!(eval_fmt("{ a = 1; }.b.c or 42"), "42");
        assert_eq!(
            eval_fmt("{ a.b = 1; } ? a.b && !({ a = 1; } ? a.b)"),
            "true"
        );
    }

    #[test]
    fn eval_builtins_suite() {
        assert_eq!(eval_fmt("map (x: x * 2) [ 1 2 3 ]"), "[ 2 4 6 ]");
        assert_eq!(
            eval_fmt("builtins.foldl' (a: b: a + b) 0 [ 1 2 3 4 ]"),
            "10"
        );
        assert_eq!(
            eval_fmt("builtins.attrNames { b = 1; a = 2; }"),
            "[ \"a\" \"b\" ]"
        );
        assert_eq!(
            eval_fmt("builtins.sort (a: b: a < b) [ 3 1 4 1 5 9 ]"),
            "[ 1 1 3 4 5 9 ]"
        );
        assert_eq!(
            eval_fmt("builtins.fromJSON (builtins.toJSON { a = [ 1 true null \"hi\" ]; })"),
            "{ a = [ 1 true null \"hi\" ]; }"
        );
        assert_eq!(
            eval_fmt("builtins.tryEval (throw \"oops\")"),
            "{ success = false; value = false; }"
        );
        assert_eq!(
            eval_fmt("builtins.replaceStrings [ \"a\" \"b\" ] [ \"x\" \"y\" ] \"abracadabra\""),
            "\"xyrxcxdxyrx\""
        );
        assert_eq!(
            eval_fmt("builtins.compareVersions \"1.2.3\" \"1.10.0\""),
            "-1"
        );
        assert_eq!(
            eval_fmt("builtins.parseDrvName \"hello-2.12.1\""),
            "{ name = \"hello\"; version = \"2.12.1\"; }"
        );
    }

    #[test]
    fn eval_infinite_recursion_detected() {
        let mut vm = Vm::new();
        let err = vm.eval_str("let x = x; in x").unwrap_err();
        assert!(matches!(
            err,
            EvalError::Runtime {
                kind: RuntimeErrorKind::InfiniteRecursion,
                ..
            }
        ));
    }

    #[test]
    fn eval_derivation_produces_store_path_and_context() {
        let mut vm = Vm::new();
        let val = vm
            .eval_str(
                r#"let d = derivation { name = "test"; system = "x86_64-linux"; builder = "/bin/sh"; }; in builtins.hasContext d.outPath"#,
            )
            .unwrap();
        assert_eq!(val.as_bool(), Some(true));
    }

    #[test]
    fn raw_import_cache_fast_canon_and_eviction() {
        let dir =
            std::env::temp_dir().join(format!("jix_vm_import_cache_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let f_path = dir.join("sub/default.nix");
        std::fs::write(&f_path, "41 + 1\n").unwrap();

        let mut vm = Vm::new();
        let sub_dir = dir.join("sub");
        let (canon_dir, is_dir) = vm.fast_canonicalize_entry(&sub_dir);
        assert!(is_dir);
        assert_eq!(canon_dir, sub_dir.canonicalize().unwrap());

        let (canon_file, is_file_dir) = vm.fast_canonicalize_entry(&f_path);
        assert!(!is_file_dir);
        assert_eq!(canon_file, f_path.canonicalize().unwrap());

        // Import twice via directory path -> second hits `raw_import_cache` with 0 reloads!
        let expr = format!(
            "(import {}) + (import {})",
            sub_dir.display(),
            sub_dir.display()
        );
        let v1 = vm.eval_str(&expr).unwrap();
        assert_eq!(vm.heap.get_int(v1), Some(84));
        assert_eq!(vm.profile.files_loaded, 1);
        assert!(!vm.raw_import_cache.is_empty());

        // Modify mutable file + `reset_for_next_request` -> MUST evict non-/nix/store/ entries!
        std::fs::write(&f_path, "100\n").unwrap();
        vm.reset_for_next_request(dir.clone());
        assert!(vm.raw_import_cache.is_empty());
        assert!(vm.import_cache.is_empty());
        assert!(vm.canon_path_cache.is_empty());

        let v2 = vm.eval_str(&expr).unwrap();
        assert_eq!(vm.heap.get_int(v2), Some(200));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_builtins_table_matches_builtin_id_exact() {
        assert!(
            std::mem::size_of::<Op>() <= 16,
            "Op size regressed: {} bytes",
            std::mem::size_of::<Op>()
        );
        for &(name, spec) in jix_ir::DIRECT_BUILTINS {
            let bid = BuiltinId::from_u16(spec.id)
                .unwrap_or_else(|| panic!("invalid BuiltinId {} for '{}'", spec.id, name));
            assert_eq!(
                builtin_from_u16_fast(spec.id),
                Some(bid),
                "BUILTIN_LUT mismatch for '{}'",
                name
            );
            assert_eq!(bid.name(), name, "name mismatch for id {}", spec.id);
            assert_eq!(
                bid.arity(),
                spec.arity as usize,
                "arity mismatch for '{}'",
                name
            );
            assert_eq!(
                jix_ir::lookup_direct_builtin(name),
                Some(spec),
                "lookup_direct_builtin mismatch for '{}'",
                name
            );
        }
        // Every BuiltinId::ALL + Derivation must be in BUILTIN_LUT and DIRECT_BUILTINS!
        for &bid in BuiltinId::ALL {
            assert_eq!(builtin_from_u16_fast(bid as u16), Some(bid));
            assert!(
                jix_ir::lookup_direct_builtin(bid.name()).is_some(),
                "missing '{}' from DIRECT_BUILTINS",
                bid.name()
            );
        }
        assert_eq!(
            builtin_from_u16_fast(BuiltinId::Derivation as u16),
            Some(BuiltinId::Derivation)
        );
    }

    #[test]
    fn superinstructions_shadowing_laziness_and_parallel_match_formals() {
        let mut vm = Vm::new();

        // Shadowing `builtins` & top-level globals must NOT trigger direct builtin dispatch.
        let v1 = vm
            .eval_str("let builtins = { isAttrs = _: 99; }; in builtins.isAttrs 1")
            .unwrap();
        assert_eq!(vm.heap.get_int(v1), Some(99));
        let v2 = vm
            .eval_str(
                "let builtins = { length = _: 77; }; inherit (builtins) length; in length [1 2]",
            )
            .unwrap();
        assert_eq!(vm.heap.get_int(v2), Some(77));
        let v3 = vm.eval_str("let map = a: b: a + b; in map 3 4").unwrap();
        assert_eq!(vm.heap.get_int(v3), Some(7));

        // Laziness & error-precedence semantics must stay 100% exact.
        assert_eq!(
            vm.eval_str(r#"(builtins.tryEval (throw "boom")).success"#)
                .unwrap()
                .as_bool(),
            Some(false)
        );
        assert_eq!(
            vm.eval_str(r#"builtins.elem (throw "boom") []"#)
                .unwrap()
                .as_bool(),
            Some(false)
        );
        assert_eq!(
            vm.eval_str(r#"builtins.length (builtins.map (throw "boom") [])"#)
                .unwrap()
                .as_inline_int(),
            Some(0)
        );
        assert_eq!(
            vm.eval_str(
                r#"builtins.length (builtins.attrNames (builtins.mapAttrs (throw "boom") {}))"#
            )
            .unwrap()
            .as_inline_int(),
            Some(0)
        );
        assert_eq!(
            vm.eval_str(r#"builtins.traceVerbose (throw "boom") 42"#)
                .unwrap()
                .as_inline_int(),
            Some(42)
        );
        let err_type = vm
            .eval_str(r#"builtins.hasAttr 123 (throw "boom")"#)
            .unwrap_err();
        assert!(
            matches!(
                err_type,
                EvalError::Runtime {
                    kind: RuntimeErrorKind::TypeError,
                    ..
                }
            ),
            "expected TypeError before forcing arg2, got: {err_type:?}"
        );
        let err_deep = vm
            .eval_str(r#"builtins.deepSeq [ (throw "first") ] (throw "second")"#)
            .unwrap_err();
        assert!(
            err_deep.to_string().contains("first"),
            "expected 'first', got: {err_deep}"
        );
        let err_ctx = vm
            .eval_str(r#"builtins.addErrorContext "outer ctx" (throw "inner")"#)
            .unwrap_err();
        if let EvalError::Runtime { trace, .. } = &err_ctx {
            assert!(
                trace.iter().any(|f| f.description.contains("outer ctx")),
                "expected 'outer ctx' in trace: {trace:?}"
            );
        } else {
            panic!("expected runtime error");
        }

        // Parallel `ParWorker` execution with `Op::MatchFormals`, `HasAttr`, `AttrSelectForce`,
        // `LoadUpvalueAttrSelect`, `CallBuiltin1`, and `CallBuiltin2`.
        let par_val = vm
            .eval_str(
                r#"
                let
                  inherit (builtins) isAttrs hasAttr getAttr length;
                  f = { x, y ? 10, z ? [] }:
                    if (isAttrs x) && (x ? k) && (hasAttr "k" x)
                    then (getAttr "k" x) + y + (length z)
                    else 0;
                  xs = builtins.genList (i: f { x = { k = i; }; }) 32;
                in builtins.deepSeq xs (builtins.foldl' (a: b: a + b) 0 xs)
                "#,
            )
            .unwrap();
        // sum_{i=0..31} (i + 10) = 496 + 320 = 816
        assert_eq!(par_val.as_inline_int(), Some(816));
    }

    #[test]
    fn unsafe_get_attr_pos_preserves_list_to_attrs_value_positions() {
        let dir = std::env::temp_dir().join(format!("jix-pos-lta-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("pos.nix");
        std::fs::write(
            &file,
            "let\n  mk = name: value: { inherit name value; };\n  uniform = builtins.listToAttrs [ (mk \"a\" 1) (mk \"b\" 2) ];\n  mixed = builtins.listToAttrs [\n    { name = \"x\"; value = 10; }\n    { name = \"y\"; value = 20; }\n  ];\nin {\n  ua = (builtins.unsafeGetAttrPos \"a\" uniform).line;\n  ub = (builtins.unsafeGetAttrPos \"b\" uniform).line;\n  mx = (builtins.unsafeGetAttrPos \"x\" mixed).line;\n  my = (builtins.unsafeGetAttrPos \"y\" mixed).line;\n}\n",
        )
        .unwrap();

        let mut vm = Vm::new();
        let val = vm.eval_file(&file).unwrap();
        let json = vm.format_json(val).unwrap();
        assert_eq!(json, r#"{"mx":5,"my":6,"ua":2,"ub":2}"#);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn virtual_store_mount_preserves_logical_paths_imports_readdir_filter_and_drv_hash() {
        let dir = std::env::temp_dir().join(format!("jix-vmount-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let host_root = dir.join("host-source");
        std::fs::create_dir_all(host_root.join("sub")).unwrap();
        std::fs::write(host_root.join("data.txt"), "hello-nixless\n").unwrap();
        std::fs::write(host_root.join("sub/helper.nix"), "{\n  val = 42;\n}\n").unwrap();
        std::fs::write(
            host_root.join("default.nix"),
            r#"
            let
              helper = import ./sub/helper.nix;
              filtered = builtins.filterSource (p: _t: builtins.baseNameOf p != "sub") ./.;
              drv = derivation {
                name = "vstore-demo";
                system = "x86_64-linux";
                builder = "/bin/sh";
                args = [ "-c" "echo ok > $out" ];
                src = builtins.path { path = ./.; name = "source"; };
                data = "${./data.txt}";
              };
            in {
              helperVal = helper.val;
              posFile = (builtins.unsafeGetAttrPos "val" helper).file;
              text = builtins.readFile ./data.txt;
              dirEntries = builtins.readDir ./.;
              hasData = builtins.pathExists ./data.txt;
              missing = builtins.pathExists ./nope.txt;
              subType = builtins.readFileType ./sub;
              selfPath = builtins.path { path = ./.; name = "source"; };
              selfInterp = "${./.}";
              inherit filtered;
              drvPath = drv.drvPath;
            }
            "#,
        )
        .unwrap();

        let nar_hex = crate::nar::nar_sha256_hex_filtered(&host_root, None).unwrap();
        let store_root =
            crate::builtins::make_store_path("/nix/store", "source", &nar_hex, "source");
        let store_base = store_root.strip_prefix("/nix/store/").unwrap();
        let expected_interp =
            crate::builtins::make_store_path("/nix/store", "source", &nar_hex, store_base);
        assert!(
            !Path::new(&store_root).exists(),
            "synthetic store path should not exist in real /nix/store"
        );

        let mut vm = Vm::new();
        vm.mount_virtual_store_path(store_root.clone(), host_root.clone(), Some(nar_hex));
        let val = vm.eval_file(Path::new(&store_root)).unwrap();
        let json_str = vm.format_json(val).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        assert_eq!(parsed["helperVal"], 42);
        assert_eq!(
            parsed["posFile"].as_str(),
            Some(format!("{store_root}/sub/helper.nix").as_str()),
            "unsafeGetAttrPos must preserve logical /nix/store/... path"
        );
        assert_eq!(parsed["text"], "hello-nixless\n");
        assert_eq!(parsed["hasData"], true);
        assert_eq!(parsed["missing"], false);
        assert_eq!(parsed["subType"], "directory");
        assert_eq!(parsed["dirEntries"]["data.txt"], "regular");
        assert_eq!(parsed["dirEntries"]["sub"], "directory");
        assert_eq!(
            parsed["selfPath"].as_str(),
            Some(store_root.as_str()),
            "builtins.path {{ path = ./.; name = \"source\"; }} must preserve exact /nix/store/<hash>-source"
        );
        assert_eq!(
            parsed["selfInterp"].as_str(),
            Some(expected_interp.as_str()),
            "interpolating a /nix/store/<hash>-source path must match upstream Nix basename hashing"
        );
        assert!(
            parsed["filtered"]
                .as_str()
                .is_some_and(|s| s.starts_with("/nix/store/")),
            "filterSource must produce a valid /nix/store path"
        );
        assert!(
            parsed["drvPath"]
                .as_str()
                .is_some_and(|s| s.ends_with("-vstore-demo.drv")),
            "derivation must produce a valid .drv path"
        );

        // Compare `drvPath` against evaluating directly from `host_root` with custom name "source":
        // both must hash `data.txt` and `source` identically!
        let mut native_vm = Vm::new();
        let native_val = native_vm
            .eval_str(&format!(
                r#"
                let
                  src = builtins.path {{ path = {}; name = "source"; }};
                  data = "${{{}}}";
                  drv = derivation {{
                    name = "vstore-demo";
                    system = "x86_64-linux";
                    builder = "/bin/sh";
                    args = [ "-c" "echo ok > $out" ];
                    inherit src data;
                  }};
                in drv.drvPath
                "#,
                host_root.display(),
                host_root.join("data.txt").display(),
            ))
            .unwrap();
        let native_drv = native_vm.format_value(native_val, false).unwrap();
        assert_eq!(
            format!("\"{}\"", parsed["drvPath"].as_str().unwrap()),
            native_drv,
            "virtual store mount .drv hash must match native evaluation byte-for-byte!"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn flat_builtins_path_registers_non_recursive_pending_store_path() {
        let dir = std::env::temp_dir().join(format!("jix-flat-path-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let patch = dir.join("fix.patch");
        std::fs::write(&patch, "--- a/x\n+++ b/x\n+ok\n").unwrap();

        let mut vm = Vm::new();
        let val = vm
            .eval_str(&format!(
                r#"builtins.path {{ path = {}; name = "fix.patch"; recursive = false; }}"#,
                patch.display()
            ))
            .unwrap();
        let (sid, ctx) = vm.heap.get_string(val).unwrap();
        let store_path = vm.interner.resolve(sid).to_owned();
        assert!(store_path.starts_with("/nix/store/"));
        assert!(store_path.ends_with("-fix.patch"));
        assert_ne!(ctx, 0, "flat builtins.path must carry plain string context");

        let pending = vm.pending_store_paths.get(&store_path).expect(
            "flat builtins.path must be registered in pending_store_paths for nix-daemon upload",
        );
        assert!(
            !pending.recursive,
            "flat builtins.path must set recursive = false"
        );
        assert_eq!(pending.name, "fix.patch");
        assert_eq!(pending.fs_path, patch);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lazy_flake_lock_skips_unused_inputs() {
        let dir = std::env::temp_dir().join(format!("jix-lazy-lock-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let used_dir = dir.join("used-input");
        let root_dir = dir.join("root-flake");
        std::fs::create_dir_all(&used_dir).unwrap();
        std::fs::create_dir_all(&root_dir).unwrap();

        std::fs::write(used_dir.join("value.nix"), "12345\n").unwrap();
        std::fs::write(
            root_dir.join("flake.nix"),
            r#"{
              inputs = {
                used = { url = "path:../used-input"; flake = false; };
                unused = { url = "github:invalid-owner/definitely-not-fetched"; flake = false; };
              };
              outputs = { self, used, ... }: {
                answer = import "${used}/value.nix";
              };
            }"#,
        )
        .unwrap();
        std::fs::write(
            root_dir.join("flake.lock"),
            serde_json::json!({
                "nodes": {
                    "root": {
                        "inputs": {
                            "used": "used",
                            "unused": "unused"
                        }
                    },
                    "used": {
                        "flake": false,
                        "locked": {
                            "type": "path",
                            "path": used_dir.to_string_lossy()
                        }
                    },
                    "unused": {
                        "flake": false,
                        "locked": {
                            "type": "github",
                            "owner": "invalid-owner",
                            "repo": "definitely-not-fetched",
                            "rev": "0000000000000000000000000000000000000000",
                            "narHash": "sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
                        }
                    }
                },
                "root": "root",
                "version": 7
            })
            .to_string(),
        )
        .unwrap();

        let mut vm = Vm::new();
        let inst = crate::flake::parse_installable(&format!("path:{}#answer", root_dir.display()))
            .unwrap();
        let val = crate::flake::eval_installable(&mut vm, &inst, false).unwrap();
        assert_eq!(val.as_inline_int(), Some(12345));
        assert_eq!(
            vm.profile.fetch_calls, 0,
            "unused flake.lock inputs must NEVER trigger fetches"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reset_for_next_request_isolates_config_nix_path_and_pending_state() {
        let mut vm = Vm::new();
        let initial_ifd = vm.config.allow_import_from_derivation;
        let initial_nix_path_len = vm.nix_path.len();

        // Request 1 mutates config, nix_path, flake_input_overrides, and pending_text_files.
        vm.config.apply_option(
            "allow-import-from-derivation",
            if initial_ifd { "false" } else { "true" },
        );
        vm.add_search_path("ephemeral".to_owned(), PathBuf::from("/tmp/req1-only"));
        vm.flake_input_overrides
            .insert("nixpkgs".to_owned(), "path:/tmp/custom".to_owned());
        vm.allow_impure = true;

        // Request 2 calls reset_for_next_request: MUST restore clean baseline (`tla/DaemonSession.tla`).
        vm.reset_for_next_request(PathBuf::from("/tmp"));
        assert_eq!(vm.config.allow_import_from_derivation, initial_ifd);
        assert_eq!(vm.nix_path.len(), initial_nix_path_len);
        assert!(vm.flake_input_overrides.is_empty());
        assert!(!vm.allow_impure);
        assert!(vm.pending_drvs.is_empty());
        assert!(vm.pending_store_paths.is_empty());
        assert!(vm.pending_text_files.is_empty());
    }

    #[test]
    fn cur_pos_works_in_inherit_from_attr_and_list_positions() {
        let mut vm = Vm::new();
        let src = "builtins.toJSON {\n  a = { inherit (__curPos) file line column; };\n  b = __curPos;\n  c = [ __curPos ];\n  d = let inherit (__curPos) file line column; in { inherit file line column; };\n  e = rec { inherit (__curPos) file line column; };\n}\n";
        let val = vm.eval_str_named("/tmp/zfs-curpos-test.nix", src).unwrap();
        let (json_id, _) = vm.expect_string(val, Span::default(), 0).unwrap();
        let json = vm.interner.resolve(json_id);
        let parsed: serde_json::Value = serde_json::from_str(json).unwrap();
        assert_eq!(parsed["a"]["file"], "/tmp/zfs-curpos-test.nix");
        assert_eq!(parsed["a"]["line"], 2);
        assert_eq!(parsed["a"]["column"], 18);
        assert_eq!(parsed["b"]["file"], "/tmp/zfs-curpos-test.nix");
        assert_eq!(parsed["b"]["line"], 3);
        assert_eq!(parsed["b"]["column"], 7);
        assert_eq!(parsed["c"][0]["file"], "/tmp/zfs-curpos-test.nix");
        assert_eq!(parsed["c"][0]["line"], 4);
        assert_eq!(parsed["c"][0]["column"], 9);
        assert_eq!(parsed["d"]["file"], "/tmp/zfs-curpos-test.nix");
        assert_eq!(parsed["d"]["line"], 5);
        assert_eq!(parsed["e"]["file"], "/tmp/zfs-curpos-test.nix");
        assert_eq!(parsed["e"]["line"], 6);
    }

    #[test]
    fn jit_filter_all_any_and_parallel_json() {
        let mut vm = Vm::new();
        let src = r#"
          let
            xs = builtins.genList (i: i) 64;
            cutoff = 40;
            filtered = builtins.filter (x: x >= cutoff && x != 50) xs;
            allPos = builtins.all (x: x >= 0 && x < 100) xs;
            allSmall = builtins.all (x: x < 30) xs;
            anyHit = builtins.any (x: x == 57) xs;
            anyMiss = builtins.any (x: x == 999) xs;
            mixed = builtins.filter (x: builtins.isInt x && x > 1) (xs ++ [ "str" true ]);
          in builtins.toJSON {
            count = builtins.length filtered;
            first = builtins.head filtered;
            inherit allPos allSmall anyHit anyMiss;
            mixedLen = builtins.length mixed;
            xsSum = builtins.foldl' (a: b: a + b) 0 xs;
          }
        "#;
        let val = vm.eval_str(src).unwrap();
        let (json_id, _) = vm.expect_string(val, Span::default(), 0).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(vm.interner.resolve(json_id)).unwrap();
        assert_eq!(parsed["count"], 23); // 40..63 excluding 50 -> 24 - 1 = 23
        assert_eq!(parsed["first"], 40);
        assert_eq!(parsed["allPos"], true);
        assert_eq!(parsed["allSmall"], false);
        assert_eq!(parsed["anyHit"], true);
        assert_eq!(parsed["anyMiss"], false);
        assert_eq!(parsed["mixedLen"], 62); // 2..63 -> 62
        assert_eq!(parsed["xsSum"], 2016);
    }

    #[test]
    fn drv_modulo_cache_preserves_exact_parent_drv_hash_across_daemon_resets() {
        let dir = std::env::temp_dir().join(format!(
            "jix_drv_mod_cache_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("drvs.nix");
        std::fs::write(
            &file,
            r#"let
              child = derivation { name = "child-dep"; builder = "/bin/sh"; system = "x86_64-linux"; };
              parent = derivation { name = "parent-app"; builder = "/bin/sh"; system = "x86_64-linux"; dep = "${child}"; };
            in { inherit child parent; }"#,
        )
        .unwrap();

        // Reference: fresh single-shot VM
        let mut fresh = Vm::new();
        let ref_expr = format!("(import {}).parent.drvPath", file.display());
        let ref_val = fresh.eval_str(&ref_expr).unwrap();
        let (ref_sid, _) = fresh.expect_string(ref_val, Span::default(), 0).unwrap();
        let ref_drv = fresh.interner.resolve(ref_sid).to_owned();

        // Daemon scenario: Request 1 forces `child`, then resets (clearing pending_drvs) while
        // keeping `import_cache` warm; Request 2 forces `parent` depending on cached `child`.
        let mut daemon = Vm::new();
        let req1 = format!("(import {}).child.drvPath", file.display());
        let _ = daemon.eval_str(&req1).unwrap();
        daemon.reset_for_next_request_keep_mutable(dir.clone());
        assert!(daemon.pending_drvs.is_empty());

        let req2_val = daemon.eval_str(&ref_expr).unwrap();
        let (req2_sid, _) = daemon.expect_string(req2_val, Span::default(), 0).unwrap();
        let req2_drv = daemon.interner.resolve(req2_sid).to_owned();

        assert_eq!(
            req2_drv, ref_drv,
            "parent drvPath MUST match bit-for-bit across daemon resets!"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn filtered_pending_store_path_preserves_filter_across_repath_readdir_and_probes() {
        let dir = std::env::temp_dir().join(format!(
            "jix_filtered_pending_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(".direnv")).unwrap();
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("uv.lock"), "version = 1\n").unwrap();
        std::fs::write(dir.join("pyproject.toml"), "[project]\nname = \"demo\"\n").unwrap();
        std::fs::write(dir.join("README.md"), "# demo\n").unwrap();
        std::fs::write(dir.join("sub/mod.nix"), "42\n").unwrap();
        std::fs::write(dir.join("sub/ignored.txt"), "nope\n").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            "/nonexistent/sandbox-missing/python",
            dir.join(".direnv/python"),
        )
        .unwrap();
        #[cfg(not(unix))]
        std::fs::write(dir.join(".direnv/python"), "ignored").unwrap();

        let expr = format!(
            r#"
            let
              root = {root};
              src1 = builtins.path {{
                path = root;
                name = "source";
                filter = p: _t:
                  let b = builtins.baseNameOf p; in
                  b == "uv.lock" || b == "pyproject.toml" || b == "README.md" || b == "sub" || b == "mod.nix";
              }};
              src2 = builtins.path {{
                path = src1;
                name = "source";
              }};
              src3 = builtins.path {{
                path = src1;
                name = "filtered2";
                filter = p: _t: builtins.baseNameOf p != "README.md";
              }};
              src4 = builtins.filterSource (_p: _t: true) src1;
              srcSub = builtins.path {{
                path = "${{src1}}/sub";
                name = "sub-only";
              }};
            in {{
              inherit src1 src2 src3 src4 srcSub;
              sameRepath = src1 == src2;
              dir1 = builtins.readDir src1;
              dirSub = builtins.readDir "${{src1}}/sub";
              hasLock = builtins.pathExists "${{src1}}/uv.lock";
              hasDirenv = builtins.pathExists "${{src1}}/.direnv";
              hasDirenvPy = builtins.pathExists "${{src1}}/.direnv/python";
              hasIgnored = builtins.pathExists "${{src1}}/sub/ignored.txt";
              importedMod = import "${{src1}}/sub/mod.nix";
              dirSubRepath = builtins.readDir srcSub;
            }}
            "#,
            root = dir.display(),
        );

        let mut vm = Vm::new();
        vm.enable_vfs_tracing();
        let val = vm.eval_str(&expr).unwrap();
        let json_str = vm.format_json(val).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        assert_eq!(
            parsed["sameRepath"], true,
            "re-pathing a filtered pending store path must produce the exact same store path"
        );
        assert_eq!(parsed["hasLock"], true);
        assert_eq!(parsed["hasDirenv"], false);
        assert_eq!(parsed["hasDirenvPy"], false);
        assert_eq!(parsed["hasIgnored"], false);
        assert_eq!(parsed["importedMod"], 42);

        // Filtered-out subpaths must fail with IoError across readFile, readFileType, builtins.path, and import
        let sp1 = parsed["src1"].as_str().unwrap();
        for bad_expr in [
            format!(r#"builtins.readFile "{sp1}/.direnv/python""#),
            format!(r#"builtins.readFileType "{sp1}/.direnv""#),
            format!(r#"builtins.readDir "{sp1}/.direnv""#),
            format!(r#"builtins.path {{ path = "{sp1}/.direnv"; name = "bad"; }}"#),
            format!(r#"import "{sp1}/.direnv""#),
        ] {
            let err = vm
                .eval_str(&bad_expr)
                .expect_err(&format!("expected IoError for `{bad_expr}`"));
            assert!(
                matches!(
                    err,
                    EvalError::Runtime {
                        kind: RuntimeErrorKind::IoError,
                        ..
                    }
                ),
                "expected IoError for `{bad_expr}`, got: {err:?}"
            );
        }

        // `readDir` on the pending filtered store path must ONLY expose allowed entries
        let dir1 = parsed["dir1"].as_object().unwrap();
        assert!(dir1.contains_key("uv.lock"));
        assert!(dir1.contains_key("pyproject.toml"));
        assert!(dir1.contains_key("README.md"));
        assert!(dir1.contains_key("sub"));
        assert!(!dir1.contains_key(".direnv"));

        let dir_sub = parsed["dirSub"].as_object().unwrap();
        assert_eq!(dir_sub.len(), 1);
        assert!(dir_sub.contains_key("mod.nix"));
        assert_eq!(parsed["dirSubRepath"], parsed["dirSub"]);

        // Pending store path entries for src1/src2/src3/src4 must ALL retain allowed_files excluding `.direnv`
        let direnv_host = dir.join(".direnv");
        let direnv_py_host = dir.join(".direnv/python");
        for key in ["src1", "src2", "src3", "src4"] {
            let sp = parsed[key].as_str().unwrap();
            let pending = vm
                .pending_store_paths
                .get(sp)
                .unwrap_or_else(|| panic!("missing pending_store_paths entry for {key} ({sp})"));
            let allowed = pending
                .allowed_files
                .as_ref()
                .unwrap_or_else(|| panic!("{key} must preserve allowed_files"));
            assert!(!allowed.contains(&direnv_host), "{key} leaked .direnv");
            assert!(
                !allowed.contains(&direnv_py_host),
                "{key} leaked .direnv/python"
            );
            assert!(allowed.contains(&dir.join("uv.lock")));
        }

        // src3 additionally excluded README.md
        let sp3 = parsed["src3"].as_str().unwrap();
        let allowed3 = vm.pending_store_paths[sp3].allowed_files.as_ref().unwrap();
        assert!(!allowed3.contains(&dir.join("README.md")));

        // VFS trace must record the hashed local files (`uv.lock`, etc.) for L2 cache / direnv watch_file
        let vfs = vm.take_vfs_trace().unwrap();
        assert!(
            vfs.file_hashes
                .contains_key(&dir.join("uv.lock").to_string_lossy().into_owned()),
            "filtered builtins.path must record local regular files in vfs_trace"
        );
        assert!(
            !vfs.file_hashes
                .contains_key(&direnv_py_host.to_string_lossy().into_owned()),
            "filtered-out files must not be recorded in vfs_trace"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lazy_deferred_chunk_compilation_preserves_closures_and_with() {
        // Build a >128-entry static non-rec attrset so deferred compilation activates.
        let mut entries = String::new();
        for i in 0..150 {
            if i == 10 {
                entries.push_str("  k10 = x: x + base + bonus;\n");
            } else if i == 140 {
                entries.push_str("  k140 = let f = a: b: a * b + base; in f 3 7;\n");
            } else {
                entries.push_str(&format!("  k{i} = {i} + base;\n"));
            }
        }
        let expr = format!(
            "let base = 100; in with {{ bonus = 5; }}; let big = {{\n{entries}}}; in [ (big.k10 2) big.k140 big.k0 ]"
        );
        let mut vm = Vm::new();
        let val = vm.eval_str(&expr).unwrap();
        let formatted = vm.format_value(val, true).unwrap();
        assert_eq!(formatted, "[ 107 121 100 ]");
        // Most of the 150 entries were never forced, so deferred chunks must remain uncompiled.
        assert!(
            vm.deferred_chunks.len() >= 140,
            "expected >=140 untouched entries to stay deferred, got {}",
            vm.deferred_chunks.len()
        );
    }

    #[test]
    fn tail_call2_runs_constant_space_and_frees_fused_upvalues() {
        let mut vm = Vm::new();
        // Force `acc` at each step (`acc >= 0`) so we test O(1) TailCall2 stack usage
        // rather than building a 20,000-deep lazy `(0 + 1) + 1 + ...` thunk chain.
        let expr = r#"
            let
              go = acc: n: if n == 0 then acc else if acc >= 0 then go (acc + 1) (n - 1) else 0;
            in
              go 0 20000
        "#;
        let val = vm.eval_str(expr).unwrap();
        assert_eq!(vm.format_value(val, true).unwrap(), "20000");
        assert!(
            vm.fused_upvalues.is_empty(),
            "fused_upvalues leaked after TailCall2: {}",
            vm.fused_upvalues.len()
        );
    }

    #[test]
    fn inline_select_thunk_handles_inherit_and_missing_attr() {
        assert_eq!(
            eval_fmt("let s = { a = 10; b = 32; }; in let inherit (s) a b; in a + b"),
            "42"
        );
        assert_eq!(
            eval_fmt("let s = { a = 1; b = 2; }; in { inherit (s) a b; }.b"),
            "2"
        );
        assert_eq!(
            eval_fmt("let s = { a = 1; c = throw \"unused\"; }; in let inherit (s) a c; in a"),
            "1"
        );
        let mut vm = Vm::new();
        let err = vm
            .eval_str("let s = { a = 1; }; in let inherit (s) missing; in missing")
            .unwrap_err();
        assert!(
            matches!(
                err,
                EvalError::Runtime {
                    kind: RuntimeErrorKind::MissingAttribute,
                    ..
                }
            ),
            "expected MissingAttribute, got {err:?}"
        );
    }

    #[test]
    fn record_drvs_false_matches_drv_path_without_retaining_aterm() {
        let expr = r#"
            let
              d1 = derivation { name = "dep"; system = "x86_64-linux"; builder = "/bin/sh"; args = [ "-c" "echo dep > $out" ]; };
              d2 = derivation { name = "top"; system = "x86_64-linux"; builder = "/bin/sh"; args = [ "-c" "echo ${d1} > $out" ]; };
            in
              [ d2.drvPath d2.outPath ]
        "#;
        let mut vm_rec = Vm::new();
        let v1 = vm_rec.eval_str(expr).unwrap();
        let s1 = vm_rec.format_value(v1, true).unwrap();
        assert_eq!(vm_rec.pending_drvs.len(), 2);

        let mut vm_norec = Vm::new();
        vm_norec.record_drvs = false;
        let v2 = vm_norec.eval_str(expr).unwrap();
        let s2 = vm_norec.format_value(v2, true).unwrap();
        assert_eq!(s1, s2);
        assert!(vm_norec.pending_drvs.is_empty());
    }
}
