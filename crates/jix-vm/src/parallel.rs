use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::Duration;

use jix_arena::{ArenaSlice, BumpArena, FxBuildHasher, FxHashMap, FxHashSet, Interner, StringId};
use jix_ir::{
    AttrKeyStep, CaptureSource, Chunk, ChunkId, CompilerScratch, Constant, DeferredChunkDesc,
    DynAttrEntry, FormalDefault, Op, ParamSpec, compile_deferred_expr_into, compile_flat_into_opts,
    decode_program_into,
};
use jix_syntax::{Ast, Span, parse, parse_lazy, parse_slice};
use jix_value::{
    AttrEntry, AttrSetId, ClosureId, ContextElement, FrozenHeap, SpeculativeWaitOutcome,
    StringContextTable, ThunkClaim, ThunkId, ThunkWaitGraph, Value, ValueTag, WorkerHeap,
};
use rayon::prelude::*;
use regex::Regex;

use crate::builtins::{
    BuiltinId, compare_versions, compute_placeholder, make_store_path, md5_hex, parse_drv_name,
    sha1_hex, sha256_hex, sha512_hex, split_version,
};
use crate::daemon::{PendingDrv, PendingStorePath, PendingTextFile};
use crate::exec_builtin::{
    DrvStr, build_aterm_with_tail_offset, hash_aterm_prefix_and_tail_sha256, hash_aterm_sha256,
    write_aterm_tail,
};
use crate::source::{SourceId, SourceMap, compute_ascii_line_starts, line_col_from_starts};
use crate::vm::{
    AttrSetOrigin, ChunkIdiom, KeySliceEntry, PrecompiledFile, VirtualStoreMount, Vm,
    WellKnownSyms, builtin_from_u16_fast, is_clean_abs_path, is_immutable_store_path,
    normalize_path_str, read_dir_entries_filtered, relocate_precompiled_ops,
};

/// Dedicated bounded Rayon thread pool for `jix-vm` evaluation, precompilation, and store
/// directory prefetching. Caps default worker count to `min(available_parallelism, 8)` so
/// high-core-count machines (e.g. 48-thread Threadripper) do not spawn 40 idle OS threads and
/// burn kernel `futex` time waking/parking unused workers.
pub(crate) fn eval_pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let requested = std::env::var("JIX_THREADS")
            .ok()
            .or_else(|| std::env::var("RAYON_NUM_THREADS").ok())
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1);
        let num_threads = requested.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(8)
        });
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .stack_size(16 * 1024 * 1024)
            .thread_name(|i| format!("jix-eval-{i}"))
            .build()
            .expect("failed to build jix eval thread pool")
    })
}

enum ParResolvedStorePath {
    Direct(PathBuf),
    VirtualMount(PathBuf),
    Pending {
        host_path: PathBuf,
        allowed: Option<BTreeSet<PathBuf>>,
    },
    FilteredOut,
}

#[derive(Clone, Copy)]
enum ParUpvalues {
    None,
    Closure(ClosureId),
    Thunk(ThunkId),
    Fused {
        outer_cid: ClosureId,
        uv_base: u32,
        uv_len: u16,
    },
}

/// How each top-level work item should be forced by `parallel_force_values`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ParWorkMode {
    /// Force each `Value` to WHNF only (e.g. `zipAttrsWith`, `concatLists`, `listToAttrs`).
    Whnf,
    /// Recursively force lists, plain attrsets, and `outPath`/`__toString` coercions
    /// matching `value_to_json` strictness (accelerates `buildEnv` `pkgs = toJSON` & `options.json`).
    JsonDeep,
    /// Force package list entries and their `drvPath`/`outPath` derivation thunks
    /// matching `devenv::collect_drvs_from_value` strictness.
    DrvExtract,
    /// Force values and nested lists/`outPath`/`__toString`/paths matching
    /// `coerce_to_string_opts` strictness (accelerates `derivationStrict` `buildInputs`,
    /// `nativeBuildInputs`, `args`, and heavy env attrs).
    CoerceStr {
        coerce_more: bool,
        copy_to_store: bool,
    },
}

const SUB_CHUNK_SENTINEL: ChunkId = 0x4000_0000;

/// A `.nix` file compiled in parallel on a `ParWorker`, holding global `ChunkId`s and
/// `SourceId`s ready to be appended directly into `Vm` without rewriting after join.
pub(crate) struct ParCompiledBlock {
    pub base_chunk_id: ChunkId,
    pub source_id: SourceId,
    pub canon_path: PathBuf,
    pub canon_str: String,
    pub text: String,
    pub source_len: usize,
    pub line_starts: Option<Box<[u32]>>,
    pub ast: Option<Arc<Ast>>,
    pub chunks: Vec<Chunk>,
    pub code: Vec<Op>,
    pub spans: Vec<Span>,
    pub code_ranges: Vec<(u32, u32)>,
    pub regs_source: Vec<(u16, SourceId)>,
    pub root_chunk: ChunkId,
    pub from_l15: bool,
    pub had_deferred: bool,
}

/// A deferred chunk compiled in parallel on a `ParWorker`.
/// `chunks[0]` installs into `target_chunk_id`; `chunks[1..]` append contiguously at `base_sub_chunk_id`.
pub(crate) struct ParDeferredBlock {
    pub target_chunk_id: ChunkId,
    pub base_sub_chunk_id: ChunkId,
    pub chunks: Vec<Chunk>,
    pub code: Vec<Op>,
    pub spans: Vec<Span>,
    pub code_ranges: Vec<(u32, u32)>,
    pub regs_source: Vec<(u16, SourceId)>,
}

pub(crate) enum ParPublishEntry {
    Module(ParCompiledBlock),
    Deferred(ParDeferredBlock),
}

enum ParPublishEntryArc {
    Module(Arc<ParCompiledBlock>),
    Deferred(Arc<ParDeferredBlock>),
}

#[derive(Clone)]
enum ParChunkSpan {
    Module(Arc<ParCompiledBlock>),
    DeferredSub(Arc<ParDeferredBlock>),
}

impl ParChunkSpan {
    #[inline]
    fn base_chunk_id(&self) -> ChunkId {
        match self {
            ParChunkSpan::Module(b) => b.base_chunk_id,
            ParChunkSpan::DeferredSub(b) => b.base_sub_chunk_id,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            ParChunkSpan::Module(b) => b.chunks.len(),
            ParChunkSpan::DeferredSub(b) => b.chunks.len().saturating_sub(1),
        }
    }
}

#[derive(Clone)]
enum ParChunkRef {
    Base(ChunkId),
    Module {
        blk: Arc<ParCompiledBlock>,
        idx: usize,
    },
    DeferredRoot(Arc<ParDeferredBlock>),
    DeferredSub {
        blk: Arc<ParDeferredBlock>,
        idx: usize,
    },
}

impl ParChunkRef {
    #[inline]
    fn is_base(&self) -> bool {
        matches!(self, ParChunkRef::Base(_))
    }

    #[inline]
    fn chunk<'b>(&'b self, ctx: ParContext<'b>) -> &'b Chunk {
        match self {
            ParChunkRef::Base(id) => &ctx.chunks[*id as usize],
            ParChunkRef::Module { blk, idx } => &blk.chunks[*idx],
            ParChunkRef::DeferredRoot(blk) => &blk.chunks[0],
            ParChunkRef::DeferredSub { blk, idx } => &blk.chunks[*idx],
        }
    }

    #[inline]
    fn op(&self, ctx: &ParContext<'_>, pc: usize) -> Op {
        match self {
            ParChunkRef::Base(_) => ctx.code_pool[pc],
            ParChunkRef::Module { blk, .. } => blk.code[pc],
            ParChunkRef::DeferredRoot(blk) | ParChunkRef::DeferredSub { blk, .. } => blk.code[pc],
        }
    }

    #[inline]
    fn code_range_regs_source(&self, ctx: &ParContext<'_>) -> (u32, u32, u16, SourceId) {
        match self {
            ParChunkRef::Base(id) => {
                let (s, e) = ctx.chunk_code_range[*id as usize];
                let (nr, sid) = ctx.chunk_regs_source[*id as usize];
                (s, e, nr, sid)
            }
            ParChunkRef::Module { blk, idx } => {
                let (s, e) = blk.code_ranges[*idx];
                let (nr, sid) = blk.regs_source[*idx];
                (s, e, nr, sid)
            }
            ParChunkRef::DeferredRoot(blk) => {
                let (s, e) = blk.code_ranges[0];
                let (nr, sid) = blk.regs_source[0];
                (s, e, nr, sid)
            }
            ParChunkRef::DeferredSub { blk, idx } => {
                let (s, e) = blk.code_ranges[*idx];
                let (nr, sid) = blk.regs_source[*idx];
                (s, e, nr, sid)
            }
        }
    }
}

pub(crate) enum ParImportSlot {
    InProgress,
    Done(Value),
}

enum ParDeferredSlot {
    Pending(DeferredChunkDesc),
    InProgress,
    Done(Arc<ParDeferredBlock>),
}

pub(crate) struct ParPublishState {
    pub next_chunk_id: ChunkId,
    pub next_source_id: SourceId,
    entries: Vec<ParPublishEntryArc>,
    source_blocks: Vec<Arc<ParCompiledBlock>>,
    chunk_spans: Vec<ParChunkSpan>,
}

type ParReadDirEntry = (bool, Vec<(StringId, StringId)>);
type ParNarPathMap = FxHashMap<(PathBuf, Option<String>), (String, PendingStorePath)>;
type ListToAttrsOriginMap = FxHashMap<AttrSetId, Arc<[(StringId, AttrSetId)]>>;
type ListToAttrsOriginList = Vec<(AttrSetId, Box<[(StringId, AttrSetId)]>)>;

/// Shared concurrent state owned by a single `parallel_force_values` batch and
/// drained cleanly back into `Vm` once all workers join.
pub(crate) struct ParSharedState {
    pub contexts: RwLock<StringContextTable>,
    pub precompiled_files: Mutex<FxHashMap<PathBuf, PrecompiledFile>>,
    pub publish: Mutex<ParPublishState>,
    pub source_count: AtomicUsize,
    pub span_count: AtomicUsize,
    deferred_pending: Mutex<FxHashMap<ChunkId, ParDeferredSlot>>,
    deferred_cv: Condvar,
    compiled_deferred: RwLock<FxHashMap<ChunkId, Arc<ParDeferredBlock>>>,
    wait_graph: ThunkWaitGraph,
    pub import_slots: Mutex<FxHashMap<PathBuf, ParImportSlot>>,
    pub new_readdirs: RwLock<FxHashMap<PathBuf, ParReadDirEntry>>,
    pub new_store_exists: RwLock<FxHashMap<PathBuf, bool>>,
    pub new_drv_modulos: RwLock<FxHashMap<String, String>>,
    pub new_nar_paths: Mutex<ParNarPathMap>,
    pub new_pending_store_paths: RwLock<FxHashMap<String, PendingStorePath>>,
    pub new_flake_nodes: Mutex<Vec<(usize, String, Value)>>,
    worker_origins: RwLock<FxHashMap<AttrSetId, AttrSetOrigin>>,
    worker_list_to_attrs_origins: RwLock<ListToAttrsOriginMap>,
    any_attr_pos_queried: AtomicBool,
    arena_pool: Mutex<Vec<BumpArena>>,
    next_tid: AtomicU64,
    active_workers: AtomicUsize,
    nested_outputs: Mutex<Vec<WorkerOutput>>,
}

impl ParSharedState {
    pub fn new(
        contexts: StringContextTable,
        precompiled_files: FxHashMap<PathBuf, PrecompiledFile>,
        deferred_chunks: FxHashMap<ChunkId, DeferredChunkDesc>,
        next_chunk_id: ChunkId,
        next_source_id: SourceId,
    ) -> Self {
        let mut pending = FxHashMap::with_capacity_and_hasher(deferred_chunks.len(), FxBuildHasher);
        for (cid, desc) in deferred_chunks {
            pending.insert(cid, ParDeferredSlot::Pending(desc));
        }
        Self {
            contexts: RwLock::new(contexts),
            precompiled_files: Mutex::new(precompiled_files),
            publish: Mutex::new(ParPublishState {
                next_chunk_id,
                next_source_id,
                entries: Vec::new(),
                source_blocks: Vec::new(),
                chunk_spans: Vec::new(),
            }),
            source_count: AtomicUsize::new(0),
            span_count: AtomicUsize::new(0),
            deferred_pending: Mutex::new(pending),
            deferred_cv: Condvar::new(),
            compiled_deferred: RwLock::new(FxHashMap::default()),
            wait_graph: ThunkWaitGraph::new(),
            import_slots: Mutex::new(FxHashMap::default()),
            new_readdirs: RwLock::new(FxHashMap::default()),
            new_store_exists: RwLock::new(FxHashMap::default()),
            new_drv_modulos: RwLock::new(FxHashMap::default()),
            new_nar_paths: Mutex::new(FxHashMap::default()),
            new_pending_store_paths: RwLock::new(FxHashMap::default()),
            new_flake_nodes: Mutex::new(Vec::new()),
            worker_origins: RwLock::new(FxHashMap::default()),
            worker_list_to_attrs_origins: RwLock::new(FxHashMap::default()),
            any_attr_pos_queried: AtomicBool::new(false),
            arena_pool: Mutex::new(Vec::new()),
            next_tid: AtomicU64::new(2),
            active_workers: AtomicUsize::new(0),
            nested_outputs: Mutex::new(Vec::new()),
        }
    }
}

/// Output of a speculative parallel evaluation batch: restored shared tables, newly compiled
/// modules and deferred chunks, derivation/text/NAR registrations, worker `BumpArena`s, and origins.
pub(crate) struct ParBatchOutput {
    pub contexts: StringContextTable,
    pub remaining_precompiled: FxHashMap<PathBuf, PrecompiledFile>,
    pub remaining_deferred: FxHashMap<ChunkId, DeferredChunkDesc>,
    pub published_entries: Vec<ParPublishEntry>,
    pub raw_imports: Vec<(PathBuf, PathBuf, Value)>,
    pub new_readdirs: FxHashMap<PathBuf, (bool, Vec<(StringId, StringId)>)>,
    pub l15_rd_hits: usize,
    pub new_store_exists: FxHashMap<PathBuf, bool>,
    pub new_drv_modulos: FxHashMap<String, String>,
    pub pending_drvs: Vec<PendingDrv>,
    pub pending_text_files: Vec<PendingTextFile>,
    pub new_nar_paths: FxHashMap<(PathBuf, Option<String>), (String, PendingStorePath)>,
    pub new_pending_store_paths: FxHashMap<String, PendingStorePath>,
    pub new_flake_nodes: Vec<(usize, String, Value)>,
    pub traced_store_files: Vec<PathBuf>,
    pub traced_local_files: Vec<PathBuf>,
    pub traced_store_dirs: Vec<PathBuf>,
    pub traced_local_dirs: Vec<PathBuf>,
    pub arenas: Vec<BumpArena>,
    pub origins: Vec<(AttrSetId, AttrSetOrigin)>,
    pub list_to_attrs_origins: ListToAttrsOriginList,
}

struct WorkerOutput {
    arena: Option<BumpArena>,
    origins: Vec<(AttrSetId, AttrSetOrigin)>,
    list_to_attrs_origins: ListToAttrsOriginList,
    raw_imports: Vec<(PathBuf, PathBuf, Value)>,
    pending_drvs: Vec<PendingDrv>,
    pending_text_files: Vec<PendingTextFile>,
    traced_store_files: Vec<PathBuf>,
    traced_local_files: Vec<PathBuf>,
    traced_store_dirs: Vec<PathBuf>,
    traced_local_dirs: Vec<PathBuf>,
    l15_rd_hits: usize,
    retry_indices: Vec<usize>,
    ok_count: usize,
    bails: FxHashMap<String, usize>,
}

/// Shared read-only VM context passed to all `rayon` worker threads.
#[derive(Clone, Copy)]
pub(crate) struct ParContext<'a> {
    pub frozen: FrozenHeap<'a>,
    pub interner: &'a Interner,
    pub chunks: &'a [Chunk],
    pub code_pool: &'a [Op],
    pub chunk_code_range: &'a [(u32, u32)],
    pub chunk_regs_source: &'a [(u16, SourceId)],
    pub chunk_curried2: &'a [Option<crate::vm::Curried2Plan>],
    pub chunk_idioms: &'a [ChunkIdiom],
    pub key_slice_cache: &'a [KeySliceEntry],
    pub chunk_const_base: &'a [usize],
    pub sources: &'a SourceMap,
    pub base_chunks_len: ChunkId,
    pub base_sources_len: SourceId,
    pub globals: &'a FxHashMap<StringId, Value>,
    pub base_globals: &'a FxHashSet<StringId>,
    pub raw_import_cache: &'a FxHashMap<PathBuf, Value>,
    pub import_cache: &'a FxHashMap<PathBuf, Value>,
    pub readdir_cache: &'a FxHashMap<PathBuf, Vec<(StringId, StringId)>>,
    pub store_exists_cache: &'a FxHashMap<PathBuf, bool>,
    pub drv_modulo_cache: &'a FxHashMap<String, String>,
    pub pending_drvs: &'a FxHashMap<String, PendingDrv>,
    pub nar_path_cache: &'a FxHashMap<(PathBuf, Option<String>), String>,
    pub virtual_store_mounts: &'a FxHashMap<String, VirtualStoreMount>,
    pub pending_store_paths: &'a FxHashMap<String, PendingStorePath>,
    pub regex_cache: &'a FxHashMap<(StringId, bool), Arc<Regex>>,
    pub attrset_origins: &'a [AttrSetOrigin],
    pub list_to_attrs_origins: &'a [Box<[(StringId, AttrSetId)]>],
    pub scoped_chunks: &'a FxHashSet<ChunkId>,
    pub base_dir: &'a Path,
    pub nix_path: &'a [(String, PathBuf)],
    pub flake_locks: &'a [crate::flake::FlakeLockState],
    pub pure_mode: bool,
    pub allowed_pure_roots: &'a [PathBuf],
    pub syms: WellKnownSyms,
    pub empty_list: Value,
    pub empty_attrset: Value,
    pub call1_thunk_chunk: ChunkId,
    pub call2_thunk_chunk: ChunkId,
    pub select_attr_thunk_chunk: ChunkId,
    pub record_drvs: bool,
    pub l15_reader: Option<&'a jix_cache::L15Reader>,
    #[cfg(feature = "jit")]
    pub jit: Option<&'a jix_jit::JitEngine>,
    #[cfg(feature = "jit")]
    pub val_jit: Option<&'a jix_jit::ValueJitEngine>,
}

fn relocate_deferred_sub_ops(code: &mut [Op], sentinel: ChunkId, base_sub_chunk_id: ChunkId) {
    for op in code {
        match op {
            Op::MakeThunk { chunk, .. }
            | Op::InitThunk { chunk, .. }
            | Op::MakeClosure { chunk, .. }
            | Op::MakeThunkCaptures { chunk, .. }
            | Op::InitThunkCaptures { chunk, .. }
            | Op::MakeClosureCaptures { chunk, .. }
            | Op::MakeThunk12 { chunk, .. }
            | Op::InitThunk12 { chunk, .. }
            | Op::MakeClosure12 { chunk, .. }
                if *chunk >= sentinel =>
            {
                *chunk = (*chunk - sentinel) + base_sub_chunk_id;
            }
            _ => {}
        }
    }
}

/// Speculatively evaluate a batch of independent Nix values/thunks in parallel across `rayon`
/// workers using our formally verified single-word `AtomicU64` thunk state machine
/// (`tla/ThunkForce.tla`), deadlock-free `ThunkWaitGraph` waiting, thread-local `WorkerHeap`
/// `BumpArena`s, parallel `import` & deferred-chunk compilation, and parallel `derivationStrict`.
pub(crate) fn parallel_force_values(
    ctx: ParContext<'_>,
    shared: ParSharedState,
    mut reusable_arenas: Vec<BumpArena>,
    vals: &[Value],
    mode: ParWorkMode,
) -> ParBatchOutput {
    let pool = eval_pool();
    let max_threads =
        pool.current_num_threads()
            .min(if !matches!(mode, ParWorkMode::Whnf) && vals.len() >= 64 {
                12
            } else {
                8
            });
    if vals.len() < 2 || max_threads < 2 {
        let mut remaining_deferred = FxHashMap::default();
        for (cid, slot) in shared.deferred_pending.into_inner().unwrap() {
            if let ParDeferredSlot::Pending(desc) = slot {
                remaining_deferred.insert(cid, desc);
            }
        }
        return ParBatchOutput {
            contexts: shared.contexts.into_inner().unwrap(),
            remaining_precompiled: shared.precompiled_files.into_inner().unwrap(),
            remaining_deferred,
            published_entries: Vec::new(),
            raw_imports: Vec::new(),
            new_readdirs: FxHashMap::default(),
            l15_rd_hits: 0,
            new_store_exists: FxHashMap::default(),
            new_drv_modulos: FxHashMap::default(),
            pending_drvs: Vec::new(),
            pending_text_files: Vec::new(),
            new_nar_paths: FxHashMap::default(),
            new_pending_store_paths: FxHashMap::default(),
            new_flake_nodes: Vec::new(),
            traced_store_files: Vec::new(),
            traced_local_files: Vec::new(),
            traced_store_dirs: Vec::new(),
            traced_local_dirs: Vec::new(),
            arenas: reusable_arenas,
            origins: Vec::new(),
            list_to_attrs_origins: Vec::new(),
        };
    }
    static PAR_DEBUG: OnceLock<bool> = OnceLock::new();
    let debug = *PAR_DEBUG.get_or_init(|| std::env::var_os("JIX_PAR_DEBUG").is_some());
    let t0 = debug.then(std::time::Instant::now);
    let num_workers = (vals.len() / 2).clamp(2, max_threads);
    let succeeded = AtomicUsize::new(0);
    let bailed = AtomicUsize::new(0);
    {
        let mut pool = shared.arena_pool.lock().unwrap();
        pool.append(&mut reusable_arenas);
    }
    let shared_ref = &shared;

    let run_pass = |indices: &[usize], allow_retry: bool| -> Vec<WorkerOutput> {
        let n_items = indices.len();
        let workers = if matches!(mode, ParWorkMode::Whnf) {
            (n_items / 2).clamp(1, max_threads)
        } else {
            n_items.clamp(1, max_threads)
        };
        let next_pos = AtomicUsize::new(0);
        pool.install(|| {
            (0..workers)
                .into_par_iter()
                .map(|_| {
                    shared_ref
                        .active_workers
                        .fetch_add(1, AtomicOrdering::Relaxed);
                    let tid = shared_ref.next_tid.fetch_add(1, AtomicOrdering::Relaxed);
                    let arena_opt = shared_ref.arena_pool.lock().unwrap().pop();
                    let mut worker =
                        ParWorker::new(ctx, shared_ref, tid, [1, 0, 0, 0], 1, 0, arena_opt, debug);
                    let mut ok = 0usize;
                    let mut fail = 0usize;
                    let mut retry_indices = Vec::new();
                    let mut bails: FxHashMap<String, usize> = FxHashMap::default();
                    loop {
                        let pos = next_pos.fetch_add(1, AtomicOrdering::Relaxed);
                        if pos >= n_items {
                            break;
                        }
                        let idx = indices[pos];
                        worker.bailed_on_contention = false;
                        if debug {
                            worker.last_bail.clear();
                        }
                        let item_ok = match mode {
                            ParWorkMode::Whnf => match vals[idx].as_thunk() {
                                Some(tid) => worker.eval_thunk(tid).is_some(),
                                None => true,
                            },
                            ParWorkMode::JsonDeep => worker.force_json_deep(vals[idx], 0),
                            ParWorkMode::DrvExtract => worker.force_drv_extract(vals[idx], 0),
                            ParWorkMode::CoerceStr {
                                coerce_more,
                                copy_to_store,
                            } => worker.force_coerce_str(vals[idx], coerce_more, copy_to_store, 0),
                        };
                        if item_ok {
                            ok += 1;
                        } else if allow_retry && worker.bailed_on_contention {
                            retry_indices.push(idx);
                        } else {
                            fail += 1;
                            if debug {
                                let key = if worker.last_bail.is_empty() {
                                    "other".to_owned()
                                } else {
                                    worker.last_bail.clone()
                                };
                                *bails.entry(key).or_insert(0) += 1;
                            }
                        }
                    }
                    if debug {
                        succeeded.fetch_add(ok, AtomicOrdering::Relaxed);
                        bailed.fetch_add(fail, AtomicOrdering::Relaxed);
                    }
                    shared_ref
                        .active_workers
                        .fetch_sub(1, AtomicOrdering::Relaxed);
                    worker.finish(bails, retry_indices, ok)
                })
                .collect()
        })
    };

    let all_indices: Vec<usize> = (0..vals.len()).collect();
    let pass1_results = run_pass(&all_indices, true);

    let mut origins = Vec::new();
    let mut list_to_attrs_origins = Vec::new();
    let mut raw_imports = Vec::new();
    let mut pending_drvs = Vec::new();
    let mut pending_text_files = Vec::new();
    let mut traced_store_files = Vec::new();
    let mut traced_local_files = Vec::new();
    let mut traced_store_dirs = Vec::new();
    let mut traced_local_dirs = Vec::new();
    let mut l15_rd_hits = 0usize;
    let mut merged_bails: FxHashMap<String, usize> = FxHashMap::default();
    let mut retry_indices = Vec::new();
    let mut pass1_ok = 0usize;

    let mut absorb_results = |results: Vec<WorkerOutput>,
                              return_to_pool: bool,
                              extra_arenas: &mut Vec<BumpArena>,
                              retries_out: Option<&mut Vec<usize>>,
                              ok_out: Option<&mut usize>| {
        let mut retries_opt = retries_out;
        let mut ok_opt = ok_out;
        let mut pool = if return_to_pool {
            Some(shared_ref.arena_pool.lock().unwrap())
        } else {
            None
        };
        for mut r in results {
            if let Some(a) = r.arena {
                if let Some(ref mut p) = pool {
                    p.push(a);
                } else {
                    extra_arenas.push(a);
                }
            }
            if let Some(ref mut ro) = retries_opt {
                ro.append(&mut r.retry_indices);
            }
            if let Some(ref mut oo) = ok_opt {
                **oo += r.ok_count;
            }
            origins.append(&mut r.origins);
            list_to_attrs_origins.append(&mut r.list_to_attrs_origins);
            raw_imports.append(&mut r.raw_imports);
            pending_drvs.append(&mut r.pending_drvs);
            pending_text_files.append(&mut r.pending_text_files);
            traced_store_files.append(&mut r.traced_store_files);
            traced_local_files.append(&mut r.traced_local_files);
            traced_store_dirs.append(&mut r.traced_store_dirs);
            traced_local_dirs.append(&mut r.traced_local_dirs);
            l15_rd_hits += r.l15_rd_hits;
            if debug {
                for (k, v) in r.bails {
                    *merged_bails.entry(k).or_insert(0) += v;
                }
            }
        }
    };

    let mut extra_arenas = Vec::new();
    // Return Pass 1 arenas directly into `shared.arena_pool` so Pass 2 reuses the SAME arenas
    // (keeps Pass 1 pointers live AND avoids allocating any extra BumpArenas!).
    absorb_results(
        pass1_results,
        true,
        &mut extra_arenas,
        Some(&mut retry_indices),
        Some(&mut pass1_ok),
    );

    // Pass 2: retry items that hit a slow contended thunk/import in Pass 1 (now `AlreadyEvaluated`!).
    if pass1_ok > 0 && retry_indices.len() >= 2 {
        let pass2_results = run_pass(&retry_indices, false);
        absorb_results(pass2_results, false, &mut extra_arenas, None, None);
    }

    // Drain any nested work-stealing child outputs & arenas before unwrapping shared state!
    let nested_outs = std::mem::take(&mut *shared_ref.nested_outputs.lock().unwrap());
    absorb_results(nested_outs, false, &mut extra_arenas, None, None);
    drop(absorb_results);

    if !(pass1_ok > 0 && retry_indices.len() >= 2) && !retry_indices.is_empty() && debug {
        let n = retry_indices.len();
        bailed.fetch_add(n, AtomicOrdering::Relaxed);
        *merged_bails
            .entry("contended_timeout".to_owned())
            .or_insert(0) += n;
    }
    let mut arenas = shared.arena_pool.into_inner().unwrap();
    arenas.append(&mut extra_arenas);

    // Drop all auxiliary `Arc` caches BEFORE unwrapping `publish.entries` so every
    // `ParCompiledBlock` and `ParDeferredBlock` has strong count == 1.
    drop(shared.compiled_deferred.into_inner().unwrap());
    let mut remaining_deferred = FxHashMap::default();
    for (cid, slot) in shared.deferred_pending.into_inner().unwrap() {
        if let ParDeferredSlot::Pending(desc) = slot {
            remaining_deferred.insert(cid, desc);
        }
    }
    let publish_state = shared.publish.into_inner().unwrap();
    drop(publish_state.source_blocks);
    drop(publish_state.chunk_spans);
    let mut num_imports = 0usize;
    let mut num_deferred = 0usize;
    let published_entries: Vec<ParPublishEntry> = publish_state
        .entries
        .into_iter()
        .map(|entry| match entry {
            ParPublishEntryArc::Module(arc) => {
                num_imports += 1;
                ParPublishEntry::Module(
                    Arc::try_unwrap(arc)
                        .unwrap_or_else(|_| panic!("all ParWorkers dropped before unwrap module")),
                )
            }
            ParPublishEntryArc::Deferred(arc) => {
                num_deferred += 1;
                ParPublishEntry::Deferred(
                    Arc::try_unwrap(arc).unwrap_or_else(|_| {
                        panic!("all ParWorkers dropped before unwrap deferred")
                    }),
                )
            }
        })
        .collect();
    let new_readdirs = shared.new_readdirs.into_inner().unwrap();
    let new_store_exists = shared.new_store_exists.into_inner().unwrap();
    let new_drv_modulos = shared.new_drv_modulos.into_inner().unwrap();
    let new_nar_paths = shared.new_nar_paths.into_inner().unwrap();
    let new_pending_store_paths = shared.new_pending_store_paths.into_inner().unwrap();
    let new_flake_nodes = shared.new_flake_nodes.into_inner().unwrap();
    let contexts = shared.contexts.into_inner().unwrap();
    let remaining_precompiled = shared.precompiled_files.into_inner().unwrap();

    if let Some(start) = t0 {
        static TOTAL_BATCHES: AtomicUsize = AtomicUsize::new(0);
        static TOTAL_NS: AtomicU64 = AtomicU64::new(0);
        static TOTAL_OK: AtomicUsize = AtomicUsize::new(0);
        static TOTAL_FAIL: AtomicUsize = AtomicUsize::new(0);
        let ns = start.elapsed().as_nanos() as u64;
        let b = TOTAL_BATCHES.fetch_add(1, AtomicOrdering::Relaxed) + 1;
        let tns = TOTAL_NS.fetch_add(ns, AtomicOrdering::Relaxed) + ns;
        let tok = TOTAL_OK.fetch_add(
            succeeded.load(AtomicOrdering::Relaxed),
            AtomicOrdering::Relaxed,
        ) + succeeded.load(AtomicOrdering::Relaxed);
        let tfail = TOTAL_FAIL.fetch_add(
            bailed.load(AtomicOrdering::Relaxed),
            AtomicOrdering::Relaxed,
        ) + bailed.load(AtomicOrdering::Relaxed);
        if b <= 30 || b.is_multiple_of(100) || ns > 5_000_000 {
            let mut top: Vec<(String, usize)> = merged_bails.into_iter().collect();
            top.sort_by_key(|a| std::cmp::Reverse(a.1));
            top.truncate(4);
            eprintln!(
                "[PAR] batch#{b} ({mode:?}): n={} w={num_workers} ok={} fail={} imports={num_imports} def={num_deferred} drvs={} {:.2}ms bails={top:?} (cum: ok={tok} fail={tfail} {:.2}ms)",
                vals.len(),
                succeeded.load(AtomicOrdering::Relaxed),
                bailed.load(AtomicOrdering::Relaxed),
                new_drv_modulos.len(),
                ns as f64 / 1e6,
                tns as f64 / 1e6,
            );
        }
    }
    ParBatchOutput {
        contexts,
        remaining_precompiled,
        remaining_deferred,
        published_entries,
        raw_imports,
        new_readdirs,
        l15_rd_hits,
        new_store_exists,
        new_drv_modulos,
        pending_drvs,
        pending_text_files,
        new_nar_paths,
        new_pending_store_paths,
        new_flake_nodes,
        traced_store_files,
        traced_local_files,
        traced_store_dirs,
        traced_local_dirs,
        arenas,
        origins,
        list_to_attrs_origins,
    }
}

#[inline]
fn is_valid_whnf(v: Value) -> bool {
    !v.is_thunk()
}

struct ParWorker<'a> {
    ctx: ParContext<'a>,
    shared: &'a ParSharedState,
    heap: WorkerHeap<'a>,
    worker_tid: u64,
    ancestor_tids: [u64; 4],
    ancestor_len: u8,
    par_nest_depth: u8,
    reused_arena: bool,
    published_any: bool,
    reg_stack: Vec<Value>,
    reg_top: usize,
    fused_uv_stack: Vec<Value>,
    with_stack: Vec<Value>,
    with_base: usize,
    with_slice_cache: Option<ArenaSlice<Value>>,
    str_scratch: String,
    aterm_tail_scratch: String,
    compiler_scratch: CompilerScratch,
    local_source_blocks: Vec<Arc<ParCompiledBlock>>,
    local_chunk_spans: Vec<ParChunkSpan>,
    local_deferred: FxHashMap<ChunkId, Arc<ParDeferredBlock>>,
    local_regex_cache: FxHashMap<(StringId, bool), Arc<Regex>>,
    local_ctx_merge: FxHashMap<(u32, u32), u32>,
    local_ctx_single: FxHashMap<ContextElement, u32>,
    local_intern: FxHashMap<String, StringId>,
    local_origins: Vec<(AttrSetId, AttrSetOrigin)>,
    local_list_to_attrs_origins: ListToAttrsOriginList,
    synced_origins_len: usize,
    synced_lta_len: usize,
    local_raw_imports: Vec<(PathBuf, PathBuf, Value)>,
    local_pending_drvs: Vec<PendingDrv>,
    local_pending_text_files: Vec<PendingTextFile>,
    local_traced_store_files: Vec<PathBuf>,
    local_traced_local_files: Vec<PathBuf>,
    local_traced_store_dirs: Vec<PathBuf>,
    local_traced_local_dirs: Vec<PathBuf>,
    local_l15_rd_hits: usize,
    depth: u32,
    #[cfg(feature = "jit")]
    val_jit_depth: u32,
    #[cfg(feature = "jit")]
    val_jit_cur_source_id: SourceId,
    bailed_on_contention: bool,
    debug: bool,
    last_bail: String,
}

#[cfg(debug_assertions)]
const MAX_PAR_DEPTH: u32 = 32;
#[cfg(not(debug_assertions))]
const MAX_PAR_DEPTH: u32 = 384;
const MAX_PAR_TAIL_CALLS: u32 = 50_000;

#[cfg(feature = "jit")]
enum ParValJitResult {
    NotApplicable,
    Value(Value),
    Bailed,
}

impl<'a> ParWorker<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        ctx: ParContext<'a>,
        shared: &'a ParSharedState,
        worker_tid: u64,
        ancestor_tids: [u64; 4],
        ancestor_len: u8,
        par_nest_depth: u8,
        arena_opt: Option<BumpArena>,
        debug: bool,
    ) -> Self {
        let (reused_arena, heap) = match arena_opt {
            Some(arena) => (true, WorkerHeap::with_arena(ctx.frozen, arena)),
            None => (false, WorkerHeap::new(ctx.frozen)),
        };
        Self {
            ctx,
            shared,
            heap,
            worker_tid,
            ancestor_tids,
            ancestor_len,
            par_nest_depth,
            reused_arena,
            published_any: false,
            reg_stack: vec![Value::null(); 512],
            reg_top: 0,
            fused_uv_stack: Vec::with_capacity(64),
            with_stack: Vec::with_capacity(16),
            with_base: 0,
            with_slice_cache: None,
            str_scratch: String::with_capacity(128),
            aterm_tail_scratch: String::new(),
            compiler_scratch: CompilerScratch::new(),
            local_source_blocks: Vec::new(),
            local_chunk_spans: Vec::new(),
            local_deferred: FxHashMap::default(),
            local_regex_cache: FxHashMap::default(),
            local_ctx_merge: FxHashMap::default(),
            local_ctx_single: FxHashMap::default(),
            local_intern: FxHashMap::default(),
            local_origins: Vec::new(),
            local_list_to_attrs_origins: Vec::new(),
            synced_origins_len: 0,
            synced_lta_len: 0,
            local_raw_imports: Vec::new(),
            local_pending_drvs: Vec::new(),
            local_pending_text_files: Vec::new(),
            local_traced_store_files: Vec::new(),
            local_traced_local_files: Vec::new(),
            local_traced_store_dirs: Vec::new(),
            local_traced_local_dirs: Vec::new(),
            local_l15_rd_hits: 0,
            depth: 0,
            #[cfg(feature = "jit")]
            val_jit_depth: 0,
            #[cfg(feature = "jit")]
            val_jit_cur_source_id: 0,
            bailed_on_contention: false,
            debug,
            last_bail: String::new(),
        }
    }

    #[inline(always)]
    fn is_ancestor_tid(&self, tid: u64) -> bool {
        let n = self.ancestor_len as usize;
        self.ancestor_tids[..n].contains(&tid)
    }

    #[inline]
    fn par_intern(&mut self, s: &str) -> StringId {
        if let Some(&id) = self.local_intern.get(s) {
            return id;
        }
        let id = self.ctx.interner.intern(s);
        if self.local_intern.len() < 4096 {
            self.local_intern.insert(s.to_owned(), id);
        }
        id
    }

    /// Recursive work-stealing parallel fan-out inside a `ParWorker`!
    /// Uses the same `ctx` and `shared` (`arena_pool`, `next_tid`, `nested_outputs`),
    /// pushing `self.worker_tid` into child `ancestor_tids` so any back-edge to a waiting
    /// parent thunk immediately bails in ~2 ns with zero risk of deadlock.
    fn par_fanout_nested(&mut self, vals: &[Value], mode: ParWorkMode) {
        let max_threads = eval_pool().current_num_threads().min(8);
        if self.par_nest_depth >= 1 || vals.len() < 2 || max_threads < 2 {
            return;
        }
        // Only fan out nested work onto genuinely idle cores (+1 for self) so 8 busy top-level
        // workers never oversubscribe into 64 nested workers/arenas!
        let active = self.shared.active_workers.load(AtomicOrdering::Relaxed);
        let idle = max_threads.saturating_sub(active);
        if idle == 0 {
            return;
        }
        let workers = if matches!(mode, ParWorkMode::Whnf) {
            (vals.len() / 2).clamp(2, (idle + 1).min(max_threads))
        } else {
            vals.len().clamp(2, (idle + 1).min(max_threads))
        };
        let mut child_ancestors = self.ancestor_tids;
        let child_anc_len = self.ancestor_len;
        if (child_anc_len as usize) < child_ancestors.len() {
            child_ancestors[child_anc_len as usize] = self.worker_tid;
        } else {
            return;
        }
        let child_anc_len = child_anc_len + 1;
        let child_depth = self.par_nest_depth + 1;
        let parent_call_depth = self.depth;
        let ctx = self.ctx;
        let shared = self.shared;
        let debug = self.debug;
        let next_pos = AtomicUsize::new(0);
        // Temporarily release our own active slot while blocked inside `into_par_iter`.
        shared.active_workers.fetch_sub(1, AtomicOrdering::Relaxed);
        let results: Vec<WorkerOutput> = (0..workers)
            .into_par_iter()
            .map(|_| {
                shared.active_workers.fetch_add(1, AtomicOrdering::Relaxed);
                let tid = shared.next_tid.fetch_add(1, AtomicOrdering::Relaxed);
                let arena_opt = shared.arena_pool.lock().unwrap().pop();
                let mut child = ParWorker::new(
                    ctx,
                    shared,
                    tid,
                    child_ancestors,
                    child_anc_len,
                    child_depth,
                    arena_opt,
                    debug,
                );
                // Rayon executes work-stealing child tasks on the calling worker's stack,
                // so inherit `parent_call_depth` to keep total stack depth bounded by `MAX_PAR_DEPTH`.
                child.depth = parent_call_depth;
                let mut ok = 0usize;
                loop {
                    let pos = next_pos.fetch_add(1, AtomicOrdering::Relaxed);
                    if pos >= vals.len() {
                        break;
                    }
                    child.bailed_on_contention = false;
                    let item_ok = match mode {
                        ParWorkMode::Whnf => match vals[pos].as_thunk() {
                            Some(t) => child.eval_thunk(t).is_some(),
                            None => true,
                        },
                        ParWorkMode::JsonDeep => child.force_json_deep(vals[pos], 0),
                        ParWorkMode::DrvExtract => child.force_drv_extract(vals[pos], 0),
                        ParWorkMode::CoerceStr {
                            coerce_more,
                            copy_to_store,
                        } => child.force_coerce_str(vals[pos], coerce_more, copy_to_store, 0),
                    };
                    if item_ok {
                        ok += 1;
                    }
                }
                shared.active_workers.fetch_sub(1, AtomicOrdering::Relaxed);
                child.finish(FxHashMap::default(), Vec::new(), ok)
            })
            .collect();
        shared.active_workers.fetch_add(1, AtomicOrdering::Relaxed);

        let mut pool = shared.arena_pool.lock().unwrap();
        let mut nested = shared.nested_outputs.lock().unwrap();
        for mut r in results {
            if pool.len() < 64
                && let Some(a) = r.arena.take()
            {
                pool.push(a);
            }
            if r.arena.is_some()
                || !r.origins.is_empty()
                || !r.list_to_attrs_origins.is_empty()
                || !r.raw_imports.is_empty()
                || !r.pending_drvs.is_empty()
                || !r.pending_text_files.is_empty()
                || !r.traced_store_files.is_empty()
                || !r.traced_local_files.is_empty()
                || !r.traced_store_dirs.is_empty()
                || !r.traced_local_dirs.is_empty()
            {
                nested.push(r);
            }
        }
    }

    #[inline]
    fn note_bail(&mut self, reason: impl std::fmt::Display) {
        if self.debug && self.last_bail.is_empty() {
            self.last_bail = reason.to_string();
        }
    }

    #[inline]
    fn maybe_flush_origins_to_shared(&mut self) {
        if self
            .shared
            .any_attr_pos_queried
            .load(AtomicOrdering::Relaxed)
        {
            self.flush_origins_to_shared();
        }
    }

    #[inline]
    fn flush_origins_to_shared(&mut self) {
        if self.synced_origins_len < self.local_origins.len() {
            let mut map = self.shared.worker_origins.write().unwrap();
            for &(aid, orig) in &self.local_origins[self.synced_origins_len..] {
                map.insert(aid, orig);
            }
            self.synced_origins_len = self.local_origins.len();
        }
        if self.synced_lta_len < self.local_list_to_attrs_origins.len() {
            let mut map = self.shared.worker_list_to_attrs_origins.write().unwrap();
            for (aid, tbl) in &self.local_list_to_attrs_origins[self.synced_lta_len..] {
                map.insert(*aid, Arc::from(tbl.as_ref()));
            }
            self.synced_lta_len = self.local_list_to_attrs_origins.len();
        }
    }

    fn finish(
        mut self,
        bails: FxHashMap<String, usize>,
        retry_indices: Vec<usize>,
        ok_count: usize,
    ) -> WorkerOutput {
        let published = self.published_any || self.heap.has_published_lazy_slots();
        if published {
            self.flush_origins_to_shared();
        }
        let keep_arena = self.reused_arena || (published && self.heap.allocated_bytes() > 0);
        WorkerOutput {
            arena: keep_arena.then(|| self.heap.into_arena()),
            origins: if published {
                self.local_origins
            } else {
                Vec::new()
            },
            list_to_attrs_origins: if published {
                self.local_list_to_attrs_origins
            } else {
                Vec::new()
            },
            raw_imports: self.local_raw_imports,
            pending_drvs: self.local_pending_drvs,
            pending_text_files: self.local_pending_text_files,
            traced_store_files: self.local_traced_store_files,
            traced_local_files: self.local_traced_local_files,
            traced_store_dirs: self.local_traced_store_dirs,
            traced_local_dirs: self.local_traced_local_dirs,
            l15_rd_hits: self.local_l15_rd_hits,
            retry_indices,
            ok_count,
            bails,
        }
    }

    // --- Parallel Chunk, Deferred Compilation & Context Helpers ---

    #[inline]
    fn sync_local_sources(&mut self) {
        let count = self.shared.source_count.load(AtomicOrdering::Acquire);
        if self.local_source_blocks.len() < count {
            let guard = self.shared.publish.lock().unwrap();
            let cur = self.local_source_blocks.len();
            if cur < guard.source_blocks.len() {
                self.local_source_blocks
                    .extend(guard.source_blocks[cur..].iter().cloned());
            }
        }
    }

    #[inline]
    fn sync_local_spans(&mut self) {
        let count = self.shared.span_count.load(AtomicOrdering::Acquire);
        if self.local_chunk_spans.len() < count {
            let guard = self.shared.publish.lock().unwrap();
            let cur = self.local_chunk_spans.len();
            if cur < guard.chunk_spans.len() {
                self.local_chunk_spans
                    .extend(guard.chunk_spans[cur..].iter().cloned());
            }
        }
    }

    #[inline]
    fn find_span_in(spans: &[ParChunkSpan], chunk_id: ChunkId) -> Option<&ParChunkSpan> {
        let idx = spans.partition_point(|s| s.base_chunk_id() <= chunk_id);
        if idx == 0 {
            return None;
        }
        let span = &spans[idx - 1];
        let local = (chunk_id - span.base_chunk_id()) as usize;
        (local < span.len()).then_some(span)
    }

    #[inline]
    fn lookup_compiled_deferred(&mut self, chunk_id: ChunkId) -> Option<Arc<ParDeferredBlock>> {
        if let Some(blk) = self.local_deferred.get(&chunk_id) {
            return Some(Arc::clone(blk));
        }
        let found = self
            .shared
            .compiled_deferred
            .read()
            .unwrap()
            .get(&chunk_id)
            .cloned();
        if let Some(blk) = found {
            self.local_deferred.insert(chunk_id, Arc::clone(&blk));
            return Some(blk);
        }
        None
    }

    #[inline]
    fn resolve_chunk(&mut self, chunk_id: ChunkId) -> ParChunkRef {
        if chunk_id < self.ctx.base_chunks_len {
            let (s, e) = self.ctx.chunk_code_range[chunk_id as usize];
            if s != e {
                return ParChunkRef::Base(chunk_id);
            }
            if let Some(dblk) = self.lookup_compiled_deferred(chunk_id) {
                return ParChunkRef::DeferredRoot(dblk);
            }
            return ParChunkRef::Base(chunk_id);
        }
        let span = if let Some(s) = Self::find_span_in(&self.local_chunk_spans, chunk_id) {
            Some(s.clone())
        } else {
            self.sync_local_spans();
            Self::find_span_in(&self.local_chunk_spans, chunk_id).cloned()
        };
        match span {
            Some(ParChunkSpan::Module(blk)) => {
                let idx = (chunk_id - blk.base_chunk_id) as usize;
                let (s, e) = blk.code_ranges[idx];
                if s == e
                    && let Some(dblk) = self.lookup_compiled_deferred(chunk_id)
                {
                    return ParChunkRef::DeferredRoot(dblk);
                }
                ParChunkRef::Module { blk, idx }
            }
            Some(ParChunkSpan::DeferredSub(blk)) => {
                let idx = 1 + (chunk_id - blk.base_sub_chunk_id) as usize;
                let (s, e) = blk.code_ranges[idx];
                if s == e
                    && let Some(dblk) = self.lookup_compiled_deferred(chunk_id)
                {
                    return ParChunkRef::DeferredRoot(dblk);
                }
                ParChunkRef::DeferredSub { blk, idx }
            }
            None => ParChunkRef::Base(chunk_id),
        }
    }

    /// Compile a deferred chunk on this `ParWorker` (or wait on a peer worker compiling it),
    /// publishing any nested sub-chunks with contiguous global `ChunkId`s.
    fn compile_deferred_chunk_par(&mut self, chunk_id: ChunkId) -> Option<Arc<ParDeferredBlock>> {
        if let Some(blk) = self.lookup_compiled_deferred(chunk_id) {
            return Some(blk);
        }

        // 1. Claim `Pending(desc)` from `deferred_pending`, or wait if a peer is compiling it.
        // Leaf parsing+compilation never evaluates Nix thunks, so waiting on `deferred_cv`
        // cannot form a deadlock cycle.
        let desc = {
            let mut map = self.shared.deferred_pending.lock().unwrap();
            loop {
                match map.get(&chunk_id) {
                    Some(ParDeferredSlot::Done(blk)) => {
                        let out = Arc::clone(blk);
                        drop(map);
                        self.local_deferred.insert(chunk_id, Arc::clone(&out));
                        return Some(out);
                    }
                    Some(ParDeferredSlot::InProgress) => {
                        map = self.shared.deferred_cv.wait(map).unwrap();
                    }
                    Some(ParDeferredSlot::Pending(_)) => {
                        let Some(ParDeferredSlot::Pending(d)) =
                            map.insert(chunk_id, ParDeferredSlot::InProgress)
                        else {
                            unreachable!();
                        };
                        break d;
                    }
                    None => {
                        drop(map);
                        if let Some(blk) = self.lookup_compiled_deferred(chunk_id) {
                            return Some(blk);
                        }
                        self.note_bail("deferred_missing");
                        return None;
                    }
                }
            }
        };

        // 2. Parse & compile completely OUTSIDE all locks!
        let mut local_code = Vec::new();
        let mut local_spans = Vec::new();
        let compiled_res = if desc.source_id < self.ctx.base_sources_len {
            let sf = self.ctx.sources.get(desc.source_id);
            match sf {
                Some(sf) => {
                    if let Some(raw_span) = desc.lazy_source_span {
                        parse_slice(&sf.text, raw_span).ok().and_then(|sub_ast| {
                            compile_deferred_expr_into(
                                &sub_ast,
                                &sf.text,
                                self.ctx.interner,
                                &desc,
                                SUB_CHUNK_SENTINEL,
                                self.ctx.base_globals,
                                &mut self.compiler_scratch,
                                &mut local_code,
                                &mut local_spans,
                            )
                            .ok()
                        })
                    } else {
                        sf.ast.as_deref().and_then(|ast| {
                            compile_deferred_expr_into(
                                ast,
                                &sf.text,
                                self.ctx.interner,
                                &desc,
                                SUB_CHUNK_SENTINEL,
                                self.ctx.base_globals,
                                &mut self.compiler_scratch,
                                &mut local_code,
                                &mut local_spans,
                            )
                            .ok()
                        })
                    }
                }
                None => None,
            }
        } else if let Some(sblk) = self.block_for_source(desc.source_id) {
            if let Some(raw_span) = desc.lazy_source_span {
                parse_slice(&sblk.text, raw_span).ok().and_then(|sub_ast| {
                    compile_deferred_expr_into(
                        &sub_ast,
                        &sblk.text,
                        self.ctx.interner,
                        &desc,
                        SUB_CHUNK_SENTINEL,
                        self.ctx.base_globals,
                        &mut self.compiler_scratch,
                        &mut local_code,
                        &mut local_spans,
                    )
                    .ok()
                })
            } else {
                sblk.ast.as_deref().and_then(|ast| {
                    compile_deferred_expr_into(
                        ast,
                        &sblk.text,
                        self.ctx.interner,
                        &desc,
                        SUB_CHUNK_SENTINEL,
                        self.ctx.base_globals,
                        &mut self.compiler_scratch,
                        &mut local_code,
                        &mut local_spans,
                    )
                    .ok()
                })
            }
        } else {
            None
        };

        let Some(mut flat) = compiled_res else {
            // Restore `Pending(desc)` so the main thread compiles and reports the exact error.
            let mut map = self.shared.deferred_pending.lock().unwrap();
            map.insert(chunk_id, ParDeferredSlot::Pending(desc));
            self.shared.deferred_cv.notify_all();
            self.note_bail("deferred_compile_err");
            return None;
        };

        // 3. Allocate global `ChunkId`s for nested sub-chunks (`chunks[1..]`) and publish!
        let num_sub = flat.chunks.len().saturating_sub(1) as ChunkId;
        let (dblk, relocated_sub_deferred) = {
            let mut pub_guard = self.shared.publish.lock().unwrap();
            let base_sub_chunk_id = pub_guard.next_chunk_id;
            pub_guard.next_chunk_id += num_sub;

            if num_sub > 0 {
                relocate_deferred_sub_ops(&mut local_code, SUB_CHUNK_SENTINEL, base_sub_chunk_id);
                for ch in &mut flat.chunks {
                    for c in &mut ch.constants {
                        if let Constant::LazyAttrTemplate(tmpl) = c {
                            let t = Arc::make_mut(tmpl);
                            if t.base_chunk_id >= SUB_CHUNK_SENTINEL {
                                t.base_chunk_id =
                                    (t.base_chunk_id - SUB_CHUNK_SENTINEL) + base_sub_chunk_id;
                            }
                        }
                    }
                }
                for ch in &mut flat.chunks[1..] {
                    if ch.id >= SUB_CHUNK_SENTINEL {
                        ch.id = (ch.id - SUB_CHUNK_SENTINEL) + base_sub_chunk_id;
                    }
                }
                for d in &mut flat.deferred {
                    if d.chunk_id >= SUB_CHUNK_SENTINEL {
                        d.chunk_id = (d.chunk_id - SUB_CHUNK_SENTINEL) + base_sub_chunk_id;
                    }
                }
            }
            let regs_source: Vec<(u16, SourceId)> = flat
                .chunks
                .iter()
                .map(|c| (c.num_regs, c.source_id))
                .collect();
            let dblk = Arc::new(ParDeferredBlock {
                target_chunk_id: chunk_id,
                base_sub_chunk_id,
                chunks: flat.chunks,
                code: local_code,
                spans: local_spans,
                code_ranges: flat.code_ranges,
                regs_source,
            });
            pub_guard
                .entries
                .push(ParPublishEntryArc::Deferred(Arc::clone(&dblk)));
            if num_sub > 0 {
                pub_guard
                    .chunk_spans
                    .push(ParChunkSpan::DeferredSub(Arc::clone(&dblk)));
                self.shared
                    .span_count
                    .store(pub_guard.chunk_spans.len(), AtomicOrdering::Release);
            }
            (dblk, flat.deferred)
        };

        // Publish into `compiled_deferred` BEFORE waking waiters in `deferred_pending`!
        self.shared
            .compiled_deferred
            .write()
            .unwrap()
            .insert(chunk_id, Arc::clone(&dblk));
        {
            let mut map = self.shared.deferred_pending.lock().unwrap();
            for sub_d in relocated_sub_deferred {
                map.insert(sub_d.chunk_id, ParDeferredSlot::Pending(sub_d));
            }
            map.insert(chunk_id, ParDeferredSlot::Done(Arc::clone(&dblk)));
            self.shared.deferred_cv.notify_all();
        }
        if num_sub > 0 {
            self.sync_local_spans();
        }
        self.local_deferred.insert(chunk_id, Arc::clone(&dblk));
        Some(dblk)
    }

    #[inline]
    fn block_for_source(&mut self, source_id: SourceId) -> Option<Arc<ParCompiledBlock>> {
        if source_id < self.ctx.base_sources_len {
            return None;
        }
        let idx = (source_id - self.ctx.base_sources_len) as usize;
        if idx >= self.local_source_blocks.len() {
            self.sync_local_sources();
        }
        self.local_source_blocks.get(idx).map(Arc::clone)
    }

    #[inline]
    fn source_has_path(&mut self, source_id: SourceId) -> bool {
        if source_id < self.ctx.base_sources_len {
            self.ctx
                .sources
                .get(source_id)
                .and_then(|f| f.path.as_ref())
                .is_some()
        } else {
            true
        }
    }

    fn resolve_path_literal(&mut self, raw: &str, is_home: bool, source_id: SourceId) -> String {
        if is_home {
            let home = std::env::var("HOME").unwrap_or_else(|_| "/".to_owned());
            let rest = raw.strip_prefix('~').unwrap_or(raw);
            return normalize_path_str(&format!("{home}{rest}"));
        }
        if raw.starts_with('/') {
            normalize_path_str(raw)
        } else {
            let base = if source_id < self.ctx.base_sources_len {
                self.ctx.sources.base_dir(source_id, self.ctx.base_dir)
            } else if let Some(blk) = self.block_for_source(source_id) {
                blk.canon_path
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| self.ctx.base_dir.to_path_buf())
            } else {
                self.ctx.base_dir.to_path_buf()
            };
            let joined = base.join(raw);
            normalize_path_str(&joined.to_string_lossy())
        }
    }

    #[inline]
    fn ctx_merge(&mut self, a: u32, b: u32) -> u32 {
        if a == 0 {
            return b;
        }
        if b == 0 || a == b {
            return a;
        }
        let key = if a < b { (a, b) } else { (b, a) };
        if let Some(&cached) = self.local_ctx_merge.get(&key) {
            return cached;
        }
        let merged = if let Some(hit) = self.shared.contexts.read().unwrap().try_get_merge(a, b) {
            hit
        } else {
            self.shared.contexts.write().unwrap().merge(a, b)
        };
        if self.local_ctx_merge.len() < 4096 {
            self.local_ctx_merge.insert(key, merged);
        }
        merged
    }

    #[inline]
    fn ctx_single(&mut self, elem: ContextElement) -> u32 {
        if let Some(&cached) = self.local_ctx_single.get(&elem) {
            return cached;
        }
        let id = if let Some(hit) = self.shared.contexts.read().unwrap().try_get_single(elem) {
            hit
        } else {
            self.shared.contexts.write().unwrap().single(elem)
        };
        if self.local_ctx_single.len() < 4096 {
            self.local_ctx_single.insert(elem, id);
        }
        id
    }

    #[inline]
    fn ctx_get_vec(&self, id: u32) -> Vec<ContextElement> {
        if id == 0 {
            return Vec::new();
        }
        self.shared.contexts.read().unwrap().get(id).to_vec()
    }

    #[inline]
    fn ctx_intern(&self, elems: BTreeSet<ContextElement>) -> u32 {
        if elems.is_empty() {
            return 0;
        }
        if elems.len() == 1 {
            let elem = *elems.iter().next().unwrap();
            if let Some(hit) = self.shared.contexts.read().unwrap().try_get_single(elem) {
                return hit;
            }
        }
        self.shared.contexts.write().unwrap().intern(elems)
    }

    fn force_json_deep(&mut self, val: Value, depth: u32) -> bool {
        if depth > 64 {
            return true;
        }
        let Some(v) = self.force(val) else {
            return false;
        };
        match v.tag() {
            ValueTag::List => {
                let lid = v.as_list().unwrap();
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                let mut all_ok = true;
                for item in items {
                    if !self.force_json_deep(item, depth + 1) {
                        all_ok = false;
                    }
                }
                all_ok
            }
            ValueTag::AttrSet => {
                let aid = v.as_attrset().unwrap();
                if self.heap.attrset_get(aid, self.ctx.syms.out_path).is_some()
                    || self
                        .heap
                        .attrset_get(aid, self.ctx.syms.to_string)
                        .is_some()
                {
                    return self.par_coerce_to_string_opts(v, false, true).is_some();
                }
                let vals: Vec<Value> = {
                    let (_, _, vs) = self.heap.attrset_flat_slices(aid);
                    vs.to_vec()
                };
                let mut all_ok = true;
                for item in vals {
                    if !self.force_json_deep(item, depth + 1) {
                        all_ok = false;
                    }
                }
                all_ok
            }
            _ => true,
        }
    }

    fn force_drv_extract(&mut self, val: Value, depth: u32) -> bool {
        if depth > 16 {
            return true;
        }
        let Some(v) = self.force(val) else {
            return false;
        };
        if let Some(lid) = v.as_list() {
            let items: Vec<Value> = self.heap.list(lid).to_vec();
            let mut all_ok = true;
            for item in items {
                if !self.force_drv_extract(item, depth + 1) {
                    all_ok = false;
                }
            }
            return all_ok;
        }
        if let Some(aid) = v.as_attrset() {
            if let Some(drv_val) = self.heap.attrset_get(aid, self.ctx.syms.drv_path) {
                if self.force(drv_val).is_none() {
                    return false;
                }
                if let Some(out_val) = self.heap.attrset_get(aid, self.ctx.syms.out_path)
                    && self.force(out_val).is_none()
                {
                    return false;
                }
                return true;
            }
            if let Some(pv) = self
                .heap
                .attrset_get(aid, self.ctx.interner.intern("paths"))
            {
                return self.force_drv_extract(pv, depth + 1);
            }
        }
        true
    }

    fn force_coerce_str(
        &mut self,
        val: Value,
        coerce_more: bool,
        copy_to_store: bool,
        depth: u32,
    ) -> bool {
        if depth > 64 {
            return true;
        }
        let Some(v) = self.force(val) else {
            return false;
        };
        match v.tag() {
            ValueTag::String => true,
            ValueTag::Path => {
                if copy_to_store {
                    let p = self.heap.path(v.as_path().unwrap()).to_owned();
                    let fs_path = Path::new(&p);
                    if let Some(host) = self.resolve_readable_host_path(fs_path) {
                        if std::fs::symlink_metadata(&host).is_ok() {
                            return self.par_path_to_store_string(fs_path).is_some();
                        }
                    } else {
                        self.note_bail("coerce_path:restricted");
                        return false;
                    }
                }
                true
            }
            ValueTag::AttrSet => {
                let aid = v.as_attrset().unwrap();
                if let Some(f) = self.heap.attrset_get(aid, self.ctx.syms.to_string) {
                    let Some(res) = self.call_value(f, v) else {
                        return false;
                    };
                    return self.force_coerce_str(res, coerce_more, copy_to_store, depth + 1);
                }
                if let Some(op) = self.heap.attrset_get(aid, self.ctx.syms.out_path) {
                    return self.force_coerce_str(op, coerce_more, copy_to_store, depth + 1);
                }
                false
            }
            ValueTag::List if coerce_more => {
                let lid = v.as_list().unwrap();
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                let mut all_ok = true;
                for item in items {
                    if !self.force_coerce_str(item, true, copy_to_store, depth + 1) {
                        all_ok = false;
                    }
                }
                all_ok
            }
            ValueTag::Int | ValueTag::Float | ValueTag::Bool | ValueTag::Null if coerce_more => {
                true
            }
            _ => false,
        }
    }

    #[inline(always)]
    fn alloc_regs(&mut self, num_regs: usize) -> usize {
        let base = self.reg_top;
        let new_top = base + num_regs;
        if new_top > self.reg_stack.len() {
            let cap = new_top.max(self.reg_stack.len().saturating_mul(2).max(512));
            self.reg_stack.resize(cap, Value::null());
        }
        self.reg_top = new_top;
        base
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

    #[inline]
    fn record_origin(&mut self, aid: AttrSetId, origin: AttrSetOrigin) {
        if !origin.is_none() {
            self.heap.mark_attrset_worker_origin(aid);
            self.local_origins.push((aid, origin));
        }
    }

    fn eval_thunk(&mut self, tid: ThunkId) -> Option<Value> {
        if self.depth >= MAX_PAR_DEPTH {
            return None;
        }
        let chunk_id = {
            let mut spins = 0u32;
            let mut waits = 0u32;
            loop {
                match self.heap.try_claim_thunk(tid, self.worker_tid) {
                    ThunkClaim::AlreadyEvaluated(v) => return Some(v),
                    ThunkClaim::Claimed { chunk_id, .. } => break chunk_id,
                    ThunkClaim::Cycle => {
                        self.note_bail("cycle");
                        return None;
                    }
                    ThunkClaim::Blackholed => {
                        self.note_bail("blackhole");
                        return None;
                    }
                    ThunkClaim::Contended { owner_tid } => {
                        // Never park waiting on MAIN_TID (1) or any ancestor worker waiting
                        // for our nested parallel batch to join!
                        if self.is_ancestor_tid(owner_tid) {
                            self.note_bail("contended_ancestor");
                            return None;
                        }
                        spins += 1;
                        if owner_tid == 0 {
                            if spins <= 8 {
                                std::hint::spin_loop();
                                continue;
                            }
                            self.note_bail("contended_reset");
                            return None;
                        }
                        if spins <= 16 {
                            std::hint::spin_loop();
                            continue;
                        }
                        waits += 1;
                        if waits > 8 {
                            self.note_bail("contended_waits");
                            return None;
                        }
                        match self.heap.wait_on_contended_thunk(
                            tid,
                            self.worker_tid,
                            owner_tid,
                            &self.shared.wait_graph,
                            Duration::from_millis(5),
                        ) {
                            SpeculativeWaitOutcome::Woken => {
                                spins = 0;
                            }
                            SpeculativeWaitOutcome::CycleDetected => {
                                self.note_bail("cycle");
                                return None;
                            }
                            SpeculativeWaitOutcome::TimedOut => {
                                self.bailed_on_contention = true;
                                self.note_bail("contended_timeout");
                                return None;
                            }
                        }
                    }
                }
            }
        };

        self.depth += 1;
        let eval_res = if chunk_id == self.ctx.select_attr_thunk_chunk {
            self.heap
                .thunk_select_attr(tid)
                .and_then(|(set_val, key_sid)| {
                    self.force(set_val)
                        .and_then(|v| v.as_attrset())
                        .and_then(|aid| self.heap.attrset_get(aid, key_sid))
                })
        } else if chunk_id == self.ctx.call1_thunk_chunk {
            let uvs = self.heap.thunk_upvalues(tid);
            let (f, a) = (uvs[0], uvs[1]);
            self.call_value(f, a)
        } else if chunk_id == self.ctx.call2_thunk_chunk {
            let (func, arg1, arg2) =
                if let Some((func, key_sid, arg2)) = self.heap.thunk_call2_str(tid) {
                    (func, Value::string_plain(key_sid), arg2)
                } else {
                    let uvs = self.heap.thunk_upvalues(tid);
                    (uvs[0], uvs[1], uvs[2])
                };
            self.call_value2(func, arg1, arg2)
        } else {
            self.run_chunk(chunk_id, ParUpvalues::Thunk(tid), None)
        };

        let forced = eval_res.and_then(|v| if v.is_thunk() { self.force(v) } else { Some(v) });
        self.depth -= 1;

        match forced {
            Some(whnf) if is_valid_whnf(whnf) => {
                self.published_any = true;
                self.maybe_flush_origins_to_shared();
                self.heap.finish_thunk(tid, whnf);
                self.heap
                    .notify_thunk_if_awaited(tid, self.worker_tid, &self.shared.wait_graph);
                Some(whnf)
            }
            _ => {
                self.heap.reset_thunk_on_error(tid);
                self.heap
                    .notify_thunk_if_awaited(tid, self.worker_tid, &self.shared.wait_graph);
                None
            }
        }
    }

    #[inline]
    fn force(&mut self, mut val: Value) -> Option<Value> {
        while let Some(tid) = val.as_thunk() {
            val = self.eval_thunk(tid)?;
        }
        Some(val)
    }

    #[inline]
    fn force_reg(&mut self, base: usize, reg: u16) -> Option<Value> {
        let v = self.reg_stack[base + reg as usize];
        if v.is_thunk() { self.force(v) } else { Some(v) }
    }

    #[cfg(feature = "jit")]
    fn try_call_jit(&mut self, cid: ClosureId, next_chunk: ChunkId, arg: Value) -> Option<Value> {
        let jit_eng = self.ctx.jit?;
        let cfn = jit_eng.get(next_chunk)?;
        let arg_forced = if arg.is_thunk() {
            self.force(arg)?
        } else {
            arg
        };
        let arg_int = arg_forced.as_inline_int()?;
        if let Some(uv_idx) = cfn.self_upvalue_idx {
            let uv = self.heap.closure_upvalues(cid)[uv_idx as usize];
            let resolved = if uv.is_thunk() { self.force(uv)? } else { uv };
            if resolved.as_closure() != Some(cid) {
                return None;
            }
        }

        let mut int_upvals = [0i64; jix_jit::MAX_JIT_INT_UPVALS];
        for i in 0..cfn.num_int_upvalues as usize {
            let uv_idx = cfn.int_upvalue_indices[i] as usize;
            let uv = self.heap.closure_upvalues(cid)[uv_idx];
            let forced = if uv.is_thunk() { self.force(uv)? } else { uv };
            int_upvals[i] = forced.as_inline_int()?;
        }

        let res = jix_jit::JitEngine::call_int_with_upvals(
            cfn,
            arg_int,
            &int_upvals[..cfn.num_int_upvalues as usize],
        )?;
        if cfn.returns_bool {
            Some(Value::bool(res != 0))
        } else {
            Some(Value::int_inline(res))
        }
    }

    #[inline]
    fn is_builtin_val(&self, mut val: Value, expected: BuiltinId) -> bool {
        let target_id = expected as u16;
        for _ in 0..4 {
            if let Some((bid, None)) = self.heap.resolve_builtin(val) {
                return bid == target_id;
            }
            let Some(tid) = val.as_thunk() else {
                return false;
            };
            if let Some(ev) = self.heap.thunk_evaluated_value(tid) {
                val = ev;
                continue;
            }
            if let Some((set_v, key_sid)) = self.heap.thunk_select_attr(tid) {
                let Some(aid) = set_v.as_attrset() else {
                    return false;
                };
                let Some(attr_v) = self.heap.attrset_get(aid, key_sid) else {
                    return false;
                };
                val = attr_v;
                continue;
            }
            return false;
        }
        false
    }

    #[inline]
    fn try_exec_chunk_idiom_raw(
        &mut self,
        idiom: ChunkIdiom,
        uvs: &[Value],
        arg: Value,
    ) -> Option<Value> {
        match idiom {
            ChunkIdiom::None => None,
            ChunkIdiom::HasPrefix {
                pat_uv,
                sl_uv,
                ss_uv,
            } => {
                if let Some(u) = sl_uv
                    && !self.is_builtin_val(*uvs.get(u as usize)?, BuiltinId::StringLength)
                {
                    return None;
                }
                if let Some(u) = ss_uv
                    && !self.is_builtin_val(*uvs.get(u as usize)?, BuiltinId::Substring)
                {
                    return None;
                }
                let pat_raw = *uvs.get(pat_uv as usize)?;
                let pat = if pat_raw.is_thunk() {
                    self.force(pat_raw)?
                } else {
                    pat_raw
                };
                if pat.tag() != ValueTag::String {
                    return None;
                }
                let s_val = if arg.is_thunk() {
                    self.force(arg)?
                } else {
                    arg
                };
                if s_val.tag() != ValueTag::String {
                    return None;
                }
                let (ps, _) = self.heap.get_str(pat, self.ctx.interner)?;
                let (ss, _) = self.heap.get_str(s_val, self.ctx.interner)?;
                Some(Value::bool(ss.as_bytes().starts_with(ps.as_bytes())))
            }
            ChunkIdiom::HasSuffix {
                pat_uv,
                sl_uv,
                ss_uv,
            } => {
                if let Some(u) = sl_uv
                    && !self.is_builtin_val(*uvs.get(u as usize)?, BuiltinId::StringLength)
                {
                    return None;
                }
                if let Some(u) = ss_uv
                    && !self.is_builtin_val(*uvs.get(u as usize)?, BuiltinId::Substring)
                {
                    return None;
                }
                let pat_raw = *uvs.get(pat_uv as usize)?;
                let s_val = if arg.is_thunk() {
                    self.force(arg)?
                } else {
                    arg
                };
                if s_val.tag() != ValueTag::String {
                    return None;
                }
                let pat = if pat_raw.is_thunk() {
                    self.force(pat_raw)?
                } else {
                    pat_raw
                };
                if pat.tag() != ValueTag::String {
                    return None;
                }
                let (ps, _) = self.heap.get_str(pat, self.ctx.interner)?;
                let (ss, _) = self.heap.get_str(s_val, self.ctx.interner)?;
                Some(Value::bool(ss.as_bytes().ends_with(ps.as_bytes())))
            }
            ChunkIdiom::HasPrefixPartial { getter_uv, pat_uv } => {
                let getter_raw = *uvs.get(getter_uv as usize)?;
                let getter = if getter_raw.is_thunk() {
                    self.force(getter_raw)?
                } else {
                    getter_raw
                };
                if getter.tag() != ValueTag::Builtin {
                    return None;
                }
                let (raw_id, Some(pid)) = self.heap.resolve_builtin(getter)? else {
                    return None;
                };
                if raw_id != BuiltinId::Substring as u16 {
                    return None;
                }
                let (start_raw, len_raw) = {
                    let prev = self.heap.partial_builtin_args(pid);
                    if prev.len() != 2 {
                        return None;
                    }
                    (prev[0], prev[1])
                };
                let start_v = if start_raw.is_thunk() {
                    self.force(start_raw)?
                } else {
                    start_raw
                };
                if self.heap.get_int(start_v) != Some(0) {
                    return None;
                }
                let len_v = if len_raw.is_thunk() {
                    self.force(len_raw)?
                } else {
                    len_raw
                };
                let expected_len = self.heap.get_int(len_v)?;
                let pat_raw = *uvs.get(pat_uv as usize)?;
                let pat = if pat_raw.is_thunk() {
                    self.force(pat_raw)?
                } else {
                    pat_raw
                };
                if pat.tag() != ValueTag::String {
                    return None;
                }
                let s_val = if arg.is_thunk() {
                    self.force(arg)?
                } else {
                    arg
                };
                if s_val.tag() != ValueTag::String {
                    return None;
                }
                let (ps, _) = self.heap.get_str(pat, self.ctx.interner)?;
                if ps.len() as i64 != expected_len {
                    return None;
                }
                let (ss, _) = self.heap.get_str(s_val, self.ctx.interner)?;
                Some(Value::bool(ss.as_bytes().starts_with(ps.as_bytes())))
            }
            ChunkIdiom::HasSuffixPrecomputedLen {
                len_uv,
                pat_uv,
                sl_uv,
                ss_uv,
            } => {
                if let Some(u) = sl_uv
                    && !self.is_builtin_val(*uvs.get(u as usize)?, BuiltinId::StringLength)
                {
                    return None;
                }
                if let Some(u) = ss_uv
                    && !self.is_builtin_val(*uvs.get(u as usize)?, BuiltinId::Substring)
                {
                    return None;
                }
                let len_raw = *uvs.get(len_uv as usize)?;
                let pat_raw = *uvs.get(pat_uv as usize)?;
                let s_val = if arg.is_thunk() {
                    self.force(arg)?
                } else {
                    arg
                };
                if s_val.tag() != ValueTag::String {
                    return None;
                }
                let len_v = if len_raw.is_thunk() {
                    self.force(len_raw)?
                } else {
                    len_raw
                };
                let expected_len = self.heap.get_int(len_v)?;
                let pat = if pat_raw.is_thunk() {
                    self.force(pat_raw)?
                } else {
                    pat_raw
                };
                if pat.tag() != ValueTag::String {
                    return None;
                }
                let (ps, _) = self.heap.get_str(pat, self.ctx.interner)?;
                if ps.len() as i64 != expected_len {
                    return None;
                }
                let (ss, _) = self.heap.get_str(s_val, self.ctx.interner)?;
                Some(Value::bool(ss.as_bytes().ends_with(ps.as_bytes())))
            }
            ChunkIdiom::OuterHasPrefix { .. } | ChunkIdiom::OuterHasSuffix { .. } => None,
            ChunkIdiom::Identity => Some(arg),
            ChunkIdiom::Const { uv } => uvs.get(uv as usize).copied(),
            ChunkIdiom::Optional { cond_uv } => {
                let c_raw = *uvs.get(cond_uv as usize)?;
                let c = if c_raw.is_thunk() {
                    self.force(c_raw)?
                } else {
                    c_raw
                };
                match c.as_bool()? {
                    true => Some(Value::list(self.heap.alloc_list(&[arg]))),
                    false => Some(self.ctx.empty_list),
                }
            }
            ChunkIdiom::OptionalString { cond_uv } => {
                let c_raw = *uvs.get(cond_uv as usize)?;
                let c = if c_raw.is_thunk() {
                    self.force(c_raw)?
                } else {
                    c_raw
                };
                match c.as_bool()? {
                    true => Some(arg),
                    false => Some(Value::string_plain(self.ctx.syms.empty_str)),
                }
            }
            ChunkIdiom::OptionalAttrs { cond_uv } => {
                let c_raw = *uvs.get(cond_uv as usize)?;
                let c = if c_raw.is_thunk() {
                    self.force(c_raw)?
                } else {
                    c_raw
                };
                match c.as_bool()? {
                    true => Some(arg),
                    false => Some(self.ctx.empty_attrset),
                }
            }
        }
    }

    #[inline]
    fn try_exec_outer2_idiom(
        &mut self,
        cid: ClosureId,
        outer_chunk: ChunkId,
        arg1: Value,
        arg2: Value,
    ) -> Option<Value> {
        let idiom = *self.ctx.chunk_idioms.get(outer_chunk as usize)?;
        let (is_prefix, ss_uv, sl_uv) = match idiom {
            ChunkIdiom::OuterHasPrefix { ss_uv, sl_uv } => (true, ss_uv, sl_uv),
            ChunkIdiom::OuterHasSuffix { ss_uv, sl_uv } => (false, ss_uv, sl_uv),
            _ => return None,
        };
        if !self.heap.closure_with_stack(cid).is_empty()
            || self.ctx.scoped_chunks.contains(&outer_chunk)
        {
            return None;
        }
        let uv_slice = self.heap.closure_upvalues(cid);
        if let Some(u) = sl_uv
            && !self.is_builtin_val(*uv_slice.get(u as usize)?, BuiltinId::StringLength)
        {
            return None;
        }
        if let Some(u) = ss_uv
            && !self.is_builtin_val(*uv_slice.get(u as usize)?, BuiltinId::Substring)
        {
            return None;
        }
        let pat = if arg1.is_thunk() {
            self.force(arg1)?
        } else {
            arg1
        };
        if pat.tag() != ValueTag::String {
            return None;
        }
        let s_val = if arg2.is_thunk() {
            self.force(arg2)?
        } else {
            arg2
        };
        if s_val.tag() != ValueTag::String {
            return None;
        }
        let (ps, _) = self.heap.get_str(pat, self.ctx.interner)?;
        let (ss, _) = self.heap.get_str(s_val, self.ctx.interner)?;
        Some(Value::bool(if is_prefix {
            ss.as_bytes().starts_with(ps.as_bytes())
        } else {
            ss.as_bytes().ends_with(ps.as_bytes())
        }))
    }

    #[inline]
    fn try_exec_chunk_idiom(
        &mut self,
        cid: ClosureId,
        chunk_id: ChunkId,
        arg: Value,
    ) -> Option<Value> {
        let idiom = *self.ctx.chunk_idioms.get(chunk_id as usize)?;
        if !idiom.is_unary()
            || !self.heap.closure_with_stack(cid).is_empty()
            || self.ctx.scoped_chunks.contains(&chunk_id)
        {
            return None;
        }
        let uv_slice = self.heap.closure_upvalues(cid);
        let uv_len = uv_slice.len();
        if uv_len > 8 {
            return None;
        }
        let mut uv_buf = [Value::null(); 8];
        uv_buf[..uv_len].copy_from_slice(uv_slice);
        self.try_exec_chunk_idiom_raw(idiom, &uv_buf[..uv_len], arg)
    }

    #[cfg(feature = "jit")]
    fn try_call_value_jit_raw(
        &mut self,
        chunk_id: ChunkId,
        uvs: &[Value],
        arg: Value,
    ) -> ParValJitResult {
        if self.val_jit_depth >= 32 || self.ctx.scoped_chunks.contains(&chunk_id) {
            return ParValJitResult::NotApplicable;
        }
        let Some(vfn) = self.ctx.val_jit.and_then(|j| j.get(chunk_id)) else {
            return ParValJitResult::NotApplicable;
        };
        let prev_source = self.val_jit_cur_source_id;
        self.val_jit_cur_source_id = self
            .ctx
            .chunk_regs_source
            .get(chunk_id as usize)
            .map(|&(_, sid)| sid)
            .unwrap_or(0);
        self.val_jit_depth += 1;
        let res = jix_jit::ValueJitEngine::call_value_fn_readonly(vfn, self, uvs, arg);
        self.val_jit_depth -= 1;
        self.val_jit_cur_source_id = prev_source;
        match res {
            Some(v) => ParValJitResult::Value(v),
            None => ParValJitResult::Bailed,
        }
    }

    #[cfg(feature = "jit")]
    fn try_call_value_jit(
        &mut self,
        cid: ClosureId,
        chunk_id: ChunkId,
        arg: Value,
    ) -> ParValJitResult {
        if !self.heap.closure_with_stack(cid).is_empty() {
            return ParValJitResult::NotApplicable;
        }
        let uv_slice = self.heap.closure_upvalues(cid);
        let uv_len = uv_slice.len();
        let mut uv_stack = [Value::null(); 16];
        let mut uv_heap = Vec::new();
        let uvs: &[Value] = if uv_len <= uv_stack.len() {
            uv_stack[..uv_len].copy_from_slice(uv_slice);
            &uv_stack[..uv_len]
        } else {
            uv_heap.extend_from_slice(uv_slice);
            &uv_heap
        };
        self.try_call_value_jit_raw(chunk_id, uvs, arg)
    }

    fn call_value(&mut self, callee: Value, arg: Value) -> Option<Value> {
        if self.depth >= MAX_PAR_DEPTH {
            return None;
        }
        let callee = if callee.is_thunk() {
            self.force(callee)?
        } else {
            callee
        };
        match callee.tag() {
            ValueTag::Closure => {
                let cid = callee.as_closure()?;
                let next_chunk = self.heap.closure_chunk(cid);
                if let Some(val) = self.try_exec_chunk_idiom(cid, next_chunk, arg) {
                    return Some(val);
                }
                #[cfg(feature = "jit")]
                if let Some(jit_val) = self.try_call_jit(cid, next_chunk, arg) {
                    return Some(jit_val);
                }
                #[cfg(feature = "jit")]
                match self.try_call_value_jit(cid, next_chunk, arg) {
                    ParValJitResult::Value(jit_val) => return Some(jit_val),
                    // Never fall back to `run_chunk` after a Value-JIT bail: nested JIT frames
                    // would otherwise re-execute 2^D times on any leaf bail (e.g. FetchUrl/contention).
                    ParValJitResult::Bailed => return None,
                    ParValJitResult::NotApplicable => {}
                }
                self.depth += 1;
                let res = self.run_chunk(next_chunk, ParUpvalues::Closure(cid), Some(arg));
                self.depth -= 1;
                res
            }
            ValueTag::Builtin => {
                let (raw_id, partial_opt) = self.heap.resolve_builtin(callee)?;
                let bid = builtin_from_u16_fast(raw_id)?;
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
                    Some(Value::partial_builtin(raw_id, pid))
                } else {
                    self.exec_builtin(bid, &args_buf[..n])
                }
            }
            ValueTag::AttrSet => {
                let aid = callee.as_attrset()?;
                let functor = self.heap.attrset_get(aid, self.ctx.syms.functor)?;
                self.call_value2(functor, callee, arg)
            }
            _ => None,
        }
    }

    fn call_value2(&mut self, callee: Value, arg1: Value, arg2: Value) -> Option<Value> {
        let callee = if callee.is_thunk() {
            self.force(callee)?
        } else {
            callee
        };
        if callee.tag() == ValueTag::Builtin {
            let (raw_id, partial_opt) = self.heap.resolve_builtin(callee)?;
            let bid = builtin_from_u16_fast(raw_id)?;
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
                return self.exec_builtin(bid, &args_buf[..arity]);
            }
            if n + 2 < arity {
                args_buf[n] = arg1;
                args_buf[n + 1] = arg2;
                let pid = self.heap.alloc_partial_builtin(raw_id, &args_buf[..n + 2]);
                return Some(Value::partial_builtin(raw_id, pid));
            }
        }
        if let Some(outer_cid) = callee.as_closure() {
            let outer_chunk = self.heap.closure_chunk(outer_cid) as usize;
            if let Some(val) =
                self.try_exec_outer2_idiom(outer_cid, outer_chunk as ChunkId, arg1, arg2)
            {
                return Some(val);
            }
            if let Some(Some(plan)) = self.ctx.chunk_curried2.get(outer_chunk) {
                let inner_chunk = plan.inner_chunk;
                let uv_len = plan.sources.len();
                let empty_ws = self.heap.closure_with_stack(outer_cid).is_empty();
                if empty_ws
                    && let Some(&idiom) = self.ctx.chunk_idioms.get(inner_chunk as usize)
                    && idiom.is_unary()
                    && uv_len <= 8
                    && !self.ctx.scoped_chunks.contains(&inner_chunk)
                {
                    let outer_uvs = self.heap.closure_upvalues(outer_cid);
                    let mut uv_buf = [Value::null(); 8];
                    for (i, &src) in plan.sources.iter().enumerate() {
                        uv_buf[i] = if (src & 0x8000) != 0 {
                            outer_uvs[(src & 0x7FFF) as usize]
                        } else {
                            arg1
                        };
                    }
                    if let Some(val) = self.try_exec_chunk_idiom_raw(idiom, &uv_buf[..uv_len], arg2)
                    {
                        return Some(val);
                    }
                }
                #[cfg(feature = "jit")]
                if empty_ws
                    && self.val_jit_depth < 32
                    && !self.ctx.scoped_chunks.contains(&inner_chunk)
                    && self
                        .ctx
                        .val_jit
                        .is_some_and(|j| j.get(inner_chunk).is_some())
                {
                    let outer_uvs = self.heap.closure_upvalues(outer_cid);
                    let mut uv_stack = [Value::null(); 16];
                    let mut uv_heap = Vec::new();
                    let uvs: &[Value] = if uv_len <= uv_stack.len() {
                        for (i, &src) in plan.sources.iter().enumerate() {
                            uv_stack[i] = if (src & 0x8000) != 0 {
                                outer_uvs[(src & 0x7FFF) as usize]
                            } else {
                                arg1
                            };
                        }
                        &uv_stack[..uv_len]
                    } else {
                        uv_heap.reserve(uv_len);
                        for &src in plan.sources.iter() {
                            uv_heap.push(if (src & 0x8000) != 0 {
                                outer_uvs[(src & 0x7FFF) as usize]
                            } else {
                                arg1
                            });
                        }
                        &uv_heap
                    };
                    match self.try_call_value_jit_raw(inner_chunk, uvs, arg2) {
                        ParValJitResult::Value(val) => return Some(val),
                        ParValJitResult::Bailed => return None,
                        ParValJitResult::NotApplicable => {}
                    }
                }
                let outer_uvs = self.heap.closure_upvalues(outer_cid);
                let uv_base = self.fused_uv_stack.len();
                self.fused_uv_stack.reserve(uv_len);
                for &src in plan.sources.iter() {
                    let v = if (src & 0x8000) != 0 {
                        outer_uvs[(src & 0x7FFF) as usize]
                    } else {
                        arg1
                    };
                    self.fused_uv_stack.push(v);
                }
                self.depth += 1;
                let res = self.run_chunk(
                    inner_chunk,
                    ParUpvalues::Fused {
                        outer_cid,
                        uv_base: uv_base as u32,
                        uv_len: uv_len as u16,
                    },
                    Some(arg2),
                );
                self.depth -= 1;
                self.fused_uv_stack.truncate(uv_base);
                return res;
            }
        }
        let partial = self.call_value(callee, arg1)?;
        self.call_value(partial, arg2)
    }

    #[inline]
    fn make_call1_thunk(&self, func: Value, arg: Value) -> Value {
        let tid = self.heap.alloc_thunk_with_slice(
            self.ctx.call1_thunk_chunk,
            &[func, arg],
            ArenaSlice::empty(),
        );
        Value::thunk(tid)
    }

    #[inline]
    fn make_call2_thunk(&self, func: Value, arg1: Value, arg2: Value) -> Value {
        let tid = if let Some(key_sid) = arg1.as_plain_string() {
            self.heap
                .alloc_call2_str_thunk(self.ctx.call2_thunk_chunk, func, key_sid, arg2)
        } else {
            self.heap.alloc_thunk_with_slice(
                self.ctx.call2_thunk_chunk,
                &[func, arg1, arg2],
                ArenaSlice::empty(),
            )
        };
        Value::thunk(tid)
    }

    fn exec_builtin(&mut self, bid: BuiltinId, args: &[Value]) -> Option<Value> {
        let out = self.exec_builtin_inner(bid, args);
        if out.is_none() && self.debug && self.last_bail.is_empty() {
            self.note_bail(format_args!("builtin_fail:{bid:?}"));
        }
        out
    }

    fn exec_builtin_inner(&mut self, bid: BuiltinId, args: &[Value]) -> Option<Value> {
        match bid {
            BuiltinId::IsNull => Some(Value::bool(self.force(args[0])?.is_null())),
            BuiltinId::IsBool => Some(Value::bool(self.force(args[0])?.tag() == ValueTag::Bool)),
            BuiltinId::IsInt => Some(Value::bool(self.force(args[0])?.tag() == ValueTag::Int)),
            BuiltinId::IsFloat => Some(Value::bool(self.force(args[0])?.tag() == ValueTag::Float)),
            BuiltinId::IsString => {
                Some(Value::bool(self.force(args[0])?.tag() == ValueTag::String))
            }
            BuiltinId::IsPath => Some(Value::bool(self.force(args[0])?.tag() == ValueTag::Path)),
            BuiltinId::IsList => Some(Value::bool(self.force(args[0])?.tag() == ValueTag::List)),
            BuiltinId::IsAttrs => {
                Some(Value::bool(self.force(args[0])?.tag() == ValueTag::AttrSet))
            }
            BuiltinId::IsFunction => Some(Value::bool(self.force(args[0])?.is_function())),
            BuiltinId::TypeOf => {
                let v = self.force(args[0])?;
                Some(Value::string_plain(self.ctx.syms.type_name_sym(v.tag())))
            }
            BuiltinId::Seq => {
                self.force(args[0])?;
                self.force(args[1])
            }
            BuiltinId::Head => {
                let lid = self.force(args[0])?.as_list()?;
                let first = *self.heap.list(lid).first()?;
                self.force(first)
            }
            BuiltinId::Tail => {
                let lid = self.force(args[0])?.as_list()?;
                let tail = self.heap.alloc_list_tail(lid)?;
                Some(Value::list(tail))
            }
            BuiltinId::Length => {
                let lid = self.force(args[0])?.as_list()?;
                Some(Value::int_inline(self.heap.list(lid).len() as i64))
            }
            BuiltinId::ElemAt => {
                let lid = self.force(args[0])?.as_list()?;
                let idx = self.force(args[1])?.as_inline_int()?;
                let slice = self.heap.list(lid);
                if idx < 0 || (idx as usize) >= slice.len() {
                    return None;
                }
                let item = slice[idx as usize];
                self.force(item)
            }
            BuiltinId::Elem => {
                let target = self.force(args[0])?;
                let lid = self.force(args[1])?.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                for item in items {
                    let forced = self.force(item)?;
                    if self.values_equal(target, forced)? {
                        return Some(Value::bool(true));
                    }
                }
                Some(Value::bool(false))
            }
            BuiltinId::Map => {
                let f = args[0];
                let lid = self.force(args[1])?.as_list()?;
                let len = self.heap.list(lid).len();
                if len == 0 {
                    return Some(self.ctx.empty_list);
                }
                let mut out = Vec::with_capacity(len);
                for i in 0..len {
                    let item = self.heap.list(lid)[i];
                    out.push(self.make_call1_thunk(f, item));
                }
                Some(Value::list(self.heap.alloc_list(&out)))
            }
            BuiltinId::ConcatLists => {
                let lid = self.force(args[0])?.as_list()?;
                let outer_len = self.heap.list(lid).len();
                if outer_len == 0 {
                    return Some(self.ctx.empty_list);
                }
                let outer: Vec<Value> = self.heap.list(lid).to_vec();
                let mut out = Vec::new();
                let mut par_triggered = false;
                for (i, item) in outer.iter().copied().enumerate() {
                    let t0 =
                        (!par_triggered && self.par_nest_depth < 2 && i < 4 && outer_len >= 16)
                            .then(std::time::Instant::now);
                    let sub_lid = self.force(item)?.as_list()?;
                    out.extend_from_slice(self.heap.list(sub_lid));
                    if let Some(start) = t0
                        && Vm::should_parallel_force(
                            outer_len - i,
                            start.elapsed().as_nanos() as u64,
                        )
                    {
                        par_triggered = true;
                        let pending: Vec<Value> = outer[i + 1..]
                            .iter()
                            .copied()
                            .filter(|v| {
                                v.as_thunk()
                                    .is_some_and(|tid| self.heap.is_thunk_unevaluated(tid))
                            })
                            .collect();
                        if pending.len() >= 8 {
                            self.par_fanout_nested(&pending, ParWorkMode::Whnf);
                        }
                    }
                }
                if out.is_empty() {
                    Some(self.ctx.empty_list)
                } else {
                    Some(Value::list(self.heap.alloc_list(&out)))
                }
            }
            BuiltinId::ConcatMap => {
                let f = self.force(args[0])?;
                let lid = self.force(args[1])?.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                let mut out = Vec::new();
                for item in items {
                    let mapped = self.call_value(f, item)?;
                    let sub_lid = self.force(mapped)?.as_list()?;
                    out.extend_from_slice(self.heap.list(sub_lid));
                }
                if out.is_empty() {
                    Some(self.ctx.empty_list)
                } else {
                    Some(Value::list(self.heap.alloc_list(&out)))
                }
            }
            BuiltinId::Filter => {
                let pred = self.force(args[0])?;
                let lid = self.force(args[1])?.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                let mut out = Vec::new();
                for item in items {
                    let res = self.call_value(pred, item)?;
                    let b = self.force(res)?.as_bool()?;
                    if b {
                        out.push(item);
                    }
                }
                if out.is_empty() {
                    Some(self.ctx.empty_list)
                } else {
                    Some(Value::list(self.heap.alloc_list(&out)))
                }
            }
            BuiltinId::All => {
                let pred = self.force(args[0])?;
                let lid = self.force(args[1])?.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                for item in items {
                    let res = self.call_value(pred, item)?;
                    if !self.force(res)?.as_bool()? {
                        return Some(Value::bool(false));
                    }
                }
                Some(Value::bool(true))
            }
            BuiltinId::Any => {
                let pred = self.force(args[0])?;
                let lid = self.force(args[1])?.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                for item in items {
                    let res = self.call_value(pred, item)?;
                    if self.force(res)?.as_bool()? {
                        return Some(Value::bool(true));
                    }
                }
                Some(Value::bool(false))
            }
            BuiltinId::FoldlStrict => {
                let op = self.force(args[0])?;
                let mut acc = self.force(args[1])?;
                let lid = self.force(args[2])?.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                for item in items {
                    let next = self.call_value2(op, acc, item)?;
                    acc = self.force(next)?;
                }
                Some(acc)
            }
            BuiltinId::GenList => {
                let f = args[0];
                let n = self.force(args[1])?.as_inline_int()?;
                if n < 0 {
                    return None;
                }
                let n = n as usize;
                if n == 0 {
                    return Some(self.ctx.empty_list);
                }
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    out.push(self.make_call1_thunk(f, Value::int_inline(i as i64)));
                }
                Some(Value::list(self.heap.alloc_list(&out)))
            }
            BuiltinId::HasAttr => {
                let k_val = self.force(args[0])?;
                let (key, _) = self.heap.get_string(k_val, self.ctx.interner)?;
                let aid = self.force(args[1])?.as_attrset()?;
                Some(Value::bool(self.heap.attrset_contains_key(aid, key)))
            }
            BuiltinId::GetAttr => {
                let k_val = self.force(args[0])?;
                let (key, _) = self.heap.get_string(k_val, self.ctx.interner)?;
                let aid = self.force(args[1])?.as_attrset()?;
                let v = self.heap.attrset_get(aid, key)?;
                self.force(v)
            }
            BuiltinId::AttrNames => {
                let aid = self.force(args[0])?.as_attrset()?;
                let ks = self.heap.attrset_keys_readonly(aid);
                if ks.is_empty() {
                    return Some(self.ctx.empty_list);
                }
                let mut keys: Vec<StringId> = ks.to_vec();
                let interner = self.ctx.interner;
                keys.sort_unstable_by(|&a, &b| interner.resolve(a).cmp(interner.resolve(b)));
                let vals: Vec<Value> = keys.into_iter().map(Value::string_plain).collect();
                Some(Value::list(self.heap.alloc_list(&vals)))
            }
            BuiltinId::AttrValues => {
                let aid = self.force(args[0])?.as_attrset()?;
                let (_, ks, vs) = self.heap.attrset_flat_slices(aid);
                if ks.is_empty() {
                    return Some(self.ctx.empty_list);
                }
                let mut pairs: Vec<(StringId, Value)> =
                    ks.iter().copied().zip(vs.iter().copied()).collect();
                let interner = self.ctx.interner;
                pairs.sort_unstable_by(|&(a, _), &(b, _)| {
                    interner.resolve(a).cmp(interner.resolve(b))
                });
                let vals: Vec<Value> = pairs.into_iter().map(|(_, v)| v).collect();
                Some(Value::list(self.heap.alloc_list(&vals)))
            }
            BuiltinId::MapAttrs => {
                let f = args[0];
                let aid = self.force(args[1])?.as_attrset()?;
                let (key_table, ks, vs) = self.heap.attrset_flat_slices(aid);
                if ks.is_empty() {
                    return Some(self.ctx.empty_attrset);
                }
                let mut new_vals = Vec::with_capacity(ks.len());
                for (&k, &v) in ks.iter().zip(vs.iter()) {
                    new_vals.push(self.make_call2_thunk(f, Value::string_plain(k), v));
                }
                let res = self.heap.alloc_attrset_with_keys(key_table, &new_vals);
                self.record_origin(res, AttrSetOrigin::derived(aid));
                Some(Value::attrset(res))
            }
            BuiltinId::IntersectAttrs => {
                let a = self.force(args[0])?.as_attrset()?;
                let b = self.force(args[1])?.as_attrset()?;
                let res = self.heap.attrset_intersect(a, b);
                if res != b {
                    self.record_origin(res, AttrSetOrigin::derived(b));
                }
                Some(Value::attrset(res))
            }
            BuiltinId::RemoveAttrs => {
                let aid = self.force(args[0])?.as_attrset()?;
                let lid = self.force(args[1])?.as_list()?;
                let raw: Vec<Value> = self.heap.list(lid).to_vec();
                let mut rem = Vec::with_capacity(raw.len());
                for v in raw {
                    let fv = self.force(v)?;
                    let (sid, _) = self.heap.get_string(fv, self.ctx.interner)?;
                    rem.push(sid);
                }
                rem.sort_unstable();
                rem.dedup();
                let res = self.heap.attrset_remove_sorted(aid, &rem);
                if res != aid {
                    self.record_origin(res, AttrSetOrigin::derived(aid));
                }
                Some(Value::attrset(res))
            }
            BuiltinId::CatAttrs => {
                let k_val = self.force(args[0])?;
                let (key, _) = self.heap.get_string(k_val, self.ctx.interner)?;
                let lid = self.force(args[1])?.as_list()?;
                let sets: Vec<Value> = self.heap.list(lid).to_vec();
                let mut out = Vec::new();
                for s in sets {
                    let aid = self.force(s)?.as_attrset()?;
                    if let Some(v) = self.heap.attrset_get(aid, key) {
                        out.push(v);
                    }
                }
                Some(Value::list(self.heap.alloc_list(&out)))
            }
            BuiltinId::ZipAttrsWith => {
                let f = args[0];
                let lid = self.force(args[1])?.as_list()?;
                let sets: Vec<Value> = self.heap.list(lid).to_vec();
                if sets.is_empty() {
                    return Some(self.ctx.empty_attrset);
                }
                if sets.len() == 1 {
                    let aid = self.force(sets[0])?.as_attrset()?;
                    let (key_table, ks, vs) = self.heap.attrset_flat_slices(aid);
                    if ks.is_empty() {
                        return Some(self.ctx.empty_attrset);
                    }
                    let mut new_vals = Vec::with_capacity(ks.len());
                    for (&k, &v) in ks.iter().zip(vs.iter()) {
                        let list_v = Value::list(self.heap.alloc_list(&[v]));
                        new_vals.push(self.make_call2_thunk(f, Value::string_plain(k), list_v));
                    }
                    return Some(Value::attrset(
                        self.heap.alloc_attrset_with_keys(key_table, &new_vals),
                    ));
                }
                enum ZB {
                    One(Value),
                    Two(Value, Value),
                    Many(Vec<Value>),
                }
                let mut by_key: FxHashMap<StringId, ZB> =
                    FxHashMap::with_capacity_and_hasher(16, FxBuildHasher);
                let num_sets = sets.len();
                let mut par_triggered = false;
                for (i, s) in sets.iter().copied().enumerate() {
                    let t0 = (!par_triggered && self.par_nest_depth < 2 && i < 4 && num_sets >= 16)
                        .then(std::time::Instant::now);
                    let aid = self.force(s)?.as_attrset()?;
                    let (_, ks, vs) = self.heap.attrset_flat_slices(aid);
                    for (&k, &v) in ks.iter().zip(vs.iter()) {
                        match by_key.entry(k) {
                            std::collections::hash_map::Entry::Vacant(e) => {
                                e.insert(ZB::One(v));
                            }
                            std::collections::hash_map::Entry::Occupied(mut e) => match e.get_mut()
                            {
                                ZB::One(v0) => {
                                    let v0 = *v0;
                                    *e.get_mut() = ZB::Two(v0, v);
                                }
                                ZB::Two(v0, v1) => {
                                    let (v0, v1) = (*v0, *v1);
                                    *e.get_mut() = ZB::Many(vec![v0, v1, v]);
                                }
                                ZB::Many(vec) => vec.push(v),
                            },
                        }
                    }
                    if let Some(start) = t0
                        && Vm::should_parallel_force(
                            num_sets - i,
                            start.elapsed().as_nanos() as u64,
                        )
                    {
                        par_triggered = true;
                        let pending: Vec<Value> = sets[i + 1..]
                            .iter()
                            .copied()
                            .filter(|v| {
                                v.as_thunk()
                                    .is_some_and(|tid| self.heap.is_thunk_unevaluated(tid))
                            })
                            .collect();
                        if pending.len() >= 8 {
                            self.par_fanout_nested(&pending, ParWorkMode::Whnf);
                        }
                    }
                }
                let mut entries = Vec::with_capacity(by_key.len());
                for (key, bucket) in by_key {
                    let list_id = match bucket {
                        ZB::One(v0) => self.heap.alloc_list(&[v0]),
                        ZB::Two(v0, v1) => self.heap.alloc_list(&[v0, v1]),
                        ZB::Many(vals) => self.heap.alloc_list(&vals),
                    };
                    entries.push(AttrEntry {
                        key,
                        value: self.make_call2_thunk(
                            f,
                            Value::string_plain(key),
                            Value::list(list_id),
                        ),
                    });
                }
                Some(Value::attrset(self.heap.alloc_attrset(entries)))
            }
            BuiltinId::ListToAttrs => {
                let lid = self.force(args[0])?.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                let name_sym = self.ctx.syms.name;
                let value_sym = self.ctx.syms.value;
                let mut seen = FxHashSet::with_capacity_and_hasher(items.len(), FxBuildHasher);
                let mut entries = Vec::with_capacity(items.len());
                let mut elem_origins = Vec::with_capacity(items.len());
                let n_items = items.len();
                let mut par_triggered = false;
                for (i, item) in items.iter().copied().enumerate() {
                    let t0 = (!par_triggered && self.par_nest_depth < 2 && i < 4 && n_items >= 24)
                        .then(std::time::Instant::now);
                    let aid = self.force(item)?.as_attrset()?;
                    if let Some(start) = t0
                        && Vm::should_parallel_force(n_items - i, start.elapsed().as_nanos() as u64)
                    {
                        par_triggered = true;
                        let pending: Vec<Value> = items[i + 1..]
                            .iter()
                            .copied()
                            .filter(|v| {
                                v.as_thunk()
                                    .is_some_and(|tid| self.heap.is_thunk_unevaluated(tid))
                            })
                            .collect();
                        if pending.len() >= 12 {
                            self.par_fanout_nested(&pending, ParWorkMode::Whnf);
                        }
                    }
                    let n_val = self.heap.attrset_get(aid, name_sym)?;
                    let n_forced = self.force(n_val)?;
                    let (key, _) = self.heap.get_string(n_forced, self.ctx.interner)?;
                    if !seen.insert(key) {
                        continue;
                    }
                    let v_val = self.heap.attrset_get(aid, value_sym)?;
                    elem_origins.push((key, aid));
                    entries.push(AttrEntry { key, value: v_val });
                }
                let res = self.heap.alloc_attrset(entries);
                if !elem_origins.is_empty() {
                    self.heap.mark_attrset_worker_origin(res);
                    self.local_list_to_attrs_origins
                        .push((res, elem_origins.into_boxed_slice()));
                }
                Some(Value::attrset(res))
            }
            BuiltinId::ConcatStringsSep => {
                let sep_v = self.force(args[0])?;
                let (sep_owned, mut ctx) = {
                    let (s, c) = self.heap.get_str(sep_v, self.ctx.interner)?;
                    (s.to_owned(), c)
                };
                let lid = self.force(args[1])?.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                let n_items = items.len();
                let mut out = String::new();
                let mut par_triggered = false;
                for (i, item) in items.iter().copied().enumerate() {
                    let t0 = (!par_triggered && self.par_nest_depth < 2 && i < 4 && n_items >= 12)
                        .then(std::time::Instant::now);
                    if i > 0 {
                        out.push_str(&sep_owned);
                    }
                    let v = self.force(item)?;
                    if let Some((s, pctx)) = self.heap.get_str(v, self.ctx.interner) {
                        out.push_str(s);
                        ctx = self.ctx_merge(ctx, pctx);
                    } else {
                        let (part, pctx) = self.par_coerce_to_string_opts(v, false, true)?;
                        ctx = self.ctx_merge(ctx, pctx);
                        out.push_str(&part);
                    }
                    if let Some(start) = t0
                        && Vm::should_parallel_force(n_items - i, start.elapsed().as_nanos() as u64)
                    {
                        par_triggered = true;
                        let pending: Vec<Value> = items[i + 1..]
                            .iter()
                            .copied()
                            .filter(|v| {
                                v.as_thunk()
                                    .is_some_and(|tid| self.heap.is_thunk_unevaluated(tid))
                                    || v.as_attrset().is_some()
                            })
                            .collect();
                        if pending.len() >= 6 {
                            self.par_fanout_nested(
                                &pending,
                                ParWorkMode::CoerceStr {
                                    coerce_more: false,
                                    copy_to_store: true,
                                },
                            );
                        }
                    }
                }
                Some(self.heap.make_str(&out, ctx, self.ctx.interner))
            }
            BuiltinId::StringLength => {
                let v = self.force(args[0])?;
                if let Some((s, _)) = self.heap.get_str(v, self.ctx.interner) {
                    return Some(Value::int_inline(s.len() as i64));
                }
                let (s, _) = self.par_coerce_to_string_opts(v, false, true)?;
                Some(Value::int_inline(s.len() as i64))
            }
            BuiltinId::Substring => {
                let start = self.force(args[0])?.as_inline_int()?;
                let len = self.force(args[1])?.as_inline_int()?;
                let s_val = self.force(args[2])?;
                if let Some((s, ctx)) = self.heap.get_str(s_val, self.ctx.interner) {
                    if start < 0 {
                        return None;
                    }
                    let start_u = start as usize;
                    let bytes = s.as_bytes();
                    if start_u >= bytes.len() {
                        return Some(self.heap.make_str("", ctx, self.ctx.interner));
                    }
                    let end = if len < 0 {
                        bytes.len()
                    } else {
                        start_u.saturating_add(len as usize).min(bytes.len())
                    };
                    if start_u == 0 && end == bytes.len() {
                        return Some(s_val);
                    }
                    let slice = std::str::from_utf8(&bytes[start_u..end]).unwrap_or("");
                    return Some(self.heap.make_str(slice, ctx, self.ctx.interner));
                }
                let (s, ctx) = self.par_coerce_to_string_opts(s_val, false, true)?;
                if start < 0 {
                    return None;
                }
                let start_u = start as usize;
                let bytes = s.as_bytes();
                let slice = if start_u >= bytes.len() {
                    ""
                } else if len < 0 {
                    std::str::from_utf8(&bytes[start_u..]).unwrap_or("")
                } else {
                    let end = start_u.saturating_add(len as usize).min(bytes.len());
                    std::str::from_utf8(&bytes[start_u..end]).unwrap_or("")
                };
                Some(self.heap.make_str(slice, ctx, self.ctx.interner))
            }
            BuiltinId::AddErrorContext => self.force(args[1]),
            BuiltinId::FunctionArgs => {
                let f = self.force(args[0])?;
                match f.tag() {
                    ValueTag::Closure => {
                        let cid = f.as_closure()?;
                        let chunk_id = self.heap.closure_chunk(cid);
                        let cref = self.resolve_chunk(chunk_id);
                        let chunk = cref.chunk(self.ctx);
                        match &chunk.param {
                            Some(ParamSpec::Pattern { formals, .. }) => {
                                let entries: Vec<AttrEntry> = formals
                                    .iter()
                                    .map(|fp| AttrEntry {
                                        key: fp.name,
                                        value: Value::bool(fp.has_default),
                                    })
                                    .collect();
                                let aid = self.heap.alloc_attrset(entries);
                                self.record_origin(aid, AttrSetOrigin::function_args(chunk_id));
                                Some(Value::attrset(aid))
                            }
                            _ => Some(self.ctx.empty_attrset),
                        }
                    }
                    ValueTag::Builtin => {
                        if let Some((bid, _)) = self.heap.resolve_builtin(f)
                            && bid == BuiltinId::Derivation as u16
                        {
                            let aid = self.heap.alloc_attrset_sorted(&[AttrEntry {
                                key: self.ctx.syms.outputs,
                                value: Value::bool(true),
                            }]);
                            Some(Value::attrset(aid))
                        } else {
                            Some(self.ctx.empty_attrset)
                        }
                    }
                    ValueTag::AttrSet => {
                        let aid = f.as_attrset()?;
                        let functor = self.heap.attrset_get(aid, self.ctx.syms.functor)?;
                        let applied = self.call_value(functor, f)?;
                        self.exec_builtin(BuiltinId::FunctionArgs, &[applied])
                    }
                    _ => None,
                }
            }
            BuiltinId::ReadDir => {
                let v = self.force(args[0])?;
                let pstr = if let Some(pid) = v.as_path() {
                    self.heap.path(pid).to_owned()
                } else if let Some((s, _)) = self.heap.get_str(v, self.ctx.interner) {
                    s.to_owned()
                } else {
                    return None;
                };
                let pbuf = PathBuf::from(&pstr);
                let is_store = pstr.starts_with("/nix/store/");
                if is_store && let Some(cached) = self.ctx.readdir_cache.get(&pbuf) {
                    let entries: Vec<AttrEntry> = cached
                        .iter()
                        .map(|&(key, kind_sym)| AttrEntry {
                            key,
                            value: Value::string_plain(kind_sym),
                        })
                        .collect();
                    return Some(Value::attrset(self.heap.alloc_attrset(entries)));
                }
                if is_store
                    && let Some((_, cached)) = self.shared.new_readdirs.read().unwrap().get(&pbuf)
                {
                    let entries: Vec<AttrEntry> = cached
                        .iter()
                        .map(|&(key, kind_sym)| AttrEntry {
                            key,
                            value: Value::string_plain(kind_sym),
                        })
                        .collect();
                    return Some(Value::attrset(self.heap.alloc_attrset(entries)));
                }
                if is_store
                    && let Some(reader) = self.ctx.l15_reader
                    && let Some(cached_entries) = reader.get_readdir(&pstr)
                {
                    self.local_l15_rd_hits += 1;
                    let mut interned: Vec<(StringId, StringId)> =
                        Vec::with_capacity(cached_entries.len());
                    let mut entries: Vec<AttrEntry> = Vec::with_capacity(cached_entries.len());
                    for (name, kind_u8) in cached_entries {
                        let k = self.par_intern(&name);
                        let v_sym = match kind_u8 {
                            jix_cache::DIR_KIND_DIRECTORY => self.ctx.syms.dir_directory,
                            jix_cache::DIR_KIND_REGULAR => self.ctx.syms.dir_regular,
                            jix_cache::DIR_KIND_SYMLINK => self.ctx.syms.dir_symlink,
                            _ => self.ctx.syms.dir_unknown,
                        };
                        interned.push((k, v_sym));
                        entries.push(AttrEntry {
                            key: k,
                            value: Value::string_plain(v_sym),
                        });
                    }
                    self.shared
                        .new_readdirs
                        .write()
                        .unwrap()
                        .entry(pbuf.clone())
                        .or_insert((true, interned));
                    self.local_traced_store_dirs.push(pbuf);
                    return Some(Value::attrset(self.heap.alloc_attrset(entries)));
                }
                let host = self.resolve_readable_host_path(&pbuf)?;
                let raw_entries = read_dir_entries_filtered(&host, None).ok()?;
                let mut interned: Vec<(StringId, StringId)> = Vec::with_capacity(raw_entries.len());
                let mut entries: Vec<AttrEntry> = Vec::with_capacity(raw_entries.len());
                for (name, kind) in raw_entries {
                    let k = self.par_intern(&name);
                    let v_sym = self.par_intern(&kind);
                    interned.push((k, v_sym));
                    entries.push(AttrEntry {
                        key: k,
                        value: Value::string_plain(v_sym),
                    });
                }
                if is_store {
                    self.shared
                        .new_readdirs
                        .write()
                        .unwrap()
                        .entry(pbuf.clone())
                        .or_insert((false, interned));
                    self.local_traced_store_dirs.push(pbuf);
                } else {
                    self.local_traced_local_dirs.push(host);
                }
                Some(Value::attrset(self.heap.alloc_attrset(entries)))
            }
            BuiltinId::Partition => {
                let pred = self.force(args[0])?;
                let lid = self.force(args[1])?.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                let mut right = Vec::new();
                let mut wrong = Vec::new();
                for item in items {
                    let keep = self.call_value(pred, item)?;
                    let keep = self.force(keep)?.as_bool()?;
                    if keep {
                        right.push(item);
                    } else {
                        wrong.push(item);
                    }
                }
                let r_list = Value::list(self.heap.alloc_list(&right));
                let w_list = Value::list(self.heap.alloc_list(&wrong));
                let aid = self.heap.alloc_attrset(vec![
                    AttrEntry {
                        key: self.ctx.syms.right,
                        value: r_list,
                    },
                    AttrEntry {
                        key: self.ctx.syms.wrong,
                        value: w_list,
                    },
                ]);
                Some(Value::attrset(aid))
            }
            BuiltinId::BaseNameOf => {
                let v = self.force(args[0])?;
                let (s, ctx) = if let Some((s, c)) = self.heap.get_str(v, self.ctx.interner) {
                    (s, c)
                } else {
                    let pid = v.as_path()?;
                    (self.heap.path(pid), 0u32)
                };
                let trimmed = s.trim_end_matches('/');
                let base = match trimmed.rfind('/') {
                    Some(i) => &trimmed[i + 1..],
                    None => trimmed,
                };
                Some(self.heap.make_str(base, ctx, self.ctx.interner))
            }
            BuiltinId::DirOf => {
                let v = self.force(args[0])?;
                if let Some(pid) = v.as_path() {
                    let s = self.heap.path(pid);
                    let dir = match s.rfind('/') {
                        Some(0) => "/",
                        Some(i) => &s[..i],
                        None => ".",
                    };
                    Some(Value::path(self.heap.alloc_path(dir)))
                } else if let Some((s, ctx)) = self.heap.get_str(v, self.ctx.interner) {
                    let dir = match s.rfind('/') {
                        Some(0) => "/",
                        Some(i) => &s[..i],
                        None => ".",
                    };
                    Some(self.heap.make_str(dir, ctx, self.ctx.interner))
                } else {
                    None
                }
            }
            BuiltinId::ToString => {
                let (s, ctx) = self.par_coerce_to_string_opts(args[0], true, false)?;
                Some(self.heap.make_str(&s, ctx, self.ctx.interner))
            }
            BuiltinId::Import => self.par_import_val(args[0]),
            BuiltinId::GetEnv => {
                let sv = self.force(args[0])?;
                let (s, _) = self.heap.get_str(sv, self.ctx.interner)?;
                let val = std::env::var(s).unwrap_or_default();
                Some(self.heap.make_str(&val, 0, self.ctx.interner))
            }
            BuiltinId::UnsafeGetAttrPos => {
                let kv = self.force(args[0])?;
                let (key_sid, _) = self.heap.get_string(kv, self.ctx.interner)?;
                let aid = self.force(args[1])?.as_attrset()?;
                if self.heap.attrset_get(aid, key_sid).is_none() {
                    return Some(Value::null());
                }
                self.par_lookup_attr_pos(aid, key_sid)
            }
            BuiltinId::Derivation => self.par_exec_derivation_native(args[0]),
            BuiltinId::DerivationStrict => self.par_exec_derivation_strict(args[0]),
            BuiltinId::ToFile => {
                let nv = self.force(args[0])?;
                let (name_s, _) = self.heap.get_str(nv, self.ctx.interner)?;
                let name = name_s.to_owned();
                let cv = self.force(args[1])?;
                let (content_s, ctx) = self.heap.get_str(cv, self.ctx.interner)?;
                let content = content_s.to_owned();
                let ctx_elems = self.ctx_get_vec(ctx);
                let mut refs: Vec<String> = Vec::new();
                for el in &ctx_elems {
                    match *el {
                        ContextElement::Plain(s) => {
                            refs.push(self.ctx.interner.resolve(s).to_owned());
                        }
                        _ => return None,
                    }
                }
                refs.sort();
                refs.dedup();
                let kind_prefix = if refs.is_empty() {
                    "text".to_owned()
                } else {
                    format!("text:{}", refs.join(":"))
                };
                let digest = sha256_hex(content.as_bytes());
                let store_path = make_store_path("/nix/store", &kind_prefix, &digest, &name);
                self.local_pending_text_files.push(PendingTextFile {
                    store_path: store_path.clone(),
                    name,
                    content,
                    refs,
                });
                let sid = self.ctx.interner.intern(&store_path);
                let mut elems: BTreeSet<ContextElement> = ctx_elems.into_iter().collect();
                elems.insert(ContextElement::Plain(sid));
                let new_ctx = self.ctx_intern(elems);
                Some(self.heap.make_string(sid, new_ctx))
            }
            BuiltinId::PathExists => {
                let pstr = self.extract_store_path_str(args[0])?;
                let path = Path::new(&pstr);
                let host = self.resolve_immutable_store_host(path)?;
                let exists = if let Some(&cached) = self.ctx.store_exists_cache.get(path) {
                    cached
                } else if let Some(&cached) = self.shared.new_store_exists.read().unwrap().get(path)
                {
                    cached
                } else {
                    let ex = std::fs::symlink_metadata(&host).is_ok();
                    self.shared
                        .new_store_exists
                        .write()
                        .unwrap()
                        .insert(path.to_path_buf(), ex);
                    ex
                };
                self.local_traced_store_files.push(path.to_path_buf());
                Some(Value::bool(exists))
            }
            BuiltinId::ReadFile => {
                let v = self.force(args[0])?;
                let pstr = if let Some(pid) = v.as_path() {
                    self.heap.path(pid).to_owned()
                } else if let Some((s, _)) = self.heap.get_str(v, self.ctx.interner) {
                    s.to_owned()
                } else {
                    return None;
                };
                let path = Path::new(&pstr);
                let host = self.resolve_readable_host_path(path)?;
                let text = std::fs::read_to_string(&host).ok()?;
                if pstr.starts_with("/nix/store/") {
                    self.local_traced_store_files.push(path.to_path_buf());
                } else {
                    self.local_traced_local_files.push(host);
                }
                Some(self.heap.make_str(&text, 0, self.ctx.interner))
            }
            BuiltinId::ReplaceStrings => {
                let from_lid = self.force(args[0])?.as_list()?;
                let to_lid = self.force(args[1])?.as_list()?;
                let inp_v = self.force(args[2])?;
                let (inp_s, mut ctx) = self.heap.get_str(inp_v, self.ctx.interner)?;
                let input = inp_s.to_owned();
                let from_vals: Vec<Value> = self.heap.list(from_lid).to_vec();
                let to_vals: Vec<Value> = self.heap.list(to_lid).to_vec();
                if from_vals.len() != to_vals.len() {
                    return None;
                }
                let mut from_strs = Vec::with_capacity(from_vals.len());
                for fv in from_vals {
                    let f = self.force(fv)?;
                    let (s, _) = self.heap.get_str(f, self.ctx.interner)?;
                    from_strs.push(s.to_owned());
                }
                let mut to_cache: Vec<Option<(String, u32)>> = vec![None; to_vals.len()];
                let mut out = String::with_capacity(input.len());
                let mut pos = 0usize;
                while pos <= input.len() {
                    let mut matched = false;
                    for (idx, pat) in from_strs.iter().enumerate() {
                        if input[pos..].starts_with(pat.as_str()) {
                            if to_cache[idx].is_none() {
                                let tv = self.force(to_vals[idx])?;
                                let (ts, tctx) = self.heap.get_str(tv, self.ctx.interner)?;
                                to_cache[idx] = Some((ts.to_owned(), tctx));
                            }
                            let (rep, rctx) = to_cache[idx].as_ref().unwrap();
                            out.push_str(rep);
                            ctx = self.ctx_merge(ctx, *rctx);
                            if pat.is_empty() {
                                if pos < input.len() {
                                    let ch = input[pos..].chars().next().unwrap();
                                    out.push(ch);
                                    pos += ch.len_utf8();
                                } else {
                                    pos += 1;
                                }
                            } else {
                                pos += pat.len();
                            }
                            matched = true;
                            break;
                        }
                    }
                    if !matched {
                        if pos < input.len() {
                            let ch = input[pos..].chars().next().unwrap();
                            out.push(ch);
                            pos += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                }
                Some(self.heap.make_str(&out, ctx, self.ctx.interner))
            }
            BuiltinId::Match => {
                let pv = self.force(args[0])?;
                let (pat_sid, _) = self.heap.get_string(pv, self.ctx.interner)?;
                let tv = self.force(args[1])?;
                let (text, ctx) = self.heap.get_str(tv, self.ctx.interner)?;
                if pat_sid == self.ctx.syms.pat_nix_ident {
                    let bytes = text.as_bytes();
                    let ok = !bytes.is_empty()
                        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
                        && bytes[1..].iter().all(|&b| {
                            b.is_ascii_alphanumeric() || matches!(b, b'_' | b'\'' | b'-')
                        });
                    return Some(if ok {
                        self.ctx.empty_list
                    } else {
                        Value::null()
                    });
                }
                if pat_sid == self.ctx.syms.pat_angle_placeholder {
                    let bytes = text.as_bytes();
                    if bytes.len() >= 2
                        && bytes[0] == b'<'
                        && bytes[bytes.len() - 1] == b'>'
                        && !bytes[1..bytes.len() - 1].contains(&b'\n')
                    {
                        let inner_val =
                            self.heap
                                .make_str(&text[1..text.len() - 1], ctx, self.ctx.interner);
                        return Some(Value::list(self.heap.alloc_list(&[inner_val])));
                    }
                    return Some(Value::null());
                }
                let text_owned = text.to_owned();
                let re = self.get_or_compile_regex(pat_sid, true)?;
                let Some(caps) = re.captures(&text_owned) else {
                    return Some(Value::null());
                };
                let mut groups = Vec::with_capacity(caps.len().saturating_sub(1));
                for i in 1..caps.len() {
                    match caps.get(i) {
                        Some(m) => {
                            groups.push(self.heap.make_str(m.as_str(), ctx, self.ctx.interner));
                        }
                        None => groups.push(Value::null()),
                    }
                }
                Some(Value::list(self.heap.alloc_list(&groups)))
            }
            BuiltinId::Split => {
                let pv = self.force(args[0])?;
                let (pat_sid, _) = self.heap.get_string(pv, self.ctx.interner)?;
                let tv = self.force(args[1])?;
                let (text_s, ctx) = self.heap.get_str(tv, self.ctx.interner)?;
                let text = text_s.to_owned();
                let re = self.get_or_compile_regex(pat_sid, false)?;
                let mut out = Vec::new();
                let mut last_end = 0usize;
                let mut last_was_nonempty_at_end = false;
                for caps in re.captures_iter(&text) {
                    let whole = caps.get(0).unwrap();
                    out.push(self.heap.make_str(
                        &text[last_end..whole.start()],
                        ctx,
                        self.ctx.interner,
                    ));
                    let mut groups = Vec::with_capacity(caps.len().saturating_sub(1));
                    for i in 1..caps.len() {
                        match caps.get(i) {
                            Some(m) => {
                                groups.push(self.heap.make_str(m.as_str(), ctx, self.ctx.interner));
                            }
                            None => groups.push(Value::null()),
                        }
                    }
                    out.push(Value::list(self.heap.alloc_list(&groups)));
                    last_end = whole.end();
                    last_was_nonempty_at_end =
                        whole.end() == text.len() && whole.start() < whole.end();
                }
                if last_end <= text.len() && !(last_was_nonempty_at_end && last_end == text.len()) {
                    out.push(
                        self.heap
                            .make_str(&text[last_end..], ctx, self.ctx.interner),
                    );
                } else if last_was_nonempty_at_end {
                    let empty = self.ctx.interner.intern("");
                    out.push(self.heap.make_string(empty, ctx));
                }
                Some(Value::list(self.heap.alloc_list(&out)))
            }
            BuiltinId::CompareVersions => {
                let av = self.force(args[0])?;
                let bv = self.force(args[1])?;
                let (sa, _) = self.heap.get_str(av, self.ctx.interner)?;
                let (sb, _) = self.heap.get_str(bv, self.ctx.interner)?;
                let cmp = compare_versions(sa, sb);
                Some(Value::int_inline(cmp))
            }
            BuiltinId::ParseDrvName => {
                let sv = self.force(args[0])?;
                let (s, _) = self.heap.get_str(sv, self.ctx.interner)?;
                let (name, ver) = parse_drv_name(s);
                let name_v = self.heap.make_str(&name, 0, self.ctx.interner);
                let ver_v = self.heap.make_str(&ver, 0, self.ctx.interner);
                let version_sym = self.ctx.interner.intern("version");
                Some(Value::attrset(self.heap.alloc_attrset(vec![
                    AttrEntry {
                        key: self.ctx.syms.name,
                        value: name_v,
                    },
                    AttrEntry {
                        key: version_sym,
                        value: ver_v,
                    },
                ])))
            }
            BuiltinId::SplitVersion => {
                let sv = self.force(args[0])?;
                let (s, _) = self.heap.get_str(sv, self.ctx.interner)?;
                let parts: Vec<Value> = split_version(s)
                    .into_iter()
                    .map(|p| self.heap.make_str(&p, 0, self.ctx.interner))
                    .collect();
                Some(Value::list(self.heap.alloc_list(&parts)))
            }
            BuiltinId::HashString => {
                let av = self.force(args[0])?;
                let dv = self.force(args[1])?;
                let (algo, _) = self.heap.get_str(av, self.ctx.interner)?;
                let (data, _) = self.heap.get_str(dv, self.ctx.interner)?;
                let hex = match algo {
                    "md5" => md5_hex(data.as_bytes()),
                    "sha1" => sha1_hex(data.as_bytes()),
                    "sha256" => sha256_hex(data.as_bytes()),
                    "sha512" => sha512_hex(data.as_bytes()),
                    _ => return None,
                };
                Some(Value::string_plain(self.ctx.interner.intern(&hex)))
            }
            BuiltinId::Placeholder => {
                let ov = self.force(args[0])?;
                let (os, _) = self.heap.get_str(ov, self.ctx.interner)?;
                let ph = compute_placeholder(os);
                Some(Value::string_plain(self.ctx.interner.intern(&ph)))
            }
            BuiltinId::HasContext => {
                let sv = self.force(args[0])?;
                let (_, ctx) = self.heap.get_str(sv, self.ctx.interner)?;
                Some(Value::bool(ctx != 0))
            }
            BuiltinId::UnsafeDiscardStringContext => {
                let sv = self.force(args[0])?;
                self.heap.with_string_ctx(sv, 0)
            }
            BuiltinId::ToJSON => {
                let v = self.force(args[0])?;
                // Nested work-stealing fan-out for large unevaluated `buildEnv` package lists
                // (e.g. `home-manager-path` = 237 packages) and large JSON attrsets (`options.json`,
                // `etc`, `systemd`) right inside `ParWorker` without bailing to the main thread!
                if self.par_nest_depth < 2 {
                    if let Some(lid) = v.as_list() {
                        let items = self.heap.list(lid);
                        if items.len() >= 12 {
                            let pending: Vec<Value> = items
                                .iter()
                                .copied()
                                .filter(|&item| {
                                    item.as_thunk()
                                        .is_some_and(|tid| self.heap.is_thunk_unevaluated(tid))
                                        || item.as_attrset().is_some_and(|aid| {
                                            self.heap
                                                .attrset_get(aid, self.ctx.syms.out_path)
                                                .is_some_and(|op| {
                                                    op.as_thunk().is_some_and(|tid| {
                                                        self.heap.is_thunk_unevaluated(tid)
                                                    })
                                                })
                                        })
                                })
                                .collect();
                            if pending.len() >= 6 {
                                self.par_fanout_nested(&pending, ParWorkMode::JsonDeep);
                            }
                        }
                    } else if let Some(aid) = v.as_attrset()
                        && self.heap.attrset_get(aid, self.ctx.syms.out_path).is_none()
                        && self
                            .heap
                            .attrset_get(aid, self.ctx.syms.to_string)
                            .is_none()
                    {
                        let (_, _, vs) = self.heap.attrset_flat_slices(aid);
                        if vs.len() >= 12 {
                            let pending: Vec<Value> = vs
                                .iter()
                                .copied()
                                .filter(|&item| {
                                    item.as_thunk()
                                        .is_some_and(|tid| self.heap.is_thunk_unevaluated(tid))
                                })
                                .collect();
                            if pending.len() >= 6 {
                                self.par_fanout_nested(&pending, ParWorkMode::JsonDeep);
                            }
                        }
                    }
                }
                let (jv, ctx) = self.par_value_to_json(v)?;
                let s = serde_json::to_string(&jv).ok()?;
                Some(self.heap.make_str(&s, ctx, self.ctx.interner))
            }
            BuiltinId::FromJSON => {
                let sv = self.force(args[0])?;
                let (s, _) = self.heap.get_str(sv, self.ctx.interner)?;
                let jv: serde_json::Value = serde_json::from_str(s).ok()?;
                Some(self.par_json_to_value(&jv))
            }
            BuiltinId::FromTOML => {
                let sv = self.force(args[0])?;
                let (s, _) = self.heap.get_str(sv, self.ctx.interner)?;
                crate::toml::parse_toml_to_worker_value(s, &self.heap, self.ctx.interner).ok()
            }
            BuiltinId::DeepSeq => {
                let _ = self.par_deep_force(args[0], 0)?;
                self.force(args[1])
            }
            BuiltinId::GroupBy => {
                let f = self.force(args[0])?;
                let lid = self.force(args[1])?.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                let mut groups: FxHashMap<StringId, Vec<Value>> =
                    FxHashMap::with_capacity_and_hasher(items.len(), FxBuildHasher);
                for item in items {
                    let kv = self.call_value(f, item)?;
                    let kv = self.force(kv)?;
                    let (ksid, _) = self.heap.get_string(kv, self.ctx.interner)?;
                    groups.entry(ksid).or_default().push(item);
                }
                let entries: Vec<AttrEntry> = groups
                    .into_iter()
                    .map(|(key, vals)| AttrEntry {
                        key,
                        value: Value::list(self.heap.alloc_list(&vals)),
                    })
                    .collect();
                Some(Value::attrset(self.heap.alloc_attrset(entries)))
            }
            BuiltinId::Sort => {
                let cmp = self.force(args[0])?;
                let lid = self.force(args[1])?.as_list()?;
                let mut items: Vec<Value> = self.heap.list(lid).to_vec();
                if items.len() <= 1 {
                    return Some(Value::list(lid));
                }
                // Stable merge sort matching Nix `builtins.sort` comparator semantics!
                let mut scratch = vec![Value::null(); items.len()];
                self.par_merge_sort(&mut items, &mut scratch, cmp)?;
                Some(Value::list(self.heap.alloc_list(&items)))
            }
            BuiltinId::GenericClosure => {
                let set = self.force(args[0])?.as_attrset()?;
                let start_val = self.heap.attrset_get(set, self.ctx.syms.start_set)?;
                let op_val = self.heap.attrset_get(set, self.ctx.syms.operator)?;
                let key_sym = self.ctx.syms.key;
                let start_lid = self.force(start_val)?.as_list()?;
                let mut worklist: Vec<Value> = self.heap.list(start_lid).to_vec();
                let mut result: Vec<Value> = Vec::new();
                let mut seen_strings: FxHashSet<StringId> = FxHashSet::default();
                let mut seen_ints: FxHashSet<i64> = FxHashSet::default();
                let mut seen_other: Vec<Value> = Vec::new();
                let mut idx = 0usize;
                while idx < worklist.len() {
                    let item = self.force(worklist[idx])?;
                    idx += 1;
                    let item_set = item.as_attrset()?;
                    let k_raw = self.heap.attrset_get(item_set, key_sym)?;
                    let k = self.force(k_raw)?;
                    let is_new = if let Some((ksid, _)) = self.heap.get_string(k, self.ctx.interner)
                    {
                        seen_strings.insert(ksid)
                    } else if let Some(n) = self.heap.get_int(k) {
                        seen_ints.insert(n)
                    } else {
                        let mut dup = false;
                        for &prev in &seen_other {
                            if self.values_equal(prev, k)? {
                                dup = true;
                                break;
                            }
                        }
                        if !dup {
                            seen_other.push(k);
                        }
                        !dup
                    };
                    if !is_new {
                        continue;
                    }
                    result.push(item);
                    let next_v = self.call_value(op_val, item)?;
                    let next_lid = self.force(next_v)?.as_list()?;
                    worklist.extend_from_slice(self.heap.list(next_lid));
                }
                Some(Value::list(self.heap.alloc_list(&result)))
            }
            BuiltinId::Add => {
                let a = self.force(args[0])?;
                let b = self.force(args[1])?;
                if let (Some(x), Some(y)) = (self.heap.get_int(a), self.heap.get_int(b)) {
                    Some(self.heap.make_int(x.wrapping_add(y)))
                } else {
                    None
                }
            }
            BuiltinId::Sub => {
                let a = self.force(args[0])?;
                let b = self.force(args[1])?;
                if let (Some(x), Some(y)) = (self.heap.get_int(a), self.heap.get_int(b)) {
                    Some(self.heap.make_int(x.wrapping_sub(y)))
                } else {
                    None
                }
            }
            BuiltinId::Mul => {
                let a = self.force(args[0])?;
                let b = self.force(args[1])?;
                if let (Some(x), Some(y)) = (self.heap.get_int(a), self.heap.get_int(b)) {
                    Some(self.heap.make_int(x.wrapping_mul(y)))
                } else {
                    None
                }
            }
            BuiltinId::Div => {
                let a = self.force(args[0])?;
                let b = self.force(args[1])?;
                if let (Some(x), Some(y)) = (self.heap.get_int(a), self.heap.get_int(b))
                    && y != 0
                {
                    Some(self.heap.make_int(x.checked_div(y)?))
                } else {
                    None
                }
            }
            BuiltinId::LessThan => {
                let a = self.force(args[0])?;
                let b = self.force(args[1])?;
                Some(Value::bool(self.compare_values(a, b)? == Ordering::Less))
            }
            BuiltinId::BitAnd => {
                let a = self.force(args[0])?;
                let b = self.force(args[1])?;
                Some(
                    self.heap
                        .make_int(self.heap.get_int(a)? & self.heap.get_int(b)?),
                )
            }
            BuiltinId::BitOr => {
                let a = self.force(args[0])?;
                let b = self.force(args[1])?;
                Some(
                    self.heap
                        .make_int(self.heap.get_int(a)? | self.heap.get_int(b)?),
                )
            }
            BuiltinId::BitXor => {
                let a = self.force(args[0])?;
                let b = self.force(args[1])?;
                Some(
                    self.heap
                        .make_int(self.heap.get_int(a)? ^ self.heap.get_int(b)?),
                )
            }
            BuiltinId::Floor => {
                let a = self.force(args[0])?;
                if let Some(n) = self.heap.get_int(a) {
                    Some(self.heap.make_int(n))
                } else {
                    Some(self.heap.make_int(a.as_float()?.floor() as i64))
                }
            }
            BuiltinId::Ceil => {
                let a = self.force(args[0])?;
                if let Some(n) = self.heap.get_int(a) {
                    Some(self.heap.make_int(n))
                } else {
                    Some(self.heap.make_int(a.as_float()?.ceil() as i64))
                }
            }
            BuiltinId::Path => {
                let aid = self.force(args[0])?.as_attrset()?;
                let path_sym = self.par_intern("path");
                let pv = self.heap.attrset_get(aid, path_sym)?;
                let custom_name = if let Some(nv) = self.heap.attrset_get(aid, self.ctx.syms.name) {
                    let nv = self.force(nv)?;
                    let (n, _) = self.heap.get_str(nv, self.ctx.interner)?;
                    Some(n.to_owned())
                } else {
                    None
                };
                let filter_sym = self.par_intern("filter");
                let filter_fn = self.heap.attrset_get(aid, filter_sym);
                let rec_sym = self.par_intern("recursive");
                let recursive = if let Some(rv) = self.heap.attrset_get(aid, rec_sym) {
                    self.force(rv)?.as_bool()?
                } else {
                    true
                };
                let p = self.par_extract_fs_path(pv)?;
                let (host_p, parent_allowed) = match self.par_resolve_store_path(&p)? {
                    ParResolvedStorePath::FilteredOut => return None,
                    ParResolvedStorePath::Direct(dp) | ParResolvedStorePath::VirtualMount(dp) => {
                        (dp, None)
                    }
                    ParResolvedStorePath::Pending { host_path, allowed } => (host_path, allowed),
                };
                if std::fs::symlink_metadata(&host_p).is_err() {
                    let s = p.to_string_lossy().into_owned();
                    let sid = self.ctx.interner.intern(&s);
                    let ctx = self.ctx_single(ContextElement::Plain(sid));
                    return Some(self.heap.make_string(sid, ctx));
                }
                if !recursive {
                    let bytes = std::fs::read(&host_p).ok()?;
                    if !is_immutable_store_path(&host_p) {
                        self.local_traced_local_files.push(host_p.clone());
                    }
                    let hex = sha256_hex(&bytes);
                    let name = crate::nar::store_name_for_path(&p, custom_name.as_deref());
                    let inner = sha256_hex(format!("fixed:out:sha256:{hex}:").as_bytes());
                    let store_path = make_store_path("/nix/store", "output:out", &inner, &name);
                    self.shared.new_pending_store_paths.write().unwrap().insert(
                        store_path.clone(),
                        PendingStorePath {
                            fs_path: host_p,
                            name,
                            allowed_files: None,
                            recursive: false,
                        },
                    );
                    let sid = self.ctx.interner.intern(&store_path);
                    let ctx = self.ctx_single(ContextElement::Plain(sid));
                    return Some(self.heap.make_string(sid, ctx));
                }
                let (store_path, ctx) = if let Some(pred) = filter_fn {
                    let pred = self.force(pred)?;
                    let allowed = self.par_collect_filtered_paths_with_parent(
                        &p,
                        &host_p,
                        parent_allowed.as_ref(),
                        pred,
                    )?;
                    self.par_path_to_store_string_filtered(
                        &p,
                        &host_p,
                        custom_name.as_deref(),
                        allowed,
                    )?
                } else if let Some(parent_set) = parent_allowed {
                    self.par_path_to_store_string_filtered(
                        &p,
                        &host_p,
                        custom_name.as_deref(),
                        parent_set,
                    )?
                } else {
                    self.par_path_to_store_string_with_name(&p, custom_name.as_deref())?
                };
                let sid = self.ctx.interner.intern(&store_path);
                Some(self.heap.make_string(sid, ctx))
            }
            BuiltinId::FilterSource => {
                let pred = self.force(args[0])?;
                let p = self.par_extract_fs_path(args[1])?;
                let (host_p, parent_allowed) = match self.par_resolve_store_path(&p)? {
                    ParResolvedStorePath::FilteredOut => return None,
                    ParResolvedStorePath::Direct(dp) | ParResolvedStorePath::VirtualMount(dp) => {
                        (dp, None)
                    }
                    ParResolvedStorePath::Pending { host_path, allowed } => (host_path, allowed),
                };
                if std::fs::symlink_metadata(&host_p).is_ok() {
                    let allowed = self.par_collect_filtered_paths_with_parent(
                        &p,
                        &host_p,
                        parent_allowed.as_ref(),
                        pred,
                    )?;
                    let (store_path, ctx) =
                        self.par_path_to_store_string_filtered(&p, &host_p, None, allowed)?;
                    let sid = self.ctx.interner.intern(&store_path);
                    Some(self.heap.make_string(sid, ctx))
                } else {
                    let s = p.to_string_lossy().into_owned();
                    let pid = self.heap.alloc_path(&s);
                    Some(Value::path(pid))
                }
            }
            BuiltinId::StorePath => {
                let (s, _) = self.par_coerce_to_string_opts(args[0], false, true)?;
                let sid = self.ctx.interner.intern(&s);
                let ctx = self.ctx_single(ContextElement::Plain(sid));
                Some(self.heap.make_string(sid, ctx))
            }
            BuiltinId::LazyFlakeInput => {
                let arg0 = self.force(args[0])?;
                let encoded = self.heap.get_int(arg0)?;
                let lock_id = ((encoded as u64) >> 24) as usize;
                let node_idx = ((encoded as u64) & 0x00ff_ffff) as usize;
                let state = self.ctx.flake_locks.get(lock_id)?;
                if let Some(cached) = state.cached_node_value(node_idx) {
                    return Some(cached);
                }
                if let Some(node_name) = state.node_name(node_idx) {
                    let guard = self.shared.new_flake_nodes.lock().unwrap();
                    if let Some(&(_, _, val)) = guard
                        .iter()
                        .find(|(lid, n, _)| *lid == lock_id && n == node_name)
                    {
                        return Some(val);
                    }
                }
                if let Some((node_name, info)) =
                    state.resolve_non_flake_local_node(node_idx, self.ctx.virtual_store_mounts)
                {
                    let val = self.par_build_source_info_attrset(&info);
                    self.published_any = true;
                    let mut guard = self.shared.new_flake_nodes.lock().unwrap();
                    if let Some(&(_, _, prev)) = guard
                        .iter()
                        .find(|(lid, n, _)| *lid == lock_id && n == &node_name)
                    {
                        return Some(prev);
                    }
                    guard.push((lock_id, node_name, val));
                    return Some(val);
                }
                self.note_bail("builtin:LazyFlakeInput");
                None
            }
            BuiltinId::JixDeepMerge => self.par_deep_merge(args[0], args[1]),
            BuiltinId::JixGlobMatch => {
                let p_val = self.force(args[0])?;
                let t_val = self.force(args[1])?;
                let (pat, _) = self.heap.get_str(p_val, self.ctx.interner)?;
                let (text, _) = self.heap.get_str(t_val, self.ctx.interner)?;
                Some(Value::bool(crate::jix_builtins::glob_match(pat, text)))
            }
            BuiltinId::JixToBase64 => {
                let v = self.force(args[0])?;
                let (s, ctx) = self.heap.get_str(v, self.ctx.interner)?;
                let enc = crate::jix_builtins::base64_encode(s.as_bytes());
                Some(self.heap.make_str(&enc, ctx, self.ctx.interner))
            }
            BuiltinId::JixFromBase64 => {
                let v = self.force(args[0])?;
                let (s, ctx) = self.heap.get_str(v, self.ctx.interner)?;
                let bytes = crate::jix_builtins::base64_decode(s).ok()?;
                let dec = String::from_utf8(bytes).ok()?;
                Some(self.heap.make_str(&dec, ctx, self.ctx.interner))
            }
            BuiltinId::JixToHex => {
                let v = self.force(args[0])?;
                let (s, ctx) = self.heap.get_str(v, self.ctx.interner)?;
                let enc = crate::jix_builtins::hex_encode(s.as_bytes());
                Some(self.heap.make_str(&enc, ctx, self.ctx.interner))
            }
            BuiltinId::JixFromHex => {
                let v = self.force(args[0])?;
                let (s, ctx) = self.heap.get_str(v, self.ctx.interner)?;
                let bytes = crate::jix_builtins::hex_decode(s).ok()?;
                let dec = String::from_utf8(bytes).ok()?;
                Some(self.heap.make_str(&dec, ctx, self.ctx.interner))
            }
            BuiltinId::JixUrlEncode => {
                let v = self.force(args[0])?;
                let (s, ctx) = self.heap.get_str(v, self.ctx.interner)?;
                let enc = crate::jix_builtins::url_encode(s);
                Some(self.heap.make_str(&enc, ctx, self.ctx.interner))
            }
            BuiltinId::JixUrlDecode => {
                let v = self.force(args[0])?;
                let (s, ctx) = self.heap.get_str(v, self.ctx.interner)?;
                let dec = crate::jix_builtins::url_decode(s).ok()?;
                Some(self.heap.make_str(&dec, ctx, self.ctx.interner))
            }
            _ => {
                self.note_bail(format_args!("builtin:{bid:?}"));
                None
            }
        }
    }

    fn par_deep_merge(&mut self, lhs: Value, rhs: Value) -> Option<Value> {
        let lv = self.force(lhs)?;
        let rv = self.force(rhs)?;
        let (Some(laid), Some(raid)) = (lv.as_attrset(), rv.as_attrset()) else {
            return Some(rv);
        };
        let (_, lks, lvs) = self.heap.attrset_flat_slices(laid);
        let (_, rks, rvs) = self.heap.attrset_flat_slices(raid);
        if lks.is_empty() {
            return Some(rv);
        }
        if rks.is_empty() {
            return Some(lv);
        }
        let lkeys = lks.to_vec();
        let lvals = lvs.to_vec();
        let rkeys = rks.to_vec();
        let rvals = rvs.to_vec();
        let mut merged: Vec<AttrEntry> = Vec::with_capacity(lkeys.len() + rkeys.len());
        let (mut i, mut j) = (0usize, 0usize);
        let deep_merge_fn = Value::builtin(BuiltinId::JixDeepMerge as u16);
        while i < lkeys.len() && j < rkeys.len() {
            let lk = lkeys[i];
            let rk = rkeys[j];
            if lk == rk {
                let a = lvals[i];
                let b = rvals[j];
                let val = if a.is_thunk() || b.is_thunk() {
                    if (!b.is_thunk() && b.as_attrset().is_none())
                        || (!a.is_thunk() && a.as_attrset().is_none())
                    {
                        b
                    } else {
                        self.make_call2_thunk(deep_merge_fn, a, b)
                    }
                } else if a.as_attrset().is_some() && b.as_attrset().is_some() {
                    self.par_deep_merge(a, b)?
                } else {
                    b
                };
                merged.push(AttrEntry {
                    key: lk,
                    value: val,
                });
                i += 1;
                j += 1;
            } else if lk < rk {
                merged.push(AttrEntry {
                    key: lk,
                    value: lvals[i],
                });
                i += 1;
            } else {
                merged.push(AttrEntry {
                    key: rk,
                    value: rvals[j],
                });
                j += 1;
            }
        }
        while i < lkeys.len() {
            merged.push(AttrEntry {
                key: lkeys[i],
                value: lvals[i],
            });
            i += 1;
        }
        while j < rkeys.len() {
            merged.push(AttrEntry {
                key: rkeys[j],
                value: rvals[j],
            });
            j += 1;
        }
        Some(Value::attrset(self.heap.alloc_attrset_sorted(&merged)))
    }

    fn values_equal(&mut self, a: Value, b: Value) -> Option<bool> {
        self.values_equal_inner(a, b, false)
    }

    fn values_equal_inner(&mut self, lhs: Value, rhs: Value, nested: bool) -> Option<bool> {
        let a = if lhs.is_thunk() {
            self.force(lhs)?
        } else {
            lhs
        };
        let b = if rhs.is_thunk() {
            self.force(rhs)?
        } else {
            rhs
        };
        if nested
            && a.identical(b)
            && (a.tag() != ValueTag::Float || !a.as_float().unwrap().is_nan())
        {
            return Some(true);
        }
        match (a.tag(), b.tag()) {
            (ValueTag::Null, ValueTag::Null) => Some(true),
            (ValueTag::Bool, ValueTag::Bool) => Some(a.as_bool() == b.as_bool()),
            (ValueTag::Int, ValueTag::Int) => Some(self.heap.get_int(a) == self.heap.get_int(b)),
            (ValueTag::Float, ValueTag::Float) => Some(a.as_float() == b.as_float()),
            (ValueTag::Int, ValueTag::Float) => {
                Some((self.heap.get_int(a)? as f64) == b.as_float()?)
            }
            (ValueTag::Float, ValueTag::Int) => {
                Some(a.as_float()? == (self.heap.get_int(b)? as f64))
            }
            (ValueTag::String, ValueTag::String) => {
                Some(self.heap.strings_equal(a, b, self.ctx.interner))
            }
            (ValueTag::Path, ValueTag::Path) => {
                Some(self.heap.path(a.as_path()?) == self.heap.path(b.as_path()?))
            }
            (ValueTag::List, ValueTag::List) => {
                let l1 = self.heap.list(a.as_list()?).to_vec();
                let l2 = self.heap.list(b.as_list()?).to_vec();
                if l1.len() != l2.len() {
                    return Some(false);
                }
                for (x, y) in l1.into_iter().zip(l2) {
                    if !self.values_equal_inner(x, y, true)? {
                        return Some(false);
                    }
                }
                Some(true)
            }
            (ValueTag::AttrSet, ValueTag::AttrSet) => {
                let s1 = a.as_attrset()?;
                let s2 = b.as_attrset()?;
                if nested && s1 == s2 {
                    return Some(true);
                }
                if let (Some(t1), Some(t2)) = (
                    self.heap.attrset_get(s1, self.ctx.syms.r#type),
                    self.heap.attrset_get(s2, self.ctx.syms.r#type),
                ) {
                    let t1_f = self.force(t1)?;
                    let t2_f = self.force(t2)?;
                    if self.heap.get_str(t1_f, self.ctx.interner).map(|(s, _)| s)
                        == Some("derivation")
                        && self.heap.get_str(t2_f, self.ctx.interner).map(|(s, _)| s)
                            == Some("derivation")
                        && let (Some(o1), Some(o2)) = (
                            self.heap.attrset_get(s1, self.ctx.syms.out_path),
                            self.heap.attrset_get(s2, self.ctx.syms.out_path),
                        )
                    {
                        return self.values_equal_inner(o1, o2, true);
                    }
                }
                let (v1, v2) = {
                    let (_, k1, vs1) = self.heap.attrset_flat_slices(s1);
                    let (_, k2, vs2) = self.heap.attrset_flat_slices(s2);
                    if k1 != k2 {
                        return Some(false);
                    }
                    (vs1.to_vec(), vs2.to_vec())
                };
                for (x, y) in v1.into_iter().zip(v2) {
                    if !self.values_equal_inner(x, y, true)? {
                        return Some(false);
                    }
                }
                Some(true)
            }
            (ValueTag::Closure | ValueTag::Builtin, ValueTag::Closure | ValueTag::Builtin) => {
                Some(false)
            }
            _ => Some(false),
        }
    }

    fn compare_values(&mut self, a: Value, b: Value) -> Option<Ordering> {
        let a = if a.is_thunk() { self.force(a)? } else { a };
        let b = if b.is_thunk() { self.force(b)? } else { b };
        match (a.tag(), b.tag()) {
            (ValueTag::Int, ValueTag::Int) => {
                Some(self.heap.get_int(a)?.cmp(&self.heap.get_int(b)?))
            }
            (ValueTag::Float, ValueTag::Float) => a.as_float()?.partial_cmp(&b.as_float()?),
            (ValueTag::Int, ValueTag::Float) => {
                (self.heap.get_int(a)? as f64).partial_cmp(&b.as_float()?)
            }
            (ValueTag::Float, ValueTag::Int) => {
                a.as_float()?.partial_cmp(&(self.heap.get_int(b)? as f64))
            }
            (ValueTag::String, ValueTag::String) => {
                let (sa, _) = self.heap.get_str(a, self.ctx.interner)?;
                let (sb, _) = self.heap.get_str(b, self.ctx.interner)?;
                Some(sa.cmp(sb))
            }
            _ => None,
        }
    }

    fn bind_call_arg(&mut self, base: usize, chunk: &Chunk, arg: Value) -> bool {
        match &chunk.param {
            None => true,
            Some(ParamSpec::Simple(_)) | Some(ParamSpec::Pattern { .. }) => {
                if chunk.num_regs > 0 {
                    self.reg_stack[base] = arg;
                }
                true
            }
        }
    }

    fn exec_match_formals(
        &mut self,
        chunk_id: ChunkId,
        base: usize,
        set: u16,
        table_const: u32,
        ellipsis: bool,
    ) -> bool {
        let Some(v) = self.force_reg(base, set) else {
            return false;
        };
        self.reg_stack[base + set as usize] = v;
        let Some(aid) = v.as_attrset() else {
            return false;
        };
        let cref = self.resolve_chunk(chunk_id);
        let chunk = cref.chunk(self.ctx);
        let table = match &chunk.constants[table_const as usize] {
            Constant::FormalTable(t) => t.as_slice(),
            _ => return false,
        };
        let mut matched = 0usize;
        for entry in table {
            if let Some(val) = self.heap.attrset_get(aid, entry.name) {
                self.reg_stack[base + entry.dst_reg as usize] = val;
                if let FormalDefault::Thunk(flag_reg) = entry.default {
                    self.reg_stack[base + flag_reg as usize] = Value::bool(false);
                }
                matched += 1;
            } else {
                match entry.default {
                    FormalDefault::Required => return false,
                    FormalDefault::Thunk(flag_reg) => {
                        self.reg_stack[base + flag_reg as usize] = Value::bool(true);
                        let tid = self.heap.alloc_placeholder_thunk();
                        self.reg_stack[base + entry.dst_reg as usize] = Value::thunk(tid);
                    }
                    FormalDefault::Null => {
                        self.reg_stack[base + entry.dst_reg as usize] = Value::null();
                    }
                    FormalDefault::Bool(b) => {
                        self.reg_stack[base + entry.dst_reg as usize] = Value::bool(b);
                    }
                    FormalDefault::Int(n) => {
                        self.reg_stack[base + entry.dst_reg as usize] = Value::int_inline(n as i64);
                    }
                    FormalDefault::String(s) => {
                        self.reg_stack[base + entry.dst_reg as usize] = Value::string_plain(s);
                    }
                    FormalDefault::EmptyList => {
                        self.reg_stack[base + entry.dst_reg as usize] = self.ctx.empty_list;
                    }
                    FormalDefault::EmptyAttrSet => {
                        self.reg_stack[base + entry.dst_reg as usize] = self.ctx.empty_attrset;
                    }
                }
            }
        }
        ellipsis || matched == self.heap.attrset_len(aid)
    }

    #[inline(always)]
    fn resolve_cap12(&self, base: usize, upvalues: ParUpvalues, cap: u16) -> Value {
        if (cap & 0x8000) != 0 {
            let idx = (cap & 0x7FFF) as usize;
            match upvalues {
                ParUpvalues::Closure(cid) => self.heap.closure_upvalues(cid)[idx],
                ParUpvalues::Thunk(tid) => self.heap.thunk_upvalue(tid, idx),
                ParUpvalues::Fused { uv_base, .. } => self.fused_uv_stack[uv_base as usize + idx],
                ParUpvalues::None => unreachable!(),
            }
        } else {
            self.reg_stack[base + cap as usize]
        }
    }

    fn gather_captures(
        &mut self,
        chunk_id: ChunkId,
        base: usize,
        upvalues: ParUpvalues,
        plan_const: u32,
        stack_buf: &mut [Value; 8],
        heap_buf: &mut Vec<Value>,
    ) -> usize {
        let cref = self.resolve_chunk(chunk_id);
        let chunk = cref.chunk(self.ctx);
        let plan = match &chunk.constants[plan_const as usize] {
            Constant::CapturePlan(p) => p.as_slice(),
            _ => unreachable!(),
        };
        let parent_uvs: &[Value] = match upvalues {
            ParUpvalues::Closure(cid) => self.heap.closure_upvalues(cid),
            ParUpvalues::Thunk(tid) => self.heap.thunk_upvalues(tid),
            ParUpvalues::Fused {
                uv_base, uv_len, ..
            } => &self.fused_uv_stack[uv_base as usize..uv_base as usize + uv_len as usize],
            ParUpvalues::None => &[],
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

    fn run_chunk(
        &mut self,
        mut chunk_id: ChunkId,
        mut upvalues: ParUpvalues,
        arg: Option<Value>,
    ) -> Option<Value> {
        let mut active_chunk = self.resolve_chunk(chunk_id);
        let (mut cs, mut ce, mut num_regs_u16, mut source_id) =
            active_chunk.code_range_regs_source(&self.ctx);
        if cs == ce {
            let dblk = self.compile_deferred_chunk_par(chunk_id)?;
            active_chunk = ParChunkRef::DeferredRoot(dblk);
            (cs, ce, num_regs_u16, source_id) = active_chunk.code_range_regs_source(&self.ctx);
            if cs == ce {
                self.note_bail("deferred_empty");
                return None;
            }
        }
        let num_regs = num_regs_u16 as usize;
        let base = self.alloc_regs(num_regs);
        if let Some(a) = arg {
            let bound = self.bind_call_arg(base, active_chunk.chunk(self.ctx), a);
            if !bound {
                self.reg_top = base;
                return None;
            }
        }

        let saved_with_base = self.with_base;
        let saved_with_len = self.with_stack.len();
        let saved_with_cache = self.with_slice_cache;
        self.with_base = saved_with_len;
        self.with_slice_cache = None;
        match upvalues {
            ParUpvalues::None => {}
            ParUpvalues::Closure(cid) | ParUpvalues::Fused { outer_cid: cid, .. } => {
                let ws = self.heap.closure_with_stack(cid);
                if !ws.is_empty() {
                    self.with_stack.extend_from_slice(ws);
                }
            }
            ParUpvalues::Thunk(tid) => {
                if self.heap.thunk_has_with_stack(tid) {
                    let ws = self.heap.thunk_with_stack(tid);
                    self.with_stack.extend_from_slice(ws);
                }
            }
        }

        let mut pc: usize = cs as usize;
        let mut tail_calls: u32 = 0;

        let res = loop {
            let op = active_chunk.op(&self.ctx, pc);
            pc += 1;

            match op {
                Op::LoadNull { dst } => self.reg_stack[base + dst as usize] = Value::null(),
                Op::LoadBool { dst, val } => self.reg_stack[base + dst as usize] = Value::bool(val),
                Op::LoadInt { dst, val } => {
                    self.reg_stack[base + dst as usize] = Value::int_inline(val as i64);
                }
                Op::LoadConst { dst, idx } => {
                    let c_val = {
                        let ch = active_chunk.chunk(self.ctx);
                        match ch.constants[idx as usize] {
                            Constant::Int(n) => Some(self.heap.make_int(n)),
                            Constant::Float(f) => Some(Value::float(f)),
                            Constant::String(sid) => Some(Value::string_plain(sid)),
                            Constant::Path { text, is_home } => {
                                if active_chunk.is_base() {
                                    let cache_idx =
                                        self.ctx.chunk_const_base[chunk_id as usize] + idx as usize;
                                    if let KeySliceEntry::Path(pid) =
                                        self.ctx.key_slice_cache[cache_idx]
                                    {
                                        Some(Value::path(pid))
                                    } else {
                                        let raw = self.ctx.interner.resolve(text);
                                        let resolved =
                                            self.resolve_path_literal(raw, is_home, source_id);
                                        Some(Value::path(self.heap.alloc_path(&resolved)))
                                    }
                                } else {
                                    let raw = self.ctx.interner.resolve(text);
                                    let resolved =
                                        self.resolve_path_literal(raw, is_home, source_id);
                                    Some(Value::path(self.heap.alloc_path(&resolved)))
                                }
                            }
                            Constant::SearchPath(target_sid) => {
                                let target = self.ctx.interner.resolve(target_sid);
                                self.resolve_search_path(target)
                                    .map(|p| Value::path(self.heap.alloc_path(&p)))
                            }
                            _ => None,
                        }
                    };
                    let Some(v) = c_val else {
                        self.note_bail("load_const:unsupported");
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::LoadGlobal { dst, name } => {
                    if !self.ctx.scoped_chunks.is_empty()
                        && self.ctx.scoped_chunks.contains(&chunk_id)
                    {
                        self.note_bail("load_global:scoped");
                        break None;
                    }
                    let Some(&v) = self.ctx.globals.get(&name) else {
                        self.note_bail("load_global:missing");
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::LoadUpvalue { dst, idx } => {
                    let v = match upvalues {
                        ParUpvalues::Closure(cid) => self.heap.closure_upvalues(cid)[idx as usize],
                        ParUpvalues::Thunk(tid) => self.heap.thunk_upvalue(tid, idx as usize),
                        ParUpvalues::Fused { uv_base, .. } => {
                            self.fused_uv_stack[uv_base as usize + idx as usize]
                        }
                        ParUpvalues::None => break None,
                    };
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::Move { dst, src } => {
                    self.reg_stack[base + dst as usize] = self.reg_stack[base + src as usize];
                }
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
                Op::AllocThunks { start, len } => {
                    let s = base + start as usize;
                    for i in 0..len as usize {
                        let tid = self.heap.alloc_placeholder_thunk();
                        self.reg_stack[s + i] = Value::thunk(tid);
                    }
                }
                Op::InitThunk {
                    thunk,
                    chunk,
                    upvalues_start,
                    upvalues_len,
                } => {
                    let ws = self.current_with_slice();
                    let Some(tid) = self.reg_stack[base + thunk as usize].as_thunk() else {
                        break None;
                    };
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
                Op::MakeThunk12 {
                    dst,
                    chunk,
                    cap0,
                    cap1,
                } => {
                    let ws = self.current_with_slice();
                    let v0 = self.resolve_cap12(base, upvalues, cap0);
                    let tid = if cap1 == 0xFFFF {
                        self.heap.alloc_thunk_with_slice(chunk, &[v0], ws)
                    } else {
                        let v1 = self.resolve_cap12(base, upvalues, cap1);
                        self.heap.alloc_thunk_with_slice(chunk, &[v0, v1], ws)
                    };
                    self.reg_stack[base + dst as usize] = Value::thunk(tid);
                }
                Op::InitThunk12 {
                    thunk,
                    chunk,
                    cap0,
                    cap1,
                } => {
                    let ws = self.current_with_slice();
                    let Some(tid) = self.reg_stack[base + thunk as usize].as_thunk() else {
                        break None;
                    };
                    let v0 = self.resolve_cap12(base, upvalues, cap0);
                    if cap1 == 0xFFFF {
                        self.heap.init_thunk_with_slice(tid, chunk, &[v0], ws);
                    } else {
                        let v1 = self.resolve_cap12(base, upvalues, cap1);
                        self.heap.init_thunk_with_slice(tid, chunk, &[v0, v1], ws);
                    }
                }
                Op::MakeClosure12 {
                    dst,
                    chunk,
                    cap0,
                    cap1,
                } => {
                    let ws = self.current_with_slice();
                    let v0 = self.resolve_cap12(base, upvalues, cap0);
                    let cid = if cap1 == 0xFFFF {
                        self.heap.alloc_closure_with_slice(chunk, &[v0], ws)
                    } else {
                        let v1 = self.resolve_cap12(base, upvalues, cap1);
                        self.heap.alloc_closure_with_slice(chunk, &[v0, v1], ws)
                    };
                    self.reg_stack[base + dst as usize] = Value::closure(cid);
                }
                Op::MakeThunkCaptures {
                    dst,
                    chunk,
                    plan_const,
                } => {
                    let ws = self.current_with_slice();
                    let mut stack_buf = [Value::null(); 8];
                    let mut heap_buf = Vec::new();
                    let len = self.gather_captures(
                        chunk_id,
                        base,
                        upvalues,
                        plan_const,
                        &mut stack_buf,
                        &mut heap_buf,
                    );
                    let uvs = if len <= 8 {
                        &stack_buf[..len]
                    } else {
                        &heap_buf
                    };
                    let tid = self.heap.alloc_thunk_with_slice(chunk, uvs, ws);
                    self.reg_stack[base + dst as usize] = Value::thunk(tid);
                }
                Op::InitThunkCaptures {
                    thunk,
                    chunk,
                    plan_const,
                } => {
                    let ws = self.current_with_slice();
                    let Some(tid) = self.reg_stack[base + thunk as usize].as_thunk() else {
                        break None;
                    };
                    let mut stack_buf = [Value::null(); 8];
                    let mut heap_buf = Vec::new();
                    let len = self.gather_captures(
                        chunk_id,
                        base,
                        upvalues,
                        plan_const,
                        &mut stack_buf,
                        &mut heap_buf,
                    );
                    let uvs = if len <= 8 {
                        &stack_buf[..len]
                    } else {
                        &heap_buf
                    };
                    self.heap.init_thunk_with_slice(tid, chunk, uvs, ws);
                }
                Op::MakeClosureCaptures {
                    dst,
                    chunk,
                    plan_const,
                } => {
                    let ws = self.current_with_slice();
                    let mut stack_buf = [Value::null(); 8];
                    let mut heap_buf = Vec::new();
                    let len = self.gather_captures(
                        chunk_id,
                        base,
                        upvalues,
                        plan_const,
                        &mut stack_buf,
                        &mut heap_buf,
                    );
                    let uvs = if len <= 8 {
                        &stack_buf[..len]
                    } else {
                        &heap_buf
                    };
                    let cid = self.heap.alloc_closure_with_slice(chunk, uvs, ws);
                    self.reg_stack[base + dst as usize] = Value::closure(cid);
                }
                Op::MakeSelectThunk { dst, set, key } => {
                    let sv = self.reg_stack[base + set as usize];
                    let tid = self.heap.alloc_select_attr_thunk(
                        self.ctx.select_attr_thunk_chunk,
                        sv,
                        key,
                    );
                    self.reg_stack[base + dst as usize] = Value::thunk(tid);
                }
                Op::InitSelectThunk { thunk, set, key } => {
                    let Some(tid) = self.reg_stack[base + thunk as usize].as_thunk() else {
                        break None;
                    };
                    let sv = self.reg_stack[base + set as usize];
                    self.heap.init_select_attr_thunk(
                        tid,
                        self.ctx.select_attr_thunk_chunk,
                        sv,
                        key,
                    );
                }
                Op::Force { dst, src } => {
                    let Some(v) = self.force_reg(base, src) else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::Add { dst, lhs, rhs } => {
                    let (Some(a), Some(b)) = (self.force_reg(base, lhs), self.force_reg(base, rhs))
                    else {
                        break None;
                    };
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int())
                        && let Some(sum) = x.checked_add(y)
                    {
                        self.reg_stack[base + dst as usize] = self.heap.make_int(sum);
                    } else if let (Some(x), Some(y)) = (a.as_float(), b.as_float()) {
                        self.reg_stack[base + dst as usize] = Value::float(x + y);
                    } else if let (Some(x), Some(y)) = (self.heap.get_int(a), b.as_float()) {
                        self.reg_stack[base + dst as usize] = Value::float((x as f64) + y);
                    } else if let (Some(x), Some(y)) = (a.as_float(), self.heap.get_int(b)) {
                        self.reg_stack[base + dst as usize] = Value::float(x + (y as f64));
                    } else if let (Some((sa, ca)), Some((sb, cb))) = (
                        self.heap.get_str(a, self.ctx.interner),
                        self.heap.get_str(b, self.ctx.interner),
                    ) {
                        let mut buf = std::mem::take(&mut self.str_scratch);
                        buf.clear();
                        buf.push_str(sa);
                        buf.push_str(sb);
                        let ctx = self.ctx_merge(ca, cb);
                        let res = self.heap.make_str(&buf, ctx, self.ctx.interner);
                        if buf.capacity() <= 4096 {
                            self.str_scratch = buf;
                        }
                        self.reg_stack[base + dst as usize] = res;
                    } else if let (Some(pid), Some((sb, 0))) =
                        (a.as_path(), self.heap.get_str(b, self.ctx.interner))
                    {
                        let mut buf = std::mem::take(&mut self.str_scratch);
                        buf.clear();
                        buf.push_str(self.heap.path(pid));
                        buf.push_str(sb);
                        let norm = normalize_path_str(&buf);
                        self.str_scratch = buf;
                        self.reg_stack[base + dst as usize] =
                            Value::path(self.heap.alloc_path(&norm));
                    } else if let (Some(pa), Some(pb)) = (a.as_path(), b.as_path()) {
                        let mut buf = std::mem::take(&mut self.str_scratch);
                        buf.clear();
                        buf.push_str(self.heap.path(pa));
                        buf.push_str(self.heap.path(pb));
                        let norm = normalize_path_str(&buf);
                        self.str_scratch = buf;
                        self.reg_stack[base + dst as usize] =
                            Value::path(self.heap.alloc_path(&norm));
                    } else if matches!(a.tag(), ValueTag::String | ValueTag::AttrSet)
                        && matches!(
                            b.tag(),
                            ValueTag::String | ValueTag::Path | ValueTag::AttrSet
                        )
                    {
                        let Some((sa, ca)) = self.par_coerce_to_string_opts(a, false, true) else {
                            break None;
                        };
                        let Some((sb, cb)) = self.par_coerce_to_string_opts(b, false, true) else {
                            break None;
                        };
                        let ctx = self.ctx_merge(ca, cb);
                        let mut buf = std::mem::take(&mut self.str_scratch);
                        buf.clear();
                        buf.push_str(&sa);
                        buf.push_str(&sb);
                        let res = self.heap.make_str(&buf, ctx, self.ctx.interner);
                        if buf.capacity() <= 4096 {
                            self.str_scratch = buf;
                        }
                        self.reg_stack[base + dst as usize] = res;
                    } else {
                        break None;
                    }
                }
                Op::Sub { dst, lhs, rhs } => {
                    let (Some(a), Some(b)) = (self.force_reg(base, lhs), self.force_reg(base, rhs))
                    else {
                        break None;
                    };
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int())
                        && let Some(d) = x.checked_sub(y)
                    {
                        self.reg_stack[base + dst as usize] = self.heap.make_int(d);
                    } else {
                        break None;
                    }
                }
                Op::Mul { dst, lhs, rhs } => {
                    let (Some(a), Some(b)) = (self.force_reg(base, lhs), self.force_reg(base, rhs))
                    else {
                        break None;
                    };
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int())
                        && let Some(p) = x.checked_mul(y)
                    {
                        self.reg_stack[base + dst as usize] = self.heap.make_int(p);
                    } else {
                        break None;
                    }
                }
                Op::Div { dst, lhs, rhs } => {
                    let (Some(a), Some(b)) = (self.force_reg(base, lhs), self.force_reg(base, rhs))
                    else {
                        break None;
                    };
                    if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int())
                        && y != 0
                        && let Some(q) = x.checked_div(y)
                    {
                        self.reg_stack[base + dst as usize] = self.heap.make_int(q);
                    } else {
                        break None;
                    }
                }
                Op::Neg { dst, src } => {
                    let Some(v) = self.force_reg(base, src) else {
                        break None;
                    };
                    if let Some(x) = v.as_inline_int()
                        && let Some(n) = x.checked_neg()
                    {
                        self.reg_stack[base + dst as usize] = self.heap.make_int(n);
                    } else {
                        break None;
                    }
                }
                Op::Not { dst, src } => {
                    let Some(v) = self.force_reg(base, src) else {
                        break None;
                    };
                    let Some(b) = v.as_bool() else { break None };
                    self.reg_stack[base + dst as usize] = Value::bool(!b);
                }
                Op::Eq { dst, lhs, rhs } | Op::Neq { dst, lhs, rhs } => {
                    let a = self.reg_stack[base + lhs as usize];
                    let b = self.reg_stack[base + rhs as usize];
                    let Some(eq) = self.values_equal(a, b) else {
                        break None;
                    };
                    let res = if matches!(op, Op::Eq { .. }) { eq } else { !eq };
                    self.reg_stack[base + dst as usize] = Value::bool(res);
                }
                Op::Lt { dst, lhs, rhs }
                | Op::Le { dst, lhs, rhs }
                | Op::Gt { dst, lhs, rhs }
                | Op::Ge { dst, lhs, rhs } => {
                    let a = self.reg_stack[base + lhs as usize];
                    let b = self.reg_stack[base + rhs as usize];
                    let Some(ord) = self.compare_values(a, b) else {
                        break None;
                    };
                    let res = match op {
                        Op::Lt { .. } => ord == Ordering::Less,
                        Op::Le { .. } => ord != Ordering::Greater,
                        Op::Gt { .. } => ord == Ordering::Greater,
                        Op::Ge { .. } => ord != Ordering::Less,
                        _ => unreachable!(),
                    };
                    self.reg_stack[base + dst as usize] = Value::bool(res);
                }
                Op::ConcatStrings { dst, start, len } => {
                    let mut buf = std::mem::take(&mut self.str_scratch);
                    buf.clear();
                    let mut ctx = 0u32;
                    let mut ok = true;
                    let mut fanned_out = false;
                    let len_usize = len as usize;
                    let s_base = base + start as usize;
                    for i in 0..len_usize {
                        let raw = self.reg_stack[s_base + i];
                        if let Some(sid) = raw.as_plain_string() {
                            buf.push_str(self.ctx.interner.resolve(sid));
                            continue;
                        }
                        let probe = !fanned_out && self.par_nest_depth == 0 && len_usize - i >= 2;
                        let t0 = probe.then(std::time::Instant::now);
                        let Some(v) = (if raw.is_thunk() {
                            self.force(raw)
                        } else {
                            Some(raw)
                        }) else {
                            ok = false;
                            break;
                        };
                        if let Some((s, pctx)) = self.heap.get_str(v, self.ctx.interner) {
                            buf.push_str(s);
                            ctx = self.ctx_merge(ctx, pctx);
                        } else if let Some((part, pctx)) =
                            self.par_coerce_to_string_opts(v, false, true)
                        {
                            ctx = self.ctx_merge(ctx, pctx);
                            buf.push_str(&part);
                        } else {
                            ok = false;
                            break;
                        }
                        let thresh_ns = if len_usize - i >= 4 {
                            3_000_000
                        } else {
                            8_000_000
                        };
                        if let Some(start_t) = t0
                            && start_t.elapsed().as_nanos() >= thresh_ns
                        {
                            fanned_out = true;
                            let rem: Vec<Value> = self.reg_stack
                                [s_base + i + 1..s_base + len_usize]
                                .iter()
                                .copied()
                                .filter(|&x| {
                                    x.as_thunk()
                                        .is_some_and(|tid| self.heap.is_thunk_unevaluated(tid))
                                        || x.as_attrset().is_some()
                                })
                                .collect();
                            if rem.len() >= 2 {
                                self.par_fanout_nested(
                                    &rem,
                                    ParWorkMode::CoerceStr {
                                        coerce_more: false,
                                        copy_to_store: true,
                                    },
                                );
                            }
                        }
                    }
                    if !ok {
                        self.str_scratch = buf;
                        break None;
                    }
                    let res = self.heap.make_str(&buf, ctx, self.ctx.interner);
                    if buf.capacity() <= 4096 {
                        self.str_scratch = buf;
                    }
                    self.reg_stack[base + dst as usize] = res;
                }
                Op::ConcatPaths {
                    dst,
                    start,
                    len,
                    is_home,
                } => {
                    let mut buf = String::new();
                    let mut ok = true;
                    for i in 0..len as usize {
                        let raw = self.reg_stack[base + start as usize + i];
                        let Some((part, ctx)) = self.par_coerce_to_string_opts(raw, false, false)
                        else {
                            ok = false;
                            break;
                        };
                        if ctx != 0 {
                            ok = false;
                            break;
                        }
                        buf.push_str(&part);
                    }
                    if !ok {
                        break None;
                    }
                    let resolved = self.resolve_path_literal(&buf, is_home, source_id);
                    self.reg_stack[base + dst as usize] =
                        Value::path(self.heap.alloc_path(&resolved));
                }
                Op::MakeList { dst, start, len } => {
                    if len == 0 {
                        self.reg_stack[base + dst as usize] = self.ctx.empty_list;
                    } else {
                        let s = base + start as usize;
                        let lid = self.heap.alloc_list(&self.reg_stack[s..s + len as usize]);
                        self.reg_stack[base + dst as usize] = Value::list(lid);
                    }
                }
                Op::ListConcat { dst, lhs, rhs } => {
                    let (Some(lv), Some(rv)) =
                        (self.force_reg(base, lhs), self.force_reg(base, rhs))
                    else {
                        break None;
                    };
                    let (Some(l1), Some(l2)) = (lv.as_list(), rv.as_list()) else {
                        break None;
                    };
                    let lid = self.heap.alloc_list_concat(l1, l2);
                    self.reg_stack[base + dst as usize] = Value::list(lid);
                }
                Op::MakeStaticAttrSet {
                    dst,
                    keys_const,
                    vals_start,
                    len,
                } => {
                    if len == 0 {
                        self.reg_stack[base + dst as usize] = self.ctx.empty_attrset;
                        continue;
                    }
                    let s = base + vals_start as usize;
                    let vals = &self.reg_stack[s..s + len as usize];
                    let cached_aid = if active_chunk.is_base() {
                        let cache_idx =
                            self.ctx.chunk_const_base[chunk_id as usize] + keys_const as usize;
                        match &self.ctx.key_slice_cache[cache_idx] {
                            KeySliceEntry::Sorted(ks) => {
                                Some(self.heap.alloc_attrset_with_keys(*ks, vals))
                            }
                            KeySliceEntry::Permuted { keys, perm } => Some(
                                self.heap
                                    .alloc_attrset_with_keys_permuted(*keys, vals, perm),
                            ),
                            KeySliceEntry::Uninit | KeySliceEntry::Path(_) => None,
                        }
                    } else {
                        None
                    };
                    let aid = if let Some(aid) = cached_aid {
                        aid
                    } else {
                        let keys = {
                            let ch = active_chunk.chunk(self.ctx);
                            match &ch.constants[keys_const as usize] {
                                Constant::KeyList(ks) => ks.as_slice(),
                                _ => break None,
                            }
                        };
                        if keys.windows(2).all(|w| w[0] < w[1]) {
                            self.heap.alloc_attrset_soa(keys, vals)
                        } else {
                            let entries: Vec<AttrEntry> = keys
                                .iter()
                                .copied()
                                .zip(vals.iter().copied())
                                .map(|(key, value)| AttrEntry { key, value })
                                .collect();
                            self.heap.alloc_attrset(entries)
                        }
                    };
                    if self.source_has_path(source_id) {
                        self.record_origin(aid, AttrSetOrigin::static_lit(chunk_id, keys_const));
                    }
                    self.reg_stack[base + dst as usize] = Value::attrset(aid);
                }
                Op::MakeLazyAttrSet {
                    dst,
                    keys_const,
                    template_const,
                } => {
                    let ws = self.current_with_slice();
                    let cached_kt = if active_chunk.is_base() {
                        let cache_idx =
                            self.ctx.chunk_const_base[chunk_id as usize] + keys_const as usize;
                        match &self.ctx.key_slice_cache[cache_idx] {
                            KeySliceEntry::Sorted(kt) => Some(*kt),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let (key_table, base_chunk_id, uvs_len, stack_buf, heap_buf) = {
                        let ch = active_chunk.chunk(self.ctx);
                        let kt = if let Some(kt) = cached_kt {
                            kt
                        } else {
                            let keys = match &ch.constants[keys_const as usize] {
                                Constant::KeyList(ks) => ks.as_slice(),
                                _ => break None,
                            };
                            self.heap.intern_key_slice(keys)
                        };
                        let tmpl = match &ch.constants[template_const as usize] {
                            Constant::LazyAttrTemplate(t) => t,
                            _ => break None,
                        };
                        let parent_uvs: &[Value] = match upvalues {
                            ParUpvalues::Closure(cid) => self.heap.closure_upvalues(cid),
                            ParUpvalues::Thunk(tid) => self.heap.thunk_upvalues(tid),
                            ParUpvalues::Fused {
                                uv_base, uv_len, ..
                            } => {
                                &self.fused_uv_stack
                                    [uv_base as usize..uv_base as usize + uv_len as usize]
                            }
                            ParUpvalues::None => &[],
                        };
                        let len = tmpl.env_plan.len();
                        let mut stack_buf = [Value::null(); 8];
                        let mut heap_buf = Vec::new();
                        if len <= stack_buf.len() {
                            for (slot, &src) in stack_buf[..len].iter_mut().zip(&tmpl.env_plan) {
                                *slot = match src {
                                    CaptureSource::Local(r) => self.reg_stack[base + r as usize],
                                    CaptureSource::Upvalue(idx) => parent_uvs[idx as usize],
                                };
                            }
                        } else {
                            heap_buf.reserve(len);
                            for &src in &tmpl.env_plan {
                                heap_buf.push(match src {
                                    CaptureSource::Local(r) => self.reg_stack[base + r as usize],
                                    CaptureSource::Upvalue(idx) => parent_uvs[idx as usize],
                                });
                            }
                        }
                        (kt, tmpl.base_chunk_id, len, stack_buf, heap_buf)
                    };
                    let uvs = if uvs_len <= stack_buf.len() {
                        &stack_buf[..uvs_len]
                    } else {
                        &heap_buf
                    };
                    let aid = self
                        .heap
                        .alloc_lazy_attrset(key_table, base_chunk_id, uvs, ws);
                    if self.source_has_path(source_id) {
                        self.record_origin(aid, AttrSetOrigin::static_lit(chunk_id, keys_const));
                    }
                    self.reg_stack[base + dst as usize] = Value::attrset(aid);
                }
                Op::MakeDynAttrSet {
                    dst,
                    plan_const,
                    regs_start,
                    regs_len,
                } => {
                    let Some(aid) = self
                        .exec_make_dyn_attrset(chunk_id, base, plan_const, regs_start, regs_len)
                    else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = Value::attrset(aid);
                }
                Op::AttrUpdate { dst, lhs, rhs } => {
                    let (Some(lv), Some(rv)) =
                        (self.force_reg(base, lhs), self.force_reg(base, rhs))
                    else {
                        break None;
                    };
                    let (Some(l), Some(r)) = (lv.as_attrset(), rv.as_attrset()) else {
                        break None;
                    };
                    let merged = self.heap.attrset_update(l, r);
                    if merged != l && merged != r {
                        self.record_origin(merged, AttrSetOrigin::update(l, r));
                    }
                    self.reg_stack[base + dst as usize] = Value::attrset(merged);
                }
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
                                let Some(forced) = self.force(env) else {
                                    found = None;
                                    break;
                                };
                                let Some(id) = forced.as_attrset() else {
                                    found = None;
                                    break;
                                };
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
                    let Some(v) = found else { break None };
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::AttrSelect { dst, set, key, .. } => {
                    let Some(sv) = self.force_reg(base, set) else {
                        break None;
                    };
                    let Some(aid) = sv.as_attrset() else {
                        break None;
                    };
                    let Some(val) = self.heap.attrset_get(aid, key) else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = val;
                }
                Op::AttrSelectDyn { dst, set, key } => {
                    let Some(sv) = self.force_reg(base, set) else {
                        break None;
                    };
                    let Some(aid) = sv.as_attrset() else {
                        break None;
                    };
                    let Some(kv) = self.force_reg(base, key) else {
                        break None;
                    };
                    let Some((ksid, _)) = self.heap.get_string(kv, self.ctx.interner) else {
                        break None;
                    };
                    let Some(val) = self.heap.attrset_get(aid, ksid) else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = val;
                }
                Op::AttrSelectForce { dst, set, key, .. } => {
                    let Some(sv) = self.force_reg(base, set) else {
                        break None;
                    };
                    let Some(aid) = sv.as_attrset() else {
                        break None;
                    };
                    let Some(val) = self.heap.attrset_get(aid, key) else {
                        break None;
                    };
                    let Some(forced) = (if val.is_thunk() {
                        self.force(val)
                    } else {
                        Some(val)
                    }) else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = forced;
                }
                Op::LoadUpvalueAttrSelect {
                    dst,
                    uv_idx,
                    key,
                    force,
                    ..
                } => {
                    let raw = match upvalues {
                        ParUpvalues::Closure(cid) => {
                            self.heap.closure_upvalues(cid)[uv_idx as usize]
                        }
                        ParUpvalues::Thunk(tid) => self.heap.thunk_upvalue(tid, uv_idx as usize),
                        ParUpvalues::Fused { uv_base, .. } => {
                            self.fused_uv_stack[uv_base as usize + uv_idx as usize]
                        }
                        ParUpvalues::None => break None,
                    };
                    let Some(sv) = (if raw.is_thunk() {
                        self.force(raw)
                    } else {
                        Some(raw)
                    }) else {
                        break None;
                    };
                    let Some(aid) = sv.as_attrset() else {
                        break None;
                    };
                    let Some(val) = self.heap.attrset_get(aid, key) else {
                        break None;
                    };
                    let Some(out) = (if force && val.is_thunk() {
                        self.force(val)
                    } else {
                        Some(val)
                    }) else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = out;
                }
                Op::HasAttr { dst, set, key, .. } => {
                    let Some(sv) = self.force_reg(base, set) else {
                        break None;
                    };
                    let has = sv
                        .as_attrset()
                        .is_some_and(|aid| self.heap.attrset_contains_key(aid, key));
                    self.reg_stack[base + dst as usize] = Value::bool(has);
                }
                Op::CheckAttrSet { src } => {
                    let Some(v) = self.force_reg(base, src) else {
                        break None;
                    };
                    if v.tag() != ValueTag::AttrSet {
                        break None;
                    }
                }
                Op::RequireAttr { dst, set, key } => {
                    let Some(aid) = self.reg_stack[base + set as usize].as_attrset() else {
                        break None;
                    };
                    let Some(v) = self.heap.attrset_get(aid, key) else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::SelectAttrOrJump {
                    dst,
                    set,
                    key,
                    on_missing,
                } => {
                    let Some(aid) = self.reg_stack[base + set as usize].as_attrset() else {
                        break None;
                    };
                    if let Some(v) = self.heap.attrset_get(aid, key) {
                        self.reg_stack[base + dst as usize] = v;
                    } else {
                        pc = (pc as isize + on_missing as isize) as usize;
                    }
                }
                Op::MatchFormals {
                    set,
                    table_const,
                    ellipsis,
                } => {
                    if !self.exec_match_formals(chunk_id, base, set, table_const, ellipsis) {
                        break None;
                    }
                }
                Op::CallBuiltin1 { dst, builtin, arg } => {
                    let a = self.reg_stack[base + arg as usize];
                    if !a.is_thunk() {
                        if builtin <= 7 {
                            self.reg_stack[base + dst as usize] =
                                Value::bool((a.tag() as u16) == builtin);
                            continue;
                        } else if builtin == 8 {
                            self.reg_stack[base + dst as usize] = Value::bool(a.is_function());
                            continue;
                        } else if builtin == 9 {
                            self.reg_stack[base + dst as usize] =
                                Value::string_plain(self.ctx.syms.type_name_sym(a.tag()));
                            continue;
                        } else if builtin == 32
                            && let Some(lid) = a.as_list()
                        {
                            self.reg_stack[base + dst as usize] =
                                Value::int_inline(self.heap.list(lid).len() as i64);
                            continue;
                        }
                    }
                    let Some(bid) = builtin_from_u16_fast(builtin) else {
                        break None;
                    };
                    let Some(out) = self.exec_builtin(bid, &[a]) else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = out;
                }
                Op::CallBuiltin2 {
                    dst,
                    builtin,
                    arg1,
                    arg2,
                } => {
                    let a1 = self.reg_stack[base + arg1 as usize];
                    let a2 = self.reg_stack[base + arg2 as usize];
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
                    let Some(bid) = builtin_from_u16_fast(builtin) else {
                        break None;
                    };
                    let Some(out) = self.exec_builtin(bid, &[a1, a2]) else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = out;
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
                    let Some(bid) = builtin_from_u16_fast(builtin) else {
                        break None;
                    };
                    let Some(out) = self.exec_builtin(bid, &[a1, a2, a3]) else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = out;
                }
                Op::TryAttrSelect {
                    dst,
                    set,
                    key,
                    on_missing,
                } => {
                    let Some(sv) = self.force_reg(base, set) else {
                        break None;
                    };
                    if let Some(aid) = sv.as_attrset()
                        && let Some(val) = self.heap.attrset_get(aid, key)
                    {
                        self.reg_stack[base + dst as usize] = val;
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
                    let Some(sv) = self.force_reg(base, set) else {
                        break None;
                    };
                    if let Some(aid) = sv.as_attrset() {
                        let Some(kv) = self.force_reg(base, key) else {
                            break None;
                        };
                        let Some((ksid, _)) = self.heap.get_string(kv, self.ctx.interner) else {
                            break None;
                        };
                        if let Some(val) = self.heap.attrset_get(aid, ksid) {
                            self.reg_stack[base + dst as usize] = val;
                        } else {
                            pc = (pc as isize + on_missing as isize) as usize;
                        }
                    } else {
                        pc = (pc as isize + on_missing as isize) as usize;
                    }
                }
                Op::Jump { offset } => {
                    pc = (pc as isize + offset as isize) as usize;
                }
                Op::JumpIfFalse { cond, offset } => {
                    let Some(v) = self.force_reg(base, cond) else {
                        break None;
                    };
                    let Some(b) = v.as_bool() else { break None };
                    if !b {
                        pc = (pc as isize + offset as isize) as usize;
                    }
                }
                Op::JumpIfTrue { cond, offset } => {
                    let Some(v) = self.force_reg(base, cond) else {
                        break None;
                    };
                    let Some(b) = v.as_bool() else { break None };
                    if b {
                        pc = (pc as isize + offset as isize) as usize;
                    }
                }
                Op::JumpIfNotHasAttr { set, key, offset } => {
                    let Some(v) = self.force_reg(base, set) else {
                        break None;
                    };
                    let has = match v.as_attrset() {
                        Some(aid) => self.heap.attrset_get(aid, key).is_some(),
                        None => false,
                    };
                    if !has {
                        pc = (pc as isize + offset as isize) as usize;
                    }
                }
                Op::JumpIfNeqStr { lhs, rhs, offset } => {
                    let Some(v) = self.force_reg(base, lhs) else {
                        break None;
                    };
                    let eq = if let Some(sid) = v.as_plain_string() {
                        sid == rhs
                    } else if let Some((s, _)) = self.heap.get_str(v, self.ctx.interner) {
                        s == self.ctx.interner.resolve(rhs)
                    } else {
                        false
                    };
                    if !eq {
                        pc = (pc as isize + offset as isize) as usize;
                    }
                }
                Op::JumpIfNotTag { src, tag, offset } => {
                    let Some(v) = self.force_reg(base, src) else {
                        break None;
                    };
                    let matched = match tag {
                        0 => v.is_null(),
                        1 => v.as_bool().is_some(),
                        2 => v.tag() == ValueTag::Int,
                        3 => v.tag() == ValueTag::Float,
                        4 => v.tag() == ValueTag::String,
                        5 => v.tag() == ValueTag::Path,
                        6 => v.tag() == ValueTag::List,
                        7 => v.tag() == ValueTag::AttrSet,
                        8 => v.is_function(),
                        _ => false,
                    };
                    if !matched {
                        pc = (pc as isize + offset as isize) as usize;
                    }
                }
                Op::Call { dst, callee, arg } => {
                    let f = self.reg_stack[base + callee as usize];
                    let a = self.reg_stack[base + arg as usize];
                    let Some(val) = self.call_value(f, a) else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = val;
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
                    let Some(val) = self.call_value2(f, a1, a2) else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = val;
                }
                Op::TailCall { callee, arg } => {
                    let Some(f) = self.force_reg(base, callee) else {
                        break None;
                    };
                    let a = self.reg_stack[base + arg as usize];
                    if let Some(cid) = f.as_closure() {
                        tail_calls += 1;
                        if tail_calls > MAX_PAR_TAIL_CALLS {
                            break None;
                        }
                        let next_chunk = self.heap.closure_chunk(cid);
                        let mut next_ref = self.resolve_chunk(next_chunk);
                        let (mut ncs, mut nce, mut next_regs_u16, mut next_source_id) =
                            next_ref.code_range_regs_source(&self.ctx);
                        if ncs == nce {
                            let Some(dblk) = self.compile_deferred_chunk_par(next_chunk) else {
                                break None;
                            };
                            next_ref = ParChunkRef::DeferredRoot(dblk);
                            (ncs, nce, next_regs_u16, next_source_id) =
                                next_ref.code_range_regs_source(&self.ctx);
                            if ncs == nce {
                                self.note_bail("deferred_tail_empty");
                                break None;
                            }
                        }
                        if next_ref.is_base()
                            && let Some(val) = self.try_exec_chunk_idiom(cid, next_chunk, a)
                        {
                            break Some(val);
                        }
                        #[cfg(feature = "jit")]
                        if next_ref.is_base()
                            && let Some(jit_val) = self.try_call_jit(cid, next_chunk, a)
                        {
                            break Some(jit_val);
                        }
                        #[cfg(feature = "jit")]
                        if next_ref.is_base() && next_chunk != chunk_id {
                            match self.try_call_value_jit(cid, next_chunk, a) {
                                ParValJitResult::Value(jit_val) => break Some(jit_val),
                                ParValJitResult::Bailed => break None,
                                ParValJitResult::NotApplicable => {}
                            }
                        }
                        let needed = base + next_regs_u16 as usize;
                        if needed > self.reg_stack.len() {
                            let cap = needed.max(self.reg_stack.len().saturating_mul(2));
                            self.reg_stack.resize(cap, Value::null());
                        }
                        self.reg_top = needed;
                        let bound = self.bind_call_arg(base, next_ref.chunk(self.ctx), a);
                        if !bound {
                            break None;
                        }
                        self.with_stack.truncate(self.with_base);
                        self.with_slice_cache = None;
                        let ws = self.heap.closure_with_stack(cid);
                        if !ws.is_empty() {
                            self.with_stack.extend_from_slice(ws);
                        }
                        chunk_id = next_chunk;
                        active_chunk = next_ref;
                        source_id = next_source_id;
                        upvalues = ParUpvalues::Closure(cid);
                        pc = ncs as usize;
                    } else {
                        break self.call_value(f, a);
                    }
                }
                Op::TailCall2 { callee, arg1, arg2 } => {
                    let f = self.reg_stack[base + callee as usize];
                    let a1 = self.reg_stack[base + arg1 as usize];
                    let a2 = self.reg_stack[base + arg2 as usize];
                    break self.call_value2(f, a1, a2);
                }
                Op::Assert { cond } => {
                    let Some(v) = self.force_reg(base, cond) else {
                        break None;
                    };
                    if v.as_bool() != Some(true) {
                        break None;
                    }
                }
                Op::Return { src } => break Some(self.reg_stack[base + src as usize]),
                other => {
                    self.note_bail(format_args!("op:{other:?}"));
                    break None;
                }
            }
        };

        if res.is_none() && self.debug && self.last_bail.is_empty() && pc > 0 {
            let failed_op = active_chunk.op(&self.ctx, pc - 1);
            self.note_bail(format_args!("fail_at:{failed_op:?}"));
        }

        self.with_stack.truncate(saved_with_len);
        self.with_base = saved_with_base;
        self.with_slice_cache = saved_with_cache;
        self.reg_top = base;
        res
    }

    fn exec_make_dyn_attrset(
        &mut self,
        chunk_id: ChunkId,
        base: usize,
        plan_const: u32,
        regs_start: u16,
        regs_len: u16,
    ) -> Option<AttrSetId> {
        let plan: Arc<[DynAttrEntry]> = {
            let cref = self.resolve_chunk(chunk_id);
            let chunk = cref.chunk(self.ctx);
            match &chunk.constants[plan_const as usize] {
                Constant::DynAttrPlan(p) => Arc::clone(p),
                _ => return None,
            }
        };
        let plan: &[DynAttrEntry] = &plan;
        let s = base + regs_start as usize;
        // Fast path: single-key `{ ${k} = v; }` (vast majority of `lib/modules.nix` dynamic attrsets!)
        if plan.len() == 1 && plan[0].path.len() == 1 {
            let entry = &plan[0];
            let val = self.reg_stack[s + entry.val_offset as usize];
            let key = match entry.path[0] {
                AttrKeyStep::Static(sym) => sym,
                AttrKeyStep::Dynamic(off) => {
                    let raw = self.reg_stack[s + off as usize];
                    let kv = if raw.is_thunk() {
                        self.force(raw)?
                    } else {
                        raw
                    };
                    if kv.is_null() {
                        return Some(self.ctx.empty_attrset.as_attrset().unwrap());
                    }
                    let (sym, _) = self.heap.get_string(kv, self.ctx.interner)?;
                    sym
                }
            };
            return Some(
                self.heap
                    .alloc_attrset_sorted(&[AttrEntry { key, value: val }]),
            );
        }

        let window: Vec<Value> = self.reg_stack[s..s + regs_len as usize].to_vec();
        // Fast flat path: single-segment dynamic attrsets (`make-derivation.nix:650`) — zero `BTreeMap`!
        if plan.iter().all(|e| e.path.len() == 1) {
            let mut entries: Vec<AttrEntry> = Vec::with_capacity(plan.len());
            for entry in plan {
                let sym = match entry.path[0] {
                    AttrKeyStep::Static(sym) => sym,
                    AttrKeyStep::Dynamic(off) => {
                        let kv = self.force(window[off as usize])?;
                        if kv.is_null() {
                            continue;
                        }
                        self.heap.get_string(kv, self.ctx.interner)?.0
                    }
                };
                entries.push(AttrEntry {
                    key: sym,
                    value: window[entry.val_offset as usize],
                });
            }
            if entries.is_empty() {
                return Some(self.ctx.empty_attrset.as_attrset().unwrap());
            }
            entries.sort_unstable_by_key(|e| e.key);
            for w in entries.windows(2) {
                if w[0].key == w[1].key {
                    return None;
                }
            }
            return Some(self.heap.alloc_attrset_sorted(&entries));
        }
        enum Node {
            Leaf(Value),
            Map(BTreeMap<StringId, Node>),
        }

        fn insert(
            w: &mut ParWorker<'_>,
            map: &mut BTreeMap<StringId, Node>,
            keys: &[StringId],
            val: Value,
        ) -> Option<()> {
            let k = keys[0];
            if keys.len() == 1 {
                match map.get_mut(&k) {
                    None => {
                        map.insert(k, Node::Leaf(val));
                        Some(())
                    }
                    Some(Node::Map(existing_sub)) => {
                        let forced = w.force(val)?;
                        let aid = forced.as_attrset()?;
                        let entries: Vec<AttrEntry> = {
                            let (_, ks, vs) = w.heap.attrset_flat_slices(aid);
                            ks.iter()
                                .copied()
                                .zip(vs.iter().copied())
                                .map(|(key, value)| AttrEntry { key, value })
                                .collect()
                        };
                        for e in entries {
                            insert(w, existing_sub, &[e.key], e.value)?;
                        }
                        Some(())
                    }
                    Some(Node::Leaf(_)) => None,
                }
            } else {
                if let Some(Node::Leaf(existing_val)) = map.get(&k) {
                    let existing_val = *existing_val;
                    let forced = w.force(existing_val)?;
                    let aid = forced.as_attrset()?;
                    let mut sub = BTreeMap::new();
                    let (_, ks, vs) = w.heap.attrset_flat_slices(aid);
                    for (&ek, &ev) in ks.iter().zip(vs.iter()) {
                        sub.insert(ek, Node::Leaf(ev));
                    }
                    map.insert(k, Node::Map(sub));
                }
                let entry = map.entry(k).or_insert_with(|| Node::Map(BTreeMap::new()));
                if let Node::Map(sub) = entry {
                    insert(w, sub, &keys[1..], val)
                } else {
                    None
                }
            }
        }

        fn finalize(w: &mut ParWorker<'_>, map: BTreeMap<StringId, Node>) -> AttrSetId {
            let mut entries = Vec::with_capacity(map.len());
            for (key, node) in map {
                let value = match node {
                    Node::Leaf(v) => v,
                    Node::Map(sub) => Value::attrset(finalize(w, sub)),
                };
                entries.push(AttrEntry { key, value });
            }
            w.heap.alloc_attrset(entries)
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
                            skip_null = true;
                            break;
                        }
                        let (sym, _) = self.heap.get_string(kv, self.ctx.interner)?;
                        keys.push(sym);
                    }
                }
            }
            if skip_null {
                continue;
            }
            let val = window[entry.val_offset as usize];
            insert(self, &mut root, &keys, val)?;
        }

        Some(finalize(self, root))
    }

    // --- Wave 4: Parallel `import`, `derivationStrict`, Path/NAR Coercion, JSON & Utilities ---

    fn extract_store_path_str(&mut self, val: Value) -> Option<String> {
        let v = self.force(val)?;
        let s = if let Some(pid) = v.as_path() {
            self.heap.path(pid).to_owned()
        } else if let Some((s, _)) = self.heap.get_str(v, self.ctx.interner) {
            s.to_owned()
        } else {
            return None;
        };
        if s.starts_with("/nix/store/") && is_clean_abs_path(&s) {
            Some(s)
        } else {
            None
        }
    }

    /// Resolve a logical `/nix/store/...` path against `virtual_store_mounts` (bailing if it
    /// belongs to an un-uploaded `pending_store_paths` tree).
    fn resolve_immutable_store_host(&self, path: &Path) -> Option<PathBuf> {
        let s = path.to_str()?;
        let rest = s.strip_prefix("/nix/store/")?;
        let (root_name, raw_sub) = match rest.split_once('/') {
            Some((r, sub)) => (r, Some(sub)),
            None => (rest, None),
        };
        let subpath = raw_sub
            .map(|sub| sub.trim_matches('/'))
            .filter(|sub| !sub.is_empty());
        let store_root = &s[.."/nix/store/".len() + root_name.len()];
        if self.ctx.pending_store_paths.contains_key(store_root)
            || self
                .shared
                .new_pending_store_paths
                .read()
                .unwrap()
                .contains_key(store_root)
        {
            return None;
        }
        if let Some(mount) = self.ctx.virtual_store_mounts.get(store_root) {
            return Some(match subpath {
                Some(sub) => mount.host_root.join(sub),
                None => mount.host_root.clone(),
            });
        }
        Some(path.to_path_buf())
    }

    fn resolve_search_path(&self, target: &str) -> Option<String> {
        if matches!(target, "nix/fetchurl.nix" | "nix/derivation.nix") {
            return Some(format!("<{target}>"));
        }
        for (prefix, base) in self.ctx.nix_path {
            if let Some(found) =
                crate::exec_builtin::resolve_search_entry(prefix, &base.to_string_lossy(), target)
            {
                return Some(found);
            }
        }
        None
    }

    fn par_extract_fs_path(&mut self, val: Value) -> Option<PathBuf> {
        let v = self.force(val)?;
        match v.tag() {
            ValueTag::Path => Some(PathBuf::from(self.heap.path(v.as_path()?))),
            ValueTag::String => {
                let (s, ctx) = self.heap.get_str(v, self.ctx.interner)?;
                if ctx != 0 {
                    // Bail cleanly if IFD (DrvOutput context) is needed.
                    let elems = self.ctx_get_vec(ctx);
                    if elems
                        .iter()
                        .any(|el| !matches!(el, ContextElement::Plain(_)))
                    {
                        return None;
                    }
                }
                Some(PathBuf::from(normalize_path_str(s)))
            }
            ValueTag::AttrSet => {
                let (s, ctx) = self.par_coerce_to_string_opts(v, false, false)?;
                if ctx != 0 {
                    let elems = self.ctx_get_vec(ctx);
                    if elems
                        .iter()
                        .any(|el| !matches!(el, ContextElement::Plain(_)))
                    {
                        return None;
                    }
                }
                Some(PathBuf::from(normalize_path_str(&s)))
            }
            _ => None,
        }
    }

    fn par_resolve_store_path(&self, path: &Path) -> Option<ParResolvedStorePath> {
        let s = path.to_str()?;
        if let Some(rest) = s.strip_prefix("/nix/store/") {
            let (root_name, raw_sub) = match rest.split_once('/') {
                Some((r, sub)) => (r, Some(sub)),
                None => (rest, None),
            };
            let subpath = raw_sub
                .map(|sub| sub.trim_matches('/'))
                .filter(|sub| !sub.is_empty());
            let store_root = &s[.."/nix/store/".len() + root_name.len()];
            if let Some(mount) = self.ctx.virtual_store_mounts.get(store_root) {
                let host_path = match subpath {
                    Some(sub) => mount.host_root.join(sub),
                    None => mount.host_root.clone(),
                };
                return Some(ParResolvedStorePath::VirtualMount(host_path));
            }
            let pending_opt = self
                .ctx
                .pending_store_paths
                .get(store_root)
                .cloned()
                .or_else(|| {
                    self.shared
                        .new_pending_store_paths
                        .read()
                        .unwrap()
                        .get(store_root)
                        .cloned()
                });
            if let Some(pending) = pending_opt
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
                    None => pending.fs_path,
                };
                if let Some(allowed) = pending.allowed_files {
                    if subpath.is_some() && !allowed.contains(&host_path) {
                        return Some(ParResolvedStorePath::FilteredOut);
                    }
                    return Some(ParResolvedStorePath::Pending {
                        host_path,
                        allowed: Some(allowed),
                    });
                }
                return Some(ParResolvedStorePath::Pending {
                    host_path,
                    allowed: None,
                });
            }
            return Some(ParResolvedStorePath::Direct(path.to_path_buf()));
        }
        if !s.starts_with('/') || s.starts_with('<') || !self.can_read_local_path(path) {
            return None;
        }
        Some(ParResolvedStorePath::Direct(path.to_path_buf()))
    }

    fn par_collect_filtered_paths_with_parent(
        &mut self,
        root: &Path,
        host_root: &Path,
        parent_allowed: Option<&BTreeSet<PathBuf>>,
        pred: Value,
    ) -> Option<BTreeSet<PathBuf>> {
        let mut allowed = BTreeSet::new();
        self.par_walk_filter_dir(root, host_root, parent_allowed, pred, &mut allowed)?;
        Some(allowed)
    }

    fn par_walk_filter_dir(
        &mut self,
        logical_dir: &Path,
        host_dir: &Path,
        parent_allowed: Option<&BTreeSet<PathBuf>>,
        pred: Value,
        allowed: &mut BTreeSet<PathBuf>,
    ) -> Option<()> {
        let Ok(meta) = std::fs::symlink_metadata(host_dir) else {
            return Some(());
        };
        if !meta.file_type().is_dir() {
            return Some(());
        }
        let rd = std::fs::read_dir(host_dir).ok()?;
        let mut entries: Vec<(PathBuf, PathBuf, std::fs::FileType)> = Vec::new();
        for entry in rd {
            let entry = entry.ok()?;
            let child_host = entry.path();
            if let Some(parent_set) = parent_allowed
                && !parent_set.contains(&child_host)
            {
                continue;
            }
            let ft = entry.file_type().ok()?;
            let child_logical = logical_dir.join(entry.file_name());
            entries.push((child_logical, child_host, ft));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));

        for (child_logical, child_host, ft) in entries {
            let kind_sym = if ft.is_dir() {
                self.ctx.syms.dir_directory
            } else if ft.is_symlink() {
                self.ctx.syms.dir_symlink
            } else if ft.is_file() {
                self.ctx.syms.dir_regular
            } else {
                self.ctx.syms.dir_unknown
            };
            let path_str = child_logical.to_string_lossy();
            let path_val = Value::string_plain(self.ctx.interner.intern(&path_str));
            let type_val = Value::string_plain(kind_sym);
            let keep_val = self.call_value2(pred, path_val, type_val)?;
            if self.force(keep_val)?.as_bool()? {
                allowed.insert(child_host.clone());
                if ft.is_dir() {
                    self.par_walk_filter_dir(
                        &child_logical,
                        &child_host,
                        parent_allowed,
                        pred,
                        allowed,
                    )?;
                }
            }
        }
        Some(())
    }

    fn par_build_source_info_attrset(&mut self, info: &crate::flake::FlakeSourceInfo) -> Value {
        let out_path_str = info.path.to_string_lossy();
        let out_path_sid = self.ctx.interner.intern(&out_path_str);
        let out_path_val = if out_path_str.starts_with("/nix/store/") {
            let ctx = self.ctx_single(ContextElement::Plain(out_path_sid));
            self.heap.make_string(out_path_sid, ctx)
        } else {
            Value::string_plain(out_path_sid)
        };
        let lm_date = crate::flake::format_last_modified_date(info.last_modified);

        let mut entries = vec![
            AttrEntry {
                key: self.ctx.syms.out_path,
                value: out_path_val,
            },
            AttrEntry {
                key: self.par_intern("lastModified"),
                value: self.heap.make_int(info.last_modified),
            },
            AttrEntry {
                key: self.par_intern("lastModifiedDate"),
                value: Value::string_plain(self.ctx.interner.intern(&lm_date)),
            },
        ];
        if let Some(ref rev) = info.rev {
            entries.push(AttrEntry {
                key: self.par_intern("rev"),
                value: Value::string_plain(self.ctx.interner.intern(rev)),
            });
            let short = &rev[..rev.len().min(7)];
            entries.push(AttrEntry {
                key: self.par_intern("shortRev"),
                value: Value::string_plain(self.ctx.interner.intern(short)),
            });
        }
        if let Some(ref dirty_rev) = info.dirty_rev {
            entries.push(AttrEntry {
                key: self.par_intern("dirtyRev"),
                value: Value::string_plain(self.ctx.interner.intern(dirty_rev)),
            });
            let base = dirty_rev.strip_suffix("-dirty").unwrap_or(dirty_rev);
            let short_dirty = format!("{}-dirty", &base[..base.len().min(7)]);
            entries.push(AttrEntry {
                key: self.par_intern("dirtyShortRev"),
                value: Value::string_plain(self.ctx.interner.intern(&short_dirty)),
            });
        }
        if let Some(ref nh) = info.nar_hash {
            entries.push(AttrEntry {
                key: self.par_intern("narHash"),
                value: Value::string_plain(self.ctx.interner.intern(nh)),
            });
        }
        Value::attrset(self.heap.alloc_attrset(entries))
    }

    #[inline]
    fn can_read_local_path(&self, path: &Path) -> bool {
        !self.ctx.pure_mode
            || self
                .ctx
                .allowed_pure_roots
                .iter()
                .any(|root| path.starts_with(root))
    }

    /// Resolve a logical path (either `/nix/store/...` or a readable local path) to a host path.
    fn resolve_readable_host_path(&self, path: &Path) -> Option<PathBuf> {
        let s = path.to_str()?;
        if s.starts_with("/nix/store/") {
            return self.resolve_immutable_store_host(path);
        }
        if !s.starts_with('/') || s.starts_with('<') {
            return None;
        }
        if !self.can_read_local_path(path) {
            return None;
        }
        Some(path.to_path_buf())
    }

    /// Canonicalize a logical `/nix/store/...` or readable local import path (handling
    /// `virtual_store_mounts` and directory -> `default.nix` resolution), returning
    /// `(canonical_logical, host_file_path, is_immutable_store)`.
    fn canonicalize_import_path(&self, raw: &Path) -> Option<(PathBuf, PathBuf, bool)> {
        let s = raw.to_str()?;
        if s.starts_with("/nix/store/") {
            let (logical, host) = self.canonicalize_immutable_store_import(raw)?;
            return Some((logical, host, true));
        }
        if !s.starts_with('/') || s.starts_with('<') {
            return None;
        }
        let meta = std::fs::metadata(raw).ok()?;
        let final_path = if meta.is_dir() {
            raw.join("default.nix")
        } else {
            raw.to_path_buf()
        };
        let canon = std::fs::canonicalize(&final_path).ok()?;
        let is_store = is_immutable_store_path(&canon);
        if is_store {
            if let Some(cs) = canon.to_str() {
                let rest = cs.strip_prefix("/nix/store/").unwrap_or("");
                let root_name = rest.split_once('/').map_or(rest, |(r, _)| r);
                let store_root = &cs[.."/nix/store/".len() + root_name.len()];
                if self.ctx.pending_store_paths.contains_key(store_root)
                    || self
                        .shared
                        .new_pending_store_paths
                        .read()
                        .unwrap()
                        .contains_key(store_root)
                {
                    return None;
                }
            }
            return Some((canon.clone(), canon, true));
        }
        if !self.can_read_local_path(&canon) {
            return None;
        }
        Some((canon.clone(), canon, false))
    }

    /// Canonicalize a logical `/nix/store/...` path (handling `virtual_store_mounts` and
    /// directory -> `default.nix` resolution), returning `(canonical_logical, host_file_path)`.
    fn canonicalize_immutable_store_import(&self, raw: &Path) -> Option<(PathBuf, PathBuf)> {
        let s = raw.to_str()?;
        let rest = s.strip_prefix("/nix/store/")?;
        let (root_name, raw_sub) = match rest.split_once('/') {
            Some((r, sub)) => (r, Some(sub)),
            None => (rest, None),
        };
        let subpath = raw_sub
            .map(|sub| sub.trim_matches('/'))
            .filter(|sub| !sub.is_empty());
        let store_root = &s[.."/nix/store/".len() + root_name.len()];
        if self.ctx.pending_store_paths.contains_key(store_root)
            || self
                .shared
                .new_pending_store_paths
                .read()
                .unwrap()
                .contains_key(store_root)
        {
            return None;
        }
        if let Some(mount) = self.ctx.virtual_store_mounts.get(store_root) {
            let host_path = match subpath {
                Some(sub) => mount.host_root.join(sub),
                None => mount.host_root.clone(),
            };
            let meta = std::fs::metadata(&host_path).ok()?;
            let final_host = if meta.is_dir() {
                host_path.join("default.nix")
            } else {
                host_path
            };
            let canon_host = std::fs::canonicalize(&final_host).ok()?;
            let rel = canon_host.strip_prefix(&mount.host_root).ok()?;
            let logical = if rel.as_os_str().is_empty() {
                PathBuf::from(store_root)
            } else {
                Path::new(store_root).join(rel)
            };
            return Some((logical, canon_host));
        }
        let meta = std::fs::metadata(raw).ok()?;
        let final_path = if meta.is_dir() {
            raw.join("default.nix")
        } else {
            raw.to_path_buf()
        };
        let canon = std::fs::canonicalize(&final_path).ok()?;
        if !is_immutable_store_path(&canon) {
            return None;
        }
        Some((canon.clone(), canon))
    }

    fn par_import_val(&mut self, arg: Value) -> Option<Value> {
        let v = self.force(arg)?;
        let mut raw_str = if let Some(pid) = v.as_path() {
            self.heap.path(pid).to_owned()
        } else if let Some((s, _)) = self.heap.get_str(v, self.ctx.interner) {
            s.to_owned()
        } else {
            return None;
        };

        // 1. Zero-lock fast hit in read-only parent `raw_import_cache` / `import_cache`!
        let mut virtual_src: Option<&'static str> = None;
        if raw_str.starts_with('<') {
            match raw_str.as_str() {
                "<nix/fetchurl.nix>" => virtual_src = Some(crate::builtins::FETCHURL_NIX),
                "<nix/derivation.nix>" => virtual_src = Some(crate::builtins::DERIVATION_NIX),
                _ => {
                    if let Some(inner) = raw_str.strip_prefix('<').and_then(|s| s.strip_suffix('>'))
                        && let Some(resolved) = self.resolve_search_path(inner)
                    {
                        raw_str = resolved;
                    } else {
                        self.note_bail("import:search_path");
                        return None;
                    }
                }
            }
        }
        let raw_path = Path::new(&raw_str);
        if let Some(&cached) = self.ctx.raw_import_cache.get(raw_path) {
            return self.force(cached);
        }
        if let Some(&cached) = self.ctx.import_cache.get(raw_path) {
            return self.force(cached);
        }

        let (canon, host, is_immutable_store) = if virtual_src.is_some() {
            (PathBuf::from(&raw_str), PathBuf::new(), false)
        } else {
            let Some(res) = self.canonicalize_import_path(raw_path) else {
                self.note_bail("import:restricted");
                return None;
            };
            res
        };
        if let Some(&cached) = self.ctx.import_cache.get(&canon) {
            return self.force(cached);
        }

        // 2. Claim the canonical import slot (or reuse a peer worker's completed result).
        {
            let mut slots = self.shared.import_slots.lock().unwrap();
            match slots.get(&canon) {
                Some(ParImportSlot::Done(val)) => {
                    let v = *val;
                    drop(slots);
                    return self.force(v);
                }
                Some(ParImportSlot::InProgress) => {
                    self.bailed_on_contention = true;
                    self.note_bail("import:contended");
                    return None;
                }
                None => {
                    slots.insert(canon.clone(), ParImportSlot::InProgress);
                }
            }
        }

        // 3. Grab precompiled bytecode, persistent L1.5 bytecode cache, or read + parse + compile
        //    completely OUTSIDE any lock!
        let precompiled = if is_immutable_store {
            let mut pre = self.shared.precompiled_files.lock().unwrap();
            pre.remove(raw_path).or_else(|| pre.remove(&canon))
        } else {
            None
        };

        let mut from_l15 = false;
        let l15_precompiled = if precompiled.is_none()
            && is_immutable_store
            && let Some(reader) = self.ctx.l15_reader
            && let Some(canon_str) = canon.to_str()
            && let Some(blob) = reader.get_bytecode(canon_str)
        {
            let mut local_code = Vec::new();
            let mut local_spans = Vec::new();
            if let Some(flat) = decode_program_into(
                &blob,
                0,
                0,
                self.ctx.interner,
                &mut local_code,
                &mut local_spans,
            ) {
                from_l15 = true;
                Some(PrecompiledFile {
                    text: String::new(),
                    source_len: 0,
                    line_starts: None,
                    ast: None,
                    flat,
                    code: local_code,
                    spans: local_spans,
                })
            } else {
                None
            }
        } else {
            None
        };

        let compiled_opt = if let Some(pre) = precompiled.or(l15_precompiled) {
            Some(pre)
        } else {
            let text = if let Some(vsrc) = virtual_src {
                Some(vsrc.to_owned())
            } else {
                std::fs::read_to_string(&host).ok()
            };
            text.and_then(|text| {
                let defer = text.len() >= 256_000;
                let ast = if text.len() >= 850_000 {
                    parse_lazy(&text).ok()?
                } else {
                    parse(&text).ok()?
                };
                let mut local_code = Vec::new();
                let mut local_spans = Vec::new();
                let flat = compile_flat_into_opts(
                    &ast,
                    &text,
                    self.ctx.interner,
                    0,
                    0,
                    self.ctx.base_globals,
                    &[],
                    defer,
                    &mut self.compiler_scratch,
                    &mut local_code,
                    &mut local_spans,
                )
                .ok()?;
                let retained_ast = if flat.deferred.iter().any(|d| d.lazy_source_span.is_none()) {
                    Some(Arc::new(ast))
                } else {
                    None
                };
                let source_len = text.len();
                Some(PrecompiledFile {
                    text,
                    source_len,
                    line_starts: None,
                    ast: retained_ast,
                    flat,
                    code: local_code,
                    spans: local_spans,
                })
            })
        };

        let Some(mut pre) = compiled_opt else {
            self.shared.import_slots.lock().unwrap().remove(&canon);
            self.note_bail("import:compile_err");
            return None;
        };

        // 4. Publish compiled chunks with contiguous global `ChunkId`s & `SourceId` under brief lock.
        let (root_chunk, deferred_descs) = {
            let mut pub_guard = self.shared.publish.lock().unwrap();
            let base_chunk_id = pub_guard.next_chunk_id;
            let source_id = pub_guard.next_source_id;
            let num_chunks = pre.flat.chunks.len() as ChunkId;
            pub_guard.next_chunk_id += num_chunks;
            pub_guard.next_source_id += 1;

            relocate_precompiled_ops(&mut pre.code, base_chunk_id);
            let root_chunk = pre.flat.root_chunk + base_chunk_id;
            let mut regs_source = Vec::with_capacity(pre.flat.chunks.len());
            for ch in &mut pre.flat.chunks {
                ch.id += base_chunk_id;
                ch.source_id = source_id;
                for c in &mut ch.constants {
                    if let Constant::LazyAttrTemplate(tmpl) = c {
                        Arc::make_mut(tmpl).base_chunk_id += base_chunk_id;
                    }
                }
                regs_source.push((ch.num_regs, source_id));
            }
            for d in &mut pre.flat.deferred {
                d.chunk_id += base_chunk_id;
                d.source_id = source_id;
            }
            let (retained_text, line_starts) = if from_l15 {
                (String::new(), None)
            } else if pre.line_starts.is_some() {
                (pre.text, pre.line_starts)
            } else if is_immutable_store && pre.flat.deferred.is_empty() && canon == host {
                if let Some(starts) = compute_ascii_line_starts(&pre.text) {
                    (String::new(), Some(starts))
                } else {
                    (pre.text, None)
                }
            } else {
                (pre.text, None)
            };
            let had_deferred = !pre.flat.deferred.is_empty();
            let block = Arc::new(ParCompiledBlock {
                base_chunk_id,
                source_id,
                canon_path: canon.clone(),
                canon_str: canon.to_string_lossy().into_owned(),
                text: retained_text,
                source_len: pre.source_len,
                line_starts,
                ast: pre.ast,
                chunks: pre.flat.chunks,
                code: pre.code,
                spans: pre.spans,
                code_ranges: pre.flat.code_ranges,
                regs_source,
                root_chunk,
                from_l15,
                had_deferred,
            });
            pub_guard
                .entries
                .push(ParPublishEntryArc::Module(Arc::clone(&block)));
            pub_guard.source_blocks.push(Arc::clone(&block));
            pub_guard.chunk_spans.push(ParChunkSpan::Module(block));
            self.shared
                .source_count
                .store(pub_guard.source_blocks.len(), AtomicOrdering::Release);
            self.shared
                .span_count
                .store(pub_guard.chunk_spans.len(), AtomicOrdering::Release);
            (root_chunk, pre.flat.deferred)
        };
        if !deferred_descs.is_empty() {
            let mut map = self.shared.deferred_pending.lock().unwrap();
            for d in deferred_descs {
                map.insert(d.chunk_id, ParDeferredSlot::Pending(d));
            }
        }
        self.sync_local_sources();
        self.sync_local_spans();

        // 5. Evaluate the imported file's root chunk in parallel!
        self.depth += 1;
        let eval_res = self
            .run_chunk(root_chunk, ParUpvalues::None, None)
            .and_then(|v| self.force(v));
        self.depth -= 1;

        match eval_res {
            Some(whnf) if is_valid_whnf(whnf) => {
                self.published_any = true;
                self.maybe_flush_origins_to_shared();
                self.shared
                    .import_slots
                    .lock()
                    .unwrap()
                    .insert(canon.clone(), ParImportSlot::Done(whnf));
                self.local_raw_imports
                    .push((raw_path.to_path_buf(), canon.clone(), whnf));
                if virtual_src.is_none() {
                    if is_immutable_store {
                        self.local_traced_store_files.push(canon);
                    } else {
                        self.local_traced_local_files.push(host);
                    }
                }
                Some(whnf)
            }
            _ => {
                self.shared.import_slots.lock().unwrap().remove(&canon);
                None
            }
        }
    }

    fn par_exec_derivation_native(&mut self, drv_attrs_arg: Value) -> Option<Value> {
        let drv_attrs_val = self.force(drv_attrs_arg)?;
        let drv_aid = drv_attrs_val.as_attrset()?;

        let outputs_sym = self.ctx.syms.outputs;
        let output_syms: Vec<StringId> =
            if let Some(ov) = self.heap.attrset_get(drv_aid, outputs_sym) {
                let ov_forced = self.force(ov)?;
                let lid = ov_forced.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                if items.is_empty() {
                    return None;
                }
                let mut syms = Vec::with_capacity(items.len());
                for item in items {
                    let f = self.force(item)?;
                    let (sid, _) = self.heap.get_string(f, self.ctx.interner)?;
                    syms.push(sid);
                }
                syms
            } else {
                vec![self.ctx.syms.out]
            };

        let strict_thunk = self.make_call1_thunk(
            Value::builtin(BuiltinId::DerivationStrict as u16),
            drv_attrs_val,
        );
        let drv_path_sym = self.ctx.syms.drv_path;
        let out_path_sym = self.ctx.syms.out_path;
        let type_sym = self.ctx.syms.r#type;
        let output_name_sym = self.ctx.syms.output_name;
        let all_sym = self.ctx.syms.all;
        let drv_attrs_sym = self.ctx.syms.drv_attrs;
        let drv_type_val = Value::string_plain(self.ctx.syms.derivation);

        let drv_path_thunk = self.make_call2_thunk(
            Value::builtin(BuiltinId::GetAttr as u16),
            Value::string_plain(drv_path_sym),
            strict_thunk,
        );

        let mut placeholders = Vec::with_capacity(output_syms.len());
        let mut all_vals = Vec::with_capacity(output_syms.len());
        for _ in &output_syms {
            let pt = self.heap.alloc_placeholder_thunk();
            placeholders.push(pt);
            all_vals.push(Value::thunk(pt));
        }
        let all_list = Value::list(self.heap.alloc_list(&all_vals));

        let (orig_keys, orig_vals): (Vec<StringId>, Vec<Value>) = {
            let (_, ks, vs) = self.heap.attrset_flat_slices(drv_aid);
            (ks.to_vec(), vs.to_vec())
        };

        let mut first_out_val = Value::null();
        for (idx, &out_sym) in output_syms.iter().enumerate() {
            let out_path_thunk = self.make_call2_thunk(
                Value::builtin(BuiltinId::GetAttr as u16),
                Value::string_plain(out_sym),
                strict_thunk,
            );
            let mut entries = Vec::with_capacity(orig_keys.len() + output_syms.len() + 6);
            for (&k, &v) in orig_keys.iter().zip(orig_vals.iter()) {
                if k == all_sym
                    || k == drv_attrs_sym
                    || k == out_path_sym
                    || k == drv_path_sym
                    || k == type_sym
                    || k == output_name_sym
                    || output_syms.contains(&k)
                {
                    continue;
                }
                entries.push(AttrEntry { key: k, value: v });
            }
            for (&osym, &pval) in output_syms.iter().zip(all_vals.iter()) {
                if osym == all_sym
                    || osym == drv_attrs_sym
                    || osym == out_path_sym
                    || osym == drv_path_sym
                    || osym == type_sym
                    || osym == output_name_sym
                {
                    continue;
                }
                entries.push(AttrEntry {
                    key: osym,
                    value: pval,
                });
            }
            entries.push(AttrEntry {
                key: all_sym,
                value: all_list,
            });
            entries.push(AttrEntry {
                key: drv_attrs_sym,
                value: drv_attrs_val,
            });
            entries.push(AttrEntry {
                key: out_path_sym,
                value: out_path_thunk,
            });
            entries.push(AttrEntry {
                key: drv_path_sym,
                value: drv_path_thunk,
            });
            entries.push(AttrEntry {
                key: type_sym,
                value: drv_type_val,
            });
            entries.push(AttrEntry {
                key: output_name_sym,
                value: Value::string_plain(out_sym),
            });

            let out_val = Value::attrset(self.heap.alloc_attrset(entries));
            self.maybe_flush_origins_to_shared();
            self.heap.finish_thunk(placeholders[idx], out_val);
            if idx == 0 {
                first_out_val = out_val;
            }
        }
        Some(first_out_val)
    }

    fn par_collect_drv_context_ids(
        &self,
        ctx_id: u32,
        input_srcs: &mut Vec<StringId>,
        input_drvs: &mut FxHashMap<StringId, Vec<StringId>>,
    ) {
        if ctx_id == 0 {
            return;
        }
        let guard = self.shared.contexts.read().unwrap();
        for el in guard.get(ctx_id) {
            match *el {
                ContextElement::Plain(p) => input_srcs.push(p),
                ContextElement::DrvOutput { drv_path, output } => {
                    input_drvs.entry(drv_path).or_default().push(output);
                }
                ContextElement::AllDrvOutputs(p) => input_srcs.push(p),
            }
        }
    }

    fn par_coerce_drv_val(&mut self, val: Value) -> Option<(DrvStr, u32)> {
        let v = if val.is_thunk() {
            self.force(val)?
        } else {
            val
        };
        if let Some(sid) = v.as_plain_string() {
            return Some((DrvStr::Interned(sid), 0));
        }
        if v.as_ctx_string().is_some() {
            let (sid, ctx) = self.heap.get_string(v, self.ctx.interner)?;
            return Some((DrvStr::Interned(sid), ctx));
        }
        if let Some((s, ctx)) = self.heap.get_str(v, self.ctx.interner) {
            return Some((DrvStr::Owned(s.to_owned()), ctx));
        }
        if v.is_null() {
            return Some((DrvStr::Static(""), 0));
        }
        if let Some(b) = v.as_bool() {
            return Some((DrvStr::Static(if b { "1" } else { "" }), 0));
        }
        if let Some(lid) = v.as_list()
            && self.heap.list(lid).is_empty()
        {
            return Some((DrvStr::Static(""), 0));
        }
        let (s, ctx) = self.par_coerce_to_string_opts(v, true, true)?;
        Some((DrvStr::Owned(s), ctx))
    }

    fn par_path_to_store_string(&mut self, fs_path: &Path) -> Option<(String, u32)> {
        self.par_path_to_store_string_with_name(fs_path, None)
    }

    fn par_path_to_store_string_with_name(
        &mut self,
        fs_path: &Path,
        custom_name: Option<&str>,
    ) -> Option<(String, u32)> {
        let pstr = fs_path.to_str()?;
        let is_store = pstr.starts_with("/nix/store/");
        let Some(host) = self.resolve_readable_host_path(fs_path) else {
            self.note_bail("path_to_store:restricted");
            return None;
        };
        let cache_key = (fs_path.to_path_buf(), custom_name.map(str::to_owned));
        let store_path = if let Some(cached) = self.ctx.nar_path_cache.get(&cache_key) {
            cached.clone()
        } else if let Some((cached, _)) = self.shared.new_nar_paths.lock().unwrap().get(&cache_key)
        {
            cached.clone()
        } else {
            let store_name = crate::nar::store_name_for_path(fs_path, custom_name);
            let computed = if is_store
                && let Some(mount) = self.ctx.virtual_store_mounts.get(pstr)
                && let Some(ref hex) = mount.nar_sha256_hex
            {
                make_store_path("/nix/store", "source", hex, &store_name)
            } else {
                crate::nar::compute_nar_store_path(&host, Some(&store_name)).ok()?
            };
            self.shared.new_nar_paths.lock().unwrap().insert(
                cache_key,
                (
                    computed.clone(),
                    PendingStorePath {
                        fs_path: host.clone(),
                        name: store_name,
                        allowed_files: None,
                        recursive: true,
                    },
                ),
            );
            computed
        };
        if is_store {
            self.local_traced_store_files.push(fs_path.to_path_buf());
        } else if std::fs::symlink_metadata(&host).is_ok_and(|m| m.file_type().is_file()) {
            self.local_traced_local_files.push(host);
        }
        let sid = self.ctx.interner.intern(&store_path);
        let ctx = self.ctx_single(ContextElement::Plain(sid));
        Some((store_path, ctx))
    }

    fn par_path_to_store_string_filtered(
        &mut self,
        fs_path: &Path,
        host_path: &Path,
        custom_name: Option<&str>,
        allowed: BTreeSet<PathBuf>,
    ) -> Option<(String, u32)> {
        let store_name = crate::nar::store_name_for_path(fs_path, custom_name);
        let store_path = crate::nar::compute_nar_store_path_filtered(
            host_path,
            Some(&store_name),
            Some(&allowed),
        )
        .ok()?;
        if !is_immutable_store_path(host_path) {
            if std::fs::symlink_metadata(host_path).is_ok_and(|m| m.file_type().is_file()) {
                self.local_traced_local_files.push(host_path.to_path_buf());
            } else if allowed.len() <= 256 {
                for f in &allowed {
                    if std::fs::symlink_metadata(f).is_ok_and(|m| m.file_type().is_file()) {
                        self.local_traced_local_files.push(f.clone());
                    }
                }
            }
        }
        self.shared.new_pending_store_paths.write().unwrap().insert(
            store_path.clone(),
            PendingStorePath {
                fs_path: host_path.to_path_buf(),
                name: store_name,
                allowed_files: Some(allowed),
                recursive: true,
            },
        );
        let sid = self.ctx.interner.intern(&store_path);
        let ctx = self.ctx_single(ContextElement::Plain(sid));
        Some((store_path, ctx))
    }

    fn par_coerce_to_string_opts(
        &mut self,
        val: Value,
        coerce_more: bool,
        copy_to_store: bool,
    ) -> Option<(String, u32)> {
        let v = self.force(val)?;
        match v.tag() {
            ValueTag::String => {
                let (s, ctx) = self.heap.get_str(v, self.ctx.interner)?;
                Some((s.to_owned(), ctx))
            }
            ValueTag::Path => {
                let p = self.heap.path(v.as_path()?).to_owned();
                if copy_to_store {
                    let fs_path = Path::new(&p);
                    let Some(host) = self.resolve_readable_host_path(fs_path) else {
                        self.note_bail("coerce_path:restricted");
                        return None;
                    };
                    if std::fs::symlink_metadata(&host).is_ok() {
                        return self.par_path_to_store_string(fs_path);
                    }
                    if !p.starts_with("/nix/store/") && !p.starts_with('<') {
                        return None;
                    }
                }
                Some((p, 0))
            }
            ValueTag::AttrSet => {
                let aid = v.as_attrset()?;
                if let Some(f) = self.heap.attrset_get(aid, self.ctx.syms.to_string) {
                    let res = self.call_value(f, v)?;
                    return self.par_coerce_to_string_opts(res, coerce_more, copy_to_store);
                }
                if let Some(op) = self.heap.attrset_get(aid, self.ctx.syms.out_path) {
                    return self.par_coerce_to_string_opts(op, coerce_more, copy_to_store);
                }
                None
            }
            ValueTag::Int if coerce_more => Some((self.heap.get_int(v)?.to_string(), 0)),
            ValueTag::Float if coerce_more => Some((format!("{:.6}", v.as_float()?), 0)),
            ValueTag::Bool if coerce_more => {
                Some((if v.as_bool()? { "1" } else { "" }.to_owned(), 0))
            }
            ValueTag::Null if coerce_more => Some((String::new(), 0)),
            ValueTag::List if coerce_more => {
                let lid = v.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                let mut out = String::new();
                let mut ctx = 0u32;
                for (i, item) in items.into_iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    let (part, c) = self.par_coerce_to_string_opts(item, true, copy_to_store)?;
                    out.push_str(&part);
                    ctx = self.ctx_merge(ctx, c);
                }
                Some((out, ctx))
            }
            _ => None,
        }
    }

    fn par_exec_derivation_strict(&mut self, arg: Value) -> Option<Value> {
        let aid = self.force(arg)?.as_attrset()?;

        let ignore_nulls = if let Some(v) = self.heap.attrset_get(aid, self.ctx.syms.ignore_nulls) {
            self.force(v)?.as_bool()?
        } else if let Some(v) = self
            .heap
            .attrset_get(aid, self.ctx.syms.dunder_ignore_nulls)
        {
            self.force(v)?.as_bool()?
        } else {
            false
        };

        let structured_attrs =
            if let Some(v) = self.heap.attrset_get(aid, self.ctx.syms.structured_attrs) {
                self.force(v)?.as_bool()?
            } else {
                false
            };

        let (keys_vec, vals_vec): (Vec<StringId>, Vec<Value>) = {
            let (_, ks, vs) = self.heap.attrset_flat_slices(aid);
            (ks.to_vec(), vs.to_vec())
        };
        let n_attrs = keys_vec.len();
        if self.par_nest_depth == 0 && !structured_attrs && n_attrs >= 12 {
            let pending: Vec<Value> = vals_vec
                .iter()
                .copied()
                .filter(|&v| match v.tag() {
                    ValueTag::Thunk => self.heap.is_thunk_unevaluated(v.as_thunk().unwrap()),
                    ValueTag::AttrSet => {
                        let a = v.as_attrset().unwrap();
                        self.heap
                            .attrset_get(a, self.ctx.syms.out_path)
                            .is_some_and(|op| {
                                op.as_thunk()
                                    .is_some_and(|tid| self.heap.is_thunk_unevaluated(tid))
                            })
                            || self.heap.attrset_get(a, self.ctx.syms.to_string).is_some()
                    }
                    ValueTag::List => !self.heap.list(v.as_list().unwrap()).is_empty(),
                    _ => false,
                })
                .collect();
            if pending.len() >= 6 {
                self.par_fanout_nested(
                    &pending,
                    ParWorkMode::CoerceStr {
                        coerce_more: true,
                        copy_to_store: true,
                    },
                );
            }
        }
        let mut env_entries: Vec<(DrvStr, DrvStr)> = Vec::with_capacity(n_attrs + 4);
        let mut json_map: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
        let mut drv_name: Option<DrvStr> = None;
        let mut system: Option<DrvStr> = None;
        let mut builder: Option<DrvStr> = None;
        let mut drv_args: Vec<DrvStr> = Vec::new();
        let mut outputs: Vec<StringId> = vec![self.ctx.syms.out];
        let mut output_hash: Option<DrvStr> = None;
        let mut output_hash_algo: Option<DrvStr> = None;
        let mut output_hash_mode: DrvStr = DrvStr::Static("flat");
        let mut input_srcs_raw: Vec<StringId> = Vec::new();
        let mut input_drvs_raw: FxHashMap<StringId, Vec<StringId>> = FxHashMap::default();

        for idx in 0..n_attrs {
            let entry_key = keys_vec[idx];
            if entry_key == self.ctx.syms.ignore_nulls
                || entry_key == self.ctx.syms.dunder_ignore_nulls
            {
                continue;
            }
            let entry_val = vals_vec[idx];
            let val = if entry_val.is_thunk() {
                self.force(entry_val)?
            } else {
                entry_val
            };
            if ignore_nulls && val.is_null() {
                continue;
            }
            if structured_attrs && entry_key == self.ctx.syms.structured_attrs {
                continue;
            }
            let k_str = self.ctx.interner.resolve(entry_key);
            match k_str {
                "args" => {
                    let lid = val.as_list()?;
                    let items: Vec<Value> = self.heap.list(lid).to_vec();
                    drv_args.reserve(items.len());
                    for item in items {
                        let (s, ctx) = self.par_coerce_drv_val(item)?;
                        if ctx != 0 {
                            self.par_collect_drv_context_ids(
                                ctx,
                                &mut input_srcs_raw,
                                &mut input_drvs_raw,
                            );
                        }
                        drv_args.push(s);
                    }
                }
                "outputs" => {
                    let lid = val.as_list()?;
                    let items: Vec<Value> = self.heap.list(lid).to_vec();
                    outputs.clear();
                    outputs.reserve(items.len());
                    for item in items {
                        let iv = self.force(item)?;
                        let (sid, _) = self.heap.get_string(iv, self.ctx.interner)?;
                        outputs.push(sid);
                    }
                    if structured_attrs {
                        let (jv, ctx) = self.par_value_to_json(val)?;
                        if ctx != 0 {
                            self.par_collect_drv_context_ids(
                                ctx,
                                &mut input_srcs_raw,
                                &mut input_drvs_raw,
                            );
                        }
                        json_map.insert("outputs".to_owned(), jv);
                    } else if outputs.len() == 1 {
                        env_entries
                            .push((DrvStr::Interned(entry_key), DrvStr::Interned(outputs[0])));
                    } else {
                        let joined = outputs
                            .iter()
                            .map(|&sid| self.ctx.interner.resolve(sid))
                            .collect::<Vec<_>>()
                            .join(" ");
                        env_entries.push((DrvStr::Interned(entry_key), DrvStr::Owned(joined)));
                    }
                }
                "name" | "system" | "builder" | "outputHash" | "outputHashAlgo"
                | "outputHashMode" => {
                    let which = match k_str {
                        "name" => 0u8,
                        "system" => 1,
                        "builder" => 2,
                        "outputHash" => 3,
                        "outputHashAlgo" => 4,
                        _ => 5,
                    };
                    let (s, ctx) = self.par_coerce_drv_val(val)?;
                    if ctx != 0 {
                        self.par_collect_drv_context_ids(
                            ctx,
                            &mut input_srcs_raw,
                            &mut input_drvs_raw,
                        );
                    }
                    match which {
                        0 => drv_name = Some(s.clone()),
                        1 => system = Some(s.clone()),
                        2 => builder = Some(s.clone()),
                        3 => output_hash = Some(s.clone()),
                        4 => output_hash_algo = Some(s.clone()),
                        _ => output_hash_mode = s.clone(),
                    }
                    if structured_attrs {
                        let k_owned = self.ctx.interner.resolve(entry_key).to_owned();
                        json_map.insert(
                            k_owned,
                            serde_json::Value::String(s.into_string(self.ctx.interner)),
                        );
                    } else {
                        env_entries.push((DrvStr::Interned(entry_key), s));
                    }
                }
                _ => {
                    if structured_attrs {
                        let k_owned = k_str.to_owned();
                        let (jv, ctx) = self.par_value_to_json(val)?;
                        if ctx != 0 {
                            self.par_collect_drv_context_ids(
                                ctx,
                                &mut input_srcs_raw,
                                &mut input_drvs_raw,
                            );
                        }
                        json_map.insert(k_owned, jv);
                    } else {
                        let (s, ctx) = self.par_coerce_drv_val(val)?;
                        if ctx != 0 {
                            self.par_collect_drv_context_ids(
                                ctx,
                                &mut input_srcs_raw,
                                &mut input_drvs_raw,
                            );
                        }
                        env_entries.push((DrvStr::Interned(entry_key), s));
                    }
                }
            }
        }

        if structured_attrs {
            let json_str = serde_json::to_string(&serde_json::Value::Object(json_map)).ok()?;
            env_entries.push((DrvStr::Static("__json"), DrvStr::Owned(json_str)));
        }

        let name_val = drv_name?;
        let system_val = system?;
        let builder_val = builder?;
        let interner = self.ctx.interner;
        let name = name_val.as_str(interner);
        let system = system_val.as_str(interner);
        let builder = builder_val.as_str(interner);

        let mut input_srcs: Vec<&str> = input_srcs_raw
            .iter()
            .map(|&sid| interner.resolve(sid))
            .collect();
        input_srcs.sort_unstable();
        input_srcs.dedup();

        let mut input_drvs: Vec<(&str, Vec<&str>)> = Vec::with_capacity(input_drvs_raw.len());
        for (drv_sid, outs_raw) in &input_drvs_raw {
            let mut outs: Vec<&str> = outs_raw.iter().map(|&o| interner.resolve(o)).collect();
            outs.sort_unstable();
            outs.dedup();
            input_drvs.push((interner.resolve(*drv_sid), outs));
        }
        input_drvs.sort_unstable_by(|a, b| a.0.cmp(b.0));

        env_entries.sort_unstable_by(|a, b| a.0.as_str(interner).cmp(b.0.as_str(interner)));
        let env_set = |entries: &mut Vec<(DrvStr, DrvStr)>, key_sid: StringId, val: DrvStr| {
            let kstr = interner.resolve(key_sid);
            match entries.binary_search_by(|(k, _)| k.as_str(interner).cmp(kstr)) {
                Ok(idx) => entries[idx].1 = val,
                Err(idx) => entries.insert(idx, (DrvStr::Interned(key_sid), val)),
            }
        };

        let mut sorted_outputs: Vec<StringId> = outputs.clone();
        sorted_outputs.sort_unstable_by(|&a, &b| interner.resolve(a).cmp(interner.resolve(b)));

        let store_dir = "/nix/store";
        let mut out_paths: Vec<(StringId, String)> = Vec::with_capacity(sorted_outputs.len());
        let mut owned_mod_keys: Vec<String> = Vec::new();
        let mut modulo_input_drvs_owned: Vec<(String, Vec<&str>)> = Vec::new();
        let mut fods_modulo: Option<String> = None;
        let mut fod_aterm_algo: Option<String> = None;
        let mut fod_aterm_hex: Option<String> = None;

        if let Some(ref oh) = output_hash {
            let oh_str = oh.as_str(interner);
            let algo_opt = output_hash_algo.as_ref().map(|a| a.as_str(interner));
            let (algo, hex_hash) = crate::nar::normalize_fod_hash(oh_str, algo_opt).ok()?;
            let is_recursive = output_hash_mode.as_str(interner) == "recursive";
            let mode_prefix = if is_recursive { "r:" } else { "" };
            let out_path = if is_recursive && algo == "sha256" {
                make_store_path(store_dir, "source", &hex_hash, name)
            } else {
                let prefix = format!("fixed:out:{mode_prefix}{algo}:{hex_hash}:");
                let inner = sha256_hex(prefix.as_bytes());
                make_store_path(store_dir, "output:out", &inner, name)
            };
            let mod_preimage = format!("fixed:out:{mode_prefix}{algo}:{hex_hash}:{out_path}");
            fods_modulo = Some(sha256_hex(mod_preimage.as_bytes()));
            fod_aterm_algo = Some(format!("{mode_prefix}{algo}"));
            fod_aterm_hex = Some(hex_hash);
            let out_sym = self.ctx.syms.out;
            out_paths.push((out_sym, out_path.clone()));
            env_set(&mut env_entries, out_sym, DrvStr::Owned(out_path));
        } else {
            for &o_sid in &sorted_outputs {
                env_set(&mut env_entries, o_sid, DrvStr::Static(""));
            }
            if !input_drvs.is_empty() {
                let new_mods_guard = self.shared.new_drv_modulos.read().unwrap();
                let mut mod_map: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
                for (child_drv, outs) in &input_drvs {
                    let key: &str = self
                        .ctx
                        .drv_modulo_cache
                        .get(*child_drv)
                        .map(String::as_str)
                        .or_else(|| {
                            self.ctx
                                .pending_drvs
                                .get(*child_drv)
                                .map(|d| d.modulo_hash.as_str())
                        })
                        .or_else(|| new_mods_guard.get(*child_drv).map(String::as_str))
                        .unwrap_or(*child_drv);
                    mod_map
                        .entry(key.to_owned())
                        .or_default()
                        .extend(outs.iter().copied());
                }
                drop(new_mods_guard);
                for (k, s) in mod_map {
                    owned_mod_keys.push(k.clone());
                    modulo_input_drvs_owned.push((k, s.into_iter().collect()));
                }
            }
            let modulo_refs: Vec<(&str, Vec<&str>)> = modulo_input_drvs_owned
                .iter()
                .map(|(k, v)| (k.as_str(), v.clone()))
                .collect();
            let empty_outs: Vec<(&str, &str, &str, &str)> = sorted_outputs
                .iter()
                .map(|&o| (interner.resolve(o), "", "", ""))
                .collect();
            let out_hash_modulo = hash_aterm_sha256(
                &empty_outs,
                &modulo_refs,
                &input_srcs,
                system,
                builder,
                &drv_args,
                &env_entries,
                interner,
            );
            for &o_sid in &sorted_outputs {
                let o = interner.resolve(o_sid);
                let out_name = if o == "out" {
                    Cow::Borrowed(name)
                } else {
                    Cow::Owned(format!("{name}-{o}"))
                };
                let kind = format!("output:{o}");
                let p = make_store_path(store_dir, &kind, &out_hash_modulo, &out_name);
                out_paths.push((o_sid, p.clone()));
                env_set(&mut env_entries, o_sid, DrvStr::Owned(p));
            }
        }
        let _ = owned_mod_keys;

        let modulo_refs: Vec<(&str, Vec<&str>)> = modulo_input_drvs_owned
            .iter()
            .map(|(k, v)| (k.as_str(), v.clone()))
            .collect();
        let out_tuples: Vec<(&str, &str, &str, &str)> = sorted_outputs
            .iter()
            .map(|&o_sid| {
                let o = interner.resolve(o_sid);
                let p = out_paths
                    .iter()
                    .find(|(k, _)| *k == o_sid)
                    .map(|(_, v)| v.as_str())
                    .unwrap_or("");
                if let (Some(algo), Some(hex)) = (&fod_aterm_algo, &fod_aterm_hex) {
                    (o, p, algo.as_str(), hex.as_str())
                } else {
                    (o, p, "", "")
                }
            })
            .collect();

        let (drv_text_hash, modulo_hash, final_aterm_opt) = if self.ctx.record_drvs {
            let (final_aterm, tail_offset) = build_aterm_with_tail_offset(
                &out_tuples,
                &input_drvs,
                &input_srcs,
                system,
                builder,
                &drv_args,
                &env_entries,
                interner,
            );
            let drv_text_hash = sha256_hex(final_aterm.as_bytes());
            let modulo_hash = if let Some(fm) = fods_modulo {
                fm
            } else if input_drvs.is_empty() {
                drv_text_hash.clone()
            } else {
                hash_aterm_prefix_and_tail_sha256(
                    &out_tuples,
                    &modulo_refs,
                    &final_aterm.as_bytes()[tail_offset..],
                )
            };
            (drv_text_hash, modulo_hash, Some(final_aterm))
        } else if fods_modulo.is_some() || input_drvs.is_empty() {
            let drv_text_hash = hash_aterm_sha256(
                &out_tuples,
                &input_drvs,
                &input_srcs,
                system,
                builder,
                &drv_args,
                &env_entries,
                interner,
            );
            let modulo_hash = fods_modulo.unwrap_or_else(|| drv_text_hash.clone());
            (drv_text_hash, modulo_hash, None)
        } else {
            let mut tail = std::mem::take(&mut self.aterm_tail_scratch);
            tail.clear();
            write_aterm_tail(
                &mut tail,
                &input_srcs,
                system,
                builder,
                &drv_args,
                &env_entries,
                interner,
            );
            let drv_text_hash =
                hash_aterm_prefix_and_tail_sha256(&out_tuples, &input_drvs, tail.as_bytes());
            let modulo_hash =
                hash_aterm_prefix_and_tail_sha256(&out_tuples, &modulo_refs, tail.as_bytes());
            self.aterm_tail_scratch = tail;
            (drv_text_hash, modulo_hash, None)
        };

        let mut drv_ref_strs: Vec<&str> = Vec::with_capacity(input_srcs.len() + input_drvs.len());
        drv_ref_strs.extend(input_srcs.iter().copied());
        drv_ref_strs.extend(input_drvs.iter().map(|(k, _)| *k));
        drv_ref_strs.sort_unstable();
        drv_ref_strs.dedup();
        let text_kind = if drv_ref_strs.is_empty() {
            Cow::Borrowed("text")
        } else {
            let mut tk = String::with_capacity(5 + drv_ref_strs.len() * 54);
            tk.push_str("text:");
            for (i, r) in drv_ref_strs.iter().enumerate() {
                if i > 0 {
                    tk.push(':');
                }
                tk.push_str(r);
            }
            Cow::Owned(tk)
        };
        let suffix = format!("{name}.drv");
        let drv_path = make_store_path(store_dir, &text_kind, &drv_text_hash, &suffix);

        // Publish `modulo_hash` BEFORE returning so any parent derivation in the same batch sees it!
        self.shared
            .new_drv_modulos
            .write()
            .unwrap()
            .insert(drv_path.clone(), modulo_hash.clone());
        if let Some(final_aterm) = final_aterm_opt {
            let refs = drv_ref_strs.iter().map(|s| (*s).to_owned()).collect();
            let input_drv_keys = input_drvs.iter().map(|(k, _)| (*k).to_owned()).collect();
            let out_map: BTreeMap<String, String> = out_paths
                .iter()
                .map(|(k, v)| (interner.resolve(*k).to_owned(), v.clone()))
                .collect();
            self.local_pending_drvs.push(PendingDrv {
                drv_path: drv_path.clone(),
                suffix,
                aterm: final_aterm,
                modulo_hash,
                refs,
                input_drvs: input_drv_keys,
                outputs: out_map,
            });
        }

        let drv_path_sid = interner.intern(&drv_path);
        let mut res_entries = Vec::with_capacity(out_paths.len() + 1);
        let drv_ctx = self.ctx_single(ContextElement::AllDrvOutputs(drv_path_sid));
        let drv_val = self.heap.make_string(drv_path_sid, drv_ctx);
        res_entries.push(AttrEntry {
            key: self.ctx.syms.drv_path,
            value: drv_val,
        });
        for (out_sym, p) in out_paths {
            let p_sid = interner.intern(&p);
            let out_ctx = self.ctx_single(ContextElement::DrvOutput {
                drv_path: drv_path_sid,
                output: out_sym,
            });
            let p_val = self.heap.make_string(p_sid, out_ctx);
            res_entries.push(AttrEntry {
                key: out_sym,
                value: p_val,
            });
        }
        Some(Value::attrset(self.heap.alloc_attrset(res_entries)))
    }

    fn par_value_to_json(&mut self, val: Value) -> Option<(serde_json::Value, u32)> {
        let val = self.force(val)?;
        match val.tag() {
            ValueTag::Null => Some((serde_json::Value::Null, 0)),
            ValueTag::Bool => Some((serde_json::Value::Bool(val.as_bool()?), 0)),
            ValueTag::Int => Some((serde_json::Value::Number(self.heap.get_int(val)?.into()), 0)),
            ValueTag::Float => {
                let num = serde_json::Number::from_f64(val.as_float()?)?;
                Some((serde_json::Value::Number(num), 0))
            }
            ValueTag::String => {
                let (s, ctx) = self.heap.get_str(val, self.ctx.interner)?;
                Some((serde_json::Value::String(s.to_owned()), ctx))
            }
            ValueTag::Path => {
                let (s, ctx) = self.par_coerce_to_string_opts(val, false, true)?;
                Some((serde_json::Value::String(s), ctx))
            }
            ValueTag::List => {
                let lid = val.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                let mut arr = Vec::with_capacity(items.len());
                let mut ctx = 0u32;
                for item in items {
                    let (jv, c) = self.par_value_to_json(item)?;
                    arr.push(jv);
                    ctx = self.ctx_merge(ctx, c);
                }
                Some((serde_json::Value::Array(arr), ctx))
            }
            ValueTag::AttrSet => {
                let aid = val.as_attrset()?;
                if self.heap.attrset_get(aid, self.ctx.syms.out_path).is_some()
                    || self
                        .heap
                        .attrset_get(aid, self.ctx.syms.to_string)
                        .is_some()
                {
                    let (s, ctx) = self.par_coerce_to_string_opts(val, false, true)?;
                    return Some((serde_json::Value::String(s), ctx));
                }
                let mut pairs: Vec<(String, Value)> = {
                    let (_, ks, vs) = self.heap.attrset_flat_slices(aid);
                    ks.iter()
                        .zip(vs.iter())
                        .map(|(&k, &v)| (self.ctx.interner.resolve(k).to_owned(), v))
                        .collect()
                };
                pairs.sort_by(|a, b| a.0.cmp(&b.0));
                let mut map = serde_json::Map::with_capacity(pairs.len());
                let mut ctx = 0u32;
                for (k, v) in pairs {
                    let (jv, c) = self.par_value_to_json(v)?;
                    map.insert(k, jv);
                    ctx = self.ctx_merge(ctx, c);
                }
                Some((serde_json::Value::Object(map), ctx))
            }
            _ => None,
        }
    }

    fn par_json_to_value(&mut self, jv: &serde_json::Value) -> Value {
        match jv {
            serde_json::Value::Null => Value::null(),
            serde_json::Value::Bool(b) => Value::bool(*b),
            serde_json::Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    self.heap.make_int(i)
                } else {
                    Value::float(n.as_f64().unwrap_or(0.0))
                }
            }
            serde_json::Value::String(s) => self.heap.make_str(s, 0, self.ctx.interner),
            serde_json::Value::Array(arr) => {
                let vals: Vec<Value> = arr.iter().map(|v| self.par_json_to_value(v)).collect();
                Value::list(self.heap.alloc_list(&vals))
            }
            serde_json::Value::Object(map) => {
                let entries: Vec<AttrEntry> = map
                    .iter()
                    .map(|(k, v)| AttrEntry {
                        key: self.ctx.interner.intern(k),
                        value: self.par_json_to_value(v),
                    })
                    .collect();
                Value::attrset(self.heap.alloc_attrset(entries))
            }
        }
    }

    fn par_deep_force(&mut self, val: Value, depth: u32) -> Option<Value> {
        if depth > 64 {
            return None;
        }
        let v = self.force(val)?;
        match v.tag() {
            ValueTag::List => {
                let lid = v.as_list()?;
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                for item in items {
                    self.par_deep_force(item, depth + 1)?;
                }
            }
            ValueTag::AttrSet => {
                let aid = v.as_attrset()?;
                let vals: Vec<Value> = {
                    let (_, _, vs) = self.heap.attrset_flat_slices(aid);
                    vs.to_vec()
                };
                for item in vals {
                    self.par_deep_force(item, depth + 1)?;
                }
            }
            _ => {}
        }
        Some(v)
    }

    fn par_merge_sort(
        &mut self,
        slice: &mut [Value],
        scratch: &mut [Value],
        cmp: Value,
    ) -> Option<()> {
        let n = slice.len();
        if n <= 1 {
            return Some(());
        }
        let mid = n / 2;
        self.par_merge_sort(&mut slice[..mid], &mut scratch[..mid], cmp)?;
        self.par_merge_sort(&mut slice[mid..], &mut scratch[mid..], cmp)?;
        let (left, right) = slice.split_at(mid);
        let (mut i, mut j, mut k) = (0usize, 0usize, 0usize);
        while i < left.len() && j < right.len() {
            let lt_v = self.call_value2(cmp, right[j], left[i])?;
            let right_lt_left = self.force(lt_v)?.as_bool()?;
            if right_lt_left {
                scratch[k] = right[j];
                j += 1;
            } else {
                scratch[k] = left[i];
                i += 1;
            }
            k += 1;
        }
        while i < left.len() {
            scratch[k] = left[i];
            i += 1;
            k += 1;
        }
        while j < right.len() {
            scratch[k] = right[j];
            j += 1;
            k += 1;
        }
        slice.copy_from_slice(&scratch[..n]);
        Some(())
    }

    fn get_or_compile_regex(&mut self, pat_sid: StringId, anchored: bool) -> Option<Arc<Regex>> {
        let key = (pat_sid, anchored);
        if let Some(re) = self.ctx.regex_cache.get(&key) {
            return Some(Arc::clone(re));
        }
        if let Some(re) = self.local_regex_cache.get(&key) {
            return Some(Arc::clone(re));
        }
        let pat = self.ctx.interner.resolve(pat_sid);
        let compiled = Arc::new(if anchored {
            let full = format!("^(?:{pat})$");
            Regex::new(&full).ok()?
        } else {
            Regex::new(pat).ok()?
        });
        self.local_regex_cache.insert(key, Arc::clone(&compiled));
        Some(compiled)
    }

    fn par_lookup_attr_pos(&mut self, mut aid: AttrSetId, mut key: StringId) -> Option<Value> {
        for _ in 0..256 {
            let slot = self.heap.attrset_origin_slot(aid);
            let orig = if slot == 0 {
                AttrSetOrigin::None
            } else if slot == u32::MAX {
                if let Some(&(_, o)) = self.local_origins.iter().rev().find(|&&(a, _)| a == aid) {
                    o
                } else if let Some((_, table)) = self
                    .local_list_to_attrs_origins
                    .iter()
                    .rev()
                    .find(|(a, _)| *a == aid)
                {
                    let Some(&(_, elem_aid)) = table.iter().find(|&&(k, _)| k == key) else {
                        return Some(Value::null());
                    };
                    aid = elem_aid;
                    key = self.ctx.syms.value;
                    continue;
                } else if let Some(shared_orig) = self
                    .shared
                    .worker_origins
                    .read()
                    .unwrap()
                    .get(&aid)
                    .copied()
                {
                    shared_orig
                } else if let Some(table) = self
                    .shared
                    .worker_list_to_attrs_origins
                    .read()
                    .unwrap()
                    .get(&aid)
                    .cloned()
                {
                    let Some(&(_, elem_aid)) = table.iter().find(|&&(k, _)| k == key) else {
                        return Some(Value::null());
                    };
                    aid = elem_aid;
                    key = self.ctx.syms.value;
                    continue;
                } else {
                    self.shared
                        .any_attr_pos_queried
                        .store(true, AtomicOrdering::Relaxed);
                    self.bailed_on_contention = true;
                    self.note_bail("unsafe_get_attr_pos:foreign_worker");
                    return None;
                }
            } else {
                self.ctx
                    .attrset_origins
                    .get((slot - 1) as usize)
                    .copied()
                    .unwrap_or(AttrSetOrigin::None)
            };

            match orig {
                AttrSetOrigin::None => return Some(Value::null()),
                AttrSetOrigin::UniformValueAttr { sample_elem } => {
                    aid = sample_elem;
                    key = self.ctx.syms.value;
                }
                AttrSetOrigin::PerKeyValueAttr { slot } => {
                    let Some(table) = self.ctx.list_to_attrs_origins.get(slot as usize) else {
                        return Some(Value::null());
                    };
                    let Some(&(_, elem_aid)) = table.iter().find(|&&(k, _)| k == key) else {
                        return Some(Value::null());
                    };
                    aid = elem_aid;
                    key = self.ctx.syms.value;
                }
                AttrSetOrigin::Update { left, right } => {
                    aid = if self.heap.attrset_get(right, key).is_some() {
                        right
                    } else {
                        left
                    };
                }
                AttrSetOrigin::Derived { parent } => {
                    aid = parent;
                }
                AttrSetOrigin::Static {
                    chunk_id,
                    keys_const,
                } => {
                    let cref = self.resolve_chunk(chunk_id);
                    let (source_id, found_span) = {
                        let ch = cref.chunk(self.ctx);
                        let found = if let Some(Constant::KeyList(ks)) =
                            ch.constants.get(keys_const as usize)
                            && let Some(pos_idx) = ks.iter().position(|&k| k == key)
                            && let Some((_, spans)) =
                                ch.key_spans.iter().find(|&&(c, _)| c == keys_const)
                        {
                            spans.get(pos_idx).copied()
                        } else {
                            None
                        };
                        (ch.source_id, found)
                    };
                    if !self.source_has_path(source_id) {
                        return Some(Value::null());
                    }
                    return match found_span {
                        Some(sp) => Some(self.par_make_pos_attrset(source_id, sp)),
                        None => Some(Value::null()),
                    };
                }
                AttrSetOrigin::FunctionArgs { chunk_id } => {
                    let cref = self.resolve_chunk(chunk_id);
                    let (source_id, found_span) = {
                        let ch = cref.chunk(self.ctx);
                        let found = if let Some(ParamSpec::Pattern { formals, .. }) = &ch.param {
                            formals.iter().find(|f| f.name == key).map(|f| f.span)
                        } else {
                            None
                        };
                        (ch.source_id, found)
                    };
                    if !self.source_has_path(source_id) {
                        return Some(Value::null());
                    }
                    return match found_span {
                        Some(sp) => Some(self.par_make_pos_attrset(source_id, sp)),
                        None => Some(Value::null()),
                    };
                }
            }
        }
        Some(Value::null())
    }

    fn par_make_pos_attrset(&mut self, source_id: SourceId, span: Span) -> Value {
        let (file_name, line, column) = if source_id < self.ctx.base_sources_len {
            if let Some(file) = self.ctx.sources.get(source_id) {
                let (line, col) = if let Some(ref starts) = file.line_starts {
                    line_col_from_starts(starts, span.start)
                } else {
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
                    (line as i64, col as i64)
                };
                (file.name.clone(), line, col)
            } else {
                ("<unknown>".to_owned(), 1, 1)
            }
        } else if let Some(blk) = self.block_for_source(source_id) {
            let (line, col) = if let Some(ref starts) = blk.line_starts {
                line_col_from_starts(starts, span.start)
            } else {
                let owned;
                let text: &str = if blk.text.is_empty()
                    && !blk.canon_str.starts_with('<')
                    && let Ok(s) = std::fs::read_to_string(&blk.canon_path)
                {
                    owned = s;
                    &owned
                } else {
                    blk.text.as_str()
                };
                let byte_off = (span.start as usize).min(text.len());
                let prefix = &text[..byte_off];
                let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
                let last_nl = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
                let col = prefix[last_nl..].chars().count() + 1;
                (line as i64, col as i64)
            };
            (blk.canon_str.clone(), line, col)
        } else {
            ("<unknown>".to_owned(), 1, 1)
        };
        let entries = vec![
            AttrEntry {
                key: self.ctx.interner.intern("column"),
                value: self.heap.make_int(column),
            },
            AttrEntry {
                key: self.ctx.interner.intern("file"),
                value: Value::string_plain(self.ctx.interner.intern(&file_name)),
            },
            AttrEntry {
                key: self.ctx.interner.intern("line"),
                value: self.heap.make_int(line),
            },
        ];
        Value::attrset(self.heap.alloc_attrset(entries))
    }
}

#[cfg(feature = "jit")]
impl jix_jit::ValueJitHost for ParWorker<'_> {
    #[inline]
    fn jit_force(&mut self, val: Value) -> Option<Value> {
        self.force(val)
    }

    #[inline]
    fn jit_eq(&mut self, a: Value, b: Value) -> Option<bool> {
        self.values_equal(a, b)
    }

    #[inline]
    fn jit_eq_str(&mut self, a: Value, rhs: StringId) -> Option<bool> {
        if let Some(sid) = a.as_plain_string() {
            return Some(sid == rhs);
        }
        Some(
            self.heap
                .get_str(a, self.ctx.interner)
                .is_some_and(|(s, _)| s == self.ctx.interner.resolve(rhs)),
        )
    }

    fn jit_binop(&mut self, op_kind: u8, a: Value, b: Value) -> Option<Value> {
        match op_kind {
            jix_jit::JIT_OP_ADD => {
                if let (Some(x), Some(y)) = (self.heap.get_int(a), self.heap.get_int(b)) {
                    Some(self.heap.make_int(x.checked_add(y)?))
                } else if let (Some(x), Some(y)) = (a.as_float(), b.as_float()) {
                    Some(Value::float(x + y))
                } else if let (Some(x), Some(y)) = (self.heap.get_int(a), b.as_float()) {
                    Some(Value::float((x as f64) + y))
                } else if let (Some(x), Some(y)) = (a.as_float(), self.heap.get_int(b)) {
                    Some(Value::float(x + (y as f64)))
                } else if let (Some((sa, ca)), Some((sb, cb))) = (
                    self.heap.get_str(a, self.ctx.interner),
                    self.heap.get_str(b, self.ctx.interner),
                ) {
                    let mut buf = std::mem::take(&mut self.str_scratch);
                    buf.clear();
                    buf.push_str(sa);
                    buf.push_str(sb);
                    let ctx = self.ctx_merge(ca, cb);
                    let res = self.heap.make_str(&buf, ctx, self.ctx.interner);
                    if buf.capacity() <= 4096 {
                        self.str_scratch = buf;
                    }
                    Some(res)
                } else {
                    None
                }
            }
            jix_jit::JIT_OP_SUB => {
                let (x, y) = (self.heap.get_int(a)?, self.heap.get_int(b)?);
                Some(self.heap.make_int(x.checked_sub(y)?))
            }
            jix_jit::JIT_OP_MUL => {
                let (x, y) = (self.heap.get_int(a)?, self.heap.get_int(b)?);
                Some(self.heap.make_int(x.checked_mul(y)?))
            }
            jix_jit::JIT_OP_DIV => {
                let (x, y) = (self.heap.get_int(a)?, self.heap.get_int(b)?);
                if y == 0 {
                    return None;
                }
                Some(self.heap.make_int(x.checked_div(y)?))
            }
            jix_jit::JIT_OP_LT => self
                .compare_values(a, b)
                .map(|o| Value::bool(o == Ordering::Less)),
            jix_jit::JIT_OP_LE => self
                .compare_values(a, b)
                .map(|o| Value::bool(o != Ordering::Greater)),
            jix_jit::JIT_OP_GT => self
                .compare_values(a, b)
                .map(|o| Value::bool(o == Ordering::Greater)),
            jix_jit::JIT_OP_GE => self
                .compare_values(a, b)
                .map(|o| Value::bool(o != Ordering::Less)),
            jix_jit::JIT_OP_ATTR_UPDATE => {
                let lv = if a.is_thunk() { self.force(a)? } else { a };
                let rv = if b.is_thunk() { self.force(b)? } else { b };
                let (l, r) = (lv.as_attrset()?, rv.as_attrset()?);
                let merged = self.heap.attrset_update(l, r);
                if merged != l && merged != r {
                    self.record_origin(merged, AttrSetOrigin::update(l, r));
                }
                Some(Value::attrset(merged))
            }
            jix_jit::JIT_OP_LIST_CONCAT => {
                let lv = if a.is_thunk() { self.force(a)? } else { a };
                let rv = if b.is_thunk() { self.force(b)? } else { b };
                let (l1, l2) = (lv.as_list()?, rv.as_list()?);
                Some(Value::list(self.heap.alloc_list_concat(l1, l2)))
            }
            jix_jit::JIT_OP_NEG => match a.tag() {
                ValueTag::Int => {
                    let n = self.heap.get_int(a)?;
                    Some(self.heap.make_int(n.checked_neg()?))
                }
                ValueTag::Float => Some(Value::float(-a.as_float()?)),
                _ => None,
            },
            _ => None,
        }
    }

    #[inline]
    fn jit_has_attr(&mut self, set: Value, key: StringId) -> Option<bool> {
        Some(
            set.as_attrset()
                .is_some_and(|aid| self.heap.attrset_contains_key(aid, key)),
        )
    }

    #[inline]
    fn jit_select_attr(&mut self, set: Value, key: StringId, force: bool) -> Option<Value> {
        let aid = set.as_attrset()?;
        let val = self.heap.attrset_get(aid, key)?;
        if force && val.is_thunk() {
            self.force(val)
        } else {
            Some(val)
        }
    }

    #[inline]
    fn jit_try_select_attr(&mut self, set: Value, key: StringId) -> Option<Option<Value>> {
        match set.as_attrset() {
            Some(aid) => Some(self.heap.attrset_get(aid, key)),
            None => Some(None),
        }
    }

    #[inline]
    fn jit_attrset_flat_shape(&self, _set: Value, _key: StringId) -> Option<(u64, u32, u32)> {
        // Unused in `call_value_fn_readonly` mode (never mutates shared `ShapePicEntry`).
        None
    }

    #[inline]
    fn jit_load_global(&mut self, name: StringId) -> Option<Value> {
        self.ctx.globals.get(&name).copied()
    }

    #[inline]
    fn jit_call1(&mut self, callee: Value, arg: Value) -> Option<Value> {
        self.call_value(callee, arg)
    }

    #[inline]
    fn jit_call2(&mut self, callee: Value, arg1: Value, arg2: Value) -> Option<Value> {
        self.call_value2(callee, arg1, arg2)
    }

    #[inline]
    fn jit_call_builtin1(&mut self, builtin: u16, arg: Value) -> Option<Value> {
        let bid = builtin_from_u16_fast(builtin)?;
        self.exec_builtin(bid, &[arg])
    }

    #[inline]
    fn jit_call_builtin2(&mut self, builtin: u16, arg1: Value, arg2: Value) -> Option<Value> {
        let bid = builtin_from_u16_fast(builtin)?;
        self.exec_builtin(bid, &[arg1, arg2])
    }

    #[inline]
    fn jit_call_builtin3(
        &mut self,
        builtin: u16,
        arg1: Value,
        arg2: Value,
        arg3: Value,
    ) -> Option<Value> {
        let bid = builtin_from_u16_fast(builtin)?;
        self.exec_builtin(bid, &[arg1, arg2, arg3])
    }

    fn jit_make_static_attrset(
        &mut self,
        chunk_id: ChunkId,
        keys_const: u32,
        vals: &[Value],
    ) -> Option<Value> {
        if vals.is_empty() {
            return Some(self.ctx.empty_attrset);
        }
        let cached_aid = if (chunk_id as usize) < self.ctx.chunk_const_base.len() {
            let cache_idx = self.ctx.chunk_const_base[chunk_id as usize] + keys_const as usize;
            match &self.ctx.key_slice_cache[cache_idx] {
                KeySliceEntry::Sorted(ks) => Some(self.heap.alloc_attrset_with_keys(*ks, vals)),
                KeySliceEntry::Permuted { keys, perm } => Some(
                    self.heap
                        .alloc_attrset_with_keys_permuted(*keys, vals, perm),
                ),
                KeySliceEntry::Uninit | KeySliceEntry::Path(_) => None,
            }
        } else {
            None
        };
        let aid = if let Some(aid) = cached_aid {
            aid
        } else {
            let cref = self.resolve_chunk(chunk_id);
            let ch = cref.chunk(self.ctx);
            let Constant::KeyList(ks) = ch.constants.get(keys_const as usize)? else {
                return None;
            };
            let keys = ks.as_slice();
            if keys.windows(2).all(|w| w[0] < w[1]) {
                self.heap.alloc_attrset_soa(keys, vals)
            } else {
                let entries: Vec<AttrEntry> = keys
                    .iter()
                    .copied()
                    .zip(vals.iter().copied())
                    .map(|(key, value)| AttrEntry { key, value })
                    .collect();
                self.heap.alloc_attrset(entries)
            }
        };
        if self.source_has_path(self.val_jit_cur_source_id) {
            self.record_origin(aid, AttrSetOrigin::static_lit(chunk_id, keys_const));
        }
        Some(Value::attrset(aid))
    }

    #[inline]
    fn jit_make_list(&mut self, vals: &[Value]) -> Value {
        if vals.is_empty() {
            self.ctx.empty_list
        } else {
            Value::list(self.heap.alloc_list(vals))
        }
    }

    fn jit_concat_strings(&mut self, vals: &[Value]) -> Option<Value> {
        let mut buf = std::mem::take(&mut self.str_scratch);
        buf.clear();
        let mut ctx = 0u32;
        for &raw in vals {
            if let Some(sid) = raw.as_plain_string() {
                buf.push_str(self.ctx.interner.resolve(sid));
                continue;
            }
            let v = if raw.is_thunk() {
                match self.force(raw) {
                    Some(v) => v,
                    None => {
                        if buf.capacity() <= 4096 {
                            self.str_scratch = buf;
                        }
                        return None;
                    }
                }
            } else {
                raw
            };
            if let Some((s, pctx)) = self.heap.get_str(v, self.ctx.interner) {
                buf.push_str(s);
                ctx = self.ctx_merge(ctx, pctx);
            } else if let Some((part, pctx)) = self.par_coerce_to_string_opts(v, false, true) {
                buf.push_str(&part);
                ctx = self.ctx_merge(ctx, pctx);
            } else {
                if buf.capacity() <= 4096 {
                    self.str_scratch = buf;
                }
                return None;
            }
        }
        let res = self.heap.make_str(&buf, ctx, self.ctx.interner);
        if buf.capacity() <= 4096 {
            self.str_scratch = buf;
        }
        Some(res)
    }

    #[inline]
    fn jit_make_closure(&mut self, chunk: ChunkId, uvs: &[Value]) -> Value {
        Value::closure(
            self.heap
                .alloc_closure_with_slice(chunk, uvs, ArenaSlice::empty()),
        )
    }

    #[inline]
    fn jit_make_thunk(&mut self, chunk: ChunkId, uvs: &[Value]) -> Value {
        Value::thunk(
            self.heap
                .alloc_thunk_with_slice(chunk, uvs, ArenaSlice::empty()),
        )
    }

    #[inline]
    fn jit_make_select_thunk(&mut self, set: Value, key: StringId) -> Value {
        Value::thunk(
            self.heap
                .alloc_select_attr_thunk(self.ctx.select_attr_thunk_chunk, set, key),
        )
    }

    #[inline]
    fn jit_alloc_thunk(&mut self) -> Value {
        Value::thunk(self.heap.alloc_placeholder_thunk())
    }

    #[inline]
    fn jit_init_thunk(&mut self, thunk: Value, chunk: ChunkId, uvs: &[Value]) {
        if let Some(tid) = thunk.as_thunk() {
            self.heap
                .init_thunk_with_slice(tid, chunk, uvs, ArenaSlice::empty());
        }
    }

    #[inline]
    fn jit_init_select_thunk(&mut self, thunk: Value, set: Value, key: StringId) {
        if let Some(tid) = thunk.as_thunk() {
            self.heap
                .init_select_attr_thunk(tid, self.ctx.select_attr_thunk_chunk, set, key);
        }
    }

    fn jit_make_dyn_attrset(
        &mut self,
        chunk_id: ChunkId,
        plan_const: u32,
        regs: &[Value],
    ) -> Option<Value> {
        let base = self.reg_top;
        let needed = base + regs.len();
        if needed > self.reg_stack.len() {
            let cap = needed.max(self.reg_stack.len().saturating_mul(2));
            self.reg_stack.resize(cap, Value::null());
        }
        self.reg_stack[base..needed].copy_from_slice(regs);
        self.reg_top = needed;
        let res = self
            .exec_make_dyn_attrset(chunk_id, base, plan_const, 0, regs.len() as u16)
            .map(Value::attrset);
        self.reg_top = base;
        res
    }

    fn jit_select_attr_dyn(&mut self, set: Value, key: Value) -> Option<Value> {
        let sv = if set.is_thunk() {
            self.force(set)?
        } else {
            set
        };
        let aid = sv.as_attrset()?;
        let kv = if key.is_thunk() {
            self.force(key)?
        } else {
            key
        };
        let (ks, _) = self.heap.get_string(kv, self.ctx.interner)?;
        self.heap.attrset_get(aid, ks)
    }

    fn jit_try_select_attr_dyn(&mut self, set: Value, key: Value) -> Option<Option<Value>> {
        let sv = if set.is_thunk() {
            self.force(set)?
        } else {
            set
        };
        let kv = if key.is_thunk() {
            self.force(key)?
        } else {
            key
        };
        let (ks, _) = self.heap.get_string(kv, self.ctx.interner)?;
        match sv.as_attrset() {
            Some(aid) => Some(self.heap.attrset_get(aid, ks)),
            None => Some(None),
        }
    }

    fn jit_check_no_extra_attrs(
        &mut self,
        chunk_id: ChunkId,
        allowed_const: u32,
        set: Value,
    ) -> bool {
        let Some(aid) = set.as_attrset() else {
            return false;
        };
        let cref = self.resolve_chunk(chunk_id);
        let ch = cref.chunk(self.ctx);
        let Some(Constant::KeyList(allowed)) = ch.constants.get(allowed_const as usize) else {
            return false;
        };
        let keys = self.heap.attrset_keys_readonly(aid);
        keys.iter().all(|k| allowed.contains(k))
    }

    fn jit_match_formals(
        &mut self,
        chunk_id: ChunkId,
        table_const: u32,
        ellipsis: bool,
        set: Value,
        regs_out: &mut [Value],
    ) -> bool {
        let Some(aid) = set.as_attrset() else {
            return false;
        };
        let cref = self.resolve_chunk(chunk_id);
        let ch = cref.chunk(self.ctx);
        let Some(Constant::FormalTable(table)) = ch.constants.get(table_const as usize) else {
            return false;
        };
        let mut matched = 0usize;
        for entry in table.as_slice() {
            let r = entry.dst_reg as usize;
            if r >= regs_out.len() {
                return false;
            }
            if let Some(val) = self.heap.attrset_get(aid, entry.name) {
                regs_out[r] = val;
                if let FormalDefault::Thunk(flag_reg) = entry.default {
                    let fr = flag_reg as usize;
                    if fr >= regs_out.len() {
                        return false;
                    }
                    regs_out[fr] = Value::bool(false);
                }
                matched += 1;
            } else {
                match entry.default {
                    FormalDefault::Required => return false,
                    FormalDefault::Thunk(flag_reg) => {
                        let fr = flag_reg as usize;
                        if fr >= regs_out.len() {
                            return false;
                        }
                        regs_out[fr] = Value::bool(true);
                        let tid = self.heap.alloc_placeholder_thunk();
                        regs_out[r] = Value::thunk(tid);
                    }
                    FormalDefault::Null => regs_out[r] = Value::null(),
                    FormalDefault::Bool(b) => regs_out[r] = Value::bool(b),
                    FormalDefault::Int(n) => regs_out[r] = Value::int_inline(n as i64),
                    FormalDefault::String(s) => regs_out[r] = Value::string_plain(s),
                    FormalDefault::EmptyList => regs_out[r] = self.ctx.empty_list,
                    FormalDefault::EmptyAttrSet => regs_out[r] = self.ctx.empty_attrset,
                }
            }
        }
        ellipsis || matched == self.heap.attrset_len(aid)
    }

    #[inline]
    fn jit_assert_bool(&mut self, val: Value) -> bool {
        let Some(v) = (if val.is_thunk() {
            self.force(val)
        } else {
            Some(val)
        }) else {
            return false;
        };
        v.as_bool() == Some(true)
    }
}
