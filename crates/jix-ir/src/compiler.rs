use std::collections::BTreeMap;
use std::sync::Arc;

use jix_arena::{FxHashMap, FxHashSet, Interner, StringId};
use jix_syntax::{
    Ast, AttrSegment, BinaryOp, Binding, Expr, ExprId, Param, Range, Span, StringPart, UnaryOp,
};
use thiserror::Error;

use crate::bytecode::{
    AttrKeyStep, CaptureSource, Chunk, ChunkId, CompiledProgram, Constant, DeferredChunkDesc,
    DirectBuiltinSpec, DynAttrEntry, FlatCompiledChunks, FormalDefault, FormalMatchEntry,
    FormalSpec, LazyAttrTemplate, Op, ParamSpec, Reg, lookup_direct_builtin,
    lookup_global_direct_builtin,
};
use crate::strictness::{
    is_param_strict, is_param_strict_with_builtins, is_pure_literal, is_pure_record_literal,
    is_trivially_whnf,
};

#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[error("{message}")]
pub struct CompileError {
    pub message: String,
    pub span: Span,
}

/// Built-in top-level global names in Nix (shadow `with`, shadowed by lexical bindings).
pub const GLOBAL_NAMES: &[&str] = &[
    "true",
    "false",
    "null",
    "builtins",
    "abort",
    "baseNameOf",
    "derivation",
    "derivationStrict",
    "dirOf",
    "fetchGit",
    "fetchMercurial",
    "fetchTarball",
    "fetchTree",
    "fromTOML",
    "import",
    "isNull",
    "map",
    "placeholder",
    "removeAttrs",
    "scopedImport",
    "throw",
    "toString",
    // Legacy double-underscore aliases in Nix
    "__add",
    "__addDrvOutputDependencies",
    "__addErrorContext",
    "__all",
    "__any",
    "__appendContext",
    "__attrNames",
    "__attrValues",
    "__bitAnd",
    "__bitOr",
    "__bitXor",
    "__break",
    "__catAttrs",
    "__ceil",
    "__compareVersions",
    "__concatLists",
    "__concatMap",
    "__concatStringsSep",
    "__convertHash",
    "__curPos",
    "__currentSystem",
    "__currentTime",
    "__deepSeq",
    "__div",
    "__elem",
    "__elemAt",
    "__filter",
    "__filterSource",
    "__findFile",
    "__flakeRefToString",
    "__floor",
    "__foldl'",
    "__fromJSON",
    "__fromTOML",
    "__functionArgs",
    "__genList",
    "__genericClosure",
    "__getAttr",
    "__getContext",
    "__getEnv",
    "__groupBy",
    "__hasAttr",
    "__hasContext",
    "__hashFile",
    "__hashString",
    "__head",
    "__intersectAttrs",
    "__isAttrs",
    "__isBool",
    "__isFloat",
    "__isFunction",
    "__parseFlakeRef",
    "__isInt",
    "__isList",
    "__isPath",
    "__isString",
    "__langVersion",
    "__length",
    "__lessThan",
    "__listToAttrs",
    "__mapAttrs",
    "__match",
    "__mul",
    "__nixPath",
    "__nixVersion",
    "__parseDrvName",
    "__partition",
    "__path",
    "__pathExists",
    "__readDir",
    "__readFile",
    "__readFileType",
    "__replaceStrings",
    "__seq",
    "__sort",
    "__split",
    "__splitVersion",
    "__storeDir",
    "__storePath",
    "__stringLength",
    "__sub",
    "__substring",
    "__tail",
    "__toFile",
    "__toJSON",
    "__toPath",
    "__toXML",
    "__trace",
    "__traceVerbose",
    "__tryEval",
    "__typeOf",
    "__unsafeDiscardOutputDependency",
    "__unsafeDiscardStringContext",
    "__unsafeGetAttrPos",
    "__warn",
    "__zipAttrsWith",
];

/// Build the default global symbol table once and reuse across all compiled files.
pub fn default_globals(interner: &Interner) -> FxHashSet<StringId> {
    GLOBAL_NAMES.iter().map(|&n| interner.intern(n)).collect()
}

/// Compile a parsed `Ast` into register-based bytecode chunks.
pub fn compile(
    ast: &Ast,
    src: &str,
    interner: &Interner,
    source_id: u32,
    base_chunk_id: ChunkId,
    extra_globals: &[StringId],
) -> Result<CompiledProgram, CompileError> {
    let globals = default_globals(interner);
    compile_with_globals(
        ast,
        src,
        interner,
        source_id,
        base_chunk_id,
        &globals,
        extra_globals,
    )
}

#[derive(Clone, Copy)]
struct LocalBinding {
    name: StringId,
    reg: Reg,
    is_strict_fn: bool,
    builtin: Option<DirectBuiltinSpec>,
}

/// Reusable scratch buffer pools shared across compiled files in a VM session,
/// eliminating millions of per-chunk temporary `Vec` malloc/free cycles.
#[derive(Default)]
pub struct CompilerScratch {
    pool_locals: Vec<Vec<LocalBinding>>,
    pool_marks: Vec<Vec<usize>>,
    pool_upvalues: Vec<Vec<UpvalueSource>>,
    pool_code: Vec<Vec<Op>>,
    pool_spans: Vec<Vec<Span>>,
}

impl CompilerScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Compile a parsed `Ast` reusing a precomputed `base_globals` set (avoids re-interning
/// ~110 global names on every imported `.nix` file).
pub fn compile_with_globals(
    ast: &Ast,
    src: &str,
    interner: &Interner,
    source_id: u32,
    base_chunk_id: ChunkId,
    base_globals: &FxHashSet<StringId>,
    extra_globals: &[StringId],
) -> Result<CompiledProgram, CompileError> {
    let mut scratch = CompilerScratch::new();
    let builtins_sym = interner.get("builtins");
    let mut compiler = Compiler {
        ast,
        src,
        interner,
        source_id,
        base_chunk_id,
        base_globals,
        extra_globals,
        builtins_sym,
        chunks: Vec::new(),
        fns: Vec::with_capacity(16),
        scratch: &mut scratch,
        flat: None,
        allow_lazy_chunks: false,
        deferred: Vec::new(),
        root_override_chunk_id: None,
        root_prebound_upvalues: FxHashMap::default(),
    };

    let root_chunk = compiler.compile_unit(ast.root, None, None, ast.span(ast.root), |_| Ok(()))?;
    Ok(CompiledProgram {
        chunks: compiler.chunks,
        root_chunk,
    })
}

/// Compile a parsed `Ast` directly into flat VM-wide `code_pool` and `span_pool` buffers,
/// recycling per-chunk scratch `Vec`s across chunks and across files via `scratch`.
#[allow(clippy::too_many_arguments)]
pub fn compile_flat_into(
    ast: &Ast,
    src: &str,
    interner: &Interner,
    source_id: u32,
    base_chunk_id: ChunkId,
    base_globals: &FxHashSet<StringId>,
    extra_globals: &[StringId],
    scratch: &mut CompilerScratch,
    code_pool: &mut Vec<Op>,
    span_pool: &mut Vec<Span>,
) -> Result<FlatCompiledChunks, CompileError> {
    compile_flat_into_opts(
        ast,
        src,
        interner,
        source_id,
        base_chunk_id,
        base_globals,
        extra_globals,
        false,
        scratch,
        code_pool,
        span_pool,
    )
}

/// Compile a parsed `Ast` directly into flat `code_pool` / `span_pool` buffers with optional
/// lazy on-demand thunk deferral for giant static non-`rec` attrsets (`>= 128` attributes,
/// e.g. `all-packages.nix`, `hackage-packages.nix`, `python-packages.nix`).
#[allow(clippy::too_many_arguments)]
pub fn compile_flat_into_opts(
    ast: &Ast,
    src: &str,
    interner: &Interner,
    source_id: u32,
    base_chunk_id: ChunkId,
    base_globals: &FxHashSet<StringId>,
    extra_globals: &[StringId],
    allow_lazy_chunks: bool,
    scratch: &mut CompilerScratch,
    code_pool: &mut Vec<Op>,
    span_pool: &mut Vec<Span>,
) -> Result<FlatCompiledChunks, CompileError> {
    let saved_code_len = code_pool.len();
    let saved_span_len = span_pool.len();
    let builtins_sym = interner.get("builtins");
    let mut compiler = Compiler {
        ast,
        src,
        interner,
        source_id,
        base_chunk_id,
        base_globals,
        extra_globals,
        builtins_sym,
        chunks: Vec::new(),
        fns: Vec::with_capacity(16),
        scratch,
        flat: Some(FlatPools {
            code_pool,
            span_pool,
            ranges: Vec::new(),
        }),
        allow_lazy_chunks: allow_lazy_chunks && extra_globals.is_empty(),
        deferred: Vec::new(),
        root_override_chunk_id: None,
        root_prebound_upvalues: FxHashMap::default(),
    };

    match compiler.compile_unit(ast.root, None, None, ast.span(ast.root), |_| Ok(())) {
        Ok(root_chunk) => {
            let code_ranges = compiler.flat.map(|f| f.ranges).unwrap_or_default();
            Ok(FlatCompiledChunks {
                chunks: compiler.chunks,
                code_ranges,
                root_chunk,
                deferred: compiler.deferred,
            })
        }
        Err(err) => {
            if let Some(flat) = compiler.flat {
                flat.code_pool.truncate(saved_code_len);
                flat.span_pool.truncate(saved_span_len);
            }
            Err(err)
        }
    }
}

/// Compile a single deferred thunk body on demand (first `Vm::force()` of a lazy attrset entry).
///
/// The returned `FlatCompiledChunks` has:
/// - `chunks[0]` / `code_ranges[0]`: compiled replacement for `desc.chunk_id`
/// - `chunks[1..]` / `code_ranges[1..]`: any new nested chunks starting at `next_chunk_id`
#[allow(clippy::too_many_arguments)]
pub fn compile_deferred_expr_into(
    ast: &Ast,
    src: &str,
    interner: &Interner,
    desc: &DeferredChunkDesc,
    next_chunk_id: ChunkId,
    base_globals: &FxHashSet<StringId>,
    scratch: &mut CompilerScratch,
    code_pool: &mut Vec<Op>,
    span_pool: &mut Vec<Span>,
) -> Result<FlatCompiledChunks, CompileError> {
    let saved_code_len = code_pool.len();
    let saved_span_len = span_pool.len();
    let builtins_sym = interner.get("builtins");
    let mut root_prebound_upvalues: FxHashMap<StringId, u16> =
        FxHashMap::with_capacity_and_hasher(desc.env_names.len(), Default::default());
    for (idx, &sym) in desc.env_names.iter().enumerate() {
        root_prebound_upvalues.insert(sym, idx as u16);
    }
    let mut compiler = Compiler {
        ast,
        src,
        interner,
        source_id: desc.source_id,
        base_chunk_id: next_chunk_id,
        base_globals,
        extra_globals: &[],
        builtins_sym,
        chunks: Vec::new(),
        fns: Vec::with_capacity(8),
        scratch,
        flat: Some(FlatPools {
            code_pool,
            span_pool,
            ranges: Vec::new(),
        }),
        allow_lazy_chunks: desc.lazy_source_span.is_none(),
        deferred: Vec::new(),
        root_override_chunk_id: Some(desc.chunk_id),
        root_prebound_upvalues,
    };

    let has_with = desc.has_with;
    let root_expr = if desc.lazy_source_span.is_some() {
        ast.root
    } else {
        desc.expr_id
    };
    match compiler.compile_unit(root_expr, None, None, desc.span, |c| {
        if has_with {
            c.cur_mut().with_depth = 1;
        }
        Ok(())
    }) {
        Ok(root_chunk) => {
            if let Some(root_ch) = compiler.chunks.first_mut() {
                root_ch.num_upvalues = desc.env_names.len() as u16;
            }
            let code_ranges = compiler.flat.map(|f| f.ranges).unwrap_or_default();
            Ok(FlatCompiledChunks {
                chunks: compiler.chunks,
                code_ranges,
                root_chunk,
                deferred: compiler.deferred,
            })
        }
        Err(err) => {
            if let Some(flat) = compiler.flat {
                flat.code_pool.truncate(saved_code_len);
                flat.span_pool.truncate(saved_span_len);
            }
            Err(err)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UpvalueSource {
    ParentLocal(Reg),
    ParentUpvalue(u16),
}

#[derive(Clone, Copy)]
enum LazyEnvCapture {
    Empty,
    Inline12 { cap0: u16, cap1: u16 },
    Plan(u32),
}

struct LazyEnvSnapshot {
    names: Vec<StringId>,
    name_strs: Vec<String>,
    plan: Vec<CaptureSource>,
    all_env_names: Arc<[StringId]>,
    empty_names: Arc<[StringId]>,
    has_with: bool,
    all_capture: LazyEnvCapture,
    subset_cache: FxHashMap<u64, (Arc<[StringId]>, LazyEnvCapture)>,
}

#[inline]
fn encode_cap12(src: CaptureSource) -> Option<u16> {
    match src {
        CaptureSource::Local(r) if r < 0x8000 => Some(r),
        CaptureSource::Upvalue(u) if u < 0x7FFF => Some(0x8000 | u),
        _ => None,
    }
}

enum CaptureEncoding {
    Contiguous { start: Reg, len: u16 },
    Inline12 { cap0: u16, cap1: u16 },
    Plan(u32),
}

struct FlatPools<'p> {
    code_pool: &'p mut Vec<Op>,
    span_pool: &'p mut Vec<Span>,
    ranges: Vec<(u32, u32)>,
}

struct FnState {
    chunk: Chunk,
    /// Flat local bindings + scope-depth markers (`scope_marks`)
    /// instead of allocating a `HashMap` + `HashSet` per thunk chunk!
    locals: Vec<LocalBinding>,
    scope_marks: Vec<usize>,
    upvalues: Vec<UpvalueSource>,
    with_depth: u32,
    next_reg: Reg,
    has_builtin_local: bool,
}

impl FnState {
    fn alloc_reg(&mut self) -> Reg {
        let r = self.next_reg;
        self.next_reg = self.next_reg.checked_add(1).expect("register overflow");
        if self.next_reg > self.chunk.num_regs {
            self.chunk.num_regs = self.next_reg;
        }
        r
    }

    fn alloc_regs(&mut self, count: u16) -> Reg {
        let start = self.next_reg;
        self.next_reg = self.next_reg.checked_add(count).expect("register overflow");
        if self.next_reg > self.chunk.num_regs {
            self.chunk.num_regs = self.next_reg;
        }
        start
    }

    fn push_scope(&mut self) {
        self.scope_marks.push(self.locals.len());
    }

    fn pop_scope(&mut self) {
        if let Some(mark) = self.scope_marks.pop() {
            self.locals.truncate(mark);
        }
    }

    fn bind_local(&mut self, name: StringId, reg: Reg) {
        self.locals.push(LocalBinding {
            name,
            reg,
            is_strict_fn: false,
            builtin: None,
        });
    }

    fn bind_local_builtin(&mut self, name: StringId, reg: Reg, spec: DirectBuiltinSpec) {
        self.has_builtin_local = true;
        self.locals.push(LocalBinding {
            name,
            reg,
            is_strict_fn: spec.arity == 1 && (spec.strict_mask & 1) != 0,
            builtin: Some(spec),
        });
    }

    fn mark_strict_fn(&mut self, name: StringId) {
        for lb in self.locals.iter_mut().rev() {
            if lb.name == name {
                lb.is_strict_fn = true;
                return;
            }
        }
    }

    fn lookup_local_strict(&self, name: StringId) -> Option<bool> {
        for lb in self.locals.iter().rev() {
            if lb.name == name {
                return Some(lb.is_strict_fn);
            }
        }
        None
    }

    fn lookup_local_binding(&self, name: StringId) -> Option<LocalBinding> {
        self.locals
            .iter()
            .rev()
            .find(|&&lb| lb.name == name)
            .copied()
    }

    fn lookup_local(&self, name: StringId) -> Option<Reg> {
        for lb in self.locals.iter().rev() {
            if lb.name == name {
                return Some(lb.reg);
            }
        }
        None
    }

    fn add_upvalue(&mut self, src: UpvalueSource) -> u16 {
        if let Some(pos) = self.upvalues.iter().position(|&u| u == src) {
            return pos as u16;
        }
        let idx = self.upvalues.len() as u16;
        self.upvalues.push(src);
        idx
    }

    fn alloc_ic_slot(&mut self) -> u16 {
        let slot = self.chunk.num_ic_slots;
        self.chunk.num_ic_slots = self.chunk.num_ic_slots.saturating_add(1);
        slot
    }
}

enum VarResolution {
    Local(Reg),
    Upvalue(u16),
    Global(StringId),
    With(StringId),
}

struct Compiler<'a, 's, 'p> {
    ast: &'a Ast,
    src: &'a str,
    interner: &'a Interner,
    source_id: u32,
    base_chunk_id: ChunkId,
    base_globals: &'a FxHashSet<StringId>,
    extra_globals: &'a [StringId],
    builtins_sym: Option<StringId>,
    chunks: Vec<Chunk>,
    fns: Vec<FnState>,
    scratch: &'s mut CompilerScratch,
    flat: Option<FlatPools<'p>>,
    allow_lazy_chunks: bool,
    deferred: Vec<DeferredChunkDesc>,
    root_override_chunk_id: Option<ChunkId>,
    root_prebound_upvalues: FxHashMap<StringId, u16>,
}

impl<'a, 's, 'p> Compiler<'a, 's, 'p> {
    fn cur(&self) -> &FnState {
        self.fns.last().unwrap()
    }

    fn cur_mut(&mut self) -> &mut FnState {
        self.fns.last_mut().unwrap()
    }

    fn emit(&mut self, op: Op, span: Span) -> usize {
        self.cur_mut().chunk.emit(op, span)
    }

    fn alloc_reg(&mut self) -> Reg {
        self.cur_mut().alloc_reg()
    }

    fn alloc_regs(&mut self, n: u16) -> Reg {
        self.cur_mut().alloc_regs(n)
    }

    fn reserve_chunk_slot(&mut self, span: Span) -> (usize, ChunkId) {
        let local_idx = self.chunks.len();
        let chunk_id = if local_idx == 0 {
            self.root_override_chunk_id.unwrap_or(self.base_chunk_id)
        } else if self.root_override_chunk_id.is_some() {
            self.base_chunk_id + ((local_idx - 1) as ChunkId)
        } else {
            self.base_chunk_id + (local_idx as ChunkId)
        };
        self.chunks.push(Chunk::new(chunk_id, self.source_id, span));
        if let Some(ref mut flat) = self.flat {
            flat.ranges.push((0, 0));
        }
        (local_idx, chunk_id)
    }

    fn push_fn_state(
        &mut self,
        chunk_id: ChunkId,
        param: Option<ParamSpec>,
        name: Option<StringId>,
        span: Span,
    ) {
        let inherited_with = self.fns.last().map(|f| f.with_depth).unwrap_or(0);
        let mut locals = self.scratch.pool_locals.pop().unwrap_or_default();
        locals.clear();
        let mut scope_marks = self.scratch.pool_marks.pop().unwrap_or_default();
        scope_marks.clear();
        let mut upvalues = self.scratch.pool_upvalues.pop().unwrap_or_default();
        upvalues.clear();
        let mut chunk = Chunk::new(chunk_id, self.source_id, span);
        if self.flat.is_some() {
            let mut code = self
                .scratch
                .pool_code
                .pop()
                .unwrap_or_else(|| Vec::with_capacity(16));
            code.clear();
            let mut spans = self
                .scratch
                .pool_spans
                .pop()
                .unwrap_or_else(|| Vec::with_capacity(16));
            spans.clear();
            chunk.code = code;
            chunk.spans = spans;
        }
        chunk.param = param;
        chunk.name = name;
        self.fns.push(FnState {
            chunk,
            locals,
            scope_marks,
            upvalues,
            with_depth: inherited_with,
            next_reg: 0,
            has_builtin_local: false,
        });
    }

    fn finish_fn_state(&mut self, local_idx: usize) -> Vec<UpvalueSource> {
        let mut finished = self.fns.pop().unwrap();
        finished.chunk.num_upvalues = finished.upvalues.len() as u16;
        if let Some(ref mut flat) = self.flat {
            let start = flat.code_pool.len() as u32;
            flat.code_pool.extend_from_slice(&finished.chunk.code);
            flat.span_pool.extend_from_slice(&finished.chunk.spans);
            let end = flat.code_pool.len() as u32;
            flat.ranges[local_idx] = (start, end);

            let mut spans = std::mem::take(&mut finished.chunk.spans);
            spans.clear();
            if spans.capacity() > 0 && self.scratch.pool_spans.len() < 32 {
                self.scratch.pool_spans.push(spans);
            }

            let mut code = std::mem::take(&mut finished.chunk.code);
            code.clear();
            if code.capacity() > 0 && self.scratch.pool_code.len() < 32 {
                self.scratch.pool_code.push(code);
            }
        }
        let upvalues = finished.upvalues;
        self.chunks[local_idx] = finished.chunk;
        if finished.locals.capacity() > 0 && self.scratch.pool_locals.len() < 32 {
            self.scratch.pool_locals.push(finished.locals);
        }
        if finished.scope_marks.capacity() > 0 && self.scratch.pool_marks.len() < 32 {
            self.scratch.pool_marks.push(finished.scope_marks);
        }
        upvalues
    }

    fn recycle_upvalues(&mut self, mut upvalues: Vec<UpvalueSource>) {
        upvalues.clear();
        if upvalues.capacity() > 0 && self.scratch.pool_upvalues.len() < 32 {
            self.scratch.pool_upvalues.push(upvalues);
        }
    }

    /// Compile a standalone chunk (top-level, thunk body, or lambda body).
    /// Returns `(chunk_id, upvalues_captured_from_parent)`.
    fn compile_unit_with_upvalues<F>(
        &mut self,
        body: ExprId,
        param: Option<ParamSpec>,
        name: Option<StringId>,
        span: Span,
        setup: F,
    ) -> Result<(ChunkId, Vec<UpvalueSource>), CompileError>
    where
        F: FnOnce(&mut Self) -> Result<(), CompileError>,
    {
        let (local_idx, chunk_id) = self.reserve_chunk_slot(span);
        self.push_fn_state(chunk_id, param, name, span);

        setup(self)?;
        let dst = self.alloc_reg();
        self.compile_tail_expr(body, dst)?;

        let upvalues = self.finish_fn_state(local_idx);
        Ok((chunk_id, upvalues))
    }

    fn compile_unit<F>(
        &mut self,
        body: ExprId,
        param: Option<ParamSpec>,
        name: Option<StringId>,
        span: Span,
        setup: F,
    ) -> Result<ChunkId, CompileError>
    where
        F: FnOnce(&mut Self) -> Result<(), CompileError>,
    {
        let (id, upvalues) = self.compile_unit_with_upvalues(body, param, name, span, setup)?;
        self.recycle_upvalues(upvalues);
        Ok(id)
    }

    /// Encode captured upvalues as:
    /// 1. `CaptureEncoding::Contiguous` — zero-copy parent-local register window (preserves
    ///    `jix-jit` / curried-2 fast-path shape for `[ParentLocal(0)]`)
    /// 2. `CaptureEncoding::Inline12` — 1–2 mixed local/upvalue captures packed inline in the `Op`
    ///    (ZERO `Constant::CapturePlan`, ZERO `Vec` alloc, ZERO `key_slice_cache` slot!)
    /// 3. `CaptureEncoding::Plan` — 3+ non-contiguous captures via `Constant::CapturePlan`.
    fn encode_captures(&mut self, upvalues: Vec<UpvalueSource>) -> CaptureEncoding {
        if upvalues.is_empty() {
            self.recycle_upvalues(upvalues);
            return CaptureEncoding::Contiguous { start: 0, len: 0 };
        }
        if let UpvalueSource::ParentLocal(first) = upvalues[0] {
            let contiguous = upvalues
                .iter()
                .enumerate()
                .all(|(i, &uv)| uv == UpvalueSource::ParentLocal(first.wrapping_add(i as u16)));
            if contiguous {
                let len = upvalues.len() as u16;
                self.recycle_upvalues(upvalues);
                return CaptureEncoding::Contiguous { start: first, len };
            }
        }
        if upvalues.len() <= 2 {
            let enc = |uv: UpvalueSource| -> Option<u16> {
                match uv {
                    UpvalueSource::ParentLocal(r) if r < 0x7FFF => Some(r),
                    UpvalueSource::ParentUpvalue(idx) if idx < 0x7FFF => Some(idx | 0x8000),
                    _ => None,
                }
            };
            if let Some(c0) = enc(upvalues[0]) {
                if upvalues.len() == 1 {
                    self.recycle_upvalues(upvalues);
                    return CaptureEncoding::Inline12 {
                        cap0: c0,
                        cap1: 0xFFFF,
                    };
                } else if let Some(c1) = enc(upvalues[1]) {
                    self.recycle_upvalues(upvalues);
                    return CaptureEncoding::Inline12 { cap0: c0, cap1: c1 };
                }
            }
        }
        let plan: Vec<CaptureSource> = upvalues
            .iter()
            .map(|&uv| match uv {
                UpvalueSource::ParentLocal(r) => CaptureSource::Local(r),
                UpvalueSource::ParentUpvalue(idx) => CaptureSource::Upvalue(idx),
            })
            .collect();
        self.recycle_upvalues(upvalues);
        CaptureEncoding::Plan(self.cur_mut().chunk.add_const(Constant::CapturePlan(plan)))
    }

    fn emit_make_thunk(
        &mut self,
        dst: Reg,
        chunk: ChunkId,
        upvalues: Vec<UpvalueSource>,
        span: Span,
    ) {
        match self.encode_captures(upvalues) {
            CaptureEncoding::Contiguous {
                start: upvalues_start,
                len: upvalues_len,
            } => {
                self.emit(
                    Op::MakeThunk {
                        dst,
                        chunk,
                        upvalues_start,
                        upvalues_len,
                    },
                    span,
                );
            }
            CaptureEncoding::Inline12 { cap0, cap1 } => {
                self.emit(
                    Op::MakeThunk12 {
                        dst,
                        chunk,
                        cap0,
                        cap1,
                    },
                    span,
                );
            }
            CaptureEncoding::Plan(plan_const) => {
                self.emit(
                    Op::MakeThunkCaptures {
                        dst,
                        chunk,
                        plan_const,
                    },
                    span,
                );
            }
        }
    }

    fn emit_init_thunk(
        &mut self,
        thunk: Reg,
        chunk: ChunkId,
        upvalues: Vec<UpvalueSource>,
        span: Span,
    ) {
        match self.encode_captures(upvalues) {
            CaptureEncoding::Contiguous {
                start: upvalues_start,
                len: upvalues_len,
            } => {
                self.emit(
                    Op::InitThunk {
                        thunk,
                        chunk,
                        upvalues_start,
                        upvalues_len,
                    },
                    span,
                );
            }
            CaptureEncoding::Inline12 { cap0, cap1 } => {
                self.emit(
                    Op::InitThunk12 {
                        thunk,
                        chunk,
                        cap0,
                        cap1,
                    },
                    span,
                );
            }
            CaptureEncoding::Plan(plan_const) => {
                self.emit(
                    Op::InitThunkCaptures {
                        thunk,
                        chunk,
                        plan_const,
                    },
                    span,
                );
            }
        }
    }

    fn emit_make_closure(
        &mut self,
        dst: Reg,
        chunk: ChunkId,
        upvalues: Vec<UpvalueSource>,
        span: Span,
    ) {
        match self.encode_captures(upvalues) {
            CaptureEncoding::Contiguous {
                start: upvalues_start,
                len: upvalues_len,
            } => {
                self.emit(
                    Op::MakeClosure {
                        dst,
                        chunk,
                        upvalues_start,
                        upvalues_len,
                    },
                    span,
                );
            }
            CaptureEncoding::Inline12 { cap0, cap1 } => {
                self.emit(
                    Op::MakeClosure12 {
                        dst,
                        chunk,
                        cap0,
                        cap1,
                    },
                    span,
                );
            }
            CaptureEncoding::Plan(plan_const) => {
                self.emit(
                    Op::MakeClosureCaptures {
                        dst,
                        chunk,
                        plan_const,
                    },
                    span,
                );
            }
        }
    }

    /// Emit `AllocThunk`, automatically coalescing consecutive placeholder allocations into `AllocThunks`.
    fn emit_alloc_thunk(&mut self, dst: Reg, span: Span) {
        let code = &mut self.cur_mut().chunk.code;
        match code.last_mut() {
            Some(Op::AllocThunk { dst: prev }) if *prev + 1 == dst => {
                let start = *prev;
                *code.last_mut().unwrap() = Op::AllocThunks { start, len: 2 };
                return;
            }
            Some(Op::AllocThunks { start, len })
                if (*start as u32 + *len as u32) == dst as u32 && *len < u16::MAX =>
            {
                *len += 1;
                return;
            }
            _ => {}
        }
        self.emit(Op::AllocThunk { dst }, span);
    }

    /// Return the local register directly if `expr` is a lexical local variable in the current frame.
    #[inline]
    fn try_local_reg(&self, expr: ExprId) -> Option<Reg> {
        let cur = self.cur();
        if cur.locals.is_empty() {
            return None;
        }
        if let Expr::Ident(id_span) = self.ast.expr(expr)
            && let Some(sym) = self.interner.get(id_span.slice(self.src))
        {
            return cur.lookup_local(sym);
        }
        None
    }

    /// Check whether `builtins` is completely unshadowed (neither lexically nor via `scopedImport`).
    #[inline]
    fn is_builtins_unshadowed(&self) -> bool {
        if !self.extra_globals.is_empty() {
            return false;
        }
        if let Some(sym) = self.builtins_sym
            && (self.fns.iter().any(|f| f.lookup_local(sym).is_some())
                || self.root_prebound_upvalues.contains_key(&sym))
        {
            return false;
        }
        true
    }

    /// Resolve a call target to a known direct Nix builtin (`builtins.<fn>`, inherited
    /// `inherit (builtins) <fn>`, top-level global builtin, or `__<fn>` dunder alias).
    ///
    /// Fast path: checks the pure-stack builtin name tables FIRST so ~98% of user-function
    /// call sites perform ZERO `Interner` (`ThreadedRodeo`) hash lookups during compilation!
    fn resolve_direct_builtin(&self, func: ExprId) -> Option<DirectBuiltinSpec> {
        match self.ast.expr(func) {
            Expr::Ident(id_span) => {
                let name = id_span.slice(self.src);
                let global_spec = if self.extra_globals.is_empty() {
                    lookup_global_direct_builtin(name)
                } else {
                    None
                };
                let any_builtin_local = self.fns.iter().any(|f| f.has_builtin_local);
                if global_spec.is_none() && !any_builtin_local {
                    return None;
                }
                if let Some(sym) = self.interner.get(name) {
                    for f in self.fns.iter().rev() {
                        if let Some(lb) = f.lookup_local_binding(sym) {
                            return lb.builtin;
                        }
                    }
                }
                global_spec
            }
            Expr::Select {
                target,
                path,
                default: None,
            } => {
                if let Expr::Ident(t_span) = self.ast.expr(target)
                    && t_span.slice(self.src) == "builtins"
                    && let [AttrSegment::Ident(b_span)] = self.ast.attr_segments(path)
                    && let Some(spec) = lookup_direct_builtin(b_span.slice(self.src))
                    && self.is_builtins_unshadowed()
                {
                    Some(spec)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Returns `true` if `expr` is a pure literal string (guaranteed String with zero evaluation side effects).
    #[inline]
    fn is_const_string_expr(&self, expr: ExprId) -> bool {
        matches!(self.ast.expr(expr), Expr::String(parts) if self.ast.string_parts(parts).iter().all(|p| matches!(p, StringPart::Literal(_))))
    }

    /// Returns `true` if compiling `arg2` strictly before invoking 2-arg builtin `id` preserves
    /// exact Nix evaluation order and error precedence given `arg1`.
    fn is_arg2_safe_strict(&self, builtin_id: u16, arg1: ExprId) -> bool {
        match builtin_id {
            // `seq a b`: forces `a` (no type check) then `b`.
            23 => true,
            // String-keyed 2-arg builtins: safe if `arg1` is a pure literal string.
            47 | 52 | 53 | 62 | 64 | 65 | 69 | 111 => self.is_const_string_expr(arg1),
            // Function-first list builtins: safe if `arg1` is a lambda literal.
            35 | 37 | 41 | 42 | 43 | 44 | 45 => matches!(self.ast.expr(arg1), Expr::Lambda { .. }),
            // Numeric ops: safe if `arg1` is an integer literal.
            10 | 11 | 12 | 13 | 17 | 18 | 19 => matches!(self.ast.expr(arg1), Expr::Int(_)),
            _ => false,
        }
    }

    /// Compile an operand expression into a register, reusing an existing local register directly
    /// with zero `Op::Move` when possible.
    fn compile_operand_reg(&mut self, expr: ExprId, strict: bool) -> Result<Reg, CompileError> {
        if let Some(r) = self.try_local_reg(expr) {
            return Ok(r);
        }
        let r = self.alloc_reg();
        if strict {
            self.compile_expr_impl(expr, r, true)?;
        } else {
            self.compile_lazy(expr, r)?;
        }
        Ok(r)
    }

    /// Attempt to compile an `Expr::Apply` directly into `CallBuiltin1`/`CallBuiltin2`/`CallBuiltin3`,
    /// bypassing `LoadGlobal("builtins")`, `AttrSelect`, `PartialBuiltin` arena allocations, and `call_value`.
    fn try_compile_direct_builtin_call(
        &mut self,
        func: ExprId,
        arg: ExprId,
        dst: Reg,
        span: Span,
    ) -> Result<bool, CompileError> {
        // Arity 1: `f a`
        if let Some(spec) = self.resolve_direct_builtin(func)
            && spec.arity == 1
        {
            let saved = self.cur().next_reg;
            let strict0 = (spec.strict_mask & 0b001) != 0;
            let r0 = self.compile_operand_reg(arg, strict0)?;
            self.emit(
                Op::CallBuiltin1 {
                    dst,
                    builtin: spec.id,
                    arg: r0,
                },
                span,
            );
            self.cur_mut().next_reg = saved;
            return Ok(true);
        }
        // Arity 2: `(f a) b`
        if let Expr::Apply { func: f1, arg: a1 } = self.ast.expr(func)
            && let Some(spec) = self.resolve_direct_builtin(f1)
            && spec.arity == 2
        {
            let saved = self.cur().next_reg;
            let strict0 = (spec.strict_mask & 0b001) != 0;
            let strict1 = (spec.strict_mask & 0b010) != 0 || self.is_arg2_safe_strict(spec.id, a1);
            let r0 = self.compile_operand_reg(a1, strict0)?;
            let r1 = self.compile_operand_reg(arg, strict1)?;
            self.emit(
                Op::CallBuiltin2 {
                    dst,
                    builtin: spec.id,
                    arg1: r0,
                    arg2: r1,
                },
                span,
            );
            self.cur_mut().next_reg = saved;
            return Ok(true);
        }
        // Arity 3: `((f a) b) c`
        if let Expr::Apply { func: f2, arg: a2 } = self.ast.expr(func)
            && let Expr::Apply { func: f1, arg: a1 } = self.ast.expr(f2)
            && let Some(spec) = self.resolve_direct_builtin(f1)
            && spec.arity == 3
        {
            let saved = self.cur().next_reg;
            let strict0 = (spec.strict_mask & 0b001) != 0;
            let strict1 = spec.id == 61 && matches!(self.ast.expr(a1), Expr::Int(_));
            let strict2 = (spec.id == 40 && matches!(self.ast.expr(a1), Expr::Lambda { .. }))
                || (spec.id == 61
                    && matches!(self.ast.expr(a1), Expr::Int(_))
                    && matches!(self.ast.expr(a2), Expr::Int(_)));
            let r0 = self.compile_operand_reg(a1, strict0)?;
            let r1 = self.compile_operand_reg(a2, strict1)?;
            let r2 = self.compile_operand_reg(arg, strict2)?;
            self.emit(
                Op::CallBuiltin3 {
                    dst,
                    builtin: spec.id,
                    arg1: r0,
                    arg2: r1,
                    arg3: r2,
                },
                span,
            );
            self.cur_mut().next_reg = saved;
            return Ok(true);
        }
        Ok(false)
    }

    /// Global symbol name holding a builtin value (`"__<name>"` or `"derivation"`).
    fn global_builtin_sym(&self, name: &str) -> StringId {
        if name == "derivation" {
            self.interner.intern("derivation")
        } else {
            let mut buf = String::with_capacity(name.len() + 2);
            buf.push_str("__");
            buf.push_str(name);
            self.interner.intern(&buf)
        }
    }

    fn resolve_var(&mut self, name: StringId, span: Span) -> Result<VarResolution, CompileError> {
        let top = self.fns.len() - 1;
        if let Some(reg) = self.fns[top].lookup_local(name) {
            return Ok(VarResolution::Local(reg));
        }

        // Search enclosing functions and thread upvalue captures down to `top`.
        if let Some(uv_idx) = self.resolve_upvalue(top, name) {
            return Ok(VarResolution::Upvalue(uv_idx));
        }

        // Globals shadow `with` in Nix!
        if self.base_globals.contains(&name) || self.extra_globals.contains(&name) {
            return Ok(VarResolution::Global(name));
        }

        if self.fns[top].with_depth > 0 {
            return Ok(VarResolution::With(name));
        }

        Err(CompileError {
            message: format!("undefined variable '{}'", self.interner.resolve(name)),
            span,
        })
    }

    fn resolve_upvalue(&mut self, fn_idx: usize, name: StringId) -> Option<u16> {
        if fn_idx == 0 {
            return self.root_prebound_upvalues.get(&name).copied();
        }
        let parent = fn_idx - 1;
        if let Some(reg) = self.fns[parent].lookup_local(name) {
            return Some(self.fns[fn_idx].add_upvalue(UpvalueSource::ParentLocal(reg)));
        }
        if let Some(parent_uv) = self.resolve_upvalue(parent, name) {
            return Some(self.fns[fn_idx].add_upvalue(UpvalueSource::ParentUpvalue(parent_uv)));
        }
        None
    }

    /// Pure read-only check: does `name` resolve lexically (local/upvalue) or as a global
    /// (i.e. NOT via dynamic `with` lookup and NOT undefined)?
    fn is_lexical_or_global_var(&self, name: &str) -> bool {
        let Some(sym) = self.interner.get(name) else {
            return false;
        };
        self.fns.iter().rev().any(|f| f.lookup_local(sym).is_some())
            || self.root_prebound_upvalues.contains_key(&sym)
            || self.base_globals.contains(&sym)
            || self.extra_globals.contains(&sym)
    }

    /// Pure read-only check: can `expr` be evaluated lazily with ZERO sub-thunk allocations?
    fn is_lazy_cheap_operand(&self, expr: ExprId) -> bool {
        self.is_lazy_cheap_operand_depth(expr, 0)
    }

    fn is_lazy_cheap_operand_depth(&self, expr: ExprId, depth: u8) -> bool {
        if is_trivially_whnf(self.ast, expr) {
            return true;
        }
        if let Expr::Ident(id_span) = self.ast.expr(expr) {
            return self.is_lexical_or_global_var(id_span.slice(self.src));
        }
        if depth >= 2 {
            return false;
        }
        match self.ast.expr(expr) {
            Expr::List(r) if r.len <= 8 => self
                .ast
                .expr_list(r)
                .iter()
                .all(|&e| self.is_lazy_cheap_operand_depth(e, depth + 1)),
            Expr::AttrSet {
                is_rec: false,
                is_legacy_let: false,
                bindings,
            } if bindings.len <= 8 => self.ast.bindings(bindings).iter().all(|b| match *b {
                Binding::Attr { path, value, .. } => {
                    matches!(self.ast.attr_segments(path), [AttrSegment::Ident(_)])
                        && self.is_lazy_cheap_operand_depth(value, depth + 1)
                }
                Binding::Inherit {
                    from: None, attrs, ..
                } => self.ast.attr_segments(attrs).iter().all(|seg| {
                    matches!(seg, AttrSegment::Ident(s) if self.is_lexical_or_global_var(s.slice(self.src)))
                }),
                Binding::Inherit { from: Some(_), .. } => false,
            }),
            _ => false,
        }
    }

    /// Compile an expression lazily (into a thunk unless strictly needed, trivially WHNF, or simple local/upvalue).
    /// Returns `true` if `expr` is a small list or non-rec static attrset whose elements
    /// compile with zero sub-thunks (already WHNF and cheaper than a wrapper thunk).
    fn is_eager_whnf_container(&self, expr: ExprId) -> bool {
        if let Expr::List(r) = self.ast.expr(expr)
            && r.len <= 8
            && self
                .ast
                .expr_list(r)
                .iter()
                .all(|&e| self.is_lazy_cheap_operand(e))
        {
            return true;
        }
        if let Expr::AttrSet {
            is_rec: false,
            is_legacy_let: false,
            bindings,
        } = self.ast.expr(expr)
            && bindings.len <= 8
            && self.ast.bindings(bindings).iter().all(|b| match *b {
                Binding::Attr { path, value, .. } => {
                    matches!(self.ast.attr_segments(path), [AttrSegment::Ident(_)])
                        && self.is_lazy_cheap_operand(value)
                }
                Binding::Inherit {
                    from: None, attrs, ..
                } => self.ast.attr_segments(attrs).iter().all(|seg| {
                    matches!(seg, AttrSegment::Ident(s) if self.is_lexical_or_global_var(s.slice(self.src)))
                }),
                Binding::Inherit { from: Some(_), .. } => false,
            })
        {
            return true;
        }
        false
    }

    /// Emit fused conditional jump(s) to the false target for `cond`, flattening `&&` chains
    /// and emitting `JumpIfNotHasAttr`, `JumpIfNeqStr`, and `JumpIfNotTag` superinstructions.
    fn compile_jump_if_false(
        &mut self,
        cond: ExprId,
        false_jumps: &mut Vec<usize>,
    ) -> Result<(), CompileError> {
        let cspan = self.ast.span(cond);
        match self.ast.expr(cond) {
            Expr::Binary {
                op: BinaryOp::And,
                lhs,
                rhs,
            } => {
                self.compile_jump_if_false(lhs, false_jumps)?;
                self.compile_jump_if_false(rhs, false_jumps)?;
                return Ok(());
            }
            Expr::HasAttr { target, path } => {
                let segs = self.ast.attr_segments(path);
                if segs.len() == 1
                    && let Some(key) = self.try_static_attr(segs[0])
                {
                    let saved = self.cur().next_reg;
                    let set_reg = self.compile_operand_reg(target, true)?;
                    let jmp = self.emit(
                        Op::JumpIfNotHasAttr {
                            set: set_reg,
                            key,
                            offset: 0,
                        },
                        cspan,
                    );
                    self.cur_mut().next_reg = saved;
                    false_jumps.push(jmp);
                    return Ok(());
                }
            }
            Expr::Binary {
                op: BinaryOp::Eq,
                lhs,
                rhs,
            } => {
                if let Some(rhs_sym) = self.try_plain_string_lit(rhs) {
                    let saved = self.cur().next_reg;
                    let lhs_reg = self.compile_operand_reg(lhs, true)?;
                    let jmp = self.emit(
                        Op::JumpIfNeqStr {
                            lhs: lhs_reg,
                            rhs: rhs_sym,
                            offset: 0,
                        },
                        cspan,
                    );
                    self.cur_mut().next_reg = saved;
                    false_jumps.push(jmp);
                    return Ok(());
                }
                if let Some(lhs_sym) = self.try_plain_string_lit(lhs) {
                    let saved = self.cur().next_reg;
                    let rhs_reg = self.compile_operand_reg(rhs, true)?;
                    let jmp = self.emit(
                        Op::JumpIfNeqStr {
                            lhs: rhs_reg,
                            rhs: lhs_sym,
                            offset: 0,
                        },
                        cspan,
                    );
                    self.cur_mut().next_reg = saved;
                    false_jumps.push(jmp);
                    return Ok(());
                }
            }
            Expr::Apply { func, arg } => {
                if let Some(spec) = self.resolve_direct_builtin(func)
                    && spec.arity == 1
                    && spec.id <= 8
                {
                    let saved = self.cur().next_reg;
                    let arg_reg = self.compile_operand_reg(arg, true)?;
                    let jmp = self.emit(
                        Op::JumpIfNotTag {
                            src: arg_reg,
                            tag: spec.id as u8,
                            offset: 0,
                        },
                        cspan,
                    );
                    self.cur_mut().next_reg = saved;
                    false_jumps.push(jmp);
                    return Ok(());
                }
            }
            _ => {}
        }
        let saved = self.cur().next_reg;
        let cond_reg = self.compile_operand_reg(cond, true)?;
        let jmp = self.emit(
            Op::JumpIfFalse {
                cond: cond_reg,
                offset: 0,
            },
            cspan,
        );
        self.cur_mut().next_reg = saved;
        false_jumps.push(jmp);
        Ok(())
    }

    fn try_plain_string_lit(&self, expr: ExprId) -> Option<StringId> {
        if let Expr::String(r) = self.ast.expr(expr) {
            let parts = self.ast.string_parts(r);
            if parts.is_empty() {
                return Some(self.interner.intern(""));
            }
            if let [StringPart::Literal(sid)] = parts {
                return Some(self.interner.intern(self.ast.str(*sid)));
            }
            if parts.iter().all(|p| matches!(p, StringPart::Literal(_))) {
                let mut folded = String::new();
                for p in parts {
                    if let StringPart::Literal(sid) = *p {
                        folded.push_str(self.ast.str(sid));
                    }
                }
                return Some(self.interner.intern(&folded));
            }
        }
        None
    }

    fn compile_lazy(&mut self, expr: ExprId, dst: Reg) -> Result<(), CompileError> {
        let span = self.ast.span(expr);
        // Unparsed lazy RHS (from `parse_lazy` on giant files): emit an on-demand deferred thunk!
        if matches!(self.ast.expr(expr), Expr::LazySource(_))
            && self.allow_lazy_chunks
            && self.flat.is_some()
        {
            let mut env = self.snapshot_lazy_env();
            self.emit_deferred_thunk(expr, dst, span, &mut env);
            return Ok(());
        }
        // Fast path: trivially WHNF values don't need a thunk wrapper.
        if is_trivially_whnf(self.ast, expr) {
            return self.compile_expr(expr, dst);
        }
        // Fast path: referencing an existing local/upvalue/global doesn't need a new thunk
        // (locals/upvalues are already thunks or WHNF values; globals are WHNF).
        if let Expr::Ident(id_span) = self.ast.expr(expr) {
            let name = self.interner.intern(id_span.slice(self.src));
            match self.resolve_var(name, span)? {
                VarResolution::Local(reg) => {
                    self.emit(Op::Move { dst, src: reg }, span);
                    return Ok(());
                }
                VarResolution::Upvalue(idx) => {
                    self.emit(Op::LoadUpvalue { dst, idx }, span);
                    return Ok(());
                }
                VarResolution::Global(g) => {
                    if id_span.slice(self.src) == "__curPos" {
                        self.emit(Op::LoadCurPos { dst }, id_span);
                    } else {
                        self.emit(Op::LoadGlobal { dst, name: g }, span);
                    }
                    return Ok(());
                }
                VarResolution::With(_) => {
                    // Must stay lazy because resolving `with` forces the `with` env!
                }
            }
        }
        // Fast path: small list or non-rec static attrset whose elements compile with zero sub-thunks
        // (e.g. `[ x ]`, `{ _type = "if"; inherit condition content; }`) is already WHNF!
        if self.is_eager_whnf_container(expr) {
            return self.compile_expr(expr, dst);
        }

        let (chunk, upvalues) =
            self.compile_unit_with_upvalues(expr, None, None, span, |_| Ok(()))?;
        self.emit_make_thunk(dst, chunk, upvalues, span);
        Ok(())
    }

    fn is_strict_fn_ident(&self, name: StringId) -> bool {
        for fn_state in self.fns.iter().rev() {
            if let Some(is_strict) = fn_state.lookup_local_strict(name) {
                return is_strict;
            }
        }
        // Known-strict 1-arg global builtins (never shadowed if we reached here).
        matches!(
            self.interner.resolve(name),
            "isNull" | "baseNameOf" | "dirOf" | "toString" | "throw" | "abort" | "placeholder"
        )
    }

    fn is_call_arg_strict(&self, func: ExprId) -> bool {
        match self.ast.expr(func) {
            Expr::Ident(span) => {
                if let Some(sym) = self.interner.get(span.slice(self.src)) {
                    self.is_strict_fn_ident(sym)
                } else {
                    false
                }
            }
            Expr::Lambda {
                param: Param::Ident(p_span),
                body,
            } => is_param_strict(self.ast, self.src, p_span.slice(self.src), body),
            // Pattern lambdas (`{ a, b ? ..., ... }: body`) always force their argument
            // immediately to validate that it is an attribute set (`Op::CheckAttrSet`).
            Expr::Lambda {
                param: Param::Pattern { .. },
                ..
            } => true,
            Expr::Select {
                target,
                path,
                default: None,
            } => {
                if let Expr::Ident(t_span) = self.ast.expr(target)
                    && t_span.slice(self.src) == "builtins"
                    && let [AttrSegment::Ident(b_span)] = self.ast.attr_segments(path)
                {
                    let b_sym = self.interner.get("builtins");
                    let builtins_shadowed = b_sym.is_some_and(|sym| {
                        self.fns.iter().rev().any(|f| f.lookup_local(sym).is_some())
                    });
                    if !builtins_shadowed {
                        return matches!(
                            b_span.slice(self.src),
                            "length"
                                | "head"
                                | "tail"
                                | "attrNames"
                                | "attrValues"
                                | "stringLength"
                                | "typeOf"
                                | "toJSON"
                                | "fromJSON"
                                | "fromTOML"
                                | "toXML"
                                | "isNull"
                                | "isInt"
                                | "isBool"
                                | "isFloat"
                                | "isString"
                                | "isPath"
                                | "isList"
                                | "isAttrs"
                                | "isFunction"
                                | "floor"
                                | "ceil"
                                | "listToAttrs"
                                | "concatLists"
                                | "parseDrvName"
                                | "splitVersion"
                                | "toString"
                                | "baseNameOf"
                                | "dirOf"
                                | "placeholder"
                                | "unsafeDiscardStringContext"
                                | "hasContext"
                                | "getContext"
                                | "functionArgs"
                                | "derivation"
                                | "derivationStrict"
                                | "readDir"
                                | "readFile"
                                | "readFileType"
                                | "pathExists"
                                | "import"
                                | "genericClosure"
                                | "storePath"
                                | "parseFlakeRef"
                                | "flakeRefToString"
                        );
                    }
                }
                false
            }
            _ => false,
        }
    }

    /// Compile an expression in tail position (emits `TailCall` or `Return`).
    fn compile_tail_expr(&mut self, id: ExprId, dst: Reg) -> Result<(), CompileError> {
        let span = self.ast.span(id);
        match self.ast.expr(id) {
            Expr::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let saved = self.cur().next_reg;
                let cond_reg = self.compile_operand_reg(cond, true)?;
                let jmp_else = self.emit(
                    Op::JumpIfFalse {
                        cond: cond_reg,
                        offset: 0,
                    },
                    self.ast.span(cond),
                );
                self.cur_mut().next_reg = saved;

                self.compile_tail_expr(then_branch, dst)?;

                let else_pc = self.cur().chunk.code.len();
                self.cur_mut().chunk.patch_jump(jmp_else, else_pc);
                self.compile_tail_expr(else_branch, dst)?;
                Ok(())
            }
            Expr::Assert { cond, body } => {
                let saved = self.cur().next_reg;
                let cond_reg = self.compile_operand_reg(cond, true)?;
                self.emit(Op::Assert { cond: cond_reg }, self.ast.span(cond));
                self.cur_mut().next_reg = saved;
                self.compile_tail_expr(body, dst)
            }
            Expr::Apply { func, arg } => {
                if self.try_compile_direct_builtin_call(func, arg, dst, span)? {
                    self.emit(Op::Return { src: dst }, span);
                    return Ok(());
                }
                let saved = self.cur().next_reg;
                if let Expr::Apply {
                    func: inner_func,
                    arg: arg1,
                } = self.ast.expr(func)
                {
                    let func_reg = self.compile_operand_reg(inner_func, true)?;
                    let arg1_reg =
                        self.compile_operand_reg(arg1, self.is_call_arg_strict(inner_func))?;
                    let arg2_reg = self.compile_operand_reg(arg, false)?;
                    self.emit(
                        Op::TailCall2 {
                            callee: func_reg,
                            arg1: arg1_reg,
                            arg2: arg2_reg,
                        },
                        span,
                    );
                    self.cur_mut().next_reg = saved;
                    return Ok(());
                }
                let func_reg = self.compile_operand_reg(func, true)?;
                let arg_reg = self.compile_operand_reg(arg, self.is_call_arg_strict(func))?;
                self.emit(
                    Op::TailCall {
                        callee: func_reg,
                        arg: arg_reg,
                    },
                    span,
                );
                self.cur_mut().next_reg = saved;
                Ok(())
            }
            _ => {
                if let Some(r) = self.try_local_reg(id) {
                    self.emit(Op::Return { src: r }, span);
                    return Ok(());
                }
                self.compile_expr_impl(id, dst, false)?;
                self.emit(Op::Return { src: dst }, span);
                Ok(())
            }
        }
    }

    #[inline]
    fn compile_expr(&mut self, id: ExprId, dst: Reg) -> Result<(), CompileError> {
        self.compile_expr_impl(id, dst, false)
    }

    fn compile_expr_impl(
        &mut self,
        id: ExprId,
        dst: Reg,
        force_select: bool,
    ) -> Result<(), CompileError> {
        let span = self.ast.span(id);
        match self.ast.expr(id) {
            Expr::Int(n) => {
                if let Ok(small) = i32::try_from(n) {
                    self.emit(Op::LoadInt { dst, val: small }, span);
                } else {
                    let idx = self.cur_mut().chunk.add_const(Constant::Int(n));
                    self.emit(Op::LoadConst { dst, idx }, span);
                }
                Ok(())
            }
            Expr::Float(f) => {
                let idx = self.cur_mut().chunk.add_const(Constant::Float(f));
                self.emit(Op::LoadConst { dst, idx }, span);
                Ok(())
            }
            Expr::Uri(u_span) => {
                let s = self.interner.intern(u_span.slice(self.src));
                let idx = self.cur_mut().chunk.add_const(Constant::String(s));
                self.emit(Op::LoadConst { dst, idx }, span);
                Ok(())
            }
            Expr::SearchPath(inner_span) => {
                let s = self.interner.intern(inner_span.slice(self.src));
                let idx = self.cur_mut().chunk.add_const(Constant::SearchPath(s));
                self.emit(Op::LoadConst { dst, idx }, span);
                Ok(())
            }
            Expr::Ident(id_span) => {
                let name = self.interner.intern(id_span.slice(self.src));
                match self.resolve_var(name, span)? {
                    VarResolution::Local(reg) => {
                        if reg != dst {
                            self.emit(Op::Move { dst, src: reg }, span);
                        }
                    }
                    VarResolution::Upvalue(idx) => {
                        self.emit(Op::LoadUpvalue { dst, idx }, span);
                    }
                    VarResolution::Global(g) => {
                        if id_span.slice(self.src) == "__curPos" {
                            self.emit(Op::LoadCurPos { dst }, id_span);
                        } else {
                            self.emit(Op::LoadGlobal { dst, name: g }, span);
                        }
                    }
                    VarResolution::With(w) => {
                        self.emit(Op::ResolveWith { dst, name: w }, span);
                    }
                }
                Ok(())
            }
            Expr::String(parts_range) => self.compile_string(parts_range, dst, span),
            Expr::Path { parts, is_home } => self.compile_path(parts, is_home, dst, span),
            Expr::List(items_range) => self.compile_list(items_range, dst, span),
            Expr::AttrSet {
                is_rec,
                is_legacy_let,
                bindings,
            } => self.compile_attrset(is_rec, is_legacy_let, bindings, dst, span),
            Expr::LetIn { bindings, body } => self.compile_let_in(bindings, body, dst, span),
            Expr::With { env, body } => self.compile_with(env, body, dst, span),
            Expr::Assert { cond, body } => {
                let saved = self.cur().next_reg;
                let cond_reg = self.compile_operand_reg(cond, true)?;
                self.emit(Op::Assert { cond: cond_reg }, self.ast.span(cond));
                self.cur_mut().next_reg = saved;
                self.compile_expr_impl(body, dst, force_select)
            }
            Expr::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let mut false_jumps = Vec::with_capacity(4);
                self.compile_jump_if_false(cond, &mut false_jumps)?;

                self.compile_expr_impl(then_branch, dst, force_select)?;
                let jmp_end = self.emit(Op::Jump { offset: 0 }, span);

                let else_pc = self.cur().chunk.code.len();
                for jmp in false_jumps {
                    self.cur_mut().chunk.patch_jump(jmp, else_pc);
                }
                self.compile_expr_impl(else_branch, dst, force_select)?;

                let end_pc = self.cur().chunk.code.len();
                self.cur_mut().chunk.patch_jump(jmp_end, end_pc);
                Ok(())
            }
            Expr::Lambda { param, body } => self.compile_lambda(param, body, dst, span),
            Expr::Apply { func, arg } => {
                if self.try_compile_direct_builtin_call(func, arg, dst, span)? {
                    return Ok(());
                }
                let saved = self.cur().next_reg;
                if let Expr::Apply {
                    func: inner_func,
                    arg: arg1,
                } = self.ast.expr(func)
                {
                    let func_reg = self.compile_operand_reg(inner_func, true)?;
                    let arg1_reg =
                        self.compile_operand_reg(arg1, self.is_call_arg_strict(inner_func))?;
                    let arg2_reg = self.compile_operand_reg(arg, false)?;
                    self.emit(
                        Op::Call2 {
                            dst,
                            callee: func_reg,
                            arg1: arg1_reg,
                            arg2: arg2_reg,
                        },
                        span,
                    );
                    self.cur_mut().next_reg = saved;
                    return Ok(());
                }
                let func_reg = self.compile_operand_reg(func, true)?;
                let arg_reg = self.compile_operand_reg(arg, self.is_call_arg_strict(func))?;
                self.emit(
                    Op::Call {
                        dst,
                        callee: func_reg,
                        arg: arg_reg,
                    },
                    span,
                );
                self.cur_mut().next_reg = saved;
                Ok(())
            }
            Expr::Select {
                target,
                path,
                default,
            } => self.compile_select(target, path, default, dst, span, force_select),
            Expr::HasAttr { target, path } => self.compile_has_attr(target, path, dst, span),
            Expr::Unary { op, operand } => {
                // Constant folding for numeric negation
                if op == UnaryOp::Neg {
                    match self.ast.expr(operand) {
                        Expr::Int(n) => {
                            if let Some(neg) = n.checked_neg() {
                                if let Ok(small) = i32::try_from(neg) {
                                    self.emit(Op::LoadInt { dst, val: small }, span);
                                } else {
                                    let idx = self.cur_mut().chunk.add_const(Constant::Int(neg));
                                    self.emit(Op::LoadConst { dst, idx }, span);
                                }
                                return Ok(());
                            }
                        }
                        Expr::Float(f) => {
                            let idx = self.cur_mut().chunk.add_const(Constant::Float(-f));
                            self.emit(Op::LoadConst { dst, idx }, span);
                            return Ok(());
                        }
                        _ => {}
                    }
                }
                let saved = self.cur().next_reg;
                let src = self.compile_operand_reg(operand, true)?;
                let instr = match op {
                    UnaryOp::Not => Op::Not { dst, src },
                    UnaryOp::Neg => Op::Neg { dst, src },
                };
                self.emit(instr, span);
                self.cur_mut().next_reg = saved;
                Ok(())
            }
            Expr::Binary { op, lhs, rhs } => self.compile_binary(op, lhs, rhs, dst, span),
            Expr::LazySource(raw_span) => {
                if self.allow_lazy_chunks && self.flat.is_some() {
                    let mut env = self.snapshot_lazy_env();
                    self.emit_deferred_thunk(id, dst, raw_span, &mut env);
                    self.emit(Op::Force { dst, src: dst }, raw_span);
                    Ok(())
                } else {
                    Err(CompileError {
                        message: "lazy source expression requires deferred compilation".into(),
                        span: raw_span,
                    })
                }
            }
        }
    }

    fn compile_string(&mut self, range: Range, dst: Reg, span: Span) -> Result<(), CompileError> {
        let parts: Vec<StringPart> = self.ast.string_parts(range).to_vec();
        if parts.is_empty() {
            let empty = self.interner.intern("");
            let idx = self.cur_mut().chunk.add_const(Constant::String(empty));
            self.emit(Op::LoadConst { dst, idx }, span);
            return Ok(());
        }
        // Fast path: all literal chunks -> fold at compile time into a single interned StringId!
        if parts.iter().all(|p| matches!(p, StringPart::Literal(_))) {
            let mut folded = String::new();
            for p in &parts {
                if let StringPart::Literal(sid) = *p {
                    folded.push_str(self.ast.str(sid));
                }
            }
            let sym = self.interner.intern(&folded);
            let idx = self.cur_mut().chunk.add_const(Constant::String(sym));
            self.emit(Op::LoadConst { dst, idx }, span);
            return Ok(());
        }

        let saved = self.cur().next_reg;
        let start = self.alloc_regs(parts.len() as u16);
        let mut saw_interp = false;
        for (i, part) in parts.iter().enumerate() {
            let r = start + i as u16;
            match *part {
                StringPart::Literal(sid) => {
                    let sym = self.interner.intern(self.ast.str(sid));
                    let idx = self.cur_mut().chunk.add_const(Constant::String(sym));
                    self.emit(Op::LoadConst { dst: r, idx }, span);
                }
                StringPart::Interp(expr) => {
                    self.compile_expr_impl(expr, r, !saw_interp)?;
                    saw_interp = true;
                }
            }
        }
        self.emit(
            Op::ConcatStrings {
                dst,
                start,
                len: parts.len() as u16,
            },
            span,
        );
        self.cur_mut().next_reg = saved;
        Ok(())
    }

    fn compile_path(
        &mut self,
        range: Range,
        is_home: bool,
        dst: Reg,
        span: Span,
    ) -> Result<(), CompileError> {
        let parts: Vec<StringPart> = self.ast.string_parts(range).to_vec();
        if parts.iter().all(|p| matches!(p, StringPart::Literal(_))) {
            let mut folded = String::new();
            for p in &parts {
                if let StringPart::Literal(sid) = *p {
                    folded.push_str(self.ast.str(sid));
                }
            }
            let text = self.interner.intern(&folded);
            let idx = self
                .cur_mut()
                .chunk
                .add_const(Constant::Path { text, is_home });
            self.emit(Op::LoadConst { dst, idx }, span);
            return Ok(());
        }

        let saved = self.cur().next_reg;
        let start = self.alloc_regs(parts.len() as u16);
        let mut saw_interp = false;
        for (i, part) in parts.iter().enumerate() {
            let r = start + i as u16;
            match *part {
                StringPart::Literal(sid) => {
                    let sym = self.interner.intern(self.ast.str(sid));
                    let idx = self.cur_mut().chunk.add_const(Constant::String(sym));
                    self.emit(Op::LoadConst { dst: r, idx }, span);
                }
                StringPart::Interp(expr) => {
                    self.compile_expr_impl(expr, r, !saw_interp)?;
                    saw_interp = true;
                }
            }
        }
        self.emit(
            Op::ConcatPaths {
                dst,
                start,
                len: parts.len() as u16,
                is_home,
            },
            span,
        );
        self.cur_mut().next_reg = saved;
        Ok(())
    }

    fn compile_list(&mut self, range: Range, dst: Reg, span: Span) -> Result<(), CompileError> {
        let items: Vec<ExprId> = self.ast.expr_list(range).to_vec();
        if items.is_empty() {
            self.emit(
                Op::MakeList {
                    dst,
                    start: 0,
                    len: 0,
                },
                span,
            );
            return Ok(());
        }
        let saved = self.cur().next_reg;
        let start = self.alloc_regs(items.len() as u16);
        for (i, &item) in items.iter().enumerate() {
            self.compile_lazy(item, start + i as u16)?;
        }
        self.emit(
            Op::MakeList {
                dst,
                start,
                len: items.len() as u16,
            },
            span,
        );
        self.cur_mut().next_reg = saved;
        Ok(())
    }

    fn compile_binary(
        &mut self,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
        dst: Reg,
        span: Span,
    ) -> Result<(), CompileError> {
        // Short-circuiting boolean operators
        match op {
            BinaryOp::And => {
                // lhs && rhs -> if lhs then (assertBool rhs) else false
                let mut false_jumps = Vec::with_capacity(4);
                self.compile_jump_if_false(lhs, &mut false_jumps)?;
                self.compile_jump_if_false(rhs, &mut false_jumps)?;
                self.emit(Op::LoadBool { dst, val: true }, span);
                let jmp_end = self.emit(Op::Jump { offset: 0 }, span);
                let false_pc = self.cur().chunk.code.len();
                for jmp in false_jumps {
                    self.cur_mut().chunk.patch_jump(jmp, false_pc);
                }
                self.emit(Op::LoadBool { dst, val: false }, span);
                let end_pc = self.cur().chunk.code.len();
                self.cur_mut().chunk.patch_jump(jmp_end, end_pc);
                return Ok(());
            }
            BinaryOp::Or => {
                // lhs || rhs -> if lhs then true else (assertBool rhs)
                self.compile_expr_impl(lhs, dst, true)?;
                let jmp_true = self.emit(
                    Op::JumpIfTrue {
                        cond: dst,
                        offset: 0,
                    },
                    span,
                );
                self.compile_expr_impl(rhs, dst, true)?;
                let jmp_rhs_true = self.emit(
                    Op::JumpIfTrue {
                        cond: dst,
                        offset: 0,
                    },
                    span,
                );
                self.emit(Op::LoadBool { dst, val: false }, span);
                let jmp_end = self.emit(Op::Jump { offset: 0 }, span);
                let true_pc = self.cur().chunk.code.len();
                self.cur_mut().chunk.patch_jump(jmp_true, true_pc);
                self.cur_mut().chunk.patch_jump(jmp_rhs_true, true_pc);
                self.emit(Op::LoadBool { dst, val: true }, span);
                let end_pc = self.cur().chunk.code.len();
                self.cur_mut().chunk.patch_jump(jmp_end, end_pc);
                return Ok(());
            }
            BinaryOp::Impl => {
                // lhs -> rhs === (!lhs) || rhs
                self.compile_expr_impl(lhs, dst, true)?;
                let jmp_false = self.emit(
                    Op::JumpIfFalse {
                        cond: dst,
                        offset: 0,
                    },
                    span,
                );
                self.compile_expr_impl(rhs, dst, true)?;
                let jmp_rhs_true = self.emit(
                    Op::JumpIfTrue {
                        cond: dst,
                        offset: 0,
                    },
                    span,
                );
                self.emit(Op::LoadBool { dst, val: false }, span);
                let jmp_end = self.emit(Op::Jump { offset: 0 }, span);
                let true_pc = self.cur().chunk.code.len();
                self.cur_mut().chunk.patch_jump(jmp_false, true_pc);
                self.cur_mut().chunk.patch_jump(jmp_rhs_true, true_pc);
                self.emit(Op::LoadBool { dst, val: true }, span);
                let end_pc = self.cur().chunk.code.len();
                self.cur_mut().chunk.patch_jump(jmp_end, end_pc);
                return Ok(());
            }
            _ => {}
        }

        let saved = self.cur().next_reg;
        let lreg = self.alloc_reg();
        let rreg = self.alloc_reg();
        self.compile_expr_impl(lhs, lreg, true)?;
        let force_rhs = matches!(op, BinaryOp::Eq | BinaryOp::Neq);
        self.compile_expr_impl(rhs, rreg, force_rhs)?;
        let instr = match op {
            BinaryOp::Add => Op::Add {
                dst,
                lhs: lreg,
                rhs: rreg,
            },
            BinaryOp::Sub => Op::Sub {
                dst,
                lhs: lreg,
                rhs: rreg,
            },
            BinaryOp::Mul => Op::Mul {
                dst,
                lhs: lreg,
                rhs: rreg,
            },
            BinaryOp::Div => Op::Div {
                dst,
                lhs: lreg,
                rhs: rreg,
            },
            BinaryOp::Eq => Op::Eq {
                dst,
                lhs: lreg,
                rhs: rreg,
            },
            BinaryOp::Neq => Op::Neq {
                dst,
                lhs: lreg,
                rhs: rreg,
            },
            BinaryOp::Lt => Op::Lt {
                dst,
                lhs: lreg,
                rhs: rreg,
            },
            BinaryOp::Le => Op::Le {
                dst,
                lhs: lreg,
                rhs: rreg,
            },
            BinaryOp::Gt => Op::Gt {
                dst,
                lhs: lreg,
                rhs: rreg,
            },
            BinaryOp::Ge => Op::Ge {
                dst,
                lhs: lreg,
                rhs: rreg,
            },
            BinaryOp::Update => Op::AttrUpdate {
                dst,
                lhs: lreg,
                rhs: rreg,
            },
            BinaryOp::Concat => Op::ListConcat {
                dst,
                lhs: lreg,
                rhs: rreg,
            },
            BinaryOp::And | BinaryOp::Or | BinaryOp::Impl => unreachable!(),
        };
        self.emit(instr, span);
        self.cur_mut().next_reg = saved;
        Ok(())
    }

    fn compile_with(
        &mut self,
        env: ExprId,
        body: ExprId,
        dst: Reg,
        span: Span,
    ) -> Result<(), CompileError> {
        let saved = self.cur().next_reg;
        let env_reg = self.alloc_reg();
        // `with` environment is lazy! `with throw "boom"; 42` evaluates to `42`.
        self.compile_lazy(env, env_reg)?;
        self.emit(Op::PushWith { env: env_reg }, span);
        self.cur_mut().with_depth += 1;
        let res = self.compile_expr(body, dst);
        self.cur_mut().with_depth -= 1;
        self.emit(Op::PopWith, span);
        self.cur_mut().next_reg = saved;
        res
    }

    fn compile_select(
        &mut self,
        target: ExprId,
        path_range: Range,
        default: Option<ExprId>,
        dst: Reg,
        span: Span,
        force_final: bool,
    ) -> Result<(), CompileError> {
        let segs: Vec<AttrSegment> = self.ast.attr_segments(path_range).to_vec();
        let saved = self.cur().next_reg;

        if let Some(def_expr) = default {
            let mut src_reg = if let Some(local_r) = self.try_local_reg(target) {
                local_r
            } else {
                self.compile_expr(target, dst)?;
                dst
            };
            let mut missing_jumps = Vec::with_capacity(segs.len());
            for seg in &segs {
                let seg_span = seg.span();
                if let Some(static_key) = self.try_static_attr(*seg) {
                    let j = self.emit(
                        Op::TryAttrSelect {
                            dst,
                            set: src_reg,
                            key: static_key,
                            on_missing: 0,
                        },
                        seg_span,
                    );
                    missing_jumps.push(j);
                } else {
                    let kreg = self.alloc_reg();
                    self.compile_attr_segment_expr(*seg, kreg)?;
                    let j = self.emit(
                        Op::TryAttrSelectDyn {
                            dst,
                            set: src_reg,
                            key: kreg,
                            on_missing: 0,
                        },
                        seg_span,
                    );
                    missing_jumps.push(j);
                }
                src_reg = dst;
            }
            let jmp_done = self.emit(Op::Jump { offset: 0 }, span);

            let def_pc = self.cur().chunk.code.len();
            for j in missing_jumps {
                self.cur_mut().chunk.patch_jump(j, def_pc);
            }
            self.compile_expr_impl(def_expr, dst, force_final)?;
            let end_pc = self.cur().chunk.code.len();
            self.cur_mut().chunk.patch_jump(jmp_done, end_pc);
        } else {
            let last_idx = segs.len().saturating_sub(1);
            let mut start_idx = 0usize;
            let mut src_reg = dst;

            if let Some(local_r) = self.try_local_reg(target) {
                src_reg = local_r;
            } else if !segs.is_empty()
                && let Some(first_key) = self.try_static_attr(segs[0])
                && let Expr::Ident(id_span) = self.ast.expr(target)
            {
                let name = self.interner.intern(id_span.slice(self.src));
                match self.resolve_var(name, self.ast.span(target))? {
                    VarResolution::Upvalue(uv_idx) => {
                        let ic_slot = self.cur_mut().alloc_ic_slot();
                        self.emit(
                            Op::LoadUpvalueAttrSelect {
                                dst,
                                uv_idx,
                                key: first_key,
                                ic_slot,
                                force: force_final && segs.len() == 1,
                            },
                            segs[0].span(),
                        );
                        start_idx = 1;
                        src_reg = dst;
                    }
                    VarResolution::Local(r) => {
                        src_reg = r;
                    }
                    VarResolution::Global(g) => {
                        if id_span.slice(self.src) == "__curPos" {
                            self.emit(Op::LoadCurPos { dst }, id_span);
                        } else {
                            self.emit(Op::LoadGlobal { dst, name: g }, self.ast.span(target));
                        }
                    }
                    VarResolution::With(w) => {
                        self.emit(Op::ResolveWith { dst, name: w }, self.ast.span(target));
                    }
                }
            } else {
                self.compile_expr(target, dst)?;
            }

            for (i, seg) in segs.iter().enumerate().skip(start_idx) {
                let seg_span = seg.span();
                let is_last = i == last_idx;
                if let Some(static_key) = self.try_static_attr(*seg) {
                    let ic_slot = self.cur_mut().alloc_ic_slot();
                    if force_final && is_last {
                        self.emit(
                            Op::AttrSelectForce {
                                dst,
                                set: src_reg,
                                key: static_key,
                                ic_slot,
                            },
                            seg_span,
                        );
                    } else {
                        self.emit(
                            Op::AttrSelect {
                                dst,
                                set: src_reg,
                                key: static_key,
                                ic_slot,
                            },
                            seg_span,
                        );
                    }
                } else {
                    let kreg = self.alloc_reg();
                    self.compile_attr_segment_expr(*seg, kreg)?;
                    self.emit(
                        Op::AttrSelectDyn {
                            dst,
                            set: src_reg,
                            key: kreg,
                        },
                        seg_span,
                    );
                }
                src_reg = dst;
            }
        }

        self.cur_mut().next_reg = saved;
        Ok(())
    }

    fn compile_has_attr(
        &mut self,
        target: ExprId,
        path_range: Range,
        dst: Reg,
        span: Span,
    ) -> Result<(), CompileError> {
        let segs: Vec<AttrSegment> = self.ast.attr_segments(path_range).to_vec();
        let saved = self.cur().next_reg;

        // Ultra-fast single-op `set ? key` superinstruction for static single-segment predicates!
        if segs.len() == 1
            && let Some(static_key) = self.try_static_attr(segs[0])
        {
            let set_reg = if let Some(local_r) = self.try_local_reg(target) {
                local_r
            } else {
                self.compile_expr(target, dst)?;
                dst
            };
            let ic_slot = self.cur_mut().alloc_ic_slot();
            self.emit(
                Op::HasAttr {
                    dst,
                    set: set_reg,
                    key: static_key,
                    ic_slot,
                },
                span,
            );
            self.cur_mut().next_reg = saved;
            return Ok(());
        }

        let cur_reg = self.alloc_reg();
        let mut src_reg = if let Some(local_r) = self.try_local_reg(target) {
            local_r
        } else {
            self.compile_expr(target, cur_reg)?;
            cur_reg
        };

        let mut missing_jumps = Vec::with_capacity(segs.len());
        for seg in &segs {
            let seg_span = seg.span();
            if let Some(static_key) = self.try_static_attr(*seg) {
                let j = self.emit(
                    Op::TryAttrSelect {
                        dst: cur_reg,
                        set: src_reg,
                        key: static_key,
                        on_missing: 0,
                    },
                    seg_span,
                );
                missing_jumps.push(j);
            } else {
                let kreg = self.alloc_reg();
                self.compile_attr_segment_expr(*seg, kreg)?;
                let j = self.emit(
                    Op::TryAttrSelectDyn {
                        dst: cur_reg,
                        set: src_reg,
                        key: kreg,
                        on_missing: 0,
                    },
                    seg_span,
                );
                missing_jumps.push(j);
            }
            src_reg = cur_reg;
        }
        self.emit(Op::LoadBool { dst, val: true }, span);
        let jmp_end = self.emit(Op::Jump { offset: 0 }, span);
        let missing_pc = self.cur().chunk.code.len();
        for j in missing_jumps {
            self.cur_mut().chunk.patch_jump(j, missing_pc);
        }
        self.emit(Op::LoadBool { dst, val: false }, span);
        let end_pc = self.cur().chunk.code.len();
        self.cur_mut().chunk.patch_jump(jmp_end, end_pc);
        self.cur_mut().next_reg = saved;
        Ok(())
    }

    fn compile_lambda(
        &mut self,
        param: Param,
        body: ExprId,
        dst: Reg,
        span: Span,
    ) -> Result<(), CompileError> {
        match param {
            Param::Ident(name_span) => {
                let name_str = name_span.slice(self.src);
                let name = self.interner.intern(name_str);
                let strict_param = is_param_strict(self.ast, self.src, name_str, body);
                let param_spec = ParamSpec::Simple(name);
                let (chunk, upvalues) =
                    self.compile_unit_with_upvalues(body, Some(param_spec), None, span, |c| {
                        c.cur_mut().chunk.param_strict = strict_param;
                        // Reg 0 always receives the call argument.
                        let arg_reg = c.alloc_reg();
                        debug_assert_eq!(arg_reg, 0);
                        c.cur_mut().bind_local(name, arg_reg);
                        Ok(())
                    })?;
                self.emit_make_closure(dst, chunk, upvalues, span);
                Ok(())
            }
            Param::Pattern {
                bind,
                formals: formals_range,
                ellipsis,
            } => {
                let formals = self.ast.formal_params(formals_range).to_vec();
                let bind_sym = bind.map(|s| self.interner.intern(s.slice(self.src)));

                // Check for duplicate formal parameters
                let mut seen = FxHashSet::default();
                let mut formal_specs = Vec::with_capacity(formals.len());
                let mut formal_syms = Vec::with_capacity(formals.len());
                for f in &formals {
                    let sym = self.interner.intern(f.name.slice(self.src));
                    if !seen.insert(sym) {
                        return Err(CompileError {
                            message: format!(
                                "duplicate formal function argument '{}'",
                                self.interner.resolve(sym)
                            ),
                            span: f.name,
                        });
                    }
                    if bind_sym == Some(sym) {
                        return Err(CompileError {
                            message: format!(
                                "duplicate formal function argument '{}'",
                                self.interner.resolve(sym)
                            ),
                            span: f.name,
                        });
                    }
                    formal_syms.push(sym);
                    formal_specs.push(FormalSpec {
                        name: sym,
                        has_default: f.default.is_some(),
                        span: f.name,
                    });
                }

                let param_spec = ParamSpec::Pattern {
                    bind: bind_sym,
                    formals: formal_specs,
                    ellipsis,
                };

                let (chunk, upvalues) =
                    self.compile_unit_with_upvalues(body, Some(param_spec), None, span, |c| {
                        // Reg 0 holds the argument attrset.
                        let arg_reg = c.alloc_reg();
                        debug_assert_eq!(arg_reg, 0);

                        if let Some(bsym) = bind_sym {
                            c.cur_mut().bind_local(bsym, arg_reg);
                        }

                        // Allocate registers for all formal parameters and bind them in scope
                        // FIRST so default expressions can mutually reference each other and `@ bind`,
                        // and so shadowing of `null`/`true`/`false` by any formal is detected.
                        let mut formal_regs = Vec::with_capacity(formals.len());
                        for &sym in &formal_syms {
                            let r = c.alloc_reg();
                            c.cur_mut().bind_local(sym, r);
                            formal_regs.push(r);
                        }

                        // Build sorted `FormalTable` for single-pass `Op::MatchFormals` superinstruction.
                        // Pure constant defaults (`null`, `true`, `false`, ints, plain strings, `[]`, `{}`)
                        // are materialized directly inside `Op::MatchFormals` with zero thunk allocations;
                        // non-trivial defaults keep a flag reg + placeholder thunk initialized below in
                        // exact source-declaration order.
                        let mut table = Vec::with_capacity(formals.len());
                        let mut thunk_defaults: Vec<(Reg, Reg, ExprId, Span)> = Vec::new();
                        for ((&sym, &dst_reg), f) in formal_syms
                            .iter()
                            .zip(formal_regs.iter())
                            .zip(formals.iter())
                        {
                            let default = match f.default {
                                None => FormalDefault::Required,
                                Some(def_expr) => {
                                    if let Some(inline_def) = c.try_inline_formal_default(def_expr)
                                    {
                                        inline_def
                                    } else {
                                        let flag_reg = c.alloc_reg();
                                        thunk_defaults.push((dst_reg, flag_reg, def_expr, f.span));
                                        FormalDefault::Thunk(flag_reg)
                                    }
                                }
                            };
                            table.push(FormalMatchEntry {
                                name: sym,
                                dst_reg,
                                default,
                            });
                        }
                        table.sort_unstable_by_key(|e| e.name);
                        let table_const = c.cur_mut().chunk.add_const(Constant::FormalTable(table));
                        c.emit(
                            Op::MatchFormals {
                                set: arg_reg,
                                table_const,
                                ellipsis,
                            },
                            span,
                        );

                        // Initialize placeholder thunks for any omitted non-trivial defaulted
                        // parameters in exact source-declaration order.
                        for (r, flag, def_expr, fspan) in thunk_defaults {
                            let jmp_skip = c.emit(
                                Op::JumpIfFalse {
                                    cond: flag,
                                    offset: 0,
                                },
                                fspan,
                            );
                            let (def_chunk, def_upvalues) = c.compile_unit_with_upvalues(
                                def_expr,
                                None,
                                None,
                                c.ast.span(def_expr),
                                |_| Ok(()),
                            )?;
                            c.emit_init_thunk(r, def_chunk, def_upvalues, fspan);
                            let skip_pc = c.cur().chunk.code.len();
                            c.cur_mut().chunk.patch_jump(jmp_skip, skip_pc);
                        }

                        Ok(())
                    })?;

                self.emit_make_closure(dst, chunk, upvalues, span);
                Ok(())
            }
        }
    }

    // --- `let ... in ...` compilation ---

    fn compile_let_in(
        &mut self,
        bindings_range: Range,
        body: ExprId,
        dst: Reg,
        span: Span,
    ) -> Result<(), CompileError> {
        let bindings = self.ast.bindings(bindings_range).to_vec();
        let saved_regs = self.cur().next_reg;

        // First collect all static top-level bindings (grouping nested attrpaths like `a.b = 1; a.c = 2;`).
        let mut plain_inherits: Vec<(StringId, Reg, Span)> = Vec::new();
        let mut from_inherits: Vec<(ExprId, Vec<(StringId, Span)>)> = Vec::new();
        let mut attr_tree: BTreeMap<StringId, StaticNode> = BTreeMap::new();

        for b in bindings {
            match b {
                Binding::Inherit {
                    from: None,
                    attrs,
                    span: bspan,
                } => {
                    // Resolve inherited names in the ENCLOSING scope before entering the `let` scope!
                    let segs = self.ast.attr_segments(attrs).to_vec();
                    for seg in segs {
                        let sym = self.try_static_attr(seg).ok_or(CompileError {
                            message: "dynamic attribute names are not allowed in 'let'".into(),
                            span: seg.span(),
                        })?;
                        if attr_tree.contains_key(&sym)
                            || plain_inherits.iter().any(|(k, _, _)| *k == sym)
                        {
                            return Err(CompileError {
                                message: format!(
                                    "duplicate attribute '{}' in 'let'",
                                    self.interner.resolve(sym)
                                ),
                                span: seg.span(),
                            });
                        }
                        let r = self.alloc_reg();
                        match self.resolve_var(sym, seg.span())? {
                            VarResolution::Local(src_reg) => {
                                self.emit(
                                    Op::Move {
                                        dst: r,
                                        src: src_reg,
                                    },
                                    bspan,
                                );
                            }
                            VarResolution::Upvalue(idx) => {
                                self.emit(Op::LoadUpvalue { dst: r, idx }, bspan);
                            }
                            VarResolution::Global(g) => {
                                self.emit(Op::LoadGlobal { dst: r, name: g }, bspan);
                            }
                            VarResolution::With(w) => {
                                // Wrap `with` lookup lazily in a thunk so unused inherited vars don't force `with`.
                                let ident_span = seg.span();
                                let dummy_id = ExprId(0);
                                let _ = dummy_id;
                                // Emit a small thunk that resolves `with` lazily.
                                let chunk_id = self.emit_with_lookup_thunk(w, ident_span);
                                self.emit(
                                    Op::MakeThunk {
                                        dst: r,
                                        chunk: chunk_id,
                                        upvalues_start: 0,
                                        upvalues_len: 0,
                                    },
                                    ident_span,
                                );
                            }
                        }
                        plain_inherits.push((sym, r, seg.span()));
                    }
                }
                Binding::Inherit {
                    from: Some(src_expr),
                    attrs,
                    ..
                } => {
                    let segs = self.ast.attr_segments(attrs).to_vec();
                    let mut keys = Vec::with_capacity(segs.len());
                    for seg in segs {
                        let sym = self.try_static_attr(seg).ok_or(CompileError {
                            message: "dynamic attribute names are not allowed in 'let'".into(),
                            span: seg.span(),
                        })?;
                        keys.push((sym, seg.span()));
                    }
                    from_inherits.push((src_expr, keys));
                }
                Binding::Attr {
                    path,
                    value,
                    span: bspan,
                } => {
                    let segs = self.ast.attr_segments(path).to_vec();
                    for &seg in &segs {
                        if self.try_static_attr(seg).is_none() {
                            return Err(CompileError {
                                message: "dynamic attribute names are not allowed in 'let'".into(),
                                span: seg.span(),
                            });
                        }
                    }
                    let first_sym = self.try_static_attr(segs[0]).unwrap();
                    let inserted =
                        self.insert_static_binding(&mut attr_tree, first_sym, path, value, bspan)?;
                    if !inserted {
                        return Err(CompileError {
                            message: format!(
                                "attribute '{}' already defined",
                                self.interner.resolve(first_sym)
                            ),
                            span: bspan,
                        });
                    }
                }
            }
        }

        self.cur_mut().push_scope();

        // Bind plain inherits
        let mut bound_names: FxHashSet<StringId> = FxHashSet::default();
        for &(sym, reg, _) in &plain_inherits {
            bound_names.insert(sym);
            self.cur_mut().bind_local(sym, reg);
        }

        // Collect all names bound in this `let` block so we can detect non-recursive lambdas
        // and outer-variable `inherit (lib) ...;` sources (eliminating wrapper thunks & chunks!).
        let mut all_let_names: FxHashSet<&str> = FxHashSet::default();
        for &(sym, _, _) in &plain_inherits {
            all_let_names.insert(self.interner.resolve(sym));
        }
        for (_, ks) in &from_inherits {
            for &(sym, _) in ks {
                all_let_names.insert(self.interner.resolve(sym));
            }
        }
        for &sym in attr_tree.keys() {
            all_let_names.insert(self.interner.resolve(sym));
        }

        // Check whether `builtins` is completely unshadowed in this `let` scope (neither
        // in enclosing scopes, nor via `scopedImport`, nor bound by any sibling in this `let`).
        let builtins_sym = self.builtins_sym;
        let builtins_shadowed_by_let = builtins_sym.is_some_and(|bsym| {
            bound_names.contains(&bsym)
                || attr_tree.contains_key(&bsym)
                || from_inherits
                    .iter()
                    .any(|(_, ks)| ks.iter().any(|&(k, _)| k == bsym))
        });
        let builtins_unshadowed = self.is_builtins_unshadowed() && !builtins_shadowed_by_let;

        // Pre-allocate registers / placeholder thunks for `inherit (src) ...` and attr bindings
        type InheritFromSlot = (ExprId, Reg, Vec<(StringId, Reg, Span)>);
        let mut from_src_regs: Vec<InheritFromSlot> = Vec::new();
        for (src_expr, keys) in from_inherits {
            let is_direct_builtins_src = builtins_unshadowed
                && matches!(
                    self.ast.expr(src_expr),
                    Expr::Ident(s) if s.slice(self.src) == "builtins"
                );
            let mut deferred_keys: Vec<(StringId, Span)> = Vec::new();
            for (sym, kspan) in keys {
                if !bound_names.insert(sym) {
                    return Err(CompileError {
                        message: format!(
                            "duplicate attribute '{}' in 'let'",
                            self.interner.resolve(sym)
                        ),
                        span: kspan,
                    });
                }
                if is_direct_builtins_src
                    && let Some(spec) = lookup_direct_builtin(self.interner.resolve(sym))
                {
                    let r = self.alloc_reg();
                    let gsym = self.global_builtin_sym(self.interner.resolve(sym));
                    self.emit(Op::LoadGlobal { dst: r, name: gsym }, kspan);
                    self.cur_mut().bind_local_builtin(sym, r, spec);
                } else {
                    deferred_keys.push((sym, kspan));
                }
            }
            if !deferred_keys.is_empty() {
                // Fast path: `inherit (lib) a b c;` where `lib` is an outer lexical/global var
                // not shadowed by this `let` — skip `src` placeholder thunk & chunk completely!
                let is_outer_var_src = matches!(
                    self.ast.expr(src_expr),
                    Expr::Ident(s) if {
                        let nm = s.slice(self.src);
                        nm != "__curPos"
                            && !all_let_names.contains(nm)
                            && self.is_lexical_or_global_var(nm)
                    }
                );
                if is_outer_var_src {
                    let src_reg = self.alloc_reg();
                    self.compile_lazy(src_expr, src_reg)?;
                    for (sym, kspan) in deferred_keys {
                        let r = self.alloc_reg();
                        self.emit(
                            Op::MakeSelectThunk {
                                dst: r,
                                set: src_reg,
                                key: sym,
                            },
                            kspan,
                        );
                        self.cur_mut().bind_local(sym, r);
                    }
                } else {
                    let src_reg = self.alloc_reg();
                    self.emit_alloc_thunk(src_reg, self.ast.span(src_expr));
                    let mut key_regs = Vec::with_capacity(deferred_keys.len());
                    for (sym, kspan) in deferred_keys {
                        let r = self.alloc_reg();
                        self.emit_alloc_thunk(r, kspan);
                        self.cur_mut().bind_local(sym, r);
                        key_regs.push((sym, r, kspan));
                    }
                    from_src_regs.push((src_expr, src_reg, key_regs));
                }
            }
        }

        let mut attr_slots: Vec<(StringId, Reg, StaticNode, bool)> = Vec::new();
        let mut emitted_strict_let = false;
        for (sym, node) in attr_tree {
            if !bound_names.insert(sym) {
                return Err(CompileError {
                    message: format!(
                        "duplicate attribute '{}' in 'let'",
                        self.interner.resolve(sym)
                    ),
                    span,
                });
            }
            let r = self.alloc_reg();
            let mut direct_builtin_alias: Option<DirectBuiltinSpec> = None;
            if let StaticNode::Leaf(expr_id, _) = &node
                && builtins_unshadowed
                && let Expr::Select {
                    target,
                    path,
                    default: None,
                } = self.ast.expr(*expr_id)
                && let Expr::Ident(t_span) = self.ast.expr(target)
                && t_span.slice(self.src) == "builtins"
                && let [AttrSegment::Ident(b_span)] = self.ast.attr_segments(path)
                && let Some(spec) = lookup_direct_builtin(b_span.slice(self.src))
            {
                let gsym = self.global_builtin_sym(b_span.slice(self.src));
                self.emit(Op::LoadGlobal { dst: r, name: gsym }, span);
                direct_builtin_alias = Some(spec);
            }
            if let Some(spec) = direct_builtin_alias {
                self.cur_mut().bind_local_builtin(sym, r, spec);
                continue;
            }
            let mut already_emitted = false;
            match &node {
                StaticNode::Leaf(expr_id, _) if is_pure_literal(self.ast, *expr_id) => {
                    // Pure literal: emit directly with zero thunk overhead!
                    self.compile_expr(*expr_id, r)?;
                    already_emitted = true;
                }
                StaticNode::Leaf(expr_id, bspan)
                    if !expr_mentions_any_ident(self.ast, self.src, *expr_id, &all_let_names) =>
                {
                    if matches!(self.ast.expr(*expr_id), Expr::Lambda { .. })
                        || self.is_eager_whnf_container(*expr_id)
                    {
                        // Non-mutually-recursive lambda or trivially-WHNF container: emit directly!
                        self.compile_expr(*expr_id, r)?;
                        already_emitted = true;
                    } else if !emitted_strict_let
                        && is_param_strict_with_builtins(
                            self.ast,
                            self.src,
                            self.interner.resolve(sym),
                            body,
                            builtins_unshadowed,
                        )
                    {
                        // Sound compile-time strictness thunk elision: `sym` is guaranteed to be
                        // forced FIRST in `body` before any other fallible/divergent expression,
                        // and has no recursive dependency on sibling `let` bindings!
                        emitted_strict_let = true;
                        self.compile_expr_impl(*expr_id, r, true)?;
                        already_emitted = true;
                    } else if let Expr::Select {
                        target,
                        path,
                        default: None,
                    } = self.ast.expr(*expr_id)
                        && let Expr::Ident(t_span) = self.ast.expr(target)
                        && {
                            let nm = t_span.slice(self.src);
                            nm != "__curPos" && self.is_lexical_or_global_var(nm)
                        }
                        && let [seg] = self.ast.attr_segments(path)
                        && let Some(key_sym) = self.try_static_attr(*seg)
                    {
                        // Non-recursive `let x = s.k;`: emit native 32-byte `MakeSelectThunk`
                        // directly (zero placeholder thunk, zero compiled sub-chunk!).
                        let saved = self.cur().next_reg;
                        let src_reg = self.alloc_reg();
                        self.compile_lazy(target, src_reg)?;
                        self.emit(
                            Op::MakeSelectThunk {
                                dst: r,
                                set: src_reg,
                                key: key_sym,
                            },
                            *bspan,
                        );
                        self.cur_mut().next_reg = saved;
                        already_emitted = true;
                    } else {
                        self.emit_alloc_thunk(r, span);
                    }
                }
                _ => {
                    self.emit_alloc_thunk(r, span);
                }
            }
            self.cur_mut().bind_local(sym, r);
            if let StaticNode::Leaf(expr_id, _) = &node
                && let Expr::Lambda {
                    param: Param::Ident(p_span),
                    body: lbody,
                } = self.ast.expr(*expr_id)
                && is_param_strict(self.ast, self.src, p_span.slice(self.src), lbody)
            {
                self.cur_mut().mark_strict_fn(sym);
            }
            attr_slots.push((sym, r, node, already_emitted));
        }

        // Now initialize all placeholder thunks with full recursive scope visible!
        for (src_expr, src_reg, key_regs) in from_src_regs {
            let sspan = self.ast.span(src_expr);
            let (src_chunk, src_uvs) =
                self.compile_unit_with_upvalues(src_expr, None, None, sspan, |_| Ok(()))?;
            self.emit_init_thunk(src_reg, src_chunk, src_uvs, sspan);

            for (sym, r, kspan) in key_regs {
                self.emit(
                    Op::InitSelectThunk {
                        thunk: r,
                        set: src_reg,
                        key: sym,
                    },
                    kspan,
                );
            }
        }

        for (_, r, node, already_emitted) in attr_slots {
            if already_emitted {
                continue;
            }
            match node {
                StaticNode::Leaf(expr_id, bspan) => {
                    let (chunk, uvs) =
                        self.compile_unit_with_upvalues(expr_id, None, None, bspan, |_| Ok(()))?;
                    self.emit_init_thunk(r, chunk, uvs, bspan);
                }
                StaticNode::SubBindings {
                    is_rec: sub_rec,
                    bindings: sub_bindings,
                    span: bspan,
                } => {
                    let (chunk, uvs) =
                        self.compile_sub_attrset_thunk(sub_rec, &sub_bindings, bspan)?;
                    self.emit_init_thunk(r, chunk, uvs, bspan);
                }
            }
        }

        let res = self.compile_expr(body, dst);
        self.cur_mut().pop_scope();
        self.cur_mut().next_reg = saved_regs;
        res
    }

    // --- AttrSet (`{ ... }`, `rec { ... }`, legacy `let { ... }`) compilation ---

    fn compile_attrset(
        &mut self,
        is_rec: bool,
        is_legacy_let: bool,
        bindings_range: Range,
        dst: Reg,
        span: Span,
    ) -> Result<(), CompileError> {
        // Ultra-fast empty `{}` path (eliminates all allocations for thousands of `{ }` args!).
        if !is_legacy_let && bindings_range.len == 0 {
            let keys_const = self
                .cur_mut()
                .chunk
                .add_const(Constant::KeyList(Vec::new()));
            self.emit(
                Op::MakeStaticAttrSet {
                    dst,
                    keys_const,
                    vals_start: 0,
                    len: 0,
                },
                span,
            );
            return Ok(());
        }

        let bindings = self.ast.bindings(bindings_range).to_vec();
        self.compile_attrset_slice(is_rec, is_legacy_let, &bindings, dst, span)
    }

    fn compile_attrset_slice(
        &mut self,
        is_rec: bool,
        is_legacy_let: bool,
        bindings: &[Binding],
        dst: Reg,
        span: Span,
    ) -> Result<(), CompileError> {
        if !is_legacy_let && bindings.is_empty() {
            let keys_const = self
                .cur_mut()
                .chunk
                .add_const(Constant::KeyList(Vec::new()));
            self.emit(
                Op::MakeStaticAttrSet {
                    dst,
                    keys_const,
                    vals_start: 0,
                    len: 0,
                },
                span,
            );
            return Ok(());
        }

        // Check without interning whether all segments are static, and whether this is a flat
        // single-segment non-rec attrset (90%+ of Nix attrsets, including `all-packages.nix`!).
        let mut has_dynamic = false;
        let mut all_flat_attrs = !is_rec && !is_legacy_let;
        for b in bindings {
            match b {
                Binding::Attr { path, .. } => {
                    let segs = self.ast.attr_segments(*path);
                    if segs.len() != 1 {
                        all_flat_attrs = false;
                    }
                    // Only the FIRST segment determines whether this attrset's own keys are dynamic;
                    // deeper segments (e.g. `tests.${self.pname} = ...;`) belong to a lazy nested attrset!
                    if !self.is_static_attr_segment(segs[0]) {
                        has_dynamic = true;
                        all_flat_attrs = false;
                        break;
                    }
                }
                Binding::Inherit { attrs, .. } => {
                    all_flat_attrs = false;
                    if self
                        .ast
                        .attr_segments(*attrs)
                        .iter()
                        .any(|&seg| !self.is_static_attr_segment(seg))
                    {
                        has_dynamic = true;
                        break;
                    }
                }
            }
        }

        if all_flat_attrs {
            // Flat static non-recursive `{ k1 = v1; k2 = v2; ... }`:
            // Single `interner.intern` per key, zero `BTreeMap`, zero 1-element `Vec`s!
            let mut flat: Vec<(StringId, ExprId, Span)> = Vec::with_capacity(bindings.len());
            for &b in bindings {
                if let Binding::Attr { path, value, .. } = b {
                    let seg = self.ast.attr_segments(path)[0];
                    let sym = self.try_static_attr(seg).unwrap();
                    flat.push((sym, value, seg.span()));
                }
            }
            flat.sort_unstable_by_key(|&(k, _, _)| k);
            let mut has_dup = false;
            for w in flat.windows(2) {
                if w[0].0 == w[1].0 {
                    has_dup = true;
                    break;
                }
            }
            if !has_dup {
                // Giant flat static attrset (e.g. `hackage-packages.nix` = 18,000 bindings,
                // `tlpdb.nix`, `python-packages.nix`, `perl-packages.nix`):
                // emit a single zero-instantiation `Op::MakeLazyAttrSet` that reserves contiguous
                // deferred chunks and allocates individual thunks ONLY on first attribute access!
                // Skip all-pure-literal / pure-record tables like `maintainer-list.nix` (5,430
                // static `{ name = ...; github = ...; }` records eagerly forced on every
                // `import <nixpkgs> {}`) so they compile in one eager pass.
                if self.allow_lazy_chunks
                    && self.flat.is_some()
                    && flat.len() >= 1024
                    && (flat.len() >= 8192
                        || flat
                            .iter()
                            .take(8)
                            .any(|&(_, val, _)| !is_pure_record_literal(self.ast, val)))
                {
                    let env = self.snapshot_lazy_env();
                    let n = flat.len();
                    let mut keys = Vec::with_capacity(n);
                    let mut kspans = Vec::with_capacity(n);
                    let mut base_chunk_id: Option<ChunkId> = None;
                    for (idx, (sym, value, kspan)) in flat.into_iter().enumerate() {
                        keys.push(sym);
                        kspans.push(kspan);
                        let lazy_source_span = match self.ast.expr(value) {
                            Expr::LazySource(raw_span) => Some(raw_span),
                            _ => None,
                        };
                        let (_, cid) = self.reserve_chunk_slot(kspan);
                        match base_chunk_id {
                            None => base_chunk_id = Some(cid),
                            Some(b) => debug_assert_eq!(cid, b + idx as ChunkId),
                        }
                        self.deferred.push(DeferredChunkDesc {
                            chunk_id: cid,
                            expr_id: value,
                            source_id: self.source_id,
                            span: self.ast.span(value),
                            lazy_source_span,
                            env_names: Arc::clone(&env.all_env_names),
                            has_with: env.has_with,
                        });
                    }
                    let keys_const = self.cur_mut().chunk.add_const(Constant::KeyList(keys));
                    self.cur_mut().chunk.key_spans.push((keys_const, kspans));
                    let template_const =
                        self.cur_mut()
                            .chunk
                            .add_const(Constant::LazyAttrTemplate(Arc::new(LazyAttrTemplate {
                                base_chunk_id: base_chunk_id.unwrap(),
                                len: n as u32,
                                env_plan: env.plan,
                            })));
                    self.emit(
                        Op::MakeLazyAttrSet {
                            dst,
                            keys_const,
                            template_const,
                        },
                        span,
                    );
                    return Ok(());
                }
                let saved = self.cur().next_reg;
                let len = flat.len() as u16;
                let vals_start = self.alloc_regs(len);
                let mut keys = Vec::with_capacity(flat.len());
                let mut kspans = Vec::with_capacity(flat.len());
                let mut lazy_env = if self.allow_lazy_chunks && flat.len() >= 128 {
                    Some(self.snapshot_lazy_env())
                } else {
                    None
                };
                for (idx, (sym, value, kspan)) in flat.into_iter().enumerate() {
                    keys.push(sym);
                    kspans.push(kspan);
                    let dst_r = vals_start + idx as u16;
                    if let Some(ref mut env) = lazy_env
                        && self.should_defer_attr_value(value)
                    {
                        self.emit_deferred_thunk(value, dst_r, kspan, env);
                    } else {
                        self.compile_lazy(value, dst_r)?;
                    }
                }
                let keys_const = self.cur_mut().chunk.add_const(Constant::KeyList(keys));
                self.cur_mut().chunk.key_spans.push((keys_const, kspans));
                self.emit(
                    Op::MakeStaticAttrSet {
                        dst,
                        keys_const,
                        vals_start,
                        len,
                    },
                    span,
                );
                self.cur_mut().next_reg = saved;
                return Ok(());
            }
        }

        if !has_dynamic
            && let Some(()) =
                self.try_compile_static_attrset(is_rec, is_legacy_let, bindings, dst, span)?
        {
            return Ok(());
        }

        // General / dynamic attrset builder (handles `${k} = v;`, `a = { b = 1; }; a.c = 2;`, and `rec` with dynamic keys!)
        self.compile_dynamic_attrset(is_rec, is_legacy_let, bindings, dst, span)
    }

    /// Fast path for attrsets with purely static, cleanly mergeable keys (95%+ of Nix attrsets).
    /// Returns `Ok(None)` if a binding merges a path into an explicit leaf expression (falls back to dynamic builder).
    fn try_compile_static_attrset(
        &mut self,
        is_rec: bool,
        is_legacy_let: bool,
        bindings: &[Binding],
        dst: Reg,
        span: Span,
    ) -> Result<Option<()>, CompileError> {
        let mut plain_inherits: Vec<(StringId, Span)> = Vec::new();
        let mut from_inherits: Vec<(ExprId, Vec<(StringId, Span)>)> = Vec::new();
        let mut attr_tree: BTreeMap<StringId, StaticNode> = BTreeMap::new();

        for &b in bindings {
            match b {
                Binding::Inherit {
                    from: None, attrs, ..
                } => {
                    for &seg in self.ast.attr_segments(attrs) {
                        let sym = self.try_static_attr(seg).unwrap();
                        plain_inherits.push((sym, seg.span()));
                    }
                }
                Binding::Inherit {
                    from: Some(src),
                    attrs,
                    ..
                } => {
                    let keys: Vec<_> = self
                        .ast
                        .attr_segments(attrs)
                        .iter()
                        .map(|&seg| (self.try_static_attr(seg).unwrap(), seg.span()))
                        .collect();
                    from_inherits.push((src, keys));
                }
                Binding::Attr { path, value, .. } => {
                    let first_seg = self.ast.attr_segments(path)[0];
                    let first_sym = self.try_static_attr(first_seg).unwrap();
                    if !self.insert_static_binding(
                        &mut attr_tree,
                        first_sym,
                        path,
                        value,
                        first_seg.span(),
                    )? {
                        // Fall back to runtime merging (e.g. `a = x; a.c = 2;` or duplicate leaf error)
                        return Ok(None);
                    }
                }
            }
        }

        let saved = self.cur().next_reg;

        // Ultra-fast path: non-recursive static attrset with no `inherit`s (~90% of attrsets,
        // including giant `all-packages.nix`!) — `attr_tree` is ALREADY unique and sorted!
        if !is_rec && plain_inherits.is_empty() && from_inherits.is_empty() {
            let len = attr_tree.len() as u16;
            let vals_start = self.alloc_regs(len);
            let mut keys = Vec::with_capacity(attr_tree.len());
            let mut kspans = Vec::with_capacity(attr_tree.len());
            let mut lazy_env = if self.allow_lazy_chunks && attr_tree.len() >= 128 {
                Some(self.snapshot_lazy_env())
            } else {
                None
            };
            for (idx, (sym, node)) in attr_tree.into_iter().enumerate() {
                keys.push(sym);
                kspans.push(node.span());
                let dst_r = vals_start + idx as u16;
                if let Some(ref mut env) = lazy_env
                    && let StaticNode::Leaf(expr_id, bspan) = node
                    && self.should_defer_attr_value(expr_id)
                {
                    self.emit_deferred_thunk(expr_id, dst_r, bspan, env);
                } else {
                    self.compile_static_node_lazy(node, dst_r)?;
                }
            }
            let keys_const = self.cur_mut().chunk.add_const(Constant::KeyList(keys));
            self.cur_mut().chunk.key_spans.push((keys_const, kspans));
            self.emit(
                Op::MakeStaticAttrSet {
                    dst,
                    keys_const,
                    vals_start,
                    len,
                },
                span,
            );
            self.cur_mut().next_reg = saved;
            return Ok(Some(()));
        }

        // Check for duplicate keys across plain_inherits, from_inherits, and attr_tree
        let mut seen = FxHashSet::with_capacity_and_hasher(
            plain_inherits.len()
                + from_inherits.iter().map(|(_, ks)| ks.len()).sum::<usize>()
                + attr_tree.len(),
            jix_arena::FxBuildHasher,
        );
        for &(sym, kspan) in &plain_inherits {
            if !seen.insert(sym) {
                return Err(CompileError {
                    message: format!("attribute '{}' already defined", self.interner.resolve(sym)),
                    span: kspan,
                });
            }
        }
        for (_, keys) in &from_inherits {
            for &(sym, kspan) in keys {
                if !seen.insert(sym) {
                    return Err(CompileError {
                        message: format!(
                            "attribute '{}' already defined",
                            self.interner.resolve(sym)
                        ),
                        span: kspan,
                    });
                }
            }
        }
        for &sym in attr_tree.keys() {
            if !seen.insert(sym) {
                return Err(CompileError {
                    message: format!("attribute '{}' already defined", self.interner.resolve(sym)),
                    span,
                });
            }
        }

        if !is_rec {
            // Non-recursive static attrset with inherits: pre-sort keys by StringId and compile
            // every entry directly into its final contiguous slot via binary_search (zero HashMap!).
            let mut keys: Vec<StringId> = seen.into_iter().collect();
            keys.sort_unstable();
            let mut kspans = vec![Span::default(); keys.len()];
            let vals_start = self.alloc_regs(keys.len() as u16);

            for (sym, kspan) in plain_inherits {
                let slot = keys.binary_search(&sym).unwrap();
                kspans[slot] = kspan;
                let dst_r = vals_start + slot as u16;
                self.compile_inherit_plain_var(sym, dst_r, kspan)?;
            }
            for (src_expr, fkeys) in from_inherits {
                let tmp_src = self.cur().next_reg;
                let src_reg = self.alloc_reg();
                self.compile_lazy(src_expr, src_reg)?;
                for (sym, kspan) in fkeys {
                    let slot = keys.binary_search(&sym).unwrap();
                    kspans[slot] = kspan;
                    let dst_r = vals_start + slot as u16;
                    self.emit(
                        Op::MakeSelectThunk {
                            dst: dst_r,
                            set: src_reg,
                            key: sym,
                        },
                        kspan,
                    );
                }
                self.cur_mut().next_reg = tmp_src;
            }
            let mut lazy_env = if self.allow_lazy_chunks && attr_tree.len() >= 128 {
                Some(self.snapshot_lazy_env())
            } else {
                None
            };
            for (sym, node) in attr_tree {
                let slot = keys.binary_search(&sym).unwrap();
                kspans[slot] = node.span();
                let dst_r = vals_start + slot as u16;
                if let Some(ref mut env) = lazy_env
                    && let StaticNode::Leaf(expr_id, bspan) = node
                    && self.should_defer_attr_value(expr_id)
                {
                    self.emit_deferred_thunk(expr_id, dst_r, bspan, env);
                } else {
                    self.compile_static_node_lazy(node, dst_r)?;
                }
            }

            let len = keys.len() as u16;
            let keys_const = self.cur_mut().chunk.add_const(Constant::KeyList(keys));
            self.cur_mut().chunk.key_spans.push((keys_const, kspans));
            self.emit(
                Op::MakeStaticAttrSet {
                    dst,
                    keys_const,
                    vals_start,
                    len,
                },
                span,
            );
            self.cur_mut().next_reg = saved;
            return Ok(Some(()));
        }

        // Recursive static attrset (`rec { ... }` or legacy `let { ... }`):
        // 1. Evaluate plain inherits in ENCLOSING scope first!
        let mut plain_regs: Vec<(StringId, Reg, Span)> = Vec::with_capacity(plain_inherits.len());
        for (sym, kspan) in plain_inherits {
            let r = self.alloc_reg();
            self.compile_inherit_plain_var(sym, r, kspan)?;
            plain_regs.push((sym, r, kspan));
        }

        // 2. Push recursive scope and bind all keys (allocating placeholder thunks for non-pure bindings).
        let builtins_unshadowed = self.is_builtins_unshadowed()
            && !self.builtins_sym.is_some_and(|bsym| seen.contains(&bsym));
        self.cur_mut().push_scope();
        let mut all_entries: Vec<(StringId, Reg, Span)> = Vec::with_capacity(seen.len());

        for &(sym, r, kspan) in &plain_regs {
            self.cur_mut().bind_local(sym, r);
            all_entries.push((sym, r, kspan));
        }

        let mut from_slots = Vec::new();
        for (src_expr, keys) in from_inherits {
            let is_direct_builtins_src = builtins_unshadowed
                && matches!(
                    self.ast.expr(src_expr),
                    Expr::Ident(s) if s.slice(self.src) == "builtins"
                );
            let mut deferred = Vec::new();
            for (sym, kspan) in keys {
                if is_direct_builtins_src
                    && let Some(spec) = lookup_direct_builtin(self.interner.resolve(sym))
                {
                    let r = self.alloc_reg();
                    let gsym = self.global_builtin_sym(self.interner.resolve(sym));
                    self.emit(Op::LoadGlobal { dst: r, name: gsym }, kspan);
                    self.cur_mut().bind_local_builtin(sym, r, spec);
                    all_entries.push((sym, r, kspan));
                } else {
                    deferred.push((sym, kspan));
                }
            }
            if !deferred.is_empty() {
                let src_reg = self.alloc_reg();
                self.emit_alloc_thunk(src_reg, self.ast.span(src_expr));
                let mut key_regs = Vec::with_capacity(deferred.len());
                for (sym, kspan) in deferred {
                    let r = self.alloc_reg();
                    self.emit_alloc_thunk(r, kspan);
                    self.cur_mut().bind_local(sym, r);
                    all_entries.push((sym, r, kspan));
                    key_regs.push((sym, r, kspan));
                }
                from_slots.push((src_expr, src_reg, key_regs));
            }
        }

        let mut attr_slots = Vec::new();
        for (sym, node) in attr_tree {
            let r = self.alloc_reg();
            let kspan = node.span();
            match &node {
                StaticNode::Leaf(expr_id, _) if is_pure_literal(self.ast, *expr_id) => {
                    self.compile_expr(*expr_id, r)?;
                }
                _ => {
                    self.emit_alloc_thunk(r, span);
                }
            }
            self.cur_mut().bind_local(sym, r);
            all_entries.push((sym, r, kspan));
            attr_slots.push((r, node));
        }

        // 3. Initialize all placeholder thunks with full recursive scope visible!
        for (src_expr, src_reg, key_regs) in from_slots {
            let sspan = self.ast.span(src_expr);
            let (src_chunk, src_uvs) =
                self.compile_unit_with_upvalues(src_expr, None, None, sspan, |_| Ok(()))?;
            self.emit_init_thunk(src_reg, src_chunk, src_uvs, sspan);

            for (sym, r, kspan) in key_regs {
                self.emit(
                    Op::InitSelectThunk {
                        thunk: r,
                        set: src_reg,
                        key: sym,
                    },
                    kspan,
                );
            }
        }

        for (r, node) in attr_slots {
            match node {
                StaticNode::Leaf(expr_id, _) if is_pure_literal(self.ast, expr_id) => {}
                StaticNode::Leaf(expr_id, bspan) => {
                    let (chunk, uvs) =
                        self.compile_unit_with_upvalues(expr_id, None, None, bspan, |_| Ok(()))?;
                    self.emit_init_thunk(r, chunk, uvs, bspan);
                }
                StaticNode::SubBindings {
                    is_rec: sub_rec,
                    bindings: sub_bindings,
                    span: bspan,
                } => {
                    let (chunk, uvs) =
                        self.compile_sub_attrset_thunk(sub_rec, &sub_bindings, bspan)?;
                    self.emit_init_thunk(r, chunk, uvs, bspan);
                }
            }
        }

        self.cur_mut().pop_scope();

        // 4. Construct final attrset (or select `.body` for legacy `let { body = ...; }`).
        all_entries.sort_by_key(|&(k, _, _)| k);
        if is_legacy_let {
            let body_sym = self.interner.intern("body");
            if let Some(&(_, body_reg, _)) = all_entries.iter().find(|&&(k, _, _)| k == body_sym) {
                self.emit(Op::Move { dst, src: body_reg }, span);
                self.cur_mut().next_reg = saved;
                return Ok(Some(()));
            } else {
                return Err(CompileError {
                    message: "legacy 'let { ... }' expression is missing 'body' attribute".into(),
                    span,
                });
            }
        }

        let keys: Vec<StringId> = all_entries.iter().map(|&(k, _, _)| k).collect();
        let kspans: Vec<Span> = all_entries.iter().map(|&(_, _, s)| s).collect();
        let vals_start = self.alloc_regs(all_entries.len() as u16);
        for (i, &(_, vreg, _)) in all_entries.iter().enumerate() {
            self.emit(
                Op::Move {
                    dst: vals_start + i as u16,
                    src: vreg,
                },
                span,
            );
        }
        let keys_const = self.cur_mut().chunk.add_const(Constant::KeyList(keys));
        self.cur_mut().chunk.key_spans.push((keys_const, kspans));
        self.emit(
            Op::MakeStaticAttrSet {
                dst,
                keys_const,
                vals_start,
                len: all_entries.len() as u16,
            },
            span,
        );
        self.cur_mut().next_reg = saved;
        Ok(Some(()))
    }

    fn compile_dynamic_attrset(
        &mut self,
        is_rec: bool,
        is_legacy_let: bool,
        bindings: &[Binding],
        dst: Reg,
        span: Span,
    ) -> Result<(), CompileError> {
        let saved = self.cur().next_reg;

        // If `rec`, collect static top-level keys that are visible inside `rec`!
        // Note: dynamic keys in `rec` are NOT bound as lexical variables in Nix.
        let mut rec_static_regs: FxHashMap<StringId, Reg> = FxHashMap::default();
        let mut plain_inherits_regs: Vec<(StringId, Reg, Span)> = Vec::new();

        if is_rec {
            // Plain inherits resolve in enclosing scope
            for &b in bindings {
                if let Binding::Inherit {
                    from: None, attrs, ..
                } = b
                {
                    for &seg in self.ast.attr_segments(attrs) {
                        if let Some(sym) = self.try_static_attr(seg) {
                            let r = self.alloc_reg();
                            self.compile_inherit_plain_var(sym, r, seg.span())?;
                            plain_inherits_regs.push((sym, r, seg.span()));
                        }
                    }
                }
            }
            self.cur_mut().push_scope();
            for &(sym, r, _) in &plain_inherits_regs {
                self.cur_mut().bind_local(sym, r);
                rec_static_regs.insert(sym, r);
            }
            // Pre-allocate placeholder thunks for single-segment static bindings in `rec`
            for &b in bindings {
                match b {
                    Binding::Attr { path, .. } => {
                        let segs = self.ast.attr_segments(path);
                        if segs.len() == 1
                            && let Some(sym) = self.try_static_attr(segs[0])
                        {
                            rec_static_regs.entry(sym).or_insert_with(|| {
                                let r = self.alloc_reg();
                                self.emit(Op::AllocThunk { dst: r }, segs[0].span());
                                self.cur_mut().bind_local(sym, r);
                                r
                            });
                        }
                    }
                    Binding::Inherit {
                        from: Some(_),
                        attrs,
                        ..
                    } => {
                        for &seg in self.ast.attr_segments(attrs) {
                            if let Some(sym) = self.try_static_attr(seg)
                                && !rec_static_regs.contains_key(&sym)
                            {
                                let r = self.alloc_reg();
                                self.emit(Op::AllocThunk { dst: r }, seg.span());
                                self.cur_mut().bind_local(sym, r);
                                rec_static_regs.insert(sym, r);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Build register window & DynAttrPlan
        let mut plan: Vec<DynAttrEntry> = Vec::new();
        let mut window_regs: Vec<Reg> = Vec::new();
        let mut push_reg = |r: Reg| -> u16 {
            let off = window_regs.len() as u16;
            window_regs.push(r);
            off
        };

        let mut plain_idx = 0usize;
        for &b in bindings {
            match b {
                Binding::Inherit {
                    from: None, attrs, ..
                } => {
                    let segs = self.ast.attr_segments(attrs).to_vec();
                    for seg in segs {
                        let sym = self.try_static_attr(seg).ok_or(CompileError {
                            message: "dynamic attribute in 'inherit' without source".into(),
                            span: seg.span(),
                        })?;
                        let vreg = if is_rec {
                            let r = plain_inherits_regs[plain_idx].1;
                            plain_idx += 1;
                            r
                        } else {
                            let r = self.alloc_reg();
                            self.compile_inherit_plain_var(sym, r, seg.span())?;
                            r
                        };
                        let val_offset = push_reg(vreg);
                        plan.push(DynAttrEntry {
                            path: vec![AttrKeyStep::Static(sym)],
                            val_offset,
                            span: seg.span(),
                        });
                    }
                }
                Binding::Inherit {
                    from: Some(src_expr),
                    attrs,
                    ..
                } => {
                    let segs = self.ast.attr_segments(attrs).to_vec();
                    let src_reg = self.alloc_reg();
                    self.compile_lazy(src_expr, src_reg)?;
                    for seg in segs {
                        if let Some(sym) = self.try_static_attr(seg) {
                            let vreg = if is_rec {
                                let r = rec_static_regs[&sym];
                                self.emit(
                                    Op::InitSelectThunk {
                                        thunk: r,
                                        set: src_reg,
                                        key: sym,
                                    },
                                    seg.span(),
                                );
                                r
                            } else {
                                let r = self.alloc_reg();
                                self.emit(
                                    Op::MakeSelectThunk {
                                        dst: r,
                                        set: src_reg,
                                        key: sym,
                                    },
                                    seg.span(),
                                );
                                r
                            };
                            let val_offset = push_reg(vreg);
                            plan.push(DynAttrEntry {
                                path: vec![AttrKeyStep::Static(sym)],
                                val_offset,
                                span: seg.span(),
                            });
                        } else {
                            let kreg = self.alloc_reg();
                            self.compile_attr_segment_expr(seg, kreg)?;
                            let vreg = self.alloc_reg();
                            let sel_chunk = self.emit_select_dyn_upvalue_thunk(seg.span());
                            let tmp = self.cur().next_reg;
                            let uv_start = self.alloc_regs(2);
                            self.emit(
                                Op::Move {
                                    dst: uv_start,
                                    src: src_reg,
                                },
                                seg.span(),
                            );
                            self.emit(
                                Op::Move {
                                    dst: uv_start + 1,
                                    src: kreg,
                                },
                                seg.span(),
                            );
                            self.emit(
                                Op::MakeThunk {
                                    dst: vreg,
                                    chunk: sel_chunk,
                                    upvalues_start: uv_start,
                                    upvalues_len: 2,
                                },
                                seg.span(),
                            );
                            self.cur_mut().next_reg = tmp;
                            let k_off = push_reg(kreg);
                            let val_offset = push_reg(vreg);
                            plan.push(DynAttrEntry {
                                path: vec![AttrKeyStep::Dynamic(k_off)],
                                val_offset,
                                span: seg.span(),
                            });
                        }
                    }
                }
                Binding::Attr {
                    path,
                    value,
                    span: bspan,
                } => {
                    let segs = self.ast.attr_segments(path).to_vec();
                    let mut steps = Vec::with_capacity(segs.len());
                    for &seg in &segs {
                        if let Some(sym) = self.try_static_attr(seg) {
                            steps.push(AttrKeyStep::Static(sym));
                        } else {
                            let kreg = self.alloc_reg();
                            self.compile_attr_segment_expr(seg, kreg)?;
                            let k_off = push_reg(kreg);
                            steps.push(AttrKeyStep::Dynamic(k_off));
                        }
                    }
                    let vreg = if is_rec
                        && steps.len() == 1
                        && let AttrKeyStep::Static(sym) = steps[0]
                        && let Some(&r) = rec_static_regs.get(&sym)
                    {
                        let (chunk, uvs) =
                            self.compile_unit_with_upvalues(value, None, None, bspan, |_| Ok(()))?;
                        self.emit_init_thunk(r, chunk, uvs, bspan);
                        r
                    } else {
                        let r = self.alloc_reg();
                        self.compile_lazy(value, r)?;
                        r
                    };
                    let val_offset = push_reg(vreg);
                    plan.push(DynAttrEntry {
                        path: steps,
                        val_offset,
                        span: bspan,
                    });
                }
            }
        }

        if is_rec {
            self.cur_mut().pop_scope();
        }

        // Pack window_regs contiguously
        let regs_start = self.alloc_regs(window_regs.len() as u16);
        for (i, &r) in window_regs.iter().enumerate() {
            self.emit(
                Op::Move {
                    dst: regs_start + i as u16,
                    src: r,
                },
                span,
            );
        }
        let plan_const = self
            .cur_mut()
            .chunk
            .add_const(Constant::DynAttrPlan(Arc::from(plan)));
        self.emit(
            Op::MakeDynAttrSet {
                dst,
                plan_const,
                regs_start,
                regs_len: window_regs.len() as u16,
            },
            span,
        );

        if is_legacy_let {
            let body_sym = self.interner.intern("body");
            let ic_slot = self.cur_mut().alloc_ic_slot();
            self.emit(
                Op::AttrSelect {
                    dst,
                    set: dst,
                    key: body_sym,
                    ic_slot,
                },
                span,
            );
        }

        self.cur_mut().next_reg = saved;
        Ok(())
    }

    fn compile_inherit_plain_var(
        &mut self,
        sym: StringId,
        dst: Reg,
        span: Span,
    ) -> Result<(), CompileError> {
        match self.resolve_var(sym, span)? {
            VarResolution::Local(src) => {
                self.emit(Op::Move { dst, src }, span);
            }
            VarResolution::Upvalue(idx) => {
                self.emit(Op::LoadUpvalue { dst, idx }, span);
            }
            VarResolution::Global(g) => {
                self.emit(Op::LoadGlobal { dst, name: g }, span);
            }
            VarResolution::With(w) => {
                let chunk = self.emit_with_lookup_thunk(w, span);
                self.emit(
                    Op::MakeThunk {
                        dst,
                        chunk,
                        upvalues_start: 0,
                        upvalues_len: 0,
                    },
                    span,
                );
            }
        }
        Ok(())
    }

    fn compile_static_node_lazy(&mut self, node: StaticNode, dst: Reg) -> Result<(), CompileError> {
        match node {
            StaticNode::Leaf(expr_id, _) => self.compile_lazy(expr_id, dst),
            StaticNode::SubBindings {
                is_rec,
                bindings,
                span,
            } => {
                // If the nested attrset contains any dynamic key segments (e.g. `tests.${self.pname} = ...;`)
                // or is `rec`, evaluate it lazily inside a thunk so inspecting sibling attributes on the
                // outer set never forces nested dynamic keys!
                let needs_thunk = is_rec
                    || bindings.iter().any(|b| match b {
                        Binding::Attr { path, .. } => self
                            .ast
                            .attr_segments(*path)
                            .iter()
                            .any(|&seg| !self.is_static_attr_segment(seg)),
                        Binding::Inherit { attrs, .. } => self
                            .ast
                            .attr_segments(*attrs)
                            .iter()
                            .any(|&seg| !self.is_static_attr_segment(seg)),
                    });
                if needs_thunk {
                    let (chunk, uvs) = self.compile_sub_attrset_thunk(is_rec, &bindings, span)?;
                    self.emit_make_thunk(dst, chunk, uvs, span);
                    Ok(())
                } else {
                    self.compile_attrset_slice(is_rec, false, &bindings, dst, span)
                }
            }
        }
    }

    fn compile_sub_attrset_thunk(
        &mut self,
        is_rec: bool,
        bindings: &[Binding],
        span: Span,
    ) -> Result<(ChunkId, Vec<UpvalueSource>), CompileError> {
        let (local_idx, chunk_id) = self.reserve_chunk_slot(span);
        self.push_fn_state(chunk_id, None, None, span);

        let dst = self.alloc_reg();
        self.compile_attrset_slice(is_rec, false, bindings, dst, span)?;
        self.emit(Op::Return { src: dst }, span);

        let uvs = self.finish_fn_state(local_idx);
        Ok((chunk_id, uvs))
    }

    fn insert_static_binding(
        &self,
        map: &mut BTreeMap<StringId, StaticNode>,
        first: StringId,
        path: Range,
        value: ExprId,
        span: Span,
    ) -> Result<bool, CompileError> {
        if path.len == 1 {
            match map.get_mut(&first) {
                None => {
                    map.insert(first, StaticNode::Leaf(value, span));
                    Ok(true)
                }
                Some(StaticNode::SubBindings { bindings, .. }) => {
                    if let Expr::AttrSet {
                        is_legacy_let: false,
                        bindings: new_range,
                        ..
                    } = self.ast.expr(value)
                    {
                        bindings.extend_from_slice(self.ast.bindings(new_range));
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                }
                Some(StaticNode::Leaf(prev_expr, prev_span)) => {
                    if let (
                        Expr::AttrSet {
                            is_rec: r1,
                            is_legacy_let: false,
                            bindings: b1,
                        },
                        Expr::AttrSet {
                            is_legacy_let: false,
                            bindings: b2,
                            ..
                        },
                    ) = (self.ast.expr(*prev_expr), self.ast.expr(value))
                    {
                        let mut merged = self.ast.bindings(b1).to_vec();
                        merged.extend_from_slice(self.ast.bindings(b2));
                        let pspan = *prev_span;
                        map.insert(
                            first,
                            StaticNode::SubBindings {
                                is_rec: r1,
                                bindings: merged,
                                span: pspan,
                            },
                        );
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                }
            }
        } else {
            let sub_binding = Binding::Attr {
                path: Range {
                    start: path.start + 1,
                    len: path.len - 1,
                },
                value,
                span,
            };
            match map.get_mut(&first) {
                None => {
                    map.insert(
                        first,
                        StaticNode::SubBindings {
                            is_rec: false,
                            bindings: vec![sub_binding],
                            span,
                        },
                    );
                    Ok(true)
                }
                Some(StaticNode::SubBindings { bindings, .. }) => {
                    bindings.push(sub_binding);
                    Ok(true)
                }
                Some(StaticNode::Leaf(prev_expr, prev_span)) => {
                    if let Expr::AttrSet {
                        is_rec: r1,
                        is_legacy_let: false,
                        bindings: b1,
                    } = self.ast.expr(*prev_expr)
                    {
                        let mut merged = self.ast.bindings(b1).to_vec();
                        merged.push(sub_binding);
                        let pspan = *prev_span;
                        map.insert(
                            first,
                            StaticNode::SubBindings {
                                is_rec: r1,
                                bindings: merged,
                                span: pspan,
                            },
                        );
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                }
            }
        }
    }

    fn emit_synthetic_chunk(
        &mut self,
        num_regs: u16,
        num_upvalues: u16,
        num_ic_slots: u16,
        ops: &[Op],
        span: Span,
    ) -> ChunkId {
        let local_idx = self.chunks.len();
        let chunk_id = if local_idx == 0 {
            self.root_override_chunk_id.unwrap_or(self.base_chunk_id)
        } else if self.root_override_chunk_id.is_some() {
            self.base_chunk_id + ((local_idx - 1) as ChunkId)
        } else {
            self.base_chunk_id + (local_idx as ChunkId)
        };
        let mut chunk = Chunk::new(chunk_id, self.source_id, span);
        chunk.num_regs = num_regs;
        chunk.num_upvalues = num_upvalues;
        chunk.num_ic_slots = num_ic_slots;
        if let Some(ref mut flat) = self.flat {
            let start = flat.code_pool.len() as u32;
            flat.code_pool.extend_from_slice(ops);
            flat.span_pool
                .resize(flat.span_pool.len() + ops.len(), span);
            let end = flat.code_pool.len() as u32;
            flat.ranges.push((start, end));
        } else {
            chunk.code.extend_from_slice(ops);
            chunk.spans.resize(ops.len(), span);
        }
        self.chunks.push(chunk);
        chunk_id
    }

    #[inline]
    fn should_defer_attr_value(&self, expr_id: ExprId) -> bool {
        if is_pure_record_literal(self.ast, expr_id) {
            return false;
        }
        !matches!(self.ast.expr(expr_id), Expr::Ident(_))
    }

    fn encode_lazy_capture(&mut self, plan: &[CaptureSource]) -> LazyEnvCapture {
        match plan {
            [] => LazyEnvCapture::Empty,
            [c0] => {
                if let Some(e0) = encode_cap12(*c0) {
                    LazyEnvCapture::Inline12 {
                        cap0: e0,
                        cap1: 0xFFFF,
                    }
                } else {
                    let pc = self
                        .cur_mut()
                        .chunk
                        .add_const(Constant::CapturePlan(plan.to_vec()));
                    LazyEnvCapture::Plan(pc)
                }
            }
            [c0, c1] => {
                if let (Some(e0), Some(e1)) = (encode_cap12(*c0), encode_cap12(*c1)) {
                    LazyEnvCapture::Inline12 { cap0: e0, cap1: e1 }
                } else {
                    let pc = self
                        .cur_mut()
                        .chunk
                        .add_const(Constant::CapturePlan(plan.to_vec()));
                    LazyEnvCapture::Plan(pc)
                }
            }
            _ => {
                let pc = self
                    .cur_mut()
                    .chunk
                    .add_const(Constant::CapturePlan(plan.to_vec()));
                LazyEnvCapture::Plan(pc)
            }
        }
    }

    /// Snapshot all lexically visible variables in the current function scope ONCE for a giant
    /// static non-`rec` attrset (`>= 128` bindings), allowing every non-literal attribute to be
    /// deferred into an on-demand thunk with minimal (usually 0–2 inline!) upvalue captures!
    fn snapshot_lazy_env(&mut self) -> LazyEnvSnapshot {
        let top = self.fns.len() - 1;
        let has_with = self.fns[top].with_depth > 0;
        let mut seen: FxHashSet<StringId> = FxHashSet::default();
        let mut names: Vec<StringId> = Vec::new();
        for f in self.fns.iter().rev() {
            for lb in f.locals.iter().rev() {
                if seen.insert(lb.name) {
                    names.push(lb.name);
                }
            }
        }
        for &sym in self.root_prebound_upvalues.keys() {
            if seen.insert(sym) {
                names.push(sym);
            }
        }
        let mut plan: Vec<CaptureSource> = Vec::with_capacity(names.len());
        for &sym in &names {
            if let Some(reg) = self.fns[top].lookup_local(sym) {
                plan.push(CaptureSource::Local(reg));
            } else if let Some(uv) = self.resolve_upvalue(top, sym) {
                plan.push(CaptureSource::Upvalue(uv));
            } else {
                unreachable!("snapshot_lazy_env variable must resolve lexically");
            }
        }
        let name_strs: Vec<String> = if names.len() > 2 && names.len() <= 64 {
            names
                .iter()
                .map(|&s| self.interner.resolve(s).to_owned())
                .collect()
        } else {
            Vec::new()
        };
        let all_capture = if names.len() <= 2 || names.len() > 64 {
            self.encode_lazy_capture(&plan)
        } else {
            LazyEnvCapture::Empty
        };
        let all_env_names: Arc<[StringId]> = Arc::from(names.as_slice());
        let empty_names: Arc<[StringId]> = Arc::from(&[][..]);
        LazyEnvSnapshot {
            names,
            name_strs,
            plan,
            all_env_names,
            empty_names,
            has_with,
            all_capture,
            subset_cache: FxHashMap::default(),
        }
    }

    /// Emit a deferred thunk slot for `expr_id` without compiling its AST subtree yet.
    fn emit_deferred_thunk(
        &mut self,
        expr_id: ExprId,
        dst: Reg,
        span: Span,
        env: &mut LazyEnvSnapshot,
    ) {
        let (env_names, capture) = if env.names.len() <= 2 || env.names.len() > 64 {
            (Arc::clone(&env.all_env_names), env.all_capture)
        } else {
            let mut mask = 0u64;
            let all_bits = if env.names.len() == 64 {
                u64::MAX
            } else {
                (1u64 << env.names.len()) - 1
            };
            collect_mentioned_env_mask(
                self.ast,
                self.src,
                expr_id,
                &env.name_strs,
                all_bits,
                &mut mask,
            );
            if mask == 0 {
                (Arc::clone(&env.empty_names), LazyEnvCapture::Empty)
            } else if let Some((cached_names, cached_cap)) = env.subset_cache.get(&mask) {
                (Arc::clone(cached_names), *cached_cap)
            } else {
                let mut sub_names = Vec::with_capacity(mask.count_ones() as usize);
                let mut sub_plan = Vec::with_capacity(mask.count_ones() as usize);
                let mut m = mask;
                while m != 0 {
                    let idx = m.trailing_zeros() as usize;
                    sub_names.push(env.names[idx]);
                    sub_plan.push(env.plan[idx]);
                    m &= m - 1;
                }
                let arc_names: Arc<[StringId]> = Arc::from(sub_names);
                let cap = self.encode_lazy_capture(&sub_plan);
                env.subset_cache.insert(mask, (Arc::clone(&arc_names), cap));
                (arc_names, cap)
            }
        };
        let lazy_source_span = match self.ast.expr(expr_id) {
            Expr::LazySource(sp) => Some(sp),
            _ => None,
        };
        let (_local_idx, chunk_id) = self.reserve_chunk_slot(span);
        self.deferred.push(DeferredChunkDesc {
            chunk_id,
            source_id: self.source_id,
            expr_id,
            span,
            lazy_source_span,
            env_names,
            has_with: env.has_with,
        });
        match capture {
            LazyEnvCapture::Empty => {
                self.emit(
                    Op::MakeThunk {
                        dst,
                        chunk: chunk_id,
                        upvalues_start: 0,
                        upvalues_len: 0,
                    },
                    span,
                );
            }
            LazyEnvCapture::Inline12 { cap0, cap1 } => {
                self.emit(
                    Op::MakeThunk12 {
                        dst,
                        chunk: chunk_id,
                        cap0,
                        cap1,
                    },
                    span,
                );
            }
            LazyEnvCapture::Plan(plan_const) => {
                self.emit(
                    Op::MakeThunkCaptures {
                        dst,
                        chunk: chunk_id,
                        plan_const,
                    },
                    span,
                );
            }
        }
    }

    /// Emit a tiny thunk chunk that selects `upvalue[0].${upvalue[1]}`.
    fn emit_select_dyn_upvalue_thunk(&mut self, span: Span) -> ChunkId {
        self.emit_synthetic_chunk(
            2,
            2,
            0,
            &[
                Op::LoadUpvalue { dst: 0, idx: 0 },
                Op::LoadUpvalue { dst: 1, idx: 1 },
                Op::AttrSelectDyn {
                    dst: 0,
                    set: 0,
                    key: 1,
                },
                Op::Return { src: 0 },
            ],
            span,
        )
    }

    /// Emit a tiny thunk chunk that resolves `name` dynamically from the captured `with` stack.
    fn emit_with_lookup_thunk(&mut self, name: StringId, span: Span) -> ChunkId {
        self.emit_synthetic_chunk(
            1,
            0,
            0,
            &[Op::ResolveWith { dst: 0, name }, Op::Return { src: 0 }],
            span,
        )
    }

    #[inline]
    fn is_static_attr_segment(&self, seg: AttrSegment) -> bool {
        match seg {
            AttrSegment::Ident(_) => true,
            AttrSegment::String { parts, .. } => self
                .ast
                .string_parts(parts)
                .iter()
                .all(|p| matches!(p, StringPart::Literal(_))),
            AttrSegment::Dynamic { expr, .. } => match self.ast.expr(expr) {
                Expr::String(parts) => self
                    .ast
                    .string_parts(parts)
                    .iter()
                    .all(|p| matches!(p, StringPart::Literal(_))),
                _ => false,
            },
        }
    }

    fn try_static_attr(&self, seg: AttrSegment) -> Option<StringId> {
        match seg {
            AttrSegment::Ident(span) => Some(self.interner.intern(span.slice(self.src))),
            AttrSegment::String { parts, .. } => self.try_const_string(parts),
            AttrSegment::Dynamic { expr, .. } => match self.ast.expr(expr) {
                Expr::String(parts) => self.try_const_string(parts),
                _ => None,
            },
        }
    }

    fn try_const_string(&self, parts: Range) -> Option<StringId> {
        let slice = self.ast.string_parts(parts);
        if slice.iter().all(|p| matches!(p, StringPart::Literal(_))) {
            let mut s = String::new();
            for p in slice {
                if let StringPart::Literal(sid) = *p {
                    s.push_str(self.ast.str(sid));
                }
            }
            Some(self.interner.intern(&s))
        } else {
            None
        }
    }

    /// Classify a formal parameter default expression that can be materialized
    /// directly inside `Op::MatchFormals` with zero thunk allocation.
    fn try_inline_formal_default(&self, expr: ExprId) -> Option<FormalDefault> {
        match self.ast.expr(expr) {
            Expr::Int(n) => i32::try_from(n).ok().map(FormalDefault::Int),
            Expr::String(parts) => self.try_const_string(parts).map(FormalDefault::String),
            Expr::List(r) if r.len == 0 => Some(FormalDefault::EmptyList),
            Expr::AttrSet {
                is_legacy_let: false,
                bindings,
                ..
            } if bindings.len == 0 => Some(FormalDefault::EmptyAttrSet),
            Expr::Ident(id_span) if self.extra_globals.is_empty() => {
                let name = id_span.slice(self.src);
                let candidate = match name {
                    "null" => FormalDefault::Null,
                    "true" => FormalDefault::Bool(true),
                    "false" => FormalDefault::Bool(false),
                    _ => return None,
                };
                if let Some(sym) = self.interner.get(name)
                    && self.fns.iter().any(|f| f.lookup_local(sym).is_some())
                {
                    return None;
                }
                Some(candidate)
            }
            _ => None,
        }
    }

    fn compile_attr_segment_expr(
        &mut self,
        seg: AttrSegment,
        dst: Reg,
    ) -> Result<(), CompileError> {
        match seg {
            AttrSegment::Ident(span) => {
                let sym = self.interner.intern(span.slice(self.src));
                let idx = self.cur_mut().chunk.add_const(Constant::String(sym));
                self.emit(Op::LoadConst { dst, idx }, span);
                Ok(())
            }
            AttrSegment::String { parts, span } => self.compile_string(parts, dst, span),
            AttrSegment::Dynamic { expr, .. } => self.compile_expr(expr, dst),
        }
    }
}

enum StaticNode {
    Leaf(ExprId, Span),
    SubBindings {
        is_rec: bool,
        bindings: Vec<Binding>,
        span: Span,
    },
}

impl StaticNode {
    #[inline]
    fn span(&self) -> Span {
        match *self {
            Self::Leaf(_, sp) | Self::SubBindings { span: sp, .. } => sp,
        }
    }
}

/// Conservative AST check: returns `true` if `expr` (or any nested subexpression) mentions
/// any identifier in `names` (ignoring inner shadowing so it can never return a false negative).
fn expr_mentions_any_ident(ast: &Ast, src: &str, id: ExprId, names: &FxHashSet<&str>) -> bool {
    match ast.expr(id) {
        Expr::Int(_) | Expr::Float(_) | Expr::SearchPath(_) | Expr::Uri(_) => false,
        Expr::Ident(sp) => names.contains(sp.slice(src)),
        Expr::String(parts) | Expr::Path { parts, .. } => ast.string_parts(parts).iter().any(
            |p| matches!(*p, StringPart::Interp(e) if expr_mentions_any_ident(ast, src, e, names)),
        ),
        Expr::List(items) => ast
            .expr_list(items)
            .iter()
            .any(|&e| expr_mentions_any_ident(ast, src, e, names)),
        Expr::Unary { operand, .. } => expr_mentions_any_ident(ast, src, operand, names),
        Expr::Binary { lhs, rhs, .. } => {
            expr_mentions_any_ident(ast, src, lhs, names)
                || expr_mentions_any_ident(ast, src, rhs, names)
        }
        Expr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_mentions_any_ident(ast, src, cond, names)
                || expr_mentions_any_ident(ast, src, then_branch, names)
                || expr_mentions_any_ident(ast, src, else_branch, names)
        }
        Expr::Assert { cond, body } | Expr::With { env: cond, body } => {
            expr_mentions_any_ident(ast, src, cond, names)
                || expr_mentions_any_ident(ast, src, body, names)
        }
        Expr::Apply { func, arg } => {
            expr_mentions_any_ident(ast, src, func, names)
                || expr_mentions_any_ident(ast, src, arg, names)
        }
        Expr::Select {
            target,
            path,
            default,
        } => {
            expr_mentions_any_ident(ast, src, target, names)
                || segments_mention_any_ident(ast, src, path, names)
                || default.is_some_and(|d| expr_mentions_any_ident(ast, src, d, names))
        }
        Expr::HasAttr { target, path } => {
            expr_mentions_any_ident(ast, src, target, names)
                || segments_mention_any_ident(ast, src, path, names)
        }
        Expr::Lambda { param, body } => {
            if let Param::Pattern { formals, .. } = param
                && ast.formal_params(formals).iter().any(|fp| {
                    fp.default
                        .is_some_and(|d| expr_mentions_any_ident(ast, src, d, names))
                })
            {
                return true;
            }
            expr_mentions_any_ident(ast, src, body, names)
        }
        Expr::LetIn { bindings, body } => {
            bindings_mention_any_ident(ast, src, bindings, names)
                || expr_mentions_any_ident(ast, src, body, names)
        }
        Expr::AttrSet { bindings, .. } => bindings_mention_any_ident(ast, src, bindings, names),
        Expr::LazySource(_) => true,
    }
}

fn bindings_mention_any_ident(
    ast: &Ast,
    src: &str,
    bindings: Range,
    names: &FxHashSet<&str>,
) -> bool {
    ast.bindings(bindings).iter().any(|b| match *b {
        Binding::Attr { path, value, .. } => {
            segments_mention_any_ident(ast, src, path, names)
                || expr_mentions_any_ident(ast, src, value, names)
        }
        Binding::Inherit { from, attrs, .. } => match from {
            Some(e) => {
                expr_mentions_any_ident(ast, src, e, names)
                    || segments_mention_any_ident(ast, src, attrs, names)
            }
            None => ast.attr_segments(attrs).iter().any(|seg| match *seg {
                AttrSegment::Ident(sp) => names.contains(sp.slice(src)),
                AttrSegment::String { parts, .. } => ast.string_parts(parts).iter().any(|p| {
                    matches!(*p, StringPart::Interp(e) if expr_mentions_any_ident(ast, src, e, names))
                }),
                AttrSegment::Dynamic { expr, .. } => expr_mentions_any_ident(ast, src, expr, names),
            }),
        },
    })
}

fn segments_mention_any_ident(ast: &Ast, src: &str, path: Range, names: &FxHashSet<&str>) -> bool {
    ast.attr_segments(path).iter().any(|seg| match *seg {
        AttrSegment::Ident(_) => false,
        AttrSegment::String { parts, .. } => ast.string_parts(parts).iter().any(
            |p| matches!(*p, StringPart::Interp(e) if expr_mentions_any_ident(ast, src, e, names)),
        ),
        AttrSegment::Dynamic { expr, .. } => expr_mentions_any_ident(ast, src, expr, names),
    })
}

/// Conservative AST bitmask collector: sets bit `i` in `mask` whenever `id` mentions `name_strs[i]`.
/// Stops early once `*mask == all_bits`. Used by `emit_deferred_thunk` so giant attrsets like
/// `all-packages.nix` capture only the 0–2 lexical locals an entry actually uses instead of all 10+.
fn collect_mentioned_env_mask(
    ast: &Ast,
    src: &str,
    id: ExprId,
    name_strs: &[String],
    all_bits: u64,
    mask: &mut u64,
) {
    if *mask == all_bits {
        return;
    }
    match ast.expr(id) {
        Expr::Int(_) | Expr::Float(_) | Expr::SearchPath(_) | Expr::Uri(_) => {}
        Expr::Ident(sp) => {
            let s = sp.slice(src);
            if let Some(idx) = name_strs.iter().position(|n| n == s) {
                *mask |= 1u64 << idx;
            }
        }
        Expr::String(parts) | Expr::Path { parts, .. } => {
            for &p in ast.string_parts(parts) {
                if let StringPart::Interp(e) = p {
                    collect_mentioned_env_mask(ast, src, e, name_strs, all_bits, mask);
                    if *mask == all_bits {
                        return;
                    }
                }
            }
        }
        Expr::List(items) => {
            for &e in ast.expr_list(items) {
                collect_mentioned_env_mask(ast, src, e, name_strs, all_bits, mask);
                if *mask == all_bits {
                    return;
                }
            }
        }
        Expr::Unary { operand, .. } => {
            collect_mentioned_env_mask(ast, src, operand, name_strs, all_bits, mask);
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_mentioned_env_mask(ast, src, lhs, name_strs, all_bits, mask);
            collect_mentioned_env_mask(ast, src, rhs, name_strs, all_bits, mask);
        }
        Expr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            collect_mentioned_env_mask(ast, src, cond, name_strs, all_bits, mask);
            collect_mentioned_env_mask(ast, src, then_branch, name_strs, all_bits, mask);
            collect_mentioned_env_mask(ast, src, else_branch, name_strs, all_bits, mask);
        }
        Expr::Assert { cond, body } | Expr::With { env: cond, body } => {
            collect_mentioned_env_mask(ast, src, cond, name_strs, all_bits, mask);
            collect_mentioned_env_mask(ast, src, body, name_strs, all_bits, mask);
        }
        Expr::Apply { func, arg } => {
            collect_mentioned_env_mask(ast, src, func, name_strs, all_bits, mask);
            collect_mentioned_env_mask(ast, src, arg, name_strs, all_bits, mask);
        }
        Expr::Select {
            target,
            path,
            default,
        } => {
            collect_mentioned_env_mask(ast, src, target, name_strs, all_bits, mask);
            collect_segments_env_mask(ast, src, path, name_strs, all_bits, mask);
            if let Some(d) = default {
                collect_mentioned_env_mask(ast, src, d, name_strs, all_bits, mask);
            }
        }
        Expr::HasAttr { target, path } => {
            collect_mentioned_env_mask(ast, src, target, name_strs, all_bits, mask);
            collect_segments_env_mask(ast, src, path, name_strs, all_bits, mask);
        }
        Expr::Lambda { param, body } => {
            if let Param::Pattern { formals, .. } = param {
                for fp in ast.formal_params(formals) {
                    if let Some(d) = fp.default {
                        collect_mentioned_env_mask(ast, src, d, name_strs, all_bits, mask);
                        if *mask == all_bits {
                            return;
                        }
                    }
                }
            }
            collect_mentioned_env_mask(ast, src, body, name_strs, all_bits, mask);
        }
        Expr::LetIn { bindings, body } => {
            collect_bindings_env_mask(ast, src, bindings, name_strs, all_bits, mask);
            collect_mentioned_env_mask(ast, src, body, name_strs, all_bits, mask);
        }
        Expr::AttrSet { bindings, .. } => {
            collect_bindings_env_mask(ast, src, bindings, name_strs, all_bits, mask);
        }
        Expr::LazySource(_) => {
            *mask = all_bits;
        }
    }
}

fn collect_bindings_env_mask(
    ast: &Ast,
    src: &str,
    bindings: Range,
    name_strs: &[String],
    all_bits: u64,
    mask: &mut u64,
) {
    for b in ast.bindings(bindings) {
        if *mask == all_bits {
            return;
        }
        match *b {
            Binding::Attr { path, value, .. } => {
                collect_segments_env_mask(ast, src, path, name_strs, all_bits, mask);
                collect_mentioned_env_mask(ast, src, value, name_strs, all_bits, mask);
            }
            Binding::Inherit { from, attrs, .. } => match from {
                Some(e) => {
                    collect_mentioned_env_mask(ast, src, e, name_strs, all_bits, mask);
                    collect_segments_env_mask(ast, src, attrs, name_strs, all_bits, mask);
                }
                None => {
                    for seg in ast.attr_segments(attrs) {
                        match *seg {
                            AttrSegment::Ident(sp) => {
                                let s = sp.slice(src);
                                if let Some(idx) = name_strs.iter().position(|n| n == s) {
                                    *mask |= 1u64 << idx;
                                }
                            }
                            AttrSegment::String { parts, .. } => {
                                let sparts = ast.string_parts(parts);
                                if sparts.len() == 1
                                    && let StringPart::Literal(sid) = sparts[0]
                                {
                                    let s = ast.str(sid);
                                    if let Some(idx) = name_strs.iter().position(|n| n == s) {
                                        *mask |= 1u64 << idx;
                                    }
                                } else {
                                    for &p in sparts {
                                        if let StringPart::Interp(e) = p {
                                            collect_mentioned_env_mask(
                                                ast, src, e, name_strs, all_bits, mask,
                                            );
                                        }
                                    }
                                }
                            }
                            AttrSegment::Dynamic { expr, .. } => {
                                collect_mentioned_env_mask(
                                    ast, src, expr, name_strs, all_bits, mask,
                                );
                            }
                        }
                    }
                }
            },
        }
    }
}

fn collect_segments_env_mask(
    ast: &Ast,
    src: &str,
    path: Range,
    name_strs: &[String],
    all_bits: u64,
    mask: &mut u64,
) {
    for seg in ast.attr_segments(path) {
        if *mask == all_bits {
            return;
        }
        match *seg {
            AttrSegment::Ident(_) => {}
            AttrSegment::String { parts, .. } => {
                for &p in ast.string_parts(parts) {
                    if let StringPart::Interp(e) = p {
                        collect_mentioned_env_mask(ast, src, e, name_strs, all_bits, mask);
                    }
                }
            }
            AttrSegment::Dynamic { expr, .. } => {
                collect_mentioned_env_mask(ast, src, expr, name_strs, all_bits, mask);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jix_syntax::parse;

    #[test]
    fn compile_basic_expressions() {
        let interner = Interner::new();
        for src in [
            "1 + 2 * 3",
            "let x = 1; y = x + 2; in y",
            "rec { a = b + 1; b = 2; }",
            "with { a = 10; }; a + 5",
            "({ a, b ? a + 1, ... } @ args: b) { a = 5; }",
            r#""hello ${"world"}""#,
            "{ a.b = 1; a.c = 2; }",
        ] {
            let ast = parse(src).expect("parse ok");
            let prog = compile(&ast, src, &interner, 0, 0, &[]).expect("compile ok");
            assert!(!prog.chunks.is_empty());
        }
    }

    #[test]
    fn compile_detects_undefined_var() {
        let interner = Interner::new();
        let src = "x + 1";
        let ast = parse(src).unwrap();
        let err = compile(&ast, src, &interner, 0, 0, &[]).unwrap_err();
        assert!(err.message.contains("undefined variable 'x'"));
    }
}
