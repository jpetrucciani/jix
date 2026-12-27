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
use jix_syntax::{Ast, Span, parse, parse_lazy, parse_slice};
use jix_value::{
    AttrEntry, AttrKeyTable, AttrSetId, ClosureId, ContextElement, ListId, PathId, ThunkClaim,
    ThunkId, Value, ValueHeap, ValueTag,
};
use rayon::prelude::*;

use crate::builtins::{BuiltinId, DERIVATION_NIX, FETCHURL_NIX};
use crate::config::JixConfig;
use crate::daemon::{PendingDrv, PendingStorePath, PendingTextFile};
use crate::debug::DebugFrame;
use crate::error::{EvalError, RuntimeErrorKind, StackFrameInfo};
use crate::exec_builtin::resolve_search_entry;
use crate::format::{format_nix_value, value_to_json};
use crate::parallel::{
    ParContext, ParPublishEntry, ParSharedState, ParWorkMode, parallel_force_values,
};
use crate::profiler::EvalProfiler;
use crate::source::{SourceId, SourceMap, compute_ascii_line_starts, line_col_from_starts};

/// O(1) compile-time lookup table mapping raw `u16` builtin IDs to `BuiltinId`
/// (replaces the O(106) linear scan in `BuiltinId::from_u16` on every builtin call).
const BUILTIN_LUT: [Option<BuiltinId>; 256] = {
    let mut lut = [None; 256];
    let mut i = 0;
    while i < BuiltinId::ALL.len() {
        let b = BuiltinId::ALL[i];
        lut[b as usize] = Some(b);
        i += 1;
    }
    let mut j = 0;
    while j < BuiltinId::JIX_ALL.len() {
        let b = BuiltinId::JIX_ALL[j];
        lut[b as usize] = Some(b);
        j += 1;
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

/// Saved caller frame pushed onto `Vm::frames` for iterative (non-recursive) closure calls
/// and thunk forces inside `exec_loop`, eliminating Rust call-stack recursion and overflow.
struct SavedFrame {
    chunk_id: ChunkId,
    source_id: SourceId,
    pc: usize,
    base: usize,
    dst_reg: u16,
    frame_upvalues: FrameUpvalues,
    saved_with_base: usize,
    saved_with_len: usize,
    saved_with_cache: Option<ArenaSlice<Value>>,
    fused_tail_base: usize,
    /// Caller's active thunk (if the caller itself was evaluating a thunk).
    saved_thunk: Option<ThunkId>,
    /// True if this push was a closure `Call`/`Call2` (false for an inline thunk `Force`).
    is_call: bool,
    call_pc: usize,
}

/// Minimum `.nix` source size (bytes) worth caching in persistent L1.5 `redb` bytecode cache.
/// Tiny `< 2 KB` files parse + compile in `< 50 µs` across parallel workers — faster than a
/// `redb` B-tree lookup + decode — and skipping them prevents `eval.redb` bloat.
pub(crate) const L15_MIN_SOURCE_BYTES: usize = 2048;

/// Speculatively read, parsed, AND compiled immutable `/nix/store/` `.nix` file ready for O(1)
/// chunk relocation when `import_file` runs on the main thread.
pub(crate) struct PrecompiledFile {
    pub(crate) text: String,
    pub(crate) source_len: usize,
    pub(crate) line_starts: Option<Box<[u32]>>,
    pub(crate) ast: Option<Arc<Ast>>,
    pub(crate) flat: FlatCompiledChunks,
    pub(crate) code: Vec<Op>,
    pub(crate) spans: Vec<Span>,
}

#[inline]
pub(crate) fn relocate_precompiled_ops(code: &mut [Op], chunk_offset: ChunkId) {
    if chunk_offset == 0 {
        return;
    }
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
            | Op::MakeClosure12 { chunk, .. } => {
                *chunk += chunk_offset;
            }
            _ => {}
        }
    }
}

/// Precomputed fusion descriptor for a curried 2-arg outer lambda (`a: b: body`) whose
/// entire body allocates an inner closure and returns it, allowing `call_value2` /
/// `Op::Call2` / `Op::TailCall2` to skip the outer frame AND intermediate `Closure` alloc!
#[derive(Clone, Debug)]
pub(crate) struct Curried2Plan {
    pub(crate) inner_chunk: ChunkId,
    /// Capture sources for `inner_chunk`: bit 15 (`0x8000`) = outer closure upvalue `src & 0x7FFF`,
    /// otherwise `0` = outer param `arg1`.
    pub(crate) sources: Box<[u16]>,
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

/// Recognized pure `nixpkgs` `lib` inner-chunk idiom for zero-allocation fast-path execution
/// (detected once at chunk load time; O(1) lookup on `ChunkId`, 100% semantically identical
/// to upstream Nix — falls back cleanly to normal bytecode on any non-string arg or error).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ChunkIdiom {
    #[default]
    None,
    /// `pref: str: substring 0 (stringLength pref) str == pref`
    HasPrefix {
        pat_uv: u16,
        sl_uv: Option<u16>,
        ss_uv: Option<u16>,
    },
    /// `suffix: content: let lenContent = stringLength content; lenSuffix = stringLength suffix;
    ///  in lenContent >= lenSuffix && substring (lenContent - lenSuffix) lenContent content == suffix`
    HasSuffix {
        pat_uv: u16,
        sl_uv: Option<u16>,
        ss_uv: Option<u16>,
    },
    /// Modern nixpkgs `hasPrefix` inner lambda: `str: getGivenPrefix str == pref`
    HasPrefixPartial { getter_uv: u16, pat_uv: u16 },
    /// Modern nixpkgs `hasSuffix` inner lambda with hoisted `lenSuffix = stringLength suffix`
    HasSuffixPrecomputedLen {
        len_uv: u16,
        pat_uv: u16,
        sl_uv: Option<u16>,
        ss_uv: Option<u16>,
    },
    /// Modern nixpkgs `hasPrefix` outer 2-arg wrapper (`if isPath pref then throw ... else str: ...`)
    OuterHasPrefix {
        ss_uv: Option<u16>,
        sl_uv: Option<u16>,
    },
    /// Modern nixpkgs `hasSuffix` outer 2-arg wrapper (`if isPath suffix then throw ... else content: ...`)
    OuterHasSuffix {
        ss_uv: Option<u16>,
        sl_uv: Option<u16>,
    },
    /// `x: x` (`lib.trivial.id`)
    Identity,
    /// `x: y: x` (`lib.trivial.const`, inner chunk)
    Const { uv: u16 },
    /// `cond: elem: if cond then [ elem ] else []` (`lib.lists.optional`, inner chunk)
    Optional { cond_uv: u16 },
    /// `cond: s: if cond then s else ""` (`lib.strings.optionalString`, inner chunk)
    OptionalString { cond_uv: u16 },
    /// `cond: as: if cond then as else {}` (`lib.attrsets.optionalAttrs`, inner chunk)
    OptionalAttrs { cond_uv: u16 },
}

impl ChunkIdiom {
    #[inline]
    pub(crate) fn is_unary(self) -> bool {
        matches!(
            self,
            Self::HasPrefix { .. }
                | Self::HasSuffix { .. }
                | Self::HasPrefixPartial { .. }
                | Self::HasSuffixPrecomputedLen { .. }
                | Self::Identity
                | Self::Const { .. }
                | Self::Optional { .. }
                | Self::OptionalString { .. }
                | Self::OptionalAttrs { .. }
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdiomSubStart {
    Zero,
    Diff { pat_uv: u16, sl_uv: Option<u16> },
    DiffPreLen { len_uv: u16, sl_uv: Option<u16> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdiomSubLen {
    Pat { pat_uv: u16, sl_uv: Option<u16> },
    ArgLen { sl_uv: Option<u16> },
    PreLen { len_uv: u16 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IdiomSym {
    Unknown,
    Arg,
    Upval(u16),
    Zero,
    StrLenArg {
        sl_uv: Option<u16>,
    },
    StrLenUv {
        uv: u16,
        sl_uv: Option<u16>,
    },
    SubLen {
        pat_uv: u16,
        sl_uv: Option<u16>,
    },
    SubPreLen {
        len_uv: u16,
        sl_uv: Option<u16>,
    },
    GeLen {
        pat_uv: u16,
        sl_uv: Option<u16>,
    },
    GePreLen {
        len_uv: u16,
        sl_uv: Option<u16>,
    },
    Substr1 {
        ss_uv: Option<u16>,
        start: IdiomSubStart,
    },
    Substr2 {
        ss_uv: Option<u16>,
        start: IdiomSubStart,
        len: IdiomSubLen,
    },
    SubstrPrefix {
        pat_uv: u16,
        sl_uv: Option<u16>,
        ss_uv: Option<u16>,
    },
    SubstrSuffix {
        pat_uv: u16,
        sl_uv: Option<u16>,
        ss_uv: Option<u16>,
    },
    SubstrSuffixPreLen {
        len_uv: u16,
        sl_uv: Option<u16>,
        ss_uv: Option<u16>,
    },
    EqPrefix {
        pat_uv: u16,
        sl_uv: Option<u16>,
        ss_uv: Option<u16>,
    },
    EqSuffix {
        pat_uv: u16,
        sl_uv: Option<u16>,
        ss_uv: Option<u16>,
    },
    EqSuffixPreLen {
        len_uv: u16,
        pat_uv: u16,
        sl_uv: Option<u16>,
        ss_uv: Option<u16>,
    },
}

fn idiom_step_call(callee: IdiomSym, arg: IdiomSym) -> IdiomSym {
    match (callee, arg) {
        (IdiomSym::Upval(u), IdiomSym::Arg) => IdiomSym::StrLenArg { sl_uv: Some(u) },
        (IdiomSym::Upval(u), IdiomSym::Upval(p)) if p != u => IdiomSym::StrLenUv {
            uv: p,
            sl_uv: Some(u),
        },
        (IdiomSym::Upval(u), IdiomSym::Zero) => IdiomSym::Substr1 {
            ss_uv: Some(u),
            start: IdiomSubStart::Zero,
        },
        (IdiomSym::Upval(u), IdiomSym::SubLen { pat_uv, sl_uv }) if u != pat_uv => {
            IdiomSym::Substr1 {
                ss_uv: Some(u),
                start: IdiomSubStart::Diff { pat_uv, sl_uv },
            }
        }
        (IdiomSym::Upval(u), IdiomSym::SubPreLen { len_uv, sl_uv }) if u != len_uv => {
            IdiomSym::Substr1 {
                ss_uv: Some(u),
                start: IdiomSubStart::DiffPreLen { len_uv, sl_uv },
            }
        }
        (
            IdiomSym::Substr1 {
                ss_uv,
                start: IdiomSubStart::Zero,
            },
            IdiomSym::StrLenUv { uv, sl_uv },
        ) if ss_uv != Some(uv) => IdiomSym::Substr2 {
            ss_uv,
            start: IdiomSubStart::Zero,
            len: IdiomSubLen::Pat { pat_uv: uv, sl_uv },
        },
        (
            IdiomSym::Substr1 {
                ss_uv,
                start: IdiomSubStart::Diff { pat_uv, sl_uv },
            },
            IdiomSym::StrLenArg { sl_uv: sl2 },
        ) if sl_uv == sl2 => IdiomSym::Substr2 {
            ss_uv,
            start: IdiomSubStart::Diff { pat_uv, sl_uv },
            len: IdiomSubLen::ArgLen { sl_uv },
        },
        (
            IdiomSym::Substr1 {
                ss_uv,
                start: IdiomSubStart::Diff { pat_uv, sl_uv },
            },
            IdiomSym::StrLenUv { uv, sl_uv: sl2 },
        ) if uv == pat_uv && sl_uv == sl2 => IdiomSym::Substr2 {
            ss_uv,
            start: IdiomSubStart::Diff { pat_uv, sl_uv },
            len: IdiomSubLen::Pat { pat_uv, sl_uv },
        },
        (
            IdiomSym::Substr1 {
                ss_uv,
                start: IdiomSubStart::DiffPreLen { len_uv, sl_uv },
            },
            IdiomSym::StrLenArg { sl_uv: sl2 },
        ) if sl_uv == sl2 => IdiomSym::Substr2 {
            ss_uv,
            start: IdiomSubStart::DiffPreLen { len_uv, sl_uv },
            len: IdiomSubLen::ArgLen { sl_uv },
        },
        (
            IdiomSym::Substr1 {
                ss_uv,
                start: IdiomSubStart::DiffPreLen { len_uv, sl_uv },
            },
            IdiomSym::Upval(u),
        ) if u == len_uv => IdiomSym::Substr2 {
            ss_uv,
            start: IdiomSubStart::DiffPreLen { len_uv, sl_uv },
            len: IdiomSubLen::PreLen { len_uv },
        },
        (
            IdiomSym::Substr2 {
                ss_uv,
                start: IdiomSubStart::Zero,
                len: IdiomSubLen::Pat { pat_uv, sl_uv },
            },
            IdiomSym::Arg,
        ) => IdiomSym::SubstrPrefix {
            pat_uv,
            sl_uv,
            ss_uv,
        },
        (
            IdiomSym::Substr2 {
                ss_uv,
                start: IdiomSubStart::Diff { pat_uv, sl_uv },
                len: IdiomSubLen::ArgLen { .. } | IdiomSubLen::Pat { .. },
            },
            IdiomSym::Arg,
        ) => IdiomSym::SubstrSuffix {
            pat_uv,
            sl_uv,
            ss_uv,
        },
        (
            IdiomSym::Substr2 {
                ss_uv,
                start: IdiomSubStart::DiffPreLen { len_uv, sl_uv },
                len: IdiomSubLen::ArgLen { .. } | IdiomSubLen::PreLen { .. },
            },
            IdiomSym::Arg,
        ) => IdiomSym::SubstrSuffixPreLen {
            len_uv,
            sl_uv,
            ss_uv,
        },
        _ => IdiomSym::Unknown,
    }
}

fn eval_pure_thunk_idiom_sym(
    chunks: &[Chunk],
    code_pool: &[Op],
    chunk_code_range: &[(u32, u32)],
    thunk_cid: ChunkId,
    captured: &[IdiomSym],
) -> IdiomSym {
    let Some(ch) = chunks.get(thunk_cid as usize) else {
        return IdiomSym::Unknown;
    };
    if ch.param.is_some() || ch.num_regs > 16 {
        return IdiomSym::Unknown;
    }
    let &(cs, ce) = match chunk_code_range.get(thunk_cid as usize) {
        Some(r) => r,
        None => return IdiomSym::Unknown,
    };
    let code = &code_pool[cs as usize..ce as usize];
    if code.is_empty() || code.len() > 8 {
        return IdiomSym::Unknown;
    }
    let sl_id = BuiltinId::StringLength as u16;
    let mut regs = [IdiomSym::Unknown; 16];
    for &op in code {
        match op {
            Op::LoadUpvalue { dst, idx } => {
                regs[dst as usize] = captured
                    .get(idx as usize)
                    .copied()
                    .unwrap_or(IdiomSym::Unknown);
            }
            Op::Move { dst, src } | Op::Force { dst, src } => {
                regs[dst as usize] = regs[src as usize];
            }
            Op::CallBuiltin1 { dst, builtin, arg } if builtin == sl_id => {
                regs[dst as usize] = match regs[arg as usize] {
                    IdiomSym::Arg => IdiomSym::StrLenArg { sl_uv: None },
                    IdiomSym::Upval(u) => IdiomSym::StrLenUv { uv: u, sl_uv: None },
                    _ => IdiomSym::Unknown,
                };
            }
            Op::Call { dst, callee, arg } => {
                regs[dst as usize] = idiom_step_call(regs[callee as usize], regs[arg as usize]);
            }
            Op::TailCall { callee, arg } => {
                return idiom_step_call(regs[callee as usize], regs[arg as usize]);
            }
            Op::Return { src } => return regs[src as usize],
            _ => return IdiomSym::Unknown,
        }
    }
    IdiomSym::Unknown
}

/// Check whether a small thunk chunk evaluates `stringLength arg0` given its captured outer symbols.
/// Returns `Some(sl_uv)` (`None` for direct `CallBuiltin1(StringLength)`, `Some(u)` for captured `stringLength` upvalue).
fn match_strlen_arg_thunk(
    chunks: &[Chunk],
    code_pool: &[Op],
    chunk_code_range: &[(u32, u32)],
    thunk_cid: ChunkId,
    captured: &[IdiomSym],
) -> Option<Option<u16>> {
    match eval_pure_thunk_idiom_sym(chunks, code_pool, chunk_code_range, thunk_cid, captured) {
        IdiomSym::StrLenArg { sl_uv } => Some(sl_uv),
        _ => None,
    }
}

/// Check whether a small thunk chunk evaluates `substring 0 (stringLength arg0)` (modern nixpkgs `getGivenPrefix`).
/// Returns `Some((ss_uv, sl_uv))` in the outer chunk's upvalue coordinates.
fn match_prefix_getter_thunk(
    chunks: &[Chunk],
    code_pool: &[Op],
    chunk_code_range: &[(u32, u32)],
    thunk_cid: ChunkId,
    captured: &[IdiomSym],
) -> Option<(Option<u16>, Option<u16>)> {
    let ch = chunks.get(thunk_cid as usize)?;
    if ch.param.is_some() || ch.num_regs > 16 {
        return None;
    }
    let &(cs, ce) = chunk_code_range.get(thunk_cid as usize)?;
    let code = &code_pool[cs as usize..ce as usize];
    if code.len() < 3 || code.len() > 8 {
        return None;
    }
    let mut regs = [IdiomSym::Unknown; 16];
    let mut len_sym: Option<Option<u16>> = None;
    let mut len_reg: Option<u16> = None;
    let mut zero_reg: Option<u16> = None;
    for &op in code {
        match op {
            Op::LoadUpvalue { dst, idx } => {
                regs[dst as usize] = captured
                    .get(idx as usize)
                    .copied()
                    .unwrap_or(IdiomSym::Unknown);
            }
            Op::LoadInt { dst, val: 0 } => {
                regs[dst as usize] = IdiomSym::Zero;
                zero_reg = Some(dst);
            }
            Op::LoadConst { dst, idx } => {
                if matches!(ch.constants.get(idx as usize), Some(Constant::Int(0))) {
                    regs[dst as usize] = IdiomSym::Zero;
                    zero_reg = Some(dst);
                } else {
                    return None;
                }
            }
            Op::Move { dst, src } | Op::Force { dst, src } => {
                regs[dst as usize] = regs[src as usize];
            }
            Op::MakeThunk12 {
                dst,
                chunk: tc,
                cap0,
                cap1,
            } => {
                let cap_sym = |c: u16| -> IdiomSym {
                    if (c & 0x8000) != 0 {
                        captured
                            .get((c & 0x7FFF) as usize)
                            .copied()
                            .unwrap_or(IdiomSym::Unknown)
                    } else {
                        regs.get(c as usize).copied().unwrap_or(IdiomSym::Unknown)
                    }
                };
                let s0 = cap_sym(cap0);
                let sl = if cap1 == 0xFFFF {
                    match_strlen_arg_thunk(chunks, code_pool, chunk_code_range, tc, &[s0])?
                } else {
                    let s1 = cap_sym(cap1);
                    match_strlen_arg_thunk(chunks, code_pool, chunk_code_range, tc, &[s0, s1])?
                };
                len_sym = Some(sl);
                len_reg = Some(dst);
            }
            Op::CallBuiltin1 { dst, builtin, arg }
                if builtin == BuiltinId::StringLength as u16
                    && regs[arg as usize] == IdiomSym::Arg =>
            {
                len_sym = Some(None);
                len_reg = Some(dst);
            }
            Op::TailCall2 { callee, arg1, arg2 } => {
                if zero_reg == Some(arg1)
                    && len_reg == Some(arg2)
                    && let IdiomSym::Upval(ss_u) = regs[callee as usize]
                {
                    return Some((Some(ss_u), len_sym?));
                }
                return None;
            }
            Op::Call2 {
                dst,
                callee,
                arg1,
                arg2,
            } => {
                if zero_reg == Some(arg1)
                    && len_reg == Some(arg2)
                    && let IdiomSym::Upval(ss_u) = regs[callee as usize]
                {
                    regs[dst as usize] = IdiomSym::Substr1 {
                        ss_uv: Some(ss_u),
                        start: IdiomSubStart::Zero,
                    };
                } else {
                    return None;
                }
            }
            Op::Return { src } => {
                if let IdiomSym::Substr1 { ss_uv, .. } = regs[src as usize] {
                    return Some((ss_uv, len_sym?));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// Detect modern nixpkgs 23.05+ outer `hasPrefix`/`hasSuffix` wrappers:
/// `pref: let helper = ...; in if isPath pref then throw ... else (inner_lambda)`
fn detect_outer_has_prefix_or_suffix(
    chunks: &[Chunk],
    code_pool: &[Op],
    chunk_code_range: &[(u32, u32)],
    ch: &Chunk,
    code: &[Op],
    empty_str: StringId,
) -> ChunkIdiom {
    if code.len() < 6 {
        return ChunkIdiom::None;
    }
    let Op::AllocThunk { dst: t } = code[0] else {
        return ChunkIdiom::None;
    };
    let Op::JumpIfNotTag {
        src: 0,
        tag,
        offset,
    } = code[2]
    else {
        return ChunkIdiom::None;
    };
    if tag != ValueTag::Path as u8 {
        return ChunkIdiom::None;
    }
    let else_pc = 3isize + offset as isize;
    if else_pc < 3 || (else_pc as usize) + 2 != code.len() {
        return ChunkIdiom::None;
    }
    let else_pc = else_pc as usize;
    let Op::Return { src: ret_reg } = code[else_pc + 1] else {
        return ChunkIdiom::None;
    };
    let inner_cid = match code[else_pc] {
        Op::MakeClosure12 {
            dst,
            chunk,
            cap0,
            cap1,
        } if dst == ret_reg && cap0 == t && cap1 == 0 => chunk,
        Op::MakeClosureCaptures {
            dst,
            chunk,
            plan_const,
        } if dst == ret_reg => {
            if let Some(Constant::CapturePlan(plan)) = ch.constants.get(plan_const as usize)
                && plan.as_slice() == [CaptureSource::Local(t), CaptureSource::Local(0)]
            {
                chunk
            } else {
                return ChunkIdiom::None;
            }
        }
        _ => return ChunkIdiom::None,
    };

    // Extract helper thunk chunk & captured outer symbols from `code[1]`
    let mut helper_caps = [IdiomSym::Unknown; 4];
    let (helper_cid, helper_cap_len) = match code[1] {
        Op::InitThunk12 {
            thunk,
            chunk,
            cap0,
            cap1,
        } if thunk == t => {
            let map_cap = |c: u16| -> IdiomSym {
                if (c & 0x8000) != 0 {
                    IdiomSym::Upval(c & 0x7FFF)
                } else if c == 0 {
                    IdiomSym::Arg
                } else {
                    IdiomSym::Unknown
                }
            };
            helper_caps[0] = map_cap(cap0);
            if cap1 == 0xFFFF {
                (chunk, 1)
            } else {
                helper_caps[1] = map_cap(cap1);
                (chunk, 2)
            }
        }
        Op::InitThunk {
            thunk,
            chunk,
            upvalues_start: 0,
            upvalues_len: 1,
        } if thunk == t => {
            helper_caps[0] = IdiomSym::Arg;
            (chunk, 1)
        }
        Op::InitThunkCaptures {
            thunk,
            chunk,
            plan_const,
        } if thunk == t => {
            let Some(Constant::CapturePlan(plan)) = ch.constants.get(plan_const as usize) else {
                return ChunkIdiom::None;
            };
            if plan.is_empty() || plan.len() > helper_caps.len() {
                return ChunkIdiom::None;
            }
            for (i, &src) in plan.iter().enumerate() {
                helper_caps[i] = match src {
                    CaptureSource::Local(0) => IdiomSym::Arg,
                    CaptureSource::Upvalue(u) => IdiomSym::Upval(u),
                    CaptureSource::Local(_) => IdiomSym::Unknown,
                };
            }
            (chunk, plan.len())
        }
        _ => return ChunkIdiom::None,
    };

    let inner_idiom = detect_chunk_idiom(chunks, code_pool, chunk_code_range, inner_cid, empty_str);
    match inner_idiom {
        ChunkIdiom::HasPrefixPartial {
            getter_uv: 0,
            pat_uv: 1,
        } => {
            if let Some((ss_uv, sl_uv)) = match_prefix_getter_thunk(
                chunks,
                code_pool,
                chunk_code_range,
                helper_cid,
                &helper_caps[..helper_cap_len],
            ) {
                return ChunkIdiom::OuterHasPrefix { ss_uv, sl_uv };
            }
        }
        ChunkIdiom::HasSuffixPrecomputedLen {
            len_uv: 0,
            pat_uv: 1,
            sl_uv: None,
            ss_uv: None,
        } => {
            if let Some(outer_sl_uv) = match_strlen_arg_thunk(
                chunks,
                code_pool,
                chunk_code_range,
                helper_cid,
                &helper_caps[..helper_cap_len],
            ) {
                return ChunkIdiom::OuterHasSuffix {
                    ss_uv: None,
                    sl_uv: outer_sl_uv,
                };
            }
        }
        _ => {}
    }
    ChunkIdiom::None
}

fn detect_chunk_idiom(
    chunks: &[Chunk],
    code_pool: &[Op],
    chunk_code_range: &[(u32, u32)],
    chunk_id: ChunkId,
    empty_str: StringId,
) -> ChunkIdiom {
    let Some(ch) = chunks.get(chunk_id as usize) else {
        return ChunkIdiom::None;
    };
    if !matches!(ch.param, Some(jix_ir::ParamSpec::Simple(_))) || ch.num_regs > 32 {
        return ChunkIdiom::None;
    }
    let (cs, ce) = chunk_code_range[chunk_id as usize];
    let code = &code_pool[cs as usize..ce as usize];
    if code.is_empty() || code.len() > 36 {
        return ChunkIdiom::None;
    }

    // Ultra-hot tiny `nixpkgs/lib` combinators (1–7 ops):
    match code {
        // `x: x` (`lib.id`)
        [Op::Return { src: 0 }] => return ChunkIdiom::Identity,
        // `y: x` (`lib.const`)
        [Op::LoadUpvalue { dst, idx }, Op::Return { src }] if dst == src => {
            return ChunkIdiom::Const { uv: *idx };
        }
        // `elem: if cond then [ elem ] else []` (`lib.optional`)
        [
            Op::LoadUpvalue { dst: r_c, idx },
            Op::JumpIfFalse { cond, offset: 3 },
            Op::Move { dst: r_m, src: 0 },
            Op::MakeList {
                dst: r_l1,
                start,
                len: 1,
            },
            Op::Return { src: r_ret1 },
            Op::MakeList {
                dst: r_l0, len: 0, ..
            },
            Op::Return { src: r_ret0 },
        ] if cond == r_c && start == r_m && r_ret1 == r_l1 && r_ret0 == r_l0 => {
            return ChunkIdiom::Optional { cond_uv: *idx };
        }
        // `s: if cond then s else ""` (`lib.optionalString`)
        [
            Op::LoadUpvalue { dst: r_c, idx },
            Op::JumpIfFalse { cond, offset: 1 },
            Op::Return { src: 0 },
            Op::LoadConst {
                dst: r_e,
                idx: c_idx,
            },
            Op::Return { src: r_ret },
        ] if cond == r_c
            && r_ret == r_e
            && matches!(ch.constants.get(*c_idx as usize), Some(Constant::String(s)) if *s == empty_str) =>
        {
            return ChunkIdiom::OptionalString { cond_uv: *idx };
        }
        // `as: if cond then as else {}` (`lib.optionalAttrs`)
        [
            Op::LoadUpvalue { dst: r_c, idx },
            Op::JumpIfFalse { cond, offset: 1 },
            Op::Return { src: 0 },
            Op::MakeStaticAttrSet {
                dst: r_e, len: 0, ..
            },
            Op::Return { src: r_ret },
        ] if cond == r_c && r_ret == r_e => {
            return ChunkIdiom::OptionalAttrs { cond_uv: *idx };
        }
        _ => {}
    }

    if code.len() < 4 {
        return ChunkIdiom::None;
    }

    // Fast pattern A: modern nixpkgs `hasPrefix` inner lambda `str: getGivenPrefix str == pref` (5 ops)
    if let [
        Op::LoadUpvalue {
            dst: r_g,
            idx: getter_uv,
        },
        Op::Call {
            dst: r_res,
            callee: r_g2,
            arg: 0,
        },
        Op::LoadUpvalue {
            dst: r_p,
            idx: pat_uv,
        },
        Op::Eq {
            dst: r_eq,
            lhs,
            rhs,
        },
        Op::Return { src: r_ret },
    ] = code
        && r_g == r_g2
        && r_eq == r_ret
        && getter_uv != pat_uv
        && ((*lhs == *r_res && *rhs == *r_p) || (*lhs == *r_p && *rhs == *r_res))
    {
        return ChunkIdiom::HasPrefixPartial {
            getter_uv: *getter_uv,
            pat_uv: *pat_uv,
        };
    }

    // Fast pattern B: modern nixpkgs outer 2-arg `hasPrefix`/`hasSuffix` with `if isPath pref then throw ... else ...`
    if matches!(code[0], Op::AllocThunk { .. })
        && matches!(code.get(2), Some(Op::JumpIfNotTag { src: 0, .. }))
    {
        let outer = detect_outer_has_prefix_or_suffix(
            chunks,
            code_pool,
            chunk_code_range,
            ch,
            code,
            empty_str,
        );
        if outer != ChunkIdiom::None {
            return outer;
        }
    }

    let sl_id = BuiltinId::StringLength as u16;
    let ss_id = BuiltinId::Substring as u16;
    let mut regs = [IdiomSym::Unknown; 32];
    regs[0] = IdiomSym::Arg;

    #[derive(Clone, Copy)]
    struct SuffixGuard {
        false_pc: usize,
        pat_or_len_uv: u16,
        precomputed_len: bool,
        sl_uv: Option<u16>,
        join_info: Option<(u16, usize)>,
    }

    // Optional `&&` short-circuit guard for `hasSuffix`.
    let mut suffix_guard: Option<SuffixGuard> = None;

    let mut pc = 0usize;
    while pc < code.len() {
        if let Some(SuffixGuard {
            false_pc,
            pat_or_len_uv,
            precomputed_len,
            sl_uv,
            join_info,
        }) = suffix_guard
            && pc == false_pc
        {
            if let Some((join_reg, join_pc)) = join_info
                && join_pc == false_pc
            {
                match regs[join_reg as usize] {
                    IdiomSym::EqSuffix {
                        pat_uv: ep,
                        sl_uv: esl,
                        ss_uv,
                    } if !precomputed_len
                        && ep == pat_or_len_uv
                        && esl == sl_uv
                        && ss_uv != Some(ep)
                        && sl_uv != Some(ep)
                        && (ss_uv.is_none() || ss_uv != sl_uv) =>
                    {
                        return ChunkIdiom::HasSuffix {
                            pat_uv: ep,
                            sl_uv,
                            ss_uv,
                        };
                    }
                    IdiomSym::EqSuffixPreLen {
                        len_uv,
                        pat_uv,
                        sl_uv: esl,
                        ss_uv,
                    } if precomputed_len
                        && len_uv == pat_or_len_uv
                        && esl == sl_uv
                        && len_uv != pat_uv
                        && ss_uv != Some(pat_uv)
                        && ss_uv != Some(len_uv)
                        && sl_uv != Some(pat_uv)
                        && sl_uv != Some(len_uv)
                        && (ss_uv.is_none() || ss_uv != sl_uv) =>
                    {
                        return ChunkIdiom::HasSuffixPrecomputedLen {
                            len_uv,
                            pat_uv,
                            sl_uv,
                            ss_uv,
                        };
                    }
                    _ => {}
                }
            }
            return ChunkIdiom::None;
        }
        let op = code[pc];
        match op {
            Op::LoadInt { dst, val: 0 } => {
                regs[dst as usize] = IdiomSym::Zero;
            }
            Op::LoadConst { dst, idx } => {
                if matches!(ch.constants.get(idx as usize), Some(Constant::Int(0))) {
                    regs[dst as usize] = IdiomSym::Zero;
                } else {
                    return ChunkIdiom::None;
                }
            }
            Op::LoadUpvalue { dst, idx } => {
                regs[dst as usize] = IdiomSym::Upval(idx);
            }
            Op::Move { dst, src } | Op::Force { dst, src } => {
                regs[dst as usize] = regs[src as usize];
            }
            Op::AllocThunk { dst } => {
                regs[dst as usize] = IdiomSym::Unknown;
            }
            Op::AllocThunks { start, len } => {
                for r in start as usize..(start as usize + len as usize).min(regs.len()) {
                    regs[r] = IdiomSym::Unknown;
                }
            }
            Op::MakeThunk12 {
                dst,
                chunk: tc,
                cap0,
                cap1,
            }
            | Op::InitThunk12 {
                thunk: dst,
                chunk: tc,
                cap0,
                cap1,
            } => {
                let cap_sym = |c: u16| -> IdiomSym {
                    if (c & 0x8000) != 0 {
                        IdiomSym::Upval(c & 0x7FFF)
                    } else {
                        regs.get(c as usize).copied().unwrap_or(IdiomSym::Unknown)
                    }
                };
                let s0 = cap_sym(cap0);
                let sym = if cap1 == 0xFFFF {
                    eval_pure_thunk_idiom_sym(chunks, code_pool, chunk_code_range, tc, &[s0])
                } else {
                    let s1 = cap_sym(cap1);
                    eval_pure_thunk_idiom_sym(chunks, code_pool, chunk_code_range, tc, &[s0, s1])
                };
                regs[dst as usize] = sym;
            }
            Op::MakeThunk {
                dst,
                chunk: tc,
                upvalues_start,
                upvalues_len,
            }
            | Op::InitThunk {
                thunk: dst,
                chunk: tc,
                upvalues_start,
                upvalues_len,
            } => {
                let s = upvalues_start as usize;
                let e = (s + upvalues_len as usize).min(regs.len());
                regs[dst as usize] =
                    eval_pure_thunk_idiom_sym(chunks, code_pool, chunk_code_range, tc, &regs[s..e]);
            }
            Op::MakeThunkCaptures {
                dst,
                chunk: tc,
                plan_const,
            }
            | Op::InitThunkCaptures {
                thunk: dst,
                chunk: tc,
                plan_const,
            } => {
                let Some(Constant::CapturePlan(plan)) = ch.constants.get(plan_const as usize)
                else {
                    return ChunkIdiom::None;
                };
                if plan.len() > 8 {
                    return ChunkIdiom::None;
                }
                let mut caps = [IdiomSym::Unknown; 8];
                for (i, &src) in plan.iter().enumerate() {
                    caps[i] = match src {
                        CaptureSource::Local(r) => {
                            regs.get(r as usize).copied().unwrap_or(IdiomSym::Unknown)
                        }
                        CaptureSource::Upvalue(u) => IdiomSym::Upval(u),
                    };
                }
                regs[dst as usize] = eval_pure_thunk_idiom_sym(
                    chunks,
                    code_pool,
                    chunk_code_range,
                    tc,
                    &caps[..plan.len()],
                );
            }
            Op::CallBuiltin1 { dst, builtin, arg } if builtin == sl_id => {
                regs[dst as usize] = match regs[arg as usize] {
                    IdiomSym::Arg => IdiomSym::StrLenArg { sl_uv: None },
                    IdiomSym::Upval(u) => IdiomSym::StrLenUv { uv: u, sl_uv: None },
                    _ => return ChunkIdiom::None,
                };
            }
            Op::CallBuiltin3 {
                dst,
                builtin,
                arg1,
                arg2,
                arg3,
            } if builtin == ss_id => {
                if regs[arg3 as usize] != IdiomSym::Arg {
                    return ChunkIdiom::None;
                }
                regs[dst as usize] = match (regs[arg1 as usize], regs[arg2 as usize]) {
                    (IdiomSym::Zero, IdiomSym::StrLenUv { uv, sl_uv }) => IdiomSym::SubstrPrefix {
                        pat_uv: uv,
                        sl_uv,
                        ss_uv: None,
                    },
                    (IdiomSym::SubLen { pat_uv, sl_uv }, IdiomSym::StrLenArg { sl_uv: sl2 })
                        if sl_uv == sl2 =>
                    {
                        IdiomSym::SubstrSuffix {
                            pat_uv,
                            sl_uv,
                            ss_uv: None,
                        }
                    }
                    (IdiomSym::SubLen { pat_uv, sl_uv }, IdiomSym::StrLenUv { uv, sl_uv: sl2 })
                        if uv == pat_uv && sl_uv == sl2 =>
                    {
                        IdiomSym::SubstrSuffix {
                            pat_uv,
                            sl_uv,
                            ss_uv: None,
                        }
                    }
                    (IdiomSym::SubPreLen { len_uv, sl_uv }, IdiomSym::StrLenArg { sl_uv: sl2 })
                        if sl_uv == sl2 =>
                    {
                        IdiomSym::SubstrSuffixPreLen {
                            len_uv,
                            sl_uv,
                            ss_uv: None,
                        }
                    }
                    (IdiomSym::SubPreLen { len_uv, sl_uv }, IdiomSym::Upval(u)) if u == len_uv => {
                        IdiomSym::SubstrSuffixPreLen {
                            len_uv,
                            sl_uv,
                            ss_uv: None,
                        }
                    }
                    _ => return ChunkIdiom::None,
                };
            }
            Op::Call { dst, callee, arg } => {
                let res = idiom_step_call(regs[callee as usize], regs[arg as usize]);
                if res == IdiomSym::Unknown {
                    return ChunkIdiom::None;
                }
                regs[dst as usize] = res;
            }
            Op::Call2 {
                dst,
                callee,
                arg1,
                arg2,
            } => {
                let mid = idiom_step_call(regs[callee as usize], regs[arg1 as usize]);
                let res = idiom_step_call(mid, regs[arg2 as usize]);
                if res == IdiomSym::Unknown {
                    return ChunkIdiom::None;
                }
                regs[dst as usize] = res;
            }
            Op::Sub { dst, lhs, rhs } => {
                regs[dst as usize] = match (regs[lhs as usize], regs[rhs as usize]) {
                    (IdiomSym::StrLenArg { sl_uv: s1 }, IdiomSym::StrLenUv { uv, sl_uv: s2 })
                        if s1 == s2 =>
                    {
                        IdiomSym::SubLen {
                            pat_uv: uv,
                            sl_uv: s1,
                        }
                    }
                    (IdiomSym::StrLenArg { sl_uv }, IdiomSym::Upval(len_uv)) => {
                        IdiomSym::SubPreLen { len_uv, sl_uv }
                    }
                    _ => return ChunkIdiom::None,
                };
            }
            Op::Ge { dst, lhs, rhs } => {
                regs[dst as usize] = match (regs[lhs as usize], regs[rhs as usize]) {
                    (IdiomSym::StrLenArg { sl_uv: s1 }, IdiomSym::StrLenUv { uv, sl_uv: s2 })
                        if s1 == s2 =>
                    {
                        IdiomSym::GeLen {
                            pat_uv: uv,
                            sl_uv: s1,
                        }
                    }
                    (IdiomSym::StrLenArg { sl_uv }, IdiomSym::Upval(len_uv)) => {
                        IdiomSym::GePreLen { len_uv, sl_uv }
                    }
                    _ => return ChunkIdiom::None,
                };
            }
            Op::Le { dst, lhs, rhs } => {
                regs[dst as usize] = match (regs[lhs as usize], regs[rhs as usize]) {
                    (IdiomSym::StrLenUv { uv, sl_uv: s1 }, IdiomSym::StrLenArg { sl_uv: s2 })
                        if s1 == s2 =>
                    {
                        IdiomSym::GeLen {
                            pat_uv: uv,
                            sl_uv: s1,
                        }
                    }
                    (IdiomSym::Upval(len_uv), IdiomSym::StrLenArg { sl_uv }) => {
                        IdiomSym::GePreLen { len_uv, sl_uv }
                    }
                    _ => return ChunkIdiom::None,
                };
            }
            Op::Eq { dst, lhs, rhs } => {
                let l = regs[lhs as usize];
                let r = regs[rhs as usize];
                regs[dst as usize] = match (l, r) {
                    (
                        IdiomSym::SubstrPrefix {
                            pat_uv,
                            sl_uv,
                            ss_uv,
                        },
                        IdiomSym::Upval(u),
                    )
                    | (
                        IdiomSym::Upval(u),
                        IdiomSym::SubstrPrefix {
                            pat_uv,
                            sl_uv,
                            ss_uv,
                        },
                    ) if u == pat_uv => IdiomSym::EqPrefix {
                        pat_uv,
                        sl_uv,
                        ss_uv,
                    },
                    (
                        IdiomSym::SubstrSuffix {
                            pat_uv,
                            sl_uv,
                            ss_uv,
                        },
                        IdiomSym::Upval(u),
                    )
                    | (
                        IdiomSym::Upval(u),
                        IdiomSym::SubstrSuffix {
                            pat_uv,
                            sl_uv,
                            ss_uv,
                        },
                    ) if u == pat_uv => IdiomSym::EqSuffix {
                        pat_uv,
                        sl_uv,
                        ss_uv,
                    },
                    (
                        IdiomSym::SubstrSuffixPreLen {
                            len_uv,
                            sl_uv,
                            ss_uv,
                        },
                        IdiomSym::Upval(pat_uv),
                    )
                    | (
                        IdiomSym::Upval(pat_uv),
                        IdiomSym::SubstrSuffixPreLen {
                            len_uv,
                            sl_uv,
                            ss_uv,
                        },
                    ) if pat_uv != len_uv => IdiomSym::EqSuffixPreLen {
                        len_uv,
                        pat_uv,
                        sl_uv,
                        ss_uv,
                    },
                    _ => return ChunkIdiom::None,
                };
            }
            Op::JumpIfFalse { cond, offset } => {
                let target = pc as isize + 1 + offset as isize;
                if target <= pc as isize || target as usize >= code.len() {
                    return ChunkIdiom::None;
                }
                let false_pc = target as usize;
                if let Some(SuffixGuard {
                    false_pc: g_false_pc,
                    pat_or_len_uv: g_uv,
                    precomputed_len,
                    sl_uv: g_sl,
                    join_info: Some((join_reg, _)),
                }) = suffix_guard
                {
                    if false_pc == g_false_pc
                        && matches!(
                            &code[pc + 1..false_pc],
                            [
                                Op::LoadBool {
                                    dst: r_t,
                                    val: true
                                },
                                Op::Jump { offset: 1 }
                            ] if *r_t == join_reg
                        )
                    {
                        match regs[cond as usize] {
                            IdiomSym::EqSuffix {
                                pat_uv,
                                sl_uv,
                                ss_uv,
                            } if !precomputed_len
                                && pat_uv == g_uv
                                && sl_uv == g_sl
                                && ss_uv != Some(pat_uv)
                                && sl_uv != Some(pat_uv)
                                && (ss_uv.is_none() || ss_uv != sl_uv) =>
                            {
                                return ChunkIdiom::HasSuffix {
                                    pat_uv,
                                    sl_uv,
                                    ss_uv,
                                };
                            }
                            IdiomSym::EqSuffixPreLen {
                                len_uv,
                                pat_uv,
                                sl_uv,
                                ss_uv,
                            } if precomputed_len
                                && len_uv == g_uv
                                && sl_uv == g_sl
                                && len_uv != pat_uv
                                && ss_uv != Some(pat_uv)
                                && ss_uv != Some(len_uv)
                                && sl_uv != Some(pat_uv)
                                && sl_uv != Some(len_uv)
                                && (ss_uv.is_none() || ss_uv != sl_uv) =>
                            {
                                return ChunkIdiom::HasSuffixPrecomputedLen {
                                    len_uv,
                                    pat_uv,
                                    sl_uv,
                                    ss_uv,
                                };
                            }
                            _ => {}
                        }
                    }
                    return ChunkIdiom::None;
                }
                let (pat_or_len_uv, precomputed_len, sl_uv) = match regs[cond as usize] {
                    IdiomSym::GeLen { pat_uv, sl_uv } => (pat_uv, false, sl_uv),
                    IdiomSym::GePreLen { len_uv, sl_uv } => (len_uv, true, sl_uv),
                    _ => return ChunkIdiom::None,
                };
                let join_info = match &code[false_pc..] {
                    [Op::Return { src }] if *src == cond => Some((cond, false_pc)),
                    [
                        Op::LoadBool {
                            dst: r_f,
                            val: false,
                        },
                        Op::Return { src: r_ret },
                    ] if r_f == r_ret => Some((*r_f, false_pc + 1)),
                    _ => return ChunkIdiom::None,
                };
                suffix_guard = Some(SuffixGuard {
                    false_pc,
                    pat_or_len_uv,
                    precomputed_len,
                    sl_uv,
                    join_info,
                });
            }
            Op::Jump { offset } => {
                let Some(SuffixGuard {
                    pat_or_len_uv,
                    precomputed_len,
                    sl_uv,
                    join_info: Some((join_reg, join_pc)),
                    ..
                }) = suffix_guard
                else {
                    return ChunkIdiom::None;
                };
                let target = pc as isize + 1 + offset as isize;
                if target as usize != join_pc {
                    return ChunkIdiom::None;
                }
                match regs[join_reg as usize] {
                    IdiomSym::EqSuffix {
                        pat_uv: ep,
                        sl_uv: esl,
                        ss_uv,
                    } if !precomputed_len
                        && ep == pat_or_len_uv
                        && esl == sl_uv
                        && ss_uv != Some(ep)
                        && sl_uv != Some(ep)
                        && (ss_uv.is_none() || ss_uv != sl_uv) =>
                    {
                        return ChunkIdiom::HasSuffix {
                            pat_uv: ep,
                            sl_uv,
                            ss_uv,
                        };
                    }
                    IdiomSym::EqSuffixPreLen {
                        len_uv,
                        pat_uv,
                        sl_uv: esl,
                        ss_uv,
                    } if precomputed_len
                        && len_uv == pat_or_len_uv
                        && esl == sl_uv
                        && len_uv != pat_uv
                        && ss_uv != Some(pat_uv)
                        && ss_uv != Some(len_uv)
                        && sl_uv != Some(pat_uv)
                        && sl_uv != Some(len_uv)
                        && (ss_uv.is_none() || ss_uv != sl_uv) =>
                    {
                        return ChunkIdiom::HasSuffixPrecomputedLen {
                            len_uv,
                            pat_uv,
                            sl_uv,
                            ss_uv,
                        };
                    }
                    _ => return ChunkIdiom::None,
                }
            }
            Op::Return { src } => {
                return match (suffix_guard, regs[src as usize]) {
                    (
                        None,
                        IdiomSym::EqPrefix {
                            pat_uv,
                            sl_uv,
                            ss_uv,
                        },
                    ) if ss_uv != Some(pat_uv)
                        && sl_uv != Some(pat_uv)
                        && (ss_uv.is_none() || ss_uv != sl_uv) =>
                    {
                        ChunkIdiom::HasPrefix {
                            pat_uv,
                            sl_uv,
                            ss_uv,
                        }
                    }
                    (
                        Some(SuffixGuard {
                            pat_or_len_uv: g_pat,
                            precomputed_len: false,
                            sl_uv: g_sl,
                            ..
                        }),
                        IdiomSym::EqSuffix {
                            pat_uv,
                            sl_uv,
                            ss_uv,
                        },
                    ) if pat_uv == g_pat
                        && sl_uv == g_sl
                        && ss_uv != Some(pat_uv)
                        && sl_uv != Some(pat_uv)
                        && (ss_uv.is_none() || ss_uv != sl_uv) =>
                    {
                        ChunkIdiom::HasSuffix {
                            pat_uv,
                            sl_uv,
                            ss_uv,
                        }
                    }
                    (
                        Some(SuffixGuard {
                            pat_or_len_uv: g_len,
                            precomputed_len: true,
                            sl_uv: g_sl,
                            ..
                        }),
                        IdiomSym::EqSuffixPreLen {
                            len_uv,
                            pat_uv,
                            sl_uv,
                            ss_uv,
                        },
                    ) if len_uv == g_len
                        && sl_uv == g_sl
                        && len_uv != pat_uv
                        && ss_uv != Some(pat_uv)
                        && ss_uv != Some(len_uv)
                        && sl_uv != Some(pat_uv)
                        && sl_uv != Some(len_uv)
                        && (ss_uv.is_none() || ss_uv != sl_uv) =>
                    {
                        ChunkIdiom::HasSuffixPrecomputedLen {
                            len_uv,
                            pat_uv,
                            sl_uv,
                            ss_uv,
                        }
                    }
                    _ => ChunkIdiom::None,
                };
            }
            _ => return ChunkIdiom::None,
        }
        pc += 1;
    }
    ChunkIdiom::None
}

/// Provenance of an `AttrSet` for `builtins.unsafeGetAttrPos`, stored in `Vm::attrset_origins`
/// and referenced via the inline `u32` `origin_slot` field on `AttrSet` (`0` = `None`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttrSetOrigin {
    None,
    Static { chunk_id: ChunkId, keys_const: u32 },
    FunctionArgs { chunk_id: ChunkId },
    Derived { parent: AttrSetId },
    UniformValueAttr { sample_elem: AttrSetId },
    PerKeyValueAttr { slot: u32 },
    Update { left: AttrSetId, right: AttrSetId },
}

impl AttrSetOrigin {
    #[inline]
    pub(crate) fn static_lit(chunk_id: ChunkId, keys_const: u32) -> Self {
        Self::Static {
            chunk_id,
            keys_const,
        }
    }

    #[inline]
    pub(crate) fn function_args(chunk_id: ChunkId) -> Self {
        Self::FunctionArgs { chunk_id }
    }

    #[inline]
    pub(crate) fn derived(parent: AttrSetId) -> Self {
        Self::Derived { parent }
    }

    #[inline]
    pub(crate) fn uniform_value_attr(sample_elem: AttrSetId) -> Self {
        Self::UniformValueAttr { sample_elem }
    }

    #[inline]
    pub(crate) fn per_key_value_attr(slot: u32) -> Self {
        Self::PerKeyValueAttr { slot }
    }

    #[inline]
    pub(crate) fn update(left: AttrSetId, right: AttrSetId) -> Self {
        Self::Update { left, right }
    }

    #[inline]
    pub(crate) fn is_none(self) -> bool {
        matches!(self, Self::None)
    }
}

#[cfg(feature = "jit")]
#[derive(Clone, Copy)]
enum ValJitSlot {
    Pending,
    Ineligible,
    Compiled(jix_jit::CompiledValueFn),
}

#[derive(Clone)]
pub(crate) enum KeySliceEntry {
    Uninit,
    Sorted(AttrKeyTable),
    Permuted {
        keys: AttrKeyTable,
        perm: Box<[u16]>,
    },
    Path(PathId),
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
    pub content_addressed: StringId,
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
    pub empty_str: StringId,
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
            content_addressed: interner.intern("__contentAddressed"),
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
            empty_str: interner.intern(""),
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
    /// Per-chunk recognized pure `nixpkgs` `lib` idiom (`hasPrefix`, `hasSuffix`) for zero-alloc dispatch.
    chunk_idioms: Vec<ChunkIdiom>,
    /// Reusable stack of fused upvalues backing `FrameUpvalues::Fused(start, outer_cid)`.
    fused_upvalues: Vec<Value>,
    /// Deferred lazily-compiled chunks inside giant static attrsets (`all-packages.nix`,
    /// `hackage-packages.nix`, `python-packages.nix`), compiled on first `Vm::force()`.
    deferred_chunks: FxHashMap<ChunkId, DeferredChunkDesc>,
    /// Speculatively pre-read, pre-parsed, AND pre-compiled immutable `/nix/store/` `.nix` files
    /// populated in parallel across `rayon` workers when module path lists are constructed.
    precompiled_files: FxHashMap<PathBuf, PrecompiledFile>,
    /// Root `ChunkId`s of immutable `/nix/store/` `.nix` files already compiled and loaded into
    /// `self.chunks` by parallel workers (avoids re-reading/re-compiling if evaluation bailed).
    compiled_root_chunks: FxHashMap<PathBuf, ChunkId>,
    /// In-memory cache of immutable `/nix/store/` `readDir` results (populated in parallel for
    /// large shard trees like `pkgs/by-name`'s 767 subdirectories and bulk-preloaded from L1.5!).
    pub(crate) readdir_cache: FxHashMap<PathBuf, Vec<(StringId, StringId)>>,
    /// Immutable `/nix/store/<hash>-<name>` roots already bulk-preloaded from L1.5 `READDIR_TABLE`.
    pub(crate) l15_preloaded_rd_roots: FxHashSet<String>,
    /// Store directories already present in L1.5 `READDIR_TABLE` (avoid re-queuing on commit).
    pub(crate) l15_known_rd_dirs: FxHashSet<PathBuf>,
    /// In-process memoization cache for large pure `fromTOML` / `fromJSON` parses (`len >= 256`).
    pub(crate) parsed_data_cache: FxHashMap<(u8, usize, u64), Value>,
    /// In-memory cache of immutable `/nix/store/` `pathExists` probes (avoids repeated `stat`).
    pub(crate) store_exists_cache: FxHashMap<PathBuf, bool>,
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
    /// Direct-mapped 2-entry PIC table for `Op::ResolveWith` (`with pkgs; ...`) fitting in 8 KiB L1 cache.
    with_ic: Box<[(u16, u16); 2048]>,
    /// Flat per-constant cache of arena-interned `ArenaSlice<StringId>` for `Op::MakeStaticAttrSet`
    /// so repeated evaluations of static `{ ... }` literals copy ZERO key bytes!
    key_slice_cache: Vec<KeySliceEntry>,
    chunk_const_base: Vec<usize>,
    base_globals: FxHashSet<StringId>,
    globals: FxHashMap<StringId, Value>,
    pub(crate) reg_stack: Vec<Value>,
    /// Active top index in `reg_stack` (monotonically grown buffer — zero per-call zero-fill!).
    reg_top: usize,
    /// Explicit iterative call-frame stack for non-recursive `Call`/`Call2`/`Force` in `exec_loop`.
    frames: Vec<SavedFrame>,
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
    /// For mutable (non-`/nix/store/`) `raw_import_cache` entries, maps raw path -> canonical target path
    /// so selective local-file invalidation can evict exact raw aliases without wiping unrelated locals.
    raw_import_targets: FxHashMap<PathBuf, PathBuf>,
    /// Stack of mutable canonical file paths currently being evaluated in `import_file`.
    local_import_stack: Vec<PathBuf>,
    /// Mutable dependency graph: maps a cached local canonical `.nix` file -> mutable files/dirs it
    /// imported or read (directly or via lazy thunks), enabling sound transitive selective eviction.
    local_import_deps: FxHashMap<PathBuf, FxHashSet<PathBuf>>,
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
    /// Exact set of `ChunkId`s that carry a `scopedImport` override (lets `ParWorker` execute
    /// `Op::LoadGlobal` on all non-scoped chunks even after `scopedImport` has been used).
    scoped_chunks: FxHashSet<ChunkId>,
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
    /// Floating content-addressed and deferred derivation `.drv` paths evaluated in this VM.
    pub(crate) ca_drvs: FxHashSet<String>,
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
    /// Optional Value-level Tier-1 Cranelift JIT for ultra-hot general closures (`calls >= 1500`).
    #[cfg(feature = "jit")]
    val_jit: Option<jix_jit::ValueJitEngine>,
    #[cfg(feature = "jit")]
    val_jit_init_attempted: bool,
    /// O(1) direct `ChunkId -> ValJitSlot` table avoiding HashMap lookup and repeated eligibility checks.
    #[cfg(feature = "jit")]
    val_jit_fns: Vec<ValJitSlot>,
    /// Active native recursion depth inside Value-JIT (caps native stack usage; overflows fall back to stackless VM).
    #[cfg(feature = "jit")]
    val_jit_depth: u32,
    #[cfg(feature = "jit")]
    val_jit_in_fallback: bool,
    #[cfg(feature = "jit")]
    val_jit_cur_source_id: SourceId,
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
            chunk_idioms: Vec::new(),
            fused_upvalues: Vec::with_capacity(64),
            deferred_chunks: FxHashMap::default(),
            precompiled_files: FxHashMap::default(),
            compiled_root_chunks: FxHashMap::default(),
            readdir_cache: FxHashMap::default(),
            l15_preloaded_rd_roots: FxHashSet::default(),
            l15_known_rd_dirs: FxHashSet::default(),
            parsed_data_cache: FxHashMap::default(),
            store_exists_cache: FxHashMap::default(),
            empty_list,
            empty_attrset,
            profile: VmProfile::default(),
            config,
            base_config,
            syms,
            ic_table: Vec::new(),
            chunk_ic_base: Vec::new(),
            try_ic: Box::new([(0, 0); 2048]),
            with_ic: Box::new([(0, 0); 2048]),
            key_slice_cache: Vec::new(),
            chunk_const_base: Vec::new(),
            base_globals,
            globals: FxHashMap::default(),
            reg_stack: vec![Value::null(); 256],
            reg_top: 0,
            frames: Vec::with_capacity(32),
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
            raw_import_targets: FxHashMap::default(),
            local_import_stack: Vec::new(),
            local_import_deps: FxHashMap::default(),
            canon_path_cache: FxHashMap::default(),
            compiler_scratch: CompilerScratch::new(),
            flake_cache: FxHashMap::default(),
            flake_locks: Vec::new(),
            drv_depth: 0,
            flake_input_overrides: BTreeMap::new(),
            chunk_scopes: Vec::new(),
            scoped_chunks: FxHashSet::default(),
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
            ca_drvs: FxHashSet::default(),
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
            #[cfg(feature = "jit")]
            val_jit: None,
            #[cfg(feature = "jit")]
            val_jit_init_attempted: false,
            #[cfg(feature = "jit")]
            val_jit_fns: Vec::new(),
            #[cfg(feature = "jit")]
            val_jit_depth: 0,
            #[cfg(feature = "jit")]
            val_jit_in_fallback: false,
            #[cfg(feature = "jit")]
            val_jit_cur_source_id: 0,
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
        self.raw_import_targets.clear();
        self.local_import_deps.clear();
        self.canon_path_cache
            .retain(|k, (v, _)| is_immutable_store_path(k) && is_immutable_store_path(v));
        self.flake_cache.retain(|p, _| is_immutable_store_path(p));
        self.nar_path_cache
            .retain(|(p, _), _| is_immutable_store_path(p));
    }

    /// Selectively evict ONLY mutable local cache entries overlapping `changed_paths` (plus any
    /// transitive local imports that depended on them, and enclosing flake/NAR roots), while
    /// preserving all immutable `/nix/store/` entries AND all unaffected local imports warm in RAM.
    ///
    /// Returns the number of mutable cache entries evicted.
    pub fn reset_for_next_request_evict_paths(
        &mut self,
        cwd: PathBuf,
        changed_paths: &[PathBuf],
    ) -> usize {
        self.reset_for_next_request_keep_mutable(cwd);
        if changed_paths.is_empty() {
            return 0;
        }
        let paths_overlap = |a: &Path, b: &Path| a == b || a.starts_with(b) || b.starts_with(a);

        let mut invalidated: Vec<PathBuf> = Vec::with_capacity(changed_paths.len() * 2);
        let mut invalidated_set: FxHashSet<PathBuf> = FxHashSet::default();
        let mut push_inv = |p: PathBuf| {
            if !is_immutable_store_path(&p) && invalidated_set.insert(p.clone()) {
                invalidated.push(p);
            }
        };
        for p in changed_paths {
            push_inv(p.clone());
            if let Some((canon, _)) = self.canon_path_cache.get(p) {
                push_inv(canon.clone());
            }
            if let Some(canon) = self.raw_import_targets.get(p) {
                push_inv(canon.clone());
            }
        }
        if invalidated.is_empty() {
            return 0;
        }

        // Fixed-point transitive closure over `local_import_deps`: if local file A imported or
        // read any path overlapping an invalidated path, evict A as well.
        loop {
            let mut newly_added: Vec<PathBuf> = Vec::new();
            for (parent, deps) in &self.local_import_deps {
                if invalidated_set.contains(parent) {
                    continue;
                }
                if deps
                    .iter()
                    .any(|dep| invalidated.iter().any(|inv| paths_overlap(dep, inv)))
                {
                    newly_added.push(parent.clone());
                }
            }
            if newly_added.is_empty() {
                break;
            }
            for p in newly_added {
                if invalidated_set.insert(p.clone()) {
                    invalidated.push(p);
                }
            }
        }

        let is_affected = |p: &Path| {
            !is_immutable_store_path(p)
                && !p.to_str().is_some_and(|s| s.starts_with("<nix/"))
                && invalidated.iter().any(|inv| paths_overlap(p, inv))
        };

        let mut evicted = 0usize;
        let before = self.import_cache.len();
        self.import_cache.retain(|p, _| !is_affected(p));
        evicted += before - self.import_cache.len();

        let before = self.raw_import_cache.len();
        let raw_targets = &self.raw_import_targets;
        self.raw_import_cache.retain(|p, _| {
            if is_immutable_store_path(p) || p.to_str().is_some_and(|s| s.starts_with("<nix/")) {
                return true;
            }
            if invalidated.iter().any(|inv| paths_overlap(p, inv)) {
                return false;
            }
            match raw_targets.get(p) {
                Some(canon) => !invalidated.iter().any(|inv| paths_overlap(canon, inv)),
                None => false,
            }
        });
        evicted += before - self.raw_import_cache.len();

        let raw_cache = &self.raw_import_cache;
        self.raw_import_targets
            .retain(|k, _| raw_cache.contains_key(k));
        let imp_cache = &self.import_cache;
        self.local_import_deps
            .retain(|k, _| imp_cache.contains_key(k));

        let before = self.canon_path_cache.len();
        self.canon_path_cache.retain(|k, (v, _)| {
            if is_immutable_store_path(k) && is_immutable_store_path(v) {
                return true;
            }
            !invalidated
                .iter()
                .any(|inv| paths_overlap(k, inv) || paths_overlap(v, inv))
        });
        evicted += before - self.canon_path_cache.len();

        let before = self.flake_cache.len();
        self.flake_cache.retain(|p, _| !is_affected(p));
        evicted += before - self.flake_cache.len();

        let before = self.nar_path_cache.len();
        self.nar_path_cache.retain(|(p, _), _| !is_affected(p));
        evicted += before - self.nar_path_cache.len();

        evicted
    }

    /// Record that the currently evaluating mutable local import (or caller source) depended on
    /// mutable path `dep`, for sound transitive invalidation in `reset_for_next_request_evict_paths`.
    pub(crate) fn record_local_dep(&mut self, dep: &Path, caller_source_id: Option<SourceId>) {
        if is_immutable_store_path(dep) || dep.as_os_str().is_empty() {
            return;
        }
        let mut recorded_any = false;
        for ancestor in &self.local_import_stack {
            if ancestor != dep {
                self.local_import_deps
                    .entry(ancestor.clone())
                    .or_default()
                    .insert(dep.to_path_buf());
                recorded_any = true;
            }
        }
        if let Some(sid) = caller_source_id
            && let Some(sf) = self.sources.get(sid)
            && let Some(ref caller_path) = sf.path
            && !is_immutable_store_path(caller_path)
            && caller_path != dep
        {
            self.local_import_deps
                .entry(caller_path.clone())
                .or_default()
                .insert(dep.to_path_buf());
            recorded_any = true;
        }
        if !recorded_any {
            // Catch lazy thunks calling through `/nix/store/` helpers (e.g. `lib.importJSON ./data.txt`)
            // by walking the live call frames for any enclosing mutable local `.nix` source.
            for frame in self.frames.iter().rev() {
                if let Some(sf) = self.sources.get(frame.source_id)
                    && let Some(ref p) = sf.path
                    && !is_immutable_store_path(p)
                    && p != dep
                {
                    self.local_import_deps
                        .entry(p.clone())
                        .or_default()
                        .insert(dep.to_path_buf());
                    break;
                }
            }
        }
    }

    /// Reset transient per-request execution stacks/config while ALSO preserving mutable
    /// workspace `flake_cache` and `import_cache` entries. ONLY safe when the caller (`jixd`)
    /// has verified via `TracedVfs` stat fingerprints that zero mutable local files changed!
    pub fn reset_for_next_request_keep_mutable(&mut self, cwd: PathBuf) {
        self.base_dir = cwd;
        self.config = self.base_config.clone();
        self.nix_path = self.base_nix_path.clone();
        self.reg_top = 0;
        self.frames.clear();
        self.fused_upvalues.clear();
        self.local_import_stack.clear();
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
        self.reg_top = 0;
        self.frames.clear();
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

    /// Flush any newly compiled `/nix/store/` bytecode & `readDir` entries into `redb` in ONE txn,
    /// then opportunistically enforce the `l15-max-size-mb` cap (O(1) stat check when under cap).
    pub fn flush_l15_cache(&mut self, cache: &EvalCache) {
        // Release the open `redb::ReadTransaction` BEFORE starting write transactions
        // (and before `std::mem::forget(vm)`) so `redb` can reclaim MVCC pages cleanly!
        self.l15_reader = None;
        if !self.l15_pending_bc.is_empty() || !self.l15_pending_rd.is_empty() {
            let mut protect_roots = std::collections::BTreeSet::new();
            for (k, _) in &self.l15_pending_bc {
                if let Some(rest) = k.strip_prefix("/nix/store/")
                    && let Some(root_name) = rest.split('/').next()
                    && root_name.len() > 33
                    && root_name.as_bytes()[32] == b'-'
                {
                    protect_roots.insert(format!("/nix/store/{root_name}"));
                }
            }
            for (k, _) in &self.l15_pending_rd {
                if let Some(rest) = k.strip_prefix("/nix/store/")
                    && let Some(root_name) = rest.split('/').next()
                    && root_name.len() > 33
                    && root_name.as_bytes()[32] == b'-'
                {
                    protect_roots.insert(format!("/nix/store/{root_name}"));
                }
            }
            let _ = cache.commit_l15_batch(&self.l15_pending_bc, &self.l15_pending_rd);
            self.l15_pending_bc.clear();
            self.l15_pending_rd.clear();
            let _ = cache.maybe_auto_gc_l15(
                jix_ir::BYTECODE_CODEC_VERSION,
                self.config.l15_max_bytes,
                &protect_roots,
            );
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
        self.store_exists_cache.clear();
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
                    // Only cache directories in `canon_path_cache` — leaf `.nix` files are
                    // immediately cached by `raw_import_cache` / `import_cache`, so caching
                    // thousands of one-shot leaf paths just wastes `PathBuf` clones & table growth.
                    if is_dir {
                        if candidate != path {
                            self.canon_path_cache
                                .insert(candidate.clone(), (candidate.clone(), true));
                        }
                        self.canon_path_cache
                            .insert(path.to_path_buf(), (candidate.clone(), true));
                    }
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
        } else {
            let target_owned = target.into_owned();
            self.record_local_dep(&target_owned, None);
            if let Some(ref mut vfs) = self.vfs_trace {
                vfs.read_to_string(&target_owned)
            } else {
                std::fs::read_to_string(&target_owned)
            }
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
        } else {
            let target_owned = target.into_owned();
            self.record_local_dep(&target_owned, None);
            if let Some(ref mut vfs) = self.vfs_trace {
                vfs.read_bytes(&target_owned)
            } else {
                std::fs::read(&target_owned)
            }
        }
    }

    pub(crate) fn vfs_path_exists(&mut self, path: &Path) -> bool {
        let (target, is_virtual_store, is_pending) = match self.resolve_store_path(path) {
            ResolvedStorePath::FilteredOut => return false,
            ResolvedStorePath::VirtualMount(host) => (Cow::Owned(host), true, false),
            ResolvedStorePath::Pending { host_path, .. } => (Cow::Owned(host_path), false, true),
            ResolvedStorePath::Direct(p) => (Cow::Borrowed(p), false, false),
        };
        let is_immutable_store = is_virtual_store || (!is_pending && is_immutable_store_path(path));
        if is_immutable_store {
            let exists = if let Some(&cached) = self.store_exists_cache.get(path) {
                cached
            } else {
                let ex = target.exists();
                self.store_exists_cache.insert(path.to_path_buf(), ex);
                ex
            };
            if let Some(ref mut vfs) = self.vfs_trace {
                vfs.record_immutable_store_exists(path, exists);
            }
            exists
        } else {
            let target_owned = target.into_owned();
            self.record_local_dep(&target_owned, None);
            if let Some(ref mut vfs) = self.vfs_trace {
                vfs.path_exists(&target_owned)
            } else {
                target_owned.exists()
            }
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
                let owned = p.into_owned();
                self.record_local_dep(&owned, None);
                if let Some(ref mut vfs) = self.vfs_trace {
                    vfs.read_dir_entries(&owned)
                } else {
                    read_dir_entries_filtered(&owned, None)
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
        self.chunk_idioms.push(ChunkIdiom::None);
        c1.code = Vec::new();
        c1.spans = Vec::new();
        self.chunks.push(c1);
        self.chunk_ic_base.push(self.ic_table.len());
        self.chunk_const_base.push(self.key_slice_cache.len());
        #[cfg(feature = "jit")]
        {
            self.call_counts.push(0);
            self.val_jit_fns.push(ValJitSlot::Pending);
        }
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
        self.chunk_idioms.push(ChunkIdiom::None);
        c2.code = Vec::new();
        c2.spans = Vec::new();
        self.chunks.push(c2);
        self.chunk_ic_base.push(self.ic_table.len());
        self.chunk_const_base.push(self.key_slice_cache.len());
        #[cfg(feature = "jit")]
        {
            self.call_counts.push(0);
            self.val_jit_fns.push(ValJitSlot::Pending);
        }
        self.call2_thunk_chunk = id2;

        // select_attr_thunk_chunk: sentinel chunk for native inline `set.<key>` thunks (`inherit (src) ...`).
        let id3 = self.chunks.len() as ChunkId;
        let c3 = Chunk::new(id3, synthetic_src, span);
        let c3_pos = self.code_pool.len() as u32;
        self.chunk_code_range.push((c3_pos, c3_pos));
        self.chunk_regs_source.push((0, c3.source_id));
        self.chunk_curried2.push(None);
        self.chunk_idioms.push(ChunkIdiom::None);
        self.chunks.push(c3);
        self.chunk_ic_base.push(self.ic_table.len());
        self.chunk_const_base.push(self.key_slice_cache.len());
        #[cfg(feature = "jit")]
        {
            self.call_counts.push(0);
            self.val_jit_fns.push(ValJitSlot::Pending);
        }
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

        // Namespaced `builtins.jix.*` pure native extensions (never pollute top-level `builtins`
        // or `__*` globals so strict Nix feature checks stay 100% compatible).
        let mut jix_entries: Vec<AttrEntry> = Vec::with_capacity(BuiltinId::JIX_ALL.len() + 2);
        for &bid in BuiltinId::JIX_ALL {
            jix_entries.push(AttrEntry {
                key: self.interner.intern(bid.name()),
                value: Value::builtin(bid as u16),
            });
        }
        // Symmetry alias: `builtins.jix.fromTOML` alongside `builtins.jix.toTOML`
        jix_entries.push(AttrEntry {
            key: self.interner.intern("fromTOML"),
            value: Value::builtin(BuiltinId::FromTOML as u16),
        });
        jix_entries.push(AttrEntry {
            key: self.interner.intern("version"),
            value: Value::string_plain(self.interner.intern(env!("CARGO_PKG_VERSION"))),
        });
        let jix_ns = Value::attrset(self.heap.alloc_attrset(jix_entries));
        builtins_entries.push(AttrEntry {
            key: self.interner.intern("jix"),
            value: jix_ns,
        });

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

        // Namespaced `builtins.jix.*` pure native extensions (never pollute top-level `builtins`
        // or `__*` globals so strict Nix feature checks stay 100% compatible).
        let mut jix_entries: Vec<AttrEntry> = Vec::with_capacity(BuiltinId::JIX_ALL.len() + 2);
        for &bid in BuiltinId::JIX_ALL {
            jix_entries.push(AttrEntry {
                key: self.interner.intern(bid.name()),
                value: Value::builtin(bid as u16),
            });
        }
        // Symmetry alias: `builtins.jix.fromTOML` alongside `builtins.jix.toTOML`
        jix_entries.push(AttrEntry {
            key: self.interner.intern("fromTOML"),
            value: Value::builtin(BuiltinId::FromTOML as u16),
        });
        jix_entries.push(AttrEntry {
            key: self.interner.intern("version"),
            value: Value::string_plain(self.interner.intern(env!("CARGO_PKG_VERSION"))),
        });
        let jix_ns = Value::attrset(self.heap.alloc_attrset(jix_entries));
        builtins_entries.push(AttrEntry {
            key: self.interner.intern("jix"),
            value: jix_ns,
        });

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
            if !is_immutable_store_path(path) {
                let target = self
                    .raw_import_targets
                    .get(path)
                    .cloned()
                    .unwrap_or_else(|| path.to_path_buf());
                self.record_local_dep(&target, Some(caller_source_id));
            }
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
            if !is_immutable_store_path(&canon) {
                self.raw_import_targets
                    .insert(path.to_path_buf(), canon.clone());
                self.record_local_dep(&canon, Some(caller_source_id));
            }
            return self.force(cached);
        }

        let canon_str = canon.to_string_lossy().into_owned();
        let is_immutable_store =
            extra_scope.is_empty() && !was_pending_remapped && canon_str.starts_with("/nix/store/");

        // When bootstrapping full nixpkgs (`pkgs/top-level/default.nix`) cold (no L1.5 hit),
        // read, parse, and compile all `lib/*.nix` files in parallel across CPU cores!
        // Gated on `pkgs/top-level/default.nix` (not `lib/default.nix`) so standalone `lib`-only
        // evals like `evalModules` never pay to pre-compile unused `lib/*.nix` files.
        if is_immutable_store
            && canon_str.ends_with("/pkgs/top-level/default.nix")
            && self
                .l15_reader
                .as_ref()
                .and_then(|r| r.get_bytecode(&canon_str))
                .is_none()
            && let Some(nixpkgs_root) = canon
                .parent()
                .and_then(|p| p.parent())
                .and_then(|p| p.parent())
        {
            let lib_dir = nixpkgs_root.join("lib");
            self.maybe_speculative_preparse_lib_dir(&lib_dir);
        }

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
            if is_immutable_store
                && extra_scope.is_empty()
                && let Some(existing_root) = self.compiled_root_chunks.remove(&canon)
            {
                if let Some(ref mut vfs) = self.vfs_trace {
                    vfs.record_immutable_store_file(&canon);
                }
                existing_root
            } else {
                let precompiled = if is_immutable_store && extra_scope.is_empty() {
                    self.precompiled_files
                        .remove(path)
                        .or_else(|| self.precompiled_files.remove(&canon))
                } else {
                    None
                };
                if let Some(mut pre) = precompiled {
                    if let Some(ref mut vfs) = self.vfs_trace {
                        vfs.record_immutable_store_file(&canon);
                    }
                    self.profile.files_loaded += 1;
                    let source_id = self.sources.add_with_line_starts(
                        canon_str.clone(),
                        Some(canon.clone()),
                        pre.text,
                        pre.line_starts,
                    );
                    if let Some(ast) = pre.ast {
                        self.sources.set_ast(source_id, ast);
                    }
                    let base_chunk_id = self.chunks.len() as ChunkId;
                    let code_offset = self.code_pool.len() as u32;
                    relocate_precompiled_ops(&mut pre.code, base_chunk_id);
                    self.code_pool.extend_from_slice(&pre.code);
                    self.span_pool.extend_from_slice(&pre.spans);
                    pre.flat.root_chunk += base_chunk_id;
                    for ch in &mut pre.flat.chunks {
                        ch.id += base_chunk_id;
                        ch.source_id = source_id;
                        for c in &mut ch.constants {
                            if let Constant::LazyAttrTemplate(tmpl) = c {
                                Arc::make_mut(tmpl).base_chunk_id += base_chunk_id;
                            }
                        }
                    }
                    for (s, e) in &mut pre.flat.code_ranges {
                        *s += code_offset;
                        *e += code_offset;
                    }
                    for d in &mut pre.flat.deferred {
                        d.chunk_id += base_chunk_id;
                        d.source_id = source_id;
                    }
                    if pre.flat.deferred.is_empty()
                        && pre.source_len >= L15_MIN_SOURCE_BYTES
                        && self.l15_reader.is_some()
                    {
                        let blob = encode_flat_program(
                            &pre.flat,
                            &self.code_pool,
                            &self.span_pool,
                            base_chunk_id,
                            &self.interner,
                        );
                        self.l15_pending_bc.push((canon_str, blob));
                    }
                    self.load_flat_chunks(pre.flat)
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
                    let source_id = self
                        .sources
                        .add(canon_str.clone(), Some(canon.clone()), text);
                    let extra_names: Vec<StringId> = extra_scope.iter().map(|&(k, _)| k).collect();
                    let cache_key = if is_immutable_store && self.l15_reader.is_some() {
                        Some(canon_str)
                    } else {
                        None
                    };
                    let base_chunk_before = self.chunks.len();
                    let cid = self.compile_source(source_id, &extra_names, cache_key)?;
                    if !extra_scope.is_empty() {
                        let mut scope_map = FxHashMap::default();
                        for &(k, v) in extra_scope {
                            scope_map.insert(k, v);
                        }
                        let rc = Rc::new(scope_map);
                        if self.chunk_scopes.len() < self.chunks.len() {
                            self.chunk_scopes.resize(self.chunks.len(), None);
                        }
                        for (idx, slot) in self.chunk_scopes[base_chunk_before..self.chunks.len()]
                            .iter_mut()
                            .enumerate()
                        {
                            *slot = Some(Rc::clone(&rc));
                            self.scoped_chunks
                                .insert((base_chunk_before + idx) as ChunkId);
                        }
                    }
                    cid
                }
            }
        };

        let track_local_import = !is_immutable_store && !was_pending_remapped;
        if track_local_import {
            self.record_local_dep(&canon, Some(caller_source_id));
            self.local_import_stack.push(canon.clone());
        }
        let val_res = self
            .run_chunk(chunk_id, FrameUpvalues::None, None)
            .and_then(|v| self.force(v));
        if track_local_import {
            self.local_import_stack.pop();
        }
        let val = val_res?;
        if extra_scope.is_empty() && !was_pending_remapped {
            if !is_immutable_store {
                self.raw_import_targets
                    .insert(path.to_path_buf(), canon.clone());
            }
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
            let sf = self.sources.get(source_id).unwrap();
            let text = &sf.text;
            let use_lazy = extra_globals.is_empty()
                && text.len() >= 850_000
                && sf.name.starts_with("/nix/store/");
            let t_parse = std::time::Instant::now();
            let ast = if use_lazy {
                parse_lazy(text)
            } else {
                parse(text)
            }
            .map_err(|err| EvalError::Parse { err, source_id })?;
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
            // Only retain `Arc<Ast>` if any deferred chunk still references an outer `ExprId`;
            // `parse_lazy` chunks store raw source `Span`s and parse on demand from `sf.text`!
            if flat.deferred.iter().any(|d| d.lazy_source_span.is_none()) {
                self.sources.set_ast(source_id, ast);
            }
        } else {
            if let Some(key) = l15_cache_key
                && self
                    .sources
                    .get(source_id)
                    .is_some_and(|sf| sf.text.len() >= L15_MIN_SOURCE_BYTES)
            {
                let blob = encode_flat_program(
                    &flat,
                    &self.code_pool,
                    &self.span_pool,
                    base_chunk_id,
                    &self.interner,
                );
                self.l15_pending_bc.push((key, blob));
            }
            // Drop retained source text for compiled real `/nix/store/` files when not debugging
            // (diagnostics & `unsafeGetAttrPos` lazily re-read from `file.path` on demand).
            if !self.debug_mode
                && let Some(sf) = self.sources.get(source_id)
                && let Some(ref p) = sf.path
                && is_immutable_store_path(p)
                && matches!(self.resolve_store_path(p), ResolvedStorePath::Direct(_))
            {
                self.sources.clear_text(source_id);
            }
        }

        Ok(self.load_flat_chunks(flat))
    }

    fn compile_deferred_chunk(&mut self, chunk_id: ChunkId) -> Result<(), EvalError> {
        let Some(desc) = self.deferred_chunks.remove(&chunk_id) else {
            return Ok(());
        };
        let next_chunk_id = self.chunks.len() as ChunkId;
        let flat = if let Some(raw_span) = desc.lazy_source_span {
            let text = {
                let sf = self
                    .sources
                    .get(desc.source_id)
                    .expect("deferred chunk source must exist");
                Arc::clone(&sf.text)
            };
            let t_parse = std::time::Instant::now();
            let sub_ast = parse_slice(&text, raw_span).map_err(|err| EvalError::Parse {
                err,
                source_id: desc.source_id,
            })?;
            self.profile.parse_ns += t_parse.elapsed().as_nanos() as u64;
            let t_comp = std::time::Instant::now();
            let flat = compile_deferred_expr_into(
                &sub_ast,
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
            flat
        } else {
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
            flat
        };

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
        let sub_base = self.chunks.len();
        for (ch, range) in chunks_iter.zip(ranges_iter) {
            let plan =
                detect_curried2_plan(&ch, &self.code_pool[range.0 as usize..range.1 as usize]);
            self.chunk_code_range.push(range);
            self.chunk_regs_source.push((ch.num_regs, ch.source_id));
            self.chunk_curried2.push(plan);
            self.chunk_idioms.push(ChunkIdiom::None);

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
            {
                self.call_counts.push(0);
                self.val_jit_fns.push(ValJitSlot::Pending);
            }
            self.chunks.push(ch);
        }
        self.chunk_idioms[chunk_id as usize] = detect_chunk_idiom(
            &self.chunks,
            &self.code_pool,
            &self.chunk_code_range,
            chunk_id,
            self.syms.empty_str,
        );
        for i in sub_base..self.chunks.len() {
            self.chunk_idioms[i] = detect_chunk_idiom(
                &self.chunks,
                &self.code_pool,
                &self.chunk_code_range,
                i as ChunkId,
                self.syms.empty_str,
            );
        }
        for sub_desc in flat.deferred {
            self.deferred_chunks.insert(sub_desc.chunk_id, sub_desc);
        }
        Ok(())
    }

    fn load_flat_chunks(&mut self, flat: FlatCompiledChunks) -> ChunkId {
        let base_idx = self.chunks.len();
        let num_chunks = flat.chunks.len();
        self.chunks.reserve(num_chunks);
        self.chunk_code_range.reserve(num_chunks);
        self.chunk_regs_source.reserve(num_chunks);
        self.chunk_curried2.reserve(num_chunks);
        self.chunk_idioms.reserve(num_chunks);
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
            self.chunk_idioms.push(ChunkIdiom::None);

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
            {
                self.call_counts.push(0);
                self.val_jit_fns.push(ValJitSlot::Pending);
            }
            self.chunks.push(ch);
        }
        for i in base_idx..self.chunks.len() {
            self.chunk_idioms[i] = detect_chunk_idiom(
                &self.chunks,
                &self.code_pool,
                &self.chunk_code_range,
                i as ChunkId,
                self.syms.empty_str,
            );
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
                ThunkClaim::Contended { .. } => {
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
                    // then speculatively force remaining unevaluated thunks in parallel when
                    // estimated work amortizes rayon wakeup!
                    let t0 = std::time::Instant::now();
                    self.deep_force_rec(items[0], visited_sets, visited_lists)?;
                    if Self::should_parallel_force(items.len(), t0.elapsed().as_nanos() as u64) {
                        self.speculative_parallel_force_values(&items[1..], 2);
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
                    let t0 = std::time::Instant::now();
                    self.deep_force_rec(vals[0], visited_sets, visited_lists)?;
                    if Self::should_parallel_force(vals.len(), t0.elapsed().as_nanos() as u64) {
                        self.speculative_parallel_force_values(&vals[1..], 16);
                    }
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
    /// Speculatively read, parse, AND compile lists of immutable `/nix/store/` `.nix` module paths
    /// (e.g. `nixos/modules/module-list.nix`, `home-manager/modules/modules.nix`) in parallel
    /// across CPU cores via `rayon` before `lib/modules.nix` imports them sequentially.
    #[inline(never)]
    fn maybe_speculative_preparse_list(&mut self, reg_start: usize, len: usize) {
        let mut to_compile: Vec<(PathBuf, PathBuf)> = Vec::new();
        for &v in &self.reg_stack[reg_start..reg_start + len] {
            let Some(pid) = v.as_path() else {
                continue;
            };
            let pstr = self.heap.path(pid);
            if !pstr.ends_with(".nix") || !pstr.starts_with("/nix/store/") {
                continue;
            }
            let p = Path::new(pstr);
            if self.raw_import_cache.contains_key(p) || self.precompiled_files.contains_key(p) {
                continue;
            }
            let host = match self.resolve_store_path(p) {
                ResolvedStorePath::Direct(dp) => dp.to_path_buf(),
                ResolvedStorePath::VirtualMount(vp) => vp,
                ResolvedStorePath::Pending { .. } | ResolvedStorePath::FilteredOut => continue,
            };
            to_compile.push((p.to_path_buf(), host));
        }
        if to_compile.len() < 6 {
            return;
        }
        // Filter out files already present in the persistent L1.5 bytecode cache so warm/partial
        // L1.5 runs never redundantly parse & compile immutable store files.
        if let Some(ref reader) = self.l15_reader {
            to_compile.retain(|(logical, _)| {
                logical
                    .to_str()
                    .is_none_or(|s| reader.get_bytecode(s).is_none())
            });
            if to_compile.len() < 6 {
                return;
            }
        }
        let t0 = std::time::Instant::now();
        let interner = &self.interner;
        let base_globals = &self.base_globals;
        let compiled: Vec<(PathBuf, PrecompiledFile)> =
            crate::parallel::eval_pool().install(|| {
                to_compile
                    .into_par_iter()
                    .map_init(CompilerScratch::new, |scratch, (logical, host)| {
                        let text = std::fs::read_to_string(&host).ok()?;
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
                            interner,
                            0,
                            0,
                            base_globals,
                            &[],
                            defer,
                            scratch,
                            &mut local_code,
                            &mut local_spans,
                        )
                        .ok()?;
                        let retained_ast =
                            if flat.deferred.iter().any(|d| d.lazy_source_span.is_none()) {
                                Some(Arc::new(ast))
                            } else {
                                None
                            };
                        let source_len = text.len();
                        let (retained_text, line_starts) =
                            if flat.deferred.is_empty() && logical == host {
                                if let Some(starts) = compute_ascii_line_starts(&text) {
                                    (String::new(), Some(starts))
                                } else {
                                    (text, None)
                                }
                            } else {
                                (text, None)
                            };
                        Some((
                            logical,
                            PrecompiledFile {
                                text: retained_text,
                                source_len,
                                line_starts,
                                ast: retained_ast,
                                flat,
                                code: local_code,
                                spans: local_spans,
                            },
                        ))
                    })
                    .flatten()
                    .collect()
            });
        self.profile.compile_ns += t0.elapsed().as_nanos() as u64;
        self.precompiled_files.reserve(compiled.len());
        for (logical, pre) in compiled {
            self.precompiled_files.insert(logical, pre);
        }
    }

    /// Speculatively read, parse, and compile all sibling `*.nix` files in an immutable
    /// `/nix/store/.../lib` directory in parallel across CPU cores when `lib/default.nix`
    /// is imported cold (accelerates cold `import <nixpkgs> {}` by ~10–15 ms).
    #[inline(never)]
    fn maybe_speculative_preparse_lib_dir(&mut self, dir: &Path) {
        if crate::parallel::eval_pool().current_num_threads() < 2 {
            return;
        }
        let host_dir = match self.resolve_store_path(dir) {
            ResolvedStorePath::Direct(dp) => dp.to_path_buf(),
            ResolvedStorePath::VirtualMount(vp) => vp,
            ResolvedStorePath::Pending { .. } | ResolvedStorePath::FilteredOut => return,
        };
        let Ok(rd) = std::fs::read_dir(&host_dir) else {
            return;
        };
        let mut to_compile: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(32);
        for entry in rd.flatten() {
            let fname = entry.file_name();
            let Some(name_str) = fname.to_str() else {
                continue;
            };
            if !name_str.ends_with(".nix") || name_str == "default.nix" {
                continue;
            }
            let logical = dir.join(name_str);
            if self.import_cache.contains_key(&logical)
                || self.precompiled_files.contains_key(&logical)
            {
                continue;
            }
            let host = host_dir.join(name_str);
            if entry.file_type().is_ok_and(|ft| ft.is_file()) {
                to_compile.push((logical, host));
            }
        }
        if to_compile.len() < 4 {
            return;
        }
        let t0 = std::time::Instant::now();
        let interner = &self.interner;
        let base_globals = &self.base_globals;
        let compiled: Vec<(PathBuf, PrecompiledFile)> =
            crate::parallel::eval_pool().install(|| {
                to_compile
                    .into_par_iter()
                    .map_init(CompilerScratch::new, |scratch, (logical, host)| {
                        let text = std::fs::read_to_string(&host).ok()?;
                        let defer = text.len() >= 256_000;
                        let ast = parse(&text).ok()?;
                        let mut local_code = Vec::new();
                        let mut local_spans = Vec::new();
                        let flat = compile_flat_into_opts(
                            &ast,
                            &text,
                            interner,
                            0,
                            0,
                            base_globals,
                            &[],
                            defer,
                            scratch,
                            &mut local_code,
                            &mut local_spans,
                        )
                        .ok()?;
                        let retained_ast =
                            if flat.deferred.iter().any(|d| d.lazy_source_span.is_none()) {
                                Some(Arc::new(ast))
                            } else {
                                None
                            };
                        let source_len = text.len();
                        let (retained_text, line_starts) =
                            if flat.deferred.is_empty() && logical == host {
                                if let Some(starts) = compute_ascii_line_starts(&text) {
                                    (String::new(), Some(starts))
                                } else {
                                    (text, None)
                                }
                            } else {
                                (text, None)
                            };
                        Some((
                            logical,
                            PrecompiledFile {
                                text: retained_text,
                                source_len,
                                line_starts,
                                ast: retained_ast,
                                flat,
                                code: local_code,
                                spans: local_spans,
                            },
                        ))
                    })
                    .flatten()
                    .collect()
            });
        self.profile.compile_ns += t0.elapsed().as_nanos() as u64;
        self.precompiled_files.reserve(compiled.len());
        for (logical, pre) in compiled {
            self.precompiled_files.insert(logical, pre);
        }
    }

    /// Decide whether a batch of `len` thunks is expensive enough to amortize `rayon`
    /// thread-pool wakeup + join (~0.7 ms on high-core-count CPUs), given the wall-clock
    /// time `sample_ns` spent evaluating element 0.
    #[inline]
    pub fn should_parallel_force(len: usize, sample_ns: u64) -> bool {
        len >= 1024 || sample_ns.saturating_mul(len.saturating_sub(1) as u64) >= 3_000_000
    }

    pub fn speculative_parallel_force_values(&mut self, vals: &[Value], min_thunks: usize) {
        if vals.len() < min_thunks {
            return;
        }
        let pending_vals: Vec<Value> = vals
            .iter()
            .copied()
            .filter(|v| {
                v.as_thunk()
                    .is_some_and(|tid| self.heap.is_thunk_unevaluated(tid))
            })
            .collect();
        if pending_vals.len() >= min_thunks {
            self.run_parallel_batch(&pending_vals, ParWorkMode::Whnf);
        }
    }

    /// Speculatively force a batch of values deeply using `value_to_json` strictness
    /// (parallelizing nested `import` + `derivationStrict` across lists of packages/options).
    pub fn speculative_parallel_force_json(&mut self, vals: &[Value], min_items: usize) {
        if vals.len() >= min_items {
            self.run_parallel_batch(vals, ParWorkMode::JsonDeep);
        }
    }

    /// Speculatively force a batch of derivation/package values and their `drvPath`/`outPath`
    /// thunks in parallel (accelerating `buildEnv` / `print-dev-env` package lists).
    pub fn speculative_parallel_force_drvs(&mut self, vals: &[Value], min_items: usize) {
        if vals.len() >= min_items {
            self.run_parallel_batch(vals, ParWorkMode::DrvExtract);
        }
    }

    /// Speculatively force a batch of values using `coerce_to_string_opts` strictness
    /// (accelerating nested derivation evaluation inside `buildInputs`, `nativeBuildInputs`,
    /// `args`, and list string coercions). Pre-filters to only items with actual unevaluated
    /// work so plain string lists and already-forced derivations incur zero rayon wakeup.
    pub fn speculative_parallel_force_coerce(
        &mut self,
        vals: &[Value],
        min_items: usize,
        coerce_more: bool,
        copy_to_store: bool,
    ) {
        if vals.len() < min_items {
            return;
        }
        let pending: Vec<Value> = vals
            .iter()
            .copied()
            .filter(|&v| match v.tag() {
                ValueTag::Thunk => self.heap.is_thunk_unevaluated(v.as_thunk().unwrap()),
                ValueTag::AttrSet => {
                    let aid = v.as_attrset().unwrap();
                    self.heap
                        .attrset_get(aid, self.syms.out_path)
                        .is_some_and(|op| {
                            op.as_thunk()
                                .is_some_and(|tid| self.heap.is_thunk_unevaluated(tid))
                        })
                        || self.heap.attrset_get(aid, self.syms.to_string).is_some()
                }
                ValueTag::List if coerce_more => !self.heap.list(v.as_list().unwrap()).is_empty(),
                _ => false,
            })
            .collect();
        if pending.len() >= min_items {
            self.run_parallel_batch(
                &pending,
                ParWorkMode::CoerceStr {
                    coerce_more,
                    copy_to_store,
                },
            );
        }
    }

    fn run_parallel_batch(&mut self, vals: &[Value], mode: ParWorkMode) {
        if vals.len() < 2 {
            return;
        }
        let contexts = std::mem::take(&mut self.heap.contexts);
        let precompiled = std::mem::take(&mut self.precompiled_files);
        let deferred_chunks = std::mem::take(&mut self.deferred_chunks);
        let reusable_arenas = self.heap.take_worker_arenas(64);
        let base_chunks_len = self.chunks.len() as ChunkId;
        let base_sources_len = self.sources.len() as SourceId;
        let shared = ParSharedState::new(
            contexts,
            precompiled,
            deferred_chunks,
            base_chunks_len,
            base_sources_len,
        );
        let ctx = ParContext {
            frozen: self.heap.freeze(),
            interner: &self.interner,
            chunks: &self.chunks,
            code_pool: &self.code_pool,
            chunk_code_range: &self.chunk_code_range,
            chunk_regs_source: &self.chunk_regs_source,
            chunk_curried2: &self.chunk_curried2,
            chunk_idioms: &self.chunk_idioms,
            key_slice_cache: &self.key_slice_cache,
            chunk_const_base: &self.chunk_const_base,
            sources: &self.sources,
            base_chunks_len,
            base_sources_len,
            globals: &self.globals,
            base_globals: &self.base_globals,
            raw_import_cache: &self.raw_import_cache,
            import_cache: &self.import_cache,
            readdir_cache: &self.readdir_cache,
            store_exists_cache: &self.store_exists_cache,
            drv_modulo_cache: &self.drv_modulo_cache,
            pending_drvs: &self.pending_drvs,
            nar_path_cache: &self.nar_path_cache,
            virtual_store_mounts: &self.virtual_store_mounts,
            pending_store_paths: &self.pending_store_paths,
            regex_cache: &self.regex_cache,
            attrset_origins: &self.attrset_origins,
            list_to_attrs_origins: &self.list_to_attrs_origins,
            scoped_chunks: &self.scoped_chunks,
            base_dir: &self.base_dir,
            nix_path: &self.nix_path,
            flake_locks: &self.flake_locks,
            pure_mode: self.pure_eval && !self.allow_impure,
            allowed_pure_roots: &self.allowed_pure_roots,
            syms: self.syms,
            empty_list: self.empty_list,
            empty_attrset: self.empty_attrset,
            call1_thunk_chunk: self.call1_thunk_chunk,
            call2_thunk_chunk: self.call2_thunk_chunk,
            select_attr_thunk_chunk: self.select_attr_thunk_chunk,
            record_drvs: self.record_drvs,
            l15_reader: self.l15_reader.as_ref(),
            #[cfg(feature = "jit")]
            jit: self.jit.as_ref(),
            #[cfg(feature = "jit")]
            val_jit: self.val_jit.as_ref(),
        };
        let out = parallel_force_values(ctx, shared, reusable_arenas, vals, mode);

        // 1. Restore moved shared tables & absorb worker BumpArenas (keeps all direct pointers valid).
        self.heap.contexts = out.contexts;
        self.precompiled_files = out.remaining_precompiled;
        self.deferred_chunks = out.remaining_deferred;
        self.heap.absorb_worker_arenas(out.arenas);

        // 2. Replay parallel-compiled `.nix` modules & deferred chunks in exact global `ChunkId` order.
        for entry in out.published_entries {
            match entry {
                ParPublishEntry::Module(mut block) => {
                    let canon_for_map = block.canon_path.clone();
                    let root_for_map = block.root_chunk;
                    let from_l15 = block.from_l15;
                    let l15_encode_key = if !from_l15
                        && !block.had_deferred
                        && block.source_len >= L15_MIN_SOURCE_BYTES
                        && self.l15_reader.is_some()
                        && is_immutable_store_path(&canon_for_map)
                    {
                        Some(block.canon_str.clone())
                    } else {
                        None
                    };
                    let source_path = if block.canon_str.starts_with('<') {
                        None
                    } else {
                        Some(block.canon_path)
                    };
                    let sid = self.sources.add_with_line_starts(
                        block.canon_str,
                        source_path,
                        block.text,
                        block.line_starts,
                    );
                    debug_assert_eq!(sid, block.source_id);
                    if let Some(ast) = block.ast {
                        self.sources.set_ast(sid, ast);
                    }
                    let code_offset = self.code_pool.len() as u32;
                    self.code_pool.extend_from_slice(&block.code);
                    self.span_pool.extend_from_slice(&block.spans);
                    for (s, e) in &mut block.code_ranges {
                        *s += code_offset;
                        *e += code_offset;
                    }
                    debug_assert_eq!(self.chunks.len() as ChunkId, block.base_chunk_id);
                    let flat = FlatCompiledChunks {
                        chunks: block.chunks,
                        code_ranges: block.code_ranges,
                        root_chunk: block.root_chunk,
                        deferred: Vec::new(),
                    };
                    if from_l15 {
                        self.profile.l15_bc_hits += 1;
                    } else if let Some(cache_key) = l15_encode_key {
                        let blob = encode_flat_program(
                            &flat,
                            &self.code_pool,
                            &self.span_pool,
                            block.base_chunk_id,
                            &self.interner,
                        );
                        self.l15_pending_bc.push((cache_key, blob));
                    }
                    self.load_flat_chunks(flat);
                    self.compiled_root_chunks
                        .entry(canon_for_map)
                        .or_insert(root_for_map);
                    self.profile.files_loaded += 1;
                }
                ParPublishEntry::Deferred(mut block) => {
                    let code_offset = self.code_pool.len() as u32;
                    self.code_pool.extend_from_slice(&block.code);
                    self.span_pool.extend_from_slice(&block.spans);
                    for (s, e) in &mut block.code_ranges {
                        *s += code_offset;
                        *e += code_offset;
                    }
                    let mut chunks_iter = block.chunks.into_iter();
                    let mut ranges_iter = block.code_ranges.into_iter();
                    if let (Some(root_ch), Some(root_range)) =
                        (chunks_iter.next(), ranges_iter.next())
                    {
                        let idx = block.target_chunk_id as usize;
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
                    debug_assert!(
                        chunks_iter.len() == 0
                            || self.chunks.len() as ChunkId == block.base_sub_chunk_id
                    );
                    let sub_base = self.chunks.len();
                    for (ch, range) in chunks_iter.zip(ranges_iter) {
                        let plan = detect_curried2_plan(
                            &ch,
                            &self.code_pool[range.0 as usize..range.1 as usize],
                        );
                        self.chunk_code_range.push(range);
                        self.chunk_regs_source.push((ch.num_regs, ch.source_id));
                        self.chunk_curried2.push(plan);
                        self.chunk_idioms.push(ChunkIdiom::None);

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
                        {
                            self.call_counts.push(0);
                            self.val_jit_fns.push(ValJitSlot::Pending);
                        }
                        self.chunks.push(ch);
                    }
                    self.chunk_idioms[block.target_chunk_id as usize] = detect_chunk_idiom(
                        &self.chunks,
                        &self.code_pool,
                        &self.chunk_code_range,
                        block.target_chunk_id,
                        self.syms.empty_str,
                    );
                    for i in sub_base..self.chunks.len() {
                        self.chunk_idioms[i] = detect_chunk_idiom(
                            &self.chunks,
                            &self.code_pool,
                            &self.chunk_code_range,
                            i as ChunkId,
                            self.syms.empty_str,
                        );
                    }
                }
            }
        }

        // 3. Merge cached parallel imports, derivations, text files, NAR paths, and VFS traces.
        for (raw_path, canon, val) in out.raw_imports {
            self.compiled_root_chunks.remove(&canon);
            self.import_cache.entry(canon).or_insert(val);
            self.raw_import_cache.entry(raw_path).or_insert(val);
        }
        self.profile.l15_rd_hits += out.l15_rd_hits as u32;
        for (dir_path, (from_l15, entries)) in out.new_readdirs {
            if !from_l15
                && self.l15_reader.is_some()
                && is_immutable_store_path(&dir_path)
                && !self.readdir_cache.contains_key(&dir_path)
                && let Some(dir_str) = dir_path.to_str()
            {
                let mut l15_items = Vec::with_capacity(entries.len());
                for &(key, kind_sym) in &entries {
                    let kind_u8 = if kind_sym == self.syms.dir_directory {
                        jix_cache::DIR_KIND_DIRECTORY
                    } else if kind_sym == self.syms.dir_regular {
                        jix_cache::DIR_KIND_REGULAR
                    } else if kind_sym == self.syms.dir_symlink {
                        jix_cache::DIR_KIND_SYMLINK
                    } else {
                        jix_cache::DIR_KIND_UNKNOWN
                    };
                    l15_items.push((self.interner.resolve(key).to_owned(), kind_u8));
                }
                self.l15_pending_rd.push((dir_str.to_owned(), l15_items));
            }
            self.readdir_cache.entry(dir_path).or_insert(entries);
        }
        for (store_path, exists) in out.new_store_exists {
            self.store_exists_cache.entry(store_path).or_insert(exists);
        }
        for (drv_path, mod_hash) in out.new_drv_modulos {
            self.drv_modulo_cache.entry(drv_path).or_insert(mod_hash);
        }
        for pdrv in out.pending_drvs {
            self.pending_drvs
                .entry(pdrv.drv_path.clone())
                .or_insert(pdrv);
        }
        for ptf in out.pending_text_files {
            self.pending_text_files
                .entry(ptf.store_path.clone())
                .or_insert(ptf);
        }
        for (cache_key, (store_path, pending_sp)) in out.new_nar_paths {
            self.nar_path_cache
                .entry(cache_key)
                .or_insert_with(|| store_path.clone());
            self.pending_store_paths
                .entry(store_path)
                .or_insert(pending_sp);
        }
        for (store_path, pending_sp) in out.new_pending_store_paths {
            self.pending_store_paths
                .entry(store_path)
                .or_insert(pending_sp);
        }
        for (lock_id, node_name, val) in out.new_flake_nodes {
            if let Some(state) = self.flake_locks.get_mut(lock_id) {
                state.insert_cached_node(node_name, val);
            }
        }
        if let Some(ref mut vfs) = self.vfs_trace {
            for p in out.traced_store_files {
                vfs.record_immutable_store_file(&p);
            }
            for p in out.traced_local_files {
                let _ = vfs.read_bytes(&p);
            }
            for d in out.traced_store_dirs {
                vfs.record_immutable_store_dir(&d);
            }
            for d in out.traced_local_dirs {
                let _ = vfs.read_dir_entries(&d);
            }
        }
        for (aid, orig) in out.origins {
            self.record_attrset_origin(aid, orig);
        }
        for (aid, elem_origins) in out.list_to_attrs_origins {
            let slot = self.list_to_attrs_origins.len() as u32;
            self.list_to_attrs_origins.push(elem_origins);
            self.record_attrset_origin(aid, AttrSetOrigin::per_key_value_attr(slot));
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

    #[inline(always)]
    fn alloc_regs(&mut self, num_regs: usize) -> usize {
        let base = self.reg_top;
        let new_top = base + num_regs;
        if new_top > self.reg_stack.len() {
            let cap = new_top.max(self.reg_stack.len().saturating_mul(2).max(4096));
            self.reg_stack.resize(cap, Value::null());
        }
        self.reg_top = new_top;
        base
    }

    #[cold]
    #[inline(never)]
    fn finish_claimed_special_thunk(
        &mut self,
        tid: ThunkId,
        chunk_id: ChunkId,
    ) -> Result<Value, EvalError> {
        let eval_res = if chunk_id == self.call1_thunk_chunk {
            let uvs = self.heap.thunk_upvalues(tid);
            let (f, a) = (uvs[0], uvs[1]);
            self.call_value(f, a, Span::default(), 0)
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
            if self.deferred_chunks.contains_key(&chunk_id)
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
                            return Err(e);
                        }
                    }
                } else {
                    v
                };
                self.heap.finish_thunk_unsync(tid, whnf);
                Ok(whnf)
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
                Err(e)
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn unwind_frames_on_err(
        &mut self,
        entry_frames: usize,
        active_thunk: Option<ThunkId>,
        mut err: EvalError,
    ) -> EvalError {
        if let Some(tid) = active_thunk {
            self.heap.reset_thunk_on_error_unsync(tid);
        }
        while self.frames.len() > entry_frames {
            let f = self.frames.pop().unwrap();
            self.with_stack.truncate(f.saved_with_len);
            self.with_base = f.saved_with_base;
            self.with_slice_cache = f.saved_with_cache;
            if f.is_call {
                err.push_trace(StackFrameInfo {
                    description: "while calling a function".into(),
                    source_id: f.source_id,
                    span: self.span_pool[f.call_pc],
                });
            }
            if let Some(tid) = f.saved_thunk {
                self.heap.reset_thunk_on_error_unsync(tid);
            }
        }
        err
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
        let base = self.alloc_regs(num_regs);
        if self.debug_mode {
            self.reg_stack[base..base + num_regs].fill(Value::null());
        }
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
        let entry_frames = self.frames.len();
        let mut active_thunk: Option<ThunkId> = None;
        let result = match self.exec_loop_inner(
            chunk_id,
            source_id,
            base,
            frame_upvalues,
            fused_cleanup_len,
            entry_frames,
            &mut active_thunk,
        ) {
            Ok(v) => Ok(v),
            Err(e) => Err(self.unwind_frames_on_err(entry_frames, active_thunk, e)),
        };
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
        self.reg_top = base;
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

    #[allow(clippy::too_many_arguments)]
    fn exec_loop_inner(
        &mut self,
        mut chunk_id: ChunkId,
        mut source_id: SourceId,
        mut base: usize,
        mut frame_upvalues: FrameUpvalues,
        mut fused_tail_base: usize,
        entry_frames: usize,
        active_thunk: &mut Option<ThunkId>,
    ) -> Result<Value, EvalError> {
        let mut pc: usize = self.chunk_code_range[chunk_id as usize].0 as usize;
        let mut tail_calls: u32 = 0;
        const MAX_TAIL_CALLS: u32 = 250_000;
        const MAX_CALL_DEPTH: usize = 16_384;
        let fast_frames = !self.debug_mode && self.profiler.is_none();

        macro_rules! finish_return {
            ($ret_val:expr) => {{
                let mut res = $ret_val;
                if let Some(tid) = *active_thunk {
                    if res.is_thunk() {
                        res = self.force(res)?;
                    }
                    self.heap.finish_thunk_unsync(tid, res);
                    *active_thunk = None;
                }
                if self.frames.len() == entry_frames {
                    return Ok(res);
                }
                let caller = self.frames.pop().unwrap();
                self.reg_top = base;
                self.with_stack.truncate(caller.saved_with_len);
                self.with_base = caller.saved_with_base;
                self.with_slice_cache = caller.saved_with_cache;
                self.fused_upvalues.truncate(fused_tail_base);
                chunk_id = caller.chunk_id;
                source_id = caller.source_id;
                pc = caller.pc;
                base = caller.base;
                frame_upvalues = caller.frame_upvalues;
                fused_tail_base = caller.fused_tail_base;
                *active_thunk = caller.saved_thunk;
                self.reg_stack[base + caller.dst_reg as usize] = res;
                tail_calls = 0;
            }};
        }

        macro_rules! force_val_into_dst {
            ($val:expr, $dst:expr, $op_pc:expr) => {{
                let v = $val;
                if !v.is_thunk() {
                    self.reg_stack[base + $dst as usize] = v;
                } else if fast_frames {
                    let tid = v.as_thunk().unwrap();
                    match self.heap.try_claim_thunk_unsync(tid, self.thread_id) {
                        ThunkClaim::AlreadyEvaluated(w) => {
                            self.reg_stack[base + $dst as usize] = w;
                        }
                        ThunkClaim::Claimed {
                            chunk_id: tchunk, ..
                        } => {
                            let (ts, te) = self.chunk_code_range[tchunk as usize];
                            if tchunk != self.call1_thunk_chunk
                                && tchunk != self.call2_thunk_chunk
                                && tchunk != self.select_attr_thunk_chunk
                                && ts != te
                            {
                                if self.frames.len() >= MAX_CALL_DEPTH {
                                    self.heap.reset_thunk_on_error_unsync(tid);
                                    let span = self.span_pool[$op_pc];
                                    return Err(EvalError::runtime(
                                        RuntimeErrorKind::InfiniteRecursion,
                                        "infinite recursion encountered (max call depth exceeded)",
                                        source_id,
                                        span,
                                    ));
                                }
                                let (t_regs, t_source) = self.chunk_regs_source[tchunk as usize];
                                self.frames.push(SavedFrame {
                                    chunk_id,
                                    source_id,
                                    pc,
                                    base,
                                    dst_reg: $dst,
                                    frame_upvalues,
                                    saved_with_base: self.with_base,
                                    saved_with_len: self.with_stack.len(),
                                    saved_with_cache: self.with_slice_cache,
                                    fused_tail_base,
                                    saved_thunk: *active_thunk,
                                    is_call: false,
                                    call_pc: $op_pc,
                                });
                                let next_base = self.alloc_regs(t_regs as usize);
                                self.with_base = self.with_stack.len();
                                self.with_slice_cache = None;
                                if self.heap.thunk_has_with_stack(tid) {
                                    let ws = self.heap.thunk_with_stack(tid);
                                    self.with_stack.extend_from_slice(ws);
                                }
                                chunk_id = tchunk;
                                source_id = t_source;
                                base = next_base;
                                frame_upvalues = FrameUpvalues::Thunk(tid);
                                *active_thunk = Some(tid);
                                fused_tail_base = self.fused_upvalues.len();
                                pc = ts as usize;
                                tail_calls = 0;
                                continue;
                            } else {
                                let forced = self.finish_claimed_special_thunk(tid, tchunk)?;
                                self.reg_stack[base + $dst as usize] = forced;
                            }
                        }
                        ThunkClaim::Cycle | ThunkClaim::Blackholed => {
                            let span = self.span_pool[$op_pc];
                            return Err(EvalError::runtime(
                                RuntimeErrorKind::InfiniteRecursion,
                                "infinite recursion encountered",
                                source_id,
                                span,
                            ));
                        }
                        ThunkClaim::Contended { .. } => unreachable!(),
                    }
                } else {
                    let forced = self.force(v)?;
                    self.reg_stack[base + $dst as usize] = forced;
                }
            }};
        }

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
                            let cache_idx = self.chunk_const_base[chunk_id as usize] + idx as usize;
                            if let KeySliceEntry::Path(pid) = self.key_slice_cache[cache_idx] {
                                Value::path(pid)
                            } else {
                                self.exec_load_const_path(cache_idx, text, is_home, source_id)
                            }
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
                        | Constant::CapturePlan(_)
                        | Constant::LazyAttrTemplate(_) => {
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
                    force_val_into_dst!(v, dst, op_pc);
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
                    let mut fanned_out = false;
                    let len_usize = len as usize;
                    let s_base = base + start as usize;
                    for i in 0..len_usize {
                        let v = self.reg_stack[s_base + i];
                        if let Some(sid) = v.as_plain_string() {
                            buf.push_str(self.interner.resolve(sid));
                        } else if let Some((s, pctx)) = self.heap.get_str(v, &self.interner) {
                            buf.push_str(s);
                            ctx = self.heap.contexts.merge(ctx, pctx);
                        } else {
                            let span = self.span_pool[op_pc];
                            let probe = !fanned_out && len_usize - i >= 2;
                            let t0 = probe.then(std::time::Instant::now);
                            match self.coerce_to_string(v, false, span, source_id) {
                                Ok((part, pctx)) => {
                                    buf.push_str(&part);
                                    ctx = self.heap.contexts.merge(ctx, pctx);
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
                                            .to_vec();
                                        self.speculative_parallel_force_coerce(
                                            &rem, 2, false, true,
                                        );
                                    }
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
                    let res = self.heap.make_str(&buf, ctx, &self.interner);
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
                    let v = self.exec_concat_paths(base, op_pc, source_id, start, len, is_home)?;
                    self.reg_stack[base + dst as usize] = v;
                }

                // --- Lists ---
                Op::MakeList { dst, start, len } => {
                    if len == 0 {
                        self.reg_stack[base + dst as usize] = self.empty_list;
                    } else {
                        let s = base + start as usize;
                        if len >= 24
                            || (len >= 6
                                && self.reg_stack[s].as_path().is_some_and(|pid| {
                                    let p = self.heap.path(pid);
                                    p.ends_with(".nix") && p.starts_with("/nix/store/")
                                }))
                        {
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
                        self.init_static_attrset_key_cache(chunk_id, keys_const, cache_idx);
                    }
                    let s = base + vals_start as usize;
                    let vals = &self.reg_stack[s..s + len as usize];
                    let aid = match &self.key_slice_cache[cache_idx] {
                        KeySliceEntry::Sorted(ks) => self.heap.alloc_attrset_with_keys(*ks, vals),
                        KeySliceEntry::Permuted { keys, perm } => self
                            .heap
                            .alloc_attrset_with_keys_permuted(*keys, vals, perm),
                        KeySliceEntry::Uninit | KeySliceEntry::Path(_) => unreachable!(),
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
                Op::MakeLazyAttrSet {
                    dst,
                    keys_const,
                    template_const,
                } => {
                    let v = self.exec_make_lazy_attrset(
                        chunk_id,
                        source_id,
                        base,
                        frame_upvalues,
                        keys_const,
                        template_const,
                    );
                    self.reg_stack[base + dst as usize] = v;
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
                    let wic_idx = ((op_pc >> 11) ^ op_pc) & 2047;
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
                        if let Some(v) =
                            self.heap
                                .attrset_get_pic(aid, name, &mut self.with_ic[wic_idx])
                        {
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
                Op::JumpIfNotHasAttr { set, key, offset } => {
                    let sv = self.reg_stack[base + set as usize];
                    let v = if sv.is_thunk() { self.force(sv)? } else { sv };
                    let has = match v.as_attrset() {
                        Some(aid) => self.heap.attrset_get(aid, key).is_some(),
                        None => false,
                    };
                    if !has {
                        pc = (pc as isize + offset as isize) as usize;
                    }
                }
                Op::JumpIfNeqStr { lhs, rhs, offset } => {
                    let lv = self.reg_stack[base + lhs as usize];
                    let v = if lv.is_thunk() { self.force(lv)? } else { lv };
                    let eq = if let Some(sid) = v.as_plain_string() {
                        sid == rhs
                    } else if let Some((s, _)) = self.heap.get_str(v, &self.interner) {
                        s == self.interner.resolve(rhs)
                    } else {
                        false
                    };
                    if !eq {
                        pc = (pc as isize + offset as isize) as usize;
                    }
                }
                Op::JumpIfNotTag { src, tag, offset } => {
                    let sv = self.reg_stack[base + src as usize];
                    let v = if sv.is_thunk() { self.force(sv)? } else { sv };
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
                    let f_raw = self.reg_stack[base + callee as usize];
                    let f = if let Some(tid) = f_raw.as_thunk()
                        && let Some(ev) = self.heap.thunk_evaluated_value(tid)
                    {
                        ev
                    } else {
                        f_raw
                    };
                    let a = self.reg_stack[base + arg as usize];
                    if fast_frames && let Some(cid) = f.as_closure() {
                        let next_chunk = self.heap.closure_chunk(cid);
                        let delegate_idiom = self.chunk_idioms[next_chunk as usize].is_unary();
                        let delegate_jit = delegate_idiom || {
                            #[cfg(feature = "jit")]
                            {
                                const HOT_JIT_THRESHOLD: u32 = 16;
                                const VALUE_JIT_THRESHOLD: u32 = 1_500;
                                let c = &mut self.call_counts[next_chunk as usize];
                                *c = c.saturating_add(1);
                                (!self.val_jit_in_fallback
                                    && (matches!(
                                        self.val_jit_fns[next_chunk as usize],
                                        ValJitSlot::Compiled(_)
                                    ) || (*c == VALUE_JIT_THRESHOLD
                                        && matches!(
                                            self.val_jit_fns[next_chunk as usize],
                                            ValJitSlot::Pending
                                        ))))
                                    || (*c == HOT_JIT_THRESHOLD)
                                    || (*c > HOT_JIT_THRESHOLD
                                        && self
                                            .jit
                                            .as_ref()
                                            .is_some_and(|j| j.get(next_chunk).is_some()))
                            }
                            #[cfg(not(feature = "jit"))]
                            {
                                false
                            }
                        };
                        if !delegate_jit {
                            if self.frames.len() >= MAX_CALL_DEPTH {
                                let span = self.span_pool[op_pc];
                                return Err(EvalError::runtime(
                                    RuntimeErrorKind::InfiniteRecursion,
                                    "infinite recursion encountered (max call depth exceeded)",
                                    source_id,
                                    span,
                                ));
                            }
                            let (next_regs_u16, next_source_id) =
                                self.chunk_regs_source[next_chunk as usize];
                            self.frames.push(SavedFrame {
                                chunk_id,
                                source_id,
                                pc,
                                base,
                                dst_reg: dst,
                                frame_upvalues,
                                saved_with_base: self.with_base,
                                saved_with_len: self.with_stack.len(),
                                saved_with_cache: self.with_slice_cache,
                                fused_tail_base,
                                saved_thunk: *active_thunk,
                                is_call: true,
                                call_pc: op_pc,
                            });
                            let next_base = self.alloc_regs(next_regs_u16 as usize);
                            if next_regs_u16 > 0 {
                                self.reg_stack[next_base] = a;
                            }
                            self.with_base = self.with_stack.len();
                            self.with_slice_cache = None;
                            let ws = self.heap.closure_with_stack(cid);
                            if !ws.is_empty() {
                                self.with_stack.extend_from_slice(ws);
                            }
                            chunk_id = next_chunk;
                            source_id = next_source_id;
                            base = next_base;
                            frame_upvalues = FrameUpvalues::Closure(cid);
                            *active_thunk = None;
                            fused_tail_base = self.fused_upvalues.len();
                            pc = self.chunk_code_range[next_chunk as usize].0 as usize;
                            tail_calls = 0;
                            continue;
                        }
                    }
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
                        let delegate_val_jit =
                            (fast_frames && self.chunk_idioms[next_chunk as usize].is_unary()) || {
                                #[cfg(feature = "jit")]
                                {
                                    const VALUE_JIT_THRESHOLD: u32 = 1_500;
                                    if fast_frames
                                        && next_chunk != chunk_id
                                        && !self.val_jit_in_fallback
                                        && self.val_jit_depth < 64
                                    {
                                        let c = &mut self.call_counts[next_chunk as usize];
                                        *c = c.saturating_add(1);
                                        matches!(
                                            self.val_jit_fns[next_chunk as usize],
                                            ValJitSlot::Compiled(_)
                                        ) || (*c == VALUE_JIT_THRESHOLD
                                            && matches!(
                                                self.val_jit_fns[next_chunk as usize],
                                                ValJitSlot::Pending
                                            ))
                                    } else {
                                        false
                                    }
                                }
                                #[cfg(not(feature = "jit"))]
                                {
                                    false
                                }
                            };
                        if delegate_val_jit {
                            let span = self.span_pool[op_pc];
                            let res = self.call_value(f, a, span, source_id)?;
                            finish_return!(res);
                            continue;
                        }
                        let (next_regs_u16, next_source_id) =
                            self.chunk_regs_source[next_chunk as usize];
                        if self.debug_mode {
                            let call_span = self.span_pool[op_pc];
                            self.debug_on_tail_call(next_chunk, next_source_id, call_span);
                        }
                        let next_regs = next_regs_u16 as usize;
                        let needed = base + next_regs;
                        if needed > self.reg_stack.len() {
                            let cap = needed.max(self.reg_stack.len().saturating_mul(2));
                            self.reg_stack.resize(cap, Value::null());
                        }
                        self.reg_top = needed;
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
                        let res = self.call_value(f, a, span, source_id)?;
                        finish_return!(res);
                    }
                }
                Op::Call2 {
                    dst,
                    callee,
                    arg1,
                    arg2,
                } => {
                    let f_raw = self.reg_stack[base + callee as usize];
                    let f = if let Some(tid) = f_raw.as_thunk()
                        && let Some(ev) = self.heap.thunk_evaluated_value(tid)
                    {
                        ev
                    } else {
                        f_raw
                    };
                    let a1 = self.reg_stack[base + arg1 as usize];
                    let a2 = self.reg_stack[base + arg2 as usize];
                    if fast_frames
                        && let Some(cid) = f.as_closure()
                        && let outer_chunk = self.heap.closure_chunk(cid)
                        && let Some(ref plan) = self.chunk_curried2[outer_chunk as usize]
                    {
                        let inner_chunk = plan.inner_chunk;
                        let delegate_jit = self.chunk_idioms[inner_chunk as usize].is_unary() || {
                            #[cfg(feature = "jit")]
                            {
                                const VALUE_JIT_THRESHOLD: u32 = 1_500;
                                if !self.val_jit_in_fallback
                                    && self.val_jit_depth < 64
                                    && self.heap.closure_with_stack(cid).is_empty()
                                {
                                    let c = &mut self.call_counts[inner_chunk as usize];
                                    *c = c.saturating_add(1);
                                    matches!(
                                        self.val_jit_fns[inner_chunk as usize],
                                        ValJitSlot::Compiled(_)
                                    ) || (*c == VALUE_JIT_THRESHOLD
                                        && matches!(
                                            self.val_jit_fns[inner_chunk as usize],
                                            ValJitSlot::Pending
                                        ))
                                } else {
                                    false
                                }
                            }
                            #[cfg(not(feature = "jit"))]
                            {
                                false
                            }
                        };
                        if !delegate_jit {
                            if self.frames.len() >= MAX_CALL_DEPTH {
                                let span = self.span_pool[op_pc];
                                return Err(EvalError::runtime(
                                    RuntimeErrorKind::InfiniteRecursion,
                                    "infinite recursion encountered (max call depth exceeded)",
                                    source_id,
                                    span,
                                ));
                            }
                            let new_fused_base = self.fused_upvalues.len();
                            let outer_uvs = self.heap.closure_upvalues(cid);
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
                            self.frames.push(SavedFrame {
                                chunk_id,
                                source_id,
                                pc,
                                base,
                                dst_reg: dst,
                                frame_upvalues,
                                saved_with_base: self.with_base,
                                saved_with_len: self.with_stack.len(),
                                saved_with_cache: self.with_slice_cache,
                                fused_tail_base,
                                saved_thunk: *active_thunk,
                                is_call: true,
                                call_pc: op_pc,
                            });
                            let next_base = self.alloc_regs(next_regs_u16 as usize);
                            if next_regs_u16 > 0 {
                                self.reg_stack[next_base] = a2;
                            }
                            self.with_base = self.with_stack.len();
                            self.with_slice_cache = None;
                            let ws = self.heap.closure_with_stack(cid);
                            if !ws.is_empty() {
                                self.with_stack.extend_from_slice(ws);
                            }
                            chunk_id = inner_chunk;
                            source_id = next_source_id;
                            base = next_base;
                            frame_upvalues = FrameUpvalues::Fused(new_fused_base, cid);
                            *active_thunk = None;
                            fused_tail_base = new_fused_base;
                            pc = self.chunk_code_range[inner_chunk as usize].0 as usize;
                            tail_calls = 0;
                            continue;
                        }
                    }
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
                        && !self.chunk_idioms[plan.inner_chunk as usize].is_unary()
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
                        let needed = base + next_regs;
                        if needed > self.reg_stack.len() {
                            let cap = needed.max(self.reg_stack.len().saturating_mul(2));
                            self.reg_stack.resize(cap, Value::null());
                        }
                        self.reg_top = needed;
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
                        let res = self.call_value2(f, a1, a2, span, source_id)?;
                        finish_return!(res);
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
                    let ret = self.reg_stack[base + src as usize];
                    finish_return!(ret);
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
                            if force {
                                force_val_into_dst!(val, dst, op_pc);
                            } else {
                                self.reg_stack[base + dst as usize] = val;
                            }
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
                            force_val_into_dst!(val, dst, op_pc);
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
                            .attrset_contains_key_pic(aid, key, &mut self.ic_table[ic_idx])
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
        let plan: Arc<[DynAttrEntry]> =
            match &self.chunks[chunk_id as usize].constants[plan_const as usize] {
                Constant::DynAttrPlan(p) => Arc::clone(p),
                _ => unreachable!(),
            };
        let s = base + regs_start as usize;
        // Zero-alloc fast path for single-key `{ ${k} = v; }` (vast majority of `lib/modules.nix`!).
        if plan.len() == 1 && plan[0].path.len() == 1 {
            let entry = &plan[0];
            let val = self.reg_stack[s + entry.val_offset as usize];
            let key = match entry.path[0] {
                AttrKeyStep::Static(sym) => sym,
                AttrKeyStep::Dynamic(off) => {
                    let kv = self.force(self.reg_stack[s + off as usize])?;
                    if kv.is_null() {
                        return Ok(self.empty_attrset);
                    }
                    self.expect_string(kv, entry.span, source_id)?.0
                }
            };
            return Ok(Value::attrset(
                self.heap
                    .alloc_attrset_sorted(&[AttrEntry { key, value: val }]),
            ));
        }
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

    #[inline(never)]
    fn exec_load_const_path(
        &mut self,
        cache_idx: usize,
        text: StringId,
        is_home: bool,
        source_id: SourceId,
    ) -> Value {
        let raw = self.interner.resolve(text).to_owned();
        let resolved = self.resolve_path_literal(&raw, is_home, source_id);
        let pid = self.heap.alloc_path(&resolved);
        if !is_home
            && self
                .sources
                .get(source_id)
                .and_then(|s| s.path.as_ref())
                .is_some()
        {
            self.key_slice_cache[cache_idx] = KeySliceEntry::Path(pid);
        }
        Value::path(pid)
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
            let table = match &self.chunks[chunk_id as usize].constants[table_const as usize] {
                Constant::FormalTable(t) => t.as_slice(),
                _ => unreachable!(),
            };

            if ellipsis && self.heap.attrset_len(aid) > table.len().saturating_mul(4) + 16 {
                // Large attrset (e.g. `pkgs` or overlay `pkgs // patch`) passed to a small
                // `{ lib, ... }:` lambda: direct O(1) hash/overlay lookup avoids scanning
                // thousands of ignored keys AND avoids materializing overlays!
                for entry in table {
                    if let Some(val) = self.heap.attrset_get(aid, entry.name) {
                        self.reg_stack[base + entry.dst_reg as usize] = val;
                        if let FormalDefault::Thunk(flag_reg) = entry.default {
                            self.reg_stack[base + flag_reg as usize] = Value::bool(false);
                        }
                    } else {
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
            } else {
                let keys = self.heap.attrset_keys(aid);
                let vals = self.heap.attrset_values(aid);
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
    fn init_static_attrset_key_cache(
        &mut self,
        chunk_id: ChunkId,
        keys_const: u32,
        cache_idx: usize,
    ) {
        let keys = match &self.chunks[chunk_id as usize].constants[keys_const as usize] {
            Constant::KeyList(ks) => ks.as_slice(),
            _ => unreachable!(),
        };
        let is_sorted = keys.windows(2).all(|w| w[0] < w[1]);
        if is_sorted {
            let interned = self.heap.intern_key_slice(keys);
            self.key_slice_cache[cache_idx] = KeySliceEntry::Sorted(interned);
        } else {
            let mut pairs: Vec<(StringId, u16)> = keys
                .iter()
                .enumerate()
                .map(|(i, &k)| (k, i as u16))
                .collect();
            pairs.sort_unstable_by_key(|&(k, _)| k);
            let sorted_keys: Vec<StringId> = pairs.iter().map(|&(k, _)| k).collect();
            let perm: Box<[u16]> = pairs.iter().map(|&(_, idx)| idx).collect();
            let interned = self.heap.intern_key_slice(&sorted_keys);
            self.key_slice_cache[cache_idx] = KeySliceEntry::Permuted {
                keys: interned,
                perm,
            };
        }
    }

    #[cold]
    #[inline(never)]
    fn exec_make_lazy_attrset(
        &mut self,
        chunk_id: ChunkId,
        source_id: SourceId,
        base: usize,
        frame_upvalues: FrameUpvalues,
        keys_const: u32,
        template_const: u32,
    ) -> Value {
        let cache_idx = self.chunk_const_base[chunk_id as usize] + keys_const as usize;
        if matches!(self.key_slice_cache[cache_idx], KeySliceEntry::Uninit) {
            let keys = match &self.chunks[chunk_id as usize].constants[keys_const as usize] {
                Constant::KeyList(ks) => ks.as_slice(),
                _ => unreachable!(),
            };
            debug_assert!(keys.windows(2).all(|w| w[0] < w[1]));
            let interned = self.heap.intern_key_slice(keys);
            self.key_slice_cache[cache_idx] = KeySliceEntry::Sorted(interned);
        }
        let key_table = match &self.key_slice_cache[cache_idx] {
            KeySliceEntry::Sorted(kt) => *kt,
            _ => unreachable!(),
        };
        let ws = self.current_with_slice();
        let (base_chunk_id, uvs_len, stack_buf, heap_buf) = {
            let tmpl = match &self.chunks[chunk_id as usize].constants[template_const as usize] {
                Constant::LazyAttrTemplate(t) => t,
                _ => unreachable!(),
            };
            let parent_uvs: &[Value] = match frame_upvalues {
                FrameUpvalues::Closure(cid) => self.heap.closure_upvalues(cid),
                FrameUpvalues::Thunk(tid) => self.heap.thunk_upvalues(tid),
                FrameUpvalues::Fused(start, _) => &self.fused_upvalues[start..],
                FrameUpvalues::None => &[],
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
            (tmpl.base_chunk_id, len, stack_buf, heap_buf)
        };
        let uvs = if uvs_len <= stack_buf.len() {
            &stack_buf[..uvs_len]
        } else {
            &heap_buf
        };
        let aid = self
            .heap
            .alloc_lazy_attrset(key_table, base_chunk_id, uvs, ws);
        if self
            .sources
            .get(source_id)
            .and_then(|f| f.path.as_ref())
            .is_some()
        {
            self.record_attrset_origin(aid, AttrSetOrigin::static_lit(chunk_id, keys_const));
        }
        Value::attrset(aid)
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn try_call_int_jit(
        &mut self,
        cid: ClosureId,
        chunk_id: ChunkId,
        arg_int: i64,
        cnt: u32,
    ) -> Result<Option<Value>, EvalError> {
        const HOT_JIT_THRESHOLD: u32 = 16;
        // `Op::Call` delegates at `*c == HOT_JIT_THRESHOLD` and `apply_inner` increments once more
        // (`HOT_JIT_THRESHOLD + 1`), so accept both to ensure compilation triggers on either path.
        let compiled = if cnt == HOT_JIT_THRESHOLD || cnt == HOT_JIT_THRESHOLD + 1 {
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
                    return Ok(Some(if cfn.returns_bool {
                        Value::bool(res != 0)
                    } else {
                        Value::int_inline(res)
                    }));
                }
            }
        }
        Ok(None)
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn try_call_value_jit_raw(
        &mut self,
        chunk_id: ChunkId,
        uvs: &[Value],
        arg: Value,
    ) -> Option<Value> {
        let vfn = match self.val_jit_fns[chunk_id as usize] {
            ValJitSlot::Compiled(f) => f,
            ValJitSlot::Ineligible => return None,
            ValJitSlot::Pending => {
                let compiled = if !self.scoped_chunks.contains(&chunk_id) {
                    let (cs, ce) = self.chunk_code_range[chunk_id as usize];
                    let code = &self.code_pool[cs as usize..ce as usize];
                    let ch = &self.chunks[chunk_id as usize];
                    if jix_jit::ValueJitEngine::is_candidate(ch, code) {
                        if !self.val_jit_init_attempted {
                            self.val_jit_init_attempted = true;
                            self.val_jit = jix_jit::ValueJitEngine::new().ok();
                        }
                        self.val_jit.as_mut().and_then(|j| j.try_compile(ch, code))
                    } else {
                        None
                    }
                } else {
                    None
                };
                self.val_jit_fns[chunk_id as usize] = match compiled {
                    Some(f) => ValJitSlot::Compiled(f),
                    None => ValJitSlot::Ineligible,
                };
                compiled?
            }
        };
        let prev_source = self.val_jit_cur_source_id;
        self.val_jit_cur_source_id = self.chunk_regs_source[chunk_id as usize].1;
        self.val_jit_depth += 1;
        let res = jix_jit::ValueJitEngine::call_value_fn(vfn, self, uvs, arg);
        self.val_jit_depth -= 1;
        self.val_jit_cur_source_id = prev_source;
        res
    }

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn try_call_value_jit(
        &mut self,
        cid: ClosureId,
        chunk_id: ChunkId,
        arg: Value,
    ) -> Option<Value> {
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

    #[cfg(feature = "jit")]
    #[inline(never)]
    fn try_call_curried2_value_jit(
        &mut self,
        cid: ClosureId,
        outer_chunk: ChunkId,
        arg1: Value,
        arg2: Value,
    ) -> Option<Value> {
        let plan = self.chunk_curried2[outer_chunk as usize].as_ref()?;
        let inner_chunk = plan.inner_chunk;
        let outer_uvs = self.heap.closure_upvalues(cid);
        let uv_len = plan.sources.len();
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
            for &src in &plan.sources {
                let v = if (src & 0x8000) != 0 {
                    outer_uvs[(src & 0x7FFF) as usize]
                } else {
                    arg1
                };
                uv_heap.push(v);
            }
            &uv_heap
        };
        self.try_call_value_jit_raw(inner_chunk, uvs, arg2)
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

    /// Check without side effects whether `val` resolves to the exact unapplied `expected` builtin
    /// (unwrapping evaluated thunks and `inherit (builtins) ...` attr-select thunks).
    #[inline]
    pub(crate) fn is_builtin_val(&self, mut val: Value, expected: BuiltinId) -> bool {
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

    /// Execute a recognized pure `nixpkgs` `lib` idiom (`hasPrefix` / `hasSuffix`) directly in Rust
    /// when both arguments force to Nix strings (zero allocation, zero interning, 100% exact Nix
    /// evaluation order & semantics; returns `None` to fall back cleanly on any non-string/error).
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
                // Upstream `substring 0 (stringLength pref) str == pref` forces `pref` BEFORE `str`.
                let pat = if pat_raw.is_thunk() {
                    self.force(pat_raw).ok()?
                } else {
                    pat_raw
                };
                if pat.tag() != ValueTag::String {
                    return None;
                }
                let s_val = if arg.is_thunk() {
                    self.force(arg).ok()?
                } else {
                    arg
                };
                if s_val.tag() != ValueTag::String {
                    return None;
                }
                let (ps, _) = self.heap.get_str(pat, &self.interner)?;
                let (ss, _) = self.heap.get_str(s_val, &self.interner)?;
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
                // Upstream `lenContent >= lenSuffix && ...` forces `content` (`arg`) BEFORE `suffix` (`pat`).
                let s_val = if arg.is_thunk() {
                    self.force(arg).ok()?
                } else {
                    arg
                };
                if s_val.tag() != ValueTag::String {
                    return None;
                }
                let pat = if pat_raw.is_thunk() {
                    self.force(pat_raw).ok()?
                } else {
                    pat_raw
                };
                if pat.tag() != ValueTag::String {
                    return None;
                }
                let (ps, _) = self.heap.get_str(pat, &self.interner)?;
                let (ss, _) = self.heap.get_str(s_val, &self.interner)?;
                Some(Value::bool(ss.as_bytes().ends_with(ps.as_bytes())))
            }
            ChunkIdiom::HasPrefixPartial { getter_uv, pat_uv } => {
                let getter_raw = *uvs.get(getter_uv as usize)?;
                let getter = if getter_raw.is_thunk() {
                    self.force(getter_raw).ok()?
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
                    self.force(start_raw).ok()?
                } else {
                    start_raw
                };
                if self.heap.get_int(start_v) != Some(0) {
                    return None;
                }
                let len_v = if len_raw.is_thunk() {
                    self.force(len_raw).ok()?
                } else {
                    len_raw
                };
                let expected_len = self.heap.get_int(len_v)?;
                let pat_raw = *uvs.get(pat_uv as usize)?;
                let pat = if pat_raw.is_thunk() {
                    self.force(pat_raw).ok()?
                } else {
                    pat_raw
                };
                if pat.tag() != ValueTag::String {
                    return None;
                }
                let s_val = if arg.is_thunk() {
                    self.force(arg).ok()?
                } else {
                    arg
                };
                if s_val.tag() != ValueTag::String {
                    return None;
                }
                let (ps, _) = self.heap.get_str(pat, &self.interner)?;
                if ps.len() as i64 != expected_len {
                    return None;
                }
                let (ss, _) = self.heap.get_str(s_val, &self.interner)?;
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
                // Upstream `lenContent >= lenSuffix && ...` forces `content` (`arg`) BEFORE `lenSuffix`.
                let s_val = if arg.is_thunk() {
                    self.force(arg).ok()?
                } else {
                    arg
                };
                if s_val.tag() != ValueTag::String {
                    return None;
                }
                let len_v = if len_raw.is_thunk() {
                    self.force(len_raw).ok()?
                } else {
                    len_raw
                };
                let expected_len = self.heap.get_int(len_v)?;
                let pat = if pat_raw.is_thunk() {
                    self.force(pat_raw).ok()?
                } else {
                    pat_raw
                };
                if pat.tag() != ValueTag::String {
                    return None;
                }
                let (ps, _) = self.heap.get_str(pat, &self.interner)?;
                if ps.len() as i64 != expected_len {
                    return None;
                }
                let (ss, _) = self.heap.get_str(s_val, &self.interner)?;
                Some(Value::bool(ss.as_bytes().ends_with(ps.as_bytes())))
            }
            ChunkIdiom::OuterHasPrefix { .. } | ChunkIdiom::OuterHasSuffix { .. } => None,
            ChunkIdiom::Identity => Some(arg),
            ChunkIdiom::Const { uv } => uvs.get(uv as usize).copied(),
            ChunkIdiom::Optional { cond_uv } => {
                let c_raw = *uvs.get(cond_uv as usize)?;
                let c = if c_raw.is_thunk() {
                    self.force(c_raw).ok()?
                } else {
                    c_raw
                };
                match c.as_bool()? {
                    true => Some(Value::list(self.heap.alloc_list(&[arg]))),
                    false => Some(self.empty_list),
                }
            }
            ChunkIdiom::OptionalString { cond_uv } => {
                let c_raw = *uvs.get(cond_uv as usize)?;
                let c = if c_raw.is_thunk() {
                    self.force(c_raw).ok()?
                } else {
                    c_raw
                };
                match c.as_bool()? {
                    true => Some(arg),
                    false => Some(Value::string_plain(self.syms.empty_str)),
                }
            }
            ChunkIdiom::OptionalAttrs { cond_uv } => {
                let c_raw = *uvs.get(cond_uv as usize)?;
                let c = if c_raw.is_thunk() {
                    self.force(c_raw).ok()?
                } else {
                    c_raw
                };
                match c.as_bool()? {
                    true => Some(arg),
                    false => Some(self.empty_attrset),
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
        let idiom = self.chunk_idioms[outer_chunk as usize];
        let (is_prefix, ss_uv, sl_uv) = match idiom {
            ChunkIdiom::OuterHasPrefix { ss_uv, sl_uv } => (true, ss_uv, sl_uv),
            ChunkIdiom::OuterHasSuffix { ss_uv, sl_uv } => (false, ss_uv, sl_uv),
            _ => return None,
        };
        if self.debug_mode
            || self.profiler.is_some()
            || !self.heap.closure_with_stack(cid).is_empty()
            || self.scoped_chunks.contains(&outer_chunk)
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
        // Both `hasPrefix` & `hasSuffix` evaluate `if isPath arg1` first, forcing `arg1`.
        // On Path or any non-string, return `None` so bytecode produces exact nixpkgs error!
        let pat = if arg1.is_thunk() {
            self.force(arg1).ok()?
        } else {
            arg1
        };
        if pat.tag() != ValueTag::String {
            return None;
        }
        let s_val = if arg2.is_thunk() {
            self.force(arg2).ok()?
        } else {
            arg2
        };
        if s_val.tag() != ValueTag::String {
            return None;
        }
        let (ps, _) = self.heap.get_str(pat, &self.interner)?;
        let (ss, _) = self.heap.get_str(s_val, &self.interner)?;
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
        let idiom = self.chunk_idioms[chunk_id as usize];
        if !idiom.is_unary()
            || self.debug_mode
            || self.profiler.is_some()
            || !self.heap.closure_with_stack(cid).is_empty()
            || self.scoped_chunks.contains(&chunk_id)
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

    #[inline]
    fn try_exec_curried2_idiom(
        &mut self,
        cid: ClosureId,
        outer_chunk: ChunkId,
        arg1: Value,
        arg2: Value,
    ) -> Option<Value> {
        let plan = self.chunk_curried2[outer_chunk as usize].as_ref()?;
        let inner_chunk = plan.inner_chunk;
        let idiom = self.chunk_idioms[inner_chunk as usize];
        if idiom == ChunkIdiom::None
            || self.debug_mode
            || self.profiler.is_some()
            || !self.heap.closure_with_stack(cid).is_empty()
            || self.scoped_chunks.contains(&inner_chunk)
        {
            return None;
        }
        let uv_len = plan.sources.len();
        if uv_len > 8 {
            return None;
        }
        let outer_uvs = self.heap.closure_upvalues(cid);
        let mut uv_buf = [Value::null(); 8];
        for (i, &src) in plan.sources.iter().enumerate() {
            uv_buf[i] = if (src & 0x8000) != 0 {
                outer_uvs[(src & 0x7FFF) as usize]
            } else {
                arg1
            };
        }
        self.try_exec_chunk_idiom_raw(idiom, &uv_buf[..uv_len], arg2)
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

                if let Some(val) = self.try_exec_chunk_idiom(cid, chunk_id, arg) {
                    return Ok(val);
                }

                // Optional Tier 1 Cranelift JIT hot-path dispatch (pure-int1 + general Value-JIT!).
                #[cfg(feature = "jit")]
                let mut jit_bailed = false;
                #[cfg(feature = "jit")]
                if !self.debug_mode {
                    const HOT_JIT_THRESHOLD: u32 = 16;
                    const VALUE_JIT_THRESHOLD: u32 = 1_500;
                    let cnt = {
                        let c = &mut self.call_counts[chunk_id as usize];
                        *c = c.saturating_add(1);
                        *c
                    };
                    if let Some(arg_int) = arg.as_inline_int()
                        && cnt >= HOT_JIT_THRESHOLD
                        && let Some(val) = self.try_call_int_jit(cid, chunk_id, arg_int, cnt)?
                    {
                        return Ok(val);
                    }
                    if self.profiler.is_none()
                        && !self.val_jit_in_fallback
                        && cnt >= VALUE_JIT_THRESHOLD
                        && self.val_jit_depth < 64
                        && !matches!(self.val_jit_fns[chunk_id as usize], ValJitSlot::Ineligible)
                        && self.heap.closure_with_stack(cid).is_empty()
                    {
                        if let Some(val) = self.try_call_value_jit(cid, chunk_id, arg) {
                            return Ok(val);
                        }
                        if matches!(self.val_jit_fns[chunk_id as usize], ValJitSlot::Compiled(_)) {
                            jit_bailed = true;
                        }
                    }
                }

                #[cfg(feature = "jit")]
                let prev_fallback = self.val_jit_in_fallback;
                #[cfg(feature = "jit")]
                if jit_bailed {
                    self.val_jit_in_fallback = true;
                }
                let run_res = self.run_chunk(chunk_id, FrameUpvalues::Closure(cid), Some(arg));
                #[cfg(feature = "jit")]
                {
                    self.val_jit_in_fallback = prev_fallback;
                }
                run_res.map_err(|mut e| {
                    e.push_trace(StackFrameInfo {
                        description: "while calling a function".into(),
                        source_id,
                        span,
                    });
                    e
                })
            }
            ValueTag::Builtin => {
                let (raw_id, partial_opt) = self.heap.resolve_builtin(callee).unwrap();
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
                if let Some(val) = self.try_exec_outer2_idiom(cid, outer_chunk, arg1, arg2) {
                    return Ok(val);
                }
                if self.chunk_curried2[outer_chunk as usize].is_some() {
                    if let Some(val) = self.try_exec_curried2_idiom(cid, outer_chunk, arg1, arg2) {
                        return Ok(val);
                    }
                    let inner_chunk = self.chunk_curried2[outer_chunk as usize]
                        .as_ref()
                        .unwrap()
                        .inner_chunk;
                    #[cfg(feature = "jit")]
                    let mut curried_jit_bailed = false;
                    #[cfg(feature = "jit")]
                    {
                        const VALUE_JIT_THRESHOLD: u32 = 1_500;
                        if self.profiler.is_none()
                            && !self.val_jit_in_fallback
                            && self.val_jit_depth < 64
                            && self.heap.closure_with_stack(cid).is_empty()
                        {
                            let c = &mut self.call_counts[inner_chunk as usize];
                            *c = c.saturating_add(1);
                            let try_jit = matches!(
                                self.val_jit_fns[inner_chunk as usize],
                                ValJitSlot::Compiled(_)
                            ) || (*c >= VALUE_JIT_THRESHOLD
                                && matches!(
                                    self.val_jit_fns[inner_chunk as usize],
                                    ValJitSlot::Pending
                                ));
                            if try_jit {
                                if let Some(res) =
                                    self.try_call_curried2_value_jit(cid, outer_chunk, arg1, arg2)
                                {
                                    return Ok(res);
                                }
                                if matches!(
                                    self.val_jit_fns[inner_chunk as usize],
                                    ValJitSlot::Compiled(_)
                                ) {
                                    curried_jit_bailed = true;
                                }
                            }
                        }
                    }
                    let plan = self.chunk_curried2[outer_chunk as usize].as_ref().unwrap();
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
                    #[cfg(feature = "jit")]
                    let prev_fallback = self.val_jit_in_fallback;
                    #[cfg(feature = "jit")]
                    if curried_jit_bailed {
                        self.val_jit_in_fallback = true;
                    }
                    let run_res = self.run_chunk(
                        inner_chunk,
                        FrameUpvalues::Fused(fused_base, cid),
                        Some(arg2),
                    );
                    #[cfg(feature = "jit")]
                    {
                        self.val_jit_in_fallback = prev_fallback;
                    }
                    return run_res.map_err(|mut e| {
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
                let (raw_id, partial_opt) = self.heap.resolve_builtin(callee).unwrap();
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
                let (s1, c1) = self.heap.get_str(a, &self.interner).unwrap();
                let (s2, c2) = self.heap.get_str(b, &self.interner).unwrap();
                let mut combined = String::with_capacity(s1.len() + s2.len());
                combined.push_str(s1);
                combined.push_str(s2);
                let ctx = self.heap.contexts.merge(c1, c2);
                Ok(self.heap.make_str(&combined, ctx, &self.interner))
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
                let ctx = self.heap.contexts.merge(c1, c2);
                Ok(self.heap.make_str(&combined, ctx, &self.interner))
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

    /// Deep Nix structural equality (`==`), exposed for CLI tools such as `jix test`.
    pub fn values_equal_public(&mut self, lhs: Value, rhs: Value) -> Result<bool, EvalError> {
        self.values_equal_inner(lhs, rhs, false)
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
                Ok(self.heap.strings_equal(a, b, &self.interner))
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
                    if self.heap.get_str(t1_f, &self.interner).map(|(s, _)| s) == Some("derivation")
                        && self.heap.get_str(t2_f, &self.interner).map(|(s, _)| s)
                            == Some("derivation")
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
                let (s1, _) = self.heap.get_str(a, &self.interner).unwrap();
                let (s2, _) = self.heap.get_str(b, &self.interner).unwrap();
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
    ///
    /// Public helper for `jix-cli` dev-env extraction: coerces a `drvAttrs` attribute value
    /// identically to `builtins.derivationStrict` (`coerce_more = true, copy_to_store = true`).
    pub fn coerce_drv_env_value(&mut self, val: Value) -> Result<(String, u32), EvalError> {
        self.coerce_to_string_opts(val, true, true, Span::new(0, 0), 0)
    }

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
                let (s, ctx) = self.heap.get_str(v, &self.interner).unwrap();
                Ok((s.to_owned(), ctx))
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
                if len >= 4 {
                    let item0 = self.heap.list(lid)[0];
                    let t0 = std::time::Instant::now();
                    let (part0, pctx0) =
                        self.coerce_to_string_opts(item0, true, copy_to_store, span, source_id)?;
                    let sample_ns = t0.elapsed().as_nanos() as u64;
                    out.push_str(&part0);
                    ctx = self.heap.contexts.merge(ctx, pctx0);
                    if Self::should_parallel_force(len, sample_ns) {
                        let rest: Vec<Value> = self.heap.list(lid)[1..].to_vec();
                        self.speculative_parallel_force_coerce(&rest, 4, true, copy_to_store);
                    }
                    for i in 1..len {
                        let item = self.heap.list(lid)[i];
                        out.push(' ');
                        let (part, pctx) =
                            self.coerce_to_string_opts(item, true, copy_to_store, span, source_id)?;
                        out.push_str(&part);
                        ctx = self.heap.contexts.merge(ctx, pctx);
                    }
                } else {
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
        // Fast flat path: 99%+ of dynamic attrsets (including `make-derivation.nix:650` across
        // 15k+ derivations!) have only single-segment keys — zero `BTreeMap`, zero per-key `Vec`s!
        if plan.iter().all(|e| e.path.len() == 1) {
            let mut entries: Vec<AttrEntry> = Vec::with_capacity(plan.len());
            for entry in plan {
                let sym = match entry.path[0] {
                    AttrKeyStep::Static(s) => s,
                    AttrKeyStep::Dynamic(off) => {
                        let kv = self.force(window[off as usize])?;
                        if kv.is_null() {
                            continue;
                        }
                        self.expect_string(kv, entry.span, source_id)?.0
                    }
                };
                entries.push(AttrEntry {
                    key: sym,
                    value: window[entry.val_offset as usize],
                });
            }
            if entries.is_empty() {
                return Ok(self.empty_attrset.as_attrset().unwrap());
            }
            entries.sort_unstable_by_key(|e| e.key);
            for w in entries.windows(2) {
                if w[0].key == w[1].key {
                    let dup_key = w[0].key;
                    let dup_span = plan.last().map(|e| e.span).unwrap_or_default();
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::DuplicateAttribute,
                        format!(
                            "attribute '{}' already defined",
                            self.interner.resolve(dup_key)
                        ),
                        source_id,
                        dup_span,
                    ));
                }
            }
            return Ok(self.heap.alloc_attrset_sorted(&entries));
        }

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
        let slot = self.heap.attrset_origin_slot(aid);
        slot != 0 && slot != u32::MAX
    }

    #[inline]
    pub(crate) fn attrset_origin(&self, aid: AttrSetId) -> AttrSetOrigin {
        let slot = self.heap.attrset_origin_slot(aid);
        if slot == 0 || slot == u32::MAX {
            AttrSetOrigin::None
        } else {
            self.attrset_origins
                .get((slot - 1) as usize)
                .copied()
                .unwrap_or(AttrSetOrigin::None)
        }
    }

    #[inline]
    pub(crate) fn record_attrset_origin(&mut self, aid: AttrSetId, origin: AttrSetOrigin) {
        if origin.is_none() {
            return;
        }
        let existing = self.heap.attrset_origin_slot(aid);
        if existing != 0 && existing != u32::MAX {
            self.attrset_origins[(existing - 1) as usize] = origin;
            return;
        }
        let slot = (self.attrset_origins.len() + 1) as u32;
        self.attrset_origins.push(origin);
        self.heap.set_attrset_origin_slot(aid, slot);
    }

    pub(crate) fn make_pos_attrset(&mut self, source_id: SourceId, span: Span) -> Value {
        let (file_name, line, column) = if let Some(file) = self.sources.get(source_id) {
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
            match self.attrset_origin(aid) {
                AttrSetOrigin::None => return Value::null(),
                AttrSetOrigin::UniformValueAttr { sample_elem } => {
                    aid = sample_elem;
                    key = self.syms.value;
                }
                AttrSetOrigin::PerKeyValueAttr { slot } => {
                    let Some(table) = self.list_to_attrs_origins.get(slot as usize) else {
                        return Value::null();
                    };
                    let Some(&(_, elem_aid)) = table.iter().find(|&&(k, _)| k == key) else {
                        return Value::null();
                    };
                    aid = elem_aid;
                    key = self.syms.value;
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
                AttrSetOrigin::FunctionArgs { chunk_id } => {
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
            .get_string(v, &self.interner)
            .ok_or_else(|| self.type_err("a string", v, span, source_id))
    }

    pub(crate) fn expect_string_val(
        &mut self,
        val: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let v = self.force(val)?;
        if v.tag() == ValueTag::String {
            Ok(v)
        } else {
            Err(self.type_err("a string", v, span, source_id))
        }
    }

    pub(crate) fn expect_string_owned(
        &mut self,
        val: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<(String, u32), EvalError> {
        let v = self.force(val)?;
        let (s, ctx) = self
            .heap
            .get_str(v, &self.interner)
            .ok_or_else(|| self.type_err("a string", v, span, source_id))?;
        Ok((s.to_owned(), ctx))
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
pub(crate) fn is_clean_abs_path(s: &str) -> bool {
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

#[cfg(feature = "jit")]
impl jix_jit::ValueJitHost for Vm {
    #[inline]
    fn jit_force(&mut self, val: Value) -> Option<Value> {
        self.force(val).ok()
    }

    #[inline]
    fn jit_eq(&mut self, a: Value, b: Value) -> Option<bool> {
        self.values_equal(a, b, Span::default(), self.val_jit_cur_source_id)
            .ok()
    }

    #[inline]
    fn jit_eq_str(&mut self, a: Value, rhs: StringId) -> Option<bool> {
        if let Some(sid) = a.as_plain_string() {
            return Some(sid == rhs);
        }
        Some(
            self.heap
                .get_str(a, &self.interner)
                .is_some_and(|(s, _)| s == self.interner.resolve(rhs)),
        )
    }

    fn jit_binop(&mut self, op_kind: u8, a: Value, b: Value) -> Option<Value> {
        let sid = self.val_jit_cur_source_id;
        let sp = Span::default();
        match op_kind {
            jix_jit::JIT_OP_ADD => self.op_add(a, b, sp, sid).ok(),
            jix_jit::JIT_OP_SUB => self.op_sub(a, b, sp, sid).ok(),
            jix_jit::JIT_OP_MUL => self.op_mul(a, b, sp, sid).ok(),
            jix_jit::JIT_OP_DIV => self.op_div(a, b, sp, sid).ok(),
            jix_jit::JIT_OP_LT => self
                .compare_values(a, b, sp, sid)
                .ok()
                .map(|o| Value::bool(o == Ordering::Less)),
            jix_jit::JIT_OP_LE => self
                .compare_values(a, b, sp, sid)
                .ok()
                .map(|o| Value::bool(o != Ordering::Greater)),
            jix_jit::JIT_OP_GT => self
                .compare_values(a, b, sp, sid)
                .ok()
                .map(|o| Value::bool(o == Ordering::Greater)),
            jix_jit::JIT_OP_GE => self
                .compare_values(a, b, sp, sid)
                .ok()
                .map(|o| Value::bool(o != Ordering::Less)),
            jix_jit::JIT_OP_ATTR_UPDATE => {
                let la = self.expect_attrset(a, sp, sid).ok()?;
                let ra = self.expect_attrset(b, sp, sid).ok()?;
                let merged = self.heap.attrset_update(la, ra);
                if merged != la
                    && merged != ra
                    && (self.has_attrset_origin(la) || self.has_attrset_origin(ra))
                {
                    self.record_attrset_origin(merged, AttrSetOrigin::update(la, ra));
                }
                Some(Value::attrset(merged))
            }
            jix_jit::JIT_OP_LIST_CONCAT => {
                let l1 = self.expect_list(a, sp, sid).ok()?;
                let l2 = self.expect_list(b, sp, sid).ok()?;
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
            self.force(val).ok()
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
    fn jit_attrset_flat_shape(&self, set: Value, key: StringId) -> Option<(u64, u32, u32)> {
        let aid = set.as_attrset()?;
        self.heap.attrset_flat_shape(aid, key)
    }

    #[inline]
    fn jit_load_global(&mut self, name: StringId) -> Option<Value> {
        self.globals.get(&name).copied()
    }

    #[inline]
    fn jit_call1(&mut self, callee: Value, arg: Value) -> Option<Value> {
        self.call_value(callee, arg, Span::default(), self.val_jit_cur_source_id)
            .ok()
    }

    #[inline]
    fn jit_call2(&mut self, callee: Value, arg1: Value, arg2: Value) -> Option<Value> {
        self.call_value2(
            callee,
            arg1,
            arg2,
            Span::default(),
            self.val_jit_cur_source_id,
        )
        .ok()
    }

    #[inline]
    fn jit_call_builtin1(&mut self, builtin: u16, arg: Value) -> Option<Value> {
        let bid = builtin_from_u16_fast(builtin)?;
        self.exec_builtin(bid, &[arg], Span::default(), self.val_jit_cur_source_id)
            .ok()
    }

    #[inline]
    fn jit_call_builtin2(&mut self, builtin: u16, arg1: Value, arg2: Value) -> Option<Value> {
        let bid = builtin_from_u16_fast(builtin)?;
        self.exec_builtin(
            bid,
            &[arg1, arg2],
            Span::default(),
            self.val_jit_cur_source_id,
        )
        .ok()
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
        self.exec_builtin(
            bid,
            &[arg1, arg2, arg3],
            Span::default(),
            self.val_jit_cur_source_id,
        )
        .ok()
    }

    fn jit_make_static_attrset(
        &mut self,
        chunk_id: ChunkId,
        keys_const: u32,
        vals: &[Value],
    ) -> Option<Value> {
        if vals.is_empty() {
            return Some(self.empty_attrset);
        }
        let cache_idx = self.chunk_const_base[chunk_id as usize] + keys_const as usize;
        if matches!(self.key_slice_cache[cache_idx], KeySliceEntry::Uninit) {
            let keys = match &self.chunks[chunk_id as usize].constants[keys_const as usize] {
                Constant::KeyList(ks) => ks.as_slice(),
                _ => return None,
            };
            let is_sorted = keys.windows(2).all(|w| w[0] < w[1]);
            if is_sorted {
                let interned = self.heap.intern_key_slice(keys);
                self.key_slice_cache[cache_idx] = KeySliceEntry::Sorted(interned);
            } else {
                let mut pairs: Vec<(StringId, u16)> = keys
                    .iter()
                    .enumerate()
                    .map(|(i, &k)| (k, i as u16))
                    .collect();
                pairs.sort_unstable_by_key(|&(k, _)| k);
                let sorted_keys: Vec<StringId> = pairs.iter().map(|&(k, _)| k).collect();
                let perm: Box<[u16]> = pairs.iter().map(|&(_, idx)| idx).collect();
                let interned = self.heap.intern_key_slice(&sorted_keys);
                self.key_slice_cache[cache_idx] = KeySliceEntry::Permuted {
                    keys: interned,
                    perm,
                };
            }
        }
        let aid = match &self.key_slice_cache[cache_idx] {
            KeySliceEntry::Sorted(ks) => self.heap.alloc_attrset_with_keys(*ks, vals),
            KeySliceEntry::Permuted { keys, perm } => self
                .heap
                .alloc_attrset_with_keys_permuted(*keys, vals, perm),
            KeySliceEntry::Uninit | KeySliceEntry::Path(_) => return None,
        };
        let source_id = self.chunk_regs_source[chunk_id as usize].1;
        if self
            .sources
            .get(source_id)
            .and_then(|f| f.path.as_ref())
            .is_some()
        {
            self.record_attrset_origin(aid, AttrSetOrigin::static_lit(chunk_id, keys_const));
        }
        Some(Value::attrset(aid))
    }

    #[inline]
    fn jit_make_list(&mut self, vals: &[Value]) -> Value {
        if vals.is_empty() {
            self.empty_list
        } else {
            Value::list(self.heap.alloc_list(vals))
        }
    }

    fn jit_concat_strings(&mut self, vals: &[Value]) -> Option<Value> {
        let mut buf = std::mem::take(&mut self.str_scratch);
        buf.clear();
        let mut ctx = 0u32;
        let sid = self.val_jit_cur_source_id;
        for &v in vals {
            if let Some(s) = v.as_plain_string() {
                buf.push_str(self.interner.resolve(s));
            } else if let Some((s, pctx)) = self.heap.get_str(v, &self.interner) {
                buf.push_str(s);
                ctx = self.heap.contexts.merge(ctx, pctx);
            } else {
                match self.coerce_to_string(v, false, Span::default(), sid) {
                    Ok((part, pctx)) => {
                        buf.push_str(&part);
                        ctx = self.heap.contexts.merge(ctx, pctx);
                    }
                    Err(_) => {
                        if buf.capacity() <= 4096 {
                            self.str_scratch = buf;
                        }
                        return None;
                    }
                }
            }
        }
        let res = self.heap.make_str(&buf, ctx, &self.interner);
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
                .alloc_select_attr_thunk(self.select_attr_thunk_chunk, set, key),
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
                .init_select_attr_thunk(tid, self.select_attr_thunk_chunk, set, key);
        }
    }

    fn jit_make_dyn_attrset(
        &mut self,
        chunk_id: ChunkId,
        plan_const: u32,
        regs: &[Value],
    ) -> Option<Value> {
        let sid = self.val_jit_cur_source_id;
        let plan: Arc<[DynAttrEntry]> =
            match &self.chunks[chunk_id as usize].constants[plan_const as usize] {
                Constant::DynAttrPlan(p) => Arc::clone(p),
                _ => return None,
            };
        if plan.len() == 1 && plan[0].path.len() == 1 {
            let entry = &plan[0];
            let val = *regs.get(entry.val_offset as usize)?;
            let key = match entry.path[0] {
                AttrKeyStep::Static(sym) => sym,
                AttrKeyStep::Dynamic(off) => {
                    let kv = self.force(*regs.get(off as usize)?).ok()?;
                    if kv.is_null() {
                        return Some(self.empty_attrset);
                    }
                    self.expect_string(kv, entry.span, sid).ok()?.0
                }
            };
            return Some(Value::attrset(
                self.heap
                    .alloc_attrset_sorted(&[AttrEntry { key, value: val }]),
            ));
        }
        let aid = self.build_dynamic_attrset(&plan, regs, sid).ok()?;
        Some(Value::attrset(aid))
    }

    #[inline]
    fn jit_select_attr_dyn(&mut self, set: Value, key: Value) -> Option<Value> {
        let sid = self.val_jit_cur_source_id;
        let aid = self.expect_attrset(set, Span::default(), sid).ok()?;
        let (key_sid, _) = self.expect_string(key, Span::default(), sid).ok()?;
        self.heap.attrset_get(aid, key_sid)
    }

    #[inline]
    fn jit_try_select_attr_dyn(&mut self, set: Value, key: Value) -> Option<Option<Value>> {
        let set_val = if set.is_thunk() {
            self.force(set).ok()?
        } else {
            set
        };
        let Some(aid) = set_val.as_attrset() else {
            return Some(None);
        };
        let (key_sid, _) = self
            .expect_string(key, Span::default(), self.val_jit_cur_source_id)
            .ok()?;
        Some(self.heap.attrset_get(aid, key_sid))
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
        let allowed = match &self.chunks[chunk_id as usize].constants[allowed_const as usize] {
            Constant::KeyList(ks) => ks.as_slice(),
            _ => return false,
        };
        let keys = self.heap.attrset_keys(aid);
        let mut j = 0;
        for &k in keys {
            while j < allowed.len() && allowed[j] < k {
                j += 1;
            }
            if j >= allowed.len() || allowed[j] != k {
                return false;
            }
        }
        true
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
        let table = match &self.chunks[chunk_id as usize].constants[table_const as usize] {
            Constant::FormalTable(t) => t.as_slice(),
            _ => return false,
        };
        let empties = (self.empty_list, self.empty_attrset);
        let fill_default = |regs: &mut [Value], dst_reg: u16, default: FormalDefault| -> bool {
            match default {
                FormalDefault::Required | FormalDefault::Thunk(_) => false,
                FormalDefault::Null => {
                    regs[dst_reg as usize] = Value::null();
                    true
                }
                FormalDefault::Bool(b) => {
                    regs[dst_reg as usize] = Value::bool(b);
                    true
                }
                FormalDefault::Int(n) => {
                    regs[dst_reg as usize] = Value::int_inline(n as i64);
                    true
                }
                FormalDefault::String(s) => {
                    regs[dst_reg as usize] = Value::string_plain(s);
                    true
                }
                FormalDefault::EmptyList => {
                    regs[dst_reg as usize] = empties.0;
                    true
                }
                FormalDefault::EmptyAttrSet => {
                    regs[dst_reg as usize] = empties.1;
                    true
                }
            }
        };
        if ellipsis && self.heap.attrset_len(aid) > table.len().saturating_mul(4) + 16 {
            for entry in table {
                if let Some(val) = self.heap.attrset_get(aid, entry.name) {
                    regs_out[entry.dst_reg as usize] = val;
                    if let FormalDefault::Thunk(fr) = entry.default {
                        regs_out[fr as usize] = Value::bool(false);
                    }
                } else if !fill_default(regs_out, entry.dst_reg, entry.default) {
                    return false;
                }
            }
            return true;
        }
        let keys = self.heap.attrset_keys(aid);
        let vals = self.heap.attrset_values(aid);
        let (mut i, mut j) = (0usize, 0usize);
        let (n, m) = (keys.len(), table.len());
        while i < n && j < m {
            let k = keys[i];
            let entry = table[j];
            match k.cmp(&entry.name) {
                Ordering::Equal => {
                    regs_out[entry.dst_reg as usize] = vals[i];
                    if let FormalDefault::Thunk(fr) = entry.default {
                        regs_out[fr as usize] = Value::bool(false);
                    }
                    i += 1;
                    j += 1;
                }
                Ordering::Less => {
                    if !ellipsis {
                        return false;
                    }
                    i += 1;
                }
                Ordering::Greater => {
                    if !fill_default(regs_out, entry.dst_reg, entry.default) {
                        return false;
                    }
                    j += 1;
                }
            }
        }
        if i < n && !ellipsis {
            return false;
        }
        while j < m {
            let entry = table[j];
            if !fill_default(regs_out, entry.dst_reg, entry.default) {
                return false;
            }
            j += 1;
        }
        true
    }

    #[inline]
    fn jit_assert_bool(&mut self, val: Value) -> bool {
        val.as_bool() == Some(true)
    }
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
        let (store_path, ctx) = vm.heap.get_str(val, &vm.interner).unwrap();
        let store_path = store_path.to_owned();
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

    #[test]
    fn unique_fold_fast_path_preserves_nix_semantics() {
        // Exact `lib.lists.unique` definition from nixpkgs `lib/lists.nix`.
        let unique_def = "let unique = builtins.foldl' (acc: e: if builtins.elem e acc then acc else acc ++ [ e ]) [ ]; in ";
        assert_eq!(eval_fmt(&format!("{unique_def} unique []")), "[ ]");
        assert_eq!(
            eval_fmt(&format!(
                "{unique_def} builtins.length (unique [ (throw \"unused\") ])"
            )),
            "1"
        );
        assert_eq!(
            eval_fmt(&format!(
                "{unique_def} unique [ \"b\" \"a\" \"b\" \"c\" \"a\" 1 2 1 1.0 true false true null null ]"
            )),
            "[ \"b\" \"a\" \"c\" 1 2 true false null ]"
        );
        // Derivations deduplicate by `outPath` while preserving first occurrence.
        let drv_expr = format!(
            r#"{unique_def}
            let
              mk = n: derivation {{ name = n; system = "x86_64-linux"; builder = "/bin/sh"; }};
              a1 = mk "alpha";
              a2 = mk "alpha";
              b1 = mk "beta";
              u = unique [ a1 b1 a2 a1 b1 ];
            in map (d: d.name) u"#
        );
        assert_eq!(eval_fmt(&drv_expr), r#"[ "alpha" "beta" ]"#);
        // Mixed derivation + non-derivation list must NOT spuriously force `outPath` on an
        // attrset that is only ever compared against a different type (string/int)!
        let mixed_lazy = format!(
            r#"{unique_def}
            let
              bad = {{ type = "derivation"; outPath = throw "must not force"; }};
              u = unique [ "x" bad "x" 42 ];
            in builtins.length u"#
        );
        assert_eq!(eval_fmt(&mixed_lazy), "3");

        // Exact nixpkgs `lib/lists.nix:1981` form (`rec { inherit (builtins) elem; }`).
        let mut vm = Vm::new();
        let nixpkgs_op = vm
            .eval_str(
                r#"
                let s = rec {
                  inherit (builtins) elem;
                  op = acc: e: if elem e acc then acc else acc ++ [ e ];
                }; in s.op
                "#,
            )
            .unwrap();
        let direct_op = vm
            .eval_str("acc: e: if builtins.elem e acc then acc else acc ++ [ e ]")
            .unwrap();
        assert!(
            vm.detect_unique_fold_op(direct_op),
            "detect_unique_fold_op must match direct builtins.elem form!"
        );
        assert!(
            vm.detect_unique_fold_op(nixpkgs_op),
            "detect_unique_fold_op must match nixpkgs rec {{ inherit (builtins) elem; }} form!"
        );
        assert_eq!(
            eval_fmt(
                r#"
                let s = rec {
                  inherit (builtins) elem foldl';
                  unique = foldl' (acc: e: if elem e acc then acc else acc ++ [ e ]) [ ];
                }; in s.unique [ "b" "a" "b" "c" "a" ]
                "#
            ),
            r#"[ "b" "a" "c" ]"#
        );
    }

    #[test]
    fn lazy_attrset_zero_instantiation_supports_overlay_attrnames_and_parallel() {
        // Build a >1024-entry static attrset wrapped in a lambda (mimicking `hackage-packages.nix`).
        let mut entries = String::new();
        for i in 0..1100 {
            entries.push_str(&format!("  k{i:04} = x + {i};\n"));
        }
        let expr = format!(
            r#"
            let
              mkBig = x: {{
{entries}
              }};
              b1 = mkBig 10;
              b2 = mkBig 100;
              ov = b1 // {{ k0005 = 9999; extra = 77; }};
              parItems = builtins.genList (i: b2."k000${{toString i}}" + b1."k010${{toString i}}") 10;
            in [
              (builtins.length (builtins.attrNames b1))
              b1.k0000
              b1.k1099
              b2.k0000
              ov.k0005
              ov.k0006
              ov.extra
              (builtins.foldl' (a: b: a + b) 0 parItems)
            ]
            "#
        );
        let mut vm = Vm::new();
        let val = vm.eval_str(&expr).unwrap();
        let formatted = vm.format_value(val, true).unwrap();
        // parItems[i] = (100 + i) + (10 + 100 + i) = 210 + 2*i; sum_{i=0..9} = 2100 + 90 = 2190.
        assert_eq!(formatted, "[ 1100 10 1109 100 9999 16 77 2190 ]");
        // Almost all of the 1,100 bindings were never forced, so they must remain deferred.
        assert!(
            vm.deferred_chunks.len() >= 1000,
            "expected >=1000 untouched lazy attrset entries to remain deferred, got {}",
            vm.deferred_chunks.len()
        );
    }

    #[test]
    fn parallel_wait_graph_and_deferred_chunks_work_concurrently() {
        // 32 parallel workers all share a single contested thunk `shared` AND compile distinct
        // deferred entries from a >1024-entry lazy attrset simultaneously.
        let mut entries = String::new();
        for i in 0..1100 {
            entries.push_str(&format!("  e{i} = let s = a: a + {i}; in s shared;\n"));
        }
        let expr = format!(
            r#"
            let
              shared = builtins.foldl' (a: b: a + b) 0 (builtins.genList (i: i) 500);
              big = {{
{entries}
              }};
              list = builtins.genList (i: big."e${{toString i}}") 48;
            in builtins.foldl' (a: b: a + b) 0 list
            "#
        );
        let mut vm = Vm::new();
        let list_val = vm
            .eval_str(&format!(
                r#"
                let
                  shared = builtins.foldl' (a: b: a + b) 0 (builtins.genList (i: i) 500);
                  big = {{
{entries}
                  }};
                in builtins.genList (i: big."e${{toString i}}") 48
                "#
            ))
            .unwrap();
        let lid = list_val.as_list().unwrap();
        let items = vm.heap.list(lid).to_vec();
        vm.speculative_parallel_force_values(&items, 2);

        let val = vm.eval_str(&expr).unwrap();
        // shared = 499 * 500 / 2 = 124750; sum_{i=0..47} (124750 + i) = 48*124750 + 1128 = 5989128
        assert_eq!(vm.format_value(val, true).unwrap(), "5989128");
    }

    #[test]
    fn concat_strings_preserves_order_and_drv_context() {
        let expr = r#"
            let
              mk = n: derivation { name = n; system = "x86_64-linux"; builder = "/bin/sh"; };
              a = mk "part-a";
              b = mk "part-b";
              c = mk "part-c";
              s = "head:${a}:mid:${b}:tail:${c}";
            in [ (builtins.stringLength s > 100) (builtins.length (builtins.attrNames (builtins.getContext s))) ]
        "#;
        assert_eq!(eval_fmt(expr), "[ true 3 ]");
    }

    #[test]
    fn nested_parallel_fanout_and_shared_key_cache_no_deadlock() {
        let expr = r#"
            let
              shared = builtins.foldl' (a: b: a + b) 0 (builtins.genList (i: i) 200);
              mkInner = outer: builtins.genList (j: {
                id = outer * 100 + j;
                s = builtins.concatStringsSep "," (builtins.genList (k: toString (shared + k)) 16);
              }) 16;
              outerList = builtins.genList (i: builtins.toJSON (mkInner i)) 16;
            in outerList
        "#;
        let mut vm = Vm::new();
        let val = vm.eval_str(expr).unwrap();
        let lid = val.as_list().unwrap();
        let items = vm.heap.list(lid).to_vec();
        vm.speculative_parallel_force_json(&items, 2);
        let mut total_len = 0usize;
        for &item in &items {
            let v = vm.force(item).unwrap();
            let (s, _) = vm.heap.get_str(v, &vm.interner).unwrap();
            total_len += s.len();
        }
        // Verify sequential evaluation produces the exact same byte count.
        let mut vm_seq = Vm::new();
        let val_seq = vm_seq.eval_str(expr).unwrap();
        let lid_seq = val_seq.as_list().unwrap();
        let mut seq_len = 0usize;
        for i in 0..vm_seq.heap.list(lid_seq).len() {
            let item = vm_seq.heap.list(lid_seq)[i];
            let v = vm_seq.force(item).unwrap();
            let (s, _) = vm_seq.heap.get_str(v, &vm_seq.interner).unwrap();
            seq_len += s.len();
        }
        assert_eq!(total_len, seq_len);
        assert!(total_len > 10_000);
    }

    #[test]
    fn pure_literal_large_attrset_compiles_eagerly() {
        // Mimics `maintainer-list.nix` (thousands of pure-literal records eagerly read):
        // must NOT trigger `MakeLazyAttrSet` deferred compilation.
        let mut entries = String::new();
        for i in 0..1200 {
            entries.push_str(&format!(
                "  m{i:04} = {{ name = \"User {i}\"; id = {i}; }};\n"
            ));
        }
        let expr = format!(
            "let ms = {{\n{entries}}}; in [ (builtins.length (builtins.attrNames ms)) ms.m0000.id ms.m1199.id ]"
        );
        let mut vm = Vm::new();
        let val = vm.eval_str(&expr).unwrap();
        assert_eq!(vm.format_value(val, true).unwrap(), "[ 1200 0 1199 ]");
        assert!(
            vm.deferred_chunks.is_empty(),
            "pure-literal large attrset should compile eagerly with 0 deferred chunks, got {}",
            vm.deferred_chunks.len()
        );
    }

    #[test]
    fn wave8a_strict_let_and_superinstructions_preserve_nix_semantics() {
        // Test strict-first `let` elision error precedence, lazy unused `let` bindings,
        // `MakeSelectThunk`, and `JumpIfNotHasAttr` / `JumpIfNeqStr` / `JumpIfNotTag`.
        let expr = r#"
            let
              classify = v:
                if builtins.isAttrs v && v ? _type && v._type == "override" then
                  let
                    p = v.priority;
                    unused = throw "must not evaluate unused let binding";
                  in p + 100
                else if builtins.isAttrs v && v ? _type && v._type == "if" then
                  if v.condition then v.content else 0
                else if builtins.isList v then
                  builtins.length v
                else if builtins.isString v then
                  builtins.stringLength v
                else if builtins.isNull v then
                  -1
                else
                  42;
              # String with context must STILL match `JumpIfNeqStr` identically to plain string!
              drv = derivation { name = "ctx-test"; system = "x86_64-linux"; builder = "/bin/sh"; };
              ctxStr = builtins.substring 0 8 ("override" + "${drv}");
              ctxRec = { _type = ctxStr; priority = 7; };
            in [
              (classify { _type = "override"; priority = 5; })
              (classify ctxRec)
              (classify { _type = "if"; condition = true; content = 99; })
              (classify { _type = "if"; condition = false; content = throw "lazy"; })
              (classify [ 1 2 3 ])
              (classify "hello")
              (classify null)
              (classify 123)
            ]
        "#;
        assert_eq!(eval_fmt(expr), "[ 105 107 99 0 3 5 -1 42 ]");
    }

    #[cfg(feature = "jit")]
    #[test]
    fn value_jit_matches_interpreter_for_modules_patterns_and_errors() {
        // Exercise `VALUE_JIT_THRESHOLD` (1500+ calls) across `lib/modules.nix`-style functions:
        // `isAttrs`, `HasAttr`, `JumpIfNeqStr`, `AttrSelectForce`, `MatchFormals`, `MakeStaticAttrSet`,
        // `TryAttrSelect`, string contexts, and deopt-to-VM error reporting!
        let expr = r#"
            let
              handle = v:
                if builtins.isAttrs v && v ? _type && v._type == "override" then
                  { out = v.value + (v.extra or 1); tag = "ov"; }
                else if builtins.isAttrs v && v ? _type && v._type == "if" then
                  { out = if v.cond then v.value else 0; tag = "if"; }
                else
                  { out = v; tag = "raw"; };
              unpack = { out, tag, bonus ? 10 }:
                if tag == "ov" then out + bonus else out;
              items = builtins.genList (i:
                let
                  r =
                    if i - (i / 3) * 3 == 0 then { _type = "override"; value = i; }
                    else if i - (i / 3) * 3 == 1 then { _type = "if"; cond = true; value = i * 2; }
                    else i;
                in unpack (handle r)
              ) 3200;
            in builtins.foldl' (a: b: a + b) 0 items
        "#;
        let mut vm_jit = Vm::new();
        let val_jit = vm_jit.eval_str(expr).unwrap();
        let jit_compiled_count = vm_jit
            .val_jit_fns
            .iter()
            .filter(|s| matches!(s, ValJitSlot::Compiled(_)))
            .count();
        assert!(
            jit_compiled_count >= 2,
            "expected >=2 hot closures compiled by Value-JIT (`handle` & `unpack`), got {jit_compiled_count}"
        );

        // Compare against pure interpreter (`debug_mode = true` disables JIT) for exact parity!
        let mut vm_interp = Vm::new();
        vm_interp.debug_mode = true;
        let val_interp = vm_interp.eval_str(expr).unwrap();
        assert_eq!(
            vm_jit.format_value(val_jit, true).unwrap(),
            vm_interp.format_value(val_interp, true).unwrap()
        );

        // Verify error deopt inside a compiled Value-JIT function produces a clean Nix error!
        let err_expr = r#"
            let
              f = x: if builtins.isAttrs x && x ? _type && x._type == "boom" then x.missing else 1;
              okSum = builtins.foldl' (a: b: a + b) 0 (builtins.genList (i: f { _type = "ok"; }) 3200);
            in okSum + f { _type = "boom"; }
        "#;
        let mut vm_err = Vm::new();
        let err = vm_err.eval_str(err_expr).unwrap_err();
        assert!(
            err.to_string().contains("attribute 'missing' missing"),
            "unexpected error from Value-JIT deopt: {err}"
        );
    }

    #[test]
    fn wave10_parallel_path_filter_search_path_and_foreign_attr_pos() {
        let dir = std::env::temp_dir().join(format!(
            "jix-wave10-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let src_dir = dir.join("src");
        let inc_dir = dir.join("inc");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::create_dir_all(&inc_dir).unwrap();
        std::fs::write(src_dir.join("keep.txt"), "hello wave10\n").unwrap();
        std::fs::write(src_dir.join("drop.tmp"), "ignore me\n").unwrap();
        std::fs::write(inc_dir.join("helper.nix"), "x: x + 100\n").unwrap();
        let entry_file = dir.join("main.nix");
        let code = format!(
            r#"
            let
              mkRec = i: {{ a = i; b = i * 2; }};
              sharedRecs = builtins.genList (i: mkRec i) 24;
              # Batch 1: force `sharedRecs` + `builtins.path` + `builtins.filterSource` + search-path import + virtual `<nix/fetchurl.nix>` in parallel!
              tasks = builtins.genList (i:
                let
                  r = builtins.elemAt sharedRecs i;
                  pos = builtins.unsafeGetAttrPos "a" r;
                  p1 = builtins.path {{
                    path = {src};
                    name = "w10-src";
                    filter = p: t: !(builtins.match ".*\\.tmp" p != null);
                  }};
                  p2 = builtins.filterSource (p: t: builtins.match ".*keep\\.txt" p != null) {src};
                  p3 = builtins.path {{
                    path = {keep};
                    name = "w10-flat";
                    recursive = false;
                  }};
                  fn = import <myinc/helper.nix>;
                  fu = import <nix/fetchurl.nix>;
                in [ (if pos == null then -1 else pos.line) p1 p2 p3 (fn i) (builtins.isFunction fu) ]
              ) 24;
            in builtins.concatLists tasks
            "#,
            src = src_dir.display(),
            keep = src_dir.join("keep.txt").display(),
        );
        std::fs::write(&entry_file, &code).unwrap();

        let mut vm = Vm::new();
        vm.nix_path.push(("myinc".to_owned(), inc_dir.clone()));
        let val = vm.eval_file(&entry_file).unwrap();
        let out = vm.format_value(val, true).unwrap();

        // Compare against pure sequential evaluation (`eval_file` with 1 item vs 24 items parity)
        assert!(out.contains("w10-src"), "missing filtered path in {out}");
        assert!(out.contains("w10-flat"), "missing flat path in {out}");
        assert!(
            out.contains("123"),
            "missing search-path fn result in {out}"
        );
        assert!(
            !out.contains("-1"),
            "foreign-worker unsafeGetAttrPos returned null: {out}"
        );
        // Verify pending store paths registered by workers exist on `Vm`!
        assert!(
            vm.pending_store_paths
                .values()
                .any(|p| p.name == "w10-src" && p.allowed_files.is_some()),
            "expected filtered w10-src pending_store_path"
        );
        assert!(
            vm.pending_store_paths
                .values()
                .any(|p| p.name == "w10-flat" && !p.recursive),
            "expected flat w10-flat pending_store_path"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "jit")]
    #[test]
    fn wave11_value_jit_inline_shape_pic_curried2_and_hot_thunks() {
        let expr = r#"
            let
              # Large base attrset (>512 keys) so `big // { val = ...; }` creates an Overlay AttrSet!
              bigBase = builtins.listToAttrs (builtins.genList (i: { name = "k${toString i}"; value = i; }) 600);
              emptySet = {};
              # Curried-2 function hitting `HasAttr`, `JumpIfNotHasAttr`, `AttrSelectForce`, `TryAttrSelect`
              # across monomorphic flat shapes, negative PIC hits, polymorphic shapes, overlays, empty sets, and ints!
              score = bonus: item:
                if !(builtins.isAttrs item) then bonus
                else if item ? _type && item._type == "ov" then (item.val or 0) + bonus + item.k5
                else if item ? _type && item._type == "tagged" then item.v * 2 + bonus
                else (item.a or 0) + (item.b or 0) + bonus;
              adjust = i:
                let
                  r =
                    if i - (i / 5) * 5 == 0 then { _type = "tagged"; v = i; }
                    else if i - (i / 5) * 5 == 1 then { a = i; b = i + 1; }
                    else if i - (i / 5) * 5 == 2 then (bigBase // { _type = "ov"; val = i; })
                    else if i - (i / 5) * 5 == 3 then emptySet
                    else i;
                in if i < 0 then 0 else score (i - (i / 7) * 7) r + (r.a or 3);
              vals = builtins.genList adjust 3200;
            in builtins.foldl' (acc: x: acc + x) 0 vals
        "#;
        let mut vm_jit = Vm::new();
        let val_jit = vm_jit.eval_str(expr).unwrap();
        let jit_compiled_count = vm_jit
            .val_jit_fns
            .iter()
            .filter(|s| matches!(s, ValJitSlot::Compiled(_)))
            .count();
        let summary: Vec<_> = vm_jit
            .val_jit_fns
            .iter()
            .enumerate()
            .filter(|(i, _)| vm_jit.call_counts[*i] >= 100)
            .map(|(i, s)| {
                let (cs, ce) = vm_jit.chunk_code_range[i];
                let st = match s {
                    ValJitSlot::Compiled(_) => "Compiled",
                    ValJitSlot::Ineligible => "Ineligible",
                    ValJitSlot::Pending => "Pending",
                };
                format!(
                    "ch{i}(cnt={},ops={},st={st})",
                    vm_jit.call_counts[i],
                    ce - cs
                )
            })
            .collect();
        let curried2_compiled = vm_jit.chunk_curried2.iter().flatten().any(|p| {
            matches!(
                vm_jit.val_jit_fns[p.inner_chunk as usize],
                ValJitSlot::Compiled(_)
            )
        });
        assert!(
            jit_compiled_count >= 1 && curried2_compiled,
            "expected curried2 `score` compiled by Value-JIT with inline shape PIC, got count={jit_compiled_count} curried2={curried2_compiled}: {summary:?}"
        );

        let mut vm_interp = Vm::new();
        vm_interp.debug_mode = true;
        let val_interp = vm_interp.eval_str(expr).unwrap();
        assert_eq!(
            vm_jit.format_value(val_jit, true).unwrap(),
            vm_interp.format_value(val_interp, true).unwrap()
        );
    }

    #[cfg(feature = "jit")]
    #[test]
    fn wave13_value_jit_recursive_let_dyn_attrset_and_dyn_select() {
        let expr = r#"
            let
              # Uses recursive `let` (`AllocThunks`/`InitThunk*`), dynamic attrset `{ ${k} = v; }`,
              # dynamic attr select `s.${k}` and `s.${k} or 0` — all newly eligible in Wave 13!
              process = i:
                let
                  k = if i - (i / 2) * 2 == 0 then "even" else "odd";
                  base = i + 1;
                  doubled = base * 2;
                  dynSet = { ${k} = doubled; nested.val = base; };
                  hit = dynSet.${k};
                  miss = dynSet.${"missing"} or 7;
                in hit + miss + dynSet.nested.val;
              vals = builtins.genList process 3200;
            in builtins.foldl' (a: b: a + b) 0 vals
        "#;
        let mut vm_jit = Vm::new();
        let val_jit = vm_jit.eval_str(expr).unwrap();
        let compiled_cnt = vm_jit
            .val_jit_fns
            .iter()
            .filter(|s| matches!(s, ValJitSlot::Compiled(_)))
            .count();
        assert!(
            compiled_cnt >= 1,
            "expected `process` (recursive let + dyn attrset + dyn select) to compile in Value-JIT, got {compiled_cnt}"
        );

        let mut vm_interp = Vm::new();
        vm_interp.debug_mode = true;
        let val_interp = vm_interp.eval_str(expr).unwrap();
        assert_eq!(
            vm_jit.format_value(val_jit, true).unwrap(),
            vm_interp.format_value(val_interp, true).unwrap()
        );
    }

    #[test]
    fn wave16_substring_and_string_length_fast_paths() {
        let mut vm = Vm::new();
        let expr = r#"
            let
              short = "hello-world.nix";
              long = builtins.concatStringsSep "-" (builtins.genList (i: "segment${toString i}") 40);
            in {
              lenShort = builtins.stringLength short;
              lenLong = builtins.stringLength long;
              full = builtins.substring 0 (builtins.stringLength short) short;
              fullNeg = builtins.substring 0 (-1) short;
              suffix = builtins.substring 11 4 short;
              pastEnd = builtins.substring 999 5 short;
              longSlice = builtins.substring 5 200 long;
            }
        "#;
        let val = vm.eval_str(expr).unwrap();
        let aid = val.as_attrset().unwrap();
        let get = |vm: &mut Vm, k: &str| {
            let sym = vm.interner.intern(k);
            let v = vm.heap.attrset_get(aid, sym).unwrap();
            let fv = vm.force(v).unwrap();
            vm.format_value(fv, true).unwrap()
        };
        assert_eq!(get(&mut vm, "lenShort"), "15");
        assert_eq!(get(&mut vm, "full"), "\"hello-world.nix\"");
        assert_eq!(get(&mut vm, "fullNeg"), "\"hello-world.nix\"");
        assert_eq!(get(&mut vm, "suffix"), "\".nix\"");
        assert_eq!(get(&mut vm, "pastEnd"), "\"\"");
        let long_slice = get(&mut vm, "longSlice");
        assert_eq!(long_slice.len(), 202); // 200 chars + quotes
        let neg_err = vm
            .eval_str(r#"builtins.substring (-1) 2 "hello""#)
            .unwrap_err()
            .to_string();
        assert!(neg_err.contains("negative start position"), "{neg_err}");
        let type_err = vm
            .eval_str("builtins.substring (-1) 2 123")
            .unwrap_err()
            .to_string();
        assert!(
            !type_err.contains("negative start position"),
            "coercion error should precede negative start check: {type_err}"
        );
    }

    #[test]
    fn wave16_context_table_readonly_fast_lookups() {
        let interner = Interner::new();
        let a = ContextElement::Plain(interner.intern("/nix/store/aaaa-foo"));
        let b = ContextElement::Plain(interner.intern("/nix/store/bbbb-bar"));
        let mut tbl = jix_value::StringContextTable::new();
        assert_eq!(tbl.try_get_single(a), None);
        let id_a = tbl.single(a);
        let id_b = tbl.single(b);
        assert_eq!(tbl.try_get_single(a), Some(id_a));
        assert_eq!(tbl.try_get_single(b), Some(id_b));
        assert_eq!(tbl.try_get_merge(0, id_a), Some(id_a));
        assert_eq!(tbl.try_get_merge(id_a, 0), Some(id_a));
        assert_eq!(tbl.try_get_merge(id_a, id_a), Some(id_a));
        assert_eq!(tbl.try_get_merge(id_a, id_b), None);
        let merged = tbl.merge(id_a, id_b);
        assert_eq!(tbl.try_get_merge(id_a, id_b), Some(merged));
        assert_eq!(tbl.try_get_merge(id_b, id_a), Some(merged));
    }

    #[test]
    fn wave16_parallel_l15_bytecode_and_readdir_roundtrip() {
        use std::fs;
        let tmp = std::env::temp_dir().join(format!("jix_wave16_l15_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let fake_store_dir = tmp.join("pkgdir");
        fs::create_dir_all(&fake_store_dir).unwrap();
        let pad = "# ".to_owned() + &"a".repeat(2200) + "\n";
        for i in 0usize..8 {
            // Even modules >= 2KB (cached in L1.5), odd modules tiny < 2KB (skipped to avoid redb bloat)
            let body = if i.is_multiple_of(2) {
                format!("{pad}x: x + {}", i * 10)
            } else {
                format!("x: x + {}", i * 10)
            };
            fs::write(fake_store_dir.join(format!("mod{i}.nix")), body).unwrap();
        }
        let db_path = tmp.join("eval.redb");
        let cache = EvalCache::open(&db_path).unwrap();
        // Mount `fake_store_dir` under a virtual `/nix/store/` prefix so `is_immutable_store_path`
        // exercises the exact L1.5 bytecode & readDir paths inside `ParWorker`!
        let virtual_store = "/nix/store/00000000000000000000000000000000-wave16-l15-test";
        let expr = format!(
            r#"
            let
              dir = "{virtual_store}";
              entries = builtins.readDir dir;
              names = builtins.attrNames entries;
              vals = builtins.map (n: (import (dir + "/" + n)) 1) names;
            in builtins.foldl' (a: b: a + b) 0 vals
            "#
        );

        // Pass 1: cold L1.5 — populates L1.5 bytecode & readDir from parallel workers!
        let mut vm1 = Vm::new();
        vm1.mount_virtual_store_path(virtual_store.to_owned(), fake_store_dir.clone(), None);
        vm1.attach_l15_cache(&cache);
        let res1 = vm1.eval_str(&expr).unwrap();
        let out1 = vm1.format_value(res1, true).unwrap();
        assert_eq!(out1, "288");
        vm1.flush_l15_cache(&cache);

        // Pass 2: warm L1.5 — parallel workers hit L1.5 bytecode & readDir cache!
        let mut vm2 = Vm::new();
        vm2.mount_virtual_store_path(virtual_store.to_owned(), fake_store_dir.clone(), None);
        vm2.attach_l15_cache(&cache);
        let res2 = vm2.eval_str(&expr).unwrap();
        let out2 = vm2.format_value(res2, true).unwrap();
        assert_eq!(out2, "288");
        assert!(
            vm2.profile.l15_bc_hits >= 1,
            "expected warm L1.5 bytecode hits on Pass 2, got {}",
            vm2.profile.l15_bc_hits
        );
        assert!(
            vm2.profile.l15_rd_hits >= 1,
            "expected warm L1.5 readDir hits on Pass 2, got {}",
            vm2.profile.l15_rd_hits
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn builtins_jix_yaml_toml_csv_ini_env_codecs_and_deep_merge() {
        let mut vm = Vm::new();
        let expr = r#"
            let
              j = builtins.jix;
              # 1. Namespace isolation
              isolated = (builtins ? jix) && !(builtins ? toYAML) && !(builtins ? fromYAML) && (j ? fromTOML) && (builtins.isString j.version);

              # 2. Multi-doc K8s YAML with `---` INSIDE a block scalar, anchors, merge keys, and flow syntax
              k8sYaml = ''
                ---
                apiVersion: v1
                kind: Namespace
                metadata:
                  name: demo
                  labels:
                    tier: "01"
                ---
                apiVersion: v1
                kind: ConfigMap
                defaults: &common
                  app: web
                metadata:
                  name: cfg
                  labels:
                    <<: *common
                    extra: "yes"
                data:
                  notes: |
                    line one
                    ---
                    not a doc separator
                  flags: [true, false, null, 42, 3.5]
                  inline: {a: 1, b: "two"}
              '';
              docs = j.fromYAMLDocs k8sYaml;
              roundtripped = j.fromYAMLDocs (j.toYAMLDocs docs);
              yamlOk =
                builtins.length docs == 2
                && (builtins.elemAt docs 0).kind == "Namespace"
                && (builtins.elemAt docs 0).metadata.labels.tier == "01"
                && (builtins.elemAt docs 1).metadata.labels.app == "web"
                && (builtins.elemAt docs 1).metadata.labels.extra == "yes"
                && (builtins.elemAt docs 1).data.notes == "line one\n---\nnot a doc separator\n"
                && roundtripped == docs;

              singleDoc = j.fromYAML (j.toYAMLDoc { name = "svc"; enabled = true; port = 8080; empty = {}; list = []; });
              singleYamlOk = singleDoc.name == "svc" && singleDoc.enabled && singleDoc.port == 8080 && singleDoc.empty == {} && singleDoc.list == [];

              # 3. TOML roundtrip (toTOML + fromTOML)
              tomlObj = {
                title = "jix";
                package = { name = "demo"; version = "1.0.0"; };
                bin = [ { name = "a"; path = "src/a.rs"; } { name = "b"; path = "src/b.rs"; } ];
                ports = [ 80 443 ];
              };
              tomlOk = j.fromTOML (j.toTOML tomlObj) == tomlObj;

              # 4. CSV (RFC 4180 quotes, commas, escaped quotes, embedded newlines)
              csvRaw = "name,note\n\"alice\",\"hello, \"\"world\"\"\"\n\"bob\",\"line1\nline2\"\n";
              csvRecs = j.fromCSV csvRaw;
              csvOk =
                builtins.length csvRecs == 2
                && (builtins.elemAt csvRecs 0).note == "hello, \"world\""
                && (builtins.elemAt csvRecs 1).note == "line1\nline2"
                && j.fromCSV (j.toCSV csvRecs) == csvRecs
                && builtins.length (j.fromCSVRows csvRaw) == 3;

              # 5. INI & .env
              iniObj = { core = { editor = "nvim"; pager = "delta"; }; user = { name = "jacobi"; }; };
              iniOk = j.fromINI (j.toINI iniObj) == iniObj;
              envParsed = j.fromEnv ''
                # comment
                export FOO="bar\nbaz"
                PLAIN=123 # inline comment
                SINGLE='keep $raw'
              '';
              envOk = envParsed.FOO == "bar\nbaz" && envParsed.PLAIN == "123" && envParsed.SINGLE == "keep $raw";

              # 6. Base64, Hex, URL, JSONPretty, Glob
              codecOk =
                j.toBase64 "hello world" == "aGVsbG8gd29ybGQ="
                && j.fromBase64 "aGVsbG8gd29ybGQ=" == "hello world"
                && j.fromBase64 "aGVsbG8gd29ybGQ" == "hello world"
                && j.toHex "Az" == "417a"
                && j.fromHex "417a" == "Az"
                && j.urlEncode "a b/c?d=1" == "a%20b%2Fc%3Fd%3D1"
                && j.urlDecode "a%20b%2Fc%3Fd%3D1" == "a b/c?d=1"
                && builtins.fromJSON (j.toJSONPretty { a = 1; b = [ 2 3 ]; }) == { a = 1; b = [ 2 3 ]; }
                && j.globMatch "src/**/*.nix" "src/a/b/foo.nix"
                && !(j.globMatch "src/*.nix" "src/a/foo.nix")
                && j.globMatch "file[0-9]?.txt" "file7a.txt"
                && !(j.globMatch "file[!0-9].txt" "file7.txt");

              # 7. Lazy deepMerge (must NOT evaluate untouched throwing thunks!)
              merged = j.deepMerge
                { untouchedL = throw "boomL"; nested = { a = 1; deep = { x = 10; }; }; overrideMe = { old = 1; }; }
                { untouchedR = throw "boomR"; nested = { b = 2; deep = { y = 20; }; }; overrideMe = 99; };
              mergeOk =
                merged.nested.a == 1
                && merged.nested.b == 2
                && merged.nested.deep.x == 10
                && merged.nested.deep.y == 20
                && merged.overrideMe == 99;
            in {
              inherit isolated yamlOk singleYamlOk tomlOk csvOk iniOk envOk codecOk mergeOk;
            }
        "#;
        let val = vm.eval_str(expr).unwrap();
        let aid = val.as_attrset().unwrap();
        for key in [
            "isolated",
            "yamlOk",
            "singleYamlOk",
            "tomlOk",
            "csvOk",
            "iniOk",
            "envOk",
            "codecOk",
            "mergeOk",
        ] {
            let sym = vm.interner.intern(key);
            let v = vm.heap.attrset_get(aid, sym).unwrap();
            let fv = vm.force(v).unwrap();
            assert_eq!(fv.as_bool(), Some(true), "expected {key} == true");
        }
        // `fromYAML` must reject multi-doc streams and point users to `fromYAMLDocs`
        let err = vm
            .eval_str(r#"builtins.jix.fromYAML "---\na: 1\n---\nb: 2\n""#)
            .unwrap_err()
            .to_string();
        assert!(err.contains("fromYAMLDocs"), "unexpected error: {err}");
    }

    #[test]
    fn content_addressed_derivations_match_upstream_nix_exact() {
        let mut vm = Vm::new();
        let expr = r#"
            let
              d = derivation {
                name = "ca-test";
                system = "x86_64-linux";
                builder = "/bin/sh";
                __contentAddressed = true;
                outputHashMode = "recursive";
                outputHashAlgo = "sha256";
              };
              d_empty_oh = derivation {
                name = "ca-test";
                system = "x86_64-linux";
                builder = "/bin/sh";
                __contentAddressed = true;
                outputHash = "";
                outputHashMode = "recursive";
                outputHashAlgo = "sha256";
              };
              d2 = derivation {
                name = "ca-multi";
                system = "x86_64-linux";
                builder = "/bin/sh";
                outputs = [ "out" "dev" ];
                __contentAddressed = true;
                outputHashMode = "recursive";
                outputHashAlgo = "sha256";
              };
              d3 = derivation {
                name = "ca-consumer";
                system = "x86_64-linux";
                builder = "/bin/sh";
                dep = d;
              };
            in {
              d_drv = builtins.unsafeDiscardStringContext d.drvPath;
              d_out = builtins.unsafeDiscardStringContext d.outPath;
              d_empty_out = builtins.unsafeDiscardStringContext d_empty_oh.outPath;
              d_ctx = builtins.getContext d.outPath;
              d2_drv = builtins.unsafeDiscardStringContext d2.drvPath;
              d2_out = builtins.unsafeDiscardStringContext d2.out.outPath;
              d2_dev = builtins.unsafeDiscardStringContext d2.dev.outPath;
              d3_drv = builtins.unsafeDiscardStringContext d3.drvPath;
              d3_out = builtins.unsafeDiscardStringContext d3.outPath;
            }
        "#;
        let val = vm.eval_str(expr).unwrap();
        let json_str = vm.format_json(val).unwrap();
        let j: serde_json::Value = serde_json::from_str(&json_str).unwrap();

        // Ground-truth vectors verified directly against upstream `nix --extra-experimental-features ca-derivations`:
        let expected_d_drv = concat!(
            "/nix/store/",
            "q214zzm4j2ndnrw8pkhchchz4a17vrp3-ca-test.drv"
        );
        let expected_d2_drv = concat!(
            "/nix/store/",
            "q3nynpgb4n6j539sl76xgzjjfq5qv826-ca-multi.drv"
        );
        let expected_d3_drv = concat!(
            "/nix/store/",
            "gj8q8s9xshjp52vppljvf9s7g4zv31m2-ca-consumer.drv"
        );
        assert_eq!(j["d_drv"].as_str(), Some(expected_d_drv));
        assert_eq!(
            j["d_out"].as_str(),
            Some("/0lrik9c7ix3vvgvabpz0spy8lc1yr11hjwcbpsa8iijksxr81hzq")
        );
        assert_eq!(j["d2_drv"].as_str(), Some(expected_d2_drv));
        assert_eq!(
            j["d2_out"].as_str(),
            Some("/0xv4rs5lvsdajhd59pf74h578dkr6asmqjvmbg601nxk68h2xg7f")
        );
        assert_eq!(
            j["d2_dev"].as_str(),
            Some("/1s8nxv70bwf8zqxa8yi4xicihpajhzb76ddgyk8bl4y9wn2zaiwf")
        );
        assert_eq!(j["d3_drv"].as_str(), Some(expected_d3_drv));
        assert_eq!(
            j["d3_out"].as_str(),
            Some("/1z6cx906f0s1vdzhgfa2cdx5cwk1rxp6816cpzh67d3ziiiyzqkf")
        );
        // Empty `outputHash = ""` must also yield a floating CA placeholder (starts with `/`).
        assert!(
            j["d_empty_out"]
                .as_str()
                .is_some_and(|s| s.starts_with('/') && s.len() == 53)
        );
        // Verify recorded ATerm for `ca-test.drv` matches upstream Nix bit-for-bit!
        let pending = vm
            .pending_drvs
            .get(expected_d_drv)
            .expect("recorded ca-test.drv");
        assert_eq!(
            pending.aterm,
            r#"Derive([("out","","r:sha256","")],[],[],"x86_64-linux","/bin/sh",[],[("builder","/bin/sh"),("name","ca-test"),("out","/1rz4g4znpzjwh1xymhjpm42vipw92pr73vdgl6xs1hycac8kf2n9"),("outputHashAlgo","sha256"),("outputHashMode","recursive"),("system","x86_64-linux")])"#
        );
        // Missing `outputHashAlgo` on a floating CA derivation must fail cleanly when forced.
        let err = vm
            .eval_str(
                r#"(derivation { name = "bad-ca"; system = "x86_64-linux"; builder = "/bin/sh"; __contentAddressed = true; }).drvPath"#,
            )
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("outputHashAlgo"),
            "expected missing outputHashAlgo error, got: {err}"
        );
    }

    #[test]
    fn fetch_closure_file_cache_verifies_nar_and_preserves_plain_context() {
        use flate2::Compression;
        use flate2::write::GzEncoder;
        use std::io::Write as _;

        let tmp =
            std::env::temp_dir().join(format!("jix-fetch-closure-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let cache_dir = tmp.join("binary-cache");
        let eval_cache_dir = tmp.join("eval-cache");
        let src_dir = tmp.join("payload");
        std::fs::create_dir_all(cache_dir.join("nar")).unwrap();
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::write(src_dir.join("hello.txt"), "hello from fetchClosure!\n").unwrap();

        // Serialize `src_dir` as a real NAR and compress with gzip.
        let mut nar_bytes = Vec::new();
        crate::nar::write_nar_filtered(&mut nar_bytes, &src_dir, None).unwrap();
        let nar_hex = crate::builtins::sha256_hex(&nar_bytes);
        let nar_nix32 = crate::nar::convert_hash(&nar_hex, Some("sha256"), "nix32").unwrap();
        let store_path =
            crate::builtins::make_store_path("/nix/store", "source", &nar_hex, "closure-payload");
        let store_hash = crate::nar::extract_store_hash(&store_path).unwrap();

        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&nar_bytes).unwrap();
        let gz_bytes = gz.finish().unwrap();
        let file_hex = crate::builtins::sha256_hex(&gz_bytes);
        let file_nix32 = crate::nar::convert_hash(&file_hex, Some("sha256"), "nix32").unwrap();
        let nar_rel = format!("nar/{file_nix32}.nar.gz");
        std::fs::write(cache_dir.join(&nar_rel), &gz_bytes).unwrap();

        let narinfo = format!(
            "StorePath: {store_path}\n\
             URL: {nar_rel}\n\
             Compression: gzip\n\
             FileHash: sha256:{file_nix32}\n\
             FileSize: {}\n\
             NarHash: sha256:{nar_nix32}\n\
             NarSize: {}\n\
             References:\n",
            gz_bytes.len(),
            nar_bytes.len(),
        );
        std::fs::write(cache_dir.join(format!("{store_hash}.narinfo")), &narinfo).unwrap();

        let mut vm = Vm::new();
        vm.config.cache_dir = Some(eval_cache_dir.clone());

        let expr = format!(
            r#"
            let
              p = builtins.fetchClosure {{
                fromStore = "file://{}";
                fromPath = "{store_path}";
              }};
            in {{
              path = builtins.unsafeDiscardStringContext p;
              hasCtx = builtins.hasContext p;
              ctx = builtins.getContext p;
              content = builtins.readFile (p + "/hello.txt");
            }}
            "#,
            cache_dir.display()
        );
        let val = vm.eval_str(&expr).unwrap();
        let json_str = vm.format_json(val).unwrap();
        let j: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(j["path"].as_str(), Some(store_path.as_str()));
        assert_eq!(j["hasCtx"].as_bool(), Some(true));
        assert_eq!(j["ctx"][&store_path]["path"].as_bool(), Some(true));
        assert_eq!(j["content"].as_str(), Some("hello from fetchClosure!\n"));

        // Corrupt the NAR on disk and verify a fresh cache dir catches the integrity failure.
        let mut vm2 = Vm::new();
        vm2.config.cache_dir = Some(tmp.join("eval-cache-corrupt"));
        std::fs::write(cache_dir.join(&nar_rel), b"not-a-valid-gzip-nar").unwrap();
        let err = vm2
            .eval_str(&format!(
                r#"builtins.fetchClosure {{ fromStore = "file://{}"; fromPath = "{store_path}"; }}"#,
                cache_dir.display()
            ))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("FileHash mismatch") || err.contains("integrity"),
            "expected hash mismatch error, got: {err}"
        );

        // Invalid store path must fail validation immediately.
        let bad_err = vm2
            .eval_str(
                r#"builtins.fetchClosure { fromStore = "file:///tmp"; fromPath = "/not/a/store/path"; }"#,
            )
            .unwrap_err()
            .to_string();
        assert!(
            bad_err.contains("invalid store path"),
            "expected invalid store path error, got: {bad_err}"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn nixpkgs_lib_has_prefix_and_has_suffix_fast_paths_preserve_nix_semantics() {
        let mut vm = Vm::new();
        let expr = r#"
            let
              # Exact nixpkgs `lib/strings.nix` pattern (captured builtins via `rec`)
              lib = rec {
                inherit (builtins) substring stringLength;
                hasPrefix = pref: str:
                  substring 0 (stringLength pref) str == pref;
                hasSuffix = suffix: content:
                  let
                    lenContent = stringLength content;
                    lenSuffix = stringLength suffix;
                  in
                  lenContent >= lenSuffix
                  && substring (lenContent - lenSuffix) lenContent content == suffix;
              };
              # Direct `builtins.*` variant
              directHasPrefix = pref: str:
                builtins.substring 0 (builtins.stringLength pref) str == pref;
              directHasSuffix = suffix: content:
                let
                  lenContent = builtins.stringLength content;
                  lenSuffix = builtins.stringLength suffix;
                in
                lenContent >= lenSuffix
                && builtins.substring (lenContent - lenSuffix) lenContent content == suffix;

              files = [ "foo.nix" "bar.rs" "baz.nix" "nix-shell" "" "é.nix" "héllo" ];
              nixFiles = builtins.filter (lib.hasSuffix ".nix") files;
              nixPrefixed = builtins.filter (lib.hasPrefix "nix") files;

              # Non-string `pref` edge case: `stringLength` coerces `{ outPath = ...; }` to
              # a string, while `==` compares the substring string against the attrset -> MUST be false!
              attrPref = { outPath = "hello"; };
              pathEdge = lib.hasPrefix attrPref "hello-world";
              # Attrset with `__toString` coercion fallback as `str` argument
              coerced = { __toString = self: "hello-world.nix"; };
              coercedOk =
                lib.hasPrefix "hello" coerced
                && lib.hasSuffix ".nix" coerced
                && !(lib.hasPrefix "world" coerced);

              # Parallel execution via `toJSON` (exercises `ParWorker` idiom dispatch)
              parJson = builtins.toJSON (builtins.genList (i:
                let s = "item-${toString i}.nix"; in {
                  p = lib.hasPrefix "item-" s;
                  sf = lib.hasSuffix ".nix" s;
                  neg = lib.hasSuffix ".rs" s;
                }
              ) 64);
              parOk = builtins.length (builtins.fromJSON parJson) == 64;

              # Exact laziness / error ordering:
              # `hasPrefix (throw "p") (throw "s")` forces `pref` first (`"p"`).
              # `hasSuffix (throw "s") (throw "c")` forces `content` first (`"c"`).
              errPrefix = !(builtins.tryEval (lib.hasPrefix (throw "p") "abc")).success;
              errSuffix = !(builtins.tryEval (lib.hasSuffix ".nix" (throw "c"))).success;
            in {
              p1 = lib.hasPrefix "foo" "foobar";
              p2 = !(lib.hasPrefix "bar" "foobar");
              p3 = lib.hasPrefix "" "foobar";
              p4 = lib.hasPrefix "" "";
              p5 = !(lib.hasPrefix "longer" "lo");
              p6 = lib.hasPrefix "hé" "héllo";
              p7 = directHasPrefix "abc" "abcdef";
              s1 = lib.hasSuffix ".nix" "default.nix";
              s2 = !(lib.hasSuffix ".rs" "default.nix");
              s3 = lib.hasSuffix "" "default.nix";
              s4 = lib.hasSuffix "" "";
              s5 = !(lib.hasSuffix "longer" "lo");
              s6 = lib.hasSuffix "é.nix" "test-é.nix";
              s7 = directHasSuffix ".nix" "flake.nix";
              filtSuffix = builtins.length nixFiles == 3;
              filtPrefix = builtins.length nixPrefixed == 1;
              pathEdgeFalse = !pathEdge;
              inherit coercedOk parOk errPrefix errSuffix;
            }
        "#;
        let val = vm.eval_str(expr).unwrap();
        let has_prefix_detected = vm
            .chunk_idioms
            .iter()
            .any(|i| matches!(i, ChunkIdiom::HasPrefix { .. }));
        let has_suffix_detected = vm
            .chunk_idioms
            .iter()
            .any(|i| matches!(i, ChunkIdiom::HasSuffix { .. }));
        assert!(
            has_prefix_detected,
            "expected ChunkIdiom::HasPrefix to be detected"
        );
        assert!(
            has_suffix_detected,
            "expected ChunkIdiom::HasSuffix to be detected"
        );

        let aid = val.as_attrset().unwrap();
        for key in [
            "p1",
            "p2",
            "p3",
            "p4",
            "p5",
            "p6",
            "p7",
            "s1",
            "s2",
            "s3",
            "s4",
            "s5",
            "s6",
            "s7",
            "filtSuffix",
            "filtPrefix",
            "pathEdgeFalse",
            "coercedOk",
            "parOk",
            "errPrefix",
            "errSuffix",
        ] {
            let sym = vm.interner.intern(key);
            let v = vm.heap.attrset_get(aid, sym).unwrap();
            let fv = vm.force(v).unwrap();
            assert_eq!(fv.as_bool(), Some(true), "expected {key} == true");
        }
    }

    #[test]
    fn selective_local_invalidation_evicts_transitive_deps_and_keeps_siblings() {
        let dir = std::env::temp_dir().join(format!(
            "jix_vm_selective_evict_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let fa = dir.join("a.nix");
        let fb = dir.join("b.nix");
        let fp = dir.join("parent.nix");
        let fdata = dir.join("data.txt");
        let freader = dir.join("reader.nix");
        std::fs::write(&fa, "10\n").unwrap();
        std::fs::write(&fb, "20\n").unwrap();
        std::fs::write(&fp, "(import ./b.nix) + 5\n").unwrap();
        std::fs::write(&fdata, "hello").unwrap();
        std::fs::write(&freader, "{ text = builtins.readFile ./data.txt; }\n").unwrap();

        let ca = std::fs::canonicalize(&fa).unwrap();
        let cb = std::fs::canonicalize(&fb).unwrap();
        let cp = std::fs::canonicalize(&fp).unwrap();
        let cdata = std::fs::canonicalize(&fdata).unwrap();
        let creader = std::fs::canonicalize(&freader).unwrap();

        let mut vm = Vm::new();
        let expr = format!(
            "let a = import {}; p = import {}; r = import {}; in (toString (a + p)) + r.text",
            fa.display(),
            fp.display(),
            freader.display()
        );
        let v1 = vm.eval_str(&expr).unwrap();
        assert_eq!(vm.format_value(v1, true).unwrap(), "\"35hello\"");
        assert!(vm.import_cache.contains_key(&ca));
        assert!(vm.import_cache.contains_key(&cb));
        assert!(vm.import_cache.contains_key(&cp));
        assert!(vm.import_cache.contains_key(&creader));

        // 1. Edit ONLY `b.nix`: must evict `b.nix` AND transitive `parent.nix`, keeping `a.nix` & `reader.nix`!
        std::fs::write(&fb, "200\n").unwrap();
        let evicted = vm.reset_for_next_request_evict_paths(dir.clone(), std::slice::from_ref(&cb));
        assert!(evicted >= 2, "expected >=2 evictions, got {evicted}");
        assert!(
            vm.import_cache.contains_key(&ca),
            "unchanged sibling a.nix must remain warm"
        );
        assert!(
            vm.import_cache.contains_key(&creader),
            "unchanged reader.nix must remain warm"
        );
        assert!(
            !vm.import_cache.contains_key(&cb),
            "changed b.nix must be evicted"
        );
        assert!(
            !vm.import_cache.contains_key(&cp),
            "dependent parent.nix must be transitively evicted"
        );

        let v2 = vm.eval_str(&expr).unwrap();
        assert_eq!(vm.format_value(v2, true).unwrap(), "\"215hello\"");

        // 2. Edit ONLY `data.txt`: must evict `reader.nix` (even though `readFile` was inside a lazy attr!), keeping `a.nix`!
        std::fs::write(&fdata, "world!").unwrap();
        let evicted2 =
            vm.reset_for_next_request_evict_paths(dir.clone(), std::slice::from_ref(&cdata));
        assert!(evicted2 >= 1, "expected reader.nix to be evicted");
        assert!(
            vm.import_cache.contains_key(&ca),
            "unchanged a.nix must remain warm"
        );
        assert!(
            !vm.import_cache.contains_key(&creader),
            "reader.nix depending on data.txt must be evicted"
        );

        let v3 = vm.eval_str(&expr).unwrap();
        assert_eq!(vm.format_value(v3, true).unwrap(), "\"215world!\"");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(feature = "jit")]
    #[test]
    fn par_worker_executes_value_jit_readonly_safely_across_threads() {
        // Warm up a hot closure with attrset shape PICs (`>= 3000` calls), then invoke it
        // concurrently across Rayon `ParWorker` threads via `toJSON` on varying attrset shapes.
        let expr = r#"
            let
              score = item:
                if item ? tag && item.tag == "special" then
                  (item.val or 0) * 3 + 7
                else if item ? bonus then
                  (item.val or 0) + item.bonus
                else
                  (item.val or 0) + 1;
              # Warm up Value-JIT + inline Shape PIC on the main thread
              warmup = builtins.foldl'
                (acc: i: acc + score { tag = if (i - (i / 2) * 2) == 0 then "special" else "norm"; val = i; })
                0
                (builtins.genList (i: i) 3200);
              # Now force 256 independent items in parallel AFTER `warmup` (`builtins.seq`)
              parResults = builtins.seq warmup (builtins.toJSON (builtins.genList (i:
                let
                  m = i - (i / 3) * 3;
                  recItem =
                    if m == 0 then { tag = "special"; val = i; extra = "a"; }
                    else if m == 1 then { bonus = 10; val = i; }
                    else { val = i; other = true; };
                in
                score recItem + score { tag = "special"; val = i + 1; }
              ) 256));
            in {
              inherit warmup;
              total = builtins.foldl' (a: b: a + b) 0 (builtins.fromJSON parResults);
            }
        "#;
        let mut vm_jit = Vm::new();
        let val_jit = vm_jit.eval_str(expr).unwrap();
        let formatted_jit = vm_jit.format_value(val_jit, true).unwrap();
        let compiled_cnt = vm_jit
            .val_jit_fns
            .iter()
            .filter(|s| matches!(s, ValJitSlot::Compiled(_)))
            .count();
        assert!(
            compiled_cnt >= 1,
            "expected hot `score` closure to be compiled by Value-JIT"
        );
        // Compare against interpreter-only execution (`val_jit` disabled)
        let mut vm_interp = Vm::new();
        vm_interp.val_jit_init_attempted = true;
        let val_interp = vm_interp.eval_str(expr).unwrap();
        assert_eq!(
            formatted_jit,
            vm_interp.format_value(val_interp, true).unwrap()
        );
    }

    #[test]
    fn modern_nixpkgs_has_prefix_and_has_suffix_fast_paths_and_path_errors() {
        let mut vm = Vm::new();
        let expr = r#"
            let
              lib = rec {
                inherit (builtins) substring stringLength isPath;
                hasPrefix =
                  pref:
                  let
                    getGivenPrefix = substring 0 (stringLength pref);
                  in
                  if isPath pref then
                    throw "lib.strings.hasPrefix: path not supported"
                  else
                    str: getGivenPrefix str == pref;
                hasSuffix =
                  suffix:
                  let
                    lenSuffix = stringLength suffix;
                  in
                  if isPath suffix then
                    throw "lib.strings.hasSuffix: path not supported"
                  else
                    content:
                    let
                      lenContent = stringLength content;
                    in
                    lenContent >= lenSuffix
                    && substring (lenContent - lenSuffix) lenContent content == suffix;
              };
              xs = [ "pkg-1.nix" "pkg-2.rs" "pkg-10.nix" "other.nix" ];
              p2 = lib.hasPrefix "pkg-" "pkg-1.nix";
              p2False = !(lib.hasPrefix "foo-" "pkg-1.nix");
              s2 = lib.hasSuffix ".nix" "pkg-1.nix";
              s2False = !(lib.hasSuffix ".rs" "pkg-1.nix");
              pFilt = builtins.length (builtins.filter (lib.hasPrefix "pkg-1") xs) == 2;
              sFilt = builtins.length (builtins.filter (lib.hasSuffix ".nix") xs) == 3;
              bothFilt = builtins.length (builtins.filter (s: lib.hasPrefix "pkg-1" s && lib.hasSuffix ".nix" s) xs) == 2;
              pathPrefErr = !(builtins.tryEval (lib.hasPrefix /tmp "foobar")).success;
              pathSuffErr = !(builtins.tryEval (lib.hasSuffix /tmp "foobar")).success;
            in
            { inherit p2 p2False s2 s2False pFilt sFilt bothFilt pathPrefErr pathSuffErr; }
        "#;
        let val = vm.eval_str(expr).unwrap();
        assert!(
            vm.chunk_idioms
                .iter()
                .any(|i| matches!(i, ChunkIdiom::HasPrefixPartial { .. })),
            "expected HasPrefixPartial to be detected, got: {:?}",
            vm.chunk_idioms
        );
        assert!(
            vm.chunk_idioms
                .iter()
                .any(|i| matches!(i, ChunkIdiom::HasSuffixPrecomputedLen { .. })),
            "expected HasSuffixPrecomputedLen to be detected"
        );
        assert!(
            vm.chunk_idioms
                .iter()
                .any(|i| matches!(i, ChunkIdiom::OuterHasPrefix { .. })),
            "expected OuterHasPrefix to be detected"
        );
        assert!(
            vm.chunk_idioms
                .iter()
                .any(|i| matches!(i, ChunkIdiom::OuterHasSuffix { .. })),
            "expected OuterHasSuffix to be detected"
        );
        let aid = val.as_attrset().unwrap();
        for key in [
            "p2",
            "p2False",
            "s2",
            "s2False",
            "pFilt",
            "sFilt",
            "bothFilt",
            "pathPrefErr",
            "pathSuffErr",
        ] {
            let sym = vm.interner.intern(key);
            let fv = vm.force(vm.heap.attrset_get(aid, sym).unwrap()).unwrap();
            assert_eq!(fv.as_bool(), Some(true), "expected `{key}` == true");
        }
    }

    #[test]
    fn lazy_attrset_ifd_during_strict_format_signals_needs_drv_recording() {
        // Reproduces `{ baseBin = builtins.readFile profileDefault; }` evaluated with
        // `record_drvs = false`: WHNF eval succeeds (returns an attrset), and IFD is
        // only triggered when deep forcing during `format_value(_, true)` or `format_json`.
        let unique = format!(
            "jix-ifd-lazy-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        );
        let expr = format!(
            r#"let
              d = derivation {{
                name = "{unique}";
                system = builtins.currentSystem;
                builder = "/bin/sh";
                args = [ "-c" "echo ok > $out" ];
              }};
            in {{ nested = builtins.readFile d; }}"#
        );
        let mut vm = Vm::new();
        vm.record_drvs = false;
        let val = vm.eval_str(&expr).expect("WHNF attrset eval succeeds");
        let err_strict = vm.format_value(val, true).unwrap_err();
        assert!(
            err_strict.is_needs_drv_recording(),
            "expected NeedsDrvRecording during strict format, got: {err_strict}"
        );
        let err_json = vm.format_json(val).unwrap_err();
        assert!(
            err_json.is_needs_drv_recording(),
            "expected NeedsDrvRecording during json format, got: {err_json}"
        );
    }

    #[test]
    fn nixpkgs_lib_combinator_idioms_preserve_laziness_and_errors() {
        let mut vm = Vm::new();
        let expr = r#"
            let
              id = x: x;
              const = x: y: x;
              optional = cond: elem: if cond then [ elem ] else [ ];
              optionalString = cond: s: if cond then s else "";
              optionalAttrs = cond: as: if cond then as else { };
              condThrow = builtins.tryEval (optional (throw "cond-err") "x");
            in {
              idOk = id 42 == 42;
              constLazy = const 7 (throw "must not force") == 7;
              optTrue = optional true 9 == [ 9 ];
              optFalseLazy = optional false (throw "must not force") == [ ];
              optStrTrue = optionalString true "hi" == "hi";
              optStrFalseLazy = optionalString false (throw "must not force") == "";
              optAttrTrue = (optionalAttrs true { a = 1; }).a == 1;
              optAttrFalseLazy = optionalAttrs false (throw "must not force") == { };
              errsPreserved = !condThrow.success;
            }
        "#;
        let val = vm.eval_str(expr).unwrap();
        assert!(vm.chunk_idioms.contains(&ChunkIdiom::Identity));
        assert!(
            vm.chunk_idioms
                .iter()
                .any(|i| matches!(i, ChunkIdiom::Const { .. }))
        );
        assert!(
            vm.chunk_idioms
                .iter()
                .any(|i| matches!(i, ChunkIdiom::Optional { .. }))
        );
        assert!(
            vm.chunk_idioms
                .iter()
                .any(|i| matches!(i, ChunkIdiom::OptionalString { .. }))
        );
        assert!(
            vm.chunk_idioms
                .iter()
                .any(|i| matches!(i, ChunkIdiom::OptionalAttrs { .. }))
        );
        let aid = val.as_attrset().unwrap();
        for k in [
            "idOk",
            "constLazy",
            "optTrue",
            "optFalseLazy",
            "optStrTrue",
            "optStrFalseLazy",
            "optAttrTrue",
            "optAttrFalseLazy",
            "errsPreserved",
        ] {
            let sym = vm.interner.intern(k);
            let fv = vm.force(vm.heap.attrset_get(aid, sym).unwrap()).unwrap();
            assert_eq!(fv.as_bool(), Some(true), "expected {k} == true");
        }
        // Non-bool conditions must fall back to bytecode and raise exact Nix TypeError
        for bad in [
            "let optional = cond: elem: if cond then [ elem ] else [ ]; in optional 123 \"x\"",
            "let optionalString = cond: s: if cond then s else \"\"; in optionalString \"yes\" \"x\"",
            "let optionalAttrs = cond: as: if cond then as else { }; in optionalAttrs 0 { a = 1; }",
        ] {
            let err = vm.eval_str(bad).unwrap_err();
            assert!(
                matches!(
                    err,
                    EvalError::Runtime {
                        kind: RuntimeErrorKind::TypeError,
                        ..
                    }
                ),
                "expected TypeError for `{bad}`, got: {err}"
            );
        }
    }
}
