use std::sync::atomic::{AtomicU64, Ordering};

use jix_arena::{FxHashMap, StringId};
use jix_ir::{Chunk, ChunkId, Constant, FormalDefault, Op, ParamSpec};
use jix_value::{ClosureId, FrozenHeap, ThunkClaim, ThunkId, Value, ValueTag};
use rayon::prelude::*;

#[derive(Clone, Copy)]
enum ParUpvalues {
    Closure(ClosureId),
    Thunk(ThunkId),
}

/// Speculatively evaluate a batch of independent thunks in parallel across `rayon` workers
/// using our formally verified single-word `AtomicU64` thunk state machine (`tla/ThunkForce.tla`).
///
/// Any thunk that needs heap allocation, I/O, or encounters an error is safely reset back to
/// `Unevaluated` for deterministic single-threaded evaluation by the main VM.
#[allow(clippy::too_many_arguments)]
pub fn parallel_force_thunks(
    frozen: FrozenHeap<'_>,
    chunks: &[Chunk],
    code_pool: &[Op],
    chunk_code_range: &[(u32, u32)],
    globals: &FxHashMap<StringId, Value>,
    empty_list: Value,
    empty_attrset: Value,
    thunks: &[ThunkId],
    #[cfg(feature = "jit")] jit: Option<&jix_jit::JitEngine>,
) {
    if thunks.len() < 2 {
        return;
    }
    let next_tid = AtomicU64::new(2);
    thunks.par_iter().for_each(|&tid| {
        let mut worker = ParWorker {
            frozen,
            chunks,
            code_pool,
            chunk_code_range,
            globals,
            empty_list,
            empty_attrset,
            worker_tid: next_tid.fetch_add(1, Ordering::Relaxed),
            reg_stack: Vec::with_capacity(64),
            #[cfg(feature = "jit")]
            jit,
        };
        let _ = worker.eval_thunk(tid);
    });
}

/// Any value returned by `ParWorker` is either an inline primitive or an existing immutable
/// `FrozenHeap` object (since `ParWorker` never allocates), as long as it is already in WHNF.
#[inline]
fn is_valid_whnf(v: Value) -> bool {
    !v.is_thunk()
}

struct ParWorker<'a> {
    frozen: FrozenHeap<'a>,
    chunks: &'a [Chunk],
    code_pool: &'a [Op],
    chunk_code_range: &'a [(u32, u32)],
    globals: &'a FxHashMap<StringId, Value>,
    empty_list: Value,
    empty_attrset: Value,
    worker_tid: u64,
    reg_stack: Vec<Value>,
    #[cfg(feature = "jit")]
    jit: Option<&'a jix_jit::JitEngine>,
}

impl<'a> ParWorker<'a> {
    fn eval_thunk(&mut self, tid: ThunkId) -> Option<Value> {
        let chunk_id = match self.frozen.try_claim_thunk(tid, self.worker_tid) {
            ThunkClaim::AlreadyEvaluated(v) => return Some(v),
            ThunkClaim::Claimed { chunk_id, .. } => chunk_id,
            ThunkClaim::Cycle | ThunkClaim::Blackholed | ThunkClaim::Contended => return None,
        };

        if let Some((set_val, key_sid)) = self.frozen.thunk_select_attr(tid) {
            let res = self
                .force(set_val)
                .and_then(|v| v.as_attrset())
                .and_then(|aid| self.frozen.attrset_get(aid, key_sid))
                .and_then(|v| self.force(v));
            return match res {
                Some(whnf) if is_valid_whnf(whnf) => {
                    self.frozen.finish_thunk(tid, whnf);
                    Some(whnf)
                }
                _ => {
                    self.frozen.reset_thunk_on_error(tid);
                    None
                }
            };
        }

        if self.frozen.thunk_has_with_stack(tid) {
            self.frozen.reset_thunk_on_error(tid);
            return None;
        }
        let (cs, ce) = self.chunk_code_range[chunk_id as usize];
        if cs == ce {
            // Deferred lazily-compiled chunk or empty sentinel: let main thread compile & run it.
            self.frozen.reset_thunk_on_error(tid);
            return None;
        }

        match self
            .run_chunk(chunk_id, ParUpvalues::Thunk(tid), None)
            .and_then(|v| self.force(v))
        {
            Some(whnf) if is_valid_whnf(whnf) => {
                self.frozen.finish_thunk(tid, whnf);
                Some(whnf)
            }
            _ => {
                self.frozen.reset_thunk_on_error(tid);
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
        let jit_eng = self.jit?;
        let cfn = jit_eng.get(next_chunk)?;
        let arg_forced = if arg.is_thunk() {
            self.force(arg)?
        } else {
            arg
        };
        let arg_int = arg_forced.as_inline_int()?;
        let uvs = self.frozen.closure_upvalues(cid);

        if let Some(uv_idx) = cfn.self_upvalue_idx {
            let uv = uvs[uv_idx as usize];
            let resolved = if uv.is_thunk() { self.force(uv)? } else { uv };
            if resolved.as_closure() != Some(cid) {
                return None;
            }
        }

        let mut int_upvals = [0i64; jix_jit::MAX_JIT_INT_UPVALS];
        for i in 0..cfn.num_int_upvalues as usize {
            let uv_idx = cfn.int_upvalue_indices[i] as usize;
            let uv = uvs[uv_idx];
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
        let table = match &self.chunks[chunk_id as usize].constants[table_const as usize] {
            Constant::FormalTable(t) => t.as_slice(),
            _ => return false,
        };
        let mut matched = 0usize;
        for entry in table {
            if let Some(val) = self.frozen.attrset_get(aid, entry.name) {
                self.reg_stack[base + entry.dst_reg as usize] = val;
                if let FormalDefault::Thunk(flag_reg) = entry.default {
                    self.reg_stack[base + flag_reg as usize] = Value::bool(false);
                }
                matched += 1;
            } else {
                match entry.default {
                    FormalDefault::Required | FormalDefault::Thunk(_) => return false,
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
                        self.reg_stack[base + entry.dst_reg as usize] = self.empty_list;
                    }
                    FormalDefault::EmptyAttrSet => {
                        self.reg_stack[base + entry.dst_reg as usize] = self.empty_attrset;
                    }
                }
            }
        }
        ellipsis || matched == self.frozen.attrset_len(aid)
    }

    fn run_chunk(
        &mut self,
        mut chunk_id: ChunkId,
        mut upvalues: ParUpvalues,
        arg: Option<Value>,
    ) -> Option<Value> {
        let base = self.reg_stack.len();
        let num_regs = self.chunks[chunk_id as usize].num_regs as usize;
        self.reg_stack.resize(base + num_regs, Value::null());
        if let Some(a) = arg
            && !self.bind_call_arg(base, &self.chunks[chunk_id as usize], a)
        {
            self.reg_stack.truncate(base);
            return None;
        }

        let mut pc: usize = self.chunk_code_range[chunk_id as usize].0 as usize;
        let res = loop {
            let op = self.code_pool[pc];
            pc += 1;

            match op {
                Op::LoadNull { dst } => self.reg_stack[base + dst as usize] = Value::null(),
                Op::LoadBool { dst, val } => self.reg_stack[base + dst as usize] = Value::bool(val),
                Op::LoadInt { dst, val } => {
                    self.reg_stack[base + dst as usize] = Value::int_inline(val as i64);
                }
                Op::LoadConst { dst, idx } => {
                    match self.chunks[chunk_id as usize].constants[idx as usize] {
                        Constant::Int(n) => {
                            let Some(v) = Value::try_inline_int(n) else {
                                break None;
                            };
                            self.reg_stack[base + dst as usize] = v;
                        }
                        Constant::Float(f) => self.reg_stack[base + dst as usize] = Value::float(f),
                        Constant::String(sid) => {
                            self.reg_stack[base + dst as usize] = Value::string_plain(sid);
                        }
                        _ => break None,
                    }
                }
                Op::LoadGlobal { dst, name } => {
                    let Some(&v) = self.globals.get(&name) else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::LoadUpvalue { dst, idx } => {
                    let v = match upvalues {
                        ParUpvalues::Closure(cid) => {
                            self.frozen.closure_upvalues(cid)[idx as usize]
                        }
                        ParUpvalues::Thunk(tid) => self.frozen.thunk_upvalue(tid, idx as usize),
                    };
                    self.reg_stack[base + dst as usize] = v;
                }
                Op::Move { dst, src } => {
                    self.reg_stack[base + dst as usize] = self.reg_stack[base + src as usize];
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
                        && let Some(v) = Value::try_inline_int(sum)
                    {
                        self.reg_stack[base + dst as usize] = v;
                    } else if let (Some(x), Some(y)) = (a.as_float(), b.as_float()) {
                        self.reg_stack[base + dst as usize] = Value::float(x + y);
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
                        && let Some(v) = Value::try_inline_int(d)
                    {
                        self.reg_stack[base + dst as usize] = v;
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
                        && let Some(v) = Value::try_inline_int(p)
                    {
                        self.reg_stack[base + dst as usize] = v;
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
                        && let Some(v) = Value::try_inline_int(q)
                    {
                        self.reg_stack[base + dst as usize] = v;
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
                        && let Some(nv) = Value::try_inline_int(n)
                    {
                        self.reg_stack[base + dst as usize] = nv;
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
                    let (Some(a), Some(b)) = (self.force_reg(base, lhs), self.force_reg(base, rhs))
                    else {
                        break None;
                    };
                    let eq = if let (Some(x), Some(y)) = (a.as_inline_int(), b.as_inline_int()) {
                        x == y
                    } else if let (Some(x), Some(y)) = (a.as_bool(), b.as_bool()) {
                        x == y
                    } else if let (Some(x), Some(y)) = (a.as_plain_string(), b.as_plain_string()) {
                        x == y
                    } else if a.is_null() && b.is_null() {
                        true
                    } else if a.tag() != b.tag()
                        && matches!(
                            a.tag(),
                            ValueTag::Null | ValueTag::Bool | ValueTag::Int | ValueTag::String
                        )
                        && matches!(
                            b.tag(),
                            ValueTag::Null | ValueTag::Bool | ValueTag::Int | ValueTag::String
                        )
                    {
                        false
                    } else {
                        break None;
                    };
                    let res = if matches!(op, Op::Eq { .. }) { eq } else { !eq };
                    self.reg_stack[base + dst as usize] = Value::bool(res);
                }
                Op::Lt { dst, lhs, rhs }
                | Op::Le { dst, lhs, rhs }
                | Op::Gt { dst, lhs, rhs }
                | Op::Ge { dst, lhs, rhs } => {
                    let (Some(a), Some(b)) = (self.force_reg(base, lhs), self.force_reg(base, rhs))
                    else {
                        break None;
                    };
                    let Some((x, y)) = a.as_inline_int().zip(b.as_inline_int()) else {
                        break None;
                    };
                    let res = match op {
                        Op::Lt { .. } => x < y,
                        Op::Le { .. } => x <= y,
                        Op::Gt { .. } => x > y,
                        Op::Ge { .. } => x >= y,
                        _ => unreachable!(),
                    };
                    self.reg_stack[base + dst as usize] = Value::bool(res);
                }
                Op::AttrSelect { dst, set, key, .. } => {
                    let Some(sv) = self.force_reg(base, set) else {
                        break None;
                    };
                    let Some(aid) = sv.as_attrset() else {
                        break None;
                    };
                    let Some(val) = self.frozen.attrset_get(aid, key) else {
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
                    let Some(val) = self.frozen.attrset_get(aid, key) else {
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
                            self.frozen.closure_upvalues(cid)[uv_idx as usize]
                        }
                        ParUpvalues::Thunk(tid) => self.frozen.thunk_upvalue(tid, uv_idx as usize),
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
                    let Some(val) = self.frozen.attrset_get(aid, key) else {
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
                        .is_some_and(|aid| self.frozen.attrset_get(aid, key).is_some());
                    self.reg_stack[base + dst as usize] = Value::bool(has);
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
                    let Some(v) = self.force_reg(base, arg) else {
                        break None;
                    };
                    let out = match builtin {
                        0 => Value::bool(v.is_null()),
                        1 => Value::bool(v.tag() == ValueTag::Bool),
                        2 => Value::bool(v.tag() == ValueTag::Int),
                        3 => Value::bool(v.tag() == ValueTag::Float),
                        4 => Value::bool(v.tag() == ValueTag::String),
                        5 => Value::bool(v.tag() == ValueTag::Path),
                        6 => Value::bool(v.tag() == ValueTag::List),
                        7 => Value::bool(v.tag() == ValueTag::AttrSet),
                        8 => Value::bool(v.is_function()),
                        30 => {
                            let Some(lid) = v.as_list() else { break None };
                            let Some(&first) = self.frozen.list(lid).first() else {
                                break None;
                            };
                            let Some(f) = (if first.is_thunk() {
                                self.force(first)
                            } else {
                                Some(first)
                            }) else {
                                break None;
                            };
                            f
                        }
                        32 => {
                            let Some(lid) = v.as_list() else { break None };
                            Value::int_inline(self.frozen.list(lid).len() as i64)
                        }
                        _ => break None,
                    };
                    self.reg_stack[base + dst as usize] = out;
                }
                Op::CallBuiltin2 {
                    dst,
                    builtin,
                    arg1,
                    arg2,
                } => {
                    let out = match builtin {
                        23 => {
                            let Some(_) = self.force_reg(base, arg1) else {
                                break None;
                            };
                            let Some(b) = self.force_reg(base, arg2) else {
                                break None;
                            };
                            b
                        }
                        52 => {
                            let Some(k) = self.force_reg(base, arg1) else {
                                break None;
                            };
                            let Some(key_sid) = k.as_plain_string() else {
                                break None;
                            };
                            let Some(s) = self.force_reg(base, arg2) else {
                                break None;
                            };
                            let Some(aid) = s.as_attrset() else {
                                break None;
                            };
                            let Some(val) = self.frozen.attrset_get(aid, key_sid) else {
                                break None;
                            };
                            let Some(f) = (if val.is_thunk() {
                                self.force(val)
                            } else {
                                Some(val)
                            }) else {
                                break None;
                            };
                            f
                        }
                        53 => {
                            let Some(k) = self.force_reg(base, arg1) else {
                                break None;
                            };
                            let Some(key_sid) = k.as_plain_string() else {
                                break None;
                            };
                            let Some(s) = self.force_reg(base, arg2) else {
                                break None;
                            };
                            let Some(aid) = s.as_attrset() else {
                                break None;
                            };
                            Value::bool(self.frozen.attrset_get(aid, key_sid).is_some())
                        }
                        34 => {
                            let Some(l) = self.force_reg(base, arg1) else {
                                break None;
                            };
                            let Some(lid) = l.as_list() else { break None };
                            let Some(iv) = self.force_reg(base, arg2) else {
                                break None;
                            };
                            let Some(idx) = iv.as_inline_int() else {
                                break None;
                            };
                            let slice = self.frozen.list(lid);
                            if idx < 0 || (idx as usize) >= slice.len() {
                                break None;
                            }
                            let item = slice[idx as usize];
                            let Some(f) = (if item.is_thunk() {
                                self.force(item)
                            } else {
                                Some(item)
                            }) else {
                                break None;
                            };
                            f
                        }
                        _ => break None,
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
                        && let Some(val) = self.frozen.attrset_get(aid, key)
                    {
                        self.reg_stack[base + dst as usize] = val;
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
                Op::Call { dst, callee, arg } => {
                    let Some(f) = self.force_reg(base, callee) else {
                        break None;
                    };
                    if f.tag() != ValueTag::Closure {
                        break None;
                    }
                    let cid = f.as_closure().unwrap();
                    if !self.frozen.closure_with_stack(cid).is_empty() {
                        break None;
                    }
                    let next_chunk = self.frozen.closure_chunk(cid);
                    let a = self.reg_stack[base + arg as usize];

                    #[cfg(feature = "jit")]
                    if let Some(jit_val) = self.try_call_jit(cid, next_chunk, a) {
                        self.reg_stack[base + dst as usize] = jit_val;
                        continue;
                    }

                    let Some(val) = self.run_chunk(next_chunk, ParUpvalues::Closure(cid), Some(a))
                    else {
                        break None;
                    };
                    self.reg_stack[base + dst as usize] = val;
                }
                Op::TailCall { callee, arg } => {
                    let Some(f) = self.force_reg(base, callee) else {
                        break None;
                    };
                    if f.tag() != ValueTag::Closure {
                        break None;
                    }
                    let cid = f.as_closure().unwrap();
                    if !self.frozen.closure_with_stack(cid).is_empty() {
                        break None;
                    }
                    let next_chunk = self.frozen.closure_chunk(cid);
                    let a = self.reg_stack[base + arg as usize];

                    #[cfg(feature = "jit")]
                    if let Some(jit_val) = self.try_call_jit(cid, next_chunk, a) {
                        break Some(jit_val);
                    }

                    let next_regs = self.chunks[next_chunk as usize].num_regs as usize;
                    self.reg_stack.resize(base + next_regs, Value::null());
                    if !self.bind_call_arg(base, &self.chunks[next_chunk as usize], a) {
                        break None;
                    }
                    chunk_id = next_chunk;
                    upvalues = ParUpvalues::Closure(cid);
                    pc = self.chunk_code_range[next_chunk as usize].0 as usize;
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
                _ => break None,
            }
        };

        self.reg_stack.truncate(base);
        res
    }
}
