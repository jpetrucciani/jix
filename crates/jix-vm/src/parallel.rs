use std::sync::atomic::{AtomicU64, Ordering};

use jix_arena::{FxHashMap, StringId};
use jix_ir::{Chunk, ChunkId, Constant, Op};
use jix_value::{ClosureId, FrozenHeap, ThunkClaim, ThunkId, Value, ValueTag};
use rayon::prelude::*;

#[derive(Clone, Copy)]
enum ParUpvalues {
    Closure(ClosureId),
    Thunk(ThunkId),
}

/// Speculatively evaluate a batch of independent thunks in parallel across `rayon` workers
/// using our formally verified single-word `AtomicU64` thunk state machine (`tla/ThunkForce.tla`).
pub fn parallel_force_thunks(
    frozen: FrozenHeap<'_>,
    chunks: &[Chunk],
    globals: &FxHashMap<StringId, Value>,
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
            globals,
            worker_tid: next_tid.fetch_add(1, Ordering::Relaxed),
            reg_stack: Vec::with_capacity(64),
            #[cfg(feature = "jit")]
            jit,
        };
        let _ = worker.eval_thunk(tid);
    });
}

fn is_self_contained(v: Value) -> bool {
    v.is_null()
        || v.as_bool().is_some()
        || v.as_inline_int().is_some()
        || v.as_float().is_some()
        || v.as_plain_string().is_some()
}

struct ParWorker<'a> {
    frozen: FrozenHeap<'a>,
    chunks: &'a [Chunk],
    globals: &'a FxHashMap<StringId, Value>,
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

        if !self.frozen.thunk_with_stack(tid).is_empty() {
            self.frozen.reset_thunk_on_error(tid);
            return None;
        }

        match self
            .run_chunk(chunk_id, ParUpvalues::Thunk(tid), None)
            .and_then(|v| self.force(v))
        {
            Some(whnf) if is_self_contained(whnf) => {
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
            && num_regs > 0
        {
            self.reg_stack[base] = a;
        }

        let mut pc: usize = 0;
        let res = loop {
            let chunk = &self.chunks[chunk_id as usize];
            let op = chunk.code[pc];
            pc += 1;

            match op {
                Op::LoadNull { dst } => self.reg_stack[base + dst as usize] = Value::null(),
                Op::LoadBool { dst, val } => self.reg_stack[base + dst as usize] = Value::bool(val),
                Op::LoadInt { dst, val } => {
                    self.reg_stack[base + dst as usize] = Value::int_inline(val as i64);
                }
                Op::LoadConst { dst, idx } => match chunk.constants[idx as usize] {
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
                },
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
                        ParUpvalues::Thunk(tid) => self.frozen.thunk_upvalues(tid)[idx as usize],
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
                Op::Eq { dst, lhs, rhs }
                | Op::Neq { dst, lhs, rhs }
                | Op::Lt { dst, lhs, rhs }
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
                        Op::Eq { .. } => x == y,
                        Op::Neq { .. } => x != y,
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
                    if let (Some(jit_eng), Some(arg_int)) = (self.jit, a.as_inline_int())
                        && let Some(cfn) = jit_eng.get(next_chunk)
                    {
                        let self_ok = match cfn.self_upvalue_idx {
                            None => true,
                            Some(uv_idx) => {
                                let uv = self.frozen.closure_upvalues(cid)[uv_idx as usize];
                                let Some(resolved) = self.force(uv) else {
                                    break None;
                                };
                                resolved.as_closure() == Some(cid)
                            }
                        };
                        if self_ok && let Some(res_int) = jix_jit::JitEngine::call_int(cfn, arg_int)
                        {
                            self.reg_stack[base + dst as usize] = Value::int_inline(res_int);
                            continue;
                        }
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
                    if let (Some(jit_eng), Some(arg_int)) = (self.jit, a.as_inline_int())
                        && let Some(cfn) = jit_eng.get(next_chunk)
                    {
                        let self_ok = match cfn.self_upvalue_idx {
                            None => true,
                            Some(uv_idx) => {
                                let uv = self.frozen.closure_upvalues(cid)[uv_idx as usize];
                                let Some(resolved) = self.force(uv) else {
                                    break None;
                                };
                                resolved.as_closure() == Some(cid)
                            }
                        };
                        if self_ok && let Some(res_int) = jix_jit::JitEngine::call_int(cfn, arg_int)
                        {
                            break Some(Value::int_inline(res_int));
                        }
                    }

                    let next_regs = self.chunks[next_chunk as usize].num_regs as usize;
                    self.reg_stack.resize(base + next_regs, Value::null());
                    if next_regs > 0 {
                        self.reg_stack[base] = a;
                    }
                    chunk_id = next_chunk;
                    upvalues = ParUpvalues::Closure(cid);
                    pc = 0;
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
