// Audited unsafe crate — optional Tier 1 Cranelift JIT backend

pub mod value_jit;

pub use value_jit::{
    CompiledValueFn, JIT_OP_ADD, JIT_OP_ATTR_UPDATE, JIT_OP_DIV, JIT_OP_GE, JIT_OP_GT, JIT_OP_LE,
    JIT_OP_LIST_CONCAT, JIT_OP_LT, JIT_OP_MUL, JIT_OP_NEG, JIT_OP_SUB, JitValueFn, ValueJitEngine,
    ValueJitHost,
};

use std::collections::{BTreeSet, HashMap};

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, ArgumentExtension, ArgumentPurpose, InstBuilder, types};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use jix_ir::{Chunk, ChunkId, Constant, Op, ParamSpec};

/// Compiled native function signature for pure integer/boolean Nix closures
/// (supporting up to 4 captured integer upvalues and optional self-recursion).
///
/// Arguments: `(arg: i64, upvals: *const i64, out_result: *mut i64) -> u8`
/// Returns `1` on success (result stored in `*out_result`), or `0` on deopt/overflow
/// (caller falls back transparently to the bytecode VM).
pub type JitIntFn = unsafe extern "C" fn(i64, *const i64, *mut i64) -> u8;

/// Maximum captured integer upvalues passed into a JIT-compiled closure.
pub const MAX_JIT_INT_UPVALS: usize = 4;

/// Metadata about a JIT-compiled 1-arg closure chunk.
#[derive(Clone, Copy, Debug)]
pub struct CompiledIntFn {
    pub func: JitIntFn,
    /// Optional upvalue index that MUST point to this same closure (for self-recursion).
    pub self_upvalue_idx: Option<u16>,
    /// Upvalue indices that must be forced inline integers (passed in `upvals[0..num_int_upvalues]`).
    pub int_upvalue_indices: [u16; MAX_JIT_INT_UPVALS],
    pub num_int_upvalues: u8,
    /// Whether the returned `i64` represents a Nix `bool` (`0`/`1`) instead of an inline `int`.
    pub returns_bool: bool,
}

/// Metadata about a JIT-compiled 2-arg curried closure (`a: b: body`, e.g. `foldl'`/`sort`).
#[derive(Clone, Copy, Debug)]
pub struct CompiledInt2Fn {
    /// Compiled inner chunk (`arg = b`, `upvals[0] = a`).
    pub inner: CompiledIntFn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegKind {
    Unknown,
    Int,
    Bool,
    SelfClosure,
}

/// Optional Cranelift JIT engine for compiling hot pure-integer/boolean Nix closures
/// (such as `fib`, `foldl'` kernels, `sort` comparators, `filter`/`map` numeric lambdas,
/// and recursive loops) directly to native machine code.
pub struct JitEngine {
    module: JITModule,
    compiled: HashMap<ChunkId, Option<CompiledIntFn>>,
    curried2: HashMap<ChunkId, Option<CompiledInt2Fn>>,
}

// SAFETY: Once finalized in `JITModule`, compiled native function pointers are
// immutable executable code pages safe to invoke concurrently from any thread.
unsafe impl Send for JitEngine {}
unsafe impl Sync for JitEngine {}

impl JitEngine {
    pub fn new() -> Result<Self, String> {
        let mut flag_builder = settings::builder();
        flag_builder
            .set("opt_level", "speed")
            .map_err(|e| e.to_string())?;
        flag_builder
            .set("use_colocated_libcalls", "false")
            .map_err(|e| e.to_string())?;
        flag_builder
            .set("is_pic", "false")
            .map_err(|e| e.to_string())?;

        let isa_builder = cranelift_native::builder().map_err(|e| e.to_string())?;
        let isa = isa_builder
            .finish(settings::Flags::new(flag_builder))
            .map_err(|e| e.to_string())?;

        let builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        let module = JITModule::new(builder);
        Ok(Self {
            module,
            compiled: HashMap::new(),
            curried2: HashMap::new(),
        })
    }

    /// Look up an already-compiled native 1-arg function for `chunk_id` (read-only, thread-safe).
    #[inline]
    pub fn get(&self, chunk_id: ChunkId) -> Option<CompiledIntFn> {
        self.compiled.get(&chunk_id).copied().flatten()
    }

    /// Look up an already-compiled native 2-arg curried function (`a: b: body`) by outer `chunk_id`.
    #[inline]
    pub fn get_curried2(&self, outer_chunk_id: ChunkId) -> Option<CompiledInt2Fn> {
        self.curried2.get(&outer_chunk_id).copied().flatten()
    }

    /// Invoke a compiled native 1-arg function with zero captured integer upvalues.
    #[inline]
    pub fn call_int(compiled: CompiledIntFn, arg: i64) -> Option<i64> {
        debug_assert_eq!(compiled.num_int_upvalues, 0);
        Self::call_int_with_upvals(compiled, arg, &[])
    }

    /// Invoke a compiled native 1-arg function with captured integer upvalues.
    /// Returns `Some(result)` on success (in 47-bit inline int range, or `0`/`1` for bools)
    /// or `None` to fall back transparently to the bytecode VM.
    #[inline]
    pub fn call_int_with_upvals(compiled: CompiledIntFn, arg: i64, upvals: &[i64]) -> Option<i64> {
        if upvals.len() < compiled.num_int_upvalues as usize {
            return None;
        }
        let mut out: i64 = 0;
        // SAFETY: `compiled.func` was produced by Cranelift with exact
        // `extern "C" fn(i64, *const i64, *mut i64) -> u8` signature, finalized in `JITModule`,
        // `upvals` has at least `num_int_upvalues` elements, and `out` is a valid stack pointer.
        let ok = unsafe { (compiled.func)(arg, upvals.as_ptr(), &mut out as *mut i64) };
        if ok == 0 {
            return None;
        }
        if compiled.returns_bool
            || (jix_value::SMALL_INT_MIN..=jix_value::SMALL_INT_MAX).contains(&out)
        {
            Some(out)
        } else {
            None
        }
    }

    /// Invoke a compiled 2-arg curried function `a: b: body` directly with zero closure allocation!
    #[inline]
    pub fn call_int2(compiled: CompiledInt2Fn, a: i64, b: i64) -> Option<i64> {
        let upvals = [a];
        Self::call_int_with_upvals(compiled.inner, b, &upvals)
    }

    /// Attempt to JIT-compile a hot bytecode `Chunk` into native machine code.
    pub fn try_compile(&mut self, chunk: &Chunk) -> Option<CompiledIntFn> {
        self.try_compile_code(chunk, &chunk.code)
    }

    /// Attempt to JIT-compile a hot bytecode `Chunk` whose ops live in a flat `code_pool` slice.
    pub fn try_compile_code(&mut self, chunk: &Chunk, code: &[Op]) -> Option<CompiledIntFn> {
        if let Some(&cached) = self.compiled.get(&chunk.id) {
            return cached;
        }
        let result = self.compile_int_chunk(chunk, code);
        self.compiled.insert(chunk.id, result);
        result
    }

    /// Fast, allocation-free check whether `chunk` matches the pure 1-arg integer/bool subset
    /// (`x: body`, e.g. `filter`/`all`/`any` predicates) BEFORE paying `JitEngine::new()` cost.
    pub fn is_int1_candidate(chunk: &Chunk) -> bool {
        Self::is_int1_candidate_code(chunk, &chunk.code)
    }

    pub fn is_int1_candidate_code(chunk: &Chunk, code: &[Op]) -> bool {
        if !matches!(chunk.param, Some(ParamSpec::Simple(_))) || code.is_empty() {
            return false;
        }
        code.iter().all(|op| match op {
            Op::LoadConst { idx, .. } => {
                matches!(chunk.constants.get(*idx as usize), Some(Constant::Int(_)))
            }
            Op::LoadInt { .. }
            | Op::LoadBool { .. }
            | Op::LoadUpvalue { .. }
            | Op::Move { .. }
            | Op::Force { .. }
            | Op::Add { .. }
            | Op::Sub { .. }
            | Op::Mul { .. }
            | Op::Div { .. }
            | Op::Neg { .. }
            | Op::Not { .. }
            | Op::Eq { .. }
            | Op::Neq { .. }
            | Op::Lt { .. }
            | Op::Le { .. }
            | Op::Gt { .. }
            | Op::Ge { .. }
            | Op::Jump { .. }
            | Op::JumpIfFalse { .. }
            | Op::JumpIfTrue { .. }
            | Op::Return { .. } => true,
            _ => false,
        })
    }

    /// Fast, allocation-free check for ANY JIT-able 1-arg int/bool chunk (including self-recursive
    /// functions like `fib`) BEFORE paying `JitEngine::new()` initialization cost.
    pub fn is_jit_candidate_code(chunk: &Chunk, code: &[Op]) -> bool {
        if !matches!(chunk.param, Some(ParamSpec::Simple(_))) || code.is_empty() {
            return false;
        }
        code.iter().all(|op| match op {
            Op::LoadConst { idx, .. } => {
                matches!(chunk.constants.get(*idx as usize), Some(Constant::Int(_)))
            }
            Op::LoadInt { .. }
            | Op::LoadBool { .. }
            | Op::LoadUpvalue { .. }
            | Op::Move { .. }
            | Op::Force { .. }
            | Op::Add { .. }
            | Op::Sub { .. }
            | Op::Mul { .. }
            | Op::Div { .. }
            | Op::Neg { .. }
            | Op::Not { .. }
            | Op::Eq { .. }
            | Op::Neq { .. }
            | Op::Lt { .. }
            | Op::Le { .. }
            | Op::Gt { .. }
            | Op::Ge { .. }
            | Op::Jump { .. }
            | Op::JumpIfFalse { .. }
            | Op::JumpIfTrue { .. }
            | Op::Call { .. }
            | Op::TailCall { .. }
            | Op::Return { .. } => true,
            _ => false,
        })
    }

    fn match_curried2_inner_chunk(outer_code: &[Op]) -> Option<ChunkId> {
        match outer_code {
            [
                Op::MakeClosure12 {
                    dst,
                    chunk,
                    cap0: 0,
                    cap1: 0xFFFF,
                },
                Op::Return { src },
            ] if dst == src => Some(*chunk),
            [
                Op::MakeClosure {
                    dst,
                    chunk,
                    upvalues_start: 0,
                    upvalues_len: 1,
                },
                Op::Return { src },
            ] if dst == src => Some(*chunk),
            [
                Op::Move { dst: u, src: 0 },
                Op::MakeClosure {
                    dst,
                    chunk,
                    upvalues_start,
                    upvalues_len: 1,
                },
                Op::Return { src },
            ] if dst == src && u == upvalues_start => Some(*chunk),
            _ => None,
        }
    }

    /// Fast, allocation-free check whether `outer` + its inner chunk match the pure integer/bool
    /// `a: b: body` subset BEFORE paying `JitEngine::new()` initialization cost.
    pub fn is_curried2_candidate(outer: &Chunk, chunks: &[Chunk]) -> bool {
        Self::is_curried2_candidate_code(outer, &outer.code, chunks, |id| {
            chunks.get(id as usize).map(|c| c.code.as_slice())
        })
    }

    pub fn is_curried2_candidate_code<'a>(
        outer: &Chunk,
        outer_code: &[Op],
        chunks: &[Chunk],
        get_code: impl Fn(ChunkId) -> Option<&'a [Op]>,
    ) -> bool {
        if !matches!(outer.param, Some(ParamSpec::Simple(_))) {
            return false;
        }
        let Some(inner_id) = Self::match_curried2_inner_chunk(outer_code) else {
            return false;
        };
        let Some(inner) = chunks.get(inner_id as usize) else {
            return false;
        };
        let Some(inner_code) = get_code(inner_id) else {
            return false;
        };
        Self::is_int1_candidate_code(inner, inner_code)
    }

    /// Attempt to JIT-compile a 2-arg curried lambda `a: b: body` (`outer` creates inner closure
    /// capturing `Local(0)` as its only upvalue) for direct native invocation in `foldl'`/`sort`.
    pub fn try_compile_curried2(
        &mut self,
        outer: &Chunk,
        chunks: &[Chunk],
    ) -> Option<CompiledInt2Fn> {
        self.try_compile_curried2_code(outer, &outer.code, chunks, |id| {
            chunks.get(id as usize).map(|c| c.code.as_slice())
        })
    }

    pub fn try_compile_curried2_code<'a>(
        &mut self,
        outer: &Chunk,
        outer_code: &[Op],
        chunks: &[Chunk],
        get_code: impl Fn(ChunkId) -> Option<&'a [Op]>,
    ) -> Option<CompiledInt2Fn> {
        if let Some(&cached) = self.curried2.get(&outer.id) {
            return cached;
        }
        let result = self.compile_curried2_impl(outer, outer_code, chunks, get_code);
        self.curried2.insert(outer.id, result);
        result
    }

    fn compile_curried2_impl<'a>(
        &mut self,
        outer: &Chunk,
        outer_code: &[Op],
        chunks: &[Chunk],
        get_code: impl Fn(ChunkId) -> Option<&'a [Op]>,
    ) -> Option<CompiledInt2Fn> {
        if !matches!(outer.param, Some(ParamSpec::Simple(_))) {
            return None;
        }
        let inner_id = Self::match_curried2_inner_chunk(outer_code)?;
        let inner_chunk = chunks.get(inner_id as usize)?;
        let inner_code = get_code(inner_id)?;
        let inner = self.try_compile_code(inner_chunk, inner_code)?;
        if inner.self_upvalue_idx.is_some()
            || inner.num_int_upvalues != 1
            || inner.int_upvalue_indices[0] != 0
        {
            return None;
        }
        Some(CompiledInt2Fn { inner })
    }

    fn compile_int_chunk(&mut self, chunk: &Chunk, code: &[Op]) -> Option<CompiledIntFn> {
        // Must be a simple 1-arg lambda `x: body`
        if !matches!(chunk.param, Some(ParamSpec::Simple(_))) {
            return None;
        }
        if code.is_empty() {
            return None;
        }

        // Phase 1a: Identify any upvalue used as a callee (must be at most 1 self-recursive upvalue).
        let mut self_upvalue_idx: Option<u16> = None;
        let mut upvalue_dests: HashMap<u16, u16> = HashMap::new(); // reg -> upvalue idx
        for &op in code {
            match op {
                Op::LoadUpvalue { dst, idx } => {
                    upvalue_dests.insert(dst, idx);
                }
                Op::Move { dst, src } | Op::Force { dst, src } => {
                    if let Some(&uv_idx) = upvalue_dests.get(&src) {
                        upvalue_dests.insert(dst, uv_idx);
                    } else {
                        upvalue_dests.remove(&dst);
                    }
                }
                Op::Call { callee, .. } | Op::TailCall { callee, .. } => {
                    let uv_idx = *upvalue_dests.get(&callee)?;
                    match self_upvalue_idx {
                        None => self_upvalue_idx = Some(uv_idx),
                        Some(prev) if prev == uv_idx => {}
                        _ => return None,
                    }
                }
                _ => {}
            }
        }

        // Phase 1b: Validate all opcodes, collect captured integer upvalues, infer return type.
        let mut int_upvalue_indices = [0u16; MAX_JIT_INT_UPVALS];
        let mut num_int_upvalues: u8 = 0;
        let mut uv_to_slot: HashMap<u16, usize> = HashMap::new();
        let mut block_starts: BTreeSet<usize> = BTreeSet::new();
        block_starts.insert(0);

        let num_regs = chunk.num_regs.max(1) as usize;
        let mut reg_kinds = vec![RegKind::Unknown; num_regs];
        reg_kinds[0] = RegKind::Int;
        let mut inferred_return: Option<bool> = None; // Some(true) = Bool, Some(false) = Int

        for (pc, &op) in code.iter().enumerate() {
            match op {
                Op::LoadInt { dst, .. } => reg_kinds[dst as usize] = RegKind::Int,
                Op::LoadBool { dst, .. } => reg_kinds[dst as usize] = RegKind::Bool,
                Op::LoadConst { dst, idx } => {
                    if !matches!(chunk.constants.get(idx as usize), Some(Constant::Int(_))) {
                        return None;
                    }
                    reg_kinds[dst as usize] = RegKind::Int;
                }
                Op::LoadUpvalue { dst, idx } => {
                    if Some(idx) == self_upvalue_idx {
                        reg_kinds[dst as usize] = RegKind::SelfClosure;
                    } else {
                        if let std::collections::hash_map::Entry::Vacant(e) = uv_to_slot.entry(idx)
                        {
                            let slot = num_int_upvalues as usize;
                            if slot >= MAX_JIT_INT_UPVALS {
                                return None;
                            }
                            int_upvalue_indices[slot] = idx;
                            e.insert(slot);
                            num_int_upvalues += 1;
                        }
                        reg_kinds[dst as usize] = RegKind::Int;
                    }
                }
                Op::Move { dst, src } | Op::Force { dst, src } => {
                    reg_kinds[dst as usize] = reg_kinds[src as usize];
                }
                Op::Add { dst, lhs, rhs }
                | Op::Sub { dst, lhs, rhs }
                | Op::Mul { dst, lhs, rhs }
                | Op::Div { dst, lhs, rhs } => {
                    if reg_kinds[lhs as usize] == RegKind::Bool
                        || reg_kinds[rhs as usize] == RegKind::Bool
                        || reg_kinds[lhs as usize] == RegKind::SelfClosure
                        || reg_kinds[rhs as usize] == RegKind::SelfClosure
                    {
                        return None;
                    }
                    reg_kinds[dst as usize] = RegKind::Int;
                }
                Op::Neg { dst, src } => {
                    if reg_kinds[src as usize] == RegKind::Bool
                        || reg_kinds[src as usize] == RegKind::SelfClosure
                    {
                        return None;
                    }
                    reg_kinds[dst as usize] = RegKind::Int;
                }
                Op::Not { dst, src } => {
                    if reg_kinds[src as usize] != RegKind::Bool {
                        return None;
                    }
                    reg_kinds[dst as usize] = RegKind::Bool;
                }
                Op::Eq { dst, lhs, rhs }
                | Op::Neq { dst, lhs, rhs }
                | Op::Lt { dst, lhs, rhs }
                | Op::Le { dst, lhs, rhs }
                | Op::Gt { dst, lhs, rhs }
                | Op::Ge { dst, lhs, rhs } => {
                    if reg_kinds[lhs as usize] == RegKind::SelfClosure
                        || reg_kinds[rhs as usize] == RegKind::SelfClosure
                    {
                        return None;
                    }
                    reg_kinds[dst as usize] = RegKind::Bool;
                }
                Op::Jump { offset } => {
                    let target = (pc as isize + 1 + offset as isize) as usize;
                    if target >= code.len() {
                        return None;
                    }
                    block_starts.insert(target);
                    if pc + 1 < code.len() {
                        block_starts.insert(pc + 1);
                    }
                }
                Op::JumpIfFalse { offset, .. } | Op::JumpIfTrue { offset, .. } => {
                    let target = (pc as isize + 1 + offset as isize) as usize;
                    if target >= code.len() {
                        return None;
                    }
                    block_starts.insert(target);
                    if pc + 1 < code.len() {
                        block_starts.insert(pc + 1);
                    }
                }
                Op::Call { dst, callee, .. } => {
                    if reg_kinds[callee as usize] != RegKind::SelfClosure {
                        return None;
                    }
                    // Self-recursive calls return Int (recursive bool kernels fall back)
                    reg_kinds[dst as usize] = RegKind::Int;
                }
                Op::TailCall { callee, .. } => {
                    if reg_kinds[callee as usize] != RegKind::SelfClosure {
                        return None;
                    }
                }
                Op::Return { src } => {
                    let is_bool = match reg_kinds[src as usize] {
                        RegKind::Bool => true,
                        RegKind::Int => false,
                        _ => return None,
                    };
                    match inferred_return {
                        None => inferred_return = Some(is_bool),
                        Some(prev) if prev == is_bool => {}
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }

        let returns_bool = inferred_return?;
        if returns_bool && self_upvalue_idx.is_some() {
            // Keep recursive functions strictly int-returning for simplicity
            return None;
        }

        // Phase 2: Build Cranelift IR (`extern "C" fn(arg: i64, upvals: *const i64, out_ptr: *mut i64) -> i8`)
        let ptr_ty = self.module.target_config().pointer_type();
        let mut sig = self.module.make_signature();
        sig.params.push(AbiParam::new(types::I64)); // arg
        sig.params.push(AbiParam::new(ptr_ty)); // upvals
        sig.params.push(AbiParam::new(ptr_ty)); // out_ptr
        sig.returns.push(AbiParam {
            value_type: types::I8,
            purpose: ArgumentPurpose::Normal,
            extension: ArgumentExtension::Uext,
        }); // ok (1 = ok, 0 = deopt), zero-extended for aarch64-apple-darwin C ABI

        let fname = format!("jix_jit_chunk_{}", chunk.id);
        let func_id = self
            .module
            .declare_function(&fname, Linkage::Local, &sig)
            .ok()?;

        let mut ctx = self.module.make_context();
        ctx.func.signature = sig;

        let mut fb_ctx = FunctionBuilderContext::new();
        {
            let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
            let self_ref = self.module.declare_func_in_func(func_id, builder.func);

            let mut pc_to_block: HashMap<usize, cranelift_codegen::ir::Block> = HashMap::new();
            for &bpc in &block_starts {
                pc_to_block.insert(bpc, builder.create_block());
            }
            let deopt_block = builder.create_block();

            // Entry block receives `(arg, upvals_ptr, out_ptr)`
            let entry = pc_to_block[&0];
            builder.append_block_params_for_function_params(entry);
            builder.switch_to_block(entry);

            let arg_val = builder.block_params(entry)[0];
            let upvals_ptr = builder.block_params(entry)[1];
            let out_ptr = builder.block_params(entry)[2];

            // Preload captured integer upvalues into SSA values at entry
            let mut loaded_upvals = Vec::with_capacity(num_int_upvalues as usize);
            for slot in 0..num_int_upvalues as usize {
                let v = builder.ins().load(
                    types::I64,
                    cranelift_codegen::ir::MemFlags::trusted(),
                    upvals_ptr,
                    (slot * 8) as i32,
                );
                loaded_upvals.push(v);
            }

            let zero = builder.ins().iconst(types::I64, 0);
            let mut vars = Vec::with_capacity(num_regs);
            for i in 0..num_regs {
                let v = Variable::from_u32(i as u32);
                builder.declare_var(v, types::I64);
                builder.def_var(v, if i == 0 { arg_val } else { zero });
                vars.push(v);
            }

            let call_out_slot =
                builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                    cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                    8,
                    3,
                ));
            let call_out_ptr = builder.ins().stack_addr(ptr_ty, call_out_slot, 0);

            let mut terminated = false;
            for (pc, &op) in code.iter().enumerate() {
                if pc > 0
                    && let Some(&blk) = pc_to_block.get(&pc)
                {
                    if !terminated {
                        builder.ins().jump(blk, &[]);
                    }
                    builder.switch_to_block(blk);
                    terminated = false;
                }
                if terminated {
                    continue;
                }

                match op {
                    Op::LoadInt { dst, val } => {
                        let c = builder.ins().iconst(types::I64, val as i64);
                        builder.def_var(vars[dst as usize], c);
                    }
                    Op::LoadBool { dst, val } => {
                        let c = builder.ins().iconst(types::I64, val as i64);
                        builder.def_var(vars[dst as usize], c);
                    }
                    Op::LoadConst { dst, idx } => {
                        if let Constant::Int(n) = chunk.constants[idx as usize] {
                            let c = builder.ins().iconst(types::I64, n);
                            builder.def_var(vars[dst as usize], c);
                        }
                    }
                    Op::LoadUpvalue { dst, idx } => {
                        if let Some(&slot) = uv_to_slot.get(&idx) {
                            builder.def_var(vars[dst as usize], loaded_upvals[slot]);
                        } else {
                            // Self-closure handle placeholder
                            builder.def_var(vars[dst as usize], zero);
                        }
                    }
                    Op::Move { dst, src } | Op::Force { dst, src } => {
                        let v = builder.use_var(vars[src as usize]);
                        builder.def_var(vars[dst as usize], v);
                    }
                    Op::Add { dst, lhs, rhs } => {
                        let a = builder.use_var(vars[lhs as usize]);
                        let b = builder.use_var(vars[rhs as usize]);
                        let (sum, overflow) = builder.ins().sadd_overflow(a, b);
                        let cont = builder.create_block();
                        builder.ins().brif(overflow, deopt_block, &[], cont, &[]);
                        builder.switch_to_block(cont);
                        builder.def_var(vars[dst as usize], sum);
                    }
                    Op::Sub { dst, lhs, rhs } => {
                        let a = builder.use_var(vars[lhs as usize]);
                        let b = builder.use_var(vars[rhs as usize]);
                        let (diff, overflow) = builder.ins().ssub_overflow(a, b);
                        let cont = builder.create_block();
                        builder.ins().brif(overflow, deopt_block, &[], cont, &[]);
                        builder.switch_to_block(cont);
                        builder.def_var(vars[dst as usize], diff);
                    }
                    Op::Mul { dst, lhs, rhs } => {
                        let a = builder.use_var(vars[lhs as usize]);
                        let b = builder.use_var(vars[rhs as usize]);
                        let (prod, overflow) = builder.ins().smul_overflow(a, b);
                        let cont = builder.create_block();
                        builder.ins().brif(overflow, deopt_block, &[], cont, &[]);
                        builder.switch_to_block(cont);
                        builder.def_var(vars[dst as usize], prod);
                    }
                    Op::Div { dst, lhs, rhs } => {
                        let a = builder.use_var(vars[lhs as usize]);
                        let b = builder.use_var(vars[rhs as usize]);
                        let is_zero = builder.ins().icmp_imm(IntCC::Equal, b, 0);
                        let check_ov = builder.create_block();
                        builder.ins().brif(is_zero, deopt_block, &[], check_ov, &[]);
                        builder.switch_to_block(check_ov);
                        let is_min = builder.ins().icmp_imm(IntCC::Equal, a, i64::MIN);
                        let is_neg1 = builder.ins().icmp_imm(IntCC::Equal, b, -1);
                        let div_ov = builder.ins().band(is_min, is_neg1);
                        let do_div = builder.create_block();
                        builder.ins().brif(div_ov, deopt_block, &[], do_div, &[]);
                        builder.switch_to_block(do_div);
                        let q = builder.ins().sdiv(a, b);
                        builder.def_var(vars[dst as usize], q);
                    }
                    Op::Neg { dst, src } => {
                        let a = builder.use_var(vars[src as usize]);
                        let (neg, overflow) = builder.ins().ssub_overflow(zero, a);
                        let cont = builder.create_block();
                        builder.ins().brif(overflow, deopt_block, &[], cont, &[]);
                        builder.switch_to_block(cont);
                        builder.def_var(vars[dst as usize], neg);
                    }
                    Op::Not { dst, src } => {
                        let a = builder.use_var(vars[src as usize]);
                        let cmp = builder.ins().icmp_imm(IntCC::Equal, a, 0);
                        let ext = builder.ins().uextend(types::I64, cmp);
                        builder.def_var(vars[dst as usize], ext);
                    }
                    Op::Eq { dst, lhs, rhs }
                    | Op::Neq { dst, lhs, rhs }
                    | Op::Lt { dst, lhs, rhs }
                    | Op::Le { dst, lhs, rhs }
                    | Op::Gt { dst, lhs, rhs }
                    | Op::Ge { dst, lhs, rhs } => {
                        let cc = match op {
                            Op::Eq { .. } => IntCC::Equal,
                            Op::Neq { .. } => IntCC::NotEqual,
                            Op::Lt { .. } => IntCC::SignedLessThan,
                            Op::Le { .. } => IntCC::SignedLessThanOrEqual,
                            Op::Gt { .. } => IntCC::SignedGreaterThan,
                            Op::Ge { .. } => IntCC::SignedGreaterThanOrEqual,
                            _ => unreachable!(),
                        };
                        let a = builder.use_var(vars[lhs as usize]);
                        let b = builder.use_var(vars[rhs as usize]);
                        let cmp = builder.ins().icmp(cc, a, b);
                        let ext = builder.ins().uextend(types::I64, cmp);
                        builder.def_var(vars[dst as usize], ext);
                    }
                    Op::Jump { offset } => {
                        let target = (pc as isize + 1 + offset as isize) as usize;
                        builder.ins().jump(pc_to_block[&target], &[]);
                        terminated = true;
                    }
                    Op::JumpIfFalse { cond, offset } => {
                        let target = (pc as isize + 1 + offset as isize) as usize;
                        let c = builder.use_var(vars[cond as usize]);
                        let is_zero = builder.ins().icmp_imm(IntCC::Equal, c, 0);
                        let fallthrough = pc_to_block[&(pc + 1)];
                        builder
                            .ins()
                            .brif(is_zero, pc_to_block[&target], &[], fallthrough, &[]);
                        terminated = true;
                    }
                    Op::JumpIfTrue { cond, offset } => {
                        let target = (pc as isize + 1 + offset as isize) as usize;
                        let c = builder.use_var(vars[cond as usize]);
                        let is_nonzero = builder.ins().icmp_imm(IntCC::NotEqual, c, 0);
                        let fallthrough = pc_to_block[&(pc + 1)];
                        builder
                            .ins()
                            .brif(is_nonzero, pc_to_block[&target], &[], fallthrough, &[]);
                        terminated = true;
                    }
                    Op::Call { dst, arg, .. } => {
                        let a = builder.use_var(vars[arg as usize]);
                        let call = builder.ins().call(self_ref, &[a, upvals_ptr, call_out_ptr]);
                        let ok = builder.inst_results(call)[0];
                        let ok_bool = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                        let cont = builder.create_block();
                        builder.ins().brif(ok_bool, cont, &[], deopt_block, &[]);
                        builder.switch_to_block(cont);
                        let res = builder.ins().load(
                            types::I64,
                            cranelift_codegen::ir::MemFlags::trusted(),
                            call_out_ptr,
                            0,
                        );
                        builder.def_var(vars[dst as usize], res);
                    }
                    Op::TailCall { arg, .. } => {
                        let a = builder.use_var(vars[arg as usize]);
                        let call = builder.ins().call(self_ref, &[a, upvals_ptr, out_ptr]);
                        let ok = builder.inst_results(call)[0];
                        builder.ins().return_(&[ok]);
                        terminated = true;
                    }
                    Op::Return { src } => {
                        let v = builder.use_var(vars[src as usize]);
                        builder.ins().store(
                            cranelift_codegen::ir::MemFlags::trusted(),
                            v,
                            out_ptr,
                            0,
                        );
                        let one = builder.ins().iconst(types::I8, 1);
                        builder.ins().return_(&[one]);
                        terminated = true;
                    }
                    _ => return None,
                }
            }

            // Deopt block returns 0 -> caller falls back to bytecode VM
            builder.switch_to_block(deopt_block);
            let zero_i8 = builder.ins().iconst(types::I8, 0);
            builder.ins().return_(&[zero_i8]);

            builder.seal_all_blocks();
            builder.finalize();
        }

        self.module.define_function(func_id, &mut ctx).ok()?;
        self.module.clear_context(&mut ctx);
        self.module.finalize_definitions().ok()?;

        let code_ptr = self.module.get_finalized_function(func_id);
        // SAFETY: `code_ptr` is the finalized machine code for `func_id` with exact `JitIntFn` ABI.
        let func: JitIntFn = unsafe { std::mem::transmute(code_ptr) };

        Some(CompiledIntFn {
            func,
            self_upvalue_idx,
            int_upvalue_indices,
            num_int_upvalues,
            returns_bool,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jix_arena::Interner;
    use jix_ir::compile;
    use jix_syntax::parse;

    #[test]
    fn jit_compiles_and_executes_recursive_fib() {
        let interner = Interner::new();
        let src = "let fib = n: if n <= 1 then n else fib (n - 1) + fib (n - 2); in fib 25";
        let ast = parse(src).unwrap();
        let prog = compile(&ast, src, &interner, 0, 0, &[]).unwrap();

        let fib_chunk = prog
            .chunks
            .iter()
            .find(|c| matches!(c.param, Some(ParamSpec::Simple(_))))
            .expect("fib chunk");

        let mut jit = JitEngine::new().expect("init jit");
        let compiled = jit
            .try_compile(fib_chunk)
            .expect("fib compiles to native code");
        assert!(!compiled.returns_bool);
        assert_eq!(JitEngine::call_int(compiled, 0), Some(0));
        assert_eq!(JitEngine::call_int(compiled, 1), Some(1));
        assert_eq!(JitEngine::call_int(compiled, 10), Some(55));
        assert_eq!(JitEngine::call_int(compiled, 25), Some(75025));
    }

    #[test]
    fn jit_compiles_upvalue_div_and_bool_predicates() {
        let interner = Interner::new();
        let src = "let k = 10; in x: (x / 2) < k";
        let ast = parse(src).unwrap();
        let prog = compile(&ast, src, &interner, 0, 0, &[]).unwrap();
        let lambda = prog
            .chunks
            .iter()
            .find(|c| matches!(c.param, Some(ParamSpec::Simple(_))))
            .expect("lambda chunk");

        let mut jit = JitEngine::new().expect("init jit");
        let compiled = jit
            .try_compile(lambda)
            .expect("upvalue + div + bool predicate compiles");
        assert!(compiled.returns_bool);
        assert_eq!(compiled.num_int_upvalues, 1);
        assert_eq!(
            JitEngine::call_int_with_upvals(compiled, 18, &[10]),
            Some(1)
        );
        assert_eq!(
            JitEngine::call_int_with_upvals(compiled, 20, &[10]),
            Some(0)
        );
    }

    #[test]
    fn jit_compiles_curried_2arg_adder_and_comparator() {
        let interner = Interner::new();
        let mut jit = JitEngine::new().expect("init jit");

        let src_add = "a: b: a + b";
        let ast_add = parse(src_add).unwrap();
        let prog_add = compile(&ast_add, src_add, &interner, 0, 0, &[]).unwrap();
        let outer_add = prog_add
            .chunks
            .iter()
            .find(|c| {
                matches!(c.param, Some(ParamSpec::Simple(_)))
                    && c.code.iter().any(|op| matches!(op, Op::MakeClosure { .. }))
            })
            .expect("outer curried adder");
        let c_add = jit
            .try_compile_curried2(outer_add, &prog_add.chunks)
            .expect("curried adder compiles");
        assert!(!c_add.inner.returns_bool);
        assert_eq!(JitEngine::call_int2(c_add, 17, 25), Some(42));

        let src_lt = "a: b: a < b";
        let ast_lt = parse(src_lt).unwrap();
        let prog_lt = compile(&ast_lt, src_lt, &interner, 0, 0, &[]).unwrap();
        let mut jit_lt = JitEngine::new().expect("init jit");
        let outer_lt = prog_lt
            .chunks
            .iter()
            .find(|c| {
                matches!(c.param, Some(ParamSpec::Simple(_)))
                    && c.code.iter().any(|op| matches!(op, Op::MakeClosure { .. }))
            })
            .expect("outer curried lt");
        let c_lt = jit_lt
            .try_compile_curried2(outer_lt, &prog_lt.chunks)
            .expect("curried comparator compiles");
        assert!(c_lt.inner.returns_bool);
        assert_eq!(JitEngine::call_int2(c_lt, 3, 5), Some(1));
        assert_eq!(JitEngine::call_int2(c_lt, 5, 3), Some(0));
    }
}
