// Audited unsafe crate — optional Tier 1 Cranelift JIT backend (see SPEC.md)

use std::collections::{BTreeSet, HashMap};

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{AbiParam, InstBuilder, types};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use jix_ir::{Chunk, ChunkId, Constant, Op, ParamSpec};

/// Compiled native function signature for pure `i64 -> i64` Nix closures.
///
/// Arguments: `(arg: i64, out_result: *mut i64) -> u8`
/// Returns `1` on success (result stored in `*out_result`), or `0` on deopt/overflow
/// (caller falls back transparently to the bytecode VM).
pub type JitIntFn = unsafe extern "C" fn(i64, *mut i64) -> u8;

/// Metadata about a JIT-compiled closure chunk.
#[derive(Clone, Copy, Debug)]
pub struct CompiledIntFn {
    pub func: JitIntFn,
    /// Optional upvalue index that MUST point to this same closure (for self-recursion).
    pub self_upvalue_idx: Option<u16>,
}

/// Optional Cranelift JIT engine for compiling hot pure-integer Nix closures
/// (such as `fib`, numeric loops, and recursive kernels) directly to native machine code.
pub struct JitEngine {
    module: JITModule,
    compiled: HashMap<ChunkId, Option<CompiledIntFn>>,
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
        })
    }

    /// Look up an already-compiled native function for `chunk_id` (read-only, thread-safe).
    #[inline]
    pub fn get(&self, chunk_id: ChunkId) -> Option<CompiledIntFn> {
        self.compiled.get(&chunk_id).copied().flatten()
    }

    /// Invoke a compiled native `i64 -> i64` function safely.
    /// Returns `Some(result)` on success (in 47-bit inline int range) or `None` to fall back to VM.
    #[inline]
    pub fn call_int(compiled: CompiledIntFn, arg: i64) -> Option<i64> {
        let mut out: i64 = 0;
        // SAFETY: `compiled.func` was produced by Cranelift with exact `extern "C" fn(i64, *mut i64) -> u8`
        // signature, finalized in `JITModule`, and `out` is a valid stack pointer.
        let ok = unsafe { (compiled.func)(arg, &mut out as *mut i64) };
        if ok != 0 && (jix_value::SMALL_INT_MIN..=jix_value::SMALL_INT_MAX).contains(&out) {
            Some(out)
        } else {
            None
        }
    }

    /// Attempt to JIT-compile a hot bytecode `Chunk` into native `i64 -> i64` machine code.
    ///
    /// Returns `Some(CompiledIntFn)` if the chunk matches our pure integer/self-recursive
    /// subset, or `None` if it uses non-numeric operations (memoized so we never retry).
    pub fn try_compile(&mut self, chunk: &Chunk) -> Option<CompiledIntFn> {
        if let Some(&cached) = self.compiled.get(&chunk.id) {
            return cached;
        }
        let result = self.compile_int_chunk(chunk);
        self.compiled.insert(chunk.id, result);
        result
    }

    fn compile_int_chunk(&mut self, chunk: &Chunk) -> Option<CompiledIntFn> {
        // Must be a simple 1-arg lambda `x: body`
        if !matches!(chunk.param, Some(ParamSpec::Simple(_))) {
            return None;
        }
        if chunk.code.is_empty() {
            return None;
        }

        // Phase 1: Validate all opcodes & detect single self-recursive upvalue (if any).
        let mut self_upvalue_idx: Option<u16> = None;
        let mut self_regs: BTreeSet<u16> = BTreeSet::new();
        let mut block_starts: BTreeSet<usize> = BTreeSet::new();
        block_starts.insert(0);

        for (pc, &op) in chunk.code.iter().enumerate() {
            match op {
                Op::LoadInt { .. }
                | Op::LoadBool { .. }
                | Op::Move { .. }
                | Op::Force { .. }
                | Op::Add { .. }
                | Op::Sub { .. }
                | Op::Mul { .. }
                | Op::Neg { .. }
                | Op::Not { .. }
                | Op::Eq { .. }
                | Op::Neq { .. }
                | Op::Lt { .. }
                | Op::Le { .. }
                | Op::Gt { .. }
                | Op::Ge { .. }
                | Op::Return { .. } => {}
                Op::LoadConst { idx, .. } => {
                    if !matches!(chunk.constants.get(idx as usize), Some(Constant::Int(_))) {
                        return None;
                    }
                }
                Op::LoadUpvalue { dst, idx } => {
                    match self_upvalue_idx {
                        None => self_upvalue_idx = Some(idx),
                        Some(prev) if prev == idx => {}
                        _ => return None, // Multiple distinct upvalues -> bail to VM
                    }
                    self_regs.insert(dst);
                }
                Op::Jump { offset } => {
                    let target = (pc as isize + 1 + offset as isize) as usize;
                    if target >= chunk.code.len() {
                        return None;
                    }
                    block_starts.insert(target);
                    if pc + 1 < chunk.code.len() {
                        block_starts.insert(pc + 1);
                    }
                }
                Op::JumpIfFalse { offset, .. } | Op::JumpIfTrue { offset, .. } => {
                    let target = (pc as isize + 1 + offset as isize) as usize;
                    if target >= chunk.code.len() {
                        return None;
                    }
                    block_starts.insert(target);
                    if pc + 1 < chunk.code.len() {
                        block_starts.insert(pc + 1);
                    }
                }
                Op::Call { callee, .. } | Op::TailCall { callee, .. } => {
                    // Only allow self-recursive calls where `callee` came from `self_upvalue_idx`
                    if !self_regs.contains(&callee) {
                        return None;
                    }
                }
                _ => return None,
            }
        }

        // Phase 2: Build Cranelift IR (`extern "C" fn(arg: i64, out_ptr: *mut i64) -> i8`)
        let ptr_ty = self.module.target_config().pointer_type();
        let mut sig = self.module.make_signature();
        sig.params.push(AbiParam::new(types::I64)); // arg
        sig.params.push(AbiParam::new(ptr_ty)); // out_ptr
        sig.returns.push(AbiParam::new(types::I8)); // ok (1 = ok, 0 = deopt)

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

            // Create a Cranelift block for every bytecode block start
            let mut pc_to_block: HashMap<usize, cranelift_codegen::ir::Block> = HashMap::new();
            for &bpc in &block_starts {
                pc_to_block.insert(bpc, builder.create_block());
            }
            let deopt_block = builder.create_block();

            // Entry block receives `(arg, out_ptr)`
            let entry = pc_to_block[&0];
            builder.append_block_params_for_function_params(entry);
            builder.switch_to_block(entry);

            let arg_val = builder.block_params(entry)[0];
            let out_ptr = builder.block_params(entry)[1];

            // Declare SSA variables for every VM register
            let num_regs = chunk.num_regs.max(1) as usize;
            let zero = builder.ins().iconst(types::I64, 0);
            let mut vars = Vec::with_capacity(num_regs);
            for i in 0..num_regs {
                let v = Variable::from_u32(i as u32);
                builder.declare_var(v, types::I64);
                builder.def_var(v, if i == 0 { arg_val } else { zero });
                vars.push(v);
            }

            // Stack slot for receiving recursive call results
            let call_out_slot =
                builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                    cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                    8,
                    3,
                ));
            let call_out_ptr = builder.ins().stack_addr(ptr_ty, call_out_slot, 0);

            let mut terminated = false;
            for (pc, &op) in chunk.code.iter().enumerate() {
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
                    Op::LoadUpvalue { dst, .. } => {
                        // Self-closure handle placeholder (unused arithmetically)
                        builder.def_var(vars[dst as usize], zero);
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
                        let call = builder.ins().call(self_ref, &[a, call_out_ptr]);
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
                        let call = builder.ins().call(self_ref, &[a, out_ptr]);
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

        // Find the `fib` lambda chunk
        let fib_chunk = prog
            .chunks
            .iter()
            .find(|c| matches!(c.param, Some(ParamSpec::Simple(_))))
            .expect("fib chunk");

        let mut jit = JitEngine::new().expect("init jit");
        let compiled = jit
            .try_compile(fib_chunk)
            .expect("fib compiles to native code");
        assert_eq!(JitEngine::call_int(compiled, 0), Some(0));
        assert_eq!(JitEngine::call_int(compiled, 1), Some(1));
        assert_eq!(JitEngine::call_int(compiled, 10), Some(55));
        assert_eq!(JitEngine::call_int(compiled, 25), Some(75025));
    }
}
