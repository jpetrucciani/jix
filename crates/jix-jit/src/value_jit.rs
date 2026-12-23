//! Value-level Tier-1 Cranelift JIT for ultra-hot general Nix closures
//! (`lib/modules.nix`, `lib/options.nix`, `make-derivation.nix`, `lib/attrsets.nix`,
//! `lib/strings.nix`, `lib/customisation.nix`, `computed-team-list.nix`).
//!
//! Operates directly on 64-bit NaN-boxed `jix_value::Value` words with inline native fast paths
//! for thunk forcing, tag predicates (`JumpIfNotTag`), plain-string equality (`JumpIfNeqStr`),
//! inline 47-bit integer arithmetic/comparisons, and boolean branching, while calling back into
//! the safe `ValueJitHost` trait (implemented by `jix-vm` under `#![forbid(unsafe_code)]`) for
//! attrset lookups, calls, builtins, and heap allocations. Any runtime error or unsupported edge
//! case returns `0` (clean deopt to the bytecode VM for 100% exact Nix error & span reporting).

use std::collections::{BTreeSet, HashMap};
use std::ffi::c_void;
use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::{
    AbiParam, ArgumentExtension, ArgumentPurpose, InstBuilder, MemFlags, StackSlot, StackSlotData,
    StackSlotKind, types,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};
use jix_arena::StringId;
use jix_ir::{CaptureSource, Chunk, ChunkId, Constant, Op};
use jix_value::{
    ATTRSET_FLAG_OFFSET, ATTRSET_KEYS_OFFSET, ATTRSET_LEN_OFFSET, ATTRSET_SPECIAL_MASK,
    ATTRSET_VALS_OFFSET, SMALL_INT_MAX, SMALL_INT_MIN, THUNK_RESULT_OFFSET, THUNK_STATE_OFFSET,
    VALUE_PAYLOAD_MASK, VALUE_TAG_PREFIX_ATTRSET, VALUE_TAG_PREFIX_BIG_INT, VALUE_TAG_PREFIX_BOOL,
    VALUE_TAG_PREFIX_BUILTIN, VALUE_TAG_PREFIX_CLOSURE, VALUE_TAG_PREFIX_CTX_STRING,
    VALUE_TAG_PREFIX_LIST, VALUE_TAG_PREFIX_LONG_STRING, VALUE_TAG_PREFIX_NULL,
    VALUE_TAG_PREFIX_PARTIAL_BUILTIN, VALUE_TAG_PREFIX_PATH, VALUE_TAG_PREFIX_PLAIN_STRING,
    VALUE_TAG_PREFIX_SMALL_INT, VALUE_TAG_PREFIX_THUNK, VALUE_TAG_SHIFT, Value,
};

/// 16-byte monomorphic inline shape cache entry owned by `ValueJitEngine`.
///
/// Validates `(keys_ptr, len)` of a flat non-empty `AttrSet` directly in native machine code:
/// - `keys_ptr == 0`: uninitialized PIC slot.
/// - `idx == u32::MAX`: cached negative hit (`key` is absent from this shape).
/// - `idx < len`: cached positive hit (`vals_ptr[idx]` holds the attribute value).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ShapePicEntry {
    keys_ptr: u64,
    len: u32,
    idx: u32,
}

const _: () = assert!(std::mem::size_of::<ShapePicEntry>() == 16);
const _: () = assert!(THUNK_STATE_OFFSET == 0);
const PIC_KEYS_OFFSET: i32 = offset_of!(ShapePicEntry, keys_ptr) as i32;
const PIC_LEN_OFFSET: i32 = offset_of!(ShapePicEntry, len) as i32;
const PIC_IDX_OFFSET: i32 = offset_of!(ShapePicEntry, idx) as i32;

/// Construct an `AbiParam` with `ArgumentExtension::Uext` for narrow unsigned C-ABI integers
/// (`u8` / `u16`), required by Apple Silicon (`aarch64-apple-darwin`) AAPCS64 calling conventions.
#[inline]
fn c_abi_param(ty: types::Type) -> AbiParam {
    if ty == types::I8 || ty == types::I16 {
        AbiParam {
            value_type: ty,
            purpose: ArgumentPurpose::Normal,
            extension: ArgumentExtension::Uext,
        }
    } else {
        AbiParam::new(ty)
    }
}

/// Binary/unary slow-path operator tags passed to `ValueJitHost::jit_binop`.
pub const JIT_OP_ADD: u8 = 0;
pub const JIT_OP_SUB: u8 = 1;
pub const JIT_OP_MUL: u8 = 2;
pub const JIT_OP_DIV: u8 = 3;
pub const JIT_OP_LT: u8 = 4;
pub const JIT_OP_LE: u8 = 5;
pub const JIT_OP_GT: u8 = 6;
pub const JIT_OP_GE: u8 = 7;
pub const JIT_OP_ATTR_UPDATE: u8 = 8;
pub const JIT_OP_LIST_CONCAT: u8 = 9;
pub const JIT_OP_NEG: u8 = 10;

/// Safe host interface implemented by `Vm` (`#![forbid(unsafe_code)]`) for slow-path operations
/// invoked from Tier-1 Value-JIT compiled machine code.
pub trait ValueJitHost {
    fn jit_force(&mut self, val: Value) -> Option<Value>;
    fn jit_eq(&mut self, a: Value, b: Value) -> Option<bool>;
    fn jit_eq_str(&mut self, a: Value, rhs: StringId) -> Option<bool>;
    fn jit_binop(&mut self, op_kind: u8, a: Value, b: Value) -> Option<Value>;
    fn jit_has_attr(&mut self, set: Value, key: StringId) -> Option<bool>;
    fn jit_select_attr(&mut self, set: Value, key: StringId, force: bool) -> Option<Value>;
    /// Returns `None` on runtime error, `Some(None)` when missing/non-attrset, `Some(Some(v))` on hit.
    fn jit_try_select_attr(&mut self, set: Value, key: StringId) -> Option<Option<Value>>;
    /// Safe shape query for populating Value-JIT inline shape PICs on cache miss.
    fn jit_attrset_flat_shape(&self, set: Value, key: StringId) -> Option<(u64, u32, u32)>;
    fn jit_load_global(&mut self, name: StringId) -> Option<Value>;
    fn jit_call1(&mut self, callee: Value, arg: Value) -> Option<Value>;
    fn jit_call2(&mut self, callee: Value, arg1: Value, arg2: Value) -> Option<Value>;
    fn jit_call_builtin1(&mut self, builtin: u16, arg: Value) -> Option<Value>;
    fn jit_call_builtin2(&mut self, builtin: u16, arg1: Value, arg2: Value) -> Option<Value>;
    fn jit_call_builtin3(
        &mut self,
        builtin: u16,
        arg1: Value,
        arg2: Value,
        arg3: Value,
    ) -> Option<Value>;
    fn jit_make_static_attrset(
        &mut self,
        chunk_id: ChunkId,
        keys_const: u32,
        vals: &[Value],
    ) -> Option<Value>;
    fn jit_make_list(&mut self, vals: &[Value]) -> Value;
    fn jit_concat_strings(&mut self, vals: &[Value]) -> Option<Value>;
    fn jit_make_closure(&mut self, chunk: ChunkId, uvs: &[Value]) -> Value;
    fn jit_make_thunk(&mut self, chunk: ChunkId, uvs: &[Value]) -> Value;
    fn jit_make_select_thunk(&mut self, set: Value, key: StringId) -> Value;
    fn jit_alloc_thunk(&mut self) -> Value;
    fn jit_init_thunk(&mut self, thunk: Value, chunk: ChunkId, uvs: &[Value]);
    fn jit_init_select_thunk(&mut self, thunk: Value, set: Value, key: StringId);
    fn jit_make_dyn_attrset(
        &mut self,
        chunk_id: ChunkId,
        plan_const: u32,
        regs: &[Value],
    ) -> Option<Value>;
    fn jit_select_attr_dyn(&mut self, set: Value, key: Value) -> Option<Value>;
    /// Returns `None` on runtime error, `Some(None)` when missing/non-attrset, `Some(Some(v))` on hit.
    fn jit_try_select_attr_dyn(&mut self, set: Value, key: Value) -> Option<Option<Value>>;
    fn jit_check_no_extra_attrs(
        &mut self,
        chunk_id: ChunkId,
        allowed_const: u32,
        set: Value,
    ) -> bool;
    fn jit_match_formals(
        &mut self,
        chunk_id: ChunkId,
        table_const: u32,
        ellipsis: bool,
        set: Value,
        regs_out: &mut [Value],
    ) -> bool;
    fn jit_assert_bool(&mut self, val: Value) -> bool;
}

/// C-ABI vtable of host trampolines passed to compiled Value-JIT code.
#[repr(C)]
pub struct JitHostVtable {
    force: unsafe extern "C" fn(*mut c_void, u64, *mut u64) -> u8,
    eq: unsafe extern "C" fn(*mut c_void, u64, u64, *mut u64) -> u8,
    eq_str: unsafe extern "C" fn(*mut c_void, u64, u32, *mut u64) -> u8,
    binop: unsafe extern "C" fn(*mut c_void, u8, u64, u64, *mut u64) -> u8,
    has_attr: unsafe extern "C" fn(*mut c_void, u64, u32, *mut u64) -> u8,
    select_attr: unsafe extern "C" fn(*mut c_void, u64, u32, u8, *mut u64) -> u8,
    /// Returns `0` on error (deopt), `1` on missing/non-attrset, `2` on hit (written to `*out`).
    try_select_attr: unsafe extern "C" fn(*mut c_void, u64, u32, *mut u64) -> u8,
    has_attr_pic: unsafe extern "C" fn(*mut c_void, u64, u32, *mut ShapePicEntry, *mut u64) -> u8,
    select_attr_pic:
        unsafe extern "C" fn(*mut c_void, u64, u32, u8, *mut ShapePicEntry, *mut u64) -> u8,
    try_select_attr_pic:
        unsafe extern "C" fn(*mut c_void, u64, u32, *mut ShapePicEntry, *mut u64) -> u8,
    load_global: unsafe extern "C" fn(*mut c_void, u32, *mut u64) -> u8,
    call1: unsafe extern "C" fn(*mut c_void, u64, u64, *mut u64) -> u8,
    call2: unsafe extern "C" fn(*mut c_void, u64, u64, u64, *mut u64) -> u8,
    call_builtin1: unsafe extern "C" fn(*mut c_void, u16, u64, *mut u64) -> u8,
    call_builtin2: unsafe extern "C" fn(*mut c_void, u16, u64, u64, *mut u64) -> u8,
    call_builtin3: unsafe extern "C" fn(*mut c_void, u16, u64, u64, u64, *mut u64) -> u8,
    make_static_attrset:
        unsafe extern "C" fn(*mut c_void, u32, u32, *const u64, u32, *mut u64) -> u8,
    make_list: unsafe extern "C" fn(*mut c_void, *const u64, u32) -> u64,
    concat_strings: unsafe extern "C" fn(*mut c_void, *const u64, u32, *mut u64) -> u8,
    make_closure: unsafe extern "C" fn(*mut c_void, u32, *const u64, u32) -> u64,
    make_thunk: unsafe extern "C" fn(*mut c_void, u32, *const u64, u32) -> u64,
    make_select_thunk: unsafe extern "C" fn(*mut c_void, u64, u32) -> u64,
    alloc_thunk: unsafe extern "C" fn(*mut c_void) -> u64,
    init_thunk: unsafe extern "C" fn(*mut c_void, u64, u32, *const u64, u32),
    init_select_thunk: unsafe extern "C" fn(*mut c_void, u64, u64, u32),
    make_dyn_attrset: unsafe extern "C" fn(*mut c_void, u32, u32, *const u64, u32, *mut u64) -> u8,
    select_attr_dyn: unsafe extern "C" fn(*mut c_void, u64, u64, *mut u64) -> u8,
    try_select_attr_dyn: unsafe extern "C" fn(*mut c_void, u64, u64, *mut u64) -> u8,
    check_no_extra_attrs: unsafe extern "C" fn(*mut c_void, u32, u32, u64) -> u8,
    match_formals: unsafe extern "C" fn(*mut c_void, u32, u32, u8, u64, *mut u64, u32) -> u8,
    assert_bool: unsafe extern "C" fn(*mut c_void, u64) -> u8,
}

unsafe extern "C" fn tramp_force<H: ValueJitHost>(
    host: *mut c_void,
    val: u64,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let v = Value::from_bits(val);
    match h.jit_force(v) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_eq<H: ValueJitHost>(
    host: *mut c_void,
    a: u64,
    b: u64,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    match h.jit_eq(Value::from_bits(a), Value::from_bits(b)) {
        Some(r) => {
            unsafe { *out = Value::bool(r).to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_eq_str<H: ValueJitHost>(
    host: *mut c_void,
    a: u64,
    rhs: u32,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let Some(sid) = StringId::from_u32(rhs) else {
        return 0;
    };
    match h.jit_eq_str(Value::from_bits(a), sid) {
        Some(r) => {
            unsafe { *out = if r { 1 } else { 0 } };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_binop<H: ValueJitHost>(
    host: *mut c_void,
    op_kind: u8,
    a: u64,
    b: u64,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    match h.jit_binop(op_kind, Value::from_bits(a), Value::from_bits(b)) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_has_attr<H: ValueJitHost>(
    host: *mut c_void,
    set: u64,
    key: u32,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let Some(sid) = StringId::from_u32(key) else {
        return 0;
    };
    match h.jit_has_attr(Value::from_bits(set), sid) {
        Some(r) => {
            unsafe { *out = if r { 1 } else { 0 } };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_select_attr<H: ValueJitHost>(
    host: *mut c_void,
    set: u64,
    key: u32,
    force: u8,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let Some(sid) = StringId::from_u32(key) else {
        return 0;
    };
    match h.jit_select_attr(Value::from_bits(set), sid, force != 0) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_try_select_attr<H: ValueJitHost>(
    host: *mut c_void,
    set: u64,
    key: u32,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let Some(sid) = StringId::from_u32(key) else {
        return 0;
    };
    match h.jit_try_select_attr(Value::from_bits(set), sid) {
        None => 0,
        Some(None) => 1,
        Some(Some(r)) => {
            unsafe { *out = r.to_bits() };
            2
        }
    }
}

unsafe extern "C" fn tramp_has_attr_pic<H: ValueJitHost>(
    host: *mut c_void,
    set: u64,
    key: u32,
    pic: *mut ShapePicEntry,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let Some(sid) = StringId::from_u32(key) else {
        return 0;
    };
    let set_v = Value::from_bits(set);
    let shape = h.jit_attrset_flat_shape(set_v, sid);
    match h.jit_has_attr(set_v, sid) {
        Some(r) => {
            if let Some((keys_ptr, len, idx)) = shape {
                unsafe {
                    std::ptr::write(pic, ShapePicEntry { keys_ptr, len, idx });
                }
            }
            unsafe { *out = if r { 1 } else { 0 } };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_select_attr_pic<H: ValueJitHost>(
    host: *mut c_void,
    set: u64,
    key: u32,
    force: u8,
    pic: *mut ShapePicEntry,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let Some(sid) = StringId::from_u32(key) else {
        return 0;
    };
    let set_v = Value::from_bits(set);
    let shape = h.jit_attrset_flat_shape(set_v, sid);
    match h.jit_select_attr(set_v, sid, force != 0) {
        Some(r) => {
            if let Some((keys_ptr, len, idx)) = shape
                && idx != u32::MAX
            {
                unsafe {
                    std::ptr::write(pic, ShapePicEntry { keys_ptr, len, idx });
                }
            }
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_try_select_attr_pic<H: ValueJitHost>(
    host: *mut c_void,
    set: u64,
    key: u32,
    pic: *mut ShapePicEntry,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let Some(sid) = StringId::from_u32(key) else {
        return 0;
    };
    let set_v = Value::from_bits(set);
    let shape = h.jit_attrset_flat_shape(set_v, sid);
    match h.jit_try_select_attr(set_v, sid) {
        None => 0,
        Some(None) => {
            if let Some((keys_ptr, len, idx)) = shape {
                unsafe {
                    std::ptr::write(pic, ShapePicEntry { keys_ptr, len, idx });
                }
            }
            1
        }
        Some(Some(r)) => {
            if let Some((keys_ptr, len, idx)) = shape {
                unsafe {
                    std::ptr::write(pic, ShapePicEntry { keys_ptr, len, idx });
                }
            }
            unsafe { *out = r.to_bits() };
            2
        }
    }
}

/// Read-only PIC trampolines used by `call_value_fn_readonly` during multi-threaded parallel
/// evaluation: read already-warmed PIC entries inline, never mutate `ShapePicEntry` on miss
/// (guaranteeing zero data races across concurrent `ParWorker` threads!).
unsafe extern "C" fn tramp_has_attr_pic_ro<H: ValueJitHost>(
    host: *mut c_void,
    set: u64,
    key: u32,
    _pic: *mut ShapePicEntry,
    out: *mut u64,
) -> u8 {
    unsafe { tramp_has_attr::<H>(host, set, key, out) }
}

unsafe extern "C" fn tramp_select_attr_pic_ro<H: ValueJitHost>(
    host: *mut c_void,
    set: u64,
    key: u32,
    force: u8,
    _pic: *mut ShapePicEntry,
    out: *mut u64,
) -> u8 {
    unsafe { tramp_select_attr::<H>(host, set, key, force, out) }
}

unsafe extern "C" fn tramp_try_select_attr_pic_ro<H: ValueJitHost>(
    host: *mut c_void,
    set: u64,
    key: u32,
    _pic: *mut ShapePicEntry,
    out: *mut u64,
) -> u8 {
    unsafe { tramp_try_select_attr::<H>(host, set, key, out) }
}

unsafe extern "C" fn tramp_load_global<H: ValueJitHost>(
    host: *mut c_void,
    name: u32,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let Some(sid) = StringId::from_u32(name) else {
        return 0;
    };
    match h.jit_load_global(sid) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_call1<H: ValueJitHost>(
    host: *mut c_void,
    callee: u64,
    arg: u64,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    match h.jit_call1(Value::from_bits(callee), Value::from_bits(arg)) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_call2<H: ValueJitHost>(
    host: *mut c_void,
    callee: u64,
    arg1: u64,
    arg2: u64,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    match h.jit_call2(
        Value::from_bits(callee),
        Value::from_bits(arg1),
        Value::from_bits(arg2),
    ) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_call_builtin1<H: ValueJitHost>(
    host: *mut c_void,
    builtin: u16,
    arg: u64,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    match h.jit_call_builtin1(builtin, Value::from_bits(arg)) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_call_builtin2<H: ValueJitHost>(
    host: *mut c_void,
    builtin: u16,
    arg1: u64,
    arg2: u64,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    match h.jit_call_builtin2(builtin, Value::from_bits(arg1), Value::from_bits(arg2)) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_call_builtin3<H: ValueJitHost>(
    host: *mut c_void,
    builtin: u16,
    arg1: u64,
    arg2: u64,
    arg3: u64,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    match h.jit_call_builtin3(
        builtin,
        Value::from_bits(arg1),
        Value::from_bits(arg2),
        Value::from_bits(arg3),
    ) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_make_static_attrset<H: ValueJitHost>(
    host: *mut c_void,
    chunk_id: u32,
    keys_const: u32,
    vals_ptr: *const u64,
    len: u32,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let slice = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(vals_ptr as *const Value, len as usize) }
    };
    match h.jit_make_static_attrset(chunk_id, keys_const, slice) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_make_list<H: ValueJitHost>(
    host: *mut c_void,
    vals_ptr: *const u64,
    len: u32,
) -> u64 {
    let h = unsafe { &mut *(host as *mut H) };
    let slice = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(vals_ptr as *const Value, len as usize) }
    };
    h.jit_make_list(slice).to_bits()
}

unsafe extern "C" fn tramp_concat_strings<H: ValueJitHost>(
    host: *mut c_void,
    vals_ptr: *const u64,
    len: u32,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let slice = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(vals_ptr as *const Value, len as usize) }
    };
    match h.jit_concat_strings(slice) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_make_closure<H: ValueJitHost>(
    host: *mut c_void,
    chunk: u32,
    uvs_ptr: *const u64,
    len: u32,
) -> u64 {
    let h = unsafe { &mut *(host as *mut H) };
    let slice = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(uvs_ptr as *const Value, len as usize) }
    };
    h.jit_make_closure(chunk, slice).to_bits()
}

unsafe extern "C" fn tramp_make_thunk<H: ValueJitHost>(
    host: *mut c_void,
    chunk: u32,
    uvs_ptr: *const u64,
    len: u32,
) -> u64 {
    let h = unsafe { &mut *(host as *mut H) };
    let slice = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(uvs_ptr as *const Value, len as usize) }
    };
    h.jit_make_thunk(chunk, slice).to_bits()
}

unsafe extern "C" fn tramp_make_select_thunk<H: ValueJitHost>(
    host: *mut c_void,
    set: u64,
    key: u32,
) -> u64 {
    let h = unsafe { &mut *(host as *mut H) };
    let sid = StringId::from_u32(key).expect("valid StringId in MakeSelectThunk");
    h.jit_make_select_thunk(Value::from_bits(set), sid)
        .to_bits()
}

unsafe extern "C" fn tramp_alloc_thunk<H: ValueJitHost>(host: *mut c_void) -> u64 {
    let h = unsafe { &mut *(host as *mut H) };
    h.jit_alloc_thunk().to_bits()
}

unsafe extern "C" fn tramp_init_thunk<H: ValueJitHost>(
    host: *mut c_void,
    thunk: u64,
    chunk: u32,
    uvs: *const u64,
    len: u32,
) {
    let h = unsafe { &mut *(host as *mut H) };
    let slice = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(uvs as *const Value, len as usize) }
    };
    h.jit_init_thunk(Value::from_bits(thunk), chunk, slice);
}

unsafe extern "C" fn tramp_init_select_thunk<H: ValueJitHost>(
    host: *mut c_void,
    thunk: u64,
    set: u64,
    key: u32,
) {
    let h = unsafe { &mut *(host as *mut H) };
    let sid = StringId::from_u32(key).expect("valid StringId in InitSelectThunk");
    h.jit_init_select_thunk(Value::from_bits(thunk), Value::from_bits(set), sid);
}

unsafe extern "C" fn tramp_make_dyn_attrset<H: ValueJitHost>(
    host: *mut c_void,
    chunk_id: u32,
    plan_const: u32,
    regs: *const u64,
    len: u32,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let slice = if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(regs as *const Value, len as usize) }
    };
    match h.jit_make_dyn_attrset(chunk_id, plan_const, slice) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_select_attr_dyn<H: ValueJitHost>(
    host: *mut c_void,
    set: u64,
    key: u64,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    match h.jit_select_attr_dyn(Value::from_bits(set), Value::from_bits(key)) {
        Some(r) => {
            unsafe { *out = r.to_bits() };
            1
        }
        None => 0,
    }
}

unsafe extern "C" fn tramp_try_select_attr_dyn<H: ValueJitHost>(
    host: *mut c_void,
    set: u64,
    key: u64,
    out: *mut u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    match h.jit_try_select_attr_dyn(Value::from_bits(set), Value::from_bits(key)) {
        None => 0,
        Some(None) => 1,
        Some(Some(r)) => {
            unsafe { *out = r.to_bits() };
            2
        }
    }
}

unsafe extern "C" fn tramp_check_no_extra_attrs<H: ValueJitHost>(
    host: *mut c_void,
    chunk_id: u32,
    allowed_const: u32,
    set: u64,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    if h.jit_check_no_extra_attrs(chunk_id, allowed_const, Value::from_bits(set)) {
        1
    } else {
        0
    }
}

unsafe extern "C" fn tramp_match_formals<H: ValueJitHost>(
    host: *mut c_void,
    chunk_id: u32,
    table_const: u32,
    ellipsis: u8,
    set: u64,
    regs_out: *mut u64,
    num_regs: u32,
) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    let slice = if num_regs == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(regs_out as *mut Value, num_regs as usize) }
    };
    if h.jit_match_formals(
        chunk_id,
        table_const,
        ellipsis != 0,
        Value::from_bits(set),
        slice,
    ) {
        1
    } else {
        0
    }
}

unsafe extern "C" fn tramp_assert_bool<H: ValueJitHost>(host: *mut c_void, val: u64) -> u8 {
    let h = unsafe { &mut *(host as *mut H) };
    if h.jit_assert_bool(Value::from_bits(val)) {
        1
    } else {
        0
    }
}

fn make_vtable<H: ValueJitHost>() -> JitHostVtable {
    JitHostVtable {
        force: tramp_force::<H>,
        eq: tramp_eq::<H>,
        eq_str: tramp_eq_str::<H>,
        binop: tramp_binop::<H>,
        has_attr: tramp_has_attr::<H>,
        select_attr: tramp_select_attr::<H>,
        try_select_attr: tramp_try_select_attr::<H>,
        has_attr_pic: tramp_has_attr_pic::<H>,
        select_attr_pic: tramp_select_attr_pic::<H>,
        try_select_attr_pic: tramp_try_select_attr_pic::<H>,
        load_global: tramp_load_global::<H>,
        call1: tramp_call1::<H>,
        call2: tramp_call2::<H>,
        call_builtin1: tramp_call_builtin1::<H>,
        call_builtin2: tramp_call_builtin2::<H>,
        call_builtin3: tramp_call_builtin3::<H>,
        make_static_attrset: tramp_make_static_attrset::<H>,
        make_list: tramp_make_list::<H>,
        concat_strings: tramp_concat_strings::<H>,
        make_closure: tramp_make_closure::<H>,
        make_thunk: tramp_make_thunk::<H>,
        make_select_thunk: tramp_make_select_thunk::<H>,
        alloc_thunk: tramp_alloc_thunk::<H>,
        init_thunk: tramp_init_thunk::<H>,
        init_select_thunk: tramp_init_select_thunk::<H>,
        make_dyn_attrset: tramp_make_dyn_attrset::<H>,
        select_attr_dyn: tramp_select_attr_dyn::<H>,
        try_select_attr_dyn: tramp_try_select_attr_dyn::<H>,
        check_no_extra_attrs: tramp_check_no_extra_attrs::<H>,
        match_formals: tramp_match_formals::<H>,
        assert_bool: tramp_assert_bool::<H>,
    }
}

fn make_vtable_readonly<H: ValueJitHost>() -> JitHostVtable {
    let mut vt = make_vtable::<H>();
    vt.has_attr_pic = tramp_has_attr_pic_ro::<H>;
    vt.select_attr_pic = tramp_select_attr_pic_ro::<H>;
    vt.try_select_attr_pic = tramp_try_select_attr_pic_ro::<H>;
    vt
}

/// Native function signature for Value-level Tier-1 JIT compiled closures.
pub type JitValueFn =
    unsafe extern "C" fn(*mut c_void, *const JitHostVtable, *const u64, u64, *mut u64) -> u8;

/// Metadata for a compiled Value-level JIT closure.
#[derive(Clone, Copy, Debug)]
pub struct CompiledValueFn {
    pub func: JitValueFn,
    pub num_upvalues: u16,
}

/// Fast-compiling (`opt_level = "none"`) Value-level Tier-1 Cranelift JIT module.
pub struct ValueJitEngine {
    module: JITModule,
    compiled: HashMap<ChunkId, Option<CompiledValueFn>>,
    pic_tables: Vec<Box<[ShapePicEntry]>>,
}

// SAFETY: Finalized Cranelift JIT code pages are immutable and safe to call across threads
// (callers provide an exclusive `&mut H` host).
unsafe impl Send for ValueJitEngine {}
unsafe impl Sync for ValueJitEngine {}

impl ValueJitEngine {
    pub fn new() -> Result<Self, String> {
        if std::mem::size_of::<usize>() != 8 {
            return Err("ValueJitEngine requires a 64-bit target".to_owned());
        }
        let mut flag_builder = settings::builder();
        // `opt_level = "none"` compiles a 40-op closure in ~80 us while still generating clean
        // native x86-64/aarch64 code with register allocation (keeps total JIT time < 5 ms!).
        flag_builder
            .set("opt_level", "none")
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
            pic_tables: Vec::new(),
        })
    }

    #[inline]
    pub fn get(&self, chunk_id: ChunkId) -> Option<CompiledValueFn> {
        self.compiled.get(&chunk_id).copied().flatten()
    }

    #[inline]
    pub fn has_attempted(&self, chunk_id: ChunkId) -> bool {
        self.compiled.contains_key(&chunk_id)
    }

    /// Invoke a compiled Value-level JIT closure on an exclusive single-threaded `host`
    /// (allows inline Shape PIC updates on cache misses).
    /// Returns `Some(val)` on success or `None` to fall back cleanly to the bytecode VM.
    #[inline]
    pub fn call_value_fn<H: ValueJitHost>(
        compiled: CompiledValueFn,
        host: &mut H,
        upvals: &[Value],
        arg: Value,
    ) -> Option<Value> {
        Self::call_value_fn_with_vtable(compiled, host, &make_vtable::<H>(), upvals, arg)
    }

    /// Invoke a compiled Value-level JIT closure in **read-only PIC mode**, safe to call
    /// concurrently across multiple `ParWorker` threads sharing `&ValueJitEngine`:
    /// already-populated inline Shape PIC entries are still hit natively with zero overhead,
    /// while cache misses never mutate `ShapePicEntry` (guaranteeing zero data races!).
    #[inline]
    pub fn call_value_fn_readonly<H: ValueJitHost>(
        compiled: CompiledValueFn,
        host: &mut H,
        upvals: &[Value],
        arg: Value,
    ) -> Option<Value> {
        Self::call_value_fn_with_vtable(compiled, host, &make_vtable_readonly::<H>(), upvals, arg)
    }

    #[inline]
    fn call_value_fn_with_vtable<H: ValueJitHost>(
        compiled: CompiledValueFn,
        host: &mut H,
        vtable: &JitHostVtable,
        upvals: &[Value],
        arg: Value,
    ) -> Option<Value> {
        if upvals.len() < compiled.num_upvalues as usize {
            return None;
        }
        let mut out_bits: u64 = 0;
        // SAFETY: `compiled.func` was produced by Cranelift with exact `JitValueFn` ABI,
        // `Value` is `#[repr(transparent)]` over `u64`, and `upvals.len() >= num_upvalues`.
        let ok = unsafe {
            (compiled.func)(
                host as *mut H as *mut c_void,
                vtable as *const JitHostVtable,
                upvals.as_ptr() as *const u64,
                arg.to_bits(),
                &mut out_bits as *mut u64,
            )
        };
        if ok != 0 {
            Some(Value::from_bits(out_bits))
        } else {
            None
        }
    }

    /// Zero-allocation eligibility filter BEFORE initializing `ValueJitEngine` or compiling.
    pub fn is_candidate(chunk: &Chunk, code: &[Op]) -> bool {
        if chunk.param.is_none()
            || code.len() < 5
            || code.len() > 512
            || chunk.num_regs == 0
            || chunk.num_regs > 96
        {
            return false;
        }
        code.iter().all(|op| match *op {
            Op::LoadConst { idx, .. } => {
                matches!(
                    chunk.constants.get(idx as usize),
                    Some(Constant::Int(n)) if (SMALL_INT_MIN..=SMALL_INT_MAX).contains(n)
                ) || matches!(
                    chunk.constants.get(idx as usize),
                    Some(Constant::Float(_) | Constant::String(_))
                )
            }
            Op::MakeClosureCaptures { plan_const, .. }
            | Op::MakeThunkCaptures { plan_const, .. }
            | Op::InitThunkCaptures { plan_const, .. } => {
                matches!(
                    chunk.constants.get(plan_const as usize),
                    Some(Constant::CapturePlan(p)) if p.len() <= 32
                )
            }
            Op::MakeStaticAttrSet { len, .. }
            | Op::MakeList { len, .. }
            | Op::ConcatStrings { len, .. } => len <= 32,
            Op::MakeDynAttrSet { regs_len, .. } => regs_len <= 32,
            Op::MakeClosure { upvalues_len, .. }
            | Op::MakeThunk { upvalues_len, .. }
            | Op::InitThunk { upvalues_len, .. } => upvalues_len <= 32,
            Op::AllocThunks { len, .. } => len <= 32,
            Op::MatchFormals { table_const, .. } => matches!(
                chunk.constants.get(table_const as usize),
                Some(Constant::FormalTable(_))
            ),
            Op::CheckNoExtraAttrs { allowed_const, .. } => matches!(
                chunk.constants.get(allowed_const as usize),
                Some(Constant::KeyList(_))
            ),
            Op::CheckAttrSet { .. }
            | Op::RequireAttr { .. }
            | Op::AllocThunk { .. }
            | Op::InitThunk12 { .. }
            | Op::InitSelectThunk { .. }
            | Op::AttrSelectDyn { .. }
            | Op::TryAttrSelectDyn { .. }
            | Op::LoadNull { .. }
            | Op::LoadBool { .. }
            | Op::LoadInt { .. }
            | Op::LoadUpvalue { .. }
            | Op::LoadGlobal { .. }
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
            | Op::AttrUpdate { .. }
            | Op::ListConcat { .. }
            | Op::HasAttr { .. }
            | Op::AttrSelect { .. }
            | Op::AttrSelectForce { .. }
            | Op::LoadUpvalueAttrSelect { .. }
            | Op::TryAttrSelect { .. }
            | Op::SelectAttrOrJump { .. }
            | Op::Jump { .. }
            | Op::JumpIfFalse { .. }
            | Op::JumpIfTrue { .. }
            | Op::JumpIfNotHasAttr { .. }
            | Op::JumpIfNeqStr { .. }
            | Op::JumpIfNotTag { .. }
            | Op::Call { .. }
            | Op::TailCall { .. }
            | Op::Call2 { .. }
            | Op::TailCall2 { .. }
            | Op::CallBuiltin1 { .. }
            | Op::CallBuiltin2 { .. }
            | Op::CallBuiltin3 { .. }
            | Op::MakeClosure12 { .. }
            | Op::MakeThunk12 { .. }
            | Op::MakeSelectThunk { .. }
            | Op::Assert { .. }
            | Op::Return { .. } => true,
            _ => false,
        })
    }

    pub fn try_compile(&mut self, chunk: &Chunk, code: &[Op]) -> Option<CompiledValueFn> {
        if let Some(&cached) = self.compiled.get(&chunk.id) {
            return cached;
        }
        let res = if Self::is_candidate(chunk, code) {
            self.compile_chunk(chunk, code)
        } else {
            None
        };
        self.compiled.insert(chunk.id, res);
        res
    }

    fn compile_chunk(&mut self, chunk: &Chunk, code: &[Op]) -> Option<CompiledValueFn> {
        let ptr_ty = self.module.target_config().pointer_type();
        let mut block_starts: BTreeSet<usize> = BTreeSet::new();
        block_starts.insert(0);

        let mut max_buf_elems: usize = 1;
        let num_regs = chunk.num_regs as usize;
        if code.iter().any(|op| matches!(op, Op::MatchFormals { .. })) {
            max_buf_elems = max_buf_elems.max(num_regs);
        }

        for (pc, &op) in code.iter().enumerate() {
            let add_target = |off: i32, starts: &mut BTreeSet<usize>| -> Option<()> {
                let target = (pc as isize + 1 + off as isize) as usize;
                if target >= code.len() {
                    return None;
                }
                starts.insert(target);
                if pc + 1 < code.len() {
                    starts.insert(pc + 1);
                }
                Some(())
            };
            match op {
                Op::Jump { offset }
                | Op::JumpIfFalse { offset, .. }
                | Op::JumpIfTrue { offset, .. }
                | Op::JumpIfNotHasAttr { offset, .. }
                | Op::JumpIfNeqStr { offset, .. }
                | Op::JumpIfNotTag { offset, .. } => add_target(offset, &mut block_starts)?,
                Op::TryAttrSelect { on_missing, .. } | Op::SelectAttrOrJump { on_missing, .. } => {
                    add_target(on_missing as i32, &mut block_starts)?;
                }
                Op::TryAttrSelectDyn { on_missing, .. } => {
                    add_target(on_missing, &mut block_starts)?;
                }
                Op::Return { .. } | Op::TailCall { .. } | Op::TailCall2 { .. } => {
                    if pc + 1 < code.len() {
                        block_starts.insert(pc + 1);
                    }
                }
                Op::MakeStaticAttrSet { len, .. }
                | Op::MakeList { len, .. }
                | Op::ConcatStrings { len, .. } => {
                    max_buf_elems = max_buf_elems.max(len as usize);
                }
                Op::MakeDynAttrSet { regs_len, .. } => {
                    max_buf_elems = max_buf_elems.max(regs_len as usize);
                }
                Op::MakeClosure { upvalues_len, .. }
                | Op::MakeThunk { upvalues_len, .. }
                | Op::InitThunk { upvalues_len, .. } => {
                    max_buf_elems = max_buf_elems.max(upvalues_len as usize);
                }
                Op::MakeClosure12 { .. } | Op::MakeThunk12 { .. } | Op::InitThunk12 { .. } => {
                    max_buf_elems = max_buf_elems.max(2);
                }
                Op::MakeClosureCaptures { plan_const, .. }
                | Op::MakeThunkCaptures { plan_const, .. }
                | Op::InitThunkCaptures { plan_const, .. } => {
                    if let Some(Constant::CapturePlan(p)) = chunk.constants.get(plan_const as usize)
                    {
                        max_buf_elems = max_buf_elems.max(p.len());
                    }
                }
                _ => {}
            }
        }

        let num_pic_sites = code
            .iter()
            .filter(|op| {
                matches!(
                    op,
                    Op::HasAttr { .. }
                        | Op::JumpIfNotHasAttr { .. }
                        | Op::AttrSelect { .. }
                        | Op::AttrSelectForce { .. }
                        | Op::RequireAttr { .. }
                        | Op::LoadUpvalueAttrSelect { .. }
                        | Op::TryAttrSelect { .. }
                        | Op::SelectAttrOrJump { .. }
                )
            })
            .count();
        let mut pic_box: Box<[ShapePicEntry]> =
            vec![ShapePicEntry::default(); num_pic_sites].into_boxed_slice();
        let pic_base_addr = pic_box.as_mut_ptr() as usize;
        let mut pic_cursor = 0usize;

        let mut sig = self.module.make_signature();
        sig.params.push(c_abi_param(ptr_ty)); // host
        sig.params.push(c_abi_param(ptr_ty)); // vtable
        sig.params.push(c_abi_param(ptr_ty)); // upvals
        sig.params.push(c_abi_param(types::I64)); // arg
        sig.params.push(c_abi_param(ptr_ty)); // out_result
        sig.returns.push(c_abi_param(types::I8));

        let fn_name = format!("jix_val_{}", chunk.id);
        let func_id = self
            .module
            .declare_function(&fn_name, Linkage::Local, &sig)
            .ok()?;

        let mut ctx = self.module.make_context();
        ctx.func.signature = sig;
        let mut fb_ctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);

        // Pre-import indirect call signatures for all vtable methods.
        let make_sig = |m: &JITModule, params: &[types::Type], ret: types::Type| {
            let mut s = m.make_signature();
            for &t in params {
                s.params.push(c_abi_param(t));
            }
            s.returns.push(c_abi_param(ret));
            s
        };
        let make_void_sig = |m: &JITModule, params: &[types::Type]| {
            let mut s = m.make_signature();
            for &t in params {
                s.params.push(c_abi_param(t));
            }
            s
        };
        let sig_alloc_thunk =
            builder.import_signature(make_sig(&self.module, &[ptr_ty], types::I64));
        let sig_init_thunk = builder.import_signature(make_void_sig(
            &self.module,
            &[ptr_ty, types::I64, types::I32, ptr_ty, types::I32],
        ));
        let sig_init_select_thunk = builder.import_signature(make_void_sig(
            &self.module,
            &[ptr_ty, types::I64, types::I64, types::I32],
        ));
        let sig_check_no_extra = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I32, types::I32, types::I64],
            types::I8,
        ));
        let sig_force = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I64, ptr_ty],
            types::I8,
        ));
        let sig_eq = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I64, types::I64, ptr_ty],
            types::I8,
        ));
        let sig_eq_str = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I64, types::I32, ptr_ty],
            types::I8,
        ));
        let sig_binop = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I8, types::I64, types::I64, ptr_ty],
            types::I8,
        ));
        let sig_has_attr_pic = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I64, types::I32, ptr_ty, ptr_ty],
            types::I8,
        ));
        let sig_select_pic = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I64, types::I32, types::I8, ptr_ty, ptr_ty],
            types::I8,
        ));
        let sig_load_global = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I32, ptr_ty],
            types::I8,
        ));
        let sig_call2 = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I64, types::I64, types::I64, ptr_ty],
            types::I8,
        ));
        let sig_b1 = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I16, types::I64, ptr_ty],
            types::I8,
        ));
        let sig_b2 = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I16, types::I64, types::I64, ptr_ty],
            types::I8,
        ));
        let sig_b3 = builder.import_signature(make_sig(
            &self.module,
            &[
                ptr_ty,
                types::I16,
                types::I64,
                types::I64,
                types::I64,
                ptr_ty,
            ],
            types::I8,
        ));
        let sig_static_set = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I32, types::I32, ptr_ty, types::I32, ptr_ty],
            types::I8,
        ));
        let sig_make_list = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, ptr_ty, types::I32],
            types::I64,
        ));
        let sig_concat_str = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, ptr_ty, types::I32, ptr_ty],
            types::I8,
        ));
        let sig_make_obj = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I32, ptr_ty, types::I32],
            types::I64,
        ));
        let sig_select_thunk = builder.import_signature(make_sig(
            &self.module,
            &[ptr_ty, types::I64, types::I32],
            types::I64,
        ));
        let sig_match_formals = builder.import_signature(make_sig(
            &self.module,
            &[
                ptr_ty,
                types::I32,
                types::I32,
                types::I8,
                types::I64,
                ptr_ty,
                types::I32,
            ],
            types::I8,
        ));
        let sig_assert_bool =
            builder.import_signature(make_sig(&self.module, &[ptr_ty, types::I64], types::I8));

        let entry_block = builder.create_block();
        builder.append_block_params_for_function_params(entry_block);
        let deopt_block = builder.create_block();

        let mut pc_blocks: HashMap<usize, cranelift_codegen::ir::Block> = HashMap::new();
        for &start in &block_starts {
            pc_blocks.insert(start, builder.create_block());
        }

        // Stack slots: one 8-byte out slot for host return values, plus a buffer slot for slices.
        let out_slot =
            builder.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
        let buf_slot = builder.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            (max_buf_elems.max(1) * 8) as u32,
            3,
        ));

        builder.switch_to_block(entry_block);
        let host_p = builder.block_params(entry_block)[0];
        let vtable_p = builder.block_params(entry_block)[1];
        let upvals_p = builder.block_params(entry_block)[2];
        let arg_val = builder.block_params(entry_block)[3];
        let out_res_p = builder.block_params(entry_block)[4];

        let mut vars: Vec<Variable> = Vec::with_capacity(num_regs);
        let null_bits = builder
            .ins()
            .iconst(types::I64, Value::null().to_bits() as i64);
        for r in 0..num_regs {
            let v = Variable::from_u32(r as u32);
            builder.declare_var(v, types::I64);
            builder.def_var(v, null_bits);
            vars.push(v);
        }

        if chunk.param.is_some() {
            builder.def_var(vars[0], arg_val);
        }
        builder.ins().jump(pc_blocks[&0], &[]);

        // Helper: emit inline fast-path thunk force!
        // Fast path 1 (not a thunk): 2 instructions.
        // Fast path 2 (already evaluated thunk): 2 loads + 2 instructions.
        // Slow path (unevaluated thunk): `call_indirect vtable.force`.
        let emit_force = |builder: &mut FunctionBuilder,
                          val: cranelift_codegen::ir::Value|
         -> cranelift_codegen::ir::Value {
            let tag = builder.ins().ushr_imm(val, VALUE_TAG_SHIFT as i64);
            let is_thunk = builder
                .ins()
                .icmp_imm(IntCC::Equal, tag, VALUE_TAG_PREFIX_THUNK as i64);
            let check_thunk_blk = builder.create_block();
            let slow_force_blk = builder.create_block();
            let done_blk = builder.create_block();
            builder.append_block_param(done_blk, types::I64);
            builder
                .ins()
                .brif(is_thunk, check_thunk_blk, &[], done_blk, &[val]);

            builder.switch_to_block(check_thunk_blk);
            let payload = builder.ins().band_imm(val, VALUE_PAYLOAD_MASK as i64);
            let ptr = builder.ins().ishl_imm(payload, 3);
            // Acquire-ordered atomic load (`LDAR` on aarch64, plain `MOV` on x86-64):
            // pairs with `Thunk::state_and_owner.store(..., Release)` so concurrent `ParWorker`
            // threads on weakly-ordered ARM64 never observe `Evaluated` before `payload.result`!
            let state_word = builder
                .ins()
                .atomic_load(types::I64, MemFlags::trusted(), ptr);
            let state = builder.ins().band_imm(state_word, 3);
            let is_eval = builder.ins().icmp_imm(IntCC::Equal, state, 2);
            let load_eval_blk = builder.create_block();
            builder
                .ins()
                .brif(is_eval, load_eval_blk, &[], slow_force_blk, &[]);

            builder.switch_to_block(load_eval_blk);
            let cached =
                builder
                    .ins()
                    .load(types::I64, MemFlags::trusted(), ptr, THUNK_RESULT_OFFSET);
            builder.ins().jump(done_blk, &[cached]);

            builder.switch_to_block(slow_force_blk);
            let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
            let fp = builder.ins().load(
                ptr_ty,
                MemFlags::trusted(),
                vtable_p,
                offset_of!(JitHostVtable, force) as i32,
            );
            let call = builder
                .ins()
                .call_indirect(sig_force, fp, &[host_p, val, out_ptr]);
            let ok = builder.inst_results(call)[0];
            let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
            let slow_ok_blk = builder.create_block();
            builder.ins().brif(ok_b, slow_ok_blk, &[], deopt_block, &[]);

            builder.switch_to_block(slow_ok_blk);
            let forced = builder.ins().stack_load(types::I64, out_slot, 0);
            builder.ins().jump(done_blk, &[forced]);

            builder.switch_to_block(done_blk);
            builder.block_params(done_blk)[0]
        };

        // Helper: load value from a `cap12` encoding (bit 15 = upvalue, else local).
        let load_cap12 =
            |builder: &mut FunctionBuilder, cap: u16| -> cranelift_codegen::ir::Value {
                if (cap & 0x8000) != 0 {
                    let u = (cap & 0x7FFF) as i32;
                    builder
                        .ins()
                        .load(types::I64, MemFlags::trusted(), upvals_p, u * 8)
                } else {
                    builder.use_var(vars[cap as usize])
                }
            };

        let store_slice = |builder: &mut FunctionBuilder,
                           slot: StackSlot,
                           vals: &[cranelift_codegen::ir::Value]| {
            for (i, &v) in vals.iter().enumerate() {
                builder.ins().stack_store(v, slot, (i * 8) as i32);
            }
        };

        let mut terminated = true;
        for (pc, &op) in code.iter().enumerate() {
            if let Some(&blk) = pc_blocks.get(&pc) {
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
                Op::CheckAttrSet { src } => {
                    let v = builder.use_var(vars[src as usize]);
                    let fv = emit_force(&mut builder, v);
                    builder.def_var(vars[src as usize], fv);
                    let tag = builder.ins().ushr_imm(fv, VALUE_TAG_SHIFT as i64);
                    let is_set =
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, tag, VALUE_TAG_PREFIX_ATTRSET as i64);
                    let ok_blk = builder.create_block();
                    builder.ins().brif(is_set, ok_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(ok_blk);
                }
                Op::MatchFormals {
                    set,
                    table_const,
                    ellipsis,
                } => {
                    let table = match chunk.constants.get(table_const as usize)? {
                        Constant::FormalTable(t) => t,
                        _ => return None,
                    };
                    let sv = builder.use_var(vars[set as usize]);
                    let fv = emit_force(&mut builder, sv);
                    builder.def_var(vars[set as usize], fv);
                    let buf_ptr = builder.ins().stack_addr(ptr_ty, buf_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, match_formals) as i32,
                    );
                    let cid = builder.ins().iconst(types::I32, chunk.id as i64);
                    let tc = builder.ins().iconst(types::I32, table_const as i64);
                    let el = builder
                        .ins()
                        .iconst(types::I8, if ellipsis { 1 } else { 0 });
                    let nregs = builder.ins().iconst(types::I32, num_regs as i64);
                    let call = builder.ins().call_indirect(
                        sig_match_formals,
                        fp,
                        &[host_p, cid, tc, el, fv, buf_ptr, nregs],
                    );
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    for entry in table {
                        let r = entry.dst_reg as usize;
                        let lv = builder
                            .ins()
                            .stack_load(types::I64, buf_slot, (r * 8) as i32);
                        builder.def_var(vars[r], lv);
                        if let jix_ir::FormalDefault::Thunk(flag_reg) = entry.default {
                            let fr = flag_reg as usize;
                            let fv_flag =
                                builder
                                    .ins()
                                    .stack_load(types::I64, buf_slot, (fr * 8) as i32);
                            builder.def_var(vars[fr], fv_flag);
                        }
                    }
                }
                Op::LoadNull { dst } => {
                    let v = builder
                        .ins()
                        .iconst(types::I64, Value::null().to_bits() as i64);
                    builder.def_var(vars[dst as usize], v);
                }
                Op::LoadBool { dst, val } => {
                    let v = builder
                        .ins()
                        .iconst(types::I64, Value::bool(val).to_bits() as i64);
                    builder.def_var(vars[dst as usize], v);
                }
                Op::LoadInt { dst, val } => {
                    let v = builder
                        .ins()
                        .iconst(types::I64, Value::int_inline(val as i64).to_bits() as i64);
                    builder.def_var(vars[dst as usize], v);
                }
                Op::LoadConst { dst, idx } => {
                    let raw = match chunk.constants.get(idx as usize)? {
                        Constant::Int(n) => Value::int_inline(*n).to_bits(),
                        Constant::Float(f) => Value::float(*f).to_bits(),
                        Constant::String(sid) => Value::string_plain(*sid).to_bits(),
                        _ => return None,
                    };
                    let v = builder.ins().iconst(types::I64, raw as i64);
                    builder.def_var(vars[dst as usize], v);
                }
                Op::LoadUpvalue { dst, idx } => {
                    let v = builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        upvals_p,
                        (idx as i32) * 8,
                    );
                    builder.def_var(vars[dst as usize], v);
                }
                Op::LoadGlobal { dst, name } => {
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, load_global) as i32,
                    );
                    let nm = builder.ins().iconst(types::I32, name.into_u32() as i64);
                    let call =
                        builder
                            .ins()
                            .call_indirect(sig_load_global, fp, &[host_p, nm, out_ptr]);
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                }
                Op::Move { dst, src } => {
                    let v = builder.use_var(vars[src as usize]);
                    builder.def_var(vars[dst as usize], v);
                }
                Op::Force { dst, src } => {
                    let v = builder.use_var(vars[src as usize]);
                    let fv = emit_force(&mut builder, v);
                    builder.def_var(vars[dst as usize], fv);
                }
                Op::Not { dst, src } => {
                    let v = builder.use_var(vars[src as usize]);
                    let fv = emit_force(&mut builder, v);
                    let tag = builder.ins().ushr_imm(fv, VALUE_TAG_SHIFT as i64);
                    let is_bool =
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, tag, VALUE_TAG_PREFIX_BOOL as i64);
                    let ok_blk = builder.create_block();
                    builder.ins().brif(is_bool, ok_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(ok_blk);
                    let flipped = builder.ins().bxor_imm(fv, 1);
                    builder.def_var(vars[dst as usize], flipped);
                }
                Op::Neg { dst, src } => {
                    let v = builder.use_var(vars[src as usize]);
                    let fv = emit_force(&mut builder, v);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, binop) as i32,
                    );
                    let kind = builder.ins().iconst(types::I8, JIT_OP_NEG as i64);
                    let call = builder.ins().call_indirect(
                        sig_binop,
                        fp,
                        &[host_p, kind, fv, fv, out_ptr],
                    );
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                }
                Op::Add { dst, lhs, rhs }
                | Op::Sub { dst, lhs, rhs }
                | Op::Mul { dst, lhs, rhs }
                | Op::Div { dst, lhs, rhs }
                | Op::Lt { dst, lhs, rhs }
                | Op::Le { dst, lhs, rhs }
                | Op::Gt { dst, lhs, rhs }
                | Op::Ge { dst, lhs, rhs } => {
                    let a_raw = builder.use_var(vars[lhs as usize]);
                    let b_raw = builder.use_var(vars[rhs as usize]);
                    let a = emit_force(&mut builder, a_raw);
                    let b = emit_force(&mut builder, b_raw);
                    let op_kind = match op {
                        Op::Add { .. } => JIT_OP_ADD,
                        Op::Sub { .. } => JIT_OP_SUB,
                        Op::Mul { .. } => JIT_OP_MUL,
                        Op::Div { .. } => JIT_OP_DIV,
                        Op::Lt { .. } => JIT_OP_LT,
                        Op::Le { .. } => JIT_OP_LE,
                        Op::Gt { .. } => JIT_OP_GT,
                        Op::Ge { .. } => JIT_OP_GE,
                        _ => unreachable!(),
                    };
                    // Inline fast path for 47-bit signed ints on Add/Sub/Lt/Le/Gt/Ge!
                    let fast_eligible = matches!(
                        op,
                        Op::Add { .. }
                            | Op::Sub { .. }
                            | Op::Lt { .. }
                            | Op::Le { .. }
                            | Op::Gt { .. }
                            | Op::Ge { .. }
                    );
                    if fast_eligible {
                        let ta = builder.ins().ushr_imm(a, VALUE_TAG_SHIFT as i64);
                        let tb = builder.ins().ushr_imm(b, VALUE_TAG_SHIFT as i64);
                        let a_int = builder.ins().icmp_imm(
                            IntCC::Equal,
                            ta,
                            VALUE_TAG_PREFIX_SMALL_INT as i64,
                        );
                        let b_int = builder.ins().icmp_imm(
                            IntCC::Equal,
                            tb,
                            VALUE_TAG_PREFIX_SMALL_INT as i64,
                        );
                        let both_int = builder.ins().band(a_int, b_int);
                        let fast_blk = builder.create_block();
                        let slow_blk = builder.create_block();
                        let done_blk = builder.create_block();
                        builder.append_block_param(done_blk, types::I64);
                        builder.ins().brif(both_int, fast_blk, &[], slow_blk, &[]);

                        builder.switch_to_block(fast_blk);
                        // Sign-extend 47-bit payload to 64-bit signed int: `(x << 17) >> 17`.
                        let xa_sh = builder.ins().ishl_imm(a, 17);
                        let xa = builder.ins().sshr_imm(xa_sh, 17);
                        let xb_sh = builder.ins().ishl_imm(b, 17);
                        let xb = builder.ins().sshr_imm(xb_sh, 17);
                        match op {
                            Op::Add { .. } | Op::Sub { .. } => {
                                let sum = if matches!(op, Op::Add { .. }) {
                                    builder.ins().iadd(xa, xb)
                                } else {
                                    builder.ins().isub(xa, xb)
                                };
                                // Check if `sum` still fits in 47-bit signed int!
                                let check_sh = builder.ins().ishl_imm(sum, 17);
                                let check_sext = builder.ins().sshr_imm(check_sh, 17);
                                let fits = builder.ins().icmp(IntCC::Equal, sum, check_sext);
                                let pack_blk = builder.create_block();
                                builder.ins().brif(fits, pack_blk, &[], slow_blk, &[]);
                                builder.switch_to_block(pack_blk);
                                let masked = builder.ins().band_imm(sum, VALUE_PAYLOAD_MASK as i64);
                                let prefix = builder.ins().iconst(
                                    types::I64,
                                    (VALUE_TAG_PREFIX_SMALL_INT << VALUE_TAG_SHIFT) as i64,
                                );
                                let packed = builder.ins().bor(prefix, masked);
                                builder.ins().jump(done_blk, &[packed]);
                            }
                            Op::Lt { .. } | Op::Le { .. } | Op::Gt { .. } | Op::Ge { .. } => {
                                let cc = match op {
                                    Op::Lt { .. } => IntCC::SignedLessThan,
                                    Op::Le { .. } => IntCC::SignedLessThanOrEqual,
                                    Op::Gt { .. } => IntCC::SignedGreaterThan,
                                    Op::Ge { .. } => IntCC::SignedGreaterThanOrEqual,
                                    _ => unreachable!(),
                                };
                                let cmp = builder.ins().icmp(cc, xa, xb);
                                let cmp_u64 = builder.ins().uextend(types::I64, cmp);
                                let bprefix = builder
                                    .ins()
                                    .iconst(types::I64, Value::bool(false).to_bits() as i64);
                                let packed = builder.ins().bor(bprefix, cmp_u64);
                                builder.ins().jump(done_blk, &[packed]);
                            }
                            _ => unreachable!(),
                        }

                        builder.switch_to_block(slow_blk);
                        let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                        let fp = builder.ins().load(
                            ptr_ty,
                            MemFlags::trusted(),
                            vtable_p,
                            offset_of!(JitHostVtable, binop) as i32,
                        );
                        let kind = builder.ins().iconst(types::I8, op_kind as i64);
                        let call = builder.ins().call_indirect(
                            sig_binop,
                            fp,
                            &[host_p, kind, a, b, out_ptr],
                        );
                        let ok = builder.inst_results(call)[0];
                        let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                        let slow_ok = builder.create_block();
                        builder.ins().brif(ok_b, slow_ok, &[], deopt_block, &[]);
                        builder.switch_to_block(slow_ok);
                        let res = builder.ins().stack_load(types::I64, out_slot, 0);
                        builder.ins().jump(done_blk, &[res]);

                        builder.switch_to_block(done_blk);
                        let final_res = builder.block_params(done_blk)[0];
                        builder.def_var(vars[dst as usize], final_res);
                    } else {
                        let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                        let fp = builder.ins().load(
                            ptr_ty,
                            MemFlags::trusted(),
                            vtable_p,
                            offset_of!(JitHostVtable, binop) as i32,
                        );
                        let kind = builder.ins().iconst(types::I8, op_kind as i64);
                        let call = builder.ins().call_indirect(
                            sig_binop,
                            fp,
                            &[host_p, kind, a, b, out_ptr],
                        );
                        let ok = builder.inst_results(call)[0];
                        let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                        let next_blk = builder.create_block();
                        builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                        builder.switch_to_block(next_blk);
                        let res = builder.ins().stack_load(types::I64, out_slot, 0);
                        builder.def_var(vars[dst as usize], res);
                    }
                }
                Op::AttrUpdate { dst, lhs, rhs } | Op::ListConcat { dst, lhs, rhs } => {
                    let a = builder.use_var(vars[lhs as usize]);
                    let b = builder.use_var(vars[rhs as usize]);
                    let op_kind = if matches!(op, Op::AttrUpdate { .. }) {
                        JIT_OP_ATTR_UPDATE
                    } else {
                        JIT_OP_LIST_CONCAT
                    };
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, binop) as i32,
                    );
                    let kind = builder.ins().iconst(types::I8, op_kind as i64);
                    let call =
                        builder
                            .ins()
                            .call_indirect(sig_binop, fp, &[host_p, kind, a, b, out_ptr]);
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                }
                Op::Eq { dst, lhs, rhs } | Op::Neq { dst, lhs, rhs } => {
                    let is_neq = matches!(op, Op::Neq { .. });
                    let a_raw = builder.use_var(vars[lhs as usize]);
                    let b_raw = builder.use_var(vars[rhs as usize]);
                    let a = emit_force(&mut builder, a_raw);
                    let b = emit_force(&mut builder, b_raw);
                    // Inline fast path for plain strings, inline ints, bools, and null!
                    let ta = builder.ins().ushr_imm(a, VALUE_TAG_SHIFT as i64);
                    let tb = builder.ins().ushr_imm(b, VALUE_TAG_SHIFT as i64);
                    let same_tag = builder.ins().icmp(IntCC::Equal, ta, tb);
                    let is_plain_str = builder.ins().icmp_imm(
                        IntCC::Equal,
                        ta,
                        VALUE_TAG_PREFIX_PLAIN_STRING as i64,
                    );
                    let is_sint =
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, ta, VALUE_TAG_PREFIX_SMALL_INT as i64);
                    let is_bool =
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, ta, VALUE_TAG_PREFIX_BOOL as i64);
                    let is_null =
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, ta, VALUE_TAG_PREFIX_NULL as i64);
                    let t1 = builder.ins().bor(is_plain_str, is_sint);
                    let t2 = builder.ins().bor(is_bool, is_null);
                    let scalar = builder.ins().bor(t1, t2);
                    let fast_cond = builder.ins().band(same_tag, scalar);

                    let fast_blk = builder.create_block();
                    let slow_blk = builder.create_block();
                    let done_blk = builder.create_block();
                    builder.append_block_param(done_blk, types::I64);
                    builder.ins().brif(fast_cond, fast_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(fast_blk);
                    let cc = if is_neq {
                        IntCC::NotEqual
                    } else {
                        IntCC::Equal
                    };
                    let cmp = builder.ins().icmp(cc, a, b);
                    let cmp_u64 = builder.ins().uextend(types::I64, cmp);
                    let bprefix = builder
                        .ins()
                        .iconst(types::I64, Value::bool(false).to_bits() as i64);
                    let packed = builder.ins().bor(bprefix, cmp_u64);
                    builder.ins().jump(done_blk, &[packed]);

                    builder.switch_to_block(slow_blk);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, eq) as i32,
                    );
                    let call = builder
                        .ins()
                        .call_indirect(sig_eq, fp, &[host_p, a, b, out_ptr]);
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let slow_ok = builder.create_block();
                    builder.ins().brif(ok_b, slow_ok, &[], deopt_block, &[]);
                    builder.switch_to_block(slow_ok);
                    let mut res = builder.ins().stack_load(types::I64, out_slot, 0);
                    if is_neq {
                        res = builder.ins().bxor_imm(res, 1);
                    }
                    builder.ins().jump(done_blk, &[res]);

                    builder.switch_to_block(done_blk);
                    let final_res = builder.block_params(done_blk)[0];
                    builder.def_var(vars[dst as usize], final_res);
                }
                Op::HasAttr { dst, set, key, .. } => {
                    let pic_addr =
                        pic_base_addr + pic_cursor * std::mem::size_of::<ShapePicEntry>();
                    pic_cursor += 1;
                    let sv = builder.use_var(vars[set as usize]);
                    let fv = emit_force(&mut builder, sv);
                    let tag = builder.ins().ushr_imm(fv, VALUE_TAG_SHIFT as i64);
                    let is_set =
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, tag, VALUE_TAG_PREFIX_ATTRSET as i64);
                    let check_blk = builder.create_block();
                    let not_set_blk = builder.create_block();
                    let flat_blk = builder.create_block();
                    let pic_hit_blk = builder.create_block();
                    let slow_blk = builder.create_block();
                    let done_blk = builder.create_block();
                    builder.append_block_param(done_blk, types::I64);
                    builder.ins().brif(is_set, check_blk, &[], not_set_blk, &[]);

                    builder.switch_to_block(not_set_blk);
                    let false_v = builder
                        .ins()
                        .iconst(types::I64, Value::bool(false).to_bits() as i64);
                    builder.ins().jump(done_blk, &[false_v]);

                    builder.switch_to_block(check_blk);
                    let payload = builder.ins().band_imm(fv, VALUE_PAYLOAD_MASK as i64);
                    let attr_ptr = builder.ins().ishl_imm(payload, 3);
                    let flag = builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_FLAG_OFFSET,
                    );
                    let spec = builder.ins().band_imm(flag, ATTRSET_SPECIAL_MASK as i64);
                    let is_flat = builder.ins().icmp_imm(IntCC::Equal, spec, 0);
                    builder.ins().brif(is_flat, flat_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(flat_blk);
                    let kptr = builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_KEYS_OFFSET,
                    );
                    let alen = builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_LEN_OFFSET,
                    );
                    let pic_p = builder.ins().iconst(ptr_ty, pic_addr as i64);
                    let pk =
                        builder
                            .ins()
                            .load(types::I64, MemFlags::trusted(), pic_p, PIC_KEYS_OFFSET);
                    let pl =
                        builder
                            .ins()
                            .load(types::I32, MemFlags::trusted(), pic_p, PIC_LEN_OFFSET);
                    let k_eq = builder.ins().icmp(IntCC::Equal, kptr, pk);
                    let l_eq = builder.ins().icmp(IntCC::Equal, alen, pl);
                    let hit = builder.ins().band(k_eq, l_eq);
                    builder.ins().brif(hit, pic_hit_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(pic_hit_blk);
                    let pidx =
                        builder
                            .ins()
                            .load(types::I32, MemFlags::trusted(), pic_p, PIC_IDX_OFFSET);
                    let exists = builder.ins().icmp_imm(IntCC::NotEqual, pidx, -1);
                    let exists_i64 = builder.ins().uextend(types::I64, exists);
                    let bprefix = builder
                        .ins()
                        .iconst(types::I64, Value::bool(false).to_bits() as i64);
                    let packed_hit = builder.ins().bor(bprefix, exists_i64);
                    builder.ins().jump(done_blk, &[packed_hit]);

                    builder.switch_to_block(slow_blk);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let pic_p_s = builder.ins().iconst(ptr_ty, pic_addr as i64);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, has_attr_pic) as i32,
                    );
                    let k = builder.ins().iconst(types::I32, key.into_u32() as i64);
                    let call = builder.ins().call_indirect(
                        sig_has_attr_pic,
                        fp,
                        &[host_p, fv, k, pic_p_s, out_ptr],
                    );
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let ok_blk = builder.create_block();
                    builder.ins().brif(ok_b, ok_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(ok_blk);
                    let bflag = builder.ins().stack_load(types::I64, out_slot, 0);
                    let bprefix_s = builder
                        .ins()
                        .iconst(types::I64, Value::bool(false).to_bits() as i64);
                    let packed = builder.ins().bor(bprefix_s, bflag);
                    builder.ins().jump(done_blk, &[packed]);

                    builder.switch_to_block(done_blk);
                    let final_res = builder.block_params(done_blk)[0];
                    builder.def_var(vars[dst as usize], final_res);
                }
                Op::AttrSelect { dst, set, key, .. }
                | Op::AttrSelectForce { dst, set, key, .. }
                | Op::RequireAttr { dst, set, key } => {
                    let pic_addr =
                        pic_base_addr + pic_cursor * std::mem::size_of::<ShapePicEntry>();
                    pic_cursor += 1;
                    let force_flag = matches!(op, Op::AttrSelectForce { .. });
                    let sv = builder.use_var(vars[set as usize]);
                    let fv = emit_force(&mut builder, sv);
                    let tag = builder.ins().ushr_imm(fv, VALUE_TAG_SHIFT as i64);
                    let is_set =
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, tag, VALUE_TAG_PREFIX_ATTRSET as i64);
                    let check_blk = builder.create_block();
                    let flat_blk = builder.create_block();
                    let pic_hit_blk = builder.create_block();
                    let slow_blk = builder.create_block();
                    let done_blk = builder.create_block();
                    builder.append_block_param(done_blk, types::I64);
                    builder.ins().brif(is_set, check_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(check_blk);
                    let payload = builder.ins().band_imm(fv, VALUE_PAYLOAD_MASK as i64);
                    let attr_ptr = builder.ins().ishl_imm(payload, 3);
                    let flag = builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_FLAG_OFFSET,
                    );
                    let spec = builder.ins().band_imm(flag, ATTRSET_SPECIAL_MASK as i64);
                    let is_flat = builder.ins().icmp_imm(IntCC::Equal, spec, 0);
                    builder.ins().brif(is_flat, flat_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(flat_blk);
                    let kptr = builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_KEYS_OFFSET,
                    );
                    let alen = builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_LEN_OFFSET,
                    );
                    let pic_p = builder.ins().iconst(ptr_ty, pic_addr as i64);
                    let pk =
                        builder
                            .ins()
                            .load(types::I64, MemFlags::trusted(), pic_p, PIC_KEYS_OFFSET);
                    let pl =
                        builder
                            .ins()
                            .load(types::I32, MemFlags::trusted(), pic_p, PIC_LEN_OFFSET);
                    let pidx =
                        builder
                            .ins()
                            .load(types::I32, MemFlags::trusted(), pic_p, PIC_IDX_OFFSET);
                    let k_eq = builder.ins().icmp(IntCC::Equal, kptr, pk);
                    let l_eq = builder.ins().icmp(IntCC::Equal, alen, pl);
                    let p_ok = builder.ins().icmp_imm(IntCC::NotEqual, pidx, -1);
                    let kl = builder.ins().band(k_eq, l_eq);
                    let hit = builder.ins().band(kl, p_ok);
                    builder.ins().brif(hit, pic_hit_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(pic_hit_blk);
                    let vptr = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_VALS_OFFSET,
                    );
                    let idx_ext = builder.ins().uextend(ptr_ty, pidx);
                    let byte_off = builder.ins().ishl_imm(idx_ext, 3);
                    let val_addr = builder.ins().iadd(vptr, byte_off);
                    let raw_val = builder
                        .ins()
                        .load(types::I64, MemFlags::trusted(), val_addr, 0);
                    let hit_res = if force_flag {
                        emit_force(&mut builder, raw_val)
                    } else {
                        raw_val
                    };
                    builder.ins().jump(done_blk, &[hit_res]);

                    builder.switch_to_block(slow_blk);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let pic_p_s = builder.ins().iconst(ptr_ty, pic_addr as i64);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, select_attr_pic) as i32,
                    );
                    let k = builder.ins().iconst(types::I32, key.into_u32() as i64);
                    let f = builder
                        .ins()
                        .iconst(types::I8, if force_flag { 1 } else { 0 });
                    let call = builder.ins().call_indirect(
                        sig_select_pic,
                        fp,
                        &[host_p, fv, k, f, pic_p_s, out_ptr],
                    );
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let slow_res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.ins().jump(done_blk, &[slow_res]);

                    builder.switch_to_block(done_blk);
                    let res = builder.block_params(done_blk)[0];
                    builder.def_var(vars[dst as usize], res);
                }
                Op::LoadUpvalueAttrSelect {
                    dst,
                    uv_idx,
                    key,
                    force,
                    ..
                } => {
                    let pic_addr =
                        pic_base_addr + pic_cursor * std::mem::size_of::<ShapePicEntry>();
                    pic_cursor += 1;
                    let sv = builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        upvals_p,
                        (uv_idx as i32) * 8,
                    );
                    let fv = emit_force(&mut builder, sv);
                    let tag = builder.ins().ushr_imm(fv, VALUE_TAG_SHIFT as i64);
                    let is_set =
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, tag, VALUE_TAG_PREFIX_ATTRSET as i64);
                    let check_blk = builder.create_block();
                    let flat_blk = builder.create_block();
                    let pic_hit_blk = builder.create_block();
                    let slow_blk = builder.create_block();
                    let done_blk = builder.create_block();
                    builder.append_block_param(done_blk, types::I64);
                    builder.ins().brif(is_set, check_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(check_blk);
                    let payload = builder.ins().band_imm(fv, VALUE_PAYLOAD_MASK as i64);
                    let attr_ptr = builder.ins().ishl_imm(payload, 3);
                    let flag = builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_FLAG_OFFSET,
                    );
                    let spec = builder.ins().band_imm(flag, ATTRSET_SPECIAL_MASK as i64);
                    let is_flat = builder.ins().icmp_imm(IntCC::Equal, spec, 0);
                    builder.ins().brif(is_flat, flat_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(flat_blk);
                    let kptr = builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_KEYS_OFFSET,
                    );
                    let alen = builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_LEN_OFFSET,
                    );
                    let pic_p = builder.ins().iconst(ptr_ty, pic_addr as i64);
                    let pk =
                        builder
                            .ins()
                            .load(types::I64, MemFlags::trusted(), pic_p, PIC_KEYS_OFFSET);
                    let pl =
                        builder
                            .ins()
                            .load(types::I32, MemFlags::trusted(), pic_p, PIC_LEN_OFFSET);
                    let pidx =
                        builder
                            .ins()
                            .load(types::I32, MemFlags::trusted(), pic_p, PIC_IDX_OFFSET);
                    let k_eq = builder.ins().icmp(IntCC::Equal, kptr, pk);
                    let l_eq = builder.ins().icmp(IntCC::Equal, alen, pl);
                    let p_ok = builder.ins().icmp_imm(IntCC::NotEqual, pidx, -1);
                    let kl = builder.ins().band(k_eq, l_eq);
                    let hit = builder.ins().band(kl, p_ok);
                    builder.ins().brif(hit, pic_hit_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(pic_hit_blk);
                    let vptr = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_VALS_OFFSET,
                    );
                    let idx_ext = builder.ins().uextend(ptr_ty, pidx);
                    let byte_off = builder.ins().ishl_imm(idx_ext, 3);
                    let val_addr = builder.ins().iadd(vptr, byte_off);
                    let raw_val = builder
                        .ins()
                        .load(types::I64, MemFlags::trusted(), val_addr, 0);
                    let hit_res = if force {
                        emit_force(&mut builder, raw_val)
                    } else {
                        raw_val
                    };
                    builder.ins().jump(done_blk, &[hit_res]);

                    builder.switch_to_block(slow_blk);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let pic_p_s = builder.ins().iconst(ptr_ty, pic_addr as i64);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, select_attr_pic) as i32,
                    );
                    let k = builder.ins().iconst(types::I32, key.into_u32() as i64);
                    let f = builder.ins().iconst(types::I8, if force { 1 } else { 0 });
                    let call = builder.ins().call_indirect(
                        sig_select_pic,
                        fp,
                        &[host_p, fv, k, f, pic_p_s, out_ptr],
                    );
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let slow_res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.ins().jump(done_blk, &[slow_res]);

                    builder.switch_to_block(done_blk);
                    let res = builder.block_params(done_blk)[0];
                    builder.def_var(vars[dst as usize], res);
                }
                Op::TryAttrSelect {
                    dst,
                    set,
                    key,
                    on_missing,
                }
                | Op::SelectAttrOrJump {
                    dst,
                    set,
                    key,
                    on_missing,
                } => {
                    let pic_addr =
                        pic_base_addr + pic_cursor * std::mem::size_of::<ShapePicEntry>();
                    pic_cursor += 1;
                    let sv = builder.use_var(vars[set as usize]);
                    let fv = emit_force(&mut builder, sv);
                    let miss_target = (pc as isize + 1 + on_missing as isize) as usize;
                    let tag = builder.ins().ushr_imm(fv, VALUE_TAG_SHIFT as i64);
                    let is_set =
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, tag, VALUE_TAG_PREFIX_ATTRSET as i64);
                    let check_blk = builder.create_block();
                    let flat_blk = builder.create_block();
                    let pic_hit_blk = builder.create_block();
                    let pic_val_blk = builder.create_block();
                    let slow_blk = builder.create_block();
                    let hit_done_blk = builder.create_block();
                    builder.append_block_param(hit_done_blk, types::I64);
                    builder
                        .ins()
                        .brif(is_set, check_blk, &[], pc_blocks[&miss_target], &[]);

                    builder.switch_to_block(check_blk);
                    let payload = builder.ins().band_imm(fv, VALUE_PAYLOAD_MASK as i64);
                    let attr_ptr = builder.ins().ishl_imm(payload, 3);
                    let flag = builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_FLAG_OFFSET,
                    );
                    let spec = builder.ins().band_imm(flag, ATTRSET_SPECIAL_MASK as i64);
                    let is_flat = builder.ins().icmp_imm(IntCC::Equal, spec, 0);
                    builder.ins().brif(is_flat, flat_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(flat_blk);
                    let kptr = builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_KEYS_OFFSET,
                    );
                    let alen = builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_LEN_OFFSET,
                    );
                    let pic_p = builder.ins().iconst(ptr_ty, pic_addr as i64);
                    let pk =
                        builder
                            .ins()
                            .load(types::I64, MemFlags::trusted(), pic_p, PIC_KEYS_OFFSET);
                    let pl =
                        builder
                            .ins()
                            .load(types::I32, MemFlags::trusted(), pic_p, PIC_LEN_OFFSET);
                    let k_eq = builder.ins().icmp(IntCC::Equal, kptr, pk);
                    let l_eq = builder.ins().icmp(IntCC::Equal, alen, pl);
                    let hit = builder.ins().band(k_eq, l_eq);
                    builder.ins().brif(hit, pic_hit_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(pic_hit_blk);
                    let pidx =
                        builder
                            .ins()
                            .load(types::I32, MemFlags::trusted(), pic_p, PIC_IDX_OFFSET);
                    let exists = builder.ins().icmp_imm(IntCC::NotEqual, pidx, -1);
                    builder
                        .ins()
                        .brif(exists, pic_val_blk, &[], pc_blocks[&miss_target], &[]);

                    builder.switch_to_block(pic_val_blk);
                    let vptr = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_VALS_OFFSET,
                    );
                    let idx_ext = builder.ins().uextend(ptr_ty, pidx);
                    let byte_off = builder.ins().ishl_imm(idx_ext, 3);
                    let val_addr = builder.ins().iadd(vptr, byte_off);
                    let raw_val = builder
                        .ins()
                        .load(types::I64, MemFlags::trusted(), val_addr, 0);
                    builder.ins().jump(hit_done_blk, &[raw_val]);

                    builder.switch_to_block(slow_blk);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let pic_p_s = builder.ins().iconst(ptr_ty, pic_addr as i64);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, try_select_attr_pic) as i32,
                    );
                    let k = builder.ins().iconst(types::I32, key.into_u32() as i64);
                    let call = builder.ins().call_indirect(
                        sig_has_attr_pic,
                        fp,
                        &[host_p, fv, k, pic_p_s, out_ptr],
                    );
                    let status = builder.inst_results(call)[0];
                    let is_err = builder.ins().icmp_imm(IntCC::Equal, status, 0);
                    let non_err = builder.create_block();
                    builder.ins().brif(is_err, deopt_block, &[], non_err, &[]);
                    builder.switch_to_block(non_err);
                    let is_hit = builder.ins().icmp_imm(IntCC::Equal, status, 2);
                    let hit_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(is_hit, hit_blk, &[], pc_blocks[&miss_target], &[]);
                    builder.switch_to_block(hit_blk);
                    let slow_res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.ins().jump(hit_done_blk, &[slow_res]);

                    builder.switch_to_block(hit_done_blk);
                    let res = builder.block_params(hit_done_blk)[0];
                    builder.def_var(vars[dst as usize], res);
                    if pc + 1 < code.len() {
                        builder.ins().jump(pc_blocks[&(pc + 1)], &[]);
                        terminated = true;
                    }
                }
                Op::Jump { offset } => {
                    let target = (pc as isize + 1 + offset as isize) as usize;
                    builder.ins().jump(pc_blocks[&target], &[]);
                    terminated = true;
                }
                Op::JumpIfFalse { cond, offset } | Op::JumpIfTrue { cond, offset } => {
                    let is_true_jmp = matches!(op, Op::JumpIfTrue { .. });
                    let v = builder.use_var(vars[cond as usize]);
                    let fv = emit_force(&mut builder, v);
                    let tag = builder.ins().ushr_imm(fv, VALUE_TAG_SHIFT as i64);
                    let is_bool =
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, tag, VALUE_TAG_PREFIX_BOOL as i64);
                    let ok_blk = builder.create_block();
                    builder.ins().brif(is_bool, ok_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(ok_blk);
                    let b = builder.ins().band_imm(fv, 1);
                    let cond_bit = if is_true_jmp {
                        builder.ins().icmp_imm(IntCC::NotEqual, b, 0)
                    } else {
                        builder.ins().icmp_imm(IntCC::Equal, b, 0)
                    };
                    let target = (pc as isize + 1 + offset as isize) as usize;
                    let fallthrough = pc + 1;
                    builder.ins().brif(
                        cond_bit,
                        pc_blocks[&target],
                        &[],
                        pc_blocks[&fallthrough],
                        &[],
                    );
                    terminated = true;
                }
                Op::JumpIfNotHasAttr { set, key, offset } => {
                    let pic_addr =
                        pic_base_addr + pic_cursor * std::mem::size_of::<ShapePicEntry>();
                    pic_cursor += 1;
                    let sv = builder.use_var(vars[set as usize]);
                    let fv = emit_force(&mut builder, sv);
                    let target = (pc as isize + 1 + offset as isize) as usize;
                    let fallthrough = pc + 1;
                    let tag = builder.ins().ushr_imm(fv, VALUE_TAG_SHIFT as i64);
                    let is_set =
                        builder
                            .ins()
                            .icmp_imm(IntCC::Equal, tag, VALUE_TAG_PREFIX_ATTRSET as i64);
                    let check_blk = builder.create_block();
                    let flat_blk = builder.create_block();
                    let pic_hit_blk = builder.create_block();
                    let slow_blk = builder.create_block();
                    builder
                        .ins()
                        .brif(is_set, check_blk, &[], pc_blocks[&target], &[]);

                    builder.switch_to_block(check_blk);
                    let payload = builder.ins().band_imm(fv, VALUE_PAYLOAD_MASK as i64);
                    let attr_ptr = builder.ins().ishl_imm(payload, 3);
                    let flag = builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_FLAG_OFFSET,
                    );
                    let spec = builder.ins().band_imm(flag, ATTRSET_SPECIAL_MASK as i64);
                    let is_flat = builder.ins().icmp_imm(IntCC::Equal, spec, 0);
                    builder.ins().brif(is_flat, flat_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(flat_blk);
                    let kptr = builder.ins().load(
                        types::I64,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_KEYS_OFFSET,
                    );
                    let alen = builder.ins().load(
                        types::I32,
                        MemFlags::trusted(),
                        attr_ptr,
                        ATTRSET_LEN_OFFSET,
                    );
                    let pic_p = builder.ins().iconst(ptr_ty, pic_addr as i64);
                    let pk =
                        builder
                            .ins()
                            .load(types::I64, MemFlags::trusted(), pic_p, PIC_KEYS_OFFSET);
                    let pl =
                        builder
                            .ins()
                            .load(types::I32, MemFlags::trusted(), pic_p, PIC_LEN_OFFSET);
                    let k_eq = builder.ins().icmp(IntCC::Equal, kptr, pk);
                    let l_eq = builder.ins().icmp(IntCC::Equal, alen, pl);
                    let hit = builder.ins().band(k_eq, l_eq);
                    builder.ins().brif(hit, pic_hit_blk, &[], slow_blk, &[]);

                    builder.switch_to_block(pic_hit_blk);
                    let pidx =
                        builder
                            .ins()
                            .load(types::I32, MemFlags::trusted(), pic_p, PIC_IDX_OFFSET);
                    let exists = builder.ins().icmp_imm(IntCC::NotEqual, pidx, -1);
                    builder.ins().brif(
                        exists,
                        pc_blocks[&fallthrough],
                        &[],
                        pc_blocks[&target],
                        &[],
                    );

                    builder.switch_to_block(slow_blk);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let pic_p_s = builder.ins().iconst(ptr_ty, pic_addr as i64);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, has_attr_pic) as i32,
                    );
                    let k = builder.ins().iconst(types::I32, key.into_u32() as i64);
                    let call = builder.ins().call_indirect(
                        sig_has_attr_pic,
                        fp,
                        &[host_p, fv, k, pic_p_s, out_ptr],
                    );
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let ok_blk = builder.create_block();
                    builder.ins().brif(ok_b, ok_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(ok_blk);
                    let has = builder.ins().stack_load(types::I64, out_slot, 0);
                    let has_b = builder.ins().icmp_imm(IntCC::NotEqual, has, 0);
                    builder.ins().brif(
                        has_b,
                        pc_blocks[&fallthrough],
                        &[],
                        pc_blocks[&target],
                        &[],
                    );
                    terminated = true;
                }
                Op::JumpIfNeqStr { lhs, rhs, offset } => {
                    let lv = builder.use_var(vars[lhs as usize]);
                    let fv = emit_force(&mut builder, lv);
                    let target = (pc as isize + 1 + offset as isize) as usize;
                    let fallthrough = pc + 1;
                    let expected = builder
                        .ins()
                        .iconst(types::I64, Value::string_plain(rhs).to_bits() as i64);
                    let exact_eq = builder.ins().icmp(IntCC::Equal, fv, expected);
                    let not_exact = builder.create_block();
                    builder
                        .ins()
                        .brif(exact_eq, pc_blocks[&fallthrough], &[], not_exact, &[]);

                    builder.switch_to_block(not_exact);
                    let tag = builder.ins().ushr_imm(fv, VALUE_TAG_SHIFT as i64);
                    let is_ctx = builder.ins().icmp_imm(
                        IntCC::Equal,
                        tag,
                        VALUE_TAG_PREFIX_CTX_STRING as i64,
                    );
                    let is_long = builder.ins().icmp_imm(
                        IntCC::Equal,
                        tag,
                        VALUE_TAG_PREFIX_LONG_STRING as i64,
                    );
                    let is_other_str = builder.ins().bor(is_ctx, is_long);
                    let slow_str = builder.create_block();
                    builder
                        .ins()
                        .brif(is_other_str, slow_str, &[], pc_blocks[&target], &[]);

                    builder.switch_to_block(slow_str);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, eq_str) as i32,
                    );
                    let r = builder.ins().iconst(types::I32, rhs.into_u32() as i64);
                    let call =
                        builder
                            .ins()
                            .call_indirect(sig_eq_str, fp, &[host_p, fv, r, out_ptr]);
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let ok_blk = builder.create_block();
                    builder.ins().brif(ok_b, ok_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(ok_blk);
                    let eq_flag = builder.ins().stack_load(types::I64, out_slot, 0);
                    let eq_b = builder.ins().icmp_imm(IntCC::NotEqual, eq_flag, 0);
                    builder
                        .ins()
                        .brif(eq_b, pc_blocks[&fallthrough], &[], pc_blocks[&target], &[]);
                    terminated = true;
                }
                Op::JumpIfNotTag { src, tag, offset } => {
                    let sv = builder.use_var(vars[src as usize]);
                    let fv = emit_force(&mut builder, sv);
                    let target = (pc as isize + 1 + offset as isize) as usize;
                    let fallthrough = pc + 1;
                    let vtag = builder.ins().ushr_imm(fv, VALUE_TAG_SHIFT as i64);
                    let matched = match tag {
                        0 => {
                            builder
                                .ins()
                                .icmp_imm(IntCC::Equal, vtag, VALUE_TAG_PREFIX_NULL as i64)
                        }
                        1 => {
                            builder
                                .ins()
                                .icmp_imm(IntCC::Equal, vtag, VALUE_TAG_PREFIX_BOOL as i64)
                        }
                        2 => {
                            let c1 = builder.ins().icmp_imm(
                                IntCC::Equal,
                                vtag,
                                VALUE_TAG_PREFIX_SMALL_INT as i64,
                            );
                            let c2 = builder.ins().icmp_imm(
                                IntCC::Equal,
                                vtag,
                                VALUE_TAG_PREFIX_BIG_INT as i64,
                            );
                            builder.ins().bor(c1, c2)
                        }
                        3 => builder.ins().icmp_imm(
                            IntCC::UnsignedLessThan,
                            vtag,
                            VALUE_TAG_PREFIX_NULL as i64,
                        ),
                        4 => {
                            let c1 = builder.ins().icmp_imm(
                                IntCC::Equal,
                                vtag,
                                VALUE_TAG_PREFIX_PLAIN_STRING as i64,
                            );
                            let c2 = builder.ins().icmp_imm(
                                IntCC::Equal,
                                vtag,
                                VALUE_TAG_PREFIX_CTX_STRING as i64,
                            );
                            let c3 = builder.ins().icmp_imm(
                                IntCC::Equal,
                                vtag,
                                VALUE_TAG_PREFIX_LONG_STRING as i64,
                            );
                            let c12 = builder.ins().bor(c1, c2);
                            builder.ins().bor(c12, c3)
                        }
                        5 => {
                            builder
                                .ins()
                                .icmp_imm(IntCC::Equal, vtag, VALUE_TAG_PREFIX_PATH as i64)
                        }
                        6 => {
                            builder
                                .ins()
                                .icmp_imm(IntCC::Equal, vtag, VALUE_TAG_PREFIX_LIST as i64)
                        }
                        7 => builder.ins().icmp_imm(
                            IntCC::Equal,
                            vtag,
                            VALUE_TAG_PREFIX_ATTRSET as i64,
                        ),
                        8 => {
                            let c1 = builder.ins().icmp_imm(
                                IntCC::Equal,
                                vtag,
                                VALUE_TAG_PREFIX_CLOSURE as i64,
                            );
                            let c2 = builder.ins().icmp_imm(
                                IntCC::Equal,
                                vtag,
                                VALUE_TAG_PREFIX_BUILTIN as i64,
                            );
                            let c3 = builder.ins().icmp_imm(
                                IntCC::Equal,
                                vtag,
                                VALUE_TAG_PREFIX_PARTIAL_BUILTIN as i64,
                            );
                            let c12 = builder.ins().bor(c1, c2);
                            builder.ins().bor(c12, c3)
                        }
                        _ => builder.ins().iconst(types::I8, 0),
                    };
                    builder.ins().brif(
                        matched,
                        pc_blocks[&fallthrough],
                        &[],
                        pc_blocks[&target],
                        &[],
                    );
                    terminated = true;
                }
                Op::Assert { cond } => {
                    let v = builder.use_var(vars[cond as usize]);
                    let fv = emit_force(&mut builder, v);
                    let expected_true = builder
                        .ins()
                        .iconst(types::I64, Value::bool(true).to_bits() as i64);
                    let is_true = builder.ins().icmp(IntCC::Equal, fv, expected_true);
                    let ok_blk = builder.create_block();
                    let slow_assert = builder.create_block();
                    builder.ins().brif(is_true, ok_blk, &[], slow_assert, &[]);
                    builder.switch_to_block(slow_assert);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, assert_bool) as i32,
                    );
                    let call = builder
                        .ins()
                        .call_indirect(sig_assert_bool, fp, &[host_p, fv]);
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    builder.ins().brif(ok_b, ok_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(ok_blk);
                }
                Op::Call { dst, callee, arg } => {
                    let f = builder.use_var(vars[callee as usize]);
                    let a = builder.use_var(vars[arg as usize]);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, call1) as i32,
                    );
                    let call = builder
                        .ins()
                        .call_indirect(sig_eq, fp, &[host_p, f, a, out_ptr]);
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                }
                Op::TailCall { callee, arg } => {
                    let f = builder.use_var(vars[callee as usize]);
                    let a = builder.use_var(vars[arg as usize]);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, call1) as i32,
                    );
                    let call = builder
                        .ins()
                        .call_indirect(sig_eq, fp, &[host_p, f, a, out_res_p]);
                    let ok = builder.inst_results(call)[0];
                    builder.ins().return_(&[ok]);
                    terminated = true;
                }
                Op::Call2 {
                    dst,
                    callee,
                    arg1,
                    arg2,
                } => {
                    let f = builder.use_var(vars[callee as usize]);
                    let a1 = builder.use_var(vars[arg1 as usize]);
                    let a2 = builder.use_var(vars[arg2 as usize]);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, call2) as i32,
                    );
                    let call =
                        builder
                            .ins()
                            .call_indirect(sig_call2, fp, &[host_p, f, a1, a2, out_ptr]);
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                }
                Op::TailCall2 { callee, arg1, arg2 } => {
                    let f = builder.use_var(vars[callee as usize]);
                    let a1 = builder.use_var(vars[arg1 as usize]);
                    let a2 = builder.use_var(vars[arg2 as usize]);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, call2) as i32,
                    );
                    let call =
                        builder
                            .ins()
                            .call_indirect(sig_call2, fp, &[host_p, f, a1, a2, out_res_p]);
                    let ok = builder.inst_results(call)[0];
                    builder.ins().return_(&[ok]);
                    terminated = true;
                }
                Op::CallBuiltin1 { dst, builtin, arg } => {
                    let a = builder.use_var(vars[arg as usize]);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, call_builtin1) as i32,
                    );
                    let bid = builder.ins().iconst(types::I16, builtin as i64);
                    let call = builder
                        .ins()
                        .call_indirect(sig_b1, fp, &[host_p, bid, a, out_ptr]);
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                }
                Op::CallBuiltin2 {
                    dst,
                    builtin,
                    arg1,
                    arg2,
                } => {
                    let a1 = builder.use_var(vars[arg1 as usize]);
                    let a2 = builder.use_var(vars[arg2 as usize]);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, call_builtin2) as i32,
                    );
                    let bid = builder.ins().iconst(types::I16, builtin as i64);
                    let call =
                        builder
                            .ins()
                            .call_indirect(sig_b2, fp, &[host_p, bid, a1, a2, out_ptr]);
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                }
                Op::CallBuiltin3 {
                    dst,
                    builtin,
                    arg1,
                    arg2,
                    arg3,
                } => {
                    let a1 = builder.use_var(vars[arg1 as usize]);
                    let a2 = builder.use_var(vars[arg2 as usize]);
                    let a3 = builder.use_var(vars[arg3 as usize]);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, call_builtin3) as i32,
                    );
                    let bid = builder.ins().iconst(types::I16, builtin as i64);
                    let call = builder.ins().call_indirect(
                        sig_b3,
                        fp,
                        &[host_p, bid, a1, a2, a3, out_ptr],
                    );
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                }
                Op::MakeStaticAttrSet {
                    dst,
                    keys_const,
                    vals_start,
                    len,
                } => {
                    let vals: Vec<_> = (0..len as usize)
                        .map(|i| builder.use_var(vars[vals_start as usize + i]))
                        .collect();
                    store_slice(&mut builder, buf_slot, &vals);
                    let buf_ptr = builder.ins().stack_addr(ptr_ty, buf_slot, 0);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, make_static_attrset) as i32,
                    );
                    let cid = builder.ins().iconst(types::I32, chunk.id as i64);
                    let kc = builder.ins().iconst(types::I32, keys_const as i64);
                    let l = builder.ins().iconst(types::I32, len as i64);
                    let call = builder.ins().call_indirect(
                        sig_static_set,
                        fp,
                        &[host_p, cid, kc, buf_ptr, l, out_ptr],
                    );
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                }
                Op::MakeList { dst, start, len } => {
                    let vals: Vec<_> = (0..len as usize)
                        .map(|i| builder.use_var(vars[start as usize + i]))
                        .collect();
                    store_slice(&mut builder, buf_slot, &vals);
                    let buf_ptr = builder.ins().stack_addr(ptr_ty, buf_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, make_list) as i32,
                    );
                    let l = builder.ins().iconst(types::I32, len as i64);
                    let call =
                        builder
                            .ins()
                            .call_indirect(sig_make_list, fp, &[host_p, buf_ptr, l]);
                    let res = builder.inst_results(call)[0];
                    builder.def_var(vars[dst as usize], res);
                }
                Op::ConcatStrings { dst, start, len } => {
                    let vals: Vec<_> = (0..len as usize)
                        .map(|i| builder.use_var(vars[start as usize + i]))
                        .collect();
                    store_slice(&mut builder, buf_slot, &vals);
                    let buf_ptr = builder.ins().stack_addr(ptr_ty, buf_slot, 0);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, concat_strings) as i32,
                    );
                    let l = builder.ins().iconst(types::I32, len as i64);
                    let call = builder.ins().call_indirect(
                        sig_concat_str,
                        fp,
                        &[host_p, buf_ptr, l, out_ptr],
                    );
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                }
                Op::MakeClosure {
                    dst,
                    chunk: target_chunk,
                    upvalues_start,
                    upvalues_len,
                }
                | Op::MakeThunk {
                    dst,
                    chunk: target_chunk,
                    upvalues_start,
                    upvalues_len,
                } => {
                    let is_cl = matches!(op, Op::MakeClosure { .. });
                    let vals: Vec<_> = (0..upvalues_len as usize)
                        .map(|i| builder.use_var(vars[upvalues_start as usize + i]))
                        .collect();
                    store_slice(&mut builder, buf_slot, &vals);
                    let buf_ptr = builder.ins().stack_addr(ptr_ty, buf_slot, 0);
                    let off = if is_cl {
                        offset_of!(JitHostVtable, make_closure)
                    } else {
                        offset_of!(JitHostVtable, make_thunk)
                    };
                    let fp = builder
                        .ins()
                        .load(ptr_ty, MemFlags::trusted(), vtable_p, off as i32);
                    let tc = builder.ins().iconst(types::I32, target_chunk as i64);
                    let l = builder.ins().iconst(types::I32, upvalues_len as i64);
                    let call =
                        builder
                            .ins()
                            .call_indirect(sig_make_obj, fp, &[host_p, tc, buf_ptr, l]);
                    let res = builder.inst_results(call)[0];
                    builder.def_var(vars[dst as usize], res);
                }
                Op::MakeClosure12 {
                    dst,
                    chunk: target_chunk,
                    cap0,
                    cap1,
                }
                | Op::MakeThunk12 {
                    dst,
                    chunk: target_chunk,
                    cap0,
                    cap1,
                } => {
                    let is_cl = matches!(op, Op::MakeClosure12 { .. });
                    let v0 = load_cap12(&mut builder, cap0);
                    let len = if cap1 == 0xFFFF {
                        store_slice(&mut builder, buf_slot, &[v0]);
                        1i64
                    } else {
                        let v1 = load_cap12(&mut builder, cap1);
                        store_slice(&mut builder, buf_slot, &[v0, v1]);
                        2i64
                    };
                    let buf_ptr = builder.ins().stack_addr(ptr_ty, buf_slot, 0);
                    let off = if is_cl {
                        offset_of!(JitHostVtable, make_closure)
                    } else {
                        offset_of!(JitHostVtable, make_thunk)
                    };
                    let fp = builder
                        .ins()
                        .load(ptr_ty, MemFlags::trusted(), vtable_p, off as i32);
                    let tc = builder.ins().iconst(types::I32, target_chunk as i64);
                    let l = builder.ins().iconst(types::I32, len);
                    let call =
                        builder
                            .ins()
                            .call_indirect(sig_make_obj, fp, &[host_p, tc, buf_ptr, l]);
                    let res = builder.inst_results(call)[0];
                    builder.def_var(vars[dst as usize], res);
                }
                Op::MakeClosureCaptures {
                    dst,
                    chunk: target_chunk,
                    plan_const,
                }
                | Op::MakeThunkCaptures {
                    dst,
                    chunk: target_chunk,
                    plan_const,
                } => {
                    let is_cl = matches!(op, Op::MakeClosureCaptures { .. });
                    let plan = match chunk.constants.get(plan_const as usize)? {
                        Constant::CapturePlan(p) => p,
                        _ => return None,
                    };
                    let mut vals = Vec::with_capacity(plan.len());
                    for &src in plan {
                        let v = match src {
                            CaptureSource::Local(r) => builder.use_var(vars[r as usize]),
                            CaptureSource::Upvalue(u) => builder.ins().load(
                                types::I64,
                                MemFlags::trusted(),
                                upvals_p,
                                (u as i32) * 8,
                            ),
                        };
                        vals.push(v);
                    }
                    store_slice(&mut builder, buf_slot, &vals);
                    let buf_ptr = builder.ins().stack_addr(ptr_ty, buf_slot, 0);
                    let off = if is_cl {
                        offset_of!(JitHostVtable, make_closure)
                    } else {
                        offset_of!(JitHostVtable, make_thunk)
                    };
                    let fp = builder
                        .ins()
                        .load(ptr_ty, MemFlags::trusted(), vtable_p, off as i32);
                    let tc = builder.ins().iconst(types::I32, target_chunk as i64);
                    let l = builder.ins().iconst(types::I32, vals.len() as i64);
                    let call =
                        builder
                            .ins()
                            .call_indirect(sig_make_obj, fp, &[host_p, tc, buf_ptr, l]);
                    let res = builder.inst_results(call)[0];
                    builder.def_var(vars[dst as usize], res);
                }
                Op::MakeSelectThunk { dst, set, key } => {
                    let sv = builder.use_var(vars[set as usize]);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, make_select_thunk) as i32,
                    );
                    let k = builder.ins().iconst(types::I32, key.into_u32() as i64);
                    let call = builder
                        .ins()
                        .call_indirect(sig_select_thunk, fp, &[host_p, sv, k]);
                    let res = builder.inst_results(call)[0];
                    builder.def_var(vars[dst as usize], res);
                }
                Op::AllocThunk { dst } => {
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, alloc_thunk) as i32,
                    );
                    let call = builder.ins().call_indirect(sig_alloc_thunk, fp, &[host_p]);
                    let res = builder.inst_results(call)[0];
                    builder.def_var(vars[dst as usize], res);
                }
                Op::AllocThunks { start, len } => {
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, alloc_thunk) as i32,
                    );
                    for i in 0..len as usize {
                        let call = builder.ins().call_indirect(sig_alloc_thunk, fp, &[host_p]);
                        let res = builder.inst_results(call)[0];
                        builder.def_var(vars[start as usize + i], res);
                    }
                }
                Op::InitThunk {
                    thunk,
                    chunk: target_chunk,
                    upvalues_start,
                    upvalues_len,
                } => {
                    let tv = builder.use_var(vars[thunk as usize]);
                    let mut vals = Vec::with_capacity(upvalues_len as usize);
                    for i in 0..upvalues_len as usize {
                        vals.push(builder.use_var(vars[upvalues_start as usize + i]));
                    }
                    store_slice(&mut builder, buf_slot, &vals);
                    let buf_ptr = builder.ins().stack_addr(ptr_ty, buf_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, init_thunk) as i32,
                    );
                    let tc = builder.ins().iconst(types::I32, target_chunk as i64);
                    let l = builder.ins().iconst(types::I32, upvalues_len as i64);
                    builder
                        .ins()
                        .call_indirect(sig_init_thunk, fp, &[host_p, tv, tc, buf_ptr, l]);
                }
                Op::InitThunk12 {
                    thunk,
                    chunk: target_chunk,
                    cap0,
                    cap1,
                } => {
                    let tv = builder.use_var(vars[thunk as usize]);
                    let v0 = load_cap12(&mut builder, cap0);
                    let len = if cap1 == 0xFFFF {
                        store_slice(&mut builder, buf_slot, &[v0]);
                        1i64
                    } else {
                        let v1 = load_cap12(&mut builder, cap1);
                        store_slice(&mut builder, buf_slot, &[v0, v1]);
                        2i64
                    };
                    let buf_ptr = builder.ins().stack_addr(ptr_ty, buf_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, init_thunk) as i32,
                    );
                    let tc = builder.ins().iconst(types::I32, target_chunk as i64);
                    let l = builder.ins().iconst(types::I32, len);
                    builder
                        .ins()
                        .call_indirect(sig_init_thunk, fp, &[host_p, tv, tc, buf_ptr, l]);
                }
                Op::InitThunkCaptures {
                    thunk,
                    chunk: target_chunk,
                    plan_const,
                } => {
                    let tv = builder.use_var(vars[thunk as usize]);
                    let plan = match chunk.constants.get(plan_const as usize)? {
                        Constant::CapturePlan(p) => p,
                        _ => return None,
                    };
                    let mut vals = Vec::with_capacity(plan.len());
                    for &src in plan {
                        let v = match src {
                            CaptureSource::Local(r) => builder.use_var(vars[r as usize]),
                            CaptureSource::Upvalue(u) => builder.ins().load(
                                types::I64,
                                MemFlags::trusted(),
                                upvals_p,
                                (u as i32) * 8,
                            ),
                        };
                        vals.push(v);
                    }
                    store_slice(&mut builder, buf_slot, &vals);
                    let buf_ptr = builder.ins().stack_addr(ptr_ty, buf_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, init_thunk) as i32,
                    );
                    let tc = builder.ins().iconst(types::I32, target_chunk as i64);
                    let l = builder.ins().iconst(types::I32, vals.len() as i64);
                    builder
                        .ins()
                        .call_indirect(sig_init_thunk, fp, &[host_p, tv, tc, buf_ptr, l]);
                }
                Op::InitSelectThunk { thunk, set, key } => {
                    let tv = builder.use_var(vars[thunk as usize]);
                    let sv = builder.use_var(vars[set as usize]);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, init_select_thunk) as i32,
                    );
                    let k = builder.ins().iconst(types::I32, key.into_u32() as i64);
                    builder
                        .ins()
                        .call_indirect(sig_init_select_thunk, fp, &[host_p, tv, sv, k]);
                }
                Op::MakeDynAttrSet {
                    dst,
                    plan_const,
                    regs_start,
                    regs_len,
                } => {
                    let mut vals = Vec::with_capacity(regs_len as usize);
                    for i in 0..regs_len as usize {
                        vals.push(builder.use_var(vars[regs_start as usize + i]));
                    }
                    store_slice(&mut builder, buf_slot, &vals);
                    let buf_ptr = builder.ins().stack_addr(ptr_ty, buf_slot, 0);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, make_dyn_attrset) as i32,
                    );
                    let cid = builder.ins().iconst(types::I32, chunk.id as i64);
                    let pc_i = builder.ins().iconst(types::I32, plan_const as i64);
                    let l = builder.ins().iconst(types::I32, regs_len as i64);
                    let call = builder.ins().call_indirect(
                        sig_static_set,
                        fp,
                        &[host_p, cid, pc_i, buf_ptr, l, out_ptr],
                    );
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                }
                Op::AttrSelectDyn { dst, set, key } => {
                    let sv = builder.use_var(vars[set as usize]);
                    let kv = builder.use_var(vars[key as usize]);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, select_attr_dyn) as i32,
                    );
                    let call = builder
                        .ins()
                        .call_indirect(sig_eq, fp, &[host_p, sv, kv, out_ptr]);
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                }
                Op::TryAttrSelectDyn {
                    dst,
                    set,
                    key,
                    on_missing,
                } => {
                    let sv = builder.use_var(vars[set as usize]);
                    let kv = builder.use_var(vars[key as usize]);
                    let out_ptr = builder.ins().stack_addr(ptr_ty, out_slot, 0);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, try_select_attr_dyn) as i32,
                    );
                    let call = builder
                        .ins()
                        .call_indirect(sig_eq, fp, &[host_p, sv, kv, out_ptr]);
                    let status = builder.inst_results(call)[0];
                    let is_err = builder.ins().icmp_imm(IntCC::Equal, status, 0);
                    let non_err = builder.create_block();
                    builder.ins().brif(is_err, deopt_block, &[], non_err, &[]);
                    builder.switch_to_block(non_err);
                    let is_hit = builder.ins().icmp_imm(IntCC::Equal, status, 2);
                    let hit_blk = builder.create_block();
                    let miss_target = (pc as isize + 1 + on_missing as isize) as usize;
                    builder
                        .ins()
                        .brif(is_hit, hit_blk, &[], pc_blocks[&miss_target], &[]);
                    builder.switch_to_block(hit_blk);
                    let res = builder.ins().stack_load(types::I64, out_slot, 0);
                    builder.def_var(vars[dst as usize], res);
                    if pc + 1 < code.len() {
                        builder.ins().jump(pc_blocks[&(pc + 1)], &[]);
                        terminated = true;
                    }
                }
                Op::CheckNoExtraAttrs { set, allowed_const } => {
                    let sv = builder.use_var(vars[set as usize]);
                    let fp = builder.ins().load(
                        ptr_ty,
                        MemFlags::trusted(),
                        vtable_p,
                        offset_of!(JitHostVtable, check_no_extra_attrs) as i32,
                    );
                    let cid = builder.ins().iconst(types::I32, chunk.id as i64);
                    let ac = builder.ins().iconst(types::I32, allowed_const as i64);
                    let call =
                        builder
                            .ins()
                            .call_indirect(sig_check_no_extra, fp, &[host_p, cid, ac, sv]);
                    let ok = builder.inst_results(call)[0];
                    let ok_b = builder.ins().icmp_imm(IntCC::NotEqual, ok, 0);
                    let next_blk = builder.create_block();
                    builder.ins().brif(ok_b, next_blk, &[], deopt_block, &[]);
                    builder.switch_to_block(next_blk);
                }
                Op::Return { src } => {
                    let v = builder.use_var(vars[src as usize]);
                    builder.ins().store(MemFlags::trusted(), v, out_res_p, 0);
                    let one = builder.ins().iconst(types::I8, 1);
                    builder.ins().return_(&[one]);
                    terminated = true;
                }
                _ => return None,
            }
        }

        if !terminated {
            builder.ins().jump(deopt_block, &[]);
        }
        builder.switch_to_block(deopt_block);
        let zero = builder.ins().iconst(types::I8, 0);
        builder.ins().return_(&[zero]);

        builder.seal_all_blocks();
        builder.finalize();

        self.module.define_function(func_id, &mut ctx).ok()?;
        self.module.clear_context(&mut ctx);
        self.module.finalize_definitions().ok()?;

        debug_assert_eq!(pic_cursor, num_pic_sites);
        if !pic_box.is_empty() {
            self.pic_tables.push(pic_box);
        }
        let code_ptr = self.module.get_finalized_function(func_id);
        // SAFETY: `code_ptr` is finalized machine code matching `JitValueFn` ABI.
        let func: JitValueFn = unsafe { std::mem::transmute(code_ptr) };
        Some(CompiledValueFn {
            func,
            num_upvalues: chunk.num_upvalues,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jix_ir::ParamSpec;
    use jix_syntax::Span;

    struct DummyHost {
        attr_hits: usize,
    }

    impl ValueJitHost for DummyHost {
        fn jit_force(&mut self, val: Value) -> Option<Value> {
            Some(val)
        }
        fn jit_eq(&mut self, a: Value, b: Value) -> Option<bool> {
            Some(a.to_bits() == b.to_bits())
        }
        fn jit_eq_str(&mut self, _a: Value, _rhs: StringId) -> Option<bool> {
            Some(false)
        }
        fn jit_binop(&mut self, _op_kind: u8, _a: Value, _b: Value) -> Option<Value> {
            None
        }
        fn jit_has_attr(&mut self, _set: Value, _key: StringId) -> Option<bool> {
            self.attr_hits += 1;
            Some(false)
        }
        fn jit_select_attr(&mut self, _set: Value, _key: StringId, _force: bool) -> Option<Value> {
            None
        }
        fn jit_try_select_attr(&mut self, _set: Value, _key: StringId) -> Option<Option<Value>> {
            Some(None)
        }
        fn jit_attrset_flat_shape(&self, _set: Value, _key: StringId) -> Option<(u64, u32, u32)> {
            None
        }
        fn jit_load_global(&mut self, _name: StringId) -> Option<Value> {
            None
        }
        fn jit_call1(&mut self, _callee: Value, _arg: Value) -> Option<Value> {
            None
        }
        fn jit_call2(&mut self, _callee: Value, _arg1: Value, _arg2: Value) -> Option<Value> {
            None
        }
        fn jit_call_builtin1(&mut self, _builtin: u16, _arg: Value) -> Option<Value> {
            None
        }
        fn jit_call_builtin2(
            &mut self,
            _builtin: u16,
            _arg1: Value,
            _arg2: Value,
        ) -> Option<Value> {
            None
        }
        fn jit_call_builtin3(
            &mut self,
            _builtin: u16,
            _arg1: Value,
            _arg2: Value,
            _arg3: Value,
        ) -> Option<Value> {
            None
        }
        fn jit_make_static_attrset(
            &mut self,
            _chunk_id: ChunkId,
            _keys_const: u32,
            _vals: &[Value],
        ) -> Option<Value> {
            None
        }
        fn jit_make_list(&mut self, _vals: &[Value]) -> Value {
            Value::null()
        }
        fn jit_concat_strings(&mut self, _vals: &[Value]) -> Option<Value> {
            None
        }
        fn jit_make_closure(&mut self, _chunk: ChunkId, _uvs: &[Value]) -> Value {
            Value::null()
        }
        fn jit_make_thunk(&mut self, _chunk: ChunkId, _uvs: &[Value]) -> Value {
            Value::null()
        }
        fn jit_make_select_thunk(&mut self, _set: Value, _key: StringId) -> Value {
            Value::null()
        }
        fn jit_alloc_thunk(&mut self) -> Value {
            Value::null()
        }
        fn jit_init_thunk(&mut self, _thunk: Value, _chunk: ChunkId, _uvs: &[Value]) {}
        fn jit_init_select_thunk(&mut self, _thunk: Value, _set: Value, _key: StringId) {}
        fn jit_make_dyn_attrset(
            &mut self,
            _chunk_id: ChunkId,
            _plan_const: u32,
            _regs: &[Value],
        ) -> Option<Value> {
            None
        }
        fn jit_select_attr_dyn(&mut self, _set: Value, _key: Value) -> Option<Value> {
            None
        }
        fn jit_try_select_attr_dyn(&mut self, _set: Value, _key: Value) -> Option<Option<Value>> {
            Some(None)
        }
        fn jit_check_no_extra_attrs(
            &mut self,
            _chunk_id: ChunkId,
            _allowed_const: u32,
            _set: Value,
        ) -> bool {
            false
        }
        fn jit_match_formals(
            &mut self,
            _chunk_id: ChunkId,
            _table_const: u32,
            _ellipsis: bool,
            _set: Value,
            _regs_out: &mut [Value],
        ) -> bool {
            false
        }
        fn jit_assert_bool(&mut self, val: Value) -> bool {
            val.as_bool() == Some(true)
        }
    }

    #[test]
    fn value_jit_c_abi_uext_and_readonly_call_parity() {
        // Verify Apple Silicon AAPCS64 narrow integer zero-extension contract.
        assert_eq!(c_abi_param(types::I8).extension, ArgumentExtension::Uext);
        assert_eq!(c_abi_param(types::I16).extension, ArgumentExtension::Uext);
        assert_eq!(c_abi_param(types::I32).extension, ArgumentExtension::None);
        assert_eq!(c_abi_param(types::I64).extension, ArgumentExtension::None);

        let mut chunk = Chunk::new(1, 0, Span::default());
        chunk.param = Some(ParamSpec::Simple(StringId::from_u32(1).unwrap()));
        chunk.num_regs = 4;
        // x: (x + 10) - 3 + (if x < 5 then 1 else 2)
        let code = vec![
            Op::LoadInt { dst: 1, val: 10 },
            Op::Add {
                dst: 2,
                lhs: 0,
                rhs: 1,
            },
            Op::LoadInt { dst: 1, val: 3 },
            Op::Sub {
                dst: 2,
                lhs: 2,
                rhs: 1,
            },
            Op::LoadInt { dst: 1, val: 5 },
            Op::Lt {
                dst: 3,
                lhs: 0,
                rhs: 1,
            },
            Op::JumpIfFalse { cond: 3, offset: 2 },
            Op::LoadInt { dst: 1, val: 1 },
            Op::Jump { offset: 1 },
            Op::LoadInt { dst: 1, val: 2 },
            Op::Add {
                dst: 2,
                lhs: 2,
                rhs: 1,
            },
            Op::Return { src: 2 },
        ];

        let mut engine = ValueJitEngine::new().expect("ValueJitEngine::new");
        let compiled = engine
            .try_compile(&chunk, &code)
            .expect("chunk should compile");

        let mut host = DummyHost { attr_hits: 0 };
        let r_rw = ValueJitEngine::call_value_fn(compiled, &mut host, &[], Value::int_inline(4))
            .expect("rw call");
        let r_ro =
            ValueJitEngine::call_value_fn_readonly(compiled, &mut host, &[], Value::int_inline(4))
                .expect("ro call");
        assert_eq!(r_rw.as_inline_int(), Some(12));
        assert_eq!(r_ro.as_inline_int(), Some(12));

        let r2_ro =
            ValueJitEngine::call_value_fn_readonly(compiled, &mut host, &[], Value::int_inline(10))
                .expect("ro call 2");
        assert_eq!(r2_ro.as_inline_int(), Some(19));
    }
}
