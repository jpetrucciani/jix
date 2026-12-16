#![forbid(unsafe_code)]

mod bytecode;
mod codec;
mod compiler;
mod strictness;

pub use bytecode::{
    AttrKeyStep, CaptureSource, Chunk, ChunkId, CompiledProgram, Constant, DIRECT_BUILTINS,
    DeferredChunkDesc, DirectBuiltinSpec, DynAttrEntry, FlatCompiledChunks, FormalDefault,
    FormalMatchEntry, FormalSpec, LazyAttrTemplate, Op, ParamSpec, Reg, lookup_direct_builtin,
    lookup_global_direct_builtin,
};
pub use codec::{
    BYTECODE_CODEC_VERSION, decode_program, decode_program_into, encode_flat_program,
    encode_program,
};
pub use compiler::{
    CompileError, CompilerScratch, GLOBAL_NAMES, compile, compile_deferred_expr_into,
    compile_flat_into, compile_flat_into_opts, compile_with_globals, default_globals,
};
pub use strictness::{StrictnessInfo, is_param_strict, is_pure_literal, is_trivially_whnf};
