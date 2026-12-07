#![forbid(unsafe_code)]

mod bytecode;
mod codec;
mod compiler;
mod strictness;

pub use bytecode::{
    AttrKeyStep, Chunk, ChunkId, CompiledProgram, Constant, DynAttrEntry, FormalDefault,
    FormalMatchEntry, FormalSpec, Op, ParamSpec, Reg,
};
pub use codec::{decode_program, encode_program};
pub use compiler::{CompileError, GLOBAL_NAMES, compile, compile_with_globals, default_globals};
pub use strictness::{StrictnessInfo, is_param_strict, is_pure_literal, is_trivially_whnf};
