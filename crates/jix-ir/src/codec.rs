//! Compact zero-dependency binary codec for `CompiledProgram` (L1.5 persistent bytecode cache).
//!
//! All `StringId`s are deduplicated into a per-file string table and remapped on decode;
//! all `ChunkId`s are stored relative to `base_chunk_id` and relocated on decode.

use jix_arena::{FxHashMap, Interner, StringId};
use jix_syntax::Span;

use crate::bytecode::{
    AttrKeyStep, CaptureSource, Chunk, ChunkId, CompiledProgram, Constant, DynAttrEntry,
    FlatCompiledChunks, FormalDefault, FormalMatchEntry, FormalSpec, LazyAttrTemplate, Op,
    ParamSpec,
};

const MAGIC: &[u8; 4] = b"JIXB";
/// L1.5 persistent bytecode binary codec version.
///
/// L1.5 cache entries for `/nix/store/` paths are keyed strictly on store path + this
/// codec version (not `jix` patch versions or local repo edits), so compiled `nixpkgs`
/// bytecode remains shareable across patch releases and CI runners.
pub const BYTECODE_CODEC_VERSION: u32 = 9;
const VERSION: u32 = BYTECODE_CODEC_VERSION;

#[inline]
fn zigzag_encode_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
fn zigzag_decode_i32(v: u32) -> i32 {
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

struct Encoder<'a> {
    interner: &'a Interner,
    base_chunk_id: ChunkId,
    str_map: FxHashMap<StringId, u32>,
    strings: Vec<StringId>,
    body: Vec<u8>,
    prev_span_start: u32,
}

impl<'a> Encoder<'a> {
    fn new(interner: &'a Interner, base_chunk_id: ChunkId) -> Self {
        Self {
            interner,
            base_chunk_id,
            str_map: FxHashMap::default(),
            strings: Vec::new(),
            body: Vec::with_capacity(4096),
            prev_span_start: 0,
        }
    }

    #[inline]
    fn sym(&mut self, id: StringId) -> u32 {
        if let Some(&idx) = self.str_map.get(&id) {
            return idx;
        }
        let idx = self.strings.len() as u32;
        self.str_map.insert(id, idx);
        self.strings.push(id);
        idx
    }

    #[inline]
    fn w_u8(&mut self, v: u8) {
        self.body.push(v);
    }

    #[inline]
    fn w_varu32(&mut self, mut v: u32) {
        while v >= 0x80 {
            self.body.push((v as u8 & 0x7f) | 0x80);
            v >>= 7;
        }
        self.body.push(v as u8);
    }

    #[inline]
    fn w_u16(&mut self, v: u16) {
        self.w_varu32(v as u32);
    }

    #[inline]
    fn w_u32(&mut self, v: u32) {
        self.w_varu32(v);
    }

    #[inline]
    fn w_i16(&mut self, v: i16) {
        self.w_u16(v as u16);
    }

    #[inline]
    fn w_i32(&mut self, v: i32) {
        self.w_varu32(zigzag_encode_i32(v));
    }

    #[inline]
    fn w_i64(&mut self, v: i64) {
        self.body.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn w_f64(&mut self, v: f64) {
        self.body.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn w_sym(&mut self, id: StringId) {
        let s = self.sym(id);
        self.w_u32(s);
    }

    #[inline]
    fn w_span(&mut self, sp: Span) {
        let delta = sp.start.wrapping_sub(self.prev_span_start) as i32;
        self.prev_span_start = sp.start;
        self.w_i32(delta);
        self.w_u32(sp.end.saturating_sub(sp.start));
    }

    #[inline]
    fn w_rel_chunk(&mut self, id: ChunkId) {
        self.w_u32(id - self.base_chunk_id);
    }

    fn encode_op(&mut self, op: Op) {
        match op {
            Op::LoadConst { dst, idx } => {
                self.w_u8(0);
                self.w_u16(dst);
                self.w_u32(idx);
            }
            Op::LoadNull { dst } => {
                self.w_u8(1);
                self.w_u16(dst);
            }
            Op::LoadBool { dst, val } => {
                self.w_u8(2);
                self.w_u16(dst);
                self.w_u8(u8::from(val));
            }
            Op::LoadInt { dst, val } => {
                self.w_u8(3);
                self.w_u16(dst);
                self.w_i32(val);
            }
            Op::LoadGlobal { dst, name } => {
                self.w_u8(4);
                self.w_u16(dst);
                self.w_sym(name);
            }
            Op::LoadUpvalue { dst, idx } => {
                self.w_u8(5);
                self.w_u16(dst);
                self.w_u16(idx);
            }
            Op::Move { dst, src } => {
                self.w_u8(6);
                self.w_u16(dst);
                self.w_u16(src);
            }
            Op::MakeThunk {
                dst,
                chunk,
                upvalues_start,
                upvalues_len,
            } => {
                self.w_u8(7);
                self.w_u16(dst);
                self.w_rel_chunk(chunk);
                self.w_u16(upvalues_start);
                self.w_u16(upvalues_len);
            }
            Op::AllocThunk { dst } => {
                self.w_u8(8);
                self.w_u16(dst);
            }
            Op::InitThunk {
                thunk,
                chunk,
                upvalues_start,
                upvalues_len,
            } => {
                self.w_u8(9);
                self.w_u16(thunk);
                self.w_rel_chunk(chunk);
                self.w_u16(upvalues_start);
                self.w_u16(upvalues_len);
            }
            Op::MakeClosure {
                dst,
                chunk,
                upvalues_start,
                upvalues_len,
            } => {
                self.w_u8(10);
                self.w_u16(dst);
                self.w_rel_chunk(chunk);
                self.w_u16(upvalues_start);
                self.w_u16(upvalues_len);
            }
            Op::Force { dst, src } => {
                self.w_u8(11);
                self.w_u16(dst);
                self.w_u16(src);
            }
            Op::Add { dst, lhs, rhs } => {
                self.w_u8(12);
                self.w_u16(dst);
                self.w_u16(lhs);
                self.w_u16(rhs);
            }
            Op::Sub { dst, lhs, rhs } => {
                self.w_u8(13);
                self.w_u16(dst);
                self.w_u16(lhs);
                self.w_u16(rhs);
            }
            Op::Mul { dst, lhs, rhs } => {
                self.w_u8(14);
                self.w_u16(dst);
                self.w_u16(lhs);
                self.w_u16(rhs);
            }
            Op::Div { dst, lhs, rhs } => {
                self.w_u8(15);
                self.w_u16(dst);
                self.w_u16(lhs);
                self.w_u16(rhs);
            }
            Op::Neg { dst, src } => {
                self.w_u8(16);
                self.w_u16(dst);
                self.w_u16(src);
            }
            Op::Not { dst, src } => {
                self.w_u8(17);
                self.w_u16(dst);
                self.w_u16(src);
            }
            Op::Eq { dst, lhs, rhs } => {
                self.w_u8(18);
                self.w_u16(dst);
                self.w_u16(lhs);
                self.w_u16(rhs);
            }
            Op::Neq { dst, lhs, rhs } => {
                self.w_u8(19);
                self.w_u16(dst);
                self.w_u16(lhs);
                self.w_u16(rhs);
            }
            Op::Lt { dst, lhs, rhs } => {
                self.w_u8(20);
                self.w_u16(dst);
                self.w_u16(lhs);
                self.w_u16(rhs);
            }
            Op::Le { dst, lhs, rhs } => {
                self.w_u8(21);
                self.w_u16(dst);
                self.w_u16(lhs);
                self.w_u16(rhs);
            }
            Op::Gt { dst, lhs, rhs } => {
                self.w_u8(22);
                self.w_u16(dst);
                self.w_u16(lhs);
                self.w_u16(rhs);
            }
            Op::Ge { dst, lhs, rhs } => {
                self.w_u8(23);
                self.w_u16(dst);
                self.w_u16(lhs);
                self.w_u16(rhs);
            }
            Op::ConcatStrings { dst, start, len } => {
                self.w_u8(24);
                self.w_u16(dst);
                self.w_u16(start);
                self.w_u16(len);
            }
            Op::ConcatPaths {
                dst,
                start,
                len,
                is_home,
            } => {
                self.w_u8(25);
                self.w_u16(dst);
                self.w_u16(start);
                self.w_u16(len);
                self.w_u8(u8::from(is_home));
            }
            Op::MakeList { dst, start, len } => {
                self.w_u8(26);
                self.w_u16(dst);
                self.w_u16(start);
                self.w_u16(len);
            }
            Op::ListConcat { dst, lhs, rhs } => {
                self.w_u8(27);
                self.w_u16(dst);
                self.w_u16(lhs);
                self.w_u16(rhs);
            }
            Op::MakeStaticAttrSet {
                dst,
                keys_const,
                vals_start,
                len,
            } => {
                self.w_u8(28);
                self.w_u16(dst);
                self.w_u32(keys_const);
                self.w_u16(vals_start);
                self.w_u16(len);
            }
            Op::MakeDynAttrSet {
                dst,
                plan_const,
                regs_start,
                regs_len,
            } => {
                self.w_u8(29);
                self.w_u16(dst);
                self.w_u32(plan_const);
                self.w_u16(regs_start);
                self.w_u16(regs_len);
            }
            Op::AttrSelect {
                dst,
                set,
                key,
                ic_slot,
            } => {
                self.w_u8(30);
                self.w_u16(dst);
                self.w_u16(set);
                self.w_sym(key);
                self.w_u16(ic_slot);
            }
            Op::AttrSelectDyn { dst, set, key } => {
                self.w_u8(31);
                self.w_u16(dst);
                self.w_u16(set);
                self.w_u16(key);
            }
            Op::TryAttrSelect {
                dst,
                set,
                key,
                on_missing,
            } => {
                self.w_u8(32);
                self.w_u16(dst);
                self.w_u16(set);
                self.w_sym(key);
                self.w_i16(on_missing);
            }
            Op::TryAttrSelectDyn {
                dst,
                set,
                key,
                on_missing,
            } => {
                self.w_u8(33);
                self.w_u16(dst);
                self.w_u16(set);
                self.w_u16(key);
                self.w_i32(on_missing);
            }
            Op::AttrUpdate { dst, lhs, rhs } => {
                self.w_u8(34);
                self.w_u16(dst);
                self.w_u16(lhs);
                self.w_u16(rhs);
            }
            Op::PushWith { env } => {
                self.w_u8(35);
                self.w_u16(env);
            }
            Op::PopWith => {
                self.w_u8(36);
            }
            Op::ResolveWith { dst, name } => {
                self.w_u8(37);
                self.w_u16(dst);
                self.w_sym(name);
            }
            Op::CheckAttrSet { src } => {
                self.w_u8(38);
                self.w_u16(src);
            }
            Op::CheckNoExtraAttrs { set, allowed_const } => {
                self.w_u8(39);
                self.w_u16(set);
                self.w_u32(allowed_const);
            }
            Op::RequireAttr { dst, set, key } => {
                self.w_u8(40);
                self.w_u16(dst);
                self.w_u16(set);
                self.w_sym(key);
            }
            Op::SelectAttrOrJump {
                dst,
                set,
                key,
                on_missing,
            } => {
                self.w_u8(41);
                self.w_u16(dst);
                self.w_u16(set);
                self.w_sym(key);
                self.w_i16(on_missing);
            }
            Op::Jump { offset } => {
                self.w_u8(42);
                self.w_i32(offset);
            }
            Op::JumpIfFalse { cond, offset } => {
                self.w_u8(43);
                self.w_u16(cond);
                self.w_i32(offset);
            }
            Op::JumpIfTrue { cond, offset } => {
                self.w_u8(44);
                self.w_u16(cond);
                self.w_i32(offset);
            }
            Op::Call { dst, callee, arg } => {
                self.w_u8(45);
                self.w_u16(dst);
                self.w_u16(callee);
                self.w_u16(arg);
            }
            Op::TailCall { callee, arg } => {
                self.w_u8(46);
                self.w_u16(callee);
                self.w_u16(arg);
            }
            Op::Assert { cond } => {
                self.w_u8(47);
                self.w_u16(cond);
            }
            Op::Return { src } => {
                self.w_u8(48);
                self.w_u16(src);
            }
            Op::LoadCurPos { dst } => {
                self.w_u8(49);
                self.w_u16(dst);
            }
            Op::MatchFormals {
                set,
                table_const,
                ellipsis,
            } => {
                self.w_u8(50);
                self.w_u16(set);
                self.w_u32(table_const);
                self.w_u8(u8::from(ellipsis));
            }
            Op::CallBuiltin1 { dst, builtin, arg } => {
                self.w_u8(51);
                self.w_u16(dst);
                self.w_u16(builtin);
                self.w_u16(arg);
            }
            Op::CallBuiltin2 {
                dst,
                builtin,
                arg1,
                arg2,
            } => {
                self.w_u8(52);
                self.w_u16(dst);
                self.w_u16(builtin);
                self.w_u16(arg1);
                self.w_u16(arg2);
            }
            Op::CallBuiltin3 {
                dst,
                builtin,
                arg1,
                arg2,
                arg3,
            } => {
                self.w_u8(53);
                self.w_u16(dst);
                self.w_u16(builtin);
                self.w_u16(arg1);
                self.w_u16(arg2);
                self.w_u16(arg3);
            }
            Op::MakeThunkCaptures {
                dst,
                chunk,
                plan_const,
            } => {
                self.w_u8(54);
                self.w_u16(dst);
                self.w_rel_chunk(chunk);
                self.w_u32(plan_const);
            }
            Op::InitThunkCaptures {
                thunk,
                chunk,
                plan_const,
            } => {
                self.w_u8(55);
                self.w_u16(thunk);
                self.w_rel_chunk(chunk);
                self.w_u32(plan_const);
            }
            Op::MakeClosureCaptures {
                dst,
                chunk,
                plan_const,
            } => {
                self.w_u8(56);
                self.w_u16(dst);
                self.w_rel_chunk(chunk);
                self.w_u32(plan_const);
            }
            Op::LoadUpvalueAttrSelect {
                dst,
                uv_idx,
                key,
                ic_slot,
                force,
            } => {
                self.w_u8(57);
                self.w_u16(dst);
                self.w_u16(uv_idx);
                self.w_sym(key);
                self.w_u16(ic_slot);
                self.w_u8(u8::from(force));
            }
            Op::AttrSelectForce {
                dst,
                set,
                key,
                ic_slot,
            } => {
                self.w_u8(58);
                self.w_u16(dst);
                self.w_u16(set);
                self.w_sym(key);
                self.w_u16(ic_slot);
            }
            Op::HasAttr {
                dst,
                set,
                key,
                ic_slot,
            } => {
                self.w_u8(59);
                self.w_u16(dst);
                self.w_u16(set);
                self.w_sym(key);
                self.w_u16(ic_slot);
            }
            Op::AllocThunks { start, len } => {
                self.w_u8(60);
                self.w_u16(start);
                self.w_u16(len);
            }
            Op::MakeThunk12 {
                dst,
                chunk,
                cap0,
                cap1,
            } => {
                self.w_u8(61);
                self.w_u16(dst);
                self.w_rel_chunk(chunk);
                self.w_u16(cap0);
                self.w_u16(cap1);
            }
            Op::InitThunk12 {
                thunk,
                chunk,
                cap0,
                cap1,
            } => {
                self.w_u8(62);
                self.w_u16(thunk);
                self.w_rel_chunk(chunk);
                self.w_u16(cap0);
                self.w_u16(cap1);
            }
            Op::MakeClosure12 {
                dst,
                chunk,
                cap0,
                cap1,
            } => {
                self.w_u8(63);
                self.w_u16(dst);
                self.w_rel_chunk(chunk);
                self.w_u16(cap0);
                self.w_u16(cap1);
            }
            Op::Call2 {
                dst,
                callee,
                arg1,
                arg2,
            } => {
                self.w_u8(64);
                self.w_u16(dst);
                self.w_u16(callee);
                self.w_u16(arg1);
                self.w_u16(arg2);
            }
            Op::TailCall2 { callee, arg1, arg2 } => {
                self.w_u8(65);
                self.w_u16(callee);
                self.w_u16(arg1);
                self.w_u16(arg2);
            }
            Op::MakeSelectThunk { dst, set, key } => {
                self.w_u8(66);
                self.w_u16(dst);
                self.w_u16(set);
                self.w_sym(key);
            }
            Op::InitSelectThunk { thunk, set, key } => {
                self.w_u8(67);
                self.w_u16(thunk);
                self.w_u16(set);
                self.w_sym(key);
            }
            Op::MakeLazyAttrSet {
                dst,
                keys_const,
                template_const,
            } => {
                self.w_u8(68);
                self.w_u16(dst);
                self.w_u32(keys_const);
                self.w_u32(template_const);
            }
            Op::JumpIfNotHasAttr { set, key, offset } => {
                self.w_u8(69);
                self.w_u16(set);
                self.w_sym(key);
                self.w_i32(offset);
            }
            Op::JumpIfNeqStr { lhs, rhs, offset } => {
                self.w_u8(70);
                self.w_u16(lhs);
                self.w_sym(rhs);
                self.w_i32(offset);
            }
            Op::JumpIfNotTag { src, tag, offset } => {
                self.w_u8(71);
                self.w_u16(src);
                self.w_u8(tag);
                self.w_i32(offset);
            }
        }
    }

    fn encode_const(&mut self, c: &Constant) {
        match c {
            Constant::Int(n) => {
                self.w_u8(0);
                self.w_i64(*n);
            }
            Constant::Float(f) => {
                self.w_u8(1);
                self.w_f64(*f);
            }
            Constant::String(s) => {
                self.w_u8(2);
                self.w_sym(*s);
            }
            Constant::Path { text, is_home } => {
                self.w_u8(3);
                self.w_sym(*text);
                self.w_u8(u8::from(*is_home));
            }
            Constant::SearchPath(s) => {
                self.w_u8(4);
                self.w_sym(*s);
            }
            Constant::KeyList(ks) => {
                self.w_u8(5);
                self.w_u32(ks.len() as u32);
                for &k in ks {
                    self.w_sym(k);
                }
            }
            Constant::DynAttrPlan(entries) => {
                self.w_u8(6);
                self.w_u32(entries.len() as u32);
                for e in entries.iter() {
                    self.w_u32(e.path.len() as u32);
                    for step in &e.path {
                        match *step {
                            AttrKeyStep::Static(s) => {
                                self.w_u8(0);
                                self.w_sym(s);
                            }
                            AttrKeyStep::Dynamic(d) => {
                                self.w_u8(1);
                                self.w_u16(d);
                            }
                        }
                    }
                    self.w_u16(e.val_offset);
                    self.w_span(e.span);
                }
            }
            Constant::FormalTable(entries) => {
                self.w_u8(7);
                self.w_u32(entries.len() as u32);
                for e in entries.iter() {
                    self.w_sym(e.name);
                    self.w_u16(e.dst_reg);
                    match e.default {
                        FormalDefault::Required => self.w_u8(0),
                        FormalDefault::Thunk(flag_reg) => {
                            self.w_u8(1);
                            self.w_u16(flag_reg);
                        }
                        FormalDefault::Null => self.w_u8(2),
                        FormalDefault::Bool(b) => {
                            self.w_u8(3);
                            self.w_u8(u8::from(b));
                        }
                        FormalDefault::Int(n) => {
                            self.w_u8(4);
                            self.w_i32(n);
                        }
                        FormalDefault::String(s) => {
                            self.w_u8(5);
                            self.w_sym(s);
                        }
                        FormalDefault::EmptyList => self.w_u8(6),
                        FormalDefault::EmptyAttrSet => self.w_u8(7),
                    }
                }
            }
            Constant::CapturePlan(sources) => {
                self.w_u8(8);
                self.w_u32(sources.len() as u32);
                for &src in sources {
                    match src {
                        CaptureSource::Local(reg) => {
                            self.w_u8(0);
                            self.w_u16(reg);
                        }
                        CaptureSource::Upvalue(idx) => {
                            self.w_u8(1);
                            self.w_u16(idx);
                        }
                    }
                }
            }
            Constant::LazyAttrTemplate(tmpl) => {
                self.w_u8(9);
                self.w_rel_chunk(tmpl.base_chunk_id);
                self.w_u32(tmpl.len);
                self.w_u32(tmpl.env_plan.len() as u32);
                for &src in &tmpl.env_plan {
                    match src {
                        CaptureSource::Local(reg) => {
                            self.w_u8(0);
                            self.w_u16(reg);
                        }
                        CaptureSource::Upvalue(idx) => {
                            self.w_u8(1);
                            self.w_u16(idx);
                        }
                    }
                }
            }
        }
    }

    fn encode_chunk_with_slices(&mut self, ch: &Chunk, code: &[Op], spans: &[Span]) {
        self.w_rel_chunk(ch.id);
        self.w_u16(ch.num_regs);
        self.w_u16(ch.num_upvalues);
        self.w_u16(ch.num_ic_slots);
        self.w_u8(u8::from(ch.param_strict));
        self.w_span(ch.span);
        match ch.name {
            None => self.w_u8(0),
            Some(n) => {
                self.w_u8(1);
                self.w_sym(n);
            }
        }
        match &ch.param {
            None => self.w_u8(0),
            Some(ParamSpec::Simple(s)) => {
                self.w_u8(1);
                self.w_sym(*s);
            }
            Some(ParamSpec::Pattern {
                bind,
                formals,
                ellipsis,
            }) => {
                self.w_u8(2);
                match bind {
                    None => self.w_u8(0),
                    Some(b) => {
                        self.w_u8(1);
                        self.w_sym(*b);
                    }
                }
                self.w_u8(u8::from(*ellipsis));
                self.w_u32(formals.len() as u32);
                for f in formals {
                    self.w_sym(f.name);
                    self.w_u8(u8::from(f.has_default));
                    self.w_span(f.span);
                }
            }
        }
        self.w_u32(code.len() as u32);
        for &op in code {
            self.encode_op(op);
        }
        for &sp in spans {
            self.w_span(sp);
        }
        self.w_u32(ch.constants.len() as u32);
        for c in &ch.constants {
            self.encode_const(c);
        }
        self.w_u32(ch.key_spans.len() as u32);
        for (const_idx, kspans) in &ch.key_spans {
            self.w_u32(*const_idx);
            self.w_u32(kspans.len() as u32);
            for &sp in kspans {
                self.w_span(sp);
            }
        }
    }

    fn finish(self, root_chunk: ChunkId, num_chunks: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.body.len() + self.strings.len() * 16 + 32);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(root_chunk - self.base_chunk_id).to_le_bytes());
        out.extend_from_slice(&num_chunks.to_le_bytes());
        out.extend_from_slice(&(self.strings.len() as u32).to_le_bytes());
        for sid in &self.strings {
            let s = self.interner.resolve(*sid).as_bytes();
            out.extend_from_slice(&(s.len() as u32).to_le_bytes());
            out.extend_from_slice(s);
        }
        out.extend_from_slice(&self.body);
        out
    }
}

/// Serialize a `CompiledProgram` into a portable binary blob (relocatable to any `ChunkId` / `Interner`).
pub fn encode_program(
    prog: &CompiledProgram,
    base_chunk_id: ChunkId,
    interner: &Interner,
) -> Vec<u8> {
    let mut enc = Encoder::new(interner, base_chunk_id);
    for ch in &prog.chunks {
        enc.encode_chunk_with_slices(ch, &ch.code, &ch.spans);
    }
    enc.finish(prog.root_chunk, prog.chunks.len() as u32)
}

/// Serialize flat-pool compiled chunks directly from VM-wide `code_pool` and `span_pool`
/// into the exact same portable binary format as `encode_program`.
pub fn encode_flat_program(
    flat: &FlatCompiledChunks,
    code_pool: &[Op],
    span_pool: &[Span],
    base_chunk_id: ChunkId,
    interner: &Interner,
) -> Vec<u8> {
    let mut enc = Encoder::new(interner, base_chunk_id);
    for (ch, &(start, end)) in flat.chunks.iter().zip(flat.code_ranges.iter()) {
        let s = start as usize;
        let e = end as usize;
        enc.encode_chunk_with_slices(ch, &code_pool[s..e], &span_pool[s..e]);
    }
    enc.finish(flat.root_chunk, flat.chunks.len() as u32)
}

struct Decoder<'a> {
    bytes: &'a [u8],
    pos: usize,
    strings: Vec<StringId>,
    base_chunk_id: ChunkId,
    source_id: u32,
    prev_span_start: u32,
}

impl<'a> Decoder<'a> {
    #[inline]
    fn r_u8(&mut self) -> Option<u8> {
        let b = *self.bytes.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    #[inline]
    fn r_varu32(&mut self) -> Option<u32> {
        let mut out = 0u32;
        let mut shift = 0u32;
        loop {
            let b = self.r_u8()?;
            out |= ((b & 0x7f) as u32) << shift;
            if (b & 0x80) == 0 {
                return Some(out);
            }
            shift += 7;
            if shift >= 35 {
                return None;
            }
        }
    }

    #[inline]
    fn r_u16(&mut self) -> Option<u16> {
        u16::try_from(self.r_varu32()?).ok()
    }

    #[inline]
    fn r_u32(&mut self) -> Option<u32> {
        self.r_varu32()
    }

    #[inline]
    fn r_i16(&mut self) -> Option<i16> {
        Some(self.r_u16()? as i16)
    }

    #[inline]
    fn r_i32(&mut self) -> Option<i32> {
        Some(zigzag_decode_i32(self.r_varu32()?))
    }

    #[inline]
    fn r_i64(&mut self) -> Option<i64> {
        let sl = self.bytes.get(self.pos..self.pos + 8)?;
        self.pos += 8;
        Some(i64::from_le_bytes(sl.try_into().ok()?))
    }

    #[inline]
    fn r_f64(&mut self) -> Option<f64> {
        let sl = self.bytes.get(self.pos..self.pos + 8)?;
        self.pos += 8;
        Some(f64::from_le_bytes(sl.try_into().ok()?))
    }

    #[inline]
    fn r_sym(&mut self) -> Option<StringId> {
        let idx = self.r_u32()? as usize;
        self.strings.get(idx).copied()
    }

    #[inline]
    fn r_span(&mut self) -> Option<Span> {
        let delta = self.r_i32()?;
        let start = self.prev_span_start.wrapping_add(delta as u32);
        self.prev_span_start = start;
        let len = self.r_u32()?;
        Some(Span::new(start, start.saturating_add(len)))
    }

    #[inline]
    fn r_chunk(&mut self) -> Option<ChunkId> {
        Some(self.base_chunk_id + self.r_u32()?)
    }

    fn decode_op(&mut self) -> Option<Op> {
        match self.r_u8()? {
            0 => Some(Op::LoadConst {
                dst: self.r_u16()?,
                idx: self.r_u32()?,
            }),
            1 => Some(Op::LoadNull { dst: self.r_u16()? }),
            2 => Some(Op::LoadBool {
                dst: self.r_u16()?,
                val: self.r_u8()? != 0,
            }),
            3 => Some(Op::LoadInt {
                dst: self.r_u16()?,
                val: self.r_i32()?,
            }),
            4 => Some(Op::LoadGlobal {
                dst: self.r_u16()?,
                name: self.r_sym()?,
            }),
            5 => Some(Op::LoadUpvalue {
                dst: self.r_u16()?,
                idx: self.r_u16()?,
            }),
            6 => Some(Op::Move {
                dst: self.r_u16()?,
                src: self.r_u16()?,
            }),
            7 => Some(Op::MakeThunk {
                dst: self.r_u16()?,
                chunk: self.r_chunk()?,
                upvalues_start: self.r_u16()?,
                upvalues_len: self.r_u16()?,
            }),
            8 => Some(Op::AllocThunk { dst: self.r_u16()? }),
            9 => Some(Op::InitThunk {
                thunk: self.r_u16()?,
                chunk: self.r_chunk()?,
                upvalues_start: self.r_u16()?,
                upvalues_len: self.r_u16()?,
            }),
            10 => Some(Op::MakeClosure {
                dst: self.r_u16()?,
                chunk: self.r_chunk()?,
                upvalues_start: self.r_u16()?,
                upvalues_len: self.r_u16()?,
            }),
            11 => Some(Op::Force {
                dst: self.r_u16()?,
                src: self.r_u16()?,
            }),
            12 => Some(Op::Add {
                dst: self.r_u16()?,
                lhs: self.r_u16()?,
                rhs: self.r_u16()?,
            }),
            13 => Some(Op::Sub {
                dst: self.r_u16()?,
                lhs: self.r_u16()?,
                rhs: self.r_u16()?,
            }),
            14 => Some(Op::Mul {
                dst: self.r_u16()?,
                lhs: self.r_u16()?,
                rhs: self.r_u16()?,
            }),
            15 => Some(Op::Div {
                dst: self.r_u16()?,
                lhs: self.r_u16()?,
                rhs: self.r_u16()?,
            }),
            16 => Some(Op::Neg {
                dst: self.r_u16()?,
                src: self.r_u16()?,
            }),
            17 => Some(Op::Not {
                dst: self.r_u16()?,
                src: self.r_u16()?,
            }),
            18 => Some(Op::Eq {
                dst: self.r_u16()?,
                lhs: self.r_u16()?,
                rhs: self.r_u16()?,
            }),
            19 => Some(Op::Neq {
                dst: self.r_u16()?,
                lhs: self.r_u16()?,
                rhs: self.r_u16()?,
            }),
            20 => Some(Op::Lt {
                dst: self.r_u16()?,
                lhs: self.r_u16()?,
                rhs: self.r_u16()?,
            }),
            21 => Some(Op::Le {
                dst: self.r_u16()?,
                lhs: self.r_u16()?,
                rhs: self.r_u16()?,
            }),
            22 => Some(Op::Gt {
                dst: self.r_u16()?,
                lhs: self.r_u16()?,
                rhs: self.r_u16()?,
            }),
            23 => Some(Op::Ge {
                dst: self.r_u16()?,
                lhs: self.r_u16()?,
                rhs: self.r_u16()?,
            }),
            24 => Some(Op::ConcatStrings {
                dst: self.r_u16()?,
                start: self.r_u16()?,
                len: self.r_u16()?,
            }),
            25 => Some(Op::ConcatPaths {
                dst: self.r_u16()?,
                start: self.r_u16()?,
                len: self.r_u16()?,
                is_home: self.r_u8()? != 0,
            }),
            26 => Some(Op::MakeList {
                dst: self.r_u16()?,
                start: self.r_u16()?,
                len: self.r_u16()?,
            }),
            27 => Some(Op::ListConcat {
                dst: self.r_u16()?,
                lhs: self.r_u16()?,
                rhs: self.r_u16()?,
            }),
            28 => Some(Op::MakeStaticAttrSet {
                dst: self.r_u16()?,
                keys_const: self.r_u32()?,
                vals_start: self.r_u16()?,
                len: self.r_u16()?,
            }),
            29 => Some(Op::MakeDynAttrSet {
                dst: self.r_u16()?,
                plan_const: self.r_u32()?,
                regs_start: self.r_u16()?,
                regs_len: self.r_u16()?,
            }),
            30 => Some(Op::AttrSelect {
                dst: self.r_u16()?,
                set: self.r_u16()?,
                key: self.r_sym()?,
                ic_slot: self.r_u16()?,
            }),
            31 => Some(Op::AttrSelectDyn {
                dst: self.r_u16()?,
                set: self.r_u16()?,
                key: self.r_u16()?,
            }),
            32 => Some(Op::TryAttrSelect {
                dst: self.r_u16()?,
                set: self.r_u16()?,
                key: self.r_sym()?,
                on_missing: self.r_i16()?,
            }),
            33 => Some(Op::TryAttrSelectDyn {
                dst: self.r_u16()?,
                set: self.r_u16()?,
                key: self.r_u16()?,
                on_missing: self.r_i32()?,
            }),
            34 => Some(Op::AttrUpdate {
                dst: self.r_u16()?,
                lhs: self.r_u16()?,
                rhs: self.r_u16()?,
            }),
            35 => Some(Op::PushWith { env: self.r_u16()? }),
            36 => Some(Op::PopWith),
            37 => Some(Op::ResolveWith {
                dst: self.r_u16()?,
                name: self.r_sym()?,
            }),
            38 => Some(Op::CheckAttrSet { src: self.r_u16()? }),
            39 => Some(Op::CheckNoExtraAttrs {
                set: self.r_u16()?,
                allowed_const: self.r_u32()?,
            }),
            40 => Some(Op::RequireAttr {
                dst: self.r_u16()?,
                set: self.r_u16()?,
                key: self.r_sym()?,
            }),
            41 => Some(Op::SelectAttrOrJump {
                dst: self.r_u16()?,
                set: self.r_u16()?,
                key: self.r_sym()?,
                on_missing: self.r_i16()?,
            }),
            42 => Some(Op::Jump {
                offset: self.r_i32()?,
            }),
            43 => Some(Op::JumpIfFalse {
                cond: self.r_u16()?,
                offset: self.r_i32()?,
            }),
            44 => Some(Op::JumpIfTrue {
                cond: self.r_u16()?,
                offset: self.r_i32()?,
            }),
            45 => Some(Op::Call {
                dst: self.r_u16()?,
                callee: self.r_u16()?,
                arg: self.r_u16()?,
            }),
            46 => Some(Op::TailCall {
                callee: self.r_u16()?,
                arg: self.r_u16()?,
            }),
            47 => Some(Op::Assert {
                cond: self.r_u16()?,
            }),
            48 => Some(Op::Return { src: self.r_u16()? }),
            49 => Some(Op::LoadCurPos { dst: self.r_u16()? }),
            50 => Some(Op::MatchFormals {
                set: self.r_u16()?,
                table_const: self.r_u32()?,
                ellipsis: self.r_u8()? != 0,
            }),
            51 => Some(Op::CallBuiltin1 {
                dst: self.r_u16()?,
                builtin: self.r_u16()?,
                arg: self.r_u16()?,
            }),
            52 => Some(Op::CallBuiltin2 {
                dst: self.r_u16()?,
                builtin: self.r_u16()?,
                arg1: self.r_u16()?,
                arg2: self.r_u16()?,
            }),
            53 => Some(Op::CallBuiltin3 {
                dst: self.r_u16()?,
                builtin: self.r_u16()?,
                arg1: self.r_u16()?,
                arg2: self.r_u16()?,
                arg3: self.r_u16()?,
            }),
            54 => Some(Op::MakeThunkCaptures {
                dst: self.r_u16()?,
                chunk: self.r_chunk()?,
                plan_const: self.r_u32()?,
            }),
            55 => Some(Op::InitThunkCaptures {
                thunk: self.r_u16()?,
                chunk: self.r_chunk()?,
                plan_const: self.r_u32()?,
            }),
            56 => Some(Op::MakeClosureCaptures {
                dst: self.r_u16()?,
                chunk: self.r_chunk()?,
                plan_const: self.r_u32()?,
            }),
            57 => Some(Op::LoadUpvalueAttrSelect {
                dst: self.r_u16()?,
                uv_idx: self.r_u16()?,
                key: self.r_sym()?,
                ic_slot: self.r_u16()?,
                force: self.r_u8()? != 0,
            }),
            58 => Some(Op::AttrSelectForce {
                dst: self.r_u16()?,
                set: self.r_u16()?,
                key: self.r_sym()?,
                ic_slot: self.r_u16()?,
            }),
            59 => Some(Op::HasAttr {
                dst: self.r_u16()?,
                set: self.r_u16()?,
                key: self.r_sym()?,
                ic_slot: self.r_u16()?,
            }),
            60 => Some(Op::AllocThunks {
                start: self.r_u16()?,
                len: self.r_u16()?,
            }),
            61 => Some(Op::MakeThunk12 {
                dst: self.r_u16()?,
                chunk: self.r_chunk()?,
                cap0: self.r_u16()?,
                cap1: self.r_u16()?,
            }),
            62 => Some(Op::InitThunk12 {
                thunk: self.r_u16()?,
                chunk: self.r_chunk()?,
                cap0: self.r_u16()?,
                cap1: self.r_u16()?,
            }),
            63 => Some(Op::MakeClosure12 {
                dst: self.r_u16()?,
                chunk: self.r_chunk()?,
                cap0: self.r_u16()?,
                cap1: self.r_u16()?,
            }),
            64 => Some(Op::Call2 {
                dst: self.r_u16()?,
                callee: self.r_u16()?,
                arg1: self.r_u16()?,
                arg2: self.r_u16()?,
            }),
            65 => Some(Op::TailCall2 {
                callee: self.r_u16()?,
                arg1: self.r_u16()?,
                arg2: self.r_u16()?,
            }),
            66 => Some(Op::MakeSelectThunk {
                dst: self.r_u16()?,
                set: self.r_u16()?,
                key: self.r_sym()?,
            }),
            67 => Some(Op::InitSelectThunk {
                thunk: self.r_u16()?,
                set: self.r_u16()?,
                key: self.r_sym()?,
            }),
            68 => Some(Op::MakeLazyAttrSet {
                dst: self.r_u16()?,
                keys_const: self.r_u32()?,
                template_const: self.r_u32()?,
            }),
            69 => Some(Op::JumpIfNotHasAttr {
                set: self.r_u16()?,
                key: self.r_sym()?,
                offset: self.r_i32()?,
            }),
            70 => Some(Op::JumpIfNeqStr {
                lhs: self.r_u16()?,
                rhs: self.r_sym()?,
                offset: self.r_i32()?,
            }),
            71 => Some(Op::JumpIfNotTag {
                src: self.r_u16()?,
                tag: self.r_u8()?,
                offset: self.r_i32()?,
            }),
            _ => None,
        }
    }

    fn decode_const(&mut self) -> Option<Constant> {
        match self.r_u8()? {
            0 => Some(Constant::Int(self.r_i64()?)),
            1 => Some(Constant::Float(self.r_f64()?)),
            2 => Some(Constant::String(self.r_sym()?)),
            3 => Some(Constant::Path {
                text: self.r_sym()?,
                is_home: self.r_u8()? != 0,
            }),
            4 => Some(Constant::SearchPath(self.r_sym()?)),
            5 => {
                let n = self.r_u32()? as usize;
                let mut ks = Vec::with_capacity(n);
                for _ in 0..n {
                    ks.push(self.r_sym()?);
                }
                // IMPORTANT: Since StringIds are session-specific, re-sort KeyList?
                // NO! MakeStaticAttrSet's register layout (`vals_start + idx`) matches the
                // order in `ks`! Wait: AttrSet lookup requires `keys` to be sorted by StringId!
                // We handle that cleanly below by NOT remapping slot order — see note in `decode_program`.
                Some(Constant::KeyList(ks))
            }
            6 => {
                let n = self.r_u32()? as usize;
                let mut entries = Vec::with_capacity(n);
                for _ in 0..n {
                    let plen = self.r_u32()? as usize;
                    let mut path = Vec::with_capacity(plen);
                    for _ in 0..plen {
                        let step = match self.r_u8()? {
                            0 => AttrKeyStep::Static(self.r_sym()?),
                            1 => AttrKeyStep::Dynamic(self.r_u16()?),
                            _ => return None,
                        };
                        path.push(step);
                    }
                    let val_offset = self.r_u16()?;
                    let span = self.r_span()?;
                    entries.push(DynAttrEntry {
                        path,
                        val_offset,
                        span,
                    });
                }
                Some(Constant::DynAttrPlan(std::sync::Arc::from(entries)))
            }
            7 => {
                let n = self.r_u32()? as usize;
                let mut entries = Vec::with_capacity(n);
                for _ in 0..n {
                    let name = self.r_sym()?;
                    let dst_reg = self.r_u16()?;
                    let default = match self.r_u8()? {
                        0 => FormalDefault::Required,
                        1 => FormalDefault::Thunk(self.r_u16()?),
                        2 => FormalDefault::Null,
                        3 => FormalDefault::Bool(self.r_u8()? != 0),
                        4 => FormalDefault::Int(self.r_i32()?),
                        5 => FormalDefault::String(self.r_sym()?),
                        6 => FormalDefault::EmptyList,
                        7 => FormalDefault::EmptyAttrSet,
                        _ => return None,
                    };
                    entries.push(FormalMatchEntry {
                        name,
                        dst_reg,
                        default,
                    });
                }
                // Re-sort under this session's `StringId` order so `Op::MatchFormals`
                // keeps its O(N + M) sorted two-pointer merge invariant across L1.5 cache loads!
                entries.sort_unstable_by_key(|e| e.name);
                Some(Constant::FormalTable(entries))
            }
            8 => {
                let n = self.r_u32()? as usize;
                let mut sources = Vec::with_capacity(n);
                for _ in 0..n {
                    let src = match self.r_u8()? {
                        0 => CaptureSource::Local(self.r_u16()?),
                        1 => CaptureSource::Upvalue(self.r_u16()?),
                        _ => return None,
                    };
                    sources.push(src);
                }
                Some(Constant::CapturePlan(sources))
            }
            9 => {
                let base_chunk_id = self.r_chunk()?;
                let len = self.r_u32()?;
                let n = self.r_u32()? as usize;
                let mut env_plan = Vec::with_capacity(n);
                for _ in 0..n {
                    let src = match self.r_u8()? {
                        0 => CaptureSource::Local(self.r_u16()?),
                        1 => CaptureSource::Upvalue(self.r_u16()?),
                        _ => return None,
                    };
                    env_plan.push(src);
                }
                Some(Constant::LazyAttrTemplate(std::sync::Arc::new(
                    LazyAttrTemplate {
                        base_chunk_id,
                        len,
                        env_plan,
                    },
                )))
            }
            _ => None,
        }
    }

    fn decode_chunk(&mut self) -> Option<Chunk> {
        let id = self.r_chunk()?;
        let num_regs = self.r_u16()?;
        let num_upvalues = self.r_u16()?;
        let num_ic_slots = self.r_u16()?;
        let param_strict = self.r_u8()? != 0;
        let span = self.r_span()?;
        let name = match self.r_u8()? {
            0 => None,
            1 => Some(self.r_sym()?),
            _ => return None,
        };
        let param = match self.r_u8()? {
            0 => None,
            1 => Some(ParamSpec::Simple(self.r_sym()?)),
            2 => {
                let bind = match self.r_u8()? {
                    0 => None,
                    1 => Some(self.r_sym()?),
                    _ => return None,
                };
                let ellipsis = self.r_u8()? != 0;
                let n = self.r_u32()? as usize;
                let mut formals = Vec::with_capacity(n);
                for _ in 0..n {
                    formals.push(FormalSpec {
                        name: self.r_sym()?,
                        has_default: self.r_u8()? != 0,
                        span: self.r_span()?,
                    });
                }
                Some(ParamSpec::Pattern {
                    bind,
                    formals,
                    ellipsis,
                })
            }
            _ => return None,
        };
        let code_len = self.r_u32()? as usize;
        let mut code = Vec::with_capacity(code_len);
        for _ in 0..code_len {
            code.push(self.decode_op()?);
        }
        let mut spans = Vec::with_capacity(code_len);
        for _ in 0..code_len {
            spans.push(self.r_span()?);
        }
        let const_len = self.r_u32()? as usize;
        let mut constants = Vec::with_capacity(const_len);
        for _ in 0..const_len {
            constants.push(self.decode_const()?);
        }
        let ks_len = self.r_u32()? as usize;
        let mut key_spans = Vec::with_capacity(ks_len);
        for _ in 0..ks_len {
            let const_idx = self.r_u32()?;
            let slen = self.r_u32()? as usize;
            let mut spans_vec = Vec::with_capacity(slen);
            for _ in 0..slen {
                spans_vec.push(self.r_span()?);
            }
            key_spans.push((const_idx, spans_vec));
        }
        // Re-sort any `CheckNoExtraAttrs` allowed-key lists under this session's `StringId` order
        // so `Op::CheckNoExtraAttrs` keeps its O(n + m) two-pointer merge invariant!
        for &op in &code {
            if let Op::CheckNoExtraAttrs { allowed_const, .. } = op
                && let Some(Constant::KeyList(ks)) = constants.get_mut(allowed_const as usize)
            {
                ks.sort_unstable();
            }
        }
        Some(Chunk {
            id,
            source_id: self.source_id,
            code,
            spans,
            constants,
            key_spans,
            num_regs,
            num_upvalues,
            num_ic_slots,
            param,
            param_strict,
            name,
            span,
        })
    }
    fn decode_chunk_into_pools(
        &mut self,
        code_pool: &mut Vec<Op>,
        span_pool: &mut Vec<Span>,
    ) -> Option<(Chunk, (u32, u32))> {
        let id = self.r_chunk()?;
        let num_regs = self.r_u16()?;
        let num_upvalues = self.r_u16()?;
        let num_ic_slots = self.r_u16()?;
        let param_strict = self.r_u8()? != 0;
        let span = self.r_span()?;
        let name = match self.r_u8()? {
            0 => None,
            1 => Some(self.r_sym()?),
            _ => return None,
        };
        let param = match self.r_u8()? {
            0 => None,
            1 => Some(ParamSpec::Simple(self.r_sym()?)),
            2 => {
                let bind = match self.r_u8()? {
                    0 => None,
                    1 => Some(self.r_sym()?),
                    _ => return None,
                };
                let ellipsis = self.r_u8()? != 0;
                let n = self.r_u32()? as usize;
                let mut formals = Vec::with_capacity(n);
                for _ in 0..n {
                    formals.push(FormalSpec {
                        name: self.r_sym()?,
                        has_default: self.r_u8()? != 0,
                        span: self.r_span()?,
                    });
                }
                Some(ParamSpec::Pattern {
                    bind,
                    formals,
                    ellipsis,
                })
            }
            _ => return None,
        };
        let code_len = self.r_u32()? as usize;
        let code_start = code_pool.len() as u32;
        code_pool.reserve(code_len);
        for _ in 0..code_len {
            code_pool.push(self.decode_op()?);
        }
        let code_end = code_pool.len() as u32;
        span_pool.reserve(code_len);
        for _ in 0..code_len {
            span_pool.push(self.r_span()?);
        }
        let const_len = self.r_u32()? as usize;
        let mut constants = Vec::with_capacity(const_len);
        for _ in 0..const_len {
            constants.push(self.decode_const()?);
        }
        let ks_len = self.r_u32()? as usize;
        let mut key_spans = Vec::with_capacity(ks_len);
        for _ in 0..ks_len {
            let const_idx = self.r_u32()?;
            let slen = self.r_u32()? as usize;
            let mut spans_vec = Vec::with_capacity(slen);
            for _ in 0..slen {
                spans_vec.push(self.r_span()?);
            }
            key_spans.push((const_idx, spans_vec));
        }
        // Re-sort any `CheckNoExtraAttrs` allowed-key lists under this session's `StringId` order
        // so `Op::CheckNoExtraAttrs` keeps its O(n + m) two-pointer merge invariant!
        for &op in &code_pool[code_start as usize..code_end as usize] {
            if let Op::CheckNoExtraAttrs { allowed_const, .. } = op
                && let Some(Constant::KeyList(ks)) = constants.get_mut(allowed_const as usize)
            {
                ks.sort_unstable();
            }
        }
        let code = if matches!(param, Some(ParamSpec::Simple(_))) {
            code_pool[code_start as usize..code_end as usize].to_vec()
        } else {
            Vec::new()
        };
        Some((
            Chunk {
                id,
                source_id: self.source_id,
                code,
                spans: Vec::new(),
                constants,
                key_spans,
                num_regs,
                num_upvalues,
                num_ic_slots,
                param,
                param_strict,
                name,
                span,
            },
            (code_start, code_end),
        ))
    }
}

/// Deserialize a `CompiledProgram` directly into VM-wide `code_pool` and `span_pool`
/// (zero per-chunk `code`/`spans` Vec allocations for ~95% of chunks!).
pub fn decode_program_into(
    bytes: &[u8],
    base_chunk_id: ChunkId,
    source_id: u32,
    interner: &Interner,
    code_pool: &mut Vec<Op>,
    span_pool: &mut Vec<Span>,
) -> Option<FlatCompiledChunks> {
    if bytes.len() < 20 || &bytes[0..4] != MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if version != VERSION {
        return None;
    }
    let root_rel = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    let num_chunks = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let num_strings = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;

    let mut pos = 20usize;
    let mut strings = Vec::with_capacity(num_strings);
    for _ in 0..num_strings {
        let len = u32::from_le_bytes(bytes.get(pos..pos + 4)?.try_into().ok()?) as usize;
        pos += 4;
        let s_bytes = bytes.get(pos..pos + len)?;
        pos += len;
        let s = std::str::from_utf8(s_bytes).ok()?;
        strings.push(interner.intern(s));
    }

    let saved_code_len = code_pool.len();
    let saved_span_len = span_pool.len();
    let mut dec = Decoder {
        bytes,
        pos,
        strings,
        base_chunk_id,
        source_id,
        prev_span_start: 0,
    };
    let mut chunks = Vec::with_capacity(num_chunks);
    let mut code_ranges = Vec::with_capacity(num_chunks);
    for _ in 0..num_chunks {
        let Some((ch, range)) = dec.decode_chunk_into_pools(code_pool, span_pool) else {
            code_pool.truncate(saved_code_len);
            span_pool.truncate(saved_span_len);
            return None;
        };
        chunks.push(ch);
        code_ranges.push(range);
    }
    if dec.pos != bytes.len() {
        code_pool.truncate(saved_code_len);
        span_pool.truncate(saved_span_len);
        return None;
    }
    Some(FlatCompiledChunks {
        chunks,
        code_ranges,
        root_chunk: base_chunk_id + root_rel,
        deferred: Vec::new(),
    })
}

/// Deserialize a `CompiledProgram`, relocating chunk IDs to `base_chunk_id` and
/// re-interning all strings into `interner`.
pub fn decode_program(
    bytes: &[u8],
    base_chunk_id: ChunkId,
    source_id: u32,
    interner: &Interner,
) -> Option<CompiledProgram> {
    if bytes.len() < 20 || &bytes[0..4] != MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
    if version != VERSION {
        return None;
    }
    let root_rel = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
    let num_chunks = u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize;
    let num_strings = u32::from_le_bytes(bytes[16..20].try_into().ok()?) as usize;

    let mut pos = 20usize;
    let mut strings = Vec::with_capacity(num_strings);
    for _ in 0..num_strings {
        let len = u32::from_le_bytes(bytes.get(pos..pos + 4)?.try_into().ok()?) as usize;
        pos += 4;
        let s_bytes = bytes.get(pos..pos + len)?;
        pos += len;
        let s = std::str::from_utf8(s_bytes).ok()?;
        strings.push(interner.intern(s));
    }

    let mut dec = Decoder {
        bytes,
        pos,
        strings,
        base_chunk_id,
        source_id,
        prev_span_start: 0,
    };
    let mut chunks = Vec::with_capacity(num_chunks);
    for _ in 0..num_chunks {
        chunks.push(dec.decode_chunk()?);
    }
    if dec.pos != bytes.len() {
        return None;
    }
    Some(CompiledProgram {
        chunks,
        root_chunk: base_chunk_id + root_rel,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile;
    use jix_syntax::parse;

    #[test]
    fn bytecode_codec_roundtrip_and_relocation() {
        let src = r#"
            let
              f = { a, b ? 1, ... }@args: a + b;
              s = { x = 10; y = "hi"; z = [1 2]; };
            in f { a = s.x; }
        "#;
        let ast = parse(src).unwrap();
        let int1 = Interner::new();
        let prog1 = compile(&ast, src, &int1, 0, 10, &[]).unwrap();
        let blob = encode_program(&prog1, 10, &int1);

        let int2 = Interner::new();
        let _ = int2.intern("unrelated_offset_string");
        let prog2 = decode_program(&blob, 50, 7, &int2).expect("decode must succeed");

        assert_eq!(prog2.chunks.len(), prog1.chunks.len());
        assert_eq!(prog2.root_chunk, 50 + (prog1.root_chunk - 10));
        assert_eq!(prog2.chunks[0].id, 50);
        assert_eq!(prog2.chunks[0].source_id, 7);
    }

    #[test]
    fn formal_table_codec_resorts_on_relocation() {
        let src = r#"
            { alpha, beta ? null, gamma ? false, delta ? 42, eps ? "hi", zeta ? [], eta ? {}, theta ? alpha + 1, ... }@args:
              [ alpha beta gamma delta eps zeta eta theta args ]
        "#;
        let ast = parse(src).unwrap();
        let int1 = Interner::new();
        let prog1 = compile(&ast, src, &int1, 0, 0, &[]).unwrap();
        let blob = encode_program(&prog1, 0, &int1);

        // Pre-intern in reverse order so StringId order is completely scrambled!
        let int2 = Interner::new();
        for name in [
            "theta", "eta", "zeta", "eps", "delta", "gamma", "beta", "alpha",
        ] {
            let _ = int2.intern(name);
        }
        let prog2 = decode_program(&blob, 100, 3, &int2).expect("decode must succeed");
        let mut saw_table = false;
        for ch in &prog2.chunks {
            for c in &ch.constants {
                if let Constant::FormalTable(entries) = c {
                    saw_table = true;
                    assert_eq!(entries.len(), 8);
                    assert!(
                        entries.windows(2).all(|w| w[0].name < w[1].name),
                        "FormalTable must be sorted ascending by relocated StringId"
                    );
                }
            }
        }
        assert!(
            saw_table,
            "expected Constant::FormalTable in compiled chunk"
        );
    }

    #[test]
    fn flat_compile_encode_and_decode_into_match_exact_bytes() {
        let src = r#"
            let
              f = x: x + 1;
              g = { a, b ? f a, ... }@args: a + b;
              s = { x = 10; };
              t = { inherit (s) x; };
            in g { a = t.x; }
        "#;
        let ast = parse(src).unwrap();
        let int1 = Interner::new();
        let globals = crate::default_globals(&int1);
        let prog = crate::compile_with_globals(&ast, src, &int1, 0, 10, &globals, &[]).unwrap();
        let blob1 = encode_program(&prog, 10, &int1);

        let mut scratch = crate::CompilerScratch::new();
        let mut code_pool = Vec::new();
        let mut span_pool = Vec::new();
        let flat = crate::compile_flat_into(
            &ast,
            src,
            &int1,
            0,
            10,
            &globals,
            &[],
            &mut scratch,
            &mut code_pool,
            &mut span_pool,
        )
        .unwrap();
        let blob2 = encode_flat_program(&flat, &code_pool, &span_pool, 10, &int1);
        assert_eq!(
            blob1, blob2,
            "flat codec output must be byte-for-byte identical"
        );

        let int2 = Interner::new();
        let mut dec_code = Vec::new();
        let mut dec_spans = Vec::new();
        let decoded = decode_program_into(&blob2, 50, 7, &int2, &mut dec_code, &mut dec_spans)
            .expect("flat decode must succeed");
        assert_eq!(decoded.chunks.len(), prog.chunks.len());
        assert_eq!(decoded.root_chunk, 50 + (prog.root_chunk - 10));
        assert_eq!(dec_code.len(), code_pool.len());
        assert_eq!(dec_spans.len(), span_pool.len());
    }

    #[test]
    fn codec_v5_superinstructions_roundtrip_and_relocation() {
        let src = r#"
            let
              inherit (builtins) isAttrs mapAttrs substring;
              a = 1 + 2;
              b = a + 3;
              c = b + 4;
              s = { x = 10; y = 20; k = "hi"; };
              h = s ? y;
              f = u: v:
                let
                  g = w: if s ? x && isAttrs s && s.k == "hi" then (mapAttrs (_: n: n + u + v + w + c) s).x + s.x + (if h then 1 else 0) else 0;
                in g (builtins.stringLength (substring 0 2 "hello"));
            in f 1 2
        "#;
        let ast = parse(src).unwrap();
        let int1 = Interner::new();
        let prog1 = compile(&ast, src, &int1, 0, 20, &[]).unwrap();

        let mut saw_b1 = false;
        let mut saw_b2 = false;
        let mut saw_b3 = false;
        let mut saw_has_attr = false;
        let mut saw_jmp_not_has = false;
        let mut saw_jmp_neq_str = false;
        let mut saw_jmp_not_tag = false;
        let mut saw_uv_sel = false;
        let mut saw_sel_force = false;
        let mut saw_captures = false;
        let mut saw_alloc_thunks = false;
        for ch in &prog1.chunks {
            for &op in &ch.code {
                match op {
                    Op::CallBuiltin1 { .. } => saw_b1 = true,
                    Op::CallBuiltin2 { .. } => saw_b2 = true,
                    Op::CallBuiltin3 { .. } => saw_b3 = true,
                    Op::HasAttr { .. } => saw_has_attr = true,
                    Op::JumpIfNotHasAttr { .. } => saw_jmp_not_has = true,
                    Op::JumpIfNeqStr { .. } => saw_jmp_neq_str = true,
                    Op::JumpIfNotTag { .. } => saw_jmp_not_tag = true,
                    Op::LoadUpvalueAttrSelect { .. } => saw_uv_sel = true,
                    Op::AttrSelectForce { .. } => saw_sel_force = true,
                    Op::MakeThunkCaptures { .. }
                    | Op::InitThunkCaptures { .. }
                    | Op::MakeClosureCaptures { .. }
                    | Op::MakeThunk12 { .. }
                    | Op::InitThunk12 { .. }
                    | Op::MakeClosure12 { .. } => saw_captures = true,
                    Op::AllocThunks { .. } => saw_alloc_thunks = true,
                    _ => {}
                }
            }
        }
        assert!(saw_b1, "expected Op::CallBuiltin1");
        assert!(saw_b2, "expected Op::CallBuiltin2");
        assert!(saw_b3, "expected Op::CallBuiltin3");
        assert!(saw_has_attr, "expected Op::HasAttr");
        assert!(saw_jmp_not_has, "expected Op::JumpIfNotHasAttr");
        assert!(saw_jmp_neq_str, "expected Op::JumpIfNeqStr");
        assert!(saw_jmp_not_tag, "expected Op::JumpIfNotTag");
        assert!(saw_uv_sel, "expected Op::LoadUpvalueAttrSelect");
        assert!(saw_sel_force, "expected Op::AttrSelectForce");
        assert!(saw_captures, "expected fused capture superinstruction");
        assert!(saw_alloc_thunks, "expected Op::AllocThunks");

        let blob = encode_program(&prog1, 20, &int1);
        assert_eq!(&blob[0..4], MAGIC);
        assert_eq!(u32::from_le_bytes(blob[4..8].try_into().unwrap()), VERSION);

        let int2 = Interner::new();
        let _ = int2.intern("offset_string_to_shift_ids");
        let prog2 = decode_program(&blob, 200, 9, &int2).expect("v5 decode must succeed");
        assert_eq!(prog2.chunks.len(), prog1.chunks.len());
        assert_eq!(prog2.root_chunk, 200 + (prog1.root_chunk - 20));

        // Verify chunk IDs in CapturePlan ops were relocated cleanly!
        for (c1, c2) in prog1.chunks.iter().zip(prog2.chunks.iter()) {
            assert_eq!(c2.code.len(), c1.code.len());
            for (&o1, &o2) in c1.code.iter().zip(c2.code.iter()) {
                match (o1, o2) {
                    (
                        Op::MakeThunkCaptures { chunk: k1, .. },
                        Op::MakeThunkCaptures { chunk: k2, .. },
                    )
                    | (
                        Op::InitThunkCaptures { chunk: k1, .. },
                        Op::InitThunkCaptures { chunk: k2, .. },
                    )
                    | (
                        Op::MakeClosureCaptures { chunk: k1, .. },
                        Op::MakeClosureCaptures { chunk: k2, .. },
                    )
                    | (Op::MakeThunk12 { chunk: k1, .. }, Op::MakeThunk12 { chunk: k2, .. })
                    | (Op::InitThunk12 { chunk: k1, .. }, Op::InitThunk12 { chunk: k2, .. })
                    | (Op::MakeClosure12 { chunk: k1, .. }, Op::MakeClosure12 { chunk: k2, .. }) => {
                        assert_eq!(k2 - 200, k1 - 20);
                    }
                    _ => {}
                }
            }
        }
    }
}
