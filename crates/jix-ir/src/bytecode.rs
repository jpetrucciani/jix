use jix_arena::StringId;
use jix_syntax::Span;

pub type Reg = u16;
pub type ChunkId = u32;

/// Formal parameter metadata preserved on lambda chunks (used by `builtins.functionArgs`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormalSpec {
    pub name: StringId,
    pub has_default: bool,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParamSpec {
    Simple(StringId),
    Pattern {
        bind: Option<StringId>,
        formals: Vec<FormalSpec>,
        ellipsis: bool,
    },
}

/// Segment of an attribute path in a dynamic/nested attrset construction plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttrKeyStep {
    Static(StringId),
    /// Index into the register window passed to `MakeDynAttrSet`.
    Dynamic(u16),
}

/// One entry in a `MakeDynAttrSet` construction plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DynAttrEntry {
    pub path: Vec<AttrKeyStep>,
    /// Index of the value register in the register window passed to `MakeDynAttrSet`.
    pub val_offset: u16,
    pub span: Span,
}

/// Default-value strategy for one entry in `Constant::FormalTable` (`Op::MatchFormals`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormalDefault {
    /// Required argument (no `? default`); missing triggers a missing-argument error.
    Required,
    /// Optional argument whose default needs a lazy thunk initialized after matching;
    /// the given register receives `true` when omitted (and a placeholder thunk is
    /// placed in `dst_reg`), or `false` when supplied by the caller.
    Thunk(Reg),
    /// Pure constant default `null` (unshadowed).
    Null,
    /// Pure constant default `true`/`false` (unshadowed).
    Bool(bool),
    /// Pure constant default inline `i32`.
    Int(i32),
    /// Pure constant default plain string.
    String(StringId),
    /// Pure constant default empty list `[]`.
    EmptyList,
    /// Pure constant default empty attrset `{}`.
    EmptyAttrSet,
}

/// One formal parameter entry in `Constant::FormalTable`, sorted ascending by `name`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormalMatchEntry {
    pub name: StringId,
    pub dst_reg: Reg,
    pub default: FormalDefault,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Constant {
    Int(i64),
    Float(f64),
    String(StringId),
    Path { text: StringId, is_home: bool },
    SearchPath(StringId),
    KeyList(Vec<StringId>),
    DynAttrPlan(Vec<DynAttrEntry>),
    FormalTable(Vec<FormalMatchEntry>),
}

/// Register-based bytecode instruction set (Phase 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    // Constants, locals, upvalues, globals
    LoadConst {
        dst: Reg,
        idx: u32,
    },
    LoadNull {
        dst: Reg,
    },
    LoadBool {
        dst: Reg,
        val: bool,
    },
    LoadInt {
        dst: Reg,
        val: i32,
    },
    LoadGlobal {
        dst: Reg,
        name: StringId,
    },
    LoadUpvalue {
        dst: Reg,
        idx: u16,
    },
    LoadCurPos {
        dst: Reg,
    },
    Move {
        dst: Reg,
        src: Reg,
    },

    // Thunks & Closures
    MakeThunk {
        dst: Reg,
        chunk: ChunkId,
        upvalues_start: Reg,
        upvalues_len: u16,
    },
    AllocThunk {
        dst: Reg,
    },
    InitThunk {
        thunk: Reg,
        chunk: ChunkId,
        upvalues_start: Reg,
        upvalues_len: u16,
    },
    MakeClosure {
        dst: Reg,
        chunk: ChunkId,
        upvalues_start: Reg,
        upvalues_len: u16,
    },
    Force {
        dst: Reg,
        src: Reg,
    },

    // Arithmetic & logic (strict)
    Add {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
    },
    Sub {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
    },
    Mul {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
    },
    Div {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
    },
    Neg {
        dst: Reg,
        src: Reg,
    },
    Not {
        dst: Reg,
        src: Reg,
    },
    Eq {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
    },
    Neq {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
    },
    Lt {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
    },
    Le {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
    },
    Gt {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
    },
    Ge {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
    },

    // Strings & paths
    ConcatStrings {
        dst: Reg,
        start: Reg,
        len: u16,
    },
    ConcatPaths {
        dst: Reg,
        start: Reg,
        len: u16,
        is_home: bool,
    },

    // Lists
    MakeList {
        dst: Reg,
        start: Reg,
        len: u16,
    },
    ListConcat {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
    },

    // AttrSets
    MakeStaticAttrSet {
        dst: Reg,
        keys_const: u32,
        vals_start: Reg,
        len: u16,
    },
    MakeDynAttrSet {
        dst: Reg,
        plan_const: u32,
        regs_start: Reg,
        regs_len: u16,
    },
    AttrSelect {
        dst: Reg,
        set: Reg,
        key: StringId,
        ic_slot: u16,
    },
    AttrSelectDyn {
        dst: Reg,
        set: Reg,
        key: Reg,
    },
    /// Force `set`; if it is an AttrSet containing `key`, store value in `dst`
    /// and continue; otherwise jump by `on_missing` relative to next pc.
    TryAttrSelect {
        dst: Reg,
        set: Reg,
        key: StringId,
        on_missing: i32,
    },
    TryAttrSelectDyn {
        dst: Reg,
        set: Reg,
        key: Reg,
        on_missing: i32,
    },
    AttrUpdate {
        dst: Reg,
        lhs: Reg,
        rhs: Reg,
    },

    // Dynamic `with` scope
    PushWith {
        env: Reg,
    },
    PopWith,
    ResolveWith {
        dst: Reg,
        name: StringId,
    },

    // Pattern lambda argument validation
    CheckAttrSet {
        src: Reg,
    },
    CheckNoExtraAttrs {
        set: Reg,
        allowed_const: u32,
    },
    RequireAttr {
        dst: Reg,
        set: Reg,
        key: StringId,
    },
    SelectAttrOrJump {
        dst: Reg,
        set: Reg,
        key: StringId,
        on_missing: i32,
    },
    /// Superinstruction for pattern lambdas (`{ a, b ? ..., ... }:`):
    /// forces `set`, verifies it is an AttrSet, checks unexpected extra keys
    /// (unless `ellipsis`), verifies required formals, populates all matched
    /// registers + pure-literal defaults, and allocates placeholder thunks for
    /// omitted non-trivial defaults in one cache-linear merge scan.
    MatchFormals {
        set: Reg,
        table_const: u32,
        ellipsis: bool,
    },

    // Control flow & calls
    Jump {
        offset: i32,
    },
    JumpIfFalse {
        cond: Reg,
        offset: i32,
    },
    JumpIfTrue {
        cond: Reg,
        offset: i32,
    },
    Call {
        dst: Reg,
        callee: Reg,
        arg: Reg,
    },
    TailCall {
        callee: Reg,
        arg: Reg,
    },
    Assert {
        cond: Reg,
    },
    Return {
        src: Reg,
    },
}

/// A compiled bytecode unit (top-level expression, lambda body, or thunk body).
#[derive(Clone, Debug)]
pub struct Chunk {
    pub id: ChunkId,
    pub source_id: u32,
    pub code: Vec<Op>,
    pub spans: Vec<Span>,
    pub constants: Vec<Constant>,
    /// Optional per-`keys_const` source spans for `builtins.unsafeGetAttrPos` (never touched on hot paths).
    pub key_spans: Vec<(u32, Vec<Span>)>,
    pub num_regs: u16,
    pub num_upvalues: u16,
    pub num_ic_slots: u16,
    pub param: Option<ParamSpec>,
    pub param_strict: bool,
    pub name: Option<StringId>,
    pub span: Span,
}

impl Chunk {
    pub fn new(id: ChunkId, source_id: u32, span: Span) -> Self {
        Self {
            id,
            source_id,
            code: Vec::new(),
            spans: Vec::new(),
            constants: Vec::new(),
            key_spans: Vec::new(),
            num_regs: 0,
            num_upvalues: 0,
            num_ic_slots: 0,
            param: None,
            param_strict: false,
            name: None,
            span,
        }
    }

    pub fn emit(&mut self, op: Op, span: Span) -> usize {
        let idx = self.code.len();
        self.code.push(op);
        self.spans.push(span);
        idx
    }

    pub fn add_const(&mut self, c: Constant) -> u32 {
        let idx = self.constants.len() as u32;
        self.constants.push(c);
        idx
    }

    pub fn patch_jump(&mut self, op_idx: usize, target_pc: usize) {
        let offset = (target_pc as i32) - (op_idx as i32 + 1);
        match &mut self.code[op_idx] {
            Op::Jump { offset: o }
            | Op::JumpIfFalse { offset: o, .. }
            | Op::JumpIfTrue { offset: o, .. }
            | Op::TryAttrSelect { on_missing: o, .. }
            | Op::TryAttrSelectDyn { on_missing: o, .. }
            | Op::SelectAttrOrJump { on_missing: o, .. } => *o = offset,
            other => panic!("attempted to patch non-jump instruction: {other:?}"),
        }
    }
}

/// Compiled bytecode program consisting of chunks with an entry `root_chunk`.
#[derive(Clone, Debug)]
pub struct CompiledProgram {
    pub chunks: Vec<Chunk>,
    pub root_chunk: ChunkId,
}

/// Flat-pool compilation result whose ops and spans were written directly into
/// caller-owned contiguous `code_pool` and `span_pool` buffers (avoiding per-chunk
/// `Vec<Op>` / `Vec<Span>` heap allocations for ~95% of chunks).
#[derive(Clone, Debug)]
pub struct FlatCompiledChunks {
    pub chunks: Vec<Chunk>,
    pub code_ranges: Vec<(u32, u32)>,
    pub root_chunk: ChunkId,
}
