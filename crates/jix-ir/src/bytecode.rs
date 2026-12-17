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

/// Upvalue source in `Constant::CapturePlan` for fused thunk/closure allocation superinstructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureSource {
    Local(Reg),
    Upvalue(u16),
}

/// Shared template for `Op::MakeLazyAttrSet`: maps key `i` in the paired `Constant::KeyList`
/// to deferred `ChunkId = base_chunk_id + i` using a single shared `env_plan` capture slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LazyAttrTemplate {
    pub base_chunk_id: ChunkId,
    pub len: u32,
    pub env_plan: Vec<CaptureSource>,
}

/// Compile-time metadata for direct Nix builtin dispatch (`CallBuiltin1`/`CallBuiltin2`/`CallBuiltin3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectBuiltinSpec {
    /// Matches `jix_vm::BuiltinId as u16`.
    pub id: u16,
    /// Exact builtin arity (1, 2, or 3).
    pub arity: u8,
    /// Bitmask of arguments safe to compile strictly before builtin invocation:
    /// - bit 0: arg 0 is unconditionally forced first by the builtin
    /// - bit 1: arg 1 is unconditionally forced first (when bit 0 is 0)
    pub strict_mask: u8,
}

/// Complete table of Nix builtins eligible for direct `CallBuiltin1/2/3` superinstruction dispatch.
/// IDs match `jix_vm::BuiltinId as u16` (verified by unit tests in `jix-vm`).
pub const DIRECT_BUILTINS: &[(&str, DirectBuiltinSpec)] = &[
    // Type predicates (arity 1, strict arg 0)
    (
        "isNull",
        DirectBuiltinSpec {
            id: 0,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "isBool",
        DirectBuiltinSpec {
            id: 1,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "isInt",
        DirectBuiltinSpec {
            id: 2,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "isFloat",
        DirectBuiltinSpec {
            id: 3,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "isString",
        DirectBuiltinSpec {
            id: 4,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "isPath",
        DirectBuiltinSpec {
            id: 5,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "isList",
        DirectBuiltinSpec {
            id: 6,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "isAttrs",
        DirectBuiltinSpec {
            id: 7,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "isFunction",
        DirectBuiltinSpec {
            id: 8,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "typeOf",
        DirectBuiltinSpec {
            id: 9,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    // Arithmetic & bitwise
    (
        "add",
        DirectBuiltinSpec {
            id: 10,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "sub",
        DirectBuiltinSpec {
            id: 11,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "mul",
        DirectBuiltinSpec {
            id: 12,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "div",
        DirectBuiltinSpec {
            id: 13,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "lessThan",
        DirectBuiltinSpec {
            id: 14,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "floor",
        DirectBuiltinSpec {
            id: 15,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "ceil",
        DirectBuiltinSpec {
            id: 16,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "bitAnd",
        DirectBuiltinSpec {
            id: 17,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "bitOr",
        DirectBuiltinSpec {
            id: 18,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "bitXor",
        DirectBuiltinSpec {
            id: 19,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    // Control & errors
    (
        "throw",
        DirectBuiltinSpec {
            id: 20,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "abort",
        DirectBuiltinSpec {
            id: 21,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "tryEval",
        DirectBuiltinSpec {
            id: 22,
            arity: 1,
            strict_mask: 0b000,
        },
    ),
    (
        "seq",
        DirectBuiltinSpec {
            id: 23,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "deepSeq",
        DirectBuiltinSpec {
            id: 24,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "trace",
        DirectBuiltinSpec {
            id: 25,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "genericClosure",
        DirectBuiltinSpec {
            id: 26,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "addErrorContext",
        DirectBuiltinSpec {
            id: 27,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "warn",
        DirectBuiltinSpec {
            id: 28,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "traceVerbose",
        DirectBuiltinSpec {
            id: 29,
            arity: 2,
            strict_mask: 0b010,
        },
    ),
    (
        "break",
        DirectBuiltinSpec {
            id: 110,
            arity: 1,
            strict_mask: 0b000,
        },
    ),
    (
        "unsafeGetAttrPos",
        DirectBuiltinSpec {
            id: 111,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    // Lists
    (
        "head",
        DirectBuiltinSpec {
            id: 30,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "tail",
        DirectBuiltinSpec {
            id: 31,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "length",
        DirectBuiltinSpec {
            id: 32,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "elem",
        DirectBuiltinSpec {
            id: 33,
            arity: 2,
            strict_mask: 0b010,
        },
    ),
    (
        "elemAt",
        DirectBuiltinSpec {
            id: 34,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "filter",
        DirectBuiltinSpec {
            id: 35,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "map",
        DirectBuiltinSpec {
            id: 36,
            arity: 2,
            strict_mask: 0b010,
        },
    ),
    (
        "concatMap",
        DirectBuiltinSpec {
            id: 37,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "concatLists",
        DirectBuiltinSpec {
            id: 38,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "genList",
        DirectBuiltinSpec {
            id: 39,
            arity: 2,
            strict_mask: 0b010,
        },
    ),
    (
        "foldl'",
        DirectBuiltinSpec {
            id: 40,
            arity: 3,
            strict_mask: 0b001,
        },
    ),
    (
        "sort",
        DirectBuiltinSpec {
            id: 41,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "partition",
        DirectBuiltinSpec {
            id: 42,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "groupBy",
        DirectBuiltinSpec {
            id: 43,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "all",
        DirectBuiltinSpec {
            id: 44,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "any",
        DirectBuiltinSpec {
            id: 45,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "zipAttrsWith",
        DirectBuiltinSpec {
            id: 46,
            arity: 2,
            strict_mask: 0b010,
        },
    ),
    (
        "catAttrs",
        DirectBuiltinSpec {
            id: 47,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "listToAttrs",
        DirectBuiltinSpec {
            id: 48,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    // AttrSets & Functions
    (
        "attrNames",
        DirectBuiltinSpec {
            id: 50,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "attrValues",
        DirectBuiltinSpec {
            id: 51,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "getAttr",
        DirectBuiltinSpec {
            id: 52,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "hasAttr",
        DirectBuiltinSpec {
            id: 53,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "removeAttrs",
        DirectBuiltinSpec {
            id: 54,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "intersectAttrs",
        DirectBuiltinSpec {
            id: 55,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "mapAttrs",
        DirectBuiltinSpec {
            id: 56,
            arity: 2,
            strict_mask: 0b010,
        },
    ),
    (
        "functionArgs",
        DirectBuiltinSpec {
            id: 57,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    // Strings, regex, versions, contexts
    (
        "stringLength",
        DirectBuiltinSpec {
            id: 60,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "substring",
        DirectBuiltinSpec {
            id: 61,
            arity: 3,
            strict_mask: 0b001,
        },
    ),
    (
        "concatStringsSep",
        DirectBuiltinSpec {
            id: 62,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "replaceStrings",
        DirectBuiltinSpec {
            id: 63,
            arity: 3,
            strict_mask: 0b001,
        },
    ),
    (
        "split",
        DirectBuiltinSpec {
            id: 64,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "match",
        DirectBuiltinSpec {
            id: 65,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "toString",
        DirectBuiltinSpec {
            id: 66,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "hashString",
        DirectBuiltinSpec {
            id: 67,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "parseDrvName",
        DirectBuiltinSpec {
            id: 68,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "compareVersions",
        DirectBuiltinSpec {
            id: 69,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "splitVersion",
        DirectBuiltinSpec {
            id: 70,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "baseNameOf",
        DirectBuiltinSpec {
            id: 71,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "dirOf",
        DirectBuiltinSpec {
            id: 72,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "unsafeDiscardStringContext",
        DirectBuiltinSpec {
            id: 73,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "unsafeDiscardOutputDependency",
        DirectBuiltinSpec {
            id: 74,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "hasContext",
        DirectBuiltinSpec {
            id: 75,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "getContext",
        DirectBuiltinSpec {
            id: 76,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "appendContext",
        DirectBuiltinSpec {
            id: 77,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "placeholder",
        DirectBuiltinSpec {
            id: 78,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "addDrvOutputDependencies",
        DirectBuiltinSpec {
            id: 79,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    // JSON, TOML & XML
    (
        "toJSON",
        DirectBuiltinSpec {
            id: 80,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "fromJSON",
        DirectBuiltinSpec {
            id: 81,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "toXML",
        DirectBuiltinSpec {
            id: 82,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "fromTOML",
        DirectBuiltinSpec {
            id: 83,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "convertHash",
        DirectBuiltinSpec {
            id: 84,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    // Files / Paths / Imports
    (
        "import",
        DirectBuiltinSpec {
            id: 90,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "scopedImport",
        DirectBuiltinSpec {
            id: 91,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "pathExists",
        DirectBuiltinSpec {
            id: 92,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "readFile",
        DirectBuiltinSpec {
            id: 93,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "readDir",
        DirectBuiltinSpec {
            id: 94,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "readFileType",
        DirectBuiltinSpec {
            id: 95,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "toPath",
        DirectBuiltinSpec {
            id: 96,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "findFile",
        DirectBuiltinSpec {
            id: 97,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "getEnv",
        DirectBuiltinSpec {
            id: 98,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "hashFile",
        DirectBuiltinSpec {
            id: 99,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "toFile",
        DirectBuiltinSpec {
            id: 101,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "path",
        DirectBuiltinSpec {
            id: 102,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "filterSource",
        DirectBuiltinSpec {
            id: 103,
            arity: 2,
            strict_mask: 0b001,
        },
    ),
    (
        "storePath",
        DirectBuiltinSpec {
            id: 104,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    // Derivations, Flakes & Fetchers
    (
        "derivationStrict",
        DirectBuiltinSpec {
            id: 100,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "derivation",
        DirectBuiltinSpec {
            id: 119,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "getFlake",
        DirectBuiltinSpec {
            id: 112,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "fetchTarball",
        DirectBuiltinSpec {
            id: 113,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "fetchGit",
        DirectBuiltinSpec {
            id: 114,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "fetchTree",
        DirectBuiltinSpec {
            id: 115,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "fetchurl",
        DirectBuiltinSpec {
            id: 116,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "parseFlakeRef",
        DirectBuiltinSpec {
            id: 117,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "flakeRefToString",
        DirectBuiltinSpec {
            id: 118,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
    (
        "fetchClosure",
        DirectBuiltinSpec {
            id: 121,
            arity: 1,
            strict_mask: 0b001,
        },
    ),
];

/// Look up a builtin by its `builtins.<name>` attribute name.
#[inline]
pub fn lookup_direct_builtin(name: &str) -> Option<DirectBuiltinSpec> {
    match name {
        "isNull" => Some(DirectBuiltinSpec {
            id: 0,
            arity: 1,
            strict_mask: 0b001,
        }),
        "isBool" => Some(DirectBuiltinSpec {
            id: 1,
            arity: 1,
            strict_mask: 0b001,
        }),
        "isInt" => Some(DirectBuiltinSpec {
            id: 2,
            arity: 1,
            strict_mask: 0b001,
        }),
        "isFloat" => Some(DirectBuiltinSpec {
            id: 3,
            arity: 1,
            strict_mask: 0b001,
        }),
        "isString" => Some(DirectBuiltinSpec {
            id: 4,
            arity: 1,
            strict_mask: 0b001,
        }),
        "isPath" => Some(DirectBuiltinSpec {
            id: 5,
            arity: 1,
            strict_mask: 0b001,
        }),
        "isList" => Some(DirectBuiltinSpec {
            id: 6,
            arity: 1,
            strict_mask: 0b001,
        }),
        "isAttrs" => Some(DirectBuiltinSpec {
            id: 7,
            arity: 1,
            strict_mask: 0b001,
        }),
        "isFunction" => Some(DirectBuiltinSpec {
            id: 8,
            arity: 1,
            strict_mask: 0b001,
        }),
        "typeOf" => Some(DirectBuiltinSpec {
            id: 9,
            arity: 1,
            strict_mask: 0b001,
        }),
        "add" => Some(DirectBuiltinSpec {
            id: 10,
            arity: 2,
            strict_mask: 0b001,
        }),
        "sub" => Some(DirectBuiltinSpec {
            id: 11,
            arity: 2,
            strict_mask: 0b001,
        }),
        "mul" => Some(DirectBuiltinSpec {
            id: 12,
            arity: 2,
            strict_mask: 0b001,
        }),
        "div" => Some(DirectBuiltinSpec {
            id: 13,
            arity: 2,
            strict_mask: 0b001,
        }),
        "lessThan" => Some(DirectBuiltinSpec {
            id: 14,
            arity: 2,
            strict_mask: 0b001,
        }),
        "floor" => Some(DirectBuiltinSpec {
            id: 15,
            arity: 1,
            strict_mask: 0b001,
        }),
        "ceil" => Some(DirectBuiltinSpec {
            id: 16,
            arity: 1,
            strict_mask: 0b001,
        }),
        "bitAnd" => Some(DirectBuiltinSpec {
            id: 17,
            arity: 2,
            strict_mask: 0b001,
        }),
        "bitOr" => Some(DirectBuiltinSpec {
            id: 18,
            arity: 2,
            strict_mask: 0b001,
        }),
        "bitXor" => Some(DirectBuiltinSpec {
            id: 19,
            arity: 2,
            strict_mask: 0b001,
        }),
        "throw" => Some(DirectBuiltinSpec {
            id: 20,
            arity: 1,
            strict_mask: 0b001,
        }),
        "abort" => Some(DirectBuiltinSpec {
            id: 21,
            arity: 1,
            strict_mask: 0b001,
        }),
        "tryEval" => Some(DirectBuiltinSpec {
            id: 22,
            arity: 1,
            strict_mask: 0b000,
        }),
        "seq" => Some(DirectBuiltinSpec {
            id: 23,
            arity: 2,
            strict_mask: 0b001,
        }),
        "deepSeq" => Some(DirectBuiltinSpec {
            id: 24,
            arity: 2,
            strict_mask: 0b001,
        }),
        "trace" => Some(DirectBuiltinSpec {
            id: 25,
            arity: 2,
            strict_mask: 0b001,
        }),
        "genericClosure" => Some(DirectBuiltinSpec {
            id: 26,
            arity: 1,
            strict_mask: 0b001,
        }),
        "addErrorContext" => Some(DirectBuiltinSpec {
            id: 27,
            arity: 2,
            strict_mask: 0b001,
        }),
        "warn" => Some(DirectBuiltinSpec {
            id: 28,
            arity: 2,
            strict_mask: 0b001,
        }),
        "traceVerbose" => Some(DirectBuiltinSpec {
            id: 29,
            arity: 2,
            strict_mask: 0b010,
        }),
        "break" => Some(DirectBuiltinSpec {
            id: 110,
            arity: 1,
            strict_mask: 0b000,
        }),
        "unsafeGetAttrPos" => Some(DirectBuiltinSpec {
            id: 111,
            arity: 2,
            strict_mask: 0b001,
        }),
        "head" => Some(DirectBuiltinSpec {
            id: 30,
            arity: 1,
            strict_mask: 0b001,
        }),
        "tail" => Some(DirectBuiltinSpec {
            id: 31,
            arity: 1,
            strict_mask: 0b001,
        }),
        "length" => Some(DirectBuiltinSpec {
            id: 32,
            arity: 1,
            strict_mask: 0b001,
        }),
        "elem" => Some(DirectBuiltinSpec {
            id: 33,
            arity: 2,
            strict_mask: 0b010,
        }),
        "elemAt" => Some(DirectBuiltinSpec {
            id: 34,
            arity: 2,
            strict_mask: 0b001,
        }),
        "filter" => Some(DirectBuiltinSpec {
            id: 35,
            arity: 2,
            strict_mask: 0b001,
        }),
        "map" => Some(DirectBuiltinSpec {
            id: 36,
            arity: 2,
            strict_mask: 0b010,
        }),
        "concatMap" => Some(DirectBuiltinSpec {
            id: 37,
            arity: 2,
            strict_mask: 0b001,
        }),
        "concatLists" => Some(DirectBuiltinSpec {
            id: 38,
            arity: 1,
            strict_mask: 0b001,
        }),
        "genList" => Some(DirectBuiltinSpec {
            id: 39,
            arity: 2,
            strict_mask: 0b010,
        }),
        "foldl'" => Some(DirectBuiltinSpec {
            id: 40,
            arity: 3,
            strict_mask: 0b001,
        }),
        "sort" => Some(DirectBuiltinSpec {
            id: 41,
            arity: 2,
            strict_mask: 0b001,
        }),
        "partition" => Some(DirectBuiltinSpec {
            id: 42,
            arity: 2,
            strict_mask: 0b001,
        }),
        "groupBy" => Some(DirectBuiltinSpec {
            id: 43,
            arity: 2,
            strict_mask: 0b001,
        }),
        "all" => Some(DirectBuiltinSpec {
            id: 44,
            arity: 2,
            strict_mask: 0b001,
        }),
        "any" => Some(DirectBuiltinSpec {
            id: 45,
            arity: 2,
            strict_mask: 0b001,
        }),
        "zipAttrsWith" => Some(DirectBuiltinSpec {
            id: 46,
            arity: 2,
            strict_mask: 0b010,
        }),
        "catAttrs" => Some(DirectBuiltinSpec {
            id: 47,
            arity: 2,
            strict_mask: 0b001,
        }),
        "listToAttrs" => Some(DirectBuiltinSpec {
            id: 48,
            arity: 1,
            strict_mask: 0b001,
        }),
        "attrNames" => Some(DirectBuiltinSpec {
            id: 50,
            arity: 1,
            strict_mask: 0b001,
        }),
        "attrValues" => Some(DirectBuiltinSpec {
            id: 51,
            arity: 1,
            strict_mask: 0b001,
        }),
        "getAttr" => Some(DirectBuiltinSpec {
            id: 52,
            arity: 2,
            strict_mask: 0b001,
        }),
        "hasAttr" => Some(DirectBuiltinSpec {
            id: 53,
            arity: 2,
            strict_mask: 0b001,
        }),
        "removeAttrs" => Some(DirectBuiltinSpec {
            id: 54,
            arity: 2,
            strict_mask: 0b001,
        }),
        "intersectAttrs" => Some(DirectBuiltinSpec {
            id: 55,
            arity: 2,
            strict_mask: 0b001,
        }),
        "mapAttrs" => Some(DirectBuiltinSpec {
            id: 56,
            arity: 2,
            strict_mask: 0b010,
        }),
        "functionArgs" => Some(DirectBuiltinSpec {
            id: 57,
            arity: 1,
            strict_mask: 0b001,
        }),
        "stringLength" => Some(DirectBuiltinSpec {
            id: 60,
            arity: 1,
            strict_mask: 0b001,
        }),
        "substring" => Some(DirectBuiltinSpec {
            id: 61,
            arity: 3,
            strict_mask: 0b001,
        }),
        "concatStringsSep" => Some(DirectBuiltinSpec {
            id: 62,
            arity: 2,
            strict_mask: 0b001,
        }),
        "replaceStrings" => Some(DirectBuiltinSpec {
            id: 63,
            arity: 3,
            strict_mask: 0b001,
        }),
        "split" => Some(DirectBuiltinSpec {
            id: 64,
            arity: 2,
            strict_mask: 0b001,
        }),
        "match" => Some(DirectBuiltinSpec {
            id: 65,
            arity: 2,
            strict_mask: 0b001,
        }),
        "toString" => Some(DirectBuiltinSpec {
            id: 66,
            arity: 1,
            strict_mask: 0b001,
        }),
        "hashString" => Some(DirectBuiltinSpec {
            id: 67,
            arity: 2,
            strict_mask: 0b001,
        }),
        "parseDrvName" => Some(DirectBuiltinSpec {
            id: 68,
            arity: 1,
            strict_mask: 0b001,
        }),
        "compareVersions" => Some(DirectBuiltinSpec {
            id: 69,
            arity: 2,
            strict_mask: 0b001,
        }),
        "splitVersion" => Some(DirectBuiltinSpec {
            id: 70,
            arity: 1,
            strict_mask: 0b001,
        }),
        "baseNameOf" => Some(DirectBuiltinSpec {
            id: 71,
            arity: 1,
            strict_mask: 0b001,
        }),
        "dirOf" => Some(DirectBuiltinSpec {
            id: 72,
            arity: 1,
            strict_mask: 0b001,
        }),
        "unsafeDiscardStringContext" => Some(DirectBuiltinSpec {
            id: 73,
            arity: 1,
            strict_mask: 0b001,
        }),
        "unsafeDiscardOutputDependency" => Some(DirectBuiltinSpec {
            id: 74,
            arity: 1,
            strict_mask: 0b001,
        }),
        "hasContext" => Some(DirectBuiltinSpec {
            id: 75,
            arity: 1,
            strict_mask: 0b001,
        }),
        "getContext" => Some(DirectBuiltinSpec {
            id: 76,
            arity: 1,
            strict_mask: 0b001,
        }),
        "appendContext" => Some(DirectBuiltinSpec {
            id: 77,
            arity: 2,
            strict_mask: 0b001,
        }),
        "placeholder" => Some(DirectBuiltinSpec {
            id: 78,
            arity: 1,
            strict_mask: 0b001,
        }),
        "addDrvOutputDependencies" => Some(DirectBuiltinSpec {
            id: 79,
            arity: 1,
            strict_mask: 0b001,
        }),
        "toJSON" => Some(DirectBuiltinSpec {
            id: 80,
            arity: 1,
            strict_mask: 0b001,
        }),
        "fromJSON" => Some(DirectBuiltinSpec {
            id: 81,
            arity: 1,
            strict_mask: 0b001,
        }),
        "toXML" => Some(DirectBuiltinSpec {
            id: 82,
            arity: 1,
            strict_mask: 0b001,
        }),
        "fromTOML" => Some(DirectBuiltinSpec {
            id: 83,
            arity: 1,
            strict_mask: 0b001,
        }),
        "convertHash" => Some(DirectBuiltinSpec {
            id: 84,
            arity: 1,
            strict_mask: 0b001,
        }),
        "import" => Some(DirectBuiltinSpec {
            id: 90,
            arity: 1,
            strict_mask: 0b001,
        }),
        "scopedImport" => Some(DirectBuiltinSpec {
            id: 91,
            arity: 2,
            strict_mask: 0b001,
        }),
        "pathExists" => Some(DirectBuiltinSpec {
            id: 92,
            arity: 1,
            strict_mask: 0b001,
        }),
        "readFile" => Some(DirectBuiltinSpec {
            id: 93,
            arity: 1,
            strict_mask: 0b001,
        }),
        "readDir" => Some(DirectBuiltinSpec {
            id: 94,
            arity: 1,
            strict_mask: 0b001,
        }),
        "readFileType" => Some(DirectBuiltinSpec {
            id: 95,
            arity: 1,
            strict_mask: 0b001,
        }),
        "toPath" => Some(DirectBuiltinSpec {
            id: 96,
            arity: 1,
            strict_mask: 0b001,
        }),
        "findFile" => Some(DirectBuiltinSpec {
            id: 97,
            arity: 2,
            strict_mask: 0b001,
        }),
        "getEnv" => Some(DirectBuiltinSpec {
            id: 98,
            arity: 1,
            strict_mask: 0b001,
        }),
        "hashFile" => Some(DirectBuiltinSpec {
            id: 99,
            arity: 2,
            strict_mask: 0b001,
        }),
        "toFile" => Some(DirectBuiltinSpec {
            id: 101,
            arity: 2,
            strict_mask: 0b001,
        }),
        "path" => Some(DirectBuiltinSpec {
            id: 102,
            arity: 1,
            strict_mask: 0b001,
        }),
        "filterSource" => Some(DirectBuiltinSpec {
            id: 103,
            arity: 2,
            strict_mask: 0b001,
        }),
        "storePath" => Some(DirectBuiltinSpec {
            id: 104,
            arity: 1,
            strict_mask: 0b001,
        }),
        "derivationStrict" => Some(DirectBuiltinSpec {
            id: 100,
            arity: 1,
            strict_mask: 0b001,
        }),
        "derivation" => Some(DirectBuiltinSpec {
            id: 119,
            arity: 1,
            strict_mask: 0b001,
        }),
        "getFlake" => Some(DirectBuiltinSpec {
            id: 112,
            arity: 1,
            strict_mask: 0b001,
        }),
        "fetchTarball" => Some(DirectBuiltinSpec {
            id: 113,
            arity: 1,
            strict_mask: 0b001,
        }),
        "fetchGit" => Some(DirectBuiltinSpec {
            id: 114,
            arity: 1,
            strict_mask: 0b001,
        }),
        "fetchTree" => Some(DirectBuiltinSpec {
            id: 115,
            arity: 1,
            strict_mask: 0b001,
        }),
        "fetchurl" => Some(DirectBuiltinSpec {
            id: 116,
            arity: 1,
            strict_mask: 0b001,
        }),
        "parseFlakeRef" => Some(DirectBuiltinSpec {
            id: 117,
            arity: 1,
            strict_mask: 0b001,
        }),
        "flakeRefToString" => Some(DirectBuiltinSpec {
            id: 118,
            arity: 1,
            strict_mask: 0b001,
        }),
        "fetchClosure" => Some(DirectBuiltinSpec {
            id: 121,
            arity: 1,
            strict_mask: 0b001,
        }),
        _ => None,
    }
}

/// Look up a top-level global builtin (`map`, `removeAttrs`, `toString`, `isNull`, ...,
/// or legacy `__<name>` dunder aliases).
#[inline]
pub fn lookup_global_direct_builtin(name: &str) -> Option<DirectBuiltinSpec> {
    if let Some(rest) = name.strip_prefix("__") {
        // `derivation` does not have a `__derivation` global alias.
        if rest == "derivation" {
            return None;
        }
        return lookup_direct_builtin(rest);
    }
    match name {
        "abort" | "baseNameOf" | "derivation" | "derivationStrict" | "dirOf" | "fetchGit"
        | "fetchTarball" | "fetchTree" | "fromTOML" | "import" | "isNull" | "map"
        | "placeholder" | "removeAttrs" | "scopedImport" | "throw" | "toString" => {
            lookup_direct_builtin(name)
        }
        _ => None,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Constant {
    Int(i64),
    Float(f64),
    String(StringId),
    Path { text: StringId, is_home: bool },
    SearchPath(StringId),
    KeyList(Vec<StringId>),
    DynAttrPlan(std::sync::Arc<[DynAttrEntry]>),
    FormalTable(Vec<FormalMatchEntry>),
    CapturePlan(Vec<CaptureSource>),
    LazyAttrTemplate(std::sync::Arc<LazyAttrTemplate>),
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
        on_missing: i16,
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
        on_missing: i16,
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

    // --- Superinstructions (kept <= 16 bytes) ---
    /// Direct 1-arg builtin call bypassing `LoadGlobal`/`AttrSelect`/`call_value`.
    CallBuiltin1 {
        dst: Reg,
        builtin: u16,
        arg: Reg,
    },
    /// Direct 2-arg builtin call bypassing `PartialBuiltin` arena allocation & curried dispatch.
    CallBuiltin2 {
        dst: Reg,
        builtin: u16,
        arg1: Reg,
        arg2: Reg,
    },
    /// Direct 3-arg builtin call bypassing 2 `PartialBuiltin` arena allocations & curried dispatch.
    CallBuiltin3 {
        dst: Reg,
        builtin: u16,
        arg1: Reg,
        arg2: Reg,
        arg3: Reg,
    },
    /// Allocate a thunk whose upvalues are gathered directly via `Constant::CapturePlan`
    /// (eliminating `LoadUpvalue`/`Move` materialization chains).
    MakeThunkCaptures {
        dst: Reg,
        chunk: ChunkId,
        plan_const: u32,
    },
    /// Initialize a placeholder thunk whose upvalues are gathered directly via `Constant::CapturePlan`.
    InitThunkCaptures {
        thunk: Reg,
        chunk: ChunkId,
        plan_const: u32,
    },
    /// Allocate a closure whose upvalues are gathered directly via `Constant::CapturePlan`.
    MakeClosureCaptures {
        dst: Reg,
        chunk: ChunkId,
        plan_const: u32,
    },
    /// Fused `LoadUpvalue` + `AttrSelect` (with optional immediate WHNF `force` in strict positions).
    LoadUpvalueAttrSelect {
        dst: Reg,
        uv_idx: u16,
        key: StringId,
        ic_slot: u16,
        force: bool,
    },
    /// Fused `AttrSelect` + immediate WHNF `Force` for strict attribute accesses (`a.b == "x"`, `if a.b`).
    AttrSelectForce {
        dst: Reg,
        set: Reg,
        key: StringId,
        ic_slot: u16,
    },
    /// Single-op static `set ? key` predicate using a dedicated 2-entry PIC slot.
    HasAttr {
        dst: Reg,
        set: Reg,
        key: StringId,
        ic_slot: u16,
    },
    /// Batch-allocate `len` consecutive placeholder thunks into `start..start+len`.
    AllocThunks {
        start: Reg,
        len: u16,
    },
    /// Allocate a thunk capturing 1–2 inline local/upvalue sources (bit 15 = upvalue,
    /// `cap1 == 0xFFFF` means 1 capture), with ZERO `Constant::CapturePlan` indirection.
    MakeThunk12 {
        dst: Reg,
        chunk: ChunkId,
        cap0: u16,
        cap1: u16,
    },
    /// Initialize a placeholder thunk capturing 1–2 inline local/upvalue sources.
    InitThunk12 {
        thunk: Reg,
        chunk: ChunkId,
        cap0: u16,
        cap1: u16,
    },
    /// Allocate a closure capturing 1–2 inline local/upvalue sources.
    MakeClosure12 {
        dst: Reg,
        chunk: ChunkId,
        cap0: u16,
        cap1: u16,
    },
    /// Fused 2-argument curried call `((callee arg1) arg2)` bypassing intermediate
    /// closure / `PartialBuiltin` heap allocation when `callee` is a 2-arg curried fn or builtin.
    Call2 {
        dst: Reg,
        callee: Reg,
        arg1: Reg,
        arg2: Reg,
    },
    /// Fused 2-argument curried tail call `((callee arg1) arg2)`.
    TailCall2 {
        callee: Reg,
        arg1: Reg,
        arg2: Reg,
    },
    /// Allocate a native 32-byte `set.<key>` thunk (zero compiled chunk, zero `exec_loop`).
    MakeSelectThunk {
        dst: Reg,
        set: Reg,
        key: StringId,
    },
    /// Initialize a placeholder thunk as a native 32-byte `set.<key>` thunk.
    InitSelectThunk {
        thunk: Reg,
        set: Reg,
        key: StringId,
    },
    /// Allocate a zero-instantiation lazy attrset backed by contiguous deferred `ChunkId`s
    /// (`keys_const` -> `Constant::KeyList`, `template_const` -> `Constant::LazyAttrTemplate`).
    MakeLazyAttrSet {
        dst: Reg,
        keys_const: u32,
        template_const: u32,
    },
    /// Fused `HasAttr` + `JumpIfFalse` for `if set ? key && ...`: forces `set`, jumps by
    /// `offset` if `set` is not an attrset or does not contain `key` (zero bool reg!).
    JumpIfNotHasAttr {
        set: Reg,
        key: StringId,
        offset: i32,
    },
    /// Fused `LoadConst(String)` + `Eq` + `JumpIfFalse` for `if lhs == "lit"`: forces `lhs`,
    /// checks plain-string identity or content equality, jumps by `offset` if not equal!
    JumpIfNeqStr {
        lhs: Reg,
        rhs: StringId,
        offset: i32,
    },
    /// Fused `CallBuiltin1(isNull..isFunction)` + `JumpIfFalse`: forces `src`, checks
    /// `ValueTag` (`0=Null..7=AttrSet, 8=Function`), jumps by `offset` on mismatch!
    JumpIfNotTag {
        src: Reg,
        tag: u8,
        offset: i32,
    },
}

const _: () = assert!(std::mem::size_of::<Op>() <= 12);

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
            | Op::JumpIfNotHasAttr { offset: o, .. }
            | Op::JumpIfNeqStr { offset: o, .. }
            | Op::JumpIfNotTag { offset: o, .. }
            | Op::TryAttrSelectDyn { on_missing: o, .. } => *o = offset,
            Op::TryAttrSelect { on_missing: o, .. }
            | Op::SelectAttrOrJump { on_missing: o, .. } => {
                *o = i16::try_from(offset)
                    .expect("TryAttrSelect/SelectAttrOrJump jump offset exceeds i16 range");
            }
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

/// Descriptor for a lazily compiled thunk body inside a huge static attrset
/// (e.g. `all-packages.nix`, `hackage-packages.nix`, `python-packages.nix`).
/// Compiled on demand on the first `Vm::force()` of that attribute.
#[derive(Clone, Debug)]
pub struct DeferredChunkDesc {
    pub chunk_id: ChunkId,
    pub source_id: u32,
    pub expr_id: jix_syntax::ExprId,
    pub span: Span,
    /// When `Some(raw_span)`, the expression was skipped by `jix_syntax::parse_lazy` and
    /// must be parsed on demand via `jix_syntax::parse_slice(&text, raw_span)` before compiling.
    pub lazy_source_span: Option<Span>,
    /// Lexical environment visible at the attrset's definition site, in exact
    /// upvalue index order `0..env_names.len()`.
    pub env_names: std::sync::Arc<[StringId]>,
    /// Whether the enclosing scope had active `with` scopes.
    pub has_with: bool,
}

/// Flat-pool compilation result whose ops and spans were written directly into
/// caller-owned contiguous `code_pool` and `span_pool` buffers (avoiding per-chunk
/// `Vec<Op>` / `Vec<Span>` heap allocations for ~95% of chunks).
#[derive(Clone, Debug)]
pub struct FlatCompiledChunks {
    pub chunks: Vec<Chunk>,
    pub code_ranges: Vec<(u32, u32)>,
    pub root_chunk: ChunkId,
    pub deferred: Vec<DeferredChunkDesc>,
}
