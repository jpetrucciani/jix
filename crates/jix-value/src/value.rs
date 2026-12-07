use std::fmt;

use jix_arena::StringId;

/// Discriminant tag for a Nix runtime value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ValueTag {
    Null = 0,
    Bool = 1,
    Int = 2,
    Float = 3,
    String = 4,
    Path = 5,
    List = 6,
    AttrSet = 7,
    Closure = 8,
    Thunk = 9,
    Builtin = 10,
}

/// Typed arena handles (32-bit indices into `ValueHeap`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct BigIntId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct CtxStringId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct PathId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct ListId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct AttrSetId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct ClosureId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct ThunkId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct PartialBuiltinId(pub u32);

// --- 8-byte IEEE-754 NaN-boxing bit layout ---
//
// Any `u64` whose top 13 bits (`63..51`) are NOT all 1s (`0xFFF8_0000_0000_0000`)
// is an unboxed `f64` float (standard `f64::NAN` is canonicalized to positive
// `0x7FF8_0000_0000_0000`, so it never collides with tagged values).
//
// For tagged values (top 13 bits == `0xFFF8`):
//   bits 50..47 (4 bits): internal sub-tag (0..15)
//   bits 46..0  (47 bits): payload
const QNAN_PREFIX: u64 = 0xFFF8_0000_0000_0000;
const TAG_SHIFT: u32 = 47;
const TAG_BITS_MASK: u64 = 0xF << TAG_SHIFT;
const PAYLOAD_MASK: u64 = (1u64 << TAG_SHIFT) - 1;
const CANONICAL_NAN: u64 = 0x7FF8_0000_0000_0000;

const SUBTAG_NULL: u64 = 0;
const SUBTAG_BOOL: u64 = 1;
const SUBTAG_SMALL_INT: u64 = 2; // 47-bit signed integer inline
const SUBTAG_BIG_INT: u64 = 3; // Heap-boxed full i64 when outside i47
const SUBTAG_STRING: u64 = 4; // Inline StringId (u32), zero context
const SUBTAG_STRING_CTX: u64 = 5; // Heap CtxStringId (u32) -> (StringId, ctx_id)
const SUBTAG_PATH: u64 = 6;
const SUBTAG_LIST: u64 = 7;
const SUBTAG_ATTRSET: u64 = 8;
const SUBTAG_CLOSURE: u64 = 9;
const SUBTAG_THUNK: u64 = 10;
const SUBTAG_BUILTIN: u64 = 11; // Unapplied BuiltinId (u16)
const SUBTAG_PARTIAL_BUILTIN: u64 = 12; // (builtin_id: u15 << 32) | partial_id: u32

/// Min/max bounds for 47-bit inline signed integers.
pub const SMALL_INT_MIN: i64 = -(1i64 << 46);
pub const SMALL_INT_MAX: i64 = (1i64 << 46) - 1;

#[inline]
const fn make_tagged(subtag: u64, payload: u64) -> u64 {
    QNAN_PREFIX | (subtag << TAG_SHIFT) | (payload & PAYLOAD_MASK)
}

/// Compact 8-byte NaN-boxed Nix value (Gen 2 layout).
///
/// Packs floats, 47-bit signed ints, bools, null, zero-context interned strings,
/// builtins, and all 32-bit arena handles into a single 64-bit register word.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Value(u64);

const _: () = assert!(std::mem::size_of::<Value>() == 8);

impl Value {
    #[inline]
    pub const fn null() -> Self {
        Self(make_tagged(SUBTAG_NULL, 0))
    }

    #[inline]
    pub const fn bool(b: bool) -> Self {
        Self(make_tagged(SUBTAG_BOOL, b as u64))
    }

    /// Construct an inline 47-bit signed integer if in range; returns `None` if boxing is needed.
    #[inline]
    pub const fn try_inline_int(n: i64) -> Option<Self> {
        if n >= SMALL_INT_MIN && n <= SMALL_INT_MAX {
            Some(Self(make_tagged(
                SUBTAG_SMALL_INT,
                (n as u64) & PAYLOAD_MASK,
            )))
        } else {
            None
        }
    }

    /// Construct an inline integer (caller guarantees it fits in 47-bit signed range, e.g. `i32`).
    #[inline]
    pub const fn int_inline(n: i64) -> Self {
        debug_assert!(n >= SMALL_INT_MIN && n <= SMALL_INT_MAX);
        Self(make_tagged(SUBTAG_SMALL_INT, (n as u64) & PAYLOAD_MASK))
    }

    /// Construct a boxed 64-bit integer handle (allocated in `ValueHeap`).
    #[inline]
    pub const fn big_int(id: BigIntId) -> Self {
        Self(make_tagged(SUBTAG_BIG_INT, id.0 as u64))
    }

    #[inline]
    pub fn float(f: f64) -> Self {
        if f.is_nan() {
            Self(CANONICAL_NAN)
        } else {
            Self(f.to_bits())
        }
    }

    /// Construct a zero-context interned string (fast path for 99% of strings).
    #[inline]
    pub fn string_plain(id: StringId) -> Self {
        Self(make_tagged(SUBTAG_STRING, id.into_u32() as u64))
    }

    /// Construct a string with out-of-band context handle (allocated in `ValueHeap`).
    #[inline]
    pub const fn string_with_ctx(id: CtxStringId) -> Self {
        Self(make_tagged(SUBTAG_STRING_CTX, id.0 as u64))
    }

    #[inline]
    pub const fn path(id: PathId) -> Self {
        Self(make_tagged(SUBTAG_PATH, id.0 as u64))
    }

    #[inline]
    pub const fn list(id: ListId) -> Self {
        Self(make_tagged(SUBTAG_LIST, id.0 as u64))
    }

    #[inline]
    pub const fn attrset(id: AttrSetId) -> Self {
        Self(make_tagged(SUBTAG_ATTRSET, id.0 as u64))
    }

    #[inline]
    pub const fn closure(id: ClosureId) -> Self {
        Self(make_tagged(SUBTAG_CLOSURE, id.0 as u64))
    }

    #[inline]
    pub const fn thunk(id: ThunkId) -> Self {
        Self(make_tagged(SUBTAG_THUNK, id.0 as u64))
    }

    #[inline]
    pub const fn builtin(builtin_id: u16) -> Self {
        Self(make_tagged(SUBTAG_BUILTIN, builtin_id as u64))
    }

    #[inline]
    pub const fn partial_builtin(builtin_id: u16, partial_id: PartialBuiltinId) -> Self {
        let payload = ((builtin_id as u64) << 32) | (partial_id.0 as u64);
        Self(make_tagged(SUBTAG_PARTIAL_BUILTIN, payload))
    }

    #[inline]
    const fn is_tagged(self) -> bool {
        (self.0 & QNAN_PREFIX) == QNAN_PREFIX
    }

    #[inline]
    const fn subtag(self) -> u64 {
        (self.0 & TAG_BITS_MASK) >> TAG_SHIFT
    }

    #[inline]
    const fn payload(self) -> u64 {
        self.0 & PAYLOAD_MASK
    }

    #[inline]
    pub const fn tag(self) -> ValueTag {
        if !self.is_tagged() {
            return ValueTag::Float;
        }
        match self.subtag() {
            SUBTAG_NULL => ValueTag::Null,
            SUBTAG_BOOL => ValueTag::Bool,
            SUBTAG_SMALL_INT | SUBTAG_BIG_INT => ValueTag::Int,
            SUBTAG_STRING | SUBTAG_STRING_CTX => ValueTag::String,
            SUBTAG_PATH => ValueTag::Path,
            SUBTAG_LIST => ValueTag::List,
            SUBTAG_ATTRSET => ValueTag::AttrSet,
            SUBTAG_CLOSURE => ValueTag::Closure,
            SUBTAG_THUNK => ValueTag::Thunk,
            SUBTAG_BUILTIN | SUBTAG_PARTIAL_BUILTIN => ValueTag::Builtin,
            _ => ValueTag::Null,
        }
    }

    #[inline]
    pub const fn is_thunk(self) -> bool {
        self.is_tagged() && self.subtag() == SUBTAG_THUNK
    }

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == make_tagged(SUBTAG_NULL, 0)
    }

    #[inline]
    pub const fn is_function(self) -> bool {
        if !self.is_tagged() {
            return false;
        }
        matches!(
            self.subtag(),
            SUBTAG_CLOSURE | SUBTAG_BUILTIN | SUBTAG_PARTIAL_BUILTIN
        )
    }

    #[inline]
    pub const fn as_bool(self) -> Option<bool> {
        if self.is_tagged() && self.subtag() == SUBTAG_BOOL {
            Some(self.payload() != 0)
        } else {
            None
        }
    }

    /// Fast inline integer extraction (succeeds for all 47-bit signed ints without touching Heap).
    #[inline]
    pub const fn as_inline_int(self) -> Option<i64> {
        if self.is_tagged() && self.subtag() == SUBTAG_SMALL_INT {
            // Sign-extend 47-bit value to i64
            let shifted = (self.0 << 17) as i64;
            Some(shifted >> 17)
        } else {
            None
        }
    }

    /// Extract boxed `BigIntId` for rare >47-bit integers.
    #[inline]
    pub const fn as_big_int(self) -> Option<BigIntId> {
        if self.is_tagged() && self.subtag() == SUBTAG_BIG_INT {
            Some(BigIntId(self.payload() as u32))
        } else {
            None
        }
    }

    #[inline]
    pub fn as_float(self) -> Option<f64> {
        if !self.is_tagged() {
            Some(f64::from_bits(self.0))
        } else {
            None
        }
    }

    /// Fast inline string extraction (succeeds when string has zero context).
    #[inline]
    pub fn as_plain_string(self) -> Option<StringId> {
        if self.is_tagged() && self.subtag() == SUBTAG_STRING {
            StringId::from_u32(self.payload() as u32)
        } else {
            None
        }
    }

    /// Extract heap handle for strings carrying a non-empty Nix string context.
    #[inline]
    pub const fn as_ctx_string(self) -> Option<CtxStringId> {
        if self.is_tagged() && self.subtag() == SUBTAG_STRING_CTX {
            Some(CtxStringId(self.payload() as u32))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_path(self) -> Option<PathId> {
        if self.is_tagged() && self.subtag() == SUBTAG_PATH {
            Some(PathId(self.payload() as u32))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_list(self) -> Option<ListId> {
        if self.is_tagged() && self.subtag() == SUBTAG_LIST {
            Some(ListId(self.payload() as u32))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_attrset(self) -> Option<AttrSetId> {
        if self.is_tagged() && self.subtag() == SUBTAG_ATTRSET {
            Some(AttrSetId(self.payload() as u32))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_closure(self) -> Option<ClosureId> {
        if self.is_tagged() && self.subtag() == SUBTAG_CLOSURE {
            Some(ClosureId(self.payload() as u32))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_thunk(self) -> Option<ThunkId> {
        if self.is_tagged() && self.subtag() == SUBTAG_THUNK {
            Some(ThunkId(self.payload() as u32))
        } else {
            None
        }
    }

    #[inline]
    pub const fn as_builtin(self) -> Option<(u16, Option<PartialBuiltinId>)> {
        if !self.is_tagged() {
            return None;
        }
        match self.subtag() {
            SUBTAG_BUILTIN => Some((self.payload() as u16, None)),
            SUBTAG_PARTIAL_BUILTIN => {
                let p = self.payload();
                Some(((p >> 32) as u16, Some(PartialBuiltinId(p as u32))))
            }
            _ => None,
        }
    }

    /// Single-instruction bitwise identity comparison.
    #[inline]
    pub const fn identical(self, other: Self) -> bool {
        self.0 == other.0
    }

    /// Nix `builtins.typeOf` name (for forced WHNF values).
    pub const fn type_name(self) -> &'static str {
        match self.tag() {
            ValueTag::Null => "null",
            ValueTag::Bool => "bool",
            ValueTag::Int => "int",
            ValueTag::Float => "float",
            ValueTag::String => "string",
            ValueTag::Path => "path",
            ValueTag::List => "list",
            ValueTag::AttrSet => "set",
            ValueTag::Closure | ValueTag::Builtin => "lambda",
            ValueTag::Thunk => "thunk",
        }
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.is_tagged() {
            return write!(f, "Float({})", f64::from_bits(self.0));
        }
        match self.subtag() {
            SUBTAG_NULL => write!(f, "Null"),
            SUBTAG_BOOL => write!(f, "Bool({})", self.payload() != 0),
            SUBTAG_SMALL_INT => write!(f, "Int({})", self.as_inline_int().unwrap()),
            SUBTAG_BIG_INT => write!(f, "BigInt(id={})", self.payload()),
            SUBTAG_STRING => write!(f, "String(id={})", self.payload()),
            SUBTAG_STRING_CTX => write!(f, "CtxString(id={})", self.payload()),
            SUBTAG_PATH => write!(f, "Path({})", self.payload()),
            SUBTAG_LIST => write!(f, "List({})", self.payload()),
            SUBTAG_ATTRSET => write!(f, "AttrSet({})", self.payload()),
            SUBTAG_CLOSURE => write!(f, "Closure({})", self.payload()),
            SUBTAG_THUNK => write!(f, "Thunk({})", self.payload()),
            SUBTAG_BUILTIN => write!(f, "Builtin(id={})", self.payload()),
            SUBTAG_PARTIAL_BUILTIN => write!(
                f,
                "PartialBuiltin(id={}, partial={})",
                self.payload() >> 32,
                self.payload() as u32
            ),
            _ => write!(f, "Unknown({:#x})", self.0),
        }
    }
}
