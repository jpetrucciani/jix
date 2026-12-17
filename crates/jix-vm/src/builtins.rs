use sha2::{Digest, Sha256, Sha512};

/// Compact 16-bit identifier for all core Nix builtins.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum BuiltinId {
    // Type predicates
    IsNull = 0,
    IsBool = 1,
    IsInt = 2,
    IsFloat = 3,
    IsString = 4,
    IsPath = 5,
    IsList = 6,
    IsAttrs = 7,
    IsFunction = 8,
    TypeOf = 9,

    // Arithmetic & bitwise
    Add = 10,
    Sub = 11,
    Mul = 12,
    Div = 13,
    LessThan = 14,
    Floor = 15,
    Ceil = 16,
    BitAnd = 17,
    BitOr = 18,
    BitXor = 19,

    // Control & errors
    Throw = 20,
    Abort = 21,
    TryEval = 22,
    Seq = 23,
    DeepSeq = 24,
    Trace = 25,
    GenericClosure = 26,
    AddErrorContext = 27,
    Warn = 28,
    TraceVerbose = 29,
    Break = 110,
    UnsafeGetAttrPos = 111,

    // Lists
    Head = 30,
    Tail = 31,
    Length = 32,
    Elem = 33,
    ElemAt = 34,
    Filter = 35,
    Map = 36,
    ConcatMap = 37,
    ConcatLists = 38,
    GenList = 39,
    FoldlStrict = 40,
    Sort = 41,
    Partition = 42,
    GroupBy = 43,
    All = 44,
    Any = 45,
    ZipAttrsWith = 46,
    CatAttrs = 47,
    ListToAttrs = 48,

    // AttrSets & Functions
    AttrNames = 50,
    AttrValues = 51,
    GetAttr = 52,
    HasAttr = 53,
    RemoveAttrs = 54,
    IntersectAttrs = 55,
    MapAttrs = 56,
    FunctionArgs = 57,

    // Strings, regex, versions, contexts
    StringLength = 60,
    Substring = 61,
    ConcatStringsSep = 62,
    ReplaceStrings = 63,
    Split = 64,
    Match = 65,
    ToString = 66,
    HashString = 67,
    ParseDrvName = 68,
    CompareVersions = 69,
    SplitVersion = 70,
    BaseNameOf = 71,
    DirOf = 72,
    UnsafeDiscardStringContext = 73,
    UnsafeDiscardOutputDependency = 74,
    HasContext = 75,
    GetContext = 76,
    AppendContext = 77,
    Placeholder = 78,
    AddDrvOutputDependencies = 79,

    // JSON, TOML & XML
    ToJSON = 80,
    FromJSON = 81,
    ToXML = 82,
    FromTOML = 83,
    ConvertHash = 84,

    // Files / Paths / Imports
    Import = 90,
    ScopedImport = 91,
    PathExists = 92,
    ReadFile = 93,
    ReadDir = 94,
    ReadFileType = 95,
    ToPath = 96,
    FindFile = 97,
    GetEnv = 98,
    HashFile = 99,
    ToFile = 101,
    Path = 102,
    FilterSource = 103,
    StorePath = 104,

    // Derivations, Flakes & Fetchers
    DerivationStrict = 100,
    Derivation = 119,
    GetFlake = 112,
    FetchTarball = 113,
    FetchGit = 114,
    FetchTree = 115,
    FetchUrl = 116,
    ParseFlakeRef = 117,
    FlakeRefToString = 118,
    /// Internal-only builtin backing lazy `flake.lock` input thunks (never exposed in `builtins`).
    LazyFlakeInput = 120,
    FetchClosure = 121,

    // Native `builtins.jix.*` extensions (never pollute top-level `builtins` or `__*` globals)
    JixToYAML = 128,
    JixToYAMLDoc = 129,
    JixToYAMLDocs = 130,
    JixFromYAML = 131,
    JixFromYAMLDocs = 132,
    JixToTOML = 133,
    JixToJSONPretty = 134,
    JixFromCSV = 135,
    JixFromCSVRows = 136,
    JixToCSV = 137,
    JixFromINI = 138,
    JixToINI = 139,
    JixFromEnv = 140,
    JixToBase64 = 141,
    JixFromBase64 = 142,
    JixToHex = 143,
    JixFromHex = 144,
    JixUrlEncode = 145,
    JixUrlDecode = 146,
    JixDeepMerge = 147,
    JixGlobMatch = 148,
}

impl BuiltinId {
    pub const ALL: &'static [BuiltinId] = &[
        Self::IsNull,
        Self::IsBool,
        Self::IsInt,
        Self::IsFloat,
        Self::IsString,
        Self::IsPath,
        Self::IsList,
        Self::IsAttrs,
        Self::IsFunction,
        Self::TypeOf,
        Self::Add,
        Self::Sub,
        Self::Mul,
        Self::Div,
        Self::LessThan,
        Self::Floor,
        Self::Ceil,
        Self::BitAnd,
        Self::BitOr,
        Self::BitXor,
        Self::Throw,
        Self::Abort,
        Self::TryEval,
        Self::Seq,
        Self::DeepSeq,
        Self::Trace,
        Self::GenericClosure,
        Self::AddErrorContext,
        Self::Warn,
        Self::TraceVerbose,
        Self::Break,
        Self::UnsafeGetAttrPos,
        Self::Head,
        Self::Tail,
        Self::Length,
        Self::Elem,
        Self::ElemAt,
        Self::Filter,
        Self::Map,
        Self::ConcatMap,
        Self::ConcatLists,
        Self::GenList,
        Self::FoldlStrict,
        Self::Sort,
        Self::Partition,
        Self::GroupBy,
        Self::All,
        Self::Any,
        Self::ZipAttrsWith,
        Self::CatAttrs,
        Self::ListToAttrs,
        Self::AttrNames,
        Self::AttrValues,
        Self::GetAttr,
        Self::HasAttr,
        Self::RemoveAttrs,
        Self::IntersectAttrs,
        Self::MapAttrs,
        Self::FunctionArgs,
        Self::StringLength,
        Self::Substring,
        Self::ConcatStringsSep,
        Self::ReplaceStrings,
        Self::Split,
        Self::Match,
        Self::ToString,
        Self::HashString,
        Self::ParseDrvName,
        Self::CompareVersions,
        Self::SplitVersion,
        Self::BaseNameOf,
        Self::DirOf,
        Self::UnsafeDiscardStringContext,
        Self::UnsafeDiscardOutputDependency,
        Self::HasContext,
        Self::GetContext,
        Self::AppendContext,
        Self::Placeholder,
        Self::AddDrvOutputDependencies,
        Self::ToJSON,
        Self::FromJSON,
        Self::ToXML,
        Self::FromTOML,
        Self::ConvertHash,
        Self::Import,
        Self::ScopedImport,
        Self::PathExists,
        Self::ReadFile,
        Self::ReadDir,
        Self::ReadFileType,
        Self::ToPath,
        Self::FindFile,
        Self::GetEnv,
        Self::HashFile,
        Self::ToFile,
        Self::Path,
        Self::FilterSource,
        Self::StorePath,
        Self::DerivationStrict,
        Self::GetFlake,
        Self::FetchTarball,
        Self::FetchGit,
        Self::FetchTree,
        Self::FetchUrl,
        Self::ParseFlakeRef,
        Self::FlakeRefToString,
        Self::FetchClosure,
    ];

    /// Pure deterministic `jix` extensions exposed exclusively under `builtins.jix.*`.
    pub const JIX_ALL: &'static [BuiltinId] = &[
        Self::JixToYAML,
        Self::JixToYAMLDoc,
        Self::JixToYAMLDocs,
        Self::JixFromYAML,
        Self::JixFromYAMLDocs,
        Self::JixToTOML,
        Self::JixToJSONPretty,
        Self::JixFromCSV,
        Self::JixFromCSVRows,
        Self::JixToCSV,
        Self::JixFromINI,
        Self::JixToINI,
        Self::JixFromEnv,
        Self::JixToBase64,
        Self::JixFromBase64,
        Self::JixToHex,
        Self::JixFromHex,
        Self::JixUrlEncode,
        Self::JixUrlDecode,
        Self::JixDeepMerge,
        Self::JixGlobMatch,
    ];

    pub fn from_u16(raw: u16) -> Option<Self> {
        if raw == Self::Derivation as u16 {
            return Some(Self::Derivation);
        }
        if raw == Self::LazyFlakeInput as u16 {
            return Some(Self::LazyFlakeInput);
        }
        Self::ALL
            .iter()
            .chain(Self::JIX_ALL.iter())
            .copied()
            .find(|&b| b as u16 == raw)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::IsNull => "isNull",
            Self::IsBool => "isBool",
            Self::IsInt => "isInt",
            Self::IsFloat => "isFloat",
            Self::IsString => "isString",
            Self::IsPath => "isPath",
            Self::IsList => "isList",
            Self::IsAttrs => "isAttrs",
            Self::IsFunction => "isFunction",
            Self::TypeOf => "typeOf",
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::LessThan => "lessThan",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::BitAnd => "bitAnd",
            Self::BitOr => "bitOr",
            Self::BitXor => "bitXor",
            Self::Throw => "throw",
            Self::Abort => "abort",
            Self::TryEval => "tryEval",
            Self::Seq => "seq",
            Self::DeepSeq => "deepSeq",
            Self::Trace => "trace",
            Self::GenericClosure => "genericClosure",
            Self::AddErrorContext => "addErrorContext",
            Self::Warn => "warn",
            Self::TraceVerbose => "traceVerbose",
            Self::Break => "break",
            Self::UnsafeGetAttrPos => "unsafeGetAttrPos",
            Self::Head => "head",
            Self::Tail => "tail",
            Self::Length => "length",
            Self::Elem => "elem",
            Self::ElemAt => "elemAt",
            Self::Filter => "filter",
            Self::Map => "map",
            Self::ConcatMap => "concatMap",
            Self::ConcatLists => "concatLists",
            Self::GenList => "genList",
            Self::FoldlStrict => "foldl'",
            Self::Sort => "sort",
            Self::Partition => "partition",
            Self::GroupBy => "groupBy",
            Self::All => "all",
            Self::Any => "any",
            Self::ZipAttrsWith => "zipAttrsWith",
            Self::CatAttrs => "catAttrs",
            Self::ListToAttrs => "listToAttrs",
            Self::AttrNames => "attrNames",
            Self::AttrValues => "attrValues",
            Self::GetAttr => "getAttr",
            Self::HasAttr => "hasAttr",
            Self::RemoveAttrs => "removeAttrs",
            Self::IntersectAttrs => "intersectAttrs",
            Self::MapAttrs => "mapAttrs",
            Self::FunctionArgs => "functionArgs",
            Self::StringLength => "stringLength",
            Self::Substring => "substring",
            Self::ConcatStringsSep => "concatStringsSep",
            Self::ReplaceStrings => "replaceStrings",
            Self::Split => "split",
            Self::Match => "match",
            Self::ToString => "toString",
            Self::HashString => "hashString",
            Self::ParseDrvName => "parseDrvName",
            Self::CompareVersions => "compareVersions",
            Self::SplitVersion => "splitVersion",
            Self::BaseNameOf => "baseNameOf",
            Self::DirOf => "dirOf",
            Self::UnsafeDiscardStringContext => "unsafeDiscardStringContext",
            Self::UnsafeDiscardOutputDependency => "unsafeDiscardOutputDependency",
            Self::HasContext => "hasContext",
            Self::GetContext => "getContext",
            Self::AppendContext => "appendContext",
            Self::Placeholder => "placeholder",
            Self::AddDrvOutputDependencies => "addDrvOutputDependencies",
            Self::ToJSON => "toJSON",
            Self::FromJSON => "fromJSON",
            Self::ToXML => "toXML",
            Self::FromTOML => "fromTOML",
            Self::ConvertHash => "convertHash",
            Self::Import => "import",
            Self::ScopedImport => "scopedImport",
            Self::PathExists => "pathExists",
            Self::ReadFile => "readFile",
            Self::ReadDir => "readDir",
            Self::ReadFileType => "readFileType",
            Self::ToPath => "toPath",
            Self::FindFile => "findFile",
            Self::GetEnv => "getEnv",
            Self::HashFile => "hashFile",
            Self::ToFile => "toFile",
            Self::Path => "path",
            Self::FilterSource => "filterSource",
            Self::StorePath => "storePath",
            Self::DerivationStrict => "derivationStrict",
            Self::Derivation => "derivation",
            Self::GetFlake => "getFlake",
            Self::FetchTarball => "fetchTarball",
            Self::FetchGit => "fetchGit",
            Self::FetchTree => "fetchTree",
            Self::FetchUrl => "fetchurl",
            Self::ParseFlakeRef => "parseFlakeRef",
            Self::FlakeRefToString => "flakeRefToString",
            Self::FetchClosure => "fetchClosure",
            Self::LazyFlakeInput => "<lazy-flake-input>",
            Self::JixToYAML => "toYAML",
            Self::JixToYAMLDoc => "toYAMLDoc",
            Self::JixToYAMLDocs => "toYAMLDocs",
            Self::JixFromYAML => "fromYAML",
            Self::JixFromYAMLDocs => "fromYAMLDocs",
            Self::JixToTOML => "toTOML",
            Self::JixToJSONPretty => "toJSONPretty",
            Self::JixFromCSV => "fromCSV",
            Self::JixFromCSVRows => "fromCSVRows",
            Self::JixToCSV => "toCSV",
            Self::JixFromINI => "fromINI",
            Self::JixToINI => "toINI",
            Self::JixFromEnv => "fromEnv",
            Self::JixToBase64 => "toBase64",
            Self::JixFromBase64 => "fromBase64",
            Self::JixToHex => "toHex",
            Self::JixFromHex => "fromHex",
            Self::JixUrlEncode => "urlEncode",
            Self::JixUrlDecode => "urlDecode",
            Self::JixDeepMerge => "deepMerge",
            Self::JixGlobMatch => "globMatch",
        }
    }

    pub const fn arity(self) -> usize {
        match self {
            Self::IsNull
            | Self::IsBool
            | Self::IsInt
            | Self::IsFloat
            | Self::IsString
            | Self::IsPath
            | Self::IsList
            | Self::IsAttrs
            | Self::IsFunction
            | Self::TypeOf
            | Self::Floor
            | Self::Ceil
            | Self::Throw
            | Self::Abort
            | Self::TryEval
            | Self::GenericClosure
            | Self::Break
            | Self::Head
            | Self::Tail
            | Self::Length
            | Self::ConcatLists
            | Self::ListToAttrs
            | Self::AttrNames
            | Self::AttrValues
            | Self::FunctionArgs
            | Self::StringLength
            | Self::ToString
            | Self::ParseDrvName
            | Self::SplitVersion
            | Self::BaseNameOf
            | Self::DirOf
            | Self::UnsafeDiscardStringContext
            | Self::UnsafeDiscardOutputDependency
            | Self::HasContext
            | Self::GetContext
            | Self::Placeholder
            | Self::AddDrvOutputDependencies
            | Self::ToJSON
            | Self::FromJSON
            | Self::ToXML
            | Self::FromTOML
            | Self::ConvertHash
            | Self::Import
            | Self::PathExists
            | Self::ReadFile
            | Self::ReadDir
            | Self::ReadFileType
            | Self::ToPath
            | Self::GetEnv
            | Self::Path
            | Self::StorePath
            | Self::DerivationStrict
            | Self::Derivation
            | Self::GetFlake
            | Self::FetchTarball
            | Self::FetchGit
            | Self::FetchTree
            | Self::FetchUrl
            | Self::ParseFlakeRef
            | Self::FlakeRefToString
            | Self::FetchClosure
            | Self::LazyFlakeInput
            | Self::JixToYAML
            | Self::JixToYAMLDoc
            | Self::JixToYAMLDocs
            | Self::JixFromYAML
            | Self::JixFromYAMLDocs
            | Self::JixToTOML
            | Self::JixToJSONPretty
            | Self::JixFromCSV
            | Self::JixFromCSVRows
            | Self::JixToCSV
            | Self::JixFromINI
            | Self::JixToINI
            | Self::JixFromEnv
            | Self::JixToBase64
            | Self::JixFromBase64
            | Self::JixToHex
            | Self::JixFromHex
            | Self::JixUrlEncode
            | Self::JixUrlDecode => 1,

            Self::Add
            | Self::Sub
            | Self::Mul
            | Self::Div
            | Self::LessThan
            | Self::BitAnd
            | Self::BitOr
            | Self::BitXor
            | Self::Seq
            | Self::DeepSeq
            | Self::Trace
            | Self::AddErrorContext
            | Self::Warn
            | Self::TraceVerbose
            | Self::UnsafeGetAttrPos
            | Self::Elem
            | Self::ElemAt
            | Self::Filter
            | Self::Map
            | Self::ConcatMap
            | Self::GenList
            | Self::Sort
            | Self::Partition
            | Self::GroupBy
            | Self::All
            | Self::Any
            | Self::ZipAttrsWith
            | Self::CatAttrs
            | Self::GetAttr
            | Self::HasAttr
            | Self::RemoveAttrs
            | Self::IntersectAttrs
            | Self::MapAttrs
            | Self::ConcatStringsSep
            | Self::Split
            | Self::Match
            | Self::HashString
            | Self::HashFile
            | Self::CompareVersions
            | Self::AppendContext
            | Self::ScopedImport
            | Self::FindFile
            | Self::ToFile
            | Self::FilterSource
            | Self::JixDeepMerge
            | Self::JixGlobMatch => 2,

            Self::FoldlStrict | Self::Substring | Self::ReplaceStrings => 3,
        }
    }
}

/// Standard Nix `derivation` wrapper built on top of `derivationStrict`.
pub const DERIVATION_NIX: &str = r#"
drvAttrs @ { outputs ? [ "out" ], ... }:
let
  strict = derivationStrict drvAttrs;
  commonAttrs = drvAttrs // (builtins.listToAttrs outputsList) //
    {
      all = map (x: x.value) outputsList;
      inherit drvAttrs;
    };
  outputToAttrListElement = outputName:
    {
      name = outputName;
      value = commonAttrs // {
        outPath = builtins.getAttr outputName strict;
        drvPath = strict.drvPath;
        type = "derivation";
        inherit outputName;
      };
    };
  outputsList = map outputToAttrListElement outputs;
in (builtins.head outputsList).value
"#;

/// Built-in `<nix/fetchurl.nix>` virtual file matching upstream Nix `corepkgs/fetchurl.nix`.
pub const FETCHURL_NIX: &str = r#"
{
  system ? "",
  url,
  hash ? "",
  md5 ? "",
  sha1 ? "",
  sha256 ? "",
  sha512 ? "",
  outputHash ?
    if hash != "" then hash
    else if sha512 != "" then sha512
    else if sha1 != "" then sha1
    else if md5 != "" then md5
    else sha256,
  outputHashAlgo ?
    if hash != "" then ""
    else if sha512 != "" then "sha512"
    else if sha1 != "" then "sha1"
    else if md5 != "" then "md5"
    else "sha256",
  executable ? false,
  unpack ? false,
  name ? baseNameOf (toString url),
  impure ? false,
}:
derivation (
  {
    builder = "builtin:fetchurl";
    outputHashMode = if unpack || executable then "recursive" else "flat";
    inherit name url executable unpack;
    system = "builtin";
    preferLocalBuild = true;
    impureEnvVars = [ "http_proxy" "https_proxy" "ftp_proxy" "all_proxy" "no_proxy" ];
    urls = [ url ];
  }
  // (if impure then { __impure = true; } else { inherit outputHashAlgo outputHash; })
)
"#;

// --- Nix hashing & store path helpers ---

const NIX_BASE32_CHARS: &[u8; 32] = b"0123456789abcdfghijklmnpqrsvwxyz";

/// Compress a hash to `target_len` bytes using Nix's XOR-folding compression.
pub fn compress_hash(hash: &[u8], target_len: usize) -> Vec<u8> {
    let mut out = vec![0u8; target_len];
    for (i, &b) in hash.iter().enumerate() {
        out[i % target_len] ^= b;
    }
    out
}

/// Encode bytes using Nix's base32 alphabet (MSB-first reversed byte order).
pub fn to_nix_base32(bytes: &[u8]) -> String {
    let len = (bytes.len() * 8 - 1) / 5 + 1;
    let mut out = String::with_capacity(len);
    for n in (0..len).rev() {
        let b = n * 5;
        let i = b / 8;
        let j = b % 8;
        let mut c = (bytes[i] >> j) as usize;
        if i + 1 < bytes.len() && j > 3 {
            c |= (bytes[i + 1] as usize) << (8 - j);
        }
        out.push(NIX_BASE32_CHARS[c & 0x1f] as char);
    }
    out
}

pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
    }
    s
}

pub fn sha512_hex(data: &[u8]) -> String {
    let digest = Sha512::digest(data);
    let mut s = String::with_capacity(128);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Compute a Nix store path: `<storeDir>/<nixbase32(compress20(sha256(fingerprint)))>-<name>`.
pub fn make_store_path(store_dir: &str, kind: &str, sha256_hex_digest: &str, name: &str) -> String {
    let fingerprint = format!("{kind}:sha256:{sha256_hex_digest}:{store_dir}:{name}");
    let digest = Sha256::digest(fingerprint.as_bytes());
    let compressed = compress_hash(&digest, 20);
    let b32 = to_nix_base32(&compressed);
    format!("{store_dir}/{b32}-{name}")
}

/// Compute `builtins.placeholder outputName` (exact Nix formula).
pub fn compute_placeholder(output_name: &str) -> String {
    let s = format!("nix-output:{output_name}");
    let digest = Sha256::digest(s.as_bytes());
    format!("/{}", to_nix_base32(&digest))
}

/// Compute a downstream content-addressed derivation output placeholder matching upstream Nix
/// (`DownstreamPlaceholder::fromSingleDerivedPathBuilt`):
/// `format!("/{}", to_nix_base32(sha256("nix-upstream-output:<drv_hash_part>:<output_path_name>")))`.
pub fn compute_ca_placeholder(drv_hash_part: &str, output_path_name: &str) -> String {
    let s = format!("nix-upstream-output:{drv_hash_part}:{output_path_name}");
    let digest = Sha256::digest(s.as_bytes());
    format!("/{}", to_nix_base32(&digest))
}

// --- Nix version splitting & comparison (`splitVersion`, `compareVersions`, `parseDrvName`) ---

/// Exact Nix `builtins.splitVersion` implementation.
pub fn split_version(s: &str) -> Vec<String> {
    let bytes = s.as_bytes();
    let mut parts = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'.' || bytes[i] == b'-' {
            i += 1;
            continue;
        }
        let start = i;
        if bytes[i].is_ascii_digit() {
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        } else {
            while i < bytes.len()
                && !bytes[i].is_ascii_digit()
                && bytes[i] != b'.'
                && bytes[i] != b'-'
            {
                i += 1;
            }
        }
        parts.push(s[start..i].to_owned());
    }
    parts
}

/// Exact Nix `builtins.compareVersions` (-1, 0, or 1).
pub fn compare_versions(a: &str, b: &str) -> i64 {
    let pa = split_version(a);
    let pb = split_version(b);
    let max_len = pa.len().max(pb.len());
    for i in 0..max_len {
        let ca = pa.get(i).map(String::as_str).unwrap_or("");
        let cb = pb.get(i).map(String::as_str).unwrap_or("");
        if ca == cb {
            continue;
        }
        if ca == "pre" && cb != "pre" {
            return -1;
        }
        if cb == "pre" && ca != "pre" {
            return 1;
        }
        let a_is_int = !ca.is_empty() && ca.bytes().all(|c| c.is_ascii_digit());
        let b_is_int = !cb.is_empty() && cb.bytes().all(|c| c.is_ascii_digit());
        if a_is_int && b_is_int {
            let na = ca.trim_start_matches('0');
            let nb = cb.trim_start_matches('0');
            match na.len().cmp(&nb.len()).then_with(|| na.cmp(nb)) {
                std::cmp::Ordering::Less => return -1,
                std::cmp::Ordering::Greater => return 1,
                std::cmp::Ordering::Equal => continue,
            }
        }
        if a_is_int {
            return 1;
        }
        if b_is_int {
            return -1;
        }
        match ca.cmp(cb) {
            std::cmp::Ordering::Less => return -1,
            std::cmp::Ordering::Greater => return 1,
            std::cmp::Ordering::Equal => {}
        }
    }
    0
}

/// Pure-Rust RFC 1321 MD5 lowercase hex digest (zero external deps, `#![forbid(unsafe_code)]`).
pub fn md5_hex(data: &[u8]) -> String {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_le_bytes());

    let (mut a0, mut b0, mut c0, mut d0): (u32, u32, u32, u32) =
        (0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476);
    for chunk in msg.as_chunks::<64>().0 {
        let mut m = [0u32; 16];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            m[i] = u32::from_le_bytes(*word);
        }
        let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = f.wrapping_add(a).wrapping_add(K[i]).wrapping_add(m[g]);
            a = d;
            d = c;
            c = b;
            b = b.wrapping_add(temp.rotate_left(S[i]));
        }
        a0 = a0.wrapping_add(a);
        b0 = b0.wrapping_add(b);
        c0 = c0.wrapping_add(c);
        d0 = d0.wrapping_add(d);
    }
    let mut out = String::with_capacity(32);
    for word in [a0, b0, c0, d0] {
        for b in word.to_le_bytes() {
            use std::fmt::Write;
            let _ = write!(out, "{b:02x}");
        }
    }
    out
}

/// Pure-Rust FIPS 180-4 SHA-1 lowercase hex digest (zero external deps, `#![forbid(unsafe_code)]`).
pub fn sha1_hex(data: &[u8]) -> String {
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut h: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
    for chunk in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 80];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5a827999u32),
                20..=39 => (b ^ c ^ d, 0x6ed9eba1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdcu32),
                _ => (b ^ c ^ d, 0xca62c1d6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    let mut out = String::with_capacity(40);
    for word in h {
        use std::fmt::Write;
        let _ = write!(out, "{word:08x}");
    }
    out
}

/// Exact Nix `builtins.parseDrvName`.
pub fn parse_drv_name(s: &str) -> (String, String) {
    let bytes = s.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'-'
            && let Some(&next) = bytes.get(i + 1)
            && !next.is_ascii_alphabetic()
        {
            return (s[..i].to_owned(), s[i + 1..].to_owned());
        }
    }
    (s.to_owned(), String::new())
}
