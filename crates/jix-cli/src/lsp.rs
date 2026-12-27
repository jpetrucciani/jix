//! Integrated Nix Language Server (`jix lsp`, JSON-RPC 2.0 over stdio).
//!
//! Powered directly by `jix-syntax`, `jix-ir`, `jix lint`, and warm `jixd`:
//! - Real-time parse, compile, `jix lint`, and live call-argument diagnostics (`publishDiagnostics`)
//! - Quick-fix code actions (`textDocument/codeAction`) for `jix lint` findings and misspelled call arguments
//! - Completions for 120+ Nix builtins, globals, keywords, local bindings, live flake/`hex`/`pkgs`/`lib` attrsets, call-site function arguments (`builtins.functionArgs`), and NixOS/Home-Manager options
//! - Rich hover documentation for builtins, local bindings, live `jixd` values/signatures, live `hex` Kubernetes YAML previews, and NixOS/Home-Manager options
//! - Semantic highlighting (`textDocument/semanticTokens/full`) distinguishing namespaces, variables, parameters, properties, functions, keywords, literals, operators, and `with`-bound macros
//! - Document symbols outline (`let` & attrset bindings)
//! - Workspace-wide symbol search (`workspace/symbol`) across `.nix` files
//! - Go-to-definition for local bindings, relative `.nix` imports, flake inputs (`flake.nix` <-> `flake.lock`), and live flake/`hex`/`pkgs` attributes (`builtins.unsafeGetAttrPos` / `meta.position`)
//! - Workspace-wide lexical & cross-file `import` references (`textDocument/references`), safe rename (`textDocument/prepareRename` & `textDocument/rename`), and type inlay hints (`textDocument/inlayHint`)
//! - In-memory TTL cache for `jixd` queries with automatic invalidation on `flake.nix` / `flake.lock` / `.jix-lsp.toml` save
//! - Document formatting (`textDocument/formatting`) via `nixfmt`/`nixpkgs-fmt`/`alejandra` or safe built-in formatter

#[path = "lsp_extras.rs"]
mod extras;
#[path = "lsp_indicators.rs"]
mod indicators;

use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use jix_arena::Interner;
use jix_ir::{GLOBAL_NAMES, compile};
use jix_syntax::{
    Ast, AttrSegment, BinaryOp, Binding, Expr, ExprId, Param, Span, StringPart, UnaryOp, parse,
};
use serde_json::{Value as Json, json};

const NIX_KEYWORDS: &[&str] = &[
    "assert", "else", "if", "in", "inherit", "let", "or", "rec", "then", "with",
];

const MAX_WORKSPACE_FILES: usize = 500;
const MAX_WORKSPACE_SYMBOLS: usize = 500;
const MAX_WORKSPACE_FILE_BYTES: u64 = 2 * 1024 * 1024;
const JIXD_CACHE_TTL: Duration = Duration::from_secs(15);
const JIXD_MAX_CACHE_ENTRIES: usize = 512;
const JIXD_MAX_TIMEOUT_MS: u64 = 2000;
const JIXD_DIAG_TIMEOUT_MS: u64 = 800;
const JIXD_INLAY_TIMEOUT_MS: u64 = 500;
#[cfg(unix)]
const JIXD_LSP_IDLE_TIMEOUT_SECS: u64 = 1800;
const HEX_YAML_PREVIEW_MAX_LINES: usize = 60;

#[derive(Clone, Copy, Debug)]
struct BuiltinDoc {
    name: &'static str,
    signature: &'static str,
    description: &'static str,
    example: &'static str,
    top_level: bool,
    is_constant: bool,
}

const BUILTIN_DOCS: &[BuiltinDoc] = &[
    // --- Core attrset & constants ---
    BuiltinDoc {
        name: "builtins",
        signature: "builtins :: AttrSet",
        description: "Attribute set containing all built-in Nix functions and constants.",
        example: "builtins.attrNames { a = 1; b = 2; }",
        top_level: true,
        is_constant: true,
    },
    BuiltinDoc {
        name: "true",
        signature: "true :: Bool",
        description: "Boolean true value.",
        example: "if true then 1 else 0",
        top_level: true,
        is_constant: true,
    },
    BuiltinDoc {
        name: "false",
        signature: "false :: Bool",
        description: "Boolean false value.",
        example: "if false then 1 else 0",
        top_level: true,
        is_constant: true,
    },
    BuiltinDoc {
        name: "null",
        signature: "null :: Null",
        description: "The null value representing absence of a value.",
        example: "builtins.isNull null",
        top_level: true,
        is_constant: true,
    },
    BuiltinDoc {
        name: "currentSystem",
        signature: "builtins.currentSystem :: String",
        description: "The Nix platform identifier of the machine performing evaluation (impure).",
        example: "builtins.currentSystem # => \"x86_64-linux\"",
        top_level: false,
        is_constant: true,
    },
    BuiltinDoc {
        name: "currentTime",
        signature: "builtins.currentTime :: Int",
        description: "Current Unix epoch time in seconds when evaluation started (impure).",
        example: "builtins.currentTime # => 1700000000",
        top_level: false,
        is_constant: true,
    },
    BuiltinDoc {
        name: "nixVersion",
        signature: "builtins.nixVersion :: String",
        description: "Version string of the Nix evaluator.",
        example: "builtins.nixVersion # => \"2.24.0\"",
        top_level: false,
        is_constant: true,
    },
    BuiltinDoc {
        name: "nixPath",
        signature: "builtins.nixPath :: [ { prefix :: String; path :: String; } ]",
        description: "List of search path entries from `NIX_PATH` and `-I` flags.",
        example: "builtins.nixPath",
        top_level: false,
        is_constant: true,
    },
    BuiltinDoc {
        name: "storeDir",
        signature: "builtins.storeDir :: String",
        description: "Path of the Nix store directory (typically `\"/nix/store\"`).",
        example: "builtins.storeDir # => \"/nix/store\"",
        top_level: false,
        is_constant: true,
    },
    BuiltinDoc {
        name: "langVersion",
        signature: "builtins.langVersion :: Int",
        description: "Integer indicating the Nix expression language version.",
        example: "builtins.langVersion # => 6",
        top_level: false,
        is_constant: true,
    },
    BuiltinDoc {
        name: "curPos",
        signature: "builtins.curPos :: { file :: String; line :: Int; column :: Int; }",
        description: "Source file, line, and column where `builtins.curPos` is evaluated.",
        example: "builtins.curPos",
        top_level: false,
        is_constant: true,
    },
    // --- Type predicates ---
    BuiltinDoc {
        name: "isNull",
        signature: "builtins.isNull :: a -> Bool",
        description: "Return `true` if the argument evaluates to `null`, otherwise `false`.",
        example: "builtins.isNull null # => true",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "isBool",
        signature: "builtins.isBool :: a -> Bool",
        description: "Return `true` if the argument evaluates to a boolean.",
        example: "builtins.isBool true # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "isInt",
        signature: "builtins.isInt :: a -> Bool",
        description: "Return `true` if the argument evaluates to an integer.",
        example: "builtins.isInt 42 # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "isFloat",
        signature: "builtins.isFloat :: a -> Bool",
        description: "Return `true` if the argument evaluates to a floating-point number.",
        example: "builtins.isFloat 3.14 # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "isString",
        signature: "builtins.isString :: a -> Bool",
        description: "Return `true` if the argument evaluates to a string.",
        example: "builtins.isString \"hello\" # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "isPath",
        signature: "builtins.isPath :: a -> Bool",
        description: "Return `true` if the argument evaluates to a path value.",
        example: "builtins.isPath ./flake.nix # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "isList",
        signature: "builtins.isList :: a -> Bool",
        description: "Return `true` if the argument evaluates to a list.",
        example: "builtins.isList [ 1 2 3 ] # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "isAttrs",
        signature: "builtins.isAttrs :: a -> Bool",
        description: "Return `true` if the argument evaluates to an attribute set.",
        example: "builtins.isAttrs { a = 1; } # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "isFunction",
        signature: "builtins.isFunction :: a -> Bool",
        description: "Return `true` if the argument evaluates to a function (lambda or primop).",
        example: "builtins.isFunction (x: x + 1) # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "typeOf",
        signature: "builtins.typeOf :: a -> String",
        description: "Return the runtime type name: `\"int\"`, `\"float\"`, `\"bool\"`, `\"string\"`, `\"path\"`, `\"null\"`, `\"set\"`, `\"list\"`, or `\"lambda\"`.",
        example: "builtins.typeOf { a = 1; } # => \"set\"",
        top_level: false,
        is_constant: false,
    },
    // --- Arithmetic & bitwise ---
    BuiltinDoc {
        name: "add",
        signature: "builtins.add :: Number -> Number -> Number",
        description: "Return the sum of two numbers (int or float).",
        example: "builtins.add 2 3 # => 5",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "sub",
        signature: "builtins.sub :: Number -> Number -> Number",
        description: "Return the difference `a - b` of two numbers.",
        example: "builtins.sub 10 4 # => 6",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "mul",
        signature: "builtins.mul :: Number -> Number -> Number",
        description: "Return the product `a * b` of two numbers.",
        example: "builtins.mul 6 7 # => 42",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "div",
        signature: "builtins.div :: Number -> Number -> Number",
        description: "Return the quotient `a / b` (truncating integer division for ints).",
        example: "builtins.div 10 3 # => 3",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "lessThan",
        signature: "builtins.lessThan :: a -> a -> Bool",
        description: "Return `true` if the first value is strictly less than the second.",
        example: "builtins.lessThan 1 2 # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "floor",
        signature: "builtins.floor :: Number -> Int",
        description: "Round a number down toward negative infinity to the nearest integer.",
        example: "builtins.floor 3.9 # => 3",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "ceil",
        signature: "builtins.ceil :: Number -> Int",
        description: "Round a number up toward positive infinity to the nearest integer.",
        example: "builtins.ceil 3.1 # => 4",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "bitAnd",
        signature: "builtins.bitAnd :: Int -> Int -> Int",
        description: "Return the bitwise AND of two 64-bit signed integers.",
        example: "builtins.bitAnd 6 3 # => 2",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "bitOr",
        signature: "builtins.bitOr :: Int -> Int -> Int",
        description: "Return the bitwise OR of two 64-bit signed integers.",
        example: "builtins.bitOr 4 2 # => 6",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "bitXor",
        signature: "builtins.bitXor :: Int -> Int -> Int",
        description: "Return the bitwise XOR of two 64-bit signed integers.",
        example: "builtins.bitXor 6 3 # => 5",
        top_level: false,
        is_constant: false,
    },
    // --- Control, errors & debugging ---
    BuiltinDoc {
        name: "throw",
        signature: "builtins.throw :: String -> a",
        description: "Abort evaluation with an error message that can be caught by `builtins.tryEval`.",
        example: "throw \"unsupported platform\"",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "abort",
        signature: "builtins.abort :: String -> a",
        description: "Uncatchably abort evaluation with an error message (cannot be caught by `tryEval`).",
        example: "abort \"fatal configuration error\"",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "tryEval",
        signature: "builtins.tryEval :: a -> { success :: Bool; value :: a; }",
        description: "Evaluate an expression shallowly (WHNF), catching `throw` and failed `assert`.",
        example: "builtins.tryEval (throw \"oops\") # => { success = false; value = false; }",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "seq",
        signature: "builtins.seq :: a -> b -> b",
        description: "Force the first argument to weak head normal form, then return the second argument.",
        example: "builtins.seq x y",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "deepSeq",
        signature: "builtins.deepSeq :: a -> b -> b",
        description: "Recursively force the first argument (lists and attrsets), then return the second.",
        example: "builtins.deepSeq { a = 1 + 2; } \"ok\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "trace",
        signature: "builtins.trace :: a -> b -> b",
        description: "Print the first argument to stderr as a trace message, then return the second argument.",
        example: "builtins.trace \"evaluating pkgs\" pkgs",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "traceVerbose",
        signature: "builtins.traceVerbose :: a -> b -> b",
        description: "Like `builtins.trace`, but only emits when `--trace-verbose` is enabled.",
        example: "builtins.traceVerbose \"debug info\" val",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "warn",
        signature: "builtins.warn :: String -> a -> a",
        description: "Emit a warning message to stderr and return the second argument.",
        example: "builtins.warn \"deprecated option\" val",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "addErrorContext",
        signature: "builtins.addErrorContext :: String -> a -> a",
        description: "Attach a context message to any evaluation error thrown while forcing the second argument.",
        example: "builtins.addErrorContext \"while evaluating module foo\" expr",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "break",
        signature: "builtins.break :: a -> a",
        description: "Return its argument unchanged (triggers debugger breakpoint when `--debugger` is active).",
        example: "builtins.break val",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "genericClosure",
        signature: "builtins.genericClosure :: { startSet :: [ { key :: a; ... } ]; operator :: ({ key :: a; ... } -> [ { key :: a; ... } ]); } -> [ { key :: a; ... } ]",
        description: "Compute the transitive closure of `startSet` under `operator`, deduplicating elements by `.key`.",
        example: "builtins.genericClosure { startSet = [ { key = 1; } ]; operator = item: if item.key < 3 then [ { key = item.key + 1; } ] else []; }",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "unsafeGetAttrPos",
        signature: "builtins.unsafeGetAttrPos :: String -> AttrSet -> { file :: String; line :: Int; column :: Int; } | Null",
        description: "Return the source position where attribute `name` was defined in `set`, or `null` if unavailable.",
        example: "builtins.unsafeGetAttrPos \"a\" { a = 1; }",
        top_level: false,
        is_constant: false,
    },
    // --- List operations ---
    BuiltinDoc {
        name: "head",
        signature: "builtins.head :: [ a ] -> a",
        description: "Return the first element of a non-empty list; aborts if the list is empty.",
        example: "builtins.head [ 1 2 3 ] # => 1",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "tail",
        signature: "builtins.tail :: [ a ] -> [ a ]",
        description: "Return all elements of a non-empty list except the first; aborts if empty.",
        example: "builtins.tail [ 1 2 3 ] # => [ 2 3 ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "length",
        signature: "builtins.length :: [ a ] -> Int",
        description: "Return the number of elements in a list.",
        example: "builtins.length [ \"a\" \"b\" ] # => 2",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "elem",
        signature: "builtins.elem :: a -> [ a ] -> Bool",
        description: "Return `true` if a value equal to `x` occurs in `list`.",
        example: "builtins.elem 2 [ 1 2 3 ] # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "elemAt",
        signature: "builtins.elemAt :: [ a ] -> Int -> a",
        description: "Return the zero-indexed `n`th element of `list`; aborts if out of bounds.",
        example: "builtins.elemAt [ \"a\" \"b\" \"c\" ] 1 # => \"b\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "filter",
        signature: "builtins.filter :: (a -> Bool) -> [ a ] -> [ a ]",
        description: "Return a list containing only the elements of `list` for which `pred x` evaluates to `true`.",
        example: "builtins.filter (x: x > 2) [ 1 2 3 4 ] # => [ 3 4 ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "map",
        signature: "builtins.map :: (a -> b) -> [ a ] -> [ b ]",
        description: "Lazily apply function `f` to every element of `list`, returning a new list.",
        example: "map (x: x * 2) [ 1 2 3 ] # => [ 2 4 6 ]",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "concatMap",
        signature: "builtins.concatMap :: (a -> [ b ]) -> [ a ] -> [ b ]",
        description: "Map a list-returning function over `list` and concatenate the resulting lists.",
        example: "builtins.concatMap (x: [ x (-x) ]) [ 1 2 ] # => [ 1 (-1) 2 (-2) ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "concatLists",
        signature: "builtins.concatLists :: [ [ a ] ] -> [ a ]",
        description: "Concatenate a list of lists into a single flat list.",
        example: "builtins.concatLists [ [ 1 2 ] [ 3 ] ] # => [ 1 2 3 ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "genList",
        signature: "builtins.genList :: (Int -> a) -> Int -> [ a ]",
        description: "Generate a list of length `n` by lazily applying `f` to indices `0 .. n - 1`.",
        example: "builtins.genList (i: i * i) 4 # => [ 0 1 4 9 ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "foldl'",
        signature: "builtins.foldl' :: (b -> a -> b) -> b -> [ a ] -> b",
        description: "Strict left fold over a list, forcing the accumulator at each step to prevent thunk buildup.",
        example: "builtins.foldl' (acc: x: acc + x) 0 [ 1 2 3 4 ] # => 10",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "sort",
        signature: "builtins.sort :: (a -> a -> Bool) -> [ a ] -> [ a ]",
        description: "Return a new list sorted using strict less-than comparator `a < b` (stable merge sort).",
        example: "builtins.sort builtins.lessThan [ 3 1 2 ] # => [ 1 2 3 ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "partition",
        signature: "builtins.partition :: (a -> Bool) -> [ a ] -> { right :: [ a ]; wrong :: [ a ]; }",
        description: "Split a list into `{ right = ...; wrong = ...; }` according to predicate `pred`.",
        example: "builtins.partition (x: x > 2) [ 1 2 3 4 ] # => { right = [ 3 4 ]; wrong = [ 1 2 ]; }",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "groupBy",
        signature: "builtins.groupBy :: (a -> String) -> [ a ] -> AttrSet",
        description: "Group list elements into an attrset of lists keyed by the string returned by `f`.",
        example: "builtins.groupBy (x: if x > 2 then \"big\" else \"small\") [ 1 3 2 ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "all",
        signature: "builtins.all :: (a -> Bool) -> [ a ] -> Bool",
        description: "Return `true` if `pred` returns `true` for every element of `list` (short-circuiting).",
        example: "builtins.all builtins.isInt [ 1 2 3 ] # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "any",
        signature: "builtins.any :: (a -> Bool) -> [ a ] -> Bool",
        description: "Return `true` if `pred` returns `true` for at least one element of `list` (short-circuiting).",
        example: "builtins.any (x: x == 2) [ 1 2 3 ] # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "zipAttrsWith",
        signature: "builtins.zipAttrsWith :: (String -> [ a ] -> b) -> [ AttrSet ] -> AttrSet",
        description: "Merge a list of attrsets by collecting values for each key into a list and applying `f name values`.",
        example: "builtins.zipAttrsWith (name: vals: vals) [ { a = 1; } { a = 2; b = 3; } ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "catAttrs",
        signature: "builtins.catAttrs :: String -> [ AttrSet ] -> [ a ]",
        description: "Collect the value of attribute `name` from every attrset in `list` that defines it.",
        example: "builtins.catAttrs \"a\" [ { a = 1; } { b = 2; } { a = 3; } ] # => [ 1 3 ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "listToAttrs",
        signature: "builtins.listToAttrs :: [ { name :: String; value :: a; } ] -> AttrSet",
        description: "Construct an attrset from a list of `{ name; value; }` pairs (earlier entries take precedence).",
        example: "builtins.listToAttrs [ { name = \"a\"; value = 1; } ] # => { a = 1; }",
        top_level: false,
        is_constant: false,
    },
    // --- Attribute sets & functions ---
    BuiltinDoc {
        name: "attrNames",
        signature: "builtins.attrNames :: AttrSet -> [ String ]",
        description: "Return the attribute names of `set` as a lexicographically sorted list of strings.",
        example: "builtins.attrNames { b = 2; a = 1; } # => [ \"a\" \"b\" ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "attrValues",
        signature: "builtins.attrValues :: AttrSet -> [ a ]",
        description: "Return the attribute values of `set` in lexicographical order of their attribute names.",
        example: "builtins.attrValues { b = 2; a = 1; } # => [ 1 2 ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "getAttr",
        signature: "builtins.getAttr :: String -> AttrSet -> a",
        description: "Select attribute `name` from `set` dynamically (equivalent to `set.${name}`).",
        example: "builtins.getAttr \"a\" { a = 1; } # => 1",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "hasAttr",
        signature: "builtins.hasAttr :: String -> AttrSet -> Bool",
        description: "Return `true` if `set` contains attribute `name` (equivalent to `set ? ${name}`).",
        example: "builtins.hasAttr \"a\" { a = 1; } # => true",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "removeAttrs",
        signature: "builtins.removeAttrs :: AttrSet -> [ String ] -> AttrSet",
        description: "Return a copy of `set` with all attribute names in `list` removed.",
        example: "removeAttrs { a = 1; b = 2; } [ \"a\" ] # => { b = 2; }",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "intersectAttrs",
        signature: "builtins.intersectAttrs :: AttrSet -> AttrSet -> AttrSet",
        description: "Return an attrset containing attributes present in both `e1` and `e2`, taking values from `e2`.",
        example: "builtins.intersectAttrs { a = 1; b = 2; } { b = 20; c = 30; } # => { b = 20; }",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "mapAttrs",
        signature: "builtins.mapAttrs :: (String -> a -> b) -> AttrSet -> AttrSet",
        description: "Lazily apply `f name value` to every attribute in `set`, returning a new attrset.",
        example: "builtins.mapAttrs (n: v: v + 1) { a = 1; b = 2; } # => { a = 2; b = 3; }",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "functionArgs",
        signature: "builtins.functionArgs :: (AttrSet -> a) -> AttrSet",
        description: "Return an attrset mapping each formal parameter of a pattern lambda to `true` if it has a default, `false` otherwise.",
        example: "builtins.functionArgs ({ a, b ? 1 }: a + b) # => { a = false; b = true; }",
        top_level: false,
        is_constant: false,
    },
    // --- Strings, regex, versions & string contexts ---
    BuiltinDoc {
        name: "stringLength",
        signature: "builtins.stringLength :: String -> Int",
        description: "Return the length of a string in bytes.",
        example: "builtins.stringLength \"hello\" # => 5",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "substring",
        signature: "builtins.substring :: Int -> Int -> String -> String",
        description: "Return the substring starting at byte index `start` of at most `len` bytes (negative `len` means to end).",
        example: "builtins.substring 1 3 \"abcdef\" # => \"bcd\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "concatStringsSep",
        signature: "builtins.concatStringsSep :: String -> [ String ] -> String",
        description: "Join a list of strings with `sep` inserted between adjacent elements.",
        example: "builtins.concatStringsSep \", \" [ \"a\" \"b\" \"c\" ] # => \"a, b, c\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "replaceStrings",
        signature: "builtins.replaceStrings :: [ String ] -> [ String ] -> String -> String",
        description: "Replace occurrences of strings in `from` with corresponding strings in `to` within `s`.",
        example: "builtins.replaceStrings [ \"foo\" ] [ \"bar\" ] \"foobar\" # => \"barbar\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "split",
        signature: "builtins.split :: String -> String -> [ String | [ String | Null ] ]",
        description: "Split a string by POSIX extended regex `regex`, alternating unmatched strings and capture-group lists.",
        example: "builtins.split \"([a-z]+)\" \"123abc456\" # => [ \"123\" [ \"abc\" ] \"456\" ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "match",
        signature: "builtins.match :: String -> String -> [ String | Null ] | Null",
        description: "Match the entire string against POSIX extended regex `regex`, returning capture groups or `null`.",
        example: "builtins.match \"([a-z]+)-([0-9]+)\" \"jix-42\" # => [ \"jix\" \"42\" ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "toString",
        signature: "builtins.toString :: a -> String",
        description: "Coerce a value (string, path, int, float, bool, null, list, or derivation/attrset with `__toString`/`outPath`) to a string.",
        example: "toString 42 # => \"42\"",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "hashString",
        signature: "builtins.hashString :: String -> String -> String",
        description: "Compute the lowercase hex cryptographic hash (`\"md5\"`, `\"sha1\"`, `\"sha256\"`, or `\"sha512\"`) of a string.",
        example: "builtins.hashString \"sha256\" \"hello\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "parseDrvName",
        signature: "builtins.parseDrvName :: String -> { name :: String; version :: String; }",
        description: "Split a derivation name like `\"hello-2.12\"` into `{ name = \"hello\"; version = \"2.12\"; }`.",
        example: "builtins.parseDrvName \"nix-2.24.0\" # => { name = \"nix\"; version = \"2.24.0\"; }",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "compareVersions",
        signature: "builtins.compareVersions :: String -> String -> Int",
        description: "Compare two Nix version strings, returning `-1` if `a < b`, `0` if equal, or `1` if `a > b`.",
        example: "builtins.compareVersions \"1.2\" \"1.10\" # => -1",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "splitVersion",
        signature: "builtins.splitVersion :: String -> [ String ]",
        description: "Split a version string into its comparable numeric and alphabetic components.",
        example: "builtins.splitVersion \"1.2.3-rc1\" # => [ \"1\" \"2\" \"3\" \"rc\" \"1\" ]",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "baseNameOf",
        signature: "builtins.baseNameOf :: (String | Path) -> String",
        description: "Return the final path component of a path or string (everything after the last `/`).",
        example: "baseNameOf /foo/bar/baz.nix # => \"baz.nix\"",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "dirOf",
        signature: "builtins.dirOf :: (String | Path) -> (String | Path)",
        description: "Return the parent directory of a path or string (preserves path type for paths).",
        example: "dirOf /foo/bar/baz.nix # => /foo/bar",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "unsafeDiscardStringContext",
        signature: "builtins.unsafeDiscardStringContext :: String -> String",
        description: "Strip store-path dependency context from a string (does not change string contents).",
        example: "builtins.unsafeDiscardStringContext drv.outPath",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "unsafeDiscardOutputDependency",
        signature: "builtins.unsafeDiscardOutputDependency :: String -> String",
        description: "Replace derivation output dependencies in a string context with `.drv` file references only.",
        example: "builtins.unsafeDiscardOutputDependency drv.drvPath",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "hasContext",
        signature: "builtins.hasContext :: String -> Bool",
        description: "Return `true` if a string carries non-empty store path dependency context.",
        example: "builtins.hasContext \"plain\" # => false",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "getContext",
        signature: "builtins.getContext :: String -> AttrSet",
        description: "Return the store path dependency context of a string as an attrset.",
        example: "builtins.getContext \"${pkgs.hello}\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "appendContext",
        signature: "builtins.appendContext :: String -> AttrSet -> String",
        description: "Attach additional store-path context entries (as returned by `getContext`) to a string.",
        example: "builtins.appendContext str (builtins.getContext other)",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "placeholder",
        signature: "builtins.placeholder :: String -> String",
        description: "Return a unique placeholder string replaced by the output path of `outputName` during derivation build.",
        example: "builtins.placeholder \"out\"",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "addDrvOutputDependencies",
        signature: "builtins.addDrvOutputDependencies :: String -> String",
        description: "Convert a `.drv` path string's context into an all-outputs dependency on that derivation.",
        example: "builtins.addDrvOutputDependencies drv.drvPath",
        top_level: false,
        is_constant: false,
    },
    // --- Serialization & hash conversion ---
    BuiltinDoc {
        name: "toJSON",
        signature: "builtins.toJSON :: a -> String",
        description: "Serialize a Nix value (strictly) to a JSON string, preserving string contexts.",
        example: "builtins.toJSON { a = [ 1 2 ]; } # => \"{\\\"a\\\":[1,2]}\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "fromJSON",
        signature: "builtins.fromJSON :: String -> a",
        description: "Parse a JSON string into the corresponding Nix value.",
        example: "builtins.fromJSON \"{\\\"x\\\": 42}\" # => { x = 42; }",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "toXML",
        signature: "builtins.toXML :: a -> String",
        description: "Serialize a Nix value to Nix's canonical XML representation.",
        example: "builtins.toXML { a = 1; }",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "fromTOML",
        signature: "builtins.fromTOML :: String -> AttrSet",
        description: "Parse a TOML string (such as `Cargo.toml`) into a Nix attribute set.",
        example: "builtins.fromTOML (builtins.readFile ./Cargo.toml)",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "convertHash",
        signature: "builtins.convertHash :: { hash :: String; hashAlgo ? :: String; toHashFormat :: String; } -> String",
        description: "Convert a hash between `\"base16\"`, `\"nix32\"`, `\"base64\"`, and `\"sri\"` formats.",
        example: "builtins.convertHash { hash = \"...\"; hashAlgo = \"sha256\"; toHashFormat = \"sri\"; }",
        top_level: false,
        is_constant: false,
    },
    // --- Filesystem, paths & imports ---
    BuiltinDoc {
        name: "import",
        signature: "builtins.import :: (Path | String) -> a",
        description: "Load, parse, and evaluate a Nix file (or `default.nix` inside a directory).",
        example: "import ./default.nix",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "scopedImport",
        signature: "builtins.scopedImport :: AttrSet -> (Path | String) -> a",
        description: "Like `import`, but evaluates the file with additional global bindings from `scope`.",
        example: "builtins.scopedImport { foo = 42; } ./expr.nix",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "pathExists",
        signature: "builtins.pathExists :: (Path | String) -> Bool",
        description: "Return `true` if `path` exists on the filesystem.",
        example: "builtins.pathExists ./flake.lock",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "readFile",
        signature: "builtins.readFile :: (Path | String) -> String",
        description: "Read the entire contents of a file and return it as a Nix string.",
        example: "builtins.readFile ./VERSION",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "readDir",
        signature: "builtins.readDir :: (Path | String) -> AttrSet",
        description: "Return an attrset mapping each directory entry name to `\"regular\"`, `\"directory\"`, `\"symlink\"`, or `\"unknown\"`.",
        example: "builtins.readDir ./src",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "readFileType",
        signature: "builtins.readFileType :: (Path | String) -> String",
        description: "Return the type of a filesystem entry (`\"regular\"`, `\"directory\"`, `\"symlink\"`, or `\"unknown\"`).",
        example: "builtins.readFileType ./flake.nix # => \"regular\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "toPath",
        signature: "builtins.toPath :: (String | Path) -> String",
        description: "Normalize an absolute path string (legacy builtin; prefer path literals or `builtins.path`).",
        example: "builtins.toPath \"/foo//bar/.\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "findFile",
        signature: "builtins.findFile :: [ { prefix :: String; path :: String; } ] -> String -> Path",
        description: "Resolve a search path name (like `<nixpkgs>`) against a `nixPath`-style search path list.",
        example: "builtins.findFile builtins.nixPath \"nixpkgs\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "getEnv",
        signature: "builtins.getEnv :: String -> String",
        description: "Return the value of environment variable `name`, or `\"\"` if unset (impure; empty in pure eval).",
        example: "builtins.getEnv \"HOME\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "hashFile",
        signature: "builtins.hashFile :: String -> (Path | String) -> String",
        description: "Compute the lowercase hex hash (`\"md5\"`, `\"sha1\"`, `\"sha256\"`, or `\"sha512\"`) of a file's contents.",
        example: "builtins.hashFile \"sha256\" ./flake.lock",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "toFile",
        signature: "builtins.toFile :: String -> String -> String",
        description: "Create a file in the Nix store with the given `name` and string `contents`, returning its store path.",
        example: "builtins.toFile \"hello.txt\" \"hello world\\n\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "path",
        signature: "builtins.path :: { path :: Path; name ? :: String; filter ? :: (String -> String -> Bool); recursive ? :: Bool; sha256 ? :: String; } -> Path",
        description: "Add a local path to the Nix store with optional store name, filter predicate, and expected hash.",
        example: "builtins.path { path = ./.; name = \"my-source\"; }",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "filterSource",
        signature: "builtins.filterSource :: (String -> String -> Bool) -> Path -> Path",
        description: "Copy `path` to the Nix store keeping only entries for which `pred path type` returns `true`.",
        example: "builtins.filterSource (p: t: baseNameOf p != \".git\") ./.",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "storePath",
        signature: "builtins.storePath :: (Path | String) -> Path",
        description: "Reference an existing path in the Nix store and attach it to string/derivation context (impure).",
        example: "builtins.storePath /nix/store/...",
        top_level: false,
        is_constant: false,
    },
    // --- Derivations, flakes & fetchers ---
    BuiltinDoc {
        name: "derivation",
        signature: "derivation :: { name :: String; system :: String; builder :: (String | Path | Derivation); ... } -> Derivation",
        description: "Construct a Nix build derivation (standard wrapper over `builtins.derivationStrict` supporting multiple outputs).",
        example: "derivation { name = \"hello\"; system = builtins.currentSystem; builder = \"/bin/sh\"; args = [ \"-c\" \"echo hi > $out\" ]; }",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "derivationStrict",
        signature: "builtins.derivationStrict :: { name :: String; system :: String; builder :: (String | Path | Derivation); ... } -> AttrSet",
        description: "Low-level primitive that instantiates a `.drv` in the Nix store and returns `{ drvPath; out; ... }`.",
        example: "builtins.derivationStrict { name = \"x\"; system = \"x86_64-linux\"; builder = \"/bin/sh\"; }",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "getFlake",
        signature: "builtins.getFlake :: String -> Flake",
        description: "Fetch and evaluate a Nix flake from a flake reference URL or local path.",
        example: "builtins.getFlake \"nixpkgs\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "fetchTarball",
        signature: "builtins.fetchTarball :: (String | { url :: String; name ? :: String; sha256 ? :: String; }) -> Path",
        description: "Download and unpack a tarball URL into the Nix store, optionally verified by `sha256`.",
        example: "builtins.fetchTarball { url = \"https://example.org/src.tar.gz\"; sha256 = \"...\"; }",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "fetchGit",
        signature: "builtins.fetchGit :: (String | { url :: String; rev ? :: String; ref ? :: String; submodules ? :: Bool; ... }) -> AttrSet",
        description: "Fetch a Git repository into the Nix store, returning `{ outPath; rev; shortRev; lastModified; ... }`.",
        example: "builtins.fetchGit { url = \"https://github.com/NixOS/nixpkgs\"; rev = \"...\"; }",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "fetchMercurial",
        signature: "builtins.fetchMercurial :: (String | { url :: String; rev ? :: String; name ? :: String; }) -> AttrSet",
        description: "Fetch a Mercurial repository into the Nix store.",
        example: "builtins.fetchMercurial { url = \"https://example.org/repo\"; rev = \"...\"; }",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "fetchTree",
        signature: "builtins.fetchTree :: (String | { type :: String; ... }) -> AttrSet",
        description: "Fetch a flake/source tree (`github`, `gitlab`, `git`, `tarball`, `path`, `file`) into the Nix store.",
        example: "builtins.fetchTree { type = \"github\"; owner = \"NixOS\"; repo = \"nixpkgs\"; }",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "fetchurl",
        signature: "builtins.fetchurl :: (String | { url :: String; name ? :: String; sha256 ? :: String; }) -> Path",
        description: "Download a single file from a URL into the Nix store during evaluation.",
        example: "builtins.fetchurl { url = \"https://example.org/file.txt\"; sha256 = \"...\"; }",
        top_level: true,
        is_constant: false,
    },
    BuiltinDoc {
        name: "fetchClosure",
        signature: "builtins.fetchClosure :: { fromStore :: String; fromPath :: String; inputAddressed ? :: Bool; toPath ? :: String; } -> Path",
        description: "Copy a store path closure from a binary cache or remote store into the local Nix store.",
        example: "builtins.fetchClosure { fromStore = \"https://cache.nixos.org\"; fromPath = \"/nix/store/...\"; }",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "parseFlakeRef",
        signature: "builtins.parseFlakeRef :: String -> AttrSet",
        description: "Parse a flake reference URL string into its structured attribute set representation.",
        example: "builtins.parseFlakeRef \"github:NixOS/nixpkgs/nixos-unstable\"",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "flakeRefToString",
        signature: "builtins.flakeRefToString :: AttrSet -> String",
        description: "Convert a structured flake reference attrset back into a canonical flake URL string.",
        example: "builtins.flakeRefToString { type = \"github\"; owner = \"NixOS\"; repo = \"nixpkgs\"; }",
        top_level: false,
        is_constant: false,
    },
    BuiltinDoc {
        name: "jix",
        signature: "builtins.jix :: AttrSet",
        description: "Native jix-only fast extensions (`toYAML`, `fromYAMLDocs`, `toTOML`, `fromCSV`, `toCSV`, `base64Encode`, `base64Decode`, `semverCompare`, `glob`, `hashString`, `urlEncode`, etc.). Guard with `builtins.jix.<fn> or <fallback>` for upstream Nix compatibility.",
        example: "(builtins.jix.toYAML or (lib.generators.toYAML { })) { hello = \"world\"; }",
        top_level: false,
        is_constant: true,
    },
];

fn lookup_builtin_doc(name: &str) -> Option<&'static BuiltinDoc> {
    BUILTIN_DOCS.iter().find(|b| b.name == name)
}

fn lookup_jix_builtin_doc(
    name: &str,
) -> Option<&'static (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
)> {
    crate::doc_cmd::JIX_BUILTIN_DOCS
        .iter()
        .find(|(n, ..)| *n == name)
}

fn format_jix_builtin_markdown(
    (name, signature, summary, example, fallback): &(
        &'static str,
        &'static str,
        &'static str,
        &'static str,
        &'static str,
    ),
) -> String {
    let mut md = format!(
        "**`builtins.jix.{name}`** *(jix native extension)*\n\n```nix\nbuiltins.jix.{name} :: {signature}\n```\n\n{summary}\n\n**Example:**\n```nix\n{example}\n```"
    );
    if !fallback.is_empty() {
        md.push_str(&format!(
            "\n\n**Upstream Nix fallback:**\n```nix\n{fallback}\n```"
        ));
    }
    md
}

fn format_builtin_markdown(doc: &BuiltinDoc, qualified: bool) -> String {
    let header = if qualified && doc.name != "builtins" {
        format!("**`builtins.{}`** *(Nix builtin)*", doc.name)
    } else {
        format!("**`{}`** *(Nix builtin)*", doc.name)
    };
    format!(
        "{header}\n\n```nix\n{}\n```\n\n{}\n\n**Example:**\n```nix\n{}\n```",
        doc.signature, doc.description, doc.example
    )
}

/// Distinguishes deterministic Nix evaluation failures (safe to negative-cache) from
/// transient daemon unavailability / warmup timeouts (never negative-cached).
#[derive(Clone, Debug, PartialEq, Eq)]
enum JixdQueryOutcome {
    Value(String),
    EvalEmpty,
    Unavailable,
}

/// In-memory TTL cache for `jixd` evaluation results so repeated hover, completion,
/// inlay-hint, and call-argument diagnostic queries respond in sub-millisecond time.
#[derive(Debug)]
struct JixdEvalCache {
    ttl: Duration,
    entries: HashMap<String, (Instant, Option<String>)>,
}

impl JixdEvalCache {
    fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            entries: HashMap::new(),
        }
    }

    fn with_default_ttl() -> Self {
        Self::new(JIXD_CACHE_TTL)
    }

    fn get_at(&mut self, key: &str, now: Instant) -> Option<Option<String>> {
        if let Some((ts, val)) = self.entries.get(key) {
            if now.saturating_duration_since(*ts) < self.ttl {
                return Some(val.clone());
            }
            self.entries.remove(key);
        }
        None
    }

    fn insert_at(&mut self, key: String, val: Option<String>, now: Instant) {
        if self.entries.len() >= JIXD_MAX_CACHE_ENTRIES && !self.entries.contains_key(&key) {
            let ttl = self.ttl;
            self.entries
                .retain(|_, (ts, _)| now.saturating_duration_since(*ts) < ttl);
            if self.entries.len() >= JIXD_MAX_CACHE_ENTRIES {
                self.entries.clear();
            }
        }
        self.entries.insert(key, (now, val));
    }

    #[cfg(test)]
    fn get_or_eval_at<F>(&mut self, key: &str, now: Instant, eval_fn: F) -> Option<String>
    where
        F: FnOnce() -> Option<String>,
    {
        if let Some(hit) = self.get_at(key, now) {
            return hit;
        }
        let val = eval_fn();
        self.insert_at(key.to_owned(), val.clone(), now);
        val
    }

    fn get_or_eval_outcome_at<F>(&mut self, key: &str, now: Instant, eval_fn: F) -> Option<String>
    where
        F: FnOnce() -> JixdQueryOutcome,
    {
        if let Some(hit) = self.get_at(key, now) {
            return hit;
        }
        match eval_fn() {
            JixdQueryOutcome::Value(v) => {
                self.insert_at(key.to_owned(), Some(v.clone()), now);
                Some(v)
            }
            JixdQueryOutcome::EvalEmpty => {
                self.insert_at(key.to_owned(), None, now);
                None
            }
            JixdQueryOutcome::Unavailable => None,
        }
    }

    #[cfg(unix)]
    fn get_or_eval_outcome<F>(&mut self, key: &str, eval_fn: F) -> Option<String>
    where
        F: FnOnce() -> JixdQueryOutcome,
    {
        self.get_or_eval_outcome_at(key, Instant::now(), eval_fn)
    }

    fn invalidate_all(&mut self) {
        self.entries.clear();
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

#[derive(Clone, Copy, Debug)]
struct LspOptions {
    auto_start_daemon: bool,
}

fn lsp_auto_daemon_enabled_from_val(val: Option<&str>) -> bool {
    !matches!(
        val.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

fn lsp_auto_daemon_enabled() -> bool {
    let val = std::env::var("JIX_LSP_NO_DAEMON").ok();
    lsp_auto_daemon_enabled_from_val(val.as_deref())
}

#[cfg(unix)]
fn spawn_autostart_jixd_with_progress(
    workspace_roots: &[PathBuf],
    runtime_settings: &extras::LspRuntimeSettings,
    writer: Option<Arc<Mutex<Box<dyn Write + Send>>>>,
    client_supports_progress: bool,
) -> Option<String> {
    let sock = crate::eval_daemon::default_socket_path();
    if sock.exists() && std::os::unix::net::UnixStream::connect(&sock).is_ok() {
        return None;
    }
    let (file_cfg, config_dir) = load_lsp_config(None, workspace_roots);
    let lsp_config = extras::merge_lsp_config(file_cfg, runtime_settings);
    let flake_ref = discover_flake_ref(None, workspace_roots, &lsp_config, config_dir.as_deref());
    let summary = match flake_ref.as_deref() {
        Some(fref) => format!(
            "jix-lsp: auto-starting jixd (idle timeout: {}m, prewarming {fref})",
            JIXD_LSP_IDLE_TIMEOUT_SECS / 60
        ),
        None => format!(
            "jix-lsp: auto-starting jixd (idle timeout: {}m)",
            JIXD_LSP_IDLE_TIMEOUT_SECS / 60
        ),
    };
    let sock_bg = sock;
    let flake_bg = flake_ref;
    std::thread::spawn(move || {
        let token = "jixd-warmup";
        if client_supports_progress
            && let Some(ref w) = writer
            && let Ok(mut guard) = w.lock()
        {
            let _ = write_rpc_message(
                &mut *guard,
                &json!({
                    "jsonrpc": "2.0",
                    "id": "jix-progress-create",
                    "method": "window/workDoneProgress/create",
                    "params": { "token": token }
                }),
            );
            let title = if flake_bg.is_some() {
                "Warming flake in jixd"
            } else {
                "Starting jixd"
            };
            let _ = write_rpc_message(
                &mut *guard,
                &json!({
                    "jsonrpc": "2.0",
                    "method": "$/progress",
                    "params": {
                        "token": token,
                        "value": {
                            "kind": "begin",
                            "title": title,
                            "cancellable": false
                        }
                    }
                }),
            );
        }

        let spawned = crate::eval_daemon::unix::spawn_daemon_background(
            &sock_bg,
            flake_bg.as_deref(),
            JIXD_LSP_IDLE_TIMEOUT_SECS,
        );

        if client_supports_progress && let Some(ref w) = writer {
            let mut ready = false;
            if spawned {
                let deadline = Instant::now() + Duration::from_secs(30);
                while Instant::now() < deadline {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    let step_timeout = remaining.min(Duration::from_secs(1));
                    if step_timeout.is_zero() {
                        break;
                    }
                    if matches!(
                        crate::eval_daemon::unix::send_request_with_timeout(
                            &sock_bg,
                            &crate::eval_daemon::DaemonRequest::Ping,
                            step_timeout,
                        ),
                        Ok(crate::eval_daemon::DaemonResponse::Pong { .. })
                    ) {
                        ready = true;
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(150));
                }
            }
            if let Ok(mut guard) = w.lock() {
                let end_msg = if ready {
                    "jixd ready"
                } else {
                    "jixd warming in background"
                };
                let _ = write_rpc_message(
                    &mut *guard,
                    &json!({
                        "jsonrpc": "2.0",
                        "method": "$/progress",
                        "params": {
                            "token": token,
                            "value": {
                                "kind": "end",
                                "message": end_msg
                            }
                        }
                    }),
                );
            }
        }
    });
    Some(summary)
}

#[cfg(not(unix))]
fn spawn_autostart_jixd_with_progress(
    _workspace_roots: &[PathBuf],
    _runtime_settings: &extras::LspRuntimeSettings,
    _writer: Option<Arc<Mutex<Box<dyn Write + Send>>>>,
    _client_supports_progress: bool,
) -> Option<String> {
    None
}

fn should_invalidate_cache_for_uri(uri: &str) -> bool {
    let fname = uri_to_path(uri)
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .or_else(|| uri.rsplit('/').next().map(str::to_owned));
    matches!(
        fname.as_deref(),
        Some("flake.nix" | "flake.lock" | ".jix-lsp.toml")
    )
}

struct LiveDiagJob {
    uri: String,
    version: u64,
    text: String,
    workspace_roots: Vec<PathBuf>,
    runtime_settings: extras::LspRuntimeSettings,
}

fn canonical_rpc_id(id: &Json) -> String {
    id.to_string()
}

pub fn run_lsp() -> ExitCode {
    let writer: Arc<Mutex<Box<dyn Write + Send>>> = Arc::new(Mutex::new(Box::new(io::stdout())));
    let cancelled_ids: Arc<Mutex<HashSet<String>>> = Arc::new(Mutex::new(HashSet::new()));
    let doc_versions: Arc<Mutex<HashMap<String, u64>>> = Arc::new(Mutex::new(HashMap::new()));

    // Dedicated stdin reader thread: intercepts `$/cancelRequest` immediately and bumps
    // document versions so queued `jixd` requests & debounced diagnostics can bail early.
    let (msg_tx, msg_rx) = mpsc::channel::<Json>();
    let cancel_reader = Arc::clone(&cancelled_ids);
    let versions_reader = Arc::clone(&doc_versions);
    std::thread::spawn(move || {
        let stdin = io::stdin();
        let mut reader = BufReader::new(stdin.lock());
        while let Some(msg) = read_rpc_message(&mut reader) {
            let method = msg.get("method").and_then(Json::as_str).unwrap_or("");
            if method == "$/cancelRequest"
                && let Some(cid) = msg.pointer("/params/id")
                && let Ok(mut set) = cancel_reader.lock()
            {
                if set.len() >= 1024 {
                    set.clear();
                }
                set.insert(canonical_rpc_id(cid));
            }
            if matches!(
                method,
                "textDocument/didOpen" | "textDocument/didChange" | "textDocument/didClose"
            ) && let Some(uri) = msg
                .pointer("/params/textDocument/uri")
                .and_then(Json::as_str)
                && let Ok(mut map) = versions_reader.lock()
            {
                let entry = map.entry(uri.to_owned()).or_insert(0);
                *entry = entry.wrapping_add(1);
            }
            if msg_tx.send(msg).is_err() {
                break;
            }
        }
    });

    // Dedicated debounced live-diagnostics worker thread (keeps `didChange` typing instant!).
    // Coalesces bursts PER URI (so rapid edits across multiple files never drop an earlier URI's
    // diagnostics) and re-checks `doc_versions` WHILE holding `writer_diag.lock()` so a stale
    // background result can never publish after `textDocument/didClose` (verified by
    // `tla/LspDiagnostics.tla`).
    let (diag_tx, diag_rx) = mpsc::channel::<LiveDiagJob>();
    let writer_diag = Arc::clone(&writer);
    let versions_diag = Arc::clone(&doc_versions);
    std::thread::spawn(move || {
        let mut bg_cache = JixdEvalCache::with_default_ttl();
        while let Ok(first_job) = diag_rx.recv() {
            // Debounce 200ms and coalesce bursts of rapid edits per URI (keeping the latest job
            // for every distinct URI in the burst).
            std::thread::sleep(Duration::from_millis(200));
            let mut batch: std::collections::BTreeMap<String, LiveDiagJob> =
                std::collections::BTreeMap::new();
            batch.insert(first_job.uri.clone(), first_job);
            while let Ok(newer) = diag_rx.try_recv() {
                batch.insert(newer.uri.clone(), newer);
            }
            for (_uri, job) in batch {
                let current_ver = versions_diag
                    .lock()
                    .ok()
                    .and_then(|m| m.get(&job.uri).copied())
                    .unwrap_or(0);
                if current_ver != job.version {
                    continue;
                }
                let diags = collect_diagnostics_for_doc_with_settings(
                    &mut bg_cache,
                    &job.uri,
                    &job.workspace_roots,
                    &job.runtime_settings,
                    &job.text,
                    true,
                );
                // Lock order: `writer_diag` -> `versions_diag` (matches main loop's `writer` lock)
                // so version check + `publishDiagnostics` are atomic with `didClose` / `didChange`.
                if let Ok(mut guard) = writer_diag.lock() {
                    let after_ver = versions_diag
                        .lock()
                        .ok()
                        .and_then(|m| m.get(&job.uri).copied())
                        .unwrap_or(0);
                    if after_ver != job.version {
                        continue;
                    }
                    let _ = write_rpc_message(
                        &mut *guard,
                        &json!({
                            "jsonrpc": "2.0",
                            "method": "textDocument/publishDiagnostics",
                            "params": { "uri": job.uri, "diagnostics": diags }
                        }),
                    );
                }
            }
        }
    });

    let opts = LspOptions {
        auto_start_daemon: lsp_auto_daemon_enabled(),
    };
    let mut state = LspServerState::new(opts);
    state.shared_writer = Some(Arc::clone(&writer));
    state.cancelled_ids = Some(Arc::clone(&cancelled_ids));
    state.doc_versions = Some(Arc::clone(&doc_versions));
    state.live_diag_tx = Some(diag_tx);

    while let Ok(msg) = msg_rx.recv() {
        let exit = {
            let Ok(mut guard) = writer.lock() else {
                break;
            };
            state.handle_message(&msg, &mut *guard)
        };
        if let Some(code) = exit {
            return code;
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
fn run_lsp_io(reader: &mut impl BufRead, writer: &mut impl Write) -> ExitCode {
    run_lsp_io_with_options(
        reader,
        writer,
        LspOptions {
            auto_start_daemon: false,
        },
    )
}

#[cfg(test)]
fn run_lsp_io_with_options(
    reader: &mut impl BufRead,
    writer: &mut impl Write,
    opts: LspOptions,
) -> ExitCode {
    let mut state = LspServerState::new(opts);
    while let Some(msg) = read_rpc_message(reader) {
        if let Some(code) = state.handle_message(&msg, writer) {
            return code;
        }
    }
    ExitCode::SUCCESS
}

struct LspServerState {
    opts: LspOptions,
    docs: HashMap<String, String>,
    workspace_roots: Vec<PathBuf>,
    runtime_settings: extras::LspRuntimeSettings,
    jixd_cache: JixdEvalCache,
    shutdown_requested: bool,
    autostart_triggered: bool,
    client_supports_progress: bool,
    client_supports_watched_files_reg: bool,
    shared_writer: Option<Arc<Mutex<Box<dyn Write + Send>>>>,
    cancelled_ids: Option<Arc<Mutex<HashSet<String>>>>,
    sync_cancelled_ids: HashSet<String>,
    doc_versions: Option<Arc<Mutex<HashMap<String, u64>>>>,
    live_diag_tx: Option<mpsc::Sender<LiveDiagJob>>,
}

impl LspServerState {
    fn new(opts: LspOptions) -> Self {
        Self {
            opts,
            docs: HashMap::new(),
            workspace_roots: Vec::new(),
            runtime_settings: extras::LspRuntimeSettings::default(),
            jixd_cache: JixdEvalCache::with_default_ttl(),
            shutdown_requested: false,
            autostart_triggered: false,
            client_supports_progress: false,
            client_supports_watched_files_reg: false,
            shared_writer: None,
            cancelled_ids: None,
            sync_cancelled_ids: HashSet::new(),
            doc_versions: None,
            live_diag_tx: None,
        }
    }

    fn take_cancelled(&mut self, id: &Json) -> bool {
        let key = canonical_rpc_id(id);
        if self.sync_cancelled_ids.remove(&key) {
            return true;
        }
        if let Some(ref set) = self.cancelled_ids
            && let Ok(mut guard) = set.lock()
        {
            return guard.remove(&key);
        }
        false
    }

    fn publish_doc_diagnostics(&mut self, writer: &mut dyn Write, uri: &str, text: &str) {
        if let Some(ref tx) = self.live_diag_tx {
            // Instant static diagnostics on the main loop (<1ms), followed by debounced live `jixd` checks.
            let static_diags = collect_diagnostics_for_doc_with_settings(
                &mut self.jixd_cache,
                uri,
                &self.workspace_roots,
                &self.runtime_settings,
                text,
                false,
            );
            let _ = write_rpc_message(
                writer,
                &json!({
                    "jsonrpc": "2.0",
                    "method": "textDocument/publishDiagnostics",
                    "params": { "uri": uri, "diagnostics": static_diags }
                }),
            );
            let version = self
                .doc_versions
                .as_ref()
                .and_then(|m| m.lock().ok())
                .and_then(|m| m.get(uri).copied())
                .unwrap_or(0);
            let _ = tx.send(LiveDiagJob {
                uri: uri.to_owned(),
                version,
                text: text.to_owned(),
                workspace_roots: self.workspace_roots.clone(),
                runtime_settings: self.runtime_settings.clone(),
            });
        } else {
            let diags = collect_diagnostics_for_doc_with_settings(
                &mut self.jixd_cache,
                uri,
                &self.workspace_roots,
                &self.runtime_settings,
                text,
                true,
            );
            let _ = write_rpc_message(
                writer,
                &json!({
                    "jsonrpc": "2.0",
                    "method": "textDocument/publishDiagnostics",
                    "params": { "uri": uri, "diagnostics": diags }
                }),
            );
        }
    }

    fn handle_message(&mut self, msg: &Json, writer: &mut dyn Write) -> Option<ExitCode> {
        // Ignore incoming JSON-RPC responses from the client (e.g. replies to our
        // `window/workDoneProgress/create` or `client/registerCapability` requests).
        let method = msg.get("method").and_then(Json::as_str)?;
        let id = msg.get("id").cloned();

        // Respond immediately with LSP RequestCancelled (-32800) if cancelled in flight.
        if method != "initialize"
            && method != "shutdown"
            && let Some(ref req_id) = id
            && self.take_cancelled(req_id)
        {
            let _ = write_rpc_message(
                writer,
                &json!({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": { "code": -32800, "message": "request cancelled" }
                }),
            );
            return None;
        }

        match method {
            "initialize" => {
                self.workspace_roots = extract_workspace_roots(msg);
                if let Some(init_opts) = msg.pointer("/params/initializationOptions") {
                    self.runtime_settings = extras::parse_lsp_settings_json(init_opts);
                }
                self.client_supports_progress = msg
                    .pointer("/params/capabilities/window/workDoneProgress")
                    .and_then(Json::as_bool)
                    .unwrap_or(false);
                self.client_supports_watched_files_reg = msg
                    .pointer(
                        "/params/capabilities/workspace/didChangeWatchedFiles/dynamicRegistration",
                    )
                    .and_then(Json::as_bool)
                    .unwrap_or(false);

                let resp = json!({
                    "jsonrpc": "2.0",
                    "id": id,
                    "result": {
                        "serverInfo": {
                            "name": "jix-lsp",
                            "version": env!("CARGO_PKG_VERSION")
                        },
                        "capabilities": {
                            "textDocumentSync": {
                                "openClose": true,
                                "change": 2,
                                "save": true
                            },
                            "workspace": {
                                "workspaceFolders": {
                                    "supported": true,
                                    "changeNotifications": true
                                }
                            },
                            "hoverProvider": true,
                            "definitionProvider": true,
                            "referencesProvider": true,
                            "documentHighlightProvider": true,
                            "signatureHelpProvider": {
                                "triggerCharacters": [" ", "("]
                            },
                            "foldingRangeProvider": true,
                            "selectionRangeProvider": true,
                            "documentLinkProvider": {
                                "resolveProvider": false
                            },
                            "colorProvider": true,
                            "codeLensProvider": {
                                "resolveProvider": false
                            },
                            "executeCommandProvider": {
                                "commands": [
                                    "jix.fixHash",
                                    "jix.evalTarget",
                                    "jix.buildTarget",
                                    "jix.profileTarget",
                                    "jix.whyRebuildTarget"
                                ]
                            },
                            "renameProvider": {
                                "prepareProvider": true
                            },
                            "inlayHintProvider": {
                                "resolveProvider": true
                            },
                            "documentSymbolProvider": true,
                            "documentFormattingProvider": true,
                            "workspaceSymbolProvider": true,
                            "codeActionProvider": true,
                            "semanticTokensProvider": semantic_tokens_provider_json(),
                            "completionProvider": {
                                "triggerCharacters": [".", ":", "/"]
                            }
                        }
                    }
                });
                let _ = write_rpc_message(writer, &resp);
            }
            "initialized" => {
                if self.client_supports_watched_files_reg {
                    let _ = write_rpc_message(
                        writer,
                        &extras::make_watch_files_registration_request("jix-watch-files"),
                    );
                }
                let should_autostart = !self.autostart_triggered
                    && self.opts.auto_start_daemon
                    && self.runtime_settings.auto_start_daemon != Some(false);
                if should_autostart {
                    self.autostart_triggered = true;
                    if let Some(log_msg) = spawn_autostart_jixd_with_progress(
                        &self.workspace_roots,
                        &self.runtime_settings,
                        self.shared_writer.clone(),
                        self.client_supports_progress,
                    ) {
                        let notif = json!({
                            "jsonrpc": "2.0",
                            "method": "window/logMessage",
                            "params": { "type": 3, "message": log_msg }
                        });
                        let _ = write_rpc_message(writer, &notif);
                    }
                }
            }
            "$/cancelRequest" => {
                if let Some(cid) = msg.pointer("/params/id") {
                    self.sync_cancelled_ids.insert(canonical_rpc_id(cid));
                }
            }
            "$/setTrace" => {}
            "workspace/didChangeConfiguration" => {
                if let Some(settings) = msg.pointer("/params/settings") {
                    self.runtime_settings = extras::parse_lsp_settings_json(settings);
                    self.jixd_cache.invalidate_all();
                }
            }
            "workspace/didChangeWorkspaceFolders" => {
                if let Some(removed) = msg
                    .pointer("/params/event/removed")
                    .and_then(Json::as_array)
                {
                    let removed_paths: HashSet<PathBuf> = removed
                        .iter()
                        .filter_map(|f| f.get("uri").and_then(Json::as_str))
                        .filter_map(uri_to_path)
                        .collect();
                    self.workspace_roots.retain(|p| !removed_paths.contains(p));
                }
                if let Some(added) = msg.pointer("/params/event/added").and_then(Json::as_array) {
                    for f in added {
                        if let Some(uri) = f.get("uri").and_then(Json::as_str)
                            && let Some(p) = uri_to_path(uri)
                            && !self.workspace_roots.contains(&p)
                        {
                            self.workspace_roots.push(p);
                        }
                    }
                }
                self.jixd_cache.invalidate_all();
            }
            "workspace/didChangeWatchedFiles" => {
                if let Some(changes) = msg.pointer("/params/changes").and_then(Json::as_array)
                    && changes.iter().any(|c| {
                        c.get("uri")
                            .and_then(Json::as_str)
                            .is_some_and(should_invalidate_cache_for_uri)
                    })
                {
                    self.jixd_cache.invalidate_all();
                }
            }
            "shutdown" => {
                self.shutdown_requested = true;
                if let Some(req_id) = id {
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": Json::Null }),
                    );
                }
            }
            "exit" => {
                return Some(if self.shutdown_requested {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                });
            }
            "textDocument/didOpen" => {
                if let Some(td) = msg.pointer("/params/textDocument")
                    && let (Some(uri), Some(text)) = (
                        td.get("uri").and_then(Json::as_str),
                        td.get("text").and_then(Json::as_str),
                    )
                {
                    self.docs.insert(uri.to_owned(), text.to_owned());
                    self.publish_doc_diagnostics(writer, uri, text);
                }
            }
            "textDocument/didChange" => {
                if let Some(uri) = msg
                    .pointer("/params/textDocument/uri")
                    .and_then(Json::as_str)
                    && let Some(changes) = msg
                        .pointer("/params/contentChanges")
                        .and_then(Json::as_array)
                    && !changes.is_empty()
                {
                    let current = self.docs.get(uri).map(String::as_str).unwrap_or("");
                    let updated = extras::apply_content_changes(current, changes);
                    self.docs.insert(uri.to_owned(), updated.clone());
                    self.publish_doc_diagnostics(writer, uri, &updated);
                }
            }
            "textDocument/didSave" => {
                if let Some(uri) = msg
                    .pointer("/params/textDocument/uri")
                    .and_then(Json::as_str)
                {
                    if should_invalidate_cache_for_uri(uri) {
                        self.jixd_cache.invalidate_all();
                    }
                    if let Some(text) = msg.pointer("/params/text").and_then(Json::as_str) {
                        self.docs.insert(uri.to_owned(), text.to_owned());
                        self.publish_doc_diagnostics(writer, uri, text);
                    }
                }
            }
            "textDocument/didClose" => {
                if let Some(uri) = msg
                    .pointer("/params/textDocument/uri")
                    .and_then(Json::as_str)
                {
                    self.docs.remove(uri);
                    let notif = json!({
                        "jsonrpc": "2.0",
                        "method": "textDocument/publishDiagnostics",
                        "params": { "uri": uri, "diagnostics": [] }
                    });
                    let _ = write_rpc_message(writer, &notif);
                }
            }
            "textDocument/documentSymbol" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let symbols = self
                        .docs
                        .get(uri)
                        .map(|t| collect_document_symbols(t))
                        .unwrap_or_default();
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": symbols }),
                    );
                }
            }
            "workspace/symbol" => {
                if let Some(req_id) = id {
                    let query = msg
                        .pointer("/params/query")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let symbols =
                        collect_workspace_symbols(&self.workspace_roots, &self.docs, query);
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": symbols }),
                    );
                }
            }
            "textDocument/formatting" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let edits = self
                        .docs
                        .get(uri)
                        .map(|t| {
                            extras::format_document_with_setting(
                                t,
                                self.runtime_settings.formatter.as_deref(),
                            )
                        })
                        .unwrap_or_default();
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": edits }),
                    );
                }
            }
            "textDocument/completion" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let line = msg
                        .pointer("/params/position/line")
                        .and_then(Json::as_u64)
                        .map(|n| n as usize);
                    let col = msg
                        .pointer("/params/position/character")
                        .and_then(Json::as_u64)
                        .map(|n| n as usize);
                    let items = build_completions_for_doc_with_settings(
                        &mut self.jixd_cache,
                        uri,
                        &self.workspace_roots,
                        &self.runtime_settings,
                        &self.docs,
                        self.docs.get(uri).map(String::as_str),
                        line,
                        col,
                    );
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": items }),
                    );
                }
            }
            "textDocument/hover" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let line = msg
                        .pointer("/params/position/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let col = msg
                        .pointer("/params/position/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let hover = self
                        .docs
                        .get(uri)
                        .and_then(|t| {
                            compute_hover_with_docs(
                                &mut self.jixd_cache,
                                uri,
                                &self.workspace_roots,
                                &self.runtime_settings,
                                &self.docs,
                                t,
                                line,
                                col,
                            )
                        })
                        .unwrap_or(Json::Null);
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": hover }),
                    );
                }
            }
            "textDocument/definition" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let line = msg
                        .pointer("/params/position/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let col = msg
                        .pointer("/params/position/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let loc = self
                        .docs
                        .get(uri)
                        .and_then(|t| {
                            compute_definition_with_docs(
                                &mut self.jixd_cache,
                                uri,
                                &self.workspace_roots,
                                &self.runtime_settings,
                                &self.docs,
                                t,
                                line,
                                col,
                            )
                        })
                        .unwrap_or(Json::Null);
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": loc }),
                    );
                }
            }
            "textDocument/documentHighlight" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let line = msg
                        .pointer("/params/position/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let col = msg
                        .pointer("/params/position/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let highlights = self
                        .docs
                        .get(uri)
                        .map(|t| extras::compute_document_highlights(t, line, col))
                        .unwrap_or_default();
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": highlights }),
                    );
                }
            }
            "textDocument/signatureHelp" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let line = msg
                        .pointer("/params/position/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let col = msg
                        .pointer("/params/position/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let sig = self
                        .docs
                        .get(uri)
                        .and_then(|t| {
                            extras::compute_signature_help(
                                &mut self.jixd_cache,
                                uri,
                                &self.workspace_roots,
                                &self.runtime_settings,
                                t,
                                line,
                                col,
                            )
                        })
                        .unwrap_or(Json::Null);
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": sig }),
                    );
                }
            }
            "textDocument/foldingRange" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let ranges = self
                        .docs
                        .get(uri)
                        .map(|t| extras::compute_folding_ranges(t))
                        .unwrap_or_default();
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": ranges }),
                    );
                }
            }
            "textDocument/selectionRange" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let positions: Vec<(usize, usize)> = msg
                        .pointer("/params/positions")
                        .and_then(Json::as_array)
                        .map(|arr| {
                            arr.iter()
                                .map(|p| {
                                    (
                                        p.get("line").and_then(Json::as_u64).unwrap_or(0) as usize,
                                        p.get("character").and_then(Json::as_u64).unwrap_or(0)
                                            as usize,
                                    )
                                })
                                .collect()
                        })
                        .unwrap_or_default();
                    let ranges = self
                        .docs
                        .get(uri)
                        .map(|t| extras::compute_selection_ranges(t, &positions))
                        .unwrap_or_default();
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": ranges }),
                    );
                }
            }
            "textDocument/documentLink" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let links = self
                        .docs
                        .get(uri)
                        .map(|t| extras::compute_document_links(uri, t))
                        .unwrap_or_default();
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": links }),
                    );
                }
            }
            "textDocument/documentColor" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let colors = if self.runtime_settings.color_swatches == Some(false) {
                        Vec::new()
                    } else {
                        self.docs
                            .get(uri)
                            .map(|t| indicators::compute_document_colors(t))
                            .unwrap_or_default()
                    };
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": colors }),
                    );
                }
            }
            "textDocument/colorPresentation" => {
                if let Some(req_id) = id {
                    let range = msg.pointer("/params/range").cloned().unwrap_or(Json::Null);
                    let r = msg
                        .pointer("/params/color/red")
                        .and_then(Json::as_f64)
                        .unwrap_or(0.0);
                    let g = msg
                        .pointer("/params/color/green")
                        .and_then(Json::as_f64)
                        .unwrap_or(0.0);
                    let b = msg
                        .pointer("/params/color/blue")
                        .and_then(Json::as_f64)
                        .unwrap_or(0.0);
                    let a = msg
                        .pointer("/params/color/alpha")
                        .and_then(Json::as_f64)
                        .unwrap_or(1.0);
                    let pres = indicators::compute_color_presentations(&range, r, g, b, a);
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": pres }),
                    );
                }
            }
            "textDocument/codeLens" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let lenses = if self.runtime_settings.code_lens == Some(false) {
                        Vec::new()
                    } else {
                        self.docs
                            .get(uri)
                            .map(|t| indicators::compute_code_lenses(uri, t))
                            .unwrap_or_default()
                    };
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": lenses }),
                    );
                }
            }
            "inlayHint/resolve" => {
                if let Some(req_id) = id {
                    let hint = msg.get("params").cloned().unwrap_or(Json::Null);
                    let resolved = indicators::resolve_inlay_hint(hint, &self.docs);
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": resolved }),
                    );
                }
            }
            "workspace/executeCommand" => {
                if let Some(req_id) = id {
                    let cmd = msg
                        .pointer("/params/command")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let args = msg.pointer("/params/arguments").and_then(Json::as_array);
                    let progress_title = match cmd {
                        "jix.fixHash" => Some("jix fix-hash: computing hash…"),
                        "jix.evalTarget" => Some("jix eval: evaluating target…"),
                        "jix.buildTarget" => Some("jix build: building target…"),
                        "jix.profileTarget" => Some("jix eval --profile: profiling target…"),
                        "jix.whyRebuildTarget" => Some("jix why-rebuild: analyzing rebuild cause…"),
                        _ => None,
                    };
                    let progress_token = format!("jix-cmd-{cmd}-{}", canonical_rpc_id(&req_id));
                    if let Some(title) = progress_title
                        && self.client_supports_progress
                    {
                        let _ = write_rpc_message(
                            writer,
                            &json!({
                                "jsonrpc": "2.0",
                                "id": format!("jix-progress-create-{progress_token}"),
                                "method": "window/workDoneProgress/create",
                                "params": { "token": progress_token }
                            }),
                        );
                        let _ = write_rpc_message(
                            writer,
                            &json!({
                                "jsonrpc": "2.0",
                                "method": "$/progress",
                                "params": {
                                    "token": progress_token,
                                    "value": { "kind": "begin", "title": title }
                                }
                            }),
                        );
                    }
                    let outcome = match cmd {
                        "jix.fixHash" => {
                            Some(extras::execute_fix_hash_command(args.map(Vec::as_slice)))
                        }
                        "jix.evalTarget" => Some(indicators::execute_eval_target_command(
                            args.map(Vec::as_slice),
                        )),
                        "jix.buildTarget" => Some(indicators::execute_build_target_command(
                            args.map(Vec::as_slice),
                        )),
                        "jix.profileTarget" => Some(indicators::execute_profile_target_command(
                            args.map(Vec::as_slice),
                        )),
                        "jix.whyRebuildTarget" => Some(
                            indicators::execute_why_rebuild_target_command(args.map(Vec::as_slice)),
                        ),
                        _ => None,
                    };
                    if progress_title.is_some() && self.client_supports_progress {
                        let _ = write_rpc_message(
                            writer,
                            &json!({
                                "jsonrpc": "2.0",
                                "method": "$/progress",
                                "params": {
                                    "token": progress_token,
                                    "value": { "kind": "end" }
                                }
                            }),
                        );
                    }
                    if let Some((msg_type, message)) = outcome {
                        let _ = write_rpc_message(
                            writer,
                            &json!({
                                "jsonrpc": "2.0",
                                "method": "window/showMessage",
                                "params": { "type": msg_type, "message": message }
                            }),
                        );
                    }
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": Json::Null }),
                    );
                }
            }
            "textDocument/references" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let line = msg
                        .pointer("/params/position/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let col = msg
                        .pointer("/params/position/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let include_declaration = msg
                        .pointer("/params/context/includeDeclaration")
                        .and_then(Json::as_bool)
                        .unwrap_or(true);
                    let refs = self
                        .docs
                        .get(uri)
                        .map(|t| {
                            compute_references_in_workspace(
                                uri,
                                t,
                                line,
                                col,
                                include_declaration,
                                &self.workspace_roots,
                                &self.docs,
                            )
                        })
                        .unwrap_or_default();
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": refs }),
                    );
                }
            }
            "textDocument/prepareRename" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let line = msg
                        .pointer("/params/position/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let col = msg
                        .pointer("/params/position/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let prep = self
                        .docs
                        .get(uri)
                        .and_then(|t| compute_prepare_rename(t, line, col))
                        .unwrap_or(Json::Null);
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": prep }),
                    );
                }
            }
            "textDocument/rename" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let line = msg
                        .pointer("/params/position/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let col = msg
                        .pointer("/params/position/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let new_name = msg
                        .pointer("/params/newName")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let resp = match self.docs.get(uri).map(|t| {
                        compute_rename_in_workspace(
                            uri,
                            t,
                            line,
                            col,
                            new_name,
                            &self.workspace_roots,
                            &self.docs,
                        )
                    }) {
                        Some(Ok(Some(edit))) => {
                            json!({ "jsonrpc": "2.0", "id": req_id, "result": edit })
                        }
                        Some(Ok(None)) | None => {
                            json!({ "jsonrpc": "2.0", "id": req_id, "result": Json::Null })
                        }
                        Some(Err(err_msg)) => {
                            json!({
                                "jsonrpc": "2.0",
                                "id": req_id,
                                "error": { "code": -32602, "message": err_msg }
                            })
                        }
                    };
                    let _ = write_rpc_message(writer, &resp);
                }
            }
            "textDocument/inlayHint" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let start_line = msg
                        .pointer("/params/range/start/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let start_col = msg
                        .pointer("/params/range/start/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let end_line = msg
                        .pointer("/params/range/end/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(start_line as u64) as usize;
                    let end_col = msg
                        .pointer("/params/range/end/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(start_col as u64) as usize;
                    let hints = if self.runtime_settings.inlay_hints == Some(false) {
                        Vec::new()
                    } else {
                        self.docs
                            .get(uri)
                            .map(|t| {
                                let s_off = line_col_to_offset(t, start_line, start_col);
                                let e_off = line_col_to_offset(t, end_line, end_col);
                                compute_inlay_hints_for_doc_with_settings(
                                    &mut self.jixd_cache,
                                    uri,
                                    &self.workspace_roots,
                                    &self.runtime_settings,
                                    &self.docs,
                                    t,
                                    s_off,
                                    e_off,
                                )
                            })
                            .unwrap_or_default()
                    };
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": hints }),
                    );
                }
            }
            "textDocument/codeAction" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let start_line = msg
                        .pointer("/params/range/start/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let start_col = msg
                        .pointer("/params/range/start/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(0) as usize;
                    let end_line = msg
                        .pointer("/params/range/end/line")
                        .and_then(Json::as_u64)
                        .unwrap_or(start_line as u64) as usize;
                    let end_col = msg
                        .pointer("/params/range/end/character")
                        .and_then(Json::as_u64)
                        .unwrap_or(start_col as u64) as usize;
                    let actions = self
                        .docs
                        .get(uri)
                        .map(|t| {
                            let s_off = line_col_to_offset(t, start_line, start_col);
                            let e_off = line_col_to_offset(t, end_line, end_col);
                            compute_code_actions_for_doc_with_settings(
                                &mut self.jixd_cache,
                                uri,
                                &self.workspace_roots,
                                &self.runtime_settings,
                                t,
                                s_off,
                                e_off,
                            )
                        })
                        .unwrap_or_default();
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": actions }),
                    );
                }
            }
            "textDocument/semanticTokens/full" => {
                if let Some(req_id) = id {
                    let uri = msg
                        .pointer("/params/textDocument/uri")
                        .and_then(Json::as_str)
                        .unwrap_or("");
                    let data = self
                        .docs
                        .get(uri)
                        .map(|t| compute_semantic_tokens_full(t))
                        .unwrap_or_default();
                    let _ = write_rpc_message(
                        writer,
                        &json!({
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "result": { "data": data }
                        }),
                    );
                }
            }
            _ => {
                if let Some(req_id) = id {
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": Json::Null }),
                    );
                }
            }
        }
        None
    }
}

fn extract_workspace_roots(init_msg: &Json) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(folders) = init_msg
        .pointer("/params/workspaceFolders")
        .and_then(Json::as_array)
    {
        for folder in folders {
            if let Some(uri) = folder.get("uri").and_then(Json::as_str)
                && let Some(p) = uri_to_path(uri)
                && !roots.contains(&p)
            {
                roots.push(p);
            }
        }
    }
    if roots.is_empty()
        && let Some(uri) = init_msg.pointer("/params/rootUri").and_then(Json::as_str)
        && let Some(p) = uri_to_path(uri)
    {
        roots.push(p);
    }
    if roots.is_empty()
        && let Some(rp) = init_msg.pointer("/params/rootPath").and_then(Json::as_str)
        && !rp.is_empty()
    {
        roots.push(PathBuf::from(rp));
    }
    roots
}

/// Run the static safety & dead-code indicator checks shared with `jix lsp` so `jix lint`
/// CLI surfaces the exact same rules (`nested-with`, `impure-search-path`, `legacy-let`,
/// `placeholder-hash`, `unused-flake-input`, `unreachable-branch`, `unused-at-param`,
/// `unused-lambda-param` single-arg, and `shadowed-variable`) with zero logic duplication.
pub(crate) fn collect_cli_indicator_lints(
    ast: &Ast,
    src: &str,
    path: Option<&Path>,
) -> Vec<crate::lint::LintFinding> {
    let uri = path.map(path_to_uri).unwrap_or_default();
    let findings = indicators::collect_indicator_diagnostics(&uri, ast, src, true);
    findings
        .into_iter()
        .map(|f| {
            let severity = match f.code {
                "shadowed-variable" => "hint",
                _ => "warning",
            };
            let help = match f.code {
                "placeholder-hash" => {
                    Some("run `jix fix-hash` to compute and patch the real SRI hash".to_owned())
                }
                "nested-with" => Some(
                    "prefer explicit attribute prefixes or `inherit (src) ...;` over nested `with`"
                        .to_owned(),
                ),
                "impure-search-path" => Some(
                    "pass `pkgs` or `inputs` via flake arguments instead of `<...>`".to_owned(),
                ),
                "legacy-let" => {
                    Some("rewrite `let { body = ...; }` to standard `let ... in ...`".to_owned())
                }
                "unused-flake-input" => {
                    Some("remove the unused input from `inputs` or bind it in `outputs`".to_owned())
                }
                "unreachable-branch" => {
                    Some("simplify the constant condition or remove the dead branch".to_owned())
                }
                "unused-at-param" => {
                    Some("remove the unused `@`-binding or prefix it with `_`".to_owned())
                }
                "unused-lambda-param" => {
                    Some("prefix the unused parameter with `_` if intentionally ignored".to_owned())
                }
                "shadowed-variable" => {
                    Some("rename the inner binding if the shadowing was unintentional".to_owned())
                }
                _ => None,
            };
            crate::lint::LintFinding {
                rule: f.code,
                severity,
                message: f.message,
                span: f.span,
                help,
            }
        })
        .collect()
}

fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let raw = uri.strip_prefix("file://")?;
    Some(PathBuf::from(percent_decode(raw)))
}

fn path_to_uri(path: &Path) -> String {
    let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    format!("file://{}", canon.display())
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((hi << 4) | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_owned())
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn read_rpc_message(reader: &mut impl BufRead) -> Option<Json> {
    let mut content_len: Option<usize> = None;
    let mut header = String::new();
    loop {
        header.clear();
        let n = reader.read_line(&mut header).ok()?;
        if n == 0 {
            return None;
        }
        let trimmed = header.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(val) = trimmed
            .strip_prefix("Content-Length:")
            .or_else(|| trimmed.strip_prefix("content-length:"))
        {
            content_len = val.trim().parse().ok();
        }
    }
    let len = content_len?;
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body).ok()?;
    serde_json::from_slice(&body).ok()
}

fn write_rpc_message(writer: &mut (impl Write + ?Sized), val: &Json) -> io::Result<()> {
    let body = serde_json::to_string(val).unwrap_or_default();
    write!(writer, "Content-Length: {}\r\n\r\n{}", body.len(), body)?;
    writer.flush()
}

#[cfg(test)]
fn collect_diagnostics(text: &str) -> Vec<Json> {
    let mut cache = JixdEvalCache::with_default_ttl();
    collect_diagnostics_for_doc(&mut cache, "", &[], text)
}

#[cfg(test)]
fn collect_diagnostics_for_doc(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    text: &str,
) -> Vec<Json> {
    collect_diagnostics_for_doc_with_settings(
        cache,
        uri,
        workspace_roots,
        &extras::LspRuntimeSettings::default(),
        text,
        true,
    )
}

fn collect_extra_findings_for_doc(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    runtime_settings: &extras::LspRuntimeSettings,
    text: &str,
    ast: &Ast,
    include_live: bool,
) -> Vec<extras::ExtraDiagFinding> {
    let mut extra = Vec::new();
    let include_lint = runtime_settings.lint != Some(false);
    extra.extend(extras::collect_undefined_var_findings(ast, text));
    extra.extend(extras::collect_static_type_findings(ast, text));
    extra.extend(extras::collect_missing_flake_input_findings(uri, ast, text));
    if include_lint {
        extra.extend(extras::collect_style_and_hint_findings(ast, text));
    }
    extra.extend(indicators::collect_indicator_diagnostics(
        uri,
        ast,
        text,
        include_lint,
    ));
    if include_live {
        extra.extend(extras::collect_live_option_diagnostics(
            cache,
            uri,
            workspace_roots,
            runtime_settings,
            text,
            ast,
        ));
        extra.extend(indicators::collect_live_package_meta_diagnostics(
            cache,
            uri,
            workspace_roots,
            runtime_settings,
            text,
            ast,
        ));
    }
    extra
}

fn collect_diagnostics_for_doc_with_settings(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    runtime_settings: &extras::LspRuntimeSettings,
    text: &str,
    include_live: bool,
) -> Vec<Json> {
    let mut diags = Vec::new();
    match parse(text) {
        Err(err) => {
            diags.push(make_diag(text, err.span, &err.to_string(), 1));
        }
        Ok(ast) => {
            let extra_findings = collect_extra_findings_for_doc(
                cache,
                uri,
                workspace_roots,
                runtime_settings,
                text,
                &ast,
                include_live,
            );
            let undef_spans: HashSet<Span> = extra_findings
                .iter()
                .filter(|f| f.code == "undefined-variable")
                .map(|f| f.span)
                .collect();

            let interner = Interner::new();
            let mut compile_err_span: Option<Span> = None;
            if let Err(cerr) = compile(&ast, text, &interner, 0, 0, &[]) {
                compile_err_span = Some(cerr.span);
                // Avoid duplicating an undefined-variable error already reported (with fuzzy quick-fix) above.
                if !undef_spans.contains(&cerr.span) {
                    diags.push(make_diag(text, cerr.span, &cerr.message, 1));
                }
            }
            if runtime_settings.lint != Some(false) {
                for finding in crate::lint::lint_source(text) {
                    diags.push(make_lint_diag(text, &finding));
                }
            }
            diags.extend(collect_static_doc_diagnostics(
                uri,
                text,
                &ast,
                compile_err_span,
            ));
            for finding in &extra_findings {
                diags.push(extras::make_extra_diag_json(text, finding));
            }
            if include_live {
                for finding in
                    collect_call_arg_findings_for_doc(cache, uri, workspace_roots, text, &ast)
                {
                    diags.push(make_call_arg_diag(text, &finding));
                }
            } else {
                // Fast zero-daemon local lambda call-arg checks only during instant static pass.
                let mut noop = |_: &[String]| None;
                for finding in collect_call_arg_findings_with_resolver(&ast, text, &mut noop) {
                    diags.push(make_call_arg_diag(text, &finding));
                }
            }
        }
    }
    diags
}

/// Fast zero-daemon static checks for editor diagnostics:
/// - `duplicate-attr`: duplicate static attribute/let keys in the same scope
/// - `missing-path`: relative `./...` or `../...` path literals whose target doesn't exist on disk
fn collect_static_doc_diagnostics(
    uri: &str,
    text: &str,
    ast: &Ast,
    compile_err_span: Option<Span>,
) -> Vec<Json> {
    let mut diags = Vec::new();

    // 1. Duplicate static leaf attribute keys inside `let ... in` and `{ ... }`
    for expr in &ast.exprs {
        let bindings = match *expr {
            Expr::LetIn { bindings, .. } | Expr::AttrSet { bindings, .. } => bindings,
            _ => continue,
        };
        let mut seen: HashMap<Vec<String>, Span> = HashMap::new();
        for b in ast.bindings(bindings) {
            match *b {
                Binding::Attr { path, .. } => {
                    let segs = ast.attr_segments(path);
                    let mut key_path = Vec::with_capacity(segs.len());
                    let mut all_static = true;
                    for &seg in segs {
                        if let Some(name) = attr_segment_static_name(ast, seg, text) {
                            key_path.push(name);
                        } else {
                            all_static = false;
                            break;
                        }
                    }
                    if !all_static || key_path.is_empty() {
                        continue;
                    }
                    let key_span = Span::new(segs[0].span().start, segs[segs.len() - 1].span().end);
                    if let Some(&first_span) = seen.get(&key_path) {
                        if compile_err_span != Some(key_span) {
                            let (first_line, _) =
                                offset_to_line_col(text, first_span.start as usize);
                            let mut diag = make_lsp_diag(
                                text,
                                key_span,
                                1,
                                "duplicate-attr",
                                &format!(
                                    "duplicate attribute `{}` (first defined at line {})",
                                    key_path.join("."),
                                    first_line + 1
                                ),
                            );
                            if !uri.is_empty()
                                && let Some(map) = diag.as_object_mut()
                            {
                                map.insert(
                                    "relatedInformation".to_owned(),
                                    json!([{
                                        "location": {
                                            "uri": uri,
                                            "range": span_to_range_json(
                                                text,
                                                first_span.start as usize,
                                                first_span.end as usize
                                            )
                                        },
                                        "message": format!("`{}` was first defined here", key_path.join("."))
                                    }]),
                                );
                            }
                            diags.push(diag);
                        }
                    } else {
                        seen.insert(key_path, key_span);
                    }
                }
                Binding::Inherit { attrs, .. } => {
                    for &seg in ast.attr_segments(attrs) {
                        if let Some(name) = attr_segment_static_name(ast, seg, text) {
                            let key_path = vec![name];
                            let key_span = seg.span();
                            if let Some(&first_span) = seen.get(&key_path) {
                                if compile_err_span != Some(key_span) {
                                    let (first_line, _) =
                                        offset_to_line_col(text, first_span.start as usize);
                                    let mut diag = make_lsp_diag(
                                        text,
                                        key_span,
                                        1,
                                        "duplicate-attr",
                                        &format!(
                                            "duplicate attribute `{}` (first defined at line {})",
                                            key_path[0],
                                            first_line + 1
                                        ),
                                    );
                                    if !uri.is_empty()
                                        && let Some(map) = diag.as_object_mut()
                                    {
                                        map.insert(
                                            "relatedInformation".to_owned(),
                                            json!([{
                                                "location": {
                                                    "uri": uri,
                                                    "range": span_to_range_json(
                                                        text,
                                                        first_span.start as usize,
                                                        first_span.end as usize
                                                    )
                                                },
                                                "message": format!("`{}` was first defined here", key_path[0])
                                            }]),
                                        );
                                    }
                                    diags.push(diag);
                                }
                            } else {
                                seen.insert(key_path, key_span);
                            }
                        }
                    }
                }
            }
        }
    }

    // 2. Broken relative path literals (`./foo.nix`, `../bar.nix`)
    if let Some(doc_dir) = uri_to_path(uri).and_then(|p| p.parent().map(PathBuf::from))
        && doc_dir.is_dir()
    {
        for idx in 0..ast.exprs.len() {
            let expr_id = ExprId(idx as u32);
            if let Some(rel) = static_relative_path_literal(ast, expr_id) {
                let target = doc_dir.join(&rel);
                if !target.exists() {
                    diags.push(make_lsp_diag(
                        text,
                        ast.span(expr_id),
                        2,
                        "missing-path",
                        &format!("relative path `{rel}` does not exist"),
                    ));
                }
            }
        }
    }

    diags
}

fn make_lsp_diag(text: &str, span: Span, severity: u8, code: &str, msg: &str) -> Json {
    let (sl, sc) = offset_to_line_col(text, span.start as usize);
    let (el, ec) = offset_to_line_col(text, span.end as usize);
    json!({
        "range": {
            "start": { "line": sl, "character": sc },
            "end": { "line": el, "character": ec }
        },
        "severity": severity,
        "code": code,
        "source": "jix-lsp",
        "message": msg
    })
}

fn make_diag(text: &str, span: Span, msg: &str, severity: u8) -> Json {
    let (sl, sc) = offset_to_line_col(text, span.start as usize);
    let (el, ec) = offset_to_line_col(text, span.end as usize);
    json!({
        "range": {
            "start": { "line": sl, "character": sc },
            "end": { "line": el, "character": ec }
        },
        "severity": severity,
        "source": "jix",
        "message": msg
    })
}

fn make_lint_diag(text: &str, finding: &crate::lint::LintFinding) -> Json {
    let (sl, sc) = offset_to_line_col(text, finding.span.start as usize);
    let (el, ec) = offset_to_line_col(text, finding.span.end as usize);
    let severity = if finding.severity == "error" { 1 } else { 2 };
    let mut obj = json!({
        "range": {
            "start": { "line": sl, "character": sc },
            "end": { "line": el, "character": ec }
        },
        "severity": severity,
        "code": finding.rule,
        "source": "jix-lint",
        "message": finding.message
    });
    if matches!(finding.rule, "unused-let-binding" | "unused-lambda-param")
        && let Some(map) = obj.as_object_mut()
    {
        map.insert("tags".to_owned(), json!([1])); // DiagnosticTag::Unnecessary
    }
    obj
}

fn make_call_arg_diag(text: &str, finding: &CallArgFinding) -> Json {
    let (sl, sc) = offset_to_line_col(text, finding.span.start as usize);
    let (el, ec) = offset_to_line_col(text, finding.span.end as usize);
    json!({
        "range": {
            "start": { "line": sl, "character": sc },
            "end": { "line": el, "character": ec }
        },
        "severity": finding.severity,
        "code": finding.code,
        "source": "jix-lsp",
        "message": finding.message
    })
}

// --- Code Actions (`textDocument/codeAction` quick-fixes for `jix lint`) ---

fn make_quickfix_action(
    uri: &str,
    text: &str,
    title: String,
    diag: &Json,
    edit_span: (usize, usize),
    new_text: &str,
    is_preferred: bool,
) -> Json {
    let mut changes = serde_json::Map::new();
    changes.insert(
        uri.to_owned(),
        json!([{
            "range": span_to_range_json(text, edit_span.0, edit_span.1),
            "newText": new_text
        }]),
    );
    json!({
        "title": title,
        "kind": "quickfix",
        "isPreferred": is_preferred,
        "diagnostics": [diag],
        "edit": {
            "changes": changes
        }
    })
}

/// Expand a binding deletion span to remove its full line if it sits alone on a line,
/// or consume a single trailing horizontal whitespace run if inline.
fn expand_binding_removal_span(text: &str, start: usize, end: usize) -> (usize, usize) {
    let bytes = text.as_bytes();
    let mut s = start.min(bytes.len());
    let mut e = end.min(bytes.len());

    // Find start of line containing `start`.
    let mut line_start = s;
    while line_start > 0 && bytes[line_start - 1] != b'\n' {
        line_start -= 1;
    }
    let only_ws_before = bytes[line_start..s]
        .iter()
        .all(|&b| b == b' ' || b == b'\t');

    // Find end of line containing `end`.
    let mut line_end = e;
    while line_end < bytes.len() && (bytes[line_end] == b' ' || bytes[line_end] == b'\t') {
        line_end += 1;
    }
    let at_line_end = line_end >= bytes.len()
        || bytes[line_end] == b'\n'
        || (bytes[line_end] == b'\r' && line_end + 1 < bytes.len() && bytes[line_end + 1] == b'\n');

    if only_ws_before && at_line_end {
        s = line_start;
        if line_end < bytes.len() && bytes[line_end] == b'\r' {
            e = (line_end + 2).min(bytes.len());
        } else if line_end < bytes.len() && bytes[line_end] == b'\n' {
            e = line_end + 1;
        } else {
            e = line_end;
        }
    } else {
        // Inline binding (e.g. `let x = 1; y = 2; in y`): trim trailing spaces/tabs.
        while e < bytes.len() && (bytes[e] == b' ' || bytes[e] == b'\t') {
            e += 1;
        }
    }
    (s, e)
}

fn find_redundant_rec_delete_span(text: &str, expr_span: Span) -> Option<(usize, usize)> {
    let s = expr_span.start as usize;
    let e = (expr_span.end as usize).min(text.len());
    let slice = text.get(s..e)?;
    if !slice.starts_with("rec") {
        return None;
    }
    let bytes = slice.as_bytes();
    let mut rel = 3usize;
    while rel < bytes.len() && bytes[rel].is_ascii_whitespace() {
        rel += 1;
    }
    if bytes.get(rel) != Some(&b'{') {
        return None;
    }
    Some((s, s + rel))
}

#[cfg(test)]
fn compute_code_actions(uri: &str, text: &str, req_start: usize, req_end: usize) -> Vec<Json> {
    let mut cache = JixdEvalCache::with_default_ttl();
    compute_code_actions_for_doc_with_settings(
        &mut cache,
        uri,
        &[],
        &extras::LspRuntimeSettings::default(),
        text,
        req_start,
        req_end,
    )
}

fn compute_code_actions_for_doc_with_settings(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    runtime_settings: &extras::LspRuntimeSettings,
    text: &str,
    req_start: usize,
    req_end: usize,
) -> Vec<Json> {
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let call_findings = collect_call_arg_findings_for_doc(cache, uri, workspace_roots, text, &ast);
    let mut actions = compute_code_actions_with_call_findings(
        uri,
        text,
        &ast,
        req_start,
        req_end,
        &call_findings,
    );

    let extra_findings = collect_extra_findings_for_doc(
        cache,
        uri,
        workspace_roots,
        runtime_settings,
        text,
        &ast,
        true,
    );
    for ef in &extra_findings {
        let f_start = ef.span.start as usize;
        let f_end = ef.span.end as usize;
        if f_end < req_start || f_start > req_end {
            continue;
        }
        if let Some((ref title, edit_span, ref replacement)) = ef.quickfix {
            let diag = extras::make_extra_diag_json(text, ef);
            actions.push(make_quickfix_action(
                uri,
                text,
                title.clone(),
                &diag,
                (edit_span.start as usize, edit_span.end as usize),
                replacement,
                true,
            ));
        }
    }

    actions.extend(extras::collect_fix_hash_code_actions(
        uri, &ast, text, req_start, req_end,
    ));

    actions
}

#[cfg(test)]
fn compute_code_actions_with_resolver<F>(
    uri: &str,
    text: &str,
    req_start: usize,
    req_end: usize,
    external_resolver: &mut F,
) -> Vec<Json>
where
    F: FnMut(&[String]) -> Option<CalleeFormals>,
{
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let call_findings = collect_call_arg_findings_with_resolver(&ast, text, external_resolver);
    compute_code_actions_with_call_findings(uri, text, &ast, req_start, req_end, &call_findings)
}

fn compute_code_actions_with_call_findings(
    uri: &str,
    text: &str,
    ast: &Ast,
    req_start: usize,
    req_end: usize,
    call_findings: &[CallArgFinding],
) -> Vec<Json> {
    let findings = crate::lint::lint_source(text);
    let mut actions = Vec::new();

    for finding in &findings {
        let f_start = finding.span.start as usize;
        let f_end = finding.span.end as usize;
        // Standard LSP range overlap check.
        if f_end < req_start || f_start > req_end {
            continue;
        }
        let diag = make_lint_diag(text, finding);

        match finding.rule {
            "redundant-rec" => {
                if let Some((del_start, del_end)) =
                    find_redundant_rec_delete_span(text, finding.span)
                {
                    actions.push(make_quickfix_action(
                        uri,
                        text,
                        "Remove redundant `rec` keyword".to_owned(),
                        &diag,
                        (del_start, del_end),
                        "",
                        true,
                    ));
                }
            }
            "empty-let" => {
                for (idx, expr) in ast.exprs.iter().enumerate() {
                    if let Expr::LetIn { bindings, body } = *expr
                        && ast.bindings(bindings).is_empty()
                        && ast.spans[idx] == finding.span
                    {
                        let body_text = ast.span(body).slice(text);
                        actions.push(make_quickfix_action(
                            uri,
                            text,
                            "Unwrap empty `let ... in` block".to_owned(),
                            &diag,
                            (f_start, f_end),
                            body_text,
                            true,
                        ));
                        break;
                    }
                }
            }
            "unused-let-binding" => {
                let name = finding.span.slice(text);
                // Locate the enclosing `Expr::LetIn` and the exact binding containing `finding.span`.
                'let_search: for (idx, expr) in ast.exprs.iter().enumerate() {
                    let Expr::LetIn { bindings, body } = *expr else {
                        continue;
                    };
                    let let_span = ast.spans[idx];
                    if finding.span.start < let_span.start || finding.span.end > let_span.end {
                        continue;
                    }
                    let bslice = ast.bindings(bindings);
                    for b in bslice {
                        match *b {
                            Binding::Attr {
                                path, span: bspan, ..
                            } => {
                                if let Some(AttrSegment::Ident(sp)) =
                                    ast.attr_segments(path).first()
                                    && *sp == finding.span
                                {
                                    if bslice.len() == 1 {
                                        let body_text = ast.span(body).slice(text);
                                        actions.push(make_quickfix_action(
                                            uri,
                                            text,
                                            format!("Remove unused `let` binding `{name}`"),
                                            &diag,
                                            (let_span.start as usize, let_span.end as usize),
                                            body_text,
                                            true,
                                        ));
                                    } else {
                                        let (ds, de) = expand_binding_removal_span(
                                            text,
                                            bspan.start as usize,
                                            bspan.end as usize,
                                        );
                                        actions.push(make_quickfix_action(
                                            uri,
                                            text,
                                            format!("Remove unused `let` binding `{name}`"),
                                            &diag,
                                            (ds, de),
                                            "",
                                            true,
                                        ));
                                    }
                                    actions.push(make_quickfix_action(
                                        uri,
                                        text,
                                        format!("Prefix `{name}` with `_`"),
                                        &diag,
                                        (f_start, f_end),
                                        &format!("_{name}"),
                                        false,
                                    ));
                                    break 'let_search;
                                }
                            }
                            Binding::Inherit {
                                attrs, span: bspan, ..
                            } => {
                                let asegs = ast.attr_segments(attrs);
                                if asegs.iter().any(|seg| {
                                    matches!(*seg, AttrSegment::Ident(sp) if sp == finding.span)
                                }) {
                                    if asegs.len() == 1 {
                                        if bslice.len() == 1 {
                                            let body_text = ast.span(body).slice(text);
                                            actions.push(make_quickfix_action(
                                                uri,
                                                text,
                                                format!("Remove unused `let` binding `{name}`"),
                                                &diag,
                                                (let_span.start as usize, let_span.end as usize),
                                                body_text,
                                                true,
                                            ));
                                        } else {
                                            let (ds, de) = expand_binding_removal_span(
                                                text,
                                                bspan.start as usize,
                                                bspan.end as usize,
                                            );
                                            actions.push(make_quickfix_action(
                                                uri,
                                                text,
                                                format!("Remove unused `let` binding `{name}`"),
                                                &diag,
                                                (ds, de),
                                                "",
                                                true,
                                            ));
                                        }
                                    } else {
                                        // Remove just this single inherited identifier + preceding space if present.
                                        let bytes = text.as_bytes();
                                        let mut ds = f_start;
                                        let mut de = f_end;
                                        if ds > 0 && (bytes[ds - 1] == b' ' || bytes[ds - 1] == b'\t')
                                        {
                                            ds -= 1;
                                        } else if de < bytes.len()
                                            && (bytes[de] == b' ' || bytes[de] == b'\t')
                                        {
                                            de += 1;
                                        }
                                        actions.push(make_quickfix_action(
                                            uri,
                                            text,
                                            format!("Remove unused `inherit` binding `{name}`"),
                                            &diag,
                                            (ds, de),
                                            "",
                                            true,
                                        ));
                                    }
                                    break 'let_search;
                                }
                            }
                        }
                    }
                }
            }
            "unused-lambda-param" => {
                let name = finding.span.slice(text);
                actions.push(make_quickfix_action(
                    uri,
                    text,
                    format!("Prefix unused parameter `{name}` with `_`"),
                    &diag,
                    (f_start, f_end),
                    &format!("_{name}"),
                    false,
                ));
            }
            _ => {}
        }
    }

    for cf in call_findings {
        let f_start = cf.span.start as usize;
        let f_end = cf.span.end as usize;
        if f_end < req_start || f_start > req_end {
            continue;
        }
        if let Some((ref bad_key, ref suggested_key)) = cf.suggestion {
            let diag = make_call_arg_diag(text, cf);
            let replacement = nix_format_attr_segment(suggested_key);
            actions.push(make_quickfix_action(
                uri,
                text,
                format!("Replace `{bad_key}` with `{suggested_key}`"),
                &diag,
                (f_start, f_end),
                &replacement,
                true,
            ));
        }
    }

    actions
}

fn offset_to_line_col(text: &str, offset: usize) -> (usize, usize) {
    let clamped = offset.min(text.len());
    let prefix = &text[..clamped];
    let line = prefix.bytes().filter(|&b| b == b'\n').count();
    let last_nl = prefix.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let col = prefix[last_nl..].encode_utf16().count();
    (line, col)
}

fn line_col_to_offset(text: &str, target_line: usize, target_col: usize) -> usize {
    let mut offset = 0usize;
    for (line, seg) in text.split_inclusive('\n').enumerate() {
        if line == target_line {
            let mut utf16 = 0usize;
            for (idx, ch) in seg.char_indices() {
                if utf16 >= target_col {
                    return offset + idx;
                }
                utf16 += ch.len_utf16();
            }
            return offset + seg.len();
        }
        offset += seg.len();
    }
    text.len()
}

fn span_to_range_json(text: &str, start: usize, end: usize) -> Json {
    let (sl, sc) = offset_to_line_col(text, start);
    let (el, ec) = offset_to_line_col(text, end);
    json!({
        "start": { "line": sl, "character": sc },
        "end": { "line": el, "character": ec }
    })
}

fn collect_bindings(ast: &Ast, src: &str) -> Vec<(String, Span)> {
    let mut out = Vec::new();
    for expr in &ast.exprs {
        match *expr {
            Expr::LetIn { bindings, .. } | Expr::AttrSet { bindings, .. } => {
                for b in ast.bindings(bindings) {
                    if let Binding::Attr { path, .. } = *b {
                        let segs = ast.attr_segments(path);
                        if let Some(AttrSegment::Ident(sp)) = segs.first() {
                            out.push((sp.slice(src).to_owned(), *sp));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

fn collect_document_symbols(text: &str) -> Vec<Json> {
    extras::collect_hierarchical_document_symbols(text)
}

// --- Workspace-wide symbol search (`workspace/symbol`) ---

fn should_skip_workspace_dir(name: &str) -> bool {
    name == ".git"
        || name == "target"
        || name == ".direnv"
        || name == "node_modules"
        || name.starts_with("result")
}

fn walk_workspace_nix_files(roots: &[PathBuf], cap: usize) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut stack: Vec<PathBuf> = roots.iter().rev().cloned().collect();

    while let Some(dir) = stack.pop() {
        if files.len() >= cap {
            break;
        }
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = rd.filter_map(Result::ok).collect();
        entries.sort_by_key(|e| e.file_name());
        let mut subdirs = Vec::new();
        for entry in entries {
            if files.len() >= cap {
                break;
            }
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            // Never follow symlinks (avoids `result -> /nix/store/...` and symlink cycles).
            if ft.is_symlink() {
                continue;
            }
            let fname = entry.file_name();
            let name_str = fname.to_string_lossy();
            if ft.is_dir() {
                if !should_skip_workspace_dir(&name_str) {
                    subdirs.push(entry.path());
                }
            } else if ft.is_file() && name_str.ends_with(".nix") {
                files.push(entry.path());
            }
        }
        for sub in subdirs.into_iter().rev() {
            stack.push(sub);
        }
    }
    files
}

fn attr_segment_static_name(ast: &Ast, seg: AttrSegment, src: &str) -> Option<String> {
    match seg {
        AttrSegment::Ident(sp) => Some(sp.slice(src).to_owned()),
        AttrSegment::String { parts, .. } => {
            let mut s = String::new();
            for p in ast.string_parts(parts) {
                match *p {
                    StringPart::Literal(sid) => s.push_str(ast.str(sid)),
                    StringPart::Interp(_) => return None,
                }
            }
            Some(s)
        }
        AttrSegment::Dynamic { .. } => None,
    }
}

/// Extract top-level bindings/attributes from a parsed Nix AST (unwrapping top-level lambdas,
/// `let`, `with`, and `assert` wrappers).
fn collect_top_level_symbols(ast: &Ast, src: &str) -> Vec<(String, Span, u8)> {
    let mut out = Vec::new();
    collect_top_level_expr(ast, src, ast.root, &mut out, 0);
    out
}

fn collect_top_level_expr(
    ast: &Ast,
    src: &str,
    expr_id: ExprId,
    out: &mut Vec<(String, Span, u8)>,
    depth: usize,
) {
    if depth > 8 {
        return;
    }
    match ast.expr(expr_id) {
        Expr::Lambda { body, .. } | Expr::With { body, .. } | Expr::Assert { body, .. } => {
            collect_top_level_expr(ast, src, body, out, depth + 1);
        }
        Expr::LetIn { bindings, body } => {
            collect_bindings_for_workspace(ast, src, bindings, out, false);
            collect_top_level_expr(ast, src, body, out, depth + 1);
        }
        Expr::AttrSet { bindings, .. } => {
            collect_bindings_for_workspace(ast, src, bindings, out, true);
        }
        _ => {}
    }
}

fn collect_bindings_for_workspace(
    ast: &Ast,
    src: &str,
    bindings: jix_syntax::Range,
    out: &mut Vec<(String, Span, u8)>,
    expand_flake_outputs: bool,
) {
    for b in ast.bindings(bindings) {
        if let Binding::Attr { path, value, .. } = *b {
            let segs = ast.attr_segments(path);
            let mut parts = Vec::with_capacity(segs.len());
            for &seg in segs {
                if let Some(name) = attr_segment_static_name(ast, seg, src) {
                    parts.push(name);
                } else {
                    break;
                }
            }
            if parts.is_empty() {
                continue;
            }
            let first_span = segs[0].span();
            let last_span = segs[parts.len() - 1].span();
            let combined_span = Span::new(first_span.start, last_span.end);
            let full_name = parts.join(".");
            let kind = match ast.expr(value) {
                Expr::Lambda { .. } => 12, // Function
                Expr::AttrSet { .. } => 2, // Module / Namespace
                _ => 13,                   // Variable
            };
            out.push((full_name.clone(), combined_span, kind));

            // For `flake.nix`-style `inputs = { ... }` or `outputs = { ... }: { ... }`,
            // also surface immediate attributes inside `inputs` / `outputs`.
            if expand_flake_outputs && (full_name == "inputs" || full_name == "outputs") {
                let target_body = match ast.expr(value) {
                    Expr::Lambda { body, .. } => body,
                    _ => value,
                };
                match ast.expr(target_body) {
                    Expr::AttrSet {
                        bindings: inner, ..
                    } => {
                        collect_bindings_for_workspace(ast, src, inner, out, false);
                    }
                    Expr::LetIn {
                        bindings: let_b,
                        body,
                    } => {
                        collect_bindings_for_workspace(ast, src, let_b, out, false);
                        if let Expr::AttrSet {
                            bindings: inner, ..
                        } = ast.expr(body)
                        {
                            collect_bindings_for_workspace(ast, src, inner, out, false);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
}

fn collect_workspace_symbols(
    roots: &[PathBuf],
    open_docs: &HashMap<String, String>,
    query: &str,
) -> Vec<Json> {
    let q = query.to_ascii_lowercase();
    let files = walk_workspace_nix_files(roots, MAX_WORKSPACE_FILES);
    let mut results = Vec::new();
    let mut visited_uris: HashSet<String> = HashSet::new();

    for path in files {
        if results.len() >= MAX_WORKSPACE_SYMBOLS {
            break;
        }
        let uri = path_to_uri(&path);
        visited_uris.insert(uri.clone());

        let owned_text;
        let text: &str = if let Some(buf) = open_docs.get(&uri) {
            buf.as_str()
        } else {
            let Ok(meta) = std::fs::metadata(&path) else {
                continue;
            };
            if meta.len() > MAX_WORKSPACE_FILE_BYTES {
                continue;
            }
            let Ok(content) = std::fs::read_to_string(&path) else {
                continue;
            };
            owned_text = content;
            &owned_text
        };

        let Ok(ast) = parse(text) else {
            continue;
        };
        for (name, span, kind) in collect_top_level_symbols(&ast, text) {
            if results.len() >= MAX_WORKSPACE_SYMBOLS {
                break;
            }
            if !q.is_empty() && !name.to_ascii_lowercase().contains(&q) {
                continue;
            }
            let range = span_to_range_json(text, span.start as usize, span.end as usize);
            results.push(json!({
                "name": name,
                "kind": kind,
                "location": {
                    "uri": uri,
                    "range": range
                }
            }));
        }
    }

    // Also search any open documents not yet on disk or outside walked roots.
    for (uri, text) in open_docs {
        if results.len() >= MAX_WORKSPACE_SYMBOLS {
            break;
        }
        if visited_uris.contains(uri) {
            continue;
        }
        let Ok(ast) = parse(text) else {
            continue;
        };
        for (name, span, kind) in collect_top_level_symbols(&ast, text) {
            if results.len() >= MAX_WORKSPACE_SYMBOLS {
                break;
            }
            if !q.is_empty() && !name.to_ascii_lowercase().contains(&q) {
                continue;
            }
            let range = span_to_range_json(text, span.start as usize, span.end as usize);
            results.push(json!({
                "name": name,
                "kind": kind,
                "location": {
                    "uri": uri,
                    "range": range
                }
            }));
        }
    }

    results
}

// --- Document formatting (`textDocument/formatting`) ---

const EXTERNAL_FORMATTERS: &[(&str, &[&str])] = &[
    ("nixfmt", &[]),
    ("nixpkgs-fmt", &[]),
    ("alejandra", &["--quiet"]),
];

fn try_external_formatters(text: &str, formatters: &[(&str, &[&str])]) -> Option<String> {
    for &(bin, args) in formatters {
        let mut child = match Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(c) => c,
            Err(_) => continue,
        };
        let Some(mut stdin) = child.stdin.take() else {
            let _ = child.wait();
            continue;
        };
        let bytes = text.as_bytes();
        let output = std::thread::scope(|s| {
            let writer = s.spawn(move || {
                let res = stdin.write_all(bytes);
                drop(stdin);
                res
            });
            let out = child.wait_with_output();
            let write_ok = writer.join().ok().and_then(Result::ok).is_some();
            if write_ok { out.ok() } else { None }
        });
        if let Some(output) = output
            && output.status.success()
            && let Ok(formatted) = String::from_utf8(output.stdout)
        {
            return Some(formatted);
        }
    }
    None
}

/// Safe built-in fallback formatter: consistent LF line endings, trailing-whitespace removal,
/// and a single final newline for non-empty documents.
fn builtin_format_nix(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines: Vec<&str> = normalized
        .split('\n')
        .map(|line| line.trim_end_matches([' ', '\t']))
        .collect();
    // Avoid duplicating the trailing empty element produced by a final `\n`.
    if normalized.ends_with('\n') {
        lines.pop();
    }
    let mut out = lines.join("\n");
    if !out.is_empty() {
        out.push('\n');
    }
    out
}

fn format_document_with_formatters(text: &str, formatters: &[(&str, &[&str])]) -> Vec<Json> {
    let formatted =
        try_external_formatters(text, formatters).unwrap_or_else(|| builtin_format_nix(text));
    if formatted == text {
        return Vec::new();
    }
    let range = span_to_range_json(text, 0, text.len());
    vec![json!({
        "range": range,
        "newText": formatted
    })]
}

fn format_document_edits(text: &str) -> Vec<Json> {
    format_document_with_formatters(text, EXTERNAL_FORMATTERS)
}

// --- Unified Flake / `hex` / NixOS / Home-Manager Superpowers ---

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct LspConfig {
    flake: Option<String>,
    host: Option<String>,
    home_user: Option<String>,
    bindings: HashMap<String, String>,
}

/// Parse `.jix-lsp.toml` without external dependencies.
/// Supports optional top-level `flake`, `host`, `home_user` keys and a `[bindings]`
/// table mapping top-level parameter names (e.g. `hex`, `pkgs`) to Nix expressions
/// or flake attribute paths.
fn parse_jix_lsp_toml(content: &str) -> LspConfig {
    let mut cfg = LspConfig::default();
    let mut section = String::new();

    for raw_line in content.lines() {
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            section = line[1..line.len() - 1].trim().to_owned();
            continue;
        }
        let Some((raw_key, raw_val)) = split_toml_kv(line) else {
            continue;
        };
        let key = parse_toml_string_or_bare(raw_key.trim());
        let val = parse_toml_string_or_bare(raw_val.trim());
        if key.is_empty() {
            continue;
        }
        if section == "bindings" {
            cfg.bindings.insert(key, val);
        } else if section.is_empty() {
            match key.as_str() {
                "flake" => cfg.flake = Some(val),
                "host" => cfg.host = Some(val),
                "home_user" | "home-user" => cfg.home_user = Some(val),
                _ => {}
            }
        }
    }
    cfg
}

fn strip_toml_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_double => {
                i += 2;
                continue;
            }
            b'"' if !in_single => in_double = !in_double,
            b'\'' if !in_double => in_single = !in_single,
            b'#' if !in_double && !in_single => return &line[..i],
            _ => {}
        }
        i += 1;
    }
    line
}

fn split_toml_kv(line: &str) -> Option<(&str, &str)> {
    let bytes = line.as_bytes();
    let mut in_double = false;
    let mut in_single = false;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if in_double => {
                i += 2;
                continue;
            }
            b'"' if !in_single => in_double = !in_double,
            b'\'' if !in_double => in_single = !in_single,
            b'=' if !in_double && !in_single => return Some((&line[..i], &line[i + 1..])),
            _ => {}
        }
        i += 1;
    }
    None
}

fn parse_toml_string_or_bare(raw: &str) -> String {
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        let inner = &raw[1..raw.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        return out;
    }
    if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        return raw[1..raw.len() - 1].to_owned();
    }
    raw.to_owned()
}

fn find_nearest_jix_lsp_toml(
    start_file: Option<&Path>,
    workspace_roots: &[PathBuf],
) -> Option<PathBuf> {
    if let Some(file) = start_file {
        let mut dir = file.parent();
        while let Some(d) = dir {
            let candidate = d.join(".jix-lsp.toml");
            if candidate.is_file() {
                return Some(candidate);
            }
            dir = d.parent();
        }
    }
    for root in workspace_roots {
        let candidate = root.join(".jix-lsp.toml");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn load_lsp_config(
    start_file: Option<&Path>,
    workspace_roots: &[PathBuf],
) -> (LspConfig, Option<PathBuf>) {
    let Some(path) = find_nearest_jix_lsp_toml(start_file, workspace_roots) else {
        return (LspConfig::default(), None);
    };
    let config = std::fs::read_to_string(&path)
        .map(|c| parse_jix_lsp_toml(&c))
        .unwrap_or_default();
    let dir = path.parent().map(Path::to_path_buf);
    (config, dir)
}

fn discover_flake_ref(
    start_file: Option<&Path>,
    workspace_roots: &[PathBuf],
    config: &LspConfig,
    config_dir: Option<&Path>,
) -> Option<String> {
    if let Some(ref f) = config.flake {
        let trimmed = f.trim();
        if trimmed.contains(':') {
            return Some(trimmed.to_owned());
        }
        let p = Path::new(trimmed);
        let full = if p.is_absolute() {
            p.to_path_buf()
        } else if let Some(base) = config_dir {
            base.join(p)
        } else {
            p.to_path_buf()
        };
        let canon = full.canonicalize().unwrap_or(full);
        return Some(format!("path:{}", canon.display()));
    }
    if let Some(file) = start_file
        && let Some(flake_nix) = find_nearest_flake_nix(file)
        && let Some(dir) = flake_nix.parent()
    {
        let canon = dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf());
        return Some(format!("path:{}", canon.display()));
    }
    for root in workspace_roots {
        if root.join("flake.nix").is_file() {
            let canon = root.canonicalize().unwrap_or_else(|_| root.clone());
            return Some(format!("path:{}", canon.display()));
        }
    }
    None
}

fn infer_host_from_path(file_path: Option<&Path>) -> Option<String> {
    let path = file_path?;
    let comps: Vec<String> = path
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    for (idx, comp) in comps.iter().enumerate() {
        if matches!(comp.as_str(), "hosts" | "machines" | "systems" | "nixos")
            && let Some(next) = comps.get(idx + 1)
        {
            let name = next.strip_suffix(".nix").unwrap_or(next);
            if !name.is_empty() && name != "default" && name != "common" && name != "modules" {
                return Some(name.to_owned());
            }
        }
    }
    None
}

fn nix_escape_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '$' if chars.peek() == Some(&'{') => out.push_str("\\$"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(c),
        }
    }
    out
}

fn is_bare_nix_attr_ident(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    if !(bytes[0].is_ascii_alphabetic() || bytes[0] == b'_') {
        return false;
    }
    if NIX_KEYWORDS.contains(&s) {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'\''))
}

fn nix_format_attr_segment(seg: &str) -> String {
    if is_bare_nix_attr_ident(seg) {
        seg.to_owned()
    } else {
        format!("\"{}\"", nix_escape_string(seg))
    }
}

fn nix_select_path(base_expr: &str, segments: &[String]) -> String {
    let mut out = String::from(base_expr);
    for seg in segments {
        out.push('.');
        out.push_str(&nix_format_attr_segment(seg));
    }
    out
}

fn build_host_selector_nix(preferred_host: Option<&str>, cfgs_var: &str, keys_var: &str) -> String {
    if let Some(h) = preferred_host {
        let esc = nix_escape_string(h);
        format!(
            "(if ({cfgs_var}) ? \"{esc}\" then \"{esc}\" else if {keys_var} != [] then builtins.head {keys_var} else null)"
        )
    } else {
        format!("(if {keys_var} != [] then builtins.head {keys_var} else null)")
    }
}

fn expand_binding_expr(raw_binding: &str, flake_ref: Option<&str>) -> String {
    let expanded = raw_binding
        .trim()
        .replace(".<sys>", ".${builtins.currentSystem}")
        .replace("<sys>", "${builtins.currentSystem}");
    let trimmed = expanded.trim();
    let looks_standalone = trimmed.starts_with('(')
        || trimmed.starts_with('{')
        || trimmed.starts_with("builtins.")
        || trimmed.starts_with("import ")
        || trimmed.starts_with("let ");
    if looks_standalone {
        return format!("({trimmed})");
    }
    if let Some(fref) = flake_ref {
        let esc = nix_escape_string(fref);
        let rel = trimmed.strip_prefix("flake.").unwrap_or(trimmed);
        return format!("(let __f = builtins.getFlake \"{esc}\"; in __f.{rel})");
    }
    format!("({trimmed})")
}

/// Build a Nix expression that evaluates to the root value of a top-level parameter
/// (`hex`, `pkgs`, `lib`, `config`, `inputs`, `self`, or custom `.jix-lsp.toml` binding).
fn build_param_root_expr(
    param: &str,
    top_params: &[String],
    flake_ref: Option<&str>,
    config: &LspConfig,
    file_path: Option<&Path>,
) -> Option<String> {
    // 1. Explicit `.jix-lsp.toml` `[bindings]` override always takes priority.
    if let Some(custom) = config.bindings.get(param) {
        return Some(expand_binding_expr(custom, flake_ref));
    }

    let inferred_host = config
        .host
        .clone()
        .or_else(|| infer_host_from_path(file_path));

    if let Some(fref) = flake_ref {
        let esc = nix_escape_string(fref);
        let host_sel = build_host_selector_nix(inferred_host.as_deref(), "__cfgs", "__hosts");
        let home_sel = build_host_selector_nix(config.home_user.as_deref(), "__hcfgs", "__homes");

        return match param {
            "hex" => Some(format!(
                "(let __f = builtins.getFlake \"{esc}\"; __sys = builtins.currentSystem; in if ((__f.packages.${{__sys}} or {{}}) ? deps) && ((__f.packages.${{__sys}}.deps or {{}}) ? hex) then __f.packages.${{__sys}}.deps.hex else if ((__f.inputs or {{}}) ? hex) && (((__f.inputs.hex.packages.${{__sys}} or {{}}).deps or {{}}) ? hex) then __f.inputs.hex.packages.${{__sys}}.deps.hex else if ((__f.packages.${{__sys}} or {{}}) ? hex) then __f.packages.${{__sys}}.hex else throw \"hex not found in flake\")"
            )),
            "pkgs" => Some(format!(
                "(let __f = builtins.getFlake \"{esc}\"; __sys = builtins.currentSystem; __cfgs = (__f.darwinConfigurations or {{}}) // (__f.nixosConfigurations or {{}}); __hosts = builtins.attrNames __cfgs; __host = {host_sel}; in if (__f.legacyPackages or {{}}) ? ${{__sys}} then __f.legacyPackages.${{__sys}} else if ((__f.inputs.nixpkgs or {{}}).legacyPackages or {{}}) ? ${{__sys}} then __f.inputs.nixpkgs.legacyPackages.${{__sys}} else if __host != null && (__cfgs.${{__host}} or {{}}) ? pkgs then __cfgs.${{__host}}.pkgs else import <nixpkgs> {{}})"
            )),
            "lib" => Some(format!(
                "(let __f = builtins.getFlake \"{esc}\"; in if (__f.inputs.nixpkgs or {{}}) ? lib then __f.inputs.nixpkgs.lib else if __f ? lib then __f.lib else (import <nixpkgs> {{}}).lib)"
            )),
            "config" => Some(format!(
                "(let __f = builtins.getFlake \"{esc}\"; __cfgs = (__f.darwinConfigurations or {{}}) // (__f.nixosConfigurations or {{}}); __hosts = builtins.attrNames __cfgs; __host = {host_sel}; __hcfgs = __f.homeConfigurations or {{}}; __homes = builtins.attrNames __hcfgs; __home = {home_sel}; in if __host != null && (__cfgs.${{__host}} or {{}}) ? config then __cfgs.${{__host}}.config else if __home != null && (__hcfgs.${{__home}} or {{}}) ? config then __hcfgs.${{__home}}.config else throw \"config not found in flake\")"
            )),
            "inputs" => Some(format!("((builtins.getFlake \"{esc}\").inputs or {{}})")),
            "self" => Some(format!("(builtins.getFlake \"{esc}\")")),
            other if top_params.iter().any(|p| p == other) => {
                let p_seg = nix_format_attr_segment(other);
                Some(format!("((builtins.getFlake \"{esc}\").inputs.{p_seg})"))
            }
            _ => None,
        };
    }

    // Standalone file fallback without a flake.nix or `.jix-lsp.toml` override.
    match param {
        "pkgs" => Some("(import <nixpkgs> {})".to_owned()),
        "lib" => Some("((import <nixpkgs> {}).lib)".to_owned()),
        _ => None,
    }
}

fn build_options_root_expr(
    flake_ref: &str,
    config: &LspConfig,
    file_path: Option<&Path>,
    prefer_home: bool,
) -> String {
    let esc = nix_escape_string(flake_ref);
    let inferred_host = config
        .host
        .clone()
        .or_else(|| infer_host_from_path(file_path));
    let host_sel = build_host_selector_nix(inferred_host.as_deref(), "__cfgs", "__hosts");
    let home_sel = build_host_selector_nix(config.home_user.as_deref(), "__hcfgs", "__homes");
    let pref = if prefer_home { "true" } else { "false" };
    format!(
        "(let __f = builtins.getFlake \"{esc}\"; __cfgs = (__f.darwinConfigurations or {{}}) // (__f.nixosConfigurations or {{}}); __hosts = builtins.attrNames __cfgs; __host = {host_sel}; __hcfgs = __f.homeConfigurations or {{}}; __homes = builtins.attrNames __hcfgs; __home = {home_sel}; __nixosOpts = if __host != null && (__cfgs.${{__host}} or {{}}) ? options then __cfgs.${{__host}}.options else null; __hmDirect = if __home != null && (__hcfgs.${{__home}} or {{}}) ? options then __hcfgs.${{__home}}.options else null; __hmSub = if __nixosOpts != null && (__nixosOpts ? home-manager) && ((__nixosOpts.home-manager.users.type or {{}}) ? getSubOptions) then (__nixosOpts.home-manager.users.type.getSubOptions []) else null; __hmOpts = if __hmDirect != null then __hmDirect else __hmSub; in if {pref} then (if __hmOpts != null then __hmOpts else __nixosOpts) else (if __nixosOpts != null then __nixosOpts else __hmOpts))"
    )
}

fn build_attr_completions_expr(target_expr: &str, typed_prefix: &str) -> String {
    let pref_esc = nix_escape_string(typed_prefix);
    let pref_len = typed_prefix.len();
    format!(
        "let __t = ({target_expr}); __all = if builtins.isAttrs __t then builtins.attrNames __t else []; __filtered = if \"{pref_esc}\" == \"\" then __all else builtins.filter (n: builtins.stringLength n >= {pref_len} && builtins.substring 0 {pref_len} n == \"{pref_esc}\") __all; __len = builtins.length __filtered; __cap = if __len > 150 then 150 else __len; __slice = builtins.genList (i: builtins.elemAt __filtered i) __cap; __probe = builtins.length __all <= 80 && __cap <= 40; in builtins.map (n: let __tyRes = if __probe then builtins.tryEval (builtins.typeOf __t.${{n}}) else {{ success = false; value = \"\"; }}; in {{ name = n; kind = if __tyRes.success then __tyRes.value else \"attr\"; }}) __slice"
    )
}

fn build_function_args_expr(callee_expr: &str) -> String {
    format!(
        "let __fn = ({callee_expr}); __res = if builtins.isFunction __fn then builtins.tryEval (builtins.functionArgs __fn) else if builtins.isAttrs __fn && (__fn ? __functor) then builtins.tryEval (builtins.functionArgs (__fn.__functor __fn)) else {{ success = false; value = {{}}; }}; in if __res.success && builtins.isAttrs __res.value then __res.value else {{}}"
    )
}

fn build_option_completions_expr(
    options_root_expr: &str,
    parent_segments: &[String],
    typed_prefix: &str,
) -> String {
    let target = nix_select_path("__opts", parent_segments);
    let pref_esc = nix_escape_string(typed_prefix);
    let pref_len = typed_prefix.len();
    format!(
        "let __opts = ({options_root_expr}); __cur = if __opts != null then ({target} or null) else null; __isOpt = builtins.isAttrs __cur && ((__cur._type or null) == \"option\"); __all = if builtins.isAttrs __cur && !__isOpt then builtins.filter (n: n != \"_module\" && n != \"_type\") (builtins.attrNames __cur) else []; __filtered = if \"{pref_esc}\" == \"\" then __all else builtins.filter (n: builtins.stringLength n >= {pref_len} && builtins.substring 0 {pref_len} n == \"{pref_esc}\") __all; __len = builtins.length __filtered; __cap = if __len > 80 then 80 else __len; __slice = builtins.genList (i: builtins.elemAt __filtered i) __cap; __detailCap = __cap <= 35; in builtins.map (n: let __entry = __cur.${{n}}; __entryIsOpt = __detailCap && (builtins.tryEval (builtins.isAttrs __entry && ((__entry._type or null) == \"option\"))).value or false; __tyDesc = if __entryIsOpt then (builtins.tryEval (__entry.type.description or null)).value or null else null; __descRaw = if __entryIsOpt then (builtins.tryEval (__entry.description or null)).value or null else null; __desc = if builtins.isString __descRaw then __descRaw else if builtins.isAttrs __descRaw && builtins.isString (__descRaw.text or null) then __descRaw.text else null; __defText = if __entryIsOpt then (builtins.tryEval (if (__entry ? defaultText) && builtins.isAttrs __entry.defaultText && builtins.isString (__entry.defaultText.text or null) then __entry.defaultText.text else if __entry ? default then builtins.toJSON __entry.default else null)).value or null else null; in {{ name = n; isOption = __entryIsOpt; type = __tyDesc; default = __defText; description = __desc; }}) __slice"
    )
}

fn build_option_hover_expr(options_root_expr: &str, segments: &[String]) -> String {
    let target = nix_select_path("__opts", segments);
    format!(
        "let __opts = ({options_root_expr}); __cur = if __opts != null then ({target} or null) else null; in if !builtins.isAttrs __cur then null else if (__cur._type or null) == \"option\" then let __tyDesc = (builtins.tryEval (__cur.type.description or null)).value or null; __descRaw = (builtins.tryEval (__cur.description or null)).value or null; __desc = if builtins.isString __descRaw then __descRaw else if builtins.isAttrs __descRaw && builtins.isString (__descRaw.text or null) then __descRaw.text else null; __defText = (builtins.tryEval (if (__cur ? defaultText) && builtins.isAttrs __cur.defaultText && builtins.isString (__cur.defaultText.text or null) then __cur.defaultText.text else if __cur ? default then builtins.toJSON __cur.default else null)).value or null; __decls = (builtins.tryEval (builtins.filter builtins.isString (__cur.declarations or []))).value or []; in {{ isOption = true; type = __tyDesc; default = __defText; description = __desc; declarations = __decls; }} else {{ isOption = false; subCount = builtins.length (builtins.attrNames __cur); }}"
    )
}

fn build_attr_pos_expr(root_expr: &str, parent_segments: &[String], attr_name: &str) -> String {
    let parent_expr = nix_select_path(root_expr, parent_segments);
    let attr_esc = nix_escape_string(attr_name);
    let attr_sel = nix_format_attr_segment(attr_name);
    format!(
        "let __parent = ({parent_expr}); __posRes = if builtins.isAttrs __parent then builtins.tryEval (builtins.unsafeGetAttrPos \"{attr_esc}\" __parent) else {{ success = false; value = null; }}; __pos = if __posRes.success then __posRes.value else null; __valRes = if __pos == null && builtins.isAttrs __parent && (__parent ? {attr_sel}) then builtins.tryEval __parent.{attr_sel} else {{ success = false; value = null; }}; __val = if __valRes.success then __valRes.value else null; __metaPos = if builtins.isAttrs __val && builtins.isAttrs (__val.meta or null) && builtins.isString (__val.meta.position or null) then __val.meta.position else null; in if builtins.isAttrs __pos && builtins.isString (__pos.file or null) then {{ file = __pos.file; line = __pos.line or 1; column = __pos.column or 1; }} else if __metaPos != null then {{ metaPosition = __metaPos; }} else null"
    )
}

fn build_option_decl_expr(options_root_expr: &str, segments: &[String]) -> String {
    let target = nix_select_path("__opts", segments);
    format!(
        "let __opts = ({options_root_expr}); __cur = if __opts != null then ({target} or null) else null; __decls = if builtins.isAttrs __cur && ((__cur._type or null) == \"option\") then (builtins.tryEval (builtins.filter builtins.isString (__cur.declarations or []))).value or [] else []; in if __decls != [] then {{ file = builtins.head __decls; line = 1; column = 1; }} else null"
    )
}

// --- Lightweight Nix Lexical Scanner & Context Extractors ---

#[derive(Clone, Debug, PartialEq, Eq)]
enum LexTokKind {
    Ident(String),
    StringLit,
    Dot,
    Ellipsis,
    LBrace,
    RBrace,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Assign,
    Semi,
    Colon,
    Comma,
    Question,
    At,
    Update,
    Other,
}

#[derive(Clone, Debug)]
struct LexTok {
    kind: LexTokKind,
    end: usize,
}

struct LexResult {
    tokens: Vec<LexTok>,
    ended_in_string_or_comment: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LexMode {
    Code { brace_depth: usize },
    DoubleString,
    IndentedString,
}

fn is_nix_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_nix_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'\'')
}

/// Tokenize a Nix source prefix cleanly, handling `#` comments, `/* ... */` comments,
/// `"..."` and `''...''` strings, and nested `${...}` interpolations.
fn scan_nix_tokens(src: &str) -> LexResult {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens = Vec::new();
    let mut modes = vec![LexMode::Code { brace_depth: 0 }];
    let mut in_comment = false;

    while i < len {
        match *modes.last().unwrap_or(&LexMode::Code { brace_depth: 0 }) {
            LexMode::DoubleString => {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                } else if bytes[i] == b'$' && i + 1 < len && bytes[i + 1] == b'{' {
                    modes.push(LexMode::Code { brace_depth: 0 });
                    i += 2;
                } else if bytes[i] == b'"' {
                    modes.pop();
                    tokens.push(LexTok {
                        kind: LexTokKind::StringLit,
                        end: i + 1,
                    });
                    i += 1;
                } else {
                    i += 1;
                }
            }
            LexMode::IndentedString => {
                if bytes[i] == b'\'' && i + 1 < len && bytes[i + 1] == b'\'' {
                    if i + 2 < len && matches!(bytes[i + 2], b'\'' | b'$') {
                        i += 3;
                    } else if i + 2 < len && bytes[i + 2] == b'\\' {
                        i = (i + 4).min(len);
                    } else {
                        modes.pop();
                        tokens.push(LexTok {
                            kind: LexTokKind::StringLit,
                            end: i + 2,
                        });
                        i += 2;
                    }
                } else if bytes[i] == b'$' && i + 1 < len && bytes[i + 1] == b'{' {
                    modes.push(LexMode::Code { brace_depth: 0 });
                    i += 2;
                } else {
                    i += 1;
                }
            }
            LexMode::Code { brace_depth } => {
                let b = bytes[i];
                if b.is_ascii_whitespace() {
                    i += 1;
                    continue;
                }
                // Line comment `# ...`
                if b == b'#' {
                    in_comment = true;
                    while i < len && bytes[i] != b'\n' {
                        i += 1;
                    }
                    if i < len && bytes[i] == b'\n' {
                        in_comment = false;
                        i += 1;
                    }
                    continue;
                }
                // Block comment `/* ... */`
                if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    in_comment = true;
                    i += 2;
                    while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                        i += 1;
                    }
                    if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        in_comment = false;
                        i += 2;
                    } else {
                        i = len;
                    }
                    continue;
                }
                if b == b'"' {
                    modes.push(LexMode::DoubleString);
                    i += 1;
                    continue;
                }
                if b == b'\'' && i + 1 < len && bytes[i + 1] == b'\'' {
                    modes.push(LexMode::IndentedString);
                    i += 2;
                    continue;
                }
                if b == b'{' {
                    if let Some(LexMode::Code { brace_depth: d }) = modes.last_mut() {
                        *d += 1;
                    }
                    tokens.push(LexTok {
                        kind: LexTokKind::LBrace,
                        end: i + 1,
                    });
                    i += 1;
                    continue;
                }
                if b == b'}' {
                    if brace_depth == 0 && modes.len() > 1 {
                        modes.pop();
                    } else {
                        if let Some(LexMode::Code { brace_depth: d }) = modes.last_mut() {
                            *d = d.saturating_sub(1);
                        }
                        tokens.push(LexTok {
                            kind: LexTokKind::RBrace,
                            end: i + 1,
                        });
                    }
                    i += 1;
                    continue;
                }
                if b == b'.' && i + 2 < len && bytes[i + 1] == b'.' && bytes[i + 2] == b'.' {
                    tokens.push(LexTok {
                        kind: LexTokKind::Ellipsis,
                        end: i + 3,
                    });
                    i += 3;
                    continue;
                }
                if b == b'/' && i + 1 < len && bytes[i + 1] == b'/' {
                    tokens.push(LexTok {
                        kind: LexTokKind::Update,
                        end: i + 2,
                    });
                    i += 2;
                    continue;
                }
                // Relative/absolute path literals like `./foo.nix` or `/foo/bar`
                if (b == b'.' && i + 1 < len && bytes[i + 1] == b'/')
                    || (b == b'.' && i + 2 < len && bytes[i + 1] == b'.' && bytes[i + 2] == b'/')
                {
                    while i < len
                        && (bytes[i].is_ascii_alphanumeric()
                            || matches!(bytes[i], b'/' | b'.' | b'_' | b'-' | b'+'))
                    {
                        i += 1;
                    }
                    tokens.push(LexTok {
                        kind: LexTokKind::Other,
                        end: i,
                    });
                    continue;
                }
                if is_nix_ident_start(b) {
                    let start = i;
                    i += 1;
                    while i < len && is_nix_ident_cont(bytes[i]) {
                        i += 1;
                    }
                    tokens.push(LexTok {
                        kind: LexTokKind::Ident(src[start..i].to_owned()),
                        end: i,
                    });
                    continue;
                }
                let kind = match b {
                    b'.' => LexTokKind::Dot,
                    b'(' => LexTokKind::LParen,
                    b')' => LexTokKind::RParen,
                    b'[' => LexTokKind::LBracket,
                    b']' => LexTokKind::RBracket,
                    b'=' => {
                        if i + 1 < len && bytes[i + 1] == b'=' {
                            tokens.push(LexTok {
                                kind: LexTokKind::Other,
                                end: i + 2,
                            });
                            i += 2;
                            continue;
                        }
                        LexTokKind::Assign
                    }
                    b';' => LexTokKind::Semi,
                    b':' => LexTokKind::Colon,
                    b',' => LexTokKind::Comma,
                    b'?' => LexTokKind::Question,
                    b'@' => LexTokKind::At,
                    _ => LexTokKind::Other,
                };
                tokens.push(LexTok { kind, end: i + 1 });
                i += 1;
            }
        }
    }

    let ended_in_string_or_comment = in_comment
        || matches!(
            modes.last(),
            Some(LexMode::DoubleString | LexMode::IndentedString)
        );
    LexResult {
        tokens,
        ended_in_string_or_comment,
    }
}

/// Extract top-level lambda formal parameters (e.g. `{ hex, pkgs, lib, config, ... }:`).
/// Works both on valid ASTs and on incomplete buffers while the user is mid-keystroke.
fn extract_top_level_params(text: &str) -> Vec<String> {
    if let Ok(ast) = parse(text) {
        let mut cur = ast.root;
        for _ in 0..4 {
            match ast.expr(cur) {
                Expr::Lambda { param, .. } => {
                    let mut out = Vec::new();
                    match param {
                        Param::Ident(sp) => out.push(sp.slice(text).to_owned()),
                        Param::Pattern { bind, formals, .. } => {
                            for fp in ast.formal_params(formals) {
                                out.push(fp.name.slice(text).to_owned());
                            }
                            if let Some(b) = bind {
                                let bname = b.slice(text).to_owned();
                                if !out.contains(&bname) {
                                    out.push(bname);
                                }
                            }
                        }
                    }
                    return out;
                }
                Expr::LetIn { body, .. } | Expr::With { body, .. } | Expr::Assert { body, .. } => {
                    cur = body;
                }
                _ => break,
            }
        }
    }

    // Fallback token scan for incomplete documents while editing.
    let lex = scan_nix_tokens(text);
    let toks = &lex.tokens;
    if toks.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut idx = 0usize;
    // Handle `args@{ a, b, ... }:` or `x:`
    if let LexTokKind::Ident(ref name) = toks[0].kind {
        if matches!(toks.get(1).map(|t| &t.kind), Some(LexTokKind::Colon)) {
            return vec![name.clone()];
        }
        if matches!(toks.get(1).map(|t| &t.kind), Some(LexTokKind::At))
            && matches!(toks.get(2).map(|t| &t.kind), Some(LexTokKind::LBrace))
        {
            out.push(name.clone());
            idx = 2;
        } else {
            return Vec::new();
        }
    }
    if !matches!(toks.get(idx).map(|t| &t.kind), Some(LexTokKind::LBrace)) {
        return Vec::new();
    }
    idx += 1;
    let mut depth = 0usize;
    let mut expect_param = true;
    while idx < toks.len() {
        match &toks[idx].kind {
            LexTokKind::LBrace | LexTokKind::LParen | LexTokKind::LBracket => {
                depth += 1;
            }
            LexTokKind::RBrace if depth == 0 => {
                // Verify `:` (or `@bind :`) follows the closing brace.
                let next = toks.get(idx + 1).map(|t| &t.kind);
                if matches!(next, Some(LexTokKind::Colon)) {
                    return out;
                }
                if matches!(next, Some(LexTokKind::At))
                    && let Some(LexTokKind::Ident(bname)) = toks.get(idx + 2).map(|t| &t.kind)
                    && matches!(toks.get(idx + 3).map(|t| &t.kind), Some(LexTokKind::Colon))
                {
                    if !out.contains(bname) {
                        out.push(bname.clone());
                    }
                    return out;
                }
                return Vec::new();
            }
            LexTokKind::RBrace | LexTokKind::RParen | LexTokKind::RBracket => {
                depth = depth.saturating_sub(1);
            }
            LexTokKind::Comma if depth == 0 => {
                expect_param = true;
            }
            LexTokKind::Question if depth == 0 => {
                expect_param = false;
            }
            LexTokKind::Ident(name) if depth == 0 && expect_param => {
                if !NIX_KEYWORDS.contains(&name.as_str()) && !out.contains(name) {
                    out.push(name.clone());
                }
                expect_param = false;
            }
            _ => {}
        }
        idx += 1;
    }
    Vec::new()
}

fn is_module_document(top_params: &[String]) -> bool {
    top_params
        .iter()
        .any(|p| matches!(p.as_str(), "config" | "options"))
}

fn extract_static_select_chain(ast: &Ast, src: &str, id: ExprId) -> Option<Vec<String>> {
    match ast.expr(id) {
        Expr::Ident(sp) => Some(vec![sp.slice(src).to_owned()]),
        Expr::Select {
            target,
            path,
            default: None,
        } => {
            let mut base = extract_static_select_chain(ast, src, target)?;
            for &seg in ast.attr_segments(path) {
                base.push(attr_segment_static_name(ast, seg, src)?);
            }
            Some(base)
        }
        _ => None,
    }
}

/// Extract local `let` & `inherit (from)` dotted path aliases (e.g. `g = hex.k8s.gateway-api;`,
/// `inherit (hex.k8s.svc) metabase;`). Works both on parsed ASTs and incomplete buffers.
fn extract_local_aliases(text: &str) -> HashMap<String, Vec<String>> {
    let mut aliases = HashMap::new();
    if let Ok(ast) = parse(text) {
        for expr in &ast.exprs {
            if let Expr::LetIn { bindings, .. } = *expr {
                for b in ast.bindings(bindings) {
                    match *b {
                        Binding::Attr { path, value, .. } => {
                            let segs = ast.attr_segments(path);
                            if segs.len() == 1
                                && let Some(name) = attr_segment_static_name(&ast, segs[0], text)
                                && let Some(chain) = extract_static_select_chain(&ast, text, value)
                            {
                                aliases.insert(name, chain);
                            }
                        }
                        Binding::Inherit {
                            from: Some(from_expr),
                            attrs,
                            ..
                        } => {
                            if let Some(base) = extract_static_select_chain(&ast, text, from_expr) {
                                for &seg in ast.attr_segments(attrs) {
                                    if let Some(name) = attr_segment_static_name(&ast, seg, text) {
                                        let mut full = base.clone();
                                        full.push(name.clone());
                                        aliases.insert(name, full);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        return aliases;
    }

    // Fallback token scan for incomplete buffers (e.g. while typing `g.http.`).
    let lex = scan_nix_tokens(text);
    let toks = &lex.tokens;
    let mut i = 0usize;
    let mut let_depth = 0usize;
    let mut brace_depth = 0usize;
    let mut let_brace_depths: Vec<usize> = Vec::new();

    while i < toks.len() {
        match &toks[i].kind {
            LexTokKind::LBrace => {
                brace_depth += 1;
                i += 1;
            }
            LexTokKind::RBrace => {
                brace_depth = brace_depth.saturating_sub(1);
                i += 1;
            }
            LexTokKind::Ident(kw) if kw == "let" => {
                let_depth += 1;
                let_brace_depths.push(brace_depth);
                i += 1;
            }
            LexTokKind::Ident(kw) if kw == "in" => {
                if let_brace_depths.last() == Some(&brace_depth) {
                    let_brace_depths.pop();
                    let_depth = let_depth.saturating_sub(1);
                }
                i += 1;
            }
            LexTokKind::Ident(kw)
                if kw == "inherit"
                    && let_depth > 0
                    && let_brace_depths.last() == Some(&brace_depth) =>
            {
                // Match `inherit (a.b.c) x y;`
                if matches!(toks.get(i + 1).map(|t| &t.kind), Some(LexTokKind::LParen)) {
                    let mut j = i + 2;
                    let mut base = Vec::new();
                    let mut valid = true;
                    while j < toks.len() {
                        match &toks[j].kind {
                            LexTokKind::Ident(seg) => {
                                base.push(seg.clone());
                                j += 1;
                                if matches!(toks.get(j).map(|t| &t.kind), Some(LexTokKind::Dot)) {
                                    j += 1;
                                } else {
                                    break;
                                }
                            }
                            _ => {
                                valid = false;
                                break;
                            }
                        }
                    }
                    if valid
                        && !base.is_empty()
                        && matches!(toks.get(j).map(|t| &t.kind), Some(LexTokKind::RParen))
                    {
                        j += 1;
                        while j < toks.len() {
                            match &toks[j].kind {
                                LexTokKind::Ident(attr) => {
                                    let mut full = base.clone();
                                    full.push(attr.clone());
                                    aliases.insert(attr.clone(), full);
                                    j += 1;
                                }
                                LexTokKind::Semi => {
                                    j += 1;
                                    break;
                                }
                                _ => break,
                            }
                        }
                        i = j;
                        continue;
                    }
                }
                i += 1;
            }
            LexTokKind::Ident(lhs)
                if let_depth > 0
                    && let_brace_depths.last() == Some(&brace_depth)
                    && !NIX_KEYWORDS.contains(&lhs.as_str())
                    && matches!(toks.get(i + 1).map(|t| &t.kind), Some(LexTokKind::Assign)) =>
            {
                let mut j = i + 2;
                let mut chain = Vec::new();
                while j < toks.len() {
                    if let LexTokKind::Ident(seg) = &toks[j].kind
                        && !NIX_KEYWORDS.contains(&seg.as_str())
                    {
                        chain.push(seg.clone());
                        j += 1;
                        if matches!(toks.get(j).map(|t| &t.kind), Some(LexTokKind::Dot)) {
                            j += 1;
                        } else {
                            break;
                        }
                    } else {
                        chain.clear();
                        break;
                    }
                }
                if !chain.is_empty()
                    && matches!(toks.get(j).map(|t| &t.kind), Some(LexTokKind::Semi))
                {
                    aliases.insert(lhs.clone(), chain);
                    i = j + 1;
                    continue;
                }
                i += 1;
            }
            _ => i += 1,
        }
    }

    aliases
}

/// Chase local `let` / `inherit` alias chains back to their root parameter, with cycle protection.
fn resolve_alias_chain(segments: &[String], aliases: &HashMap<String, Vec<String>>) -> Vec<String> {
    if segments.is_empty() {
        return Vec::new();
    }
    let mut cur = segments.to_vec();
    let mut visited: HashSet<String> = HashSet::new();
    for _ in 0..16 {
        let head = cur[0].clone();
        if !visited.insert(head.clone()) {
            break;
        }
        if let Some(target) = aliases.get(&head) {
            let mut next = target.clone();
            next.extend_from_slice(&cur[1..]);
            cur = next;
        } else {
            break;
        }
    }
    cur
}

/// Extract formal parameters of a locally-defined pattern lambda (e.g.
/// `route = { name, path ? "/", filters ? [ ] }: ...`) for instant zero-daemon completions!
fn extract_local_lambda_formals(text: &str, fn_name: &str) -> Option<Vec<(String, bool)>> {
    if let Ok(ast) = parse(text) {
        for expr in &ast.exprs {
            if let Expr::LetIn { bindings, .. } | Expr::AttrSet { bindings, .. } = *expr {
                for b in ast.bindings(bindings) {
                    if let Binding::Attr { path, value, .. } = *b {
                        let segs = ast.attr_segments(path);
                        if segs.len() == 1
                            && attr_segment_static_name(&ast, segs[0], text).as_deref()
                                == Some(fn_name)
                            && let Expr::Lambda {
                                param: Param::Pattern { formals, .. },
                                ..
                            } = ast.expr(value)
                        {
                            return Some(
                                ast.formal_params(formals)
                                    .iter()
                                    .map(|fp| {
                                        (fp.name.slice(text).to_owned(), fp.default.is_some())
                                    })
                                    .collect(),
                            );
                        }
                    }
                }
            }
        }
    }

    // Fallback token scan for incomplete buffers.
    let lex = scan_nix_tokens(text);
    let toks = &lex.tokens;
    for i in 0..toks.len() {
        if let LexTokKind::Ident(name) = &toks[i].kind
            && name == fn_name
            && matches!(toks.get(i + 1).map(|t| &t.kind), Some(LexTokKind::Assign))
            && matches!(toks.get(i + 2).map(|t| &t.kind), Some(LexTokKind::LBrace))
        {
            let mut j = i + 3;
            let mut depth = 0usize;
            let mut formals: Vec<(String, bool)> = Vec::new();
            let mut expect_param = true;
            while j < toks.len() {
                match &toks[j].kind {
                    LexTokKind::LBrace | LexTokKind::LParen | LexTokKind::LBracket => depth += 1,
                    LexTokKind::RBrace if depth == 0 => {
                        if matches!(toks.get(j + 1).map(|t| &t.kind), Some(LexTokKind::Colon))
                            || (matches!(toks.get(j + 1).map(|t| &t.kind), Some(LexTokKind::At))
                                && matches!(
                                    toks.get(j + 3).map(|t| &t.kind),
                                    Some(LexTokKind::Colon)
                                ))
                        {
                            return Some(formals);
                        }
                        break;
                    }
                    LexTokKind::RBrace | LexTokKind::RParen | LexTokKind::RBracket => {
                        depth = depth.saturating_sub(1);
                    }
                    LexTokKind::Comma if depth == 0 => expect_param = true,
                    LexTokKind::Question if depth == 0 => {
                        if let Some(last) = formals.last_mut() {
                            last.1 = true;
                        }
                        expect_param = false;
                    }
                    LexTokKind::Ident(pname) if depth == 0 && expect_param => {
                        if !NIX_KEYWORDS.contains(&pname.as_str()) {
                            formals.push((pname.clone(), false));
                        }
                        expect_param = false;
                    }
                    _ => {}
                }
                j += 1;
            }
        }
    }
    None
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DottedCompletionContext {
    base_segments: Vec<String>,
    typed_prefix: String,
}

fn extract_dotted_completion_context(text: &str, offset: usize) -> Option<DottedCompletionContext> {
    let off = offset.min(text.len());
    let prefix = &text[..off];
    let lex = scan_nix_tokens(prefix);
    if lex.ended_in_string_or_comment {
        return None;
    }
    let toks = &lex.tokens;
    if toks.is_empty() {
        return None;
    }

    let mut idx = toks.len() - 1;
    let mut typed_prefix = String::new();

    // Case 1: `a.b.pref|` (ident immediately touching cursor)
    if let LexTokKind::Ident(ref s) = toks[idx].kind
        && toks[idx].end == off
        && idx >= 1
        && matches!(toks[idx - 1].kind, LexTokKind::Dot)
    {
        typed_prefix = s.clone();
        idx -= 1;
    }

    // Now `toks[idx]` must be a `.` (and if typed_prefix is empty, dot should touch cursor or be followed only by whitespace).
    if !matches!(toks[idx].kind, LexTokKind::Dot) {
        return None;
    }
    if idx == 0 {
        return None;
    }

    let mut rev_segs = Vec::new();
    let mut cur = idx - 1;
    loop {
        if let LexTokKind::Ident(ref seg) = toks[cur].kind
            && !NIX_KEYWORDS.contains(&seg.as_str())
        {
            rev_segs.push(seg.clone());
            if cur >= 2 && matches!(toks[cur - 1].kind, LexTokKind::Dot) {
                cur -= 2;
            } else {
                break;
            }
        } else {
            break;
        }
    }

    if rev_segs.is_empty() {
        return None;
    }
    rev_segs.reverse();
    Some(DottedCompletionContext {
        base_segments: rev_segs,
        typed_prefix,
    })
}

fn is_module_wrapper_callee(segs: &[String]) -> bool {
    matches!(
        segs.last().map(String::as_str),
        Some(
            "mkIf"
                | "mkMerge"
                | "mkDefault"
                | "mkForce"
                | "mkAfter"
                | "mkBefore"
                | "mkOrder"
                | "mkOverride"
        )
    )
}

/// Extract a trailing dotted identifier chain ending at `end_idx` (inclusive), returning
/// `(segments, start_tok_idx)`.
fn extract_dotted_chain_ending_at(toks: &[LexTok], end_idx: usize) -> Option<(Vec<String>, usize)> {
    let mut cur = end_idx;
    // Allow optional parenthesized callee `(g.http.build) { ... }`.
    let mut paren_wrapped = false;
    if matches!(toks[cur].kind, LexTokKind::RParen) {
        if cur == 0 {
            return None;
        }
        cur -= 1;
        paren_wrapped = true;
    }

    let mut rev = Vec::new();
    let start_idx;
    loop {
        if let LexTokKind::Ident(ref seg) = toks[cur].kind
            && !NIX_KEYWORDS.contains(&seg.as_str())
        {
            rev.push(seg.clone());
            if cur >= 2 && matches!(toks[cur - 1].kind, LexTokKind::Dot) {
                cur -= 2;
            } else {
                start_idx = cur;
                break;
            }
        } else {
            return None;
        }
    }

    if paren_wrapped {
        if start_idx == 0 || !matches!(toks[start_idx - 1].kind, LexTokKind::LParen) {
            return None;
        }
        rev.reverse();
        return Some((rev, start_idx - 1));
    }

    rev.reverse();
    Some((rev, start_idx))
}

/// If the token sequence immediately preceding `brace_idx` is a `mkIf <cond>` / `lib.mkIf <cond>`
/// wrapper, return the starting token index of that wrapper (e.g. `lib` or `mkIf`).
fn preceding_mk_if_start(toks: &[LexTok], brace_idx: usize) -> Option<usize> {
    if brace_idx < 2 {
        return None;
    }
    // Look back over a single condition argument (either `(...)` or a dotted ident chain).
    let cond_start = if matches!(toks[brace_idx - 1].kind, LexTokKind::RParen) {
        let mut depth = 0usize;
        let mut j = brace_idx - 1;
        loop {
            match toks[j].kind {
                LexTokKind::RParen => depth += 1,
                LexTokKind::LParen => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        break Some(j);
                    }
                }
                _ => {}
            }
            if j == 0 {
                break None;
            }
            j -= 1;
        }
    } else {
        extract_dotted_chain_ending_at(toks, brace_idx - 1).map(|(_, s)| s)
    };

    let cs = cond_start?;
    if cs == 0 {
        return None;
    }
    extract_dotted_chain_ending_at(toks, cs - 1).and_then(|(fn_segs, fn_start)| {
        if is_module_wrapper_callee(&fn_segs) {
            Some(fn_start)
        } else {
            None
        }
    })
}

fn is_preceded_by_mk_if(toks: &[LexTok], brace_idx: usize) -> bool {
    preceding_mk_if_start(toks, brace_idx).is_some()
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CallAttrsetContext {
    callee_segments: Vec<String>,
    typed_prefix: String,
    existing_keys: Vec<String>,
}

/// Detect when the cursor is inside an attrset argument passed to a function call, e.g.
/// `(g.http.build { name = "x"; <Tab> })` or `(hex.k8s.services.build { <Tab> })`.
fn extract_call_attrset_context(text: &str, offset: usize) -> Option<CallAttrsetContext> {
    let off = offset.min(text.len());
    let prefix = &text[..off];
    let lex = scan_nix_tokens(prefix);
    if lex.ended_in_string_or_comment {
        return None;
    }
    let toks = &lex.tokens;

    enum Frame {
        Brace {
            tok_idx: usize,
            callee: Option<Vec<String>>,
        },
        Paren,
        Bracket,
    }

    let mut stack: Vec<Frame> = Vec::new();
    for i in 0..toks.len() {
        match toks[i].kind {
            LexTokKind::LBrace => {
                let callee = if i > 0 && !is_preceded_by_mk_if(toks, i) {
                    extract_dotted_chain_ending_at(toks, i - 1).and_then(|(segs, start_idx)| {
                        if is_module_wrapper_callee(&segs) {
                            return None;
                        }
                        // Ensure we aren't mistaking an argument to another call like `mkIf cond {`
                        // or `f a {` where `a` is itself an argument rather than the callee.
                        // If preceded by `=`, `(`, `[`, `:`, `in`, `then`, `else`, `//`, `++`, `;`, `{`,
                        // or start of file, `segs` is cleanly the callee!
                        let valid_before = start_idx == 0
                            || matches!(
                                &toks[start_idx - 1].kind,
                                LexTokKind::Assign
                                    | LexTokKind::LParen
                                    | LexTokKind::LBracket
                                    | LexTokKind::LBrace
                                    | LexTokKind::Colon
                                    | LexTokKind::Semi
                                    | LexTokKind::Comma
                                    | LexTokKind::Update
                                    | LexTokKind::Other
                            )
                            || matches!(
                                &toks[start_idx - 1].kind,
                                LexTokKind::Ident(kw)
                                    if matches!(
                                        kw.as_str(),
                                        "in" | "then" | "else" | "with" | "assert" | "or"
                                    )
                            );
                        if valid_before { Some(segs) } else { None }
                    })
                } else {
                    None
                };
                stack.push(Frame::Brace { tok_idx: i, callee });
            }
            LexTokKind::RBrace => {
                if matches!(stack.last(), Some(Frame::Brace { .. })) {
                    stack.pop();
                }
            }
            LexTokKind::LParen => stack.push(Frame::Paren),
            LexTokKind::RParen => {
                if matches!(stack.last(), Some(Frame::Paren)) {
                    stack.pop();
                }
            }
            LexTokKind::LBracket => stack.push(Frame::Bracket),
            LexTokKind::RBracket => {
                if matches!(stack.last(), Some(Frame::Bracket)) {
                    stack.pop();
                }
            }
            _ => {}
        }
    }

    let Some(Frame::Brace {
        tok_idx,
        callee: Some(callee_segments),
    }) = stack.pop()
    else {
        return None;
    };

    // Inspect statements inside this `{ ... }` at local depth 0.
    let mut existing_keys = Vec::new();
    let mut depth = 0usize;
    let mut stmt_start = tok_idx + 1;
    for i in (tok_idx + 1)..toks.len() {
        match toks[i].kind {
            LexTokKind::LBrace | LexTokKind::LParen | LexTokKind::LBracket => depth += 1,
            LexTokKind::RBrace | LexTokKind::RParen | LexTokKind::RBracket => {
                depth = depth.saturating_sub(1);
            }
            LexTokKind::Semi if depth == 0 => {
                collect_statement_keys(&toks[stmt_start..i], &mut existing_keys);
                stmt_start = i + 1;
            }
            _ => {}
        }
    }

    let trailing = &toks[stmt_start..];
    if trailing.is_empty() {
        return Some(CallAttrsetContext {
            callee_segments,
            typed_prefix: String::new(),
            existing_keys,
        });
    }
    // Single partial identifier at key position touching cursor (no `=`, no `.`, not `inherit`).
    if trailing.len() == 1
        && let LexTokKind::Ident(ref s) = trailing[0].kind
        && trailing[0].end == off
        && s != "inherit"
    {
        return Some(CallAttrsetContext {
            callee_segments,
            typed_prefix: s.clone(),
            existing_keys,
        });
    }
    None
}

fn collect_statement_keys(stmt: &[LexTok], out: &mut Vec<String>) {
    if stmt.is_empty() {
        return;
    }
    if let LexTokKind::Ident(kw) = &stmt[0].kind
        && kw == "inherit"
    {
        let mut i = 1usize;
        if matches!(stmt.get(i).map(|t| &t.kind), Some(LexTokKind::LParen)) {
            while i < stmt.len() && !matches!(stmt[i].kind, LexTokKind::RParen) {
                i += 1;
            }
            i += 1;
        }
        while i < stmt.len() {
            if let LexTokKind::Ident(attr) = &stmt[i].kind {
                out.push(attr.clone());
            }
            i += 1;
        }
        return;
    }
    if let LexTokKind::Ident(key) = &stmt[0].kind {
        out.push(key.clone());
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OptionPathContext {
    parent_segments: Vec<String>,
    typed_prefix: String,
    prefer_home: bool,
}

fn normalize_module_option_prefix(raw_segs: Vec<String>) -> (Vec<String>, bool) {
    let mut segs = raw_segs;
    if segs.first().map(String::as_str) == Some("config") {
        segs.remove(0);
    }
    // `home-manager.users.<user>.<option...>` -> resolve against Home-Manager options!
    if segs.len() >= 3 && segs[0] == "home-manager" && segs[1] == "users" {
        return (segs[3..].to_vec(), true);
    }
    let prefer_home = matches!(
        segs.first().map(String::as_str),
        Some("home" | "wayland" | "xsession" | "dconf" | "gtk" | "qt")
    );
    (segs, prefer_home)
}

/// Extract the NixOS / Home-Manager option path at `offset` in key position, supporting
/// dotted paths (`services.nginx.<Tab>`), nested attrsets (`services = { nginx = { <Tab> }; };`),
/// `config = { ... };`, `lib.mkIf cond { ... }`, and `home-manager.users.<user> = { ... };`.
fn extract_module_option_path(text: &str, offset: usize) -> Option<OptionPathContext> {
    let off = offset.min(text.len());
    let prefix = &text[..off];
    let lex = scan_nix_tokens(prefix);
    if lex.ended_in_string_or_comment {
        return None;
    }
    let toks = &lex.tokens;

    enum Frame {
        Brace {
            tok_idx: usize,
            is_module: bool,
            prefix_segs: Vec<String>,
        },
        Paren,
        Bracket {
            is_mk_merge: bool,
        },
    }

    let mut stack: Vec<Frame> = Vec::new();
    let mut seen_top_module_brace = false;

    for i in 0..toks.len() {
        match toks[i].kind {
            LexTokKind::LBrace => {
                let mut is_module = false;
                let mut prefix_segs = Vec::new();

                // Case A: top-level module body `{ ... }` after `:` of top-level lambda or `in` of top-level `let`.
                if stack.is_empty() && !seen_top_module_brace {
                    let is_body_open = i > 0
                        && (matches!(toks[i - 1].kind, LexTokKind::Colon)
                            || matches!(&toks[i - 1].kind, LexTokKind::Ident(kw) if kw == "in"));
                    if is_body_open {
                        is_module = true;
                        seen_top_module_brace = true;
                    }
                } else if let Some(Frame::Brace {
                    is_module: parent_mod,
                    prefix_segs: parent_prefix,
                    tok_idx: parent_tok_idx,
                }) = stack.last()
                    && *parent_mod
                {
                    // Case B: `foo.bar = { ... }` inside a module attrset.
                    if i >= 2 && matches!(toks[i - 1].kind, LexTokKind::Assign) {
                        if let Some((lhs_segs, lhs_start)) =
                            extract_dotted_chain_ending_at(toks, i - 2)
                        {
                            // Ensure LHS begins at statement start (right after parent `{` or `;`).
                            let at_stmt_start = lhs_start == parent_tok_idx + 1
                                || matches!(toks[lhs_start - 1].kind, LexTokKind::Semi);
                            if at_stmt_start {
                                is_module = true;
                                prefix_segs = parent_prefix.clone();
                                prefix_segs.extend(lhs_segs);
                            }
                        }
                    } else if let Some(mkif_start) = preceding_mk_if_start(toks, i) {
                        // Case C: `lib.mkIf cond { ... }` or `services.nginx = lib.mkIf cond { ... }`.
                        is_module = true;
                        prefix_segs = parent_prefix.clone();
                        if mkif_start >= 2
                            && matches!(toks[mkif_start - 1].kind, LexTokKind::Assign)
                            && let Some((lhs_segs, lhs_start)) =
                                extract_dotted_chain_ending_at(toks, mkif_start - 2)
                            && (lhs_start == parent_tok_idx + 1
                                || matches!(toks[lhs_start - 1].kind, LexTokKind::Semi))
                        {
                            prefix_segs.extend(lhs_segs);
                        }
                    }
                } else if let Some(Frame::Bracket { is_mk_merge: true }) = stack.last() {
                    // Case D: `lib.mkMerge [ { ... } ]` inherits enclosing module prefix!
                    if let Some(Frame::Brace {
                        is_module: true,
                        prefix_segs: parent_prefix,
                        ..
                    }) = stack
                        .iter()
                        .rev()
                        .find(|f| matches!(f, Frame::Brace { .. }))
                    {
                        is_module = true;
                        prefix_segs = parent_prefix.clone();
                    }
                } else if is_preceded_by_mk_if(toks, i) {
                    // Case E: top-level `lib.mkIf cond { ... }` or `config = lib.mkIf cond { ... }`
                    if let Some(Frame::Brace {
                        is_module: true,
                        prefix_segs: parent_prefix,
                        ..
                    }) = stack
                        .iter()
                        .rev()
                        .find(|f| matches!(f, Frame::Brace { .. }))
                    {
                        is_module = true;
                        prefix_segs = parent_prefix.clone();
                    }
                }

                stack.push(Frame::Brace {
                    tok_idx: i,
                    is_module,
                    prefix_segs,
                });
            }
            LexTokKind::RBrace => {
                if matches!(stack.last(), Some(Frame::Brace { .. })) {
                    stack.pop();
                }
            }
            LexTokKind::LParen => stack.push(Frame::Paren),
            LexTokKind::RParen => {
                if matches!(stack.last(), Some(Frame::Paren)) {
                    stack.pop();
                }
            }
            LexTokKind::LBracket => {
                let is_mk_merge = i > 0
                    && extract_dotted_chain_ending_at(toks, i - 1).is_some_and(|(segs, _)| {
                        segs.last().map(String::as_str) == Some("mkMerge")
                    });
                stack.push(Frame::Bracket { is_mk_merge });
            }
            LexTokKind::RBracket => {
                if matches!(stack.last(), Some(Frame::Bracket { .. })) {
                    stack.pop();
                }
            }
            _ => {}
        }
    }

    let Some(Frame::Brace {
        tok_idx,
        is_module: true,
        prefix_segs,
    }) = stack.pop()
    else {
        return None;
    };

    // Find trailing statement inside this module `{ ... }` at local depth 0.
    let mut depth = 0usize;
    let mut stmt_start = tok_idx + 1;
    for (i, tok) in toks.iter().enumerate().skip(tok_idx + 1) {
        match tok.kind {
            LexTokKind::LBrace | LexTokKind::LParen | LexTokKind::LBracket => depth += 1,
            LexTokKind::RBrace | LexTokKind::RParen | LexTokKind::RBracket => {
                depth = depth.saturating_sub(1);
            }
            LexTokKind::Semi if depth == 0 => {
                stmt_start = i + 1;
            }
            _ => {}
        }
    }

    let trailing = &toks[stmt_start..];
    // If there is an `=` in the trailing statement, we're in value position, not option key position.
    if trailing
        .iter()
        .any(|t| matches!(t.kind, LexTokKind::Assign))
    {
        return None;
    }

    let mut full_parent = prefix_segs;
    let mut typed_prefix = String::new();

    if !trailing.is_empty() {
        // Trailing must be a dotted sequence of idents, optionally ending in `.` or partial ident.
        let mut j = 0usize;
        while j < trailing.len() {
            match &trailing[j].kind {
                LexTokKind::Ident(seg) if !NIX_KEYWORDS.contains(&seg.as_str()) => {
                    let is_last = j + 1 == trailing.len();
                    if is_last {
                        if trailing[j].end == off {
                            typed_prefix = seg.clone();
                        } else {
                            return None;
                        }
                    } else if matches!(trailing[j + 1].kind, LexTokKind::Dot) {
                        full_parent.push(seg.clone());
                        j += 2;
                        continue;
                    } else {
                        return None;
                    }
                    j += 1;
                }
                _ => return None,
            }
        }
    }

    let (parent_segments, prefer_home) = normalize_module_option_prefix(full_parent);
    Some(OptionPathContext {
        parent_segments,
        typed_prefix,
        prefer_home,
    })
}

/// Extract full option path for hover on an option attribute key (e.g. hovering `enable` in
/// `services.nginx.enable = true;` or `services = { nginx = { enable = true; }; };`).
fn extract_module_option_path_for_hover(text: &str, offset: usize) -> Option<(Vec<String>, bool)> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut pos = offset.min(bytes.len().saturating_sub(1));
    if !is_nix_ident_cont(bytes[pos]) && pos > 0 && is_nix_ident_cont(bytes[pos - 1]) {
        pos -= 1;
    }
    if !is_nix_ident_cont(bytes[pos]) {
        return None;
    }
    let mut end = pos + 1;
    while end < bytes.len() && is_nix_ident_cont(bytes[end]) {
        end += 1;
    }
    let ctx = extract_module_option_path(text, end)?;
    if ctx.typed_prefix.is_empty() {
        return None;
    }
    let mut full = ctx.parent_segments;
    full.push(ctx.typed_prefix);
    let (norm, prefer_home) = normalize_module_option_prefix(full);
    if norm.is_empty() {
        return None;
    }
    Some((norm, prefer_home || ctx.prefer_home))
}

// --- Response Formatters for Live `jixd` Queries ---

fn format_attr_completion_items(json_val: &Json, container_display: &str) -> Vec<Json> {
    let Some(arr) = json_val.as_array() else {
        return Vec::new();
    };
    arr.iter()
        .filter_map(|entry| {
            let name = entry.get("name").and_then(Json::as_str)?;
            let ty = entry.get("kind").and_then(Json::as_str).unwrap_or("attr");
            let lsp_kind = match ty {
                "lambda" => 3,                                               // Function
                "set" => 9,                                                  // Module / AttrSet
                "list" => 13,                                                // Variable
                "int" | "float" | "bool" | "string" | "path" | "null" => 12, // Value
                _ => 5,                                                      // Field
            };
            let detail = if ty == "attr" {
                format!("{container_display}.{name}")
            } else {
                format!("{ty} ({container_display}.{name})")
            };
            Some(json!({
                "label": name,
                "kind": lsp_kind,
                "detail": detail
            }))
        })
        .collect()
}

fn format_function_arg_completion_items(
    args_list: &[(String, bool)],
    callee_display: &str,
    typed_prefix: &str,
    existing_keys: &[String],
) -> Vec<Json> {
    let mut items = Vec::new();
    for (name, is_optional) in args_list {
        if !typed_prefix.is_empty() && !name.starts_with(typed_prefix) {
            continue;
        }
        if existing_keys.iter().any(|k| k == name) {
            continue;
        }
        let (detail, sort_prefix, doc) = if *is_optional {
            (
                "optional argument (? default)".to_owned(),
                "1",
                format!(
                    "**`{name}`** *(optional argument with `? default`)*\n\nFormal parameter of `{callee_display}`."
                ),
            )
        } else {
            (
                "required argument".to_owned(),
                "0",
                format!(
                    "**`{name}`** *(required argument)*\n\nRequired formal parameter of `{callee_display}`."
                ),
            )
        };
        items.push(json!({
            "label": name,
            "kind": 5,
            "detail": detail,
            "sortText": format!("{sort_prefix}_{name}"),
            "documentation": {
                "kind": "markdown",
                "value": doc
            }
        }));
    }
    items
}

fn format_option_completion_items(json_val: &Json, parent_segments: &[String]) -> Vec<Json> {
    let Some(arr) = json_val.as_array() else {
        return Vec::new();
    };
    let prefix_str = if parent_segments.is_empty() {
        String::new()
    } else {
        format!("{}.", parent_segments.join("."))
    };
    arr.iter()
        .filter_map(|entry| {
            let name = entry.get("name").and_then(Json::as_str)?;
            let is_opt = entry
                .get("isOption")
                .and_then(Json::as_bool)
                .unwrap_or(false);
            let ty = entry.get("type").and_then(Json::as_str);
            let default = entry.get("default").and_then(Json::as_str);
            let desc = entry.get("description").and_then(Json::as_str);
            let full_opt = format!("{prefix_str}{name}");

            let detail = if is_opt {
                ty.map(|t| format!("option :: {t}"))
                    .unwrap_or_else(|| "NixOS/HM option".to_owned())
            } else {
                "option namespace".to_owned()
            };

            let mut md = format!("**`{full_opt}`**");
            if let Some(t) = ty {
                md.push_str(&format!("\n\n**Type:** `{t}`"));
            }
            if let Some(d) = default {
                let compact: String = d.chars().take(120).collect();
                md.push_str(&format!("\n**Default:** `{compact}`"));
            }
            if let Some(text) = desc {
                md.push_str(&format!("\n\n{}", text.trim()));
            }

            Some(json!({
                "label": name,
                "kind": if is_opt { 10 } else { 9 },
                "detail": detail,
                "documentation": {
                    "kind": "markdown",
                    "value": md
                }
            }))
        })
        .collect()
}

fn format_option_hover_markdown(segments: &[String], json_val: &Json) -> Option<String> {
    if json_val.is_null() {
        return None;
    }
    let path_str = segments.join(".");
    let is_opt = json_val
        .get("isOption")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    if !is_opt {
        let count = json_val.get("subCount").and_then(Json::as_u64).unwrap_or(0);
        return Some(format!(
            "**`{path_str}`** *(NixOS / Home-Manager option namespace)*\n\nContains {count} sub-options."
        ));
    }

    let mut md = format!("**`{path_str}`** *(NixOS / Home-Manager option)*");
    if let Some(ty) = json_val.get("type").and_then(Json::as_str) {
        md.push_str(&format!("\n\n**Type:** `{ty}`"));
    }
    if let Some(def) = json_val.get("default").and_then(Json::as_str) {
        let compact: String = def.chars().take(180).collect();
        md.push_str(&format!("\n**Default:** `{compact}`"));
    }
    if let Some(desc) = json_val.get("description").and_then(Json::as_str) {
        let trimmed = desc.trim();
        if !trimmed.is_empty() {
            md.push_str(&format!("\n\n{trimmed}"));
        }
    }
    if let Some(decls) = json_val.get("declarations").and_then(Json::as_array) {
        let first_decls: Vec<&str> = decls.iter().filter_map(Json::as_str).take(2).collect();
        if !first_decls.is_empty() {
            md.push_str(&format!(
                "\n\n*Declared in:* `{}`",
                first_decls.join("`, `")
            ));
        }
    }
    Some(md)
}

fn parse_jixd_position_json(json_val: &Json) -> Option<Json> {
    if json_val.is_null() {
        return None;
    }
    if let Some(file) = json_val.get("file").and_then(Json::as_str) {
        let line = json_val
            .get("line")
            .and_then(Json::as_u64)
            .unwrap_or(1)
            .saturating_sub(1);
        let col = json_val
            .get("column")
            .and_then(Json::as_u64)
            .unwrap_or(1)
            .saturating_sub(1);
        return Some(json!({
            "uri": path_to_uri(Path::new(file)),
            "range": {
                "start": { "line": line, "character": col },
                "end": { "line": line, "character": col }
            }
        }));
    }
    if let Some(meta_pos) = json_val.get("metaPosition").and_then(Json::as_str)
        && let Some((file, line_str)) = meta_pos.rsplit_once(':')
    {
        let line = line_str.parse::<u64>().unwrap_or(1).saturating_sub(1);
        return Some(json!({
            "uri": path_to_uri(Path::new(file)),
            "range": {
                "start": { "line": line, "character": 0 },
                "end": { "line": line, "character": 0 }
            }
        }));
    }
    None
}

// --- Completions ---

fn is_after_builtins_jix_dot(text: &str, offset: usize) -> bool {
    let bytes = text.as_bytes();
    let mut pos = offset.min(bytes.len());
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'\'';
    while pos > 0 && is_id(bytes[pos - 1]) {
        pos -= 1;
    }
    let prefix = &text[..pos];
    let Some(before) = prefix.strip_suffix("builtins.jix.") else {
        return false;
    };
    before
        .as_bytes()
        .last()
        .is_none_or(|&b| !is_id(b) && b != b'.')
}

fn jix_builtin_completion_item(
    doc: &(
        &'static str,
        &'static str,
        &'static str,
        &'static str,
        &'static str,
    ),
) -> Json {
    let (name, signature, ..) = *doc;
    let is_const = !signature.contains("->");
    json!({
        "label": name,
        "kind": if is_const { 21 } else { 3 },
        "detail": format!("builtins.jix.{name} :: {signature}"),
        "documentation": {
            "kind": "markdown",
            "value": format_jix_builtin_markdown(doc)
        }
    })
}

fn is_after_builtins_dot(text: &str, offset: usize) -> bool {
    let bytes = text.as_bytes();
    let mut pos = offset.min(bytes.len());
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'\'';
    while pos > 0 && is_id(bytes[pos - 1]) {
        pos -= 1;
    }
    let prefix = &text[..pos];
    let Some(before) = prefix.strip_suffix("builtins.") else {
        return false;
    };
    before
        .as_bytes()
        .last()
        .is_none_or(|&b| !is_id(b) && b != b'.')
}

fn builtin_completion_item(doc: &BuiltinDoc, qualified: bool) -> Json {
    json!({
        "label": doc.name,
        "kind": if doc.is_constant { 21 } else { 3 },
        "detail": doc.signature,
        "documentation": {
            "kind": "markdown",
            "value": format_builtin_markdown(doc, qualified)
        }
    })
}

#[cfg(test)]
fn build_completions_at(text: Option<&str>, line: Option<usize>, col: Option<usize>) -> Vec<Json> {
    build_completions_for_doc("", &[], text, line, col)
}

#[cfg(test)]
fn build_completions_for_doc(
    uri: &str,
    workspace_roots: &[PathBuf],
    text: Option<&str>,
    line: Option<usize>,
    col: Option<usize>,
) -> Vec<Json> {
    let mut cache = JixdEvalCache::with_default_ttl();
    let empty_docs = HashMap::new();
    build_completions_for_doc_with_settings(
        &mut cache,
        uri,
        workspace_roots,
        &extras::LspRuntimeSettings::default(),
        &empty_docs,
        text,
        line,
        col,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_completions_for_doc_with_settings(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    runtime_settings: &extras::LspRuntimeSettings,
    open_docs: &HashMap<String, String>,
    text: Option<&str>,
    line: Option<usize>,
    col: Option<usize>,
) -> Vec<Json> {
    let mut with_items: Vec<Json> = Vec::new();
    if let (Some(src), Some(l), Some(c)) = (text, line, col) {
        let off = line_col_to_offset(src, l, c);
        if is_after_builtins_jix_dot(src, off) {
            return crate::doc_cmd::JIX_BUILTIN_DOCS
                .iter()
                .map(jix_builtin_completion_item)
                .collect();
        }
        if is_after_builtins_dot(src, off) {
            return BUILTIN_DOCS
                .iter()
                .filter(|doc| doc.name != "builtins")
                .map(|doc| builtin_completion_item(doc, true))
                .collect();
        }

        // 0. Relative filesystem path completions (`import ./<Tab>`, `../<Tab>`)
        if let Some(path_items) = extras::complete_relative_path(uri, src, off) {
            return path_items;
        }

        // 0b. NixOS / HM option value completions (`services.nginx.enable = <Tab>`, enums, nullOr)
        if let Some(val_items) = extras::complete_module_option_value(
            cache,
            uri,
            workspace_roots,
            runtime_settings,
            src,
            off,
        ) {
            return val_items;
        }

        let file_path = uri_to_path(uri);
        let (file_cfg, config_dir) = load_lsp_config(file_path.as_deref(), workspace_roots);
        let lsp_config = extras::merge_lsp_config(file_cfg, runtime_settings);
        let flake_ref = discover_flake_ref(
            file_path.as_deref(),
            workspace_roots,
            &lsp_config,
            config_dir.as_deref(),
        );
        let top_params = extract_top_level_params(src);
        let aliases = extract_local_aliases(src);

        // 1. Dotted attrset completions: first static local attrsets & `import ./lib.nix`
        //    (works offline without `jixd`), then live flake / `pkgs` / `lib` / `config` / aliased paths.
        if let Some(dot_ctx) = extract_dotted_completion_context(src, off) {
            if let Some(static_items) =
                extras::complete_static_dotted_attr(uri, src, off, &dot_ctx, open_docs)
            {
                return static_items;
            }
            let resolved = resolve_alias_chain(&dot_ctx.base_segments, &aliases);
            if let Some(root_param) = resolved.first()
                && let Some(root_expr) = build_param_root_expr(
                    root_param,
                    &top_params,
                    flake_ref.as_deref(),
                    &lsp_config,
                    file_path.as_deref(),
                )
            {
                let target_expr = nix_select_path(&root_expr, &resolved[1..]);
                let query = build_attr_completions_expr(&target_expr, &dot_ctx.typed_prefix);
                if let Some(val) = try_jixd_eval_json_cached(cache, uri, &query, 1500) {
                    let display = dot_ctx.base_segments.join(".");
                    let live_items = format_attr_completion_items(&val, &display);
                    if !live_items.is_empty() {
                        return live_items;
                    }
                }
            }
        }

        // 2. Call-site `{ ... }` function-argument completions (`(g.http.build { <Tab> })`, `(route { <Tab> })`)
        if let Some(call_ctx) = extract_call_attrset_context(src, off) {
            let callee_display = call_ctx.callee_segments.join(".");
            // 2a. Fast static local lambda formals (works even without `jixd`!).
            if call_ctx.callee_segments.len() == 1
                && let Some(formals) =
                    extract_local_lambda_formals(src, &call_ctx.callee_segments[0])
            {
                let items = format_function_arg_completion_items(
                    &formals,
                    &callee_display,
                    &call_ctx.typed_prefix,
                    &call_ctx.existing_keys,
                );
                if !items.is_empty() {
                    return items;
                }
            }
            // 2b. Live `builtins.functionArgs` via warm `jixd` (chasing local `let`/`inherit` aliases!).
            let resolved = resolve_alias_chain(&call_ctx.callee_segments, &aliases);
            if let Some(root_param) = resolved.first()
                && let Some(root_expr) = build_param_root_expr(
                    root_param,
                    &top_params,
                    flake_ref.as_deref(),
                    &lsp_config,
                    file_path.as_deref(),
                )
            {
                let callee_expr = nix_select_path(&root_expr, &resolved[1..]);
                let query = build_function_args_expr(&callee_expr);
                if let Some(Json::Object(map)) = try_jixd_eval_json_cached(cache, uri, &query, 1500)
                {
                    let mut args_list: Vec<(String, bool)> = map
                        .into_iter()
                        .map(|(k, v)| (k, v.as_bool().unwrap_or(false)))
                        .collect();
                    args_list.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                    let items = format_function_arg_completion_items(
                        &args_list,
                        &callee_display,
                        &call_ctx.typed_prefix,
                        &call_ctx.existing_keys,
                    );
                    if !items.is_empty() {
                        return items;
                    }
                }
            }
        }

        // 3. Live NixOS & Home-Manager option completions (`services.nginx.<Tab>` or nested `{ services = { nginx = { <Tab> }; }; }`)
        if is_module_document(&top_params)
            && let Some(fref) = flake_ref.as_deref()
            && let Some(opt_ctx) = extract_module_option_path(src, off)
        {
            let opts_root = build_options_root_expr(
                fref,
                &lsp_config,
                file_path.as_deref(),
                opt_ctx.prefer_home,
            );
            let query = build_option_completions_expr(
                &opts_root,
                &opt_ctx.parent_segments,
                &opt_ctx.typed_prefix,
            );
            if let Some(val) = try_jixd_eval_json_cached(cache, uri, &query, 2000) {
                let items = format_option_completion_items(&val, &opt_ctx.parent_segments);
                if !items.is_empty() {
                    return items;
                }
            }
        }

        // 4. `with <env>;` scoped completions (static local/imported attrsets, `with builtins;`, and live `jixd`)
        with_items = extras::collect_with_completions(
            cache,
            uri,
            src,
            off,
            open_docs,
            &top_params,
            &aliases,
            flake_ref.as_deref(),
            &lsp_config,
            file_path.as_deref(),
        );
    }

    let mut items = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for item in with_items {
        if let Some(lbl) = item.get("label").and_then(Json::as_str)
            && seen.insert(lbl.to_owned())
        {
            items.push(item);
        }
    }

    if let Some(src) = text {
        for p in extract_top_level_params(src) {
            if seen.insert(p.clone()) {
                items.push(json!({ "label": p, "kind": 6, "detail": "module parameter" }));
            }
        }
    }
    for &kw in NIX_KEYWORDS {
        if seen.insert(kw.to_owned()) {
            items.push(json!({ "label": kw, "kind": 14 }));
        }
    }
    for doc in BUILTIN_DOCS {
        if seen.insert(doc.name.to_owned()) {
            items.push(builtin_completion_item(doc, !doc.top_level));
        }
    }
    for &g in GLOBAL_NAMES {
        if !g.starts_with("__") && seen.insert(g.to_owned()) {
            items.push(json!({ "label": g, "kind": 3 }));
        }
    }
    if let Some(src) = text
        && let Ok(ast) = parse(src)
    {
        for (name, _) in collect_bindings(&ast, src) {
            if seen.insert(name.clone()) {
                items.push(json!({ "label": name, "kind": 6, "detail": "local binding" }));
            }
        }
    }
    items
}

// --- Identifier & expression helpers ---

fn word_at(text: &str, offset: usize) -> Option<&str> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut pos = offset.min(bytes.len().saturating_sub(1));
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'\'';
    if !is_id(bytes[pos]) && pos > 0 && is_id(bytes[pos - 1]) {
        pos -= 1;
    }
    if !is_id(bytes[pos]) {
        return None;
    }
    let mut start = pos;
    while start > 0 && is_id(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = pos + 1;
    while end < bytes.len() && is_id(bytes[end]) {
        end += 1;
    }
    text.get(start..end)
}

fn dotted_expr_at(text: &str, offset: usize) -> Option<&str> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut pos = offset.min(bytes.len().saturating_sub(1));
    let is_id = |b: u8| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'\'';
    if !is_id(bytes[pos]) && pos > 0 && is_id(bytes[pos - 1]) {
        pos -= 1;
    }
    if !is_id(bytes[pos]) {
        return None;
    }
    // Expand end only to the end of the identifier under the cursor (so hovering `hello` in
    // `pkgs.hello.meta` yields `pkgs.hello`).
    let mut end = pos + 1;
    while end < bytes.len() && is_id(bytes[end]) {
        end += 1;
    }
    // Expand start backwards across `.ident` chains.
    let mut start = pos;
    loop {
        while start > 0 && is_id(bytes[start - 1]) {
            start -= 1;
        }
        if start >= 2 && bytes[start - 1] == b'.' && is_id(bytes[start - 2]) {
            start -= 2;
        } else {
            break;
        }
    }
    text.get(start..end)
}

fn find_binding_rhs_expr(ast: &Ast, src: &str, target_name: &str) -> Option<String> {
    for expr in &ast.exprs {
        match *expr {
            Expr::LetIn { bindings, .. } => {
                let mut found = false;
                let mut all_bindings_src = String::new();
                for b in ast.bindings(bindings) {
                    match *b {
                        Binding::Attr { path, span, .. } => {
                            let segs = ast.attr_segments(path);
                            if let Some(AttrSegment::Ident(sp)) = segs.first()
                                && sp.slice(src) == target_name
                            {
                                found = true;
                            }
                            all_bindings_src.push_str(span.slice(src));
                            all_bindings_src.push('\n');
                        }
                        Binding::Inherit { span, .. } => {
                            all_bindings_src.push_str(span.slice(src));
                            all_bindings_src.push('\n');
                        }
                    }
                }
                if found {
                    return Some(format!("let\n{all_bindings_src}in {target_name}"));
                }
            }
            Expr::AttrSet { bindings, .. } => {
                for b in ast.bindings(bindings) {
                    if let Binding::Attr { path, value, .. } = *b {
                        let segs = ast.attr_segments(path);
                        if segs.len() == 1
                            && let Some(AttrSegment::Ident(sp)) = segs.first()
                            && sp.slice(src) == target_name
                        {
                            return Some(ast.span(value).slice(src).to_owned());
                        }
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn build_live_preview_expr(value_expr: &str) -> String {
    format!(
        "let __jix_v = ({value_expr}); __jix_ty = builtins.typeOf __jix_v; __jix_isDrv = __jix_ty == \"set\" && (__jix_v.type or null) == \"derivation\"; __jix_fargsRes = if __jix_ty == \"lambda\" then builtins.tryEval (builtins.functionArgs __jix_v) else if __jix_ty == \"set\" && (__jix_v ? __functor) then builtins.tryEval (builtins.functionArgs (__jix_v.__functor __jix_v)) else {{ success = false; value = {{}}; }}; __jix_fargs = if __jix_fargsRes.success && builtins.isAttrs __jix_fargsRes.value then __jix_fargsRes.value else {{}}; __jix_fnames = builtins.attrNames __jix_fargs; __jix_fsig = builtins.concatStringsSep \", \" (builtins.map (n: if __jix_fargs.${{n}} then n + \" ? ...\" else n) __jix_fnames); in if __jix_isDrv then \"derivation `\" + (__jix_v.name or \"?\") + \"`\" + (if (__jix_v.meta.description or \"\") != \"\" then \" — \" + __jix_v.meta.description else \"\") else if __jix_ty == \"lambda\" then (if __jix_fnames != [] then \"function ({{ \" + __jix_fsig + \" }})\" else \"function\") else if __jix_ty == \"set\" && (__jix_v ? __functor) && __jix_fnames != [] then \"functor ({{ \" + __jix_fsig + \" }}) (\" + toString (builtins.length (builtins.attrNames __jix_v)) + \" attrs)\" else if __jix_ty == \"set\" then \"attrset (\" + toString (builtins.length (builtins.attrNames __jix_v)) + \" attrs)\" else if __jix_ty == \"list\" then \"list (\" + toString (builtins.length __jix_v) + \" items)\" else __jix_ty + \": \" + builtins.toJSON __jix_v"
    )
}

fn uri_to_cwd(uri: &str) -> String {
    if let Some(dir) = uri_to_path(uri).and_then(|p| p.parent().map(PathBuf::from))
        && dir.exists()
    {
        return dir.to_string_lossy().into_owned();
    }
    std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .to_string_lossy()
        .into_owned()
}

#[cfg(unix)]
fn try_jixd_eval_on_socket(
    sock: &Path,
    cwd: String,
    expr: &str,
    json_mode: bool,
    raw_mode: bool,
    timeout_ms: u64,
) -> JixdQueryOutcome {
    use std::os::unix::net::UnixStream;

    use crate::eval_daemon::{DaemonRequest, DaemonResponse};

    if !sock.exists() {
        return JixdQueryOutcome::Unavailable;
    }

    // Bound socket read/write timeout so a slow cold flake can never hang typing.
    let bounded_timeout = Duration::from_millis(timeout_ms.clamp(50, JIXD_MAX_TIMEOUT_MS));

    let send_quick = |req: &DaemonRequest, timeout: Duration| -> Option<DaemonResponse> {
        let mut stream = UnixStream::connect(sock).ok()?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let line = serde_json::to_string(req).ok()?;
        stream.write_all(line.as_bytes()).ok()?;
        stream.write_all(b"\n").ok()?;
        stream.flush().ok()?;
        let mut reader = BufReader::new(stream);
        let mut resp_line = String::new();
        reader.read_line(&mut resp_line).ok()?;
        serde_json::from_str(&resp_line).ok()
    };

    // Non-spawning liveness check first so we fail instantaneously if socket is stale or warming up
    if !matches!(
        send_quick(&DaemonRequest::Ping, Duration::from_millis(100)),
        Some(DaemonResponse::Pong { .. })
    ) {
        return JixdQueryOutcome::Unavailable;
    }

    let req = DaemonRequest::Eval {
        cwd,
        target: None,
        expr: Some(expr.to_owned()),
        strict: false,
        json: json_mode,
        raw: raw_mode,
        include: Vec::new(),
        nix_args: Vec::new(),
        nix_argstrs: Vec::new(),
        options: Vec::new(),
        override_inputs: Vec::new(),
    };

    match send_quick(&req, bounded_timeout) {
        Some(DaemonResponse::EvalResult {
            ok: true, stdout, ..
        }) => {
            let trimmed = stdout.trim();
            if trimmed.is_empty() {
                JixdQueryOutcome::EvalEmpty
            } else {
                JixdQueryOutcome::Value(trimmed.to_owned())
            }
        }
        Some(DaemonResponse::EvalResult { ok: false, .. }) => JixdQueryOutcome::EvalEmpty,
        _ => JixdQueryOutcome::Unavailable,
    }
}

#[cfg(unix)]
fn jixd_cache_key(cwd: &str, json_mode: bool, raw_mode: bool, expr: &str) -> String {
    format!(
        "{cwd}\0{}\0{}\0{expr}",
        u8::from(json_mode),
        u8::from(raw_mode)
    )
}

#[cfg(unix)]
fn try_jixd_eval_json_cached(
    cache: &mut JixdEvalCache,
    uri: &str,
    expr: &str,
    timeout_ms: u64,
) -> Option<Json> {
    let sock = crate::eval_daemon::default_socket_path();
    if !sock.exists() {
        return None;
    }
    let cwd = uri_to_cwd(uri);
    let key = jixd_cache_key(&cwd, true, false, expr);
    let out = cache.get_or_eval_outcome(&key, || {
        try_jixd_eval_on_socket(&sock, cwd.clone(), expr, true, false, timeout_ms)
    })?;
    serde_json::from_str(&out).ok()
}

#[cfg(not(unix))]
fn try_jixd_eval_json_cached(
    _cache: &mut JixdEvalCache,
    _uri: &str,
    _expr: &str,
    _timeout_ms: u64,
) -> Option<Json> {
    None
}

#[cfg(unix)]
fn try_jixd_eval_preview_cached(
    cache: &mut JixdEvalCache,
    uri: &str,
    value_expr: &str,
    timeout_ms: u64,
) -> Option<String> {
    let sock = crate::eval_daemon::default_socket_path();
    if !sock.exists() {
        return None;
    }
    let expr = build_live_preview_expr(value_expr);
    let cwd = uri_to_cwd(uri);
    let key = jixd_cache_key(&cwd, false, true, &expr);
    let out = cache.get_or_eval_outcome(&key, || {
        try_jixd_eval_on_socket(&sock, cwd.clone(), &expr, false, true, timeout_ms)
    })?;
    let preview: String = out.chars().take(240).collect();
    Some(preview)
}

#[cfg(not(unix))]
fn try_jixd_eval_preview_cached(
    _cache: &mut JixdEvalCache,
    _uri: &str,
    _value_expr: &str,
    _timeout_ms: u64,
) -> Option<String> {
    None
}

// --- Live `hex` Kubernetes YAML Hover Preview ---

#[derive(Clone, Debug, PartialEq, Eq)]
struct HexCallTarget {
    call_span: Span,
    callee_display: String,
    resolved_display: Option<String>,
}

fn expr_references_hex(
    ast: &Ast,
    src: &str,
    id: ExprId,
    aliases: &HashMap<String, Vec<String>>,
    depth: usize,
) -> bool {
    if depth > 12 {
        return false;
    }
    match ast.expr(id) {
        Expr::Ident(sp) => {
            let name = sp.slice(src);
            if name == "hex" {
                return true;
            }
            let resolved = resolve_alias_chain(&[name.to_owned()], aliases);
            resolved.first().map(String::as_str) == Some("hex")
        }
        Expr::Select {
            target, default, ..
        } => {
            expr_references_hex(ast, src, target, aliases, depth + 1)
                || default.is_some_and(|d| expr_references_hex(ast, src, d, aliases, depth + 1))
        }
        Expr::HasAttr { target, .. } => expr_references_hex(ast, src, target, aliases, depth + 1),
        Expr::Apply { func, arg } => {
            expr_references_hex(ast, src, func, aliases, depth + 1)
                || expr_references_hex(ast, src, arg, aliases, depth + 1)
        }
        Expr::Lambda { body, .. } | Expr::Assert { body, .. } | Expr::With { body, .. } => {
            expr_references_hex(ast, src, body, aliases, depth + 1)
        }
        Expr::LetIn { bindings, body } => {
            ast.bindings(bindings).iter().any(|b| match *b {
                Binding::Attr { value, .. } => {
                    expr_references_hex(ast, src, value, aliases, depth + 1)
                }
                Binding::Inherit {
                    from: Some(from_id),
                    ..
                } => expr_references_hex(ast, src, from_id, aliases, depth + 1),
                Binding::Inherit { from: None, .. } => false,
            }) || expr_references_hex(ast, src, body, aliases, depth + 1)
        }
        Expr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_references_hex(ast, src, cond, aliases, depth + 1)
                || expr_references_hex(ast, src, then_branch, aliases, depth + 1)
                || expr_references_hex(ast, src, else_branch, aliases, depth + 1)
        }
        Expr::Binary { lhs, rhs, .. } => {
            expr_references_hex(ast, src, lhs, aliases, depth + 1)
                || expr_references_hex(ast, src, rhs, aliases, depth + 1)
        }
        Expr::Unary { operand, .. } => expr_references_hex(ast, src, operand, aliases, depth + 1),
        Expr::List(items) => ast
            .expr_list(items)
            .iter()
            .any(|&e| expr_references_hex(ast, src, e, aliases, depth + 1)),
        Expr::AttrSet { bindings, .. } => ast.bindings(bindings).iter().any(|b| match *b {
            Binding::Attr { value, .. } => expr_references_hex(ast, src, value, aliases, depth + 1),
            Binding::Inherit {
                from: Some(from_id),
                ..
            } => expr_references_hex(ast, src, from_id, aliases, depth + 1),
            Binding::Inherit { from: None, .. } => false,
        }),
        _ => false,
    }
}

fn collect_local_hex_helpers(
    ast: &Ast,
    src: &str,
    aliases: &HashMap<String, Vec<String>>,
) -> HashSet<String> {
    let mut helpers = HashSet::new();
    for expr in &ast.exprs {
        if let Expr::LetIn { bindings, .. } = *expr {
            for b in ast.bindings(bindings) {
                if let Binding::Attr { path, value, .. } = *b {
                    let segs = ast.attr_segments(path);
                    if segs.len() == 1
                        && let Some(name) = attr_segment_static_name(ast, segs[0], src)
                        && matches!(ast.expr(value), Expr::Lambda { .. })
                        && expr_references_hex(ast, src, value, aliases, 0)
                    {
                        helpers.insert(name);
                    }
                }
            }
        }
    }
    helpers
}

/// Detect when the hover cursor is on the callee or opening `{` of a `hex.*` / aliased `hex`
/// builder call (or local `let` wrapper around a `hex` builder) inside a `{ hex, ... }:` file.
fn find_hex_call_at_offset(
    ast: &Ast,
    src: &str,
    off: usize,
    top_params: &[String],
    aliases: &HashMap<String, Vec<String>>,
    has_hex_binding: bool,
) -> Option<HexCallTarget> {
    if !has_hex_binding && !top_params.iter().any(|p| p == "hex") {
        return None;
    }

    let local_helpers = collect_local_hex_helpers(ast, src, aliases);
    let mut best: Option<(u32, HexCallTarget)> = None;

    for (idx, expr) in ast.exprs.iter().enumerate() {
        let Expr::Apply { func, arg } = *expr else {
            continue;
        };
        let call_span = ast.spans[idx];
        let func_span = ast.span(func);
        let arg_span = ast.span(arg);

        let trigger_start = func_span.start as usize;
        let trigger_end = if matches!(
            ast.expr(arg),
            Expr::AttrSet {
                is_legacy_let: false,
                ..
            }
        ) {
            (arg_span.start as usize + 1).min(src.len())
        } else {
            func_span.end as usize
        };

        if off < trigger_start || off > trigger_end {
            continue;
        }

        let Some(raw_segs) = extract_static_select_chain(ast, src, func) else {
            continue;
        };
        let resolved = resolve_alias_chain(&raw_segs, aliases);
        let callee_display = raw_segs.join(".");

        let target = if resolved.len() >= 2 && resolved[0] == "hex" {
            let resolved_str = resolved.join(".");
            let resolved_display = (resolved_str != callee_display).then_some(resolved_str);
            Some(HexCallTarget {
                call_span,
                callee_display,
                resolved_display,
            })
        } else if raw_segs.len() == 1 && local_helpers.contains(&raw_segs[0]) {
            Some(HexCallTarget {
                call_span,
                callee_display,
                resolved_display: None,
            })
        } else {
            None
        };

        if let Some(t) = target {
            let span_len = call_span.end.saturating_sub(call_span.start);
            if best
                .as_ref()
                .is_none_or(|(best_len, _)| span_len < *best_len)
            {
                best = Some((span_len, t));
            }
        }
    }

    best.map(|(_, t)| t)
}

/// Reconstruct a self-contained Nix expression that binds top-level parameters (`hex`, `pkgs`,
/// `lib`, etc.) and any enclosing `let` bindings (aliases, scalars, local helper wrappers),
/// evaluates the hovered call expression, and normalizes the result into a JSON/YAML envelope.
fn build_hex_call_eval_expr(
    ast: &Ast,
    src: &str,
    call_span: Span,
    param_bindings: &[(String, String)],
) -> String {
    let mut enclosing_lets: Vec<(Span, jix_syntax::Range)> = Vec::new();
    for (idx, expr) in ast.exprs.iter().enumerate() {
        if let Expr::LetIn { bindings, .. } = *expr {
            let sp = ast.spans[idx];
            if sp.start <= call_span.start && sp.end >= call_span.end {
                enclosing_lets.push((sp, bindings));
            }
        }
    }
    // Outermost `let` first.
    enclosing_lets.sort_by_key(|(sp, _)| (sp.start, std::cmp::Reverse(sp.end)));

    let mut inner = String::new();
    if !param_bindings.is_empty() {
        inner.push_str("let\n");
        for (name, expr) in param_bindings {
            inner.push_str("  ");
            inner.push_str(&nix_format_attr_segment(name));
            inner.push_str(" = (");
            inner.push_str(expr);
            inner.push_str(");\n");
        }
        inner.push_str("in\n");
    }

    for (_, bindings) in &enclosing_lets {
        let bslice = ast.bindings(*bindings);
        if bslice.is_empty() {
            continue;
        }
        inner.push_str("let\n");
        for b in bslice {
            let bspan = match *b {
                Binding::Attr { span, .. } | Binding::Inherit { span, .. } => span,
            };
            inner.push_str("  ");
            inner.push_str(bspan.slice(src));
            inner.push('\n');
        }
        inner.push_str("in\n");
    }

    inner.push('(');
    inner.push_str(call_span.slice(src));
    inner.push(')');

    format!(
        "let __jix_res = ({inner}); __jix_isDrv = v: builtins.isAttrs v && ((v.type or null) == \"derivation\"); __jix_flatten = x: if builtins.isList x then builtins.concatLists (builtins.map __jix_flatten x) else if x == null || x == \"\" then [] else [ x ]; in if builtins.isString __jix_res then {{ kind = \"yaml\"; text = __jix_res; }} else if builtins.isAttrs __jix_res && !(__jix_isDrv __jix_res) then {{ kind = \"json\"; value = __jix_res; }} else if builtins.isList __jix_res then (let __jix_items = __jix_flatten __jix_res; in if __jix_items == [] then null else if builtins.all builtins.isString __jix_items then {{ kind = \"yaml\"; text = builtins.concatStringsSep \"\\n\" __jix_items; }} else if builtins.all (v: builtins.isAttrs v && !(__jix_isDrv v)) __jix_items then {{ kind = \"json\"; value = __jix_items; }} else null) else null"
    )
}

fn is_yaml_reserved_word(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "true"
            | "false"
            | "null"
            | "~"
            | "yes"
            | "no"
            | "on"
            | "off"
            | "y"
            | "n"
            | ".nan"
            | ".inf"
            | "+.inf"
            | "-.inf"
    )
}

fn looks_like_yaml_number(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let bytes = s.as_bytes();
    let start = if matches!(bytes[0], b'+' | b'-') {
        1
    } else {
        0
    };
    if start >= bytes.len() {
        return false;
    }
    if !bytes[start].is_ascii_digit() && bytes[start] != b'.' {
        return false;
    }
    s.parse::<i64>().is_ok()
        || s.parse::<f64>().is_ok()
        || s.starts_with("0x")
        || s.starts_with("0o")
}

fn is_safe_yaml_bare_scalar(s: &str) -> bool {
    if s.is_empty() || is_yaml_reserved_word(s) || looks_like_yaml_number(s) {
        return false;
    }
    let bytes = s.as_bytes();
    if bytes[0].is_ascii_whitespace() || bytes[bytes.len() - 1].is_ascii_whitespace() {
        return false;
    }
    if matches!(
        bytes[0],
        b'-' | b'?'
            | b':'
            | b','
            | b'['
            | b']'
            | b'{'
            | b'}'
            | b'#'
            | b'&'
            | b'*'
            | b'!'
            | b'|'
            | b'>'
            | b'\''
            | b'"'
            | b'%'
            | b'@'
            | b'`'
    ) {
        return false;
    }
    if s.contains(": ")
        || s.contains(" #")
        || s.ends_with(':')
        || s.contains('\n')
        || s.contains('\r')
        || s.contains('\t')
    {
        return false;
    }
    s.chars()
        .all(|c| !c.is_control() && !matches!(c, '"' | '\'' | '{' | '}' | '[' | ']' | ',' | '#'))
}

fn format_yaml_key(key: &str) -> String {
    if !key.is_empty()
        && !is_yaml_reserved_word(key)
        && !looks_like_yaml_number(key)
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b'/'))
        && !key.starts_with('-')
    {
        key.to_owned()
    } else {
        serde_json::to_string(key).unwrap_or_else(|_| format!("\"{key}\""))
    }
}

fn format_yaml_inline_scalar(val: &Json) -> Option<String> {
    match val {
        Json::Null => Some("null".to_owned()),
        Json::Bool(b) => Some(if *b { "true" } else { "false" }.to_owned()),
        Json::Number(n) => Some(n.to_string()),
        Json::String(s) => {
            if s.contains('\n') {
                None
            } else if is_safe_yaml_bare_scalar(s) {
                Some(s.clone())
            } else {
                Some(serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\"")))
            }
        }
        Json::Array(arr) if arr.is_empty() => Some("[]".to_owned()),
        Json::Object(map) if map.is_empty() => Some("{}".to_owned()),
        _ => None,
    }
}

fn k8s_key_rank(key: &str) -> usize {
    match key {
        "apiVersion" => 0,
        "kind" => 1,
        "metadata" => 2,
        "type" => 3,
        "spec" => 4,
        "data" => 5,
        "stringData" => 6,
        "rules" => 7,
        "roleRef" => 8,
        "subjects" => 9,
        _ => 100,
    }
}

fn sorted_yaml_object_entries(map: &serde_json::Map<String, Json>) -> Vec<(&String, &Json)> {
    let mut entries: Vec<(&String, &Json)> = map.iter().collect();
    entries.sort_by(|(ka, _), (kb, _)| {
        k8s_key_rank(ka)
            .cmp(&k8s_key_rank(kb))
            .then_with(|| ka.cmp(kb))
    });
    entries
}

fn push_indent(out: &mut String, indent: usize) {
    for _ in 0..indent {
        out.push(' ');
    }
}

fn write_yaml_multiline_string(out: &mut String, s: &str, indent: usize) {
    if s.ends_with('\n') {
        out.push_str("|\n");
    } else {
        out.push_str("|-\n");
    }
    let trimmed = s.strip_suffix('\n').unwrap_or(s);
    for line in trimmed.split('\n') {
        if !line.is_empty() {
            push_indent(out, indent);
            out.push_str(line.strip_suffix('\r').unwrap_or(line));
        }
        out.push('\n');
    }
}

fn write_yaml_object(
    out: &mut String,
    map: &serde_json::Map<String, Json>,
    indent: usize,
    skip_first_indent: bool,
) {
    for (idx, (k, v)) in sorted_yaml_object_entries(map).into_iter().enumerate() {
        if idx > 0 || !skip_first_indent {
            push_indent(out, indent);
        }
        out.push_str(&format_yaml_key(k));
        out.push(':');
        if let Some(inline) = format_yaml_inline_scalar(v) {
            out.push(' ');
            out.push_str(&inline);
            out.push('\n');
        } else if let Json::String(s) = v {
            out.push(' ');
            write_yaml_multiline_string(out, s, indent + 2);
        } else {
            out.push('\n');
            write_yaml_value(out, v, indent + 2);
        }
    }
}

fn write_yaml_value(out: &mut String, val: &Json, indent: usize) {
    if let Some(inline) = format_yaml_inline_scalar(val) {
        push_indent(out, indent);
        out.push_str(&inline);
        out.push('\n');
        return;
    }
    match val {
        Json::String(s) => {
            push_indent(out, indent);
            write_yaml_multiline_string(out, s, indent + 2);
        }
        Json::Object(map) => {
            write_yaml_object(out, map, indent, false);
        }
        Json::Array(arr) => {
            for item in arr {
                push_indent(out, indent);
                if let Some(inline) = format_yaml_inline_scalar(item) {
                    out.push_str("- ");
                    out.push_str(&inline);
                    out.push('\n');
                } else if let Json::Object(map) = item {
                    out.push_str("- ");
                    write_yaml_object(out, map, indent + 2, true);
                } else if let Json::String(s) = item {
                    out.push_str("- ");
                    write_yaml_multiline_string(out, s, indent + 2);
                } else {
                    out.push_str("-\n");
                    write_yaml_value(out, item, indent + 2);
                }
            }
        }
        _ => {}
    }
}

fn normalize_raw_yaml_text(raw: &str) -> String {
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let lines: Vec<&str> = normalized
        .lines()
        .map(|l| l.trim_end_matches([' ', '\t']))
        .collect();
    let start = lines
        .iter()
        .position(|l| !l.is_empty())
        .unwrap_or(lines.len());
    let end = lines
        .iter()
        .rposition(|l| !l.is_empty())
        .map(|i| i + 1)
        .unwrap_or(start);
    lines[start..end].join("\n")
}

/// Zero-dependency JSON-to-YAML formatter supporting single Kubernetes resources, multi-document
/// lists of resources, and raw YAML strings (e.g. from `hex.toYAMLDoc`), with line capping.
fn json_to_yaml_preview(val: &Json, max_lines: usize) -> String {
    let rendered = match val {
        Json::String(s) => normalize_raw_yaml_text(s),
        Json::Array(arr) if !arr.is_empty() && arr.iter().all(Json::is_object) => {
            let mut out = String::new();
            for item in arr {
                out.push_str("---\n");
                write_yaml_value(&mut out, item, 0);
            }
            out.trim_end().to_owned()
        }
        other => {
            let mut out = String::new();
            write_yaml_value(&mut out, other, 0);
            out.trim_end().to_owned()
        }
    };
    cap_yaml_preview_lines(&rendered, max_lines)
}

fn cap_yaml_preview_lines(yaml: &str, max_lines: usize) -> String {
    if max_lines == 0 {
        return String::new();
    }
    let lines: Vec<&str> = yaml.lines().collect();
    if lines.len() <= max_lines {
        return yaml.to_owned();
    }
    let remaining = lines.len() - max_lines;
    let mut out = lines[..max_lines].join("\n");
    out.push_str(&format!("\n… (+{remaining} more lines)"));
    out
}

fn strip_yaml_scalar_quotes(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        t[1..t.len() - 1].to_owned()
    } else {
        t.to_owned()
    }
}

fn extract_k8s_resources_from_yaml(yaml: &str) -> Vec<(String, Option<String>)> {
    let mut resources = Vec::new();
    let mut cur_kind: Option<String> = None;
    let mut cur_name: Option<String> = None;
    let mut in_metadata = false;
    let mut metadata_indent = 0usize;

    let flush = |kind: &mut Option<String>,
                 name: &mut Option<String>,
                 out: &mut Vec<(String, Option<String>)>| {
        if let Some(k) = kind.take() {
            out.push((k, name.take()));
        } else {
            *name = None;
        }
    };

    for raw_line in yaml.lines() {
        let trimmed = raw_line.trim();
        if trimmed == "---" || trimmed.starts_with("--- ") {
            flush(&mut cur_kind, &mut cur_name, &mut resources);
            in_metadata = false;
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = raw_line.len() - raw_line.trim_start_matches(' ').len();
        if indent == 0 {
            in_metadata = false;
            if let Some(rest) = trimmed.strip_prefix("kind:") {
                let val = strip_yaml_scalar_quotes(rest);
                if !val.is_empty() {
                    cur_kind = Some(val);
                }
            } else if trimmed == "metadata:" || trimmed.starts_with("metadata:") {
                in_metadata = true;
                metadata_indent = indent;
            }
        } else if in_metadata {
            if indent <= metadata_indent {
                in_metadata = false;
            } else if cur_name.is_none()
                && let Some(rest) = trimmed.strip_prefix("name:")
            {
                let val = strip_yaml_scalar_quotes(rest);
                if !val.is_empty() {
                    cur_name = Some(val);
                }
            }
        }
    }
    flush(&mut cur_kind, &mut cur_name, &mut resources);
    resources
}

fn extract_k8s_resources_from_json(val: &Json) -> Vec<(String, Option<String>)> {
    let mut out = Vec::new();
    match val {
        Json::String(yaml) => return extract_k8s_resources_from_yaml(yaml),
        Json::Object(map) => {
            if let Some(kind) = map.get("kind").and_then(Json::as_str) {
                let name = map
                    .get("metadata")
                    .and_then(|m| m.get("name"))
                    .and_then(Json::as_str)
                    .map(str::to_owned);
                out.push((kind.to_owned(), name));
            }
        }
        Json::Array(arr) => {
            for item in arr {
                out.extend(extract_k8s_resources_from_json(item));
            }
        }
        _ => {}
    }
    out
}

fn format_hex_yaml_hover_markdown(
    callee_display: &str,
    resolved_display: Option<&str>,
    eval_result: &Json,
    max_lines: usize,
) -> Option<String> {
    if eval_result.is_null() {
        return None;
    }
    // Unwrap `{ "kind": "yaml", "text": ... }` or `{ "kind": "json", "value": ... }` envelope.
    let owned_payload;
    let payload: &Json = match eval_result.get("kind").and_then(Json::as_str) {
        Some("yaml") => {
            let text = eval_result.get("text").and_then(Json::as_str)?;
            owned_payload = Json::String(text.to_owned());
            &owned_payload
        }
        Some("json") => eval_result.get("value")?,
        _ => eval_result,
    };

    let yaml = json_to_yaml_preview(payload, max_lines);
    if yaml.trim().is_empty() {
        return None;
    }

    let resources = extract_k8s_resources_from_json(payload);
    let summary = if resources.is_empty() {
        "**hex YAML preview**".to_owned()
    } else {
        let noun = if resources.len() == 1 {
            "Kubernetes resource"
        } else {
            "Kubernetes resources"
        };
        let labels: Vec<String> = resources
            .iter()
            .take(5)
            .map(|(kind, name)| match name {
                Some(n) => format!("{kind}/{n}"),
                None => kind.clone(),
            })
            .collect();
        let more = if resources.len() > 5 {
            format!(", … (+{} more)", resources.len() - 5)
        } else {
            String::new()
        };
        format!(
            "**hex YAML preview** ({} {noun}: {}{more})",
            resources.len(),
            labels.join(", ")
        )
    };

    let callee_line = if let Some(res) = resolved_display {
        format!("**`{callee_display}`** *(→ `{res}`)*")
    } else {
        format!("**`{callee_display}`**")
    };

    Some(format!(
        "{summary}\n\n{callee_line}\n\n```yaml\n{yaml}\n```"
    ))
}

// --- Static Doc-Comment, Snippet & Cross-File Attrset Helpers ---

fn extract_doc_comment_above(text: &str, decl_start: usize) -> Option<String> {
    extras::extract_doc_comment_or_rfc145_above(text, decl_start)
}

fn format_nix_hover_snippet(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    const MAX_LINES: usize = 6;
    const MAX_CHARS: usize = 280;
    let mut out = String::new();
    let mut truncated = false;
    for (idx, line) in trimmed.lines().enumerate() {
        if idx >= MAX_LINES {
            truncated = true;
            break;
        }
        if idx > 0 {
            out.push('\n');
        }
        let remaining = MAX_CHARS.saturating_sub(out.len());
        if line.chars().count() > remaining {
            let take = remaining.saturating_sub(1);
            out.extend(line.chars().take(take));
            truncated = true;
            break;
        }
        out.push_str(line);
    }
    if truncated {
        out.push('…');
    }
    Some(out)
}

fn build_local_type_map(ast: &Ast, src: &str) -> HashMap<String, String> {
    let mut local_types = HashMap::new();
    for expr in &ast.exprs {
        if let Expr::LetIn { bindings, .. } = *expr {
            for b in ast.bindings(bindings) {
                if let Binding::Attr { path, value, .. } = *b {
                    let segs = ast.attr_segments(path);
                    if segs.len() == 1
                        && let AttrSegment::Ident(sp) = segs[0]
                        && let Some(ty) = infer_expr_type_hint(ast, src, value, &local_types, 0)
                    {
                        local_types.insert(sp.slice(src).to_owned(), ty);
                    }
                }
            }
        }
    }
    local_types
}

fn find_formal_param_default(ast: &Ast, name_span: Span) -> Option<ExprId> {
    for expr in &ast.exprs {
        if let Expr::Lambda {
            param: Param::Pattern { formals, .. },
            ..
        } = *expr
        {
            for fp in ast.formal_params(formals) {
                if fp.name == name_span {
                    return fp.default;
                }
            }
        }
    }
    None
}

struct StaticAttrTarget {
    uri: String,
    src: String,
    key_span: Span,
    value_span: Option<Span>,
    inferred_type: Option<String>,
    display_name: String,
    is_external: bool,
}

fn find_attr_binding_in_attrset(
    ast: &Ast,
    src: &str,
    bindings: jix_syntax::Range,
    segs: &[String],
) -> Option<(Span, Option<ExprId>)> {
    if segs.is_empty() {
        return None;
    }
    for b in ast.bindings(bindings) {
        match *b {
            Binding::Attr { path, value, .. } => {
                let psegs = ast.attr_segments(path);
                let mut names = Vec::with_capacity(psegs.len());
                for &seg in psegs {
                    let Some(name) = attr_segment_static_name(ast, seg, src) else {
                        break;
                    };
                    names.push((name, seg.span()));
                }
                if names.is_empty() {
                    continue;
                }
                if names.len() == segs.len() && names.iter().zip(segs).all(|((n, _), s)| n == s) {
                    return Some((names.last()?.1, Some(value)));
                }
                if names.len() > segs.len() && names.iter().zip(segs).all(|((n, _), s)| n == s) {
                    return Some((names[segs.len() - 1].1, None));
                }
                if names.len() < segs.len() && names.iter().zip(segs).all(|((n, _), s)| n == s) {
                    let mut cur = value;
                    for _ in 0..4 {
                        match ast.expr(cur) {
                            Expr::LetIn { body, .. }
                            | Expr::With { body, .. }
                            | Expr::Assert { body, .. } => cur = body,
                            Expr::AttrSet {
                                bindings: inner, ..
                            } => {
                                if let Some(found) = find_attr_binding_in_attrset(
                                    ast,
                                    src,
                                    inner,
                                    &segs[names.len()..],
                                ) {
                                    return Some(found);
                                }
                                break;
                            }
                            _ => break,
                        }
                    }
                }
            }
            Binding::Inherit { attrs, .. } if segs.len() == 1 => {
                for &seg in ast.attr_segments(attrs) {
                    if attr_segment_static_name(ast, seg, src).as_deref() == Some(segs[0].as_str())
                    {
                        return Some((seg.span(), None));
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn load_nix_doc_text(
    target_path: &Path,
    open_docs: &HashMap<String, String>,
) -> Option<(String, String)> {
    let target_uri = path_to_uri(target_path);
    if let Some(buf) = open_docs.get(&target_uri) {
        return Some((target_uri, buf.clone()));
    }
    let meta = std::fs::metadata(target_path).ok()?;
    if meta.len() > MAX_WORKSPACE_FILE_BYTES {
        return None;
    }
    let content = std::fs::read_to_string(target_path).ok()?;
    Some((target_uri, content))
}

#[allow(clippy::too_many_arguments)]
fn resolve_expr_to_attr_target(
    uri: &str,
    ast: &Ast,
    src: &str,
    scopes: &ScopeAnalysis,
    base_expr: ExprId,
    segs: &[String],
    display_name: String,
    open_docs: &HashMap<String, String>,
) -> Option<StaticAttrTarget> {
    if segs.is_empty() {
        return None;
    }
    let cur_dir = uri_to_path(uri).and_then(|p| p.parent().map(PathBuf::from));
    let mut cur = base_expr;
    let mut pending: Vec<String> = segs.iter().rev().cloned().collect();
    let mut visited_syms: HashSet<usize> = HashSet::new();

    for _ in 0..16 {
        // Check if `cur` is `import ./rel.nix` (or `import ./rel.nix { ... }`)
        if let Some(ref dir) = cur_dir
            && let Some(target_path) = resolve_import_target_in_expr(ast, src, cur, dir)
            && let Some((target_uri, target_src)) = load_nix_doc_text(&target_path, open_docs)
            && let Ok(target_ast) = parse(&target_src)
            && let Some((bindings, _)) = find_top_level_exported_attrset(&target_ast)
        {
            let target_segs: Vec<String> = pending.iter().rev().cloned().collect();
            if let Some((key_span, val_id)) =
                find_attr_binding_in_attrset(&target_ast, &target_src, bindings, &target_segs)
            {
                let local_types = build_local_type_map(&target_ast, &target_src);
                let inferred_type = val_id.and_then(|vid| {
                    infer_expr_type_hint(&target_ast, &target_src, vid, &local_types, 0)
                });
                return Some(StaticAttrTarget {
                    uri: target_uri,
                    src: target_src,
                    key_span,
                    value_span: val_id.map(|vid| target_ast.span(vid)),
                    inferred_type,
                    display_name,
                    is_external: true,
                });
            }
            return None;
        }

        match ast.expr(cur) {
            Expr::AttrSet { bindings, .. } => {
                let target_segs: Vec<String> = pending.iter().rev().cloned().collect();
                let (key_span, val_id) =
                    find_attr_binding_in_attrset(ast, src, bindings, &target_segs)?;
                let local_types = build_local_type_map(ast, src);
                let inferred_type =
                    val_id.and_then(|vid| infer_expr_type_hint(ast, src, vid, &local_types, 0));
                return Some(StaticAttrTarget {
                    uri: uri.to_owned(),
                    src: src.to_owned(),
                    key_span,
                    value_span: val_id.map(|vid| ast.span(vid)),
                    inferred_type,
                    display_name,
                    is_external: false,
                });
            }
            Expr::Ident(sp) => {
                let &sym_id = scopes.ident_resolutions.get(&sp)?;
                if !visited_syms.insert(sym_id) {
                    return None;
                }
                cur = scopes.symbols[sym_id].rhs_expr?;
            }
            Expr::Select {
                target,
                path,
                default: None,
            } => {
                let psegs = ast.attr_segments(path);
                let mut names = Vec::with_capacity(psegs.len());
                for &seg in psegs {
                    names.push(attr_segment_static_name(ast, seg, src)?);
                }
                for n in names.into_iter().rev() {
                    pending.push(n);
                }
                cur = target;
            }
            Expr::LetIn { body, .. } | Expr::With { body, .. } | Expr::Assert { body, .. } => {
                cur = body;
            }
            _ => return None,
        }
    }
    None
}

fn find_static_attr_target_at(
    uri: &str,
    ast: &Ast,
    src: &str,
    off: usize,
    scopes: &ScopeAnalysis,
    open_docs: &HashMap<String, String>,
) -> Option<StaticAttrTarget> {
    let off_u32 = off as u32;

    // 1. Attribute selection (`m.foo`, `cfg.server.port`, `(import ./lib.nix).foo`, `m ? foo`)
    let mut best_select: Option<(u32, ExprId, Vec<String>)> = None;
    for (idx, expr) in ast.exprs.iter().enumerate() {
        let (target, path) = match *expr {
            Expr::Select { target, path, .. } | Expr::HasAttr { target, path } => (target, path),
            _ => continue,
        };
        let psegs = ast.attr_segments(path);
        let mut prefix_names = Vec::new();
        for &seg in psegs {
            let Some(name) = attr_segment_static_name(ast, seg, src) else {
                break;
            };
            prefix_names.push(name);
            let sp = seg.span();
            let hit =
                (off_u32 >= sp.start && off_u32 < sp.end) || (off_u32 == sp.end && !sp.is_empty());
            if hit {
                let span_len = ast.spans[idx].end.saturating_sub(ast.spans[idx].start);
                if best_select
                    .as_ref()
                    .is_none_or(|(best_len, _, _)| span_len < *best_len)
                {
                    best_select = Some((span_len, target, prefix_names.clone()));
                }
                break;
            }
        }
    }
    if let Some((_, target, segs)) = best_select {
        let display_name = dotted_expr_at(src, off)
            .map(str::to_owned)
            .unwrap_or_else(|| segs.join("."));
        if let Some(found) = resolve_expr_to_attr_target(
            uri,
            ast,
            src,
            scopes,
            target,
            &segs,
            display_name,
            open_docs,
        ) {
            return Some(found);
        }
    }

    // 2. Qualified inherit (`inherit (import ./lib.nix) foo;` or `inherit (m) foo;`)
    for b in &ast.bindings {
        if let Binding::Inherit {
            from: Some(from_expr),
            attrs,
            ..
        } = *b
        {
            for &seg in ast.attr_segments(attrs) {
                let sp = seg.span();
                let hit = (off_u32 >= sp.start && off_u32 < sp.end)
                    || (off_u32 == sp.end && !sp.is_empty());
                if hit
                    && let Some(name) = attr_segment_static_name(ast, seg, src)
                    && let Some(found) = resolve_expr_to_attr_target(
                        uri,
                        ast,
                        src,
                        scopes,
                        from_expr,
                        std::slice::from_ref(&name),
                        name.clone(),
                        open_docs,
                    )
                {
                    return Some(found);
                }
            }
        }
    }

    None
}

fn format_static_attr_target_hover(target: &StaticAttrTarget) -> String {
    let (line, _) = offset_to_line_col(&target.src, target.key_span.start as usize);
    let mut md = if target.is_external {
        let fname = uri_to_path(&target.uri)
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .unwrap_or_else(|| target.uri.clone());
        format!(
            "`{}` — defined in `{fname}` at line {}",
            target.display_name,
            line + 1
        )
    } else {
        format!("`{}` — defined at line {}", target.display_name, line + 1)
    };
    if let Some(ref ty) = target.inferred_type {
        md.push_str(&format!("\n\n**Type:** `{ty}`"));
    }
    if let Some(doc) = extract_doc_comment_above(&target.src, target.key_span.start as usize) {
        md.push_str(&format!("\n\n{doc}"));
    }
    if let Some(vspan) = target.value_span
        && let Some(snippet) = format_nix_hover_snippet(vspan.slice(&target.src))
    {
        md.push_str(&format!("\n\n```nix\n{snippet}\n```"));
    }
    md
}

// --- Hover ---

#[cfg(test)]
fn compute_hover(uri: &str, text: &str, line: usize, col: usize) -> Option<Json> {
    let mut cache = JixdEvalCache::with_default_ttl();
    compute_hover_with_docs(
        &mut cache,
        uri,
        &[],
        &extras::LspRuntimeSettings::default(),
        &HashMap::new(),
        text,
        line,
        col,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_hover_with_docs(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    runtime_settings: &extras::LspRuntimeSettings,
    open_docs: &HashMap<String, String>,
    text: &str,
    line: usize,
    col: usize,
) -> Option<Json> {
    let off = line_col_to_offset(text, line, col);
    let dotted = dotted_expr_at(text, off);
    let word = word_at(text, off);

    // 1. Qualified `builtins.jix.<name>` and `builtins.<name>` documentation
    if let Some(expr_chain) = dotted {
        if let Some(jix_name) = expr_chain.strip_prefix("builtins.jix.")
            && let Some(doc) = lookup_jix_builtin_doc(jix_name)
        {
            return Some(json!({
                "contents": {
                    "kind": "markdown",
                    "value": format_jix_builtin_markdown(doc)
                }
            }));
        }
        if let Some(builtin_name) = expr_chain.strip_prefix("builtins.")
            && let Some(doc) = lookup_builtin_doc(builtin_name)
        {
            return Some(json!({
                "contents": {
                    "kind": "markdown",
                    "value": format_builtin_markdown(doc, true)
                }
            }));
        }
    }

    let file_path = uri_to_path(uri);
    let (file_cfg, config_dir) = load_lsp_config(file_path.as_deref(), workspace_roots);
    let lsp_config = extras::merge_lsp_config(file_cfg, runtime_settings);
    let flake_ref = discover_flake_ref(
        file_path.as_deref(),
        workspace_roots,
        &lsp_config,
        config_dir.as_deref(),
    );
    let top_params = extract_top_level_params(text);
    let aliases = extract_local_aliases(text);

    // 1b. Live `hex` Kubernetes YAML hover preview when hovering a `hex.*` / aliased builder call
    //     or its opening `{` inside a `{ hex, ... }:` file (when `jixd` is running).
    if let Ok(ast) = parse(text)
        && let Some(hex_call) = find_hex_call_at_offset(
            &ast,
            text,
            off,
            &top_params,
            &aliases,
            lsp_config.bindings.contains_key("hex"),
        )
        && let Some(hex_root_expr) = build_param_root_expr(
            "hex",
            &top_params,
            flake_ref.as_deref(),
            &lsp_config,
            file_path.as_deref(),
        )
    {
        let mut param_bindings = vec![("hex".to_owned(), hex_root_expr)];
        for p in &top_params {
            if p == "hex" {
                continue;
            }
            if let Some(pexpr) = build_param_root_expr(
                p,
                &top_params,
                flake_ref.as_deref(),
                &lsp_config,
                file_path.as_deref(),
            ) {
                param_bindings.push((p.clone(), pexpr));
            }
        }
        let eval_expr = build_hex_call_eval_expr(&ast, text, hex_call.call_span, &param_bindings);
        if let Some(val) = try_jixd_eval_json_cached(cache, uri, &eval_expr, JIXD_MAX_TIMEOUT_MS)
            && let Some(md) = format_hex_yaml_hover_markdown(
                &hex_call.callee_display,
                hex_call.resolved_display.as_deref(),
                &val,
                HEX_YAML_PREVIEW_MAX_LINES,
            )
        {
            return Some(json!({
                "contents": {
                    "kind": "markdown",
                    "value": md
                }
            }));
        }
    }

    let word = word?;

    // 2. Live hover for flake / `hex` / `pkgs` / `lib` / `config` / aliased dotted chains (when `jixd` is running)
    if let Some(expr_chain) = dotted {
        let segs: Vec<String> = expr_chain.split('.').map(str::to_owned).collect();
        let resolved = resolve_alias_chain(&segs, &aliases);
        if resolved.len() >= 2
            && let Some(root_param) = resolved.first()
            && let Some(root_expr) = build_param_root_expr(
                root_param,
                &top_params,
                flake_ref.as_deref(),
                &lsp_config,
                file_path.as_deref(),
            )
        {
            let target_expr = nix_select_path(&root_expr, &resolved[1..]);
            if let Some(preview) = try_jixd_eval_preview_cached(cache, uri, &target_expr, 1000) {
                let resolved_str = resolved.join(".");
                let header = if resolved_str != expr_chain {
                    format!("**`{expr_chain}`** *(→ `{resolved_str}`)*")
                } else {
                    format!("**`{expr_chain}`**")
                };
                let mut md = format!("{header}\n\n**Live (`jixd`):** {preview}");
                // Enrich with upstream RFC 145 `/** ... */` docblock (e.g. `nixpkgs.lib.*`)
                // when `unsafeGetAttrPos` resolves to a readable file on disk.
                if let Some(attr_name) = resolved.last() {
                    let parent_segs = &resolved[1..resolved.len() - 1];
                    let pos_query = build_attr_pos_expr(&root_expr, parent_segs, attr_name);
                    if let Some(pos_json) = try_jixd_eval_json_cached(cache, uri, &pos_query, 600)
                        && let Some(file) = pos_json.get("file").and_then(Json::as_str)
                    {
                        let line_1 = pos_json.get("line").and_then(Json::as_u64).unwrap_or(1);
                        if let Some(doc) = extras::read_doc_comment_at_file_line(file, line_1) {
                            md.push_str(&format!("\n\n---\n\n{doc}"));
                        }
                    }
                }
                return Some(json!({
                    "contents": {
                        "kind": "markdown",
                        "value": md
                    }
                }));
            }
        }
    }

    // 3. Live NixOS & Home-Manager option hover (when inside a module file and `jixd` is running)
    if is_module_document(&top_params)
        && let Some(fref) = flake_ref.as_deref()
        && let Some((opt_segs, prefer_home)) = extract_module_option_path_for_hover(text, off)
    {
        let opts_root =
            build_options_root_expr(fref, &lsp_config, file_path.as_deref(), prefer_home);
        let query = build_option_hover_expr(&opts_root, &opt_segs);
        if let Some(val) = try_jixd_eval_json_cached(cache, uri, &query, 1500)
            && let Some(md) = format_option_hover_markdown(&opt_segs, &val)
        {
            return Some(json!({
                "contents": {
                    "kind": "markdown",
                    "value": md
                }
            }));
        }
    }

    // 4. Top-level builtin documentation (only when not selecting an attribute off another expr)
    if dotted == Some(word)
        && let Some(doc) = lookup_builtin_doc(word)
        && doc.top_level
    {
        return Some(json!({
            "contents": {
                "kind": "markdown",
                "value": format_builtin_markdown(doc, false)
            }
        }));
    }

    // 5. Rich static hover (cross-file imports, local attrset members, lexically-scoped bindings,
    //    lambda parameters, `#` doc comments, inferred types, RHS snippets, and live `jixd` preview)
    if let Ok(ast) = parse(text) {
        let scopes = analyze_scopes(&ast, text);

        // 5a. Static local attrset member or cross-file `import ./rel.nix` member hover
        if let Some(target) = find_static_attr_target_at(uri, &ast, text, off, &scopes, open_docs) {
            return Some(json!({
                "contents": {
                    "kind": "markdown",
                    "value": format_static_attr_target_hover(&target)
                }
            }));
        }

        // 5b. Lexically-scoped local binding or lambda parameter
        if let Some(occ) = scopes.find_occurrence_at(off) {
            let sym = &scopes.symbols[occ.symbol_id];
            let (bl, _) = offset_to_line_col(text, sym.decl_span.start as usize);
            let mut md = format!("`{}` — defined at line {}", sym.name, bl + 1);
            if let Some(target) = aliases.get(&sym.name) {
                let resolved = resolve_alias_chain(target, &aliases);
                md.push_str(&format!(" *(alias for `{}`)*", resolved.join(".")));
            } else {
                let role = match sym.kind {
                    LocalBindingKind::LambdaIdent => Some("lambda parameter"),
                    LocalBindingKind::LambdaFormal => Some("pattern parameter"),
                    LocalBindingKind::LambdaBind => Some("`@` argument set"),
                    LocalBindingKind::RecAttr => Some("`rec` attribute"),
                    LocalBindingKind::LetInherit { .. } | LocalBindingKind::RecInherit { .. } => {
                        Some("inherited binding")
                    }
                    LocalBindingKind::LetAttr => None,
                };
                if let Some(r) = role {
                    md.push_str(&format!(" *({r})*"));
                }
            }

            let local_types = build_local_type_map(&ast, text);
            if let Some(rhs_id) = sym.rhs_expr {
                if let Some(ty) = infer_expr_type_hint(&ast, text, rhs_id, &local_types, 0) {
                    md.push_str(&format!("\n\n**Type:** `{ty}`"));
                }
            } else if sym.kind == LocalBindingKind::LambdaFormal
                && let Some(def_id) = find_formal_param_default(&ast, sym.decl_span)
            {
                if let Some(ty) = infer_expr_type_hint(&ast, text, def_id, &local_types, 0) {
                    md.push_str(&format!("\n\n**Type:** `{ty}`"));
                }
                if let Some(def_snip) = format_nix_hover_snippet(ast.span(def_id).slice(text)) {
                    md.push_str(&format!("\n\n**Default:**\n```nix\n{def_snip}\n```"));
                }
            }

            if let Some(doc) = extract_doc_comment_above(text, sym.decl_span.start as usize) {
                md.push_str(&format!("\n\n{doc}"));
            }

            if let Some(formals) = extract_local_lambda_formals(text, &sym.name)
                && matches!(
                    sym.kind,
                    LocalBindingKind::LetAttr | LocalBindingKind::RecAttr
                )
            {
                let sig: Vec<String> = formals
                    .iter()
                    .map(|(n, opt)| {
                        if *opt {
                            format!("{n} ? ...")
                        } else {
                            n.clone()
                        }
                    })
                    .collect();
                md.push_str(&format!("\n\n```nix\n{{ {} }}: ...\n```", sig.join(", ")));
            } else if let Some(rhs_id) = sym.rhs_expr
                && let Some(snippet) = format_nix_hover_snippet(ast.span(rhs_id).slice(text))
            {
                md.push_str(&format!("\n\n```nix\n{snippet}\n```"));
            }

            if matches!(
                sym.kind,
                LocalBindingKind::LetAttr | LocalBindingKind::RecAttr
            ) && let Some(rhs_expr) = sym
                .rhs_expr
                .map(|rhs_id| ast.span(rhs_id).slice(text).trim().to_owned())
                .filter(|s| !s.is_empty())
                .or_else(|| find_binding_rhs_expr(&ast, text, &sym.name))
                && let Some(preview) = try_jixd_eval_preview_cached(cache, uri, &rhs_expr, 1000)
            {
                md.push_str(&format!("\n\n**Live (`jixd`):** {preview}"));
            }
            return Some(json!({
                "contents": { "kind": "markdown", "value": md }
            }));
        }

        // 5b2. Enclosing `with <env>;` scope resolution (static local/imported attrsets,
        //      `with builtins;`, and live `jixd` preview + RFC 145 docblocks).
        if dotted == Some(word)
            && let Some(with_hover) = extras::compute_with_hover(
                cache,
                uri,
                &ast,
                text,
                off,
                word,
                &scopes,
                open_docs,
                &top_params,
                &aliases,
                flake_ref.as_deref(),
                &lsp_config,
                file_path.as_deref(),
            )
        {
            return Some(with_hover);
        }

        // 5c. Non-rec attribute key under cursor (e.g. hovering `foo` in `{ foo = 1; }`)
        for (name, span) in collect_bindings(&ast, text) {
            if name == word {
                let (bl, _) = offset_to_line_col(text, span.start as usize);
                let mut md = format!("`{name}` — defined at line {}", bl + 1);
                if let Some(doc) = extract_doc_comment_above(text, span.start as usize) {
                    md.push_str(&format!("\n\n{doc}"));
                }
                if let Some(rhs_expr) = find_binding_rhs_expr(&ast, text, &name) {
                    if let Some(snippet) = format_nix_hover_snippet(&rhs_expr) {
                        md.push_str(&format!("\n\n```nix\n{snippet}\n```"));
                    }
                    if let Some(preview) = try_jixd_eval_preview_cached(cache, uri, &rhs_expr, 1000)
                    {
                        md.push_str(&format!("\n\n**Live (`jixd`):** {preview}"));
                    }
                }
                return Some(json!({
                    "contents": { "kind": "markdown", "value": md }
                }));
            }
        }
    }

    // 6. Bare non-top-level builtin fallback (e.g. inside `with builtins;`)
    if dotted == Some(word)
        && let Some(doc) = lookup_builtin_doc(word)
    {
        return Some(json!({
            "contents": {
                "kind": "markdown",
                "value": format_builtin_markdown(doc, true)
            }
        }));
    }

    None
}

// --- Flake input go-to-definition (`flake.nix` <-> `flake.lock`) ---

struct FlakeInputDecl {
    name: String,
    name_span: Span,
}

fn find_flake_root_attrset(ast: &Ast) -> Option<jix_syntax::Range> {
    let mut cur = ast.root;
    for _ in 0..8 {
        match ast.expr(cur) {
            Expr::AttrSet { bindings, .. } => return Some(bindings),
            Expr::LetIn { body, .. } | Expr::With { body, .. } | Expr::Assert { body, .. } => {
                cur = body;
            }
            _ => return None,
        }
    }
    None
}

fn find_flake_input_decls(ast: &Ast, src: &str) -> Vec<FlakeInputDecl> {
    let mut out = Vec::new();
    let Some(root_bindings) = find_flake_root_attrset(ast) else {
        return out;
    };
    for b in ast.bindings(root_bindings) {
        let Binding::Attr { path, value, .. } = *b else {
            continue;
        };
        let segs = ast.attr_segments(path);
        let Some(first_name) = segs
            .first()
            .and_then(|&seg| attr_segment_static_name(ast, seg, src))
        else {
            continue;
        };
        if first_name != "inputs" {
            continue;
        }
        if segs.len() >= 2 {
            // Style A: `inputs.nixpkgs.url = "...";` or `inputs.nixpkgs = { ... };`
            if let Some(name) = attr_segment_static_name(ast, segs[1], src) {
                out.push(FlakeInputDecl {
                    name,
                    name_span: segs[1].span(),
                });
            }
        } else if let Expr::AttrSet {
            bindings: inner_bindings,
            ..
        } = ast.expr(value)
        {
            // Style B: `inputs = { nixpkgs.url = "..."; flake-utils = { ... }; };`
            for ib in ast.bindings(inner_bindings) {
                if let Binding::Attr { path: ipath, .. } = *ib {
                    let isegs = ast.attr_segments(ipath);
                    if let Some(&first_seg) = isegs.first()
                        && let Some(name) = attr_segment_static_name(ast, first_seg, src)
                    {
                        out.push(FlakeInputDecl {
                            name,
                            name_span: first_seg.span(),
                        });
                    }
                }
            }
        }
    }
    out
}

fn find_nearest_flake_nix(start_file: &Path) -> Option<PathBuf> {
    let mut dir = start_file.parent()?;
    loop {
        let candidate = dir.join("flake.nix");
        if candidate.is_file() {
            return Some(candidate);
        }
        dir = dir.parent()?;
    }
}

fn resolve_lock_node_key(lock: &Json, input_name: &str) -> Option<String> {
    let root_key = lock.get("root").and_then(Json::as_str).unwrap_or("root");
    let nodes = lock.get("nodes")?.as_object()?;

    if let Some(root_inputs) = nodes
        .get(root_key)
        .and_then(|n| n.get("inputs"))
        .and_then(Json::as_object)
        && let Some(entry) = root_inputs.get(input_name)
    {
        if let Some(node_name) = entry.as_str() {
            return Some(node_name.to_owned());
        }
        if let Some(follows) = entry.as_array() {
            let mut cur = root_key.to_owned();
            for step in follows {
                let step_str = step.as_str()?;
                let next = nodes.get(&cur)?.get("inputs")?.get(step_str)?.as_str()?;
                cur = next.to_owned();
            }
            return Some(cur);
        }
    }

    if nodes.contains_key(input_name) {
        return Some(input_name.to_owned());
    }
    None
}

/// Locate the byte span `(start, end)` of `"<target_node>"` as a direct key inside `"nodes"` in `flake.lock`.
fn find_flake_lock_node_span(lock_text: &str, input_name: &str) -> Option<(usize, usize)> {
    let lock_json: Json = serde_json::from_str(lock_text).ok()?;
    let target_node = resolve_lock_node_key(&lock_json, input_name)?;

    let bytes = lock_text.as_bytes();
    let mut i = 0usize;
    let mut depth = 0usize;
    let mut in_nodes = false;
    let mut expecting_nodes_obj = false;

    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                let start = i;
                i += 1;
                let mut decoded = String::new();
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        decoded.push(bytes[i + 1] as char);
                        i += 2;
                    } else if bytes[i] == b'"' {
                        i += 1;
                        break;
                    } else {
                        decoded.push(bytes[i] as char);
                        i += 1;
                    }
                }
                let end = i;
                // Check if followed by `:` (meaning this string is an object key).
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b':' {
                    if depth == 1 && decoded == "nodes" {
                        expecting_nodes_obj = true;
                    } else if in_nodes && depth == 2 && decoded == target_node {
                        return Some((start, end));
                    } else {
                        expecting_nodes_obj = false;
                    }
                } else {
                    expecting_nodes_obj = false;
                }
            }
            b'{' => {
                depth += 1;
                if expecting_nodes_obj && depth == 2 {
                    in_nodes = true;
                }
                expecting_nodes_obj = false;
                i += 1;
            }
            b'}' => {
                if depth == 2 && in_nodes {
                    in_nodes = false;
                }
                depth = depth.saturating_sub(1);
                expecting_nodes_obj = false;
                i += 1;
            }
            b':' => {
                i += 1;
            }
            b if b.is_ascii_whitespace() => {
                i += 1;
            }
            _ => {
                expecting_nodes_obj = false;
                i += 1;
            }
        }
    }
    None
}

fn jump_to_flake_lock_node(flake_nix_path: &Path, input_name: &str) -> Option<Json> {
    let lock_path = flake_nix_path.parent()?.join("flake.lock");
    let lock_text = std::fs::read_to_string(&lock_path).ok()?;
    let (start, end) = find_flake_lock_node_span(&lock_text, input_name)?;
    Some(json!({
        "uri": path_to_uri(&lock_path),
        "range": span_to_range_json(&lock_text, start, end)
    }))
}

fn jump_to_flake_input_in_file(flake_nix_path: &Path, input_name: &str) -> Option<Json> {
    let flake_text = std::fs::read_to_string(flake_nix_path).ok()?;
    let ast = parse(&flake_text).ok()?;
    for decl in find_flake_input_decls(&ast, &flake_text) {
        if decl.name == input_name {
            return Some(json!({
                "uri": path_to_uri(flake_nix_path),
                "range": span_to_range_json(
                    &flake_text,
                    decl.name_span.start as usize,
                    decl.name_span.end as usize,
                )
            }));
        }
    }
    // Fallback: if input isn't declared in `flake.nix`, jump to `flake.lock` if present.
    jump_to_flake_lock_node(flake_nix_path, input_name)
}

/// Detect whether cursor is on a formal parameter (or unshadowed body reference to a formal
/// parameter) of `outputs = { self, nixpkgs, ... }: ...` in a flake file.
fn find_outputs_param_input_name(ast: &Ast, src: &str, off: usize, word: &str) -> Option<String> {
    if word == "self" {
        return None;
    }
    let root_bindings = find_flake_root_attrset(ast)?;
    for b in ast.bindings(root_bindings) {
        let Binding::Attr {
            path, value, span, ..
        } = *b
        else {
            continue;
        };
        if off < span.start as usize || off > span.end as usize {
            continue;
        }
        let segs = ast.attr_segments(path);
        if segs.len() != 1
            || attr_segment_static_name(ast, segs[0], src).as_deref() != Some("outputs")
        {
            continue;
        }
        if let Expr::Lambda {
            param: Param::Pattern { formals, .. },
            ..
        } = ast.expr(value)
        {
            for fp in ast.formal_params(formals) {
                if fp.name.slice(src) == word {
                    let on_formal = off >= fp.name.start as usize && off <= fp.name.end as usize;
                    if !on_formal {
                        // Respect local `let` bindings inside `outputs` that shadow the input.
                        let shadowed = collect_bindings(ast, src).iter().any(|(bname, bspan)| {
                            bname == word && bspan.start >= span.start && bspan.end <= span.end
                        });
                        if shadowed {
                            return None;
                        }
                    }
                    return Some(word.to_owned());
                }
            }
        }
    }
    None
}

fn compute_flake_input_definition(
    uri: &str,
    text: &str,
    off: usize,
    ast: Option<&Ast>,
) -> Option<Json> {
    let cur_path = uri_to_path(uri);
    let is_flake_nix = cur_path
        .as_deref()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        == Some("flake.nix");

    // 1. If already inside `flake.nix` on an input declaration (`inputs.<name>` or `inputs = { <name> = ...; }`),
    //    jump directly to the matching `"<name>"` node in sibling `flake.lock`!
    if is_flake_nix
        && let Some(ast_ref) = ast
        && let Some(ref fpath) = cur_path
    {
        for decl in find_flake_input_decls(ast_ref, text) {
            if off >= decl.name_span.start as usize && off <= decl.name_span.end as usize {
                return jump_to_flake_lock_node(fpath, &decl.name);
            }
        }
    }

    // 2. Cursor on `inputs.<name>` (in any `.nix` file or inside `outputs` in `flake.nix`).
    if let Some(expr_chain) = dotted_expr_at(text, off)
        && let Some(input_name) = expr_chain.strip_prefix("inputs.")
        && !input_name.is_empty()
        && !input_name.contains('.')
    {
        if is_flake_nix && let Some(ast_ref) = ast {
            for decl in find_flake_input_decls(ast_ref, text) {
                if decl.name == input_name {
                    return Some(json!({
                        "uri": uri,
                        "range": span_to_range_json(
                            text,
                            decl.name_span.start as usize,
                            decl.name_span.end as usize,
                        )
                    }));
                }
            }
        }
        if let Some(ref path) = cur_path
            && let Some(flake_nix) = find_nearest_flake_nix(path)
        {
            return jump_to_flake_input_in_file(&flake_nix, input_name);
        }
    }

    // 3. Cursor on `<name>` inside `outputs = { self, <name>, ... }: ...`
    if let Some(word) = word_at(text, off)
        && let Some(ast_ref) = ast
        && let Some(input_name) = find_outputs_param_input_name(ast_ref, text, off, word)
    {
        for decl in find_flake_input_decls(ast_ref, text) {
            if decl.name == input_name {
                return Some(json!({
                    "uri": uri,
                    "range": span_to_range_json(
                        text,
                        decl.name_span.start as usize,
                        decl.name_span.end as usize,
                    )
                }));
            }
        }
        if let Some(ref path) = cur_path
            && let Some(flake_nix) = find_nearest_flake_nix(path)
        {
            return jump_to_flake_input_in_file(&flake_nix, &input_name);
        }
    }

    None
}

// --- Go-to-definition ---

#[cfg(test)]
fn compute_definition(uri: &str, text: &str, line: usize, col: usize) -> Option<Json> {
    let mut cache = JixdEvalCache::with_default_ttl();
    compute_definition_with_docs(
        &mut cache,
        uri,
        &[],
        &extras::LspRuntimeSettings::default(),
        &HashMap::new(),
        text,
        line,
        col,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_definition_with_docs(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    runtime_settings: &extras::LspRuntimeSettings,
    open_docs: &HashMap<String, String>,
    text: &str,
    line: usize,
    col: usize,
) -> Option<Json> {
    let off = line_col_to_offset(text, line, col);

    // 1. Check if cursor is on a relative path token (e.g. `./foo.nix`)
    if let Some(dir) = uri_to_path(uri).and_then(|p| p.parent().map(PathBuf::from)) {
        let token = path_token_at(text, off);
        if let Some(tok) = token
            && (tok.starts_with("./") || tok.starts_with("../"))
        {
            let mut target = dir.join(tok);
            if target.is_dir() {
                target = target.join("default.nix");
            }
            if target.exists() {
                return Some(json!({
                    "uri": path_to_uri(&target),
                    "range": {
                        "start": { "line": 0, "character": 0 },
                        "end": { "line": 0, "character": 0 }
                    }
                }));
            }
        }
    }

    let ast = parse(text).ok();

    // 2. Flake input jump-to-definition (`inputs.<name>`, `outputs = { self, nixpkgs }`, `flake.nix` -> `flake.lock`)
    if let Some(loc) = compute_flake_input_definition(uri, text, off, ast.as_ref()) {
        return Some(loc);
    }

    let dotted = dotted_expr_at(text, off);
    let word = word_at(text, off);

    // 3. Static local attrset member & cross-file `import ./rel.nix` attribute jump-to-definition
    //    (e.g. `cfg.server.port`, `m.helper`, `(import ./lib.nix).helper`, `inherit (import ./lib.nix) helper;`)
    let scopes = ast.as_ref().map(|a| analyze_scopes(a, text));
    if let (Some(ast_ref), Some(scopes_ref)) = (ast.as_ref(), scopes.as_ref()) {
        if let Some(target) =
            find_static_attr_target_at(uri, ast_ref, text, off, scopes_ref, open_docs)
        {
            return Some(json!({
                "uri": target.uri,
                "range": span_to_range_json(
                    &target.src,
                    target.key_span.start as usize,
                    target.key_span.end as usize
                )
            }));
        }

        // 4. Lexically-scoped local definition (`let`, `rec`, `inherit`, lambda parameters `{ pkgs, lib }:`)
        //    for bare (non-attr-selected) identifiers.
        if let Some(w) = word
            && dotted == Some(w)
            && let Some(occ) = scopes_ref.find_occurrence_at(off)
        {
            let decl_span = scopes_ref.symbols[occ.symbol_id].decl_span;
            return Some(json!({
                "uri": uri,
                "range": span_to_range_json(text, decl_span.start as usize, decl_span.end as usize)
            }));
        }
    }

    // 5. Live Go-to-Definition for flake / `hex` / `pkgs` / `lib` / aliased attributes via `jixd`
    //    (`builtins.unsafeGetAttrPos` / `meta.position` — jumps directly even into `/nix/store/...-source/`).
    let file_path = uri_to_path(uri);
    let (file_cfg, config_dir) = load_lsp_config(file_path.as_deref(), workspace_roots);
    let lsp_config = extras::merge_lsp_config(file_cfg, runtime_settings);
    let flake_ref = discover_flake_ref(
        file_path.as_deref(),
        workspace_roots,
        &lsp_config,
        config_dir.as_deref(),
    );
    let top_params = extract_top_level_params(text);
    let aliases = extract_local_aliases(text);

    if let Some(expr_chain) = dotted {
        let segs: Vec<String> = expr_chain.split('.').map(str::to_owned).collect();
        let resolved = resolve_alias_chain(&segs, &aliases);
        if resolved.len() >= 2
            && let Some(root_param) = resolved.first()
            && let Some(attr_name) = resolved.last()
            && let Some(root_expr) = build_param_root_expr(
                root_param,
                &top_params,
                flake_ref.as_deref(),
                &lsp_config,
                file_path.as_deref(),
            )
        {
            let parent_segs = &resolved[1..resolved.len() - 1];
            let query = build_attr_pos_expr(&root_expr, parent_segs, attr_name);
            if let Some(pos_json) = try_jixd_eval_json_cached(cache, uri, &query, 1500)
                && let Some(loc) = parse_jixd_position_json(&pos_json)
            {
                return Some(loc);
            }
        }
    }

    // 5b. Enclosing `with <env>;` go-to-definition (static local/imported attrsets & live `jixd`)
    if let (Some(w), Some(ast_ref), Some(scopes_ref)) = (word, ast.as_ref(), scopes.as_ref())
        && dotted == Some(w)
        && let Some(loc) = extras::compute_with_definition(
            cache,
            uri,
            ast_ref,
            text,
            off,
            w,
            scopes_ref,
            open_docs,
            &top_params,
            &aliases,
            flake_ref.as_deref(),
            &lsp_config,
            file_path.as_deref(),
        )
    {
        return Some(loc);
    }

    // 6. Live Go-to-Definition for NixOS / Home-Manager option declarations via `jixd`
    if is_module_document(&top_params)
        && let Some(fref) = flake_ref.as_deref()
        && let Some((opt_segs, prefer_home)) = extract_module_option_path_for_hover(text, off)
    {
        let opts_root =
            build_options_root_expr(fref, &lsp_config, file_path.as_deref(), prefer_home);
        let query = build_option_decl_expr(&opts_root, &opt_segs);
        if let Some(pos_json) = try_jixd_eval_json_cached(cache, uri, &query, 1500)
            && let Some(loc) = parse_jixd_position_json(&pos_json)
        {
            return Some(loc);
        }
    }

    // 7. Fallback local binding lookup
    let w = word?;
    let ast_ref = ast.as_ref()?;
    for (name, span) in collect_bindings(ast_ref, text) {
        if name == w {
            return Some(json!({
                "uri": uri,
                "range": span_to_range_json(text, span.start as usize, span.end as usize)
            }));
        }
    }
    None
}

fn path_token_at(text: &str, offset: usize) -> Option<&str> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let pos = offset.min(bytes.len().saturating_sub(1));
    let is_path =
        |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'+');
    if !is_path(bytes[pos]) {
        return None;
    }
    let mut start = pos;
    while start > 0 && is_path(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = pos + 1;
    while end < bytes.len() && is_path(bytes[end]) {
        end += 1;
    }
    text.get(start..end)
}

// --- Lexical Scope & Symbol Reference Analyzer ---

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocalBindingKind {
    LetAttr,
    LetInherit {
        binding_span: Span,
        binding_idx: usize,
        from_expr: Option<ExprId>,
    },
    LambdaIdent,
    LambdaFormal,
    LambdaBind,
    RecAttr,
    RecInherit {
        binding_span: Span,
        binding_idx: usize,
        from_expr: Option<ExprId>,
    },
}

#[derive(Clone, Debug)]
struct LocalSymbol {
    name: String,
    kind: LocalBindingKind,
    decl_span: Span,
    rhs_expr: Option<ExprId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OccurrenceKind {
    Decl,
    IdentRef,
    /// Unqualified `inherit x;` referencing a symbol from an enclosing scope.
    InheritSelfRef {
        binding_span: Span,
        binding_idx: usize,
    },
}

#[derive(Clone, Copy, Debug)]
struct SymbolOccurrence {
    symbol_id: usize,
    span: Span,
    kind: OccurrenceKind,
}

#[derive(Default)]
struct ScopeAnalysis {
    symbols: Vec<LocalSymbol>,
    occurrences: Vec<SymbolOccurrence>,
    /// Maps each resolved `Expr::Ident` span to its lexical `symbol_id`.
    ident_resolutions: HashMap<Span, usize>,
}

impl ScopeAnalysis {
    fn alloc_symbol(
        &mut self,
        name: String,
        kind: LocalBindingKind,
        decl_span: Span,
        rhs_expr: Option<ExprId>,
    ) -> usize {
        let id = self.symbols.len();
        self.symbols.push(LocalSymbol {
            name,
            kind,
            decl_span,
            rhs_expr,
        });
        self.occurrences.push(SymbolOccurrence {
            symbol_id: id,
            span: decl_span,
            kind: OccurrenceKind::Decl,
        });
        id
    }

    fn find_occurrence_at(&self, offset: usize) -> Option<SymbolOccurrence> {
        let off = offset as u32;
        // Prefer interior hits (`start <= off < end`) and declarations on ties (e.g. `let inherit x;`).
        let mut best: Option<SymbolOccurrence> = None;
        for &occ in &self.occurrences {
            let interior = off >= occ.span.start && off < occ.span.end;
            let boundary = off == occ.span.end && !occ.span.is_empty();
            if !interior && !boundary {
                continue;
            }
            match best {
                None => best = Some(occ),
                Some(prev) => {
                    let prev_interior = off >= prev.span.start && off < prev.span.end;
                    let occ_is_decl = occ.kind == OccurrenceKind::Decl;
                    let prev_is_decl = prev.kind == OccurrenceKind::Decl;
                    if (interior && !prev_interior)
                        || (interior == prev_interior && occ_is_decl && !prev_is_decl)
                    {
                        best = Some(occ);
                    }
                }
            }
        }
        best
    }
}

fn lookup_scope(scopes: &[HashMap<String, usize>], name: &str) -> Option<usize> {
    for frame in scopes.iter().rev() {
        if let Some(&id) = frame.get(name) {
            return Some(id);
        }
    }
    None
}

fn analyze_scopes(ast: &Ast, src: &str) -> ScopeAnalysis {
    let mut analysis = ScopeAnalysis::default();
    let mut scopes: Vec<HashMap<String, usize>> = Vec::new();
    visit_scope_expr(ast, src, ast.root, &mut scopes, &mut analysis);
    analysis
}

fn visit_scope_attr_segments(
    ast: &Ast,
    src: &str,
    path: jix_syntax::Range,
    scopes: &mut Vec<HashMap<String, usize>>,
    analysis: &mut ScopeAnalysis,
) {
    for seg in ast.attr_segments(path) {
        match *seg {
            AttrSegment::Ident(_) => {}
            AttrSegment::String { parts, .. } => {
                for p in ast.string_parts(parts) {
                    if let StringPart::Interp(e) = *p {
                        visit_scope_expr(ast, src, e, scopes, analysis);
                    }
                }
            }
            AttrSegment::Dynamic { expr, .. } => {
                visit_scope_expr(ast, src, expr, scopes, analysis);
            }
        }
    }
}

fn visit_scope_recursive_bindings(
    ast: &Ast,
    src: &str,
    bindings: jix_syntax::Range,
    is_let: bool,
    scopes: &mut Vec<HashMap<String, usize>>,
    analysis: &mut ScopeAnalysis,
) -> HashMap<String, usize> {
    let mut frame: HashMap<String, usize> = HashMap::new();
    let bslice = ast.bindings(bindings);

    // Phase 1: Register all bindings introduced by this `let` / `rec` scope and record
    // any unqualified `inherit x;` references against the *enclosing* scope (before pushing `frame`).
    for (local_idx, b) in bslice.iter().enumerate() {
        let binding_idx = bindings.start as usize + local_idx;
        match *b {
            Binding::Attr { path, value, .. } => {
                let segs = ast.attr_segments(path);
                if let Some(AttrSegment::Ident(sp)) = segs.first() {
                    let name = sp.slice(src).to_owned();
                    let rhs = if segs.len() == 1 { Some(value) } else { None };
                    if let Some(&existing_id) = frame.get(&name) {
                        analysis.occurrences.push(SymbolOccurrence {
                            symbol_id: existing_id,
                            span: *sp,
                            kind: OccurrenceKind::Decl,
                        });
                    } else {
                        let kind = if is_let {
                            LocalBindingKind::LetAttr
                        } else {
                            LocalBindingKind::RecAttr
                        };
                        let id = analysis.alloc_symbol(name.clone(), kind, *sp, rhs);
                        frame.insert(name, id);
                    }
                }
            }
            Binding::Inherit {
                from,
                attrs,
                span: bspan,
            } => {
                for seg in ast.attr_segments(attrs) {
                    if let AttrSegment::Ident(sp) = *seg {
                        let name = sp.slice(src).to_owned();
                        if from.is_none()
                            && let Some(outer_id) = lookup_scope(scopes, &name)
                        {
                            analysis.occurrences.push(SymbolOccurrence {
                                symbol_id: outer_id,
                                span: sp,
                                kind: OccurrenceKind::InheritSelfRef {
                                    binding_span: bspan,
                                    binding_idx,
                                },
                            });
                        }
                        if let Some(&existing_id) = frame.get(&name) {
                            analysis.occurrences.push(SymbolOccurrence {
                                symbol_id: existing_id,
                                span: sp,
                                kind: OccurrenceKind::Decl,
                            });
                        } else {
                            let kind = if is_let {
                                LocalBindingKind::LetInherit {
                                    binding_span: bspan,
                                    binding_idx,
                                    from_expr: from,
                                }
                            } else {
                                LocalBindingKind::RecInherit {
                                    binding_span: bspan,
                                    binding_idx,
                                    from_expr: from,
                                }
                            };
                            let id = analysis.alloc_symbol(name.clone(), kind, sp, None);
                            frame.insert(name, id);
                        }
                    }
                }
            }
        }
    }

    // Phase 2: Visit binding expressions in the new recursive scope.
    scopes.push(frame.clone());
    for b in bslice {
        match *b {
            Binding::Attr { path, value, .. } => {
                visit_scope_attr_segments(ast, src, path, scopes, analysis);
                visit_scope_expr(ast, src, value, scopes, analysis);
            }
            Binding::Inherit { from, attrs, .. } => {
                if let Some(from_expr) = from {
                    visit_scope_expr(ast, src, from_expr, scopes, analysis);
                }
                visit_scope_attr_segments(ast, src, attrs, scopes, analysis);
            }
        }
    }

    frame
}

fn visit_scope_expr(
    ast: &Ast,
    src: &str,
    id: ExprId,
    scopes: &mut Vec<HashMap<String, usize>>,
    analysis: &mut ScopeAnalysis,
) {
    match ast.expr(id) {
        Expr::Int(_) | Expr::Float(_) | Expr::SearchPath(_) | Expr::Uri(_) => {}
        Expr::Ident(sp) => {
            let name = sp.slice(src);
            if let Some(sym_id) = lookup_scope(scopes, name) {
                analysis.ident_resolutions.insert(sp, sym_id);
                analysis.occurrences.push(SymbolOccurrence {
                    symbol_id: sym_id,
                    span: sp,
                    kind: OccurrenceKind::IdentRef,
                });
            }
        }
        Expr::String(parts) | Expr::Path { parts, .. } => {
            for part in ast.string_parts(parts) {
                if let StringPart::Interp(e) = *part {
                    visit_scope_expr(ast, src, e, scopes, analysis);
                }
            }
        }
        Expr::List(items) => {
            for &e in ast.expr_list(items) {
                visit_scope_expr(ast, src, e, scopes, analysis);
            }
        }
        Expr::Unary { operand, .. } => visit_scope_expr(ast, src, operand, scopes, analysis),
        Expr::Binary { lhs, rhs, .. } => {
            visit_scope_expr(ast, src, lhs, scopes, analysis);
            visit_scope_expr(ast, src, rhs, scopes, analysis);
        }
        Expr::If {
            cond,
            then_branch,
            else_branch,
        } => {
            visit_scope_expr(ast, src, cond, scopes, analysis);
            visit_scope_expr(ast, src, then_branch, scopes, analysis);
            visit_scope_expr(ast, src, else_branch, scopes, analysis);
        }
        Expr::Assert { cond, body } => {
            visit_scope_expr(ast, src, cond, scopes, analysis);
            visit_scope_expr(ast, src, body, scopes, analysis);
        }
        Expr::With { env, body } => {
            visit_scope_expr(ast, src, env, scopes, analysis);
            visit_scope_expr(ast, src, body, scopes, analysis);
        }
        Expr::Select {
            target,
            path,
            default,
        } => {
            visit_scope_expr(ast, src, target, scopes, analysis);
            visit_scope_attr_segments(ast, src, path, scopes, analysis);
            if let Some(d) = default {
                visit_scope_expr(ast, src, d, scopes, analysis);
            }
        }
        Expr::HasAttr { target, path } => {
            visit_scope_expr(ast, src, target, scopes, analysis);
            visit_scope_attr_segments(ast, src, path, scopes, analysis);
        }
        Expr::Apply { func, arg } => {
            visit_scope_expr(ast, src, func, scopes, analysis);
            visit_scope_expr(ast, src, arg, scopes, analysis);
        }
        Expr::Lambda { param, body } => {
            let mut frame: HashMap<String, usize> = HashMap::new();
            match param {
                Param::Ident(sp) => {
                    let name = sp.slice(src).to_owned();
                    let sym_id = analysis.alloc_symbol(
                        name.clone(),
                        LocalBindingKind::LambdaIdent,
                        sp,
                        None,
                    );
                    frame.insert(name, sym_id);
                }
                Param::Pattern { bind, formals, .. } => {
                    for fp in ast.formal_params(formals) {
                        let name = fp.name.slice(src).to_owned();
                        let sym_id = analysis.alloc_symbol(
                            name.clone(),
                            LocalBindingKind::LambdaFormal,
                            fp.name,
                            None,
                        );
                        frame.insert(name, sym_id);
                    }
                    if let Some(b_sp) = bind {
                        let name = b_sp.slice(src).to_owned();
                        let sym_id = analysis.alloc_symbol(
                            name.clone(),
                            LocalBindingKind::LambdaBind,
                            b_sp,
                            None,
                        );
                        frame.insert(name, sym_id);
                    }
                }
            }
            scopes.push(frame);
            if let Param::Pattern { formals, .. } = param {
                for fp in ast.formal_params(formals) {
                    if let Some(def) = fp.default {
                        visit_scope_expr(ast, src, def, scopes, analysis);
                    }
                }
            }
            visit_scope_expr(ast, src, body, scopes, analysis);
            scopes.pop();
        }
        Expr::LetIn { bindings, body } => {
            let _ = visit_scope_recursive_bindings(ast, src, bindings, true, scopes, analysis);
            visit_scope_expr(ast, src, body, scopes, analysis);
            scopes.pop();
        }
        Expr::AttrSet {
            is_rec,
            is_legacy_let,
            bindings,
        } => {
            if is_rec || is_legacy_let {
                let _ = visit_scope_recursive_bindings(ast, src, bindings, false, scopes, analysis);
                scopes.pop();
            } else {
                for (local_idx, b) in ast.bindings(bindings).iter().enumerate() {
                    let binding_idx = bindings.start as usize + local_idx;
                    match *b {
                        Binding::Attr { path, value, .. } => {
                            visit_scope_attr_segments(ast, src, path, scopes, analysis);
                            visit_scope_expr(ast, src, value, scopes, analysis);
                        }
                        Binding::Inherit {
                            from,
                            attrs,
                            span: bspan,
                        } => {
                            if let Some(from_expr) = from {
                                visit_scope_expr(ast, src, from_expr, scopes, analysis);
                            } else {
                                for seg in ast.attr_segments(attrs) {
                                    if let AttrSegment::Ident(sp) = *seg {
                                        let name = sp.slice(src);
                                        if let Some(sym_id) = lookup_scope(scopes, name) {
                                            analysis.occurrences.push(SymbolOccurrence {
                                                symbol_id: sym_id,
                                                span: sp,
                                                kind: OccurrenceKind::InheritSelfRef {
                                                    binding_span: bspan,
                                                    binding_idx,
                                                },
                                            });
                                        }
                                    }
                                }
                            }
                            visit_scope_attr_segments(ast, src, attrs, scopes, analysis);
                        }
                    }
                }
            }
        }
        Expr::LazySource(_) => {}
    }
}

// --- Live Missing / Unexpected / Misspelled Argument Diagnostics ---

#[derive(Clone, Debug, PartialEq, Eq)]
struct CalleeFormals {
    /// `(formal_name, has_default)`
    formals: Vec<(String, bool)>,
    /// `Some(true)` = accepts `...`, `Some(false)` = closed `{ a, b }:`, `None` = external (`builtins.functionArgs`)
    ellipsis: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CallArgFinding {
    code: &'static str,
    severity: u8,
    span: Span,
    message: String,
    suggestion: Option<(String, String)>,
}

/// Optimal string alignment (Damerau-Levenshtein) edit distance supporting single-character
/// insertions, deletions, substitutions, and adjacent transpositions (e.g. `naem` <-> `name` = 1).
fn damerau_levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let n = a.len();
    let m = b.len();
    if n == 0 {
        return m;
    }
    if m == 0 {
        return n;
    }
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for (i, row) in dp.iter_mut().enumerate().take(n + 1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate().take(m + 1) {
        *cell = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut best = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                best = best.min(dp[i - 2][j - 2] + 1);
            }
            dp[i][j] = best;
        }
    }
    dp[n][m]
}

fn find_best_fuzzy_formal(
    key: &str,
    formals: &[(String, bool)],
    provided_set: &HashSet<&str>,
    require_unprovided: bool,
) -> Option<String> {
    let key_len = key.chars().count();
    let max_dist = if key_len <= 2 { 1 } else { 2 };
    let mut best: Option<(usize, bool, bool, &str)> = None;

    for (cand, has_default) in formals {
        let cand_already_provided = provided_set.contains(cand.as_str());
        if require_unprovided && cand_already_provided {
            continue;
        }
        let cand_len = cand.chars().count();
        // Avoid noisy suggestions for single-char keys against unrelated single-char formals.
        if key_len == 1 && cand_len == 1 {
            continue;
        }
        let dist = damerau_levenshtein(key, cand);
        if dist == 0 || dist > max_dist || dist >= key_len.max(cand_len) {
            continue;
        }
        let rank = (dist, cand_already_provided, *has_default, cand.as_str());
        if best.is_none_or(|b| rank < b) {
            best = Some(rank);
        }
    }

    best.map(|(_, _, _, s)| s.to_owned())
}

fn extract_pattern_lambda_formals(ast: &Ast, src: &str, expr_id: ExprId) -> Option<CalleeFormals> {
    if let Expr::Lambda {
        param: Param::Pattern {
            formals, ellipsis, ..
        },
        ..
    } = ast.expr(expr_id)
    {
        let list = ast
            .formal_params(formals)
            .iter()
            .map(|fp| (fp.name.slice(src).to_owned(), fp.default.is_some()))
            .collect();
        return Some(CalleeFormals {
            formals: list,
            ellipsis: Some(ellipsis),
        });
    }
    None
}

fn lookup_static_attr_in_expr(
    ast: &Ast,
    src: &str,
    mut expr_id: ExprId,
    segments: &[String],
) -> Option<ExprId> {
    for seg_name in segments {
        match ast.expr(expr_id) {
            Expr::AttrSet { bindings, .. } => {
                let mut matched = None;
                for b in ast.bindings(bindings) {
                    if let Binding::Attr { path, value, .. } = *b {
                        let psegs = ast.attr_segments(path);
                        if psegs.len() == 1
                            && attr_segment_static_name(ast, psegs[0], src).as_deref()
                                == Some(seg_name.as_str())
                        {
                            matched = Some(value);
                            break;
                        }
                    }
                }
                expr_id = matched?;
            }
            _ => return None,
        }
    }
    Some(expr_id)
}

/// Statically resolve pattern-lambda formals + `ellipsis` for local callees (inline lambdas,
/// local `let`/`rec` bindings, local aliases, or local attrset member functions).
fn resolve_local_callee_formals(
    ast: &Ast,
    src: &str,
    scopes: &ScopeAnalysis,
    func_id: ExprId,
) -> Option<CalleeFormals> {
    if let Some(cf) = extract_pattern_lambda_formals(ast, src, func_id) {
        return Some(cf);
    }

    // Chase local `Ident` or static `Select` into local `let`/`rec` bindings.
    let mut cur_id = func_id;
    let mut pending_selects: Vec<String> = Vec::new();
    let mut visited_syms: HashSet<usize> = HashSet::new();

    for _ in 0..16 {
        match ast.expr(cur_id) {
            Expr::Ident(sp) => {
                let &sym_id = scopes.ident_resolutions.get(&sp)?;
                if !visited_syms.insert(sym_id) {
                    return None;
                }
                let rhs = scopes.symbols[sym_id].rhs_expr?;
                if pending_selects.is_empty() {
                    if let Some(cf) = extract_pattern_lambda_formals(ast, src, rhs) {
                        return Some(cf);
                    }
                    cur_id = rhs;
                } else {
                    pending_selects.reverse();
                    let target = lookup_static_attr_in_expr(ast, src, rhs, &pending_selects)?;
                    pending_selects.clear();
                    if let Some(cf) = extract_pattern_lambda_formals(ast, src, target) {
                        return Some(cf);
                    }
                    cur_id = target;
                }
            }
            Expr::Select {
                target,
                path,
                default: None,
            } => {
                let segs = ast.attr_segments(path);
                let mut names = Vec::with_capacity(segs.len());
                for &seg in segs {
                    names.push(attr_segment_static_name(ast, seg, src)?);
                }
                for n in names.into_iter().rev() {
                    pending_selects.push(n);
                }
                cur_id = target;
            }
            Expr::LetIn { body, .. } | Expr::With { body, .. } | Expr::Assert { body, .. }
                if pending_selects.is_empty() =>
            {
                if let Some(cf) = extract_pattern_lambda_formals(ast, src, body) {
                    return Some(cf);
                }
                cur_id = body;
            }
            _ => return None,
        }
    }
    None
}

fn check_call_attrset_args(
    ast: &Ast,
    src: &str,
    func_id: ExprId,
    arg_id: ExprId,
    callee_display: &str,
    callee_formals: &CalleeFormals,
    out: &mut Vec<CallArgFinding>,
) {
    if callee_formals.formals.is_empty() {
        return;
    }
    let Expr::AttrSet {
        is_legacy_let: false,
        bindings,
        ..
    } = ast.expr(arg_id)
    else {
        return;
    };

    let mut provided_keys: Vec<(String, Span)> = Vec::new();
    let mut has_dynamic_keys = false;

    for b in ast.bindings(bindings) {
        match *b {
            Binding::Attr { path, .. } => {
                let segs = ast.attr_segments(path);
                if let Some(&first) = segs.first() {
                    if let Some(name) = attr_segment_static_name(ast, first, src) {
                        provided_keys.push((name, first.span()));
                    } else {
                        has_dynamic_keys = true;
                    }
                }
            }
            Binding::Inherit { attrs, .. } => {
                for &seg in ast.attr_segments(attrs) {
                    if let Some(name) = attr_segment_static_name(ast, seg, src) {
                        provided_keys.push((name, seg.span()));
                    } else {
                        has_dynamic_keys = true;
                    }
                }
            }
        }
    }

    let provided_set: HashSet<&str> = provided_keys.iter().map(|(k, _)| k.as_str()).collect();
    let formal_set: HashSet<&str> = callee_formals
        .formals
        .iter()
        .map(|(k, _)| k.as_str())
        .collect();

    // 1. Flag missing required arguments (skip when call uses dynamic keys).
    if !has_dynamic_keys {
        let func_span = ast.span(func_id);
        let arg_span = ast.span(arg_id);
        let missing_span = if matches!(ast.expr(func_id), Expr::Ident(_) | Expr::Select { .. }) {
            func_span
        } else {
            Span::new(arg_span.start, (arg_span.start + 1).min(arg_span.end))
        };

        for (formal_name, has_default) in &callee_formals.formals {
            if !has_default && !provided_set.contains(formal_name.as_str()) {
                out.push(CallArgFinding {
                    code: "missing-required-arg",
                    severity: 1,
                    span: missing_span,
                    message: format!(
                        "missing required argument `{formal_name}` in call to `{callee_display}`"
                    ),
                    suggestion: None,
                });
            }
        }
    }

    // 2. Flag unexpected arguments (closed local lambdas) or suspicious misspelled keys (open / external).
    let mut seen_key_spans: HashSet<(u32, u32)> = HashSet::new();
    for (key, key_span) in &provided_keys {
        if formal_set.contains(key.as_str()) {
            continue;
        }
        if !seen_key_spans.insert((key_span.start, key_span.end)) {
            continue;
        }
        match callee_formals.ellipsis {
            Some(false) => {
                let fuzzy =
                    find_best_fuzzy_formal(key, &callee_formals.formals, &provided_set, false);
                let message = if let Some(ref m) = fuzzy {
                    format!(
                        "unexpected argument `{key}` for `{callee_display}` — did you mean `{m}`?"
                    )
                } else {
                    format!("unexpected argument `{key}` for `{callee_display}`")
                };
                out.push(CallArgFinding {
                    code: "unexpected-arg",
                    severity: 1,
                    span: *key_span,
                    message,
                    suggestion: fuzzy.map(|m| (key.clone(), m)),
                });
            }
            Some(true) | None => {
                if let Some(m) =
                    find_best_fuzzy_formal(key, &callee_formals.formals, &provided_set, true)
                {
                    out.push(CallArgFinding {
                        code: "misspelled-arg",
                        severity: 2,
                        span: *key_span,
                        message: format!(
                            "unknown argument `{key}` for `{callee_display}` — did you mean `{m}`?"
                        ),
                        suggestion: Some((key.clone(), m)),
                    });
                }
            }
        }
    }
}

fn collect_call_arg_findings_with_resolver<F>(
    ast: &Ast,
    src: &str,
    external_resolver: &mut F,
) -> Vec<CallArgFinding>
where
    F: FnMut(&[String]) -> Option<CalleeFormals>,
{
    let scopes = analyze_scopes(ast, src);
    let aliases = extract_local_aliases(src);
    let mut out = Vec::new();

    for expr in &ast.exprs {
        let Expr::Apply { func, arg } = *expr else {
            continue;
        };
        if !matches!(
            ast.expr(arg),
            Expr::AttrSet {
                is_legacy_let: false,
                ..
            }
        ) {
            continue;
        }

        // 1. Try fast zero-daemon local pattern lambda resolution first.
        if let Some(local_formals) = resolve_local_callee_formals(ast, src, &scopes, func) {
            let display = extract_static_select_chain(ast, src, func)
                .map(|segs| segs.join("."))
                .unwrap_or_else(|| "<lambda>".to_owned());
            check_call_attrset_args(ast, src, func, arg, &display, &local_formals, &mut out);
            continue;
        }

        // 2. Otherwise resolve external flake / `hex` / `pkgs` / aliased callees via `external_resolver`.
        if let Some(raw_segs) = extract_static_select_chain(ast, src, func) {
            if is_module_wrapper_callee(&raw_segs) {
                continue;
            }
            let resolved = resolve_alias_chain(&raw_segs, &aliases);
            if let Some(ext_formals) = external_resolver(&resolved) {
                let display = raw_segs.join(".");
                check_call_attrset_args(ast, src, func, arg, &display, &ext_formals, &mut out);
            }
        }
    }

    out.sort_by_key(|f| (f.span.start, f.span.end, f.code));
    out
}

fn parse_function_args_json(val: &Json) -> Option<CalleeFormals> {
    let map = val.as_object()?;
    if map.is_empty() {
        return None;
    }
    let mut formals: Vec<(String, bool)> = map
        .iter()
        .map(|(k, v)| (k.clone(), v.as_bool().unwrap_or(false)))
        .collect();
    formals.sort_by(|a, b| a.0.cmp(&b.0));
    Some(CalleeFormals {
        formals,
        ellipsis: None,
    })
}

fn collect_call_arg_findings_for_doc(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    text: &str,
    ast: &Ast,
) -> Vec<CallArgFinding> {
    let file_path = uri_to_path(uri);
    let (lsp_config, config_dir) = load_lsp_config(file_path.as_deref(), workspace_roots);
    let flake_ref = discover_flake_ref(
        file_path.as_deref(),
        workspace_roots,
        &lsp_config,
        config_dir.as_deref(),
    );
    let top_params = extract_top_level_params(text);

    let mut resolver = |resolved: &[String]| -> Option<CalleeFormals> {
        let root_param = resolved.first()?;
        let root_expr = build_param_root_expr(
            root_param,
            &top_params,
            flake_ref.as_deref(),
            &lsp_config,
            file_path.as_deref(),
        )?;
        let callee_expr = nix_select_path(&root_expr, &resolved[1..]);
        let query = build_function_args_expr(&callee_expr);
        let val = try_jixd_eval_json_cached(cache, uri, &query, JIXD_DIAG_TIMEOUT_MS)?;
        parse_function_args_json(&val)
    };

    collect_call_arg_findings_with_resolver(ast, text, &mut resolver)
}

// --- Workspace-Wide Cross-File Import Helpers ---

fn normalize_path_lexical(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn canonical_or_normalized_path(path: &Path) -> PathBuf {
    path.canonicalize()
        .unwrap_or_else(|_| normalize_path_lexical(path))
}

/// Find the top-level exported `Expr::AttrSet` bindings of a Nix file (unwrapping top-level
/// lambdas, `let`, `with`, and `assert` expressions).
fn find_top_level_exported_attrset(ast: &Ast) -> Option<(jix_syntax::Range, bool)> {
    let mut cur = ast.root;
    for _ in 0..8 {
        match ast.expr(cur) {
            Expr::AttrSet {
                bindings,
                is_rec,
                is_legacy_let: false,
            } => return Some((bindings, is_rec)),
            Expr::Lambda { body, .. }
            | Expr::LetIn { body, .. }
            | Expr::With { body, .. }
            | Expr::Assert { body, .. } => {
                cur = body;
            }
            _ => return None,
        }
    }
    None
}

/// Collect top-level exported static identifier attribute keys `(name, span)` in a Nix file.
fn collect_top_level_exported_attrs(ast: &Ast, src: &str) -> Vec<(String, Span)> {
    let Some((bindings, _)) = find_top_level_exported_attrset(ast) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for b in ast.bindings(bindings) {
        if let Binding::Attr { path, .. } = *b {
            let segs = ast.attr_segments(path);
            if let Some(&AttrSegment::Ident(sp)) = segs.first() {
                out.push((sp.slice(src).to_owned(), sp));
            }
        }
    }
    out
}

/// Check if `offset` lies on a top-level exported attribute key (e.g. `foo` in `{ foo = 1; }`).
fn find_top_level_exported_attr_at(ast: &Ast, src: &str, offset: usize) -> Option<(String, Span)> {
    let off = offset as u32;
    let mut best: Option<(String, Span)> = None;
    for (name, sp) in collect_top_level_exported_attrs(ast, src) {
        let interior = off >= sp.start && off < sp.end;
        let boundary = off == sp.end && !sp.is_empty();
        if !interior && !boundary {
            continue;
        }
        match &best {
            None => best = Some((name, sp)),
            Some((_, prev)) => {
                let prev_interior = off >= prev.start && off < prev.end;
                if interior && !prev_interior {
                    best = Some((name, sp));
                }
            }
        }
    }
    best
}

fn static_relative_path_literal(ast: &Ast, id: ExprId) -> Option<String> {
    let Expr::Path {
        parts,
        is_home: false,
    } = ast.expr(id)
    else {
        return None;
    };
    let mut s = String::new();
    for p in ast.string_parts(parts) {
        match *p {
            StringPart::Literal(sid) => s.push_str(ast.str(sid)),
            StringPart::Interp(_) => return None,
        }
    }
    if s.starts_with("./") || s.starts_with("../") {
        Some(s)
    } else {
        None
    }
}

fn is_import_builtin_expr(ast: &Ast, src: &str, id: ExprId) -> bool {
    match ast.expr(id) {
        Expr::Ident(sp) => sp.slice(src) == "import",
        Expr::Select {
            target,
            path,
            default: None,
        } => {
            if let Expr::Ident(tsp) = ast.expr(target)
                && tsp.slice(src) == "builtins"
            {
                let segs = ast.attr_segments(path);
                segs.len() == 1
                    && attr_segment_static_name(ast, segs[0], src).as_deref() == Some("import")
            } else {
                false
            }
        }
        _ => false,
    }
}

/// If `expr_id` is `import ./rel.nix` (or `import ./rel.nix { ... }` / `builtins.import ./rel.nix`),
/// return the resolved canonical/normalized target file path.
fn resolve_import_target_in_expr(
    ast: &Ast,
    src: &str,
    expr_id: ExprId,
    importer_dir: &Path,
) -> Option<PathBuf> {
    let mut cur = expr_id;
    for _ in 0..5 {
        match ast.expr(cur) {
            Expr::Apply { func, arg } => {
                if is_import_builtin_expr(ast, src, func)
                    && let Some(rel) = static_relative_path_literal(ast, arg)
                {
                    let mut target = importer_dir.join(&rel);
                    if target.is_dir() {
                        target = target.join("default.nix");
                    }
                    return Some(canonical_or_normalized_path(&target));
                }
                cur = func;
            }
            _ => return None,
        }
    }
    None
}

enum CrossFileAttrRef {
    /// Direct attribute segment in `m.foo`, `(import ./lib.nix).foo`, or `m ? foo`.
    SelectIdent(Span),
    /// Attribute segment in `inherit (import ./lib.nix) foo;` or `inherit (m) foo;`.
    InheritFromAttr {
        attr_span: Span,
        binding_span: Span,
        binding_idx: usize,
        from_expr: ExprId,
    },
}

/// Find all references to attribute `attr_name` imported from `target_canonical` within a single
/// workspace `.nix` file (`other_ast`, `other_src`), respecting lexical shadowing via `ScopeAnalysis`.
fn find_cross_file_attr_refs_in_doc(
    other_ast: &Ast,
    other_src: &str,
    other_path: &Path,
    target_canonical: &Path,
    attr_name: &str,
) -> Vec<CrossFileAttrRef> {
    let Some(importer_dir) = other_path.parent() else {
        return Vec::new();
    };

    let scopes = analyze_scopes(other_ast, other_src);

    // 1. Identify lexical symbols bound to `import ./<target>` (transitively through simple aliases).
    let mut imported_syms: HashSet<usize> = HashSet::new();
    for (sym_id, sym) in scopes.symbols.iter().enumerate() {
        if let Some(rhs) = sym.rhs_expr
            && resolve_import_target_in_expr(other_ast, other_src, rhs, importer_dir).as_deref()
                == Some(target_canonical)
        {
            imported_syms.insert(sym_id);
        }
    }
    // Propagate through `let alias = m;` aliases (bounded fixed-point).
    for _ in 0..8 {
        let mut changed = false;
        for (sym_id, sym) in scopes.symbols.iter().enumerate() {
            if imported_syms.contains(&sym_id) {
                continue;
            }
            if let Some(rhs) = sym.rhs_expr
                && let Expr::Ident(rhs_sp) = other_ast.expr(rhs)
                && let Some(&target_sym) = scopes.ident_resolutions.get(&rhs_sp)
                && imported_syms.contains(&target_sym)
            {
                imported_syms.insert(sym_id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let expr_matches_target = |expr_id: ExprId| -> bool {
        if let Expr::Ident(sp) = other_ast.expr(expr_id)
            && let Some(&sym_id) = scopes.ident_resolutions.get(&sp)
            && imported_syms.contains(&sym_id)
        {
            return true;
        }
        resolve_import_target_in_expr(other_ast, other_src, expr_id, importer_dir).as_deref()
            == Some(target_canonical)
    };

    let mut refs = Vec::new();

    // 2. Scan `Expr::Select` and `Expr::HasAttr` on imported modules.
    for expr in &other_ast.exprs {
        match *expr {
            Expr::Select { target, path, .. } | Expr::HasAttr { target, path } => {
                if expr_matches_target(target)
                    && let Some(&AttrSegment::Ident(sp)) = other_ast.attr_segments(path).first()
                    && sp.slice(other_src) == attr_name
                {
                    refs.push(CrossFileAttrRef::SelectIdent(sp));
                }
            }
            _ => {}
        }
    }

    // 3. Scan `inherit (import ./<target>) foo;` and `inherit (m) foo;` bindings.
    for (binding_idx, b) in other_ast.bindings.iter().enumerate() {
        if let Binding::Inherit {
            from: Some(from_expr),
            attrs,
            span: binding_span,
        } = *b
            && expr_matches_target(from_expr)
        {
            for &seg in other_ast.attr_segments(attrs) {
                if let AttrSegment::Ident(attr_span) = seg
                    && attr_span.slice(other_src) == attr_name
                {
                    refs.push(CrossFileAttrRef::InheritFromAttr {
                        attr_span,
                        binding_span,
                        binding_idx,
                        from_expr,
                    });
                }
            }
        }
    }

    refs
}

/// Collect candidate workspace `.nix` files (bounded by `MAX_WORKSPACE_FILES`), overlaying open
/// editor buffers and excluding the current file itself.
fn collect_other_workspace_nix_docs(
    current_uri: &str,
    current_canonical: &Path,
    workspace_roots: &[PathBuf],
    open_docs: &HashMap<String, String>,
) -> Vec<(String, PathBuf, String)> {
    let mut docs_out: Vec<(String, PathBuf, String)> = Vec::new();
    let mut visited_paths: HashSet<PathBuf> = HashSet::new();
    visited_paths.insert(current_canonical.to_path_buf());

    let files = walk_workspace_nix_files(workspace_roots, MAX_WORKSPACE_FILES);
    for path in files {
        let canon = canonical_or_normalized_path(&path);
        if !visited_paths.insert(canon.clone()) {
            continue;
        }
        let uri = path_to_uri(&path);
        if uri == current_uri {
            continue;
        }
        let text = if let Some(buf) = open_docs.get(&uri) {
            buf.clone()
        } else {
            let Ok(meta) = std::fs::metadata(&path) else {
                continue;
            };
            if meta.len() > MAX_WORKSPACE_FILE_BYTES {
                continue;
            }
            let Ok(content) = std::fs::read_to_string(&path) else {
                continue;
            };
            content
        };
        docs_out.push((uri, canon, text));
    }

    for (uri, text) in open_docs {
        if uri == current_uri {
            continue;
        }
        if docs_out.len() >= MAX_WORKSPACE_FILES {
            break;
        }
        let Some(path) = uri_to_path(uri) else {
            continue;
        };
        let canon = canonical_or_normalized_path(&path);
        if !visited_paths.insert(canon.clone()) {
            continue;
        }
        docs_out.push((uri.clone(), canon, text.clone()));
    }

    docs_out.sort_by(|a, b| a.0.cmp(&b.0));
    docs_out
}

/// Determine if the cursor targets a top-level exported attribute key (either directly on a
/// non-rec/rec attrset key or via a `RecAttr` reference whose declaration is a top-level key).
fn resolve_top_level_exported_attr(
    ast: &Ast,
    src: &str,
    off: usize,
    scopes: &ScopeAnalysis,
    local_occ: Option<SymbolOccurrence>,
) -> Option<(String, Span)> {
    if let Some(found) = find_top_level_exported_attr_at(ast, src, off) {
        return Some(found);
    }
    if let Some(occ) = local_occ {
        let sym = &scopes.symbols[occ.symbol_id];
        if sym.kind == LocalBindingKind::RecAttr {
            let top_attrs = collect_top_level_exported_attrs(ast, src);
            for &o in &scopes.occurrences {
                if o.symbol_id == occ.symbol_id
                    && o.kind == OccurrenceKind::Decl
                    && top_attrs
                        .iter()
                        .any(|(n, sp)| n == &sym.name && *sp == o.span)
                {
                    return Some((sym.name.clone(), o.span));
                }
            }
        }
    }
    None
}

// --- Lexical & Cross-File References (`textDocument/references`) ---

#[cfg(test)]
fn compute_references(
    uri: &str,
    text: &str,
    line: usize,
    col: usize,
    include_declaration: bool,
) -> Vec<Json> {
    compute_references_in_workspace(
        uri,
        text,
        line,
        col,
        include_declaration,
        &[],
        &HashMap::new(),
    )
}

fn compute_references_in_workspace(
    uri: &str,
    text: &str,
    line: usize,
    col: usize,
    include_declaration: bool,
    workspace_roots: &[PathBuf],
    open_docs: &HashMap<String, String>,
) -> Vec<Json> {
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let off = line_col_to_offset(text, line, col);
    let scopes = analyze_scopes(&ast, text);
    let local_occ = scopes.find_occurrence_at(off);
    let exported_attr = resolve_top_level_exported_attr(&ast, text, off, &scopes, local_occ);

    let mut locations: Vec<Json> = Vec::new();
    let mut local_spans: Vec<Span> = Vec::new();

    if let Some(target_occ) = local_occ {
        let sym_id = target_occ.symbol_id;
        for occ in &scopes.occurrences {
            if occ.symbol_id == sym_id && (include_declaration || occ.kind != OccurrenceKind::Decl)
            {
                local_spans.push(occ.span);
            }
        }
    } else if let Some((_, decl_span)) = &exported_attr
        && include_declaration
    {
        local_spans.push(*decl_span);
    }

    local_spans.sort_by_key(|sp| (sp.start, sp.end));
    local_spans.dedup();
    for sp in local_spans {
        locations.push(json!({
            "uri": uri,
            "range": span_to_range_json(text, sp.start as usize, sp.end as usize)
        }));
    }

    // Cross-file scan when cursor is on a top-level exported attribute key.
    if let Some((attr_name, _)) = exported_attr
        && let Some(cur_path) = uri_to_path(uri)
    {
        let target_canonical = canonical_or_normalized_path(&cur_path);
        for (other_uri, other_path, other_text) in
            collect_other_workspace_nix_docs(uri, &target_canonical, workspace_roots, open_docs)
        {
            let Ok(other_ast) = parse(&other_text) else {
                continue;
            };
            let mut spans: Vec<Span> = find_cross_file_attr_refs_in_doc(
                &other_ast,
                &other_text,
                &other_path,
                &target_canonical,
                &attr_name,
            )
            .into_iter()
            .map(|r| match r {
                CrossFileAttrRef::SelectIdent(sp)
                | CrossFileAttrRef::InheritFromAttr { attr_span: sp, .. } => sp,
            })
            .collect();
            spans.sort_by_key(|sp| (sp.start, sp.end));
            spans.dedup();
            for sp in spans {
                locations.push(json!({
                    "uri": other_uri,
                    "range": span_to_range_json(&other_text, sp.start as usize, sp.end as usize)
                }));
            }
        }
    }

    locations
}

// --- Safe Single-File & Cross-File Rename (`textDocument/prepareRename` & `textDocument/rename`) ---

fn compute_prepare_rename(text: &str, line: usize, col: usize) -> Option<Json> {
    let ast = parse(text).ok()?;
    let off = line_col_to_offset(text, line, col);
    let scopes = analyze_scopes(&ast, text);
    if let Some(occ) = scopes.find_occurrence_at(off) {
        let sym = &scopes.symbols[occ.symbol_id];
        return Some(json!({
            "range": span_to_range_json(text, occ.span.start as usize, occ.span.end as usize),
            "placeholder": sym.name
        }));
    }
    if let Some((name, sp)) = find_top_level_exported_attr_at(&ast, text, off) {
        return Some(json!({
            "range": span_to_range_json(text, sp.start as usize, sp.end as usize),
            "placeholder": name
        }));
    }
    None
}

fn rewrite_inherit_binding(
    ast: &Ast,
    src: &str,
    binding_idx: usize,
    removed_attr_spans: &HashSet<Span>,
    expanded_binding: &str,
) -> String {
    let Binding::Inherit { from, attrs, .. } = ast.bindings[binding_idx] else {
        return expanded_binding.to_owned();
    };
    let remaining: Vec<&str> = ast
        .attr_segments(attrs)
        .iter()
        .filter(|seg| !removed_attr_spans.contains(&seg.span()))
        .map(|seg| seg.span().slice(src))
        .collect();
    if remaining.is_empty() {
        return expanded_binding.to_owned();
    }
    if let Some(from_id) = from {
        let from_src = ast.span(from_id).slice(src);
        format!(
            "inherit ({from_src}) {}; {expanded_binding}",
            remaining.join(" ")
        )
    } else {
        format!("inherit {}; {expanded_binding}", remaining.join(" "))
    }
}

#[cfg(test)]
fn compute_rename(
    uri: &str,
    text: &str,
    line: usize,
    col: usize,
    new_name: &str,
) -> Result<Option<Json>, String> {
    compute_rename_in_workspace(uri, text, line, col, new_name, &[], &HashMap::new())
}

fn compute_rename_in_workspace(
    uri: &str,
    text: &str,
    line: usize,
    col: usize,
    new_name: &str,
    workspace_roots: &[PathBuf],
    open_docs: &HashMap<String, String>,
) -> Result<Option<Json>, String> {
    if !is_bare_nix_attr_ident(new_name) {
        return Err(format!("invalid Nix identifier `{new_name}`"));
    }
    let Ok(ast) = parse(text) else {
        return Ok(None);
    };
    let off = line_col_to_offset(text, line, col);
    let scopes = analyze_scopes(&ast, text);
    let local_occ = scopes.find_occurrence_at(off);
    let exported_attr = resolve_top_level_exported_attr(&ast, text, off, &scopes, local_occ);

    let old_name = if let Some(occ) = local_occ {
        scopes.symbols[occ.symbol_id].name.clone()
    } else if let Some((ref name, _)) = exported_attr {
        name.clone()
    } else {
        return Ok(None);
    };

    if old_name == new_name {
        return Ok(Some(json!({ "changes": {} })));
    }

    let mut raw_edits: Vec<(usize, usize, String)> = Vec::new();
    let mut inherit_self_groups: HashMap<usize, (Span, HashSet<Span>)> = HashMap::new();
    let mut inherit_decl_handled = false;

    if let Some(target_occ) = local_occ {
        let sym_id = target_occ.symbol_id;
        let sym = &scopes.symbols[sym_id];

        for &occ in &scopes.occurrences {
            if occ.symbol_id != sym_id {
                continue;
            }
            match occ.kind {
                OccurrenceKind::IdentRef => {
                    raw_edits.push((
                        occ.span.start as usize,
                        occ.span.end as usize,
                        new_name.to_owned(),
                    ));
                }
                OccurrenceKind::InheritSelfRef {
                    binding_span,
                    binding_idx,
                } => {
                    inherit_self_groups
                        .entry(binding_idx)
                        .or_insert_with(|| (binding_span, HashSet::new()))
                        .1
                        .insert(occ.span);
                }
                OccurrenceKind::Decl => match sym.kind {
                    LocalBindingKind::LetInherit {
                        binding_span,
                        binding_idx,
                        from_expr,
                    }
                    | LocalBindingKind::RecInherit {
                        binding_span,
                        binding_idx,
                        from_expr,
                    } => {
                        if !inherit_decl_handled {
                            inherit_decl_handled = true;
                            let mut removed = HashSet::new();
                            removed.insert(occ.span);
                            let expanded = if let Some(from_id) = from_expr {
                                let from_raw = ast.span(from_id).slice(text);
                                let from_access = match ast.expr(from_id) {
                                    Expr::Ident(_) | Expr::Select { default: None, .. } => {
                                        from_raw.to_owned()
                                    }
                                    _ => format!("({from_raw})"),
                                };
                                let attr_seg = nix_format_attr_segment(&sym.name);
                                format!("{new_name} = {from_access}.{attr_seg};")
                            } else {
                                format!("{new_name} = {};", sym.name)
                            };
                            let replacement = rewrite_inherit_binding(
                                &ast,
                                text,
                                binding_idx,
                                &removed,
                                &expanded,
                            );
                            raw_edits.push((
                                binding_span.start as usize,
                                binding_span.end as usize,
                                replacement,
                            ));
                        }
                    }
                    _ => {
                        raw_edits.push((
                            occ.span.start as usize,
                            occ.span.end as usize,
                            new_name.to_owned(),
                        ));
                    }
                },
            }
        }

        for (binding_idx, (binding_span, removed_spans)) in inherit_self_groups {
            // Keep the exported attribute name identical (`old = newName;`) so attrset semantics stay 100% valid!
            let attr_key = nix_format_attr_segment(&sym.name);
            let expanded = format!("{attr_key} = {new_name};");
            let replacement =
                rewrite_inherit_binding(&ast, text, binding_idx, &removed_spans, &expanded);
            raw_edits.push((
                binding_span.start as usize,
                binding_span.end as usize,
                replacement,
            ));
        }
    } else if let Some((_, decl_span)) = &exported_attr {
        raw_edits.push((
            decl_span.start as usize,
            decl_span.end as usize,
            new_name.to_owned(),
        ));
    }

    raw_edits.sort_by_key(|(s, e, _)| (*s, *e));
    raw_edits.dedup();

    let text_edits: Vec<Json> = raw_edits
        .into_iter()
        .map(|(s, e, rep)| {
            json!({
                "range": span_to_range_json(text, s, e),
                "newText": rep
            })
        })
        .collect();

    let mut changes = serde_json::Map::new();
    changes.insert(uri.to_owned(), Json::Array(text_edits));

    // Cross-file rename edits when renaming a top-level exported attribute key.
    if let Some((attr_name, _)) = exported_attr
        && let Some(cur_path) = uri_to_path(uri)
    {
        let target_canonical = canonical_or_normalized_path(&cur_path);
        for (other_uri, other_path, other_text) in
            collect_other_workspace_nix_docs(uri, &target_canonical, workspace_roots, open_docs)
        {
            let Ok(other_ast) = parse(&other_text) else {
                continue;
            };
            let xrefs = find_cross_file_attr_refs_in_doc(
                &other_ast,
                &other_text,
                &other_path,
                &target_canonical,
                &attr_name,
            );
            if xrefs.is_empty() {
                continue;
            }
            let mut file_edits: Vec<(usize, usize, String)> = Vec::new();
            let mut inherit_groups: HashMap<usize, (Span, ExprId, HashSet<Span>)> = HashMap::new();

            for xref in xrefs {
                match xref {
                    CrossFileAttrRef::SelectIdent(sp) => {
                        file_edits.push((sp.start as usize, sp.end as usize, new_name.to_owned()));
                    }
                    CrossFileAttrRef::InheritFromAttr {
                        attr_span,
                        binding_span,
                        binding_idx,
                        from_expr,
                    } => {
                        inherit_groups
                            .entry(binding_idx)
                            .or_insert_with(|| (binding_span, from_expr, HashSet::new()))
                            .2
                            .insert(attr_span);
                    }
                }
            }

            for (binding_idx, (binding_span, from_expr, removed_spans)) in inherit_groups {
                let from_raw = other_ast.span(from_expr).slice(&other_text);
                let from_access = match other_ast.expr(from_expr) {
                    Expr::Ident(_) | Expr::Select { default: None, .. } => from_raw.to_owned(),
                    _ => format!("({from_raw})"),
                };
                let local_key = nix_format_attr_segment(&attr_name);
                let new_seg = nix_format_attr_segment(new_name);
                let expanded = format!("{local_key} = {from_access}.{new_seg};");
                let replacement = rewrite_inherit_binding(
                    &other_ast,
                    &other_text,
                    binding_idx,
                    &removed_spans,
                    &expanded,
                );
                file_edits.push((
                    binding_span.start as usize,
                    binding_span.end as usize,
                    replacement,
                ));
            }

            file_edits.sort_by_key(|(s, e, _)| (*s, *e));
            file_edits.dedup();

            if !file_edits.is_empty() {
                let edits_json: Vec<Json> = file_edits
                    .into_iter()
                    .map(|(s, e, rep)| {
                        json!({
                            "range": span_to_range_json(&other_text, s, e),
                            "newText": rep
                        })
                    })
                    .collect();
                changes.insert(other_uri, Json::Array(edits_json));
            }
        }
    }

    Ok(Some(json!({ "changes": changes })))
}

// --- Inlay Hints (`textDocument/inlayHint`) ---

fn infer_builtin_apply_type(ast: &Ast, src: &str, func: ExprId) -> Option<&'static str> {
    let mut cur = func;
    // Unwrap nested curried applications (`builtins.map f list` -> `builtins.map`).
    for _ in 0..4 {
        match ast.expr(cur) {
            Expr::Apply { func: inner, .. } => cur = inner,
            _ => break,
        }
    }
    let chain = extract_static_select_chain(ast, src, cur)?;
    let name = match chain.as_slice() {
        [single] => single.as_str(),
        [prefix, member] if prefix == "builtins" => member.as_str(),
        _ => return None,
    };
    match name {
        "toString"
        | "concatStringsSep"
        | "toJSON"
        | "toXML"
        | "readFile"
        | "replaceStrings"
        | "substring"
        | "baseNameOf"
        | "hashString"
        | "hashFile"
        | "placeholder"
        | "unsafeDiscardStringContext"
        | "unsafeDiscardOutputDependency"
        | "addDrvOutputDependencies"
        | "flakeRefToString" => Some("String"),
        "length" | "stringLength" | "floor" | "ceil" | "compareVersions" | "bitAnd" | "bitOr"
        | "bitXor" => Some("Int"),
        "isNull" | "isBool" | "isInt" | "isFloat" | "isString" | "isPath" | "isList"
        | "isAttrs" | "isFunction" | "hasAttr" | "elem" | "all" | "any" | "pathExists"
        | "hasContext" | "lessThan" => Some("Bool"),
        "attrNames" | "attrValues" | "map" | "concatMap" | "filter" | "concatLists" | "genList"
        | "sort" | "catAttrs" | "tail" | "splitVersion" | "genericClosure" => Some("List"),
        "mapAttrs" | "listToAttrs" | "removeAttrs" | "intersectAttrs" | "functionArgs"
        | "readDir" | "groupBy" | "zipAttrsWith" | "partition" | "tryEval" | "parseDrvName"
        | "getContext" | "parseFlakeRef" => Some("AttrSet"),
        _ => None,
    }
}

fn format_lambda_type_hint(
    ast: &Ast,
    src: &str,
    param: Param,
    body: ExprId,
    local_types: &HashMap<String, String>,
    depth: usize,
) -> String {
    let ret = infer_expr_type_hint(ast, src, body, local_types, depth + 1)
        .unwrap_or_else(|| "...".to_owned());
    match param {
        Param::Ident(sp) => format!("{} -> {ret}", sp.slice(src)),
        Param::Pattern {
            formals, ellipsis, ..
        } => {
            let fps = ast.formal_params(formals);
            let mut parts: Vec<String> = Vec::new();
            for fp in fps.iter().take(4) {
                let pname = fp.name.slice(src);
                if fp.default.is_some() {
                    parts.push(format!("{pname}?"));
                } else {
                    parts.push(pname.to_owned());
                }
            }
            if ellipsis || fps.len() > 4 {
                parts.push("...".to_owned());
            }
            format!("{{ {} }} -> {ret}", parts.join(", "))
        }
    }
}

fn infer_expr_type_hint(
    ast: &Ast,
    src: &str,
    expr_id: ExprId,
    local_types: &HashMap<String, String>,
    depth: usize,
) -> Option<String> {
    if depth > 8 {
        return None;
    }
    match ast.expr(expr_id) {
        Expr::Int(_) => Some("Int".to_owned()),
        Expr::Float(_) => Some("Float".to_owned()),
        Expr::String(_) | Expr::Uri(_) => Some("String".to_owned()),
        Expr::Path { .. } | Expr::SearchPath(_) => Some("Path".to_owned()),
        Expr::List(_) => Some("List".to_owned()),
        Expr::AttrSet { .. } => Some("AttrSet".to_owned()),
        Expr::Ident(sp) => match sp.slice(src) {
            "true" | "false" => Some("Bool".to_owned()),
            "null" => Some("Null".to_owned()),
            other => local_types.get(other).cloned(),
        },
        Expr::Lambda { param, body } => Some(format_lambda_type_hint(
            ast,
            src,
            param,
            body,
            local_types,
            depth,
        )),
        Expr::HasAttr { .. } => Some("Bool".to_owned()),
        Expr::Unary { op, operand } => match op {
            UnaryOp::Not => Some("Bool".to_owned()),
            UnaryOp::Neg => {
                match infer_expr_type_hint(ast, src, operand, local_types, depth + 1).as_deref() {
                    Some("Float") => Some("Float".to_owned()),
                    _ => Some("Int".to_owned()),
                }
            }
        },
        Expr::Binary { op, lhs, rhs } => match op {
            BinaryOp::Eq
            | BinaryOp::Neq
            | BinaryOp::Lt
            | BinaryOp::Le
            | BinaryOp::Gt
            | BinaryOp::Ge
            | BinaryOp::And
            | BinaryOp::Or
            | BinaryOp::Impl => Some("Bool".to_owned()),
            BinaryOp::Concat => Some("List".to_owned()),
            BinaryOp::Update => Some("AttrSet".to_owned()),
            BinaryOp::Add => {
                let lt = infer_expr_type_hint(ast, src, lhs, local_types, depth + 1);
                let rt = infer_expr_type_hint(ast, src, rhs, local_types, depth + 1);
                match (lt.as_deref(), rt.as_deref()) {
                    (Some("String"), _) | (_, Some("String")) => Some("String".to_owned()),
                    (Some("Path"), _) | (_, Some("Path")) => Some("Path".to_owned()),
                    (Some("Float"), _) | (_, Some("Float")) => Some("Float".to_owned()),
                    (Some("Int"), _) | (_, Some("Int")) => Some("Int".to_owned()),
                    _ => None,
                }
            }
            BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                let lt = infer_expr_type_hint(ast, src, lhs, local_types, depth + 1);
                let rt = infer_expr_type_hint(ast, src, rhs, local_types, depth + 1);
                match (lt.as_deref(), rt.as_deref()) {
                    (Some("Float"), _) | (_, Some("Float")) => Some("Float".to_owned()),
                    (Some("Int"), _) | (_, Some("Int")) => Some("Int".to_owned()),
                    _ => None,
                }
            }
        },
        Expr::If {
            then_branch,
            else_branch,
            ..
        } => {
            let t = infer_expr_type_hint(ast, src, then_branch, local_types, depth + 1);
            let e = infer_expr_type_hint(ast, src, else_branch, local_types, depth + 1);
            match (t, e) {
                (Some(a), Some(b)) if a == b => Some(a),
                (Some(a), None) | (None, Some(a)) => Some(a),
                _ => None,
            }
        }
        Expr::LetIn { body, .. } | Expr::With { body, .. } | Expr::Assert { body, .. } => {
            infer_expr_type_hint(ast, src, body, local_types, depth + 1)
        }
        Expr::Apply { func, .. } => infer_builtin_apply_type(ast, src, func).map(str::to_owned),
        Expr::Select { .. } | Expr::LazySource(_) => None,
    }
}

fn summarize_live_preview_for_inlay(preview: &str) -> Option<String> {
    let trimmed = preview.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with("derivation ") {
        return Some("Derivation".to_owned());
    }
    if let Some(rest) = trimmed.strip_prefix("attrset ") {
        return Some(format!("AttrSet {rest}"));
    }
    if let Some(rest) = trimmed.strip_prefix("list ") {
        return Some(format!("List {rest}"));
    }
    if let Some(rest) = trimmed
        .strip_prefix("function ({ ")
        .or_else(|| trimmed.strip_prefix("functor ({ "))
        && let Some((sig, _)) = rest.split_once(" })")
    {
        let parts: Vec<String> = sig
            .split(", ")
            .take(4)
            .map(|p| {
                if let Some(name) = p.strip_suffix(" ? ...") {
                    format!("{name}?")
                } else {
                    p.to_owned()
                }
            })
            .collect();
        let more = sig.split(", ").count() > 4;
        let suffix = if more { ", ..." } else { "" };
        return Some(format!("{{ {}{suffix} }} -> ...", parts.join(", ")));
    }
    if trimmed == "function" {
        return Some("Function".to_owned());
    }
    if trimmed.starts_with("int:") {
        return Some("Int".to_owned());
    }
    if trimmed.starts_with("float:") {
        return Some("Float".to_owned());
    }
    if trimmed.starts_with("bool:") {
        return Some("Bool".to_owned());
    }
    if trimmed.starts_with("string:") {
        return Some("String".to_owned());
    }
    if trimmed.starts_with("path:") {
        return Some("Path".to_owned());
    }
    if trimmed.starts_with("null:") {
        return Some("Null".to_owned());
    }
    None
}

fn compute_inlay_hints_with_preview_fn<F>(
    text: &str,
    req_start: usize,
    req_end: usize,
    preview_fn: &mut F,
) -> Vec<Json>
where
    F: FnMut(&[String]) -> Option<String>,
{
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let aliases = extract_local_aliases(text);
    let mut hints = Vec::new();
    let mut local_types: HashMap<String, String> = HashMap::new();

    for expr in &ast.exprs {
        let Expr::LetIn { bindings, .. } = *expr else {
            continue;
        };
        for b in ast.bindings(bindings) {
            let Binding::Attr { path, value, .. } = *b else {
                continue;
            };
            let segs = ast.attr_segments(path);
            if segs.len() != 1 {
                continue;
            }
            let AttrSegment::Ident(sp) = segs[0] else {
                continue;
            };
            let name = sp.slice(text).to_owned();
            let inferred = infer_expr_type_hint(&ast, text, value, &local_types, 0).or_else(|| {
                let chain = extract_static_select_chain(&ast, text, value)?;
                let resolved = resolve_alias_chain(&chain, &aliases);
                let live = preview_fn(&resolved)?;
                summarize_live_preview_for_inlay(&live)
            });

            if let Some(ty) = inferred {
                let rhs_sp = ast.span(value);
                local_types.insert(name.clone(), ty.clone());
                let pos_off = sp.end as usize;
                if pos_off >= req_start && pos_off <= req_end {
                    let (line, character) = offset_to_line_col(text, pos_off);
                    hints.push(json!({
                        "position": { "line": line, "character": character },
                        "label": format!(": {ty}"),
                        "kind": 1,
                        "paddingLeft": false,
                        "paddingRight": false,
                        "data": {
                            "kind": "letType",
                            "name": name,
                            "type": ty,
                            "rhsStart": rhs_sp.start,
                            "rhsEnd": rhs_sp.end
                        }
                    }));
                }
            }
        }
    }

    hints.sort_by_key(|h| {
        (
            h.pointer("/position/line")
                .and_then(Json::as_u64)
                .unwrap_or(0),
            h.pointer("/position/character")
                .and_then(Json::as_u64)
                .unwrap_or(0),
        )
    });
    hints
}

#[allow(clippy::too_many_arguments)]
fn compute_inlay_hints_for_doc_with_settings(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    runtime_settings: &extras::LspRuntimeSettings,
    open_docs: &HashMap<String, String>,
    text: &str,
    req_start: usize,
    req_end: usize,
) -> Vec<Json> {
    let file_path = uri_to_path(uri);
    let (file_cfg, config_dir) = load_lsp_config(file_path.as_deref(), workspace_roots);
    let lsp_config = extras::merge_lsp_config(file_cfg, runtime_settings);
    let flake_ref = discover_flake_ref(
        file_path.as_deref(),
        workspace_roots,
        &lsp_config,
        config_dir.as_deref(),
    );
    let top_params = extract_top_level_params(text);

    let mut preview_fn = |resolved: &[String]| -> Option<String> {
        let root_param = resolved.first()?;
        let root_expr = build_param_root_expr(
            root_param,
            &top_params,
            flake_ref.as_deref(),
            &lsp_config,
            file_path.as_deref(),
        )?;
        let target_expr = nix_select_path(&root_expr, &resolved[1..]);
        try_jixd_eval_preview_cached(cache, uri, &target_expr, JIXD_INLAY_TIMEOUT_MS)
    };

    let mut hints = compute_inlay_hints_with_preview_fn(text, req_start, req_end, &mut preview_fn);
    for h in &mut hints {
        if let Some(data) = h.get_mut("data").and_then(Json::as_object_mut) {
            data.insert("uri".to_owned(), Json::String(uri.to_owned()));
        }
    }
    hints.extend(extras::compute_flake_lock_inlay_hints(
        uri, text, req_start, req_end,
    ));
    hints.extend(indicators::compute_nested_with_inlay_hints(
        uri, text, req_start, req_end, open_docs,
    ));
    hints
}

// --- Semantic Highlighting (`textDocument/semanticTokens/full`) ---

const SEMANTIC_TOKEN_TYPES: &[&str] = &[
    "namespace", // 0
    "variable",  // 1
    "parameter", // 2
    "property",  // 3
    "function",  // 4
    "keyword",   // 5
    "string",    // 6
    "number",    // 7
    "operator",  // 8
    "macro",     // 9
];

const SEMANTIC_TOKEN_MODIFIERS: &[&str] = &[
    "declaration",    // bit 0
    "defaultLibrary", // bit 1
    "readonly",       // bit 2
];

const ST_NAMESPACE: u32 = 0;
const ST_VARIABLE: u32 = 1;
const ST_PARAMETER: u32 = 2;
const ST_PROPERTY: u32 = 3;
const ST_FUNCTION: u32 = 4;
const ST_KEYWORD: u32 = 5;
const ST_STRING: u32 = 6;
const ST_NUMBER: u32 = 7;
const ST_OPERATOR: u32 = 8;
const ST_MACRO: u32 = 9;

const SM_DECLARATION: u32 = 1 << 0;
const SM_DEFAULT_LIBRARY: u32 = 1 << 1;
const SM_READONLY: u32 = 1 << 2;

fn semantic_tokens_provider_json() -> Json {
    json!({
        "legend": {
            "tokenTypes": SEMANTIC_TOKEN_TYPES,
            "tokenModifiers": SEMANTIC_TOKEN_MODIFIERS
        },
        "full": true
    })
}

struct LineIndex {
    line_starts: Vec<usize>,
}

impl LineIndex {
    fn new(text: &str) -> Self {
        let mut line_starts = vec![0usize];
        for (idx, b) in text.bytes().enumerate() {
            if b == b'\n' {
                line_starts.push(idx + 1);
            }
        }
        Self { line_starts }
    }

    fn line_col_utf16(&self, text: &str, byte_offset: usize) -> (u32, u32) {
        let off = byte_offset.min(text.len());
        let line = match self.line_starts.binary_search(&off) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let line_start = self.line_starts[line];
        let col = text[line_start..off].encode_utf16().count();
        (line as u32, col as u32)
    }
}

#[derive(Clone, Copy, Debug)]
struct RawSemanticToken {
    start: usize,
    end: usize,
    token_type: u32,
    modifiers: u32,
    priority: u8,
}

fn is_dsl_namespace_root(name: &str) -> bool {
    matches!(
        name,
        "hex" | "pkgs" | "lib" | "config" | "inputs" | "self" | "options"
    )
}

struct SemanticTokenCollector<'a> {
    ast: &'a Ast,
    src: &'a str,
    scopes: &'a ScopeAnalysis,
    namespace_syms: HashSet<usize>,
    decl_sym_by_span: HashMap<Span, usize>,
    inherit_ref_by_span: HashMap<Span, usize>,
    tokens: Vec<RawSemanticToken>,
}

impl<'a> SemanticTokenCollector<'a> {
    fn new(ast: &'a Ast, src: &'a str, scopes: &'a ScopeAnalysis) -> Self {
        let mut decl_sym_by_span = HashMap::new();
        let mut inherit_ref_by_span = HashMap::new();
        for &occ in &scopes.occurrences {
            match occ.kind {
                OccurrenceKind::Decl => {
                    decl_sym_by_span.insert(occ.span, occ.symbol_id);
                }
                OccurrenceKind::InheritSelfRef { .. } => {
                    inherit_ref_by_span.insert(occ.span, occ.symbol_id);
                }
                OccurrenceKind::IdentRef => {}
            }
        }

        // Identify top-level flake/DSL namespace parameters (`hex`, `pkgs`, `lib`, `config`, etc.).
        let mut namespace_syms = HashSet::new();
        let mut cur = ast.root;
        for _ in 0..4 {
            match ast.expr(cur) {
                Expr::Lambda { param, .. } => {
                    match param {
                        Param::Ident(sp) => {
                            if is_dsl_namespace_root(sp.slice(src))
                                && let Some(&sym_id) = decl_sym_by_span.get(&sp)
                            {
                                namespace_syms.insert(sym_id);
                            }
                        }
                        Param::Pattern { bind, formals, .. } => {
                            for fp in ast.formal_params(formals) {
                                if is_dsl_namespace_root(fp.name.slice(src))
                                    && let Some(&sym_id) = decl_sym_by_span.get(&fp.name)
                                {
                                    namespace_syms.insert(sym_id);
                                }
                            }
                            if let Some(b_sp) = bind
                                && is_dsl_namespace_root(b_sp.slice(src))
                                && let Some(&sym_id) = decl_sym_by_span.get(&b_sp)
                            {
                                namespace_syms.insert(sym_id);
                            }
                        }
                    }
                    break;
                }
                Expr::LetIn { body, .. } | Expr::With { body, .. } | Expr::Assert { body, .. } => {
                    cur = body;
                }
                _ => break,
            }
        }

        Self {
            ast,
            src,
            scopes,
            namespace_syms,
            decl_sym_by_span,
            inherit_ref_by_span,
            tokens: Vec::new(),
        }
    }

    fn push_span(&mut self, span: Span, token_type: u32, modifiers: u32) {
        let s = span.start as usize;
        let e = (span.end as usize).min(self.src.len());
        if s < e {
            self.tokens.push(RawSemanticToken {
                start: s,
                end: e,
                token_type,
                modifiers,
                priority: 0,
            });
        }
    }

    fn classify_symbol(&self, sym_id: usize) -> (u32, u32) {
        if self.namespace_syms.contains(&sym_id) {
            return (ST_NAMESPACE, 0);
        }
        let sym = &self.scopes.symbols[sym_id];
        match sym.kind {
            LocalBindingKind::LambdaIdent
            | LocalBindingKind::LambdaFormal
            | LocalBindingKind::LambdaBind => (ST_PARAMETER, 0),
            LocalBindingKind::LetAttr | LocalBindingKind::RecAttr => {
                if sym
                    .rhs_expr
                    .is_some_and(|rhs| matches!(self.ast.expr(rhs), Expr::Lambda { .. }))
                {
                    (ST_FUNCTION, 0)
                } else {
                    (ST_VARIABLE, 0)
                }
            }
            LocalBindingKind::LetInherit { from_expr, .. }
            | LocalBindingKind::RecInherit { from_expr, .. } => {
                if let Some(from_id) = from_expr
                    && let Expr::Ident(fsp) = self.ast.expr(from_id)
                    && fsp.slice(self.src) == "builtins"
                    && let Some(doc) = lookup_builtin_doc(&sym.name)
                {
                    return if doc.is_constant {
                        (ST_VARIABLE, SM_DEFAULT_LIBRARY | SM_READONLY)
                    } else {
                        (ST_FUNCTION, SM_DEFAULT_LIBRARY)
                    };
                }
                (ST_VARIABLE, 0)
            }
        }
    }

    fn classify_free_ident(&self, name: &str, with_depth: usize) -> (u32, u32) {
        if name == "builtins" {
            return (ST_NAMESPACE, SM_DEFAULT_LIBRARY);
        }
        if matches!(name, "true" | "false" | "null") {
            return (ST_KEYWORD, SM_READONLY);
        }
        if let Some(doc) = lookup_builtin_doc(name)
            && doc.top_level
        {
            return if doc.is_constant {
                (ST_VARIABLE, SM_DEFAULT_LIBRARY | SM_READONLY)
            } else {
                (ST_FUNCTION, SM_DEFAULT_LIBRARY)
            };
        }
        if with_depth > 0 {
            return (ST_MACRO, 0);
        }
        if is_dsl_namespace_root(name) {
            return (ST_NAMESPACE, 0);
        }
        (ST_VARIABLE, 0)
    }

    fn visit_string_or_path(
        &mut self,
        full_span: Span,
        parts: jix_syntax::Range,
        with_depth: usize,
    ) {
        let pslice = self.ast.string_parts(parts);
        let interps: Vec<ExprId> = pslice
            .iter()
            .filter_map(|p| match *p {
                StringPart::Interp(e) => Some(e),
                StringPart::Literal(_) => None,
            })
            .collect();

        let bytes = self.src.as_bytes();
        let full_start = full_span.start as usize;
        let full_end = (full_span.end as usize).min(bytes.len());

        // Never paint `ST_STRING` semantic tokens over the literal body of Nix `'' ... ''`
        // indented strings: editors (Zed tree-sitter `injections.scm`, Neovim, VS Code TextMate)
        // inject bash/python/yaml/json/etc. sub-syntax highlighting inside `'' ... ''`, and LSP
        // semantic tokens take higher priority and would clobber those injections!
        // Still traverse every `${ ... }` interpolation so embedded Nix expressions get full
        // semantic highlighting.
        let is_indented = bytes.get(full_start..full_start + 2) == Some(b"''");
        if is_indented {
            for e in interps {
                self.visit_expr(e, with_depth);
            }
            return;
        }

        if interps.is_empty() {
            self.push_span(full_span, ST_STRING, 0);
            return;
        }

        let mut cursor = full_start;

        for e in interps {
            let esp = self.ast.span(e);
            let e_start = esp.start as usize;
            let e_end = (esp.end as usize).min(full_end);

            // Walk backward from `e_start` over whitespace to locate `${`.
            let mut open_pos = e_start;
            while open_pos > cursor && bytes[open_pos - 1].is_ascii_whitespace() {
                open_pos -= 1;
            }
            if open_pos >= 2 && bytes[open_pos - 2] == b'$' && bytes[open_pos - 1] == b'{' {
                open_pos -= 2;
            }
            if cursor < open_pos {
                self.push_span(Span::new(cursor as u32, open_pos as u32), ST_STRING, 0);
            }

            self.visit_expr(e, with_depth);

            // Walk forward from `e_end` over whitespace to locate closing `}`.
            let mut close_pos = e_end;
            while close_pos < full_end && bytes[close_pos].is_ascii_whitespace() {
                close_pos += 1;
            }
            if close_pos < full_end && bytes[close_pos] == b'}' {
                close_pos += 1;
            }
            cursor = close_pos.max(cursor);
        }

        if cursor < full_end {
            self.push_span(Span::new(cursor as u32, full_end as u32), ST_STRING, 0);
        }
    }

    fn visit_attr_segments(
        &mut self,
        path: jix_syntax::Range,
        is_builtins_target: bool,
        is_decl: bool,
        with_depth: usize,
    ) {
        let segs = self.ast.attr_segments(path);
        for (idx, seg) in segs.iter().enumerate() {
            match *seg {
                AttrSegment::Ident(sp) => {
                    if idx == 0 && is_builtins_target {
                        let name = sp.slice(self.src);
                        if let Some(doc) = lookup_builtin_doc(name) {
                            let (tt, mods) = if doc.is_constant {
                                (ST_VARIABLE, SM_DEFAULT_LIBRARY | SM_READONLY)
                            } else {
                                (ST_FUNCTION, SM_DEFAULT_LIBRARY)
                            };
                            self.push_span(sp, tt, mods);
                            continue;
                        }
                    }
                    let mods = if is_decl { SM_DECLARATION } else { 0 };
                    self.push_span(sp, ST_PROPERTY, mods);
                }
                AttrSegment::String { parts, span } => {
                    self.visit_string_or_path(span, parts, with_depth);
                }
                AttrSegment::Dynamic { expr, .. } => {
                    self.visit_expr(expr, with_depth);
                }
            }
        }
    }

    fn visit_bindings(
        &mut self,
        bindings: jix_syntax::Range,
        is_recursive: bool,
        with_depth: usize,
    ) {
        for b in self.ast.bindings(bindings) {
            match *b {
                Binding::Attr { path, value, .. } => {
                    let segs = self.ast.attr_segments(path);
                    if is_recursive && let Some(&AttrSegment::Ident(first_sp)) = segs.first() {
                        if let Some(&sym_id) = self.decl_sym_by_span.get(&first_sp) {
                            let (tt, mods) = self.classify_symbol(sym_id);
                            self.push_span(first_sp, tt, mods | SM_DECLARATION);
                        } else {
                            self.push_span(first_sp, ST_VARIABLE, SM_DECLARATION);
                        }
                        for seg in segs.iter().skip(1) {
                            match *seg {
                                AttrSegment::Ident(sp) => {
                                    self.push_span(sp, ST_PROPERTY, SM_DECLARATION);
                                }
                                AttrSegment::String { parts, span } => {
                                    self.visit_string_or_path(span, parts, with_depth);
                                }
                                AttrSegment::Dynamic { expr, .. } => {
                                    self.visit_expr(expr, with_depth);
                                }
                            }
                        }
                    } else {
                        self.visit_attr_segments(path, false, true, with_depth);
                    }
                    self.visit_expr(value, with_depth);
                }
                Binding::Inherit { from, attrs, .. } => {
                    let from_is_builtins = from.is_some_and(|f| {
                        matches!(self.ast.expr(f), Expr::Ident(sp) if sp.slice(self.src) == "builtins")
                    });
                    if let Some(from_id) = from {
                        self.visit_expr(from_id, with_depth);
                    }
                    for seg in self.ast.attr_segments(attrs) {
                        match *seg {
                            AttrSegment::Ident(sp) => {
                                if is_recursive {
                                    if let Some(&sym_id) = self.decl_sym_by_span.get(&sp) {
                                        let (tt, mods) = self.classify_symbol(sym_id);
                                        self.push_span(sp, tt, mods | SM_DECLARATION);
                                    } else {
                                        self.push_span(sp, ST_VARIABLE, SM_DECLARATION);
                                    }
                                } else if from.is_none() {
                                    if let Some(&sym_id) = self.inherit_ref_by_span.get(&sp) {
                                        let (tt, mods) = self.classify_symbol(sym_id);
                                        self.push_span(sp, tt, mods);
                                    } else {
                                        let (tt, mods) = self
                                            .classify_free_ident(sp.slice(self.src), with_depth);
                                        self.push_span(sp, tt, mods);
                                    }
                                } else if from_is_builtins
                                    && let Some(doc) = lookup_builtin_doc(sp.slice(self.src))
                                {
                                    let (tt, mods) = if doc.is_constant {
                                        (ST_VARIABLE, SM_DEFAULT_LIBRARY | SM_READONLY)
                                    } else {
                                        (ST_FUNCTION, SM_DEFAULT_LIBRARY)
                                    };
                                    self.push_span(sp, tt, mods);
                                } else {
                                    self.push_span(sp, ST_PROPERTY, 0);
                                }
                            }
                            AttrSegment::String { parts, span } => {
                                self.visit_string_or_path(span, parts, with_depth);
                            }
                            AttrSegment::Dynamic { expr, .. } => {
                                self.visit_expr(expr, with_depth);
                            }
                        }
                    }
                }
            }
        }
    }

    fn visit_expr(&mut self, id: ExprId, with_depth: usize) {
        let span = self.ast.span(id);
        match self.ast.expr(id) {
            Expr::Int(_) | Expr::Float(_) => {
                self.push_span(span, ST_NUMBER, 0);
            }
            Expr::SearchPath(_) | Expr::Uri(_) => {
                self.push_span(span, ST_STRING, 0);
            }
            Expr::String(parts) | Expr::Path { parts, .. } => {
                self.visit_string_or_path(span, parts, with_depth);
            }
            Expr::Ident(sp) => {
                if let Some(&sym_id) = self.scopes.ident_resolutions.get(&sp) {
                    let (tt, mods) = self.classify_symbol(sym_id);
                    self.push_span(sp, tt, mods);
                } else {
                    let (tt, mods) = self.classify_free_ident(sp.slice(self.src), with_depth);
                    self.push_span(sp, tt, mods);
                }
            }
            Expr::List(items) => {
                for &e in self.ast.expr_list(items) {
                    self.visit_expr(e, with_depth);
                }
            }
            Expr::Unary { operand, .. } => {
                self.visit_expr(operand, with_depth);
            }
            Expr::Binary { lhs, rhs, .. } => {
                self.visit_expr(lhs, with_depth);
                self.visit_expr(rhs, with_depth);
            }
            Expr::If {
                cond,
                then_branch,
                else_branch,
            } => {
                self.visit_expr(cond, with_depth);
                self.visit_expr(then_branch, with_depth);
                self.visit_expr(else_branch, with_depth);
            }
            Expr::Assert { cond, body } => {
                self.visit_expr(cond, with_depth);
                self.visit_expr(body, with_depth);
            }
            Expr::With { env, body } => {
                self.visit_expr(env, with_depth);
                self.visit_expr(body, with_depth + 1);
            }
            Expr::Select {
                target,
                path,
                default,
            } => {
                let target_is_builtins = matches!(
                    self.ast.expr(target),
                    Expr::Ident(sp) if sp.slice(self.src) == "builtins"
                );
                self.visit_expr(target, with_depth);
                self.visit_attr_segments(path, target_is_builtins, false, with_depth);
                if let Some(d) = default {
                    self.visit_expr(d, with_depth);
                }
            }
            Expr::HasAttr { target, path } => {
                self.visit_expr(target, with_depth);
                self.visit_attr_segments(path, false, false, with_depth);
            }
            Expr::Apply { func, arg } => {
                self.visit_expr(func, with_depth);
                self.visit_expr(arg, with_depth);
            }
            Expr::Lambda { param, body } => {
                match param {
                    Param::Ident(sp) => {
                        let (tt, mods) = self
                            .decl_sym_by_span
                            .get(&sp)
                            .map(|&sid| self.classify_symbol(sid))
                            .unwrap_or((ST_PARAMETER, 0));
                        self.push_span(sp, tt, mods | SM_DECLARATION);
                    }
                    Param::Pattern { bind, formals, .. } => {
                        for fp in self.ast.formal_params(formals) {
                            let (tt, mods) = self
                                .decl_sym_by_span
                                .get(&fp.name)
                                .map(|&sid| self.classify_symbol(sid))
                                .unwrap_or((ST_PARAMETER, 0));
                            self.push_span(fp.name, tt, mods | SM_DECLARATION);
                            if let Some(def) = fp.default {
                                self.visit_expr(def, with_depth);
                            }
                        }
                        if let Some(b_sp) = bind {
                            let (tt, mods) = self
                                .decl_sym_by_span
                                .get(&b_sp)
                                .map(|&sid| self.classify_symbol(sid))
                                .unwrap_or((ST_PARAMETER, 0));
                            self.push_span(b_sp, tt, mods | SM_DECLARATION);
                        }
                    }
                }
                self.visit_expr(body, with_depth);
            }
            Expr::LetIn { bindings, body } => {
                self.visit_bindings(bindings, true, with_depth);
                self.visit_expr(body, with_depth);
            }
            Expr::AttrSet {
                is_rec,
                is_legacy_let,
                bindings,
            } => {
                self.visit_bindings(bindings, is_rec || is_legacy_let, with_depth);
            }
            Expr::LazySource(_) => {}
        }
    }
}

/// Scan Nix keywords and operators (respecting comments, strings, interpolations, and paths)
/// at lower priority (`1`) so AST-classified tokens (`0`, e.g. attrset key `or` or path `/`) win.
fn collect_lex_keywords_and_operators(src: &str, out: &mut Vec<RawSemanticToken>) {
    let bytes = src.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut modes = vec![LexMode::Code { brace_depth: 0 }];

    while i < len {
        match *modes.last().unwrap_or(&LexMode::Code { brace_depth: 0 }) {
            LexMode::DoubleString => {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(len);
                } else if bytes[i] == b'$' && i + 1 < len && bytes[i + 1] == b'{' {
                    modes.push(LexMode::Code { brace_depth: 0 });
                    i += 2;
                } else if bytes[i] == b'"' {
                    modes.pop();
                    i += 1;
                } else {
                    i += 1;
                }
            }
            LexMode::IndentedString => {
                if bytes[i] == b'\'' && i + 1 < len && bytes[i + 1] == b'\'' {
                    if i + 2 < len && matches!(bytes[i + 2], b'\'' | b'$') {
                        i += 3;
                    } else if i + 2 < len && bytes[i + 2] == b'\\' {
                        i = (i + 4).min(len);
                    } else {
                        modes.pop();
                        i += 2;
                    }
                } else if bytes[i] == b'$' && i + 1 < len && bytes[i + 1] == b'{' {
                    modes.push(LexMode::Code { brace_depth: 0 });
                    i += 2;
                } else {
                    i += 1;
                }
            }
            LexMode::Code { brace_depth } => {
                let b = bytes[i];
                if b.is_ascii_whitespace() {
                    i += 1;
                    continue;
                }
                if b == b'#' {
                    while i < len && bytes[i] != b'\n' {
                        i += 1;
                    }
                    continue;
                }
                if b == b'/' && i + 1 < len && bytes[i + 1] == b'*' {
                    i += 2;
                    while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                        i += 1;
                    }
                    i = (i + 2).min(len);
                    continue;
                }
                if b == b'"' {
                    modes.push(LexMode::DoubleString);
                    i += 1;
                    continue;
                }
                if b == b'\'' && i + 1 < len && bytes[i + 1] == b'\'' {
                    modes.push(LexMode::IndentedString);
                    i += 2;
                    continue;
                }
                if b == b'{' {
                    if let Some(LexMode::Code { brace_depth: d }) = modes.last_mut() {
                        *d += 1;
                    }
                    i += 1;
                    continue;
                }
                if b == b'}' {
                    if brace_depth == 0 && modes.len() > 1 {
                        modes.pop();
                    } else if let Some(LexMode::Code { brace_depth: d }) = modes.last_mut() {
                        *d = d.saturating_sub(1);
                    }
                    i += 1;
                    continue;
                }
                // Identifiers & keywords
                if is_nix_ident_start(b) {
                    let start = i;
                    i += 1;
                    while i < len && is_nix_ident_cont(bytes[i]) {
                        i += 1;
                    }
                    let word = &src[start..i];
                    if NIX_KEYWORDS.contains(&word) {
                        out.push(RawSemanticToken {
                            start,
                            end: i,
                            token_type: ST_KEYWORD,
                            modifiers: 0,
                            priority: 1,
                        });
                    }
                    continue;
                }
                // Two-character operators (`//`, `++`, `==`, `!=`, `<=`, `>=`, `&&`, `||`, `->`)
                if i + 1 < len {
                    let two = &bytes[i..i + 2];
                    if matches!(
                        two,
                        b"//" | b"++" | b"==" | b"!=" | b"<=" | b">=" | b"&&" | b"||" | b"->"
                    ) {
                        out.push(RawSemanticToken {
                            start: i,
                            end: i + 2,
                            token_type: ST_OPERATOR,
                            modifiers: 0,
                            priority: 1,
                        });
                        i += 2;
                        continue;
                    }
                }
                // Single-character operators
                if matches!(b, b'+' | b'-' | b'*' | b'/' | b'<' | b'>' | b'!' | b'?') {
                    out.push(RawSemanticToken {
                        start: i,
                        end: i + 1,
                        token_type: ST_OPERATOR,
                        modifiers: 0,
                        priority: 1,
                    });
                }
                i += 1;
            }
        }
    }
}

/// Compute delta-encoded LSP semantic tokens (`[deltaLine, deltaStart, length, tokenType, tokenModifiers]`)
/// for a Nix source document.
fn compute_semantic_tokens_full(text: &str) -> Vec<u32> {
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let scopes = analyze_scopes(&ast, text);
    let mut collector = SemanticTokenCollector::new(&ast, text, &scopes);
    collector.visit_expr(ast.root, 0);
    let mut raw = collector.tokens;
    collect_lex_keywords_and_operators(text, &mut raw);

    // Sort by `(start, priority, end)` so AST tokens (`priority == 0`) always beat lexical fallbacks.
    raw.sort_by_key(|t| (t.start, t.priority, t.end));

    // Eliminate overlaps cleanly (keeping the earlier / higher-priority span).
    let mut non_overlapping: Vec<RawSemanticToken> = Vec::with_capacity(raw.len());
    let mut last_end = 0usize;
    for tok in raw {
        if tok.start >= tok.end || tok.start < last_end {
            continue;
        }
        last_end = tok.end;
        non_overlapping.push(tok);
    }

    // Split any multiline token into single-line UTF-16 tokens and delta-encode per LSP spec.
    let line_index = LineIndex::new(text);
    let mut data: Vec<u32> = Vec::with_capacity(non_overlapping.len() * 5);
    let mut prev_line = 0u32;
    let mut prev_col = 0u32;

    for tok in non_overlapping {
        let mut seg_start = tok.start;
        while seg_start < tok.end {
            let slice = &text[seg_start..tok.end];
            let nl_rel = slice.find('\n');
            let seg_end = match nl_rel {
                Some(rel) => seg_start + rel,
                None => tok.end,
            };
            let trimmed_end = if seg_end > seg_start && text.as_bytes()[seg_end - 1] == b'\r' {
                seg_end - 1
            } else {
                seg_end
            };
            if trimmed_end > seg_start {
                let len_utf16 = text[seg_start..trimmed_end].encode_utf16().count() as u32;
                if len_utf16 > 0 {
                    let (line, col) = line_index.line_col_utf16(text, seg_start);
                    let delta_line = line - prev_line;
                    let delta_start = if delta_line == 0 { col - prev_col } else { col };
                    data.push(delta_line);
                    data.push(delta_start);
                    data.push(len_utf16);
                    data.push(tok.token_type);
                    data.push(tok.modifiers);
                    prev_line = line;
                    prev_col = col;
                }
            }
            seg_start = match nl_rel {
                Some(rel) => seg_start + rel + 1,
                None => tok.end,
            };
        }
    }

    data
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dotted_expr_extracts_prefix_up_to_cursor() {
        let src = "pkgs.hello.meta.description";
        assert_eq!(dotted_expr_at(src, 0), Some("pkgs"));
        assert_eq!(dotted_expr_at(src, 6), Some("pkgs.hello"));
        assert_eq!(dotted_expr_at(src, 12), Some("pkgs.hello.meta"));
    }

    #[test]
    fn static_hover_works_without_daemon() {
        let src = "let greeting = \"hi\"; in greeting";
        let hover = compute_hover("file:///tmp/test.nix", src, 0, 26).unwrap();
        let val = hover
            .pointer("/contents/value")
            .and_then(Json::as_str)
            .unwrap();
        assert!(val.contains("`greeting` — defined at line 1"), "got: {val}");
    }

    #[test]
    fn live_preview_expr_parses_cleanly() {
        let expr = build_live_preview_expr("1 + 2");
        assert!(parse(&expr).is_ok(), "preview expr failed to parse: {expr}");
    }

    #[test]
    fn builtin_docs_table_is_comprehensive_and_unique() {
        assert!(
            BUILTIN_DOCS.len() >= 100,
            "expected 100+ documented Nix builtins, found {}",
            BUILTIN_DOCS.len()
        );
        let mut seen = HashSet::new();
        for doc in BUILTIN_DOCS {
            assert!(
                seen.insert(doc.name),
                "duplicate builtin doc entry: {}",
                doc.name
            );
            assert!(
                !doc.signature.is_empty(),
                "empty signature for {}",
                doc.name
            );
            assert!(
                !doc.description.is_empty(),
                "empty description for {}",
                doc.name
            );
            assert!(!doc.example.is_empty(), "empty example for {}", doc.name);
        }
        // Verify key builtins from both `builtins.*` and top-level scope exist
        for required in [
            "map",
            "foldl'",
            "attrNames",
            "filter",
            "fetchTarball",
            "getFlake",
            "derivation",
            "tryEval",
            "toJSON",
            "fromJSON",
            "fromTOML",
            "readDir",
            "readFile",
            "pathExists",
            "hashFile",
            "hashString",
            "concatStringsSep",
            "genList",
            "listToAttrs",
            "groupBy",
            "zipAttrsWith",
            "split",
            "match",
            "replaceStrings",
            "substring",
            "stringLength",
            "seq",
            "deepSeq",
            "trace",
            "throw",
            "abort",
            "isAttrs",
            "isList",
            "isFunction",
            "isString",
            "isInt",
            "isFloat",
            "isBool",
            "isNull",
            "isPath",
            "typeOf",
            "head",
            "tail",
            "elem",
            "elemAt",
            "length",
            "concatLists",
            "sort",
            "partition",
            "all",
            "any",
            "catAttrs",
            "intersectAttrs",
            "removeAttrs",
            "hasAttr",
            "getAttr",
            "mapAttrs",
            "functionArgs",
            "path",
            "toFile",
            "toPath",
            "baseNameOf",
            "dirOf",
            "placeholder",
            "storePath",
            "currentSystem",
            "currentTime",
            "nixVersion",
            "import",
            "toString",
            "fetchGit",
            "fetchurl",
        ] {
            assert!(
                lookup_builtin_doc(required).is_some(),
                "missing builtin doc for `{required}`"
            );
        }
    }

    #[test]
    fn builtin_hover_and_completions_include_signatures_and_examples() {
        // Hover on `builtins.foldl'`
        let src = "builtins.foldl' (a: b: a + b) 0 [ 1 2 ]";
        let hover = compute_hover("file:///tmp/test.nix", src, 0, 12).unwrap();
        let md = hover
            .pointer("/contents/value")
            .and_then(Json::as_str)
            .unwrap();
        assert!(md.contains("builtins.foldl'"), "got: {md}");
        assert!(md.contains("(b -> a -> b)"), "missing type signature: {md}");
        assert!(md.contains("Example:"), "missing example: {md}");

        // Hover on top-level builtin `import` and `fetchurl`
        let hover_import = compute_hover("file:///tmp/test.nix", "import ./foo.nix", 0, 2).unwrap();
        let md_import = hover_import
            .pointer("/contents/value")
            .and_then(Json::as_str)
            .unwrap();
        assert!(md_import.contains("**`import`**"), "got: {md_import}");

        let hover_fetchurl =
            compute_hover("file:///tmp/test.nix", "fetchurl { url = \"x\"; }", 0, 3).unwrap();
        let md_fetchurl = hover_fetchurl
            .pointer("/contents/value")
            .and_then(Json::as_str)
            .unwrap();
        assert!(md_fetchurl.contains("fetchurl"), "got: {md_fetchurl}");

        // Completions after `builtins.`
        let items = build_completions_at(Some("builtins."), Some(0), Some(9));
        let map_item = items
            .iter()
            .find(|it| it.get("label").and_then(Json::as_str) == Some("mapAttrs"))
            .expect("expected mapAttrs in builtins. completions");
        assert!(
            map_item
                .get("detail")
                .and_then(Json::as_str)
                .unwrap()
                .contains("AttrSet -> AttrSet")
        );
        assert!(
            items
                .iter()
                .any(|it| it.get("label").and_then(Json::as_str) == Some("jix")),
            "expected `jix` attrset in builtins. completions"
        );

        // Hover & completions on `builtins.jix.*` native extensions
        let jix_hover = compute_hover(
            "file:///tmp/test.nix",
            "builtins.jix.fromYAMLDocs \"a: 1\\n---\\nb: 2\"",
            0,
            16,
        )
        .expect("expected hover on builtins.jix.fromYAMLDocs");
        let jix_md = jix_hover
            .pointer("/contents/value")
            .and_then(Json::as_str)
            .unwrap();
        assert!(
            jix_md.contains("builtins.jix.fromYAMLDocs"),
            "got: {jix_md}"
        );
        assert!(jix_md.contains("Upstream Nix fallback"), "got: {jix_md}");

        let jix_items = build_completions_at(Some("builtins.jix."), Some(0), Some(13));
        assert!(
            jix_items.len() >= 20,
            "expected all builtins.jix.* extensions, got {}",
            jix_items.len()
        );
        assert!(
            jix_items
                .iter()
                .any(|it| it.get("label").and_then(Json::as_str) == Some("toYAML"))
        );
        assert!(
            jix_items
                .iter()
                .any(|it| it.get("label").and_then(Json::as_str) == Some("fromTOML"))
        );
        assert!(
            map_item
                .pointer("/documentation/value")
                .and_then(Json::as_str)
                .unwrap()
                .contains("builtins.mapAttrs")
        );
    }

    #[test]
    fn flake_input_go_to_definition_jumps_between_module_flake_nix_and_lock() {
        let dir = std::env::temp_dir().join(format!("jix-lsp-flake-def-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("modules");
        std::fs::create_dir_all(&sub).unwrap();

        let flake_nix_src = r#"{
  description = "demo";
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };
  inputs.crane.url = "github:ipetkov/crane";
  outputs = { self, nixpkgs, flake-utils, crane }: {
    default = nixpkgs;
  };
}
"#;
        let flake_lock_src = r#"{
  "nodes": {
    "crane": {
      "locked": { "owner": "ipetkov", "repo": "crane", "type": "github" }
    },
    "flake-utils": {
      "locked": { "owner": "numtide", "repo": "flake-utils", "type": "github" }
    },
    "nixpkgs_2": {
      "locked": { "owner": "NixOS", "repo": "nixpkgs", "type": "github" }
    },
    "root": {
      "inputs": {
        "crane": "crane",
        "flake-utils": "flake-utils",
        "nixpkgs": "nixpkgs_2"
      }
    }
  },
  "root": "root",
  "version": 7
}
"#;
        let module_src = "{ inputs, ... }:\ninputs.crane.lib\n";

        let flake_nix_path = dir.join("flake.nix");
        let flake_lock_path = dir.join("flake.lock");
        let module_path = sub.join("app.nix");
        std::fs::write(&flake_nix_path, flake_nix_src).unwrap();
        std::fs::write(&flake_lock_path, flake_lock_src).unwrap();
        std::fs::write(&module_path, module_src).unwrap();

        let flake_uri = path_to_uri(&flake_nix_path);
        let lock_uri = path_to_uri(&flake_lock_path);
        let module_uri = path_to_uri(&module_path);

        // 1. From subdirectory module `inputs.crane` -> jumps upward to `inputs.crane` in `flake.nix`
        let loc_from_mod = compute_definition(&module_uri, module_src, 1, 9).unwrap();
        assert_eq!(
            loc_from_mod.get("uri").and_then(Json::as_str),
            Some(flake_uri.as_str())
        );
        assert_eq!(
            loc_from_mod
                .pointer("/range/start/line")
                .and_then(Json::as_u64),
            Some(6),
            "expected line 6 (0-indexed) for `inputs.crane.url`: {loc_from_mod}"
        );

        // 2. From `outputs = { self, nixpkgs, ... }:` -> jumps to `nixpkgs` in `inputs = { ... }`
        let loc_from_outputs = compute_definition(&flake_uri, flake_nix_src, 7, 22).unwrap();
        assert_eq!(
            loc_from_outputs.get("uri").and_then(Json::as_str),
            Some(flake_uri.as_str())
        );
        assert_eq!(
            loc_from_outputs
                .pointer("/range/start/line")
                .and_then(Json::as_u64),
            Some(3),
            "expected line 3 (0-indexed) for `nixpkgs.url`: {loc_from_outputs}"
        );

        // 3. From `nixpkgs` declaration inside `flake.nix` -> jumps to `"nixpkgs_2"` node in `flake.lock`!
        let loc_to_lock = compute_definition(&flake_uri, flake_nix_src, 3, 6).unwrap();
        assert_eq!(
            loc_to_lock.get("uri").and_then(Json::as_str),
            Some(lock_uri.as_str())
        );
        assert_eq!(
            loc_to_lock
                .pointer("/range/start/line")
                .and_then(Json::as_u64),
            Some(8),
            "expected line 8 (0-indexed) for `\"nixpkgs_2\"` in flake.lock: {loc_to_lock}"
        );

        // 4. From `inputs.crane` declaration inside `flake.nix` -> jumps to `"crane"` node in `flake.lock`!
        let loc_crane_lock = compute_definition(&flake_uri, flake_nix_src, 6, 11).unwrap();
        assert_eq!(
            loc_crane_lock.get("uri").and_then(Json::as_str),
            Some(lock_uri.as_str())
        );
        assert_eq!(
            loc_crane_lock
                .pointer("/range/start/line")
                .and_then(Json::as_u64),
            Some(2),
            "expected line 2 (0-indexed) for `\"crane\"` in flake.lock: {loc_crane_lock}"
        );

        // 5. From `nixpkgs` reference inside `outputs` body (`default = nixpkgs;`) -> jumps to `nixpkgs` in `inputs`
        let loc_body_ref = compute_definition(&flake_uri, flake_nix_src, 8, 16).unwrap();
        assert_eq!(
            loc_body_ref.get("uri").and_then(Json::as_str),
            Some(flake_uri.as_str())
        );
        assert_eq!(
            loc_body_ref
                .pointer("/range/start/line")
                .and_then(Json::as_u64),
            Some(3),
            "expected line 3 (0-indexed) for `nixpkgs.url`: {loc_body_ref}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn document_formatting_builtin_fallback_produces_full_doc_edit() {
        let messy = "let  \r\n  x = 1;   \t\r\nin x";
        let edits = format_document_with_formatters(messy, &[]);
        assert_eq!(edits.len(), 1);
        assert_eq!(
            edits[0].get("newText").and_then(Json::as_str),
            Some("let\n  x = 1;\nin x\n")
        );
        assert_eq!(
            edits[0].pointer("/range/start/line").and_then(Json::as_u64),
            Some(0)
        );
        assert_eq!(
            edits[0].pointer("/range/end/line").and_then(Json::as_u64),
            Some(2)
        );

        // Missing external formatter falls back cleanly to built-in formatter.
        let fallback_edits =
            format_document_with_formatters(messy, &[("jix-nonexistent-fmt-binary", &[])]);
        assert_eq!(fallback_edits, edits);

        // Already clean document returns no edits.
        let clean = "let\n  x = 1;\nin x\n";
        assert!(format_document_with_formatters(clean, &[]).is_empty());
    }

    #[test]
    fn json_rpc_loop_advertises_new_capabilities_and_serves_requests() {
        let dir = std::env::temp_dir().join(format!("jix-lsp-rpc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let file_path = dir.join("sample.nix");
        std::fs::write(&file_path, "{ samplePkg = 1; }\n").unwrap();

        let root_uri = path_to_uri(&dir);
        let file_uri = path_to_uri(&file_path);

        let frame = |v: Json| -> Vec<u8> {
            let s = serde_json::to_string(&v).unwrap();
            format!("Content-Length: {}\r\n\r\n{}", s.len(), s).into_bytes()
        };

        let mut input = Vec::new();
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "rootUri": root_uri }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": file_uri,
                    "languageId": "nix",
                    "version": 1,
                    "text": "{ samplePkg = 1; }   "
                }
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "workspace/symbol",
            "params": { "query": "sample" }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "textDocument/formatting",
            "params": { "textDocument": { "uri": file_uri } }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "shutdown"
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "exit"
        })));

        let mut reader = io::Cursor::new(input);
        let mut output = Vec::new();
        let code = run_lsp_io(&mut reader, &mut output);
        assert_eq!(code, ExitCode::SUCCESS);

        let mut out_reader = io::Cursor::new(output);
        let mut messages = Vec::new();
        while let Some(msg) = read_rpc_message(&mut out_reader) {
            messages.push(msg);
        }

        let init_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(1))
            .expect("missing initialize response");
        assert_eq!(
            init_resp
                .pointer("/result/capabilities/documentFormattingProvider")
                .and_then(Json::as_bool),
            Some(true)
        );
        assert_eq!(
            init_resp
                .pointer("/result/capabilities/workspaceSymbolProvider")
                .and_then(Json::as_bool),
            Some(true)
        );

        let ws_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(2))
            .expect("missing workspace/symbol response");
        let ws_syms = ws_resp.pointer("/result").and_then(Json::as_array).unwrap();
        assert_eq!(ws_syms.len(), 1);
        assert_eq!(
            ws_syms[0].get("name").and_then(Json::as_str),
            Some("samplePkg")
        );

        let fmt_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(3))
            .expect("missing formatting response");
        let fmt_edits = fmt_resp
            .pointer("/result")
            .and_then(Json::as_array)
            .unwrap();
        assert_eq!(fmt_edits.len(), 1);
        assert!(
            fmt_edits[0]
                .get("newText")
                .and_then(Json::as_str)
                .unwrap()
                .ends_with('\n')
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn workspace_symbol_search_walks_nix_files_and_skips_ignored_dirs() {
        let dir = std::env::temp_dir().join(format!("jix-lsp-ws-sym-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("pkgs")).unwrap();
        std::fs::create_dir_all(dir.join(".git")).unwrap();
        std::fs::create_dir_all(dir.join("target")).unwrap();
        std::fs::create_dir_all(dir.join(".direnv")).unwrap();
        std::fs::create_dir_all(dir.join("result-out")).unwrap();

        std::fs::write(
            dir.join("pkgs/hello.nix"),
            "{ pkgs }: let helperFn = x: x; in { myHelloPkg = pkgs.hello; }\n",
        )
        .unwrap();
        std::fs::write(dir.join("default.nix"), "{ anotherPackage = 42; }\n").unwrap();
        // Should all be skipped!
        std::fs::write(dir.join(".git/ignored.nix"), "{ myHelloIgnored1 = 1; }\n").unwrap();
        std::fs::write(dir.join("target/ignored.nix"), "{ myHelloIgnored2 = 1; }\n").unwrap();
        std::fs::write(
            dir.join(".direnv/ignored.nix"),
            "{ myHelloIgnored3 = 1; }\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("result-out/ignored.nix"),
            "{ myHelloIgnored4 = 1; }\n",
        )
        .unwrap();

        let syms = collect_workspace_symbols(std::slice::from_ref(&dir), &HashMap::new(), "hello");
        let names: Vec<&str> = syms
            .iter()
            .filter_map(|s| s.get("name").and_then(Json::as_str))
            .collect();
        assert_eq!(names, vec!["myHelloPkg"]);
        let loc_uri = syms[0]
            .pointer("/location/uri")
            .and_then(Json::as_str)
            .unwrap();
        assert!(loc_uri.ends_with("pkgs/hello.nix"), "got uri: {loc_uri}");

        // Empty query returns symbols from both real `.nix` files, none from skipped dirs.
        let all_syms = collect_workspace_symbols(std::slice::from_ref(&dir), &HashMap::new(), "");
        let all_names: Vec<&str> = all_syms
            .iter()
            .filter_map(|s| s.get("name").and_then(Json::as_str))
            .collect();
        assert!(all_names.contains(&"helperFn"), "got: {all_names:?}");
        assert!(all_names.contains(&"myHelloPkg"), "got: {all_names:?}");
        assert!(all_names.contains(&"anotherPackage"), "got: {all_names:?}");
        assert!(!all_names.iter().any(|n| n.contains("Ignored")));

        let _ = std::fs::remove_dir_all(&dir);
    }

    // --- Helper to apply an LSP WorkspaceEdit TextEdit to a source string ---
    fn apply_single_code_action_edit(src: &str, uri: &str, action: &Json) -> String {
        let edits = action
            .pointer(&format!("/edit/changes/{}", uri.replace('/', "~1")))
            .and_then(Json::as_array)
            .expect("missing edit changes array");
        assert_eq!(edits.len(), 1);
        let edit = &edits[0];
        let sl = edit
            .pointer("/range/start/line")
            .and_then(Json::as_u64)
            .unwrap() as usize;
        let sc = edit
            .pointer("/range/start/character")
            .and_then(Json::as_u64)
            .unwrap() as usize;
        let el = edit
            .pointer("/range/end/line")
            .and_then(Json::as_u64)
            .unwrap() as usize;
        let ec = edit
            .pointer("/range/end/character")
            .and_then(Json::as_u64)
            .unwrap() as usize;
        let start = line_col_to_offset(src, sl, sc);
        let end = line_col_to_offset(src, el, ec);
        let new_text = edit.get("newText").and_then(Json::as_str).unwrap();
        format!("{}{}{}", &src[..start], new_text, &src[end..])
    }

    #[test]
    fn top_level_param_extraction_and_jix_lsp_toml_bindings_and_hex_exprs() {
        // 1. Valid AST top-level params
        let spell = "{ hex, pkgs, lib ? pkgs.lib, config, ... }:\nlet g = hex.k8s; in g";
        assert_eq!(
            extract_top_level_params(spell),
            vec!["hex", "pkgs", "lib", "config"]
        );

        // 2. Incomplete buffer (mid-typing `g.http.`) still extracts top-level params!
        let incomplete = "# comment\nargs@{ hex, pkgs ? import <nixpkgs> {}, ... }:\nlet g = hex.k8s; in g.http.";
        assert!(parse(incomplete).is_err());
        let params = extract_top_level_params(incomplete);
        assert_eq!(params, vec!["args", "hex", "pkgs"]);

        // 3. Single-ident lambda
        assert_eq!(extract_top_level_params("pkgs: pkgs.hello"), vec!["pkgs"]);

        // 4. `.jix-lsp.toml` `[bindings]` parsing
        let toml = r#"
# Top-level config
flake = "github:jpetrucciani/hex"
host = "voyager"
home_user = "jacobi"

[bindings]
hex = "(builtins.getFlake \"github:jpetrucciani/hex\").packages.<sys>.deps.hex" # inline comment
custom-lib = 'inputs.custom.lib'
rel_hex = "packages.<sys>.deps.hex"
"#;
        let cfg = parse_jix_lsp_toml(toml);
        assert_eq!(cfg.flake.as_deref(), Some("github:jpetrucciani/hex"));
        assert_eq!(cfg.host.as_deref(), Some("voyager"));
        assert_eq!(cfg.home_user.as_deref(), Some("jacobi"));
        assert_eq!(
            cfg.bindings.get("hex").map(String::as_str),
            Some("(builtins.getFlake \"github:jpetrucciani/hex\").packages.<sys>.deps.hex")
        );
        assert_eq!(
            cfg.bindings.get("custom-lib").map(String::as_str),
            Some("inputs.custom.lib")
        );

        // 5. Generated expressions for `.jix-lsp.toml` bindings and automatic flake roots all parse cleanly!
        let hex_override = build_param_root_expr("hex", &params, None, &cfg, None).unwrap();
        assert!(
            hex_override.contains("packages.${builtins.currentSystem}.deps.hex"),
            "got: {hex_override}"
        );
        assert!(
            parse(&hex_override).is_ok(),
            "failed to parse: {hex_override}"
        );

        let rel_override =
            build_param_root_expr("rel_hex", &params, Some("path:/home/user/hex"), &cfg, None)
                .unwrap();
        assert!(rel_override.contains("builtins.getFlake \"path:/home/user/hex\""));
        assert!(rel_override.contains("__f.packages.${builtins.currentSystem}.deps.hex"));
        assert!(
            parse(&rel_override).is_ok(),
            "failed to parse: {rel_override}"
        );

        // 6. Auto-generated flake root expressions without overrides
        let empty_cfg = LspConfig::default();
        let flake_ref = Some("path:/home/user/my-flake");
        let top = vec![
            "hex".to_owned(),
            "pkgs".to_owned(),
            "lib".to_owned(),
            "config".to_owned(),
            "pog".to_owned(),
        ];
        let hex_auto = build_param_root_expr("hex", &top, flake_ref, &empty_cfg, None).unwrap();
        assert!(hex_auto.contains("__f.packages.${__sys}.deps.hex"));
        assert!(hex_auto.contains("__f.inputs.hex.packages.${__sys}.deps.hex"));
        assert!(parse(&hex_auto).is_ok(), "hex auto failed: {hex_auto}");

        let pkgs_auto = build_param_root_expr(
            "pkgs",
            &top,
            flake_ref,
            &empty_cfg,
            Some(Path::new("/repo/hosts/voyager/default.nix")),
        )
        .unwrap();
        assert!(pkgs_auto.contains("legacyPackages"));
        assert!(pkgs_auto.contains("nixosConfigurations"));
        assert!(pkgs_auto.contains("\"voyager\""));
        assert!(parse(&pkgs_auto).is_ok(), "pkgs auto failed: {pkgs_auto}");

        let lib_auto = build_param_root_expr("lib", &top, flake_ref, &empty_cfg, None).unwrap();
        assert!(lib_auto.contains("inputs.nixpkgs"));
        assert!(parse(&lib_auto).is_ok(), "lib auto failed: {lib_auto}");

        let cfg_auto = build_param_root_expr("config", &top, flake_ref, &empty_cfg, None).unwrap();
        assert!(cfg_auto.contains("nixosConfigurations"));
        assert!(cfg_auto.contains("homeConfigurations"));
        assert!(parse(&cfg_auto).is_ok(), "config auto failed: {cfg_auto}");

        let pog_auto = build_param_root_expr("pog", &top, flake_ref, &empty_cfg, None).unwrap();
        assert!(pog_auto.contains(".inputs.pog"));
        assert!(parse(&pog_auto).is_ok(), "pog auto failed: {pog_auto}");

        let opts_nixos = build_options_root_expr("path:/repo", &cfg, None, false);
        assert!(
            parse(&opts_nixos).is_ok(),
            "opts_nixos failed: {opts_nixos}"
        );
        let opts_hm = build_options_root_expr("path:/repo", &cfg, None, true);
        assert!(parse(&opts_hm).is_ok(), "opts_hm failed: {opts_hm}");
    }

    #[test]
    fn local_let_and_inherit_alias_resolution_works_on_valid_and_incomplete_spells() {
        let valid_spell = r#"{ hex, ... }:
let
  g = hex.k8s.gateway-api;
  e = hex.k8s.envoy-gateway;
  h = g.http;
  inherit (hex.k8s.svc) metabase postgres;
in
hex [ (h.build { name = "web"; }) (metabase { }) ]
"#;
        let aliases = extract_local_aliases(valid_spell);
        assert_eq!(
            resolve_alias_chain(&["g".into(), "http".into()], &aliases),
            vec!["hex", "k8s", "gateway-api", "http"]
        );
        assert_eq!(
            resolve_alias_chain(&["h".into(), "build".into()], &aliases),
            vec!["hex", "k8s", "gateway-api", "http", "build"]
        );
        assert_eq!(
            resolve_alias_chain(&["metabase".into(), "build".into()], &aliases),
            vec!["hex", "k8s", "svc", "metabase", "build"]
        );
        assert_eq!(
            resolve_alias_chain(&["postgres".into()], &aliases),
            vec!["hex", "k8s", "svc", "postgres"]
        );
        assert_eq!(
            resolve_alias_chain(&["e".into(), "envoy_proxy".into()], &aliases),
            vec!["hex", "k8s", "envoy-gateway", "envoy_proxy"]
        );

        // Incomplete spell mid-keystroke (`g.http.` fails full AST parse -> fallback scanner runs!)
        let incomplete_spell = r#"{ hex, ... }:
let
  g = hex.k8s.gateway-api;
  inherit (hex.k8s.svc) metabase;
  ignored = { g = foo.bar; };
in
hex [ (g.http."#;
        assert!(parse(incomplete_spell).is_err());
        let inc_aliases = extract_local_aliases(incomplete_spell);
        assert_eq!(
            resolve_alias_chain(&["g".into(), "http".into()], &inc_aliases),
            vec!["hex", "k8s", "gateway-api", "http"]
        );
        assert_eq!(
            resolve_alias_chain(&["metabase".into()], &inc_aliases),
            vec!["hex", "k8s", "svc", "metabase"]
        );

        // Dotted completion context extraction on incomplete spell
        let dot_ctx =
            extract_dotted_completion_context(incomplete_spell, incomplete_spell.len()).unwrap();
        assert_eq!(dot_ctx.base_segments, vec!["g", "http"]);
        assert_eq!(dot_ctx.typed_prefix, "");
        assert_eq!(
            resolve_alias_chain(&dot_ctx.base_segments, &inc_aliases),
            vec!["hex", "k8s", "gateway-api", "http"]
        );

        // Partial prefix after dot (`g.http.bu`)
        let partial = "{ hex, ... }: let g = hex.k8s.gateway-api; in g.http.bu";
        let p_ctx = extract_dotted_completion_context(partial, partial.len()).unwrap();
        assert_eq!(p_ctx.base_segments, vec!["g", "http"]);
        assert_eq!(p_ctx.typed_prefix, "bu");

        // Cycle protection (`a = b; b = a;`) terminates cleanly without hanging.
        let mut cyclic = HashMap::new();
        cyclic.insert("a".to_owned(), vec!["b".to_owned()]);
        cyclic.insert("b".to_owned(), vec!["a".to_owned()]);
        let res = resolve_alias_chain(&["a".into(), "x".into()], &cyclic);
        assert!(!res.is_empty());
    }

    #[test]
    fn call_site_attrset_function_arg_context_and_local_lambda_completions() {
        // 1. Direct call with existing key and cursor at next key position
        let src1 = "{ hex, ... }:\nlet g = hex.k8s.gateway-api; in (g.http.build { name = \"x\"; ";
        let ctx1 = extract_call_attrset_context(src1, src1.len()).unwrap();
        assert_eq!(ctx1.callee_segments, vec!["g", "http", "build"]);
        assert_eq!(ctx1.typed_prefix, "");
        assert_eq!(ctx1.existing_keys, vec!["name"]);

        // 2. Partial key typed inside call attrset
        let src2 = "(hex.k8s.services.build {\n  inherit name namespace;\n  port = 8080;\n  cpu";
        let ctx2 = extract_call_attrset_context(src2, src2.len()).unwrap();
        assert_eq!(
            ctx2.callee_segments,
            vec!["hex", "k8s", "services", "build"]
        );
        assert_eq!(ctx2.typed_prefix, "cpu");
        assert_eq!(ctx2.existing_keys, vec!["name", "namespace", "port"]);

        // 3. Nested call inside a list inside another call (`envoy-gateway.nix` pattern!)
        let src3 = r#"(g.http.build {
  name = "web";
  filters = [
    (g.filters.request_headers { set.X-Example = "hex"; "#;
        let ctx3 = extract_call_attrset_context(src3, src3.len()).unwrap();
        assert_eq!(
            ctx3.callee_segments,
            vec!["g", "filters", "request_headers"]
        );
        assert_eq!(ctx3.existing_keys, vec!["set"]);

        // 4. Value position after `=` must NOT trigger call-site key completion
        let src_val = "(g.http.build { name = ";
        assert!(extract_call_attrset_context(src_val, src_val.len()).is_none());

        // 5. `lib.mkIf cond {` must NOT be mistaken for a function-arg call to `cond`
        let src_mkif = "{ config, lib, ... }: { config = lib.mkIf cfg.enable { ";
        assert!(extract_call_attrset_context(src_mkif, src_mkif.len()).is_none());

        // 6. Local pattern lambda (`route = { name, path ? "/", filters ? [ ] }: ...`) gets
        //    instant static completions with required/optional labels and skips existing keys!
        let local_spell = r#"{ hex, ... }:
let
  route = { name, domain, path ? "/", filters ? [ ] }: { inherit name domain path filters; };
in
(route {
  name = "api";
  "#;
        let items = build_completions_for_doc(
            "file:///tmp/spell.nix",
            &[],
            Some(local_spell),
            Some(6),
            Some(2),
        );
        let labels: Vec<&str> = items
            .iter()
            .filter_map(|it| it.get("label").and_then(Json::as_str))
            .collect();
        assert!(
            !labels.contains(&"name"),
            "already-provided arg `name` should be omitted: {labels:?}"
        );
        assert!(
            labels.contains(&"domain"),
            "missing required `domain`: {labels:?}"
        );
        assert!(
            labels.contains(&"path"),
            "missing optional `path`: {labels:?}"
        );
        assert!(
            labels.contains(&"filters"),
            "missing optional `filters`: {labels:?}"
        );

        let domain_item = items
            .iter()
            .find(|it| it.get("label").and_then(Json::as_str) == Some("domain"))
            .unwrap();
        assert_eq!(
            domain_item.get("detail").and_then(Json::as_str),
            Some("required argument")
        );
        let path_item = items
            .iter()
            .find(|it| it.get("label").and_then(Json::as_str) == Some("path"))
            .unwrap();
        assert_eq!(
            path_item.get("detail").and_then(Json::as_str),
            Some("optional argument (? default)")
        );
    }

    #[test]
    fn nixos_and_home_manager_option_path_extraction_handles_dotted_nested_and_mkif() {
        // 1. Dotted style: `services.nginx.<Tab>`
        let dotted = "{ config, pkgs, lib, ... }:\n{\n  services.nginx.";
        let c1 = extract_module_option_path(dotted, dotted.len()).unwrap();
        assert_eq!(c1.parent_segments, vec!["services", "nginx"]);
        assert_eq!(c1.typed_prefix, "");
        assert!(!c1.prefer_home);

        // 2. Nested attrsets style with partial typed prefix
        let nested = r#"{ config, pkgs, lib, ... }:
{
  services = {
    nginx = {
      enable = true;
      virtual"#;
        let c2 = extract_module_option_path(nested, nested.len()).unwrap();
        assert_eq!(c2.parent_segments, vec!["services", "nginx"]);
        assert_eq!(c2.typed_prefix, "virtual");
        assert!(!c2.prefer_home);

        // 3. `config = { ... };` + `lib.mkIf cfg.enable { ... }`
        let mkif = r#"{ config, pkgs, lib, ... }:
{
  config = lib.mkIf cfg.enable {
    services.nginx = {
      "#;
        let c3 = extract_module_option_path(mkif, mkif.len()).unwrap();
        assert_eq!(c3.parent_segments, vec!["services", "nginx"]);
        assert_eq!(c3.typed_prefix, "");

        // 4. `services.nginx = lib.mkIf cfg.enable { <Tab> }`
        let mkif_attr = r#"{ config, pkgs, lib, ... }:
{
  services.nginx = lib.mkIf cfg.enable {
    en"#;
        let c4 = extract_module_option_path(mkif_attr, mkif_attr.len()).unwrap();
        assert_eq!(c4.parent_segments, vec!["services", "nginx"]);
        assert_eq!(c4.typed_prefix, "en");

        // 5. Home-Manager inside NixOS (`home-manager.users.alice = { programs.git. }`)
        let hm = r#"{ config, pkgs, lib, ... }:
{
  home-manager.users.alice = {
    programs.git."#;
        let c5 = extract_module_option_path(hm, hm.len()).unwrap();
        assert_eq!(c5.parent_segments, vec!["programs", "git"]);
        assert_eq!(c5.typed_prefix, "");
        assert!(c5.prefer_home);

        // 6. Option hover path extraction (both nested & dotted, and ignoring RHS values)
        let mod_src = r#"{ config, pkgs, lib, ... }:
{
  services = {
    nginx = {
      enable = true;
    };
  };
  networking.hostName = "voyager";
}
"#;
        let enable_off = mod_src.find("enable").unwrap() + 2;
        let (hover_opt, prefer_home) =
            extract_module_option_path_for_hover(mod_src, enable_off).unwrap();
        assert_eq!(hover_opt, vec!["services", "nginx", "enable"]);
        assert!(!prefer_home);

        let true_off = mod_src.find("true").unwrap() + 1;
        assert!(
            extract_module_option_path_for_hover(mod_src, true_off).is_none(),
            "RHS value `true` should not extract as option key"
        );

        let host_off = mod_src.find("hostName").unwrap() + 3;
        let (host_opt, _) = extract_module_option_path_for_hover(mod_src, host_off).unwrap();
        assert_eq!(host_opt, vec!["networking", "hostName"]);
    }

    #[test]
    fn generated_jixd_queries_evaluate_cleanly_in_jix_vm_and_format_outputs() {
        let mut vm = jix_vm::Vm::new();

        // 1. Live attrset completions query (`builtins.attrNames` + type probing)
        let attr_expr = build_attr_completions_expr(
            "{ build = { name, port ? 80 }: name; nested = { a = 1; }; count = 42; }",
            "",
        );
        let val = vm
            .eval_str(&attr_expr)
            .expect("attr completions eval failed");
        let json_str = vm.format_json(val).expect("attr completions json failed");
        let json_val: Json = serde_json::from_str(&json_str).unwrap();
        let items = format_attr_completion_items(&json_val, "g.http");
        assert_eq!(items.len(), 3);
        let build_item = items
            .iter()
            .find(|i| i.get("label").and_then(Json::as_str) == Some("build"))
            .unwrap();
        assert_eq!(build_item.get("kind").and_then(Json::as_u64), Some(3)); // Function

        // 2. Live `builtins.functionArgs` query (both plain lambda and `__functor` attrset!)
        let fargs_expr =
            build_function_args_expr("{ name, namespace ? \"default\", port ? 8080 }: name");
        let fval = vm.eval_str(&fargs_expr).expect("functionArgs eval failed");
        let fjson: Json = serde_json::from_str(&vm.format_json(fval).unwrap()).unwrap();
        assert_eq!(fjson.get("name").and_then(Json::as_bool), Some(false));
        assert_eq!(fjson.get("namespace").and_then(Json::as_bool), Some(true));
        assert_eq!(fjson.get("port").and_then(Json::as_bool), Some(true));

        let functor_expr =
            build_function_args_expr("{ __functor = self: { image, replicas ? 1 }: image; }");
        let func_val = vm
            .eval_str(&functor_expr)
            .expect("functor functionArgs eval failed");
        let func_json: Json = serde_json::from_str(&vm.format_json(func_val).unwrap()).unwrap();
        assert_eq!(func_json.get("image").and_then(Json::as_bool), Some(false));
        assert_eq!(
            func_json.get("replicas").and_then(Json::as_bool),
            Some(true)
        );

        // 3. Live NixOS option completions & hover queries against mock `options` tree
        let mock_options = r#"{
          services.nginx = {
            enable = {
              _type = "option";
              type.description = "boolean";
              default = false;
              description = "Whether to enable Nginx Web Server.";
              declarations = [ "/nix/store/abc-source/nixos/modules/services/web-servers/nginx/default.nix" ];
            };
            recommendedTlsSettings = {
              _type = "option";
              type.description = "boolean";
              default = false;
              description = "Enable recommended TLS settings.";
            };
          };
        }"#;
        let opt_comp_expr =
            build_option_completions_expr(mock_options, &["services".into(), "nginx".into()], "en");
        let opt_comp_val = vm
            .eval_str(&opt_comp_expr)
            .expect("option comp eval failed");
        let opt_comp_json: Json =
            serde_json::from_str(&vm.format_json(opt_comp_val).unwrap()).unwrap();
        let opt_items =
            format_option_completion_items(&opt_comp_json, &["services".into(), "nginx".into()]);
        assert_eq!(opt_items.len(), 1);
        assert_eq!(
            opt_items[0].get("label").and_then(Json::as_str),
            Some("enable")
        );
        assert_eq!(
            opt_items[0].get("detail").and_then(Json::as_str),
            Some("option :: boolean")
        );

        let opt_hover_expr = build_option_hover_expr(
            mock_options,
            &["services".into(), "nginx".into(), "enable".into()],
        );
        let opt_hover_val = vm
            .eval_str(&opt_hover_expr)
            .expect("option hover eval failed");
        let opt_hover_json: Json =
            serde_json::from_str(&vm.format_json(opt_hover_val).unwrap()).unwrap();
        let hover_md = format_option_hover_markdown(
            &["services".into(), "nginx".into(), "enable".into()],
            &opt_hover_json,
        )
        .unwrap();
        assert!(
            hover_md.contains("`services.nginx.enable`"),
            "got: {hover_md}"
        );
        assert!(hover_md.contains("**Type:** `boolean`"), "got: {hover_md}");
        assert!(hover_md.contains("**Default:** `false`"), "got: {hover_md}");
        assert!(
            hover_md.contains("Whether to enable Nginx Web Server."),
            "got: {hover_md}"
        );

        // 4. Live Go-to-Definition query (`meta.position` & option `declarations` parsing)
        let pos_expr = build_attr_pos_expr(
            "{ hello = { meta.position = \"/nix/store/xyz-source/pkgs/hello/package.nix:42\"; }; }",
            &[],
            "hello",
        );
        let pos_val = vm.eval_str(&pos_expr).expect("attr pos eval failed");
        let pos_json: Json = serde_json::from_str(&vm.format_json(pos_val).unwrap()).unwrap();
        let loc = parse_jixd_position_json(&pos_json).unwrap();
        assert_eq!(
            loc.get("uri").and_then(Json::as_str),
            Some("file:///nix/store/xyz-source/pkgs/hello/package.nix")
        );
        assert_eq!(
            loc.pointer("/range/start/line").and_then(Json::as_u64),
            Some(41)
        );

        let decl_expr = build_option_decl_expr(
            mock_options,
            &["services".into(), "nginx".into(), "enable".into()],
        );
        let decl_val = vm.eval_str(&decl_expr).expect("option decl eval failed");
        let decl_json: Json = serde_json::from_str(&vm.format_json(decl_val).unwrap()).unwrap();
        let decl_loc = parse_jixd_position_json(&decl_json).unwrap();
        assert_eq!(
            decl_loc.get("uri").and_then(Json::as_str),
            Some(
                "file:///nix/store/abc-source/nixos/modules/services/web-servers/nginx/default.nix"
            )
        );

        // 5. Enhanced live preview expression shows function signature for pattern lambdas!
        let prev_expr = build_live_preview_expr("{ name, port ? 80 }: name");
        let prev_val = vm.eval_str(&prev_expr).expect("live preview eval failed");
        let prev_str = vm.format_value(prev_val, false).unwrap();
        assert!(
            prev_str.contains("name") && prev_str.contains("port ? ..."),
            "got: {prev_str}"
        );
    }

    #[test]
    fn lint_diagnostics_and_code_action_quick_fixes_produce_clean_edits() {
        let uri = "file:///tmp/lint-test.nix";

        // 1. `redundant-rec` diagnostic + quick-fix removes `rec `
        let rec_src = "rec { a = 1; b = 2; }";
        let rec_diags = collect_diagnostics(rec_src);
        assert_eq!(rec_diags.len(), 1);
        assert_eq!(rec_diags[0].get("severity").and_then(Json::as_u64), Some(2));
        assert_eq!(
            rec_diags[0].get("code").and_then(Json::as_str),
            Some("redundant-rec")
        );
        assert_eq!(
            rec_diags[0].get("source").and_then(Json::as_str),
            Some("jix-lint")
        );
        let rec_actions = compute_code_actions(uri, rec_src, 0, rec_src.len());
        assert_eq!(rec_actions.len(), 1);
        let rec_fixed = apply_single_code_action_edit(rec_src, uri, &rec_actions[0]);
        assert_eq!(rec_fixed, "{ a = 1; b = 2; }");
        assert!(collect_diagnostics(&rec_fixed).is_empty());

        // 2. `unused-let-binding` (multi-binding) -> removes the entire unused line cleanly
        let unused_multi = "let\n  dead = 99;\n  alive = 42;\nin\nalive\n";
        let multi_diags = collect_diagnostics(unused_multi);
        assert!(
            multi_diags
                .iter()
                .any(|d| d.get("code").and_then(Json::as_str) == Some("unused-let-binding"))
        );
        let multi_actions = compute_code_actions(uri, unused_multi, 0, unused_multi.len());
        let remove_act = multi_actions
            .iter()
            .find(|a| {
                a.get("title")
                    .and_then(Json::as_str)
                    .is_some_and(|t| t.contains("Remove unused"))
            })
            .expect("missing remove unused binding quick-fix");
        let multi_fixed = apply_single_code_action_edit(unused_multi, uri, remove_act);
        assert_eq!(multi_fixed, "let\n  alive = 42;\nin\nalive\n");
        assert!(collect_diagnostics(&multi_fixed).is_empty());

        // 3. `unused-let-binding` (sole binding) -> unwraps `let ... in body` cleanly
        let unused_sole = "let dead = 99; in 42";
        let sole_actions = compute_code_actions(uri, unused_sole, 0, unused_sole.len());
        let sole_remove = sole_actions
            .iter()
            .find(|a| {
                a.get("title")
                    .and_then(Json::as_str)
                    .is_some_and(|t| t.contains("Remove unused"))
            })
            .unwrap();
        let sole_fixed = apply_single_code_action_edit(unused_sole, uri, sole_remove);
        assert_eq!(sole_fixed, "42");
        assert!(collect_diagnostics(&sole_fixed).is_empty());

        // 4. `empty-let` -> unwraps to body cleanly
        let empty_let = "let in 1 + 2";
        let empty_diags = collect_diagnostics(empty_let);
        assert_eq!(
            empty_diags[0].get("code").and_then(Json::as_str),
            Some("empty-let")
        );
        let empty_actions = compute_code_actions(uri, empty_let, 0, empty_let.len());
        assert_eq!(empty_actions.len(), 1);
        let empty_fixed = apply_single_code_action_edit(empty_let, uri, &empty_actions[0]);
        assert_eq!(empty_fixed, "1 + 2");
        assert!(collect_diagnostics(&empty_fixed).is_empty());
    }

    #[test]
    fn json_rpc_loop_emits_lint_diagnostics_and_serves_code_actions() {
        let file_uri = "file:///tmp/jix-lsp-lint-rpc.nix";
        let src = "rec { x = 1; }";

        let frame = |v: Json| -> Vec<u8> {
            let s = serde_json::to_string(&v).unwrap();
            format!("Content-Length: {}\r\n\r\n{}", s.len(), s).into_bytes()
        };

        let mut input = Vec::new();
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": file_uri,
                    "languageId": "nix",
                    "version": 1,
                    "text": src
                }
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/codeAction",
            "params": {
                "textDocument": { "uri": file_uri },
                "range": {
                    "start": { "line": 0, "character": 0 },
                    "end": { "line": 0, "character": 3 }
                },
                "context": { "diagnostics": [] }
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "shutdown"
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "exit"
        })));

        let mut reader = io::Cursor::new(input);
        let mut output = Vec::new();
        let code = run_lsp_io(&mut reader, &mut output);
        assert_eq!(code, ExitCode::SUCCESS);

        let mut out_reader = io::Cursor::new(output);
        let mut messages = Vec::new();
        while let Some(msg) = read_rpc_message(&mut out_reader) {
            messages.push(msg);
        }

        let init_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(1))
            .unwrap();
        assert_eq!(
            init_resp
                .pointer("/result/capabilities/codeActionProvider")
                .and_then(Json::as_bool),
            Some(true)
        );

        let diag_notif = messages
            .iter()
            .find(|m| {
                m.get("method").and_then(Json::as_str) == Some("textDocument/publishDiagnostics")
            })
            .unwrap();
        let diags = diag_notif
            .pointer("/params/diagnostics")
            .and_then(Json::as_array)
            .unwrap();
        assert_eq!(diags.len(), 1);
        assert_eq!(
            diags[0].get("code").and_then(Json::as_str),
            Some("redundant-rec")
        );
        assert_eq!(
            diags[0].get("source").and_then(Json::as_str),
            Some("jix-lint")
        );
        assert_eq!(diags[0].get("severity").and_then(Json::as_u64), Some(2));

        let ca_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(2))
            .unwrap();
        let actions = ca_resp.pointer("/result").and_then(Json::as_array).unwrap();
        assert_eq!(actions.len(), 1);
        assert_eq!(
            actions[0].get("kind").and_then(Json::as_str),
            Some("quickfix")
        );
        let fixed = apply_single_code_action_edit(src, file_uri, &actions[0]);
        assert_eq!(fixed, "{ x = 1; }");
    }

    fn apply_workspace_edits(src: &str, uri: &str, workspace_edit: &Json) -> String {
        let escaped_uri = uri.replace('/', "~1");
        let edits = workspace_edit
            .pointer(&format!("/changes/{escaped_uri}"))
            .and_then(Json::as_array)
            .expect("missing workspace edit changes array");
        let mut resolved: Vec<(usize, usize, &str)> = edits
            .iter()
            .map(|e| {
                let sl = e
                    .pointer("/range/start/line")
                    .and_then(Json::as_u64)
                    .unwrap() as usize;
                let sc = e
                    .pointer("/range/start/character")
                    .and_then(Json::as_u64)
                    .unwrap() as usize;
                let el = e.pointer("/range/end/line").and_then(Json::as_u64).unwrap() as usize;
                let ec = e
                    .pointer("/range/end/character")
                    .and_then(Json::as_u64)
                    .unwrap() as usize;
                let new_text = e.get("newText").and_then(Json::as_str).unwrap();
                (
                    line_col_to_offset(src, sl, sc),
                    line_col_to_offset(src, el, ec),
                    new_text,
                )
            })
            .collect();
        // Apply from back to front so earlier byte offsets stay valid.
        resolved.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        let mut out = src.to_owned();
        for (start, end, rep) in resolved {
            out.replace_range(start..end, rep);
        }
        out
    }

    #[test]
    fn call_arg_diagnostics_local_pattern_lambdas_and_fuzzy_quickfix() {
        let uri = "file:///tmp/local-call.nix";

        // 1. Closed local pattern lambda: missing required `name`, misspelled `prot`, unexpected `bogus`
        let src = r#"let
  route = { name, port ? 80 }: { inherit name port; };
in
(route {
  prot = 8080;
  bogus = true;
})
"#;
        let diags = collect_diagnostics(src);
        let lsp_diags: Vec<&Json> = diags
            .iter()
            .filter(|d| d.get("source").and_then(Json::as_str) == Some("jix-lsp"))
            .collect();
        assert_eq!(lsp_diags.len(), 3, "got diags: {lsp_diags:#?}");

        assert!(
            lsp_diags.iter().any(|d| {
                d.get("code").and_then(Json::as_str) == Some("missing-required-arg")
                    && d.get("severity").and_then(Json::as_u64) == Some(1)
                    && d.get("message")
                        .and_then(Json::as_str)
                        .is_some_and(|m| m.contains("`name`"))
            }),
            "missing required `name` diag not found: {lsp_diags:#?}"
        );
        assert!(
            lsp_diags.iter().any(|d| {
                d.get("code").and_then(Json::as_str) == Some("unexpected-arg")
                    && d.get("message")
                        .and_then(Json::as_str)
                        .is_some_and(|m| m.contains("`prot`") && m.contains("did you mean `port`"))
            }),
            "fuzzy suggestion for `prot` -> `port` not found: {lsp_diags:#?}"
        );
        assert!(
            lsp_diags.iter().any(|d| {
                d.get("code").and_then(Json::as_str) == Some("unexpected-arg")
                    && d.get("message")
                        .and_then(Json::as_str)
                        .is_some_and(|m| m.contains("`bogus`") && !m.contains("did you mean"))
            }),
            "unexpected `bogus` diag not found: {lsp_diags:#?}"
        );

        // Quick-fix replaces `prot` -> `port` cleanly.
        let actions = compute_code_actions(uri, src, 0, src.len());
        let fix = actions
            .iter()
            .find(|a| {
                a.get("title")
                    .and_then(Json::as_str)
                    .is_some_and(|t| t.contains("Replace `prot` with `port`"))
            })
            .expect("missing fuzzy quick-fix for `prot`");
        let fixed = apply_single_code_action_edit(src, uri, fix);
        assert!(fixed.contains("port = 8080;"), "got:\n{fixed}");
        assert!(!fixed.contains("prot = 8080;"), "got:\n{fixed}");

        // 2. Open local pattern lambda (`...`): allows unrelated extra keys, flags missing required & typos.
        let open_src = r#"let
  svc = { name, replicas ? 1, ... }: { inherit name replicas; };
in
svc {
  replcias = 3;
  customTag = "prod";
}
"#;
        let open_diags: Vec<Json> = collect_diagnostics(open_src)
            .into_iter()
            .filter(|d| d.get("source").and_then(Json::as_str) == Some("jix-lsp"))
            .collect();
        assert_eq!(open_diags.len(), 2, "got open diags: {open_diags:#?}");
        assert!(open_diags.iter().any(|d| {
            d.get("code").and_then(Json::as_str) == Some("missing-required-arg")
                && d.get("message")
                    .and_then(Json::as_str)
                    .is_some_and(|m| m.contains("`name`"))
        }));
        assert!(open_diags.iter().any(|d| {
            d.get("code").and_then(Json::as_str) == Some("misspelled-arg")
                && d.get("severity").and_then(Json::as_u64) == Some(2)
                && d.get("message")
                    .and_then(Json::as_str)
                    .is_some_and(|m| m.contains("`replcias`") && m.contains("`replicas`"))
        }));

        // 3. Calls using `//` or dynamic keys do NOT emit false missing-required-arg errors.
        let merge_src = r#"let
  route = { name, port ? 80 }: { inherit name port; };
  defaults = { name = "api"; };
  k = "name";
in
[
  (route ({ port = 8080; } // defaults))
  (route { ${k} = "api"; port = 8080; })
]
"#;
        let merge_diags: Vec<Json> = collect_diagnostics(merge_src)
            .into_iter()
            .filter(|d| d.get("source").and_then(Json::as_str) == Some("jix-lsp"))
            .collect();
        assert!(
            merge_diags.is_empty(),
            "expected no call-arg diagnostics for `//` or dynamic keys, got: {merge_diags:#?}"
        );

        // 4. Respects lexical shadowing of local lambdas.
        let shadowed_src = r#"let
  build = { outerReq }: outerReq;
in
let
  build = { innerReq }: innerReq;
in
build { innerReq = 1; }
"#;
        let shadowed_diags: Vec<Json> = collect_diagnostics(shadowed_src)
            .into_iter()
            .filter(|d| {
                d.get("source").and_then(Json::as_str) == Some("jix-lsp")
                    && d.get("code").and_then(Json::as_str) != Some("shadowed-variable")
            })
            .collect();
        assert!(
            shadowed_diags.is_empty(),
            "shadowed local lambda should resolve to inner binding, got: {shadowed_diags:#?}"
        );
    }

    #[test]
    fn call_arg_diagnostics_hex_aliased_calls_with_evaluated_function_args_and_quickfix() {
        let uri = "file:///tmp/hex-spell.nix";
        let spell = r#"{ hex, ... }:
let
  g = hex.k8s.gateway-api;
in
hex [
  (g.http.build {
    namspace = "prod";
    extraAnnotations = { a = "1"; };
  })
]
"#;
        // Evaluate real `builtins.functionArgs` via `jix_vm` to mirror live `jixd`.
        let mut vm = jix_vm::Vm::new();
        let query = build_function_args_expr(
            "{ name, namespace ? \"default\", port ? 8080, ... }: { inherit name namespace port; }",
        );
        let val = vm.eval_str(&query).expect("functionArgs eval failed");
        let fargs_json: Json = serde_json::from_str(&vm.format_json(val).unwrap()).unwrap();
        let hex_build_formals = parse_function_args_json(&fargs_json).unwrap();

        let ast = parse(spell).unwrap();
        let mut resolver = |resolved: &[String]| -> Option<CalleeFormals> {
            if resolved == ["hex", "k8s", "gateway-api", "http", "build"] {
                Some(hex_build_formals.clone())
            } else {
                None
            }
        };

        let findings = collect_call_arg_findings_with_resolver(&ast, spell, &mut resolver);
        assert_eq!(findings.len(), 2, "got findings: {findings:#?}");
        assert!(findings.iter().any(|f| {
            f.code == "missing-required-arg"
                && f.severity == 1
                && f.message.contains("`name`")
                && f.message.contains("`g.http.build`")
        }));
        assert!(findings.iter().any(|f| {
            f.code == "misspelled-arg"
                && f.severity == 2
                && f.message.contains("`namspace`")
                && f.message.contains("did you mean `namespace`")
                && f.suggestion == Some(("namspace".to_owned(), "namespace".to_owned()))
        }));

        // Verify diagnostic JSON has `source: "jix-lsp"` and quick-fix replaces `namspace` -> `namespace`.
        let diag_json = make_call_arg_diag(spell, &findings[0]);
        assert_eq!(
            diag_json.get("source").and_then(Json::as_str),
            Some("jix-lsp")
        );

        let actions = compute_code_actions_with_resolver(uri, spell, 0, spell.len(), &mut resolver);
        let fix = actions
            .iter()
            .find(|a| {
                a.get("title")
                    .and_then(Json::as_str)
                    .is_some_and(|t| t.contains("Replace `namspace` with `namespace`"))
            })
            .expect("expected quick-fix for `namspace` -> `namespace`");
        let fixed = apply_single_code_action_edit(spell, uri, fix);
        assert!(fixed.contains("namespace = \"prod\";"), "got:\n{fixed}");
    }

    #[test]
    fn jixd_ttl_cache_hit_expiration_invalidation_and_cancel_request() {
        let mut cache = JixdEvalCache::new(Duration::from_secs(15));
        let t0 = Instant::now();
        let mut eval_count = 0usize;

        // 1. Cache miss populates entry.
        let r1 = cache.get_or_eval_at("k1", t0, || {
            eval_count += 1;
            Some("{\"a\":false}".to_owned())
        });
        assert_eq!(r1.as_deref(), Some("{\"a\":false}"));
        assert_eq!(eval_count, 1);

        // 2. Repeated lookup within TTL hits cache without re-evaluating.
        let r2 = cache.get_or_eval_at("k1", t0 + Duration::from_secs(10), || {
            eval_count += 1;
            Some("should-not-run".to_owned())
        });
        assert_eq!(r2.as_deref(), Some("{\"a\":false}"));
        assert_eq!(eval_count, 1);

        // 3. Negative cache (`None`) also avoids repeated failed evals within TTL.
        let r_none1 = cache.get_or_eval_at("missing", t0, || {
            eval_count += 1;
            None
        });
        assert_eq!(r_none1, None);
        assert_eq!(eval_count, 2);
        let r_none2 = cache.get_or_eval_at("missing", t0 + Duration::from_secs(5), || {
            eval_count += 1;
            Some("should-not-run".to_owned())
        });
        assert_eq!(r_none2, None);
        assert_eq!(eval_count, 2);

        // 4. After TTL elapses, entry expires and re-evaluates.
        let r3 = cache.get_or_eval_at("k1", t0 + Duration::from_secs(16), || {
            eval_count += 1;
            Some("{\"a\":true}".to_owned())
        });
        assert_eq!(r3.as_deref(), Some("{\"a\":true}"));
        assert_eq!(eval_count, 3);

        // 5. Explicit invalidation clears all cached entries.
        assert!(cache.len() >= 1);
        cache.invalidate_all();
        assert_eq!(cache.len(), 0);

        // 6. URI invalidation rules match flake.nix, flake.lock, and .jix-lsp.toml only.
        assert!(should_invalidate_cache_for_uri("file:///repo/flake.nix"));
        assert!(should_invalidate_cache_for_uri("file:///repo/flake.lock"));
        assert!(should_invalidate_cache_for_uri(
            "file:///repo/.jix-lsp.toml"
        ));
        assert!(!should_invalidate_cache_for_uri("file:///repo/default.nix"));
        assert!(!should_invalidate_cache_for_uri(
            "file:///repo/modules/app.nix"
        ));

        // 7. `$/cancelRequest` notification is handled cleanly with no error responses.
        let frame = |v: Json| -> Vec<u8> {
            let s = serde_json::to_string(&v).unwrap();
            format!("Content-Length: {}\r\n\r\n{}", s.len(), s).into_bytes()
        };
        let mut input = Vec::new();
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "$/cancelRequest",
            "params": { "id": 99 }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didSave",
            "params": { "textDocument": { "uri": "file:///repo/flake.nix" } }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "shutdown"
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "exit"
        })));

        let mut reader = io::Cursor::new(input);
        let mut output = Vec::new();
        assert_eq!(run_lsp_io(&mut reader, &mut output), ExitCode::SUCCESS);

        let mut out_reader = io::Cursor::new(output);
        let mut messages = Vec::new();
        while let Some(msg) = read_rpc_message(&mut out_reader) {
            messages.push(msg);
        }
        assert!(
            messages.iter().all(|m| m.get("error").is_none()),
            "expected no JSON-RPC errors on $/cancelRequest or didSave: {messages:#?}"
        );
        assert!(
            messages
                .iter()
                .any(|m| m.get("id").and_then(Json::as_i64) == Some(2)),
            "expected clean shutdown response after $/cancelRequest"
        );
    }

    #[test]
    fn references_respects_lexical_shadowing_across_let_lambda_and_rec() {
        let uri = "file:///tmp/refs.nix";
        let src = r#"let
  x = 1;
  y = x + 1;
  f = x: x + y;
  z = let x = 10; in x + y;
  s = { x = x; fromObj = obj.x; };
  r = rec {
    base = 2;
    doubled = base * 2;
  };
in
x + (f 2) + z + s.x + r.doubled
"#;
        // 1. References on outer `x = 1;` (line 1, col 2)
        let refs_with_decl = compute_references(uri, src, 1, 2, true);
        let lines_with_decl: Vec<u64> = refs_with_decl
            .iter()
            .filter_map(|r| r.pointer("/range/start/line").and_then(Json::as_u64))
            .collect();
        // Should find: line 1 (`x = 1`), line 2 (`y = x + 1`), line 5 (`x = x` RHS), line 11 (`x + ...`).
        // Must NOT include line 3 (shadowed lambda `x`), line 4 (shadowed inner `let x`), or `obj.x` / `s.x`!
        assert_eq!(
            lines_with_decl,
            vec![1, 2, 5, 11],
            "outer `x` refs wrong: {refs_with_decl:#?}"
        );

        // `includeDeclaration: false` omits line 1.
        let refs_no_decl = compute_references(uri, src, 1, 2, false);
        let lines_no_decl: Vec<u64> = refs_no_decl
            .iter()
            .filter_map(|r| r.pointer("/range/start/line").and_then(Json::as_u64))
            .collect();
        assert_eq!(lines_no_decl, vec![2, 5, 11]);

        // 2. References on shadowed lambda parameter `x` (line 3, col 6)
        let lam_refs = compute_references(uri, src, 3, 6, true);
        let lam_cols: Vec<(u64, u64)> = lam_refs
            .iter()
            .map(|r| {
                (
                    r.pointer("/range/start/line")
                        .and_then(Json::as_u64)
                        .unwrap(),
                    r.pointer("/range/start/character")
                        .and_then(Json::as_u64)
                        .unwrap(),
                )
            })
            .collect();
        assert_eq!(
            lam_cols,
            vec![(3, 6), (3, 9)],
            "lambda `x` refs: {lam_refs:#?}"
        );

        // 3. References on `rec` attribute `base` (line 7, col 5)
        let rec_refs = compute_references(uri, src, 7, 5, true);
        let rec_lines: Vec<u64> = rec_refs
            .iter()
            .filter_map(|r| r.pointer("/range/start/line").and_then(Json::as_u64))
            .collect();
        assert_eq!(rec_lines, vec![7, 8], "rec `base` refs: {rec_refs:#?}");
    }

    #[test]
    fn prepare_rename_and_rename_handles_let_lambda_rec_and_inherit_safely() {
        let uri = "file:///tmp/rename.nix";
        let mut vm = jix_vm::Vm::new();
        let mut eval_json = |code: &str| -> String {
            let v = vm.eval_str(code).unwrap();
            vm.format_json(v).unwrap()
        };

        // 1. `prepareRename` succeeds on local binding, returns None on keywords/builtins.
        let basic = "let x = 1; in builtins.add x 2";
        let prep = compute_prepare_rename(basic, 0, 4).unwrap();
        assert_eq!(prep.get("placeholder").and_then(Json::as_str), Some("x"));
        assert!(compute_prepare_rename(basic, 0, 0).is_none()); // `let` keyword
        assert!(compute_prepare_rename(basic, 0, 15).is_none()); // `builtins`

        // Reject invalid Nix identifier names.
        assert!(compute_rename(uri, basic, 0, 4, "123invalid").is_err());
        assert!(compute_rename(uri, basic, 0, 4, "let").is_err());
        assert!(compute_rename(uri, basic, 0, 4, "").is_err());

        // 2. Rename `let` binding respecting lexical shadowing.
        let shadowed = "let x = 10; f = x: x + 1; in x + (f 5)";
        let edit = compute_rename(uri, shadowed, 0, 4, "total")
            .unwrap()
            .unwrap();
        let renamed = apply_workspace_edits(shadowed, uri, &edit);
        assert_eq!(renamed, "let total = 10; f = x: x + 1; in total + (f 5)");
        assert_eq!(eval_json(shadowed), eval_json(&renamed));

        // 3. Rename pattern lambda formal parameter.
        let lam = "({ host, port ? 80 }: \"${host}:${toString port}\") { host = \"a\"; }";
        let lam_edit = compute_rename(uri, lam, 0, 4, "hostname").unwrap().unwrap();
        let lam_renamed = apply_workspace_edits(lam, uri, &lam_edit);
        assert_eq!(
            lam_renamed,
            "({ hostname, port ? 80 }: \"${hostname}:${toString port}\") { host = \"a\"; }"
        );

        // 4. Rename `rec` attrset key.
        let rec_src = "rec { base = 10; doubled = base * 2; }";
        let rec_edit = compute_rename(uri, rec_src, 0, 7, "initial")
            .unwrap()
            .unwrap();
        let rec_renamed = apply_workspace_edits(rec_src, uri, &rec_edit);
        assert_eq!(rec_renamed, "rec { initial = 10; doubled = initial * 2; }");
        assert_eq!(eval_json(&format!("({rec_renamed}).doubled")), "20");

        // 5. Rename across `{ inherit x; }` expands cleanly to `{ x = newName; }` preserving Nix semantics!
        let inh_single = "let x = 42; in { inherit x; }";
        let inh_edit = compute_rename(uri, inh_single, 0, 4, "answer")
            .unwrap()
            .unwrap();
        let inh_renamed = apply_workspace_edits(inh_single, uri, &inh_edit);
        assert_eq!(inh_renamed, "let answer = 42; in { x = answer; }");
        assert_eq!(eval_json(inh_single), eval_json(&inh_renamed));

        // 6. Rename across `{ inherit x y; }` preserves `inherit y;` and expands `x = first;`!
        let inh_multi = "let x = 1; y = 2; in { inherit x y; }";
        let inh_m_edit = compute_rename(uri, inh_multi, 0, 4, "first")
            .unwrap()
            .unwrap();
        let inh_m_renamed = apply_workspace_edits(inh_multi, uri, &inh_m_edit);
        assert_eq!(
            inh_m_renamed,
            "let first = 1; y = 2; in { inherit y; x = first; }"
        );
        assert_eq!(eval_json(inh_multi), eval_json(&inh_m_renamed));

        // 7. Rename `let inherit (pkgs) hello git; in hello + git` expands `hello` -> `greeting = pkgs.hello;`!
        let inh_from = "let pkgs = { hello = \"hi\"; git = \"!\"; }; in let inherit (pkgs) hello git; in hello + git";
        let hello_off = inh_from.find("hello git").unwrap() + 1;
        let inh_f_edit = compute_rename(uri, inh_from, 0, hello_off, "greeting")
            .unwrap()
            .unwrap();
        let inh_f_renamed = apply_workspace_edits(inh_from, uri, &inh_f_edit);
        assert_eq!(
            inh_f_renamed,
            "let pkgs = { hello = \"hi\"; git = \"!\"; }; in let inherit (pkgs) git; greeting = pkgs.hello; in greeting + git"
        );
        assert_eq!(eval_json(inh_from), eval_json(&inh_f_renamed));

        // 8. Rename outer param vs inner `let inherit x;` both stay 100% semantically valid!
        let inh_let = "(x: let inherit x; in x + 1) 5";
        let outer_edit = compute_rename(uri, inh_let, 0, 1, "val").unwrap().unwrap();
        let outer_renamed = apply_workspace_edits(inh_let, uri, &outer_edit);
        assert_eq!(outer_renamed, "(val: let x = val; in x + 1) 5");
        assert_eq!(eval_json(&outer_renamed), "6");

        let inner_body_off = inh_let.rfind("x + 1").unwrap();
        let inner_edit = compute_rename(uri, inh_let, 0, inner_body_off, "localX")
            .unwrap()
            .unwrap();
        let inner_renamed = apply_workspace_edits(inh_let, uri, &inner_edit);
        assert_eq!(inner_renamed, "(x: let localX = x; in localX + 1) 5");
        assert_eq!(eval_json(&inner_renamed), "6");
    }

    #[test]
    fn inlay_hints_for_let_bindings_static_and_cached_live_preview() {
        let src = r#"{ hex, ... }:
let
  count = 42;
  greeting = "hello";
  srcPath = ./flake.nix;
  enabled = true;
  items = [ 1 2 3 ];
  cfg = { a = 1; };
  mkRoute = { name, port ? 80, ... }: { inherit name port; };
  adder = { a, b ? 1 }: a + b;
  g = hex.k8s.gateway-api;
  build = g.http.build;
in
{ inherit count greeting srcPath enabled items cfg mkRoute adder g build; }
"#;
        let mut mock_preview = |resolved: &[String]| -> Option<String> {
            match resolved {
                [a, b, c] if a == "hex" && b == "k8s" && c == "gateway-api" => {
                    Some("attrset (12 attrs)".to_owned())
                }
                [a, b, c, d, e]
                    if a == "hex"
                        && b == "k8s"
                        && c == "gateway-api"
                        && d == "http"
                        && e == "build" =>
                {
                    Some("function ({ name, port ? ... })".to_owned())
                }
                _ => None,
            }
        };

        let hints = compute_inlay_hints_with_preview_fn(src, 0, src.len(), &mut mock_preview);
        let by_line: HashMap<u64, String> = hints
            .iter()
            .map(|h| {
                (
                    h.pointer("/position/line").and_then(Json::as_u64).unwrap(),
                    h.get("label").and_then(Json::as_str).unwrap().to_owned(),
                )
            })
            .collect();

        assert_eq!(by_line.get(&2).map(String::as_str), Some(": Int"));
        assert_eq!(by_line.get(&3).map(String::as_str), Some(": String"));
        assert_eq!(by_line.get(&4).map(String::as_str), Some(": Path"));
        assert_eq!(by_line.get(&5).map(String::as_str), Some(": Bool"));
        assert_eq!(by_line.get(&6).map(String::as_str), Some(": List"));
        assert_eq!(by_line.get(&7).map(String::as_str), Some(": AttrSet"));
        assert_eq!(
            by_line.get(&8).map(String::as_str),
            Some(": { name, port?, ... } -> AttrSet")
        );
        assert_eq!(
            by_line.get(&9).map(String::as_str),
            Some(": { a, b? } -> ...")
        );
        assert_eq!(
            by_line.get(&10).map(String::as_str),
            Some(": AttrSet (12 attrs)")
        );
        assert_eq!(
            by_line.get(&11).map(String::as_str),
            Some(": { name, port? } -> ...")
        );

        // Verify range filtering restricts hints to requested lines (lines 2..=4 only).
        let r_start = line_col_to_offset(src, 2, 0);
        let r_end = line_col_to_offset(src, 4, 30);
        let sub_hints = compute_inlay_hints_with_preview_fn(src, r_start, r_end, &mut mock_preview);
        assert_eq!(sub_hints.len(), 3, "got sub_hints: {sub_hints:#?}");
    }

    #[test]
    fn json_rpc_loop_end_to_end_ide_superpowers() {
        let uri = "file:///tmp/jix-lsp-superpowers.nix";
        let src = r#"let
  count = 42;
  route = { name, port ? 80 }: { inherit name port; };
in
{
  inherit count;
  r = route { prot = 8080; };
}
"#;
        let frame = |v: Json| -> Vec<u8> {
            let s = serde_json::to_string(&v).unwrap();
            format!("Content-Length: {}\r\n\r\n{}", s.len(), s).into_bytes()
        };

        let mut input = Vec::new();
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": uri,
                    "languageId": "nix",
                    "version": 1,
                    "text": src
                }
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "$/cancelRequest",
            "params": { "id": 777 }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/references",
            "params": {
                "textDocument": { "uri": uri },
                "position": { "line": 1, "character": 3 },
                "context": { "includeDeclaration": true }
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "textDocument/prepareRename",
            "params": {
                "textDocument": { "uri": uri },
                "position": { "line": 1, "character": 3 }
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "textDocument/rename",
            "params": {
                "textDocument": { "uri": uri },
                "position": { "line": 1, "character": 3 },
                "newName": "total"
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "textDocument/inlayHint",
            "params": {
                "textDocument": { "uri": uri },
                "range": {
                    "start": { "line": 0, "character": 0 },
                    "end": { "line": 7, "character": 0 }
                }
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "textDocument/codeAction",
            "params": {
                "textDocument": { "uri": uri },
                "range": {
                    "start": { "line": 6, "character": 0 },
                    "end": { "line": 6, "character": 28 }
                },
                "context": { "diagnostics": [] }
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "shutdown"
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "exit"
        })));

        let mut reader = io::Cursor::new(input);
        let mut output = Vec::new();
        assert_eq!(run_lsp_io(&mut reader, &mut output), ExitCode::SUCCESS);

        let mut out_reader = io::Cursor::new(output);
        let mut messages = Vec::new();
        while let Some(msg) = read_rpc_message(&mut out_reader) {
            messages.push(msg);
        }

        // Capabilities check
        let init_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(1))
            .unwrap();
        assert_eq!(
            init_resp
                .pointer("/result/capabilities/referencesProvider")
                .and_then(Json::as_bool),
            Some(true)
        );
        assert_eq!(
            init_resp
                .pointer("/result/capabilities/renameProvider/prepareProvider")
                .and_then(Json::as_bool),
            Some(true)
        );
        assert_eq!(
            init_resp
                .pointer("/result/capabilities/inlayHintProvider/resolveProvider")
                .and_then(Json::as_bool),
            Some(true)
        );

        // Published diagnostics include `jix-lsp` call-arg diagnostics!
        let diag_notif = messages
            .iter()
            .find(|m| {
                m.get("method").and_then(Json::as_str) == Some("textDocument/publishDiagnostics")
            })
            .unwrap();
        let diags = diag_notif
            .pointer("/params/diagnostics")
            .and_then(Json::as_array)
            .unwrap();
        assert!(diags.iter().any(|d| {
            d.get("source").and_then(Json::as_str) == Some("jix-lsp")
                && d.get("code").and_then(Json::as_str) == Some("missing-required-arg")
        }));
        assert!(diags.iter().any(|d| {
            d.get("source").and_then(Json::as_str) == Some("jix-lsp")
                && d.get("code").and_then(Json::as_str) == Some("unexpected-arg")
        }));

        // References response
        let refs_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(2))
            .unwrap();
        assert_eq!(
            refs_resp
                .pointer("/result")
                .and_then(Json::as_array)
                .unwrap()
                .len(),
            2
        );

        // PrepareRename response
        let prep_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(3))
            .unwrap();
        assert_eq!(
            prep_resp
                .pointer("/result/placeholder")
                .and_then(Json::as_str),
            Some("count")
        );

        // Rename response expands `inherit count;` -> `count = total;`!
        let ren_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(4))
            .unwrap();
        let renamed = apply_workspace_edits(src, uri, ren_resp.get("result").unwrap());
        assert!(renamed.contains("total = 42;"), "got:\n{renamed}");
        assert!(renamed.contains("count = total;"), "got:\n{renamed}");

        // InlayHint response
        let inlay_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(5))
            .unwrap();
        let inlay_labels: Vec<&str> = inlay_resp
            .pointer("/result")
            .and_then(Json::as_array)
            .unwrap()
            .iter()
            .filter_map(|h| h.get("label").and_then(Json::as_str))
            .collect();
        assert!(inlay_labels.contains(&": Int"), "got: {inlay_labels:?}");
        assert!(
            inlay_labels.contains(&": { name, port? } -> AttrSet"),
            "got: {inlay_labels:?}"
        );

        // CodeAction quick-fix for misspelled `prot` -> `port`
        let ca_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(6))
            .unwrap();
        let ca_actions = ca_resp.pointer("/result").and_then(Json::as_array).unwrap();
        assert!(ca_actions.iter().any(|a| {
            a.get("title")
                .and_then(Json::as_str)
                .is_some_and(|t| t.contains("Replace `prot` with `port`"))
        }));
    }

    #[test]
    fn hex_json_to_yaml_preview_formats_single_multi_raw_and_truncated() {
        // 1. Single K8s resource object (verifies idiomatic K8s key ordering and bare scalars)
        let single = json!({
            "spec": {
                "ports": [{ "port": 80, "targetPort": 8080 }],
                "selector": { "app": "web" }
            },
            "metadata": { "name": "web-service", "namespace": "envoy-example" },
            "kind": "Service",
            "apiVersion": "v1"
        });
        let single_yaml = json_to_yaml_preview(&single, 60);
        let expected_prefix = "apiVersion: v1\nkind: Service\nmetadata:\n  name: web-service\n  namespace: envoy-example\nspec:\n";
        assert!(
            single_yaml.starts_with(expected_prefix),
            "got single YAML:\n{single_yaml}"
        );
        assert!(
            single_yaml.contains("- port: 80\n      targetPort: 8080"),
            "expected compact list-of-maps formatting:\n{single_yaml}"
        );

        let single_md = format_hex_yaml_hover_markdown(
            "g.http.build",
            Some("hex.k8s.gateway-api.http.build"),
            &json!({ "kind": "json", "value": single }),
            60,
        )
        .unwrap();
        assert!(
            single_md.contains("**hex YAML preview** (1 Kubernetes resource: Service/web-service)"),
            "got md:\n{single_md}"
        );
        assert!(single_md.contains("```yaml\n"), "got md:\n{single_md}");

        // 2. Multi-document K8s resource list
        let multi = json!([
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": { "name": "web", "namespace": "envoy-example" },
                "spec": { "replicas": 2 }
            },
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": { "name": "web-service", "namespace": "envoy-example" },
                "spec": { "type": "ClusterIP" }
            }
        ]);
        let multi_yaml = json_to_yaml_preview(&multi, 60);
        assert_eq!(
            multi_yaml.matches("---\n").count(),
            2,
            "expected two YAML doc separators:\n{multi_yaml}"
        );
        let multi_md = format_hex_yaml_hover_markdown(
            "hex.k8s.services.build",
            None,
            &json!({ "kind": "json", "value": multi }),
            60,
        )
        .unwrap();
        assert!(
            multi_md.contains(
                "**hex YAML preview** (2 Kubernetes resources: Deployment/web, Service/web-service)"
            ),
            "got multi md:\n{multi_md}"
        );

        // 3. Raw YAML string from `hex.toYAMLDoc` (with quoted scalars as produced by `hex.nix`)
        let raw_yaml = Json::String(
            "\n---\napiVersion: \"v1\"\nkind: \"Namespace\"\nmetadata:\n  name: \"envoy-example\"\n\n"
                .to_owned(),
        );
        let raw_preview = json_to_yaml_preview(&raw_yaml, 60);
        assert!(
            raw_preview.starts_with("---\napiVersion:"),
            "got:\n{raw_preview}"
        );
        let raw_md = format_hex_yaml_hover_markdown(
            "hex.toYAMLDoc",
            None,
            &json!({ "kind": "yaml", "text": raw_yaml.as_str().unwrap() }),
            60,
        )
        .unwrap();
        assert!(
            raw_md
                .contains("**hex YAML preview** (1 Kubernetes resource: Namespace/envoy-example)"),
            "got raw md:\n{raw_md}"
        );

        // 4. Line truncation with `… (+N more lines)`
        let mut long_map = serde_json::Map::new();
        for i in 0..80 {
            long_map.insert(format!("key_{i:02}"), Json::from(i));
        }
        let capped = json_to_yaml_preview(&Json::Object(long_map), 10);
        let capped_lines: Vec<&str> = capped.lines().collect();
        assert_eq!(capped_lines.len(), 11, "got:\n{capped}");
        assert_eq!(capped_lines[10], "… (+70 more lines)");
    }

    #[test]
    fn hex_call_eval_expr_and_real_jix_vm_evaluation() {
        let spell = r#"{ hex, ... }:
let
  g = hex.k8s.gateway-api;
  e = hex.k8s.envoy-gateway;
  namespace = "envoy-example";
  backend = name: hex.k8s.services.build {
    inherit name namespace;
    port = 8080;
  };
in
hex [
  (hex.toYAMLDoc {
    apiVersion = "v1";
    kind = "Namespace";
    metadata.name = namespace;
  })
  (g.http.build {
    name = "web";
    inherit namespace;
    domain = "app.example.test";
    service = "web-service";
  })
  (e.envoy_proxy.build {
    name = "edge";
    inherit namespace;
    replicas = 1;
  })
  (backend "web")
]
"#;
        let ast = parse(spell).unwrap();
        let top_params = extract_top_level_params(spell);
        let aliases = extract_local_aliases(spell);

        // Self-contained pure-Nix mock mimicking real `jpetrucciani/hex` builders!
        let mock_hex_expr = r#"{
          toYAMLDoc = obj: "---\napiVersion: ${obj.apiVersion}\nkind: ${obj.kind}\nmetadata:\n  name: ${obj.metadata.name}\n";
          k8s = {
            gateway-api.http.build = { name, namespace ? "default", domain, service }: {
              apiVersion = "gateway.networking.k8s.io/v1";
              kind = "HTTPRoute";
              metadata = { inherit name namespace; };
              spec = { hostnames = [ domain ]; backend = service; };
            };
            envoy-gateway.envoy_proxy.build = { name, namespace ? "default", replicas ? 1 }: {
              apiVersion = "gateway.envoyproxy.io/v1alpha1";
              kind = "EnvoyProxy";
              metadata = { inherit name namespace; };
              spec = { inherit replicas; };
            };
            services.build = { name, namespace ? "default", port ? 80 }: [
              {
                apiVersion = "apps/v1";
                kind = "Deployment";
                metadata = { inherit name namespace; };
                spec = { replicas = 1; };
              }
              {
                apiVersion = "v1";
                kind = "Service";
                metadata = { name = "${name}-service"; inherit namespace; };
                spec = { inherit port; };
              }
            ];
          };
        }"#;

        let mut vm = jix_vm::Vm::new();
        let param_bindings = vec![("hex".to_owned(), mock_hex_expr.to_owned())];

        // 1. Hover on `g.http.build` callee -> evaluates aliased call + `namespace` let binding!
        let http_off = spell.find("g.http.build").unwrap() + 3;
        let http_call =
            find_hex_call_at_offset(&ast, spell, http_off, &top_params, &aliases, false)
                .expect("expected hex call at `g.http.build`");
        assert_eq!(http_call.callee_display, "g.http.build");
        assert_eq!(
            http_call.resolved_display.as_deref(),
            Some("hex.k8s.gateway-api.http.build")
        );
        let http_eval = build_hex_call_eval_expr(&ast, spell, http_call.call_span, &param_bindings);
        let http_val = vm.eval_str(&http_eval).unwrap();
        let http_json: Json = serde_json::from_str(&vm.format_json(http_val).unwrap()).unwrap();
        let http_md = format_hex_yaml_hover_markdown(
            &http_call.callee_display,
            http_call.resolved_display.as_deref(),
            &http_json,
            HEX_YAML_PREVIEW_MAX_LINES,
        )
        .unwrap();
        assert!(
            http_md.contains("**hex YAML preview** (1 Kubernetes resource: HTTPRoute/web)"),
            "got:\n{http_md}"
        );
        assert!(
            http_md.contains("namespace: envoy-example"),
            "got:\n{http_md}"
        );
        assert!(http_md.contains("- app.example.test"), "got:\n{http_md}");

        // 2. Hover on opening `{` of `e.envoy_proxy.build {`!
        let proxy_brace_off =
            spell.find("e.envoy_proxy.build {").unwrap() + "e.envoy_proxy.build ".len();
        let proxy_call =
            find_hex_call_at_offset(&ast, spell, proxy_brace_off, &top_params, &aliases, false)
                .expect("expected hex call on opening `{`");
        let proxy_eval =
            build_hex_call_eval_expr(&ast, spell, proxy_call.call_span, &param_bindings);
        let proxy_val = vm.eval_str(&proxy_eval).unwrap();
        let proxy_json: Json = serde_json::from_str(&vm.format_json(proxy_val).unwrap()).unwrap();
        let proxy_md = format_hex_yaml_hover_markdown(
            &proxy_call.callee_display,
            proxy_call.resolved_display.as_deref(),
            &proxy_json,
            HEX_YAML_PREVIEW_MAX_LINES,
        )
        .unwrap();
        assert!(
            proxy_md.contains("**hex YAML preview** (1 Kubernetes resource: EnvoyProxy/edge)"),
            "got:\n{proxy_md}"
        );

        // 3. Hover on `hex.toYAMLDoc` returning raw YAML string!
        let yaml_off = spell.find("hex.toYAMLDoc").unwrap() + 5;
        let yaml_call =
            find_hex_call_at_offset(&ast, spell, yaml_off, &top_params, &aliases, false)
                .expect("expected hex call on `hex.toYAMLDoc`");
        let yaml_eval = build_hex_call_eval_expr(&ast, spell, yaml_call.call_span, &param_bindings);
        let yaml_val = vm.eval_str(&yaml_eval).unwrap();
        let yaml_json: Json = serde_json::from_str(&vm.format_json(yaml_val).unwrap()).unwrap();
        let yaml_md = format_hex_yaml_hover_markdown(
            &yaml_call.callee_display,
            yaml_call.resolved_display.as_deref(),
            &yaml_json,
            HEX_YAML_PREVIEW_MAX_LINES,
        )
        .unwrap();
        assert!(
            yaml_md
                .contains("**hex YAML preview** (1 Kubernetes resource: Namespace/envoy-example)"),
            "got:\n{yaml_md}"
        );

        // 4. Hover on local hex helper `(backend "web")` -> renders multi-doc Deployment + Service!
        let backend_off = spell.find("(backend \"web\")").unwrap() + 2;
        let backend_call =
            find_hex_call_at_offset(&ast, spell, backend_off, &top_params, &aliases, false)
                .expect("expected hex call on local helper `backend`");
        let backend_eval =
            build_hex_call_eval_expr(&ast, spell, backend_call.call_span, &param_bindings);
        let backend_val = vm.eval_str(&backend_eval).unwrap();
        let backend_json: Json =
            serde_json::from_str(&vm.format_json(backend_val).unwrap()).unwrap();
        let backend_md = format_hex_yaml_hover_markdown(
            &backend_call.callee_display,
            backend_call.resolved_display.as_deref(),
            &backend_json,
            HEX_YAML_PREVIEW_MAX_LINES,
        )
        .unwrap();
        assert!(
            backend_md.contains(
                "**hex YAML preview** (2 Kubernetes resources: Deployment/web, Service/web-service)"
            ),
            "got:\n{backend_md}"
        );

        // 5. Hovering an interior key (`domain`) inside `{ ... }` does NOT hijack inner hover!
        let inner_off = spell.find("domain =").unwrap() + 2;
        assert!(
            find_hex_call_at_offset(&ast, spell, inner_off, &top_params, &aliases, false).is_none()
        );
    }

    #[test]
    fn semantic_tokens_full_delta_encoding_and_classification() {
        let src = r#"{ hex, pkgs, customParam }:
let
  g = hex.k8s;
  fnHelper = x: builtins.map (y: y + 1) x;
  count = 42;
in
with pkgs; {
  title = "hello-${customParam}";
  multi = ''
    echo "running ${pkgs.git}/bin/git"
    line2
  '';
  out = fnHelper [ count ] ++ [ hello ];
  svc = g.services;
}
"#;
        let data = compute_semantic_tokens_full(src);
        assert_eq!(data.len() % 5, 0, "semantic tokens must be 5-tuples");
        assert!(!data.is_empty());

        // Decode tokens and validate strict LSP ordering, non-overlapping spans, and single-line bounds.
        let lines: Vec<&str> = src.lines().collect();
        let mut decoded: Vec<(u32, u32, u32, &str, u32, String)> = Vec::new();
        let mut cur_line = 0u32;
        let mut cur_col = 0u32;
        let mut prev_end: Option<(u32, u32)> = None;

        for &[dl, ds, len, tt, mods] in data.as_chunks::<5>().0 {
            assert!(len > 0, "token length must be > 0");
            cur_line += dl;
            cur_col = if dl == 0 { cur_col + ds } else { ds };
            if let Some((pl, pe)) = prev_end {
                assert!(
                    cur_line > pl || (cur_line == pl && cur_col >= pe),
                    "overlapping or unsorted semantic tokens at ({cur_line}, {cur_col}) after ({pl}, {pe})"
                );
            }
            prev_end = Some((cur_line, cur_col + len));

            let line_str = lines[cur_line as usize];
            let tok_text: String = line_str
                .chars()
                .skip(cur_col as usize)
                .take(len as usize)
                .collect();
            let tt_name = SEMANTIC_TOKEN_TYPES[tt as usize];
            decoded.push((cur_line, cur_col, len, tt_name, mods, tok_text));
        }

        let find_tok = |line: u32, text: &str| -> (&str, u32) {
            decoded
                .iter()
                .find(|(l, _, _, _, _, t)| *l == line && t == text)
                .map(|(_, _, _, tt, mods, _)| (*tt, *mods))
                .unwrap_or_else(|| {
                    panic!(
                        "missing token `{text}` on line {line}; tokens on line: {:?}",
                        decoded
                            .iter()
                            .filter(|(l, ..)| *l == line)
                            .collect::<Vec<_>>()
                    )
                })
        };

        // Top-level DSL roots -> `namespace` + `declaration`; regular param -> `parameter` + `declaration`
        assert_eq!(find_tok(0, "hex"), ("namespace", SM_DECLARATION));
        assert_eq!(find_tok(0, "pkgs"), ("namespace", SM_DECLARATION));
        assert_eq!(find_tok(0, "customParam"), ("parameter", SM_DECLARATION));

        // `let` keyword, `let` variable vs lambda function vs `builtins.*`
        assert_eq!(find_tok(1, "let"), ("keyword", 0));
        assert_eq!(find_tok(2, "g"), ("variable", SM_DECLARATION));
        assert_eq!(find_tok(2, "hex"), ("namespace", 0));
        assert_eq!(find_tok(2, "k8s"), ("property", 0));

        assert_eq!(find_tok(3, "fnHelper"), ("function", SM_DECLARATION));
        assert_eq!(find_tok(3, "x"), ("parameter", SM_DECLARATION));
        assert_eq!(find_tok(3, "builtins"), ("namespace", SM_DEFAULT_LIBRARY));
        assert_eq!(find_tok(3, "map"), ("function", SM_DEFAULT_LIBRARY));
        assert_eq!(find_tok(3, "y"), ("parameter", SM_DECLARATION));
        assert_eq!(find_tok(3, "+"), ("operator", 0));
        assert_eq!(find_tok(3, "1"), ("number", 0));

        assert_eq!(find_tok(4, "count"), ("variable", SM_DECLARATION));
        assert_eq!(find_tok(4, "42"), ("number", 0));

        // `with pkgs;` -> `hello` inside `with` is classified as `macro`!
        assert_eq!(find_tok(6, "with"), ("keyword", 0));
        assert_eq!(find_tok(6, "pkgs"), ("namespace", 0));

        // Attrset keys -> `property` + `declaration`; interpolated param -> `parameter`!
        assert_eq!(find_tok(7, "title"), ("property", SM_DECLARATION));
        assert_eq!(find_tok(7, "customParam"), ("parameter", 0));

        // Indented `'' ... ''` strings must NOT emit `string` semantic tokens over their literal
        // body (so editor tree-sitter / TextMate sub-syntax injections for bash/yaml/python shine
        // through), while `${ ... }` Nix interpolations inside `'' ... ''` still get full tokens!
        assert!(
            !decoded
                .iter()
                .any(|(l, _, _, tt, _, _)| (8..=11).contains(l) && *tt == "string"),
            "indented string body should not be painted with semantic `string` tokens: {:?}",
            decoded
                .iter()
                .filter(|(l, ..)| (8..=11).contains(l))
                .collect::<Vec<_>>()
        );
        assert_eq!(find_tok(9, "pkgs"), ("namespace", 0));
        assert_eq!(find_tok(9, "git"), ("property", 0));

        // `fnHelper` ref -> `function`, `count` ref -> `variable`, `++` -> `operator`, `with`-bound `hello` -> `macro`!
        assert_eq!(find_tok(12, "out"), ("property", SM_DECLARATION));
        assert_eq!(find_tok(12, "fnHelper"), ("function", 0));
        assert_eq!(find_tok(12, "count"), ("variable", 0));
        assert_eq!(find_tok(12, "++"), ("operator", 0));
        assert_eq!(find_tok(12, "hello"), ("macro", 0));
        assert_eq!(find_tok(13, "svc"), ("property", SM_DECLARATION));
        assert_eq!(find_tok(13, "g"), ("variable", 0));
        assert_eq!(find_tok(13, "services"), ("property", 0));
    }

    #[test]
    fn cross_file_workspace_references_and_rename_across_imported_attrset() {
        let dir = std::env::temp_dir().join(format!("jix-lsp-xfile-ref-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let lib_path = dir.join("lib.nix");
        let consumer_path = dir.join("consumer.nix");
        let rec_lib_path = dir.join("reclib.nix");
        let rec_consumer_path = dir.join("rec_consumer.nix");

        let lib_src = "{\n  foo = 10;\n  other = 5;\n}\n";
        let consumer_src = r#"let
  m = import ./lib.nix;
  shadow = m: m.foo;
  direct = (import ./lib.nix).foo;
  inherit (import ./lib.nix) foo other;
in
m.foo + direct + foo + other + (shadow { foo = 1; })
"#;
        let rec_lib_src = "rec {\n  base = 7;\n  doubled = base * 2;\n}\n";
        let rec_consumer_src = "let r = import ./reclib.nix; in r.base + r.doubled\n";

        std::fs::write(&lib_path, lib_src).unwrap();
        std::fs::write(&consumer_path, consumer_src).unwrap();
        std::fs::write(&rec_lib_path, rec_lib_src).unwrap();
        std::fs::write(&rec_consumer_path, rec_consumer_src).unwrap();

        let lib_uri = path_to_uri(&lib_path);
        let consumer_uri = path_to_uri(&consumer_path);
        let rec_lib_uri = path_to_uri(&rec_lib_path);
        let rec_consumer_uri = path_to_uri(&rec_consumer_path);
        let roots = vec![dir.clone()];

        // 1. `prepareRename` works on top-level exported attribute key `foo` in `lib.nix`
        let prep = compute_prepare_rename(lib_src, 1, 3).expect("prepareRename on exported attr");
        assert_eq!(prep.get("placeholder").and_then(Json::as_str), Some("foo"));

        // 2. Cross-file `references` on `foo` in `lib.nix` (line 1, col 3):
        //    Must find: `lib.nix` decl + `consumer.nix` line 3 (`(import ./lib.nix).foo`),
        //    line 4 (`inherit (import ./lib.nix) foo other;`), line 6 (`m.foo`).
        //    Must NOT include shadowed `shadow = m: m.foo;` on line 2!
        let refs =
            compute_references_in_workspace(&lib_uri, lib_src, 1, 3, true, &roots, &HashMap::new());
        let lib_ref_lines: Vec<u64> = refs
            .iter()
            .filter(|r| r.get("uri").and_then(Json::as_str) == Some(lib_uri.as_str()))
            .filter_map(|r| r.pointer("/range/start/line").and_then(Json::as_u64))
            .collect();
        let consumer_ref_lines: Vec<u64> = refs
            .iter()
            .filter(|r| r.get("uri").and_then(Json::as_str) == Some(consumer_uri.as_str()))
            .filter_map(|r| r.pointer("/range/start/line").and_then(Json::as_u64))
            .collect();
        assert_eq!(lib_ref_lines, vec![1], "lib refs: {refs:#?}");
        assert_eq!(
            consumer_ref_lines,
            vec![3, 4, 6],
            "consumer refs (must exclude shadowed line 2): {refs:#?}"
        );

        // `includeDeclaration: false` omits `lib.nix` declaration, keeping all 3 cross-file refs.
        let refs_no_decl = compute_references_in_workspace(
            &lib_uri,
            lib_src,
            1,
            3,
            false,
            &roots,
            &HashMap::new(),
        );
        assert_eq!(refs_no_decl.len(), 3, "got: {refs_no_decl:#?}");

        // 3. Cross-file `rename` of `foo` -> `value` updates BOTH `lib.nix` and `consumer.nix`
        //    and preserves 100% identical Nix evaluation semantics in `jix_vm::Vm`!
        let mut vm = jix_vm::Vm::new();
        let before_val = vm.eval_file(&consumer_path).unwrap();
        let before_json = vm.format_json(before_val).unwrap();
        assert_eq!(before_json, "36");

        let edit =
            compute_rename_in_workspace(&lib_uri, lib_src, 1, 3, "value", &roots, &HashMap::new())
                .unwrap()
                .expect("expected WorkspaceEdit");

        let new_lib = apply_workspace_edits(lib_src, &lib_uri, &edit);
        let new_consumer = apply_workspace_edits(consumer_src, &consumer_uri, &edit);

        assert!(new_lib.contains("value = 10;"), "new_lib:\n{new_lib}");
        assert!(
            new_consumer.contains("shadow = m: m.foo;"),
            "shadowed lambda param must remain untouched:\n{new_consumer}"
        );
        assert!(
            new_consumer.contains("(import ./lib.nix).value"),
            "direct import select not updated:\n{new_consumer}"
        );
        assert!(
            new_consumer
                .contains("inherit (import ./lib.nix) other; foo = (import ./lib.nix).value;"),
            "inherit from import not safely expanded:\n{new_consumer}"
        );
        assert!(
            new_consumer.contains("m.value + direct + foo + other"),
            "alias select not updated:\n{new_consumer}"
        );

        std::fs::write(&lib_path, &new_lib).unwrap();
        std::fs::write(&consumer_path, &new_consumer).unwrap();
        let mut vm2 = jix_vm::Vm::new();
        let after_val = vm2.eval_file(&consumer_path).unwrap();
        let after_json = vm2.format_json(after_val).unwrap();
        assert_eq!(
            after_json, before_json,
            "cross-file rename must preserve exact evaluation result!"
        );

        // 4. `rec` top-level attrset rename updates BOTH in-file recursive uses AND cross-file imports!
        let rec_edit = compute_rename_in_workspace(
            &rec_lib_uri,
            rec_lib_src,
            1,
            3,
            "seed",
            &roots,
            &HashMap::new(),
        )
        .unwrap()
        .expect("expected rec WorkspaceEdit");
        let new_rec_lib = apply_workspace_edits(rec_lib_src, &rec_lib_uri, &rec_edit);
        let new_rec_consumer =
            apply_workspace_edits(rec_consumer_src, &rec_consumer_uri, &rec_edit);
        assert_eq!(
            new_rec_lib,
            "rec {\n  seed = 7;\n  doubled = seed * 2;\n}\n"
        );
        assert_eq!(
            new_rec_consumer,
            "let r = import ./reclib.nix; in r.seed + r.doubled\n"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_rpc_loop_v020_semantic_tokens_and_cross_file_refactoring() {
        let dir = std::env::temp_dir().join(format!("jix-lsp-v020-rpc-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let lib_path = dir.join("lib.nix");
        let app_path = dir.join("app.nix");
        let lib_src = "{ hex, ... }: { greet = \"hi\"; }\n";
        let app_src = "let m = import ./lib.nix { hex = {}; }; in m.greet\n";
        std::fs::write(&lib_path, lib_src).unwrap();
        std::fs::write(&app_path, app_src).unwrap();

        let root_uri = path_to_uri(&dir);
        let lib_uri = path_to_uri(&lib_path);
        let app_uri = path_to_uri(&app_path);

        let frame = |v: Json| -> Vec<u8> {
            let s = serde_json::to_string(&v).unwrap();
            format!("Content-Length: {}\r\n\r\n{}", s.len(), s).into_bytes()
        };

        let mut input = Vec::new();
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "rootUri": root_uri }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": {
                    "uri": lib_uri,
                    "languageId": "nix",
                    "version": 1,
                    "text": lib_src
                }
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/semanticTokens/full",
            "params": { "textDocument": { "uri": lib_uri } }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "textDocument/references",
            "params": {
                "textDocument": { "uri": lib_uri },
                "position": { "line": 0, "character": 17 },
                "context": { "includeDeclaration": true }
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "textDocument/rename",
            "params": {
                "textDocument": { "uri": lib_uri },
                "position": { "line": 0, "character": 17 },
                "newName": "salute"
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "shutdown"
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "exit"
        })));

        let mut reader = io::Cursor::new(input);
        let mut output = Vec::new();
        assert_eq!(run_lsp_io(&mut reader, &mut output), ExitCode::SUCCESS);

        let mut out_reader = io::Cursor::new(output);
        let mut messages = Vec::new();
        while let Some(msg) = read_rpc_message(&mut out_reader) {
            messages.push(msg);
        }

        // 1. Verify `semanticTokensProvider` capability & legend in `initialize` response
        let init_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(1))
            .unwrap();
        assert_eq!(
            init_resp
                .pointer("/result/capabilities/semanticTokensProvider/full")
                .and_then(Json::as_bool),
            Some(true)
        );
        let token_types: Vec<&str> = init_resp
            .pointer("/result/capabilities/semanticTokensProvider/legend/tokenTypes")
            .and_then(Json::as_array)
            .unwrap()
            .iter()
            .filter_map(Json::as_str)
            .collect();
        assert_eq!(token_types, SEMANTIC_TOKEN_TYPES);

        // 2. Verify `textDocument/semanticTokens/full` response
        let sem_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(2))
            .unwrap();
        let sem_data = sem_resp
            .pointer("/result/data")
            .and_then(Json::as_array)
            .unwrap();
        assert!(!sem_data.is_empty());
        assert_eq!(sem_data.len() % 5, 0);

        // 3. Verify cross-file `textDocument/references` includes both `lib.nix` and `app.nix`
        let refs_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(3))
            .unwrap();
        let ref_uris: Vec<&str> = refs_resp
            .pointer("/result")
            .and_then(Json::as_array)
            .unwrap()
            .iter()
            .filter_map(|r| r.get("uri").and_then(Json::as_str))
            .collect();
        assert!(ref_uris.contains(&lib_uri.as_str()), "got: {ref_uris:?}");
        assert!(ref_uris.contains(&app_uri.as_str()), "got: {ref_uris:?}");

        // 4. Verify cross-file `textDocument/rename` edits both `lib.nix` and `app.nix`
        let ren_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(4))
            .unwrap();
        let result = ren_resp.get("result").unwrap();
        assert_eq!(
            apply_workspace_edits(lib_src, &lib_uri, result),
            "{ hex, ... }: { salute = \"hi\"; }\n"
        );
        assert_eq!(
            apply_workspace_edits(app_src, &app_uri, result),
            "let m = import ./lib.nix { hex = {}; }; in m.salute\n"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn initialize_advertises_workspace_folders_capability() {
        let frame = |v: Json| -> Vec<u8> {
            let s = serde_json::to_string(&v).unwrap();
            format!("Content-Length: {}\r\n\r\n{}", s.len(), s).into_bytes()
        };
        let mut input = Vec::new();
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {}
        })));
        input.extend(frame(
            json!({ "jsonrpc": "2.0", "id": 2, "method": "shutdown" }),
        ));
        input.extend(frame(json!({ "jsonrpc": "2.0", "method": "exit" })));

        let mut reader = io::Cursor::new(input);
        let mut output = Vec::new();
        assert_eq!(run_lsp_io(&mut reader, &mut output), ExitCode::SUCCESS);

        let mut out_reader = io::Cursor::new(output);
        let init_resp = read_rpc_message(&mut out_reader).unwrap();
        assert_eq!(
            init_resp
                .pointer("/result/capabilities/workspace/workspaceFolders/supported")
                .and_then(Json::as_bool),
            Some(true)
        );
        assert_eq!(
            init_resp
                .pointer("/result/capabilities/workspace/workspaceFolders/changeNotifications")
                .and_then(Json::as_bool),
            Some(true)
        );
    }

    #[test]
    fn static_checks_report_duplicate_attrs_and_missing_relative_paths() {
        let dir = std::env::temp_dir().join(format!("jix-lsp-static-chk-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("exists.nix"), "{ }\n").unwrap();
        let main_path = dir.join("main.nix");
        let main_uri = path_to_uri(&main_path);

        // 1. Valid dotted sibling paths must NOT trigger `duplicate-attr`; exact duplicates MUST.
        let src = r#"{
  a.b = 1;
  a.c = 2;
  dup = 1;
  dup = 2;
  good = import ./exists.nix;
  bad = import ./missing.nix;
}
"#;
        let mut cache = JixdEvalCache::with_default_ttl();
        let diags =
            collect_diagnostics_for_doc(&mut cache, &main_uri, std::slice::from_ref(&dir), src);
        let codes: Vec<&str> = diags
            .iter()
            .filter_map(|d| d.get("code").and_then(Json::as_str))
            .collect();
        assert!(codes.contains(&"duplicate-attr"), "diags: {diags:#?}");
        assert!(codes.contains(&"missing-path"), "diags: {diags:#?}");
        assert_eq!(
            codes.iter().filter(|&&c| c == "duplicate-attr").count(),
            1,
            "dotted sibling keys `a.b` and `a.c` must not be flagged: {diags:#?}"
        );
        assert_eq!(
            codes.iter().filter(|&&c| c == "missing-path").count(),
            1,
            "existing `./exists.nix` must not be flagged: {diags:#?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rich_static_hover_and_scoped_cross_file_definition_work_without_daemon() {
        let dir = std::env::temp_dir().join(format!("jix-lsp-hover-def-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let lib_path = dir.join("lib.nix");
        let app_path = dir.join("app.nix");
        let lib_src = r#"{
  # Compute a port offset
  mkPort = base: base + 80;
}
"#;
        let app_src = r#"{ pkgs, port ? 8080, ... }:
let
  # Primary server configuration
  cfg = {
    server.port = port;
  };
  helper = import ./lib.nix;
  shadow = let port = 9090; in port;
  inherit (import ./lib.nix) mkPort;
in
{
  p = cfg.server.port;
  m = helper.mkPort 10;
  s = shadow;
  k = mkPort 1;
  inherit pkgs;
}
"#;
        std::fs::write(&lib_path, lib_src).unwrap();
        std::fs::write(&app_path, app_src).unwrap();

        let lib_uri = path_to_uri(&lib_path);
        let app_uri = path_to_uri(&app_path);

        // 1. Hover on `cfg` shows doc comment, inferred type `AttrSet`, and snippet
        let h_cfg = compute_hover(&app_uri, app_src, 11, 7).unwrap();
        let h_cfg_md = h_cfg
            .pointer("/contents/value")
            .and_then(Json::as_str)
            .unwrap();
        assert!(
            h_cfg_md.contains("Primary server configuration"),
            "got:\n{h_cfg_md}"
        );
        assert!(h_cfg_md.contains("**Type:** `AttrSet`"), "got:\n{h_cfg_md}");

        // 2. Hover on pattern formal parameter `port` shows default `8080` and inferred `Int`
        let h_port = compute_hover(&app_uri, app_src, 4, 20).unwrap();
        let h_port_md = h_port
            .pointer("/contents/value")
            .and_then(Json::as_str)
            .unwrap();
        assert!(h_port_md.contains("pattern parameter"), "got:\n{h_port_md}");
        assert!(h_port_md.contains("**Type:** `Int`"), "got:\n{h_port_md}");
        assert!(h_port_md.contains("8080"), "got:\n{h_port_md}");

        // 3. Hover on cross-file `helper.mkPort` shows `lib.nix`, doc comment, and lambda type
        let h_xfile = compute_hover(&app_uri, app_src, 12, 15).unwrap();
        let h_xfile_md = h_xfile
            .pointer("/contents/value")
            .and_then(Json::as_str)
            .unwrap();
        assert!(h_xfile_md.contains("lib.nix"), "got:\n{h_xfile_md}");
        assert!(
            h_xfile_md.contains("Compute a port offset"),
            "got:\n{h_xfile_md}"
        );
        assert!(h_xfile_md.contains("base -> Int"), "got:\n{h_xfile_md}");

        // 4. Go-to-def on shadowed `port` (line 7, `in port`) jumps to inner `let port = 9090;` (line 7), NOT param (line 0)!
        let def_shadow = compute_definition(&app_uri, app_src, 7, 33).unwrap();
        assert_eq!(
            def_shadow
                .pointer("/range/start/line")
                .and_then(Json::as_u64),
            Some(7),
            "expected shadowed inner port on line 7: {def_shadow}"
        );

        // 5. Go-to-def on lambda param `pkgs` (line 15, `inherit pkgs;`) jumps to line 0 param!
        let def_param = compute_definition(&app_uri, app_src, 15, 12).unwrap();
        assert_eq!(
            def_param
                .pointer("/range/start/line")
                .and_then(Json::as_u64),
            Some(0),
            "expected lambda param `pkgs` on line 0: {def_param}"
        );

        // 6. Go-to-def on local nested attr `cfg.server.port` (line 11) jumps to `server.port` on line 4!
        let def_nested = compute_definition(&app_uri, app_src, 11, 19).unwrap();
        assert_eq!(
            def_nested.get("uri").and_then(Json::as_str),
            Some(app_uri.as_str())
        );
        assert_eq!(
            def_nested
                .pointer("/range/start/line")
                .and_then(Json::as_u64),
            Some(4),
            "expected `server.port` on line 4: {def_nested}"
        );

        // 7. Go-to-def on cross-file `helper.mkPort` (line 12) jumps to `mkPort` in `lib.nix` line 2!
        let def_xfile = compute_definition(&app_uri, app_src, 12, 15).unwrap();
        assert_eq!(
            def_xfile.get("uri").and_then(Json::as_str),
            Some(lib_uri.as_str())
        );
        assert_eq!(
            def_xfile
                .pointer("/range/start/line")
                .and_then(Json::as_u64),
            Some(2),
            "expected `mkPort` on line 2 of lib.nix: {def_xfile}"
        );

        // 8. Go-to-def on `inherit (import ./lib.nix) mkPort;` (line 8) jumps to `mkPort` in `lib.nix` line 2!
        let def_inherit = compute_definition(&app_uri, app_src, 8, 31).unwrap();
        assert_eq!(
            def_inherit.get("uri").and_then(Json::as_str),
            Some(lib_uri.as_str())
        );
        assert_eq!(
            def_inherit
                .pointer("/range/start/line")
                .and_then(Json::as_u64),
            Some(2),
            "expected `mkPort` on line 2 of lib.nix: {def_inherit}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn jixd_unavailable_is_not_negative_cached_and_auto_daemon_flag_parses() {
        let mut cache = JixdEvalCache::new(Duration::from_secs(15));
        let t0 = Instant::now();
        let mut calls = 0usize;

        // 1. Transient `Unavailable` (e.g. daemon booting/warming) must NOT poison the cache!
        let r1 = cache.get_or_eval_outcome_at("pkgs.hello", t0, || {
            calls += 1;
            JixdQueryOutcome::Unavailable
        });
        assert_eq!(r1, None);
        assert_eq!(cache.len(), 0);

        // 2. Immediately retrying once daemon is warm succeeds!
        let r2 =
            cache.get_or_eval_outcome_at("pkgs.hello", t0 + Duration::from_millis(200), || {
                calls += 1;
                JixdQueryOutcome::Value("derivation `hello`".to_owned())
            });
        assert_eq!(r2.as_deref(), Some("derivation `hello`"));
        assert_eq!(calls, 2);
        assert_eq!(cache.len(), 1);

        // 3. Deterministic `EvalEmpty` IS negative-cached within TTL.
        let r3 = cache.get_or_eval_outcome_at("broken", t0, || {
            calls += 1;
            JixdQueryOutcome::EvalEmpty
        });
        assert_eq!(r3, None);
        let r4 = cache.get_or_eval_outcome_at("broken", t0 + Duration::from_secs(2), || {
            calls += 1;
            JixdQueryOutcome::Value("should-not-run".to_owned())
        });
        assert_eq!(r4, None);
        assert_eq!(calls, 3);

        // 4. `JIX_LSP_NO_DAEMON` opt-out parsing
        assert!(lsp_auto_daemon_enabled_from_val(None));
        assert!(lsp_auto_daemon_enabled_from_val(Some("")));
        assert!(lsp_auto_daemon_enabled_from_val(Some("0")));
        assert!(lsp_auto_daemon_enabled_from_val(Some("false")));
        assert!(!lsp_auto_daemon_enabled_from_val(Some("1")));
        assert!(!lsp_auto_daemon_enabled_from_val(Some("true")));
        assert!(!lsp_auto_daemon_enabled_from_val(Some("YES")));
    }

    #[test]
    fn client_rpc_responses_are_ignored_and_utf8_document_color_succeeds() {
        let frame = |v: Json| -> Vec<u8> {
            let s = serde_json::to_string(&v).unwrap();
            format!("Content-Length: {}\r\n\r\n{}", s.len(), s).into_bytes()
        };
        let uri = "file:///tmp/jix-utf8-color-test.nix";
        let src = "{ rune = \"ᛗ #ff00aa\"; }";

        let mut input = Vec::new();
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": { "capabilities": { "window": { "workDoneProgress": true } } }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "initialized",
            "params": {}
        })));
        // Client response to a server-to-client request (no `method` field) must not be echoed.
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": "jix-progress-create",
            "result": null
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "textDocument/didOpen",
            "params": {
                "textDocument": { "uri": uri, "languageId": "nix", "version": 1, "text": src }
            }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "textDocument/documentColor",
            "params": { "textDocument": { "uri": uri } }
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "shutdown"
        })));
        input.extend(frame(json!({
            "jsonrpc": "2.0",
            "method": "exit"
        })));

        let mut reader = io::Cursor::new(input);
        let mut output = Vec::new();
        assert_eq!(run_lsp_io(&mut reader, &mut output), ExitCode::SUCCESS);

        let mut out_reader = io::Cursor::new(output);
        let mut messages = Vec::new();
        while let Some(msg) = read_rpc_message(&mut out_reader) {
            messages.push(msg);
        }

        assert!(
            !messages
                .iter()
                .any(|m| m.get("id").and_then(Json::as_str) == Some("jix-progress-create")),
            "server must not echo responses to client replies: {messages:#?}"
        );
        let color_resp = messages
            .iter()
            .find(|m| m.get("id").and_then(Json::as_i64) == Some(2))
            .expect("missing documentColor response");
        assert_eq!(
            color_resp
                .pointer("/result")
                .and_then(Json::as_array)
                .map(Vec::len),
            Some(1),
            "expected 1 color in UTF-8 string: {color_resp}"
        );
    }
}
