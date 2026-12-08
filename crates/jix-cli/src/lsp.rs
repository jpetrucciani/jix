//! Integrated Nix Language Server (`jix lsp`, JSON-RPC 2.0 over stdio).
//!
//! Powered directly by `jix-syntax`, `jix-ir`, `jix lint`, and warm `jixd`:
//! - Real-time parse, compile, `jix lint`, and live call-argument diagnostics (`publishDiagnostics`)
//! - Quick-fix code actions (`textDocument/codeAction`) for `jix lint` findings and misspelled call arguments
//! - Completions for 120+ Nix builtins, globals, keywords, local bindings, live flake/`hex`/`pkgs`/`lib` attrsets, call-site function arguments (`builtins.functionArgs`), and NixOS/Home-Manager options
//! - Rich hover documentation for builtins, local bindings, live `jixd` values/signatures, and NixOS/Home-Manager options
//! - Document symbols outline (`let` & attrset bindings)
//! - Workspace-wide symbol search (`workspace/symbol`) across `.nix` files
//! - Go-to-definition for local bindings, relative `.nix` imports, flake inputs (`flake.nix` <-> `flake.lock`), and live flake/`hex`/`pkgs` attributes (`builtins.unsafeGetAttrPos` / `meta.position`)
//! - Lexical references (`textDocument/references`), safe rename (`textDocument/prepareRename` & `textDocument/rename`), and type inlay hints (`textDocument/inlayHint`)
//! - In-memory TTL cache for `jixd` queries with automatic invalidation on `flake.nix` / `flake.lock` / `.jix-lsp.toml` save
//! - Document formatting (`textDocument/formatting`) via `nixfmt`/`nixpkgs-fmt`/`alejandra` or safe built-in formatter

use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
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
];

fn lookup_builtin_doc(name: &str) -> Option<&'static BuiltinDoc> {
    BUILTIN_DOCS.iter().find(|b| b.name == name)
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

    #[cfg(unix)]
    fn get_or_eval<F>(&mut self, key: &str, eval_fn: F) -> Option<String>
    where
        F: FnOnce() -> Option<String>,
    {
        self.get_or_eval_at(key, Instant::now(), eval_fn)
    }

    fn invalidate_all(&mut self) {
        self.entries.clear();
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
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

pub fn run_lsp() -> ExitCode {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = stdout.lock();
    run_lsp_io(&mut reader, &mut writer)
}

fn run_lsp_io(reader: &mut impl BufRead, writer: &mut impl Write) -> ExitCode {
    let mut docs: HashMap<String, String> = HashMap::new();
    let mut workspace_roots: Vec<PathBuf> = Vec::new();
    let mut jixd_cache = JixdEvalCache::with_default_ttl();
    let mut shutdown_requested = false;

    while let Some(msg) = read_rpc_message(reader) {
        let method = msg.get("method").and_then(Json::as_str).unwrap_or("");
        let id = msg.get("id").cloned();

        match method {
            "initialize" => {
                workspace_roots = extract_workspace_roots(&msg);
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
                                "change": 1,
                                "save": true
                            },
                            "hoverProvider": true,
                            "definitionProvider": true,
                            "referencesProvider": true,
                            "renameProvider": {
                                "prepareProvider": true
                            },
                            "inlayHintProvider": true,
                            "documentSymbolProvider": true,
                            "documentFormattingProvider": true,
                            "workspaceSymbolProvider": true,
                            "codeActionProvider": true,
                            "completionProvider": {
                                "triggerCharacters": [".", ":"]
                            }
                        }
                    }
                });
                let _ = write_rpc_message(writer, &resp);
            }
            "initialized" | "$/cancelRequest" | "$/setTrace" => {}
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
                    workspace_roots.retain(|p| !removed_paths.contains(p));
                }
                if let Some(added) = msg.pointer("/params/event/added").and_then(Json::as_array) {
                    for f in added {
                        if let Some(uri) = f.get("uri").and_then(Json::as_str)
                            && let Some(p) = uri_to_path(uri)
                            && !workspace_roots.contains(&p)
                        {
                            workspace_roots.push(p);
                        }
                    }
                }
                jixd_cache.invalidate_all();
            }
            "workspace/didChangeWatchedFiles" => {
                if let Some(changes) = msg.pointer("/params/changes").and_then(Json::as_array)
                    && changes.iter().any(|c| {
                        c.get("uri")
                            .and_then(Json::as_str)
                            .is_some_and(should_invalidate_cache_for_uri)
                    })
                {
                    jixd_cache.invalidate_all();
                }
            }
            "shutdown" => {
                shutdown_requested = true;
                if let Some(req_id) = id {
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": Json::Null }),
                    );
                }
            }
            "exit" => {
                return if shutdown_requested {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                };
            }
            "textDocument/didOpen" => {
                if let Some(td) = msg.pointer("/params/textDocument")
                    && let (Some(uri), Some(text)) = (
                        td.get("uri").and_then(Json::as_str),
                        td.get("text").and_then(Json::as_str),
                    )
                {
                    docs.insert(uri.to_owned(), text.to_owned());
                    publish_diagnostics_for_doc(
                        writer,
                        &mut jixd_cache,
                        uri,
                        &workspace_roots,
                        text,
                    );
                }
            }
            "textDocument/didChange" => {
                if let Some(uri) = msg
                    .pointer("/params/textDocument/uri")
                    .and_then(Json::as_str)
                    && let Some(changes) = msg
                        .pointer("/params/contentChanges")
                        .and_then(Json::as_array)
                    && let Some(last) = changes.last()
                    && let Some(text) = last.get("text").and_then(Json::as_str)
                {
                    docs.insert(uri.to_owned(), text.to_owned());
                    publish_diagnostics_for_doc(
                        writer,
                        &mut jixd_cache,
                        uri,
                        &workspace_roots,
                        text,
                    );
                }
            }
            "textDocument/didSave" => {
                if let Some(uri) = msg
                    .pointer("/params/textDocument/uri")
                    .and_then(Json::as_str)
                {
                    if should_invalidate_cache_for_uri(uri) {
                        jixd_cache.invalidate_all();
                    }
                    if let Some(text) = msg.pointer("/params/text").and_then(Json::as_str) {
                        docs.insert(uri.to_owned(), text.to_owned());
                        publish_diagnostics_for_doc(
                            writer,
                            &mut jixd_cache,
                            uri,
                            &workspace_roots,
                            text,
                        );
                    }
                }
            }
            "textDocument/didClose" => {
                if let Some(uri) = msg
                    .pointer("/params/textDocument/uri")
                    .and_then(Json::as_str)
                {
                    docs.remove(uri);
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
                    let symbols = docs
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
                    let symbols = collect_workspace_symbols(&workspace_roots, &docs, query);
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
                    let edits = docs
                        .get(uri)
                        .map(|t| format_document_edits(t))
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
                    let items = build_completions_for_doc_cached(
                        &mut jixd_cache,
                        uri,
                        &workspace_roots,
                        docs.get(uri).map(String::as_str),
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
                    let hover = docs
                        .get(uri)
                        .and_then(|t| {
                            compute_hover_with_cache(
                                &mut jixd_cache,
                                uri,
                                &workspace_roots,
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
                    let loc = docs
                        .get(uri)
                        .and_then(|t| {
                            compute_definition_with_cache(
                                &mut jixd_cache,
                                uri,
                                &workspace_roots,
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
                    let refs = docs
                        .get(uri)
                        .map(|t| compute_references(uri, t, line, col, include_declaration))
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
                    let prep = docs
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
                    let resp = match docs
                        .get(uri)
                        .map(|t| compute_rename(uri, t, line, col, new_name))
                    {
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
                    let hints = docs
                        .get(uri)
                        .map(|t| {
                            let s_off = line_col_to_offset(t, start_line, start_col);
                            let e_off = line_col_to_offset(t, end_line, end_col);
                            compute_inlay_hints_for_doc(
                                &mut jixd_cache,
                                uri,
                                &workspace_roots,
                                t,
                                s_off,
                                e_off,
                            )
                        })
                        .unwrap_or_default();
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
                    let actions = docs
                        .get(uri)
                        .map(|t| {
                            let s_off = line_col_to_offset(t, start_line, start_col);
                            let e_off = line_col_to_offset(t, end_line, end_col);
                            compute_code_actions_for_doc(
                                &mut jixd_cache,
                                uri,
                                &workspace_roots,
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
            _ => {
                if let Some(req_id) = id {
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": Json::Null }),
                    );
                }
            }
        }
    }
    ExitCode::SUCCESS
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

fn write_rpc_message(writer: &mut impl Write, val: &Json) -> io::Result<()> {
    let body = serde_json::to_string(val).unwrap_or_default();
    write!(writer, "Content-Length: {}\r\n\r\n{}", body.len(), body)?;
    writer.flush()
}

#[cfg(test)]
fn collect_diagnostics(text: &str) -> Vec<Json> {
    let mut cache = JixdEvalCache::with_default_ttl();
    collect_diagnostics_for_doc(&mut cache, "", &[], text)
}

fn collect_diagnostics_for_doc(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    text: &str,
) -> Vec<Json> {
    let mut diags = Vec::new();
    match parse(text) {
        Err(err) => {
            diags.push(make_diag(text, err.span, &err.to_string(), 1));
        }
        Ok(ast) => {
            let interner = Interner::new();
            if let Err(cerr) = compile(&ast, text, &interner, 0, 0, &[]) {
                diags.push(make_diag(text, cerr.span, &cerr.message, 1));
            }
            for finding in crate::lint::lint_source(text) {
                diags.push(make_lint_diag(text, &finding));
            }
            for finding in
                collect_call_arg_findings_for_doc(cache, uri, workspace_roots, text, &ast)
            {
                diags.push(make_call_arg_diag(text, &finding));
            }
        }
    }
    diags
}

fn publish_diagnostics_for_doc(
    writer: &mut impl Write,
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    text: &str,
) {
    let diags = collect_diagnostics_for_doc(cache, uri, workspace_roots, text);
    let notif = json!({
        "jsonrpc": "2.0",
        "method": "textDocument/publishDiagnostics",
        "params": {
            "uri": uri,
            "diagnostics": diags
        }
    });
    let _ = write_rpc_message(writer, &notif);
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
    json!({
        "range": {
            "start": { "line": sl, "character": sc },
            "end": { "line": el, "character": ec }
        },
        "severity": severity,
        "code": finding.rule,
        "source": "jix-lint",
        "message": finding.message
    })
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
    compute_code_actions_for_doc(&mut cache, uri, &[], text, req_start, req_end)
}

fn compute_code_actions_for_doc(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    text: &str,
    req_start: usize,
    req_end: usize,
) -> Vec<Json> {
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let call_findings = collect_call_arg_findings_for_doc(cache, uri, workspace_roots, text, &ast);
    compute_code_actions_with_call_findings(uri, text, &ast, req_start, req_end, &call_findings)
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
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    collect_bindings(&ast, text)
        .into_iter()
        .map(|(name, span)| {
            let range = span_to_range_json(text, span.start as usize, span.end as usize);
            json!({
                "name": name,
                "kind": 13,
                "range": range,
                "selectionRange": range
            })
        })
        .collect()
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
        if let Some(mut stdin) = child.stdin.take()
            && stdin.write_all(text.as_bytes()).is_err()
        {
            let _ = child.wait();
            continue;
        }
        if let Ok(output) = child.wait_with_output()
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
                "(let __f = builtins.getFlake \"{esc}\"; __sys = builtins.currentSystem; __cfgs = __f.nixosConfigurations or {{}}; __hosts = builtins.attrNames __cfgs; __host = {host_sel}; in if (__f.legacyPackages or {{}}) ? ${{__sys}} then __f.legacyPackages.${{__sys}} else if ((__f.inputs.nixpkgs or {{}}).legacyPackages or {{}}) ? ${{__sys}} then __f.inputs.nixpkgs.legacyPackages.${{__sys}} else if __host != null && (__cfgs.${{__host}} or {{}}) ? pkgs then __cfgs.${{__host}}.pkgs else import <nixpkgs> {{}})"
            )),
            "lib" => Some(format!(
                "(let __f = builtins.getFlake \"{esc}\"; in if (__f.inputs.nixpkgs or {{}}) ? lib then __f.inputs.nixpkgs.lib else if __f ? lib then __f.lib else (import <nixpkgs> {{}}).lib)"
            )),
            "config" => Some(format!(
                "(let __f = builtins.getFlake \"{esc}\"; __cfgs = __f.nixosConfigurations or {{}}; __hosts = builtins.attrNames __cfgs; __host = {host_sel}; __hcfgs = __f.homeConfigurations or {{}}; __homes = builtins.attrNames __hcfgs; __home = {home_sel}; in if __host != null && (__cfgs.${{__host}} or {{}}) ? config then __cfgs.${{__host}}.config else if __home != null && (__hcfgs.${{__home}} or {{}}) ? config then __hcfgs.${{__home}}.config else throw \"config not found in flake\")"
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
        "(let __f = builtins.getFlake \"{esc}\"; __cfgs = __f.nixosConfigurations or {{}}; __hosts = builtins.attrNames __cfgs; __host = {host_sel}; __hcfgs = __f.homeConfigurations or {{}}; __homes = builtins.attrNames __hcfgs; __home = {home_sel}; __nixosOpts = if __host != null && (__cfgs.${{__host}} or {{}}) ? options then __cfgs.${{__host}}.options else null; __hmDirect = if __home != null && (__hcfgs.${{__home}} or {{}}) ? options then __hcfgs.${{__home}}.options else null; __hmSub = if __nixosOpts != null && (__nixosOpts ? home-manager) && ((__nixosOpts.home-manager.users.type or {{}}) ? getSubOptions) then (__nixosOpts.home-manager.users.type.getSubOptions []) else null; __hmOpts = if __hmDirect != null then __hmDirect else __hmSub; in if {pref} then (if __hmOpts != null then __hmOpts else __nixosOpts) else (if __nixosOpts != null then __nixosOpts else __hmOpts))"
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
    build_completions_for_doc_cached(&mut cache, uri, workspace_roots, text, line, col)
}

fn build_completions_for_doc_cached(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    text: Option<&str>,
    line: Option<usize>,
    col: Option<usize>,
) -> Vec<Json> {
    if let (Some(src), Some(l), Some(c)) = (text, line, col) {
        let off = line_col_to_offset(src, l, c);
        if is_after_builtins_dot(src, off) {
            return BUILTIN_DOCS
                .iter()
                .filter(|doc| doc.name != "builtins")
                .map(|doc| builtin_completion_item(doc, true))
                .collect();
        }

        let file_path = uri_to_path(uri);
        let (lsp_config, config_dir) = load_lsp_config(file_path.as_deref(), workspace_roots);
        let flake_ref = discover_flake_ref(
            file_path.as_deref(),
            workspace_roots,
            &lsp_config,
            config_dir.as_deref(),
        );
        let top_params = extract_top_level_params(src);
        let aliases = extract_local_aliases(src);

        // 1. Live attrset completions for flake / `hex` / `pkgs` / `lib` / `config` / aliased paths (`g.http.<Tab>`)
        if let Some(dot_ctx) = extract_dotted_completion_context(src, off) {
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
    }

    let mut items = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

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
) -> Option<String> {
    use std::os::unix::net::UnixStream;

    use crate::eval_daemon::{DaemonRequest, DaemonResponse};

    if !sock.exists() {
        return None;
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

    // Non-spawning liveness check first so we fail instantaneously if socket is stale
    if !matches!(
        send_quick(&DaemonRequest::Ping, Duration::from_millis(100)),
        Some(DaemonResponse::Pong { .. })
    ) {
        return None;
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
                None
            } else {
                Some(trimmed.to_owned())
            }
        }
        _ => None,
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
    let out = cache.get_or_eval(&key, || {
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
    let out = cache.get_or_eval(&key, || {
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

// --- Hover ---

#[cfg(test)]
fn compute_hover(uri: &str, text: &str, line: usize, col: usize) -> Option<Json> {
    let mut cache = JixdEvalCache::with_default_ttl();
    compute_hover_with_cache(&mut cache, uri, &[], text, line, col)
}

fn compute_hover_with_cache(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    text: &str,
    line: usize,
    col: usize,
) -> Option<Json> {
    let off = line_col_to_offset(text, line, col);
    let dotted = dotted_expr_at(text, off);
    let word = word_at(text, off)?;

    // 1. Qualified `builtins.<name>` documentation
    if let Some(expr_chain) = dotted
        && let Some(builtin_name) = expr_chain.strip_prefix("builtins.")
        && let Some(doc) = lookup_builtin_doc(builtin_name)
    {
        return Some(json!({
            "contents": {
                "kind": "markdown",
                "value": format_builtin_markdown(doc, true)
            }
        }));
    }

    let file_path = uri_to_path(uri);
    let (lsp_config, config_dir) = load_lsp_config(file_path.as_deref(), workspace_roots);
    let flake_ref = discover_flake_ref(
        file_path.as_deref(),
        workspace_roots,
        &lsp_config,
        config_dir.as_deref(),
    );
    let top_params = extract_top_level_params(text);
    let aliases = extract_local_aliases(text);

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
                return Some(json!({
                    "contents": {
                        "kind": "markdown",
                        "value": format!("{header}\n\n**Live (`jixd`):** {preview}")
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

    // 5. Local binding (with alias target, local lambda signature, and optional live `jixd` preview)
    if let Ok(ast) = parse(text) {
        for (name, span) in collect_bindings(&ast, text) {
            if name == word {
                let (bl, _) = offset_to_line_col(text, span.start as usize);
                let mut md = format!("`{name}` — defined at line {}", bl + 1);
                if let Some(target) = aliases.get(&name) {
                    let resolved = resolve_alias_chain(target, &aliases);
                    md.push_str(&format!(" *(alias for `{}`)*", resolved.join(".")));
                } else if let Some(formals) = extract_local_lambda_formals(text, &name) {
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
                }
                if let Some(rhs_expr) = find_binding_rhs_expr(&ast, text, &name)
                    && let Some(preview) = try_jixd_eval_preview_cached(cache, uri, &rhs_expr, 1000)
                {
                    md.push_str(&format!("\n\n**Live (`jixd`):** {preview}"));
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
    compute_definition_with_cache(&mut cache, uri, &[], text, line, col)
}

fn compute_definition_with_cache(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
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

    // 3. Local binding jump-to-definition for bare (non-attr-selected) identifiers
    //    (e.g. clicking `g` in `g.http.build` jumps to `let g = ...;`, while clicking `build`
    //    proceeds to live flake/`hex`/`pkgs` attribute go-to-definition first).
    if let (Some(w), Some(ast_ref)) = (word, ast.as_ref())
        && dotted == Some(w)
    {
        for (name, span) in collect_bindings(ast_ref, text) {
            if name == w {
                return Some(json!({
                    "uri": uri,
                    "range": span_to_range_json(text, span.start as usize, span.end as usize)
                }));
            }
        }
    }

    // 4. Live Go-to-Definition for flake / `hex` / `pkgs` / `lib` / aliased attributes via `jixd`
    //    (`builtins.unsafeGetAttrPos` / `meta.position` — jumps directly even into `/nix/store/...-source/`).
    let file_path = uri_to_path(uri);
    let (lsp_config, config_dir) = load_lsp_config(file_path.as_deref(), workspace_roots);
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

    // 5. Live Go-to-Definition for NixOS / Home-Manager option declarations via `jixd`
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

    // 6. Fallback local binding lookup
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

// --- Lexical References (`textDocument/references`) ---

fn compute_references(
    uri: &str,
    text: &str,
    line: usize,
    col: usize,
    include_declaration: bool,
) -> Vec<Json> {
    let Ok(ast) = parse(text) else {
        return Vec::new();
    };
    let off = line_col_to_offset(text, line, col);
    let scopes = analyze_scopes(&ast, text);
    let Some(target_occ) = scopes.find_occurrence_at(off) else {
        return Vec::new();
    };
    let sym_id = target_occ.symbol_id;

    let mut spans: Vec<Span> = scopes
        .occurrences
        .iter()
        .filter(|occ| {
            occ.symbol_id == sym_id && (include_declaration || occ.kind != OccurrenceKind::Decl)
        })
        .map(|occ| occ.span)
        .collect();
    spans.sort_by_key(|sp| (sp.start, sp.end));
    spans.dedup();

    spans
        .into_iter()
        .map(|sp| {
            json!({
                "uri": uri,
                "range": span_to_range_json(text, sp.start as usize, sp.end as usize)
            })
        })
        .collect()
}

// --- Safe Rename (`textDocument/prepareRename` & `textDocument/rename`) ---

fn compute_prepare_rename(text: &str, line: usize, col: usize) -> Option<Json> {
    let ast = parse(text).ok()?;
    let off = line_col_to_offset(text, line, col);
    let scopes = analyze_scopes(&ast, text);
    let occ = scopes.find_occurrence_at(off)?;
    let sym = &scopes.symbols[occ.symbol_id];
    Some(json!({
        "range": span_to_range_json(text, occ.span.start as usize, occ.span.end as usize),
        "placeholder": sym.name
    }))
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

fn compute_rename(
    uri: &str,
    text: &str,
    line: usize,
    col: usize,
    new_name: &str,
) -> Result<Option<Json>, String> {
    if !is_bare_nix_attr_ident(new_name) {
        return Err(format!("invalid Nix identifier `{new_name}`"));
    }
    let Ok(ast) = parse(text) else {
        return Ok(None);
    };
    let off = line_col_to_offset(text, line, col);
    let scopes = analyze_scopes(&ast, text);
    let Some(target_occ) = scopes.find_occurrence_at(off) else {
        return Ok(None);
    };
    let sym_id = target_occ.symbol_id;
    let sym = &scopes.symbols[sym_id];

    if sym.name == new_name {
        return Ok(Some(json!({ "changes": {} })));
    }

    let mut raw_edits: Vec<(usize, usize, String)> = Vec::new();
    let mut inherit_self_groups: HashMap<usize, (Span, HashSet<Span>)> = HashMap::new();
    let mut inherit_decl_handled = false;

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
                        let replacement =
                            rewrite_inherit_binding(&ast, text, binding_idx, &removed, &expanded);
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
        Expr::Select { .. } => None,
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
                local_types.insert(name, ty.clone());
                let pos_off = sp.end as usize;
                if pos_off >= req_start && pos_off <= req_end {
                    let (line, character) = offset_to_line_col(text, pos_off);
                    hints.push(json!({
                        "position": { "line": line, "character": character },
                        "label": format!(": {ty}"),
                        "kind": 1,
                        "paddingLeft": false,
                        "paddingRight": false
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

fn compute_inlay_hints_for_doc(
    cache: &mut JixdEvalCache,
    uri: &str,
    workspace_roots: &[PathBuf],
    text: &str,
    req_start: usize,
    req_end: usize,
) -> Vec<Json> {
    let file_path = uri_to_path(uri);
    let (lsp_config, config_dir) = load_lsp_config(file_path.as_deref(), workspace_roots);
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

    compute_inlay_hints_with_preview_fn(text, req_start, req_end, &mut preview_fn)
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
            .filter(|d| d.get("source").and_then(Json::as_str) == Some("jix-lsp"))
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
                .pointer("/result/capabilities/inlayHintProvider")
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
}
