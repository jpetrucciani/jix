//! Integrated Nix Language Server (`jix lsp`, JSON-RPC 2.0 over stdio).
//!
//! Powered directly by `jix-syntax` and `jix-ir`:
//! - Real-time parse & compile diagnostics (`publishDiagnostics`)
//! - Completions for 120+ Nix builtins (with signatures & docs), globals, keywords, and local bindings
//! - Rich hover documentation for `builtins.<name>`, top-level builtins, local bindings, and live `jixd` preview
//! - Document symbols outline (`let` & attrset bindings)
//! - Workspace-wide symbol search (`workspace/symbol`) across `.nix` files
//! - Go-to-definition for local bindings, relative `.nix` imports, and flake inputs (`flake.nix` <-> `flake.lock`)
//! - Document formatting (`textDocument/formatting`) via `nixfmt`/`nixpkgs-fmt`/`alejandra` or safe built-in formatter

use std::collections::{HashMap, HashSet};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};

use jix_arena::Interner;
use jix_ir::{GLOBAL_NAMES, compile};
use jix_syntax::{Ast, AttrSegment, Binding, Expr, ExprId, Param, Span, StringPart, parse};
use serde_json::{Value as Json, json};

const NIX_KEYWORDS: &[&str] = &[
    "assert", "else", "if", "in", "inherit", "let", "or", "rec", "then", "with",
];

const MAX_WORKSPACE_FILES: usize = 500;
const MAX_WORKSPACE_SYMBOLS: usize = 500;
const MAX_WORKSPACE_FILE_BYTES: u64 = 2 * 1024 * 1024;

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
                            "textDocumentSync": 1,
                            "hoverProvider": true,
                            "definitionProvider": true,
                            "documentSymbolProvider": true,
                            "documentFormattingProvider": true,
                            "workspaceSymbolProvider": true,
                            "completionProvider": {
                                "triggerCharacters": [".", ":"]
                            }
                        }
                    }
                });
                let _ = write_rpc_message(writer, &resp);
            }
            "initialized" => {}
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
                    publish_diagnostics(writer, uri, text);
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
                    publish_diagnostics(writer, uri, text);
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
                    let items = build_completions_at(docs.get(uri).map(String::as_str), line, col);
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
                        .and_then(|t| compute_hover(uri, t, line, col))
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
                        .and_then(|t| compute_definition(uri, t, line, col))
                        .unwrap_or(Json::Null);
                    let _ = write_rpc_message(
                        writer,
                        &json!({ "jsonrpc": "2.0", "id": req_id, "result": loc }),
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

fn publish_diagnostics(writer: &mut impl Write, uri: &str, text: &str) {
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
        }
    }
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

fn build_completions_at(text: Option<&str>, line: Option<usize>, col: Option<usize>) -> Vec<Json> {
    if let (Some(src), Some(l), Some(c)) = (text, line, col) {
        let off = line_col_to_offset(src, l, c);
        if is_after_builtins_dot(src, off) {
            return BUILTIN_DOCS
                .iter()
                .filter(|doc| doc.name != "builtins")
                .map(|doc| builtin_completion_item(doc, true))
                .collect();
        }
    }

    let mut items = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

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
        "let __jix_v = ({value_expr}); __jix_ty = builtins.typeOf __jix_v; __jix_isDrv = __jix_ty == \"set\" && (__jix_v.type or null) == \"derivation\"; in if __jix_isDrv then \"derivation `\" + (__jix_v.name or \"?\") + \"`\" + (if (__jix_v.meta.description or \"\") != \"\" then \" — \" + __jix_v.meta.description else \"\") else if __jix_ty == \"set\" then \"attrset (\" + toString (builtins.length (builtins.attrNames __jix_v)) + \" attrs)\" else if __jix_ty == \"lambda\" then \"function\" else if __jix_ty == \"list\" then \"list (\" + toString (builtins.length __jix_v) + \" items)\" else __jix_ty + \": \" + builtins.toJSON __jix_v"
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
fn try_jixd_eval_preview(uri: &str, value_expr: &str) -> Option<String> {
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    use crate::eval_daemon::{DaemonRequest, DaemonResponse, default_socket_path};

    let sock = default_socket_path();
    if !sock.exists() {
        return None;
    }

    let send_quick = |req: &DaemonRequest, timeout: Duration| -> Option<DaemonResponse> {
        let mut stream = UnixStream::connect(&sock).ok()?;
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

    let expr = build_live_preview_expr(value_expr);
    let req = DaemonRequest::Eval {
        cwd: uri_to_cwd(uri),
        target: None,
        expr: Some(expr),
        strict: false,
        json: false,
        raw: true,
        include: Vec::new(),
        nix_args: Vec::new(),
        nix_argstrs: Vec::new(),
        options: Vec::new(),
        override_inputs: Vec::new(),
    };

    match send_quick(&req, Duration::from_millis(500)) {
        Some(DaemonResponse::EvalResult {
            ok: true, stdout, ..
        }) => {
            let trimmed = stdout.trim();
            if trimmed.is_empty() {
                None
            } else {
                let preview: String = trimmed.chars().take(240).collect();
                Some(preview)
            }
        }
        _ => None,
    }
}

#[cfg(not(unix))]
fn try_jixd_eval_preview(_uri: &str, _value_expr: &str) -> Option<String> {
    None
}

// --- Hover ---

fn compute_hover(uri: &str, text: &str, line: usize, col: usize) -> Option<Json> {
    let off = line_col_to_offset(text, line, col);
    let dotted = dotted_expr_at(text, off);
    let word = word_at(text, off)?;

    // 1. Live hover for `pkgs.<attr>` (when `jixd` is running)
    if let Some(expr_chain) = dotted
        && let Some(attr_rest) = expr_chain.strip_prefix("pkgs.")
        && !attr_rest.is_empty()
    {
        let pkgs_expr = format!("(import <nixpkgs> {{}}).{attr_rest}");
        if let Some(preview) = try_jixd_eval_preview(uri, &pkgs_expr) {
            return Some(json!({
                "contents": {
                    "kind": "markdown",
                    "value": format!("**`{expr_chain}`**\n\n**Live (`jixd`):** {preview}")
                }
            }));
        }
    }

    // 2. Qualified `builtins.<name>` documentation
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

    // 3. Top-level builtin documentation (only when not selecting an attribute off another expr)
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

    // 4. Local binding (with optional live evaluated preview via `jixd`)
    if let Ok(ast) = parse(text) {
        for (name, span) in collect_bindings(&ast, text) {
            if name == word {
                let (bl, _) = offset_to_line_col(text, span.start as usize);
                let mut md = format!("`{name}` — defined at line {}", bl + 1);
                if let Some(rhs_expr) = find_binding_rhs_expr(&ast, text, &name)
                    && let Some(preview) = try_jixd_eval_preview(uri, &rhs_expr)
                {
                    md.push_str(&format!("\n\n**Live (`jixd`):** {preview}"));
                }
                return Some(json!({
                    "contents": { "kind": "markdown", "value": md }
                }));
            }
        }
    }

    // 5. Bare non-top-level builtin fallback (e.g. inside `with builtins;`)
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

fn compute_definition(uri: &str, text: &str, line: usize, col: usize) -> Option<Json> {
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

    // 3. Local binding jump-to-definition
    let word = word_at(text, off)?;
    let ast = ast?;
    for (name, span) in collect_bindings(&ast, text) {
        if name == word {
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
}
