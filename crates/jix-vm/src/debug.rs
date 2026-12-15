//! Interactive evaluator debugging support (`jix eval --debugger`).
//!
//! Zero overhead when `vm.debug_mode == false` (single predicted-not-taken bool check
//! in `run_chunk`, zero heap allocations). When enabled, tracks live call frames,
//! snapshots the full call stack and captured parameter/local bindings on runtime
//! errors (before unwinding `reg_stack`), and allows evaluating arbitrary Nix
//! expressions inside any captured frame's lexical scope.

use std::fmt::Write as _;
use std::rc::Rc;

use jix_arena::{FxHashMap, Interner, StringId};
use jix_ir::{Chunk, ChunkId, Op, ParamSpec};
use jix_syntax::Span;
use jix_value::{ThunkClaim, Value, ValueTag};

use crate::builtins::BuiltinId;
use crate::error::{EvalError, RuntimeErrorKind};
use crate::source::SourceId;
use crate::vm::{FrameUpvalues, Vm};

/// Maximum number of captured frames preserved in `Vm::last_debug_trace`.
const MAX_DEBUG_TRACE_FRAMES: usize = 256;
/// Maximum number of live frames (including tail-call frames) kept on `Vm::debug_frames`.
const MAX_TAIL_DEBUG_FRAMES: usize = 64;

/// A live or captured VM call frame for interactive debugging.
#[derive(Clone, Debug)]
pub struct DebugFrame {
    pub chunk_id: ChunkId,
    pub source_id: SourceId,
    pub span: Span,
    pub fn_name: String,
    pub reg_base: usize,
    pub locals: Vec<(String, Value)>,
}

impl Vm {
    /// Enable interactive debug frame tracking on this VM.
    pub fn enable_debug_mode(&mut self) {
        self.debug_mode = true;
    }

    /// Set whether interactive debug frame tracking is active.
    pub fn set_debug_mode(&mut self, enabled: bool) {
        self.debug_mode = enabled;
        if !enabled {
            self.debug_frames.clear();
        }
    }

    /// Return the captured call stack from the most recent runtime error
    /// (innermost frame at index `0`, outermost at the end).
    pub fn debug_trace(&self) -> &[DebugFrame] {
        &self.last_debug_trace
    }

    /// Clear any previously captured error stack trace.
    pub fn clear_debug_trace(&mut self) {
        self.last_debug_trace.clear();
    }

    #[inline(never)]
    pub(crate) fn debug_enter_frame(
        &mut self,
        chunk_id: ChunkId,
        source_id: SourceId,
        reg_base: usize,
        is_root: bool,
    ) -> usize {
        let saved_len = self.debug_frames.len();
        let ch = &self.chunks[chunk_id as usize];
        let fn_name = format_debug_fn_name(ch, &self.interner, is_root);
        self.debug_frames.push(DebugFrame {
            chunk_id,
            source_id,
            span: ch.span,
            fn_name,
            reg_base,
            locals: Vec::new(),
        });
        saved_len
    }

    #[inline(never)]
    pub(crate) fn debug_update_call_span(&mut self, source_id: SourceId, span: Span) {
        if span != Span::default()
            && let Some(caller) = self.debug_frames.last_mut()
            && caller.source_id == source_id
        {
            caller.span = span;
        }
    }

    /// Record a tail-call transition BEFORE `reg_stack[base..]` is overwritten with the
    /// callee's registers. Preserves caller frames + locals up to `MAX_TAIL_DEBUG_FRAMES`
    /// with zero Rust call-stack growth.
    #[inline(never)]
    pub(crate) fn debug_on_tail_call(
        &mut self,
        next_chunk: ChunkId,
        next_source_id: SourceId,
        call_span: Span,
    ) {
        if self.debug_frames.len() < MAX_TAIL_DEBUG_FRAMES {
            if let Some(prev) = self.debug_frames.last() {
                let prev_chunk = prev.chunk_id;
                let prev_base = prev.reg_base;
                let prev_locals = self.snapshot_frame_locals(prev_chunk, prev_base);
                let prev_mut = self.debug_frames.last_mut().unwrap();
                if call_span != Span::default() {
                    prev_mut.span = call_span;
                }
                prev_mut.locals = prev_locals;
                let reg_base = prev_base;
                let ch = &self.chunks[next_chunk as usize];
                let fn_name = format_debug_fn_name(ch, &self.interner, false);
                self.debug_frames.push(DebugFrame {
                    chunk_id: next_chunk,
                    source_id: next_source_id,
                    span: ch.span,
                    fn_name,
                    reg_base,
                    locals: Vec::new(),
                });
            }
        } else if let Some(top) = self.debug_frames.last_mut() {
            let ch = &self.chunks[next_chunk as usize];
            if top.chunk_id != next_chunk {
                top.fn_name = format_debug_fn_name(ch, &self.interner, false);
                top.chunk_id = next_chunk;
            }
            top.source_id = next_source_id;
            top.span = ch.span;
            top.locals.clear();
        }
    }

    /// Called right before `reg_stack.truncate(base)` when exiting `run_chunk` in debug mode.
    /// On the deepest error frame (while every active frame's registers are still live on
    /// `reg_stack`), snapshots all frames into `self.last_debug_trace` (innermost-first).
    #[inline(never)]
    pub(crate) fn debug_exit_frame(&mut self, result: &Result<Value, EvalError>, saved_len: usize) {
        if let Err(err) = result
            && self.last_debug_trace.is_empty()
            && !self.debug_frames.is_empty()
        {
            let (err_source_id, err_span) = err.span_and_source();
            let total = self.debug_frames.len();
            let count = total.min(MAX_DEBUG_TRACE_FRAMES);
            let start_idx = total - count;
            let mut snapshot = Vec::with_capacity(count);

            for (pos, idx) in (start_idx..total).rev().enumerate() {
                let raw_frame = &self.debug_frames[idx];
                let mut frame = raw_frame.clone();
                if pos == 0 && err_source_id == frame.source_id && err_span != Span::default() {
                    frame.span = err_span;
                }
                // Frames superseded in-place by a tail call share `reg_base` with the next
                // frame and already had their `locals` snapshotted before overwrite.
                let tail_overwritten = self
                    .debug_frames
                    .get(idx + 1)
                    .is_some_and(|next| next.reg_base == frame.reg_base);
                if !tail_overwritten {
                    frame.locals = self.snapshot_frame_locals(frame.chunk_id, frame.reg_base);
                }
                snapshot.push(frame);
            }
            self.last_debug_trace = snapshot;
        }
        self.debug_frames.truncate(saved_len);
    }

    /// Record an unwinding thunk frame when `force()` fails after `run_chunk` already
    /// returned an inner thunk (e.g. direct thunk cycles like `let x = x; in x` or
    /// `rec { a = b; b = a; }.a`).
    #[inline(never)]
    pub(crate) fn debug_record_thunk_unwind(&mut self, chunk_id: ChunkId) {
        if chunk_id == self.call1_thunk_chunk
            || chunk_id == self.call2_thunk_chunk
            || chunk_id == self.select_attr_thunk_chunk
        {
            return;
        }
        if self.last_debug_trace.len() >= MAX_DEBUG_TRACE_FRAMES {
            return;
        }
        let ch = &self.chunks[chunk_id as usize];
        let frame = DebugFrame {
            chunk_id,
            source_id: ch.source_id,
            span: ch.span,
            fn_name: format_debug_fn_name(ch, &self.interner, false),
            reg_base: 0,
            locals: Vec::new(),
        };
        let insert_idx = self
            .last_debug_trace
            .len()
            .saturating_sub(self.debug_frames.len());
        self.last_debug_trace.insert(insert_idx, frame);
    }

    /// Snapshot parameter and formal bindings from a live frame's register window.
    fn snapshot_frame_locals(&self, chunk_id: ChunkId, reg_base: usize) -> Vec<(String, Value)> {
        let Some(chunk) = self.chunks.get(chunk_id as usize) else {
            return Vec::new();
        };
        let reg_end = (reg_base + chunk.num_regs as usize).min(self.reg_stack.len());
        if reg_base >= reg_end {
            return Vec::new();
        }
        let regs = &self.reg_stack[reg_base..reg_end];
        let mut locals = Vec::new();

        match &chunk.param {
            Some(ParamSpec::Simple(sym)) => {
                if let Some(&val) = regs.first() {
                    locals.push((self.interner.resolve(*sym).to_owned(), val));
                }
            }
            Some(ParamSpec::Pattern { bind, formals, .. }) => {
                let arg_val = regs.first().copied();
                if let (Some(bsym), Some(val)) = (bind, arg_val) {
                    locals.push((self.interner.resolve(*bsym).to_owned(), val));
                }
                let arg_aid = arg_val.and_then(|v| v.as_attrset());
                for formal in formals {
                    let val_opt = arg_aid
                        .and_then(|aid| self.heap.attrset_get(aid, formal.name))
                        .or_else(|| {
                            find_formal_register(chunk, self.chunk_code(chunk.id), formal.name)
                                .and_then(|r| regs.get(r as usize).copied())
                        });
                    if let Some(v) = val_opt {
                        locals.push((self.interner.resolve(formal.name).to_owned(), v));
                    }
                }
                if locals.is_empty()
                    && let Some(val) = arg_val
                {
                    locals.push(("<arg>".to_owned(), val));
                }
            }
            None => {}
        }

        locals
    }

    /// Evaluate an arbitrary Nix expression in the captured scope of debug frame `frame_idx`.
    ///
    /// Frame locals are bound via per-chunk lexical `chunk_scopes` (matching `scopedImport`),
    /// so VM globals are never mutated and errors during inspection never overwrite
    /// `self.last_debug_trace`.
    pub fn eval_in_debug_frame(
        &mut self,
        frame_idx: usize,
        expr: &str,
    ) -> Result<Value, EvalError> {
        let frame = self.last_debug_trace.get(frame_idx).ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::Other,
                format!(
                    "debug frame #{frame_idx} out of range (have {} frame(s))",
                    self.last_debug_trace.len()
                ),
                0,
                Span::default(),
            )
        })?;
        let locals_snapshot = frame.locals.clone();

        let mut extra_names: Vec<StringId> = Vec::with_capacity(locals_snapshot.len());
        let mut scope_map: FxHashMap<StringId, Value> = FxHashMap::default();
        for (name, val) in locals_snapshot {
            if is_valid_nix_ident(&name) {
                let sym = self.interner.intern(&name);
                extra_names.push(sym);
                scope_map.insert(sym, val);
            }
        }

        let source_id = self
            .sources
            .add(format!("<debugger:#{frame_idx}>"), None, expr.to_owned());

        let saved_debug_mode = self.debug_mode;
        self.debug_mode = false;

        let result = (|| {
            let base_chunk_before = self.chunks.len();
            let chunk_id = self.compile_source(source_id, &extra_names, None)?;
            if !scope_map.is_empty() {
                let rc = Rc::new(scope_map);
                if self.chunk_scopes.len() < self.chunks.len() {
                    self.chunk_scopes.resize(self.chunks.len(), None);
                }
                for slot in &mut self.chunk_scopes[base_chunk_before..self.chunks.len()] {
                    *slot = Some(Rc::clone(&rc));
                }
            }
            let val = self.run_chunk(chunk_id, FrameUpvalues::None, None)?;
            self.force(val)
        })();

        self.debug_mode = saved_debug_mode;
        result
    }

    /// Evaluate a Nix expression in the VM's top-level scope without disturbing
    /// `self.last_debug_trace` (used when no runtime frames were captured).
    pub fn eval_in_debug_global(&mut self, expr: &str) -> Result<Value, EvalError> {
        let saved_debug_mode = self.debug_mode;
        self.debug_mode = false;
        let res = self.eval_str_named("<debugger>", expr);
        self.debug_mode = saved_debug_mode;
        res
    }

    /// Format a `Value` during a debug session without overwriting `last_debug_trace` if
    /// forcing raises an error.
    pub fn format_value_in_debug(&mut self, val: Value, strict: bool) -> Result<String, EvalError> {
        let saved_debug_mode = self.debug_mode;
        self.debug_mode = false;
        let res = self.format_value(val, strict);
        self.debug_mode = saved_debug_mode;
        res
    }

    /// Render a safe, concise, non-forcing summary of `val` for `:locals` display.
    ///
    /// Unwraps already-evaluated thunks without triggering evaluation on unevaluated or
    /// cyclic thunks, and truncates large lists/attrsets so huge scopes (like `pkgs`) stay
    /// readable and instantaneous.
    pub fn format_debug_local_value(&mut self, val: Value) -> String {
        let mut cur = val;
        for _ in 0..8 {
            let Some(tid) = cur.as_thunk() else {
                break;
            };
            match self.heap.try_claim_thunk_unsync(tid, self.thread_id) {
                ThunkClaim::AlreadyEvaluated(v) => {
                    cur = v;
                }
                ThunkClaim::Claimed { .. } => {
                    self.heap.reset_thunk_on_error_unsync(tid);
                    return "<thunk (unevaluated)>".to_owned();
                }
                ThunkClaim::Cycle | ThunkClaim::Blackholed => {
                    return "<thunk (evaluating)>".to_owned();
                }
                ThunkClaim::Contended => {
                    return "<thunk>".to_owned();
                }
            }
        }
        self.format_shallow_preview(cur, 0)
    }

    fn format_shallow_preview(&self, val: Value, depth: usize) -> String {
        match val.tag() {
            ValueTag::Null => "null".to_owned(),
            ValueTag::Bool => if val.as_bool().unwrap() {
                "true"
            } else {
                "false"
            }
            .to_owned(),
            ValueTag::Int => self.heap.get_int(val).unwrap().to_string(),
            ValueTag::Float => format!("{}", val.as_float().unwrap()),
            ValueTag::String => {
                let (sid, _) = self.heap.get_string(val).unwrap();
                let s = self.interner.resolve(sid);
                if s.len() > 100 {
                    let preview: String = s.chars().take(97).collect();
                    format!("{preview:?}... ({} bytes)", s.len())
                } else {
                    format!("{s:?}")
                }
            }
            ValueTag::Path => self.heap.path(val.as_path().unwrap()).to_owned(),
            ValueTag::List => {
                let items = self.heap.list(val.as_list().unwrap());
                if items.is_empty() {
                    return "[ ]".to_owned();
                }
                if depth >= 1 || items.len() > 6 {
                    return format!("[ <{} elements> ]", items.len());
                }
                let mut out = String::from("[ ");
                for (i, &item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    out.push_str(&self.format_shallow_preview(item, depth + 1));
                }
                out.push_str(" ]");
                out
            }
            ValueTag::AttrSet => {
                let aid = val.as_attrset().unwrap();
                let keys = self.heap.attrset_keys(aid);
                if keys.is_empty() {
                    return "{ }".to_owned();
                }
                let vals = self.heap.attrset_values(aid);
                if depth >= 1 || keys.len() > 6 {
                    let mut names: Vec<&str> =
                        keys.iter().map(|&k| self.interner.resolve(k)).collect();
                    names.sort_unstable();
                    let sample: Vec<&str> = names.iter().copied().take(5).collect();
                    let ellipsis = if names.len() > 5 { ", ..." } else { "" };
                    return format!(
                        "{{ <{} attrs>: {}{ellipsis} }}",
                        names.len(),
                        sample.join(", ")
                    );
                }
                let mut pairs: Vec<(&str, Value)> = keys
                    .iter()
                    .zip(vals.iter())
                    .map(|(&k, &v)| (self.interner.resolve(k), v))
                    .collect();
                pairs.sort_by_key(|&(k, _)| k);
                let mut out = String::from("{ ");
                for (k, v) in pairs {
                    let _ = write!(out, "{k} = {}; ", self.format_shallow_preview(v, depth + 1));
                }
                out.push('}');
                out
            }
            ValueTag::Closure => {
                let cid = val.as_closure().unwrap();
                let chunk_id = self.heap.closure_chunk(cid);
                if let Some(ch) = self.chunks.get(chunk_id as usize) {
                    format!("<{}>", format_debug_fn_name(ch, &self.interner, false))
                } else {
                    "<lambda>".to_owned()
                }
            }
            ValueTag::Builtin => {
                let (raw_id, partial) = val.as_builtin().unwrap();
                if let Some(bid) = BuiltinId::from_u16(raw_id) {
                    if partial.is_some() {
                        format!("<builtin '{}' (partial)>", bid.name())
                    } else {
                        format!("<builtin '{}'>", bid.name())
                    }
                } else {
                    "<builtin>".to_owned()
                }
            }
            ValueTag::Thunk => "<thunk>".to_owned(),
        }
    }
}

fn find_formal_register(chunk: &Chunk, code: &[Op], key: StringId) -> Option<u16> {
    for c in &chunk.constants {
        if let jix_ir::Constant::FormalTable(entries) = c
            && let Ok(idx) = entries.binary_search_by_key(&key, |e| e.name)
        {
            return Some(entries[idx].dst_reg);
        }
    }
    for &op in code {
        match op {
            Op::SelectAttrOrJump { dst, key: k, .. } | Op::RequireAttr { dst, key: k, .. }
                if k == key =>
            {
                return Some(dst);
            }
            _ => {}
        }
    }
    None
}

fn format_debug_fn_name(chunk: &Chunk, interner: &Interner, is_root: bool) -> String {
    if let Some(sym) = chunk.name {
        return interner.resolve(sym).to_owned();
    }
    match &chunk.param {
        Some(ParamSpec::Simple(sym)) => format!("lambda ({}: ...)", interner.resolve(*sym)),
        Some(ParamSpec::Pattern {
            bind,
            formals,
            ellipsis,
        }) => {
            let mut parts: Vec<String> = formals
                .iter()
                .take(4)
                .map(|f| {
                    let n = interner.resolve(f.name);
                    if f.has_default {
                        format!("{n} ? ...")
                    } else {
                        n.to_owned()
                    }
                })
                .collect();
            if formals.len() > 4 || *ellipsis {
                parts.push("...".to_owned());
            }
            let pat = format!("{{ {} }}", parts.join(", "));
            if let Some(bsym) = bind {
                format!("{pat} @ {}", interner.resolve(*bsym))
            } else {
                pat
            }
        }
        None => {
            if is_root {
                "<top-level>".to_owned()
            } else {
                "<thunk>".to_owned()
            }
        }
    }
}

fn is_valid_nix_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '\''))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_mode_disabled_captures_nothing() {
        let mut vm = Vm::new();
        assert!(!vm.debug_mode);
        let err = vm
            .eval_str(r#"let f = x: throw "boom"; in f 42"#)
            .unwrap_err();
        assert!(matches!(
            err,
            EvalError::Runtime {
                kind: RuntimeErrorKind::Thrown,
                ..
            }
        ));
        assert!(vm.debug_frames.is_empty());
        assert!(vm.last_debug_trace.is_empty());
    }

    #[test]
    fn debug_mode_captures_nested_frames_and_locals_on_error() {
        let mut vm = Vm::new();
        vm.enable_debug_mode();
        let src = r#"
let
  inner = y: throw "boom";
  outer = x: inner (x + 1);
in outer 41
"#;
        let err = vm.eval_str(src).unwrap_err();
        assert!(matches!(
            err,
            EvalError::Runtime {
                kind: RuntimeErrorKind::Thrown,
                ..
            }
        ));
        assert!(vm.debug_frames.is_empty());

        let trace = vm.debug_trace();
        assert!(
            trace.len() >= 3,
            "expected inner + outer + top-level frames, got {}",
            trace.len()
        );
        assert!(
            trace[0].fn_name.contains('y'),
            "frame 0: {}",
            trace[0].fn_name
        );
        assert!(
            trace[1].fn_name.contains('x'),
            "frame 1: {}",
            trace[1].fn_name
        );

        // Evaluate expressions in frame 0 (`y = 42`) and frame 1 (`x = 41`).
        let y_val = vm.eval_in_debug_frame(0, "y + 10").unwrap();
        assert_eq!(vm.format_value(y_val, true).unwrap(), "52");

        let x_val = vm.eval_in_debug_frame(1, "x * 2").unwrap();
        assert_eq!(vm.format_value(x_val, true).unwrap(), "82");

        // Error inside `eval_in_debug_frame` must NOT clobber `last_debug_trace`.
        let trace_len_before = vm.debug_trace().len();
        assert!(
            vm.eval_in_debug_frame(0, r#"throw "inspect error""#)
                .is_err()
        );
        assert_eq!(vm.debug_trace().len(), trace_len_before);
        assert!(vm.debug_mode);
    }

    #[test]
    fn debug_mode_captures_pattern_lambda_formals_and_defaults() {
        let mut vm = Vm::new();
        vm.enable_debug_mode();
        let src = r#"
let
  build = { name, count ? 7, ... } @ args:
    assert count == 999;
    name;
in build { name = "widget"; extra = true; }
"#;
        let err = vm.eval_str(src).unwrap_err();
        assert!(matches!(
            err,
            EvalError::Runtime {
                kind: RuntimeErrorKind::AssertionFailed,
                ..
            }
        ));

        let trace = vm.debug_trace();
        assert!(!trace.is_empty());
        let names: Vec<&str> = trace[0].locals.iter().map(|(n, _)| n.as_str()).collect();
        assert!(names.contains(&"args"), "locals: {names:?}");
        assert!(names.contains(&"name"), "locals: {names:?}");
        assert!(names.contains(&"count"), "locals: {names:?}");

        let name_val = vm.eval_in_debug_frame(0, "name").unwrap();
        assert_eq!(vm.format_value(name_val, true).unwrap(), "\"widget\"");

        let count_val = vm.eval_in_debug_frame(0, "count + 3").unwrap();
        assert_eq!(vm.format_value(count_val, true).unwrap(), "10");

        let extra_val = vm.eval_in_debug_frame(0, "args.extra").unwrap();
        assert_eq!(vm.format_value(extra_val, true).unwrap(), "true");
    }

    #[test]
    fn debug_mode_captures_infinite_recursion_cycle_and_tail_loop() {
        // Direct thunk blackhole cycle
        let mut vm = Vm::new();
        vm.enable_debug_mode();
        let err = vm.eval_str("rec { a = b; b = a; }.a").unwrap_err();
        assert!(matches!(
            err,
            EvalError::Runtime {
                kind: RuntimeErrorKind::InfiniteRecursion,
                ..
            }
        ));
        assert!(
            !vm.debug_trace().is_empty(),
            "expected non-empty debug trace on thunk cycle"
        );

        // Strict tail-recursive infinite loop (forces `n` each iteration)
        let err2 = vm
            .eval_str("let loop = n: if n < 0 then 0 else loop (n + 1); in loop 0")
            .unwrap_err();
        assert!(matches!(
            err2,
            EvalError::Runtime {
                kind: RuntimeErrorKind::InfiniteRecursion,
                ..
            }
        ));
        assert!(!vm.debug_trace().is_empty());
        let n_val = vm.eval_in_debug_frame(0, "n > 0").unwrap();
        assert_eq!(n_val.as_bool(), Some(true));
    }

    #[test]
    fn debug_mode_try_eval_does_not_leak_caught_trace() {
        let mut vm = Vm::new();
        vm.enable_debug_mode();
        let src = r#"
let
  ignored = builtins.tryEval (throw "caught");
  realFail = z: if ignored.success then 0 else throw "uncaught";
in realFail 123
"#;
        let err = vm.eval_str(src).unwrap_err();
        assert!(err.to_string().contains("uncaught"));
        let z_val = vm.eval_in_debug_frame(0, "z").unwrap();
        assert_eq!(vm.format_value(z_val, true).unwrap(), "123");
    }

    #[test]
    fn debug_frame_out_of_bounds_returns_error() {
        let mut vm = Vm::new();
        vm.enable_debug_mode();
        let _ = vm.eval_str(r#"throw "err""#).unwrap_err();
        let err = vm.eval_in_debug_frame(999, "1 + 1").unwrap_err();
        assert!(err.to_string().contains("out of range"));
    }
}
