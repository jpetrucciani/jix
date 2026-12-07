//! Interactive evaluator debugger (`jix eval --debugger`).
//!
//! When an evaluation error occurs under `jix eval --debugger`, renders the `ariadne`
//! diagnostic and drops into a `rustyline` session (`jix-dbg> `) where users can inspect
//! the captured call stack (`:bt`), navigate frames (`:up`, `:down`, `:frame <N>`),
//! view captured bindings (`:locals` / `:env`), and evaluate arbitrary Nix expressions
//! inside the selected frame's lexical scope (`:p <expr>` / `<expr>`).

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::io::{self, BufRead, IsTerminal, Write};
use std::rc::Rc;

use jix_syntax::Span;
use jix_vm::{EvalError, SourceId, Vm};
use rustyline::completion::{Completer, Pair};
use rustyline::error::ReadlineError;
use rustyline::highlight::{CmdKind, Highlighter, MatchingBracketHighlighter};
use rustyline::hint::{Hinter, HistoryHinter};
use rustyline::validate::{
    MatchingBracketValidator, ValidationContext, ValidationResult, Validator,
};
use rustyline::{CompletionType, Config, Context, EditMode, Editor, Helper};

const DEBUGGER_COMMANDS: &[(&str, &str)] = &[
    (":backtrace", ":backtrace         Show numbered call stack"),
    (":bt", ":bt                Show numbered call stack"),
    (
        ":down",
        ":down [N]          Move down N frame(s) toward crash site",
    ),
    (
        ":env",
        ":env               Show locals/params in selected frame",
    ),
    (":frame ", ":frame <N>         Select frame #N"),
    (":h", ":h                 Show debugger help"),
    (":help", ":help              Show debugger help"),
    (
        ":locals",
        ":locals            Show locals/params in selected frame",
    ),
    (
        ":p ",
        ":p <expr>          Deeply evaluate & print expression in frame scope",
    ),
    (":q", ":q                 Quit debugger"),
    (":quit", ":quit              Quit debugger"),
    (":up", ":up [N]            Move up N frame(s) toward caller"),
];

const NIX_KEYWORDS: &[&str] = &[
    "assert", "else", "if", "in", "inherit", "let", "or", "rec", "then", "with",
];

/// Parsed debugger command from one prompt line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DebugCommand {
    Backtrace,
    Up(usize),
    Down(usize),
    Frame(usize),
    Locals,
    Print(String),
    Eval(String),
    Help,
    Quit,
    Invalid(String),
}

/// Parse a single debugger input line into a `DebugCommand` (or `None` for empty lines).
pub fn parse_command(raw_line: &str) -> Option<DebugCommand> {
    let line = raw_line.trim();
    if line.is_empty() {
        return None;
    }

    if !line.starts_with(':') {
        return Some(DebugCommand::Eval(line.to_owned()));
    }

    let (cmd, rest) = match line.find(char::is_whitespace) {
        Some(idx) => (&line[..idx], line[idx..].trim()),
        None => (line, ""),
    };

    match cmd {
        ":bt" | ":backtrace" => Some(DebugCommand::Backtrace),
        ":locals" | ":env" | ":l" => Some(DebugCommand::Locals),
        ":h" | ":help" | ":?" => Some(DebugCommand::Help),
        ":q" | ":quit" => Some(DebugCommand::Quit),
        ":up" | ":u" => {
            if rest.is_empty() {
                Some(DebugCommand::Up(1))
            } else {
                match rest.parse::<usize>() {
                    Ok(n) if n > 0 => Some(DebugCommand::Up(n)),
                    _ => Some(DebugCommand::Invalid(format!(
                        "usage: :up [N] (invalid count '{rest}')"
                    ))),
                }
            }
        }
        ":down" | ":d" => {
            if rest.is_empty() {
                Some(DebugCommand::Down(1))
            } else {
                match rest.parse::<usize>() {
                    Ok(n) if n > 0 => Some(DebugCommand::Down(n)),
                    _ => Some(DebugCommand::Invalid(format!(
                        "usage: :down [N] (invalid count '{rest}')"
                    ))),
                }
            }
        }
        ":frame" | ":f" => {
            if rest.is_empty() {
                Some(DebugCommand::Invalid("usage: :frame <N>".to_owned()))
            } else {
                match rest.parse::<usize>() {
                    Ok(n) => Some(DebugCommand::Frame(n)),
                    Err(_) => Some(DebugCommand::Invalid(format!(
                        "usage: :frame <N> (invalid frame index '{rest}')"
                    ))),
                }
            }
        }
        ":p" | ":print" => {
            if rest.is_empty() {
                Some(DebugCommand::Invalid("usage: :p <expr>".to_owned()))
            } else {
                Some(DebugCommand::Print(rest.to_owned()))
            }
        }
        other => Some(DebugCommand::Invalid(format!(
            "unknown command '{other}' (type :help for available commands)"
        ))),
    }
}

/// Stateful interactive (or scriptable) debugger session bound to a post-error `Vm`.
#[derive(Default)]
pub struct DebugSession {
    pub selected_frame: usize,
}

impl DebugSession {
    pub fn new() -> Self {
        Self { selected_frame: 0 }
    }

    /// Execute one line of debugger input, writing output to `out`.
    /// Returns `false` when the user requests to quit (`:q` / `:quit`).
    pub fn handle_line(&mut self, vm: &mut Vm, raw_line: &str, out: &mut impl Write) -> bool {
        let Some(cmd) = parse_command(raw_line) else {
            return true;
        };

        match cmd {
            DebugCommand::Quit => return false,
            DebugCommand::Help => {
                print_help(out);
            }
            DebugCommand::Backtrace => {
                self.print_backtrace(vm, out);
            }
            DebugCommand::Up(step) => {
                let len = vm.debug_trace().len();
                if len == 0 {
                    let _ = writeln!(out, "No stack frames captured.");
                } else if self.selected_frame + 1 >= len {
                    let _ = writeln!(out, "Already at outermost frame #{}.", len - 1);
                } else {
                    self.selected_frame = (self.selected_frame + step).min(len - 1);
                    self.print_frame_header(vm, self.selected_frame, out);
                }
            }
            DebugCommand::Down(step) => {
                if vm.debug_trace().is_empty() {
                    let _ = writeln!(out, "No stack frames captured.");
                } else if self.selected_frame == 0 {
                    let _ = writeln!(out, "Already at innermost crash frame #0.");
                } else {
                    self.selected_frame = self.selected_frame.saturating_sub(step);
                    self.print_frame_header(vm, self.selected_frame, out);
                }
            }
            DebugCommand::Frame(idx) => {
                let len = vm.debug_trace().len();
                if len == 0 {
                    let _ = writeln!(out, "No stack frames captured.");
                } else if idx >= len {
                    let _ = writeln!(
                        out,
                        "Frame #{idx} out of range (valid frames: 0..{}).",
                        len - 1
                    );
                } else {
                    self.selected_frame = idx;
                    self.print_frame_header(vm, idx, out);
                }
            }
            DebugCommand::Locals => {
                self.print_locals(vm, out);
            }
            DebugCommand::Print(expr) => {
                self.eval_and_print(vm, &expr, true, out);
            }
            DebugCommand::Eval(expr) => {
                self.eval_and_print(vm, &expr, false, out);
            }
            DebugCommand::Invalid(msg) => {
                let _ = writeln!(out, "error: {msg}");
            }
        }
        true
    }

    pub fn print_frame_header(&self, vm: &Vm, idx: usize, out: &mut impl Write) {
        let Some(frame) = vm.debug_trace().get(idx) else {
            return;
        };
        let loc = format_source_location(vm, frame.source_id, frame.span);
        let _ = writeln!(out, "#{idx} {} at {loc}", frame.fn_name);
        if let Some((line_no, preview)) = extract_source_line(vm, frame.source_id, frame.span) {
            let _ = writeln!(out, "   {line_no:>4} | {preview}");
        }
    }

    pub fn print_backtrace(&self, vm: &Vm, out: &mut impl Write) {
        let trace = vm.debug_trace();
        if trace.is_empty() {
            let _ = writeln!(
                out,
                "No runtime stack frames captured (error occurred before bytecode execution)."
            );
            return;
        }
        for (idx, frame) in trace.iter().enumerate() {
            let marker = if idx == self.selected_frame {
                "▶"
            } else {
                " "
            };
            let loc = format_source_location(vm, frame.source_id, frame.span);
            let local_hint = if frame.locals.is_empty() {
                String::new()
            } else {
                let names: Vec<&str> = frame
                    .locals
                    .iter()
                    .take(4)
                    .map(|(n, _)| n.as_str())
                    .collect();
                let more = if frame.locals.len() > 4 { ", ..." } else { "" };
                format!(" [{}{more}]", names.join(", "))
            };
            let _ = writeln!(
                out,
                "{marker} #{idx} {} at {loc}{local_hint}",
                frame.fn_name
            );
            if let Some((line_no, preview)) = extract_source_line(vm, frame.source_id, frame.span) {
                let _ = writeln!(out, "      {line_no:>4} | {preview}");
            }
        }
    }

    pub fn print_locals(&self, vm: &mut Vm, out: &mut impl Write) {
        let Some(frame) = vm.debug_trace().get(self.selected_frame) else {
            let _ = writeln!(out, "No stack frames captured.");
            return;
        };
        let locals = frame.locals.clone();
        if locals.is_empty() {
            let _ = writeln!(
                out,
                "(no captured parameter/local bindings in frame #{})",
                self.selected_frame
            );
            return;
        }
        let _ = writeln!(
            out,
            "Frame #{} ({}) locals:",
            self.selected_frame,
            vm.debug_trace()[self.selected_frame].fn_name
        );
        for (name, val) in locals {
            let rendered = vm.format_debug_local_value(val);
            let _ = writeln!(out, "  {name} = {rendered}");
        }
    }

    fn eval_and_print(&self, vm: &mut Vm, expr: &str, strict: bool, out: &mut impl Write) {
        let val_res = if vm.debug_trace().is_empty() {
            vm.eval_in_debug_global(expr)
        } else {
            vm.eval_in_debug_frame(self.selected_frame, expr)
        };
        match val_res {
            Ok(val) => match vm.format_value_in_debug(val, strict) {
                Ok(rendered) => {
                    let _ = writeln!(out, "{rendered}");
                }
                Err(e) => {
                    let _ = writeln!(out, "error: {e}");
                }
            },
            Err(e) => {
                let _ = writeln!(out, "error: {e}");
            }
        }
    }
}

fn print_help(out: &mut impl Write) {
    let _ = writeln!(out, "jix interactive debugger commands:");
    let _ = writeln!(
        out,
        "  :bt, :backtrace     Show numbered call stack with file:line and source preview"
    );
    let _ = writeln!(
        out,
        "  :up [N]             Move up N frame(s) toward the caller"
    );
    let _ = writeln!(
        out,
        "  :down [N]           Move down N frame(s) toward the crash point"
    );
    let _ = writeln!(out, "  :frame <N>          Select call frame #N");
    let _ = writeln!(
        out,
        "  :locals, :env       Show captured bindings / params in the selected frame"
    );
    let _ = writeln!(
        out,
        "  :p <expr>           Deeply evaluate and pretty-print <expr> in the selected frame"
    );
    let _ = writeln!(
        out,
        "  <expr>              Evaluate <expr> (WHNF) in the selected frame's scope"
    );
    let _ = writeln!(out, "  :h, :help           Show this help message");
    let _ = writeln!(out, "  :q, :quit           Exit the debugger");
}

struct DebuggerHelper {
    vm: Rc<RefCell<Vm>>,
    selected_frame: Rc<Cell<usize>>,
    hinter: HistoryHinter,
    highlighter: MatchingBracketHighlighter,
    validator: MatchingBracketValidator,
}

impl DebuggerHelper {
    fn new(vm: Rc<RefCell<Vm>>, selected_frame: Rc<Cell<usize>>) -> Self {
        Self {
            vm,
            selected_frame,
            hinter: HistoryHinter::new(),
            highlighter: MatchingBracketHighlighter::new(),
            validator: MatchingBracketValidator::new(),
        }
    }
}

impl Helper for DebuggerHelper {}

impl Hinter for DebuggerHelper {
    type Hint = String;

    fn hint(&self, line: &str, pos: usize, ctx: &Context<'_>) -> Option<String> {
        self.hinter.hint(line, pos, ctx)
    }
}

impl Highlighter for DebuggerHelper {
    fn highlight<'l>(&self, line: &'l str, pos: usize) -> Cow<'l, str> {
        self.highlighter.highlight(line, pos)
    }

    fn highlight_char(&self, line: &str, pos: usize, kind: CmdKind) -> bool {
        self.highlighter.highlight_char(line, pos, kind)
    }
}

impl Validator for DebuggerHelper {
    fn validate(&self, ctx: &mut ValidationContext<'_>) -> rustyline::Result<ValidationResult> {
        self.validator.validate(ctx)
    }

    fn validate_while_typing(&self) -> bool {
        self.validator.validate_while_typing()
    }
}

impl Completer for DebuggerHelper {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let vm = self.vm.borrow();
        let frame_idx = self.selected_frame.get();
        Ok(complete_debugger_line(&vm, frame_idx, line, pos))
    }
}

fn complete_debugger_line(vm: &Vm, frame_idx: usize, line: &str, pos: usize) -> (usize, Vec<Pair>) {
    let prefix = &line[..pos.min(line.len())];
    let trimmed_start = prefix.len() - prefix.trim_start().len();
    let trimmed = &prefix[trimmed_start..];

    if trimmed.starts_with(':') && !trimmed.contains(char::is_whitespace) {
        let pairs = DEBUGGER_COMMANDS
            .iter()
            .filter(|(cmd, _)| cmd.starts_with(trimmed))
            .map(|(cmd, display)| Pair {
                display: (*display).to_owned(),
                replacement: (*cmd).to_owned(),
            })
            .collect();
        return (trimmed_start, pairs);
    }

    let token_start = find_token_start(prefix);
    let token = &prefix[token_start..];

    let mut candidates: Vec<String> = Vec::new();
    if let Some(frame) = vm.debug_trace().get(frame_idx) {
        for (name, _) in &frame.locals {
            if !name.starts_with('<') {
                candidates.push(name.clone());
            }
        }
    }
    candidates.extend(vm.global_names());
    candidates.extend(NIX_KEYWORDS.iter().map(|&k| k.to_owned()));
    candidates.sort_unstable();
    candidates.dedup();

    let pairs = candidates
        .into_iter()
        .filter(|name| name.starts_with(token))
        .map(|name| Pair {
            display: name.clone(),
            replacement: name,
        })
        .collect();
    (token_start, pairs)
}

fn find_token_start(prefix: &str) -> usize {
    let bytes = prefix.as_bytes();
    let mut i = bytes.len();
    while i > 0 {
        let b = bytes[i - 1];
        if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'\'') {
            i -= 1;
        } else {
            break;
        }
    }
    i
}

/// Display the formatted `ariadne` error diagnostic and enter the interactive
/// `jix-dbg> ` debugger session.
pub fn run_debugger(vm: &mut Vm, err: &EvalError, show_trace: bool) {
    crate::diagnostics::render_error_opts(vm, err, show_trace);

    let mut stdout = io::stdout();
    let frame_count = vm.debug_trace().len();
    let _ = writeln!(
        stdout,
        "\nEntering interactive jix debugger ({frame_count} frame(s) captured; :bt for backtrace, :locals for bindings, :help for commands, :q to quit)"
    );

    let mut session = DebugSession::new();
    if frame_count > 0 {
        session.print_frame_header(vm, 0, &mut stdout);
    }
    let _ = stdout.flush();

    if io::stdin().is_terminal() {
        let rl_cfg = Config::builder()
            .completion_type(CompletionType::List)
            .edit_mode(EditMode::Emacs)
            .auto_add_history(true)
            .build();
        if let Ok(mut rl) = Editor::with_config(rl_cfg) {
            // Move VM into an Rc<RefCell<Vm>> for rustyline tab-completion during the session,
            // then restore it back into `vm` on exit.
            let taken_vm = std::mem::take(vm);
            let vm_rc = Rc::new(RefCell::new(taken_vm));
            let frame_cell = Rc::new(Cell::new(session.selected_frame));
            rl.set_helper(Some(DebuggerHelper::new(
                Rc::clone(&vm_rc),
                Rc::clone(&frame_cell),
            )));

            loop {
                frame_cell.set(session.selected_frame);
                match rl.readline("jix-dbg> ") {
                    Ok(raw_line) => {
                        let mut vm_ref = vm_rc.borrow_mut();
                        if !session.handle_line(&mut vm_ref, &raw_line, &mut stdout) {
                            break;
                        }
                        let _ = stdout.flush();
                    }
                    Err(ReadlineError::Interrupted) => {
                        let _ = writeln!(stdout, "^C");
                    }
                    Err(ReadlineError::Eof) => {
                        let _ = writeln!(stdout);
                        break;
                    }
                    Err(e) => {
                        eprintln!("debugger error: {e}");
                        break;
                    }
                }
            }
            drop(rl);
            if let Ok(cell) = Rc::try_unwrap(vm_rc) {
                *vm = cell.into_inner();
            }
            return;
        }
    }

    // Non-interactive / piped stdin fallback (scriptable sessions).
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        let _ = write!(stdout, "jix-dbg> ");
        let _ = stdout.flush();
        let Some(Ok(raw_line)) = lines.next() else {
            let _ = writeln!(stdout);
            break;
        };
        if !session.handle_line(vm, &raw_line, &mut stdout) {
            break;
        }
        let _ = stdout.flush();
    }
}

fn format_source_location(vm: &Vm, source_id: SourceId, span: Span) -> String {
    let Some(file) = vm.sources.get(source_id) else {
        return format!("<source #{source_id}>");
    };
    let text = load_source_text(file);
    if text.is_empty() {
        return file.name.clone();
    }
    let offset = (span.start as usize).min(text.len());
    let before = &text[..offset];
    let line = before.bytes().filter(|&b| b == b'\n').count() + 1;
    let col = before
        .rfind('\n')
        .map(|nl| offset - nl)
        .unwrap_or(offset + 1);
    format!("{}:{line}:{col}", file.name)
}

fn extract_source_line(vm: &Vm, source_id: SourceId, span: Span) -> Option<(usize, String)> {
    let file = vm.sources.get(source_id)?;
    let text = load_source_text(file);
    if text.is_empty() {
        return None;
    }
    let offset = (span.start as usize).min(text.len());
    let line_start = text[..offset].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let line_end = text[offset..]
        .find('\n')
        .map(|i| offset + i)
        .unwrap_or(text.len());
    let line_no = text[..line_start].bytes().filter(|&b| b == b'\n').count() + 1;
    let raw = text[line_start..line_end].trim();
    if raw.is_empty() {
        return None;
    }
    let preview = if raw.len() > 100 {
        let trunc: String = raw.chars().take(97).collect();
        format!("{trunc}...")
    } else {
        raw.to_owned()
    };
    Some((line_no, preview))
}

fn load_source_text(file: &jix_vm::SourceFile) -> Cow<'_, str> {
    if !file.text.is_empty() {
        return Cow::Borrowed(file.text.as_ref());
    }
    if let Some(ref p) = file.path
        && let Ok(s) = std::fs::read_to_string(p)
    {
        return Cow::Owned(s);
    }
    Cow::Borrowed("")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_debugger_commands() {
        assert_eq!(parse_command(""), None);
        assert_eq!(parse_command("   "), None);
        assert_eq!(parse_command(":bt"), Some(DebugCommand::Backtrace));
        assert_eq!(parse_command(":backtrace"), Some(DebugCommand::Backtrace));
        assert_eq!(parse_command(":up"), Some(DebugCommand::Up(1)));
        assert_eq!(parse_command(":up 3"), Some(DebugCommand::Up(3)));
        assert_eq!(parse_command(":down"), Some(DebugCommand::Down(1)));
        assert_eq!(parse_command(":down 2"), Some(DebugCommand::Down(2)));
        assert_eq!(parse_command(":frame 4"), Some(DebugCommand::Frame(4)));
        assert_eq!(parse_command(":f 0"), Some(DebugCommand::Frame(0)));
        assert_eq!(parse_command(":locals"), Some(DebugCommand::Locals));
        assert_eq!(parse_command(":env"), Some(DebugCommand::Locals));
        assert_eq!(
            parse_command(":p x + 1"),
            Some(DebugCommand::Print("x + 1".to_owned()))
        );
        assert_eq!(
            parse_command("x + 1"),
            Some(DebugCommand::Eval("x + 1".to_owned()))
        );
        assert_eq!(parse_command(":h"), Some(DebugCommand::Help));
        assert_eq!(parse_command(":help"), Some(DebugCommand::Help));
        assert_eq!(parse_command(":q"), Some(DebugCommand::Quit));
        assert_eq!(parse_command(":quit"), Some(DebugCommand::Quit));

        assert!(matches!(
            parse_command(":frame"),
            Some(DebugCommand::Invalid(_))
        ));
        assert!(matches!(
            parse_command(":frame nope"),
            Some(DebugCommand::Invalid(_))
        ));
        assert!(matches!(
            parse_command(":p"),
            Some(DebugCommand::Invalid(_))
        ));
        assert!(matches!(
            parse_command(":bogus"),
            Some(DebugCommand::Invalid(_))
        ));
    }

    #[test]
    fn scriptable_debugger_session_navigates_frames_and_evaluates_expressions() {
        let mut vm = Vm::new();
        vm.enable_debug_mode();
        let src = r#"let
  inner = y: throw "kaboom";
  outer = x: inner (x + 1);
in outer 41"#;
        let err = vm.eval_str_named("test.nix", src).unwrap_err();
        assert!(err.to_string().contains("kaboom"));

        let mut session = DebugSession::new();
        let run = |session: &mut DebugSession, vm: &mut Vm, cmd: &str| -> (bool, String) {
            let mut buf = Vec::new();
            let cont = session.handle_line(vm, cmd, &mut buf);
            (cont, String::from_utf8(buf).unwrap())
        };

        // 1. `:bt` lists numbered frames with file:line and source preview
        let (cont, bt_out) = run(&mut session, &mut vm, ":bt");
        assert!(cont);
        assert!(bt_out.contains("▶ #0"), "bt:\n{bt_out}");
        assert!(bt_out.contains("#1"), "bt:\n{bt_out}");
        assert!(bt_out.contains("test.nix:"), "bt:\n{bt_out}");
        assert!(bt_out.contains("kaboom"), "bt:\n{bt_out}");

        // 2. `:locals` in frame #0 shows lazy `y` without forcing it
        let (_, loc0) = run(&mut session, &mut vm, ":locals");
        assert!(
            loc0.contains("y = <thunk (unevaluated)>"),
            "locals0:\n{loc0}"
        );

        // 3. `:p` and bare `<expr>` evaluate (and memoize) `y` in frame #0
        let (_, p0) = run(&mut session, &mut vm, ":p y * 2");
        assert_eq!(p0.trim(), "84");
        let (_, e0) = run(&mut session, &mut vm, "y + 1");
        assert_eq!(e0.trim(), "43");

        // Now that `y` has been forced, `:locals` unwraps the evaluated thunk to `42`!
        let (_, loc0_after) = run(&mut session, &mut vm, ":locals");
        assert!(
            loc0_after.contains("y = 42"),
            "locals0_after:\n{loc0_after}"
        );

        // 4. `:up` moves to frame #1 (`outer`, `x = 41`)
        let (_, up_out) = run(&mut session, &mut vm, ":up");
        assert_eq!(session.selected_frame, 1);
        assert!(up_out.contains("#1"), "up:\n{up_out}");

        let (_, loc1) = run(&mut session, &mut vm, ":env");
        assert!(loc1.contains("x = 41"), "locals1:\n{loc1}");

        let (_, p1) = run(&mut session, &mut vm, ":p x + 10");
        assert_eq!(p1.trim(), "51");

        // 5. `:down` returns to frame #0; `:frame 1` jumps back to #1
        let _ = run(&mut session, &mut vm, ":down");
        assert_eq!(session.selected_frame, 0);
        let _ = run(&mut session, &mut vm, ":frame 1");
        assert_eq!(session.selected_frame, 1);

        // 6. Out-of-range frame & error during inspection are handled cleanly
        let (_, oob) = run(&mut session, &mut vm, ":frame 99");
        assert!(oob.contains("out of range"), "oob:\n{oob}");
        let (_, bad_eval) = run(&mut session, &mut vm, r#":p throw "inspect-fail""#);
        assert!(bad_eval.contains("inspect-fail"), "bad_eval:\n{bad_eval}");
        // Trace must remain intact after failed inspection expression!
        let (_, p1_again) = run(&mut session, &mut vm, "x + 1");
        assert_eq!(p1_again.trim(), "42");

        // 7. `:help` and `:q`
        let (cont_h, help_out) = run(&mut session, &mut vm, ":help");
        assert!(cont_h);
        assert!(help_out.contains(":backtrace"));
        let (cont_q, _) = run(&mut session, &mut vm, ":q");
        assert!(!cont_q);
    }

    #[test]
    fn debugger_tab_completion_includes_commands_and_frame_locals() {
        let mut vm = Vm::new();
        vm.enable_debug_mode();
        let _ = vm
            .eval_str(r#"let fn = myDebugVar: throw "stop"; in fn 99"#)
            .unwrap_err();

        let (cmd_start, cmd_pairs) = complete_debugger_line(&vm, 0, ":l", 2);
        assert_eq!(cmd_start, 0);
        assert!(cmd_pairs.iter().any(|p| p.replacement == ":locals"));

        let (var_start, var_pairs) = complete_debugger_line(&vm, 0, ":p myDebug", 10);
        assert_eq!(var_start, 3);
        assert!(var_pairs.iter().any(|p| p.replacement == "myDebugVar"));
    }

    #[test]
    fn debugger_handles_empty_trace_gracefully() {
        let mut vm = Vm::new();
        vm.enable_debug_mode();
        // Parse error occurs before bytecode execution -> 0 frames captured
        let _ = vm.eval_str("1 +").unwrap_err();
        assert!(vm.debug_trace().is_empty());

        let mut session = DebugSession::new();
        let mut buf = Vec::new();
        assert!(session.handle_line(&mut vm, ":bt", &mut buf));
        assert!(
            String::from_utf8(buf)
                .unwrap()
                .contains("No runtime stack frames")
        );

        let mut buf2 = Vec::new();
        assert!(session.handle_line(&mut vm, "2 + 2", &mut buf2));
        assert_eq!(String::from_utf8(buf2).unwrap().trim(), "4");
    }
}
