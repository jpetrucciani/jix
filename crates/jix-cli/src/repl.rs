//! Interactive `jix repl` with persistent warm `Vm`, tab completion (commands,
//! file paths, builtins, keywords, local bindings, and live dotted attrsets),
//! persistent history, bindings, flake loading, attribute browsing, derivation
//! building, and in-session semantic `diff`.

use std::borrow::Cow;
use std::cell::RefCell;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;

use jix_cache::EvalCache;
use jix_vm::{JixConfig, Vm, build_derivation_with_store, diff_derivations, eval_flake};
use rustyline::completion::{Completer, Pair};
use rustyline::error::ReadlineError;
use rustyline::highlight::{CmdKind, Highlighter, MatchingBracketHighlighter};
use rustyline::hint::{Hinter, HistoryHinter};
use rustyline::validate::{
    MatchingBracketValidator, ValidationContext, ValidationResult, Validator,
};
use rustyline::{CompletionType, Config, Context, EditMode, Editor, Helper};

const REPL_COMMANDS: &[(&str, &str)] = &[
    (":a ", ":a <expr>          List attribute names"),
    (":b ", ":b <expr>          Build derivation"),
    (":diff ", ":diff <a> | <b>    Semantic derivation diff"),
    (":env", ":env               List bound REPL variables"),
    (":help", ":help              Show help"),
    (":l ", ":l <path>          Load Nix file into scope"),
    (":lf ", ":lf <flake-ref>    Load flake into scope"),
    (":p ", ":p <expr>          Deeply print expression"),
    (":q", ":q                 Quit"),
    (":quit", ":quit              Quit"),
    (":t ", ":t <expr>          Show type of expression"),
    (":?", ":?                 Show help"),
];

const NIX_KEYWORDS: &[&str] = &[
    "assert", "else", "if", "in", "inherit", "let", "or", "rec", "then", "with",
];

struct ReplHelper {
    vm: Rc<RefCell<Vm>>,
    hinter: HistoryHinter,
    highlighter: MatchingBracketHighlighter,
    validator: MatchingBracketValidator,
}

impl ReplHelper {
    fn new(vm: Rc<RefCell<Vm>>) -> Self {
        Self {
            vm,
            hinter: HistoryHinter::new(),
            highlighter: MatchingBracketHighlighter::new(),
            validator: MatchingBracketValidator::new(),
        }
    }
}

impl Helper for ReplHelper {}

impl Hinter for ReplHelper {
    type Hint = String;

    fn hint(&self, line: &str, pos: usize, ctx: &Context<'_>) -> Option<String> {
        self.hinter.hint(line, pos, ctx)
    }
}

impl Highlighter for ReplHelper {
    fn highlight<'l>(&self, line: &'l str, pos: usize) -> Cow<'l, str> {
        self.highlighter.highlight(line, pos)
    }

    fn highlight_char(&self, line: &str, pos: usize, kind: CmdKind) -> bool {
        self.highlighter.highlight_char(line, pos, kind)
    }
}

impl Validator for ReplHelper {
    fn validate(&self, ctx: &mut ValidationContext<'_>) -> rustyline::Result<ValidationResult> {
        self.validator.validate(ctx)
    }

    fn validate_while_typing(&self) -> bool {
        self.validator.validate_while_typing()
    }
}

impl Completer for ReplHelper {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let mut vm = self.vm.borrow_mut();
        Ok(complete_line(&mut vm, line, pos))
    }
}

fn complete_line(vm: &mut Vm, line: &str, pos: usize) -> (usize, Vec<Pair>) {
    let prefix = &line[..pos.min(line.len())];
    let trimmed_start = prefix.len() - prefix.trim_start().len();
    let trimmed = &prefix[trimmed_start..];

    // 1. REPL command completion at start of line (e.g. `:<Tab>`, `:d<Tab>`)
    if trimmed.starts_with(':') && !trimmed.contains(char::is_whitespace) {
        let pairs: Vec<Pair> = REPL_COMMANDS
            .iter()
            .filter(|(cmd, _)| cmd.starts_with(trimmed))
            .map(|(cmd, display)| Pair {
                display: (*display).to_owned(),
                replacement: (*cmd).to_owned(),
            })
            .collect();
        return (trimmed_start, pairs);
    }

    // 2. File path completion after `:l ` or `:lf `
    if let Some(arg_start) = path_command_arg_start(prefix) {
        let arg = &prefix[arg_start..];
        return complete_path(arg_start, arg);
    }

    // 3. Expression completion (dotted attrset path OR top-level global/builtin/keyword)
    let token_start = find_expr_token_start(prefix);
    let token = &prefix[token_start..];

    if let Some(dot_idx) = token.rfind('.') {
        let base_str = &token[..dot_idx];
        let attr_prefix = &token[dot_idx + 1..];
        let segments: Vec<&str> = base_str
            .split('.')
            .map(|s| s.trim_matches('"'))
            .filter(|s| !s.is_empty())
            .collect();
        if segments.is_empty() {
            return (pos, Vec::new());
        }
        let keys = vm.attrset_keys_at_path(&segments);
        let pairs: Vec<Pair> = keys
            .into_iter()
            .filter(|k| k.starts_with(attr_prefix))
            .map(|k| {
                let replacement = format_nix_attr_segment(&k);
                Pair {
                    display: k,
                    replacement,
                }
            })
            .collect();
        return (token_start + dot_idx + 1, pairs);
    }

    // 4. Top-level globals (builtins + REPL bindings) and Nix keywords
    let mut candidates = vm.global_names();
    candidates.extend(NIX_KEYWORDS.iter().map(|&k| k.to_owned()));
    candidates.sort_unstable();
    candidates.dedup();

    let pairs: Vec<Pair> = candidates
        .into_iter()
        .filter(|name| name.starts_with(token))
        .map(|name| Pair {
            display: name.clone(),
            replacement: name,
        })
        .collect();
    (token_start, pairs)
}

fn path_command_arg_start(prefix: &str) -> Option<usize> {
    let lead = prefix.len() - prefix.trim_start().len();
    let rest = &prefix[lead..];
    for cmd in [":lf ", ":l "] {
        if let Some(after) = rest.strip_prefix(cmd) {
            let ws = after.len() - after.trim_start().len();
            return Some(lead + cmd.len() + ws);
        }
    }
    None
}

fn complete_path(arg_start: usize, arg: &str) -> (usize, Vec<Pair>) {
    if arg.starts_with('<') {
        let candidates = ["<nixpkgs>"];
        let pairs = candidates
            .iter()
            .filter(|c| c.starts_with(arg))
            .map(|c| Pair {
                display: (*c).to_owned(),
                replacement: (*c).to_owned(),
            })
            .collect();
        return (arg_start, pairs);
    }

    let (dir_prefix, name_prefix) = match arg.rfind('/') {
        Some(idx) => (&arg[..=idx], &arg[idx + 1..]),
        None => ("", arg),
    };
    let search_dir = if dir_prefix.is_empty() {
        Path::new(".")
    } else {
        Path::new(dir_prefix)
    };
    let Ok(entries) = std::fs::read_dir(search_dir) else {
        return (arg_start, Vec::new());
    };
    let show_hidden = name_prefix.starts_with('.');
    let mut pairs = Vec::new();
    for entry in entries.flatten() {
        let fname = entry.file_name().to_string_lossy().into_owned();
        if !show_hidden && fname.starts_with('.') {
            continue;
        }
        if !fname.starts_with(name_prefix) {
            continue;
        }
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let suffix = if is_dir { "/" } else { "" };
        let display = format!("{fname}{suffix}");
        let replacement = format!("{dir_prefix}{fname}{suffix}");
        pairs.push(Pair {
            display,
            replacement,
        });
    }
    pairs.sort_by(|a, b| a.display.cmp(&b.display));
    (arg_start, pairs)
}

fn find_expr_token_start(prefix: &str) -> usize {
    let bytes = prefix.as_bytes();
    let mut i = bytes.len();
    while i > 0 {
        let b = bytes[i - 1];
        if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'\'' | b'.' | b'"') {
            i -= 1;
        } else {
            break;
        }
    }
    i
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

fn format_nix_attr_segment(key: &str) -> String {
    if is_valid_nix_ident(key) && !NIX_KEYWORDS.contains(&key) {
        key.to_owned()
    } else {
        let escaped = key.replace('\\', "\\\\").replace('"', "\\\"");
        format!("\"{escaped}\"")
    }
}

fn repl_history_path() -> Option<PathBuf> {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("jix").join("repl_history"));
    }
    let home = std::env::var("HOME").ok()?;
    Some(
        PathBuf::from(home)
            .join(".local")
            .join("share")
            .join("jix")
            .join("repl_history"),
    )
}

pub fn run_repl(
    initial_files: &[String],
    use_cache: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    cache_path: &Path,
) -> ExitCode {
    let cfg = JixConfig::load();
    let db = if use_cache || cfg.enable_cache {
        EvalCache::open(cache_path).ok()
    } else {
        None
    };

    let mut vm = Vm::new();
    if let Some(s) = store_override {
        vm.config.store = Some(s.to_owned());
    }
    for (k, v) in cli_options {
        vm.config.apply_option(k, v);
    }
    for (name, flake_ref) in cli_override_inputs {
        vm.flake_input_overrides
            .insert(name.clone(), flake_ref.clone());
    }
    if let Some(ref d) = db
        && vm.config.enable_l15_cache
    {
        vm.attach_l15_cache(d);
    }

    println!(
        "jix repl {} (Tab to complete, :? for help, :q to quit)",
        env!("CARGO_PKG_VERSION")
    );

    let mut user_bindings: Vec<String> = Vec::new();
    for f in initial_files {
        load_into_scope(&mut vm, f, &mut user_bindings);
    }

    let vm_rc = Rc::new(RefCell::new(vm));

    if io::stdin().is_terminal() {
        let rl_cfg = Config::builder()
            .completion_type(CompletionType::List)
            .edit_mode(EditMode::Emacs)
            .auto_add_history(true)
            .build();
        if let Ok(mut rl) = Editor::with_config(rl_cfg) {
            rl.set_helper(Some(ReplHelper::new(Rc::clone(&vm_rc))));
            let hist_path = repl_history_path();
            if let Some(ref hp) = hist_path {
                let _ = rl.load_history(hp);
            }

            loop {
                match rl.readline("jix-repl> ") {
                    Ok(raw_line) => {
                        let mut vm = vm_rc.borrow_mut();
                        if !handle_repl_line(&mut vm, &raw_line, store_override, &mut user_bindings)
                        {
                            break;
                        }
                    }
                    Err(ReadlineError::Interrupted) => {
                        println!("^C");
                    }
                    Err(ReadlineError::Eof) => {
                        println!();
                        break;
                    }
                    Err(e) => {
                        eprintln!("repl error: {e}");
                        break;
                    }
                }
            }

            if let Some(ref hp) = hist_path {
                if let Some(parent) = hp.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                let _ = rl.save_history(hp);
            }
            drop(rl);
        }
    } else {
        let stdin = io::stdin();
        let mut stdout = io::stdout();
        let mut lines = stdin.lock().lines();
        loop {
            let _ = write!(stdout, "jix-repl> ");
            let _ = stdout.flush();

            let Some(Ok(raw_line)) = lines.next() else {
                println!();
                break;
            };
            let mut vm = vm_rc.borrow_mut();
            if !handle_repl_line(&mut vm, &raw_line, store_override, &mut user_bindings) {
                break;
            }
        }
    }

    if let Ok(cell) = Rc::try_unwrap(vm_rc) {
        let mut vm = cell.into_inner();
        if let Some(d) = db {
            vm.flush_l15_cache(&d);
        }
        std::mem::forget(vm);
    }
    ExitCode::SUCCESS
}

/// Process a single REPL input line. Returns `false` when the user asks to quit.
fn handle_repl_line(
    vm: &mut Vm,
    raw_line: &str,
    store_override: Option<&str>,
    user_bindings: &mut Vec<String>,
) -> bool {
    let line = raw_line.trim();
    if line.is_empty() {
        return true;
    }

    if line == ":q" || line == ":quit" {
        return false;
    }
    if line == ":?" || line == ":help" {
        print_help();
        return true;
    }
    if line == ":env" {
        if user_bindings.is_empty() {
            println!("No user bindings yet (use `x = expr`, `:l <path>`, or `:lf <flake>`).");
        } else {
            let mut sorted = user_bindings.clone();
            sorted.sort_unstable();
            sorted.dedup();
            println!(
                "{} binding(s): {}",
                sorted.len(),
                sorted
                    .iter()
                    .take(40)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            if sorted.len() > 40 {
                println!("  ... and {} more", sorted.len() - 40);
            }
        }
        return true;
    }
    if let Some(arg) = line.strip_prefix(":l ") {
        load_into_scope(vm, arg.trim(), user_bindings);
        return true;
    }
    if let Some(arg) = line.strip_prefix(":lf ") {
        load_flake_into_scope(vm, arg.trim(), user_bindings);
        return true;
    }
    if let Some(expr) = line.strip_prefix(":p ") {
        match vm.eval_str(expr) {
            Ok(v) => match vm.format_value(v, true) {
                Ok(s) => println!("{s}"),
                Err(e) => crate::diagnostics::render_error(vm, &e),
            },
            Err(e) => crate::diagnostics::render_error(vm, &e),
        }
        return true;
    }
    if let Some(expr) = line.strip_prefix(":t ") {
        match vm.eval_str(expr) {
            Ok(v) => println!("{}", v.type_name()),
            Err(e) => crate::diagnostics::render_error(vm, &e),
        }
        return true;
    }
    if let Some(expr) = line.strip_prefix(":a ") {
        match vm.eval_str(expr) {
            Ok(v) => {
                if let Some(aid) = v.as_attrset() {
                    let mut keys: Vec<&str> = vm
                        .heap
                        .attrset_keys(aid)
                        .iter()
                        .map(|&k| vm.interner.resolve(k))
                        .collect();
                    keys.sort_unstable();
                    println!(
                        "{} attribute(s): {}",
                        keys.len(),
                        keys.iter().take(40).copied().collect::<Vec<_>>().join(", ")
                    );
                    if keys.len() > 40 {
                        println!("  ... and {} more", keys.len() - 40);
                    }
                } else {
                    println!("not an attrset (got {})", v.type_name());
                }
            }
            Err(e) => crate::diagnostics::render_error(vm, &e),
        }
        return true;
    }
    if let Some(expr) = line.strip_prefix(":b ") {
        match vm.eval_str(expr) {
            Ok(v) => match extract_drv_from_val(vm, v) {
                Ok((drv_path, out_path)) => {
                    match build_derivation_with_store(
                        vm,
                        &drv_path,
                        "out",
                        &out_path,
                        store_override,
                        true,
                    ) {
                        Ok(o) => println!("built -> {}", o.output_path),
                        Err(e) => eprintln!("error: {e}"),
                    }
                }
                Err(e) => eprintln!("error: {e}"),
            },
            Err(e) => crate::diagnostics::render_error(vm, &e),
        }
        return true;
    }
    if let Some(rest) = line.strip_prefix(":diff ") {
        if let Some((a_expr, b_expr)) = rest.split_once('|') {
            let ra = vm.eval_str(a_expr.trim()).and_then(|v| {
                extract_drv_from_val(vm, v).map_err(|m| {
                    jix_vm::EvalError::runtime(
                        jix_vm::RuntimeErrorKind::TypeError,
                        m,
                        0,
                        jix_syntax::Span::default(),
                    )
                })
            });
            let rb = vm.eval_str(b_expr.trim()).and_then(|v| {
                extract_drv_from_val(vm, v).map_err(|m| {
                    jix_vm::EvalError::runtime(
                        jix_vm::RuntimeErrorKind::TypeError,
                        m,
                        0,
                        jix_syntax::Span::default(),
                    )
                })
            });
            match (ra, rb) {
                (Ok((da, _)), Ok((db_path, _))) => match diff_derivations(vm, &da, &db_path, 8) {
                    Ok(out) => print!("{out}"),
                    Err(e) => eprintln!("error: {e}"),
                },
                (Err(e), _) | (_, Err(e)) => crate::diagnostics::render_error(vm, &e),
            }
        } else {
            eprintln!("usage: :diff <exprA> | <exprB>");
        }
        return true;
    }

    // Check for `ident = expr` binding (avoiding `==`, `!=`, `<=`, `>=`)
    if let Some((lhs, rhs)) = split_repl_binding(line) {
        match vm.eval_str(rhs) {
            Ok(v) => {
                vm.define_global(lhs, v);
                user_bindings.push(lhs.to_owned());
                println!(
                    "{lhs} = {}",
                    vm.format_value(v, false)
                        .unwrap_or_else(|_| "<value>".into())
                );
            }
            Err(e) => crate::diagnostics::render_error(vm, &e),
        }
        return true;
    }

    match vm.eval_str(line) {
        Ok(v) => match vm.format_value(v, false) {
            Ok(s) => println!("{s}"),
            Err(e) => crate::diagnostics::render_error(vm, &e),
        },
        Err(e) => crate::diagnostics::render_error(vm, &e),
    }
    true
}

fn print_help() {
    println!("Commands (press Tab anywhere for command, path, global & live attrset completion):");
    println!("  <expr>              Evaluate expression to WHNF");
    println!("  <name> = <expr>     Bind a variable in the REPL session");
    println!("  :l <path>           Load Nix file (e.g. `:l <nixpkgs>`) and bind its attributes");
    println!("  :lf <flake-ref>     Load flake (e.g. `:lf .`) and bind its outputs/inputs");
    println!("  :env                List currently bound REPL variables");
    println!("  :p <expr>           Deeply evaluate and print expression");
    println!("  :t <expr>           Show type of expression");
    println!("  :a <expr>           List attribute names of an attrset");
    println!("  :b <expr>           Build derivation via nix-daemon");
    println!("  :diff <a> | <b>     Semantic derivation diff between two expressions");
    println!("  :q                  Quit");
}

fn load_into_scope(vm: &mut Vm, target: &str, user_bindings: &mut Vec<String>) {
    let expr = if target.starts_with('<') && target.ends_with('>') {
        format!("import {target} {{}}")
    } else {
        format!("let v = import {target}; in if builtins.isFunction v then v {{}} else v")
    };
    match vm.eval_str(&expr) {
        Ok(v) => {
            if let Some(aid) = v.as_attrset() {
                let pairs: Vec<(String, jix_value::Value)> = vm
                    .heap
                    .attrset_keys(aid)
                    .iter()
                    .filter_map(|&k| {
                        vm.heap
                            .attrset_get(aid, k)
                            .map(|val| (vm.interner.resolve(k).to_owned(), val))
                    })
                    .collect();
                let count = pairs.len();
                for (k, val) in pairs {
                    vm.define_global(&k, val);
                    user_bindings.push(k);
                }
                println!("Added {count} variables from {target}.");
            } else {
                println!("Loaded value ({}), not an attrset.", v.type_name());
            }
        }
        Err(e) => crate::diagnostics::render_error(vm, &e),
    }
}

fn load_flake_into_scope(vm: &mut Vm, flake_ref: &str, user_bindings: &mut Vec<String>) {
    match eval_flake(vm, flake_ref, jix_syntax::Span::default(), 0) {
        Ok(v) => {
            if let Some(aid) = v.as_attrset() {
                let pairs: Vec<(String, jix_value::Value)> = vm
                    .heap
                    .attrset_keys(aid)
                    .iter()
                    .filter_map(|&k| {
                        vm.heap
                            .attrset_get(aid, k)
                            .map(|val| (vm.interner.resolve(k).to_owned(), val))
                    })
                    .collect();
                let count = pairs.len();
                for (k, val) in pairs {
                    vm.define_global(&k, val);
                    user_bindings.push(k);
                }
                vm.define_global("flake", v);
                user_bindings.push("flake".to_owned());
                println!("Added {count} flake outputs (+ `flake`) from {flake_ref}.");
            }
        }
        Err(e) => crate::diagnostics::render_error(vm, &e),
    }
}

fn split_repl_binding(line: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = line.split_once('=')?;
    if rhs.starts_with('=') {
        return None;
    }
    let lhs = lhs.trim();
    if lhs.is_empty() || lhs.ends_with('!') || lhs.ends_with('<') || lhs.ends_with('>') {
        return None;
    }
    let mut chars = lhs.chars();
    let first = chars.next()?;
    if !(first.is_ascii_alphabetic() || first == '_') {
        return None;
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '\'') {
        return None;
    }
    Some((lhs, rhs.trim()))
}

fn extract_drv_from_val(vm: &mut Vm, val: jix_value::Value) -> Result<(String, String), String> {
    let v = vm.force(val).map_err(|e| e.to_string())?;
    let Some(aid) = v.as_attrset() else {
        return Err(format!(
            "expected a derivation attrset, got {}",
            v.type_name()
        ));
    };
    let drv_sym = vm.interner.intern("drvPath");
    let out_sym = vm.interner.intern("outPath");
    let dv = vm
        .heap
        .attrset_get(aid, drv_sym)
        .ok_or_else(|| "attrset missing 'drvPath'".to_owned())?;
    let dv = vm.force(dv).map_err(|e| e.to_string())?;
    let (dsid, _) = vm
        .heap
        .get_string(dv, &vm.interner)
        .ok_or_else(|| "'drvPath' is not a string".to_owned())?;
    let drv_path = vm.interner.resolve(dsid).to_owned();
    let out_path = vm
        .heap
        .attrset_get(aid, out_sym)
        .and_then(|ov| vm.force(ov).ok())
        .and_then(|ov| vm.heap.get_string(ov, &vm.interner))
        .map(|(s, _)| vm.interner.resolve(s).to_owned())
        .unwrap_or_default();
    Ok((drv_path, out_path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repl_completes_commands() {
        let mut vm = Vm::new();
        let (start, pairs) = complete_line(&mut vm, ":d", 2);
        assert_eq!(start, 0);
        assert!(pairs.iter().any(|p| p.replacement == ":diff "));

        let (start_all, all_cmds) = complete_line(&mut vm, ":", 1);
        assert_eq!(start_all, 0);
        assert!(all_cmds.len() >= 10);
    }

    #[test]
    fn repl_completes_globals_keywords_and_builtins_attrs() {
        let mut vm = Vm::new();
        let (start, pairs) = complete_line(&mut vm, "bui", 3);
        assert_eq!(start, 0);
        assert!(pairs.iter().any(|p| p.replacement == "builtins"));

        let (dot_start, attrs) = complete_line(&mut vm, "builtins.attr", 13);
        assert_eq!(dot_start, "builtins.".len());
        assert!(attrs.iter().any(|p| p.replacement == "attrNames"));
        assert!(attrs.iter().any(|p| p.replacement == "attrValues"));
    }

    #[test]
    fn repl_completes_nested_user_attrsets_and_quotes_special_keys() {
        let mut vm = Vm::new();
        let val = vm
            .eval_str(r#"{ nested = { alpha = 1; "has space" = 2; beta = 3; }; }"#)
            .unwrap();
        vm.define_global("myPkg", val);

        let line = ":p myPkg.nested.";
        let (start, pairs) = complete_line(&mut vm, line, line.len());
        assert_eq!(start, line.len());
        let replacements: Vec<&str> = pairs.iter().map(|p| p.replacement.as_str()).collect();
        assert_eq!(replacements, vec!["alpha", "beta", "\"has space\""]);
    }
}
