//! Jump straight to a Nix package or attribute definition (`jix edit <installable> [--print]`).
//!
//! Resolves `meta.position` (or falls back to `builtins.unsafeGetAttrPos` on the parent
//! attribute set) via the resident warm `jixd` daemon when running, or a local `Vm` fallback,
//! and either prints `<file>:<line>` (`--print`) or launches `$EDITOR +<line> <file>`.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use jix_syntax::Span;
use jix_value::Value;
use jix_vm::{
    JixConfig, Vm, detect_current_system, eval_flake, eval_installable, parse_installable,
    resolve_flake_source, split_attr_path,
};

#[cfg(unix)]
use crate::eval_daemon;

/// Resolved source file and optional 1-based line/column for `jix edit`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceLocation {
    pub file: String,
    pub line: Option<usize>,
    pub column: Option<usize>,
}

impl SourceLocation {
    /// Format as `<file>:<line>` (or `<file>` when line is unknown).
    pub fn display_colon(&self) -> String {
        match self.line {
            Some(l) => format!("{}:{l}", self.file),
            None => self.file.clone(),
        }
    }
}

/// Parse a Nix `meta.position` string such as `"/nix/store/.../package.nix:42"` or
/// `"/path/to/file.nix:42:5"` into a `SourceLocation`.
pub fn parse_position_str(raw: &str) -> Option<SourceLocation> {
    let trimmed = raw.trim().trim_matches('"');
    if trimmed.is_empty() {
        return None;
    }

    // Check trailing `:<digits>` (either `:line` or `:line:col`)
    if let Some((before_last, last)) = trimmed.rsplit_once(':')
        && !before_last.is_empty()
        && !last.is_empty()
        && last.bytes().all(|b| b.is_ascii_digit())
        && let Ok(n1) = last.parse::<usize>()
    {
        if let Some((before_prev, prev)) = before_last.rsplit_once(':')
            && !before_prev.is_empty()
            && !prev.is_empty()
            && prev.bytes().all(|b| b.is_ascii_digit())
            && let Ok(line_num) = prev.parse::<usize>()
        {
            return Some(SourceLocation {
                file: before_prev.to_owned(),
                line: Some(line_num),
                column: Some(n1),
            });
        }
        return Some(SourceLocation {
            file: before_last.to_owned(),
            line: Some(n1),
            column: None,
        });
    }

    Some(SourceLocation {
        file: trimmed.to_owned(),
        line: None,
        column: None,
    })
}

/// Parse JSON output of `builtins.unsafeGetAttrPos` (`{ "file": "...", "line": 12, "column": 3 }`).
pub fn parse_unsafe_get_attr_pos_json(raw: &str) -> Option<SourceLocation> {
    let val: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    let obj = val.as_object()?;
    let file = obj.get("file")?.as_str()?.to_owned();
    if file.is_empty() {
        return None;
    }
    let line = obj.get("line").and_then(|v| v.as_u64()).map(|n| n as usize);
    let column = obj
        .get("column")
        .and_then(|v| v.as_u64())
        .map(|n| n as usize);
    Some(SourceLocation { file, line, column })
}

/// Construct `(program, args)` to launch `editor` at `loc`.
///
/// Uses `$EDITOR +<line> <file>` by default (vim/nvim/nano/emacs/vi/kak/micro/less) and
/// `--goto <file>:<line>` for VS Code / Cursor / Codium.
pub fn build_editor_command(
    editor: &str,
    loc: &SourceLocation,
) -> Result<(String, Vec<String>), String> {
    let mut parts = editor.split_whitespace();
    let Some(prog) = parts.next() else {
        return Err("EDITOR is empty".to_owned());
    };
    let mut args: Vec<String> = parts.map(str::to_owned).collect();

    let bin_name = Path::new(prog)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(prog);

    match (bin_name, loc.line) {
        ("code" | "code-insiders" | "codium" | "cursor", Some(line)) => {
            args.push("--goto".to_owned());
            args.push(format!("{}:{line}", loc.file));
        }
        (_, Some(line)) => {
            args.push(format!("+{line}"));
            args.push(loc.file.clone());
        }
        (_, None) => {
            args.push(loc.file.clone());
        }
    }

    Ok((prog.to_owned(), args))
}

/// Choose editor command string from environment (`$EDITOR`, then `$VISUAL`, defaulting to `vi`).
pub fn detect_editor() -> String {
    for var in ["EDITOR", "VISUAL"] {
        if let Ok(val) = std::env::var(var) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return trimmed.to_owned();
            }
        }
    }
    "vi".to_owned()
}

fn escape_nix_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '$' => out.push_str("\\$"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn extract_meta_position(vm: &mut Vm, val: Value) -> Option<SourceLocation> {
    let forced = vm.force(val).ok()?;
    let aid = forced.as_attrset()?;
    let meta_sym = vm.interner.intern("meta");
    let meta_v = vm.heap.attrset_get(aid, meta_sym)?;
    let meta_forced = vm.force(meta_v).ok()?;
    let meta_aid = meta_forced.as_attrset()?;
    let pos_sym = vm.interner.intern("position");
    let pos_v = vm.heap.attrset_get(meta_aid, pos_sym)?;
    let pos_forced = vm.force(pos_v).ok()?;
    let (sid, _) = vm.heap.get_string(pos_forced, &vm.interner)?;
    parse_position_str(vm.interner.resolve(sid))
}

fn select_attr_path(vm: &mut Vm, mut cur: Value, segs: &[String]) -> Option<Value> {
    for seg in segs {
        let forced = vm.force(cur).ok()?;
        let aid = forced.as_attrset()?;
        let sym = vm.interner.intern(seg);
        cur = vm.heap.attrset_get(aid, sym)?;
    }
    Some(cur)
}

fn extract_unsafe_get_attr_pos(
    vm: &mut Vm,
    parent_val: Value,
    leaf_attr: &str,
) -> Option<SourceLocation> {
    let forced_parent = vm.force(parent_val).ok()?;
    forced_parent.as_attrset()?;
    let expr = format!(
        "{{ p }}: builtins.unsafeGetAttrPos \"{}\" p",
        escape_nix_string(leaf_attr)
    );
    let func_val = vm.eval_str(&expr).ok()?;
    let pos_val = vm
        .call_with_attr_args(func_val, vec![("p".to_owned(), forced_parent)])
        .ok()?;
    let pos_forced = vm.force(pos_val).ok()?;
    let json = vm.format_json(pos_forced).ok()?;
    parse_unsafe_get_attr_pos_json(&json)
}

/// Resolve an installable (or `.nix` file) to its `SourceLocation`.
#[allow(clippy::too_many_arguments)]
pub fn resolve_edit_location<ApplyOv, ApplyInc>(
    target: &str,
    use_daemon: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    include: &[String],
    apply_overrides: ApplyOv,
    apply_includes: ApplyInc,
) -> Result<SourceLocation, String>
where
    ApplyOv: FnOnce(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    ApplyInc: FnOnce(&mut Vm, Vec<String>),
{
    let trimmed = target.trim();
    let cfg = JixConfig::load();

    // 1. Fast path via warm `jixd` for `<installable>.meta.position`
    #[cfg(unix)]
    if parse_installable(trimmed).is_some() {
        let sock = eval_daemon::default_socket_path();
        let daemon_ready = if use_daemon || cfg.use_daemon {
            eval_daemon::unix::ensure_daemon_running(&sock).is_ok()
        } else {
            eval_daemon::unix::send_request(&sock, &eval_daemon::DaemonRequest::Ping).is_ok()
        };
        if daemon_ready {
            let cwd = std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .to_string_lossy()
                .into_owned();
            let req = eval_daemon::DaemonRequest::Eval {
                cwd,
                target: Some(format!("{trimmed}.meta.position")),
                expr: None,
                strict: false,
                json: false,
                raw: true,
                include: include.to_vec(),
                nix_args: Vec::new(),
                nix_argstrs: Vec::new(),
                options: cli_options.to_vec(),
                override_inputs: cli_override_inputs.to_vec(),
            };
            if let Ok(eval_daemon::DaemonResponse::EvalResult {
                ok: true, stdout, ..
            }) = eval_daemon::unix::send_request(&sock, &req)
                && let Some(loc) = parse_position_str(&stdout)
            {
                return Ok(loc);
            }
        }
    }
    #[cfg(not(unix))]
    let _ = use_daemon;

    // 2. Local VM resolution (`meta.position` -> `builtins.unsafeGetAttrPos`)
    let mut vm = Vm::new();
    apply_overrides(&mut vm, store_override, cli_options, cli_override_inputs);
    apply_includes(&mut vm, include.to_vec());

    if let Some(inst) = parse_installable(trimmed) {
        // 2a. Try `meta.position` on the evaluated installable
        if let Ok(val) = eval_installable(&mut vm, &inst, true)
            && let Some(loc) = extract_meta_position(&mut vm, val)
        {
            std::mem::forget(vm);
            return Ok(loc);
        }

        // 2b. Fall back to `builtins.unsafeGetAttrPos` on the parent attribute set
        if let Some(ref raw_attr) = inst.attr_path {
            let segs = split_attr_path(raw_attr);
            if !segs.is_empty()
                && let Ok(flake_val) = eval_flake(&mut vm, &inst.flake_ref, Span::default(), 0)
            {
                let system = cfg.system.clone().unwrap_or_else(detect_current_system);
                let mut candidates: Vec<Vec<String>> = Vec::with_capacity(3);
                let mut p1 = vec!["packages".to_owned(), system.clone()];
                p1.extend(segs.iter().cloned());
                candidates.push(p1);
                let mut p2 = vec!["legacyPackages".to_owned(), system];
                p2.extend(segs.iter().cloned());
                candidates.push(p2);
                candidates.push(segs);

                for cand in candidates {
                    if let Some((leaf, parent_segs)) = cand.split_last()
                        && let Some(parent_val) = select_attr_path(&mut vm, flake_val, parent_segs)
                        && let Some(loc) = extract_unsafe_get_attr_pos(&mut vm, parent_val, leaf)
                    {
                        std::mem::forget(vm);
                        return Ok(loc);
                    }
                }
            }
        } else if let Ok(src) = resolve_flake_source(&mut vm, &inst.flake_ref, Span::default(), 0) {
            let flake_nix = src.path.join("flake.nix");
            if flake_nix.exists() {
                std::mem::forget(vm);
                return Ok(SourceLocation {
                    file: flake_nix.to_string_lossy().into_owned(),
                    line: Some(1),
                    column: None,
                });
            }
        }

        std::mem::forget(vm);
        return Err(format!(
            "could not determine source position (`meta.position` or `builtins.unsafeGetAttrPos`) for '{trimmed}'"
        ));
    }

    // 3. Plain `.nix` file or directory containing `flake.nix` / `default.nix`
    let p = Path::new(trimmed);
    if p.exists() {
        let target_file = if p.is_dir() {
            if p.join("flake.nix").exists() {
                p.join("flake.nix")
            } else {
                p.join("default.nix")
            }
        } else {
            p.to_path_buf()
        };
        if target_file.is_file()
            && target_file
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e == "nix")
            && let Ok(val) = vm.eval_file(&target_file)
            && let Some(loc) = extract_meta_position(&mut vm, val)
        {
            std::mem::forget(vm);
            return Ok(loc);
        }
        let canon = target_file.canonicalize().unwrap_or(target_file);
        std::mem::forget(vm);
        return Ok(SourceLocation {
            file: canon.to_string_lossy().into_owned(),
            line: Some(1),
            column: None,
        });
    }

    std::mem::forget(vm);
    Err(format!(
        "target '{trimmed}' is neither a flake installable nor an existing path"
    ))
}

/// Entry point for `jix edit <installable> [--print]`.
#[allow(clippy::too_many_arguments)]
pub fn run_edit<ApplyOv, ApplyInc>(
    target: &str,
    print_only: bool,
    use_daemon: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    include: &[String],
    apply_overrides: ApplyOv,
    apply_includes: ApplyInc,
) -> ExitCode
where
    ApplyOv: FnOnce(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    ApplyInc: FnOnce(&mut Vm, Vec<String>),
{
    let loc = match resolve_edit_location(
        target,
        use_daemon,
        store_override,
        cli_options,
        cli_override_inputs,
        include,
        apply_overrides,
        apply_includes,
    ) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if print_only {
        println!("{}", loc.display_colon());
        return ExitCode::SUCCESS;
    }

    let editor = detect_editor();
    let (prog, args) = match build_editor_command(&editor, &loc) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    match Command::new(&prog).args(&args).status() {
        Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!(
                "error: failed to launch editor `{prog}` for '{}': {e}",
                loc.display_colon()
            );
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_position_str_handles_file_line_and_col() {
        assert_eq!(
            parse_position_str("/nix/store/abc-source/pkgs/by-name/he/hello/package.nix:42"),
            Some(SourceLocation {
                file: "/nix/store/abc-source/pkgs/by-name/he/hello/package.nix".to_owned(),
                line: Some(42),
                column: None,
            })
        );
        assert_eq!(
            parse_position_str("/home/user/flake.nix:17:9\n"),
            Some(SourceLocation {
                file: "/home/user/flake.nix".to_owned(),
                line: Some(17),
                column: Some(9),
            })
        );
        assert_eq!(
            parse_position_str("/home/user/default.nix"),
            Some(SourceLocation {
                file: "/home/user/default.nix".to_owned(),
                line: None,
                column: None,
            })
        );
        assert_eq!(parse_position_str("   "), None);
    }

    #[test]
    fn parse_unsafe_get_attr_pos_json_works() {
        let json = r#"{"column":5,"file":"/tmp/demo.nix","line":23}"#;
        let loc = parse_unsafe_get_attr_pos_json(json).unwrap();
        assert_eq!(loc.file, "/tmp/demo.nix");
        assert_eq!(loc.line, Some(23));
        assert_eq!(loc.column, Some(5));
        assert_eq!(loc.display_colon(), "/tmp/demo.nix:23");
        assert_eq!(parse_unsafe_get_attr_pos_json("null"), None);
    }

    #[test]
    fn build_editor_command_supports_standard_and_vscode_editors() {
        let loc = SourceLocation {
            file: "/nix/store/abc/package.nix".to_owned(),
            line: Some(88),
            column: None,
        };

        let (prog, args) = build_editor_command("nvim", &loc).unwrap();
        assert_eq!(prog, "nvim");
        assert_eq!(args, vec!["+88", "/nix/store/abc/package.nix"]);

        let (prog, args) = build_editor_command("vim -R", &loc).unwrap();
        assert_eq!(prog, "vim");
        assert_eq!(args, vec!["-R", "+88", "/nix/store/abc/package.nix"]);

        let (prog, args) = build_editor_command("code --wait", &loc).unwrap();
        assert_eq!(prog, "code");
        assert_eq!(
            args,
            vec!["--wait", "--goto", "/nix/store/abc/package.nix:88"]
        );

        let no_line = SourceLocation {
            file: "/tmp/a.nix".to_owned(),
            line: None,
            column: None,
        };
        let (prog, args) = build_editor_command("nano", &no_line).unwrap();
        assert_eq!(prog, "nano");
        assert_eq!(args, vec!["/tmp/a.nix"]);
    }

    #[test]
    fn unsafe_get_attr_pos_resolves_in_local_vm() {
        let tmp = std::env::temp_dir().join(format!("jix-edit-test-{}.nix", std::process::id()));
        std::fs::write(&tmp, "{\n  hello = 1;\n  world = 2;\n}\n").unwrap();
        let mut vm = Vm::new();
        let val = vm.eval_file(&tmp).unwrap();
        let loc = extract_unsafe_get_attr_pos(&mut vm, val, "world").unwrap();
        let canon = tmp.canonicalize().unwrap();
        assert_eq!(loc.file, canon.to_string_lossy());
        assert_eq!(loc.line, Some(3));
        let _ = std::fs::remove_file(&tmp);
    }
}
