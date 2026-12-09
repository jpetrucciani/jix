use ariadne::{Color, Label, Report, ReportKind, Source};
use jix_vm::{EvalError, RuntimeErrorKind, Vm};

/// Render an `EvalError` with `ariadne` source spans, "did you mean?" hints,
/// infinite-recursion cycle visualization, and smart trace filtering to stderr.
pub fn render_error(vm: &Vm, err: &EvalError) {
    render_error_opts(vm, err, false);
}

/// Format an `EvalError` into a multi-line string including file:line location, help hint,
/// and relevant Nix stack frames (used by `devenv`, `jixd`, and derivation extraction so
/// errors never collapse to a bare one-liner without file/line context).
pub fn format_eval_error(vm: &Vm, err: &EvalError, show_full_trace: bool) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let (source_id, span) = err.span_and_source();
    if let Some(file) = vm.sources.get(source_id) {
        let line = compute_line(&file.text, file.path.as_deref(), span.start as usize);
        let _ = write!(out, "{err} (at {}:{line})", file.name);
    } else {
        let _ = write!(out, "{err}");
    }
    if let Some(hint) = err.hint() {
        let _ = write!(out, "\n  help: {hint}");
    }
    if let EvalError::Runtime { ref trace, .. } = *err {
        let max_frames = if show_full_trace { 40 } else { 8 };
        let mut shown = 0usize;
        let mut hidden_internal = 0usize;
        for frame in trace {
            if shown >= max_frames {
                break;
            }
            if let Some(f) = vm.sources.get(frame.source_id) {
                if !show_full_trace && is_internal_lib_path(&f.name) {
                    hidden_internal += 1;
                    continue;
                }
                let line = compute_line(&f.text, f.path.as_deref(), frame.span.start as usize);
                let _ = write!(out, "\n  at {}:{line}: {}", f.name, frame.description);
                shown += 1;
            }
        }
        if hidden_internal > 0 {
            let _ = write!(
                out,
                "\n  ... ({hidden_internal} internal nixpkgs/lib frame(s) hidden; pass --show-trace to expand)"
            );
        }
    }
    out
}

pub fn render_error_opts(vm: &Vm, err: &EvalError, show_full_trace: bool) {
    let (source_id, span) = err.span_and_source();
    let Some(file) = vm.sources.get(source_id) else {
        eprintln!("error: {err}");
        if let Some(hint) = err.hint() {
            eprintln!("help: {hint}");
        }
        return;
    };

    let owned_fallback;
    let text: &str = if file.text.is_empty()
        && let Some(ref p) = file.path
        && let Ok(s) = std::fs::read_to_string(p)
    {
        owned_fallback = s;
        &owned_fallback
    } else {
        file.text.as_ref()
    };

    let len = text.len();
    let start = (span.start as usize).min(len);
    let end = (span.end as usize).max(start).min(len);
    let range = start..end;

    let mut report = Report::build(ReportKind::Error, (&file.name, range.clone()))
        .with_message(err.to_string())
        .with_label(
            Label::new((&file.name, range))
                .with_message(err.to_string())
                .with_color(Color::Red),
        );

    if let Some(hint) = err.hint() {
        report = report.with_help(hint);
    }

    let mut cross_file_frames: Vec<String> = Vec::new();
    let mut hidden_internal: usize = 0;

    if let EvalError::Runtime {
        kind, ref trace, ..
    } = *err
    {
        if kind == RuntimeErrorKind::InfiniteRecursion && !trace.is_empty() {
            // Render a crisp cycle diagram `A -> B -> C -> A` from the unwound thunk stack!
            let mut nodes: Vec<String> = Vec::new();
            for frame in trace.iter().rev().take(12) {
                let loc = format_frame_loc(vm, frame.source_id, frame.span.start as usize);
                let label = frame
                    .description
                    .strip_prefix("while evaluating ")
                    .unwrap_or(&frame.description);
                let node = format!("{label} ({loc})");
                if nodes.last() != Some(&node) {
                    nodes.push(node);
                }
            }
            if !nodes.is_empty() {
                let mut cycle = String::from("infinite recursion cycle:\n");
                for (i, n) in nodes.iter().enumerate() {
                    if i == 0 {
                        cycle.push_str(&format!("  ┌─▶ {n}\n"));
                    } else {
                        cycle.push_str(&format!("  │   └─▶ {n}\n"));
                    }
                }
                cycle.push_str("  └─────────┘ (cycles back)");
                report = report.with_note(cycle);
            }
        } else {
            let max_frames = if show_full_trace { 40 } else { 12 };
            let mut shown = 0usize;
            for frame in trace {
                if shown >= max_frames {
                    break;
                }
                if frame.source_id == source_id {
                    let fs = (frame.span.start as usize).min(len);
                    let fe = (frame.span.end as usize).max(fs).min(len);
                    report = report.with_label(
                        Label::new((&file.name, fs..fe))
                            .with_message(&frame.description)
                            .with_color(Color::Yellow),
                    );
                    shown += 1;
                } else if let Some(f) = vm.sources.get(frame.source_id) {
                    if !show_full_trace && is_internal_lib_path(&f.name) {
                        hidden_internal += 1;
                        continue;
                    }
                    let line = compute_line(&f.text, f.path.as_deref(), frame.span.start as usize);
                    cross_file_frames
                        .push(format!("  at {}:{line}: {}", f.name, frame.description));
                    shown += 1;
                }
            }
        }
    }

    let _ = report.finish().eprint((&file.name, Source::from(text)));
    for line in cross_file_frames {
        eprintln!("{line}");
    }
    if hidden_internal > 0 {
        eprintln!(
            "  ... ({hidden_internal} internal nixpkgs/lib frame(s) hidden; pass --show-trace to expand)"
        );
    }
}

fn is_internal_lib_path(name: &str) -> bool {
    name.starts_with("/nix/store/") && (name.contains("/lib/") || name.contains("/pkgs/stdenv/"))
}

fn compute_line(text: &str, path: Option<&std::path::Path>, offset: usize) -> usize {
    if !text.is_empty() {
        return text[..offset.min(text.len())]
            .bytes()
            .filter(|&b| b == b'\n')
            .count()
            + 1;
    }
    if let Some(p) = path
        && let Ok(s) = std::fs::read_to_string(p)
    {
        return s[..offset.min(s.len())]
            .bytes()
            .filter(|&b| b == b'\n')
            .count()
            + 1;
    }
    1
}

fn format_frame_loc(vm: &Vm, source_id: u32, offset: usize) -> String {
    if let Some(f) = vm.sources.get(source_id) {
        let line = compute_line(&f.text, f.path.as_deref(), offset);
        let short = f.name.rsplit('/').next().unwrap_or(&f.name);
        format!("{short}:{line}")
    } else {
        format!("<source #{source_id}>")
    }
}
