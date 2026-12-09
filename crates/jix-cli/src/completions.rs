//! Dynamic flake attribute tab completion (`jix __complete-attr`, `jix completions <shell>`).
//!
//! Supports:
//! - Fast non-blocking evaluation via a running `jixd` Unix socket (without auto-spawning `jixd`)
//! - Clean local `Vm` fallback forcing only the attrset spine along the dotted path
//! - Top-level flake shorthand (`.#<partial>` suggests both top-level flake outputs like
//!   `packages.`, `devShells.`, `nixosConfigurations.`, `checks.`, `apps.`, `overlays.` AND
//!   current-system `packages.<sys>.*` / `apps.<sys>.*` / `legacyPackages.<sys>.*` attributes)
//! - Augmented `bash`, `zsh`, and `fish` completion scripts that hook `jix __complete-attr`
//!   whenever the current word contains `#`.

use std::collections::BTreeSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Command;
use clap_complete::Shell;
use jix_syntax::Span;
use jix_value::Value;
use jix_vm::{Vm, detect_current_system, eval_flake, split_attr_path};
use serde::Deserialize;

/// Maximum number of completion candidates printed for a single tab-completion request.
pub const MAX_COMPLETION_CANDIDATES: usize = 200;

/// Standard top-level flake output namespaces that contain nested attributes.
const TOP_LEVEL_CONTAINER_ATTRS: &[&str] = &[
    "apps",
    "checks",
    "darwinConfigurations",
    "darwinModules",
    "devShells",
    "formatter",
    "homeConfigurations",
    "homeModules",
    "hydraJobs",
    "legacyPackages",
    "lib",
    "nixosConfigurations",
    "nixosModules",
    "overlays",
    "packages",
    "templates",
];

/// Top-level flake output namespaces indexed by `<system>.<attr>`.
const SYSTEM_INDEXED_OUTPUTS: &[&str] =
    &["apps", "checks", "devShells", "legacyPackages", "packages"];

/// Parsed installable completion prefix (`<flake-ref>#<parent>.<leaf_prefix>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompletionPrefix {
    /// Raw flake reference text before `#` (e.g. `"."`, `"nixpkgs"`, `""`).
    pub raw_flake_ref: String,
    /// Normalized flake reference passed to the evaluator (`"."` when `raw_flake_ref` is empty).
    pub eval_flake_ref: String,
    /// Completed dotted attribute segments preceding the partial leaf.
    pub parent_segments: Vec<String>,
    /// Partial leaf attribute name being completed.
    pub leaf_prefix: String,
    /// Exact literal prefix to prepend to each formatted candidate (including `#` and trailing `.` if any).
    pub emit_prefix: String,
}

/// Parse a partial installable word containing `#` into `(flake_ref, parent_segments, leaf_prefix)`.
///
/// Returns `None` if `prefix` does not contain `#`.
pub fn parse_completion_prefix(prefix: &str) -> Option<CompletionPrefix> {
    let (raw_fref, after_hash) = prefix.split_once('#')?;
    let eval_flake_ref = if raw_fref.is_empty() {
        ".".to_owned()
    } else {
        raw_fref.to_owned()
    };

    // Locate the last unquoted `.` in `after_hash`.
    let mut in_quotes = false;
    let mut escaped = false;
    let mut last_dot: Option<usize> = None;
    for (idx, ch) in after_hash.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '.' if !in_quotes => last_dot = Some(idx),
            _ => {}
        }
    }

    let (parent_segments, leaf_prefix, emit_prefix) = if let Some(dot_idx) = last_dot {
        let parent_part = &after_hash[..dot_idx];
        let leaf_raw = &after_hash[dot_idx + 1..];
        (
            split_attr_path(parent_part),
            unquote_partial_segment(leaf_raw),
            format!("{raw_fref}#{parent_part}."),
        )
    } else {
        (
            Vec::new(),
            unquote_partial_segment(after_hash),
            format!("{raw_fref}#"),
        )
    };

    Some(CompletionPrefix {
        raw_flake_ref: raw_fref.to_owned(),
        eval_flake_ref,
        parent_segments,
        leaf_prefix,
        emit_prefix,
    })
}

fn unquote_partial_segment(raw: &str) -> String {
    let trimmed = raw.strip_prefix('"').unwrap_or(raw);
    let trimmed = trimmed.strip_suffix('"').unwrap_or(trimmed);
    let mut out = String::with_capacity(trimmed.len());
    let mut chars = trimmed.chars();
    while let Some(c) = chars.next() {
        if c == '\\'
            && let Some(next) = chars.next()
        {
            out.push(next);
            continue;
        }
        out.push(c);
    }
    out
}

/// Format a single attribute key segment for an installable path, quoting only when needed.
pub fn format_attr_segment(key: &str) -> String {
    let needs_quotes = key.is_empty()
        || key
            .chars()
            .any(|c| c == '.' || c == '"' || c == '\\' || c.is_ascii_whitespace());
    if !needs_quotes {
        return key.to_owned();
    }
    let mut out = String::with_capacity(key.len() + 2);
    out.push('"');
    for c in key.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Format a full completion candidate string from a parsed prefix and attribute key.
pub fn format_candidate(parsed: &CompletionPrefix, key: &str, append_dot: bool) -> String {
    let seg = format_attr_segment(key);
    if append_dot {
        format!("{}{seg}.", parsed.emit_prefix)
    } else {
        format!("{}{seg}", parsed.emit_prefix)
    }
}

fn should_append_dot_for_top_level(key: &str) -> bool {
    TOP_LEVEL_CONTAINER_ATTRS.contains(&key)
}

fn should_append_dot_for_nested(parent_segments: &[String]) -> bool {
    parent_segments.len() == 1 && SYSTEM_INDEXED_OUTPUTS.contains(&parent_segments[0].as_str())
}

/// Canonicalize local filesystem flake refs so `jixd` resolves them relative to our CWD.
fn canonicalize_flake_ref_for_daemon(flake_ref: &str) -> String {
    if let Some(rest) = flake_ref.strip_prefix("path:") {
        let (path_part, query) = rest.split_once('?').unwrap_or((rest, ""));
        if let Ok(canon) = Path::new(path_part).canonicalize() {
            return if query.is_empty() {
                format!("path:{}", canon.display())
            } else {
                format!("path:{}?{query}", canon.display())
            };
        }
        return flake_ref.to_owned();
    }
    if flake_ref == "."
        || flake_ref == ".."
        || flake_ref.starts_with("./")
        || flake_ref.starts_with("../")
    {
        let (path_part, query) = flake_ref.split_once('?').unwrap_or((flake_ref, ""));
        if let Ok(canon) = Path::new(path_part).canonicalize() {
            return if query.is_empty() {
                canon.to_string_lossy().into_owned()
            } else {
                format!("{}?{query}", canon.display())
            };
        }
    }
    flake_ref.to_owned()
}

fn escape_nix_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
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
    out.push('"');
    out
}

/// Build a self-contained Nix expression that returns JSON completion keys for `jixd`.
pub fn build_jixd_completion_expr(
    resolved_flake_ref: &str,
    parent_segments: &[String],
    leaf_prefix: &str,
    system: &str,
) -> String {
    let ref_lit = escape_nix_string(resolved_flake_ref);
    let pfx_lit = escape_nix_string(leaf_prefix);
    let sys_lit = escape_nix_string(system);
    let cap = MAX_COMPLETION_CANDIDATES;

    if parent_segments.is_empty() {
        format!(
            "let \
               f = builtins.getFlake {ref_lit}; \
               outs = if builtins.isAttrs (f.outputs or null) then f.outputs else f; \
               pfx = {pfx_lit}; \
               plen = builtins.stringLength pfx; \
               matches = s: plen == 0 || (builtins.stringLength s >= plen && builtins.substring 0 plen s == pfx); \
               take = n: xs: let len = builtins.length xs; k = if len < n then len else n; in builtins.genList (i: builtins.elemAt xs i) k; \
               keysOf = x: if builtins.isAttrs x then take {cap} (builtins.filter matches (builtins.attrNames x)) else []; \
               sys = {sys_lit}; \
               pkgs = outs.packages.${{sys}} or null; \
               apps = outs.apps.${{sys}} or null; \
               legacy = outs.legacyPackages.${{sys}} or null; \
             in {{ \
               top = keysOf outs; \
               shorthand = (keysOf pkgs) ++ (keysOf apps) ++ (keysOf legacy); \
             }}"
        )
    } else {
        let segs_nix: Vec<String> = parent_segments
            .iter()
            .map(|s| escape_nix_string(s))
            .collect();
        let segs_list = segs_nix.join(" ");
        format!(
            "let \
               f = builtins.getFlake {ref_lit}; \
               outs = if builtins.isAttrs (f.outputs or null) then f.outputs else f; \
               pfx = {pfx_lit}; \
               plen = builtins.stringLength pfx; \
               matches = s: plen == 0 || (builtins.stringLength s >= plen && builtins.substring 0 plen s == pfx); \
               take = n: xs: let len = builtins.length xs; k = if len < n then len else n; in builtins.genList (i: builtins.elemAt xs i) k; \
               keysOf = x: if builtins.isAttrs x then take {cap} (builtins.filter matches (builtins.attrNames x)) else []; \
               walk = root: segs: builtins.foldl' (acc: k: if builtins.isAttrs acc && builtins.hasAttr k acc then builtins.getAttr k acc else null) root segs; \
               segs = [ {segs_list} ]; \
               sys = {sys_lit}; \
               direct = walk outs segs; \
               target = if builtins.isAttrs direct then direct \
                 else let p = walk outs ([ \"packages\" sys ] ++ segs); in \
                   if builtins.isAttrs p then p \
                   else walk outs ([ \"legacyPackages\" sys ] ++ segs); \
             in {{ keys = keysOf target; }}"
        )
    }
}

#[derive(Deserialize)]
struct TopLevelCompletionJson {
    #[serde(default)]
    top: Vec<String>,
    #[serde(default)]
    shorthand: Vec<String>,
}

#[derive(Deserialize)]
struct NestedCompletionJson {
    #[serde(default)]
    keys: Vec<String>,
}

fn format_top_level_candidates(
    parsed: &CompletionPrefix,
    top_keys: &[String],
    shorthand_keys: &[String],
) -> Vec<String> {
    let mut set = BTreeSet::new();
    for k in top_keys {
        if k.starts_with(&parsed.leaf_prefix) {
            set.insert(format_candidate(
                parsed,
                k,
                should_append_dot_for_top_level(k),
            ));
        }
    }
    for k in shorthand_keys {
        if k.starts_with(&parsed.leaf_prefix) {
            set.insert(format_candidate(parsed, k, false));
        }
    }
    set.into_iter().take(MAX_COMPLETION_CANDIDATES).collect()
}

fn format_nested_candidates(parsed: &CompletionPrefix, keys: &[String]) -> Vec<String> {
    let append_dot = should_append_dot_for_nested(&parsed.parent_segments);
    let mut set = BTreeSet::new();
    for k in keys {
        if k.starts_with(&parsed.leaf_prefix) {
            set.insert(format_candidate(parsed, k, append_dot));
        }
    }
    set.into_iter().take(MAX_COMPLETION_CANDIDATES).collect()
}

#[cfg(unix)]
fn try_jixd_complete_attrs(
    parsed: &CompletionPrefix,
    resolved_ref: &str,
    system: &str,
) -> Option<Vec<String>> {
    use std::io::{BufRead, BufReader};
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

    // Fast non-spawning liveness check so stale sockets never delay tab completion.
    if !matches!(
        send_quick(&DaemonRequest::Ping, Duration::from_millis(80)),
        Some(DaemonResponse::Pong { .. })
    ) {
        return None;
    }

    let expr = build_jixd_completion_expr(
        resolved_ref,
        &parsed.parent_segments,
        &parsed.leaf_prefix,
        system,
    );
    let cwd = std::env::current_dir()
        .unwrap_or_else(|_| PathBuf::from("."))
        .to_string_lossy()
        .into_owned();
    let req = DaemonRequest::Eval {
        cwd,
        target: None,
        expr: Some(expr),
        strict: false,
        json: true,
        raw: false,
        include: Vec::new(),
        nix_args: Vec::new(),
        nix_argstrs: Vec::new(),
        options: Vec::new(),
        override_inputs: Vec::new(),
    };

    let DaemonResponse::EvalResult {
        ok: true, stdout, ..
    } = send_quick(&req, Duration::from_millis(1500))?
    else {
        return None;
    };

    if parsed.parent_segments.is_empty() {
        let data: TopLevelCompletionJson = serde_json::from_str(stdout.trim()).ok()?;
        Some(format_top_level_candidates(
            parsed,
            &data.top,
            &data.shorthand,
        ))
    } else {
        let data: NestedCompletionJson = serde_json::from_str(stdout.trim()).ok()?;
        Some(format_nested_candidates(parsed, &data.keys))
    }
}

#[cfg(not(unix))]
fn try_jixd_complete_attrs(
    _parsed: &CompletionPrefix,
    _resolved_ref: &str,
    _system: &str,
) -> Option<Vec<String>> {
    None
}

/// Walk an attrset spine lazily along `segments`, forcing only intermediate attrsets.
fn select_attrset_spine(
    vm: &mut Vm,
    root: Value,
    segments: &[&str],
) -> Option<jix_value::AttrSetId> {
    let mut cur = vm.force(root).ok()?;
    for &seg in segments {
        let aid = cur.as_attrset()?;
        let sym = vm.interner.intern(seg);
        let next = vm.heap.attrset_get(aid, sym)?;
        cur = vm.force(next).ok()?;
    }
    cur.as_attrset()
}

fn matching_keys_in_attrset(vm: &Vm, aid: jix_value::AttrSetId, leaf_prefix: &str) -> Vec<String> {
    let mut keys: Vec<String> = vm
        .heap
        .attrset_keys(aid)
        .iter()
        .map(|&sid| vm.interner.resolve(sid))
        .filter(|k| k.starts_with(leaf_prefix))
        .map(str::to_owned)
        .collect();
    keys.sort_unstable();
    keys.truncate(MAX_COMPLETION_CANDIDATES);
    keys
}

/// Local `Vm` fallback that forces only the attrset spine along `parsed.parent_segments`.
pub fn complete_flake_attrs_local(parsed: &CompletionPrefix, system: &str) -> Vec<String> {
    let mut vm = Vm::new();
    let Ok(flake_val) = eval_flake(&mut vm, &parsed.eval_flake_ref, Span::default(), 0) else {
        return Vec::new();
    };
    let Ok(flake_forced) = vm.force(flake_val) else {
        return Vec::new();
    };
    let Some(flake_aid) = flake_forced.as_attrset() else {
        return Vec::new();
    };

    let outputs_sym = vm.interner.intern("outputs");
    let outputs_val = vm
        .heap
        .attrset_get(flake_aid, outputs_sym)
        .and_then(|v| vm.force(v).ok())
        .filter(|v| v.as_attrset().is_some())
        .unwrap_or(flake_forced);
    let Some(outputs_aid) = outputs_val.as_attrset() else {
        return Vec::new();
    };

    if parsed.parent_segments.is_empty() {
        let top_keys = matching_keys_in_attrset(&vm, outputs_aid, &parsed.leaf_prefix);
        let mut shorthand = Vec::new();
        for ns in ["packages", "apps", "legacyPackages"] {
            if let Some(sub_aid) = select_attrset_spine(&mut vm, outputs_val, &[ns, system]) {
                shorthand.extend(matching_keys_in_attrset(&vm, sub_aid, &parsed.leaf_prefix));
            }
        }
        format_top_level_candidates(parsed, &top_keys, &shorthand)
    } else {
        let seg_refs: Vec<&str> = parsed.parent_segments.iter().map(String::as_str).collect();
        let target_aid = select_attrset_spine(&mut vm, outputs_val, &seg_refs)
            .or_else(|| {
                let mut path = Vec::with_capacity(seg_refs.len() + 2);
                path.push("packages");
                path.push(system);
                path.extend_from_slice(&seg_refs);
                select_attrset_spine(&mut vm, outputs_val, &path)
            })
            .or_else(|| {
                let mut path = Vec::with_capacity(seg_refs.len() + 2);
                path.push("legacyPackages");
                path.push(system);
                path.extend_from_slice(&seg_refs);
                select_attrset_spine(&mut vm, outputs_val, &path)
            });
        let Some(aid) = target_aid else {
            return Vec::new();
        };
        let keys = matching_keys_in_attrset(&vm, aid, &parsed.leaf_prefix);
        format_nested_candidates(parsed, &keys)
    }
}

/// Complete flake installable attributes for `prefix`, preferring a running `jixd` and
/// falling back cleanly to local `Vm` evaluation.
pub fn complete_flake_attrs(prefix: &str) -> Vec<String> {
    let Some(parsed) = parse_completion_prefix(prefix) else {
        return Vec::new();
    };
    let system = detect_current_system();
    let resolved_ref = canonicalize_flake_ref_for_daemon(&parsed.eval_flake_ref);

    if let Some(candidates) = try_jixd_complete_attrs(&parsed, &resolved_ref, &system) {
        return candidates;
    }
    complete_flake_attrs_local(&parsed, &system)
}

/// CLI handler for hidden `jix __complete-attr <prefix>`.
///
/// Always exits 0 silently on errors so shell completion never prints garbage to the prompt.
pub fn run_complete_attr(prefix: &str) -> ExitCode {
    let candidates = complete_flake_attrs(prefix);
    if !candidates.is_empty() {
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        for cand in candidates {
            if writeln!(out, "{cand}").is_err() {
                break;
            }
        }
    }
    ExitCode::SUCCESS
}

/// Generate a shell completion script for `jix`, augmented with dynamic `#` flake attribute
/// completion via `jix __complete-attr` for `bash`, `zsh`, and `fish`.
pub fn generate_completion_script(shell: Shell, cmd: &mut Command) -> String {
    let mut buf = Vec::new();
    clap_complete::generate(shell, cmd, "jix", &mut buf);
    let base = String::from_utf8(buf).unwrap_or_default();

    match shell {
        Shell::Bash => augment_bash_completions(base),
        Shell::Zsh => augment_zsh_completions(base),
        Shell::Fish => augment_fish_completions(base),
        _ => base,
    }
}

fn augment_bash_completions(mut script: String) -> String {
    const BASH_HOOK: &str = r##"
# Dynamic flake attribute completion hook for jix
_jix_dynamic() {
    local cur
    if [[ "${BASH_VERSINFO[0]}" -ge 4 ]]; then
        cur="$2"
    else
        cur="${COMP_WORDS[COMP_CWORD]}"
    fi
    if [[ "$cur" == *"#"* ]]; then
        local attrs
        attrs="$(jix __complete-attr "$cur" 2>/dev/null)"
        if [[ -n "$attrs" ]]; then
            local IFS=$'\n'
            COMPREPLY=( $(compgen -W "$attrs" -- "$cur") )
            if [[ "${#COMPREPLY[@]}" -eq 1 && "${COMPREPLY[0]}" == *. ]]; then
                compopt -o nospace 2>/dev/null || true
            fi
            return 0
        fi
    fi
    _jix "$@"
}

if [[ "${BASH_VERSINFO[0]}" -eq 4 && "${BASH_VERSINFO[1]}" -ge 4 || "${BASH_VERSINFO[0]}" -gt 4 ]]; then
    complete -F _jix_dynamic -o nosort -o bashdefault -o default jix
else
    complete -F _jix_dynamic -o bashdefault -o default jix
fi
"##;
    script.push_str(BASH_HOOK);
    script
}

fn augment_zsh_completions(script: String) -> String {
    const ZSH_WRAPPER: &str = r##"
# Dynamic flake attribute completion hook for jix
_jix() {
    local cur="${words[CURRENT]}"
    if [[ "$cur" == *"#"* ]]; then
        local -a attrs
        attrs=(${(f)"$(jix __complete-attr "$cur" 2>/dev/null)"})
        if (( ${#attrs} > 0 )); then
            compadd -Q -S '' -- "${attrs[@]}"
            return 0
        fi
    fi
    _jix_clap "$@"
}
"##;
    if script.contains("\n_jix() {\n") {
        let renamed = script.replacen("\n_jix() {\n", "\n_jix_clap() {\n", 1);
        if let Some(pos) = renamed.rfind("\nif [ \"$funcstack[1]\" = \"_jix\" ]; then") {
            let mut out = String::with_capacity(renamed.len() + ZSH_WRAPPER.len());
            out.push_str(&renamed[..pos]);
            out.push_str(ZSH_WRAPPER);
            out.push_str(&renamed[pos..]);
            return out;
        }
        return format!("{renamed}{ZSH_WRAPPER}");
    }
    // Fallback if clap_complete changes its zsh function header format.
    format!(
        "{script}\n_jix_dynamic() {{\n    local cur=\"${{words[CURRENT]}}\"\n    if [[ \"$cur\" == *\"#\"* ]]; then\n        local -a attrs\n        attrs=(${{(f)\"$(jix __complete-attr \"$cur\" 2>/dev/null)\"}})\n        if (( ${{#attrs}} > 0 )); then\n            compadd -Q -S '' -- \"${{attrs[@]}}\"\n            return 0\n        fi\n    fi\n    _jix \"$@\"\n}}\ncompdef _jix_dynamic jix\n"
    )
}

fn augment_fish_completions(mut script: String) -> String {
    const FISH_HOOK: &str = r#"
# Dynamic flake attribute completion hook for jix
function __fish_jix_has_flake_attr
    string match -q '*#*' -- (commandline -ct)
end

function __fish_jix_complete_attr
    set -l cur (commandline -ct)
    jix __complete-attr "$cur" 2>/dev/null
end

complete -c jix -n '__fish_jix_has_flake_attr' -f -a '(__fish_jix_complete_attr)'
"#;
    script.push_str(FISH_HOOK);
    script
}

/// CLI handler for `jix completions <shell>`.
pub fn run_completions(shell: Shell, cmd: &mut Command) -> ExitCode {
    let script = generate_completion_script(shell, cmd);
    let _ = std::io::stdout().write_all(script.as_bytes());
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_completion_prefix_handles_top_level_and_nested_paths() {
        assert_eq!(parse_completion_prefix("build"), None);

        let p = parse_completion_prefix(".#").unwrap();
        assert_eq!(p.raw_flake_ref, ".");
        assert_eq!(p.eval_flake_ref, ".");
        assert!(p.parent_segments.is_empty());
        assert_eq!(p.leaf_prefix, "");
        assert_eq!(p.emit_prefix, ".#");

        let p = parse_completion_prefix("#").unwrap();
        assert_eq!(p.raw_flake_ref, "");
        assert_eq!(p.eval_flake_ref, ".");
        assert_eq!(p.emit_prefix, "#");

        let p = parse_completion_prefix(".#pac").unwrap();
        assert_eq!(p.eval_flake_ref, ".");
        assert!(p.parent_segments.is_empty());
        assert_eq!(p.leaf_prefix, "pac");
        assert_eq!(p.emit_prefix, ".#");

        let p = parse_completion_prefix(".#packages.x86_64-linux.j").unwrap();
        assert_eq!(p.eval_flake_ref, ".");
        assert_eq!(p.parent_segments, vec!["packages", "x86_64-linux"]);
        assert_eq!(p.leaf_prefix, "j");
        assert_eq!(p.emit_prefix, ".#packages.x86_64-linux.");

        let p = parse_completion_prefix(".#packages.").unwrap();
        assert_eq!(p.parent_segments, vec!["packages"]);
        assert_eq!(p.leaf_prefix, "");
        assert_eq!(p.emit_prefix, ".#packages.");

        let p = parse_completion_prefix("nixpkgs#hel").unwrap();
        assert_eq!(p.raw_flake_ref, "nixpkgs");
        assert_eq!(p.eval_flake_ref, "nixpkgs");
        assert!(p.parent_segments.is_empty());
        assert_eq!(p.leaf_prefix, "hel");
        assert_eq!(p.emit_prefix, "nixpkgs#");

        let p = parse_completion_prefix(".#packages.\"a.b\".foo").unwrap();
        assert_eq!(p.parent_segments, vec!["packages", "a.b"]);
        assert_eq!(p.leaf_prefix, "foo");
        assert_eq!(p.emit_prefix, ".#packages.\"a.b\".");
    }

    #[test]
    fn candidate_formatting_and_quoting() {
        assert_eq!(format_attr_segment("x86_64-linux"), "x86_64-linux");
        assert_eq!(format_attr_segment("jix"), "jix");
        assert_eq!(format_attr_segment("foo.bar"), "\"foo.bar\"");
        assert_eq!(format_attr_segment("hello world"), "\"hello world\"");

        let top = parse_completion_prefix(".#").unwrap();
        let cands = format_top_level_candidates(
            &top,
            &[
                "packages".to_owned(),
                "devShells".to_owned(),
                "apps".to_owned(),
                "checks".to_owned(),
                "nixosConfigurations".to_owned(),
                "overlays".to_owned(),
            ],
            &["jix".to_owned(), "default".to_owned(), "jix".to_owned()],
        );
        assert!(cands.contains(&".#packages.".to_owned()));
        assert!(cands.contains(&".#devShells.".to_owned()));
        assert!(cands.contains(&".#nixosConfigurations.".to_owned()));
        assert!(cands.contains(&".#checks.".to_owned()));
        assert!(cands.contains(&".#apps.".to_owned()));
        assert!(cands.contains(&".#overlays.".to_owned()));
        assert!(cands.contains(&".#jix".to_owned()));
        assert!(cands.contains(&".#default".to_owned()));
        // Deduplicated and sorted
        let mut sorted = cands.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(cands, sorted);

        let nested_sys = parse_completion_prefix(".#packages.").unwrap();
        let sys_cands = format_nested_candidates(&nested_sys, &["x86_64-linux".to_owned()]);
        assert_eq!(sys_cands, vec![".#packages.x86_64-linux."]);

        let nested_pkg = parse_completion_prefix(".#packages.x86_64-linux.j").unwrap();
        let pkg_cands = format_nested_candidates(
            &nested_pkg,
            &["jix".to_owned(), "default".to_owned(), "jq".to_owned()],
        );
        assert_eq!(
            pkg_cands,
            vec![".#packages.x86_64-linux.jix", ".#packages.x86_64-linux.jq"]
        );
    }

    #[test]
    fn local_vm_completes_real_temp_flake_lazily() {
        let dir = std::env::temp_dir().join(format!("jix-complete-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sys = detect_current_system();
        let flake_nix = format!(
            r#"{{
  description = "test flake";
  outputs = {{ self }}: {{
    packages.{sys} = {{
      jix = {{ type = "derivation"; name = "jix"; }};
      default = {{ type = "derivation"; name = "default"; }};
      boom = builtins.throw "must not force leaf values during tab completion!";
    }};
    apps.{sys} = {{
      run-jix = {{ type = "app"; }};
    }};
    devShells.{sys} = {{
      default = {{}};
    }};
    overlays.default = final: prev: {{}};
  }};
}}"#
        );
        std::fs::write(dir.join("flake.nix"), flake_nix).unwrap();

        // Top-level `.#` returns container outputs AND packages.<sys>.* / apps.<sys>.* shorthand
        let p_top = parse_completion_prefix(&format!("{}#", dir.display())).unwrap();
        let top_cands = complete_flake_attrs_local(&p_top, &sys);
        assert!(top_cands.contains(&format!("{}#packages.", dir.display())));
        assert!(top_cands.contains(&format!("{}#devShells.", dir.display())));
        assert!(top_cands.contains(&format!("{}#apps.", dir.display())));
        assert!(top_cands.contains(&format!("{}#overlays.", dir.display())));
        assert!(top_cands.contains(&format!("{}#jix", dir.display())));
        assert!(top_cands.contains(&format!("{}#default", dir.display())));
        assert!(top_cands.contains(&format!("{}#run-jix", dir.display())));
        // Leaf values (like `boom = builtins.throw ...`) were NOT forced!
        assert!(top_cands.contains(&format!("{}#boom", dir.display())));

        // Nested `.#packages.<sys>.j`
        let p_nested =
            parse_completion_prefix(&format!("{}#packages.{sys}.j", dir.display())).unwrap();
        let nested_cands = complete_flake_attrs_local(&p_nested, &sys);
        assert_eq!(
            nested_cands,
            vec![format!("{}#packages.{sys}.jix", dir.display())]
        );

        // Verify the jixd completion Nix expression also evaluates cleanly on this flake!
        let expr_top = build_jixd_completion_expr(&dir.to_string_lossy(), &[], "", &sys);
        let mut vm = Vm::new();
        let val = vm.eval_str(&expr_top).expect("jixd top expr should eval");
        let json_str = vm.format_json(val).expect("jixd top expr JSON");
        let parsed_json: TopLevelCompletionJson = serde_json::from_str(&json_str).unwrap();
        assert!(parsed_json.top.contains(&"packages".to_owned()));
        assert!(parsed_json.shorthand.contains(&"jix".to_owned()));
        assert!(parsed_json.shorthand.contains(&"run-jix".to_owned()));

        let expr_nested = build_jixd_completion_expr(
            &dir.to_string_lossy(),
            &["packages".to_owned(), sys.clone()],
            "j",
            &sys,
        );
        let val2 = vm
            .eval_str(&expr_nested)
            .expect("jixd nested expr should eval");
        let json_str2 = vm.format_json(val2).expect("jixd nested expr JSON");
        let parsed_json2: NestedCompletionJson = serde_json::from_str(&json_str2).unwrap();
        assert_eq!(parsed_json2.keys, vec!["jix".to_owned()]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dynamic_completion_scripts_include_complete_attr_hook() {
        use clap::CommandFactory;

        // Unoptimized debug builds of clap's derived `Cli::command()` + `clap_complete::generate`
        // exceed Rust's 2 MiB default test-worker stack; run with standard 8 MiB main-thread stack.
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                for shell in [Shell::Bash, Shell::Zsh, Shell::Fish] {
                    let mut cmd = crate::Cli::command();
                    let script = generate_completion_script(shell, &mut cmd);
                    assert!(
                        script.contains("__complete-attr"),
                        "{shell:?} completion script missing __complete-attr hook"
                    );
                    assert!(
                        script.contains('#'),
                        "{shell:?} completion script missing '#' trigger check"
                    );
                    assert!(
                        script.contains("jix"),
                        "{shell:?} completion script missing 'jix'"
                    );
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
