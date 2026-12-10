//! `jix options [query]` — NixOS / nix-darwin / Home Manager option explorer.
//!
//! Evaluates options directly from a flake configuration (auto-detecting the current
//! hostname in `.#nixosConfigurations.<host>` or `.#darwinConfigurations.<host>`),
//! uses smart dotted prefix descent so targeted queries like `services.caddy` finish
//! without forcing all 20,000+ NixOS options, and shows type, default, current evaluated
//! value, description, and declaration file (with `--edit` to jump straight to `$EDITOR`).

use std::fmt::Write as _;
use std::io::IsTerminal;
use std::process::ExitCode;

use jix_vm::Vm;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug)]
pub struct OptionsQueryArgs {
    pub query: String,
    pub flake: Option<String>,
    pub value_only: bool,
    pub edit: bool,
    pub tui: bool,
    pub daemon: bool,
    pub limit: usize,
    pub json: bool,
    pub include: Vec<String>,
    pub options: Vec<(String, String)>,
    pub override_inputs: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptionMatch {
    pub path: String,
    #[serde(default)]
    pub type_desc: String,
    #[serde(default)]
    pub default_text: Option<String>,
    #[serde(default)]
    pub current_value: Option<String>,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub declarations: Vec<String>,
    #[serde(default)]
    pub position: Option<String>,
}

/// Split a flake config target like `.#nixosConfigurations.voyager` or `.#voyager` into
/// `(flake_ref, attr_path)` with smart auto-detection of the local hostname when omitted.
pub fn resolve_options_flake_target(spec: Option<&str>) -> (String, Option<String>) {
    match spec {
        None => (".".to_owned(), None),
        Some(s) => {
            if let Some((f, a)) = s.split_once('#') {
                let flake_ref = if f.is_empty() { "." } else { f };
                let attr = if a.is_empty() {
                    None
                } else {
                    Some(a.to_owned())
                };
                (flake_ref.to_owned(), attr)
            } else {
                (s.to_owned(), None)
            }
        }
    }
}

fn current_hostname() -> String {
    if let Ok(h) = std::fs::read_to_string("/etc/hostname") {
        let trimmed = h.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    if let Ok(h) = std::env::var("HOSTNAME")
        && !h.trim().is_empty()
    {
        return h.trim().to_owned();
    }
    if let Ok(out) = std::process::Command::new("hostname").output()
        && out.status.success()
    {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if let Some(short) = s.split('.').next()
            && !short.is_empty()
        {
            return short.to_owned();
        }
    }
    "default".to_owned()
}

/// Build the Nix expression that lazily explores `cfg.options` + `cfg.config` using
/// prefix pruning when `query` contains dotted path segments.
pub fn build_options_eval_expr(
    flake_ref: &str,
    attr_opt: Option<&str>,
    hostname: &str,
    query: &str,
    max_collect: usize,
) -> String {
    let flake_json = serde_json::to_string(flake_ref).unwrap_or_else(|_| "\".\"".to_owned());
    let host_json = serde_json::to_string(hostname).unwrap_or_else(|_| "\"default\"".to_owned());
    let query_json = serde_json::to_string(query).unwrap_or_else(|_| "\"\"".to_owned());

    let cfg_select = match attr_opt {
        Some(attr) => {
            let parts: Vec<String> = attr
                .split('.')
                .filter(|s| !s.is_empty())
                .map(|s| serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\"")))
                .collect();
            let list = parts.join(" ");
            format!(
                r#"
  cfg =
    let
      parts = [ {list} ];
      direct = getPath flake parts;
    in
    if direct != null && (direct ? options) then direct
    else if (builtins.length parts == 1) then
      let h = builtins.head parts; in
      if (flake.nixosConfigurations or {{}}) ? ${{h}} then flake.nixosConfigurations.${{h}}
      else if (flake.darwinConfigurations or {{}}) ? ${{h}} then flake.darwinConfigurations.${{h}}
      else if (flake.homeConfigurations or {{}}) ? ${{h}} then flake.homeConfigurations.${{h}}
      else throw "could not find configuration '${{h}}' in nixosConfigurations/darwinConfigurations/homeConfigurations"
    else
      throw "target attribute does not expose `.options`";"#
            )
        }
        None => format!(
            r#"
  host = {host_json};
  cfg =
    let
      nixos = flake.nixosConfigurations or {{}};
      darwin = flake.darwinConfigurations or {{}};
      home = flake.homeConfigurations or {{}};
    in
    if nixos ? ${{host}} then nixos.${{host}}
    else if darwin ? ${{host}} then darwin.${{host}}
    else if home ? ${{host}} then home.${{host}}
    else if builtins.attrNames nixos != [] then nixos.${{builtins.head (builtins.attrNames nixos)}}
    else if builtins.attrNames darwin != [] then darwin.${{builtins.head (builtins.attrNames darwin)}}
    else if builtins.attrNames home != [] then home.${{builtins.head (builtins.attrNames home)}}
    else throw "no nixosConfigurations, darwinConfigurations, or homeConfigurations found in flake";"#
        ),
    };

    format!(
        r#"let
  flake = builtins.getFlake {flake_json};
  getPath = set: path:
    builtins.foldl' (acc: k:
      if acc == null || !builtins.isAttrs acc || !(acc ? ${{k}}) then null else acc.${{k}}
    ) set path;
  {cfg_select}

  rawQuery = {query_json};
  qSegs = builtins.filter (s: builtins.isString s && s != "") (builtins.split "\\." rawQuery);

  # Descend as far as possible into cfg.options along exact dotted segments for fast lookup
  descend = opts: pathAcc: segs:
    if segs == [] || !builtins.isAttrs opts || (opts._type or null) == "option" then
      {{ node = opts; prefix = pathAcc; rem = segs; }}
    else
      let
        h = builtins.head segs;
        t = builtins.tail segs;
      in
      if opts ? ${{h}} then descend opts.${{h}} (pathAcc ++ [ h ]) t
      else {{ node = opts; prefix = pathAcc; rem = segs; }};

  start = descend cfg.options [] qSegs;

  safePretty = v:
    let
      t = builtins.tryEval (
        if builtins.isString v then builtins.toJSON v
        else if builtins.isBool v || builtins.isInt v || builtins.isFloat v || v == null then builtins.toJSON v
        else if builtins.isPath v then toString v
        else if builtins.isAttrs v && (v.type or null) == "derivation" then "<derivation ${{v.name or "?"}}>"
        else if builtins.isFunction v then "<function>"
        else if builtins.isList v then
          if builtins.length v > 6 then "[ <${{toString (builtins.length v)}} items> ]"
          else builtins.toJSON (map (x: if builtins.isAttrs x && (x.type or null) == "derivation" then "<drv:${{x.name or "?"}}>" else if builtins.isFunction x then "<fn>" else if builtins.isAttrs x then "<attrs>" else x) v)
        else if builtins.isAttrs v then
          let ks = builtins.attrNames v; in
          if builtins.length ks > 8 then "{{ <${{toString (builtins.length ks)}} attrs> }}"
          else "{{ ${{builtins.concatStringsSep ", " ks}} }}"
        else "<value>"
      );
    in
    if t.success then t.value else "<eval error>";

  extractOption = path: opt:
    let
      pathStr = builtins.concatStringsSep "." path;
      tDesc =
        let r = builtins.tryEval (opt.type.description or opt.type.name or ""); in
        if r.success && builtins.isString r.value then r.value else "";
      defText =
        let r = builtins.tryEval (
          if opt ? defaultText then
            if builtins.isAttrs opt.defaultText && (opt.defaultText ? text) then opt.defaultText.text
            else toString opt.defaultText
          else if opt ? default then safePretty opt.default
          else null
        ); in
        if r.success then r.value else null;
      curVal =
        let r = builtins.tryEval (
          let cv = getPath cfg.config path; in
          if cv == null then "null" else safePretty cv
        ); in
        if r.success then r.value else null;
      desc =
        let r = builtins.tryEval (
          if opt ? description then
            if builtins.isString opt.description then opt.description
            else if builtins.isAttrs opt.description && (opt.description ? text) then opt.description.text
            else ""
          else ""
        ); in
        if r.success then r.value else "";
      decls =
        let r = builtins.tryEval (map toString (opt.declarations or [])); in
        if r.success then r.value else [];
      pos =
        let r = builtins.tryEval (
          let p = builtins.unsafeGetAttrPos "default" opt; in
          if p != null then "${{p.file}}:${{toString p.line}}"
          else if decls != [] then builtins.head decls
          else null
        ); in
        if r.success then r.value else null;
    in {{
      path = pathStr;
      type_desc = tDesc;
      default_text = defText;
      current_value = curVal;
      description = desc;
      declarations = decls;
      position = pos;
    }};

  maxCollect = {max_collect};

  walk = depth: path: node: acc:
    if builtins.length acc >= maxCollect || depth > 6 then acc
    else if !builtins.isAttrs node then acc
    else if (node._type or null) == "option" then acc ++ [ (extractOption path node) ]
    else
      let
        ks = builtins.filter (k: k != "_module" && k != "_type") (builtins.attrNames node);
      in
      builtins.foldl' (a: k:
        if builtins.length a >= maxCollect then a
        else
          let child = builtins.tryEval node.${{k}}; in
          if !child.success then a
          else walk (depth + 1) (path ++ [ k ]) child.value a
      ) acc ks;

  collected = walk 0 start.prefix start.node [];
in
builtins.toJSON collected
"#
    )
}

/// Rank and filter option matches against `query` (exact > prefix > substring > token match).
pub fn filter_and_rank_options(
    mut items: Vec<OptionMatch>,
    query: &str,
    limit: usize,
) -> Vec<OptionMatch> {
    let q = query.trim().to_ascii_lowercase();
    if !q.is_empty() {
        let tokens: Vec<&str> = q
            .split(['.', ' ', '-', '_'])
            .filter(|t| !t.is_empty())
            .collect();
        items.retain(|opt| {
            let p = opt.path.to_ascii_lowercase();
            let d = opt.description.to_ascii_lowercase();
            p.contains(&q) || tokens.iter().all(|t| p.contains(t) || d.contains(t))
        });
        items.sort_by(|a, b| {
            let score = |opt: &OptionMatch| -> u8 {
                let p = opt.path.to_ascii_lowercase();
                if p == q {
                    0
                } else if p.starts_with(&q) {
                    1
                } else if p.contains(&q) {
                    2
                } else {
                    3
                }
            };
            score(a)
                .cmp(&score(b))
                .then_with(|| a.path.len().cmp(&b.path.len()))
                .then_with(|| a.path.cmp(&b.path))
        });
    } else {
        items.sort_by(|a, b| a.path.cmp(&b.path));
    }
    items.truncate(limit);
    items
}

pub fn format_options_report(matches: &[OptionMatch], use_color: bool) -> String {
    let (bold, cyan, green, yellow, dim, reset) = if use_color {
        (
            "\x1b[1m", "\x1b[36m", "\x1b[32m", "\x1b[33m", "\x1b[2m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "")
    };

    if matches.is_empty() {
        return "No matching options found.\n".to_owned();
    }

    let mut out = String::new();
    for (i, opt) in matches.iter().enumerate() {
        if i > 0 {
            let _ = writeln!(out);
        }
        let _ = writeln!(out, "{bold}{cyan}{}{reset}", opt.path);
        if !opt.type_desc.is_empty() {
            let _ = writeln!(out, "  {dim}type:{reset}    {}", opt.type_desc);
        }
        if let Some(ref val) = opt.current_value {
            let _ = writeln!(out, "  {dim}value:{reset}   {green}{val}{reset}");
        }
        if let Some(ref def) = opt.default_text {
            let _ = writeln!(out, "  {dim}default:{reset} {yellow}{def}{reset}");
        }
        let desc = opt.description.trim();
        if !desc.is_empty() {
            let first_line = desc.lines().next().unwrap_or("");
            let _ = writeln!(out, "  {dim}desc:{reset}    {first_line}");
        }
        if let Some(ref decl) = opt.declarations.first() {
            let _ = writeln!(out, "  {dim}declared:{reset} {decl}");
        }
    }
    out
}

fn open_option_in_editor(opt: &OptionMatch) -> ExitCode {
    let target_pos = opt
        .position
        .as_deref()
        .or_else(|| opt.declarations.first().map(String::as_str));
    let Some(pos) = target_pos else {
        eprintln!("error: option '{}' has no declaration path", opt.path);
        return ExitCode::FAILURE;
    };
    let (file, line) = match pos.rsplit_once(':') {
        Some((f, l)) if l.bytes().all(|b| b.is_ascii_digit()) => {
            (f, l.parse::<usize>().unwrap_or(1))
        }
        _ => (pos, 1),
    };
    let editor = std::env::var("VISUAL")
        .or_else(|_| std::env::var("EDITOR"))
        .unwrap_or_else(|_| "vi".to_owned());
    let mut cmd = std::process::Command::new(&editor);
    if editor.contains("code") || editor.contains("zed") || editor.contains("cursor") {
        cmd.args(["-g", &format!("{file}:{line}")]);
    } else {
        cmd.args([&format!("+{line}"), file]);
    }
    match cmd.status() {
        Ok(st) if st.success() => ExitCode::SUCCESS,
        Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("error launching editor '{editor}': {e}");
            ExitCode::FAILURE
        }
    }
}

pub fn run_options(vm: &mut Vm, opts: &OptionsQueryArgs) -> ExitCode {
    let (flake_ref, attr_opt) = resolve_options_flake_target(opts.flake.as_deref());
    let hostname = current_hostname();
    let effective_limit = if opts.tui {
        opts.limit.max(250)
    } else {
        opts.limit
    };
    let max_collect = effective_limit.saturating_mul(8).max(160);
    let expr = build_options_eval_expr(
        &flake_ref,
        attr_opt.as_deref(),
        &hostname,
        &opts.query,
        max_collect,
    );

    let json_owned: String = 'eval: {
        #[cfg(unix)]
        if opts.daemon {
            let sock = crate::eval_daemon::default_socket_path();
            if crate::eval_daemon::unix::ensure_daemon_running(&sock).is_ok() {
                let cwd = std::env::current_dir()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| ".".to_owned());
                let req = crate::eval_daemon::DaemonRequest::Eval {
                    cwd,
                    target: None,
                    expr: Some(expr.clone()),
                    strict: false,
                    json: false,
                    raw: true,
                    include: opts.include.clone(),
                    nix_args: Vec::new(),
                    nix_argstrs: Vec::new(),
                    options: opts.options.clone(),
                    override_inputs: opts.override_inputs.clone(),
                };
                if let Ok(crate::eval_daemon::DaemonResponse::EvalResult {
                    ok,
                    stdout,
                    stderr,
                    ..
                }) = crate::eval_daemon::unix::send_request(&sock, &req)
                {
                    if ok {
                        break 'eval stdout;
                    }
                    eprint!("{stderr}");
                    return ExitCode::FAILURE;
                }
            }
        }
        let val = match vm.eval_str(&expr) {
            Ok(v) => v,
            Err(e) => {
                crate::diagnostics::render_error(vm, &e);
                return ExitCode::FAILURE;
            }
        };
        let (json_id, _) = match vm.expect_string(val, jix_syntax::Span::default(), 0) {
            Ok(s) => s,
            Err(e) => {
                crate::diagnostics::render_error(vm, &e);
                return ExitCode::FAILURE;
            }
        };
        vm.interner.resolve(json_id).to_owned()
    };
    let raw_items: Vec<OptionMatch> = match serde_json::from_str(&json_owned) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error parsing evaluated options JSON: {e}");
            return ExitCode::FAILURE;
        }
    };

    let matches = filter_and_rank_options(raw_items, &opts.query, effective_limit);

    if opts.tui && !opts.json {
        let title = attr_opt
            .as_deref()
            .map(|a| format!("{flake_ref}#{a}"))
            .unwrap_or_else(|| format!("{flake_ref}#{hostname}"));
        match crate::tui_explore::run_options_tui(title, matches.clone(), String::new()) {
            Ok(Some(crate::tui_explore::OptionsTuiAction::Quit))
            | Ok(Some(crate::tui_explore::OptionsTuiAction::Continue)) => {
                return ExitCode::SUCCESS;
            }
            Ok(Some(crate::tui_explore::OptionsTuiAction::EditSelected(sel))) => {
                return open_option_in_editor(&sel);
            }
            Ok(Some(crate::tui_explore::OptionsTuiAction::PrintSelected(sel))) => {
                let use_color = std::io::stdout().is_terminal();
                print!("{}", format_options_report(&[sel], use_color));
                return ExitCode::SUCCESS;
            }
            Ok(None) => {
                // Non-TTY fallback: print standard formatted output below
            }
            Err(e) => {
                eprintln!("error running options TUI: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if opts.edit {
        let Some(first) = matches.first() else {
            eprintln!("error: no matching option found for '{}'", opts.query);
            return ExitCode::FAILURE;
        };
        return open_option_in_editor(first);
    }

    if opts.value_only {
        if let Some(first) = matches.first()
            && let Some(ref val) = first.current_value
        {
            println!("{val}");
            return ExitCode::SUCCESS;
        }
        eprintln!("error: no matching option found for '{}'", opts.query);
        return ExitCode::FAILURE;
    }

    if opts.json {
        match serde_json::to_string_pretty(&matches) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error serializing options JSON: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let use_color = std::io::stdout().is_terminal();
        print!("{}", format_options_report(&matches, use_color));
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_options_flake_target_splits_flake_and_attr() {
        assert_eq!(resolve_options_flake_target(None), (".".into(), None));
        assert_eq!(
            resolve_options_flake_target(Some(".#voyager")),
            (".".into(), Some("voyager".into()))
        );
        assert_eq!(
            resolve_options_flake_target(Some("path:/cfg#nixosConfigurations.voyager")),
            (
                "path:/cfg".into(),
                Some("nixosConfigurations.voyager".into())
            )
        );
    }

    #[test]
    fn filter_and_rank_options_prioritizes_exact_over_prefix_over_substring() {
        let items = vec![
            OptionMatch {
                path: "services.caddy.virtualHosts".into(),
                type_desc: "attrs".into(),
                default_text: Some("{}".into()),
                current_value: Some("{ g7c.us }".into()),
                description: "Caddy virtual hosts".into(),
                declarations: vec!["/nix/store/x/caddy.nix".into()],
                position: None,
            },
            OptionMatch {
                path: "services.caddy.enable".into(),
                type_desc: "boolean".into(),
                default_text: Some("false".into()),
                current_value: Some("true".into()),
                description: "Whether to enable Caddy web server.".into(),
                declarations: vec!["/nix/store/x/caddy.nix".into()],
                position: Some("/nix/store/x/caddy.nix:42".into()),
            },
            OptionMatch {
                path: "networking.firewall.enable".into(),
                type_desc: "boolean".into(),
                default_text: Some("true".into()),
                current_value: Some("true".into()),
                description: "Firewall".into(),
                declarations: vec![],
                position: None,
            },
        ];

        let ranked = filter_and_rank_options(items, "services.caddy.enable", 10);
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].path, "services.caddy.enable");

        let rendered = format_options_report(&ranked, false);
        assert!(rendered.contains("services.caddy.enable"));
        assert!(rendered.contains("boolean"));
        assert!(rendered.contains("true"));
    }
}
