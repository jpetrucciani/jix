#![forbid(unsafe_code)]
//! `jix fix-hash` — Automatic fixed-output derivation (FOD) hash updater.
//!
//! Evaluates and builds a target via native `nix-daemon`, catches FOD hash mismatches
//! (`specified:` / `got:`), locates the exact `.nix` file & line (using `meta.position`,
//! `TracedVfs`, and FOD name heuristics for `hash`, `sha256`, `cargoHash`, `vendorHash`,
//! `npmDepsHash`, `pnpmDepsHash`, `outputHash`, etc.), patches the file in place, and
//! loops cleanly for chained FODs (e.g. `src.hash` followed by `cargoHash` or `vendorHash`).

use std::collections::HashSet;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use jix_cache::EvalCache;
use jix_vm::{Vm, build_derivation_with_store};
use serde::Serialize;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct HashMismatch {
    pub drv_path: Option<String>,
    pub specified: String,
    pub got: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PatchPlan {
    pub file: PathBuf,
    pub line: usize,
    pub old_line: String,
    pub new_line: String,
    pub specified: String,
    pub got: String,
    pub drv_path: Option<String>,
}

#[derive(Clone, Debug)]
pub struct FixHashArgs {
    pub target: Option<String>,
    pub file: Option<PathBuf>,
    pub expr: Option<String>,
    pub patch_path: Option<PathBuf>,
    pub dry_run: bool,
    pub max_rounds: usize,
    pub json: bool,
    pub include: Vec<String>,
}

/// Strip ANSI escape sequences (`\x1b[...m`) from daemon error text.
fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for ch in chars.by_ref() {
                if ch.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Parse a Nix fixed-output derivation hash mismatch from `nix-daemon` error output.
pub fn parse_hash_mismatch(raw: &str) -> Option<HashMismatch> {
    let cleaned = strip_ansi(raw);
    let mut drv_path: Option<String> = None;
    let mut specified: Option<String> = None;
    let mut got: Option<String> = None;

    for line in cleaned.lines() {
        let trimmed = line.trim();
        if drv_path.is_none()
            && trimmed.contains("hash mismatch")
            && let Some(start) = trimmed.find("/nix/store/")
        {
            let rest = &trimmed[start..];
            let end = rest.find(['\'', '"', ':', ' ']).unwrap_or(rest.len());
            if end > "/nix/store/".len() {
                drv_path = Some(rest[..end].to_owned());
            }
        }
        if let Some(val) = trimmed
            .strip_prefix("specified:")
            .or_else(|| trimmed.strip_prefix("wanted:"))
        {
            let v = val.trim().trim_matches(['\'', '"']).to_owned();
            if !v.is_empty() {
                specified = Some(v);
            }
        } else if let Some(val) = trimmed.strip_prefix("got:") {
            let v = val.trim().trim_matches(['\'', '"']).to_owned();
            if !v.is_empty() {
                got = Some(v);
            }
        }
    }

    Some(HashMismatch {
        drv_path,
        specified: specified?,
        got: got?,
    })
}

/// Return true if `hash` is Nix's zero/dummy hash (`lib.fakeHash`, `lib.fakeSha256`, etc.).
pub fn is_fake_hash(hash: &str) -> bool {
    let trimmed = hash.trim();
    if trimmed.is_empty() {
        return true;
    }
    if let Some((_, payload)) = trimmed.split_once('-') {
        let core = payload.trim_end_matches('=');
        return !core.is_empty() && core.bytes().all(|b| b == b'A');
    }
    let payload = trimmed.split_once(':').map(|(_, p)| p).unwrap_or(trimmed);
    !payload.is_empty() && payload.bytes().all(|b| b == b'0')
}

/// Return prioritized Nix attribute names matching the FOD derivation name.
pub fn preferred_hash_attrs(drv_path: Option<&str>) -> &'static [&'static str] {
    let lower = drv_path.unwrap_or("").to_ascii_lowercase();
    if lower.contains("cargo") {
        &["cargoHash", "cargoSha256", "hash", "outputHash"]
    } else if lower.contains("go-modules") || lower.contains("vendor") {
        &[
            "vendorHash",
            "vendorSha256",
            "cargoHash",
            "hash",
            "outputHash",
        ]
    } else if lower.contains("pnpm") {
        &["pnpmDepsHash", "hash", "outputHash"]
    } else if lower.contains("npm") {
        &["npmDepsHash", "npmDeps", "hash", "outputHash"]
    } else if lower.contains("yarn") {
        &["yarnHash", "hash", "outputHash"]
    } else if lower.contains("nuget") {
        &["nugetDepsHash", "hash", "outputHash"]
    } else {
        &[
            "hash",
            "sha256",
            "outputHash",
            "cargoHash",
            "vendorHash",
            "npmDepsHash",
            "pnpmDepsHash",
            "yarnHash",
            "narHash",
        ]
    }
}

const ALL_HASH_ATTRS: &[&str] = &[
    "hash",
    "sha256",
    "sha512",
    "outputHash",
    "cargoHash",
    "cargoSha256",
    "vendorHash",
    "vendorSha256",
    "npmDepsHash",
    "pnpmDepsHash",
    "yarnHash",
    "narHash",
];

fn line_assigns_attr<'a>(line: &'a str, attr: &str) -> Option<&'a str> {
    let trimmed = line.trim_start();
    let rest = trimmed.strip_prefix(attr)?;
    let rest = rest.trim_start();
    let after_eq = rest.strip_prefix('=')?;
    // Reject `==` comparisons
    if after_eq.starts_with('=') {
        return None;
    }
    Some(after_eq)
}

/// Search a single `.nix` file for the best matching line to patch for `mismatch`.
pub fn find_patch_in_file(path: &Path, mismatch: &HashMismatch) -> Option<PatchPlan> {
    let content = std::fs::read_to_string(path).ok()?;
    let preferred = preferred_hash_attrs(mismatch.drv_path.as_deref());

    // Pass 1: Exact literal match for `specified` (or bare hash without `sha256:` prefix).
    let bare_spec = mismatch
        .specified
        .split_once(':')
        .map(|(_, p)| p)
        .filter(|p| p.len() >= 32);

    let mut exact_candidates: Vec<(usize, usize, String, String)> = Vec::new();
    for (idx, line) in content.lines().enumerate() {
        let (needle, replacement) = if line.contains(&mismatch.specified) {
            (mismatch.specified.as_str(), mismatch.got.as_str())
        } else if let Some(bare) = bare_spec
            && line.contains(bare)
        {
            (bare, mismatch.got.as_str())
        } else {
            continue;
        };

        let priority = preferred
            .iter()
            .position(|a| line_assigns_attr(line, a).is_some())
            .unwrap_or(preferred.len() + 1);
        let new_line = line.replacen(needle, replacement, 1);
        exact_candidates.push((priority, idx + 1, line.to_owned(), new_line));
    }

    if let Some((_, line_no, old_line, new_line)) = exact_candidates
        .into_iter()
        .min_by_key(|(prio, line_no, _, _)| (*prio, *line_no))
    {
        return Some(PatchPlan {
            file: path.to_path_buf(),
            line: line_no,
            old_line,
            new_line,
            specified: mismatch.specified.clone(),
            got: mismatch.got.clone(),
            drv_path: mismatch.drv_path.clone(),
        });
    }

    // Pass 2: Fake-hash placeholders (`lib.fakeHash`, `lib.fakeSha256`, `""`) on hash attributes.
    if is_fake_hash(&mismatch.specified) {
        let mut fake_candidates: Vec<(usize, usize, String, String)> = Vec::new();
        let quoted_got = format!("\"{}\"", mismatch.got);
        for (idx, line) in content.lines().enumerate() {
            // Check explicit fakeHash tokens first
            for token in [
                "pkgs.lib.fakeHash",
                "lib.fakeHash",
                "pkgs.lib.fakeSha256",
                "lib.fakeSha256",
                "pkgs.lib.fakeSriHash",
                "lib.fakeSriHash",
                "lib.fakeSha512",
            ] {
                if line.contains(token) {
                    let priority = preferred
                        .iter()
                        .position(|a| line_assigns_attr(line, a).is_some())
                        .unwrap_or(preferred.len() + 1);
                    let new_line = line.replacen(token, &quoted_got, 1);
                    fake_candidates.push((priority, idx + 1, line.to_owned(), new_line));
                    break;
                }
            }
            // Also check `hash = "";` / `vendorHash = "";` / `cargoHash = "";`
            for &attr in ALL_HASH_ATTRS {
                if let Some(after_eq) = line_assigns_attr(line, attr) {
                    let rhs = after_eq.trim();
                    if rhs.starts_with("\"\"") {
                        let priority = preferred
                            .iter()
                            .position(|&a| a == attr)
                            .unwrap_or(preferred.len() + 2);
                        let new_line = line.replacen("\"\"", &quoted_got, 1);
                        fake_candidates.push((priority, idx + 1, line.to_owned(), new_line));
                        break;
                    }
                }
            }
        }

        if let Some((_, line_no, old_line, new_line)) = fake_candidates
            .into_iter()
            .min_by_key(|(prio, line_no, _, _)| (*prio, *line_no))
        {
            return Some(PatchPlan {
                file: path.to_path_buf(),
                line: line_no,
                old_line,
                new_line,
                specified: mismatch.specified.clone(),
                got: mismatch.got.clone(),
                drv_path: mismatch.drv_path.clone(),
            });
        }
    }

    None
}

/// Apply `plan` to its target file atomically (preserving trailing newline).
pub fn apply_patch(plan: &PatchPlan) -> Result<(), String> {
    let original = std::fs::read_to_string(&plan.file)
        .map_err(|e| format!("cannot read '{}': {e}", plan.file.display()))?;
    let trailing_nl = original.ends_with('\n');
    let mut lines: Vec<String> = original.lines().map(str::to_owned).collect();
    if plan.line == 0 || plan.line > lines.len() {
        return Err(format!(
            "line {} out of range in '{}'",
            plan.line,
            plan.file.display()
        ));
    }
    if lines[plan.line - 1] != plan.old_line {
        return Err(format!(
            "line {} in '{}' changed unexpectedly",
            plan.line,
            plan.file.display()
        ));
    }
    lines[plan.line - 1] = plan.new_line.clone();
    let mut updated = lines.join("\n");
    if trailing_nl {
        updated.push('\n');
    }

    let tmp = plan.file.with_extension("nix.jix-fix-hash.tmp");
    std::fs::write(&tmp, updated.as_bytes())
        .map_err(|e| format!("cannot write temp file '{}': {e}", tmp.display()))?;
    std::fs::rename(&tmp, &plan.file).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("cannot replace '{}': {e}", plan.file.display())
    })?;
    Ok(())
}

fn extract_meta_position_file(vm: &mut Vm, val: jix_value::Value) -> Option<PathBuf> {
    let forced = vm.force(val).ok()?;
    let aid = forced.as_attrset()?;
    let meta_sym = vm.interner.intern("meta");
    let meta_val = vm.heap.attrset_get(aid, meta_sym)?;
    let meta_forced = vm.force(meta_val).ok()?;
    let meta_aid = meta_forced.as_attrset()?;
    let pos_sym = vm.interner.intern("position");
    let pos_val = vm.heap.attrset_get(meta_aid, pos_sym)?;
    let pos_forced = vm.force(pos_val).ok()?;
    let (sid, _) = vm.heap.get_string(pos_forced, &vm.interner)?;
    let pos = vm.interner.resolve(sid);
    let file_part = pos.rsplit_once(':').map(|(f, _)| f).unwrap_or(pos);
    if file_part.starts_with("/nix/store/") || file_part.is_empty() {
        return None;
    }
    let p = PathBuf::from(file_part);
    p.exists().then_some(p)
}

fn format_patch_diff(plan: &PatchPlan, use_color: bool) -> String {
    let (red, green, cyan, bold, reset) = if use_color {
        ("\x1b[31m", "\x1b[32m", "\x1b[36m", "\x1b[1m", "\x1b[0m")
    } else {
        ("", "", "", "", "")
    };
    format!(
        "{bold}{cyan}{}:{}{reset}\n{red}- {}{reset}\n{green}+ {}{reset}",
        plan.file.display(),
        plan.line,
        plan.old_line,
        plan.new_line
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_fix_hash(
    args: &FixHashArgs,
    store_override: Option<&str>,
    cli_options: &[String],
    cli_override_inputs: &[String],
    nix_args: &[String],
    nix_argstrs: &[String],
    show_trace: bool,
    apply_overrides_fn: impl Fn(&mut Vm, Option<&str>, &[String], &[String]),
    apply_includes_fn: impl Fn(&mut Vm, Vec<String>),
    eval_target_fn: impl Fn(
        &mut Vm,
        Option<&str>,
        Option<&str>,
    ) -> Result<jix_value::Value, jix_vm::EvalError>,
    apply_func_args_fn: impl Fn(
        &mut Vm,
        jix_value::Value,
        &[String],
        &[String],
    ) -> Result<jix_value::Value, jix_vm::EvalError>,
    extract_drv_fn: impl Fn(
        &mut Vm,
        jix_value::Value,
    ) -> Result<(String, String, Option<String>), String>,
    cache_db_path_fn: impl Fn(&jix_vm::JixConfig) -> PathBuf,
) -> ExitCode {
    let use_color = std::io::stderr().is_terminal();
    let max_rounds = args.max_rounds.max(1);
    let mut applied: Vec<PatchPlan> = Vec::new();
    let mut seen_mismatches: HashSet<(String, String)> = HashSet::new();

    // If `--file` was provided without an explicit target, pass it as the target.
    let effective_target: Option<String> = args
        .target
        .clone()
        .or_else(|| args.file.as_ref().map(|p| p.to_string_lossy().into_owned()));

    for round in 1..=max_rounds {
        let mut vm = Vm::new();
        apply_overrides_fn(&mut vm, store_override, cli_options, cli_override_inputs);
        apply_includes_fn(&mut vm, args.include.clone());
        let cache = EvalCache::open(&cache_db_path_fn(&vm.config)).ok();
        if let Some(ref c) = cache {
            vm.attach_l15_cache(c);
        }
        vm.enable_vfs_tracing();

        let val = match eval_target_fn(&mut vm, effective_target.as_deref(), args.expr.as_deref())
            .and_then(|v| apply_func_args_fn(&mut vm, v, nix_args, nix_argstrs))
        {
            Ok(v) => v,
            Err(e) => {
                crate::diagnostics::render_error_opts(&vm, &e, show_trace);
                return ExitCode::FAILURE;
            }
        };

        let meta_pos_file = extract_meta_position_file(&mut vm, val);
        let (drv_path, expected_out, _main_prog) = match extract_drv_fn(&mut vm, val) {
            Ok(t) => t,
            Err(msg) => {
                eprintln!("error: {msg}");
                return ExitCode::FAILURE;
            }
        };

        // Collect prioritized candidate local `.nix` files.
        let mut candidates: Vec<PathBuf> = Vec::new();
        let mut seen_files: HashSet<PathBuf> = HashSet::new();
        let mut push_candidate = |p: PathBuf| {
            let canon = p.canonicalize().unwrap_or(p);
            if canon.is_file()
                && !canon.starts_with("/nix/store/")
                && seen_files.insert(canon.clone())
            {
                candidates.push(canon);
            }
        };

        if let Some(ref explicit) = args.patch_path {
            push_candidate(explicit.clone());
        }
        if let Some(ref file_arg) = args.file {
            push_candidate(file_arg.clone());
        }
        if let Some(mp) = meta_pos_file {
            push_candidate(mp);
        }
        if let Some(vfs) = vm.take_vfs_trace() {
            for p in crate::watch::collect_mutable_paths(&vfs) {
                if p.extension().is_some_and(|e| e == "nix") {
                    push_candidate(p);
                }
            }
        }

        if let Some(ref c) = cache {
            vm.flush_l15_cache(c);
        }

        match build_derivation_with_store(
            &vm,
            &drv_path,
            "out",
            &expected_out,
            store_override,
            !args.json,
        ) {
            Ok(outcome) => {
                std::mem::forget(vm);
                if args.json {
                    let report = serde_json::json!({
                        "status": if applied.is_empty() { "unchanged" } else { "fixed" },
                        "rounds": round,
                        "out_path": outcome.output_path,
                        "patches": applied,
                    });
                    if let Ok(s) = serde_json::to_string_pretty(&report) {
                        println!("{s}");
                    }
                } else if applied.is_empty() {
                    println!(
                        "jix fix-hash: build succeeded with no hash mismatches ({})",
                        outcome.output_path
                    );
                } else {
                    println!(
                        "jix fix-hash: applied {} hash fix(es) and verified build ({})",
                        applied.len(),
                        outcome.output_path
                    );
                }
                return ExitCode::SUCCESS;
            }
            Err(err_msg) => {
                std::mem::forget(vm);
                let Some(mismatch) = parse_hash_mismatch(&err_msg) else {
                    eprintln!("error: {err_msg}");
                    return ExitCode::FAILURE;
                };

                let key = (mismatch.specified.clone(), mismatch.got.clone());
                if !seen_mismatches.insert(key) {
                    eprintln!(
                        "error: repeated hash mismatch ({} -> {}) — aborting to avoid infinite loop",
                        mismatch.specified, mismatch.got
                    );
                    return ExitCode::FAILURE;
                }

                let plan = candidates
                    .iter()
                    .find_map(|p| find_patch_in_file(p, &mismatch));

                let Some(plan) = plan else {
                    eprintln!(
                        "error: found hash mismatch ({} -> {}) for {}, but could not locate '{}' in {} traced .nix file(s)",
                        mismatch.specified,
                        mismatch.got,
                        mismatch.drv_path.as_deref().unwrap_or("<fod>"),
                        mismatch.specified,
                        candidates.len()
                    );
                    eprintln!(
                        "hint: pass `--path <file.nix>` to point directly at the defining file"
                    );
                    return ExitCode::FAILURE;
                };

                if args.dry_run {
                    if args.json {
                        let report = serde_json::json!({
                            "status": "dry_run",
                            "patches": [plan],
                        });
                        if let Ok(s) = serde_json::to_string_pretty(&report) {
                            println!("{s}");
                        }
                    } else {
                        println!(
                            "jix fix-hash (dry-run):\n{}",
                            format_patch_diff(&plan, use_color)
                        );
                    }
                    return ExitCode::SUCCESS;
                }

                if let Err(e) = apply_patch(&plan) {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
                if !args.json {
                    eprintln!(
                        "jix fix-hash [round {round}/{max_rounds}]: patched\n{}",
                        format_patch_diff(&plan, use_color)
                    );
                }
                applied.push(plan);
            }
        }
    }

    eprintln!(
        "error: reached --max-rounds ({max_rounds}) after applying {} patch(es)",
        applied.len()
    );
    ExitCode::FAILURE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_modern_and_legacy_hash_mismatches() {
        let modern = "\x1b[31merror:\x1b[0m hash mismatch in fixed-output derivation '/nix/store/aaaa-foo-1.0-vendor.drv':\n         specified: sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=\n            got:    sha256-1234567890abcdef1234567890abcdef1234567890a=\n";
        let m = parse_hash_mismatch(modern).unwrap();
        assert_eq!(
            m.drv_path.as_deref(),
            Some("/nix/store/aaaa-foo-1.0-vendor.drv")
        );
        assert_eq!(
            m.specified,
            "sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="
        );
        assert_eq!(m.got, "sha256-1234567890abcdef1234567890abcdef1234567890a=");
        assert!(is_fake_hash(&m.specified));
        assert!(!is_fake_hash(&m.got));

        let legacy = "hash mismatch in fixed-output derivation '/nix/store/bbbb-src.drv':\n  wanted: sha256:0000000000000000000000000000000000000000000000000000\n  got:    sha256-zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz=";
        let m2 = parse_hash_mismatch(legacy).unwrap();
        assert!(is_fake_hash(&m2.specified));
        assert_eq!(
            m2.got,
            "sha256-zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz="
        );
    }

    #[test]
    fn find_and_apply_patch_handles_fake_hash_and_prefers_matching_attr() {
        let dir = std::env::temp_dir().join(format!("jix_fix_hash_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let nix_file = dir.join("pkg.nix");
        std::fs::write(
            &nix_file,
            r#"{ rustPlatform, fetchFromGitHub, lib }:
rustPlatform.buildRustPackage {
  pname = "demo";
  version = "1.0.0";
  src = fetchFromGitHub {
    owner = "example";
    repo = "demo";
    rev = "v1.0.0";
    hash = "sha256-OLDHASHOLDHASHOLDHASHOLDHASHOLDHASHOLDHASH0=";
  };
  cargoHash = lib.fakeHash;
}
"#,
        )
        .unwrap();

        // 1. Exact literal mismatch updates `src.hash`
        let m1 = HashMismatch {
            drv_path: Some("/nix/store/1111-source.drv".into()),
            specified: "sha256-OLDHASHOLDHASHOLDHASHOLDHASHOLDHASHOLDHASH0=".into(),
            got: "sha256-NEWHASHNEWHASHNEWHASHNEWHASHNEWHASHNEWHASH1=".into(),
        };
        let p1 = find_patch_in_file(&nix_file, &m1).unwrap();
        assert_eq!(p1.line, 9);
        assert!(p1.new_line.contains("NEWHASH"));
        apply_patch(&p1).unwrap();

        // 2. Fake hash mismatch for cargo-vendor updates `cargoHash = lib.fakeHash;`
        let m2 = HashMismatch {
            drv_path: Some("/nix/store/2222-demo-1.0.0-cargo-vendor.drv".into()),
            specified: "sha256-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=".into(),
            got: "sha256-CARGOHASHCARGOHASHCARGOHASHCARGOHASHCARGO2=".into(),
        };
        let p2 = find_patch_in_file(&nix_file, &m2).unwrap();
        assert_eq!(p2.line, 11);
        assert!(p2.new_line.contains("\"sha256-CARGOHASH"));
        apply_patch(&p2).unwrap();

        let final_txt = std::fs::read_to_string(&nix_file).unwrap();
        assert!(final_txt.contains("NEWHASHNEWHASH"));
        assert!(final_txt.contains("cargoHash = \"sha256-CARGOHASH"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
