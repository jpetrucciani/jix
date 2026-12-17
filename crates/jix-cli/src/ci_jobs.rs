//! Multi-core parallel `jix flake check` & `jix eval-jobs` (built-in `nix-eval-jobs` replacement).
//!
//! Discovers flake outputs (`checks`, `packages`, `devShells`, `apps`, `formatter`, `overlays`,
//! `nixosModules`, `homeManagerModules`, `darwinModules`, `templates`, `nixosConfigurations`) and
//! evaluates them in parallel across warm per-worker VMs sharing a lock-free read-only L1.5
//! `redb` cache (`Arc<EvalCache>`). Each worker evaluates the root flake ONCE and reuses all
//! forced `nixpkgs` / `packageSets` / overlay thunks across every output assigned to it.

use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use jix_cache::EvalCache;
use jix_value::{Value, ValueTag};
use jix_vm::{
    JixConfig, Vm, build_derivation_with_store, detect_current_system, eval_flake,
    eval_installable, parse_installable,
};
use parking_lot::Mutex;
use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct EvalJobLine {
    pub attr: String,
    #[serde(rename = "drvPath", skip_serializing_if = "Option::is_none")]
    pub drv_path: Option<String>,
    #[serde(rename = "outPath", skip_serializing_if = "Option::is_none")]
    pub out_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub system: String,
    #[serde(rename = "evalMs")]
    pub eval_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Options controlling `jix flake check`.
#[derive(Clone, Debug)]
pub struct FlakeCheckOptions {
    pub no_build: bool,
    pub all_systems: bool,
    pub jobs: Option<usize>,
    pub json: bool,
    pub keep_going: bool,
    /// Optional section filter (`checks`, `packages`, `devshells`, `apps`, `formatter`,
    /// `overlays`, `modules`, `templates`, `nixos`). `None` checks the full upstream schema.
    pub only: Option<Vec<String>>,
}

impl FlakeCheckOptions {
    fn includes(&self, canonical: &str) -> bool {
        let Some(ref list) = self.only else {
            return true;
        };
        list.iter().any(|raw| {
            let norm = raw.trim().to_ascii_lowercase().replace(['-', '_'], "");
            match canonical {
                "checks" => matches!(norm.as_str(), "check" | "checks"),
                "packages" => matches!(norm.as_str(), "pkg" | "pkgs" | "package" | "packages"),
                "devshells" => {
                    matches!(norm.as_str(), "shell" | "shells" | "devshell" | "devshells")
                }
                "formatter" => matches!(norm.as_str(), "fmt" | "formatter"),
                "apps" => matches!(norm.as_str(), "app" | "apps"),
                "overlays" => matches!(norm.as_str(), "overlay" | "overlays"),
                "modules" => matches!(
                    norm.as_str(),
                    "module"
                        | "modules"
                        | "nixosmodules"
                        | "homemanagermodules"
                        | "darwinmodules"
                        | "flakemodules"
                ),
                "templates" => matches!(norm.as_str(), "template" | "templates"),
                "nixos" => matches!(
                    norm.as_str(),
                    "nixos" | "hosts" | "nixosconfiguration" | "nixosconfigurations"
                ),
                _ => norm == canonical,
            }
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum CheckKind {
    Check,
    Package,
    DevShell,
    Formatter,
    App,
    Overlay,
    Module,
    Template,
    NixosConfiguration,
}

#[derive(Clone, Debug)]
struct FlakeCheckTask {
    attr_path: String,
    attr_segs: Vec<String>,
    kind: CheckKind,
    build: bool,
}

#[derive(Clone, Debug, Serialize)]
struct FlakeCheckReportItem {
    attr: String,
    kind: CheckKind,
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    #[serde(rename = "evalMs")]
    eval_ms: f64,
}

fn quote_attr_seg(seg: &str) -> String {
    if !seg.is_empty()
        && seg
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        && !seg.as_bytes()[0].is_ascii_digit()
    {
        seg.to_owned()
    } else {
        format!("\"{}\"", seg.replace('\\', "\\\\").replace('"', "\\\""))
    }
}

fn make_task(segs: &[&str], kind: CheckKind, build: bool) -> FlakeCheckTask {
    let attr_path = segs
        .iter()
        .map(|s| quote_attr_seg(s))
        .collect::<Vec<_>>()
        .join(".");
    FlakeCheckTask {
        attr_path,
        attr_segs: segs.iter().map(|s| (*s).to_owned()).collect(),
        kind,
        build,
    }
}

fn select_attr_segments(vm: &mut Vm, mut cur: Value, segs: &[String]) -> Result<Value, String> {
    for seg in segs {
        let v = vm.force(cur).map_err(|e| e.to_string())?;
        let aid = v.as_attrset().ok_or_else(|| {
            format!(
                "expected attrset while selecting '{seg}', got {}",
                v.type_name()
            )
        })?;
        let sym = vm.interner.intern(seg);
        cur = vm
            .heap
            .attrset_get(aid, sym)
            .ok_or_else(|| format!("attribute '{seg}' missing"))?;
    }
    Ok(cur)
}

fn discover_flake_check_tasks(
    vm: &mut Vm,
    fl: Value,
    sys: &str,
    opts: &FlakeCheckOptions,
) -> Vec<FlakeCheckTask> {
    let mut tasks = Vec::new();
    let top_keys = extract_attr_names(vm, fl);

    let systems_for = |vm: &mut Vm, section: &str| -> Vec<String> {
        let all = extract_nested_attr_names(vm, fl, &[section]);
        if opts.all_systems {
            all
        } else {
            all.into_iter().filter(|s| s == sys).collect()
        }
    };

    // 1. checks.<system>.* (evaluated and optionally built)
    if opts.includes("checks") && top_keys.iter().any(|k| k == "checks") {
        for s in systems_for(vm, "checks") {
            for name in extract_nested_attr_names(vm, fl, &["checks", &s]) {
                tasks.push(make_task(
                    &["checks", &s, &name],
                    CheckKind::Check,
                    !opts.no_build,
                ));
            }
        }
    }

    // 2. packages.<system>.* (derivation schema check)
    if opts.includes("packages") {
        if top_keys.iter().any(|k| k == "packages") {
            for s in systems_for(vm, "packages") {
                for name in extract_nested_attr_names(vm, fl, &["packages", &s]) {
                    tasks.push(make_task(
                        &["packages", &s, &name],
                        CheckKind::Package,
                        false,
                    ));
                }
            }
        }
        if top_keys.iter().any(|k| k == "defaultPackage") {
            for s in systems_for(vm, "defaultPackage") {
                tasks.push(make_task(
                    &["defaultPackage", &s],
                    CheckKind::Package,
                    false,
                ));
            }
        }
    }

    // 3. devShells.<system>.* (derivation schema check)
    if opts.includes("devshells") {
        if top_keys.iter().any(|k| k == "devShells") {
            for s in systems_for(vm, "devShells") {
                for name in extract_nested_attr_names(vm, fl, &["devShells", &s]) {
                    tasks.push(make_task(
                        &["devShells", &s, &name],
                        CheckKind::DevShell,
                        false,
                    ));
                }
            }
        }
        if top_keys.iter().any(|k| k == "devShell") {
            for s in systems_for(vm, "devShell") {
                tasks.push(make_task(&["devShell", &s], CheckKind::DevShell, false));
            }
        }
    }

    // 4. formatter.<system> (derivation schema check)
    if opts.includes("formatter") && top_keys.iter().any(|k| k == "formatter") {
        for s in systems_for(vm, "formatter") {
            tasks.push(make_task(&["formatter", &s], CheckKind::Formatter, false));
        }
    }

    // 5. apps.<system>.* (`type == "app"` & string `program`)
    if opts.includes("apps") {
        if top_keys.iter().any(|k| k == "apps") {
            for s in systems_for(vm, "apps") {
                for name in extract_nested_attr_names(vm, fl, &["apps", &s]) {
                    tasks.push(make_task(&["apps", &s, &name], CheckKind::App, false));
                }
            }
        }
        if top_keys.iter().any(|k| k == "defaultApp") {
            for s in systems_for(vm, "defaultApp") {
                tasks.push(make_task(&["defaultApp", &s], CheckKind::App, false));
            }
        }
    }

    // 6. overlays.* / overlay
    if opts.includes("overlays") {
        if top_keys.iter().any(|k| k == "overlays") {
            for name in extract_nested_attr_names(vm, fl, &["overlays"]) {
                tasks.push(make_task(&["overlays", &name], CheckKind::Overlay, false));
            }
        }
        if top_keys.iter().any(|k| k == "overlay") {
            tasks.push(make_task(&["overlay"], CheckKind::Overlay, false));
        }
    }

    // 7. Modules (`nixosModules`, `homeManagerModules`, `darwinModules`, `flakeModules`)
    if opts.includes("modules") {
        for section in [
            "nixosModules",
            "homeManagerModules",
            "darwinModules",
            "flakeModules",
        ] {
            if top_keys.iter().any(|k| k == section) {
                for name in extract_nested_attr_names(vm, fl, &[section]) {
                    tasks.push(make_task(&[section, &name], CheckKind::Module, false));
                }
            }
        }
    }

    // 8. templates.*
    if opts.includes("templates") && top_keys.iter().any(|k| k == "templates") {
        for name in extract_nested_attr_names(vm, fl, &["templates"]) {
            tasks.push(make_task(&["templates", &name], CheckKind::Template, false));
        }
    }

    // 9. nixosConfigurations.* (`config.system.build.toplevel`)
    if opts.includes("nixos") && top_keys.iter().any(|k| k == "nixosConfigurations") {
        for name in extract_nested_attr_names(vm, fl, &["nixosConfigurations"]) {
            tasks.push(make_task(
                &[
                    "nixosConfigurations",
                    &name,
                    "config",
                    "system",
                    "build",
                    "toplevel",
                ],
                CheckKind::NixosConfiguration,
                false,
            ));
        }
    }

    tasks
}

fn validate_task_value(
    wvm: &mut Vm,
    task: &FlakeCheckTask,
    val: Value,
    store_override: Option<&str>,
) -> Result<String, String> {
    match task.kind {
        CheckKind::Check
        | CheckKind::Package
        | CheckKind::DevShell
        | CheckKind::Formatter
        | CheckKind::NixosConfiguration => {
            let (drv_path, out_path, _) = extract_drv_basic(wvm, val)?;
            if task.build {
                let outcome = build_derivation_with_store(
                    wvm,
                    &drv_path,
                    "out",
                    &out_path,
                    store_override,
                    false,
                )?;
                Ok(outcome.output_path)
            } else {
                Ok(drv_path)
            }
        }
        CheckKind::App => {
            let v = wvm.force(val).map_err(|e| e.to_string())?;
            let aid = v
                .as_attrset()
                .ok_or_else(|| format!("expected app attrset, got {}", v.type_name()))?;
            let type_sym = wvm.interner.intern("type");
            let prog_sym = wvm.interner.intern("program");
            let type_val = wvm
                .heap
                .attrset_get(aid, type_sym)
                .ok_or_else(|| "app attrset is missing 'type'".to_owned())?;
            let type_val = wvm.force(type_val).map_err(|e| e.to_string())?;
            let (tsid, _) = wvm
                .heap
                .get_string(type_val, &wvm.interner)
                .ok_or_else(|| "app 'type' must be a string".to_owned())?;
            let tstr = wvm.interner.resolve(tsid);
            if tstr != "app" {
                return Err(format!("app 'type' must be \"app\", got \"{tstr}\""));
            }
            let prog_val = wvm
                .heap
                .attrset_get(aid, prog_sym)
                .ok_or_else(|| "app attrset is missing 'program'".to_owned())?;
            let prog_val = wvm.force(prog_val).map_err(|e| e.to_string())?;
            let (psid, _) = wvm
                .heap
                .get_string(prog_val, &wvm.interner)
                .ok_or_else(|| "app 'program' must be a string".to_owned())?;
            Ok(wvm.interner.resolve(psid).to_owned())
        }
        CheckKind::Overlay => {
            let v = wvm.force(val).map_err(|e| e.to_string())?;
            if matches!(v.tag(), ValueTag::Closure | ValueTag::Builtin) {
                Ok("overlay function".to_owned())
            } else {
                Err(format!(
                    "expected overlay function (final: prev: ...), got {}",
                    v.type_name()
                ))
            }
        }
        CheckKind::Module => {
            let v = wvm.force(val).map_err(|e| e.to_string())?;
            if matches!(
                v.tag(),
                ValueTag::AttrSet | ValueTag::Closure | ValueTag::Builtin | ValueTag::Path
            ) {
                Ok(format!("module ({})", v.type_name()))
            } else {
                Err(format!(
                    "expected module (attrset, function, or path), got {}",
                    v.type_name()
                ))
            }
        }
        CheckKind::Template => {
            let v = wvm.force(val).map_err(|e| e.to_string())?;
            let aid = v
                .as_attrset()
                .ok_or_else(|| format!("expected template attrset, got {}", v.type_name()))?;
            let path_sym = wvm.interner.intern("path");
            let desc_sym = wvm.interner.intern("description");
            let path_val = wvm
                .heap
                .attrset_get(aid, path_sym)
                .ok_or_else(|| "template is missing 'path'".to_owned())?;
            let path_val = wvm.force(path_val).map_err(|e| e.to_string())?;
            if !matches!(path_val.tag(), ValueTag::Path | ValueTag::String) {
                return Err(format!(
                    "template 'path' must be a path or string, got {}",
                    path_val.type_name()
                ));
            }
            let desc_val = wvm
                .heap
                .attrset_get(aid, desc_sym)
                .ok_or_else(|| "template is missing 'description'".to_owned())?;
            let desc_val = wvm.force(desc_val).map_err(|e| e.to_string())?;
            let (dsid, _) = wvm
                .heap
                .get_string(desc_val, &wvm.interner)
                .ok_or_else(|| "template 'description' must be a string".to_owned())?;
            Ok(wvm.interner.resolve(dsid).to_owned())
        }
    }
}

struct CheckProgressState {
    done: usize,
    passed: usize,
    failed: usize,
    active: Vec<String>,
    spinner_idx: usize,
    last_draw: Instant,
    tty_drawn: bool,
}

struct CheckProgress {
    enabled: bool,
    is_tty: bool,
    term_cols: usize,
    total: usize,
    started_at: Instant,
    state: Mutex<CheckProgressState>,
}

impl CheckProgress {
    fn new(enabled: bool, total: usize) -> Self {
        let is_tty = enabled
            && io::stderr().is_terminal()
            && std::env::var_os("NO_COLOR").is_none()
            && std::env::var("TERM").ok().as_deref() != Some("dumb");
        let term_cols = if is_tty {
            crate::tui_explore::detect_term_size().0
        } else {
            100
        };
        let now = Instant::now();
        Self {
            enabled,
            is_tty,
            term_cols,
            total,
            started_at: now,
            state: Mutex::new(CheckProgressState {
                done: 0,
                passed: 0,
                failed: 0,
                active: Vec::new(),
                spinner_idx: 0,
                last_draw: now - Duration::from_secs(1),
                tty_drawn: false,
            }),
        }
    }

    fn on_start(&self, attr: &str) {
        if !self.enabled {
            return;
        }
        let mut st = self.state.lock();
        st.active.push(attr.to_owned());
        if self.is_tty {
            self.draw_tty_locked(&mut st, false);
        }
    }

    fn on_done(&self, item: &FlakeCheckReportItem) {
        if !self.enabled {
            return;
        }
        let mut st = self.state.lock();
        if let Some(pos) = st.active.iter().position(|a| a == &item.attr) {
            st.active.swap_remove(pos);
        }
        st.done += 1;
        if item.ok {
            st.passed += 1;
        } else {
            st.failed += 1;
        }
        if self.is_tty && st.tty_drawn {
            let mut stderr = io::stderr().lock();
            let _ = write!(stderr, "\r\x1b[2K");
            let _ = stderr.flush();
            st.tty_drawn = false;
        }
        if item.ok {
            let detail = item.detail.as_deref().unwrap_or("");
            println!("  ✓ {} ({:.1}ms) -> {detail}", item.attr, item.eval_ms);
        } else {
            let err = item.error.as_deref().unwrap_or("unknown error");
            eprintln!("  ✗ {}: {err}", item.attr);
        }
        if self.is_tty && st.done < self.total {
            self.draw_tty_locked(&mut st, true);
        }
    }

    fn finish(&self) {
        if !self.is_tty {
            return;
        }
        let mut st = self.state.lock();
        st.active.clear();
        if st.tty_drawn {
            let mut stderr = io::stderr().lock();
            let _ = write!(stderr, "\r\x1b[2K");
            let _ = stderr.flush();
            st.tty_drawn = false;
        }
    }

    fn draw_tty_locked(&self, st: &mut CheckProgressState, force: bool) {
        if !force && st.last_draw.elapsed() < Duration::from_millis(80) {
            return;
        }
        st.last_draw = Instant::now();
        const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
        let frame = SPINNER[st.spinner_idx % SPINNER.len()];
        st.spinner_idx = st.spinner_idx.wrapping_add(1);
        let elapsed = self.started_at.elapsed().as_secs_f64();
        let cur = st
            .active
            .first()
            .map(|a| {
                let short = crate::tui_explore::truncate_chars(a, 42);
                format!(" · ⚙ {short}")
            })
            .unwrap_or_default();
        let raw_line = format!(
            "{frame} jix flake check [{elapsed:.1}s] · {}/{} · ✓ {} · ✗ {}{cur}",
            st.done, self.total, st.passed, st.failed,
        );
        let clamped =
            crate::tui_explore::truncate_chars(&raw_line, self.term_cols.saturating_sub(2).max(32));
        let payload = format!("\x1b[?2026h\r\x1b[2K{clamped}\x1b[?2026l");
        let mut stderr = io::stderr().lock();
        let _ = stderr.write_all(payload.as_bytes());
        let _ = stderr.flush();
        st.tty_drawn = true;
    }
}

/// Partition discovered flake check tasks into priority-ordered work units so:
/// 1. Heavy isolated targets (`nixosConfigurations`) always launch first at `t = 0` (1 per unit,
///    preventing 2-wave tail stalls).
/// 2. `checks.*` spread across up to 4 round-robin batches for parallelism on heavier check drvs.
/// 3. Light shared-`pkgs` outputs (`packages`, `devShells`, `formatter`, `apps`, `overlays`,
///    `modules`, `templates`) coalesce into 1–2 (or up to 4 when >200) warm-VM batches so
///    `nixpkgs` + overlays are only instantiated once/twice instead of once per core.
fn build_flake_check_work_units(
    tasks: Vec<FlakeCheckTask>,
    avail_workers: usize,
) -> (Vec<Vec<(usize, FlakeCheckTask)>>, usize) {
    let mut heavy: Vec<(usize, FlakeCheckTask)> = Vec::new();
    let mut checks: Vec<(usize, FlakeCheckTask)> = Vec::new();
    let mut light: Vec<(usize, FlakeCheckTask)> = Vec::new();

    for (idx, task) in tasks.into_iter().enumerate() {
        match task.kind {
            CheckKind::NixosConfiguration => heavy.push((idx, task)),
            CheckKind::Check => checks.push((idx, task)),
            _ => light.push((idx, task)),
        }
    }

    let heavy_count = heavy.len();
    let mut units: Vec<Vec<(usize, FlakeCheckTask)>> = Vec::new();

    // Priority 0: every NixOS configuration gets its own unit at the front of the queue.
    for item in heavy {
        units.push(vec![item]);
    }

    // Priority 1: `checks.*` distributed round-robin across up to 4 batches.
    if !checks.is_empty() {
        let n_batches = checks.len().min(avail_workers.clamp(1, 4));
        let mut batches: Vec<Vec<(usize, FlakeCheckTask)>> =
            (0..n_batches).map(|_| Vec::new()).collect();
        for (i, item) in checks.into_iter().enumerate() {
            batches[i % n_batches].push(item);
        }
        units.extend(batches.into_iter().filter(|b| !b.is_empty()));
    }

    // Priority 2: light shared-`pkgs` outputs coalesced into warm-VM batches.
    if !light.is_empty() {
        let max_light_batches = if !units.is_empty() {
            if light.len() > 200 { 4 } else { 2 }
        } else if light.len() <= 20 {
            2
        } else {
            4
        };
        let n_batches = light.len().min(avail_workers.clamp(1, max_light_batches));
        let mut batches: Vec<Vec<(usize, FlakeCheckTask)>> =
            (0..n_batches).map(|_| Vec::new()).collect();
        for (i, item) in light.into_iter().enumerate() {
            batches[i % n_batches].push(item);
        }
        units.extend(batches.into_iter().filter(|b| !b.is_empty()));
    }

    (units, heavy_count)
}

/// Evaluate (and optionally build) flake outputs & checks in parallel with full upstream schema parity!
pub fn run_flake_check(
    flake_ref: &str,
    opts: &FlakeCheckOptions,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    cache_path: &Path,
) -> ExitCode {
    let t0 = Instant::now();
    let sys = detect_current_system().to_owned();
    let cfg = JixConfig::load();
    let shared_cache: Option<Arc<EvalCache>> = if cfg.enable_l15_cache {
        EvalCache::open(cache_path).ok().map(Arc::new)
    } else {
        None
    };

    // Step 1: Discover all flake outputs to validate in a coordinator VM
    let mut vm = Vm::new();
    vm.record_drvs = !opts.no_build;
    apply_cli_opts_simple(&mut vm, store_override, cli_options, cli_override_inputs);
    if let Some(ref c) = shared_cache {
        vm.attach_l15_cache(c);
    }
    let mut fl_res = eval_flake(&mut vm, flake_ref, jix_syntax::Span::default(), 0);
    if fl_res
        .as_ref()
        .err()
        .is_some_and(jix_vm::EvalError::is_needs_drv_recording)
    {
        let mut retry_vm = Vm::new();
        retry_vm.record_drvs = true;
        apply_cli_opts_simple(
            &mut retry_vm,
            store_override,
            cli_options,
            cli_override_inputs,
        );
        if let Some(ref c) = shared_cache {
            retry_vm.attach_l15_cache(c);
        }
        fl_res = eval_flake(&mut retry_vm, flake_ref, jix_syntax::Span::default(), 0);
        std::mem::forget(vm);
        vm = retry_vm;
    }
    let fl = match fl_res {
        Ok(v) => v,
        Err(e) => {
            crate::diagnostics::render_error(&vm, &e);
            return ExitCode::FAILURE;
        }
    };
    let tasks = discover_flake_check_tasks(&mut vm, fl, &sys, opts);
    if let Some(ref c) = shared_cache {
        vm.flush_l15_cache(c);
    }
    std::mem::forget(vm);

    if tasks.is_empty() {
        if opts.json {
            println!(
                "{}",
                serde_json::json!({
                    "flake": flake_ref,
                    "system": sys,
                    "checked": 0,
                    "failed": 0,
                    "elapsed_ms": (t0.elapsed().as_secs_f64() * 10000.0).round() / 10.0,
                    "results": [],
                })
            );
        } else {
            eprintln!(
                "jix flake check: no checkable outputs found in '{flake_ref}' for {sys} ({:.1}ms)",
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        return ExitCode::SUCCESS;
    }

    let total_tasks = tasks.len();
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let requested_workers = opts.jobs.unwrap_or(avail).max(1);
    let (work_units, heavy_count) = build_flake_check_work_units(tasks, requested_workers);
    let default_cap = (heavy_count + 6).clamp(4, 16);
    let num_threads = opts
        .jobs
        .unwrap_or_else(|| avail.min(default_cap))
        .max(1)
        .min(work_units.len().max(1));

    if !opts.json {
        eprintln!(
            "jix flake check: checking {} flake output(s) for {} ({} worker(s){})...",
            total_tasks,
            if opts.all_systems {
                "all systems"
            } else {
                &sys
            },
            num_threads,
            if opts.no_build { ", --no-build" } else { "" },
        );
    }

    let pool = match rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .stack_size(32 * 1024 * 1024)
        .build()
    {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: failed to build thread pool: {e}");
            return ExitCode::FAILURE;
        }
    };

    let progress = CheckProgress::new(!opts.json, total_tasks);
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let flushed_l15 = std::sync::atomic::AtomicBool::new(false);
    let next_unit = std::sync::atomic::AtomicUsize::new(0);
    let keep_going = opts.keep_going;

    // Strict priority-ordered worker pool: each worker thread initializes ONE warm `Vm`
    // (sharing the lock-free read-only L1.5 cache), evaluates `flake_ref` once, and pulls
    // priority-ordered work units (heavy hosts first, then batched `checks` and shared-`pkgs`
    // `packages`). Reuses all forced `nixpkgs`/overlay thunks across every output in a unit.
    let collected: Mutex<Vec<(usize, FlakeCheckReportItem)>> =
        Mutex::new(Vec::with_capacity(total_tasks));
    pool.scope(|s| {
        for _ in 0..num_threads {
            s.spawn(|_| {
                let mut wvm: Option<(Vm, Result<Value, String>)> = None;
                let mut local_results: Vec<(usize, FlakeCheckReportItem)> = Vec::new();
                loop {
                    let uidx = next_unit.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(unit) = work_units.get(uidx) else {
                        break;
                    };

                    if wvm.is_none()
                        && (keep_going || !cancel.load(std::sync::atomic::Ordering::Acquire))
                    {
                        let mut vm_inst = Vm::new();
                        vm_inst.record_drvs = !opts.no_build;
                        apply_cli_opts_simple(
                            &mut vm_inst,
                            store_override,
                            cli_options,
                            cli_override_inputs,
                        );
                        if let Some(ref c) = shared_cache {
                            vm_inst.attach_l15_cache(c);
                        }
                        let fl_res =
                            eval_flake(&mut vm_inst, flake_ref, jix_syntax::Span::default(), 0)
                                .map_err(|e| e.to_string());
                        wvm = Some((vm_inst, fl_res));
                    }

                    let is_heavy_host_unit =
                        unit.len() == 1 && matches!(unit[0].1.kind, CheckKind::NixosConfiguration);

                    for (orig_idx, task) in unit {
                        if !keep_going && cancel.load(std::sync::atomic::Ordering::Acquire) {
                            let item = FlakeCheckReportItem {
                                attr: task.attr_path.clone(),
                                kind: task.kind,
                                ok: false,
                                detail: None,
                                error: Some("skipped after earlier failure".to_owned()),
                                eval_ms: 0.0,
                            };
                            progress.on_done(&item);
                            local_results.push((*orig_idx, item));
                            continue;
                        }
                        let wt = Instant::now();
                        progress.on_start(&task.attr_path);
                        let mut res = match wvm.as_mut() {
                            Some((vm_inst, Ok(fl_val))) => {
                                vm_inst.clear_exec_stacks();
                                select_attr_segments(vm_inst, *fl_val, &task.attr_segs).and_then(
                                    |val| validate_task_value(vm_inst, task, val, store_override),
                                )
                            }
                            Some((_, Err(e))) => Err(e.clone()),
                            None => Err("worker VM unavailable".to_owned()),
                        };
                        if let Err(ref msg) = res
                            && msg.contains("requires derivation recording")
                            && wvm.as_ref().is_some_and(|(v, _)| !v.record_drvs)
                        {
                            // IFD triggered during `--no-build` check: upgrade this worker VM
                            // to `record_drvs = true` and retry cleanly.
                            let mut retry_vm = Vm::new();
                            retry_vm.record_drvs = true;
                            apply_cli_opts_simple(
                                &mut retry_vm,
                                store_override,
                                cli_options,
                                cli_override_inputs,
                            );
                            if let Some(ref c) = shared_cache {
                                retry_vm.attach_l15_cache(c);
                            }
                            let fl_res = eval_flake(
                                &mut retry_vm,
                                flake_ref,
                                jix_syntax::Span::default(),
                                0,
                            )
                            .map_err(|e| e.to_string());
                            if let Some((old_vm, _)) = wvm.replace((retry_vm, fl_res)) {
                                std::mem::forget(old_vm);
                            }
                            res = match wvm.as_mut() {
                                Some((vm_inst, Ok(fl_val))) => {
                                    vm_inst.clear_exec_stacks();
                                    select_attr_segments(vm_inst, *fl_val, &task.attr_segs)
                                        .and_then(|val| {
                                            validate_task_value(vm_inst, task, val, store_override)
                                        })
                                }
                                Some((_, Err(e))) => Err(e.clone()),
                                None => Err("worker VM unavailable".to_owned()),
                            };
                        }
                        let eval_ms = wt.elapsed().as_secs_f64() * 1000.0;
                        let item = match res {
                            Ok(detail) => FlakeCheckReportItem {
                                attr: task.attr_path.clone(),
                                kind: task.kind,
                                ok: true,
                                detail: Some(detail),
                                error: None,
                                eval_ms: (eval_ms * 10.0).round() / 10.0,
                            },
                            Err(err) => {
                                if !keep_going {
                                    cancel.store(true, std::sync::atomic::Ordering::Release);
                                }
                                FlakeCheckReportItem {
                                    attr: task.attr_path.clone(),
                                    kind: task.kind,
                                    ok: false,
                                    detail: None,
                                    error: Some(err),
                                    eval_ms: (eval_ms * 10.0).round() / 10.0,
                                }
                            }
                        };
                        progress.on_done(&item);
                        local_results.push((*orig_idx, item));
                    }

                    // Drop the worker VM immediately after an isolated NixOS host evaluation so
                    // its ~1 GB bump arena is reclaimed instead of accumulating across multiple
                    // hosts on low-core/memory-constrained CI runners (`-j 4`).
                    // Only consume `flushed_l15` when the VM actually loaded the flake (`Ok(_)`),
                    // matching `tla/FlakeCheckPool.tla` (`HealthyCacheFlushed`).
                    if is_heavy_host_unit
                        && let Some((mut vm_inst, Ok(_))) = wvm.take()
                        && let Some(c) = shared_cache.as_ref()
                        && !flushed_l15.swap(true, std::sync::atomic::Ordering::AcqRel)
                    {
                        vm_inst.flush_l15_cache(c);
                    }
                }

                // Flush L1.5 bytecode cache from one healthy finished worker so cold runs persist
                // compiled `nixpkgs`/module bytecode without N-way redb write contention.
                if let (Some((mut vm_inst, Ok(_))), Some(c)) = (wvm, shared_cache.as_ref())
                    && !flushed_l15.swap(true, std::sync::atomic::Ordering::AcqRel)
                {
                    vm_inst.flush_l15_cache(c);
                }
                if !local_results.is_empty() {
                    collected.lock().extend(local_results);
                }
            });
        }
    });
    progress.finish();

    let mut indexed = collected.into_inner();
    indexed.sort_by_key(|(idx, _)| *idx);
    let reports: Vec<FlakeCheckReportItem> = indexed.into_iter().map(|(_, item)| item).collect();

    let failed = reports.iter().filter(|r| !r.ok).count();
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if opts.json {
        let doc = serde_json::json!({
            "flake": flake_ref,
            "system": sys,
            "checked": reports.len(),
            "failed": failed,
            "elapsed_ms": (total_ms * 10.0).round() / 10.0,
            "results": reports,
        });
        if let Ok(s) = serde_json::to_string_pretty(&doc) {
            println!("{s}");
        }
    } else if failed == 0 {
        eprintln!(
            "jix flake check: all {} output(s) passed in {total_ms:.1}ms",
            reports.len()
        );
    } else {
        eprintln!(
            "jix flake check: {failed}/{} output(s) failed in {total_ms:.1}ms",
            reports.len()
        );
    }

    if failed == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// Evaluate all derivations under a flake or attrset in parallel and emit NDJSON (`nix-eval-jobs` compatible).
pub fn run_eval_jobs(
    target: &str,
    jobs: Option<usize>,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    cache_path: &Path,
) -> ExitCode {
    let sys = detect_current_system().to_owned();
    let cfg = JixConfig::load();
    let shared_cache: Option<Arc<EvalCache>> = if cfg.enable_l15_cache {
        EvalCache::open(cache_path).ok().map(Arc::new)
    } else {
        None
    };

    let mut vm = Vm::new();
    apply_cli_opts_simple(&mut vm, store_override, cli_options, cli_override_inputs);
    if let Some(ref c) = shared_cache {
        vm.attach_l15_cache(c);
    }

    // Determine (base_ref, attr_prefix) and discover child attr names
    let has_explicit_attr = parse_installable(target)
        .as_ref()
        .and_then(|i| i.attr_path.as_deref())
        .is_some_and(|p| !p.is_empty());

    let (base_ref, prefix_path, root_val) = if let Some(inst) = parse_installable(target) {
        if let Some(ref ap) = inst.attr_path
            && !ap.is_empty()
        {
            let val = match eval_installable(&mut vm, &inst, false) {
                Ok(v) => v,
                Err(e) => {
                    crate::diagnostics::render_error(&vm, &e);
                    return ExitCode::FAILURE;
                }
            };
            (inst.flake_ref, ap.clone(), val)
        } else {
            let fl = match eval_flake(&mut vm, &inst.flake_ref, jix_syntax::Span::default(), 0) {
                Ok(v) => v,
                Err(e) => {
                    crate::diagnostics::render_error(&vm, &e);
                    return ExitCode::FAILURE;
                }
            };
            let pnames = extract_nested_attr_names(&mut vm, fl, &["packages", &sys]);
            if !pnames.is_empty() {
                (inst.flake_ref, format!("packages.{sys}"), fl)
            } else {
                (inst.flake_ref, format!("checks.{sys}"), fl)
            }
        }
    } else {
        let fl = match eval_flake(&mut vm, target, jix_syntax::Span::default(), 0) {
            Ok(v) => v,
            Err(e) => {
                crate::diagnostics::render_error(&vm, &e);
                return ExitCode::FAILURE;
            }
        };
        let pnames = extract_nested_attr_names(&mut vm, fl, &["packages", &sys]);
        let pref = if !pnames.is_empty() {
            format!("packages.{sys}")
        } else {
            format!("checks.{sys}")
        };
        (target.to_owned(), pref, fl)
    };

    let attr_names = if has_explicit_attr {
        extract_attr_names(&mut vm, root_val)
    } else {
        let segs: Vec<&str> = prefix_path.split('.').collect();
        extract_nested_attr_names(&mut vm, root_val, &segs)
    };
    if let Some(ref c) = shared_cache {
        vm.flush_l15_cache(c);
    }
    std::mem::forget(vm);

    if attr_names.is_empty() {
        return ExitCode::SUCCESS;
    }

    let num_threads = jobs
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        })
        .min(attr_names.len().max(1));

    let pool = match rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .stack_size(32 * 1024 * 1024)
        .build()
    {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: failed to build thread pool: {e}");
            return ExitCode::FAILURE;
        }
    };

    let root_inst_str = format!("{base_ref}#{prefix_path}");
    let lines: Vec<EvalJobLine> = pool.install(|| {
        attr_names
            .par_iter()
            .map_init(
                || {
                    let mut wvm = Vm::new();
                    apply_cli_opts_simple(
                        &mut wvm,
                        store_override,
                        cli_options,
                        cli_override_inputs,
                    );
                    if let Some(ref c) = shared_cache {
                        wvm.attach_l15_cache(c);
                    }
                    let root_res = parse_installable(&root_inst_str)
                        .ok_or_else(|| format!("invalid installable '{root_inst_str}'"))
                        .and_then(|inst| {
                            eval_installable(&mut wvm, &inst, false).map_err(|e| e.to_string())
                        });
                    (wvm, root_res)
                },
                |(wvm, root_res), attr| {
                    let wt = Instant::now();
                    wvm.clear_exec_stacks();
                    let full_attr = format!("{prefix_path}.{}", quote_attr_seg(attr));
                    let res = match root_res {
                        Ok(root_v) => {
                            select_attr_segments(wvm, *root_v, std::slice::from_ref(attr))
                                .and_then(|val| extract_drv_basic(wvm, val))
                        }
                        Err(e) => Err(e.clone()),
                    };
                    let eval_ms = wt.elapsed().as_secs_f64() * 1000.0;
                    match res {
                        Ok((drv_path, out_path, name)) => EvalJobLine {
                            attr: full_attr,
                            drv_path: Some(drv_path),
                            out_path: Some(out_path),
                            name,
                            system: sys.clone(),
                            eval_ms,
                            error: None,
                        },
                        Err(e) => EvalJobLine {
                            attr: full_attr,
                            drv_path: None,
                            out_path: None,
                            name: None,
                            system: sys.clone(),
                            eval_ms,
                            error: Some(e),
                        },
                    }
                },
            )
            .collect()
    });

    let mut had_error = false;
    for line in &lines {
        if line.error.is_some() {
            had_error = true;
        }
        if let Ok(s) = serde_json::to_string(line) {
            println!("{s}");
        }
    }
    if had_error {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn apply_cli_opts_simple(
    vm: &mut Vm,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
) {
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
}

fn extract_attr_names(vm: &mut Vm, val: Value) -> Vec<String> {
    let Ok(v) = vm.force(val) else {
        return Vec::new();
    };
    let Some(aid) = v.as_attrset() else {
        return Vec::new();
    };
    let mut names: Vec<String> = vm
        .heap
        .attrset_keys(aid)
        .iter()
        .map(|&k| vm.interner.resolve(k).to_owned())
        .collect();
    names.sort_unstable();
    names
}

fn extract_nested_attr_names(vm: &mut Vm, mut cur: Value, path: &[&str]) -> Vec<String> {
    for seg in path {
        let Ok(v) = vm.force(cur) else {
            return Vec::new();
        };
        let Some(aid) = v.as_attrset() else {
            return Vec::new();
        };
        let sym = vm.interner.intern(seg);
        let Some(next) = vm.heap.attrset_get(aid, sym) else {
            return Vec::new();
        };
        cur = next;
    }
    extract_attr_names(vm, cur)
}

fn extract_drv_basic(vm: &mut Vm, val: Value) -> Result<(String, String, Option<String>), String> {
    let v = vm.force(val).map_err(|e| e.to_string())?;
    if v.tag() != ValueTag::AttrSet {
        return Err(format!(
            "expected a derivation attrset, got {}",
            v.type_name()
        ));
    }
    let aid = v.as_attrset().unwrap();
    let drv_sym = vm.interner.intern("drvPath");
    let out_sym = vm.interner.intern("outPath");
    let name_sym = vm.interner.intern("name");

    let drv_val = vm
        .heap
        .attrset_get(aid, drv_sym)
        .ok_or_else(|| "attrset is missing 'drvPath'".to_owned())?;
    let drv_val = vm.force(drv_val).map_err(|e| e.to_string())?;
    let (drv_sid, _) = vm
        .heap
        .get_string(drv_val, &vm.interner)
        .ok_or_else(|| "'drvPath' is not a string".to_owned())?;
    let drv_path = vm.interner.resolve(drv_sid).to_owned();

    let out_path = if let Some(ov) = vm.heap.attrset_get(aid, out_sym)
        && let Ok(ov) = vm.force(ov)
        && let Some((sid, _)) = vm.heap.get_string(ov, &vm.interner)
    {
        vm.interner.resolve(sid).to_owned()
    } else {
        String::new()
    };

    let name = if let Some(nv) = vm.heap.attrset_get(aid, name_sym)
        && let Ok(nv) = vm.force(nv)
        && let Some((sid, _)) = vm.heap.get_string(nv, &vm.interner)
    {
        Some(vm.interner.resolve(sid).to_owned())
    } else {
        None
    };

    Ok((drv_path, out_path, name))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quote_attr_seg_quotes_dotted_and_numeric_names() {
        assert_eq!(quote_attr_seg("hello-world"), "hello-world");
        assert_eq!(quote_attr_seg("x86_64-linux"), "x86_64-linux");
        assert_eq!(quote_attr_seg("python3.14"), "\"python3.14\"");
        assert_eq!(quote_attr_seg("123pkg"), "\"123pkg\"");
    }

    #[test]
    fn discover_flake_check_tasks_covers_full_schema_and_only_filter() {
        let tmp = std::env::temp_dir().join(format!("jix-flake-check-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let sys = detect_current_system();
        std::fs::write(
            tmp.join("flake.nix"),
            format!(
                r#"{{
  outputs = {{ self }}: {{
    checks.{sys}.c1 = derivation {{ name = "c1"; system = "{sys}"; builder = "/bin/sh"; }};
    packages.{sys}.default = derivation {{ name = "pkg"; system = "{sys}"; builder = "/bin/sh"; }};
    devShells.{sys}.default = derivation {{ name = "dev"; system = "{sys}"; builder = "/bin/sh"; }};
    formatter.{sys} = derivation {{ name = "fmt"; system = "{sys}"; builder = "/bin/sh"; }};
    apps.{sys}.default = {{ type = "app"; program = "/bin/echo"; }};
    overlays.default = final: prev: {{}};
    nixosModules.default = {{ ... }}: {{}};
    templates.basic = {{ path = ./.; description = "Basic template"; }};
  }};
}}
"#
            ),
        )
        .unwrap();

        let mut vm = Vm::new();
        let flake_ref = format!("path:{}", tmp.display());
        let fl = eval_flake(&mut vm, &flake_ref, jix_syntax::Span::default(), 0).unwrap();
        let opts = FlakeCheckOptions {
            no_build: true,
            all_systems: false,
            jobs: Some(2),
            json: false,
            keep_going: true,
            only: None,
        };
        let tasks = discover_flake_check_tasks(&mut vm, fl, &sys, &opts);
        let kinds: Vec<CheckKind> = tasks.iter().map(|t| t.kind).collect();
        assert!(kinds.contains(&CheckKind::Check));
        assert!(kinds.contains(&CheckKind::Package));
        assert!(kinds.contains(&CheckKind::DevShell));
        assert!(kinds.contains(&CheckKind::Formatter));
        assert!(kinds.contains(&CheckKind::App));
        assert!(kinds.contains(&CheckKind::Overlay));
        assert!(kinds.contains(&CheckKind::Module));
        assert!(kinds.contains(&CheckKind::Template));

        // Validate every discovered output directly off shared `fl`!
        for task in &tasks {
            vm.clear_exec_stacks();
            let val = select_attr_segments(&mut vm, fl, &task.attr_segs).unwrap();
            validate_task_value(&mut vm, task, val, None).unwrap();
        }

        // `--only checks` restricts strictly to `checks`
        let checks_only_opts = FlakeCheckOptions {
            only: Some(vec!["checks".to_owned()]),
            ..opts
        };
        let only_tasks = discover_flake_check_tasks(&mut vm, fl, &sys, &checks_only_opts);
        assert_eq!(only_tasks.len(), 1);
        assert_eq!(only_tasks[0].kind, CheckKind::Check);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn build_flake_check_work_units_prioritizes_hosts_and_batches_light_tasks() {
        let mut tasks = Vec::new();
        for i in 0..100 {
            tasks.push(make_task(
                &["packages", "x86_64-linux", &format!("p{i}")],
                CheckKind::Package,
                false,
            ));
        }
        for i in 0..12 {
            tasks.push(make_task(
                &["checks", "x86_64-linux", &format!("c{i}")],
                CheckKind::Check,
                false,
            ));
        }
        for i in 0..4 {
            tasks.push(make_task(
                &[
                    "nixosConfigurations",
                    &format!("h{i}"),
                    "config",
                    "system",
                    "build",
                    "toplevel",
                ],
                CheckKind::NixosConfiguration,
                false,
            ));
        }
        let (units, heavy_count) = build_flake_check_work_units(tasks, 48);
        assert_eq!(heavy_count, 4);
        // 4 hosts (1 each) + 4 check batches + 2 light batches = 10 units total
        assert_eq!(units.len(), 10);
        for u in &units[..4] {
            assert_eq!(u.len(), 1);
            assert_eq!(u[0].1.kind, CheckKind::NixosConfiguration);
        }
        let total_items: usize = units.iter().map(Vec::len).sum();
        assert_eq!(total_items, 116);
    }
}
