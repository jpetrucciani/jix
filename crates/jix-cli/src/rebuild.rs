//! NixOS system rebuild & remote deployment workflow (`jix rebuild [switch|boot|test|build|dry-build]`).
//!
//! Evaluates `<flake>#nixosConfigurations.<host>.config.system.build.toplevel` (or an explicit
//! attribute path), supports unified `--plan` / `--dry-run` / `dry-build` pre-flight summaries
//! combining `cache-status` (download MB + local builds) and `diff-closures` (package version
//! counts + size delta), builds with the live `nom`-style TUI via `nix-daemon` (with automatic
//! failure phase/error extraction on build errors), optionally pushes closures and activates
//! remotely via `--target-host <user@host>` (`ssh-ng://` + `ssh ... switch-to-configuration`),
//! and activates locally via `<toplevel>/bin/switch-to-configuration <action>`.

use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::ValueEnum;
use jix_cache::EvalCache;
use jix_vm::{
    Installable, JixConfig, NixDaemonClient, Vm, build_derivation_with_store, diff_derivations,
    eval_installable,
};

use crate::cache_status::{self, CacheStatusReport};
use crate::closure_diff::{
    self, ChangeKind, ClosureDiffReport, ClosureEntry, DEFAULT_SYSTEM_PATH, compute_closure_diff,
    diff_store_closures, format_bytes_human, format_closure_diff, format_size_delta,
    query_drv_dag_closure, query_runtime_closure,
};
use crate::diagnostics;
use crate::log_cmd;
use crate::push;

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum RebuildAction {
    /// Build, update system profile, and activate immediately
    Switch,
    /// Build and update boot loader entries (activate on next reboot)
    Boot,
    /// Build and activate temporarily without adding a boot entry
    Test,
    /// Build the system configuration and create a `./result` symlink
    Build,
    /// Evaluate and preview changes without building or activating
    #[value(name = "dry-build")]
    DryBuild,
}

impl RebuildAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Switch => "switch",
            Self::Boot => "boot",
            Self::Test => "test",
            Self::Build => "build",
            Self::DryBuild => "dry-build",
        }
    }

    pub fn activates_system(self) -> bool {
        matches!(self, Self::Switch | Self::Boot | Self::Test)
    }

    pub fn updates_profile(self) -> bool {
        matches!(self, Self::Switch | Self::Boot)
    }
}

/// Parsed remote deployment destination from `--target-host <user@host>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RemoteTarget {
    /// Destination argument passed to `ssh` (e.g. `root@box.local`, `alice@10.0.0.5`).
    pub ssh_dest: String,
    /// Optional non-default SSH port (when given as `user@host:2222` or `ssh-ng://user@host:2222`).
    pub port: Option<u16>,
    /// Remote store URI for `NixDaemonClient` (`ssh-ng://user@host[:port]`).
    pub ssh_ng_uri: String,
    /// True if the target SSH username is explicitly `root`.
    pub is_root_user: bool,
}

/// Parse `--target-host` accepting `user@host`, `host`, `user@host:port`, `ssh://...`, or `ssh-ng://...`.
pub fn parse_target_host(raw: &str) -> Result<RemoteTarget, String> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("ssh-ng://")
        .or_else(|| trimmed.strip_prefix("ssh://"))
        .unwrap_or(trimmed)
        .trim_end_matches('/');

    if stripped.is_empty() {
        return Err("--target-host cannot be empty".to_owned());
    }
    if stripped.chars().any(char::is_whitespace) {
        return Err(format!(
            "invalid --target-host '{raw}': whitespace is not allowed"
        ));
    }

    // Parse optional `:port` suffix (respecting bracketed IPv6 like `[::1]:2222`).
    let (ssh_dest, port) = if let Some((host_part, port_part)) = stripped.rsplit_once(':')
        && !host_part.is_empty()
        && !port_part.is_empty()
        && port_part.bytes().all(|b| b.is_ascii_digit())
        && (!host_part.contains(':') || host_part.ends_with(']'))
    {
        let p = port_part
            .parse::<u16>()
            .map_err(|_| format!("invalid SSH port '{port_part}' in --target-host '{raw}'"))?;
        (host_part.to_owned(), Some(p))
    } else {
        (stripped.to_owned(), None)
    };

    let is_root_user = ssh_dest
        .split_once('@')
        .is_some_and(|(user, _)| user == "root");

    let ssh_ng_uri = match port {
        Some(p) => format!("ssh-ng://{ssh_dest}:{p}"),
        None => format!("ssh-ng://{ssh_dest}"),
    };

    Ok(RemoteTarget {
        ssh_dest,
        port,
        ssh_ng_uri,
        is_root_user,
    })
}

#[derive(Clone, Debug)]
pub struct RebuildOptions {
    pub action: RebuildAction,
    pub flake: String,
    pub target_host: Option<String>,
    pub plan: bool,
    pub diff: bool,
    pub cache_status: bool,
    pub no_activate: bool,
    pub dry_run: bool,
    pub sudo: Option<bool>,
    pub no_sudo: bool,
    pub cache: bool,
    pub daemon: bool,
    pub no_link: bool,
    pub out_link: PathBuf,
    pub include: Vec<String>,
    pub store_override: Option<String>,
    pub show_trace: bool,
    pub cli_options: Vec<(String, String)>,
    pub cli_override_inputs: Vec<(String, String)>,
}

/// Detect the current machine hostname (`HOSTNAME` env var -> `/etc/hostname` ->
/// `/proc/sys/kernel/hostname` -> `"localhost"`).
pub fn detect_hostname() -> String {
    if let Ok(h) = std::env::var("HOSTNAME") {
        let t = h.trim();
        if !t.is_empty() {
            return t.to_owned();
        }
    }
    for path in ["/etc/hostname", "/proc/sys/kernel/hostname"] {
        if let Ok(text) = std::fs::read_to_string(path)
            && let Some(line) = text.lines().map(str::trim).find(|l| !l.is_empty())
        {
            return line.to_owned();
        }
    }
    "localhost".to_owned()
}

/// Resolve `--flake <ref>` into a flake `Installable` pointing to a NixOS `toplevel` derivation.
///
/// Examples (with detected hostname `"voyager"`):
/// - `"."` or `".#"` -> `Installable { flake_ref: ".", attr_path: "nixosConfigurations.voyager.config.system.build.toplevel" }`
/// - `".#voyager"` -> `Installable { flake_ref: ".", attr_path: "nixosConfigurations.voyager.config.system.build.toplevel" }`
/// - `"/etc/nixos#nixosConfigurations.box"` -> `Installable { flake_ref: "/etc/nixos", attr_path: "nixosConfigurations.box.config.system.build.toplevel" }`
/// - `".#nixosConfigurations.box.config.system.build.toplevel"` -> used verbatim
/// - `".#packages.x86_64-linux.mySystem"` -> explicit full attr path used verbatim
pub fn resolve_nixos_installable(flake_spec: &str, default_host: &str) -> Installable {
    let trimmed = flake_spec.trim();
    let (raw_ref, raw_attr) = match trimmed.split_once('#') {
        Some((r, a)) => (r.trim(), a.trim()),
        None => (trimmed, ""),
    };
    let flake_ref = if raw_ref.is_empty() {
        ".".to_owned()
    } else {
        raw_ref.to_owned()
    };

    let attr_path = if raw_attr.is_empty() {
        format!("nixosConfigurations.{default_host}.config.system.build.toplevel")
    } else if raw_attr.starts_with("nixosConfigurations.") {
        if raw_attr.contains(".config.") {
            raw_attr.to_owned()
        } else {
            format!("{raw_attr}.config.system.build.toplevel")
        }
    } else if raw_attr.contains('.') {
        raw_attr.to_owned()
    } else {
        format!("nixosConfigurations.{raw_attr}.config.system.build.toplevel")
    };

    Installable {
        flake_ref,
        attr_path: Some(attr_path),
    }
}

/// Pure safe-Rust effective UID parser for Linux `/proc/self/status`.
fn parse_effective_uid_from_proc_status(status: &str) -> Option<u32> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Uid:") {
            // Format: `Uid:\t<real>\t<effective>\t<saved>\t<fs>`
            let mut fields = rest.split_whitespace();
            let _real = fields.next()?;
            let effective = fields.next()?;
            return effective.parse::<u32>().ok();
        }
    }
    None
}

/// Detect whether the current process is running as root without using `unsafe`.
pub fn is_running_as_root() -> bool {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status")
        && let Some(euid) = parse_effective_uid_from_proc_status(&status)
    {
        return euid == 0;
    }
    if let Ok(uid) = std::env::var("EUID").or_else(|_| std::env::var("UID")) {
        return uid.trim() == "0";
    }
    std::env::var("USER").is_ok_and(|u| u == "root")
}

/// Determine whether `sudo` should prefix activation commands.
pub fn should_use_sudo(
    action: RebuildAction,
    sudo_opt: Option<bool>,
    no_sudo: bool,
    is_root: bool,
) -> bool {
    if !action.activates_system() || no_sudo {
        return false;
    }
    match sudo_opt {
        Some(explicit) => explicit,
        None => !is_root,
    }
}

/// Construct the sequence of local commands required to activate `toplevel` for `action`.
pub fn build_activation_commands(
    toplevel: &str,
    action: RebuildAction,
    use_sudo: bool,
) -> Vec<(String, Vec<String>)> {
    if !action.activates_system() {
        return Vec::new();
    }
    let mut cmds = Vec::new();
    if action.updates_profile() {
        let mut args = vec![
            "-p".to_owned(),
            "/nix/var/nix/profiles/system".to_owned(),
            "--set".to_owned(),
            toplevel.to_owned(),
        ];
        if use_sudo {
            args.insert(0, "nix-env".to_owned());
            cmds.push(("sudo".to_owned(), args));
        } else {
            cmds.push(("nix-env".to_owned(), args));
        }
    }
    let switch_bin = format!("{toplevel}/bin/switch-to-configuration");
    if use_sudo {
        cmds.push((
            "sudo".to_owned(),
            vec![switch_bin, action.as_str().to_owned()],
        ));
    } else {
        cmds.push((switch_bin, vec![action.as_str().to_owned()]));
    }
    cmds
}

/// Construct the sequence of remote SSH commands required to activate `toplevel` on `target`.
pub fn build_remote_activation_commands(
    target: &RemoteTarget,
    toplevel: &str,
    action: RebuildAction,
    use_sudo: bool,
) -> Vec<(String, Vec<String>)> {
    if !action.activates_system() {
        return Vec::new();
    }
    let make_ssh_cmd = |remote_argv: Vec<String>| -> (String, Vec<String>) {
        let mut args = Vec::with_capacity(remote_argv.len() + 4);
        if let Some(p) = target.port {
            args.push("-p".to_owned());
            args.push(p.to_string());
        }
        args.push(target.ssh_dest.clone());
        if use_sudo {
            args.push("sudo".to_owned());
        }
        args.extend(remote_argv);
        ("ssh".to_owned(), args)
    };

    let mut cmds = Vec::new();
    if action.updates_profile() {
        cmds.push(make_ssh_cmd(vec![
            "nix-env".to_owned(),
            "-p".to_owned(),
            "/nix/var/nix/profiles/system".to_owned(),
            "--set".to_owned(),
            toplevel.to_owned(),
        ]));
    }
    cmds.push(make_ssh_cmd(vec![
        format!("{toplevel}/bin/switch-to-configuration"),
        action.as_str().to_owned(),
    ]));
    cmds
}

pub fn format_command(prog: &str, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(1 + args.len());
    parts.push(prog.to_owned());
    parts.extend(args.iter().cloned());
    parts.join(" ")
}

fn ssh_capture_stdout(target: &RemoteTarget, remote_args: &[&str]) -> Option<String> {
    let mut cmd = Command::new("ssh");
    if let Some(p) = target.port {
        cmd.args(["-p", &p.to_string()]);
    }
    cmd.arg(&target.ssh_dest).args(remote_args);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if s.is_empty() { None } else { Some(s) }
}

/// Resolve the remote host's `/run/current-system` symlink into `/nix/store/...`.
fn query_remote_current_system_path(target: &RemoteTarget) -> Option<String> {
    let resolved = ssh_capture_stdout(target, &["readlink", "-f", DEFAULT_SYSTEM_PATH])?;
    if resolved.starts_with("/nix/store/") {
        Some(resolved)
    } else {
        None
    }
}

/// Query the remote host's `/run/current-system` runtime closure via `ssh-ng://`.
fn query_remote_current_closure(
    target: &RemoteTarget,
    cfg: &JixConfig,
) -> Result<(String, Vec<ClosureEntry>), String> {
    let remote_sys = query_remote_current_system_path(target).ok_or_else(|| {
        format!(
            "could not resolve '{DEFAULT_SYSTEM_PATH}' on remote host '{}'",
            target.ssh_dest
        )
    })?;
    let (_resolved, entries) = query_runtime_closure(&remote_sys, Some(&target.ssh_ng_uri), cfg)?;
    Ok((format!("{}:{remote_sys}", target.ssh_dest), entries))
}

/// Query the `.drv` path that produced `/run/current-system` (via `nix-daemon` `wopQueryPathInfo`
/// first, falling back to `nix-store -qd`).
fn query_current_system_drv(store_override: Option<&str>, cfg: &JixConfig) -> Option<String> {
    let sys_path = Path::new(DEFAULT_SYSTEM_PATH);
    if !sys_path.exists() {
        return None;
    }
    let canon = std::fs::canonicalize(sys_path)
        .ok()?
        .to_string_lossy()
        .into_owned();
    if let Ok(mut client) = NixDaemonClient::connect_configured(store_override, cfg)
        && let Ok(Some(info)) = client.query_path_info(&canon)
        && !info.deriver.is_empty()
    {
        return Some(info.deriver);
    }
    let out = Command::new("nix-store")
        .args(["-qd", &canon])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let drv = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if drv.ends_with(".drv") {
        Some(drv)
    } else {
        None
    }
}

#[cfg(unix)]
fn create_out_link(out_path: &str, link_path: &Path) -> std::io::Result<()> {
    if link_path.symlink_metadata().is_ok() {
        let _ = std::fs::remove_file(link_path);
    }
    std::os::unix::fs::symlink(out_path, link_path)
}

#[cfg(not(unix))]
fn create_out_link(_out_path: &str, _link_path: &Path) -> std::io::Result<()> {
    Ok(())
}

/// Render a unified pre-flight summary combining `cache-status` (download MB + local builds)
/// and `diff-closures` (upgraded/downgraded/added/removed counts + size delta), plus planned
/// remote push / activation commands.
pub fn format_preflight_plan(
    drv_path: &str,
    out_path: &str,
    remote: Option<&RemoteTarget>,
    cache: Option<&CacheStatusReport>,
    diff: Option<&ClosureDiffReport>,
    planned_cmds: &[(String, Vec<String>)],
    use_color: bool,
) -> String {
    let (bold, dim, green, red, cyan, yellow, reset) = if use_color {
        (
            "\x1b[1m", "\x1b[2m", "\x1b[32m", "\x1b[31m", "\x1b[36m", "\x1b[33m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "", "")
    };

    let mut out = String::new();
    let _ = writeln!(out, "{bold}=== jix rebuild pre-flight plan ==={reset}");
    if let Some(rt) = remote {
        let _ = writeln!(
            out,
            "  target:     {cyan}{} ({}){reset}",
            rt.ssh_dest, rt.ssh_ng_uri
        );
    } else {
        let _ = writeln!(out, "  target:     local");
    }
    let _ = writeln!(out, "  derivation: {drv_path}");
    let _ = writeln!(out, "  toplevel:   {out_path}");

    if let Some(c) = cache {
        let dl_bytes: u64 = c.remote_cached.iter().map(|h| h.file_size).sum();
        let nar_bytes: u64 = c.remote_cached.iter().map(|h| h.nar_size).sum();
        let _ = writeln!(
            out,
            "\n{bold}Build & Cache Plan{reset} ({} closure outputs):",
            c.total_outputs
        );
        let _ = writeln!(
            out,
            "  {green}✓ Local store hits:{reset}   {:>4} path(s)",
            c.local_valid
        );
        let _ = writeln!(
            out,
            "  {cyan}↓ Cache downloads:{reset}    {:>4} path(s) ({:.1} MB download / {:.1} MB unpacked)",
            c.remote_cached.len(),
            dl_bytes as f64 / (1024.0 * 1024.0),
            nar_bytes as f64 / (1024.0 * 1024.0),
        );
        let _ = writeln!(
            out,
            "  {yellow}⚙ Local builds:{reset}       {:>4} path(s)",
            c.will_build_locally.len()
        );
        if !c.will_build_locally.is_empty() {
            let show = c.will_build_locally.len().min(10);
            for item in &c.will_build_locally[..show] {
                let _ = writeln!(out, "      - {} {dim}({}){reset}", item.name, item.drv_path);
            }
            if c.will_build_locally.len() > show {
                let _ = writeln!(
                    out,
                    "      {dim}... and {} more local build(s){reset}",
                    c.will_build_locally.len() - show
                );
            }
        }
    }

    if let Some(d) = diff {
        let upgraded = d
            .changed
            .iter()
            .filter(|c| c.kind == ChangeKind::Upgraded)
            .count();
        let downgraded = d
            .changed
            .iter()
            .filter(|c| c.kind == ChangeKind::Downgraded)
            .count();
        let other_changed = d
            .changed
            .iter()
            .filter(|c| c.kind == ChangeKind::Changed)
            .count();
        let _ = writeln!(out, "\n{bold}Package Delta Summary:{reset}");
        let _ = writeln!(
            out,
            "  {cyan}upgraded:{reset} {upgraded}  {yellow}downgraded:{reset} {downgraded}  {green}added:{reset} {}  {red}removed:{reset} {}  changed: {other_changed}  rebuilt: {}",
            d.added.len(),
            d.removed.len(),
            d.rebuilt_same_version
        );
        let _ = writeln!(
            out,
            "  closure size: {} -> {} ({})",
            format_bytes_human(d.old_total_bytes),
            format_bytes_human(d.new_total_bytes),
            format_size_delta(d.size_delta_bytes)
        );
        let _ = writeln!(out);
        out.push_str(&format_closure_diff(d, use_color));
    }

    if let Some(rt) = remote {
        let _ = writeln!(
            out,
            "\n{bold}Would push missing store paths to:{reset} {}",
            rt.ssh_ng_uri
        );
    }

    if !planned_cmds.is_empty() {
        let _ = writeln!(out, "\n{bold}Would execute:{reset}");
        for (prog, args) in planned_cmds {
            let _ = writeln!(out, "  {}", format_command(prog, args));
        }
    }

    out
}

/// Compute a pre-build or post-build `ClosureDiffReport` against either the remote host's
/// `/run/current-system` (via `ssh-ng://`) or the local `/run/current-system`.
fn compute_system_closure_diff(
    vm: Option<&Vm>,
    drv_path: &str,
    out_path: &str,
    remote: Option<&RemoteTarget>,
    store_override: Option<&str>,
    cfg: &JixConfig,
) -> Result<ClosureDiffReport, String> {
    let (old_label, old_entries) = if let Some(rt) = remote {
        query_remote_current_closure(rt, cfg)?
    } else {
        if !Path::new(DEFAULT_SYSTEM_PATH).exists() {
            return Err(format!("'{DEFAULT_SYSTEM_PATH}' does not exist"));
        }
        query_runtime_closure(DEFAULT_SYSTEM_PATH, store_override, cfg)?
    };

    // Prefer exact realized runtime closure for `out_path` if already built locally,
    // otherwise fall back to its `.drv` DAG closure when `vm` is available.
    if let Ok((new_label, new_entries)) = query_runtime_closure(out_path, store_override, cfg) {
        return Ok(compute_closure_diff(
            &old_label,
            &new_label,
            &old_entries,
            &new_entries,
        ));
    }

    if let Some(vm_ref) = vm {
        let new_entries = query_drv_dag_closure(vm_ref, drv_path, store_override);
        return Ok(compute_closure_diff(
            &old_label,
            &format!("{out_path} (unbuilt .drv DAG)"),
            &old_entries,
            &new_entries,
        ));
    }

    Err("new toplevel is not yet realized in /nix/store".to_owned())
}

pub fn run_rebuild<ApplyOv, ApplyInc, ExtractDrv>(
    opts: RebuildOptions,
    cache_db_path: &Path,
    apply_overrides: ApplyOv,
    apply_includes: ApplyInc,
    extract_drv_paths: ExtractDrv,
) -> ExitCode
where
    ApplyOv: Fn(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    ApplyInc: Fn(&mut Vm, Vec<String>),
    ExtractDrv: Fn(&mut Vm, jix_value::Value) -> Result<(String, String, Option<String>), String>,
{
    let t0 = std::time::Instant::now();
    let remote = match opts.target_host.as_deref() {
        Some(raw) => match parse_target_host(raw) {
            Ok(rt) => Some(rt),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

    // When deploying remotely with `--flake .` (no explicit `#attr`), detect the remote hostname
    // first so `jix rebuild switch --target-host root@server` picks `nixosConfigurations.server`.
    let has_explicit_attr = opts
        .flake
        .split_once('#')
        .is_some_and(|(_, a)| !a.trim().is_empty());
    let default_host = if !has_explicit_attr
        && let Some(ref rt) = remote
        && let Some(rh) = ssh_capture_stdout(rt, &["hostname"])
    {
        rh
    } else {
        detect_hostname()
    };

    let inst = resolve_nixos_installable(&opts.flake, &default_host);
    let attr_display = inst.attr_path.as_deref().unwrap_or("");
    let full_target = format!("{}#{attr_display}", inst.flake_ref);

    if let Some(ref rt) = remote {
        eprintln!(
            "jix rebuild {} -> {}: evaluating {full_target}...",
            opts.action.as_str(),
            rt.ssh_dest
        );
    } else {
        eprintln!(
            "jix rebuild {}: evaluating {full_target}...",
            opts.action.as_str()
        );
    }

    let cfg = JixConfig::load();
    let _ = opts.daemon;
    let is_plan_or_dry = opts.plan || opts.action == RebuildAction::DryBuild || opts.dry_run;
    let use_sudo = if let Some(ref rt) = remote {
        should_use_sudo(opts.action, opts.sudo, opts.no_sudo, rt.is_root_user)
    } else {
        should_use_sudo(opts.action, opts.sudo, opts.no_sudo, is_running_as_root())
    };

    let db = if opts.cache || cfg.enable_cache {
        EvalCache::open(cache_db_path).ok()
    } else {
        None
    };

    let mut vm = Vm::new();
    apply_overrides(
        &mut vm,
        opts.store_override.as_deref(),
        &opts.cli_options,
        &opts.cli_override_inputs,
    );
    if let Some(ref d) = db {
        vm.attach_l15_cache(d);
    }
    apply_includes(&mut vm, opts.include.clone());

    let val = match eval_installable(&mut vm, &inst, false) {
        Ok(v) => v,
        Err(e) => {
            diagnostics::render_error_opts(&vm, &e, opts.show_trace);
            return ExitCode::FAILURE;
        }
    };

    let (drv_path, out_path, _) = match extract_drv_paths(&mut vm, val) {
        Ok(t) => t,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(d) = db {
        vm.flush_l15_cache(&d);
    }
    eprintln!(
        "jix rebuild: evaluated in {:.2}ms ({out_path})",
        t0.elapsed().as_secs_f64() * 1000.0
    );

    // Optional semantic derivation diff against `/run/current-system` (`--diff` / `--why-changed`)
    if opts.diff && remote.is_none() {
        if let Some(prev_drv) = query_current_system_drv(opts.store_override.as_deref(), &vm.config)
        {
            match diff_derivations(&vm, &prev_drv, &drv_path, 8) {
                Ok(diff_text) => print!("{diff_text}"),
                Err(e) => eprintln!("warning: could not diff derivations: {e}"),
            }
        } else {
            eprintln!(
                "warning: could not determine previous derivation for '{DEFAULT_SYSTEM_PATH}' (skipping --diff)"
            );
        }
    }

    // Unified pre-flight plan (`--plan`, `--dry-run`, `dry-build`) combining `cache-status`
    // and `diff-closures` (local or remote via `ssh-ng://`).
    if is_plan_or_dry {
        let cache_report =
            cache_status::check_cache_status(&vm, &drv_path, opts.store_override.as_deref(), &[]);
        let diff_report = compute_system_closure_diff(
            Some(&vm),
            &drv_path,
            &out_path,
            remote.as_ref(),
            opts.store_override.as_deref(),
            &vm.config,
        )
        .ok();
        let planned_cmds = if opts.action.activates_system() && !opts.no_activate {
            if let Some(ref rt) = remote {
                build_remote_activation_commands(rt, &out_path, opts.action, use_sudo)
            } else {
                build_activation_commands(&out_path, opts.action, use_sudo)
            }
        } else {
            Vec::new()
        };
        let use_color = std::io::stdout().is_terminal();
        print!(
            "{}",
            format_preflight_plan(
                &drv_path,
                &out_path,
                remote.as_ref(),
                Some(&cache_report),
                diff_report.as_ref(),
                &planned_cmds,
                use_color,
            )
        );
        let _ = closure_diff::DEFAULT_SYSTEM_PATH;
        std::mem::forget(vm);
        return ExitCode::SUCCESS;
    }

    // Optional pre-build binary cache status preview (`--cache-status`)
    if opts.cache_status {
        let report =
            cache_status::check_cache_status(&vm, &drv_path, opts.store_override.as_deref(), &[]);
        cache_status::print_cache_status_report(&report);
    }

    // Build locally with live `nom` TUI via `nix-daemon`
    let outcome = match build_derivation_with_store(
        &vm,
        &drv_path,
        "out",
        &out_path,
        opts.store_override.as_deref(),
        true,
    ) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("error: build failed: {msg}");
            log_cmd::report_build_failure(&drv_path, &msg);
            return ExitCode::FAILURE;
        }
    };

    if opts.action == RebuildAction::Build
        && !opts.no_link
        && let Err(e) = create_out_link(&outcome.output_path, &opts.out_link)
    {
        eprintln!(
            "warning: could not create symlink '{}': {e}",
            opts.out_link.display()
        );
    }

    // Print `diff-closures` table comparing remote or local `/run/current-system` -> new `toplevel`
    if let Some(ref rt) = remote {
        match compute_system_closure_diff(
            Some(&vm),
            &drv_path,
            &outcome.output_path,
            Some(rt),
            opts.store_override.as_deref(),
            &vm.config,
        ) {
            Ok(report) => {
                print!(
                    "{}",
                    format_closure_diff(&report, std::io::stdout().is_terminal())
                );
            }
            Err(e) => {
                eprintln!(
                    "warning: could not compute remote closure diff against '{}': {e}",
                    rt.ssh_dest
                );
            }
        }

        // Push missing runtime closure store paths to remote host over `ssh-ng://`
        eprintln!(
            "jix rebuild: pushing missing store paths to {}...",
            rt.ssh_ng_uri
        );
        match push::run_push_runtime_closure(
            &vm,
            &drv_path,
            &outcome.output_path,
            &rt.ssh_ng_uri,
            opts.store_override.as_deref(),
        ) {
            Ok(summary) => print!("{summary}"),
            Err(e) => {
                eprintln!("error: failed pushing closure to '{}': {e}", rt.ssh_ng_uri);
                return ExitCode::FAILURE;
            }
        }
    } else if Path::new(DEFAULT_SYSTEM_PATH).exists() {
        match diff_store_closures(
            DEFAULT_SYSTEM_PATH,
            &outcome.output_path,
            opts.store_override.as_deref(),
            &vm.config,
        ) {
            Ok(report) => {
                print!(
                    "{}",
                    format_closure_diff(&report, std::io::stdout().is_terminal())
                );
            }
            Err(e) => {
                eprintln!("warning: could not compute closure diff: {e}");
            }
        }
    } else {
        println!("Built system toplevel: {}", outcome.output_path);
    }

    if !opts.action.activates_system() {
        std::mem::forget(vm);
        return ExitCode::SUCCESS;
    }

    if opts.no_activate {
        eprintln!(
            "jix rebuild: skipping activation (--no-activate); built {}",
            outcome.output_path
        );
        std::mem::forget(vm);
        return ExitCode::SUCCESS;
    }

    let cmds = if let Some(ref rt) = remote {
        build_remote_activation_commands(rt, &outcome.output_path, opts.action, use_sudo)
    } else {
        build_activation_commands(&outcome.output_path, opts.action, use_sudo)
    };
    std::mem::forget(vm);

    for (prog, args) in &cmds {
        eprintln!("jix rebuild: running `{}`", format_command(prog, args));
        let mut cmd = Command::new(prog);
        if remote.is_some() && use_sudo && std::io::stdin().is_terminal() && prog == "ssh" {
            cmd.arg("-t");
        }
        cmd.args(args);
        match cmd.status() {
            Ok(st) if st.success() => {}
            Ok(st) => {
                let code = st.code().unwrap_or(1);
                eprintln!(
                    "error: `{}` exited with status {code}",
                    format_command(prog, args)
                );
                return ExitCode::from(code as u8);
            }
            Err(e) => {
                eprintln!(
                    "error: failed to execute `{}`: {e}",
                    format_command(prog, args)
                );
                return ExitCode::FAILURE;
            }
        }
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache_status::{CachedRemoteHit, LocalBuildItem};

    #[test]
    fn resolve_nixos_installable_covers_all_flake_forms() {
        assert_eq!(
            resolve_nixos_installable(".", "voyager"),
            Installable {
                flake_ref: ".".to_owned(),
                attr_path: Some(
                    "nixosConfigurations.voyager.config.system.build.toplevel".to_owned()
                ),
            }
        );
        assert_eq!(
            resolve_nixos_installable(".#", "voyager"),
            Installable {
                flake_ref: ".".to_owned(),
                attr_path: Some(
                    "nixosConfigurations.voyager.config.system.build.toplevel".to_owned()
                ),
            }
        );
        assert_eq!(
            resolve_nixos_installable(".#nebula", "voyager"),
            Installable {
                flake_ref: ".".to_owned(),
                attr_path: Some(
                    "nixosConfigurations.nebula.config.system.build.toplevel".to_owned()
                ),
            }
        );
        assert_eq!(
            resolve_nixos_installable("/etc/nixos#nixosConfigurations.box", "voyager"),
            Installable {
                flake_ref: "/etc/nixos".to_owned(),
                attr_path: Some("nixosConfigurations.box.config.system.build.toplevel".to_owned()),
            }
        );
        assert_eq!(
            resolve_nixos_installable(
                ".#nixosConfigurations.box.config.system.build.toplevel",
                "voyager"
            ),
            Installable {
                flake_ref: ".".to_owned(),
                attr_path: Some("nixosConfigurations.box.config.system.build.toplevel".to_owned()),
            }
        );
        assert_eq!(
            resolve_nixos_installable(".#packages.x86_64-linux.customSystem", "voyager"),
            Installable {
                flake_ref: ".".to_owned(),
                attr_path: Some("packages.x86_64-linux.customSystem".to_owned()),
            }
        );
    }

    #[test]
    fn sudo_and_activation_command_logic() {
        assert!(should_use_sudo(RebuildAction::Switch, None, false, false));
        assert!(!should_use_sudo(RebuildAction::Switch, None, false, true));
        assert!(!should_use_sudo(RebuildAction::Switch, None, true, false));
        assert!(!should_use_sudo(
            RebuildAction::Switch,
            Some(false),
            false,
            false
        ));
        assert!(should_use_sudo(
            RebuildAction::Test,
            Some(true),
            false,
            true
        ));
        assert!(!should_use_sudo(RebuildAction::Build, None, false, false));
        assert!(!should_use_sudo(
            RebuildAction::DryBuild,
            Some(true),
            false,
            false
        ));

        let switch_cmds = build_activation_commands(
            "/nix/store/aaa-nixos-system-voyager-24.11",
            RebuildAction::Switch,
            true,
        );
        assert_eq!(switch_cmds.len(), 2);
        assert_eq!(
            format_command(&switch_cmds[0].0, &switch_cmds[0].1),
            "sudo nix-env -p /nix/var/nix/profiles/system --set /nix/store/aaa-nixos-system-voyager-24.11"
        );
        assert_eq!(
            format_command(&switch_cmds[1].0, &switch_cmds[1].1),
            "sudo /nix/store/aaa-nixos-system-voyager-24.11/bin/switch-to-configuration switch"
        );

        let test_cmds = build_activation_commands(
            "/nix/store/aaa-nixos-system-voyager-24.11",
            RebuildAction::Test,
            false,
        );
        assert_eq!(test_cmds.len(), 1);
        assert_eq!(
            format_command(&test_cmds[0].0, &test_cmds[0].1),
            "/nix/store/aaa-nixos-system-voyager-24.11/bin/switch-to-configuration test"
        );

        assert!(
            build_activation_commands("/nix/store/aaa-sys", RebuildAction::Build, true).is_empty()
        );
    }

    #[test]
    fn parse_target_host_and_remote_activation_commands() {
        let rt = parse_target_host("alice@prod.example.com").unwrap();
        assert_eq!(rt.ssh_dest, "alice@prod.example.com");
        assert_eq!(rt.port, None);
        assert_eq!(rt.ssh_ng_uri, "ssh-ng://alice@prod.example.com");
        assert!(!rt.is_root_user);

        let rt_root = parse_target_host("ssh-ng://root@10.0.0.5:2222/").unwrap();
        assert_eq!(rt_root.ssh_dest, "root@10.0.0.5");
        assert_eq!(rt_root.port, Some(2222));
        assert_eq!(rt_root.ssh_ng_uri, "ssh-ng://root@10.0.0.5:2222");
        assert!(rt_root.is_root_user);

        assert!(parse_target_host("").is_err());
        assert!(parse_target_host("bad host").is_err());

        let cmds = build_remote_activation_commands(
            &rt,
            "/nix/store/zzz-nixos-system-prod",
            RebuildAction::Switch,
            true,
        );
        assert_eq!(cmds.len(), 2);
        assert_eq!(
            format_command(&cmds[0].0, &cmds[0].1),
            "ssh alice@prod.example.com sudo nix-env -p /nix/var/nix/profiles/system --set /nix/store/zzz-nixos-system-prod"
        );
        assert_eq!(
            format_command(&cmds[1].0, &cmds[1].1),
            "ssh alice@prod.example.com sudo /nix/store/zzz-nixos-system-prod/bin/switch-to-configuration switch"
        );

        let root_cmds = build_remote_activation_commands(
            &rt_root,
            "/nix/store/zzz-nixos-system-prod",
            RebuildAction::Test,
            false,
        );
        assert_eq!(root_cmds.len(), 1);
        assert_eq!(
            format_command(&root_cmds[0].0, &root_cmds[0].1),
            "ssh -p 2222 root@10.0.0.5 /nix/store/zzz-nixos-system-prod/bin/switch-to-configuration test"
        );
    }

    #[test]
    fn format_preflight_plan_combines_cache_status_and_closure_diff() {
        let cache = CacheStatusReport {
            total_outputs: 10,
            local_valid: 7,
            remote_cached: vec![CachedRemoteHit {
                name: "openssl-3.3.2".to_owned(),
                out_path: "/nix/store/aaa-openssl-3.3.2".to_owned(),
                substituter: "https://cache.nixos.org".to_owned(),
                file_size: 4 * 1024 * 1024,
                nar_size: 12 * 1024 * 1024,
            }],
            will_build_locally: vec![LocalBuildItem {
                name: "my-service-1.0".to_owned(),
                drv_path: "/nix/store/bbb-my-service-1.0.drv".to_owned(),
                out_path: "/nix/store/bbb-my-service-1.0".to_owned(),
            }],
            substituters: vec!["https://cache.nixos.org".to_owned()],
        };

        let old_entries = vec![ClosureEntry {
            store_path: "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-openssl-3.3.1".to_owned(),
            nar_size: 10 * 1024 * 1024,
        }];
        let new_entries = vec![
            ClosureEntry {
                store_path: "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-openssl-3.3.2".to_owned(),
                nar_size: 12 * 1024 * 1024,
            },
            ClosureEntry {
                store_path: "/nix/store/cccccccccccccccccccccccccccccccc-ripgrep-14.1.0".to_owned(),
                nar_size: 5 * 1024 * 1024,
            },
        ];
        let diff = compute_closure_diff("old", "new", &old_entries, &new_entries);
        let rt = parse_target_host("root@srv").unwrap();
        let cmds = build_remote_activation_commands(
            &rt,
            "/nix/store/ddd-toplevel",
            RebuildAction::Switch,
            false,
        );

        let rendered = format_preflight_plan(
            "/nix/store/ddd-toplevel.drv",
            "/nix/store/ddd-toplevel",
            Some(&rt),
            Some(&cache),
            Some(&diff),
            &cmds,
            false,
        );

        assert!(rendered.contains("jix rebuild pre-flight plan"));
        assert!(rendered.contains("root@srv (ssh-ng://root@srv)"));
        assert!(rendered.contains("4.0 MB download / 12.0 MB unpacked"));
        assert!(rendered.contains("my-service-1.0"));
        assert!(rendered.contains("upgraded: 1"));
        assert!(rendered.contains("added: 1"));
        assert!(rendered.contains("+7.0 MiB"));
        assert!(rendered.contains("Would push missing store paths to: ssh-ng://root@srv"));
        assert!(rendered.contains("switch-to-configuration switch"));
    }

    #[test]
    fn parse_proc_status_effective_uid() {
        let root_status = "Name:\tjix\nUid:\t1000\t0\t0\t0\nGid:\t100\t100\t100\t100\n";
        assert_eq!(parse_effective_uid_from_proc_status(root_status), Some(0));

        let user_status = "Name:\tjix\nUid:\t1000\t1000\t1000\t1000\n";
        assert_eq!(
            parse_effective_uid_from_proc_status(user_status),
            Some(1000)
        );
    }
}
