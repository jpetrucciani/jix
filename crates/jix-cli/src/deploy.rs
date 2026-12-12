//! Multi-host NixOS / `nix-darwin` fleet deployment (`jix deploy [hosts...]`).
//!
//! 1. Evaluates all target hosts (`nixosConfigurations.<host>` / `darwinConfigurations.<host>`)
//!    inside a **single shared `Vm`**, bootstrapping `nixpkgs` only once across the entire fleet!
//! 2. Queries each host's remote `/run/current-system` closure in parallel over `ssh-ng://` and
//!    renders a unified fleet `diff-closures` matrix before building or deploying.
//! 3. Builds all fleet system toplevels in one batched `build_derivations_with_store` session.
//! 4. Pushes missing store paths to every host in parallel via `crate::push::run_push_runtime_closure`,
//!    activates remotely (`switch` / `boot` / `test`), optionally runs `--health-cmd <cmd>` over SSH,
//!    and supports automatic rollback (`--rollback-on-fail`) back to the captured previous
//!    `/run/current-system` generation if activation or the health check fails!

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::Path;
use std::process::{Command, ExitCode};
use std::time::Instant;

use jix_cache::EvalCache;
use jix_syntax::Span;
use jix_value::Value;
use jix_vm::{JixConfig, Vm, build_derivations_with_store, eval_flake, split_attr_path};
use rayon::prelude::*;

use crate::closure_diff::{
    ChangeKind, ClosureDiffReport, DEFAULT_SYSTEM_PATH, compute_closure_diff, format_closure_diff,
    format_size_delta, query_runtime_closure,
};
use crate::diagnostics;
use crate::log_cmd;
use crate::push;
use crate::rebuild::{
    RebuildAction, RemoteTarget, SystemKind, build_remote_system_activation_commands,
    build_remote_system_activation_commands_with_escalation, format_command, parse_target_host,
    should_use_sudo,
};

#[derive(Clone, Debug)]
pub struct DeployOptions {
    pub hosts: Vec<String>,
    pub flake: String,
    pub action: RebuildAction,
    pub host_maps: Vec<String>,
    pub dry_run: bool,
    pub rollback_on_fail: bool,
    pub health_cmd: Option<String>,
    pub darwin: bool,
    pub sudo: Option<bool>,
    pub no_sudo: bool,
    pub cache: bool,
    pub include: Vec<String>,
    pub store_override: Option<String>,
    pub show_trace: bool,
    pub cli_options: Vec<(String, String)>,
    pub cli_override_inputs: Vec<(String, String)>,
}

/// One evaluated host in a deployment fleet.
#[derive(Clone, Debug)]
pub struct EvaluatedHost {
    pub name: String,
    pub kind: SystemKind,
    pub remote: RemoteTarget,
    pub drv_path: String,
    pub out_path: String,
    pub use_sudo: bool,
}

/// Pre-deploy diff state for one host.
#[derive(Clone, Debug)]
pub struct HostDiffState {
    pub host: EvaluatedHost,
    pub previous_system: Option<String>,
    pub diff: Option<ClosureDiffReport>,
    pub diff_note: Option<String>,
}

/// Outcome of deploying a single host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostDeployOutcome {
    pub host_name: String,
    pub target: String,
    pub succeeded: bool,
    pub pushed: String,
    pub activation: String,
    pub health_check: Option<String>,
    pub rollback: Option<String>,
}

/// Parse repeatable `--host-map <name=user@host[:port]>` entries into a lookup map.
pub fn parse_host_maps(entries: &[String]) -> Result<BTreeMap<String, RemoteTarget>, String> {
    let mut map = BTreeMap::new();
    for raw in entries {
        let Some((name, target_spec)) = raw.split_once('=') else {
            return Err(format!(
                "invalid --host-map '{raw}': expected '<host-name>=<user@host[:port]>'"
            ));
        };
        let name = name.trim();
        if name.is_empty() {
            return Err(format!("empty host name in --host-map '{raw}'"));
        }
        let remote = parse_target_host(target_spec)?;
        map.insert(name.to_owned(), remote);
    }
    Ok(map)
}

/// Resolve the SSH `RemoteTarget` for a flake host name using `--host-map` or defaulting to
/// `root@<host>` (or parsing `<host>` directly if it contains `@` or `ssh://`).
pub fn resolve_host_remote(
    host_name: &str,
    host_map: &BTreeMap<String, RemoteTarget>,
) -> Result<RemoteTarget, String> {
    if let Some(mapped) = host_map.get(host_name) {
        return Ok(mapped.clone());
    }
    if host_name.contains('@') || host_name.contains("://") {
        parse_target_host(host_name)
    } else {
        parse_target_host(&format!("root@{host_name}"))
    }
}

/// Build the SSH command for running `--health-cmd <cmd>` on a remote host.
pub fn build_health_check_command(
    target: &RemoteTarget,
    health_cmd: &str,
) -> (String, Vec<String>) {
    let mut args = Vec::new();
    if let Some(p) = target.port {
        args.push("-p".to_owned());
        args.push(p.to_string());
    }
    args.push(target.ssh_dest.clone());
    args.push(health_cmd.to_owned());
    ("ssh".to_owned(), args)
}

/// Build the SSH commands to roll a remote host back to its previous `/run/current-system`,
/// scoped strictly to the deploy `action` that failed:
/// - `Switch` -> restores boot profile + re-switches live services
/// - `Boot` -> restores boot profile + bootloader without restarting live services
/// - `Test` -> re-runs `test` activation on previous generation without touching boot profile
/// - `Build` / `DryBuild` -> empty (never mutates target host)
pub fn build_rollback_commands_for_action(
    target: &RemoteTarget,
    previous_system: &str,
    kind: SystemKind,
    use_sudo: bool,
    action: RebuildAction,
) -> Vec<(String, Vec<String>)> {
    if !action.activates_system() {
        return Vec::new();
    }
    build_remote_system_activation_commands(target, previous_system, action, use_sudo, kind)
}

/// Build remote SSH rollback commands honoring a custom `privilegeEscalationCommand`.
pub fn build_rollback_commands_for_action_with_escalation(
    target: &RemoteTarget,
    previous_system: &str,
    kind: SystemKind,
    escalation: &[String],
    action: RebuildAction,
) -> Vec<(String, Vec<String>)> {
    if !action.activates_system() {
        return Vec::new();
    }
    build_remote_system_activation_commands_with_escalation(
        target,
        previous_system,
        action,
        escalation,
        kind,
    )
}

/// Build the SSH commands to roll a remote host back to its previous `/run/current-system`
/// with a full `Switch` rollback.
#[cfg(test)]
pub fn build_rollback_commands(
    target: &RemoteTarget,
    previous_system: &str,
    kind: SystemKind,
    use_sudo: bool,
) -> Vec<(String, Vec<String>)> {
    build_rollback_commands_for_action(
        target,
        previous_system,
        kind,
        use_sudo,
        RebuildAction::Switch,
    )
}

/// Render a unified fleet `diff-closures` matrix table across all evaluated hosts.
pub fn format_fleet_diff_matrix(states: &[HostDiffState], use_color: bool) -> String {
    let (bold, green, red, cyan, yellow, dim, reset) = if use_color {
        (
            "\x1b[1m", "\x1b[32m", "\x1b[31m", "\x1b[36m", "\x1b[33m", "\x1b[2m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "", "")
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{bold}Fleet Closure Diff Matrix ({} host(s)):{reset}",
        states.len()
    );
    let _ = writeln!(
        out,
        "{bold}{:<16} {:<24} {:<10} {:>4} {:>4} {:>4} {:>4} {:>12}  STATUS{reset}",
        "HOST", "TARGET", "TYPE", "UPG", "DWN", "ADD", "REM", "SIZE DELTA"
    );
    let _ = writeln!(out, "{dim}{}{reset}", "-".repeat(94));

    for st in states {
        let h = &st.host;
        if let Some(ref d) = st.diff {
            let upg = d
                .changed
                .iter()
                .filter(|c| c.kind == ChangeKind::Upgraded)
                .count();
            let dwn = d
                .changed
                .iter()
                .filter(|c| c.kind == ChangeKind::Downgraded)
                .count();
            let add = d.added.len();
            let rem = d.removed.len();
            let delta = format_size_delta(d.size_delta_bytes);
            let (status_col, status_txt) = if d.has_version_changes() || d.rebuilt_same_version > 0
            {
                (
                    yellow,
                    if d.has_version_changes() {
                        "changes".to_owned()
                    } else {
                        format!("{} rebuilt", d.rebuilt_same_version)
                    },
                )
            } else {
                (green, "up-to-date".to_owned())
            };
            let _ = writeln!(
                out,
                "{bold}{:<16}{reset} {:<24} {:<10} {cyan}{:>4}{reset} {yellow}{:>4}{reset} {green}{:>4}{reset} {red}{:>4}{reset} {:>12}  {status_col}{status_txt}{reset}",
                h.name,
                h.remote.ssh_dest,
                h.kind.label(),
                upg,
                dwn,
                add,
                rem,
                delta
            );
        } else {
            let note = st.diff_note.as_deref().unwrap_or("remote diff unavailable");
            let _ = writeln!(
                out,
                "{bold}{:<16}{reset} {:<24} {:<10} {:>4} {:>4} {:>4} {:>4} {:>12}  {dim}{note}{reset}",
                h.name,
                h.remote.ssh_dest,
                h.kind.label(),
                "-",
                "-",
                "-",
                "-",
                "-"
            );
        }
    }
    out
}

/// Render the final fleet deployment outcomes summary table.
pub fn format_deploy_summary(outcomes: &[HostDeployOutcome], use_color: bool) -> String {
    let (bold, green, red, yellow, dim, reset) = if use_color {
        (
            "\x1b[1m", "\x1b[32m", "\x1b[31m", "\x1b[33m", "\x1b[2m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "")
    };

    let ok_count = outcomes.iter().filter(|o| o.succeeded).count();
    let fail_count = outcomes.len().saturating_sub(ok_count);

    let mut out = String::new();
    let _ = writeln!(
        out,
        "\n{bold}=== Fleet Deployment Summary ({green}{ok_count} succeeded{reset}{bold}, {red}{fail_count} failed{reset}{bold}) ==={reset}"
    );
    for o in outcomes {
        let icon = if o.succeeded {
            format!("{green}✓{reset}")
        } else {
            format!("{red}✗{reset}")
        };
        let _ = writeln!(
            out,
            "  {icon} {bold}{}{reset} {dim}({}){reset}: push=[{}] activate=[{}]",
            o.host_name, o.target, o.pushed, o.activation
        );
        if let Some(ref hc) = o.health_check {
            let _ = writeln!(out, "      health-check: {hc}");
        }
        if let Some(ref rb) = o.rollback {
            let _ = writeln!(out, "      {yellow}rollback:{reset} {rb}");
        }
    }
    out
}

fn ssh_capture_stdout(target: &RemoteTarget, remote_args: &[&str]) -> Option<String> {
    let mut cmd = Command::new("ssh");
    cmd.args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]);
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

fn run_cmd_list(cmds: &[(String, Vec<String>)]) -> Result<(), String> {
    for (prog, args) in cmds {
        let status = Command::new(prog)
            .args(args)
            .status()
            .map_err(|e| format!("failed to run `{}`: {e}", format_command(prog, args)))?;
        if !status.success() {
            return Err(format!(
                "`{}` exited with status {}",
                format_command(prog, args),
                status.code().unwrap_or(1)
            ));
        }
    }
    Ok(())
}

fn list_attr_keys(vm: &mut Vm, outputs: Value, group: &str) -> Vec<String> {
    let Ok(forced) = vm.force(outputs) else {
        return Vec::new();
    };
    let Some(aid) = forced.as_attrset() else {
        return Vec::new();
    };
    let gsym = vm.interner.intern(group);
    let Some(gv) = vm.heap.attrset_get(aid, gsym) else {
        return Vec::new();
    };
    let Ok(gforced) = vm.force(gv) else {
        return Vec::new();
    };
    let Some(gaid) = gforced.as_attrset() else {
        return Vec::new();
    };
    let mut keys: Vec<String> = vm
        .heap
        .attrset_keys(gaid)
        .iter()
        .map(|&k| vm.interner.resolve(k).to_owned())
        .collect();
    keys.sort_unstable();
    keys
}

fn select_attr_path(vm: &mut Vm, root: Value, attr_path: &str) -> Result<Value, jix_vm::EvalError> {
    let span = Span::default();
    let mut cur = vm.force(root)?;
    for seg in split_attr_path(attr_path) {
        let Some(aid) = cur.as_attrset() else {
            return Err(jix_vm::EvalError::runtime(
                jix_vm::RuntimeErrorKind::TypeError,
                format!("cannot select '{seg}' from non-attrset while resolving '{attr_path}'"),
                0,
                span,
            ));
        };
        let sym = vm.interner.intern(&seg);
        let next = vm.heap.attrset_get(aid, sym).ok_or_else(|| {
            jix_vm::EvalError::runtime(
                jix_vm::RuntimeErrorKind::MissingAttribute,
                format!("attribute '{seg}' missing while resolving '{attr_path}'"),
                0,
                span,
            )
        })?;
        cur = vm.force(next)?;
    }
    Ok(cur)
}

/// Main entry point for `jix deploy [hosts...]`.
pub fn run_deploy<ApplyOv, ApplyInc, ExtractDrv>(
    opts: DeployOptions,
    cache_db_path: &Path,
    apply_overrides: ApplyOv,
    apply_includes: ApplyInc,
    extract_drv_paths: ExtractDrv,
) -> ExitCode
where
    ApplyOv: Fn(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
    ApplyInc: Fn(&mut Vm, Vec<String>),
    ExtractDrv: Fn(&mut Vm, Value) -> Result<(String, String, Option<String>), String>,
{
    let t0 = Instant::now();
    let host_map = match parse_host_maps(&opts.host_maps) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let cfg = JixConfig::load();
    let db = if opts.cache || cfg.enable_cache {
        EvalCache::open(cache_db_path).ok()
    } else {
        None
    };

    // 1. Evaluate the entire fleet inside ONE shared `Vm` so nixpkgs bootstraps only ONCE!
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

    let flake_ref = opts
        .flake
        .split_once('#')
        .map(|(r, _)| r)
        .unwrap_or(&opts.flake)
        .trim();
    let flake_ref = if flake_ref.is_empty() { "." } else { flake_ref };

    eprintln!("jix deploy: evaluating flake '{flake_ref}' in a single shared VM...");
    let outputs = match eval_flake(&mut vm, flake_ref, Span::default(), 0) {
        Ok(v) => v,
        Err(e) => {
            diagnostics::render_error_opts(&vm, &e, opts.show_trace);
            return ExitCode::FAILURE;
        }
    };

    let nixos_hosts = list_attr_keys(&mut vm, outputs, "nixosConfigurations");
    let darwin_hosts = list_attr_keys(&mut vm, outputs, "darwinConfigurations");

    let requested: Vec<(String, SystemKind)> = if opts.hosts.is_empty() {
        let mut all = Vec::new();
        if !opts.darwin {
            for h in &nixos_hosts {
                all.push((h.clone(), SystemKind::NixOs));
            }
        }
        for h in &darwin_hosts {
            if !all.iter().any(|(existing, _)| existing == h) {
                all.push((h.clone(), SystemKind::Darwin));
            }
        }
        if all.is_empty() {
            eprintln!(
                "error: no hosts found under `nixosConfigurations` or `darwinConfigurations` in '{flake_ref}'"
            );
            return ExitCode::FAILURE;
        }
        all
    } else {
        let mut resolved = Vec::with_capacity(opts.hosts.len());
        for raw_host in &opts.hosts {
            let kind = if opts.darwin {
                SystemKind::Darwin
            } else if nixos_hosts.iter().any(|h| h == raw_host) {
                SystemKind::NixOs
            } else if darwin_hosts.iter().any(|h| h == raw_host) {
                SystemKind::Darwin
            } else {
                eprintln!(
                    "error: host '{raw_host}' not found in `nixosConfigurations` ({:?}) or `darwinConfigurations` ({:?})",
                    nixos_hosts, darwin_hosts
                );
                return ExitCode::FAILURE;
            };
            resolved.push((raw_host.clone(), kind));
        }
        resolved
    };

    let mut evaluated: Vec<EvaluatedHost> = Vec::with_capacity(requested.len());
    for (host_name, kind) in requested {
        let remote = match resolve_host_remote(&host_name, &host_map) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error: host '{host_name}': {e}");
                return ExitCode::FAILURE;
            }
        };
        let attr_path = match kind {
            SystemKind::NixOs => {
                format!("nixosConfigurations.{host_name}.config.system.build.toplevel")
            }
            SystemKind::Darwin => format!("darwinConfigurations.{host_name}.system"),
        };
        eprintln!(
            "  evaluating {host_name} ({}) -> {attr_path}...",
            kind.label()
        );
        let val = match select_attr_path(&mut vm, outputs, &attr_path) {
            Ok(v) => v,
            Err(e) => {
                diagnostics::render_error_opts(&vm, &e, opts.show_trace);
                return ExitCode::FAILURE;
            }
        };
        let (drv_path, out_path, _) = match extract_drv_paths(&mut vm, val) {
            Ok(t) => t,
            Err(msg) => {
                eprintln!("error: host '{host_name}': {msg}");
                return ExitCode::FAILURE;
            }
        };
        let use_sudo = should_use_sudo(opts.action, opts.sudo, opts.no_sudo, remote.is_root_user);
        evaluated.push(EvaluatedHost {
            name: host_name,
            kind,
            remote,
            drv_path,
            out_path,
            use_sudo,
        });
    }

    if let Some(d) = db {
        vm.flush_l15_cache(&d);
    }

    eprintln!(
        "jix deploy: evaluated {} host(s) in {:.2}s (shared VM)",
        evaluated.len(),
        t0.elapsed().as_secs_f64()
    );

    // 2. When not dry-running, build all host toplevels FIRST in ONE unified nix-daemon session
    //    so every host's diff matrix compares exact realized runtime closures (zero mutations on
    //    target hosts until Phase 4!).
    let is_dry = opts.dry_run || opts.action == RebuildAction::DryBuild;
    if !is_dry {
        let build_targets: Vec<(String, String, String)> = evaluated
            .iter()
            .map(|h| (h.drv_path.clone(), "out".to_owned(), h.out_path.clone()))
            .collect();

        eprintln!(
            "\njix deploy: building {} system toplevel(s) via nix-daemon...",
            build_targets.len()
        );
        if let Err(msg) =
            build_derivations_with_store(&vm, &build_targets, opts.store_override.as_deref(), true)
        {
            eprintln!("error: fleet build failed: {msg}");
            let first_drv = build_targets
                .first()
                .map(|(d, _, _)| d.as_str())
                .unwrap_or("");
            log_cmd::report_build_failure(first_drv, &msg);
            return ExitCode::FAILURE;
        }
    }

    // 3. Query local realized target runtime closures + remote `/run/current-system` closures in parallel
    //    (never diff a build-time `.drv` DAG against a live runtime closure!).
    let local_entries_by_host: Vec<Option<Vec<crate::closure_diff::ClosureEntry>>> = evaluated
        .iter()
        .map(|h| {
            query_runtime_closure(&h.out_path, opts.store_override.as_deref(), &vm.config)
                .ok()
                .map(|(_, entries)| entries)
        })
        .collect();

    let vm_cfg_snapshot = vm.config.clone();
    let diff_states: Vec<HostDiffState> = evaluated
        .par_iter()
        .zip(local_entries_by_host.par_iter())
        .map(|(h, local_entries)| {
            let prev_sys = ssh_capture_stdout(&h.remote, &["readlink", "-f", DEFAULT_SYSTEM_PATH])
                .filter(|p| p.starts_with("/nix/store/"));

            let (diff, diff_note) = match prev_sys.as_deref() {
                Some(remote_sys) => {
                    match query_runtime_closure(
                        remote_sys,
                        Some(&h.remote.ssh_ng_uri),
                        &vm_cfg_snapshot,
                    ) {
                        Ok((_, old_entries)) => {
                            let target_entries = if remote_sys == h.out_path {
                                Some(old_entries.clone())
                            } else if let Some(entries) = local_entries.as_ref() {
                                Some(entries.clone())
                            } else {
                                query_runtime_closure(
                                    &h.out_path,
                                    Some(&h.remote.ssh_ng_uri),
                                    &vm_cfg_snapshot,
                                )
                                .ok()
                                .map(|(_, entries)| entries)
                            };
                            if let Some(new_entries) = target_entries {
                                let rep = compute_closure_diff(
                                    &format!("{}:{remote_sys}", h.remote.ssh_dest),
                                    &h.out_path,
                                    &old_entries,
                                    &new_entries,
                                );
                                (Some(rep), None)
                            } else {
                                (
                                    None,
                                    Some(
                                        "not built yet (exact runtime diff requires build)"
                                            .to_owned(),
                                    ),
                                )
                            }
                        }
                        Err(e) => (None, Some(format!("ssh-ng closure query failed: {e}"))),
                    }
                }
                None => (
                    None,
                    Some("could not read remote /run/current-system".to_owned()),
                ),
            };

            HostDiffState {
                host: h.clone(),
                previous_system: prev_sys,
                diff,
                diff_note,
            }
        })
        .collect();

    let use_color = std::io::stdout().is_terminal();
    println!();
    print!("{}", format_fleet_diff_matrix(&diff_states, use_color));

    for st in &diff_states {
        if let Some(ref d) = st.diff
            && d.has_version_changes()
        {
            println!("\n--- {} ({}) ---", st.host.name, st.host.remote.ssh_dest);
            print!("{}", format_closure_diff(d, use_color));
        }
    }

    // 4. Dry-run preview stops before pushing/activating
    if is_dry {
        println!("\nDry-run fleet plan (no builds, pushes, or activations executed):");
        for st in &diff_states {
            let h = &st.host;
            println!("  [{}] -> {}", h.name, h.remote.ssh_ng_uri);
            println!("    push closure: {}", h.out_path);
            let act_cmds = build_remote_system_activation_commands(
                &h.remote,
                &h.out_path,
                opts.action,
                h.use_sudo,
                h.kind,
            );
            for (prog, args) in &act_cmds {
                println!("    activate:     {}", format_command(prog, args));
            }
            if let Some(ref hc) = opts.health_cmd {
                let (p, a) = build_health_check_command(&h.remote, hc);
                println!("    health-cmd:   {}", format_command(&p, &a));
            }
            if opts.rollback_on_fail {
                if let Some(ref prev) = st.previous_system {
                    println!("    rollback-to:  {prev}");
                } else {
                    println!("    rollback-to:  (no previous /run/current-system detected)");
                }
            }
        }
        std::mem::forget(vm);
        return ExitCode::SUCCESS;
    }

    // 5. Push closures & activate every host in parallel (with health check + rollback safety)
    let pending_snapshot = vm.pending_drvs.clone();
    let cfg_snapshot = vm.config.clone();
    let store_override = opts.store_override.clone();
    let action = opts.action;
    let rollback_on_fail = opts.rollback_on_fail;
    let health_cmd = opts.health_cmd.clone();

    eprintln!(
        "\njix deploy: pushing closures and activating {} host(s) in parallel...",
        diff_states.len()
    );

    let outcomes: Vec<HostDeployOutcome> = diff_states
        .par_iter()
        .map(|st| {
            let h = &st.host;
            // Lightweight per-thread VM shell holding config + pending_drvs so
            // `crate::push::run_push_runtime_closure` can run safely in parallel with zero unsafe!
            let mut thread_vm = Vm::new();
            thread_vm.config = cfg_snapshot.clone();
            thread_vm.pending_drvs = pending_snapshot.clone();

            let push_res = push::run_push_runtime_closure_quiet(
                &thread_vm,
                &h.drv_path,
                &h.out_path,
                &h.remote.ssh_ng_uri,
                store_override.as_deref(),
            );
            std::mem::forget(thread_vm);

            let pushed_summary = match push_res {
                Ok(s) => s.lines().next().unwrap_or("ok").to_owned(),
                Err(e) => {
                    return HostDeployOutcome {
                        host_name: h.name.clone(),
                        target: h.remote.ssh_dest.clone(),
                        succeeded: false,
                        pushed: format!("FAILED: {e}"),
                        activation: "skipped".to_owned(),
                        health_check: None,
                        rollback: None,
                    };
                }
            };

            if !action.activates_system() {
                return HostDeployOutcome {
                    host_name: h.name.clone(),
                    target: h.remote.ssh_dest.clone(),
                    succeeded: true,
                    pushed: pushed_summary,
                    activation: format!("skipped (action={})", action.as_str()),
                    health_check: None,
                    rollback: None,
                };
            }

            let act_cmds = build_remote_system_activation_commands(
                &h.remote,
                &h.out_path,
                action,
                h.use_sudo,
                h.kind,
            );
            let mut failed_reason: Option<String> = None;
            let mut mutated = false;
            for (idx, cmd) in act_cmds.iter().enumerate() {
                let is_profile_step = action.updates_profile() && idx == 0;
                match run_cmd_list(std::slice::from_ref(cmd)) {
                    Ok(()) => {
                        if action.activates_system() {
                            mutated = true;
                        }
                    }
                    Err(e) => {
                        if action.activates_system() && !is_profile_step {
                            mutated = true;
                        }
                        failed_reason = Some(format!("activation failed: {e}"));
                        break;
                    }
                }
            }
            let activation_str = match failed_reason {
                None => format!("ok ({})", action.as_str()),
                Some(ref reason) => format!("FAILED: {reason}"),
            };

            let mut health_str = None;
            if failed_reason.is_none()
                && action.activates_system()
                && let Some(ref hc) = health_cmd
            {
                let (p, a) = build_health_check_command(&h.remote, hc);
                match run_cmd_list(&[(p, a)]) {
                    Ok(()) => health_str = Some("passed".to_owned()),
                    Err(e) => {
                        failed_reason = Some(format!("health check failed: {e}"));
                        health_str = Some(format!("FAILED: {e}"));
                    }
                }
            }

            let mut rollback_str = None;
            if failed_reason.is_some() && mutated && rollback_on_fail && action.activates_system() {
                if let Some(ref prev_sys) = st.previous_system {
                    let rb_cmds = build_rollback_commands_for_action(
                        &h.remote, prev_sys, h.kind, h.use_sudo, action,
                    );
                    if !rb_cmds.is_empty() {
                        match run_cmd_list(&rb_cmds) {
                            Ok(()) => {
                                rollback_str = Some(format!("ROLLED BACK to {prev_sys}"));
                            }
                            Err(e) => {
                                rollback_str = Some(format!("ROLLBACK FAILED ({prev_sys}): {e}"));
                            }
                        }
                    }
                } else {
                    rollback_str =
                        Some("skipped (previous /run/current-system unknown)".to_owned());
                }
            }

            HostDeployOutcome {
                host_name: h.name.clone(),
                target: h.remote.ssh_dest.clone(),
                succeeded: failed_reason.is_none(),
                pushed: pushed_summary,
                activation: activation_str,
                health_check: health_str,
                rollback: rollback_str,
            }
        })
        .collect();

    print!("{}", format_deploy_summary(&outcomes, use_color));
    std::mem::forget(vm);

    if outcomes.iter().all(|o| o.succeeded) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::closure_diff::ClosureEntry;

    #[test]
    fn parse_host_maps_and_resolve_defaults() {
        let map = parse_host_maps(&[
            "web1=admin@10.0.0.10:2222".to_owned(),
            "mac1=ssh-ng://ci@mac-mini.local".to_owned(),
        ])
        .unwrap();
        assert_eq!(map.len(), 2);
        assert_eq!(map["web1"].ssh_dest, "admin@10.0.0.10");
        assert_eq!(map["web1"].port, Some(2222));
        assert_eq!(map["web1"].ssh_ng_uri, "ssh-ng://admin@10.0.0.10:2222");
        assert!(!map["web1"].is_root_user);

        assert_eq!(map["mac1"].ssh_dest, "ci@mac-mini.local");
        assert_eq!(map["mac1"].port, None);

        // Unmapped host defaults to root@<host>
        let unmapped = resolve_host_remote("db1", &map).unwrap();
        assert_eq!(unmapped.ssh_dest, "root@db1");
        assert!(unmapped.is_root_user);

        assert!(parse_host_maps(&["bad-no-equals".to_owned()]).is_err());
        assert!(parse_host_maps(&["=root@host".to_owned()]).is_err());
    }

    #[test]
    fn build_health_check_and_rollback_commands_for_nixos_and_darwin() {
        let rt = parse_target_host("ops@10.0.0.5:2200").unwrap();
        let (prog, args) = build_health_check_command(&rt, "systemctl is-system-running");
        assert_eq!(prog, "ssh");
        assert_eq!(
            args,
            vec!["-p", "2200", "ops@10.0.0.5", "systemctl is-system-running"]
        );

        let rb_nixos = build_rollback_commands(
            &rt,
            "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-nixos-system-old",
            SystemKind::NixOs,
            true,
        );
        assert_eq!(rb_nixos.len(), 2);
        assert!(format_command(&rb_nixos[0].0, &rb_nixos[0].1).contains("--set"));
        assert!(
            format_command(&rb_nixos[1].0, &rb_nixos[1].1)
                .contains("/bin/switch-to-configuration switch")
        );

        let rb_darwin = build_rollback_commands(
            &rt,
            "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-darwin-system-old",
            SystemKind::Darwin,
            false,
        );
        assert_eq!(rb_darwin.len(), 2);

        // Action-aware rollback invariants verified by `tla/FleetDeploy.tla`:
        assert!(
            build_rollback_commands_for_action(
                &rt,
                "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-nixos-system-old",
                SystemKind::NixOs,
                true,
                RebuildAction::DryBuild,
            )
            .is_empty()
        );
        assert!(
            build_rollback_commands_for_action(
                &rt,
                "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-nixos-system-old",
                SystemKind::NixOs,
                true,
                RebuildAction::Build,
            )
            .is_empty()
        );
        let rb_test = build_rollback_commands_for_action(
            &rt,
            "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-nixos-system-old",
            SystemKind::NixOs,
            true,
            RebuildAction::Test,
        );
        assert_eq!(rb_test.len(), 1);
        assert!(
            format_command(&rb_test[0].0, &rb_test[0].1)
                .contains("/bin/switch-to-configuration test")
        );
        let rb_boot = build_rollback_commands_for_action(
            &rt,
            "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-nixos-system-old",
            SystemKind::NixOs,
            true,
            RebuildAction::Boot,
        );
        assert_eq!(rb_boot.len(), 2);
        assert!(
            format_command(&rb_boot[1].0, &rb_boot[1].1)
                .contains("/bin/switch-to-configuration boot")
        );
        assert!(format_command(&rb_darwin[1].0, &rb_darwin[1].1).contains("/activate"));
    }

    #[test]
    fn fleet_diff_matrix_and_deploy_summary_render_cleanly() {
        let old = vec![ClosureEntry {
            store_path: "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-nginx-1.24.0".to_owned(),
            nar_size: 1000,
        }];
        let new = vec![
            ClosureEntry {
                store_path: "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-nginx-1.26.0".to_owned(),
                nar_size: 1200,
            },
            ClosureEntry {
                store_path: "/nix/store/cccccccccccccccccccccccccccccccc-curl-8.9.0".to_owned(),
                nar_size: 500,
            },
        ];
        let diff = compute_closure_diff("old", "new", &old, &new);

        let states = vec![HostDiffState {
            host: EvaluatedHost {
                name: "web-1".to_owned(),
                kind: SystemKind::NixOs,
                remote: parse_target_host("root@10.0.0.10").unwrap(),
                drv_path: "/nix/store/d-web1.drv".to_owned(),
                out_path: "/nix/store/o-web1".to_owned(),
                use_sudo: false,
            },
            previous_system: Some("/nix/store/o-prev".to_owned()),
            diff: Some(diff),
            diff_note: None,
        }];

        let matrix = format_fleet_diff_matrix(&states, false);
        assert!(matrix.contains("Fleet Closure Diff Matrix (1 host(s)):"));
        assert!(matrix.contains("web-1"));
        assert!(matrix.contains("root@10.0.0.10"));
        assert!(matrix.contains("changes"));

        let summary = format_deploy_summary(
            &[HostDeployOutcome {
                host_name: "web-1".to_owned(),
                target: "root@10.0.0.10".to_owned(),
                succeeded: false,
                pushed: "ok".to_owned(),
                activation: "ok (switch)".to_owned(),
                health_check: Some("FAILED: exit 1".to_owned()),
                rollback: Some("ROLLED BACK to /nix/store/o-prev".to_owned()),
            }],
            false,
        );
        assert!(summary.contains("0 succeeded, 1 failed"));
        assert!(summary.contains("ROLLED BACK to /nix/store/o-prev"));
    }
}
