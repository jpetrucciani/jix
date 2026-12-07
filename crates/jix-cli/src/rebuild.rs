//! NixOS system rebuild workflow (`jix rebuild [switch|boot|test|build|dry-build]`).
//!
//! Evaluates `<flake>#nixosConfigurations.<host>.config.system.build.toplevel` (or an explicit
//! attribute path), optionally shows a semantic `--diff` / `--why-changed` against
//! `/run/current-system` and/or a pre-build `--cache-status` preview, builds with the live
//! `nom`-style TUI via `nix-daemon`, renders a `jix diff-closures` package delta table, and
//! activates via `<toplevel>/bin/switch-to-configuration <action>`.

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::ValueEnum;
use jix_cache::EvalCache;
use jix_vm::{
    Installable, JixConfig, NixDaemonClient, Vm, build_derivation_with_store, diff_derivations,
    eval_installable,
};

use crate::cache_status;
use crate::closure_diff::{
    self, DEFAULT_SYSTEM_PATH, compute_closure_diff, diff_store_closures, format_closure_diff,
    query_drv_dag_closure, query_runtime_closure,
};
use crate::diagnostics;
#[cfg(unix)]
use crate::eval_daemon;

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

#[derive(Clone, Debug)]
pub struct RebuildOptions {
    pub action: RebuildAction,
    pub flake: String,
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

/// Construct the sequence of external commands required to activate `toplevel` for `action`.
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

pub fn format_command(prog: &str, args: &[String]) -> String {
    let mut parts = Vec::with_capacity(1 + args.len());
    parts.push(prog.to_owned());
    parts.extend(args.iter().cloned());
    parts.join(" ")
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
    let host = detect_hostname();
    let inst = resolve_nixos_installable(&opts.flake, &host);
    let attr_display = inst.attr_path.as_deref().unwrap_or("");
    let full_target = format!("{}#{attr_display}", inst.flake_ref);

    eprintln!(
        "jix rebuild {}: evaluating {full_target}...",
        opts.action.as_str()
    );

    let cfg = JixConfig::load();
    let is_dry = opts.action == RebuildAction::DryBuild || opts.dry_run;
    let use_sudo = should_use_sudo(opts.action, opts.sudo, opts.no_sudo, is_running_as_root());

    // Fast path: when `--daemon` is requested on a pure `dry-build` without `--diff`/`--cache-status`,
    // evaluate `.drvPath` and `.outPath` through the warm resident `jixd` daemon!
    #[cfg(unix)]
    if (opts.daemon || cfg.use_daemon) && is_dry && !opts.diff && !opts.cache_status {
        let sock = eval_daemon::default_socket_path();
        if eval_daemon::unix::ensure_daemon_running(&sock).is_ok() {
            let cwd = std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .to_string_lossy()
                .into_owned();
            let eval_field = |field: &str| -> Option<String> {
                let req = eval_daemon::DaemonRequest::Eval {
                    cwd: cwd.clone(),
                    target: Some(format!("{full_target}.{field}")),
                    expr: None,
                    strict: false,
                    json: false,
                    raw: true,
                    include: opts.include.clone(),
                    nix_args: Vec::new(),
                    nix_argstrs: Vec::new(),
                    options: opts.cli_options.clone(),
                    override_inputs: opts.cli_override_inputs.clone(),
                };
                match eval_daemon::unix::send_request(&sock, &req) {
                    Ok(eval_daemon::DaemonResponse::EvalResult {
                        ok: true, stdout, ..
                    }) => {
                        let s = stdout.trim().to_owned();
                        if s.is_empty() { None } else { Some(s) }
                    }
                    _ => None,
                }
            };
            if let (Some(drv_path), Some(out_path)) = (eval_field("drvPath"), eval_field("outPath"))
            {
                eprintln!(
                    "jix rebuild: evaluated via jixd in {:.2}ms",
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                return finish_dry_run(None, &drv_path, &out_path, &opts, &cfg, use_sudo);
            }
        }
    }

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
    if opts.diff {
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

    // Optional pre-build binary cache status preview (`--cache-status`)
    if opts.cache_status {
        let report =
            cache_status::check_cache_status(&vm, &drv_path, opts.store_override.as_deref(), &[]);
        cache_status::print_cache_status_report(&report);
    }

    if is_dry {
        let code = finish_dry_run(Some(&vm), &drv_path, &out_path, &opts, &vm.config, use_sudo);
        std::mem::forget(vm);
        return code;
    }

    // Build with live `nom` TUI via `nix-daemon`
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

    // Print `diff-closures` table comparing `/run/current-system` -> new `toplevel`
    if Path::new(DEFAULT_SYSTEM_PATH).exists() {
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

    let cmds = build_activation_commands(&outcome.output_path, opts.action, use_sudo);
    std::mem::forget(vm);

    for (prog, args) in &cmds {
        eprintln!("jix rebuild: running `{}`", format_command(prog, args));
        match Command::new(prog).args(args).status() {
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

fn finish_dry_run(
    vm: Option<&Vm>,
    drv_path: &str,
    out_path: &str,
    opts: &RebuildOptions,
    cfg: &JixConfig,
    use_sudo: bool,
) -> ExitCode {
    println!("Dry-run target:");
    println!("  derivation: {drv_path}");
    println!("  toplevel:   {out_path}");

    if Path::new(DEFAULT_SYSTEM_PATH).exists() {
        let diff_res = match diff_store_closures(
            DEFAULT_SYSTEM_PATH,
            out_path,
            opts.store_override.as_deref(),
            cfg,
        ) {
            Ok(r) => Ok(r),
            Err(_) => {
                // New toplevel is not realized yet; compare against its `.drv` DAG closure if we have a VM
                if let Some(vm_ref) = vm {
                    query_runtime_closure(DEFAULT_SYSTEM_PATH, opts.store_override.as_deref(), cfg)
                        .map(|(old_label, old_entries)| {
                            let new_entries = query_drv_dag_closure(
                                vm_ref,
                                drv_path,
                                opts.store_override.as_deref(),
                            );
                            compute_closure_diff(
                                &old_label,
                                &format!("{out_path} (unbuilt .drv DAG)"),
                                &old_entries,
                                &new_entries,
                            )
                        })
                } else {
                    Err("new toplevel is not yet realized in /nix/store".to_owned())
                }
            }
        };
        if let Ok(report) = diff_res {
            println!();
            print!(
                "{}",
                format_closure_diff(&report, std::io::stdout().is_terminal())
            );
        }
    }

    if opts.action.activates_system() && !opts.no_activate {
        let cmds = build_activation_commands(out_path, opts.action, use_sudo);
        println!("\nWould execute:");
        for (prog, args) in &cmds {
            println!("  {}", format_command(prog, args));
        }
    }

    // Ensure `closure_diff` module's helper is referenced cleanly in all build configurations
    let _ = closure_diff::DEFAULT_SYSTEM_PATH;
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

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
