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
    eval_flake, eval_installable, split_attr_path,
};

use crate::cache_status::{self, CacheStatusReport};
use crate::closure_diff::{
    self, ChangeKind, ClosureDiffReport, ClosureEntry, DEFAULT_SYSTEM_PATH, compute_closure_diff,
    diff_store_closures, format_bytes_human, format_closure_diff, format_size_delta,
    query_runtime_closure,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SystemKind {
    NixOs,
    Darwin,
}

impl SystemKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::NixOs => "NixOS",
            Self::Darwin => "nix-darwin",
        }
    }
}

#[derive(Clone, Debug)]
pub struct RebuildOptions {
    pub action: RebuildAction,
    pub flake: String,
    pub target_host: Option<String>,
    pub darwin: bool,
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
/// `/proc/sys/kernel/hostname` -> `scutil --get LocalHostName` / `hostname -s` -> `"localhost"`).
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
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("scutil")
            .args(["--get", "LocalHostName"])
            .output()
            && out.status.success()
        {
            let h = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if !h.is_empty() {
                return h;
            }
        }
    }
    if let Ok(out) = Command::new("hostname").arg("-s").output()
        && out.status.success()
    {
        let h = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !h.is_empty() {
            return h;
        }
    }
    "localhost".to_owned()
}

/// Determine whether a rebuild targets `NixOS` (`nixosConfigurations`) or macOS `nix-darwin`
/// (`darwinConfigurations`).
pub fn detect_system_kind(
    explicit_darwin: bool,
    flake_spec: &str,
    is_macos_host: bool,
    has_nixos_cfg: bool,
    has_darwin_cfg: bool,
) -> SystemKind {
    if explicit_darwin {
        return SystemKind::Darwin;
    }
    let raw_attr = flake_spec
        .trim()
        .split_once('#')
        .map(|(_, a)| a.trim())
        .unwrap_or("");
    if raw_attr.starts_with("darwinConfigurations.") {
        return SystemKind::Darwin;
    }
    if raw_attr.starts_with("nixosConfigurations.") {
        return SystemKind::NixOs;
    }
    if is_macos_host {
        return SystemKind::Darwin;
    }
    if has_darwin_cfg && !has_nixos_cfg {
        return SystemKind::Darwin;
    }
    SystemKind::NixOs
}

/// Extract `(flake_ref, target_host_name)` for probing `nixosConfigurations` / `darwinConfigurations`.
fn extract_flake_ref_and_host(flake_spec: &str, default_host: &str) -> (String, String, bool) {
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
    if raw_attr.is_empty() {
        (flake_ref, default_host.to_owned(), true)
    } else if !raw_attr.contains('.') {
        (flake_ref, raw_attr.to_owned(), true)
    } else {
        (flake_ref, default_host.to_owned(), false)
    }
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
    let (flake_ref, raw_attr) = split_flake_spec(flake_spec);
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

/// Resolve `--flake <ref>` into a flake `Installable` pointing to a macOS `nix-darwin`
/// `darwinConfigurations.<host>.system` derivation.
pub fn resolve_darwin_installable(flake_spec: &str, default_host: &str) -> Installable {
    let (flake_ref, raw_attr) = split_flake_spec(flake_spec);
    let attr_path = if raw_attr.is_empty() {
        format!("darwinConfigurations.{default_host}.system")
    } else if raw_attr.starts_with("darwinConfigurations.") {
        if raw_attr.ends_with(".system") || raw_attr.contains(".config.") {
            raw_attr.to_owned()
        } else {
            format!("{raw_attr}.system")
        }
    } else if raw_attr.contains('.') {
        raw_attr.to_owned()
    } else {
        format!("darwinConfigurations.{raw_attr}.system")
    };
    Installable {
        flake_ref,
        attr_path: Some(attr_path),
    }
}

fn split_flake_spec(flake_spec: &str) -> (String, &str) {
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
    (flake_ref, raw_attr)
}

/// Resolve `--flake <ref>` into a flake `Installable` for either `NixOS` or `nix-darwin`.
pub fn resolve_system_installable(
    flake_spec: &str,
    default_host: &str,
    kind: SystemKind,
) -> Installable {
    match kind {
        SystemKind::NixOs => resolve_nixos_installable(flake_spec, default_host),
        SystemKind::Darwin => resolve_darwin_installable(flake_spec, default_host),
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

fn local_nix_env_bin() -> String {
    #[cfg(target_os = "macos")]
    {
        for candidate in [
            "/run/current-system/sw/bin/nix-env",
            "/nix/var/nix/profiles/default/bin/nix-env",
        ] {
            if Path::new(candidate).is_file() {
                return candidate.to_owned();
            }
        }
    }
    "nix-env".to_owned()
}

fn with_escalation(
    escalation: &[String],
    prog: String,
    args: Vec<String>,
) -> (String, Vec<String>) {
    if let Some((first, rest)) = escalation.split_first() {
        let mut full = Vec::with_capacity(rest.len() + 1 + args.len());
        full.extend(rest.iter().cloned());
        full.push(prog);
        full.extend(args);
        (first.clone(), full)
    } else {
        (prog, args)
    }
}

fn shell_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

fn profile_set_command(system_path: &str, use_sudo: bool) -> (String, Vec<String>) {
    let mut args = vec![
        "-p".to_owned(),
        "/nix/var/nix/profiles/system".to_owned(),
        "--set".to_owned(),
        system_path.to_owned(),
    ];
    if use_sudo {
        args.insert(0, "nix-env".to_owned());
        ("sudo".to_owned(), args)
    } else {
        ("nix-env".to_owned(), args)
    }
}

/// Construct the sequence of local commands required to activate a NixOS `toplevel` for `action`.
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
        cmds.push(profile_set_command(toplevel, use_sudo));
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

/// Construct the sequence of local commands required to activate a macOS `nix-darwin` `system`
/// store path for `action`.
pub fn build_darwin_activation_commands(
    system_path: &str,
    action: RebuildAction,
    use_sudo: bool,
) -> Vec<(String, Vec<String>)> {
    if !action.activates_system() {
        return Vec::new();
    }
    let mut cmds = Vec::new();
    if action.updates_profile() {
        cmds.push(profile_set_command(system_path, use_sudo));
    }
    // `boot` on macOS sets the system profile without immediately running `activate`;
    // `switch` and `test` invoke `<system>/activate` (plus legacy `<system>/activate-user`
    // if present on older nix-darwin builds).
    if matches!(action, RebuildAction::Switch | RebuildAction::Test) {
        let activate_user = format!("{system_path}/activate-user");
        if Path::new(&activate_user).exists() {
            cmds.push((activate_user, Vec::new()));
        }
        let activate_bin = format!("{system_path}/activate");
        if use_sudo {
            cmds.push(("sudo".to_owned(), vec![activate_bin]));
        } else {
            cmds.push((activate_bin, Vec::new()));
        }
    }
    cmds
}

/// Construct the sequence of local commands required to activate `system_path` for either
/// `NixOS` (`switch-to-configuration`) or macOS `nix-darwin` (`<system>/activate`).
pub fn build_system_activation_commands(
    system_path: &str,
    action: RebuildAction,
    use_sudo: bool,
    kind: SystemKind,
) -> Vec<(String, Vec<String>)> {
    match kind {
        SystemKind::NixOs => build_activation_commands(system_path, action, use_sudo),
        SystemKind::Darwin => build_darwin_activation_commands(system_path, action, use_sudo),
    }
}

/// Construct local activation commands using an explicit privilege-escalation prefix (e.g.
/// `["sudo", "-H", "--"]`, `["doas", "--"]`, or `[]` for direct execution).
pub fn build_system_activation_commands_with_escalation(
    system_path: &str,
    action: RebuildAction,
    escalation: &[String],
    kind: SystemKind,
) -> Vec<(String, Vec<String>)> {
    if !action.activates_system() {
        return Vec::new();
    }
    let mut cmds = Vec::new();
    if action.updates_profile() {
        let nix_env = match kind {
            SystemKind::NixOs => "nix-env".to_owned(),
            SystemKind::Darwin => local_nix_env_bin(),
        };
        cmds.push(with_escalation(
            escalation,
            nix_env,
            vec![
                "-p".to_owned(),
                "/nix/var/nix/profiles/system".to_owned(),
                "--set".to_owned(),
                system_path.to_owned(),
            ],
        ));
    }
    match kind {
        SystemKind::NixOs => {
            cmds.push(with_escalation(
                escalation,
                format!("{system_path}/bin/switch-to-configuration"),
                vec![action.as_str().to_owned()],
            ));
        }
        SystemKind::Darwin => {
            if matches!(action, RebuildAction::Switch | RebuildAction::Test) {
                let activate_user = format!("{system_path}/activate-user");
                if Path::new(&activate_user).exists() {
                    cmds.push((activate_user, Vec::new()));
                }
                cmds.push(with_escalation(
                    escalation,
                    format!("{system_path}/activate"),
                    Vec::new(),
                ));
            }
        }
    }
    cmds
}

fn make_remote_ssh_cmd_with_escalation(
    target: &RemoteTarget,
    escalation: &[String],
    remote_argv: Vec<String>,
) -> (String, Vec<String>) {
    let mut args = Vec::with_capacity(escalation.len() + remote_argv.len() + 3);
    if let Some(p) = target.port {
        args.push("-p".to_owned());
        args.push(p.to_string());
    }
    args.push(target.ssh_dest.clone());
    args.extend(escalation.iter().cloned());
    args.extend(remote_argv);
    ("ssh".to_owned(), args)
}

fn make_remote_ssh_cmd(
    target: &RemoteTarget,
    use_sudo: bool,
    remote_argv: Vec<String>,
) -> (String, Vec<String>) {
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
}

/// Construct the sequence of remote SSH commands required to activate a NixOS `toplevel` on `target`.
pub fn build_remote_activation_commands(
    target: &RemoteTarget,
    toplevel: &str,
    action: RebuildAction,
    use_sudo: bool,
) -> Vec<(String, Vec<String>)> {
    if !action.activates_system() {
        return Vec::new();
    }
    let mut cmds = Vec::new();
    if action.updates_profile() {
        cmds.push(make_remote_ssh_cmd(
            target,
            use_sudo,
            vec![
                "nix-env".to_owned(),
                "-p".to_owned(),
                "/nix/var/nix/profiles/system".to_owned(),
                "--set".to_owned(),
                toplevel.to_owned(),
            ],
        ));
    }
    cmds.push(make_remote_ssh_cmd(
        target,
        use_sudo,
        vec![
            format!("{toplevel}/bin/switch-to-configuration"),
            action.as_str().to_owned(),
        ],
    ));
    cmds
}

/// Construct the sequence of remote SSH commands required to activate `system_path` on `target`
/// for either `NixOS` or `nix-darwin`.
pub fn build_remote_system_activation_commands(
    target: &RemoteTarget,
    system_path: &str,
    action: RebuildAction,
    use_sudo: bool,
    kind: SystemKind,
) -> Vec<(String, Vec<String>)> {
    match kind {
        SystemKind::NixOs => {
            build_remote_activation_commands(target, system_path, action, use_sudo)
        }
        SystemKind::Darwin => {
            if !action.activates_system() {
                return Vec::new();
            }
            let mut cmds = Vec::new();
            if action.updates_profile() {
                cmds.push(make_remote_ssh_cmd(
                    target,
                    use_sudo,
                    vec![
                        "nix-env".to_owned(),
                        "-p".to_owned(),
                        "/nix/var/nix/profiles/system".to_owned(),
                        "--set".to_owned(),
                        system_path.to_owned(),
                    ],
                ));
            }
            if matches!(action, RebuildAction::Switch | RebuildAction::Test) {
                cmds.push(make_remote_ssh_cmd(
                    target,
                    use_sudo,
                    vec![format!("{system_path}/activate")],
                ));
            }
            cmds
        }
    }
}

/// Construct remote SSH activation commands with an explicit privilege-escalation prefix.
///
/// For `nix-darwin`, resolves `nix-env` with standard macOS Nix paths before invoking the
/// escalation prefix (so `sudo`'s `secure_path` and scoped `sudoers` rules both work over
/// non-interactive SSH), and runs `<system>/activate-user` if present on legacy generations.
pub fn build_remote_system_activation_commands_with_escalation(
    target: &RemoteTarget,
    system_path: &str,
    action: RebuildAction,
    escalation: &[String],
    kind: SystemKind,
) -> Vec<(String, Vec<String>)> {
    if !action.activates_system() {
        return Vec::new();
    }
    let mut cmds = Vec::new();
    match kind {
        SystemKind::NixOs => {
            if action.updates_profile() {
                cmds.push(make_remote_ssh_cmd_with_escalation(
                    target,
                    escalation,
                    vec![
                        "nix-env".to_owned(),
                        "-p".to_owned(),
                        "/nix/var/nix/profiles/system".to_owned(),
                        "--set".to_owned(),
                        system_path.to_owned(),
                    ],
                ));
            }
            cmds.push(make_remote_ssh_cmd_with_escalation(
                target,
                escalation,
                vec![
                    format!("{system_path}/bin/switch-to-configuration"),
                    action.as_str().to_owned(),
                ],
            ));
        }
        SystemKind::Darwin => {
            if action.updates_profile() {
                let mut cmdline = format!(
                    "sh -c 'sys=\"$1\"; shift; NIX_ENV=\"$(PATH=\"$PATH:/run/current-system/sw/bin:/nix/var/nix/profiles/default/bin\" command -v nix-env || echo /nix/var/nix/profiles/default/bin/nix-env)\"; exec \"$@\" \"$NIX_ENV\" -p /nix/var/nix/profiles/system --set \"$sys\"' _ {}",
                    shell_quote(system_path)
                );
                for arg in escalation {
                    let _ = write!(cmdline, " {}", shell_quote(arg));
                }
                cmds.push(make_remote_ssh_cmd_with_escalation(
                    target,
                    &[],
                    vec![cmdline],
                ));
            }
            if matches!(action, RebuildAction::Switch | RebuildAction::Test) {
                cmds.push(make_remote_ssh_cmd_with_escalation(
                    target,
                    &[],
                    vec![format!(
                        "sh -c 'if [ -x \"$1\" ]; then exec \"$1\"; fi' _ {}",
                        shell_quote(&format!("{system_path}/activate-user"))
                    )],
                ));
                cmds.push(make_remote_ssh_cmd_with_escalation(
                    target,
                    escalation,
                    vec![format!("{system_path}/activate")],
                ));
            }
        }
    }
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

/// Compute an exact runtime-vs-runtime `ClosureDiffReport` against either the remote host's
/// `/run/current-system` (via `ssh-ng://`) or the local `/run/current-system`.
/// Never falls back to build-time `.drv` DAGs (which would falsely include `.tar.xz`/`-vendor`/
/// `-go-modules` build inputs as runtime packages).
fn compute_system_closure_diff(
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

    if let Ok((new_label, new_entries)) = query_runtime_closure(out_path, store_override, cfg) {
        return Ok(compute_closure_diff(
            &old_label,
            &new_label,
            &old_entries,
            &new_entries,
        ));
    }

    if let Some(rt) = remote
        && let Ok((new_label, new_entries)) =
            query_runtime_closure(out_path, Some(&rt.ssh_ng_uri), cfg)
    {
        return Ok(compute_closure_diff(
            &old_label,
            &new_label,
            &old_entries,
            &new_entries,
        ));
    }

    Err(
        "new system is not built yet — run 'jix rebuild build' or 'jix rebuild switch' for an exact runtime diff"
            .to_owned(),
    )
}

/// Check whether `outputs` (a flake's top-level outputs attrset) defines
/// `nixosConfigurations.<host>` and/or `darwinConfigurations.<host>`.
fn probe_flake_system_configs(vm: &mut Vm, outputs: jix_value::Value, host: &str) -> (bool, bool) {
    let Ok(forced) = vm.force(outputs) else {
        return (false, false);
    };
    let Some(aid) = forced.as_attrset() else {
        return (false, false);
    };

    let mut check_group = |group: &str| -> bool {
        let gsym = vm.interner.intern(group);
        let Some(gv) = vm.heap.attrset_get(aid, gsym) else {
            return false;
        };
        let Ok(gforced) = vm.force(gv) else {
            return false;
        };
        let Some(gaid) = gforced.as_attrset() else {
            return false;
        };
        let hsym = vm.interner.intern(host);
        vm.heap.attrset_get(gaid, hsym).is_some()
    };

    (
        check_group("nixosConfigurations"),
        check_group("darwinConfigurations"),
    )
}

/// Walk a dotted attribute path on an already-evaluated flake outputs `Value`.
fn select_attr_path_from_value(
    vm: &mut Vm,
    root: jix_value::Value,
    attr_path: &str,
) -> Result<jix_value::Value, jix_vm::EvalError> {
    let span = jix_syntax::Span::default();
    let mut cur = vm.force(root)?;
    for seg in split_attr_path(attr_path) {
        let Some(aid) = cur.as_attrset() else {
            return Err(jix_vm::EvalError::runtime(
                jix_vm::RuntimeErrorKind::TypeError,
                format!(
                    "cannot select attribute '{seg}' from non-attrset while resolving '{attr_path}'"
                ),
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

    let is_macos_host = cfg!(target_os = "macos") && remote.is_none();
    let (flake_ref, probe_host, can_auto_probe) =
        extract_flake_ref_and_host(&opts.flake, &default_host);

    // Determine target system kind (NixOS vs macOS nix-darwin). When not forced by `--darwin`,
    // explicit attr prefix, or macOS host OS, probe flake outputs once so a flake defining only
    // `darwinConfigurations.<host>` works out of the box even without `--darwin`.
    let mut probed_outputs: Option<jix_value::Value> = None;
    let (has_nixos_cfg, has_darwin_cfg) = if !opts.darwin && !is_macos_host && can_auto_probe {
        match eval_flake(&mut vm, &flake_ref, jix_syntax::Span::default(), 0) {
            Ok(outputs_val) => {
                let flags = probe_flake_system_configs(&mut vm, outputs_val, &probe_host);
                probed_outputs = Some(outputs_val);
                flags
            }
            Err(_) => (false, false),
        }
    } else {
        (false, false)
    };

    let system_kind = detect_system_kind(
        opts.darwin,
        &opts.flake,
        is_macos_host,
        has_nixos_cfg,
        has_darwin_cfg,
    );
    let inst = resolve_system_installable(&opts.flake, &default_host, system_kind);
    let attr_display = inst.attr_path.as_deref().unwrap_or("");
    let full_target = format!("{}#{attr_display}", inst.flake_ref);

    if let Some(ref rt) = remote {
        eprintln!(
            "jix rebuild {} ({}) -> {}: evaluating {full_target}...",
            opts.action.as_str(),
            system_kind.label(),
            rt.ssh_dest
        );
    } else {
        eprintln!(
            "jix rebuild {} ({}): evaluating {full_target}...",
            opts.action.as_str(),
            system_kind.label(),
        );
    }

    let val = if let Some(outputs_val) = probed_outputs
        && let Some(ref attr_path) = inst.attr_path
    {
        match select_attr_path_from_value(&mut vm, outputs_val, attr_path) {
            Ok(v) => v,
            Err(e) => {
                diagnostics::render_error_opts(&vm, &e, opts.show_trace);
                return ExitCode::FAILURE;
            }
        }
    } else {
        match eval_installable(&mut vm, &inst, false) {
            Ok(v) => v,
            Err(e) => {
                diagnostics::render_error_opts(&vm, &e, opts.show_trace);
                return ExitCode::FAILURE;
            }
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
            &out_path,
            remote.as_ref(),
            opts.store_override.as_deref(),
            &vm.config,
        )
        .ok();
        let planned_cmds = if opts.action.activates_system() && !opts.no_activate {
            if let Some(ref rt) = remote {
                build_remote_system_activation_commands(
                    rt,
                    &out_path,
                    opts.action,
                    use_sudo,
                    system_kind,
                )
            } else {
                build_system_activation_commands(&out_path, opts.action, use_sudo, system_kind)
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
        build_remote_system_activation_commands(
            rt,
            &outcome.output_path,
            opts.action,
            use_sudo,
            system_kind,
        )
    } else {
        build_system_activation_commands(&outcome.output_path, opts.action, use_sudo, system_kind)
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

    #[test]
    fn darwin_target_resolution_and_auto_detection() {
        // Explicit --darwin always selects Darwin
        assert_eq!(
            detect_system_kind(true, ".", false, true, false),
            SystemKind::Darwin
        );
        // Explicit `darwinConfigurations.` prefix selects Darwin even without --darwin
        assert_eq!(
            detect_system_kind(false, ".#darwinConfigurations.macbook", false, true, true),
            SystemKind::Darwin
        );
        // Explicit `nixosConfigurations.` prefix selects NixOS even on macOS
        assert_eq!(
            detect_system_kind(false, ".#nixosConfigurations.box", true, true, true),
            SystemKind::NixOs
        );
        // macOS host auto-selects Darwin when flake has no explicit prefix
        assert_eq!(
            detect_system_kind(false, ".#macbook", true, false, false),
            SystemKind::Darwin
        );
        // On Linux, auto-detects Darwin if `darwinConfigurations.<host>` exists and `nixosConfigurations.<host>` does not
        assert_eq!(
            detect_system_kind(false, ".#macbook", false, false, true),
            SystemKind::Darwin
        );
        assert_eq!(
            detect_system_kind(false, ".#voyager", false, true, true),
            SystemKind::NixOs
        );

        // Darwin installable resolution forms
        assert_eq!(
            resolve_darwin_installable(".", "macbook"),
            Installable {
                flake_ref: ".".to_owned(),
                attr_path: Some("darwinConfigurations.macbook.system".to_owned()),
            }
        );
        assert_eq!(
            resolve_darwin_installable(".#studio", "macbook"),
            Installable {
                flake_ref: ".".to_owned(),
                attr_path: Some("darwinConfigurations.studio.system".to_owned()),
            }
        );
        assert_eq!(
            resolve_darwin_installable("/etc/nix-darwin#darwinConfigurations.studio", "macbook"),
            Installable {
                flake_ref: "/etc/nix-darwin".to_owned(),
                attr_path: Some("darwinConfigurations.studio.system".to_owned()),
            }
        );
        assert_eq!(
            resolve_darwin_installable(".#darwinConfigurations.studio.system", "macbook"),
            Installable {
                flake_ref: ".".to_owned(),
                attr_path: Some("darwinConfigurations.studio.system".to_owned()),
            }
        );
        assert_eq!(
            resolve_darwin_installable(".#packages.aarch64-darwin.myDarwin", "macbook"),
            Installable {
                flake_ref: ".".to_owned(),
                attr_path: Some("packages.aarch64-darwin.myDarwin".to_owned()),
            }
        );
    }

    #[test]
    fn darwin_activation_commands_local_and_remote() {
        let sys = "/nix/store/aaa-darwin-system-25.05";

        let sw = build_darwin_activation_commands(sys, RebuildAction::Switch, true);
        assert_eq!(sw.len(), 2);
        assert_eq!(
            format_command(&sw[0].0, &sw[0].1),
            "sudo nix-env -p /nix/var/nix/profiles/system --set /nix/store/aaa-darwin-system-25.05"
        );
        assert_eq!(
            format_command(&sw[1].0, &sw[1].1),
            "sudo /nix/store/aaa-darwin-system-25.05/activate"
        );

        let tst = build_darwin_activation_commands(sys, RebuildAction::Test, false);
        assert_eq!(tst.len(), 1);
        assert_eq!(
            format_command(&tst[0].0, &tst[0].1),
            "/nix/store/aaa-darwin-system-25.05/activate"
        );

        let boot = build_darwin_activation_commands(sys, RebuildAction::Boot, true);
        assert_eq!(boot.len(), 1);
        assert_eq!(
            format_command(&boot[0].0, &boot[0].1),
            "sudo nix-env -p /nix/var/nix/profiles/system --set /nix/store/aaa-darwin-system-25.05"
        );

        assert!(build_darwin_activation_commands(sys, RebuildAction::Build, true).is_empty());

        let rt = parse_target_host("jacobi@macbook.local").unwrap();
        let rem = build_remote_system_activation_commands(
            &rt,
            sys,
            RebuildAction::Switch,
            true,
            SystemKind::Darwin,
        );
        assert_eq!(rem.len(), 2);
        assert_eq!(
            format_command(&rem[0].0, &rem[0].1),
            "ssh jacobi@macbook.local sudo nix-env -p /nix/var/nix/profiles/system --set /nix/store/aaa-darwin-system-25.05"
        );
        assert_eq!(
            format_command(&rem[1].0, &rem[1].1),
            "ssh jacobi@macbook.local sudo /nix/store/aaa-darwin-system-25.05/activate"
        );
    }

    #[test]
    fn escalation_activation_commands_for_nixos_and_darwin() {
        let sys = "/nix/store/aaa-darwin-system-25.05";
        let esc = vec!["doas".to_owned(), "--".to_owned()];

        let local_nixos = build_system_activation_commands_with_escalation(
            "/nix/store/bbb-nixos-system",
            RebuildAction::Switch,
            &esc,
            SystemKind::NixOs,
        );
        assert_eq!(local_nixos.len(), 2);
        assert_eq!(
            format_command(&local_nixos[0].0, &local_nixos[0].1),
            "doas -- nix-env -p /nix/var/nix/profiles/system --set /nix/store/bbb-nixos-system"
        );
        assert_eq!(
            format_command(&local_nixos[1].0, &local_nixos[1].1),
            "doas -- /nix/store/bbb-nixos-system/bin/switch-to-configuration switch"
        );

        let rt = parse_target_host("jacobi@100.102.221.30:2222").unwrap();
        let sudo_esc = vec!["sudo".to_owned(), "-H".to_owned(), "--".to_owned()];
        let remote_darwin = build_remote_system_activation_commands_with_escalation(
            &rt,
            sys,
            RebuildAction::Switch,
            &sudo_esc,
            SystemKind::Darwin,
        );
        assert_eq!(remote_darwin.len(), 3);
        let prof_cmd = format_command(&remote_darwin[0].0, &remote_darwin[0].1);
        assert!(prof_cmd.contains("/nix/var/nix/profiles/default/bin"));
        assert!(prof_cmd.contains("'/nix/store/aaa-darwin-system-25.05' 'sudo' '-H' '--'"));
        let user_cmd = format_command(&remote_darwin[1].0, &remote_darwin[1].1);
        assert!(user_cmd.contains("activate-user"));
        assert_eq!(
            format_command(&remote_darwin[2].0, &remote_darwin[2].1),
            "ssh -p 2222 jacobi@100.102.221.30 sudo -H -- /nix/store/aaa-darwin-system-25.05/activate"
        );

        let no_esc_darwin = build_remote_system_activation_commands_with_escalation(
            &rt,
            sys,
            RebuildAction::Boot,
            &[],
            SystemKind::Darwin,
        );
        assert_eq!(no_esc_darwin.len(), 1);
        let boot_cmd = format_command(&no_esc_darwin[0].0, &no_esc_darwin[0].1);
        assert!(!boot_cmd.contains("'sudo'"));
    }
}
