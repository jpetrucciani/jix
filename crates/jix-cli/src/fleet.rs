#![forbid(unsafe_code)]
//! `jix fleet` — Zero-migration Colmena `hive.nix` + flake fleet manager & TUI dashboard.
//!
//! Supports evaluating existing Colmena `hive.nix` files unmodified (`meta.nixpkgs`,
//! `defaults`, per-node modules, `deployment.{targetHost, targetUser, targetPort,
//! buildOnTarget, tags, allowLocalDeployment, privilegeEscalationCommand}`) as well as
//! flake `nixosConfigurations` / `darwinConfigurations`, all inside a single shared `Vm`.
//!
//! Subcommands:
//! - `jix fleet eval`   — evaluate selected hosts (`--on`) and inspect metadata / `.drv` paths
//! - `jix fleet build`  — build selected hosts (honoring `deployment.buildOnTarget` via `ssh-ng://`)
//! - `jix fleet apply`  — Terraform-style plan (`diff-closures` matrix) + `[y/N/d]` confirm (or `-y`) + deploy
//! - `jix fleet exec`   — parallel SSH command execution across selected hosts (metadata-only fast eval!)
//! - `jix fleet status` — live fleet drift, reboot-needed & health table or `--tui` dashboard

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use jix_cache::EvalCache;
use jix_vm::{
    JixConfig, Vm, build_derivation_with_store_progress, build_derivations_with_store_progress,
    eval_flake,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::closure_diff::{
    ChangeKind, ClosureDiffReport, DEFAULT_SYSTEM_PATH, compute_closure_diff, format_closure_diff,
    format_size_delta, query_runtime_closure,
};
use crate::deploy::{
    HostDeployOutcome, build_health_check_command,
    build_rollback_commands_for_action_with_escalation, parse_host_maps,
};
use crate::diagnostics;
use crate::push;
use crate::rebuild::{
    RebuildAction, RemoteTarget, SystemKind,
    build_remote_system_activation_commands_with_escalation,
    build_system_activation_commands_with_escalation, detect_hostname, is_running_as_root,
    parse_target_host,
};
use crate::tui_explore::{Key, detect_term_size, raw_tty, truncate_chars};

// ============================================================================
// Node Selector (`--on avalon,estero,@home,!bad*`)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct NodeSelector {
    pub include_names: Vec<String>,
    pub include_tags: Vec<String>,
    pub exclude_names: Vec<String>,
    pub exclude_tags: Vec<String>,
}

impl NodeSelector {
    pub fn parse(raw: Option<&str>) -> Self {
        let mut sel = Self::default();
        let Some(spec) = raw else {
            return sel;
        };
        for tok in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            if let Some(neg) = tok.strip_prefix('!') {
                if let Some(tag) = neg.strip_prefix('@') {
                    if !tag.is_empty() {
                        sel.exclude_tags.push(tag.to_owned());
                    }
                } else if !neg.is_empty() {
                    sel.exclude_names.push(neg.to_owned());
                }
            } else if let Some(tag) = tok.strip_prefix('@') {
                if !tag.is_empty() {
                    sel.include_tags.push(tag.to_owned());
                }
            } else {
                sel.include_names.push(tok.to_owned());
            }
        }
        sel
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.include_names.is_empty()
            && self.include_tags.is_empty()
            && self.exclude_names.is_empty()
            && self.exclude_tags.is_empty()
    }

    pub fn has_tag_terms(&self) -> bool {
        !self.include_tags.is_empty() || !self.exclude_tags.is_empty()
    }

    /// Name-only prefilter used BEFORE evaluating NixOS modules when no `@tag` selectors exist.
    pub fn matches_name_only(&self, name: &str) -> bool {
        if self.exclude_names.iter().any(|p| glob_match(p, name)) {
            return false;
        }
        if self.include_names.is_empty() {
            true
        } else {
            self.include_names.iter().any(|p| glob_match(p, name))
        }
    }

    /// Full match check once `tags` have been evaluated for a node.
    pub fn matches(&self, name: &str, tags: &[String]) -> bool {
        if self.exclude_names.iter().any(|p| glob_match(p, name)) {
            return false;
        }
        if self
            .exclude_tags
            .iter()
            .any(|t| tags.iter().any(|nt| glob_match(t, nt)))
        {
            return false;
        }
        if self.include_names.is_empty() && self.include_tags.is_empty() {
            return true;
        }
        let name_hit = self.include_names.iter().any(|p| glob_match(p, name));
        let tag_hit = self
            .include_tags
            .iter()
            .any(|t| tags.iter().any(|nt| glob_match(t, nt)));
        name_hit || tag_hit
    }
}

/// Simple wildcard glob matching (`*` matches any sequence, `?` matches any single char).
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

// ============================================================================
// Fleet Source & Evaluated Node Metadata
// ============================================================================

#[derive(Clone, Debug)]
pub enum FleetSource {
    HiveFile(PathBuf),
    Flake(String),
}

impl FleetSource {
    pub fn resolve(file: Option<&Path>, flake: Option<&str>) -> Result<Self, String> {
        if let Some(f) = file {
            let canon = f
                .canonicalize()
                .map_err(|e| format!("cannot resolve hive file '{}': {e}", f.display()))?;
            return Ok(Self::HiveFile(canon));
        }
        if let Some(fl) = flake {
            return Ok(Self::Flake(fl.to_owned()));
        }
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        let hive = cwd.join("hive.nix");
        if hive.is_file() {
            return Ok(Self::HiveFile(hive.canonicalize().unwrap_or(hive)));
        }
        if cwd.join("flake.nix").is_file() {
            return Ok(Self::Flake(".".to_owned()));
        }
        Err("no hive.nix or flake.nix found in current directory (pass `-f <hive.nix>` or `--flake <ref>`)".to_owned())
    }

    pub fn display_label(&self) -> String {
        match self {
            Self::HiveFile(p) => p.display().to_string(),
            Self::Flake(f) => f.clone(),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct FleetNode {
    pub name: String,
    pub kind: SystemKind,
    pub target_host: String,
    pub target_user: String,
    pub target_port: Option<u16>,
    pub build_on_target: bool,
    pub tags: Vec<String>,
    pub allow_local_deployment: bool,
    pub local_deployment: bool,
    pub privilege_escalation_command: Vec<String>,
    pub drv_path: Option<String>,
    pub out_path: Option<String>,
}

impl FleetNode {
    pub fn remote_target(&self) -> Result<RemoteTarget, String> {
        if self.target_host.is_empty() {
            return Err(format!(
                "host '{}' has targetHost = null (local-only); deploy from that host with allowLocalDeployment = true or pass --host-map {}=<user>@<host>",
                self.name, self.name
            ));
        }
        let mut spec = format!("{}@{}", self.target_user, self.target_host);
        if let Some(p) = self.target_port {
            let _ = write!(spec, ":{p}");
        }
        parse_target_host(&spec)
    }

    pub fn ssh_dest(&self) -> String {
        format!("{}@{}", self.target_user, self.target_host)
    }

    pub fn display_target(&self) -> String {
        if self.local_deployment {
            "local".to_owned()
        } else if self.target_host.is_empty() {
            "local-only".to_owned()
        } else {
            self.ssh_dest()
        }
    }

    pub fn ssh_ng_uri(&self) -> String {
        match self.target_port {
            Some(p) => format!("ssh-ng://{}@{}:{p}", self.target_user, self.target_host),
            None => format!("ssh-ng://{}@{}", self.target_user, self.target_host),
        }
    }

    pub fn effective_escalation(&self, force_sudo: Option<bool>, no_sudo: bool) -> Vec<String> {
        if no_sudo || force_sudo == Some(false) {
            return Vec::new();
        }
        if force_sudo == Some(true) {
            return if self.privilege_escalation_command.is_empty() {
                vec!["sudo".into()]
            } else {
                self.privilege_escalation_command.clone()
            };
        }
        let is_root = if self.local_deployment {
            is_running_as_root()
        } else {
            self.target_user == "root"
        };
        if is_root {
            Vec::new()
        } else {
            self.privilege_escalation_command.clone()
        }
    }
}

fn should_deploy_locally(
    allow_local: bool,
    kind: SystemKind,
    local_is_darwin: bool,
    explicit_null_target: bool,
    node_name: &str,
    target_host: &str,
    local_hostname: &str,
) -> bool {
    if !allow_local {
        return false;
    }
    // Never locally activate a NixOS config on macOS or a nix-darwin config on Linux.
    if (kind == SystemKind::Darwin) != local_is_darwin {
        return false;
    }
    if explicit_null_target {
        return true;
    }
    let host_norm = target_host.trim().trim_end_matches(".local");
    let name_norm = node_name.trim().trim_end_matches(".local");
    let local_norm = local_hostname.trim().trim_end_matches(".local");
    host_norm.eq_ignore_ascii_case("localhost")
        || host_norm == "127.0.0.1"
        || host_norm == "::1"
        || (!local_norm.is_empty()
            && (host_norm.eq_ignore_ascii_case(local_norm)
                || name_norm.eq_ignore_ascii_case(local_norm)))
}

/// Auto-default `buildOnTarget = true` for cross-OS remote hosts (e.g. Linux -> `nix-darwin`
/// or macOS -> NixOS) when `buildOnTarget` was not explicitly configured.
fn default_build_on_target_for_kind(kind: SystemKind) -> bool {
    let local_is_darwin = cfg!(target_os = "macos");
    match kind {
        SystemKind::Darwin => !local_is_darwin,
        SystemKind::NixOs => local_is_darwin,
    }
}

fn default_privilege_escalation_command() -> Vec<String> {
    vec!["sudo".into(), "-H".into(), "--".into()]
}

#[derive(Clone, Debug)]
pub struct FleetCommonArgs {
    pub file: Option<PathBuf>,
    pub flake: Option<String>,
    pub on: Option<String>,
    pub host_maps: Vec<String>,
    pub include: Vec<String>,
    pub impure: bool,
    pub no_forward_caches: bool,
}

#[derive(Clone, Debug, Deserialize)]
struct RawHiveNodeEval {
    name: String,
    #[serde(default)]
    target_host: Option<String>,
    #[serde(default)]
    target_user: Option<String>,
    #[serde(default)]
    target_port: Option<u16>,
    #[serde(default)]
    build_on_target: bool,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    allow_local_deployment: bool,
    #[serde(default)]
    privilege_escalation_command: Option<Vec<String>>,
    #[serde(default)]
    drv_path: Option<String>,
    #[serde(default)]
    out_path: Option<String>,
}

/// Build the Nix expression that evaluates a Colmena `hive.nix` file directly inside `jix`'s VM
/// with lazy node filtering (zero evaluation of unselected nodes when no `@tag` terms exist!).
pub fn build_hive_eval_expr(
    hive_path: &Path,
    selector: &NodeSelector,
    eval_toplevel: bool,
) -> String {
    let hive_json = serde_json::to_string(&hive_path.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "\"./hive.nix\"".to_owned());
    let has_tag_terms = selector.has_tag_terms();
    let eval_drv_nix = if eval_toplevel { "true" } else { "false" };

    // When there are no `@tag` selectors and we have explicit include_names without globs,
    // we pass the list into Nix; for full glob/negation semantics we evaluate names first in Rust
    // or filter via a lightweight helper in Nix. Even cleaner: pass the Rust-selected node names
    // in Step 2! When `selected_names` is `None`, discover node names (+ tags if `has_tag_terms`).
    format!(
        r#"let
  hive = import {hive_json};
  meta = hive.meta or {{}};
  defaultsMod = hive.defaults or (hive.network.defaults or {{}});
  reserved = [ "meta" "defaults" "network" "__schema" ];
  allNodeNames = builtins.filter (n: !(builtins.elem n reserved)) (builtins.attrNames hive);

  resolvePkgs = p:
    if builtins.isFunction p then p {{}}
    else if builtins.isPath p || builtins.isString p then import p {{}}
    else p;

  basePkgs = resolvePkgs (meta.nixpkgs or (import <nixpkgs> {{}}));

  deploymentModule = {{ lib, name, ... }}: {{
    options.deployment = {{
      targetHost = lib.mkOption {{ type = lib.types.nullOr lib.types.str; default = name; }};
      targetUser = lib.mkOption {{ type = lib.types.nullOr lib.types.str; default = "root"; }};
      targetPort = lib.mkOption {{ type = lib.types.nullOr lib.types.port; default = null; }};
      buildOnTarget = lib.mkOption {{ type = lib.types.bool; default = false; }};
      tags = lib.mkOption {{ type = lib.types.listOf lib.types.str; default = []; }};
      allowLocalDeployment = lib.mkOption {{ type = lib.types.bool; default = false; }};
      replaceUnknownProfiles = lib.mkOption {{ type = lib.types.bool; default = true; }};
      privilegeEscalationCommand = lib.mkOption {{
        type = lib.types.listOf lib.types.str;
        default = [ "sudo" "-H" "--" ];
      }};
      keys = lib.mkOption {{ type = lib.types.attrsOf lib.types.anything; default = {{}}; }};
    }};
  }};

  evalNode = name:
    let
      nodePkgs =
        if (meta.nodeNixpkgs or {{}}) ? ${{name}}
        then resolvePkgs meta.nodeNixpkgs.${{name}}
        else basePkgs;
      evalConfig = import (nodePkgs.path + "/nixos/lib/eval-config.nix");
      extraSpecial = (meta.specialArgs or {{}}) // ((meta.nodeSpecialArgs or {{}}).${{name}} or {{}});
    in
    evalConfig {{
      system = null;
      specialArgs = {{ inherit name nodes; }} // extraSpecial;
      modules = [
        deploymentModule
        {{ nixpkgs.pkgs = nodePkgs.lib.mkDefault nodePkgs; }}
        defaultsMod
        hive.${{name}}
      ];
    }};

  nodes = builtins.listToAttrs (map (n: {{ name = n; value = evalNode n; }}) allNodeNames);
  evalDrv = {eval_drv_nix};
  wantTags = {want_tags};

  extractMeta = name:
    let
      cfg = nodes.${{name}}.config;
      d = cfg.deployment;
    in {{
      inherit name;
      target_host = d.targetHost;
      target_user = d.targetUser;
      target_port = d.targetPort;
      build_on_target = d.buildOnTarget;
      tags = d.tags;
      allow_local_deployment = d.allowLocalDeployment;
      privilege_escalation_command = d.privilegeEscalationCommand;
      drv_path = if evalDrv then cfg.system.build.toplevel.drvPath else null;
      out_path = if evalDrv then cfg.system.build.toplevel.outPath else null;
    }};
in
{{
  inherit allNodeNames nodes extractMeta;
  tagsByNode =
    if wantTags then
      builtins.listToAttrs (map (n: {{ name = n; value = nodes.${{n}}.config.deployment.tags; }}) allNodeNames)
    else {{}};
}}
"#,
        want_tags = if has_tag_terms { "true" } else { "false" }
    )
}

/// Evaluate the fleet (either Colmena `hive.nix` or flake `nixosConfigurations`/`darwinConfigurations`)
/// inside a single shared `Vm`, returning only the nodes matched by `--on`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_fleet(
    vm: &mut Vm,
    source: &FleetSource,
    selector: &NodeSelector,
    host_maps: &[String],
    eval_toplevel: bool,
    impure: bool,
) -> Result<Vec<FleetNode>, String> {
    let parsed_maps = parse_host_maps(host_maps)?;

    match source {
        FleetSource::HiveFile(hive_path) => {
            // Non-flake `hive.nix` files commonly import pinned sources & `currentSystem`
            vm.allow_impure = true;
            let base_expr = build_hive_eval_expr(hive_path, selector, eval_toplevel);

            // Step 1: Discover node names (and tags only if `--on` contains `@tag`)
            let discover_expr = format!(
                "let h = (\n{base_expr}\n); in builtins.toJSON {{ names = h.allNodeNames; tags = h.tagsByNode; }}"
            );
            let disc_val = vm
                .eval_str(&discover_expr)
                .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
            let (disc_sid, _) = vm
                .expect_string(disc_val, jix_syntax::Span::default(), 0)
                .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
            #[derive(Deserialize)]
            struct Discovered {
                names: Vec<String>,
                tags: BTreeMap<String, Vec<String>>,
            }
            let discovered: Discovered = serde_json::from_str(vm.interner.resolve(disc_sid))
                .map_err(|e| format!("failed to parse hive node discovery: {e}"))?;

            let selected_names: Vec<String> = discovered
                .names
                .into_iter()
                .filter(|n| {
                    if selector.has_tag_terms() {
                        let t = discovered.tags.get(n).map(Vec::as_slice).unwrap_or(&[]);
                        selector.matches(n, t)
                    } else {
                        selector.matches_name_only(n)
                    }
                })
                .collect();

            if selected_names.is_empty() {
                return Err("no hive nodes matched the `--on` selector".to_owned());
            }

            // Step 2: Evaluate ONLY the matched nodes in the SAME warm VM (all imports cached!)
            let names_nix: String = selected_names
                .iter()
                .map(|n| serde_json::to_string(n).unwrap_or_else(|_| format!("\"{n}\"")))
                .collect::<Vec<_>>()
                .join(" ");
            let eval_expr = format!(
                "let h = (\n{base_expr}\n); in builtins.toJSON (map h.extractMeta [ {names_nix} ])"
            );
            let eval_val = vm
                .eval_str(&eval_expr)
                .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
            let (eval_sid, _) = vm
                .expect_string(eval_val, jix_syntax::Span::default(), 0)
                .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
            let raw_nodes: Vec<RawHiveNodeEval> =
                serde_json::from_str(vm.interner.resolve(eval_sid))
                    .map_err(|e| format!("failed to parse evaluated hive nodes: {e}"))?;

            let local_hostname = detect_hostname();
            let local_is_darwin = cfg!(target_os = "macos");
            let mut out = Vec::with_capacity(raw_nodes.len());
            for rn in raw_nodes {
                let explicit_null_target = rn.target_host.is_none();
                let (mut target_host, mut target_user, mut target_port) = (
                    rn.target_host.unwrap_or_default(),
                    rn.target_user.unwrap_or_else(|| "root".to_owned()),
                    rn.target_port,
                );
                let mut host_mapped = false;
                if let Some(mapped) = parsed_maps.get(&rn.name) {
                    host_mapped = true;
                    if let Some((u, h)) = mapped.ssh_dest.split_once('@') {
                        target_user = u.to_owned();
                        target_host = h.to_owned();
                    } else {
                        target_host = mapped.ssh_dest.clone();
                    }
                    target_port = mapped.port;
                }
                let local_deployment = !host_mapped
                    && should_deploy_locally(
                        rn.allow_local_deployment,
                        SystemKind::NixOs,
                        local_is_darwin,
                        explicit_null_target,
                        &rn.name,
                        &target_host,
                        &local_hostname,
                    );
                out.push(FleetNode {
                    name: rn.name,
                    kind: SystemKind::NixOs,
                    target_host,
                    target_user,
                    target_port,
                    build_on_target: if local_deployment {
                        false
                    } else {
                        rn.build_on_target
                    },
                    tags: rn.tags,
                    allow_local_deployment: rn.allow_local_deployment,
                    local_deployment,
                    privilege_escalation_command: rn
                        .privilege_escalation_command
                        .unwrap_or_else(default_privilege_escalation_command),
                    drv_path: rn.drv_path,
                    out_path: rn.out_path,
                });
            }
            Ok(out)
        }

        FleetSource::Flake(flake_ref) => {
            vm.allow_impure = impure;
            let flake_val = eval_flake(vm, flake_ref, jix_syntax::Span::default(), 0)
                .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
            let flake_val = vm
                .force(flake_val)
                .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
            let Some(flake_aid) = flake_val.as_attrset() else {
                return Err(format!(
                    "flake '{flake_ref}' did not evaluate to an attrset"
                ));
            };

            let mut candidates: Vec<(String, SystemKind, jix_value::Value)> = Vec::new();
            for (section, kind) in [
                ("nixosConfigurations", SystemKind::NixOs),
                ("darwinConfigurations", SystemKind::Darwin),
            ] {
                let sym = vm.interner.intern(section);
                let Some(sec_val) = vm.heap.attrset_get(flake_aid, sym) else {
                    continue;
                };
                let Ok(sec_val) = vm.force(sec_val) else {
                    continue;
                };
                let Some(sec_aid) = sec_val.as_attrset() else {
                    continue;
                };
                let pairs: Vec<(String, jix_value::Value)> = vm
                    .heap
                    .attrset_keys(sec_aid)
                    .iter()
                    .zip(vm.heap.attrset_values(sec_aid).iter())
                    .map(|(&k, &v)| (vm.interner.resolve(k).to_owned(), v))
                    .collect();
                for (name, val) in pairs {
                    if !selector.has_tag_terms() && !selector.matches_name_only(&name) {
                        continue;
                    }
                    candidates.push((name, kind, val));
                }
            }

            if candidates.is_empty() {
                return Err(format!(
                    "no nixosConfigurations or darwinConfigurations matched in '{flake_ref}'"
                ));
            }

            // Optional top-level `flake.fleet = { defaults = { ... }; <host> = { ... }; };`
            // When `flake.fleet.<host>` exists, metadata resolves strictly from
            // `[flake.fleet.<host>, flake.fleet.defaults]` without ever forcing the host's
            // NixOS/Darwin system config for `--on @tag` filtering or `jix fleet exec`.
            let fleet_val = attr_get_forced(vm, flake_val, "fleet");
            let fleet_defaults = fleet_val.and_then(|f| attr_get_forced(vm, f, "defaults"));
            let local_hostname = detect_hostname();
            let local_is_darwin = cfg!(target_os = "macos");

            let mut out = Vec::new();
            for (name, kind, cfg_val) in candidates {
                let fleet_node = if name == "defaults" {
                    None
                } else {
                    fleet_val.and_then(|f| attr_get_forced(vm, f, &name))
                };

                let (cfg_forced, mut config_val, sources) = if fleet_node.is_some() {
                    (None, None, [fleet_node, fleet_defaults])
                } else {
                    let forced = vm
                        .force(cfg_val)
                        .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
                    let cfg = attr_get_forced(vm, forced, "config");
                    let dep = cfg.and_then(|c| attr_get_forced(vm, c, "deployment"));
                    (Some(forced), cfg, [dep, fleet_defaults])
                };

                let tags = first_string_list(vm, &sources, "tags").unwrap_or_default();
                if selector.has_tag_terms() && !selector.matches(&name, &tags) {
                    continue;
                }

                let (mut target_host, explicit_null_target) = match first_target_host(vm, &sources)
                {
                    TargetHostLookup::Found(h) => (h, false),
                    TargetHostLookup::ExplicitNull => (String::new(), true),
                    TargetHostLookup::Missing => (name.clone(), false),
                };
                let mut target_user =
                    first_string(vm, &sources, "targetUser").unwrap_or_else(|| "root".to_owned());
                let mut target_port = first_port(vm, &sources, "targetPort");
                let explicit_build_on_target = first_bool(vm, &sources, "buildOnTarget");
                let allow_local_deployment =
                    first_bool(vm, &sources, "allowLocalDeployment").unwrap_or(false);
                let privilege_escalation_command =
                    first_string_list(vm, &sources, "privilegeEscalationCommand")
                        .unwrap_or_else(default_privilege_escalation_command);

                let mut host_mapped = false;
                if let Some(mapped) = parsed_maps.get(&name) {
                    host_mapped = true;
                    if let Some((u, h)) = mapped.ssh_dest.split_once('@') {
                        target_user = u.to_owned();
                        target_host = h.to_owned();
                    } else {
                        target_host = mapped.ssh_dest.clone();
                    }
                    target_port = mapped.port;
                }

                let local_deployment = !host_mapped
                    && should_deploy_locally(
                        allow_local_deployment,
                        kind,
                        local_is_darwin,
                        explicit_null_target,
                        &name,
                        &target_host,
                        &local_hostname,
                    );
                let build_on_target = if local_deployment {
                    false
                } else {
                    explicit_build_on_target
                        .unwrap_or_else(|| default_build_on_target_for_kind(kind))
                };

                let (drv_path, out_path) = if eval_toplevel {
                    let forced = match cfg_forced {
                        Some(f) => f,
                        None => {
                            let f = vm
                                .force(cfg_val)
                                .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
                            config_val = attr_get_forced(vm, f, "config");
                            f
                        }
                    };
                    let top = match kind {
                        SystemKind::NixOs => config_val
                            .and_then(|c| attr_get_forced(vm, c, "system"))
                            .and_then(|s| attr_get_forced(vm, s, "build"))
                            .and_then(|b| attr_get_forced(vm, b, "toplevel")),
                        SystemKind::Darwin => attr_get_forced(vm, forced, "system").or_else(|| {
                            config_val
                                .and_then(|c| attr_get_forced(vm, c, "system"))
                                .and_then(|s| attr_get_forced(vm, s, "build"))
                                .and_then(|b| attr_get_forced(vm, b, "toplevel"))
                        }),
                    }
                    .ok_or_else(|| {
                        format!("host '{name}' is missing `config.system.build.toplevel`")
                    })?;
                    let drv = attr_get_string(vm, top, "drvPath")
                        .ok_or_else(|| format!("host '{name}' toplevel has no `drvPath`"))?;
                    let outp = attr_get_string(vm, top, "outPath")
                        .ok_or_else(|| format!("host '{name}' toplevel has no `outPath`"))?;
                    (Some(drv), Some(outp))
                } else {
                    (None, None)
                };

                out.push(FleetNode {
                    name,
                    kind,
                    target_host,
                    target_user,
                    target_port,
                    build_on_target,
                    tags,
                    allow_local_deployment,
                    local_deployment,
                    privilege_escalation_command,
                    drv_path,
                    out_path,
                });
            }

            if out.is_empty() {
                return Err("no flake hosts matched the `--on` selector".to_owned());
            }
            out.sort_by(|a, b| a.name.cmp(&b.name));
            Ok(out)
        }
    }
}

enum TargetHostLookup {
    Found(String),
    ExplicitNull,
    Missing,
}

fn first_target_host(vm: &mut Vm, sources: &[Option<jix_value::Value>]) -> TargetHostLookup {
    for &src in sources.iter().flatten() {
        let Some(child) = attr_get_forced(vm, src, "targetHost") else {
            continue;
        };
        if child.is_null() {
            return TargetHostLookup::ExplicitNull;
        }
        if let Some((sid, _)) = vm.heap.get_string(child, &vm.interner) {
            return TargetHostLookup::Found(vm.interner.resolve(sid).to_owned());
        }
    }
    TargetHostLookup::Missing
}

fn first_string(vm: &mut Vm, sources: &[Option<jix_value::Value>], key: &str) -> Option<String> {
    sources
        .iter()
        .flatten()
        .find_map(|&src| attr_get_string(vm, src, key))
}

fn first_port(vm: &mut Vm, sources: &[Option<jix_value::Value>], key: &str) -> Option<u16> {
    sources.iter().flatten().find_map(|&src| {
        attr_get_forced(vm, src, key)
            .and_then(|v| v.as_inline_int())
            .and_then(|i| u16::try_from(i).ok())
    })
}

fn first_bool(vm: &mut Vm, sources: &[Option<jix_value::Value>], key: &str) -> Option<bool> {
    sources
        .iter()
        .flatten()
        .find_map(|&src| attr_get_forced(vm, src, key).and_then(|v| v.as_bool()))
}

fn first_string_list(
    vm: &mut Vm,
    sources: &[Option<jix_value::Value>],
    key: &str,
) -> Option<Vec<String>> {
    sources.iter().flatten().find_map(|&src| {
        attr_get_forced(vm, src, key)
            .filter(|v| v.as_list().is_some())
            .map(|v| extract_string_list(vm, v))
    })
}

fn attr_get_forced(vm: &mut Vm, val: jix_value::Value, key: &str) -> Option<jix_value::Value> {
    let aid = val.as_attrset()?;
    let sym = vm.interner.intern(key);
    let child = vm.heap.attrset_get(aid, sym)?;
    vm.force(child).ok()
}

fn attr_get_string(vm: &mut Vm, val: jix_value::Value, key: &str) -> Option<String> {
    let child = attr_get_forced(vm, val, key)?;
    let (sid, _) = vm.heap.get_string(child, &vm.interner)?;
    Some(vm.interner.resolve(sid).to_owned())
}

fn extract_string_list(vm: &mut Vm, val: jix_value::Value) -> Vec<String> {
    let Some(lid) = val.as_list() else {
        return Vec::new();
    };
    let items: Vec<jix_value::Value> = vm.heap.list(lid).to_vec();
    items
        .into_iter()
        .filter_map(|v| {
            let f = vm.force(v).ok()?;
            let (sid, _) = vm.heap.get_string(f, &vm.interner)?;
            Some(vm.interner.resolve(sid).to_owned())
        })
        .collect()
}

// ============================================================================
// Remote Probe & Closure Diff Helpers
// ============================================================================

#[derive(Clone, Debug, Serialize)]
pub struct HostStatusProbe {
    pub node: FleetNode,
    pub reachable: bool,
    pub current_system: Option<String>,
    pub booted_system: Option<String>,
    pub reboot_needed: bool,
    pub uptime: Option<String>,
    pub store_free: Option<String>,
    pub diff: Option<ClosureDiffReport>,
    pub note: Option<String>,
}

impl HostStatusProbe {
    pub fn has_drift(&self) -> bool {
        if let Some(ref d) = self.diff {
            d.has_version_changes() || d.rebuilt_same_version > 0
        } else if let (Some(cur), Some(target)) = (&self.current_system, &self.node.out_path) {
            cur != target
        } else {
            false
        }
    }
}

fn ssh_cmd_base(node: &FleetNode) -> Command {
    let mut cmd = Command::new("ssh");
    // BatchMode=yes prevents interactive `/dev/tty` prompts while honoring `~/.ssh/config`.
    cmd.args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]);
    if let Some(p) = node.target_port {
        cmd.args(["-p", &p.to_string()]);
    }
    cmd.arg(node.ssh_dest());
    cmd
}

fn ssh_host_key_hint(stderr: &str, dest: &str, port: Option<u16>) -> Option<String> {
    if stderr.contains("Host key verification failed") {
        let cmd = match port {
            Some(p) => format!("ssh -p {p} {dest}"),
            None => format!("ssh {dest}"),
        };
        Some(format!(
            "hint: verify host key with '{cmd}' once or configure StrictHostKeyChecking in ~/.ssh/config"
        ))
    } else {
        None
    }
}

fn parse_remote_closure_line(line: &str) -> Option<crate::closure_diff::ClosureEntry> {
    let mut parts = line.split_whitespace();
    let store_path = parts.next()?;
    if !store_path.starts_with("/nix/store/") {
        return None;
    }
    let nar_size = parts
        .next()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    Some(crate::closure_diff::ClosureEntry {
        store_path: store_path.to_owned(),
        nar_size,
    })
}

fn probe_local_host_status(
    node: &FleetNode,
    local_target_closure: Option<Vec<crate::closure_diff::ClosureEntry>>,
    cfg: &JixConfig,
) -> HostStatusProbe {
    let canon = |p: &str| {
        std::fs::canonicalize(p)
            .ok()
            .map(|c| c.to_string_lossy().into_owned())
    };
    let cur = canon(DEFAULT_SYSTEM_PATH);
    let boot = canon("/run/booted-system");
    let bootk = canon("/run/booted-system/kernel");
    let curk = canon("/run/current-system/kernel");
    let reboot_needed = match (&bootk, &curk) {
        (Some(bk), Some(ck)) => bk != ck,
        _ => false,
    };
    let uptime = Command::new("sh")
        .args([
            "-c",
            "uptime -p 2>/dev/null || uptime | sed 's/.*up //; s/,.*//'",
        ])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .filter(|s| !s.is_empty());
    let store_free = Command::new("sh")
        .args([
            "-c",
            "df -h /nix/store 2>/dev/null | awk 'NR==2{print $4 \" free (\" $5 \" used)\"}'",
        ])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .filter(|s| !s.is_empty());

    let target_out = node.out_path.as_deref();
    let (diff, note) = if let Some(ref cur_sys) = cur {
        if let Some(tgt_nodes) = local_target_closure {
            let to_label = target_out.unwrap_or(node.name.as_str());
            match query_runtime_closure(cur_sys, None, cfg) {
                Ok((_resolved, old_nodes)) => {
                    let rep = compute_closure_diff(cur_sys, to_label, &old_nodes, &tgt_nodes);
                    (Some(rep), None)
                }
                Err(e) => (None, Some(format!("local closure query failed: {e}"))),
            }
        } else if cur.as_deref() != target_out && target_out.is_some() {
            (
                None,
                Some("not built yet — run 'jix fleet build' for exact runtime diff".to_owned()),
            )
        } else {
            (None, None)
        }
    } else {
        (None, Some("no /run/current-system found".to_owned()))
    };

    HostStatusProbe {
        node: node.clone(),
        reachable: true,
        current_system: cur,
        booted_system: boot,
        reboot_needed,
        uptime,
        store_free,
        diff,
        note,
    }
}

/// Probe a host's live system paths, reboot-needed status, uptime, store free space,
/// and live runtime closure (plus the target runtime closure on the host if already built there)
/// in a SINGLE SSH round-trip, then compute its exact `nvd`-style `ClosureDiffReport`!
fn probe_host_status(
    node: &FleetNode,
    local_target_closure: Option<Vec<crate::closure_diff::ClosureEntry>>,
    cfg: &JixConfig,
) -> HostStatusProbe {
    if node.local_deployment {
        return probe_local_host_status(node, local_target_closure, cfg);
    }
    if node.target_host.is_empty() {
        return HostStatusProbe {
            node: node.clone(),
            reachable: false,
            current_system: None,
            booted_system: None,
            reboot_needed: false,
            uptime: None,
            store_free: None,
            diff: None,
            note: Some("local-only (targetHost = null)".to_owned()),
        };
    }

    let target_out = node
        .out_path
        .as_deref()
        .filter(|p| p.starts_with("/nix/store/") && !p.contains('\''));
    let want_cur_closure = target_out.is_some() || local_target_closure.is_some();
    let want_remote_target_closure = local_target_closure.is_none() && target_out.is_some();

    // Single lightweight SSH round-trip to collect system, booted, uptime, store free space,
    // the full `/run/current-system` runtime closure + NAR sizes, AND (for `buildOnTarget` hosts)
    // the target `outPath` runtime closure if already realized on that host.
    let mut probe_script = concat!(
        "PATH=\"$PATH:/run/current-system/sw/bin:/nix/var/nix/profiles/default/bin\"; ",
        "cur=\"$(readlink -f /run/current-system 2>/dev/null || true)\"; ",
        "printf 'CUR=%s\\n' \"$cur\"; ",
        "printf 'BOOT=%s\\n' \"$(readlink -f /run/booted-system 2>/dev/null || true)\"; ",
        "printf 'BOOTK=%s\\n' \"$(readlink -f /run/booted-system/kernel 2>/dev/null || true)\"; ",
        "printf 'CURK=%s\\n' \"$(readlink -f /run/current-system/kernel 2>/dev/null || true)\"; ",
        "printf 'UP=%s\\n' \"$(uptime -p 2>/dev/null || uptime | sed 's/.*up //; s/,.*//')\"; ",
        "printf 'DF=%s\\n' \"$(df -h /nix/store 2>/dev/null | awk 'NR==2{print $4 \" free (\" $5 \" used)\"}')\""
    )
    .to_owned();
    if want_cur_closure {
        probe_script.push_str(
            "; if [ -n \"$cur\" ]; then printf 'CLOSURE_START\\n'; \
             nix --extra-experimental-features nix-command path-info -r -s \"$cur\" 2>/dev/null \
             || nix-store -qR \"$cur\" 2>/dev/null || true; \
             printf 'CLOSURE_END\\n'; fi",
        );
    }
    if want_remote_target_closure && let Some(tgt) = target_out {
        let _ = write!(
            probe_script,
            "; if [ \"$cur\" != '{tgt}' ] && [ -e '{tgt}' ]; then printf 'TARGET_CLOSURE_START\\n'; \
             nix --extra-experimental-features nix-command path-info -r -s '{tgt}' 2>/dev/null \
             || nix-store -qR '{tgt}' 2>/dev/null || true; \
             printf 'TARGET_CLOSURE_END\\n'; fi"
        );
    }

    let out = match ssh_cmd_base(node).arg(&probe_script).output() {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).into_owned(),
        Ok(o) => {
            let err = String::from_utf8_lossy(&o.stderr).trim().to_owned();
            let note = if err.is_empty() {
                format!("ssh exit {}", o.status.code().unwrap_or(1))
            } else if let Some(hint) = ssh_host_key_hint(&err, &node.ssh_dest(), node.target_port) {
                format!("{err}; {hint}")
            } else {
                err
            };
            return HostStatusProbe {
                node: node.clone(),
                reachable: false,
                current_system: None,
                booted_system: None,
                reboot_needed: false,
                uptime: None,
                store_free: None,
                diff: None,
                note: Some(note),
            };
        }
        Err(e) => {
            return HostStatusProbe {
                node: node.clone(),
                reachable: false,
                current_system: None,
                booted_system: None,
                reboot_needed: false,
                uptime: None,
                store_free: None,
                diff: None,
                note: Some(format!("ssh error: {e}")),
            };
        }
    };

    let mut cur = None;
    let mut boot = None;
    let mut bootk = None;
    let mut curk = None;
    let mut uptime = None;
    let mut store_free = None;
    let mut inline_closure: Vec<crate::closure_diff::ClosureEntry> = Vec::new();
    let mut remote_target_closure: Vec<crate::closure_diff::ClosureEntry> = Vec::new();
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        Header,
        CurClosure,
        TargetClosure,
    }
    let mut section = Section::Header;
    for line in out.lines() {
        match line {
            "CLOSURE_START" => {
                section = Section::CurClosure;
                continue;
            }
            "CLOSURE_END" => {
                section = Section::Header;
                continue;
            }
            "TARGET_CLOSURE_START" => {
                section = Section::TargetClosure;
                continue;
            }
            "TARGET_CLOSURE_END" => {
                section = Section::Header;
                continue;
            }
            _ => {}
        }
        match section {
            Section::CurClosure => {
                if let Some(entry) = parse_remote_closure_line(line) {
                    inline_closure.push(entry);
                }
                continue;
            }
            Section::TargetClosure => {
                if let Some(entry) = parse_remote_closure_line(line) {
                    remote_target_closure.push(entry);
                }
                continue;
            }
            Section::Header => {}
        }
        if let Some(v) = line.strip_prefix("CUR=")
            && !v.is_empty()
        {
            cur = Some(v.to_owned());
        } else if let Some(v) = line.strip_prefix("BOOT=")
            && !v.is_empty()
        {
            boot = Some(v.to_owned());
        } else if let Some(v) = line.strip_prefix("BOOTK=")
            && !v.is_empty()
        {
            bootk = Some(v.to_owned());
        } else if let Some(v) = line.strip_prefix("CURK=")
            && !v.is_empty()
        {
            curk = Some(v.to_owned());
        } else if let Some(v) = line.strip_prefix("UP=")
            && !v.is_empty()
        {
            uptime = Some(v.trim().to_owned());
        } else if let Some(v) = line.strip_prefix("DF=")
            && !v.is_empty()
        {
            store_free = Some(v.trim().to_owned());
        }
    }

    let reboot_needed = match (&bootk, &curk) {
        (Some(bk), Some(ck)) => bk != ck,
        _ => false,
    };

    // Resolve the target's exact RUNTIME closure (never diff build-time `.drv` DAGs against a
    // live runtime closure, which would falsely show thousands of `.tar.gz`/`-go-modules`/`-vendor`
    // build inputs as added runtime packages!):
    //   1. If the host is already running `target_out`, reuse `inline_closure` (0 extra queries).
    //   2. Else prefer local realized runtime closure (for `buildOnTarget = false` hosts).
    //   3. Else prefer remote realized runtime closure collected in this probe (for `buildOnTarget = true`).
    let resolved_target_closure: Option<Vec<crate::closure_diff::ClosureEntry>> =
        if cur.is_some() && cur.as_deref() == target_out && !inline_closure.is_empty() {
            Some(inline_closure.clone())
        } else if local_target_closure.is_some() {
            local_target_closure
        } else if !remote_target_closure.is_empty() {
            Some(remote_target_closure)
        } else {
            None
        };

    // Prefer the inline closure collected in the single probe SSH round-trip; fall back to
    // pipelined `ssh-ng://` `query_closure` only if the remote shell didn't return any entries.
    let (diff, note) = if let (Some(cur_sys), Some(tgt_nodes)) = (&cur, resolved_target_closure) {
        let to_label = node.out_path.as_deref().unwrap_or(node.name.as_str());
        if !inline_closure.is_empty() {
            let rep = compute_closure_diff(cur_sys, to_label, &inline_closure, &tgt_nodes);
            (Some(rep), None)
        } else {
            let store_uri = node.ssh_ng_uri();
            match query_runtime_closure(cur_sys, Some(&store_uri), cfg) {
                Ok((_resolved, old_nodes)) => {
                    let rep = compute_closure_diff(cur_sys, to_label, &old_nodes, &tgt_nodes);
                    (Some(rep), None)
                }
                Err(e) => (None, Some(format!("ssh-ng closure query failed: {e}"))),
            }
        }
    } else if cur.is_none() {
        (None, Some("no /run/current-system found".to_owned()))
    } else if cur.as_deref() != target_out && target_out.is_some() {
        (
            None,
            Some("not built yet — run 'jix fleet build' for exact runtime diff".to_owned()),
        )
    } else {
        (None, None)
    };

    HostStatusProbe {
        node: node.clone(),
        reachable: true,
        current_system: cur,
        booted_system: boot,
        reboot_needed,
        uptime,
        store_free,
        diff,
        note,
    }
}

fn probe_all_hosts(
    vm: &Vm,
    nodes: &[FleetNode],
    store_override: Option<&str>,
) -> Vec<HostStatusProbe> {
    // Only use exact realized runtime closures from the local store here; for `buildOnTarget = true`
    // hosts, `probe_host_status` fetches the realized target runtime closure directly from the
    // remote host in the same single SSH probe round-trip.
    let prepared: Vec<(&FleetNode, Option<Vec<crate::closure_diff::ClosureEntry>>)> = nodes
        .iter()
        .map(|n| {
            let closure = n.out_path.as_deref().and_then(|out_p| {
                query_runtime_closure(out_p, store_override, &vm.config)
                    .ok()
                    .map(|(_, entries)| entries)
            });
            (n, closure)
        })
        .collect();

    let cfg = vm.config.clone();
    prepared
        .into_par_iter()
        .map(|(node, closure)| probe_host_status(node, closure, &cfg))
        .collect()
}

// ============================================================================
// Formatting Helpers (Terraform-style Plan & Status Table)
// ============================================================================

pub fn format_fleet_plan_matrix(
    probes: &[HostStatusProbe],
    action: RebuildAction,
    use_color: bool,
) -> String {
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
        "{bold}jix fleet plan{reset} ({} host(s), action: {cyan}{}{reset})",
        probes.len(),
        action.as_str()
    );
    let _ = writeln!(
        out,
        "{bold}{:<16} {:<24} {:<10} {:>4} {:>4} {:>4} {:>4} {:>11}  STATUS{reset}",
        "HOST", "TARGET", "BUILD", "UPG", "DWN", "ADD", "REM", "SIZE DELTA"
    );
    let _ = writeln!(out, "{dim}{}{reset}", "-".repeat(98));

    let mut changed_hosts = 0usize;
    let mut unchanged_hosts = 0usize;
    let mut unreachable_hosts = 0usize;

    for p in probes {
        let mode = if p.node.build_on_target {
            "remote"
        } else {
            "local"
        };
        if !p.reachable {
            unreachable_hosts += 1;
            let note = p.note.as_deref().unwrap_or("unreachable");
            let _ = writeln!(
                out,
                "{:<16} {:<24} {:<10} {:>4} {:>4} {:>4} {:>4} {:>11}  {red}unreachable ({}){reset}",
                truncate_chars(&p.node.name, 16),
                truncate_chars(&p.node.display_target(), 24),
                mode,
                "-",
                "-",
                "-",
                "-",
                "-",
                truncate_chars(note, 28)
            );
            continue;
        }
        if let Some(ref d) = p.diff {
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
            let (col, status) = if d.has_version_changes() || d.rebuilt_same_version > 0 {
                changed_hosts += 1;
                (
                    yellow,
                    if d.has_version_changes() {
                        "~ update".to_owned()
                    } else {
                        format!("~ {} rebuilt", d.rebuilt_same_version)
                    },
                )
            } else {
                unchanged_hosts += 1;
                (green, "✓ up-to-date".to_owned())
            };
            let reboot = if p.reboot_needed {
                format!(" {red}[REBOOT]{reset}")
            } else {
                String::new()
            };
            let _ = writeln!(
                out,
                "{:<16} {:<24} {:<10} {green}{:>4}{reset} {yellow}{:>4}{reset} {cyan}{:>4}{reset} {red}{:>4}{reset} {:>11}  {col}{status}{reset}{reboot}",
                truncate_chars(&p.node.name, 16),
                truncate_chars(&p.node.display_target(), 24),
                mode,
                upg,
                dwn,
                add,
                rem,
                delta,
            );
        } else {
            let same = p.current_system.is_some() && p.current_system == p.node.out_path;
            if same {
                unchanged_hosts += 1;
            } else {
                changed_hosts += 1;
            }
            let status = if same {
                format!("{green}✓ up-to-date{reset}")
            } else {
                format!(
                    "{yellow}~ update{reset} {dim}({}){reset}",
                    truncate_chars(p.note.as_deref().unwrap_or("diff unavailable"), 24)
                )
            };
            let _ = writeln!(
                out,
                "{:<16} {:<24} {:<10} {:>4} {:>4} {:>4} {:>4} {:>11}  {status}",
                truncate_chars(&p.node.name, 16),
                truncate_chars(&p.node.display_target(), 24),
                mode,
                "-",
                "-",
                "-",
                "-",
                "-",
            );
        }
    }

    let _ = writeln!(
        out,
        "\n{bold}Plan:{reset} {yellow}{changed_hosts} to update{reset}, {green}{unchanged_hosts} up-to-date{reset}{}",
        if unreachable_hosts > 0 {
            format!(", {red}{unreachable_hosts} unreachable{reset}")
        } else {
            String::new()
        }
    );
    out
}

// ============================================================================
// Colmena-Style Live Streaming Multi-Host Progress Renderer (`FleetProgress`)
// ============================================================================

const SPINNER_FRAMES: &[char] = &['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];

#[derive(Clone, Debug)]
struct ActiveFleetJob {
    id: u64,
    host: String,
    started: Instant,
    message: String,
}

struct FleetProgressInner {
    started: Instant,
    label_width: usize,
    is_tty: bool,
    term_cols: usize,
    last_size_check: Instant,
    succeeded: usize,
    failed: usize,
    active: Vec<ActiveFleetJob>,
    last_drawn_lines: usize,
    tick: usize,
}

/// Strip ANSI CSI/OSC escape sequences and collapse control characters / newlines into single
/// spaces so no streamed status or log message can ever inject an unexpected line break or
/// corrupt cursor row tracking.
fn sanitize_status_line(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    let mut last_was_space = true;
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    let _ = chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    let _ = chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' || (c == '\x1b' && chars.peek() == Some(&'\\')) {
                            if c == '\x1b' {
                                let _ = chars.next();
                            }
                            break;
                        }
                    }
                }
                _ => {}
            }
            continue;
        }
        if ch.is_control() || ch.is_whitespace() {
            if !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
        } else {
            out.push(ch);
            last_was_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Conservative terminal cell width for a single scalar value so active rows never wrap past the
/// right margin (which would desynchronize `\x1b[NA` cursor movement).
fn char_display_width(ch: char) -> usize {
    if ch.is_ascii() {
        return usize::from(!ch.is_control());
    }
    let cp = ch as u32;
    // Braille spinners, middle dot, arrows, check/cross, ellipsis, box drawing, Latin-1/Extended
    if matches!(
        cp,
        0x00A0..=0x024F
            | 0x2000..=0x206F
            | 0x2190..=0x21FF
            | 0x2500..=0x257F
            | 0x2713..=0x2718
            | 0x2800..=0x28FF
    ) {
        1
    } else {
        // Conservatively treat symbols/emoji/CJK as 2 cells so lines never wrap unexpectedly.
        2
    }
}

fn truncate_display_width(s: &str, max_cols: usize) -> String {
    if max_cols == 0 {
        return String::new();
    }
    let total_width: usize = s.chars().map(char_display_width).sum();
    if total_width <= max_cols {
        return s.to_owned();
    }
    let mut out = String::new();
    let mut used = 0usize;
    let limit = max_cols.saturating_sub(1);
    for ch in s.chars() {
        let cw = char_display_width(ch);
        if used + cw > limit {
            break;
        }
        out.push(ch);
        used += cw;
    }
    out.push('…');
    out
}

/// Assemble a single atomic synchronized-output redraw payload so the terminal updates all
/// active rows in-place with zero flicker, zero blank-frame jiggle, and zero orphaned lines.
fn build_atomic_redraw(
    last_drawn_lines: usize,
    permanent_line: Option<&str>,
    active_lines: &[String],
) -> String {
    let mut buf = String::with_capacity(256 + active_lines.len() * 128);
    // Synchronized Output Begin (DEC private mode 2026; ignored cleanly by terminals without it).
    buf.push_str("\x1b[?2026h");
    if last_drawn_lines > 0 {
        let _ = write!(buf, "\r\x1b[{last_drawn_lines}A");
    } else {
        buf.push('\r');
    }
    if let Some(line) = permanent_line {
        let _ = write!(buf, "\x1b[2K{line}\r\n");
    }
    for l in active_lines {
        let _ = write!(buf, "\x1b[2K{l}\r\n");
    }
    // Clear only any trailing lines left over when the active block shrinks.
    buf.push_str("\x1b[J\x1b[?2026l");
    buf
}

/// Thread-safe, Colmena-style live multi-line progress dashboard for `jix fleet apply` and
/// `jix fleet build`:
///
/// - Top sticky summary line (`⠹ 75s 2 running, 5 succeeded`)
/// - Permanent `✓` / `✗` milestone lines printed cleanly above the active block as each
///   phase completes (`cy1-d1-k8s-06 ✓ 45s Built "/nix/store/..." on target node`)
/// - Live per-host spinning rows streaming real-time remote/local Nix build activity and
///   SSH activation / systemd lines
/// - Single atomic synchronized-output write per frame (zero flicker / zero line jiggle)
/// - Automatic clean non-TTY fallback for CI logs.
pub(crate) struct FleetProgress {
    inner: Arc<Mutex<FleetProgressInner>>,
    next_id: AtomicU64,
    stop_flag: Arc<AtomicBool>,
    ticker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl FleetProgress {
    pub(crate) fn new(host_names: &[&str]) -> Self {
        let is_tty = std::io::stderr().is_terminal();
        let (term_cols, _) = if is_tty {
            detect_term_size()
        } else {
            (100, 28)
        };
        let label_width = host_names
            .iter()
            .map(|h| h.chars().count())
            .max()
            .unwrap_or(5)
            .clamp(5, 24);
        let inner = Arc::new(Mutex::new(FleetProgressInner {
            started: Instant::now(),
            label_width,
            is_tty,
            term_cols,
            last_size_check: Instant::now(),
            succeeded: 0,
            failed: 0,
            active: Vec::new(),
            last_drawn_lines: 0,
            tick: 0,
        }));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let ticker = if is_tty {
            let inner_bg = Arc::clone(&inner);
            let stop_bg = Arc::clone(&stop_flag);
            Some(std::thread::spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    std::thread::sleep(Duration::from_millis(120));
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Ok(mut guard) = inner_bg.lock()
                        && !guard.active.is_empty()
                    {
                        guard.tick = guard.tick.wrapping_add(1);
                        Self::redraw_locked(&mut guard, None);
                    }
                }
            }))
        } else {
            None
        };
        Self {
            inner,
            next_id: AtomicU64::new(1),
            stop_flag,
            ticker: Mutex::new(ticker),
        }
    }

    pub(crate) fn info(&self, msg: &str) {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let line = if guard.is_tty {
            format!(" \x1b[32mINFO\x1b[0m {msg}")
        } else {
            format!(" INFO {msg}")
        };
        Self::redraw_locked(&mut guard, Some(&line));
    }

    pub(crate) fn start_job(&self, host: &str, msg: impl Into<String>) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let msg = sanitize_status_line(&msg.into());
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.is_tty {
            let w = guard.label_width;
            let _ = writeln!(io::stderr(), "{:>w$} … {msg}", truncate_chars(host, w));
        }
        guard.active.push(ActiveFleetJob {
            id,
            host: host.to_owned(),
            started: Instant::now(),
            message: msg,
        });
        if guard.is_tty {
            Self::redraw_locked(&mut guard, None);
        }
        id
    }

    pub(crate) fn update_job(&self, id: u64, msg: impl Into<String>) {
        let raw = msg.into();
        let cleaned = sanitize_status_line(&raw);
        if cleaned.is_empty() {
            return;
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let updated = {
            if let Some(job) = guard.active.iter_mut().find(|j| j.id == id) {
                if job.message == cleaned {
                    return;
                }
                job.message = cleaned.clone();
                Some((job.host.clone(), job.started.elapsed().as_secs()))
            } else {
                None
            }
        };
        if let Some((host, secs)) = updated {
            if guard.is_tty {
                Self::redraw_locked(&mut guard, None);
            } else {
                let w = guard.label_width;
                let _ = writeln!(
                    io::stderr(),
                    "{:>w$} · {:>2}s {cleaned}",
                    truncate_chars(&host, w),
                    secs
                );
            }
        }
    }

    pub(crate) fn finish_job(&self, id: u64, ok: bool, final_msg: impl Into<String>) {
        let final_msg = sanitize_status_line(&final_msg.into());
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let removed = guard
            .active
            .iter()
            .position(|j| j.id == id)
            .map(|pos| guard.active.remove(pos));
        if ok {
            guard.succeeded += 1;
        } else {
            guard.failed += 1;
        }
        let (host, secs) = removed
            .map(|j| (j.host, j.started.elapsed().as_secs()))
            .unwrap_or_else(|| ("(...)".to_owned(), 0));
        let w = guard.label_width;
        let line = if guard.is_tty {
            let (icon, col) = if ok {
                ("✓", "\x1b[32m")
            } else {
                ("✗", "\x1b[31m")
            };
            format!(
                "\x1b[1m{:>w$}\x1b[0m {col}{icon}\x1b[0m \x1b[2m{:>2}s\x1b[0m {final_msg}",
                truncate_chars(&host, w),
                secs
            )
        } else {
            let icon = if ok { "✓" } else { "✗" };
            format!(
                "{:>w$} {icon} {:>2}s {final_msg}",
                truncate_chars(&host, w),
                secs
            )
        };
        if guard.is_tty {
            Self::redraw_locked(&mut guard, Some(&line));
        } else {
            let _ = writeln!(io::stderr(), "{line}");
        }
    }

    pub(crate) fn finish_all(&self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Ok(mut handle_slot) = self.ticker.lock()
            && let Some(h) = handle_slot.take()
        {
            let _ = h.join();
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_tty && guard.last_drawn_lines > 0 {
            let buf = build_atomic_redraw(guard.last_drawn_lines, None, &[]);
            let mut stderr = io::stderr().lock();
            let _ = stderr.write_all(buf.as_bytes());
            let _ = stderr.flush();
            guard.last_drawn_lines = 0;
        }
    }

    fn format_active_block(state: &FleetProgressInner, cols: usize) -> Vec<String> {
        if state.active.is_empty() {
            return Vec::new();
        }
        let w = state.label_width;
        let max_line = cols.saturating_sub(1).max(32);
        let spin = SPINNER_FRAMES[state.tick % SPINNER_FRAMES.len()];
        let total_secs = state.started.elapsed().as_secs();
        let total_secs_str = format!("{total_secs:>2}s");
        let mut lines = Vec::with_capacity(state.active.len() + 1);

        let header_plain = if state.failed > 0 {
            format!(
                "{:>w$} {spin} {total_secs_str} {} running, {} succeeded, {} failed",
                "",
                state.active.len(),
                state.succeeded,
                state.failed
            )
        } else {
            format!(
                "{:>w$} {spin} {total_secs_str} {} running, {} succeeded",
                "",
                state.active.len(),
                state.succeeded
            )
        };
        if header_plain.chars().map(char_display_width).sum::<usize>() <= max_line {
            let failed_part = if state.failed > 0 {
                format!(", \x1b[31m{} failed\x1b[0m", state.failed)
            } else {
                String::new()
            };
            lines.push(format!(
                "{:>w$} \x1b[36m{spin}\x1b[0m \x1b[1m{total_secs_str}\x1b[0m {} running, \x1b[32m{} succeeded\x1b[0m{failed_part}",
                "",
                state.active.len(),
                state.succeeded
            ));
        } else {
            lines.push(truncate_display_width(&header_plain, max_line));
        }

        for job in &state.active {
            let j_spin = SPINNER_FRAMES[(state.tick + job.id as usize) % SPINNER_FRAMES.len()];
            let secs = job.started.elapsed().as_secs();
            let secs_str = format!("{secs:>2}s");
            // Exact prefix cells: `<host:w> <spin:1> <secs_str> `
            let prefix_cols = w + 1 + 1 + 1 + secs_str.len() + 1;
            let msg_budget = max_line.saturating_sub(prefix_cols).max(12);
            let clean_msg = truncate_display_width(&job.message, msg_budget);
            lines.push(format!(
                "\x1b[1m{:>w$}\x1b[0m \x1b[33m{j_spin}\x1b[0m \x1b[2m{secs_str}\x1b[0m {clean_msg}",
                truncate_chars(&job.host, w),
            ));
        }
        lines
    }

    fn redraw_locked(state: &mut FleetProgressInner, permanent_line: Option<&str>) {
        if !state.is_tty {
            if let Some(line) = permanent_line {
                let mut stderr = io::stderr().lock();
                let _ = writeln!(stderr, "{line}");
                let _ = stderr.flush();
            }
            return;
        }
        // Refresh terminal width periodically (at most every 2s) instead of forking `stty` 8x/sec.
        if state.last_size_check.elapsed() >= Duration::from_secs(2) {
            let (cols, _) = detect_term_size();
            state.term_cols = cols;
            state.last_size_check = Instant::now();
        }
        let block = Self::format_active_block(state, state.term_cols);
        let buf = build_atomic_redraw(state.last_drawn_lines, permanent_line, &block);
        let mut stderr = io::stderr().lock();
        let _ = stderr.write_all(buf.as_bytes());
        let _ = stderr.flush();
        state.last_drawn_lines = block.len();
    }
}

impl Drop for FleetProgress {
    fn drop(&mut self) {
        self.finish_all();
    }
}

/// Spawn a subprocess and stream every stdout & stderr line concurrently (zero pipe deadlocks)
/// to `on_line`, returning `(success, exit_code, last_lines)`.
///
/// For `ssh` invocations running concurrently under `FleetProgress`, enforces `BatchMode=yes` and
/// `ConnectTimeout=15` so OpenSSH never opens `/dev/tty` to prompt interactively and corrupt the
/// live multi-host spinner, while still honoring `~/.ssh/config` host-key policy.
fn run_streaming_command(
    prog: &str,
    args: &[String],
    mut on_line: impl FnMut(&str),
) -> Result<(bool, i32, Vec<String>), String> {
    let mut cmd = Command::new(prog);
    if prog == "ssh" {
        cmd.args(["-o", "BatchMode=yes", "-o", "ConnectTimeout=15"]);
    }
    let mut child = cmd
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to spawn '{prog}': {e}"))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let (tx, rx) = mpsc::channel::<String>();

    let mut tail: Vec<String> = Vec::new();
    std::thread::scope(|scope| {
        if let Some(out) = stdout {
            let tx_out = tx.clone();
            scope.spawn(move || {
                for line in BufReader::new(out).lines().map_while(Result::ok) {
                    let _ = tx_out.send(line);
                }
            });
        }
        if let Some(err) = stderr {
            let tx_err = tx.clone();
            scope.spawn(move || {
                for line in BufReader::new(err).lines().map_while(Result::ok) {
                    let _ = tx_err.send(line);
                }
            });
        }
        drop(tx);
        for line in rx {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                on_line(trimmed);
                if tail.len() >= 20 {
                    tail.remove(0);
                }
                tail.push(trimmed.to_owned());
            }
        }
    });

    let status = child
        .wait()
        .map_err(|e| format!("failed waiting on '{prog}': {e}"))?;
    Ok((status.success(), status.code().unwrap_or(1), tail))
}

// ============================================================================
// Subcommand Runners: eval, build, apply, exec, status
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn run_fleet_eval(
    common: &FleetCommonArgs,
    json: bool,
    store_override: Option<&str>,
    cli_options: &[String],
    cli_override_inputs: &[String],
    apply_overrides_fn: impl Fn(&mut Vm, Option<&str>, &[String], &[String]),
    apply_includes_fn: impl Fn(&mut Vm, Vec<String>),
    cache_db_path_fn: impl Fn(&JixConfig) -> PathBuf,
) -> ExitCode {
    let source = match FleetSource::resolve(common.file.as_deref(), common.flake.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let selector = NodeSelector::parse(common.on.as_deref());
    let t0 = Instant::now();
    let mut vm = Vm::new();
    apply_overrides_fn(&mut vm, store_override, cli_options, cli_override_inputs);
    if common.no_forward_caches {
        vm.config.forward_substituters = false;
    }
    apply_includes_fn(&mut vm, common.include.clone());
    let cache = EvalCache::open(&cache_db_path_fn(&vm.config)).ok();
    if let Some(ref c) = cache {
        vm.attach_l15_cache(c);
    }

    let nodes = match evaluate_fleet(
        &mut vm,
        &source,
        &selector,
        &common.host_maps,
        true,
        common.impure,
    ) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(ref c) = cache {
        vm.flush_l15_cache(c);
    }
    std::mem::forget(vm);

    if json {
        match serde_json::to_string_pretty(&nodes) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error serializing JSON: {e}");
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    let use_color = std::io::stdout().is_terminal();
    let (bold, dim, cyan, reset) = if use_color {
        ("\x1b[1m", "\x1b[2m", "\x1b[36m", "\x1b[0m")
    } else {
        ("", "", "", "")
    };
    println!(
        "{bold}jix fleet eval{reset} ({}) — {} node(s) in {:.2}s\n",
        source.display_label(),
        nodes.len(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "{dim}  {:<16} {:<24} {:<10} {:<16} DRV{reset}",
        "HOST", "TARGET", "BUILD", "TAGS"
    );
    println!("{dim}  {}{reset}", "-".repeat(104));
    for n in &nodes {
        let mode = if n.build_on_target { "remote" } else { "local" };
        let tags = if n.tags.is_empty() {
            "-".to_owned()
        } else {
            n.tags.join(",")
        };
        println!(
            "  {cyan}{:<16}{reset} {:<24} {:<10} {:<16} {}",
            truncate_chars(&n.name, 16),
            truncate_chars(&n.display_target(), 24),
            mode,
            truncate_chars(&tags, 16),
            n.drv_path.as_deref().unwrap_or("-")
        );
    }
    ExitCode::SUCCESS
}

#[allow(clippy::too_many_arguments)]
pub fn run_fleet_build(
    common: &FleetCommonArgs,
    dry_run: bool,
    force_local_build: bool,
    force_build_on_target: bool,
    store_override: Option<&str>,
    cli_options: &[String],
    cli_override_inputs: &[String],
    apply_overrides_fn: impl Fn(&mut Vm, Option<&str>, &[String], &[String]),
    apply_includes_fn: impl Fn(&mut Vm, Vec<String>),
    cache_db_path_fn: impl Fn(&JixConfig) -> PathBuf,
) -> ExitCode {
    let source = match FleetSource::resolve(common.file.as_deref(), common.flake.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let selector = NodeSelector::parse(common.on.as_deref());
    let mut vm = Vm::new();
    apply_overrides_fn(&mut vm, store_override, cli_options, cli_override_inputs);
    if common.no_forward_caches {
        vm.config.forward_substituters = false;
    }
    apply_includes_fn(&mut vm, common.include.clone());
    let cache = EvalCache::open(&cache_db_path_fn(&vm.config)).ok();
    if let Some(ref c) = cache {
        vm.attach_l15_cache(c);
    }

    let mut nodes = match evaluate_fleet(
        &mut vm,
        &source,
        &selector,
        &common.host_maps,
        true,
        common.impure,
    ) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(ref c) = cache {
        vm.flush_l15_cache(c);
    }
    for n in &mut nodes {
        if force_local_build || n.local_deployment {
            n.build_on_target = false;
        } else if force_build_on_target {
            n.build_on_target = true;
        }
    }

    if dry_run {
        println!("jix fleet build --dry-run ({} host(s)):", nodes.len());
        for n in &nodes {
            println!(
                "  {} ({}) -> {} [{}]",
                n.name,
                n.display_target(),
                n.drv_path.as_deref().unwrap_or("-"),
                if n.build_on_target {
                    "build-on-target"
                } else {
                    "local"
                }
            );
        }
        std::mem::forget(vm);
        return ExitCode::SUCCESS;
    }

    let code = build_fleet_nodes(&vm, &nodes, store_override);
    std::mem::forget(vm);
    code
}

#[derive(Clone)]
struct PendingBuildSnapshot {
    cfg: JixConfig,
    pending_drvs: jix_arena::FxHashMap<String, jix_vm::PendingDrv>,
    pending_text_files: jix_arena::FxHashMap<String, jix_vm::PendingTextFile>,
    pending_store_paths: jix_arena::FxHashMap<String, jix_vm::PendingStorePath>,
    virtual_store_mounts: jix_arena::FxHashMap<String, jix_vm::VirtualStoreMount>,
}

impl PendingBuildSnapshot {
    fn from_vm(vm: &Vm) -> Self {
        Self {
            cfg: vm.config.clone(),
            pending_drvs: vm.pending_drvs.clone(),
            pending_text_files: vm.pending_text_files.clone(),
            pending_store_paths: vm.pending_store_paths.clone(),
            virtual_store_mounts: vm.virtual_store_mounts.clone(),
        }
    }

    fn to_thread_vm(&self) -> Vm {
        let mut v = Vm::new();
        v.config = self.cfg.clone();
        v.pending_drvs = self.pending_drvs.clone();
        v.pending_text_files = self.pending_text_files.clone();
        v.pending_store_paths = self.pending_store_paths.clone();
        v.virtual_store_mounts = self.virtual_store_mounts.clone();
        v
    }
}

fn build_fleet_nodes(vm: &Vm, nodes: &[FleetNode], store_override: Option<&str>) -> ExitCode {
    let host_names: Vec<&str> = nodes.iter().map(|n| n.name.as_str()).collect();
    let progress = FleetProgress::new(&host_names);

    let local_targets: Vec<(String, String, String)> = nodes
        .iter()
        .filter(|n| !n.build_on_target)
        .filter_map(|n| Some((n.drv_path.clone()?, "out".to_owned(), n.out_path.clone()?)))
        .collect();

    if !local_targets.is_empty() {
        let job = progress.start_job(
            "(...)",
            format!("Building {} host(s) locally...", local_targets.len()),
        );
        if let Err(e) =
            build_derivations_with_store_progress(vm, &local_targets, store_override, |status| {
                progress.update_job(job, status);
            })
        {
            progress.finish_job(job, false, format!("Local build failed: {e}"));
            progress.finish_all();
            return ExitCode::FAILURE;
        }
        progress.finish_job(
            job,
            true,
            format!("Built {} host(s) locally", local_targets.len()),
        );
    }

    let remote_nodes: Vec<&FleetNode> = nodes.iter().filter(|n| n.build_on_target).collect();
    if !remote_nodes.is_empty() {
        let snap = PendingBuildSnapshot::from_vm(vm);
        let results: Vec<bool> = remote_nodes
            .par_iter()
            .map(|n| {
                let (Some(drv), Some(out_p)) = (n.drv_path.as_deref(), n.out_path.as_deref())
                else {
                    return true;
                };
                let uri = match n.remote_target() {
                    Ok(rt) => rt.ssh_ng_uri,
                    Err(e) => {
                        let job = progress.start_job(&n.name, "checking target...");
                        progress.finish_job(job, false, e);
                        return false;
                    }
                };
                let cache_note = if snap.cfg.forward_substituters
                    && !snap.cfg.offline
                    && snap.cfg.has_custom_substituters()
                {
                    format!(
                        " (forwarding {} local cache(s))",
                        snap.cfg.effective_substituters().len()
                    )
                } else {
                    String::new()
                };
                let job =
                    progress.start_job(&n.name, format!("connecting to {uri}{cache_note}..."));
                let thread_vm = snap.to_thread_vm();
                let res = build_derivation_with_store_progress(
                    &thread_vm,
                    drv,
                    "out",
                    out_p,
                    Some(&uri),
                    |status| {
                        progress.update_job(job, status);
                    },
                );
                std::mem::forget(thread_vm);
                match res {
                    Ok(outcome) => {
                        let verb = if outcome.was_already_valid {
                            "Already built"
                        } else {
                            "Built"
                        };
                        progress.finish_job(
                            job,
                            true,
                            format!("{verb} \"{out_p}\" on target node"),
                        );
                        true
                    }
                    Err(e) => {
                        progress.finish_job(job, false, format!("Build failed: {e}"));
                        false
                    }
                }
            })
            .collect();
        if results.iter().any(|ok| !*ok) {
            progress.finish_all();
            return ExitCode::FAILURE;
        }
    }

    progress.finish_all();
    ExitCode::SUCCESS
}

#[derive(Clone, Debug)]
pub struct FleetApplyArgs {
    pub action: RebuildAction,
    pub auto_approve: bool,
    pub dry_run: bool,
    pub show_diff: bool,
    pub force_local_build: bool,
    pub force_build_on_target: bool,
    pub health_cmd: Option<String>,
    pub rollback_on_fail: bool,
    pub sudo: Option<bool>,
    pub no_sudo: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn run_fleet_apply(
    common: &FleetCommonArgs,
    apply: &FleetApplyArgs,
    store_override: Option<&str>,
    cli_options: &[String],
    cli_override_inputs: &[String],
    apply_overrides_fn: impl Fn(&mut Vm, Option<&str>, &[String], &[String]),
    apply_includes_fn: impl Fn(&mut Vm, Vec<String>),
    cache_db_path_fn: impl Fn(&JixConfig) -> PathBuf,
) -> ExitCode {
    let source = match FleetSource::resolve(common.file.as_deref(), common.flake.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let selector = NodeSelector::parse(common.on.as_deref());
    let mut vm = Vm::new();
    apply_overrides_fn(&mut vm, store_override, cli_options, cli_override_inputs);
    if common.no_forward_caches {
        vm.config.forward_substituters = false;
    }
    apply_includes_fn(&mut vm, common.include.clone());
    let cache = EvalCache::open(&cache_db_path_fn(&vm.config)).ok();
    if let Some(ref c) = cache {
        vm.attach_l15_cache(c);
    }

    let prep_progress = FleetProgress::new(&["(...)"]);
    prep_progress.info(&format!("Using configuration: {}", source.display_label()));
    prep_progress.info("Evaluating selected hosts...");
    let eval_t0 = Instant::now();
    let mut nodes = match evaluate_fleet(
        &mut vm,
        &source,
        &selector,
        &common.host_maps,
        true,
        common.impure,
    ) {
        Ok(n) => n,
        Err(e) => {
            prep_progress.finish_all();
            eprintln!("error: Evaluation failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(ref c) = cache {
        vm.flush_l15_cache(c);
    }
    for n in &mut nodes {
        if apply.force_local_build || n.local_deployment {
            n.build_on_target = false;
        } else if apply.force_build_on_target {
            n.build_on_target = true;
        }
    }
    let names_summary = nodes
        .iter()
        .map(|n| n.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    prep_progress.info(&format!(
        "Evaluated {names_summary} ({:.1}s)",
        eval_t0.elapsed().as_secs_f64()
    ));

    // When applying (not `--dry-run`), realize derivations BEFORE computing the confirmation
    // diff so every host (`buildOnTarget = true` or `false`) gets an exact runtime-vs-runtime
    // `nvd` closure diff without mutating any profile or running service!
    if !apply.dry_run {
        prep_progress.finish_all();
        let build_code = build_fleet_nodes(&vm, &nodes, store_override);
        if build_code != ExitCode::SUCCESS {
            std::mem::forget(vm);
            return build_code;
        }
        let probe_progress = FleetProgress::new(&["(...)"]);
        let probe_job = probe_progress.start_job(
            "(...)",
            format!("Querying live closures on {} host(s)...", nodes.len()),
        );
        let probes = probe_all_hosts(&vm, &nodes, store_override);
        probe_progress.finish_job(
            probe_job,
            true,
            format!("Probed live closures on {} host(s)", probes.len()),
        );
        probe_progress.finish_all();

        let use_color = std::io::stdout().is_terminal();
        println!();
        print!(
            "{}",
            format_fleet_plan_matrix(&probes, apply.action, use_color)
        );

        if apply.show_diff {
            print_detailed_diffs(&probes, use_color);
        }

        if !apply.auto_approve {
            if !std::io::stdin().is_terminal() {
                eprintln!(
                    "error: non-interactive stdin — pass `-y` / `--auto-approve` to apply without prompting"
                );
                std::mem::forget(vm);
                return ExitCode::FAILURE;
            }
            loop {
                print!(
                    "\nApply this plan to {} host(s) [action: {}]? [y/N/d(iff)]: ",
                    nodes.len(),
                    apply.action.as_str()
                );
                let _ = io::stdout().flush();
                let mut answer = String::new();
                if io::stdin().read_line(&mut answer).is_err() {
                    eprintln!("aborted.");
                    std::mem::forget(vm);
                    return ExitCode::FAILURE;
                }
                match answer.trim().to_ascii_lowercase().as_str() {
                    "y" | "yes" => break,
                    "d" | "diff" => {
                        print_detailed_diffs(&probes, use_color);
                    }
                    _ => {
                        println!("Apply cancelled — no hosts were modified.");
                        std::mem::forget(vm);
                        return ExitCode::SUCCESS;
                    }
                }
            }
        }

        println!();
        let code = execute_fleet_apply(&vm, &probes, apply, store_override, true);
        std::mem::forget(vm);
        return code;
    }

    let probe_job = prep_progress.start_job(
        "(...)",
        format!("Querying live closures on {} host(s)...", nodes.len()),
    );
    let probes = probe_all_hosts(&vm, &nodes, store_override);
    prep_progress.finish_job(
        probe_job,
        true,
        format!("Probed live closures on {} host(s)", probes.len()),
    );
    prep_progress.finish_all();

    let use_color = std::io::stdout().is_terminal();
    println!();
    print!(
        "{}",
        format_fleet_plan_matrix(&probes, apply.action, use_color)
    );

    if apply.show_diff {
        print_detailed_diffs(&probes, use_color);
    }

    std::mem::forget(vm);
    ExitCode::SUCCESS
}

fn print_detailed_diffs(probes: &[HostStatusProbe], use_color: bool) {
    let (bold, cyan, dim, reset) = if use_color {
        ("\x1b[1m", "\x1b[36m", "\x1b[2m", "\x1b[0m")
    } else {
        ("", "", "", "")
    };
    for p in probes {
        println!(
            "\n{bold}{cyan}=== {} ({}) ==={reset}",
            p.node.name,
            p.node.display_target()
        );
        if let Some(ref d) = p.diff {
            print!("{}", format_closure_diff(d, use_color));
        } else {
            println!(
                "  {dim}({}){reset}",
                p.note.as_deref().unwrap_or("diff unavailable")
            );
        }
    }
}

fn execute_fleet_apply(
    vm: &Vm,
    probes: &[HostStatusProbe],
    apply: &FleetApplyArgs,
    store_override: Option<&str>,
    already_built: bool,
) -> ExitCode {
    let host_names: Vec<&str> = probes.iter().map(|p| p.node.name.as_str()).collect();
    let progress = FleetProgress::new(&host_names);

    // 1. Batch-build any local-build hosts once so shared derivations build in parallel
    //    (skipped when `run_fleet_apply` already realized all targets before probing).
    if !already_built {
        let local_targets: Vec<(String, String, String)> = probes
            .iter()
            .filter(|p| !p.node.build_on_target)
            .filter_map(|p| {
                Some((
                    p.node.drv_path.clone()?,
                    "out".to_owned(),
                    p.node.out_path.clone()?,
                ))
            })
            .collect();
        if !local_targets.is_empty() {
            let job = progress.start_job(
                "(...)",
                format!("Building {} local host(s)...", local_targets.len()),
            );
            if let Err(e) = build_derivations_with_store_progress(
                vm,
                &local_targets,
                store_override,
                |status| {
                    progress.update_job(job, status);
                },
            ) {
                progress.finish_job(job, false, format!("Local build failed: {e}"));
                progress.finish_all();
                return ExitCode::FAILURE;
            }
            progress.finish_job(
                job,
                true,
                format!("Built {} host(s) locally", local_targets.len()),
            );
        }
    }

    // 2. Pipeline every host in parallel:
    //    - `buildOnTarget = true` hosts build remotely via ssh-ng:// (unless already built) AND activate
    //    - `buildOnTarget = false` hosts push their closure in parallel AND immediately stream activation
    let snap = PendingBuildSnapshot::from_vm(vm);
    let outcomes: Vec<HostDeployOutcome> = probes
        .par_iter()
        .map(|probe| {
            deploy_single_fleet_host(
                probe,
                apply,
                &snap,
                store_override,
                &progress,
                already_built,
            )
        })
        .collect();

    progress.finish_all();

    let mut all_ok = true;
    println!("\nFleet Apply Summary:");
    for o in &outcomes {
        if !o.succeeded {
            all_ok = false;
        }
        let icon = if o.succeeded { "✓" } else { "✗" };
        println!(
            "  {icon} {:<16} ({})  build/push: {}  activate: {}{}{}",
            o.host_name,
            o.target,
            o.pushed,
            o.activation,
            o.health_check
                .as_deref()
                .map(|h| format!("  health: {h}"))
                .unwrap_or_default(),
            o.rollback
                .as_deref()
                .map(|r| format!("  rollback: {r}"))
                .unwrap_or_default(),
        );
    }

    if all_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn deploy_single_fleet_host(
    probe: &HostStatusProbe,
    apply: &FleetApplyArgs,
    snap: &PendingBuildSnapshot,
    store_override: Option<&str>,
    progress: &FleetProgress,
    already_built: bool,
) -> HostDeployOutcome {
    let node = &probe.node;
    let target_str = node.display_target();
    let Some(ref out_path) = node.out_path else {
        return HostDeployOutcome {
            host_name: node.name.clone(),
            target: target_str,
            succeeded: false,
            pushed: "skipped".into(),
            activation: "missing outPath".into(),
            health_check: None,
            rollback: None,
        };
    };

    let remote = if node.local_deployment {
        None
    } else {
        match node.remote_target() {
            Ok(r) => Some(r),
            Err(e) => {
                return HostDeployOutcome {
                    host_name: node.name.clone(),
                    target: target_str,
                    succeeded: false,
                    pushed: "error".into(),
                    activation: e,
                    health_check: None,
                    rollback: None,
                };
            }
        }
    };

    // Phase 1: Local (no push), build on target (`ssh-ng://`), OR push locally-built closure
    let pushed = if node.local_deployment {
        "local".to_owned()
    } else if node.build_on_target {
        if already_built {
            "built on target".to_owned()
        } else {
            let drv_path = node.drv_path.as_deref().unwrap_or("");
            let uri = node.ssh_ng_uri();
            let cache_note = if snap.cfg.forward_substituters
                && !snap.cfg.offline
                && snap.cfg.has_custom_substituters()
            {
                format!(
                    " (forwarding {} local cache(s))",
                    snap.cfg.effective_substituters().len()
                )
            } else {
                String::new()
            };
            let build_job =
                progress.start_job(&node.name, format!("connecting to {uri}{cache_note}..."));
            let thread_vm = snap.to_thread_vm();
            let res = build_derivation_with_store_progress(
                &thread_vm,
                drv_path,
                "out",
                out_path,
                Some(&uri),
                |status| {
                    progress.update_job(build_job, status);
                },
            );
            std::mem::forget(thread_vm);
            match res {
                Ok(outcome) => {
                    let verb = if outcome.was_already_valid {
                        "Already built"
                    } else {
                        "Built"
                    };
                    progress.finish_job(
                        build_job,
                        true,
                        format!("{verb} \"{out_path}\" on target node"),
                    );
                    if outcome.was_already_valid {
                        "already built on target".to_owned()
                    } else {
                        "built on target".to_owned()
                    }
                }
                Err(e) => {
                    progress.finish_job(build_job, false, format!("Build failed: {e}"));
                    return HostDeployOutcome {
                        host_name: node.name.clone(),
                        target: target_str,
                        succeeded: false,
                        pushed: format!("build failed ({e})"),
                        activation: "skipped".into(),
                        health_check: None,
                        rollback: None,
                    };
                }
            }
        }
    } else {
        let dest_uri = node.ssh_ng_uri();
        let push_job = progress.start_job(&node.name, format!("Pushing closure to {dest_uri}..."));
        let thread_vm = snap.to_thread_vm();
        let drv_path = node.drv_path.as_deref().unwrap_or("");
        let res = push::run_push_runtime_closure_progress(
            &thread_vm,
            drv_path,
            out_path,
            &dest_uri,
            store_override,
            |status| {
                progress.update_job(push_job, status);
            },
        );
        std::mem::forget(thread_vm);
        match res {
            Ok(summary) => {
                progress.finish_job(push_job, true, format!("Pushed closure ({summary})"));
                summary
            }
            Err(e) => {
                progress.finish_job(push_job, false, format!("Push failed: {e}"));
                return HostDeployOutcome {
                    host_name: node.name.clone(),
                    target: target_str,
                    succeeded: false,
                    pushed: format!("failed ({e})"),
                    activation: "skipped".into(),
                    health_check: None,
                    rollback: None,
                };
            }
        }
    };

    // Phase 2: Streaming local or SSH activation (honoring `privilegeEscalationCommand`)
    let escalation = node.effective_escalation(apply.sudo, apply.no_sudo);
    let cmds = match remote.as_ref() {
        Some(rt) => build_remote_system_activation_commands_with_escalation(
            rt,
            out_path,
            apply.action,
            &escalation,
            node.kind,
        ),
        None => build_system_activation_commands_with_escalation(
            out_path,
            apply.action,
            &escalation,
            node.kind,
        ),
    };

    let act_job = progress.start_job(
        &node.name,
        format!("Activating ({})...", apply.action.as_str()),
    );
    let mut act_err: Option<String> = None;
    let mut mutated = false;
    for (idx, (prog, args)) in cmds.iter().enumerate() {
        let is_profile_step = apply.action.updates_profile() && idx == 0;
        match run_streaming_command(prog, args, |line| {
            progress.update_job(act_job, line);
        }) {
            Ok((true, _, _)) => {
                if apply.action.activates_system() {
                    mutated = true;
                }
            }
            Ok((false, code, tail)) => {
                if apply.action.activates_system() && !is_profile_step {
                    mutated = true;
                }
                let last = tail.last().cloned().unwrap_or_default();
                let joined = tail.join("\n");
                let mut msg = if last.is_empty() {
                    format!("exit {code}")
                } else {
                    format!("exit {code}: {last}")
                };
                if !node.local_deployment
                    && let Some(hint) =
                        ssh_host_key_hint(&joined, &node.ssh_dest(), node.target_port)
                {
                    msg.push_str("; ");
                    msg.push_str(&hint);
                }
                act_err = Some(msg);
                break;
            }
            Err(e) => {
                if apply.action.activates_system() && !is_profile_step {
                    mutated = true;
                }
                act_err = Some(e);
                break;
            }
        }
    }
    if let Some(ref err) = act_err {
        progress.finish_job(act_job, false, format!("Activation failed: {err}"));
    } else {
        progress.finish_job(
            act_job,
            true,
            format!("Activated \"{}\" ({})", node.name, apply.action.as_str()),
        );
    }

    // Phase 3: Optional streaming health check (skipped for non-activating actions)
    let mut health_res: Option<String> = None;
    let mut failed = act_err.is_some();
    if !failed
        && apply.action.activates_system()
        && let Some(ref hcmd) = apply.health_cmd
    {
        let h_job = progress.start_job(&node.name, format!("Health check: {hcmd}"));
        let (prog, args) = match remote.as_ref() {
            Some(rt) => build_health_check_command(rt, hcmd),
            None => ("sh".to_owned(), vec!["-c".to_owned(), hcmd.clone()]),
        };
        match run_streaming_command(&prog, &args, |line| {
            progress.update_job(h_job, line);
        }) {
            Ok((true, _, _)) => {
                progress.finish_job(h_job, true, "Health check passed");
                health_res = Some("ok".into());
            }
            Ok((false, code, _)) => {
                progress.finish_job(h_job, false, format!("Health check failed (exit {code})"));
                health_res = Some(format!("failed (exit {code})"));
                failed = true;
            }
            Err(e) => {
                progress.finish_job(h_job, false, format!("Health check failed: {e}"));
                health_res = Some(format!("failed ({e})"));
                failed = true;
            }
        }
    }

    // Phase 4: Action-aware automatic rollback on failure (only when target was actually mutated)
    let mut rollback_res: Option<String> = None;
    if failed
        && mutated
        && apply.rollback_on_fail
        && apply.action.activates_system()
        && let Some(ref prev) = probe.current_system
        && prev != DEFAULT_SYSTEM_PATH
    {
        let rb_cmds = match remote.as_ref() {
            Some(rt) => build_rollback_commands_for_action_with_escalation(
                rt,
                prev,
                node.kind,
                &escalation,
                apply.action,
            ),
            None => build_system_activation_commands_with_escalation(
                prev,
                apply.action,
                &escalation,
                node.kind,
            ),
        };
        if !rb_cmds.is_empty() {
            let rb_job = progress.start_job(&node.name, "Rolling back to previous generation...");
            let mut rb_ok = true;
            for (prog, args) in &rb_cmds {
                match run_streaming_command(prog, args, |line| {
                    progress.update_job(rb_job, line);
                }) {
                    Ok((true, _, _)) => {}
                    _ => {
                        rb_ok = false;
                        break;
                    }
                }
            }
            progress.finish_job(
                rb_job,
                rb_ok,
                if rb_ok {
                    "Rolled back to previous generation"
                } else {
                    "Rollback failed"
                },
            );
            rollback_res = Some(if rb_ok {
                "rolled back".into()
            } else {
                "rollback failed".into()
            });
        }
    }

    HostDeployOutcome {
        host_name: node.name.clone(),
        target: target_str,
        succeeded: !failed,
        pushed,
        activation: act_err.unwrap_or_else(|| "ok".into()),
        health_check: health_res,
        rollback: rollback_res,
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct FleetExecResult {
    pub host: String,
    pub target: String,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
}

#[allow(clippy::too_many_arguments)]
pub fn run_fleet_exec(
    common: &FleetCommonArgs,
    command: &[String],
    json: bool,
    store_override: Option<&str>,
    cli_options: &[String],
    cli_override_inputs: &[String],
    apply_overrides_fn: impl Fn(&mut Vm, Option<&str>, &[String], &[String]),
    apply_includes_fn: impl Fn(&mut Vm, Vec<String>),
    cache_db_path_fn: impl Fn(&JixConfig) -> PathBuf,
) -> ExitCode {
    if command.is_empty() {
        eprintln!("error: provide a command after `--` (e.g. `jix fleet exec -- uptime`)");
        return ExitCode::FAILURE;
    }
    let source = match FleetSource::resolve(common.file.as_deref(), common.flake.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let selector = NodeSelector::parse(common.on.as_deref());
    let mut vm = Vm::new();
    apply_overrides_fn(&mut vm, store_override, cli_options, cli_override_inputs);
    if common.no_forward_caches {
        vm.config.forward_substituters = false;
    }
    apply_includes_fn(&mut vm, common.include.clone());
    let cache = EvalCache::open(&cache_db_path_fn(&vm.config)).ok();
    if let Some(ref c) = cache {
        vm.attach_l15_cache(c);
    }

    // Metadata-only eval (`eval_toplevel = false`) so `jix fleet exec` is instant!
    let nodes = match evaluate_fleet(
        &mut vm,
        &source,
        &selector,
        &common.host_maps,
        false,
        common.impure,
    ) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(ref c) = cache {
        vm.flush_l15_cache(c);
    }
    std::mem::forget(vm);

    let remote_cmdline = command.join(" ");
    let results: Vec<FleetExecResult> = nodes
        .par_iter()
        .map(|node| {
            if !node.local_deployment && node.target_host.is_empty() {
                return FleetExecResult {
                    host: node.name.clone(),
                    target: node.display_target(),
                    exit_code: 1,
                    stdout: String::new(),
                    stderr: format!(
                        "host '{}' has targetHost = null (local-only); run on that host or pass --host-map\n",
                        node.name
                    ),
                };
            }
            let output = if node.local_deployment {
                Command::new("sh").args(["-c", &remote_cmdline]).output()
            } else {
                ssh_cmd_base(node).arg(&remote_cmdline).output()
            };
            match output {
                Ok(o) => FleetExecResult {
                    host: node.name.clone(),
                    target: node.display_target(),
                    exit_code: o.status.code().unwrap_or(1),
                    stdout: String::from_utf8_lossy(&o.stdout).into_owned(),
                    stderr: String::from_utf8_lossy(&o.stderr).into_owned(),
                },
                Err(e) => FleetExecResult {
                    host: node.name.clone(),
                    target: node.display_target(),
                    exit_code: 255,
                    stdout: String::new(),
                    stderr: format!(
                        "{} error: {e}\n",
                        if node.local_deployment { "local" } else { "ssh" }
                    ),
                },
            }
        })
        .collect();

    let all_ok = results.iter().all(|r| r.exit_code == 0);
    if json {
        if let Ok(s) = serde_json::to_string_pretty(&results) {
            println!("{s}");
        }
        return if all_ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::FAILURE
        };
    }

    let use_color = std::io::stdout().is_terminal();
    let palette = ["\x1b[36m", "\x1b[32m", "\x1b[33m", "\x1b[35m", "\x1b[34m"];
    let (red, reset) = if use_color {
        ("\x1b[31m", "\x1b[0m")
    } else {
        ("", "")
    };
    for (idx, r) in results.iter().enumerate() {
        let col = if use_color {
            palette[idx % palette.len()]
        } else {
            ""
        };
        let status_tag = if r.exit_code == 0 {
            String::new()
        } else {
            format!(" {red}(exit {}){reset}", r.exit_code)
        };
        if r.stdout.is_empty() && r.stderr.is_empty() {
            println!("{col}[{}]{reset}{status_tag}", r.host);
        } else {
            for line in r.stdout.lines() {
                println!("{col}[{}]{reset} {line}", r.host);
            }
            for line in r.stderr.lines() {
                eprintln!("{col}[{}]{reset} {red}{line}{reset}", r.host);
            }
            if r.exit_code != 0 {
                if let Some(hint) = ssh_host_key_hint(&r.stderr, &r.target, nodes[idx].target_port)
                {
                    eprintln!("{col}[{}]{reset} {red}{hint}{reset}", r.host);
                }
                eprintln!("{col}[{}]{reset}{status_tag}", r.host);
            }
        }
    }

    if all_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

// ============================================================================
// Fleet Status Table & Interactive `--tui` Dashboard
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FleetFilterMode {
    All,
    Drifted,
    RebootNeeded,
}

impl FleetFilterMode {
    fn label(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Drifted => "drifted",
            Self::RebootNeeded => "reboot-needed",
        }
    }
    fn next(self) -> Self {
        match self {
            Self::All => Self::Drifted,
            Self::Drifted => Self::RebootNeeded,
            Self::RebootNeeded => Self::All,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FleetTuiAction {
    Continue,
    Quit,
    ApplyHost(usize),
    Refresh,
}

pub struct FleetStatusTuiState {
    pub title: String,
    pub probes: Vec<HostStatusProbe>,
    pub filtered: Vec<usize>,
    pub cursor: usize,
    pub scroll: usize,
    pub filter: FleetFilterMode,
    pub search_mode: bool,
    pub search_query: String,
    pub show_full_diff: bool,
    pub status_msg: Option<String>,
}

impl FleetStatusTuiState {
    pub fn new(title: String, probes: Vec<HostStatusProbe>) -> Self {
        let mut s = Self {
            title,
            probes,
            filtered: Vec::new(),
            cursor: 0,
            scroll: 0,
            filter: FleetFilterMode::All,
            search_mode: false,
            search_query: String::new(),
            show_full_diff: false,
            status_msg: None,
        };
        s.rebuild_view();
        s
    }

    pub fn rebuild_view(&mut self) {
        let q = self.search_query.trim().to_ascii_lowercase();
        self.filtered = self
            .probes
            .iter()
            .enumerate()
            .filter(|(_, p)| {
                let f_ok = match self.filter {
                    FleetFilterMode::All => true,
                    FleetFilterMode::Drifted => p.has_drift(),
                    FleetFilterMode::RebootNeeded => p.reboot_needed,
                };
                if !f_ok {
                    return false;
                }
                if q.is_empty() {
                    return true;
                }
                p.node.name.to_ascii_lowercase().contains(&q)
                    || p.node.target_host.to_ascii_lowercase().contains(&q)
                    || p.node
                        .tags
                        .iter()
                        .any(|t| t.to_ascii_lowercase().contains(&q))
            })
            .map(|(i, _)| i)
            .collect();

        if self.filtered.is_empty() {
            self.cursor = 0;
            self.scroll = 0;
        } else if self.cursor >= self.filtered.len() {
            self.cursor = self.filtered.len() - 1;
        }
    }

    pub fn selected_idx(&self) -> Option<usize> {
        self.filtered.get(self.cursor).copied()
    }

    pub fn handle_event(
        &mut self,
        key: Key,
        raw_char: Option<char>,
        visible_rows: usize,
    ) -> FleetTuiAction {
        if self.search_mode {
            match key {
                Key::Enter => self.search_mode = false,
                Key::Quit => {
                    self.search_mode = false;
                    self.search_query.clear();
                    self.rebuild_view();
                }
                Key::Back => {
                    self.search_query.pop();
                    self.rebuild_view();
                }
                _ => {
                    if let Some(c) = raw_char
                        && !c.is_control()
                    {
                        self.search_query.push(c);
                        self.rebuild_view();
                    }
                }
            }
            return FleetTuiAction::Continue;
        }

        let len = self.filtered.len();
        let page = visible_rows.max(1);
        match (key, raw_char) {
            (Key::Quit, _) => {
                if self.show_full_diff {
                    self.show_full_diff = false;
                } else if !self.search_query.is_empty() {
                    self.search_query.clear();
                    self.rebuild_view();
                } else {
                    return FleetTuiAction::Quit;
                }
            }
            (Key::Up, _) => {
                self.cursor = self.cursor.saturating_sub(1);
                if self.cursor < self.scroll {
                    self.scroll = self.cursor;
                }
            }
            (Key::Down, _) => {
                if self.cursor + 1 < len {
                    self.cursor += 1;
                    if self.cursor >= self.scroll + page {
                        self.scroll = self.cursor + 1 - page;
                    }
                }
            }
            (Key::Home, _) => {
                self.cursor = 0;
                self.scroll = 0;
            }
            (Key::End, _) => {
                if len > 0 {
                    self.cursor = len - 1;
                    self.scroll = self.cursor.saturating_sub(page.saturating_sub(1));
                }
            }
            (Key::Filter, _) => {
                self.filter = self.filter.next();
                self.rebuild_view();
            }
            (Key::Search, _) => {
                self.search_mode = true;
            }
            (Key::Delete, _) | (Key::Enter, _) => {
                self.show_full_diff = !self.show_full_diff;
            }
            (Key::ReverseRefs, _) => {
                // `r` refreshes live host probes
                return FleetTuiAction::Refresh;
            }
            (_, Some('a')) | (_, Some('A')) => {
                if let Some(idx) = self.selected_idx() {
                    return FleetTuiAction::ApplyHost(idx);
                }
            }
            _ => {}
        }
        FleetTuiAction::Continue
    }

    pub fn render(&self, cols: usize, rows: usize) -> String {
        let mut out = String::with_capacity(4096);
        let drifted = self.probes.iter().filter(|p| p.has_drift()).count();
        let reboots = self.probes.iter().filter(|p| p.reboot_needed).count();
        let search_badge = if self.search_mode {
            format!("  \x1b[36m/{}_\x1b[0m", self.search_query)
        } else if !self.search_query.is_empty() {
            format!("  \x1b[36mfilter: {}\x1b[0m", self.search_query)
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "\x1b[1m\x1b[36mjix fleet status --tui\x1b[0m  |  {}  |  {} host(s) ({} drifted, {} reboot)  |  view: \x1b[33m{}\x1b[0m{search_badge}",
            truncate_chars(&self.title, 34),
            self.probes.len(),
            drifted,
            reboots,
            self.filter.label()
        );
        let _ = writeln!(out, "\x1b[2m{}\x1b[0m", "─".repeat(cols.min(140)));

        let body_rows = rows.saturating_sub(5).max(6);

        if self.show_full_diff
            && let Some(idx) = self.selected_idx()
            && let Some(p) = self.probes.get(idx)
        {
            let _ = writeln!(
                out,
                "\x1b[1m{} ({})\x1b[0m — package diff (press `d` or `Esc` to return)\n",
                p.node.name,
                p.node.display_target()
            );
            if let Some(ref d) = p.diff {
                let txt = format_closure_diff(d, true);
                for line in txt.lines().take(body_rows.saturating_sub(3)) {
                    let _ = writeln!(out, "{}", truncate_chars(line, cols.saturating_sub(1)));
                }
            } else {
                let _ = writeln!(
                    out,
                    "  \x1b[2m({})\x1b[0m",
                    p.note.as_deref().unwrap_or("diff unavailable")
                );
            }
        } else {
            let list_rows = (body_rows / 2).max(4);
            let detail_rows = body_rows.saturating_sub(list_rows + 1);
            let end = (self.scroll + list_rows).min(self.filtered.len());

            if self.filtered.is_empty() {
                let _ = writeln!(out, "  \x1b[2m(no matching hosts)\x1b[0m");
            } else {
                for pos in self.scroll..end {
                    let p = &self.probes[self.filtered[pos]];
                    let is_sel = pos == self.cursor;
                    let pre = if is_sel { "\x1b[7m> " } else { "  " };
                    let suf = if is_sel { "\x1b[0m" } else { "" };
                    let state = if !p.reachable {
                        "UNREACHABLE".to_owned()
                    } else if let Some(ref d) = p.diff {
                        if d.has_version_changes() {
                            format!(
                                "DRIFT (+{} -{} ~{} {})",
                                d.added.len(),
                                d.removed.len(),
                                d.changed.len(),
                                format_size_delta(d.size_delta_bytes)
                            )
                        } else if d.rebuilt_same_version > 0 {
                            format!("DRIFT ({} rebuilt)", d.rebuilt_same_version)
                        } else {
                            "UP-TO-DATE".to_owned()
                        }
                    } else if p.has_drift() {
                        "DRIFT".to_owned()
                    } else {
                        "UP-TO-DATE".to_owned()
                    };
                    let rb = if p.reboot_needed { " [REBOOT]" } else { "" };
                    let line = format!(
                        "{:<16} {:<24} {:<7} {}{}",
                        truncate_chars(&p.node.name, 16),
                        truncate_chars(&p.node.display_target(), 24),
                        if p.node.build_on_target {
                            "remote"
                        } else {
                            "local"
                        },
                        state,
                        rb
                    );
                    let _ = writeln!(
                        out,
                        "{pre}{}{suf}",
                        truncate_chars(&line, cols.saturating_sub(2))
                    );
                }
                for _ in (end - self.scroll)..list_rows {
                    let _ = writeln!(out);
                }
            }

            let _ = writeln!(out, "\x1b[2m{}\x1b[0m", "─".repeat(cols.min(140)));
            if let Some(idx) = self.selected_idx()
                && let Some(p) = self.probes.get(idx)
            {
                let mut lines = Vec::new();
                lines.push(format!(
                    "\x1b[1m{}\x1b[0m  target: {}  build: {}  tags: {}",
                    p.node.name,
                    p.node.display_target(),
                    if p.node.local_deployment {
                        "local"
                    } else if p.node.build_on_target {
                        "on-target"
                    } else {
                        "local+push"
                    },
                    if p.node.tags.is_empty() {
                        "-".to_owned()
                    } else {
                        p.node.tags.join(", ")
                    }
                ));
                if let Some(ref up) = p.uptime {
                    lines.push(format!(
                        "  \x1b[2muptime:\x1b[0m {up}   \x1b[2mstore:\x1b[0m {}",
                        p.store_free.as_deref().unwrap_or("-")
                    ));
                }
                if let Some(ref d) = p.diff {
                    for ch in d.changed.iter().take(4) {
                        lines.push(format!(
                            "  {} {} {} -> {}",
                            ch.kind.tag(),
                            ch.pname,
                            ch.old_versions.join(", "),
                            ch.new_versions.join(", ")
                        ));
                    }
                } else if let Some(ref n) = p.note {
                    lines.push(format!("  \x1b[33m{n}\x1b[0m"));
                }
                for l in lines.into_iter().take(detail_rows) {
                    let _ = writeln!(out, "{}", truncate_chars(&l, cols.saturating_sub(1)));
                }
            }
        }

        if let Some(ref msg) = self.status_msg {
            let _ = writeln!(
                out,
                "\x1b[33m{}\x1b[0m",
                truncate_chars(msg, cols.saturating_sub(2))
            );
        }
        let _ = write!(
            out,
            "\x1b[2mj/k:move  f:filter  /:search  d:full-diff  a:apply-host  r:refresh  q:quit\x1b[0m"
        );
        out
    }
}

#[allow(clippy::too_many_arguments)]
pub fn run_fleet_status(
    common: &FleetCommonArgs,
    tui: bool,
    json: bool,
    store_override: Option<&str>,
    cli_options: &[String],
    cli_override_inputs: &[String],
    apply_overrides_fn: impl Fn(&mut Vm, Option<&str>, &[String], &[String]),
    apply_includes_fn: impl Fn(&mut Vm, Vec<String>),
    cache_db_path_fn: impl Fn(&JixConfig) -> PathBuf,
) -> ExitCode {
    let source = match FleetSource::resolve(common.file.as_deref(), common.flake.as_deref()) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let selector = NodeSelector::parse(common.on.as_deref());
    let mut vm = Vm::new();
    apply_overrides_fn(&mut vm, store_override, cli_options, cli_override_inputs);
    if common.no_forward_caches {
        vm.config.forward_substituters = false;
    }
    apply_includes_fn(&mut vm, common.include.clone());
    let cache = EvalCache::open(&cache_db_path_fn(&vm.config)).ok();
    if let Some(ref c) = cache {
        vm.attach_l15_cache(c);
    }

    let nodes = match evaluate_fleet(
        &mut vm,
        &source,
        &selector,
        &common.host_maps,
        true,
        common.impure,
    ) {
        Ok(n) => n,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(ref c) = cache {
        vm.flush_l15_cache(c);
    }

    let probes = probe_all_hosts(&vm, &nodes, store_override);

    if json {
        if let Ok(s) = serde_json::to_string_pretty(&probes) {
            println!("{s}");
        }
        std::mem::forget(vm);
        return ExitCode::SUCCESS;
    }

    if tui && std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
        #[cfg(unix)]
        {
            let code = run_fleet_status_tui_loop(
                &vm,
                source.display_label(),
                &nodes,
                probes,
                store_override,
            );
            std::mem::forget(vm);
            return code;
        }
    }

    let use_color = std::io::stdout().is_terminal();
    print!(
        "{}",
        format_fleet_plan_matrix(&probes, RebuildAction::Switch, use_color)
    );
    std::mem::forget(vm);
    ExitCode::SUCCESS
}

#[cfg(unix)]
fn run_fleet_status_tui_loop(
    vm: &Vm,
    title: String,
    nodes: &[FleetNode],
    initial: Vec<HostStatusProbe>,
    store_override: Option<&str>,
) -> ExitCode {
    let mut state = FleetStatusTuiState::new(title, initial);

    loop {
        let raw = match raw_tty::RawTerminal::enter() {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error entering TUI: {e}");
                return ExitCode::FAILURE;
            }
        };
        let mut stdout = io::stdout();
        let _ = write!(stdout, "\x1b[?1049h\x1b[?25l");
        let _ = stdout.flush();

        let action = loop {
            let (cols, rows) = detect_term_size();
            let vis = (rows.saturating_sub(5) / 2).max(4);
            let frame = state.render(cols, rows);
            let _ = raw.draw(&frame);
            match raw.read_event() {
                Ok((k, ch)) => match state.handle_event(k, ch, vis) {
                    FleetTuiAction::Continue => {}
                    other => break other,
                },
                Err(_) => break FleetTuiAction::Quit,
            }
        };

        let _ = write!(stdout, "\x1b[?25h\x1b[?1049l");
        let _ = stdout.flush();
        drop(raw);

        match action {
            FleetTuiAction::Quit | FleetTuiAction::Continue => return ExitCode::SUCCESS,
            FleetTuiAction::Refresh => {
                eprintln!("Refreshing fleet status...");
                state.probes = probe_all_hosts(vm, nodes, store_override);
                state.status_msg = Some("Refreshed live host status".into());
                state.rebuild_view();
            }
            FleetTuiAction::ApplyHost(idx) => {
                if let Some(probe) = state.probes.get(idx).cloned() {
                    let apply_args = FleetApplyArgs {
                        action: RebuildAction::Switch,
                        auto_approve: false,
                        dry_run: false,
                        show_diff: false,
                        force_local_build: false,
                        force_build_on_target: false,
                        health_cmd: None,
                        rollback_on_fail: true,
                        sudo: None,
                        no_sudo: false,
                    };
                    print!(
                        "\nApply '{}' ({}) [action: switch]? [y/N]: ",
                        probe.node.name,
                        probe.node.display_target()
                    );
                    let _ = io::stdout().flush();
                    let mut ans = String::new();
                    if io::stdin().read_line(&mut ans).is_ok()
                        && matches!(ans.trim().to_ascii_lowercase().as_str(), "y" | "yes")
                    {
                        let code = execute_fleet_apply(
                            vm,
                            std::slice::from_ref(&probe),
                            &apply_args,
                            store_override,
                            false,
                        );
                        state.probes = probe_all_hosts(vm, nodes, store_override);
                        state.status_msg = Some(if code == ExitCode::SUCCESS {
                            format!("Applied '{}' successfully", probe.node.name)
                        } else {
                            format!("Apply failed for '{}'", probe.node.name)
                        });
                        state.rebuild_view();
                    } else {
                        state.status_msg =
                            Some(format!("Cancelled apply for '{}'", probe.node.name));
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_selector_handles_globs_tags_and_negations() {
        let s1 = NodeSelector::parse(Some("avalon,web-*,!web-3"));
        assert!(!s1.has_tag_terms());
        assert!(s1.matches_name_only("avalon"));
        assert!(s1.matches_name_only("web-1"));
        assert!(!s1.matches_name_only("web-3"));
        assert!(!s1.matches_name_only("estero"));

        let s2 = NodeSelector::parse(Some("@petro,!@staging"));
        assert!(s2.has_tag_terms());
        assert!(s2.matches("avalon", &["petro".into(), "home".into()]));
        assert!(!s2.matches("canary", &["petro".into(), "staging".into()]));
        assert!(!s2.matches("other", &["work".into()]));

        let all = NodeSelector::parse(None);
        assert!(all.is_empty());
        assert!(all.matches("anything", &[]));
    }

    #[test]
    fn fleet_status_tui_filters_and_toggles_diff() {
        let mk = |name: &str, reboot: bool, drift: bool| HostStatusProbe {
            node: FleetNode {
                name: name.into(),
                kind: SystemKind::NixOs,
                target_host: "100.64.0.1".into(),
                target_user: "jacobi".into(),
                target_port: None,
                build_on_target: true,
                tags: vec!["home".into()],
                allow_local_deployment: false,
                local_deployment: false,
                privilege_escalation_command: vec!["sudo".into()],
                drv_path: Some("/nix/store/aaaa-sys.drv".into()),
                out_path: Some("/nix/store/bbbb-sys".into()),
            },
            reachable: true,
            current_system: Some(if drift {
                "/nix/store/old-sys".into()
            } else {
                "/nix/store/bbbb-sys".into()
            }),
            booted_system: Some("/nix/store/old-sys".into()),
            reboot_needed: reboot,
            uptime: Some("up 4 days".into()),
            store_free: Some("120G free".into()),
            diff: None,
            note: None,
        };

        let mut st = FleetStatusTuiState::new(
            "petro/hive.nix".into(),
            vec![mk("avalon", false, true), mk("estero", true, false)],
        );
        assert_eq!(st.filtered.len(), 2);

        // Filter to drifted
        st.handle_event(Key::Filter, Some('f'), 10);
        assert_eq!(st.filter, FleetFilterMode::Drifted);
        assert_eq!(st.filtered, vec![0]);

        // Filter to reboot-needed
        st.handle_event(Key::Filter, Some('f'), 10);
        assert_eq!(st.filter, FleetFilterMode::RebootNeeded);
        assert_eq!(st.filtered, vec![1]);

        let frame = st.render(100, 24);
        assert!(frame.contains("estero"));
        assert!(frame.contains("[REBOOT]"));
    }

    #[test]
    fn fleet_progress_renders_colmena_style_active_block_and_streams_lines() {
        let inner = FleetProgressInner {
            started: Instant::now(),
            label_width: 13,
            is_tty: true,
            term_cols: 120,
            last_size_check: Instant::now(),
            succeeded: 3,
            failed: 0,
            active: vec![
                ActiveFleetJob {
                    id: 1,
                    host: "cy1-d1-k8s-06".into(),
                    started: Instant::now(),
                    message: "restarting the following units: dhcpcd.service, sshd.service".into(),
                },
                ActiveFleetJob {
                    id: 2,
                    host: "cy1-d1-k8s-05".into(),
                    started: Instant::now(),
                    message: "restarting systemd...".into(),
                },
            ],
            last_drawn_lines: 0,
            tick: 2,
        };
        let block = FleetProgress::format_active_block(&inner, 120);
        assert_eq!(block.len(), 3);
        assert!(block[0].contains("2 running"));
        assert!(block[0].contains("3 succeeded"));
        assert!(block[1].contains("cy1-d1-k8s-06"));
        assert!(block[1].contains("restarting the following units"));
        assert!(block[2].contains("cy1-d1-k8s-05"));
        assert!(block[2].contains("restarting systemd..."));

        // Narrow terminal clamping + ANSI/newline sanitization prevent cursor drift.
        assert_eq!(
            sanitize_status_line("\x1b[32mbuilding\x1b[0m\n  foo\r\tbar"),
            "building foo bar"
        );
        let narrow_block = FleetProgress::format_active_block(&inner, 50);
        for row in &narrow_block {
            let stripped = sanitize_status_line(row);
            let width: usize = stripped.chars().map(char_display_width).sum();
            assert!(
                width < 50,
                "active row must fit strictly inside terminal width to avoid wrapping: {stripped} ({width} cols)"
            );
        }

        // Atomic synchronized redraw moves cursor up cleanly, clears per-line, and closes sync mode.
        let payload = build_atomic_redraw(3, Some("avalon ✓ 12s Built"), &block);
        assert!(payload.starts_with("\x1b[?2026h\r\x1b[3A"));
        assert!(payload.contains("\x1b[2Kavalon ✓ 12s Built\r\n"));
        assert!(payload.ends_with("\x1b[J\x1b[?2026l"));

        // Verify streaming command captures both stdout and stderr without deadlocking
        let mut seen = Vec::new();
        let (ok, code, tail) = run_streaming_command(
            "sh",
            &[
                "-c".into(),
                "echo restarting systemd...; echo dhcpcd.service >&2".into(),
            ],
            |l| seen.push(l.to_owned()),
        )
        .unwrap();
        assert!(ok);
        assert_eq!(code, 0);
        assert_eq!(seen.len(), 2);
        assert!(tail.iter().any(|l| l.contains("restarting systemd")));
        assert!(tail.iter().any(|l| l.contains("dhcpcd.service")));

        // Host-key verification failures include a copy-pasteable ssh verification hint.
        assert_eq!(
            ssh_host_key_hint(
                "Permission denied (publickey).",
                "jacobi@100.125.216.33",
                None
            ),
            None
        );
        let hint = ssh_host_key_hint(
            "Host key verification failed.\n",
            "jacobi@100.125.216.33",
            None,
        )
        .unwrap();
        assert!(hint.contains("ssh jacobi@100.125.216.33"));
        assert!(hint.contains("~/.ssh/config"));
        let port_hint =
            ssh_host_key_hint("Host key verification failed.", "root@10.0.0.5", Some(2222))
                .unwrap();
        assert!(port_hint.contains("ssh -p 2222 root@10.0.0.5"));

        // Inline remote closure parser handles both `nix path-info -r -s` and `nix-store -qR`.
        let with_size = parse_remote_closure_line(
            "/nix/store/00000000000000000000000000000000-glibc-2.44-57   \t  35578240",
        )
        .unwrap();
        assert_eq!(
            with_size.store_path,
            "/nix/store/00000000000000000000000000000000-glibc-2.44-57"
        );
        assert_eq!(with_size.nar_size, 35_578_240);

        let bare =
            parse_remote_closure_line("/nix/store/00000000000000000000000000000000-glibc-2.44-57")
                .unwrap();
        assert_eq!(bare.nar_size, 0);
        assert!(parse_remote_closure_line("not a store path").is_none());
    }

    struct TempFlakeDir(PathBuf);

    impl Drop for TempFlakeDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_temp_flake(suffix: &str, flake_nix: &str) -> TempFlakeDir {
        let dir = std::env::temp_dir().join(format!("jix-fleet-{suffix}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("flake.nix"), flake_nix).unwrap();
        TempFlakeDir(dir)
    }

    #[test]
    fn flake_fleet_defaults_precedence_darwin_and_local_deployment() {
        let dir = write_temp_flake(
            "precedence",
            r#"{
  outputs = _: {
    nixosConfigurations.alpha = {
      config = {
        deployment = {
          targetUser = "ignored-when-in-fleet";
          targetPort = 9999;
        };
        system.build.toplevel = derivation {
          name = "alpha-sys";
          system = "x86_64-linux";
          builder = "/bin/sh";
        };
      };
    };
    nixosConfigurations.beta = {
      config = {
        deployment = {
          targetUser = "from-deployment";
          targetPort = 2222;
          privilegeEscalationCommand = [ "doas" "--" ];
        };
        system.build.toplevel = derivation {
          name = "beta-sys";
          system = "x86_64-linux";
          builder = "/bin/sh";
        };
      };
    };
    darwinConfigurations.styx = {
      system = derivation {
        name = "styx-sys";
        system = "aarch64-darwin";
        builder = "/bin/sh";
      };
    };
    darwinConfigurations.pluto = {
      system = derivation {
        name = "pluto-sys";
        system = "aarch64-darwin";
        builder = "/bin/sh";
      };
    };
    nixosConfigurations.defaults = {
      config = {
        deployment = {
          targetUser = "real-host";
          privilegeEscalationCommand = [];
        };
        system.build.toplevel = derivation {
          name = "defaults-sys";
          system = "x86_64-linux";
          builder = "/bin/sh";
        };
      };
    };
    fleet = {
      defaults = {
        targetUser = "jacobi";
        targetPort = 2200;
        tags = [ "base" ];
        privilegeEscalationCommand = [ "sudo" "-n" "--" ];
      };
      alpha = {
        targetHost = "10.0.0.10";
        buildOnTarget = false;
        tags = [ "linux" "server" ];
      };
      styx = {
        targetHost = "100.102.221.30";
        tags = [ "darwin" "server" ];
      };
      pluto = {
        targetHost = null;
        allowLocalDeployment = true;
        tags = [ "darwin" "laptop" ];
      };
    };
  };
}
"#,
        );

        let flake_ref = format!("path:{}", dir.0.display());
        let mut vm = Vm::new();
        let nodes = evaluate_fleet(
            &mut vm,
            &FleetSource::Flake(flake_ref),
            &NodeSelector::parse(None),
            &["beta=mapped@10.0.0.99:2223".to_owned()],
            true,
            false,
        )
        .unwrap();

        assert_eq!(nodes.len(), 5);

        // `alpha` is in `flake.fleet`: resolves purely from `fleet.alpha` + `fleet.defaults`
        // (never mixes `config.deployment`, keeping `exec` and `apply` identical).
        let alpha = nodes.iter().find(|n| n.name == "alpha").unwrap();
        assert_eq!(alpha.kind, SystemKind::NixOs);
        assert_eq!(alpha.target_host, "10.0.0.10");
        assert_eq!(alpha.target_user, "jacobi");
        assert_eq!(alpha.target_port, Some(2200));
        assert!(!alpha.build_on_target);
        assert!(!alpha.local_deployment);
        assert_eq!(alpha.tags, vec!["linux", "server"]);
        assert_eq!(alpha.privilege_escalation_command, vec!["sudo", "-n", "--"]);
        assert!(alpha.drv_path.is_some());

        // `beta` is NOT in `flake.fleet`: reads `config.deployment`, falls back to `fleet.defaults`,
        // and `--host-map` overrides host/user/port.
        let beta = nodes.iter().find(|n| n.name == "beta").unwrap();
        assert_eq!(beta.target_host, "10.0.0.99");
        assert_eq!(beta.target_user, "mapped");
        assert_eq!(beta.target_port, Some(2223));
        assert_eq!(beta.tags, vec!["base"]);
        assert_eq!(beta.privilege_escalation_command, vec!["doas", "--"]);

        // `styx`: Darwin remote host inherits `fleet.defaults` and auto-defaults cross-OS `buildOnTarget`.
        let styx = nodes.iter().find(|n| n.name == "styx").unwrap();
        assert_eq!(styx.kind, SystemKind::Darwin);
        assert_eq!(styx.target_host, "100.102.221.30");
        assert_eq!(styx.target_user, "jacobi");
        assert_eq!(styx.target_port, Some(2200));
        assert_eq!(
            styx.build_on_target,
            default_build_on_target_for_kind(SystemKind::Darwin)
        );
        assert!(!styx.local_deployment);
        assert_eq!(styx.tags, vec!["darwin", "server"]);

        // `pluto`: explicit `targetHost = null` + `allowLocalDeployment = true` deploys locally
        // on macOS, and stays safely `local-only` (refusing local activation) when evaluated on Linux.
        let pluto = nodes.iter().find(|n| n.name == "pluto").unwrap();
        assert_eq!(pluto.kind, SystemKind::Darwin);
        assert!(pluto.allow_local_deployment);
        if cfg!(target_os = "macos") {
            assert!(pluto.local_deployment);
            assert!(!pluto.build_on_target);
            assert_eq!(pluto.display_target(), "local");
        } else {
            assert!(!pluto.local_deployment);
            assert!(pluto.target_host.is_empty());
            assert_eq!(pluto.display_target(), "local-only");
            assert!(pluto.remote_target().is_err());
        }

        // `defaults`: literal host named `defaults` is not clobbered by `fleet.defaults`,
        // and explicit `privilegeEscalationCommand = []` disables escalation.
        let defaults_host = nodes.iter().find(|n| n.name == "defaults").unwrap();
        assert_eq!(defaults_host.target_host, "defaults");
        assert_eq!(defaults_host.target_user, "real-host");
        assert!(defaults_host.privilege_escalation_command.is_empty());
        assert!(defaults_host.effective_escalation(None, false).is_empty());
    }

    #[test]
    fn flake_fleet_lazy_tag_filter_and_exec_skip_system_configs() {
        let dir = write_temp_flake(
            "lazy",
            r#"{
  outputs = _: {
    nixosConfigurations.server = {
      config.system.build.toplevel = derivation {
        name = "server-sys";
        system = "x86_64-linux";
        builder = "/bin/sh";
      };
    };
    darwinConfigurations.ignored = builtins.throw "must not evaluate unselected or exec host";
    fleet = {
      defaults = {
        targetUser = "jacobi";
      };
      server = {
        targetHost = "10.0.0.1";
        tags = [ "server" ];
      };
      ignored = {
        targetHost = "10.0.0.2";
        tags = [ "darwin" ];
      };
    };
  };
}
"#,
        );

        let flake_ref = format!("path:{}", dir.0.display());
        let mut vm = Vm::new();

        // `@server` skips `ignored` lazily via `flake.fleet.ignored.tags` without triggering throw
        let tagged = evaluate_fleet(
            &mut vm,
            &FleetSource::Flake(flake_ref.clone()),
            &NodeSelector::parse(Some("@server")),
            &[],
            true,
            false,
        )
        .unwrap();
        assert_eq!(tagged.len(), 1);
        assert_eq!(tagged[0].name, "server");
        assert_eq!(tagged[0].target_user, "jacobi");

        // `eval_toplevel = false` (`jix fleet exec`) skips forcing `ignored` too
        let exec_nodes = evaluate_fleet(
            &mut vm,
            &FleetSource::Flake(flake_ref),
            &NodeSelector::parse(None),
            &[],
            false,
            false,
        )
        .unwrap();
        assert_eq!(exec_nodes.len(), 2);
        let ignored = exec_nodes.iter().find(|n| n.name == "ignored").unwrap();
        assert_eq!(ignored.target_host, "10.0.0.2");
        assert_eq!(ignored.target_user, "jacobi");
        assert_eq!(ignored.tags, vec!["darwin"]);
        assert!(ignored.drv_path.is_none());
    }

    #[test]
    fn local_deployment_and_escalation_helpers() {
        // Disallowed when allowLocalDeployment = false
        assert!(!should_deploy_locally(
            false,
            SystemKind::Darwin,
            true,
            true,
            "pluto",
            "localhost",
            "pluto"
        ));
        // Never activate Darwin locally on Linux, or NixOS locally on macOS
        assert!(!should_deploy_locally(
            true,
            SystemKind::Darwin,
            false,
            true,
            "pluto",
            "",
            "voyager"
        ));
        assert!(!should_deploy_locally(
            true,
            SystemKind::NixOs,
            true,
            true,
            "voyager",
            "",
            "pluto"
        ));
        // Allowed on matching OS with explicit null targetHost, localhost, or matching hostname/node name
        assert!(should_deploy_locally(
            true,
            SystemKind::Darwin,
            true,
            true,
            "pluto",
            "",
            "other-mac"
        ));
        assert!(should_deploy_locally(
            true,
            SystemKind::Darwin,
            true,
            false,
            "pluto",
            "localhost",
            "other-mac"
        ));
        assert!(should_deploy_locally(
            true,
            SystemKind::Darwin,
            true,
            false,
            "pluto",
            "pluto.local",
            "pluto"
        ));
        assert!(should_deploy_locally(
            true,
            SystemKind::Darwin,
            true,
            false,
            "pluto",
            "100.102.221.30",
            "pluto"
        ));
        assert!(!should_deploy_locally(
            true,
            SystemKind::Darwin,
            true,
            false,
            "styx",
            "100.102.221.30",
            "pluto"
        ));

        let mut node = FleetNode {
            name: "styx".into(),
            kind: SystemKind::Darwin,
            target_host: "100.102.221.30".into(),
            target_user: "jacobi".into(),
            target_port: None,
            build_on_target: true,
            tags: vec![],
            allow_local_deployment: false,
            local_deployment: false,
            privilege_escalation_command: vec!["sudo".into(), "-H".into(), "--".into()],
            drv_path: None,
            out_path: None,
        };
        assert_eq!(
            node.effective_escalation(None, false),
            vec!["sudo", "-H", "--"]
        );
        assert!(node.effective_escalation(None, true).is_empty());
        assert!(node.effective_escalation(Some(false), false).is_empty());

        node.target_user = "root".into();
        assert!(node.effective_escalation(None, false).is_empty());
        assert_eq!(
            node.effective_escalation(Some(true), false),
            vec!["sudo", "-H", "--"]
        );

        node.target_user = "jacobi".into();
        node.privilege_escalation_command.clear();
        assert!(node.effective_escalation(None, false).is_empty());
        assert_eq!(node.effective_escalation(Some(true), false), vec!["sudo"]);
    }
}
