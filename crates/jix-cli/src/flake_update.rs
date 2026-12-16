//! Native parallel `jix flake lock` & `jix flake update` (with `--dry-run`, `--native`, and `--why-changed`).
//!
//! Resolves `github`, `gitlab`, `sourcehut`, and `tarball` flake inputs concurrently using
//! `rayon` + `curl` HTTP requests:
//! 1. Queries latest commit SHA and `lastModified` timestamp from GitHub/GitLab APIs
//!    (honoring `GITHUB_TOKEN`, `GH_TOKEN`, `GITLAB_TOKEN`, and `access-tokens` from `nix.conf`).
//! 2. Downloads source tarballs in parallel, unpacks to a temp directory, computes canonical
//!    NAR SHA-256 SRI hashes via `jix_vm::nar`, and uploads to `/nix/store` via
//!    `NixDaemonClient::add_path_to_store` (skipping upload if already valid in `/nix/store`).
//! 3. Prints a crisp input diff table (`nixpkgs: e155c02 -> cb0825c (+2d newer)`) and writes
//!    `flake.lock` atomically.
//! 4. Falls back cleanly to `nix flake update` / `nix flake lock` for unsupported input schemes
//!    (`hg`, `svn`, `git` SSH, etc.) unless `--native` is explicitly requested.
//! 5. Supports `--why-changed` to snapshot and diff derivations before & after updating!

use std::collections::{BTreeMap, HashSet};
use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{SystemTime, UNIX_EPOCH};

use jix_syntax::{Ast, AttrSegment, Binding, Expr, ExprId, StringPart, parse};
use jix_value::Value;
use jix_vm::nar::{compute_nar_store_path, convert_hash, nar_sha256_hex_filtered};
use jix_vm::{
    Installable, JixConfig, NixDaemonClient, Vm, collect_drv_closure, detect_current_system,
    diff_derivations, eval_flake, eval_installable, extract_archive_to_dir, lookup_registry_target,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;

/// Options for `jix flake update` and `jix flake lock`.
#[derive(Clone, Debug, Default)]
pub struct FlakeUpdateOptions {
    pub inputs: Vec<String>,
    pub dry_run: bool,
    pub interactive: bool,
    pub native_only: bool,
    pub lock_only: bool,
    pub why_changed: bool,
    pub target_attr: Option<String>,
    pub store_override: Option<String>,
    pub cli_options: Vec<(String, String)>,
}

/// Complete Nix v7 `flake.lock` representation preserving all unknown fields deterministically.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FlakeLockFile {
    pub nodes: BTreeMap<String, LockNode>,
    pub root: String,
    pub version: u64,
}

impl Default for FlakeLockFile {
    fn default() -> Self {
        let mut nodes = BTreeMap::new();
        nodes.insert(
            "root".to_owned(),
            LockNode {
                flake: None,
                inputs: BTreeMap::new(),
                locked: None,
                original: None,
                extra: BTreeMap::new(),
            },
        );
        Self {
            nodes,
            root: "root".to_owned(),
            version: 7,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LockNode {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flake: Option<bool>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, LockInputRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub locked: Option<LockRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub original: Option<LockRef>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, JsonValue>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LockInputRef {
    NodeName(String),
    Follows(Vec<String>),
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockRef {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dir: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub host: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "lastModified", skip_serializing_if = "Option::is_none")]
    pub last_modified: Option<i64>,
    #[serde(rename = "narHash", skip_serializing_if = "Option::is_none")]
    pub nar_hash: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub owner: Option<String>,
    #[serde(rename = "ref", skip_serializing_if = "Option::is_none")]
    pub git_ref: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub repo: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rev: Option<String>,
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, JsonValue>,
}

/// Statically extracted input declaration from `flake.nix`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DeclaredInput {
    pub url: Option<String>,
    pub flake: Option<bool>,
    pub follows: Option<Vec<String>>,
    pub input_follows: BTreeMap<String, Vec<String>>,
}

/// Classification of a single input diff entry for terminal rendering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InputChangeStatus {
    Updated,
    Locked,
    UpToDate,
}

/// One row in the flake update/lock diff summary table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputDiffRow {
    pub name: String,
    pub kind: String,
    pub old_rev: Option<String>,
    pub new_rev: Option<String>,
    pub old_last_modified: Option<i64>,
    pub new_last_modified: Option<i64>,
    pub status: InputChangeStatus,
    pub uploaded_to_store: bool,
    pub summary: Option<String>,
}

/// Resolved commit metadata returned from a forge API or remote query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedCommit {
    pub rev: String,
    pub last_modified: i64,
    pub summary: Option<String>,
}

/// Main entry point for `jix flake update` and `jix flake lock`.
pub fn run_flake_update_with_opts(flake_dir: &Path, opts: &FlakeUpdateOptions) -> ExitCode {
    if !flake_dir.join("flake.nix").exists() {
        eprintln!("error: no 'flake.nix' found in '{}'", flake_dir.display());
        return ExitCode::FAILURE;
    }

    // 0. Interactive picker (`jix flake update -i`): fetch upstream revs/summaries first,
    // let the user select which inputs to bump, then proceed with only those inputs!
    let owned_opts;
    let opts = if opts.interactive && !opts.lock_only {
        match collect_native_preview_rows(flake_dir, opts) {
            Ok(rows) => match crate::tui_explore::run_flake_update_tui(&rows) {
                Ok(crate::tui_explore::FlakeUpdateTuiOutcome::FallbackNonTty)
                | Ok(crate::tui_explore::FlakeUpdateTuiOutcome::Quit) => {
                    return ExitCode::SUCCESS;
                }
                Ok(crate::tui_explore::FlakeUpdateTuiOutcome::Apply(selected)) => {
                    if selected.is_empty() {
                        println!("jix flake update: no inputs selected; flake.lock unchanged.");
                        return ExitCode::SUCCESS;
                    }
                    let mut next = opts.clone();
                    next.interactive = false;
                    next.inputs = selected;
                    owned_opts = next;
                    &owned_opts
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            },
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        opts
    };

    let why_changed = opts.why_changed && !opts.dry_run && !opts.lock_only;
    let flake_ref = flake_dir.to_string_lossy().into_owned();
    let sys = detect_current_system().to_owned();

    // 1. Optional BEFORE snapshot for `--why-changed`
    let before_snap = if why_changed {
        let mut vm_before = Vm::new();
        apply_opts(
            &mut vm_before,
            opts.store_override.as_deref(),
            &opts.cli_options,
        );
        let resolved_attr = match resolve_target_attr(
            &mut vm_before,
            &flake_ref,
            &sys,
            opts.target_attr.as_deref(),
        ) {
            Ok(a) => a,
            Err(msg) => {
                eprintln!("error: {msg}");
                return ExitCode::FAILURE;
            }
        };
        eprintln!("jix flake update: snapshotting '{resolved_attr}' before update...");
        let before_drv = match eval_attr_drv_path(&mut vm_before, &flake_ref, &resolved_attr) {
            Ok(d) => d,
            Err(msg) => {
                eprintln!("error evaluating '{resolved_attr}' before update: {msg}");
                return ExitCode::FAILURE;
            }
        };
        let before_pending = std::mem::take(&mut vm_before.pending_drvs);
        std::mem::forget(vm_before);
        Some((resolved_attr, before_drv, before_pending))
    } else {
        None
    };

    // 2. Run native parallel lock/update (or clean fallback to `nix` for unsupported schemes)
    let update_code = execute_native_or_fallback(flake_dir, opts);
    if update_code != ExitCode::SUCCESS {
        return update_code;
    }

    // 3. Optional AFTER snapshot & semantic derivation diff for `--why-changed`
    if let Some((resolved_attr, before_drv, before_pending)) = before_snap {
        eprintln!("jix flake update: re-evaluating '{resolved_attr}' after update...");
        let mut vm_after = Vm::new();
        apply_opts(
            &mut vm_after,
            opts.store_override.as_deref(),
            &opts.cli_options,
        );
        let after_drv = match eval_attr_drv_path(&mut vm_after, &flake_ref, &resolved_attr) {
            Ok(d) => d,
            Err(msg) => {
                eprintln!("error evaluating '{resolved_attr}' after update: {msg}");
                return ExitCode::FAILURE;
            }
        };

        for (k, v) in before_pending {
            vm_after.pending_drvs.entry(k).or_insert(v);
        }

        if before_drv == after_drv {
            println!(
                "\njix flake update --why-changed ({resolved_attr}): no rebuild needed! Derivation unchanged:\n  {after_drv}"
            );
            std::mem::forget(vm_after);
            return ExitCode::SUCCESS;
        }

        let before_set: HashSet<String> = collect_drv_closure(&vm_after, &before_drv)
            .into_iter()
            .map(|(drv, _, _)| drv)
            .collect();
        let after_set: HashSet<String> = collect_drv_closure(&vm_after, &after_drv)
            .into_iter()
            .map(|(drv, _, _)| drv)
            .collect();
        let new_or_changed = after_set.difference(&before_set).count();

        println!(
            "\njix flake update --why-changed ({resolved_attr}): {new_or_changed} derivation(s) in closure will rebuild:"
        );
        match diff_derivations(&vm_after, &before_drv, &after_drv, 8) {
            Ok(diff_text) => {
                print!("{diff_text}");
                std::mem::forget(vm_after);
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("error diffing derivations: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    ExitCode::SUCCESS
}

/// Backward-compatible convenience wrapper for callers passing single optional input.
#[allow(dead_code)]
pub fn run_flake_update(
    flake_dir: &Path,
    input: Option<&str>,
    why_changed: bool,
    target_attr: Option<&str>,
    store_override: Option<&str>,
    options: &[(String, String)],
) -> ExitCode {
    let opts = FlakeUpdateOptions {
        inputs: input.into_iter().map(str::to_owned).collect(),
        dry_run: false,
        interactive: false,
        native_only: false,
        lock_only: false,
        why_changed,
        target_attr: target_attr.map(str::to_owned),
        store_override: store_override.map(str::to_owned),
        cli_options: options.to_vec(),
    };
    run_flake_update_with_opts(flake_dir, &opts)
}

/// Resolve upstream commit metadata & summaries in parallel for `jix flake update -i`
/// without downloading tarballs or modifying `flake.lock`.
fn collect_native_preview_rows(
    flake_dir: &Path,
    opts: &FlakeUpdateOptions,
) -> Result<Vec<InputDiffRow>, String> {
    let lock_path = flake_dir.join("flake.lock");
    let flake_nix_src = std::fs::read_to_string(flake_dir.join("flake.nix"))
        .map_err(|e| format!("cannot read flake.nix: {e}"))?;
    let declared = parse_flake_nix_inputs(&flake_nix_src);
    let mut lock = if lock_path.exists() {
        let s = std::fs::read_to_string(&lock_path)
            .map_err(|e| format!("cannot read '{}': {e}", lock_path.display()))?;
        serde_json::from_str::<FlakeLockFile>(&s)
            .map_err(|e| format!("failed to parse '{}': {e}", lock_path.display()))?
    } else {
        FlakeLockFile::default()
    };

    let root_key = lock.root.clone();
    lock.nodes.entry(root_key.clone()).or_default();
    for (name, decl) in &declared {
        let already_in_root = lock
            .nodes
            .get(&root_key)
            .is_some_and(|r| r.inputs.contains_key(name));
        if already_in_root || decl.follows.is_some() {
            continue;
        }
        if let Some(ref url) = decl.url
            && let Ok(orig_ref) = parse_flake_input_url(url)
            && is_native_resolvable(&orig_ref, None)
        {
            let node_name = allocate_unique_node_name(&lock.nodes, name);
            lock.nodes.insert(
                node_name.clone(),
                LockNode {
                    flake: decl.flake,
                    inputs: BTreeMap::new(),
                    locked: None,
                    original: Some(orig_ref),
                    extra: BTreeMap::new(),
                },
            );
            if let Some(root_node) = lock.nodes.get_mut(&root_key) {
                root_node
                    .inputs
                    .insert(name.clone(), LockInputRef::NodeName(node_name));
            }
        }
    }

    let target_node_names: Vec<String> = if opts.inputs.is_empty() {
        // Preview only root's direct non-follows inputs (not transitive child lock nodes).
        collect_root_direct_nodes(&lock)
    } else {
        let mut selected = Vec::new();
        for req in &opts.inputs {
            if let Some(node_name) = resolve_requested_input_node(&lock, req)
                && !selected.contains(&node_name)
            {
                selected.push(node_name);
            }
        }
        selected
    };

    let work_items: Vec<(String, LockRef, Option<LockRef>, Option<bool>)> = target_node_names
        .iter()
        .filter_map(|k| {
            let node = lock.nodes.get(k)?;
            let orig = node.original.as_ref()?;
            if !is_native_resolvable(orig, node.locked.as_ref()) {
                return None;
            }
            Some((k.clone(), orig.clone(), node.locked.clone(), node.flake))
        })
        .collect();

    if work_items.is_empty() {
        return Ok(Vec::new());
    }

    let mut cfg = JixConfig::load();
    if let Some(ref s) = opts.store_override {
        cfg.store = Some(s.clone());
    }
    for (k, v) in &opts.cli_options {
        cfg.apply_option(k, v);
    }

    eprintln!(
        "jix flake update -i: checking {} input(s) upstream in parallel...",
        work_items.len()
    );

    let results: Vec<Result<ResolvedNativeInput, String>> = work_items
        .par_iter()
        .enumerate()
        .map(|(idx, (name, orig, old_locked, flake_flag))| {
            resolve_input_native(
                idx,
                name,
                orig,
                old_locked.as_ref(),
                *flake_flag != Some(false),
                true,
                opts.store_override.as_deref(),
                &cfg,
            )
        })
        .collect();

    let mut rows = Vec::with_capacity(results.len());
    for res in results {
        match res {
            Ok(resolved) => rows.push(resolved.row),
            Err(e) => eprintln!("warning: {e}"),
        }
    }
    rows.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(rows)
}

fn execute_native_or_fallback(flake_dir: &Path, opts: &FlakeUpdateOptions) -> ExitCode {
    let lock_path = flake_dir.join("flake.lock");
    let flake_nix_src = match std::fs::read_to_string(flake_dir.join("flake.nix")) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: cannot read flake.nix: {e}");
            return ExitCode::FAILURE;
        }
    };
    let declared = parse_flake_nix_inputs(&flake_nix_src);

    let mut lock = if lock_path.exists() {
        match std::fs::read_to_string(&lock_path)
            .map_err(|e| e.to_string())
            .and_then(|s| serde_json::from_str::<FlakeLockFile>(&s).map_err(|e| e.to_string()))
        {
            Ok(l) => l,
            Err(e) => {
                eprintln!("error: failed to parse '{}': {e}", lock_path.display());
                return ExitCode::FAILURE;
            }
        }
    } else {
        FlakeLockFile::default()
    };

    // Sync newly added, modified, follows-changed, and removed inputs from `flake.nix` into `flake.lock`.
    let sync = sync_declared_flake_nix_inputs(&mut lock, &declared);
    let newly_added_nodes = sync.changed_or_added_nodes;
    let mut unsupported_reasons = sync.unsupported_reasons;
    let root_key = lock.root.clone();
    let mut any_changed = sync.any_changed;
    let mut any_repointed = sync.repointed;

    // Select target nodes to resolve.
    let target_nodes: Vec<String> = if opts.lock_only {
        // `jix flake lock`: resolve ONLY unlocked inputs without bumping already-locked ones!
        lock.nodes
            .iter()
            .filter(|(k, node)| {
                k.as_str() != root_key.as_str()
                    && (node.locked.is_none() || newly_added_nodes.contains(k.as_str()))
                    && node.original.is_some()
            })
            .map(|(k, _)| k.clone())
            .collect()
    } else if opts.inputs.is_empty() {
        // Match `nix flake update`: resolve ONLY root's direct non-follows inputs upstream;
        // transitive child inputs follow their parent flake's own `flake.lock` instead of
        // being bumped to upstream HEAD!
        collect_root_direct_nodes(&lock)
            .into_iter()
            .filter(|k| lock.nodes.get(k).is_some_and(|n| n.original.is_some()))
            .collect()
    } else {
        let mut selected = Vec::new();
        for req in &opts.inputs {
            if let Some(mapped) = resolve_requested_input_node(&lock, req) {
                if !selected.contains(&mapped) {
                    selected.push(mapped);
                }
            } else {
                eprintln!(
                    "error: flake input '{req}' not found in '{}' or 'flake.nix'",
                    lock_path.display()
                );
                return ExitCode::FAILURE;
            }
        }
        selected
    };

    // Check whether any targeted node needs unsupported schemes (hg/svn/git SSH/etc.).
    for node_name in &target_nodes {
        if let Some(node) = lock.nodes.get(node_name)
            && let Some(ref orig) = node.original
            && !is_native_resolvable(orig, node.locked.as_ref())
        {
            unsupported_reasons.push(format!("{node_name} ({})", orig.kind));
        }
    }

    if !unsupported_reasons.is_empty() {
        if opts.native_only {
            eprintln!(
                "error: --native requested, but unsupported flake input type(s) found: {}",
                unsupported_reasons.join(", ")
            );
            return ExitCode::FAILURE;
        }
        eprintln!(
            "jix flake {}: input(s) [{}] require upstream Nix fetcher; falling back to `nix flake {}`...",
            if opts.lock_only { "lock" } else { "update" },
            unsupported_reasons.join(", "),
            if opts.lock_only { "lock" } else { "update" },
        );
        if opts.dry_run {
            eprintln!("(dry-run: skipping fallback `nix` write)");
            return ExitCode::SUCCESS;
        }
        return if opts.lock_only {
            invoke_nix_flake_lock(flake_dir)
        } else {
            invoke_nix_flake_update(flake_dir, &opts.inputs)
        };
    }

    if target_nodes.is_empty() {
        if any_repointed {
            prune_unreachable_lock_nodes(&mut lock);
        }
        if any_changed && !opts.dry_run {
            if let Err(e) = write_flake_lock_atomic(&lock_path, &lock) {
                eprintln!("error: failed to write '{}': {e}", lock_path.display());
                return ExitCode::FAILURE;
            }
            println!(
                "jix flake {}: synced flake.lock with flake.nix changes.",
                if opts.lock_only { "lock" } else { "update" }
            );
            return ExitCode::SUCCESS;
        }
        if opts.lock_only {
            println!("jix flake lock: all inputs are already locked.");
        } else {
            println!("jix flake update: no updatable inputs found.");
        }
        return ExitCode::SUCCESS;
    }

    let mut cfg = JixConfig::load();
    if let Some(ref s) = opts.store_override {
        cfg.store = Some(s.clone());
    }
    for (k, v) in &opts.cli_options {
        cfg.apply_option(k, v);
    }

    let verb = if opts.lock_only {
        "locking"
    } else {
        "updating"
    };
    eprintln!(
        "jix flake {}: {verb} {} input(s) in parallel...",
        if opts.lock_only { "lock" } else { "update" },
        target_nodes.len()
    );

    // Prepare immutable work items for rayon parallel resolution.
    let work_items: Vec<(String, LockRef, Option<LockRef>, Option<bool>)> = target_nodes
        .iter()
        .filter_map(|name| {
            let node = lock.nodes.get(name)?;
            let orig = node.original.clone()?;
            Some((name.clone(), orig, node.locked.clone(), node.flake))
        })
        .collect();

    let results: Vec<Result<ResolvedNativeInput, String>> = work_items
        .par_iter()
        .enumerate()
        .map(|(idx, (name, orig, old_locked, flake_flag))| {
            resolve_input_native(
                idx,
                name,
                orig,
                old_locked.as_ref(),
                *flake_flag != Some(false),
                opts.dry_run,
                opts.store_override.as_deref(),
                &cfg,
            )
        })
        .collect();

    let mut rows: Vec<InputDiffRow> = Vec::with_capacity(results.len());
    any_changed |= !newly_added_nodes.is_empty();
    let mut errors: Vec<String> = Vec::new();
    let mut updated_child_locks: Vec<(String, FlakeLockFile)> = Vec::new();

    for res in results {
        match res {
            Ok(resolved) => {
                let changed = resolved.row.status != InputChangeStatus::UpToDate;
                if changed {
                    any_changed = true;
                }
                if let Some(node) = lock.nodes.get_mut(&resolved.node_name) {
                    node.locked = Some(resolved.new_locked);
                }
                if changed
                    && !opts.dry_run
                    && let Some(child_lock) = resolved.child_lock
                {
                    updated_child_locks.push((resolved.node_name.clone(), child_lock));
                }
                rows.push(resolved.row);
            }
            Err(e) => errors.push(e),
        }
    }

    if !errors.is_empty() {
        for e in &errors {
            eprintln!("error: {e}");
        }
        return ExitCode::FAILURE;
    }

    // Phase 2: For any direct/requested flake that actually updated or was newly locked,
    // sync its non-follows transitive inputs from that child flake's OWN `flake.lock`
    // (preserving pinned transitive deps instead of re-resolving them to upstream HEAD!).
    if !updated_child_locks.is_empty() {
        for (parent_node_name, child_lock) in &updated_child_locks {
            let parent_follows = declared
                .iter()
                .find(|(root_inp, _)| {
                    lock.nodes
                        .get(&root_key)
                        .and_then(|r| r.inputs.get(*root_inp))
                        .is_some_and(
                            |r| matches!(r, LockInputRef::NodeName(n) if n == parent_node_name),
                        )
                })
                .map(|(_, d)| &d.input_follows);
            let (synced_changed, synced_repointed) = sync_child_flake_lock(
                &mut lock,
                parent_node_name,
                child_lock,
                parent_follows,
                &mut rows,
            );
            if synced_changed {
                any_changed = true;
            }
            if synced_repointed {
                any_repointed = true;
            }
        }
    }
    if any_repointed {
        prune_unreachable_lock_nodes(&mut lock);
    }

    let use_color = std::io::stdout().is_terminal();
    print!(
        "{}",
        format_input_diff_table(&rows, opts.dry_run, use_color)
    );

    if opts.dry_run {
        return ExitCode::SUCCESS;
    }

    if (any_changed || !lock_path.exists())
        && let Err(e) = write_flake_lock_atomic(&lock_path, &lock)
    {
        eprintln!("error: failed to write '{}': {e}", lock_path.display());
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}

/// Recursively sort all JSON object keys alphabetically so `flake.lock` matches upstream Nix's
/// canonical key order (`lastModified`, `narHash`, `owner`, `repo`, `rev`, `type`, ...),
/// including flattened `extra` fields.
fn sort_json_keys_alphabetically(val: JsonValue) -> JsonValue {
    match val {
        JsonValue::Object(map) => {
            let mut entries: Vec<(String, JsonValue)> = map.into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let mut sorted = serde_json::Map::with_capacity(entries.len());
            for (k, v) in entries {
                sorted.insert(k, sort_json_keys_alphabetically(v));
            }
            JsonValue::Object(sorted)
        }
        JsonValue::Array(arr) => {
            JsonValue::Array(arr.into_iter().map(sort_json_keys_alphabetically).collect())
        }
        other => other,
    }
}

/// Serialize a `FlakeLockFile` to pretty JSON with alphabetically sorted keys at every level
/// and a trailing newline (matching upstream Nix's `flake.lock` formatting).
pub fn serialize_flake_lock_pretty(lock: &FlakeLockFile) -> Result<String, String> {
    let val =
        serde_json::to_value(lock).map_err(|e| format!("failed to serialize flake.lock: {e}"))?;
    let sorted = sort_json_keys_alphabetically(val);
    let mut json = serde_json::to_string_pretty(&sorted)
        .map_err(|e| format!("failed to serialize flake.lock: {e}"))?;
    json.push('\n');
    Ok(json)
}

/// Write `flake.lock` atomically via a PID-scoped temp file + `rename`.
pub fn write_flake_lock_atomic(lock_path: &Path, lock: &FlakeLockFile) -> Result<(), String> {
    let json = serialize_flake_lock_pretty(lock)?;
    let tmp_path = lock_path.with_extension(format!("lock.tmp.{}", std::process::id()));
    std::fs::write(&tmp_path, json.as_bytes()).map_err(|e| {
        format!(
            "failed to write temp lockfile '{}': {e}",
            tmp_path.display()
        )
    })?;
    std::fs::rename(&tmp_path, lock_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "failed to rename '{}' to '{}': {e}",
            tmp_path.display(),
            lock_path.display()
        )
    })
}

/// Return all direct non-follows node names referenced by `lock.root` (deduplicated, stable order).
pub fn collect_root_direct_nodes(lock: &FlakeLockFile) -> Vec<String> {
    let mut out = Vec::new();
    let Some(root_node) = lock.nodes.get(&lock.root) else {
        return out;
    };
    for input_ref in root_node.inputs.values() {
        if let LockInputRef::NodeName(node_name) = input_ref
            && node_name != &lock.root
            && lock.nodes.contains_key(node_name)
            && !out.contains(node_name)
        {
            out.push(node_name.clone());
        }
    }
    out
}

/// Resolve a slash-separated input path (e.g. `"nixpkgs"`, `"nix2container/nixpkgs"`) starting
/// from `lock.root`, following any `LockInputRef::Follows` indirections cleanly.
pub fn resolve_input_path_in_lock(lock: &FlakeLockFile, path: &[&str]) -> Option<String> {
    if path.is_empty() {
        return Some(lock.root.clone());
    }
    let mut cur = lock.root.clone();
    let mut depth = 0usize;
    for &seg in path {
        let node = lock.nodes.get(&cur)?;
        let next_ref = node.inputs.get(seg)?;
        match next_ref {
            LockInputRef::NodeName(name) => {
                cur = name.clone();
            }
            LockInputRef::Follows(follow_path) => {
                depth += 1;
                if depth > 16 {
                    return None;
                }
                let refs: Vec<&str> = follow_path.iter().map(String::as_str).collect();
                cur = resolve_input_path_in_lock(lock, &refs)?;
            }
        }
    }
    if cur == lock.root || !lock.nodes.contains_key(&cur) {
        None
    } else {
        Some(cur)
    }
}

/// Resolve a CLI input selector (`"nixpkgs"`, `"nix2container/nixpkgs"`, or raw node `"nixpkgs_2"`).
pub fn resolve_requested_input_node(lock: &FlakeLockFile, req: &str) -> Option<String> {
    let trimmed = req.trim().trim_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    let segs: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    if let Some(found) = resolve_input_path_in_lock(lock, &segs) {
        return Some(found);
    }
    if trimmed != lock.root && lock.nodes.contains_key(trimmed) {
        return Some(trimmed.to_owned());
    }
    None
}

fn count_incoming_node_refs(lock: &FlakeLockFile, target: &str) -> usize {
    let mut count = 0usize;
    for node in lock.nodes.values() {
        for r in node.inputs.values() {
            if matches!(r, LockInputRef::NodeName(n) if n == target) {
                count += 1;
            }
        }
    }
    count
}

/// Sync non-follows transitive inputs of `parent_node_name` in `lock` from that child flake's
/// own `child_lock` (recursively). Returns `(any_changed, any_edge_repointed)`.
pub fn sync_child_flake_lock(
    lock: &mut FlakeLockFile,
    parent_node_name: &str,
    child_lock: &FlakeLockFile,
    root_declared_follows: Option<&BTreeMap<String, Vec<String>>>,
    rows: &mut Vec<InputDiffRow>,
) -> (bool, bool) {
    let Some(child_root) = child_lock.nodes.get(&child_lock.root) else {
        return (false, false);
    };
    let mut visited: HashSet<(String, String)> = HashSet::new();
    let mut any_changed = false;
    let mut any_repointed = false;

    #[allow(clippy::too_many_arguments)]
    fn sync_edge_map(
        lock: &mut FlakeLockFile,
        parent_in_main: &str,
        child_lock: &FlakeLockFile,
        parent_in_child: &str,
        declared_follows: Option<&BTreeMap<String, Vec<String>>>,
        rows: &mut Vec<InputDiffRow>,
        visited: &mut HashSet<(String, String)>,
        any_changed: &mut bool,
        any_repointed: &mut bool,
    ) {
        if !visited.insert((parent_in_main.to_owned(), parent_in_child.to_owned())) {
            return;
        }
        let Some(child_parent_node) = child_lock.nodes.get(parent_in_child) else {
            return;
        };
        let existing_inputs = lock
            .nodes
            .get(parent_in_main)
            .map(|n| n.inputs.clone())
            .unwrap_or_default();

        for (inp_name, child_inp_ref) in &child_parent_node.inputs {
            // Respect explicit `follows` edges already present in main lock or root flake.nix!
            if matches!(
                existing_inputs.get(inp_name),
                Some(LockInputRef::Follows(_))
            ) {
                continue;
            }
            if !existing_inputs.contains_key(inp_name)
                && let Some(decl_map) = declared_follows
                && let Some(f_path) = decl_map.get(inp_name)
            {
                if let Some(p_node) = lock.nodes.get_mut(parent_in_main) {
                    p_node
                        .inputs
                        .insert(inp_name.clone(), LockInputRef::Follows(f_path.clone()));
                    *any_changed = true;
                }
                continue;
            }

            // Resolve what node `child_lock` locks this input to (following child-internal follows).
            let resolved_child_node_name = match child_inp_ref {
                LockInputRef::NodeName(n) => Some(n.clone()),
                LockInputRef::Follows(path) => {
                    let segs: Vec<&str> = path.iter().map(String::as_str).collect();
                    resolve_input_path_in_lock(child_lock, &segs)
                }
            };
            let Some(child_target_name) = resolved_child_node_name else {
                continue;
            };
            let Some(child_target_node) = child_lock.nodes.get(&child_target_name) else {
                continue;
            };
            let Some(ref new_child_locked) = child_target_node.locked else {
                continue;
            };

            match existing_inputs.get(inp_name) {
                Some(LockInputRef::NodeName(existing_node_name)) => {
                    let old_locked = lock
                        .nodes
                        .get(existing_node_name)
                        .and_then(|n| n.locked.clone());
                    let locked_differs = old_locked.as_ref() != Some(new_child_locked);
                    let target_main_name = if locked_differs
                        && count_incoming_node_refs(lock, existing_node_name) > 1
                    {
                        // Shared with another untouched parent — fork a fresh node rather than
                        // mutating the other parent's dependency!
                        let fresh = allocate_unique_node_name(&lock.nodes, inp_name);
                        lock.nodes.insert(
                            fresh.clone(),
                            LockNode {
                                flake: child_target_node.flake,
                                inputs: BTreeMap::new(),
                                locked: Some(new_child_locked.clone()),
                                original: child_target_node.original.clone(),
                                extra: child_target_node.extra.clone(),
                            },
                        );
                        if let Some(p_node) = lock.nodes.get_mut(parent_in_main) {
                            p_node
                                .inputs
                                .insert(inp_name.clone(), LockInputRef::NodeName(fresh.clone()));
                        }
                        *any_repointed = true;
                        fresh
                    } else {
                        if locked_differs
                            && let Some(existing_node) = lock.nodes.get_mut(existing_node_name)
                        {
                            existing_node.locked = Some(new_child_locked.clone());
                            if child_target_node.original.is_some() {
                                existing_node.original = child_target_node.original.clone();
                            }
                            existing_node.flake = child_target_node.flake;
                        }
                        existing_node_name.clone()
                    };

                    if locked_differs {
                        *any_changed = true;
                        rows.push(InputDiffRow {
                            name: format!("{parent_in_main}/{inp_name}"),
                            kind: new_child_locked.kind.clone(),
                            old_rev: old_locked
                                .as_ref()
                                .and_then(|l| l.rev.clone().or_else(|| l.nar_hash.clone())),
                            new_rev: new_child_locked
                                .rev
                                .clone()
                                .or_else(|| new_child_locked.nar_hash.clone()),
                            old_last_modified: old_locked.as_ref().and_then(|l| l.last_modified),
                            new_last_modified: new_child_locked.last_modified,
                            status: if old_locked.is_none() {
                                InputChangeStatus::Locked
                            } else {
                                InputChangeStatus::Updated
                            },
                            uploaded_to_store: false,
                            summary: Some(format!("from {parent_in_main}/flake.lock")),
                        });
                    }

                    sync_edge_map(
                        lock,
                        &target_main_name,
                        child_lock,
                        &child_target_name,
                        None,
                        rows,
                        visited,
                        any_changed,
                        any_repointed,
                    );
                }
                None => {
                    // Brand-new non-follows input introduced by the updated child flake.
                    let fresh = allocate_unique_node_name(&lock.nodes, inp_name);
                    lock.nodes.insert(
                        fresh.clone(),
                        LockNode {
                            flake: child_target_node.flake,
                            inputs: BTreeMap::new(),
                            locked: Some(new_child_locked.clone()),
                            original: child_target_node.original.clone(),
                            extra: child_target_node.extra.clone(),
                        },
                    );
                    if let Some(p_node) = lock.nodes.get_mut(parent_in_main) {
                        p_node
                            .inputs
                            .insert(inp_name.clone(), LockInputRef::NodeName(fresh.clone()));
                    }
                    *any_changed = true;
                    rows.push(InputDiffRow {
                        name: format!("{parent_in_main}/{inp_name}"),
                        kind: new_child_locked.kind.clone(),
                        old_rev: None,
                        new_rev: new_child_locked
                            .rev
                            .clone()
                            .or_else(|| new_child_locked.nar_hash.clone()),
                        old_last_modified: None,
                        new_last_modified: new_child_locked.last_modified,
                        status: InputChangeStatus::Locked,
                        uploaded_to_store: false,
                        summary: Some(format!("from {parent_in_main}/flake.lock")),
                    });
                    sync_edge_map(
                        lock,
                        &fresh,
                        child_lock,
                        &child_target_name,
                        None,
                        rows,
                        visited,
                        any_changed,
                        any_repointed,
                    );
                }
                Some(LockInputRef::Follows(_)) => {}
            }
        }
    }

    let _ = child_root;
    sync_edge_map(
        lock,
        parent_node_name,
        child_lock,
        &child_lock.root,
        root_declared_follows,
        rows,
        &mut visited,
        &mut any_changed,
        &mut any_repointed,
    );
    (any_changed, any_repointed)
}

fn prune_unreachable_lock_nodes(lock: &mut FlakeLockFile) {
    let mut reachable: HashSet<String> = HashSet::new();
    let mut stack: Vec<String> = vec![lock.root.clone()];
    while let Some(cur) = stack.pop() {
        if !reachable.insert(cur.clone()) {
            continue;
        }
        if let Some(node) = lock.nodes.get(&cur) {
            for r in node.inputs.values() {
                match r {
                    LockInputRef::NodeName(n) => {
                        if !reachable.contains(n) {
                            stack.push(n.clone());
                        }
                    }
                    LockInputRef::Follows(path) => {
                        let segs: Vec<&str> = path.iter().map(String::as_str).collect();
                        if let Some(target) = resolve_input_path_in_lock(lock, &segs)
                            && !reachable.contains(&target)
                        {
                            stack.push(target);
                        }
                    }
                }
            }
        }
    }
    lock.nodes.retain(|k, _| reachable.contains(k));
}

fn allocate_unique_node_name(nodes: &BTreeMap<String, LockNode>, base: &str) -> String {
    if !nodes.contains_key(base) {
        return base.to_owned();
    }
    for n in 2..10_000 {
        let candidate = format!("{base}_{n}");
        if !nodes.contains_key(&candidate) {
            return candidate;
        }
    }
    format!("{base}_new")
}

#[derive(Default)]
struct DeclaredSyncResult {
    changed_or_added_nodes: HashSet<String>,
    unsupported_reasons: Vec<String>,
    any_changed: bool,
    repointed: bool,
}

#[derive(PartialEq, Eq)]
struct LockRefIdentity {
    kind: String,
    owner: Option<String>,
    repo: Option<String>,
    git_ref: Option<String>,
    rev: Option<String>,
    host: Option<String>,
    url: Option<String>,
    dir: Option<String>,
    id: Option<String>,
}

fn lock_ref_identity_key(r: &LockRef) -> LockRefIdentity {
    let norm_host = match (r.kind.as_str(), r.host.as_deref()) {
        ("github", Some("github.com"))
        | ("gitlab", Some("gitlab.com"))
        | ("sourcehut", Some("git.sr.ht")) => None,
        _ => r.host.clone(),
    };
    LockRefIdentity {
        kind: r.kind.clone(),
        owner: r.owner.clone(),
        repo: r.repo.clone(),
        git_ref: r.git_ref.clone(),
        rev: r.rev.clone(),
        host: norm_host,
        url: r.url.clone(),
        dir: r.dir.clone(),
        id: r.id.clone(),
    }
}

/// Sync root-level `flake.nix` declarations into `lock`:
/// - Adds brand-new inputs and `follows` edges
/// - Updates `original` / `flake` / `inputs.<sub_k>.follows` when an existing input was edited
/// - Switches between `follows` and direct `url` cleanly
/// - Removes deleted inputs from `root.inputs` (only when `declared` is non-empty so dynamically
///   computed `inputs` expressions are never accidentally wiped)
fn sync_declared_flake_nix_inputs(
    lock: &mut FlakeLockFile,
    declared: &BTreeMap<String, DeclaredInput>,
) -> DeclaredSyncResult {
    let mut res = DeclaredSyncResult::default();
    let root_key = lock.root.clone();
    lock.nodes.entry(root_key.clone()).or_default();

    for (name, decl) in declared {
        let existing_root_ref = lock
            .nodes
            .get(&root_key)
            .and_then(|r| r.inputs.get(name))
            .cloned();

        // 1. Root-level `follows` declaration
        if let Some(ref follows_path) = decl.follows {
            let desired = LockInputRef::Follows(follows_path.clone());
            if existing_root_ref.as_ref() != Some(&desired) {
                if let Some(root_node) = lock.nodes.get_mut(&root_key) {
                    root_node.inputs.insert(name.clone(), desired);
                }
                res.any_changed = true;
                if matches!(existing_root_ref, Some(LockInputRef::NodeName(_))) {
                    res.repointed = true;
                }
            }
            continue;
        }

        // 2. Direct URL declaration (new OR edited!)
        if let Some(ref url) = decl.url {
            match parse_flake_input_url(url) {
                Ok(orig_ref) => match existing_root_ref {
                    Some(LockInputRef::NodeName(node_name)) => {
                        let needs_update = lock.nodes.get(&node_name).is_none_or(|n| {
                            n.original.as_ref().map(lock_ref_identity_key)
                                != Some(lock_ref_identity_key(&orig_ref))
                        });
                        if needs_update {
                            let same_source_repo = lock
                                .nodes
                                .get(&node_name)
                                .and_then(|n| n.original.as_ref())
                                .is_some_and(|old| {
                                    old.kind == orig_ref.kind
                                        && old.owner == orig_ref.owner
                                        && old.repo == orig_ref.repo
                                        && old.id == orig_ref.id
                                });
                            if let Some(node) = lock.nodes.get_mut(&node_name) {
                                node.original = Some(orig_ref.clone());
                                if !same_source_repo {
                                    node.locked = None;
                                }
                            }
                            res.changed_or_added_nodes.insert(node_name.clone());
                            res.any_changed = true;
                        }
                        if let Some(node) = lock.nodes.get_mut(&node_name) {
                            let desired_flake = if decl.flake == Some(false) {
                                Some(false)
                            } else {
                                None
                            };
                            if node.flake != desired_flake {
                                node.flake = desired_flake;
                                res.any_changed = true;
                            }
                            for (sub_k, sub_follows) in &decl.input_follows {
                                let desired = LockInputRef::Follows(sub_follows.clone());
                                if node.inputs.get(sub_k) != Some(&desired) {
                                    if matches!(
                                        node.inputs.get(sub_k),
                                        Some(LockInputRef::NodeName(_))
                                    ) {
                                        res.repointed = true;
                                    }
                                    node.inputs.insert(sub_k.clone(), desired);
                                    res.any_changed = true;
                                }
                            }
                        }
                    }
                    None | Some(LockInputRef::Follows(_)) => {
                        if !is_native_resolvable(&orig_ref, None) {
                            res.unsupported_reasons
                                .push(format!("{name} ({})", orig_ref.kind));
                        }
                        let node_name = allocate_unique_node_name(&lock.nodes, name);
                        let mut node_inputs = BTreeMap::new();
                        for (sub_k, sub_follows) in &decl.input_follows {
                            node_inputs
                                .insert(sub_k.clone(), LockInputRef::Follows(sub_follows.clone()));
                        }
                        lock.nodes.insert(
                            node_name.clone(),
                            LockNode {
                                flake: if decl.flake == Some(false) {
                                    Some(false)
                                } else {
                                    None
                                },
                                inputs: node_inputs,
                                locked: None,
                                original: Some(orig_ref),
                                extra: BTreeMap::new(),
                            },
                        );
                        if let Some(root_node) = lock.nodes.get_mut(&root_key) {
                            root_node
                                .inputs
                                .insert(name.clone(), LockInputRef::NodeName(node_name.clone()));
                        }
                        res.changed_or_added_nodes.insert(node_name);
                        res.any_changed = true;
                    }
                },
                Err(reason) => {
                    res.unsupported_reasons.push(format!("{name} ({reason})"));
                }
            }
        } else if let Some(LockInputRef::NodeName(node_name)) = existing_root_ref {
            // Input without static URL (e.g. only `inputs.<name>.inputs.<sub>.follows` or `flake = false`):
            // still sync any declared sub-follows cleanly.
            if let Some(node) = lock.nodes.get_mut(&node_name) {
                for (sub_k, sub_follows) in &decl.input_follows {
                    let desired = LockInputRef::Follows(sub_follows.clone());
                    if node.inputs.get(sub_k) != Some(&desired) {
                        if matches!(node.inputs.get(sub_k), Some(LockInputRef::NodeName(_))) {
                            res.repointed = true;
                        }
                        node.inputs.insert(sub_k.clone(), desired);
                        res.any_changed = true;
                    }
                }
            }
        }
    }

    // 3. Remove root inputs that were deleted from `flake.nix` (when `flake.nix` has static inputs).
    if !declared.is_empty()
        && let Some(root_node) = lock.nodes.get_mut(&root_key)
    {
        let before_len = root_node.inputs.len();
        root_node.inputs.retain(|k, _| declared.contains_key(k));
        if root_node.inputs.len() != before_len {
            res.any_changed = true;
            res.repointed = true;
        }
    }

    res
}

/// Returns true if an input can be resolved natively without invoking `nix`.
pub fn is_native_resolvable(orig: &LockRef, old_locked: Option<&LockRef>) -> bool {
    match orig.kind.as_str() {
        "github" | "gitlab" | "sourcehut" | "tarball" => true,
        "indirect" => {
            if old_locked.is_some_and(|l| {
                matches!(
                    l.kind.as_str(),
                    "github" | "gitlab" | "sourcehut" | "tarball"
                )
            }) {
                return true;
            }
            if let Some(id) = orig.id.as_deref()
                && let Some(resolved_url) = lookup_registry_target(
                    id,
                    orig.rev.as_deref().or(orig.git_ref.as_deref()),
                    None,
                )
                && let Ok(parsed) = parse_flake_input_url(&resolved_url)
            {
                return matches!(
                    parsed.kind.as_str(),
                    "github" | "gitlab" | "sourcehut" | "tarball"
                );
            }
            false
        }
        _ => false,
    }
}

/// Resolve an access token for `host` (e.g. `"github.com"`, `"gitlab.com"`) from environment
/// variables (`GITHUB_TOKEN`, `GH_TOKEN`, `GITLAB_TOKEN`) or `nix.conf` `access-tokens` /
/// `extra-access-tokens`.
pub fn resolve_access_token(host: &str, cfg: &JixConfig) -> Option<String> {
    let host_lower = host.to_ascii_lowercase();
    if host_lower == "github.com" {
        for var in ["GITHUB_TOKEN", "GH_TOKEN"] {
            if let Ok(tok) = std::env::var(var) {
                let t = tok.trim();
                if !t.is_empty() {
                    return Some(t.to_owned());
                }
            }
        }
    } else if host_lower == "gitlab.com"
        && let Ok(tok) = std::env::var("GITLAB_TOKEN")
    {
        let t = tok.trim();
        if !t.is_empty() {
            return Some(t.to_owned());
        }
    }

    for key in ["access-tokens", "extra-access-tokens"] {
        if let Some(raw) = cfg.raw_nix_settings.get(key) {
            for entry in raw.split_whitespace() {
                if let Some((h, tok)) = entry.split_once('=')
                    && h.eq_ignore_ascii_case(&host_lower)
                {
                    let cleaned = tok
                        .strip_prefix("PAT:")
                        .or_else(|| tok.strip_prefix("OAuth2:"))
                        .unwrap_or(tok)
                        .trim();
                    if !cleaned.is_empty() {
                        return Some(cleaned.to_owned());
                    }
                }
            }
        }
    }
    None
}

/// Result returned by [`resolve_input_native`], optionally carrying the freshly fetched child
/// flake's own `flake.lock` so Phase 2 can sync non-follows transitive inputs accurately.
struct ResolvedNativeInput {
    node_name: String,
    new_locked: LockRef,
    row: InputDiffRow,
    child_lock: Option<FlakeLockFile>,
}

/// Extract `(clean_url, rev, last_modified, nar_hash)` from an HTTP `Link: <...>; rel="immutable"`
/// URL (such as `https://releases.nixos.org/.../nixexprs.tar.zst?rev=<sha>&lastModified=<ts>`).
/// Strips `rev`, `lastModified`, and `narHash` query parameters from `clean_url` to match Nix's
/// `TarballInputScheme` lock format.
pub fn parse_immutable_link_url(
    raw: &str,
) -> (String, Option<String>, Option<i64>, Option<String>) {
    let trimmed = raw.trim();
    let Some((base, query)) = trimmed.split_once('?') else {
        return (trimmed.to_owned(), None, None, None);
    };
    let mut rev: Option<String> = None;
    let mut last_modified: Option<i64> = None;
    let mut nar_hash: Option<String> = None;
    let mut kept_params: Vec<&str> = Vec::new();

    for kv in query.split('&').filter(|s| !s.is_empty()) {
        if let Some((k, v)) = kv.split_once('=') {
            match k {
                "rev" if !v.is_empty() => rev = Some(v.to_owned()),
                "lastModified" => last_modified = v.parse::<i64>().ok(),
                "narHash" if !v.is_empty() => nar_hash = Some(v.to_owned()),
                _ => kept_params.push(kv),
            }
        } else {
            kept_params.push(kv);
        }
    }

    let clean_url = if kept_params.is_empty() {
        base.to_owned()
    } else {
        format!("{base}?{}", kept_params.join("&"))
    };
    (clean_url, rev, last_modified, nar_hash)
}

/// Reconstruct the mutable `https://channels.nixos.org/<channel>/nixexprs.tar.{zst,xz}` probe
/// URL for an indirect `nixpkgs/<channel>` input whose existing lock is a NixOS release tarball.
pub fn resolve_indirect_channel_url(
    orig: &LockRef,
    old_locked: Option<&LockRef>,
) -> Option<String> {
    if orig.kind != "indirect" {
        return None;
    }
    if orig.id.as_deref() != Some("nixpkgs") {
        return None;
    }
    let channel = orig.git_ref.as_deref()?;
    let locked = old_locked?;
    if locked.kind != "tarball" {
        return None;
    }
    let old_url = locked.url.as_deref()?;
    if !old_url.contains("releases.nixos.org/") && !old_url.contains("channels.nixos.org/") {
        return None;
    }
    let ext = if old_url.ends_with(".tar.zst") {
        ".tar.zst"
    } else if old_url.ends_with(".tar.xz") {
        ".tar.xz"
    } else if old_url.ends_with(".tar.gz") {
        ".tar.gz"
    } else {
        ".tar.xz"
    };
    Some(format!(
        "https://channels.nixos.org/{channel}/nixexprs{ext}"
    ))
}

/// Resolve one flake input natively: query latest revision + timestamp, download & unpack tarball
/// if changed (and not `--dry-run`), compute NAR hash, and upload to `/nix/store` if missing.
#[allow(clippy::too_many_arguments)]
fn resolve_input_native(
    idx: usize,
    name: &str,
    orig: &LockRef,
    old_locked: Option<&LockRef>,
    is_flake: bool,
    dry_run: bool,
    store_override: Option<&str>,
    cfg: &JixConfig,
) -> Result<ResolvedNativeInput, String> {
    // Normalize `indirect` inputs using their existing locked forge/channel metadata, or
    // via flake registry lookup when locking a brand-new indirect input from scratch.
    let effective = if orig.kind == "indirect" {
        if let Some(locked) = old_locked {
            let mut merged = locked.clone();
            merged.rev = orig.rev.clone();
            merged.git_ref = orig.git_ref.clone();
            if let Some(channel_url) = resolve_indirect_channel_url(orig, Some(locked)) {
                merged.url = Some(channel_url);
            }
            merged
        } else if let Some(id) = orig.id.as_deref()
            && let Some(resolved_url) =
                lookup_registry_target(id, orig.rev.as_deref().or(orig.git_ref.as_deref()), None)
        {
            parse_flake_input_url(&resolved_url)?
        } else {
            return Err(format!(
                "indirect input '{name}' has no locked target and was not found in flake registries"
            ));
        }
    } else {
        orig.clone()
    };

    let old_rev = old_locked.and_then(|l| l.rev.clone());
    let old_lm = old_locked.and_then(|l| l.last_modified);

    match effective.kind.as_str() {
        "github" => {
            let owner = effective
                .owner
                .as_deref()
                .ok_or_else(|| format!("github input '{name}' missing owner"))?;
            let repo = effective
                .repo
                .as_deref()
                .ok_or_else(|| format!("github input '{name}' missing repo"))?;
            let host = effective.host.as_deref().unwrap_or("github.com");

            // Fast path: pinned to an exact commit `rev` that matches the existing lock.
            if let Some(pinned_rev) = effective.rev.as_deref()
                && old_rev.as_deref() == Some(pinned_rev)
                && old_locked.and_then(|l| l.nar_hash.as_deref()).is_some()
            {
                let kept = old_locked.cloned().unwrap_or_default();
                let row = InputDiffRow {
                    name: name.to_owned(),
                    kind: "github".to_owned(),
                    old_rev: old_rev.clone(),
                    new_rev: old_rev,
                    old_last_modified: old_lm,
                    new_last_modified: old_lm,
                    status: InputChangeStatus::UpToDate,
                    uploaded_to_store: false,
                    summary: None,
                };
                return Ok(ResolvedNativeInput {
                    node_name: name.to_owned(),
                    new_locked: kept,
                    row,
                    child_lock: None,
                });
            }

            let token = resolve_access_token(host, cfg);
            let commit = fetch_github_commit(
                host,
                owner,
                repo,
                effective.rev.as_deref().or(effective.git_ref.as_deref()),
                token.as_deref(),
            )?;

            let unchanged = old_rev.as_deref() == Some(commit.rev.as_str())
                && old_locked.and_then(|l| l.nar_hash.as_deref()).is_some();

            if unchanged {
                let kept = old_locked.cloned().unwrap_or_default();
                let row = InputDiffRow {
                    name: name.to_owned(),
                    kind: "github".to_owned(),
                    old_rev,
                    new_rev: Some(commit.rev),
                    old_last_modified: old_lm,
                    new_last_modified: Some(commit.last_modified),
                    status: InputChangeStatus::UpToDate,
                    uploaded_to_store: false,
                    summary: commit.summary,
                };
                return Ok(ResolvedNativeInput {
                    node_name: name.to_owned(),
                    new_locked: kept,
                    row,
                    child_lock: None,
                });
            }

            let (nar_hash, uploaded, child_lock) = if dry_run {
                (String::new(), false, None)
            } else {
                let tarball_url = if token.is_some() {
                    if host == "github.com" {
                        format!(
                            "https://api.github.com/repos/{owner}/{repo}/tarball/{}",
                            commit.rev
                        )
                    } else {
                        format!(
                            "https://{host}/api/v3/repos/{owner}/{repo}/tarball/{}",
                            commit.rev
                        )
                    }
                } else {
                    format!(
                        "https://{host}/{owner}/{repo}/archive/{}.tar.gz",
                        commit.rev
                    )
                };
                let auth = token
                    .as_deref()
                    .map(|t| format!("Authorization: Bearer {t}"));
                let art = download_hash_and_upload(
                    idx,
                    name,
                    &tarball_url,
                    auth.as_deref(),
                    effective.dir.as_deref(),
                    is_flake,
                    store_override,
                    cfg,
                )?;
                (art.nar_sri, art.uploaded, art.child_lock)
            };

            let mut new_locked = LockRef {
                kind: "github".to_owned(),
                owner: Some(owner.to_owned()),
                repo: Some(repo.to_owned()),
                git_ref: None,
                rev: Some(commit.rev.clone()),
                host: effective.host.clone(),
                url: None,
                dir: effective.dir.clone(),
                id: None,
                nar_hash: if nar_hash.is_empty() {
                    old_locked.and_then(|l| l.nar_hash.clone())
                } else {
                    Some(nar_hash)
                },
                last_modified: Some(commit.last_modified),
                extra: BTreeMap::new(),
            };
            if new_locked.host.as_deref() == Some("github.com") {
                new_locked.host = None;
            }

            let status = if old_locked.is_none() {
                InputChangeStatus::Locked
            } else {
                InputChangeStatus::Updated
            };
            let row = InputDiffRow {
                name: name.to_owned(),
                kind: "github".to_owned(),
                old_rev,
                new_rev: Some(commit.rev),
                old_last_modified: old_lm,
                new_last_modified: Some(commit.last_modified),
                status,
                uploaded_to_store: uploaded,
                summary: commit.summary,
            };
            Ok(ResolvedNativeInput {
                node_name: name.to_owned(),
                new_locked,
                row,
                child_lock,
            })
        }
        "gitlab" => {
            let owner = effective
                .owner
                .as_deref()
                .ok_or_else(|| format!("gitlab input '{name}' missing owner"))?;
            let repo = effective
                .repo
                .as_deref()
                .ok_or_else(|| format!("gitlab input '{name}' missing repo"))?;
            let host = effective.host.as_deref().unwrap_or("gitlab.com");

            if let Some(pinned_rev) = effective.rev.as_deref()
                && old_rev.as_deref() == Some(pinned_rev)
                && old_locked.and_then(|l| l.nar_hash.as_deref()).is_some()
            {
                let kept = old_locked.cloned().unwrap_or_default();
                let row = InputDiffRow {
                    name: name.to_owned(),
                    kind: "gitlab".to_owned(),
                    old_rev: old_rev.clone(),
                    new_rev: old_rev,
                    old_last_modified: old_lm,
                    new_last_modified: old_lm,
                    status: InputChangeStatus::UpToDate,
                    uploaded_to_store: false,
                    summary: None,
                };
                return Ok(ResolvedNativeInput {
                    node_name: name.to_owned(),
                    new_locked: kept,
                    row,
                    child_lock: None,
                });
            }

            let token = resolve_access_token(host, cfg);
            let commit = fetch_gitlab_commit(
                host,
                owner,
                repo,
                effective.rev.as_deref().or(effective.git_ref.as_deref()),
                token.as_deref(),
            )?;

            let unchanged = old_rev.as_deref() == Some(commit.rev.as_str())
                && old_locked.and_then(|l| l.nar_hash.as_deref()).is_some();

            if unchanged {
                let kept = old_locked.cloned().unwrap_or_default();
                let row = InputDiffRow {
                    name: name.to_owned(),
                    kind: "gitlab".to_owned(),
                    old_rev,
                    new_rev: Some(commit.rev),
                    old_last_modified: old_lm,
                    new_last_modified: Some(commit.last_modified),
                    status: InputChangeStatus::UpToDate,
                    uploaded_to_store: false,
                    summary: commit.summary,
                };
                return Ok(ResolvedNativeInput {
                    node_name: name.to_owned(),
                    new_locked: kept,
                    row,
                    child_lock: None,
                });
            }

            let (nar_hash, uploaded, child_lock) = if dry_run {
                (String::new(), false, None)
            } else {
                let encoded = percent_encode_project(owner, repo);
                let tarball_url = format!(
                    "https://{host}/api/v4/projects/{encoded}/repository/archive.tar.gz?sha={}",
                    commit.rev
                );
                let auth = token.as_deref().map(|t| format!("PRIVATE-TOKEN: {t}"));
                let art = download_hash_and_upload(
                    idx,
                    name,
                    &tarball_url,
                    auth.as_deref(),
                    effective.dir.as_deref(),
                    is_flake,
                    store_override,
                    cfg,
                )?;
                (art.nar_sri, art.uploaded, art.child_lock)
            };

            let mut new_locked = LockRef {
                kind: "gitlab".to_owned(),
                owner: Some(owner.to_owned()),
                repo: Some(repo.to_owned()),
                git_ref: None,
                rev: Some(commit.rev.clone()),
                host: effective.host.clone(),
                url: None,
                dir: effective.dir.clone(),
                id: None,
                nar_hash: if nar_hash.is_empty() {
                    old_locked.and_then(|l| l.nar_hash.clone())
                } else {
                    Some(nar_hash)
                },
                last_modified: Some(commit.last_modified),
                extra: BTreeMap::new(),
            };
            if new_locked.host.as_deref() == Some("gitlab.com") {
                new_locked.host = None;
            }

            let status = if old_locked.is_none() {
                InputChangeStatus::Locked
            } else {
                InputChangeStatus::Updated
            };
            let row = InputDiffRow {
                name: name.to_owned(),
                kind: "gitlab".to_owned(),
                old_rev,
                new_rev: Some(commit.rev),
                old_last_modified: old_lm,
                new_last_modified: Some(commit.last_modified),
                status,
                uploaded_to_store: uploaded,
                summary: commit.summary,
            };
            Ok(ResolvedNativeInput {
                node_name: name.to_owned(),
                new_locked,
                row,
                child_lock,
            })
        }
        "sourcehut" => {
            let owner = effective
                .owner
                .as_deref()
                .ok_or_else(|| format!("sourcehut input '{name}' missing owner"))?;
            let repo = effective
                .repo
                .as_deref()
                .ok_or_else(|| format!("sourcehut input '{name}' missing repo"))?;
            let host = effective.host.as_deref().unwrap_or("git.sr.ht");

            if let Some(pinned_rev) = effective.rev.as_deref()
                && old_rev.as_deref() == Some(pinned_rev)
                && old_locked.and_then(|l| l.nar_hash.as_deref()).is_some()
            {
                let kept = old_locked.cloned().unwrap_or_default();
                let row = InputDiffRow {
                    name: name.to_owned(),
                    kind: "sourcehut".to_owned(),
                    old_rev: old_rev.clone(),
                    new_rev: old_rev,
                    old_last_modified: old_lm,
                    new_last_modified: old_lm,
                    status: InputChangeStatus::UpToDate,
                    uploaded_to_store: false,
                    summary: None,
                };
                return Ok(ResolvedNativeInput {
                    node_name: name.to_owned(),
                    new_locked: kept,
                    row,
                    child_lock: None,
                });
            }

            let commit = fetch_sourcehut_commit(
                host,
                owner,
                repo,
                effective.rev.as_deref().or(effective.git_ref.as_deref()),
            )?;

            let unchanged = old_rev.as_deref() == Some(commit.rev.as_str())
                && old_locked.and_then(|l| l.nar_hash.as_deref()).is_some();

            if unchanged {
                let kept = old_locked.cloned().unwrap_or_default();
                let row = InputDiffRow {
                    name: name.to_owned(),
                    kind: "sourcehut".to_owned(),
                    old_rev,
                    new_rev: Some(commit.rev),
                    old_last_modified: old_lm,
                    new_last_modified: Some(commit.last_modified),
                    status: InputChangeStatus::UpToDate,
                    uploaded_to_store: false,
                    summary: commit.summary,
                };
                return Ok(ResolvedNativeInput {
                    node_name: name.to_owned(),
                    new_locked: kept,
                    row,
                    child_lock: None,
                });
            }

            let (nar_hash, uploaded, child_lock) = if dry_run {
                (String::new(), false, None)
            } else {
                let tarball_url = format!(
                    "https://{host}/{owner}/{repo}/archive/{}.tar.gz",
                    commit.rev
                );
                let art = download_hash_and_upload(
                    idx,
                    name,
                    &tarball_url,
                    None,
                    effective.dir.as_deref(),
                    is_flake,
                    store_override,
                    cfg,
                )?;
                (art.nar_sri, art.uploaded, art.child_lock)
            };

            let mut new_locked = LockRef {
                kind: "sourcehut".to_owned(),
                owner: Some(owner.to_owned()),
                repo: Some(repo.to_owned()),
                git_ref: None,
                rev: Some(commit.rev.clone()),
                host: effective.host.clone(),
                url: None,
                dir: effective.dir.clone(),
                id: None,
                nar_hash: if nar_hash.is_empty() {
                    old_locked.and_then(|l| l.nar_hash.clone())
                } else {
                    Some(nar_hash)
                },
                last_modified: Some(commit.last_modified),
                extra: BTreeMap::new(),
            };
            if new_locked.host.as_deref() == Some("git.sr.ht") {
                new_locked.host = None;
            }

            let status = if old_locked.is_none() {
                InputChangeStatus::Locked
            } else {
                InputChangeStatus::Updated
            };
            let row = InputDiffRow {
                name: name.to_owned(),
                kind: "sourcehut".to_owned(),
                old_rev,
                new_rev: Some(commit.rev),
                old_last_modified: old_lm,
                new_last_modified: Some(commit.last_modified),
                status,
                uploaded_to_store: uploaded,
                summary: commit.summary,
            };
            Ok(ResolvedNativeInput {
                node_name: name.to_owned(),
                new_locked,
                row,
                child_lock,
            })
        }
        "tarball" => {
            let probe_url = effective
                .url
                .as_deref()
                .ok_or_else(|| format!("tarball input '{name}' missing url"))?;
            let old_hash = old_locked.and_then(|l| l.nar_hash.clone());
            let old_url = old_locked.and_then(|l| l.url.clone());

            // 1. Lightweight HEAD probe across redirect hops to capture `Link: <...>; rel="immutable"`
            //    (carrying `rev` & `lastModified` for NixOS channels) and HTTP `Last-Modified`.
            let head_meta = jix_vm::http::head_with_metadata(
                probe_url,
                &[],
                Some(std::time::Duration::from_secs(30)),
            )
            .ok()
            .filter(|m| (200..300).contains(&m.status));

            let (head_url, head_rev, head_lm, _head_nar) = if let Some(ref hm) = head_meta {
                if let Some(ref imm) = hm.immutable_url {
                    let (u, r, lm, nh) = parse_immutable_link_url(imm);
                    let hdr_lm = hm
                        .last_modified
                        .as_deref()
                        .and_then(|s| parse_http_date_utc(s).ok());
                    (u, r, lm.or(hdr_lm), nh)
                } else {
                    let hdr_lm = hm
                        .last_modified
                        .as_deref()
                        .and_then(|s| parse_http_date_utc(s).ok());
                    (hm.final_url.clone(), None, hdr_lm, None)
                }
            } else {
                (probe_url.to_owned(), None, None, None)
            };

            // Fast short-circuit when an immutable channel/tarball URL and rev haven't moved:
            // skip downloading 40+ MB and keep `old_locked` (rev, lastModified, narHash) verbatim!
            let head_is_immutable = head_meta
                .as_ref()
                .is_some_and(|m| m.immutable_url.is_some() || m.final_url != probe_url);
            if old_hash.is_some()
                && old_url.as_deref() == Some(head_url.as_str())
                && (head_is_immutable
                    || (head_lm.is_some() && head_lm == old_lm)
                    || (head_rev.is_some() && head_rev == old_rev))
                && (head_rev.is_none() || head_rev == old_rev)
            {
                let kept = old_locked.cloned().unwrap_or_default();
                let display_rev = kept.rev.clone().or_else(|| kept.nar_hash.clone());
                let row = InputDiffRow {
                    name: name.to_owned(),
                    kind: "tarball".to_owned(),
                    old_rev: old_rev.or(old_hash),
                    new_rev: display_rev,
                    old_last_modified: old_lm,
                    new_last_modified: kept.last_modified,
                    status: InputChangeStatus::UpToDate,
                    uploaded_to_store: false,
                    summary: Some(head_url),
                };
                return Ok(ResolvedNativeInput {
                    node_name: name.to_owned(),
                    new_locked: kept,
                    row,
                    child_lock: None,
                });
            }

            if dry_run {
                let changed = old_locked.is_none()
                    || old_url.as_deref() != Some(head_url.as_str())
                    || (head_rev.is_some() && head_rev != old_rev);
                let status = if old_locked.is_none() {
                    InputChangeStatus::Locked
                } else if changed {
                    InputChangeStatus::Updated
                } else {
                    InputChangeStatus::UpToDate
                };
                let effective_rev = head_rev
                    .clone()
                    .or_else(|| if !changed { old_rev.clone() } else { None });
                let effective_lm = head_lm.or(old_lm);
                let new_locked = LockRef {
                    kind: "tarball".to_owned(),
                    dir: effective.dir.clone(),
                    url: Some(head_url.clone()),
                    rev: effective_rev.clone(),
                    nar_hash: old_hash.clone(),
                    last_modified: effective_lm,
                    ..LockRef::default()
                };
                let row = InputDiffRow {
                    name: name.to_owned(),
                    kind: "tarball".to_owned(),
                    old_rev: old_rev.or(old_hash),
                    new_rev: effective_rev.or_else(|| Some(head_url.clone())),
                    old_last_modified: old_lm,
                    new_last_modified: effective_lm,
                    status,
                    uploaded_to_store: false,
                    summary: Some(head_url),
                };
                return Ok(ResolvedNativeInput {
                    node_name: name.to_owned(),
                    new_locked,
                    row,
                    child_lock: None,
                });
            }

            // 2. Download tarball (re-capturing redirect Link/Last-Modified headers in case HEAD failed).
            let art = download_hash_and_upload(
                idx,
                name,
                probe_url,
                None,
                effective.dir.as_deref(),
                is_flake,
                store_override,
                cfg,
            )?;

            let (final_url, link_rev, link_lm, _link_nar) =
                if let Some(ref imm) = art.http_meta.immutable_url {
                    parse_immutable_link_url(imm)
                } else if let Some(ref hm) = head_meta
                    && let Some(ref imm) = hm.immutable_url
                {
                    parse_immutable_link_url(imm)
                } else {
                    (art.http_meta.final_url.clone(), None, None, None)
                };

            let header_lm = art
                .http_meta
                .last_modified
                .as_deref()
                .and_then(|s| parse_http_date_utc(s).ok())
                .or(head_lm);

            let same_url = old_url.as_deref() == Some(final_url.as_str());
            let same_hash = old_hash.as_deref() == Some(art.nar_sri.as_str());

            // Preserve existing `rev` and `lastModified` whenever content & URL are unchanged!
            if same_url && same_hash && (link_rev.is_none() || link_rev == old_rev) {
                let kept = old_locked.cloned().unwrap_or_default();
                let display_rev = kept.rev.clone().or_else(|| kept.nar_hash.clone());
                let row = InputDiffRow {
                    name: name.to_owned(),
                    kind: "tarball".to_owned(),
                    old_rev: old_rev.or(old_hash),
                    new_rev: display_rev,
                    old_last_modified: old_lm,
                    new_last_modified: kept.last_modified,
                    status: InputChangeStatus::UpToDate,
                    uploaded_to_store: art.uploaded,
                    summary: Some(final_url),
                };
                return Ok(ResolvedNativeInput {
                    node_name: name.to_owned(),
                    new_locked: kept,
                    row,
                    child_lock: None,
                });
            }

            let resolved_rev = link_rev
                .or(head_rev)
                .or_else(|| if same_hash { old_rev.clone() } else { None });
            let resolved_lm = link_lm
                .or(header_lm)
                .or(art.max_mtime)
                .or(old_lm)
                .unwrap_or_else(|| {
                    SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_secs() as i64)
                        .unwrap_or(0)
                });

            let status = if old_locked.is_none() {
                InputChangeStatus::Locked
            } else if same_hash && same_url {
                InputChangeStatus::UpToDate
            } else {
                InputChangeStatus::Updated
            };

            let new_locked = LockRef {
                kind: "tarball".to_owned(),
                dir: effective.dir.clone(),
                url: Some(final_url.clone()),
                rev: resolved_rev.clone(),
                nar_hash: Some(art.nar_sri.clone()),
                last_modified: Some(resolved_lm),
                ..LockRef::default()
            };
            let row = InputDiffRow {
                name: name.to_owned(),
                kind: "tarball".to_owned(),
                old_rev: old_rev.or(old_hash),
                new_rev: resolved_rev.or(Some(art.nar_sri)),
                old_last_modified: old_lm,
                new_last_modified: Some(resolved_lm),
                status,
                uploaded_to_store: art.uploaded,
                summary: Some(final_url),
            };
            Ok(ResolvedNativeInput {
                node_name: name.to_owned(),
                new_locked,
                row,
                child_lock: art.child_lock,
            })
        }
        other => Err(format!(
            "unsupported flake input type '{other}' for input '{name}'"
        )),
    }
}

fn curl_get_json(url: &str, auth_header: Option<&str>) -> Result<JsonValue, String> {
    let mut hdrs: Vec<(&str, &str)> = vec![("Accept", "application/json")];
    if let Some(hdr) = auth_header
        && let Some(pair) = jix_vm::http::split_header_line(hdr)
    {
        hdrs.push(pair);
    }
    let resp = jix_vm::http::get_bytes(url, &hdrs, Some(std::time::Duration::from_secs(45)))
        .map_err(|e| format!("HTTP GET '{url}' failed: {e}"))?;
    if !(200..300).contains(&resp.status) {
        let body = String::from_utf8_lossy(&resp.body);
        return Err(format!(
            "HTTP GET '{url}' failed (HTTP {}): {}",
            resp.status,
            body.trim()
        ));
    }
    serde_json::from_slice(&resp.body)
        .map_err(|e| format!("invalid JSON response from '{url}': {e}"))
}

fn fetch_github_commit(
    host: &str,
    owner: &str,
    repo: &str,
    ref_or_rev: Option<&str>,
    token: Option<&str>,
) -> Result<ResolvedCommit, String> {
    let target_ref = ref_or_rev.unwrap_or("HEAD");
    let api_url = if host == "github.com" {
        format!("https://api.github.com/repos/{owner}/{repo}/commits/{target_ref}")
    } else {
        format!("https://{host}/api/v3/repos/{owner}/{repo}/commits/{target_ref}")
    };
    let auth = token.map(|t| format!("Authorization: Bearer {t}"));
    let json = curl_get_json(&api_url, auth.as_deref())?;
    parse_github_commit_json(&json)
}

/// Parse a GitHub `/repos/{owner}/{repo}/commits/{ref}` API JSON payload.
pub fn parse_github_commit_json(json: &JsonValue) -> Result<ResolvedCommit, String> {
    let sha = json
        .get("sha")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "GitHub commit response missing 'sha'".to_owned())?;
    let date_str = json
        .pointer("/commit/committer/date")
        .or_else(|| json.pointer("/commit/author/date"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "GitHub commit response missing commit date".to_owned())?;
    let last_modified = parse_iso8601_utc(date_str)?;
    let summary = json
        .pointer("/commit/message")
        .and_then(|v| v.as_str())
        .and_then(|m| m.lines().next())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    Ok(ResolvedCommit {
        rev: sha.to_owned(),
        last_modified,
        summary,
    })
}

fn percent_encode_project(owner: &str, repo: &str) -> String {
    format!("{owner}/{repo}").replace('/', "%2F")
}

fn fetch_gitlab_commit(
    host: &str,
    owner: &str,
    repo: &str,
    ref_or_rev: Option<&str>,
    token: Option<&str>,
) -> Result<ResolvedCommit, String> {
    let encoded = percent_encode_project(owner, repo);
    let target_ref = ref_or_rev.unwrap_or("HEAD");
    let api_url =
        format!("https://{host}/api/v4/projects/{encoded}/repository/commits/{target_ref}");
    let auth = token.map(|t| format!("PRIVATE-TOKEN: {t}"));
    let json = curl_get_json(&api_url, auth.as_deref())?;
    parse_gitlab_commit_json(&json)
}

/// Parse a GitLab `/api/v4/projects/{id}/repository/commits/{ref}` API JSON payload.
pub fn parse_gitlab_commit_json(json: &JsonValue) -> Result<ResolvedCommit, String> {
    let id = json
        .get("id")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| "GitLab commit response missing 'id'".to_owned())?;
    let date_str = json
        .get("committed_date")
        .or_else(|| json.get("created_at"))
        .and_then(|v| v.as_str())
        .ok_or_else(|| "GitLab commit response missing 'committed_date'".to_owned())?;
    let last_modified = parse_iso8601_utc(date_str)?;
    let summary = json
        .get("title")
        .or_else(|| json.get("message"))
        .and_then(|v| v.as_str())
        .and_then(|m| m.lines().next())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty());
    Ok(ResolvedCommit {
        rev: id.to_owned(),
        last_modified,
        summary,
    })
}

fn fetch_sourcehut_commit(
    host: &str,
    owner: &str,
    repo: &str,
    ref_or_rev: Option<&str>,
) -> Result<ResolvedCommit, String> {
    if let Some(r) = ref_or_rev
        && r.len() == 40
        && r.bytes().all(|b| b.is_ascii_hexdigit())
    {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        return Ok(ResolvedCommit {
            rev: r.to_ascii_lowercase(),
            last_modified: now,
            summary: None,
        });
    }
    let repo_url = format!("https://{host}/{owner}/{repo}");
    let target = ref_or_rev.unwrap_or("HEAD");
    let out = Command::new("git")
        .args(["ls-remote", &repo_url, target])
        .output()
        .map_err(|e| format!("failed to run `git ls-remote` for '{repo_url}': {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!(
            "`git ls-remote {repo_url} {target}` failed: {}",
            stderr.trim()
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let rev = stdout
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().next())
        .filter(|s| s.len() >= 7 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| format!("could not resolve ref '{target}' from '{repo_url}'"))?;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    Ok(ResolvedCommit {
        rev: rev.to_owned(),
        last_modified: now,
        summary: None,
    })
}

struct DownloadedArtifact {
    nar_sri: String,
    uploaded: bool,
    http_meta: jix_vm::http::DownloadMetadata,
    max_mtime: Option<i64>,
    child_lock: Option<FlakeLockFile>,
}

/// Download a tarball URL via `jix_vm::http`, unpack to a temp dir, compute canonical NAR SRI
/// hash (`jix_vm::nar`), read any nested `flake.lock`, and upload to `/nix/store` via
/// `NixDaemonClient::add_path_to_store` (skipping upload if already valid in `/nix/store`!).
#[allow(clippy::too_many_arguments)]
fn download_hash_and_upload(
    idx: usize,
    name: &str,
    url: &str,
    auth_header: Option<&str>,
    subdir: Option<&str>,
    is_flake: bool,
    store_override: Option<&str>,
    cfg: &JixConfig,
) -> Result<DownloadedArtifact, String> {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_root = std::env::temp_dir().join(format!(
        "jix-flake-upd-{}-{idx}-{nonce}",
        std::process::id()
    ));
    let archive_path = tmp_root.join("archive.tar");
    let extract_dir = tmp_root.join("unpack");
    std::fs::create_dir_all(&extract_dir)
        .map_err(|e| format!("failed to create temp dir '{}': {e}", extract_dir.display()))?;

    let result = (|| {
        let mut hdrs: Vec<(&str, &str)> = Vec::new();
        if let Some(hdr) = auth_header
            && let Some(pair) = jix_vm::http::split_header_line(hdr)
        {
            hdrs.push(pair);
        }
        let http_meta = jix_vm::http::get_to_file_with_metadata_retry(
            url,
            &hdrs,
            &archive_path,
            Some(std::time::Duration::from_secs(300)),
            2,
        )
        .map_err(|e| format!("failed to download '{name}' from '{url}': {e}"))?;

        // Unpack archive in pure Rust for `.tar.zst`/`.tar.gz`/`.tar` (zero external `tar`/`zstd`),
        // falling back to `tar -xf` / `unzip` only for `.tar.xz`, `.tar.bz2`, and `.zip`.
        extract_archive_to_dir(&http_meta.final_url, &archive_path, &extract_dir)
            .map_err(|e| format!("failed to unpack archive for '{name}' from '{url}': {e}"))?;

        // Strip single top-level directory (matching upstream Nix `fetchTarball` / flake input layout).
        let source_root = strip_single_top_dir(&extract_dir);
        let max_mtime = max_tree_mtime(&source_root);
        let child_lock = if is_flake {
            let lock_file = match subdir {
                Some(d) if !d.is_empty() => source_root.join(d).join("flake.lock"),
                _ => source_root.join("flake.lock"),
            };
            std::fs::read_to_string(&lock_file)
                .ok()
                .and_then(|s| serde_json::from_str::<FlakeLockFile>(&s).ok())
        } else {
            None
        };

        let nar_hex = nar_sha256_hex_filtered(&source_root, None)
            .map_err(|e| format!("failed to compute NAR hash for '{name}': {e}"))?;
        let nar_sri = convert_hash(&nar_hex, Some("sha256"), "sri")?;
        let expected_store_path = compute_nar_store_path(&source_root, Some("source"))
            .map_err(|e| format!("failed to compute store path for '{name}': {e}"))?;

        let mut uploaded = false;
        if let Ok(mut client) = NixDaemonClient::connect_configured(store_override, cfg) {
            let already_valid = client.is_valid_path(&expected_store_path).unwrap_or(false);
            if !already_valid {
                client
                    .add_path_to_store("source", &source_root, None, true)
                    .map_err(|e| {
                        format!("failed to upload '{name}' to /nix/store via nix-daemon: {e}")
                    })?;
                uploaded = true;
            }
        }

        Ok(DownloadedArtifact {
            nar_sri,
            uploaded,
            http_meta,
            max_mtime,
            child_lock,
        })
    })();

    let _ = std::fs::remove_dir_all(&tmp_root);
    result
}

fn max_tree_mtime(root: &Path) -> Option<i64> {
    let mut max_ts: Option<i64> = None;
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            if let Ok(meta) = std::fs::symlink_metadata(&path) {
                if let Ok(mod_t) = meta.modified()
                    && let Ok(dur) = mod_t.duration_since(UNIX_EPOCH)
                {
                    let secs = dur.as_secs() as i64;
                    max_ts = Some(max_ts.map_or(secs, |cur| cur.max(secs)));
                }
                if meta.file_type().is_dir() {
                    stack.push(path);
                }
            }
        }
    }
    max_ts
}

fn strip_single_top_dir(dir: &Path) -> PathBuf {
    if let Ok(rd) = std::fs::read_dir(dir) {
        let entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
        if entries.len() == 1 && entries[0].is_dir() {
            return entries[0].clone();
        }
    }
    dir.to_path_buf()
}

/// Parse an RFC 3339 / ISO 8601 UTC (or fixed offset) timestamp like `"2025-02-10T14:23:01Z"` or
/// `"2025-02-10T16:23:01+02:00"` into Unix epoch seconds (pure Rust, zero external crates).
pub fn parse_iso8601_utc(raw: &str) -> Result<i64, String> {
    let s = raw.trim();
    if s.len() < 19 {
        return Err(format!("invalid ISO 8601 timestamp '{raw}'"));
    }
    let year: i64 = s[0..4]
        .parse()
        .map_err(|_| format!("invalid year in '{raw}'"))?;
    let month: u32 = s[5..7]
        .parse()
        .map_err(|_| format!("invalid month in '{raw}'"))?;
    let day: u32 = s[8..10]
        .parse()
        .map_err(|_| format!("invalid day in '{raw}'"))?;
    let hour: i64 = s[11..13]
        .parse()
        .map_err(|_| format!("invalid hour in '{raw}'"))?;
    let min: i64 = s[14..16]
        .parse()
        .map_err(|_| format!("invalid minute in '{raw}'"))?;
    let sec: i64 = s[17..19]
        .parse()
        .map_err(|_| format!("invalid second in '{raw}'"))?;

    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&min)
        || !(0..=60).contains(&sec)
    {
        return Err(format!("out-of-range timestamp '{raw}'"));
    }

    // Parse optional fractional seconds and timezone (`Z` or `+HH:MM` / `-HH:MM`).
    let mut rest = &s[19..];
    if let Some(after_dot) = rest.strip_prefix('.') {
        let digits_end = after_dot
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after_dot.len());
        rest = &after_dot[digits_end..];
    }
    let tz_offset_secs: i64 = if rest.is_empty() || rest == "Z" || rest == "z" {
        0
    } else if (rest.starts_with('+') || rest.starts_with('-')) && rest.len() >= 6 {
        let sign = if rest.starts_with('+') { 1 } else { -1 };
        let tz_h: i64 = rest[1..3]
            .parse()
            .map_err(|_| format!("invalid tz hour in '{raw}'"))?;
        let tz_m_slice = if rest.as_bytes()[3] == b':' {
            &rest[4..6]
        } else {
            &rest[3..5]
        };
        let tz_m: i64 = tz_m_slice
            .parse()
            .map_err(|_| format!("invalid tz minute in '{raw}'"))?;
        sign * (tz_h * 3600 + tz_m * 60)
    } else {
        0
    };

    let days = days_from_civil(year, month, day);
    Ok(days * 86_400 + hour * 3600 + min * 60 + sec - tz_offset_secs)
}

/// Parse an HTTP-date (`Last-Modified`) header in RFC 7231 IMF-fixdate (`"Thu, 10 Dec 2026 14:00:29 GMT"`),
/// RFC 850 (`"Thursday, 10-Dec-26 14:00:29 GMT"`), or ANSI C `asctime()` (`"Thu Dec 10 14:00:29 2026"`)
/// into Unix epoch seconds (pure Rust, zero external crates).
pub fn parse_http_date_utc(raw: &str) -> Result<i64, String> {
    fn parse_month(m: &str) -> Option<u32> {
        match m.to_ascii_lowercase().as_str() {
            "jan" => Some(1),
            "feb" => Some(2),
            "mar" => Some(3),
            "apr" => Some(4),
            "may" => Some(5),
            "jun" => Some(6),
            "jul" => Some(7),
            "aug" => Some(8),
            "sep" => Some(9),
            "oct" => Some(10),
            "nov" => Some(11),
            "dec" => Some(12),
            _ => None,
        }
    }
    fn parse_hms(t: &str) -> Option<(i64, i64, i64)> {
        let mut p = t.split(':');
        let h: i64 = p.next()?.parse().ok()?;
        let m: i64 = p.next()?.parse().ok()?;
        let s: i64 = p.next()?.parse().ok()?;
        if (0..=23).contains(&h) && (0..=59).contains(&m) && (0..=60).contains(&s) {
            Some((h, m, s))
        } else {
            None
        }
    }

    let trimmed = raw.trim();
    let without_dow = trimmed
        .split_once(',')
        .map(|(_, rest)| rest.trim())
        .unwrap_or(trimmed);
    let tokens: Vec<&str> = without_dow.split_whitespace().collect();

    let (year, month, day, hour, min, sec) = if tokens.len() >= 4 && tokens[3].contains(':') {
        // IMF-fixdate: "10 Dec 2026 14:00:29 GMT"
        let day: u32 = tokens[0]
            .parse()
            .map_err(|_| format!("invalid HTTP date day in '{raw}'"))?;
        let month =
            parse_month(tokens[1]).ok_or_else(|| format!("invalid HTTP date month in '{raw}'"))?;
        let year: i64 = tokens[2]
            .parse()
            .map_err(|_| format!("invalid HTTP date year in '{raw}'"))?;
        let (h, m, s) =
            parse_hms(tokens[3]).ok_or_else(|| format!("invalid HTTP date time in '{raw}'"))?;
        (year, month, day, h, m, s)
    } else if tokens.len() >= 2 && tokens[0].contains('-') && tokens[1].contains(':') {
        // RFC 850: "10-Dec-26 14:00:29 GMT"
        let dparts: Vec<&str> = tokens[0].split('-').collect();
        if dparts.len() != 3 {
            return Err(format!("invalid RFC 850 HTTP date '{raw}'"));
        }
        let day: u32 = dparts[0]
            .parse()
            .map_err(|_| format!("invalid HTTP date day in '{raw}'"))?;
        let month =
            parse_month(dparts[1]).ok_or_else(|| format!("invalid HTTP date month in '{raw}'"))?;
        let y2: i64 = dparts[2]
            .parse()
            .map_err(|_| format!("invalid HTTP date year in '{raw}'"))?;
        let year = if y2 < 70 { 2000 + y2 } else { 1900 + y2 };
        let (h, m, s) =
            parse_hms(tokens[1]).ok_or_else(|| format!("invalid HTTP date time in '{raw}'"))?;
        (year, month, day, h, m, s)
    } else if tokens.len() >= 5 && tokens[3].contains(':') {
        // ANSI C asctime: "Thu Dec 10 14:00:29 2026"
        let month =
            parse_month(tokens[1]).ok_or_else(|| format!("invalid HTTP date month in '{raw}'"))?;
        let day: u32 = tokens[2]
            .parse()
            .map_err(|_| format!("invalid HTTP date day in '{raw}'"))?;
        let (h, m, s) =
            parse_hms(tokens[3]).ok_or_else(|| format!("invalid HTTP date time in '{raw}'"))?;
        let year: i64 = tokens[4]
            .parse()
            .map_err(|_| format!("invalid HTTP date year in '{raw}'"))?;
        (year, month, day, h, m, s)
    } else {
        return Err(format!("unrecognized HTTP date '{raw}'"));
    };

    if !(1..=31).contains(&day) {
        return Err(format!("out-of-range day in HTTP date '{raw}'"));
    }
    let days = days_from_civil(year, month, day);
    Ok(days * 86_400 + hour * 3600 + min * 60 + sec)
}

/// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

/// Parse a flake input URL string (e.g. `github:NixOS/nixpkgs/nixos-unstable`,
/// `gitlab:owner/repo?ref=main`, `sourcehut:~user/repo`, `https://.../foo.tar.gz`) into a `LockRef`.
pub fn parse_flake_input_url(raw: &str) -> Result<LockRef, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("empty flake input URL".to_owned());
    }
    let (base, query) = trimmed.split_once('?').unwrap_or((trimmed, ""));
    let mut params: BTreeMap<String, String> = BTreeMap::new();
    for kv in query.split('&').filter(|s| !s.is_empty()) {
        if let Some((k, v)) = kv.split_once('=') {
            params.insert(k.to_owned(), v.to_owned());
        }
    }

    if let Some(rest) = base.strip_prefix("github:") {
        return parse_forge_shorthand("github", rest, &params);
    }
    if let Some(rest) = base.strip_prefix("gitlab:") {
        return parse_forge_shorthand("gitlab", rest, &params);
    }
    if let Some(rest) = base.strip_prefix("sourcehut:") {
        return parse_forge_shorthand("sourcehut", rest, &params);
    }
    if let Some(rest) = base.strip_prefix("tarball+") {
        return Ok(LockRef {
            kind: "tarball".to_owned(),
            url: Some(if query.is_empty() {
                rest.to_owned()
            } else {
                format!("{rest}?{query}")
            }),
            dir: params.get("dir").cloned(),
            ..LockRef::default()
        });
    }
    if base.starts_with("https://") || base.starts_with("http://") {
        return Ok(LockRef {
            kind: "tarball".to_owned(),
            url: Some(trimmed.to_owned()),
            dir: params.get("dir").cloned(),
            ..LockRef::default()
        });
    }
    if base.starts_with("git+") {
        return Ok(LockRef {
            kind: "git".to_owned(),
            url: Some(trimmed.to_owned()),
            ..LockRef::default()
        });
    }
    if base.starts_with("hg+") {
        return Ok(LockRef {
            kind: "hg".to_owned(),
            url: Some(trimmed.to_owned()),
            ..LockRef::default()
        });
    }
    if base.starts_with("svn+") {
        return Ok(LockRef {
            kind: "svn".to_owned(),
            url: Some(trimmed.to_owned()),
            ..LockRef::default()
        });
    }
    if base.starts_with("path:") || base.starts_with('/') || base.starts_with("./") {
        return Ok(LockRef {
            kind: "path".to_owned(),
            url: Some(trimmed.to_owned()),
            ..LockRef::default()
        });
    }
    // Indirect flake registry reference (e.g. `nixpkgs` or `nixpkgs/nixos-unstable`)
    if !base.contains(':') {
        let (id, git_ref) = match base.split_once('/') {
            Some((i, r)) if !r.is_empty() => (i, Some(r.to_owned())),
            _ => (base, params.get("ref").cloned()),
        };
        return Ok(LockRef {
            kind: "indirect".to_owned(),
            id: Some(id.to_owned()),
            git_ref,
            rev: params.get("rev").cloned(),
            ..LockRef::default()
        });
    }

    Err(format!("unsupported URL scheme in '{raw}'"))
}

fn parse_forge_shorthand(
    kind: &str,
    rest: &str,
    params: &BTreeMap<String, String>,
) -> Result<LockRef, String> {
    let parts: Vec<&str> = rest.trim_matches('/').split('/').collect();
    if parts.len() < 2 || parts[0].is_empty() || parts[1].is_empty() {
        return Err(format!("invalid {kind} reference '{kind}:{rest}'"));
    }
    let owner = parts[0].to_owned();
    let repo = parts[1].to_owned();
    let mut git_ref = params.get("ref").cloned();
    let mut rev = params.get("rev").cloned();

    if parts.len() >= 3 {
        let tail = parts[2..].join("/");
        if tail.len() == 40 && tail.bytes().all(|b| b.is_ascii_hexdigit()) {
            rev = Some(tail.to_ascii_lowercase());
        } else if !tail.is_empty() {
            git_ref = Some(tail);
        }
    }

    Ok(LockRef {
        kind: kind.to_owned(),
        owner: Some(owner),
        repo: Some(repo),
        git_ref,
        rev,
        host: params.get("host").cloned(),
        dir: params.get("dir").cloned(),
        ..LockRef::default()
    })
}

/// Statically extract declared `inputs` from a `flake.nix` source string using `jix_syntax::parse`.
pub fn parse_flake_nix_inputs(src: &str) -> BTreeMap<String, DeclaredInput> {
    let Ok(ast) = parse(src) else {
        return BTreeMap::new();
    };
    let mut out: BTreeMap<String, DeclaredInput> = BTreeMap::new();
    let Expr::AttrSet { bindings, .. } = ast.expr(ast.root) else {
        return out;
    };
    for binding in ast.bindings(bindings) {
        let Binding::Attr { path, value, .. } = *binding else {
            continue;
        };
        let Some(segs) = static_attr_path(&ast, src, path) else {
            continue;
        };
        if segs.first().map(String::as_str) != Some("inputs") {
            continue;
        }
        collect_input_path(&ast, src, &segs[1..], value, &mut out);
    }
    out
}

fn collect_input_path(
    ast: &Ast,
    src: &str,
    segs: &[String],
    val: ExprId,
    out: &mut BTreeMap<String, DeclaredInput>,
) {
    match segs {
        [] => {
            if let Expr::AttrSet { bindings, .. } = ast.expr(val) {
                for b in ast.bindings(bindings) {
                    if let Binding::Attr { path, value, .. } = *b
                        && let Some(child_segs) = static_attr_path(ast, src, path)
                    {
                        collect_input_path(ast, src, &child_segs, value, out);
                    }
                }
            }
        }
        [name] => {
            if let Some(s) = static_string_expr(ast, src, val) {
                out.entry(name.clone()).or_default().url = Some(s);
            } else if let Expr::AttrSet { bindings, .. } = ast.expr(val) {
                let _ = out.entry(name.clone()).or_default();
                for b in ast.bindings(bindings) {
                    if let Binding::Attr { path, value, .. } = *b
                        && let Some(sub) = static_attr_path(ast, src, path)
                    {
                        let mut combined = Vec::with_capacity(1 + sub.len());
                        combined.push(name.clone());
                        combined.extend(sub);
                        collect_input_path(ast, src, &combined, value, out);
                    }
                }
            }
        }
        [name, field] => {
            let entry = out.entry(name.clone()).or_default();
            match field.as_str() {
                "url" => {
                    if let Some(s) = static_string_expr(ast, src, val) {
                        entry.url = Some(s);
                    }
                }
                "flake" => {
                    if let Expr::Ident(span) = ast.expr(val) {
                        let txt = &src[span.start as usize..span.end as usize];
                        if txt == "false" {
                            entry.flake = Some(false);
                        } else if txt == "true" {
                            entry.flake = Some(true);
                        }
                    }
                }
                "follows" => {
                    if let Some(s) = static_string_expr(ast, src, val) {
                        entry.follows = Some(s.split('/').map(str::to_owned).collect());
                    }
                }
                "inputs" => {
                    if let Expr::AttrSet { bindings, .. } = ast.expr(val) {
                        for b in ast.bindings(bindings) {
                            if let Binding::Attr { path, value, .. } = *b
                                && let Some(sub) = static_attr_path(ast, src, path)
                            {
                                let mut combined = vec![name.clone(), "inputs".to_owned()];
                                combined.extend(sub);
                                collect_input_path(ast, src, &combined, value, out);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        [name, mid, sub_input, leaf] if mid == "inputs" && leaf == "follows" => {
            if let Some(s) = static_string_expr(ast, src, val) {
                out.entry(name.clone())
                    .or_default()
                    .input_follows
                    .insert(sub_input.clone(), s.split('/').map(str::to_owned).collect());
            }
        }
        [name, mid, sub_input] if mid == "inputs" => {
            if let Expr::AttrSet { bindings, .. } = ast.expr(val) {
                for b in ast.bindings(bindings) {
                    if let Binding::Attr { path, value, .. } = *b
                        && let Some(sub) = static_attr_path(ast, src, path)
                        && sub == ["follows"]
                        && let Some(s) = static_string_expr(ast, src, value)
                    {
                        out.entry(name.clone())
                            .or_default()
                            .input_follows
                            .insert(sub_input.clone(), s.split('/').map(str::to_owned).collect());
                    }
                }
            }
        }
        _ => {}
    }
}

fn static_attr_path(ast: &Ast, src: &str, range: jix_syntax::Range) -> Option<Vec<String>> {
    let mut out = Vec::new();
    for seg in ast.attr_segments(range) {
        match *seg {
            AttrSegment::Ident(sp) => out.push(src[sp.start as usize..sp.end as usize].to_owned()),
            AttrSegment::String { parts, .. } => {
                out.push(static_string_parts(ast, parts)?);
            }
            AttrSegment::Dynamic { .. } => return None,
        }
    }
    Some(out)
}

fn static_string_expr(ast: &Ast, src: &str, expr: ExprId) -> Option<String> {
    match ast.expr(expr) {
        Expr::String(parts) => static_string_parts(ast, parts),
        Expr::Uri(sp) => Some(src[sp.start as usize..sp.end as usize].to_owned()),
        _ => None,
    }
}

fn static_string_parts(ast: &Ast, parts: jix_syntax::Range) -> Option<String> {
    let mut out = String::new();
    for p in ast.string_parts(parts) {
        match *p {
            StringPart::Literal(sid) => out.push_str(ast.str(sid)),
            StringPart::Interp(_) => return None,
        }
    }
    Some(out)
}

/// Format a relative age delta between two Unix timestamps (e.g. `"+2d newer"`, `"+5h newer"`,
/// `"-1d older"`, `"same time"`).
pub fn format_age_delta(old_ts: Option<i64>, new_ts: Option<i64>) -> String {
    let (Some(old), Some(new)) = (old_ts, new_ts) else {
        return String::new();
    };
    let diff = new - old;
    if diff == 0 {
        return "same time".to_owned();
    }
    let (sign, word) = if diff > 0 {
        ("+", "newer")
    } else {
        ("-", "older")
    };
    let abs = diff.unsigned_abs();
    if abs >= 86_400 {
        format!("{sign}{}d {word}", abs / 86_400)
    } else if abs >= 3_600 {
        format!("{sign}{}h {word}", abs / 3_600)
    } else if abs >= 60 {
        format!("{sign}{}m {word}", abs / 60)
    } else {
        format!("{sign}{abs}s {word}")
    }
}

fn short_rev(rev: &str) -> &str {
    if rev.len() >= 7 && rev.bytes().all(|b| b.is_ascii_hexdigit()) {
        &rev[..7]
    } else if rev.len() > 20 {
        &rev[..20]
    } else {
        rev
    }
}

/// Format the crisp flake input diff table for terminal output.
pub fn format_input_diff_table(rows: &[InputDiffRow], dry_run: bool, use_color: bool) -> String {
    let (bold, green, cyan, yellow, dim, reset) = if use_color {
        (
            "\x1b[1m", "\x1b[32m", "\x1b[36m", "\x1b[33m", "\x1b[2m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "")
    };

    let mut out = String::new();
    let header_tag = if dry_run { " (dry-run)" } else { "" };
    let _ = writeln!(out, "{bold}Flake Input Changes{header_tag}:{reset}");

    let updated = rows
        .iter()
        .filter(|r| r.status == InputChangeStatus::Updated)
        .count();
    let locked = rows
        .iter()
        .filter(|r| r.status == InputChangeStatus::Locked)
        .count();
    let unchanged = rows
        .iter()
        .filter(|r| r.status == InputChangeStatus::UpToDate)
        .count();

    for row in rows {
        match row.status {
            InputChangeStatus::Updated => {
                let old_s = row.old_rev.as_deref().map(short_rev).unwrap_or("none");
                let new_s = row.new_rev.as_deref().map(short_rev).unwrap_or("none");
                let delta = format_age_delta(row.old_last_modified, row.new_last_modified);
                let delta_str = if delta.is_empty() {
                    String::new()
                } else {
                    format!(" {cyan}({delta}){reset}")
                };
                let _ = writeln!(
                    out,
                    "  {green}↑{reset} {bold}{}{reset}: {yellow}{old_s}{reset} -> {green}{new_s}{reset}{delta_str}",
                    row.name
                );
            }
            InputChangeStatus::Locked => {
                let new_s = row.new_rev.as_deref().map(short_rev).unwrap_or("none");
                let _ = writeln!(
                    out,
                    "  {green}+{reset} {bold}{}{reset}: {dim}<unlocked>{reset} -> {green}{new_s}{reset} {cyan}(locked){reset}",
                    row.name
                );
            }
            InputChangeStatus::UpToDate => {
                let cur_s = row.new_rev.as_deref().map(short_rev).unwrap_or("none");
                let _ = writeln!(
                    out,
                    "  {dim}· {}:{reset} {dim}{cur_s} (up to date){reset}",
                    row.name
                );
            }
        }
    }

    let _ = writeln!(
        out,
        "\n{dim}Summary: {updated} updated, {locked} locked, {unchanged} up to date{reset}{}",
        if dry_run {
            " (dry-run: flake.lock not modified)"
        } else {
            ""
        }
    );
    out
}

fn invoke_nix_flake_update(flake_dir: &Path, inputs: &[String]) -> ExitCode {
    let mut cmd = Command::new("nix");
    cmd.args([
        "--extra-experimental-features",
        "nix-command flakes",
        "flake",
        "update",
    ]);
    for inp in inputs {
        cmd.arg(inp);
    }
    cmd.current_dir(flake_dir);

    match cmd.status() {
        Ok(st) if st.success() => ExitCode::SUCCESS,
        Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("error: failed to run `nix flake update`: {e}");
            ExitCode::FAILURE
        }
    }
}

fn invoke_nix_flake_lock(flake_dir: &Path) -> ExitCode {
    let mut cmd = Command::new("nix");
    cmd.args([
        "--extra-experimental-features",
        "nix-command flakes",
        "flake",
        "lock",
    ]);
    cmd.current_dir(flake_dir);

    match cmd.status() {
        Ok(st) if st.success() => ExitCode::SUCCESS,
        Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("error: failed to run `nix flake lock`: {e}");
            ExitCode::FAILURE
        }
    }
}

fn apply_opts(vm: &mut Vm, store_override: Option<&str>, options: &[(String, String)]) {
    if let Some(s) = store_override {
        vm.config.store = Some(s.to_owned());
    }
    for (k, v) in options {
        vm.config.apply_option(k, v);
    }
}

/// Resolve the target attribute path for `--why-changed`, defaulting to
/// `packages.<sys>.default`, then first `packages.<sys>.*`, then first `checks.<sys>.*`,
/// then `devShells.<sys>.default`.
fn resolve_target_attr(
    vm: &mut Vm,
    flake_ref: &str,
    sys: &str,
    explicit: Option<&str>,
) -> Result<String, String> {
    if let Some(attr) = explicit
        && !attr.trim().is_empty()
    {
        return Ok(attr.trim().to_owned());
    }

    let fl = eval_flake(vm, flake_ref, jix_syntax::Span::default(), 0)
        .map_err(|e| format!("failed to evaluate flake '{flake_ref}': {e}"))?;

    let pkg_names = nested_attr_names(vm, fl, &["packages", sys]);
    if pkg_names.iter().any(|n| n == "default") {
        return Ok(format!("packages.{sys}.default"));
    }
    if let Some(first) = pkg_names.first() {
        return Ok(format!("packages.{sys}.{first}"));
    }

    let check_names = nested_attr_names(vm, fl, &["checks", sys]);
    if let Some(first) = check_names.first() {
        return Ok(format!("checks.{sys}.{first}"));
    }

    let shell_names = nested_attr_names(vm, fl, &["devShells", sys]);
    if shell_names.iter().any(|n| n == "default") {
        return Ok(format!("devShells.{sys}.default"));
    }
    if let Some(first) = shell_names.first() {
        return Ok(format!("devShells.{sys}.{first}"));
    }

    Err(format!(
        "could not auto-detect a target derivation under packages.{sys} / checks.{sys} / devShells.{sys}; pass `--target-attr <attr>`"
    ))
}

fn eval_attr_drv_path(vm: &mut Vm, flake_ref: &str, attr_path: &str) -> Result<String, String> {
    let inst = Installable {
        flake_ref: flake_ref.to_owned(),
        attr_path: Some(attr_path.to_owned()),
    };
    let val = eval_installable(vm, &inst, true).map_err(|e| e.to_string())?;
    let val = vm.force(val).map_err(|e| e.to_string())?;
    let Some(aid) = val.as_attrset() else {
        return Err(format!(
            "attribute '{attr_path}' evaluated to {}, expected a derivation attrset",
            val.type_name()
        ));
    };
    let drv_sym = vm.interner.intern("drvPath");
    let drv_v = vm
        .heap
        .attrset_get(aid, drv_sym)
        .ok_or_else(|| format!("attribute '{attr_path}' has no 'drvPath'"))?;
    let drv_v = vm.force(drv_v).map_err(|e| e.to_string())?;
    vm.heap
        .get_string(drv_v, &vm.interner)
        .map(|(sid, _)| vm.interner.resolve(sid).to_owned())
        .ok_or_else(|| "'drvPath' is not a string".to_owned())
}

fn nested_attr_names(vm: &mut Vm, mut cur: Value, path: &[&str]) -> Vec<String> {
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
    let Ok(v) = vm.force(cur) else {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_flake_dir_returns_failure() {
        let dir =
            std::env::temp_dir().join(format!("jix-flake-update-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            run_flake_update(&dir, None, false, None, None, &[]),
            ExitCode::FAILURE
        );
    }

    #[test]
    fn parse_forge_and_tarball_urls() {
        let gh = parse_flake_input_url("github:NixOS/nixpkgs/nixos-unstable").unwrap();
        assert_eq!(gh.kind, "github");
        assert_eq!(gh.owner.as_deref(), Some("NixOS"));
        assert_eq!(gh.repo.as_deref(), Some("nixpkgs"));
        assert_eq!(gh.git_ref.as_deref(), Some("nixos-unstable"));
        assert_eq!(gh.rev, None);
        assert!(is_native_resolvable(&gh, None));

        let pinned = parse_flake_input_url(
            "github:NixOS/nixpkgs/cb0825c000000000000000000000000000000001?dir=lib",
        )
        .unwrap();
        assert_eq!(
            pinned.rev.as_deref(),
            Some("cb0825c000000000000000000000000000000001")
        );
        assert_eq!(pinned.dir.as_deref(), Some("lib"));

        let gl = parse_flake_input_url("gitlab:org/proj/main?host=gitlab.example.com").unwrap();
        assert_eq!(gl.kind, "gitlab");
        assert_eq!(gl.host.as_deref(), Some("gitlab.example.com"));
        assert_eq!(gl.git_ref.as_deref(), Some("main"));
        assert!(is_native_resolvable(&gl, None));

        let srht = parse_flake_input_url("sourcehut:~sircmpwn/hare").unwrap();
        assert_eq!(srht.kind, "sourcehut");
        assert_eq!(srht.owner.as_deref(), Some("~sircmpwn"));
        assert_eq!(srht.repo.as_deref(), Some("hare"));
        assert!(is_native_resolvable(&srht, None));

        let tb = parse_flake_input_url("https://example.com/archive.tar.gz").unwrap();
        assert_eq!(tb.kind, "tarball");
        assert!(is_native_resolvable(&tb, None));

        let ssh_git = parse_flake_input_url("git+ssh://git@github.com/org/private.git").unwrap();
        assert_eq!(ssh_git.kind, "git");
        assert!(!is_native_resolvable(&ssh_git, None));
    }

    #[test]
    fn parse_github_and_gitlab_commit_responses_and_iso8601() {
        let gh_json: JsonValue = serde_json::json!({
            "sha": "cb0825c1234567890abcdef1234567890abcdef1",
            "commit": {
                "committer": {
                    "date": "2025-02-10T14:23:01Z"
                }
            }
        });
        let c = parse_github_commit_json(&gh_json).unwrap();
        assert_eq!(c.rev, "cb0825c1234567890abcdef1234567890abcdef1");
        assert_eq!(c.last_modified, 1_739_197_381);

        let gl_json: JsonValue = serde_json::json!({
            "id": "deadbeef1234567890abcdef1234567890abcdef",
            "committed_date": "2025-02-10T16:23:01+02:00"
        });
        let gc = parse_gitlab_commit_json(&gl_json).unwrap();
        assert_eq!(gc.rev, "deadbeef1234567890abcdef1234567890abcdef");
        assert_eq!(gc.last_modified, 1_739_197_381);
    }

    #[test]
    fn parse_nix_conf_access_tokens() {
        let mut cfg = JixConfig::default();
        cfg.parse_nix_conf_str(
            "access-tokens = github.example.com=PAT:tok_abc gitlab.example.com=OAuth2:gl_xyz\n",
            None,
        );
        assert_eq!(
            resolve_access_token("github.example.com", &cfg).as_deref(),
            Some("tok_abc")
        );
        assert_eq!(
            resolve_access_token("gitlab.example.com", &cfg).as_deref(),
            Some("gl_xyz")
        );
        assert_eq!(resolve_access_token("other.example.com", &cfg), None);
    }

    #[test]
    fn parse_flake_nix_declared_inputs_statically() {
        let src = r#"{
          description = "demo";
          inputs = {
            nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
            home-manager = {
              url = "github:nix-community/home-manager";
              inputs.nixpkgs.follows = "nixpkgs";
            };
            my-src = {
              url = "https://example.com/src.tar.gz";
              flake = false;
            };
          };
          outputs = { self, nixpkgs, ... }: {};
        }"#;
        let inputs = parse_flake_nix_inputs(src);
        assert_eq!(inputs.len(), 3);
        assert_eq!(
            inputs["nixpkgs"].url.as_deref(),
            Some("github:NixOS/nixpkgs/nixos-unstable")
        );
        assert_eq!(
            inputs["home-manager"].url.as_deref(),
            Some("github:nix-community/home-manager")
        );
        assert_eq!(
            inputs["home-manager"].input_follows.get("nixpkgs"),
            Some(&vec!["nixpkgs".to_owned()])
        );
        assert_eq!(inputs["my-src"].flake, Some(false));
    }

    #[test]
    fn input_diff_table_and_age_delta_formatting() {
        assert_eq!(
            format_age_delta(Some(1_000_000), Some(1_172_800)),
            "+2d newer"
        );
        assert_eq!(
            format_age_delta(Some(1_000_000), Some(1_018_000)),
            "+5h newer"
        );
        assert_eq!(
            format_age_delta(Some(1_086_400), Some(1_000_000)),
            "-1d older"
        );
        assert_eq!(
            format_age_delta(Some(1_000_000), Some(1_000_000)),
            "same time"
        );

        let rows = vec![
            InputDiffRow {
                name: "nixpkgs".to_owned(),
                kind: "github".to_owned(),
                old_rev: Some("e155c02111111111111111111111111111111111".to_owned()),
                new_rev: Some("cb0825c222222222222222222222222222222222".to_owned()),
                old_last_modified: Some(1_700_000_000),
                new_last_modified: Some(1_700_172_800),
                status: InputChangeStatus::Updated,
                uploaded_to_store: true,
                summary: Some("merge staging-next".to_owned()),
            },
            InputDiffRow {
                name: "flake-utils".to_owned(),
                kind: "github".to_owned(),
                old_rev: None,
                new_rev: Some("b1d9fd0333333333333333333333333333333333".to_owned()),
                old_last_modified: None,
                new_last_modified: Some(1_700_000_000),
                status: InputChangeStatus::Locked,
                uploaded_to_store: true,
                summary: None,
            },
            InputDiffRow {
                name: "rust-overlay".to_owned(),
                kind: "github".to_owned(),
                old_rev: Some("a1b2c3d444444444444444444444444444444444".to_owned()),
                new_rev: Some("a1b2c3d444444444444444444444444444444444".to_owned()),
                old_last_modified: Some(1_700_000_000),
                new_last_modified: Some(1_700_000_000),
                status: InputChangeStatus::UpToDate,
                uploaded_to_store: false,
                summary: None,
            },
        ];

        let table = format_input_diff_table(&rows, true, false);
        assert!(table.contains("nixpkgs: e155c02 -> cb0825c (+2d newer)"));
        assert!(table.contains("flake-utils: <unlocked> -> b1d9fd0 (locked)"));
        assert!(table.contains("rust-overlay: a1b2c3d (up to date)"));
        assert!(table.contains("dry-run: flake.lock not modified"));
    }

    #[test]
    fn atomic_lockfile_write_and_roundtrip() {
        let dir = std::env::temp_dir().join(format!("jix-lock-atomic-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let lock_path = dir.join("flake.lock");

        let mut lock = FlakeLockFile::default();
        lock.nodes.insert(
            "nixpkgs".to_owned(),
            LockNode {
                flake: None,
                inputs: BTreeMap::new(),
                locked: Some(LockRef {
                    kind: "github".to_owned(),
                    owner: Some("NixOS".to_owned()),
                    repo: Some("nixpkgs".to_owned()),
                    rev: Some("cb0825c000000000000000000000000000000000".to_owned()),
                    nar_hash: Some("sha256-test=".to_owned()),
                    last_modified: Some(1_700_000_000),
                    ..LockRef::default()
                }),
                original: Some(LockRef {
                    kind: "github".to_owned(),
                    owner: Some("NixOS".to_owned()),
                    repo: Some("nixpkgs".to_owned()),
                    git_ref: Some("nixos-unstable".to_owned()),
                    ..LockRef::default()
                }),
                extra: BTreeMap::new(),
            },
        );
        lock.nodes.get_mut("root").unwrap().inputs.insert(
            "nixpkgs".to_owned(),
            LockInputRef::NodeName("nixpkgs".to_owned()),
        );

        write_flake_lock_atomic(&lock_path, &lock).unwrap();
        let raw_json = std::fs::read_to_string(&lock_path).unwrap();
        // Verify keys inside `locked` are strictly alphabetical (matching upstream Nix):
        // lastModified < narHash < owner < repo < rev < type
        let lm_pos = raw_json.find("\"lastModified\"").unwrap();
        let nh_pos = raw_json.find("\"narHash\"").unwrap();
        let own_pos = raw_json.find("\"owner\"").unwrap();
        let rep_pos = raw_json.find("\"repo\"").unwrap();
        let rev_pos = raw_json.find("\"rev\"").unwrap();
        let typ_pos = raw_json.find("\"type\"").unwrap();
        assert!(
            lm_pos < nh_pos
                && nh_pos < own_pos
                && own_pos < rep_pos
                && rep_pos < rev_pos
                && rev_pos < typ_pos,
            "flake.lock keys must be alphabetically sorted:\n{raw_json}"
        );

        let read_back: FlakeLockFile = serde_json::from_str(&raw_json).unwrap();
        assert_eq!(read_back.version, 7);
        assert_eq!(
            read_back.nodes["nixpkgs"]
                .locked
                .as_ref()
                .unwrap()
                .rev
                .as_deref(),
            Some("cb0825c000000000000000000000000000000000")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tarball_link_url_http_date_and_indirect_channel_helpers() {
        let (clean_url, rev, lm, nh) = parse_immutable_link_url(
            "https://releases.nixos.org/nixos/unstable-small/nixos-27.05pre1139818.2e7ac78f4217/nixexprs.tar.zst?rev=2e7ac78f4217786e2088734d25838c73efc5a275&lastModified=1796898577",
        );
        assert_eq!(
            clean_url,
            "https://releases.nixos.org/nixos/unstable-small/nixos-27.05pre1139818.2e7ac78f4217/nixexprs.tar.zst"
        );
        assert_eq!(
            rev.as_deref(),
            Some("2e7ac78f4217786e2088734d25838c73efc5a275")
        );
        assert_eq!(lm, Some(1_796_898_577));
        assert_eq!(nh, None);

        assert_eq!(
            parse_http_date_utc("Thu, 10 Dec 2026 14:00:29 GMT").unwrap(),
            parse_iso8601_utc("2026-12-10T14:00:29Z").unwrap()
        );
        assert_eq!(
            parse_http_date_utc("Thursday, 10-Dec-26 14:00:29 GMT").unwrap(),
            parse_iso8601_utc("2026-12-10T14:00:29Z").unwrap()
        );

        let orig = LockRef {
            kind: "indirect".to_owned(),
            id: Some("nixpkgs".to_owned()),
            git_ref: Some("nixos-unstable-small".to_owned()),
            ..LockRef::default()
        };
        let old_locked = LockRef {
            kind: "tarball".to_owned(),
            url: Some("https://releases.nixos.org/nixos/unstable-small/nixos-27.05pre1139234.7f0bb6efa66d/nixexprs.tar.zst".to_owned()),
            rev: Some("7f0bb6efa66df28ccfc23adaf1f13a4587e755c1".to_owned()),
            last_modified: Some(1_796_782_800),
            ..LockRef::default()
        };
        assert_eq!(
            resolve_indirect_channel_url(&orig, Some(&old_locked)).as_deref(),
            Some("https://channels.nixos.org/nixos-unstable-small/nixexprs.tar.zst")
        );
    }

    #[test]
    fn direct_root_selection_and_child_flake_lock_sync_preserve_transitive_pins() {
        let mk_gh = |owner: &str, repo: &str, rev: &str| LockRef {
            kind: "github".to_owned(),
            owner: Some(owner.to_owned()),
            repo: Some(repo.to_owned()),
            rev: Some(rev.to_owned()),
            nar_hash: Some(format!("sha256-{rev}=")),
            last_modified: Some(1_700_000_000),
            ..LockRef::default()
        };

        // Root has:
        // - nixpkgs -> nixpkgs
        // - nix2container -> nix2container (whose own non-follows `nixpkgs` is `nixpkgs_2`!)
        // - hex -> hex (whose `nixpkgs` follows root `nixpkgs`, and `flake-utils` is `flake-utils_2`)
        let mut lock = FlakeLockFile::default();
        lock.nodes.get_mut("root").unwrap().inputs.insert(
            "nixpkgs".to_owned(),
            LockInputRef::NodeName("nixpkgs".to_owned()),
        );
        lock.nodes.get_mut("root").unwrap().inputs.insert(
            "nix2container".to_owned(),
            LockInputRef::NodeName("nix2container".to_owned()),
        );
        lock.nodes
            .get_mut("root")
            .unwrap()
            .inputs
            .insert("hex".to_owned(), LockInputRef::NodeName("hex".to_owned()));

        lock.nodes.insert(
            "nixpkgs".to_owned(),
            LockNode {
                locked: Some(mk_gh("NixOS", "nixpkgs", "root_nixpkgs_rev")),
                original: Some(LockRef {
                    kind: "github".to_owned(),
                    owner: Some("NixOS".to_owned()),
                    repo: Some("nixpkgs".to_owned()),
                    ..LockRef::default()
                }),
                ..LockNode::default()
            },
        );
        lock.nodes.insert(
            "nixpkgs_2".to_owned(),
            LockNode {
                locked: Some(mk_gh("NixOS", "nixpkgs", "3731ffed1467")),
                original: Some(LockRef {
                    kind: "github".to_owned(),
                    owner: Some("NixOS".to_owned()),
                    repo: Some("nixpkgs".to_owned()),
                    ..LockRef::default()
                }),
                ..LockNode::default()
            },
        );
        let mut n2c_inputs = BTreeMap::new();
        n2c_inputs.insert(
            "nixpkgs".to_owned(),
            LockInputRef::NodeName("nixpkgs_2".to_owned()),
        );
        lock.nodes.insert(
            "nix2container".to_owned(),
            LockNode {
                inputs: n2c_inputs,
                locked: Some(mk_gh("nlewo", "nix2container", "d6d89f6d")),
                original: Some(LockRef {
                    kind: "github".to_owned(),
                    owner: Some("nlewo".to_owned()),
                    repo: Some("nix2container".to_owned()),
                    rev: Some("d6d89f6d".to_owned()),
                    ..LockRef::default()
                }),
                ..LockNode::default()
            },
        );
        lock.nodes.insert(
            "flake-utils_2".to_owned(),
            LockNode {
                locked: Some(mk_gh("numtide", "flake-utils", "old_fu_rev")),
                original: Some(LockRef {
                    kind: "github".to_owned(),
                    owner: Some("numtide".to_owned()),
                    repo: Some("flake-utils".to_owned()),
                    ..LockRef::default()
                }),
                ..LockNode::default()
            },
        );
        let mut hex_inputs = BTreeMap::new();
        hex_inputs.insert(
            "nixpkgs".to_owned(),
            LockInputRef::Follows(vec!["nixpkgs".to_owned()]),
        );
        hex_inputs.insert(
            "flake-utils".to_owned(),
            LockInputRef::NodeName("flake-utils_2".to_owned()),
        );
        lock.nodes.insert(
            "hex".to_owned(),
            LockNode {
                inputs: hex_inputs,
                locked: Some(mk_gh("jpetrucciani", "hex", "new_hex_rev")),
                original: Some(LockRef {
                    kind: "github".to_owned(),
                    owner: Some("jpetrucciani".to_owned()),
                    repo: Some("hex".to_owned()),
                    ..LockRef::default()
                }),
                ..LockNode::default()
            },
        );

        // 1. Default `jix flake update` selects ONLY root direct inputs, NOT `nixpkgs_2` or `flake-utils_2`.
        let direct = collect_root_direct_nodes(&lock);
        assert_eq!(direct, vec!["hex", "nix2container", "nixpkgs"]);
        // Explicit slash-path selector resolves `nix2container/nixpkgs` -> `nixpkgs_2`!
        assert_eq!(
            resolve_requested_input_node(&lock, "nix2container/nixpkgs").as_deref(),
            Some("nixpkgs_2")
        );

        // 2. When `hex` updates, syncing from `hex`'s own `flake.lock` updates `flake-utils_2`
        //    to `hex`'s pinned rev while preserving `hex`'s `follows = ["nixpkgs"]` AND leaving
        //    `nix2container`'s `nixpkgs_2` untouched!
        let mut hex_child_lock = FlakeLockFile::default();
        hex_child_lock.nodes.get_mut("root").unwrap().inputs.insert(
            "nixpkgs".to_owned(),
            LockInputRef::NodeName("nixpkgs".to_owned()),
        );
        hex_child_lock.nodes.get_mut("root").unwrap().inputs.insert(
            "flake-utils".to_owned(),
            LockInputRef::NodeName("flake-utils".to_owned()),
        );
        hex_child_lock.nodes.insert(
            "nixpkgs".to_owned(),
            LockNode {
                locked: Some(mk_gh("NixOS", "nixpkgs", "hex_internal_nixpkgs_ignored")),
                ..LockNode::default()
            },
        );
        hex_child_lock.nodes.insert(
            "flake-utils".to_owned(),
            LockNode {
                locked: Some(mk_gh("numtide", "flake-utils", "hex_pinned_fu_rev")),
                original: Some(LockRef {
                    kind: "github".to_owned(),
                    owner: Some("numtide".to_owned()),
                    repo: Some("flake-utils".to_owned()),
                    ..LockRef::default()
                }),
                ..LockNode::default()
            },
        );

        let mut diff_rows = Vec::new();
        let (changed, _repointed) =
            sync_child_flake_lock(&mut lock, "hex", &hex_child_lock, None, &mut diff_rows);
        assert!(changed);
        assert_eq!(
            lock.nodes["flake-utils_2"]
                .locked
                .as_ref()
                .unwrap()
                .rev
                .as_deref(),
            Some("hex_pinned_fu_rev")
        );
        // `hex`'s `nixpkgs` follows root `nixpkgs` — must NOT be overwritten!
        assert_eq!(
            lock.nodes["hex"].inputs["nixpkgs"],
            LockInputRef::Follows(vec!["nixpkgs".to_owned()])
        );
        // `nix2container`'s `nixpkgs_2` was untouched!
        assert_eq!(
            lock.nodes["nixpkgs_2"]
                .locked
                .as_ref()
                .unwrap()
                .rev
                .as_deref(),
            Some("3731ffed1467")
        );
    }

    #[test]
    fn sync_declared_flake_nix_inputs_handles_edits_follows_removals_and_new_indirects() {
        let mut lock = FlakeLockFile::default();
        lock.nodes.get_mut("root").unwrap().inputs.insert(
            "nixpkgs".to_owned(),
            LockInputRef::NodeName("nixpkgs".to_owned()),
        );
        lock.nodes.get_mut("root").unwrap().inputs.insert(
            "obsolete".to_owned(),
            LockInputRef::NodeName("obsolete".to_owned()),
        );
        lock.nodes.insert(
            "nixpkgs".to_owned(),
            LockNode {
                original: Some(LockRef {
                    kind: "github".to_owned(),
                    owner: Some("NixOS".to_owned()),
                    repo: Some("nixpkgs".to_owned()),
                    git_ref: Some("nixos-24.11".to_owned()),
                    ..LockRef::default()
                }),
                locked: Some(LockRef {
                    kind: "github".to_owned(),
                    owner: Some("NixOS".to_owned()),
                    repo: Some("nixpkgs".to_owned()),
                    rev: Some("old_2411_rev".to_owned()),
                    nar_hash: Some("sha256-old=".to_owned()),
                    last_modified: Some(1_700_000_000),
                    ..LockRef::default()
                }),
                ..LockNode::default()
            },
        );
        lock.nodes.insert(
            "obsolete".to_owned(),
            LockNode {
                original: Some(LockRef {
                    kind: "github".to_owned(),
                    owner: Some("foo".to_owned()),
                    repo: Some("bar".to_owned()),
                    ..LockRef::default()
                }),
                ..LockNode::default()
            },
        );

        let src = r#"{
          inputs = {
            nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.05";
            fu.url = "flake-utils";
            hm = {
              url = "github:nix-community/home-manager";
              inputs.nixpkgs.follows = "nixpkgs";
            };
          };
          outputs = { ... }: {};
        }"#;
        let declared = parse_flake_nix_inputs(src);
        let sync = sync_declared_flake_nix_inputs(&mut lock, &declared);
        assert!(sync.any_changed);
        assert!(sync.repointed);
        assert!(
            sync.unsupported_reasons.is_empty(),
            "brand-new indirect `flake-utils` should resolve natively: {:?}",
            sync.unsupported_reasons
        );
        assert!(sync.changed_or_added_nodes.contains("nixpkgs"));
        assert!(sync.changed_or_added_nodes.contains("fu"));
        assert!(sync.changed_or_added_nodes.contains("hm"));

        // `nixpkgs` updated its `original.ref` to `nixos-25.05` while keeping old `locked` for diffing.
        assert_eq!(
            lock.nodes["nixpkgs"]
                .original
                .as_ref()
                .unwrap()
                .git_ref
                .as_deref(),
            Some("nixos-25.05")
        );
        assert_eq!(
            lock.nodes["nixpkgs"]
                .locked
                .as_ref()
                .unwrap()
                .rev
                .as_deref(),
            Some("old_2411_rev")
        );
        // `obsolete` was removed from `root.inputs` and pruned cleanly!
        assert!(!lock.nodes["root"].inputs.contains_key("obsolete"));
        prune_unreachable_lock_nodes(&mut lock);
        assert!(!lock.nodes.contains_key("obsolete"));
        // `hm` recorded its `inputs.nixpkgs.follows = ["nixpkgs"]`!
        assert_eq!(
            lock.nodes["hm"].inputs["nixpkgs"],
            LockInputRef::Follows(vec!["nixpkgs".to_owned()])
        );
    }
}
