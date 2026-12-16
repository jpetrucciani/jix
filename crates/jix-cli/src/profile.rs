//! Native `nix profile`-compatible user profile manager (`jix profile`).
//!
//! 100% interoperable with upstream `nix profile` (manifest version 3):
//! - Resolves `~/.nix-profile` -> `$XDG_STATE_HOME/nix/profiles/profile` (or root's
//!   `/nix/var/nix/profiles/per-user/root/profile`), or an explicit `--profile <PATH>`.
//! - Reads both `manifest.json` v3 (`elements` map) and legacy v2 (`elements` array),
//!   always writing canonical v3 JSON while preserving any unknown extra fields.
//! - Builds profile symlink farms in pure Rust (single-provider subdirs remain direct
//!   symlinks; shared dirs merge recursively by priority; `nix-support/propagated-user-env-packages`
//!   is honored) and uploads directly via `nix-daemon`'s `wopAddToStore` with exact runtime
//!   `references` (so Nix GC keeps every installed store path alive without running a `buildEnv`
//!   derivation).
//! - Manages `profile-<N>-link` generations atomically and registers indirect GC roots via
//!   `wopAddIndirectRoot`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Args, Subcommand};
use jix_cache::EvalCache;
use jix_value::Value;
use jix_vm::{
    JixConfig, NixDaemonClient, OutputSpec, Vm, build_derivations_with_store,
    dry_run_derivations_with_store, eval_installable_resolved, parse_installable, split_attr_path,
    split_output_spec,
};
use regex::Regex;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::closure_diff::{
    diff_store_closures, format_closure_diff, format_closure_diff_json, parse_store_path_name,
};
use crate::diagnostics;
use crate::gc_cmd::{parse_older_than_secs, parse_profile_generation_name};
use crate::generations::{
    ProfileKind, format_utc_timestamp, list_profile_generations, select_rollback_target,
};
use crate::rebuild::is_running_as_root;

pub const DEFAULT_PRIORITY: i64 = 5;

static PROFILE_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// CLI argument definitions
// ---------------------------------------------------------------------------

#[derive(Args, Debug)]
pub struct ProfileCliArgs {
    /// Path to the profile to operate on (defaults to `~/.nix-profile`)
    #[arg(long, global = true, value_name = "PATH")]
    pub profile: Option<PathBuf>,

    #[command(subcommand)]
    pub action: ProfileCommands,
}

#[derive(Subcommand, Debug)]
pub enum ProfileCommands {
    /// List packages currently installed in the profile
    List {
        /// Output machine-readable JSON (exact `nix profile list --json` schema)
        #[arg(long)]
        json: bool,
    },

    /// Add one or more packages (flake installables or store paths) to the profile
    #[command(visible_alias = "install")]
    Add {
        /// Flake installables (`nixpkgs#hello`, `flake:j#gh`, `.#pkg^bin,man`) or `/nix/store/...` paths
        #[arg(required = true)]
        installables: Vec<String>,

        /// Priority of the added package(s); lower numbers win on file conflicts (default: 5)
        #[arg(long)]
        priority: Option<i64>,

        /// Explicit element name in `manifest.json` (valid when adding a single package)
        #[arg(long)]
        name: Option<String>,

        /// Allow impure evaluation (`--impure`)
        #[arg(long)]
        impure: bool,

        /// Add an entry to `NIX_PATH` search paths (can be repeated)
        #[arg(short = 'I', long = "include", value_name = "PATH")]
        include: Vec<String>,

        /// Evaluate arguments as Nix expressions (`--expr`)
        #[arg(long)]
        expr: bool,

        /// Evaluate attributes from a Nix file (`-f <FILE>`)
        #[arg(short = 'f', long = "file")]
        file: Option<PathBuf>,

        /// Continue building remaining derivations if one fails
        #[arg(short = 'k', long = "keep-going")]
        keep_going: bool,

        /// Stream full derivation build logs to stderr
        #[arg(short = 'L', long = "print-build-logs")]
        print_build_logs: bool,

        /// Preview what would be built and added without modifying the profile
        #[arg(long)]
        dry_run: bool,

        /// Enable persistent L1.5 eval cache
        #[arg(long)]
        cache: bool,
    },

    /// Remove packages from the profile by element name, store path, regex, or `--all`
    Remove {
        /// Element names, store paths, or regexes (with `--regex`) to remove
        elements: Vec<String>,

        /// Remove every element from the profile
        #[arg(long)]
        all: bool,

        /// Treat element arguments as regular expressions matched against names, attrPaths, and store paths
        #[arg(long)]
        regex: bool,

        /// Preview removals without creating a new generation
        #[arg(long)]
        dry_run: bool,
    },

    /// Upgrade flake-based packages in the profile to their latest version
    Upgrade {
        /// Element names (or regexes with `--regex`) to upgrade
        elements: Vec<String>,

        /// Upgrade all flake-based packages in the profile
        #[arg(long)]
        all: bool,

        /// Treat element arguments as regular expressions
        #[arg(long)]
        regex: bool,

        /// Allow impure evaluation (`--impure`)
        #[arg(long)]
        impure: bool,

        /// Add an entry to `NIX_PATH` search paths (can be repeated)
        #[arg(short = 'I', long = "include", value_name = "PATH")]
        include: Vec<String>,

        /// Continue building remaining derivations if one fails
        #[arg(short = 'k', long = "keep-going")]
        keep_going: bool,

        /// Stream full derivation build logs to stderr
        #[arg(short = 'L', long = "print-build-logs")]
        print_build_logs: bool,

        /// Preview upgrades without modifying the profile
        #[arg(long)]
        dry_run: bool,

        /// Enable persistent L1.5 eval cache
        #[arg(long)]
        cache: bool,
    },

    /// Show all profile generations and element-level changes between consecutive versions
    History {
        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Show `nvd`-style store closure differences between consecutive profile generations
    #[command(name = "diff-closures")]
    DiffClosures {
        /// Include consecutive generations even when no package versions changed
        #[arg(long)]
        all: bool,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Roll back to the previous generation or a specified generation (`--to <N>`)
    Rollback {
        /// Target generation number (defaults to the previous generation)
        #[arg(long, value_name = "GEN")]
        to: Option<u64>,

        /// Preview rollback target without switching the profile symlink
        #[arg(long)]
        dry_run: bool,
    },

    /// Delete non-current profile generation symlinks (optionally filtered by `--older-than`)
    #[command(name = "wipe-history")]
    WipeHistory {
        /// Only remove generations older than this duration (e.g. `30d`, `2w`, `12h`)
        #[arg(long, value_name = "DURATION")]
        older_than: Option<String>,

        /// Preview generations that would be removed without deleting anything
        #[arg(long)]
        dry_run: bool,
    },
}

// ---------------------------------------------------------------------------
// Manifest v3 data model (100% compatible with upstream `nix profile`)
// ---------------------------------------------------------------------------

/// `outputs` field inside a flake-backed `manifest.json` v3 element:
/// - `Default` serializes as JSON `null` (default outputs installed).
/// - `All` serializes as JSON `"*"` (`^*`).
/// - `Names(vec)` serializes as JSON `["bin", "man"]` (`^bin,man`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProfileOutputs {
    Default,
    All,
    Names(Vec<String>),
}

impl ProfileOutputs {
    pub fn from_output_spec(spec: &OutputSpec) -> Self {
        match spec {
            OutputSpec::Default => Self::Default,
            OutputSpec::All => Self::All,
            OutputSpec::Names(names) => Self::Names(names.clone()),
        }
    }

    pub fn to_output_spec(&self) -> OutputSpec {
        match self {
            Self::Default => OutputSpec::Default,
            Self::All => OutputSpec::All,
            Self::Names(names) => OutputSpec::Names(names.clone()),
        }
    }
}

impl Serialize for ProfileOutputs {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Default => serializer.serialize_none(),
            Self::All => serializer.serialize_str("*"),
            Self::Names(names) => names.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for ProfileOutputs {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let v = serde_json::Value::deserialize(deserializer)?;
        match v {
            serde_json::Value::Null => Ok(Self::Default),
            serde_json::Value::String(s) if s == "*" => Ok(Self::All),
            serde_json::Value::String(s) => Ok(Self::Names(vec![s])),
            serde_json::Value::Array(arr) => {
                let mut names = Vec::with_capacity(arr.len());
                for item in arr {
                    let s = item
                        .as_str()
                        .ok_or_else(|| serde::de::Error::custom("expected output name string"))?;
                    names.push(s.to_owned());
                }
                Ok(Self::Names(names))
            }
            _ => Err(serde::de::Error::custom(
                "invalid `outputs` field in manifest.json (expected null, \"*\", or string array)",
            )),
        }
    }
}

/// Helper for `Option<ProfileOutputs>` where:
/// - Absent field in JSON -> `None` (skipped on serialization — non-flake store path element)
/// - Explicit `"outputs": null` in JSON -> `Some(ProfileOutputs::Default)` (serialized as `"outputs": null` — flake element!)
fn deserialize_present_outputs<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<ProfileOutputs>, D::Error> {
    ProfileOutputs::deserialize(deserializer).map(Some)
}

fn default_active() -> bool {
    true
}

fn default_priority() -> i64 {
    DEFAULT_PRIORITY
}

/// One installed element in `manifest.json` (version 3).
///
/// Field ordering matches upstream Nix's alphabetical JSON key ordering:
/// `active`, `attrPath`, `originalUrl`, `outputs`, `priority`, `storePaths`, `url`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProfileElement {
    #[serde(default = "default_active")]
    pub active: bool,
    #[serde(rename = "attrPath", skip_serializing_if = "Option::is_none", default)]
    pub attr_path: Option<String>,
    #[serde(
        rename = "originalUrl",
        skip_serializing_if = "Option::is_none",
        default
    )]
    pub original_url: Option<String>,
    #[serde(
        skip_serializing_if = "Option::is_none",
        default,
        deserialize_with = "deserialize_present_outputs"
    )]
    pub outputs: Option<ProfileOutputs>,
    #[serde(default = "default_priority")]
    pub priority: i64,
    #[serde(rename = "storePaths", default)]
    pub store_paths: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub url: Option<String>,
    /// Preserve any unknown fields from future Nix versions verbatim.
    #[serde(flatten)]
    pub extra: BTreeMap<String, serde_json::Value>,
}

impl ProfileElement {
    pub fn is_flake(&self) -> bool {
        self.original_url.is_some() && self.attr_path.is_some()
    }
}

/// Canonical `manifest.json` version 3 representation.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProfileManifest {
    pub elements: BTreeMap<String, ProfileElement>,
    pub version: u32,
}

impl Default for ProfileManifest {
    fn default() -> Self {
        Self {
            elements: BTreeMap::new(),
            version: 3,
        }
    }
}

impl ProfileManifest {
    /// Parse a `manifest.json` string supporting both version 3 (`elements` map) and legacy
    /// version 2 (`elements` array, auto-upgraded to v3 map keyed by derived element names).
    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let raw: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| format!("failed to parse profile manifest.json: {e}"))?;
        let obj = raw
            .as_object()
            .ok_or_else(|| "profile manifest.json root must be a JSON object".to_owned())?;
        let version = obj
            .get("version")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(3) as u32;
        if version != 2 && version != 3 {
            return Err(format!(
                "unsupported profile manifest.json version {version} (expected 2 or 3)"
            ));
        }

        let mut elements = BTreeMap::new();
        match obj.get("elements") {
            Some(serde_json::Value::Object(map)) => {
                for (name, val) in map {
                    let elem: ProfileElement =
                        serde_json::from_value(val.clone()).map_err(|e| {
                            format!("invalid manifest element '{name}' in manifest.json: {e}")
                        })?;
                    elements.insert(name.clone(), elem);
                }
            }
            Some(serde_json::Value::Array(arr)) => {
                // Legacy v2 manifest: elements is an ordered array; derive deterministic names.
                for (idx, val) in arr.iter().enumerate() {
                    let elem: ProfileElement =
                        serde_json::from_value(val.clone()).map_err(|e| {
                            format!("invalid v2 manifest element #{idx} in manifest.json: {e}")
                        })?;
                    let base = derive_element_name(
                        elem.attr_path.as_deref(),
                        &elem.store_paths,
                        Some(&format!("element-{idx}")),
                    );
                    let name = disambiguate_element_name(&elements, &base);
                    elements.insert(name, elem);
                }
            }
            None => {}
            Some(_) => {
                return Err(
                    "invalid `elements` field in profile manifest.json (expected object or array)"
                        .to_owned(),
                );
            }
        }

        Ok(Self {
            elements,
            version: 3,
        })
    }

    pub fn to_json_compact(&self) -> Result<String, String> {
        serde_json::to_string(self)
            .map_err(|e| format!("failed to serialize profile manifest.json: {e}"))
    }

    /// Load `manifest.json` from an existing profile store path (or return an empty manifest
    /// if the profile does not exist yet). Errors cleanly if the profile is a legacy `nix-env`
    /// profile containing `manifest.nix` without `manifest.json`.
    pub fn load_from_profile_path(profile_path: &Path) -> Result<Self, String> {
        if profile_path.symlink_metadata().is_err() {
            return Ok(Self::default());
        }
        let resolved = std::fs::canonicalize(profile_path).map_err(|e| {
            format!(
                "failed to resolve profile '{}': {e}",
                profile_path.display()
            )
        })?;
        let manifest_json = resolved.join("manifest.json");
        if manifest_json.is_file() {
            let text = std::fs::read_to_string(&manifest_json)
                .map_err(|e| format!("failed to read '{}': {e}", manifest_json.display()))?;
            return Self::from_json_str(&text);
        }
        if resolved.join("manifest.nix").exists() {
            return Err(format!(
                "profile '{}' uses legacy `nix-env` manifest.nix (incompatible with `nix profile` / `jix profile`)",
                profile_path.display()
            ));
        }
        Ok(Self::default())
    }
}

// ---------------------------------------------------------------------------
// Profile path resolution & atomic generation management
// ---------------------------------------------------------------------------

/// Resolve the user profile path matching upstream `nix profile`:
/// 1. Explicit `--profile <PATH>` if provided.
/// 2. `~/.nix-profile` symlink target if `~/.nix-profile` exists and points to a profile link.
/// 3. `$XDG_STATE_HOME/nix/profiles/profile` (or `~/.local/state/nix/profiles/profile`) for
///    regular users, or `/nix/var/nix/profiles/per-user/root/profile` when running as root.
pub fn resolve_user_profile_path(explicit: Option<&Path>) -> PathBuf {
    if let Some(p) = explicit {
        return p.to_path_buf();
    }
    if is_running_as_root() {
        return PathBuf::from("/nix/var/nix/profiles/per-user/root/profile");
    }
    if let Ok(home) = std::env::var("HOME") {
        let dot_nix_profile = PathBuf::from(&home).join(".nix-profile");
        if let Ok(target) = std::fs::read_link(&dot_nix_profile) {
            let resolved = if target.is_absolute() {
                target
            } else {
                PathBuf::from(&home).join(target)
            };
            // Only follow `~/.nix-profile` when it points to a profile link (not directly to `/nix/store/...`)
            if !resolved.starts_with("/nix/store") {
                return resolved;
            }
        }
    }
    if let Ok(state_home) = std::env::var("XDG_STATE_HOME")
        && !state_home.trim().is_empty()
    {
        return PathBuf::from(state_home).join("nix/profiles/profile");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".local/state/nix/profiles/profile");
    }
    PathBuf::from("/nix/var/nix/profiles/default")
}

/// Ensure `~/.nix-profile` points to the default user profile if no explicit `--profile` was
/// passed and `~/.nix-profile` does not yet exist.
fn ensure_default_home_profile_link(profile_path: &Path) {
    if is_running_as_root() {
        return;
    }
    let Ok(home) = std::env::var("HOME") else {
        return;
    };
    let dot_link = PathBuf::from(home).join(".nix-profile");
    if dot_link.symlink_metadata().is_ok() {
        return;
    }
    #[cfg(unix)]
    {
        let _ = std::os::unix::fs::symlink(profile_path, &dot_link);
    }
}

/// Advisory exclusive lock guarding `<profile>` generation numbering, manifest reload,
/// indirect GC root registration, symlink switching, rollback, and `wipe-history`.
/// Backed by kernel `flock` on Unix so locks are released automatically even on crash.
pub struct ProfileLockGuard {
    #[cfg(unix)]
    _flock: nix::fcntl::Flock<std::fs::File>,
}

/// Acquire an exclusive advisory lock for `profile_path` (at `<parent>/.<name>.jix-lock`).
pub fn acquire_profile_lock(profile_path: &Path) -> Result<ProfileLockGuard, String> {
    let parent = profile_path.parent().ok_or_else(|| {
        format!(
            "profile path '{}' has no parent directory",
            profile_path.display()
        )
    })?;
    std::fs::create_dir_all(parent).map_err(|e| {
        format!(
            "failed to create profiles directory '{}': {e}",
            parent.display()
        )
    })?;
    let fname = profile_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("profile");
    let lock_path = parent.join(format!(".{fname}.jix-lock"));
    let file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| format!("failed to open profile lock '{}': {e}", lock_path.display()))?;
    #[cfg(unix)]
    {
        let locked = nix::fcntl::Flock::lock(file, nix::fcntl::FlockArg::LockExclusive)
            .map_err(|(_, e)| format!("failed to lock profile '{}': {e}", lock_path.display()))?;
        Ok(ProfileLockGuard { _flock: locked })
    }
    #[cfg(not(unix))]
    {
        let _ = file;
        Ok(ProfileLockGuard {})
    }
}

/// Atomically replace symlink `link_path` so it points to `target` (temp symlink + `rename`).
pub fn atomic_switch_symlink(link_path: &Path, target: &Path) -> Result<(), String> {
    let parent = link_path.parent().ok_or_else(|| {
        format!(
            "profile path '{}' has no parent directory",
            link_path.display()
        )
    })?;
    std::fs::create_dir_all(parent).map_err(|e| {
        format!(
            "failed to create profiles directory '{}': {e}",
            parent.display()
        )
    })?;
    let fname = link_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("profile");
    let seq = PROFILE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{fname}.jix-tmp-{}-{seq}", std::process::id()));
    let _ = std::fs::remove_file(&tmp);

    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, &tmp).map_err(|e| {
            format!(
                "failed to create temporary symlink '{}' -> '{}': {e}",
                tmp.display(),
                target.display()
            )
        })?;
    }
    #[cfg(not(unix))]
    {
        return Err("profile symlink management requires Unix".to_owned());
    }

    if let Err(e) = std::fs::rename(&tmp, link_path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!(
            "failed to atomically switch '{}' -> '{}': {e}",
            link_path.display(),
            target.display()
        ));
    }
    Ok(())
}

/// Create the next `<profile>-<N>-link -> <store_path>` generation symlink, register it as an
/// indirect Nix GC root, and atomically update `<profile> -> <profile>-<N>-link`.
pub fn create_and_switch_generation(
    profile_path: &Path,
    store_path: &str,
    client: Option<&mut NixDaemonClient>,
) -> Result<(u64, PathBuf), String> {
    let parent = profile_path.parent().ok_or_else(|| {
        format!(
            "profile path '{}' has no parent directory",
            profile_path.display()
        )
    })?;
    let profile_name = profile_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid profile path '{}'", profile_path.display()))?;
    std::fs::create_dir_all(parent).map_err(|e| {
        format!(
            "failed to create profiles directory '{}': {e}",
            parent.display()
        )
    })?;

    // Find max existing generation number in `parent`.
    let mut max_gen: u64 = 0;
    if let Ok(rd) = std::fs::read_dir(parent) {
        for entry in rd.flatten() {
            if let Some(fname) = entry.file_name().to_str()
                && let Some((p, n)) = parse_profile_generation_name(fname)
                && p == profile_name
            {
                max_gen = max_gen.max(n);
            }
        }
    }

    let next_gen = max_gen + 1;
    let gen_link_name = format!("{profile_name}-{next_gen}-link");
    let gen_link_path = parent.join(&gen_link_name);

    atomic_switch_symlink(&gen_link_path, Path::new(store_path))?;

    // Register indirect GC root via nix-daemon BEFORE switching `<profile>` so GC can never
    // collect the live generation once the daemon session's tempRoot closes (verified by
    // `tla/ProfileOps.tla`: `LiveProfileRooted` & `CurrentLinkNeverDangling`).
    if let Some(c) = client {
        let abs_parent = std::fs::canonicalize(parent).map_err(|e| {
            format!(
                "failed to canonicalize profiles directory '{}': {e}",
                parent.display()
            )
        })?;
        let abs_gen_link = abs_parent.join(&gen_link_name);
        if let Err(e) = c.add_indirect_root(&abs_gen_link.to_string_lossy()) {
            let _ = std::fs::remove_file(&gen_link_path);
            return Err(format!(
                "failed to register indirect GC root for '{}': {e}",
                abs_gen_link.display()
            ));
        }
    }

    // Relative symlink `<profile> -> <profile>-<N>-link`, matching upstream Nix verbatim!
    atomic_switch_symlink(profile_path, Path::new(&gen_link_name))?;
    Ok((next_gen, gen_link_path))
}

// ---------------------------------------------------------------------------
// Pure-Rust Nix-compatible `buildProfile` symlink-farm builder
// ---------------------------------------------------------------------------

/// Files skipped at the root of each installed package when merging into a profile
/// (matches upstream Nix `buildenv.cc` / `buildProfile`).
const SKIPPED_ROOT_ENTRIES: &[&str] = &["manifest.json", "manifest.nix", "nix-support"];

#[derive(Debug)]
enum ProfileTreeNode {
    Symlink {
        target: PathBuf,
        priority: i64,
        owner: String,
    },
    Dir(BTreeMap<OsString, ProfileTreeNode>),
}

/// Returns `true` if `path` is a directory (following symlinks, matching Nix `buildenv.cc`).
fn is_effective_dir(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_dir())
}

fn insert_dir_children(
    tree: &mut BTreeMap<OsString, ProfileTreeNode>,
    dir: &Path,
    priority: i64,
    owner: &str,
    rel_prefix: &Path,
    is_root: bool,
) -> Result<(), String> {
    let rd = std::fs::read_dir(dir)
        .map_err(|e| format!("failed to read package directory '{}': {e}", dir.display()))?;
    let mut entries: Vec<(OsString, PathBuf)> = Vec::new();
    for item in rd {
        let item =
            item.map_err(|e| format!("failed to enumerate entry in '{}': {e}", dir.display()))?;
        entries.push((item.file_name(), item.path()));
    }
    // Sort deterministically so collision messages and tree ordering are reproducible.
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, entry_path) in entries {
        if is_root
            && let Some(s) = name.to_str()
            && SKIPPED_ROOT_ENTRIES.contains(&s)
        {
            continue;
        }
        let rel = if rel_prefix.as_os_str().is_empty() {
            PathBuf::from(&name)
        } else {
            rel_prefix.join(&name)
        };
        insert_entry(tree, name, entry_path, priority, owner, &rel)?;
    }
    Ok(())
}

fn insert_entry(
    tree: &mut BTreeMap<OsString, ProfileTreeNode>,
    name: OsString,
    entry_path: PathBuf,
    priority: i64,
    owner: &str,
    rel: &Path,
) -> Result<(), String> {
    let Some(existing) = tree.remove(&name) else {
        tree.insert(
            name,
            ProfileTreeNode::Symlink {
                target: entry_path,
                priority,
                owner: owner.to_owned(),
            },
        );
        return Ok(());
    };
    match existing {
        ProfileTreeNode::Dir(mut sub) => {
            if is_effective_dir(&entry_path) {
                insert_dir_children(&mut sub, &entry_path, priority, owner, rel, false)?;
                tree.insert(name, ProfileTreeNode::Dir(sub));
                Ok(())
            } else {
                tree.insert(name, ProfileTreeNode::Dir(sub));
                Err(format!(
                    "conflict at '{}': cannot merge file '{}' (from '{}') with existing directory",
                    rel.display(),
                    entry_path.display(),
                    owner
                ))
            }
        }
        ProfileTreeNode::Symlink {
            target: old_target,
            priority: old_prio,
            owner: old_owner,
        } => {
            // Identical targets deduplicate silently (e.g. propagated packages or duplicate refs).
            if old_target == entry_path
                || (std::fs::canonicalize(&old_target).ok()
                    == std::fs::canonicalize(&entry_path).ok()
                    && std::fs::canonicalize(&old_target).is_ok())
            {
                let (win_prio, win_owner) = if priority < old_prio {
                    (priority, owner.to_owned())
                } else {
                    (old_prio, old_owner)
                };
                tree.insert(
                    name,
                    ProfileTreeNode::Symlink {
                        target: old_target,
                        priority: win_prio,
                        owner: win_owner,
                    },
                );
                return Ok(());
            }

            // If BOTH sides are directories (or symlinks to directories), expand and merge!
            if is_effective_dir(&old_target) && is_effective_dir(&entry_path) {
                let mut sub = BTreeMap::new();
                insert_dir_children(&mut sub, &old_target, old_prio, &old_owner, rel, false)?;
                insert_dir_children(&mut sub, &entry_path, priority, owner, rel, false)?;
                tree.insert(name, ProfileTreeNode::Dir(sub));
                return Ok(());
            }

            // Otherwise file collision: lower numeric priority wins!
            if priority < old_prio {
                tree.insert(
                    name,
                    ProfileTreeNode::Symlink {
                        target: entry_path,
                        priority,
                        owner: owner.to_owned(),
                    },
                );
                Ok(())
            } else if priority > old_prio {
                tree.insert(
                    name,
                    ProfileTreeNode::Symlink {
                        target: old_target,
                        priority: old_prio,
                        owner: old_owner,
                    },
                );
                Ok(())
            } else {
                // Restore before returning error
                let err = format!(
                    "profile conflict at '{}' (both priority {priority}):\n  - '{}' (element '{old_owner}')\n  - '{}' (element '{owner}')\n  hint: re-run with `--priority {}` to prefer '{owner}', or remove '{old_owner}' first",
                    rel.display(),
                    old_target.display(),
                    entry_path.display(),
                    priority - 1,
                );
                tree.insert(
                    name,
                    ProfileTreeNode::Symlink {
                        target: old_target,
                        priority: old_prio,
                        owner: old_owner,
                    },
                );
                Err(err)
            }
        }
    }
}

fn materialize_tree(dir: &Path, tree: &BTreeMap<OsString, ProfileTreeNode>) -> Result<(), String> {
    std::fs::create_dir_all(dir)
        .map_err(|e| format!("failed to create directory '{}': {e}", dir.display()))?;
    for (name, node) in tree {
        let dest = dir.join(name);
        match node {
            ProfileTreeNode::Symlink { target, .. } => {
                #[cfg(unix)]
                {
                    std::os::unix::fs::symlink(target, &dest).map_err(|e| {
                        format!(
                            "failed to create profile symlink '{}' -> '{}': {e}",
                            dest.display(),
                            target.display()
                        )
                    })?;
                }
                #[cfg(not(unix))]
                {
                    let _ = (target, dest);
                    return Err("profile symlinks require Unix".to_owned());
                }
            }
            ProfileTreeNode::Dir(sub) => {
                materialize_tree(&dest, sub)?;
            }
        }
    }
    Ok(())
}

/// Collect active store paths plus any recursive `nix-support/propagated-user-env-packages`
/// entries, returning `(entries_to_merge, all_store_references)`.
fn collect_merge_inputs(manifest: &ProfileManifest) -> (Vec<(String, PathBuf, i64)>, Vec<String>) {
    // Process active elements ordered by ascending priority, then element name.
    let mut active_elems: Vec<(&String, &ProfileElement)> =
        manifest.elements.iter().filter(|(_, e)| e.active).collect();
    active_elems
        .sort_by(|(na, ea), (nb, eb)| ea.priority.cmp(&eb.priority).then_with(|| na.cmp(nb)));

    let mut queue: Vec<(String, PathBuf, i64)> = Vec::new();
    let mut seen_paths: HashSet<PathBuf> = HashSet::new();
    let mut refs: BTreeSet<String> = BTreeSet::new();

    for (name, elem) in active_elems {
        for sp in &elem.store_paths {
            let pb = PathBuf::from(sp);
            if sp.starts_with("/nix/store/") {
                refs.insert(sp.clone());
            }
            if seen_paths.insert(pb.clone()) {
                queue.push((name.clone(), pb, elem.priority));
            }
        }
    }

    // BFS expand `nix-support/propagated-user-env-packages` (at priority + 1, matching Nix).
    let mut idx = 0;
    while idx < queue.len() {
        let (owner, path, prio) = queue[idx].clone();
        idx += 1;
        let prop_file = path.join("nix-support/propagated-user-env-packages");
        if let Ok(text) = std::fs::read_to_string(&prop_file) {
            for token in text.split_whitespace() {
                let pb = PathBuf::from(token);
                if token.starts_with("/nix/store/") {
                    refs.insert(token.to_owned());
                }
                if pb.is_dir() && seen_paths.insert(pb.clone()) {
                    queue.push((format!("{owner} (propagated)"), pb, prio.saturating_add(1)));
                }
            }
        }
    }

    (queue, refs.into_iter().collect())
}

/// Build the merged profile directory + `manifest.json` inside `out_dir`, returning the sorted
/// list of `/nix/store/...` runtime references that must be registered with `nix-daemon`.
pub fn assemble_profile_dir(
    manifest: &ProfileManifest,
    out_dir: &Path,
) -> Result<Vec<String>, String> {
    let (inputs, refs) = collect_merge_inputs(manifest);
    let mut root_tree: BTreeMap<OsString, ProfileTreeNode> = BTreeMap::new();

    for (owner, pkg_path, priority) in &inputs {
        if !pkg_path.exists() {
            return Err(format!(
                "profile store path '{}' (element '{owner}') does not exist",
                pkg_path.display()
            ));
        }
        if pkg_path.is_dir() {
            insert_dir_children(
                &mut root_tree,
                pkg_path,
                *priority,
                owner,
                Path::new(""),
                true,
            )?;
        }
    }

    materialize_tree(out_dir, &root_tree)?;

    let manifest_bytes = manifest.to_json_compact()?;
    std::fs::write(out_dir.join("manifest.json"), manifest_bytes)
        .map_err(|e| format!("failed to write profile manifest.json: {e}"))?;

    Ok(refs)
}

/// Assemble the profile symlink farm + `manifest.json` in a temporary directory and upload it
/// directly to `nix-daemon` via `wopAddToStore (7)` with exact runtime `references`.
pub fn build_profile_store_path(
    manifest: &ProfileManifest,
    client: &mut NixDaemonClient,
) -> Result<String, String> {
    let seq = PROFILE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir =
        std::env::temp_dir().join(format!("jix-profile-build-{}-{seq}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir)
        .map_err(|e| format!("failed to create temp dir '{}': {e}", tmp_dir.display()))?;

    let result = (|| {
        let refs = assemble_profile_dir(manifest, &tmp_dir)?;
        // Ensure every referenced store path is valid in the daemon before adding the profile.
        let valid = client.query_valid_paths(&refs)?;
        let missing: Vec<&String> = refs.iter().filter(|r| !valid.contains(*r)).collect();
        if !missing.is_empty() {
            return Err(format!(
                "cannot create profile: {} referenced store path(s) are not valid in /nix/store (first: {})",
                missing.len(),
                missing[0]
            ));
        }
        client.add_path_to_store_with_refs("profile", &tmp_dir, None, true, &refs)
    })();

    let _ = std::fs::remove_dir_all(&tmp_dir);
    result
}

// ---------------------------------------------------------------------------
// Element naming, matching, and derivation metadata extraction
// ---------------------------------------------------------------------------

/// Derive a clean default element name matching upstream Nix (`attrPath` last segment, falling
/// back to store-path `pname` when the last segment is `"default"` or no `attrPath` is present).
pub fn derive_element_name(
    attr_path: Option<&str>,
    store_paths: &[String],
    fallback: Option<&str>,
) -> String {
    if let Some(ap) = attr_path {
        let segs = split_attr_path(ap);
        if let Some(last) = segs.last()
            && !last.is_empty()
            && last != "default"
        {
            return last.clone();
        }
    }
    if let Some(first_sp) = store_paths.first() {
        let (pname, _) = parse_store_path_name(first_sp);
        if !pname.is_empty() {
            return pname;
        }
    }
    fallback.unwrap_or("package").to_owned()
}

/// Disambiguate `base` against existing keys in `elements` (`foo`, `foo-1`, `foo-2`, ...).
pub fn disambiguate_element_name(
    elements: &BTreeMap<String, ProfileElement>,
    base: &str,
) -> String {
    if !elements.contains_key(base) {
        return base.to_owned();
    }
    for n in 1u64.. {
        let cand = format!("{base}-{n}");
        if !elements.contains_key(&cand) {
            return cand;
        }
    }
    unreachable!()
}

/// Select element names from `manifest` matching user selectors (`--all`, `--regex`, exact element
/// name, or exact/prefix store path).
pub fn select_matching_elements(
    manifest: &ProfileManifest,
    selectors: &[String],
    all: bool,
    use_regex: bool,
) -> Result<Vec<String>, String> {
    if all {
        return Ok(manifest.elements.keys().cloned().collect());
    }
    if selectors.is_empty() {
        return Err("specify one or more element names, or pass `--all`".to_owned());
    }

    let mut matched = BTreeSet::new();
    for sel in selectors {
        let mut hit = false;
        if use_regex {
            let re =
                Regex::new(sel).map_err(|e| format!("invalid regular expression '{sel}': {e}"))?;
            for (name, elem) in &manifest.elements {
                let matches_elem = re.is_match(name)
                    || elem.attr_path.as_deref().is_some_and(|a| re.is_match(a))
                    || elem.store_paths.iter().any(|sp| re.is_match(sp));
                if matches_elem {
                    matched.insert(name.clone());
                    hit = true;
                }
            }
        } else if manifest.elements.contains_key(sel) {
            matched.insert(sel.clone());
            hit = true;
        } else {
            // Also allow matching by exact store path or store-path basename.
            for (name, elem) in &manifest.elements {
                if elem
                    .store_paths
                    .iter()
                    .any(|sp| sp == sel || sp.rsplit('/').next().is_some_and(|b| b == sel))
                {
                    matched.insert(name.clone());
                    hit = true;
                }
            }
        }
        if !hit {
            return Err(format!(
                "profile does not contain any element matching '{sel}'"
            ));
        }
    }
    Ok(matched.into_iter().collect())
}

/// Extract optional `meta.priority` and `meta.outputsToInstall` from an evaluated derivation.
fn extract_derivation_profile_meta(vm: &mut Vm, val: Value) -> (Option<i64>, Option<Vec<String>>) {
    let Ok(v) = vm.force(val) else {
        return (None, None);
    };
    let Some(aid) = v.as_attrset() else {
        return (None, None);
    };
    let meta_sym = vm.interner.intern("meta");
    let Some(meta_v) = vm.heap.attrset_get(aid, meta_sym) else {
        return (None, None);
    };
    let Ok(meta_v) = vm.force(meta_v) else {
        return (None, None);
    };
    let Some(meta_aid) = meta_v.as_attrset() else {
        return (None, None);
    };

    let priority = {
        let prio_sym = vm.interner.intern("priority");
        vm.heap
            .attrset_get(meta_aid, prio_sym)
            .and_then(|pv| vm.force(pv).ok())
            .and_then(|pv| vm.heap.get_int(pv))
    };

    let outputs_to_install = {
        let oti_sym = vm.interner.intern("outputsToInstall");
        vm.heap
            .attrset_get(meta_aid, oti_sym)
            .and_then(|lv| vm.force(lv).ok())
            .and_then(|lv| lv.as_list())
            .and_then(|lid| {
                let items: Vec<Value> = vm.heap.list(lid).to_vec();
                let mut names = Vec::with_capacity(items.len());
                for item in items {
                    let forced = vm.force(item).ok()?;
                    let (sid, _) = vm.heap.get_string(forced, &vm.interner)?;
                    names.push(vm.interner.resolve(sid).to_owned());
                }
                (!names.is_empty()).then_some(names)
            })
    };

    (priority, outputs_to_install)
}

/// Choose the effective `OutputSpec` for a derivation when installing into a profile:
/// explicit `^bin,man` / `^*` always wins; otherwise honor `meta.outputsToInstall` if present.
fn effective_install_output_spec(
    requested: &OutputSpec,
    outputs_to_install: Option<Vec<String>>,
) -> OutputSpec {
    match requested {
        OutputSpec::Default => match outputs_to_install {
            Some(names) => OutputSpec::Names(names),
            None => OutputSpec::Default,
        },
        other => other.clone(),
    }
}

// ---------------------------------------------------------------------------
// Formatting helpers (`list`, `history`, `diff-closures`)
// ---------------------------------------------------------------------------

/// Format `manifest` identically to `nix profile list`.
pub fn format_profile_list(manifest: &ProfileManifest, color: bool) -> String {
    if manifest.elements.is_empty() {
        return String::new();
    }
    let bold = if color { "\x1b[1m" } else { "" };
    let cyan = if color { "\x1b[36m" } else { "" };
    let yellow = if color { "\x1b[33m" } else { "" };
    let reset = if color { "\x1b[0m" } else { "" };

    let mut out = String::new();
    for (idx, (name, elem)) in manifest.elements.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let _ = writeln!(out, "{bold}Name:{reset}               {cyan}{name}{reset}");
        if !elem.active {
            let _ = writeln!(out, "{bold}Active:{reset}             {yellow}false{reset}");
        }
        if elem.priority != DEFAULT_PRIORITY {
            let _ = writeln!(out, "{bold}Priority:{reset}           {}", elem.priority);
        }
        if let Some(ref ap) = elem.attr_path {
            let _ = writeln!(out, "{bold}Flake attribute:{reset}    {ap}");
        }
        if let Some(ref orig) = elem.original_url {
            let _ = writeln!(out, "{bold}Original flake URL:{reset} {orig}");
        }
        if let Some(ref locked) = elem.url {
            let _ = writeln!(out, "{bold}Locked flake URL:{reset}   {locked}");
        }
        if let Some(ProfileOutputs::Names(ref outs)) = elem.outputs {
            let _ = writeln!(out, "{bold}Outputs:{reset}            {}", outs.join(", "));
        } else if matches!(elem.outputs, Some(ProfileOutputs::All)) {
            let _ = writeln!(out, "{bold}Outputs:{reset}            *");
        }
        let _ = writeln!(
            out,
            "{bold}Store paths:{reset}        {}",
            elem.store_paths.join(" ")
        );
    }
    out
}

fn summarize_element_versions(elem: &ProfileElement) -> String {
    let mut vers: Vec<String> = Vec::new();
    for sp in &elem.store_paths {
        let (_, ver) = parse_store_path_name(sp);
        let label = if ver.is_empty() { "ε".to_owned() } else { ver };
        if !vers.contains(&label) {
            vers.push(label);
        }
    }
    if vers.is_empty() {
        "ε".to_owned()
    } else {
        vers.join(", ")
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct HistoryElementDiff {
    pub name: String,
    pub from: Option<String>,
    pub to: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ProfileHistoryEntry {
    pub version: u64,
    pub parent_version: Option<u64>,
    pub date: String,
    pub is_current: bool,
    pub store_path: String,
    pub changes: Vec<HistoryElementDiff>,
}

fn diff_manifests_for_history(
    prev: Option<&ProfileManifest>,
    curr: &ProfileManifest,
) -> Vec<HistoryElementDiff> {
    let mut keys = BTreeSet::new();
    if let Some(p) = prev {
        for k in p.elements.keys() {
            keys.insert(k.clone());
        }
    }
    for k in curr.elements.keys() {
        keys.insert(k.clone());
    }

    let mut changes = Vec::new();
    for key in keys {
        let old = prev.and_then(|p| p.elements.get(&key));
        let new = curr.elements.get(&key);
        match (old, new) {
            (None, Some(n)) => changes.push(HistoryElementDiff {
                name: key,
                from: None,
                to: Some(summarize_element_versions(n)),
            }),
            (Some(o), None) => changes.push(HistoryElementDiff {
                name: key,
                from: Some(summarize_element_versions(o)),
                to: None,
            }),
            (Some(o), Some(n)) if o.store_paths != n.store_paths || o.active != n.active => {
                let old_v = summarize_element_versions(o);
                let new_v = summarize_element_versions(n);
                let (from_s, to_s) = if old_v == new_v {
                    // Same version string, different store path (rebuilt)
                    let short = |paths: &[String]| {
                        paths
                            .first()
                            .and_then(|p| p.strip_prefix("/nix/store/"))
                            .map(|s| s[..s.len().min(8)].to_owned())
                            .unwrap_or_else(|| "?".to_owned())
                    };
                    (
                        format!("{old_v} ({})", short(&o.store_paths)),
                        format!("{new_v} ({})", short(&n.store_paths)),
                    )
                } else {
                    (old_v, new_v)
                };
                changes.push(HistoryElementDiff {
                    name: key,
                    from: Some(from_s),
                    to: Some(to_s),
                });
            }
            _ => {}
        }
    }
    changes
}

// ---------------------------------------------------------------------------
// Pending installable resolution for `add` and `upgrade`
// ---------------------------------------------------------------------------

struct PendingProfileEntry {
    /// Explicit element name override (e.g. from `--name` or existing key during `upgrade`).
    explicit_name: Option<String>,
    attr_path: Option<String>,
    original_url: Option<String>,
    locked_url: Option<String>,
    outputs: Option<ProfileOutputs>,
    priority: i64,
    /// Indices into the shared `build_targets` vec `(drv_path, out_name, out_path)`.
    build_indices: Vec<usize>,
    /// Direct pre-existing store paths (no derivation build needed).
    direct_store_paths: Vec<String>,
}

// ---------------------------------------------------------------------------
// Subcommand entry point
// ---------------------------------------------------------------------------

pub fn run_profile_command(
    args: ProfileCliArgs,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    show_trace: bool,
) -> ExitCode {
    let profile_path = resolve_user_profile_path(args.profile.as_deref());
    let is_default_profile = args.profile.is_none();

    match args.action {
        ProfileCommands::List { json } => run_list(&profile_path, json),
        ProfileCommands::Add {
            installables,
            priority,
            name,
            impure,
            include,
            expr,
            file,
            keep_going,
            print_build_logs,
            dry_run,
            cache,
        } => run_add(
            &profile_path,
            is_default_profile,
            &installables,
            priority,
            name.as_deref(),
            impure,
            include,
            expr,
            file.as_deref(),
            keep_going,
            print_build_logs,
            dry_run,
            cache,
            store_override,
            cli_options,
            cli_override_inputs,
            show_trace,
        ),
        ProfileCommands::Remove {
            elements,
            all,
            regex,
            dry_run,
        } => run_remove(
            &profile_path,
            &elements,
            all,
            regex,
            dry_run,
            store_override,
        ),
        ProfileCommands::Upgrade {
            elements,
            all,
            regex,
            impure,
            include,
            keep_going,
            print_build_logs,
            dry_run,
            cache,
        } => run_upgrade(
            &profile_path,
            &elements,
            all,
            regex,
            impure,
            include,
            keep_going,
            print_build_logs,
            dry_run,
            cache,
            store_override,
            cli_options,
            cli_override_inputs,
            show_trace,
        ),
        ProfileCommands::History { json } => run_history(&profile_path, json),
        ProfileCommands::DiffClosures { all, json } => {
            run_diff_closures(&profile_path, all, json, store_override)
        }
        ProfileCommands::Rollback { to, dry_run } => run_rollback(&profile_path, to, dry_run),
        ProfileCommands::WipeHistory {
            older_than,
            dry_run,
        } => run_wipe_history(&profile_path, older_than.as_deref(), dry_run),
    }
}

fn run_list(profile_path: &Path, json: bool) -> ExitCode {
    let manifest = match ProfileManifest::load_from_profile_path(profile_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if json {
        match manifest.to_json_compact() {
            Ok(s) => {
                println!("{s}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        }
    } else {
        let color = std::io::stdout().is_terminal();
        print!("{}", format_profile_list(&manifest, color));
        ExitCode::SUCCESS
    }
}

#[allow(clippy::too_many_arguments)]
fn run_add(
    profile_path: &Path,
    is_default_profile: bool,
    installables: &[String],
    cli_priority: Option<i64>,
    explicit_name: Option<&str>,
    impure: bool,
    include: Vec<String>,
    expr: bool,
    file: Option<&Path>,
    keep_going: bool,
    print_build_logs: bool,
    dry_run: bool,
    cache: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    show_trace: bool,
) -> ExitCode {
    if explicit_name.is_some() && installables.len() > 1 {
        eprintln!("error: `--name` can only be used when adding a single installable");
        return ExitCode::FAILURE;
    }

    // Fail fast before building if the target profile is an incompatible legacy nix-env profile.
    if let Err(e) = ProfileManifest::load_from_profile_path(profile_path) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }

    let cfg = JixConfig::load();
    let db = if cache || cfg.enable_cache {
        EvalCache::open(&crate::cache_db_path(&cfg)).ok()
    } else {
        None
    };

    let mut vm = Vm::new();
    crate::apply_cli_overrides_pairs(&mut vm, store_override, cli_options, cli_override_inputs);
    if impure {
        vm.allow_impure = true;
    }
    if keep_going {
        vm.config.keep_going = true;
    }
    if print_build_logs {
        vm.config.print_build_logs = true;
    }
    if let Some(ref d) = db {
        vm.attach_l15_cache(d);
    }
    crate::apply_includes(&mut vm, include);

    let mut build_targets: Vec<(String, String, String)> = Vec::new();
    let mut pending_entries: Vec<PendingProfileEntry> = Vec::with_capacity(installables.len());

    // Optional shared `-f <file>` root evaluated once
    let file_root = if let Some(fpath) = file {
        match crate::eval_file_root(&mut vm, fpath, &[], &[]) {
            Ok(v) => Some(v),
            Err(e) => {
                diagnostics::render_error_opts(&vm, &e, show_trace);
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    for raw_spec in installables {
        let (base, out_spec) = split_output_spec(raw_spec);

        // Case 1: Direct `/nix/store/<hash>-<name>` store path (not a `.drv`)
        if !expr && file.is_none() && base.starts_with("/nix/store/") && !base.ends_with(".drv") {
            let sp = base.trim_end_matches('/').to_owned();
            if !Path::new(&sp).exists() {
                eprintln!("error: store path '{sp}' does not exist");
                return ExitCode::FAILURE;
            }
            pending_entries.push(PendingProfileEntry {
                explicit_name: explicit_name.map(str::to_owned),
                attr_path: None,
                original_url: None,
                locked_url: None,
                outputs: None,
                priority: cli_priority.unwrap_or(DEFAULT_PRIORITY),
                build_indices: Vec::new(),
                direct_store_paths: vec![sp],
            });
            continue;
        }

        // Case 2: Direct `/nix/store/<hash>-<name>.drv` derivation path
        if !expr && file.is_none() && base.starts_with("/nix/store/") && base.ends_with(".drv") {
            let start = build_targets.len();
            if let Err(msg) =
                crate::collect_drv_path_with_outputs(&vm, base, &out_spec, &mut build_targets)
            {
                eprintln!("error: {raw_spec}: {msg}");
                return ExitCode::FAILURE;
            }
            let indices: Vec<usize> = (start..build_targets.len()).collect();
            pending_entries.push(PendingProfileEntry {
                explicit_name: explicit_name.map(str::to_owned),
                attr_path: None,
                original_url: None,
                locked_url: None,
                outputs: None,
                priority: cli_priority.unwrap_or(DEFAULT_PRIORITY),
                build_indices: indices,
                direct_store_paths: Vec::new(),
            });
            continue;
        }

        // Case 3: `-f <file>` attribute path
        if let Some(root) = file_root {
            let val = match crate::select_dotted_attr(&mut vm, root, base) {
                Ok(v) => v,
                Err(msg) => {
                    eprintln!("error: {msg}");
                    return ExitCode::FAILURE;
                }
            };
            let (meta_prio, meta_oti) = extract_derivation_profile_meta(&mut vm, val);
            let eff_spec = effective_install_output_spec(&out_spec, meta_oti);
            let start = build_targets.len();
            if let Err(msg) = crate::collect_build_targets_with_outputs(
                &mut vm,
                val,
                &eff_spec,
                &mut build_targets,
                0,
            ) {
                eprintln!("error: {raw_spec}: {msg}");
                return ExitCode::FAILURE;
            }
            let indices: Vec<usize> = (start..build_targets.len()).collect();
            pending_entries.push(PendingProfileEntry {
                explicit_name: explicit_name.map(str::to_owned),
                attr_path: None,
                original_url: None,
                locked_url: None,
                outputs: None,
                priority: cli_priority.or(meta_prio).unwrap_or(DEFAULT_PRIORITY),
                build_indices: indices,
                direct_store_paths: Vec::new(),
            });
            continue;
        }

        // Case 4: `--expr` raw Nix expression
        if expr {
            let val = match vm.eval_str(base) {
                Ok(v) => v,
                Err(e) => {
                    diagnostics::render_error_opts(&vm, &e, show_trace);
                    return ExitCode::FAILURE;
                }
            };
            let (meta_prio, meta_oti) = extract_derivation_profile_meta(&mut vm, val);
            let eff_spec = effective_install_output_spec(&out_spec, meta_oti);
            let start = build_targets.len();
            if let Err(msg) = crate::collect_build_targets_with_outputs(
                &mut vm,
                val,
                &eff_spec,
                &mut build_targets,
                0,
            ) {
                eprintln!("error: {raw_spec}: {msg}");
                return ExitCode::FAILURE;
            }
            let indices: Vec<usize> = (start..build_targets.len()).collect();
            pending_entries.push(PendingProfileEntry {
                explicit_name: explicit_name.map(str::to_owned),
                attr_path: None,
                original_url: None,
                locked_url: None,
                outputs: None,
                priority: cli_priority.or(meta_prio).unwrap_or(DEFAULT_PRIORITY),
                build_indices: indices,
                direct_store_paths: Vec::new(),
            });
            continue;
        }

        // Case 5: Flake installable (`nixpkgs#hello`, `.#foo^bin,man`, `github:owner/repo`, `.`)
        let inst = parse_installable(raw_spec).unwrap_or_else(|| jix_vm::Installable {
            flake_ref: base.to_owned(),
            attr_path: None,
        });
        let resolved = match eval_installable_resolved(&mut vm, &inst, true) {
            Ok(r) => r,
            Err(e) => {
                diagnostics::render_error_opts(&vm, &e, show_trace);
                return ExitCode::FAILURE;
            }
        };
        let (meta_prio, meta_oti) = extract_derivation_profile_meta(&mut vm, resolved.value);
        let eff_spec = effective_install_output_spec(&out_spec, meta_oti);
        let start = build_targets.len();
        if let Err(msg) = crate::collect_build_targets_with_outputs(
            &mut vm,
            resolved.value,
            &eff_spec,
            &mut build_targets,
            0,
        ) {
            eprintln!("error: {raw_spec}: {msg}");
            return ExitCode::FAILURE;
        }
        let indices: Vec<usize> = (start..build_targets.len()).collect();
        if indices.is_empty() {
            eprintln!("error: '{raw_spec}' did not evaluate to a derivation");
            return ExitCode::FAILURE;
        }
        pending_entries.push(PendingProfileEntry {
            explicit_name: explicit_name.map(str::to_owned),
            attr_path: (!resolved.resolved_attr_path.is_empty())
                .then_some(resolved.resolved_attr_path),
            original_url: Some(resolved.original_url),
            locked_url: Some(resolved.locked_url),
            outputs: Some(ProfileOutputs::from_output_spec(&out_spec)),
            priority: cli_priority.or(meta_prio).unwrap_or(DEFAULT_PRIORITY),
            build_indices: indices,
            direct_store_paths: Vec::new(),
        });
    }

    if let Some(d) = db {
        vm.flush_l15_cache(&d);
    }

    if dry_run {
        if !build_targets.is_empty() {
            match dry_run_derivations_with_store(&vm, &build_targets, store_override) {
                Ok(missing) => eprint!("{}", missing.format_summary(build_targets.len())),
                Err(msg) => {
                    eprintln!("error: {msg}");
                    return ExitCode::FAILURE;
                }
            }
        }
        for entry in &pending_entries {
            let mut sps = entry.direct_store_paths.clone();
            for &idx in &entry.build_indices {
                sps.push(build_targets[idx].2.clone());
            }
            let name = entry
                .explicit_name
                .clone()
                .unwrap_or_else(|| derive_element_name(entry.attr_path.as_deref(), &sps, None));
            println!("would add '{name}': {}", sps.join(" "));
        }
        std::mem::forget(vm);
        return ExitCode::SUCCESS;
    }

    // Realize all derivations in one batched nix-daemon call!
    let realized_paths: Vec<String> = if build_targets.is_empty() {
        Vec::new()
    } else {
        match build_derivations_with_store(&vm, &build_targets, store_override, true) {
            Ok(outcomes) => outcomes.into_iter().map(|o| o.output_path).collect(),
            Err(msg) => {
                eprintln!("error: {msg}");
                return ExitCode::FAILURE;
            }
        }
    };

    // Acquire exclusive profile lock and reload the latest manifest from disk so concurrent
    // `jix profile` mutations never clobber each other (`tla/ProfileOps.tla`: `NoLostUpdates`).
    let _lock = match acquire_profile_lock(profile_path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: {e}");
            std::mem::forget(vm);
            return ExitCode::FAILURE;
        }
    };
    let mut manifest = match ProfileManifest::load_from_profile_path(profile_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            std::mem::forget(vm);
            return ExitCode::FAILURE;
        }
    };

    // Merge new elements into the latest manifest under the exclusive lock
    let mut added_summary: Vec<(String, Vec<String>, bool)> = Vec::new();
    let mut changed = false;

    for entry in pending_entries {
        let mut store_paths = entry.direct_store_paths;
        for idx in entry.build_indices {
            let sp = realized_paths[idx].clone();
            if !store_paths.contains(&sp) {
                store_paths.push(sp);
            }
        }
        store_paths.sort();

        let elem = ProfileElement {
            active: true,
            attr_path: entry.attr_path,
            original_url: entry.original_url,
            outputs: entry.outputs,
            priority: entry.priority,
            store_paths: store_paths.clone(),
            url: entry.locked_url,
            extra: BTreeMap::new(),
        };

        // Check if an identical or same-origin element is already present.
        let existing_same = manifest.elements.iter().find(|(k, v)| {
            if let Some(ref exp) = entry.explicit_name {
                return *k == exp;
            }
            if elem.is_flake()
                && v.original_url == elem.original_url
                && v.attr_path == elem.attr_path
                && v.outputs == elem.outputs
            {
                return true;
            }
            v.store_paths == elem.store_paths
        });

        let (final_name, updated_existing) =
            if let Some((existing_key, existing_val)) = existing_same {
                if *existing_val == elem {
                    eprintln!("note: '{existing_key}' is already installed in profile (unchanged)");
                    continue;
                }
                (existing_key.clone(), true)
            } else {
                let base = entry.explicit_name.unwrap_or_else(|| {
                    derive_element_name(elem.attr_path.as_deref(), &elem.store_paths, None)
                });
                (disambiguate_element_name(&manifest.elements, &base), false)
            };

        manifest.elements.insert(final_name.clone(), elem);
        added_summary.push((final_name, store_paths, updated_existing));
        changed = true;
    }

    if !changed {
        std::mem::forget(vm);
        return ExitCode::SUCCESS;
    }

    let exit = commit_manifest_generation(
        profile_path,
        is_default_profile,
        &manifest,
        &vm.config,
        store_override,
        |gen_num, store_path| {
            for (name, sps, was_update) in &added_summary {
                let verb = if *was_update { "Updated" } else { "Added" };
                eprintln!("{verb} '{name}' ({})", sps.join(" "));
            }
            eprintln!(
                "✓ Profile '{}' switched to generation {gen_num} ({store_path})",
                profile_path.display()
            );
        },
    );
    std::mem::forget(vm);
    exit
}

fn run_remove(
    profile_path: &Path,
    elements: &[String],
    all: bool,
    use_regex: bool,
    dry_run: bool,
    store_override: Option<&str>,
) -> ExitCode {
    // Acquire exclusive profile lock (skipped in `--dry-run`) before reading & mutating.
    let _lock = if !dry_run {
        match acquire_profile_lock(profile_path) {
            Ok(l) => Some(l),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let mut manifest = match ProfileManifest::load_from_profile_path(profile_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if manifest.elements.is_empty() {
        eprintln!(
            "profile '{}' has no installed packages",
            profile_path.display()
        );
        return ExitCode::SUCCESS;
    }

    let targets = match select_matching_elements(&manifest, elements, all, use_regex) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if dry_run {
        for name in &targets {
            if let Some(elem) = manifest.elements.get(name) {
                println!("would remove '{name}' ({})", elem.store_paths.join(" "));
            }
        }
        return ExitCode::SUCCESS;
    }

    for name in &targets {
        manifest.elements.remove(name);
    }

    let cfg = JixConfig::load();
    commit_manifest_generation(
        profile_path,
        false,
        &manifest,
        &cfg,
        store_override,
        |gen_num, store_path| {
            for name in &targets {
                eprintln!("Removed '{name}'");
            }
            eprintln!(
                "✓ Profile '{}' switched to generation {gen_num} ({store_path})",
                profile_path.display()
            );
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn run_upgrade(
    profile_path: &Path,
    elements: &[String],
    all: bool,
    use_regex: bool,
    impure: bool,
    include: Vec<String>,
    keep_going: bool,
    print_build_logs: bool,
    dry_run: bool,
    cache: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    show_trace: bool,
) -> ExitCode {
    let manifest = match ProfileManifest::load_from_profile_path(profile_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if manifest.elements.is_empty() {
        eprintln!(
            "profile '{}' has no installed packages",
            profile_path.display()
        );
        return ExitCode::SUCCESS;
    }

    let selected = match select_matching_elements(&manifest, elements, all, use_regex) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let upgradeable: Vec<(String, ProfileElement)> = selected
        .into_iter()
        .filter_map(|name| {
            let elem = manifest.elements.get(&name)?.clone();
            if elem.is_flake() {
                Some((name, elem))
            } else {
                if !all {
                    eprintln!(
                        "warning: skipping '{name}' (not installed from a flake; cannot upgrade)"
                    );
                }
                None
            }
        })
        .collect();

    if upgradeable.is_empty() {
        eprintln!("no flake-based packages selected to upgrade");
        return ExitCode::SUCCESS;
    }

    let cfg = JixConfig::load();
    let db = if cache || cfg.enable_cache {
        EvalCache::open(&crate::cache_db_path(&cfg)).ok()
    } else {
        None
    };

    let mut vm = Vm::new();
    crate::apply_cli_overrides_pairs(&mut vm, store_override, cli_options, cli_override_inputs);
    if impure {
        vm.allow_impure = true;
    }
    if keep_going {
        vm.config.keep_going = true;
    }
    if print_build_logs {
        vm.config.print_build_logs = true;
    }
    if let Some(ref d) = db {
        vm.attach_l15_cache(d);
    }
    crate::apply_includes(&mut vm, include);

    let mut build_targets: Vec<(String, String, String)> = Vec::new();
    let mut pending: Vec<(String, ProfileElement, String, Vec<usize>)> = Vec::new();

    for (name, old_elem) in &upgradeable {
        let orig_url = old_elem.original_url.as_deref().unwrap();
        let attr_path = old_elem.attr_path.as_deref().unwrap();
        let inst = jix_vm::Installable {
            flake_ref: orig_url.to_owned(),
            attr_path: Some(attr_path.to_owned()),
        };
        let resolved = match eval_installable_resolved(&mut vm, &inst, false) {
            Ok(r) => r,
            Err(e) => {
                diagnostics::render_error_opts(&vm, &e, show_trace);
                return ExitCode::FAILURE;
            }
        };
        let requested_spec = old_elem
            .outputs
            .as_ref()
            .map(ProfileOutputs::to_output_spec)
            .unwrap_or(OutputSpec::Default);
        let (_, meta_oti) = extract_derivation_profile_meta(&mut vm, resolved.value);
        let eff_spec = effective_install_output_spec(&requested_spec, meta_oti);

        let start = build_targets.len();
        if let Err(msg) = crate::collect_build_targets_with_outputs(
            &mut vm,
            resolved.value,
            &eff_spec,
            &mut build_targets,
            0,
        ) {
            eprintln!("error: upgrading '{name}': {msg}");
            return ExitCode::FAILURE;
        }
        let indices: Vec<usize> = (start..build_targets.len()).collect();
        pending.push((name.clone(), old_elem.clone(), resolved.locked_url, indices));
    }

    if let Some(d) = db {
        vm.flush_l15_cache(&d);
    }

    // Filter to packages whose evaluated store paths or locked URL actually changed!
    let mut changed_targets: Vec<(String, String, String)> = Vec::new();
    let mut upgrades: Vec<(String, ProfileElement, String, Vec<usize>)> = Vec::new();

    for (name, old_elem, new_locked_url, indices) in pending {
        let mut expected_out_paths: Vec<String> = indices
            .iter()
            .map(|&i| build_targets[i].2.clone())
            .collect();
        expected_out_paths.sort();
        let mut old_sorted = old_elem.store_paths.clone();
        old_sorted.sort();
        if expected_out_paths == old_sorted
            && old_elem.url.as_deref() == Some(new_locked_url.as_str())
        {
            continue;
        }
        let start = changed_targets.len();
        for i in indices {
            changed_targets.push(build_targets[i].clone());
        }
        let new_indices: Vec<usize> = (start..changed_targets.len()).collect();
        upgrades.push((name, old_elem, new_locked_url, new_indices));
    }

    if upgrades.is_empty() {
        eprintln!(
            "All {} selected package(s) are already up-to-date.",
            upgradeable.len()
        );
        std::mem::forget(vm);
        return ExitCode::SUCCESS;
    }

    if dry_run {
        if !changed_targets.is_empty() {
            match dry_run_derivations_with_store(&vm, &changed_targets, store_override) {
                Ok(missing) => eprint!("{}", missing.format_summary(changed_targets.len())),
                Err(msg) => {
                    eprintln!("error: {msg}");
                    return ExitCode::FAILURE;
                }
            }
        }
        for (name, old_elem, _, indices) in &upgrades {
            let old_ver = summarize_element_versions(old_elem);
            let new_sps: Vec<String> = indices
                .iter()
                .map(|&i| changed_targets[i].2.clone())
                .collect();
            let tmp_new = ProfileElement {
                store_paths: new_sps,
                ..old_elem.clone()
            };
            let new_ver = summarize_element_versions(&tmp_new);
            println!("would upgrade '{name}': {old_ver} -> {new_ver}");
        }
        std::mem::forget(vm);
        return ExitCode::SUCCESS;
    }

    let realized_paths: Vec<String> =
        match build_derivations_with_store(&vm, &changed_targets, store_override, true) {
            Ok(outcomes) => outcomes.into_iter().map(|o| o.output_path).collect(),
            Err(msg) => {
                eprintln!("error: {msg}");
                return ExitCode::FAILURE;
            }
        };

    // Acquire exclusive profile lock and reload the latest manifest so concurrent profile
    // mutations during slow builds are preserved (`tla/ProfileOps.tla`: `NoLostUpdates`).
    let _lock = match acquire_profile_lock(profile_path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: {e}");
            std::mem::forget(vm);
            return ExitCode::FAILURE;
        }
    };
    let mut manifest = match ProfileManifest::load_from_profile_path(profile_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: {e}");
            std::mem::forget(vm);
            return ExitCode::FAILURE;
        }
    };

    let mut summary_lines: Vec<String> = Vec::new();
    for (name, old_elem, new_locked_url, indices) in upgrades {
        let old_ver = summarize_element_versions(&old_elem);
        let mut new_sps: Vec<String> = indices.iter().map(|&i| realized_paths[i].clone()).collect();
        new_sps.sort();
        new_sps.dedup();

        // Only update elements that are still present in the latest manifest.
        let mut updated = manifest.elements.get(&name).cloned().unwrap_or(old_elem);
        updated.store_paths = new_sps;
        updated.url = Some(new_locked_url);
        let new_ver = summarize_element_versions(&updated);
        manifest.elements.insert(name.clone(), updated);
        summary_lines.push(format!("Upgraded '{name}': {old_ver} -> {new_ver}"));
    }

    let exit = commit_manifest_generation(
        profile_path,
        false,
        &manifest,
        &vm.config,
        store_override,
        |gen_num, store_path| {
            for line in &summary_lines {
                eprintln!("{line}");
            }
            eprintln!(
                "✓ Profile '{}' switched to generation {gen_num} ({store_path})",
                profile_path.display()
            );
        },
    );
    std::mem::forget(vm);
    exit
}

fn commit_manifest_generation<F: FnOnce(u64, &str)>(
    profile_path: &Path,
    is_default_profile: bool,
    manifest: &ProfileManifest,
    cfg: &JixConfig,
    store_override: Option<&str>,
    on_success: F,
) -> ExitCode {
    let mut client = match NixDaemonClient::connect_configured(store_override, cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: failed to connect to nix-daemon: {e}");
            return ExitCode::FAILURE;
        }
    };

    let store_path = match build_profile_store_path(manifest, &mut client) {
        Ok(sp) => sp,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    match create_and_switch_generation(profile_path, &store_path, Some(&mut client)) {
        Ok((gen_num, _)) => {
            if is_default_profile {
                ensure_default_home_profile_link(profile_path);
            }
            on_success(gen_num, &store_path);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run_history(profile_path: &Path, json: bool) -> ExitCode {
    let mut gens = match list_profile_generations(profile_path, ProfileKind::Generic) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if gens.is_empty() {
        if json {
            println!("[]");
        } else {
            eprintln!(
                "no generations found for profile '{}'",
                profile_path.display()
            );
        }
        return ExitCode::SUCCESS;
    }

    // Oldest -> newest, matching `nix profile history`.
    gens.reverse();

    let mut entries: Vec<ProfileHistoryEntry> = Vec::with_capacity(gens.len());
    let mut prev_manifest: Option<ProfileManifest> = None;
    let mut prev_version: Option<u64> = None;

    for g in &gens {
        let curr_manifest =
            ProfileManifest::load_from_profile_path(&g.link_path).unwrap_or_default();
        let changes = diff_manifests_for_history(prev_manifest.as_ref(), &curr_manifest);
        let date = g
            .timestamp_secs
            .map(|ts| format_utc_timestamp(ts)[..10].to_owned())
            .unwrap_or_else(|| "unknown".to_owned());

        entries.push(ProfileHistoryEntry {
            version: g.number,
            parent_version: prev_version,
            date,
            is_current: g.is_current,
            store_path: g.store_path.clone(),
            changes,
        });
        prev_manifest = Some(curr_manifest);
        prev_version = Some(g.number);
    }

    if json {
        match serde_json::to_string_pretty(&entries) {
            Ok(s) => {
                println!("{s}");
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let color = std::io::stdout().is_terminal();
    let bold = if color { "\x1b[1m" } else { "" };
    let green = if color { "\x1b[32m" } else { "" };
    let red = if color { "\x1b[31m" } else { "" };
    let cyan = if color { "\x1b[36m" } else { "" };
    let dim = if color { "\x1b[2m" } else { "" };
    let reset = if color { "\x1b[0m" } else { "" };

    for (idx, entry) in entries.iter().enumerate() {
        if idx > 0 {
            println!();
        }
        let parent_suffix = entry
            .parent_version
            .map(|p| format!(" <- {p}"))
            .unwrap_or_default();
        let current_tag = if entry.is_current {
            format!(" {green}(current){reset}")
        } else {
            String::new()
        };
        println!(
            "{bold}Version {} ({}){parent_suffix}{reset}{current_tag}:",
            entry.version, entry.date
        );
        if entry.changes.is_empty() {
            println!("  {dim}(no changes){reset}");
        } else {
            for ch in &entry.changes {
                let from_str = ch.from.as_deref().unwrap_or("∅");
                let to_str = ch.to.as_deref().unwrap_or("∅");
                let (fc, tc) = match (&ch.from, &ch.to) {
                    (None, Some(_)) => (dim, green),
                    (Some(_), None) => (red, dim),
                    _ => (red, green),
                };
                println!(
                    "  {cyan}{}{reset}: {fc}{from_str}{reset} -> {tc}{to_str}{reset}",
                    ch.name
                );
            }
        }
    }

    ExitCode::SUCCESS
}

fn run_diff_closures(
    profile_path: &Path,
    show_all: bool,
    json: bool,
    store_override: Option<&str>,
) -> ExitCode {
    let mut gens = match list_profile_generations(profile_path, ProfileKind::Generic) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if gens.len() < 2 {
        if json {
            println!("[]");
        } else {
            eprintln!(
                "profile '{}' has fewer than 2 generations to diff",
                profile_path.display()
            );
        }
        return ExitCode::SUCCESS;
    }

    gens.reverse(); // oldest -> newest
    let cfg = JixConfig::load();
    let color = std::io::stdout().is_terminal();

    let mut json_reports: Vec<serde_json::Value> = Vec::new();
    let mut printed_any = false;

    for pair in gens.windows(2) {
        let prev = &pair[0];
        let curr = &pair[1];
        if prev.store_path == curr.store_path && !show_all {
            continue;
        }
        let report =
            match diff_store_closures(&prev.store_path, &curr.store_path, store_override, &cfg) {
                Ok(mut r) => {
                    r.from_label = format!("Version {}", prev.number);
                    r.to_label = format!("Version {}", curr.number);
                    r
                }
                Err(e) => {
                    eprintln!(
                        "warning: failed to diff Version {} -> {}: {e}",
                        prev.number, curr.number
                    );
                    continue;
                }
            };

        if !show_all && !report.has_version_changes() {
            continue;
        }

        if json {
            if let Ok(json_str) = format_closure_diff_json(&report)
                && let Ok(val) = serde_json::from_str::<serde_json::Value>(&json_str)
            {
                json_reports.push(serde_json::json!({
                    "fromVersion": prev.number,
                    "toVersion": curr.number,
                    "diff": val,
                }));
            }
        } else {
            if printed_any {
                println!();
            }
            println!("Version {} -> {}:", prev.number, curr.number);
            print!("{}", format_closure_diff(&report, color));
            printed_any = true;
        }
    }

    if json {
        match serde_json::to_string_pretty(&json_reports) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else if !printed_any {
        eprintln!("no closure differences between profile generations");
    }

    ExitCode::SUCCESS
}

fn run_rollback(profile_path: &Path, target_gen: Option<u64>, dry_run: bool) -> ExitCode {
    let _lock = if !dry_run {
        match acquire_profile_lock(profile_path) {
            Ok(l) => Some(l),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let gens = match list_profile_generations(profile_path, ProfileKind::Generic) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let target = match select_rollback_target(&gens, target_gen) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let Some(link_name) = target.link_path.file_name() else {
        eprintln!(
            "error: invalid generation link '{}'",
            target.link_path.display()
        );
        return ExitCode::FAILURE;
    };

    if dry_run {
        println!(
            "would roll back '{}' to generation {} ({})",
            profile_path.display(),
            target.number,
            target.store_path
        );
        return ExitCode::SUCCESS;
    }

    if let Err(e) = atomic_switch_symlink(profile_path, Path::new(link_name)) {
        eprintln!("error: {e}");
        return ExitCode::FAILURE;
    }

    eprintln!(
        "✓ Switched '{}' to generation {} ({})",
        profile_path.display(),
        target.number,
        target.store_path
    );
    ExitCode::SUCCESS
}

fn run_wipe_history(profile_path: &Path, older_than: Option<&str>, dry_run: bool) -> ExitCode {
    let threshold_secs = match older_than {
        Some(spec) => match parse_older_than_secs(spec) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

    let _lock = if !dry_run {
        match acquire_profile_lock(profile_path) {
            Ok(l) => Some(l),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let gens = match list_profile_generations(profile_path, ProfileKind::Generic) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let mut to_remove = Vec::new();
    for g in gens {
        if g.is_current {
            continue;
        }
        if let Some(min_age) = threshold_secs {
            let age = g
                .timestamp_secs
                .map(|ts| now_secs.saturating_sub(ts))
                .unwrap_or(0);
            if age < min_age {
                continue;
            }
        }
        to_remove.push(g);
    }

    if to_remove.is_empty() {
        eprintln!(
            "no non-current generations to remove in '{}'",
            profile_path.display()
        );
        return ExitCode::SUCCESS;
    }

    // Oldest first for clean log output
    to_remove.reverse();
    let mut removed_count = 0usize;
    for g in &to_remove {
        if dry_run {
            println!(
                "would remove generation {} ({})",
                g.number,
                g.link_path.display()
            );
        } else {
            match std::fs::remove_file(&g.link_path) {
                Ok(()) => {
                    eprintln!("removing profile version {}", g.number);
                    removed_count += 1;
                }
                Err(e) => {
                    eprintln!("error: failed to remove '{}': {e}", g.link_path.display());
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    if !dry_run {
        eprintln!(
            "✓ Removed {removed_count} profile generation(s) (run `jix gc` to reclaim disk space)"
        );
    }
    ExitCode::SUCCESS
}

// ---------------------------------------------------------------------------
// Unit tests (strictly synthetic store paths — zero real `/nix/store/` hashes!)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const SYNTH_HELLO: &str = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello-2.12.1";
    const SYNTH_JQ: &str = "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-jq-1.7.1";
    const SYNTH_RG: &str = "/nix/store/cccccccccccccccccccccccccccccccc-ripgrep-14.1.0";
    const SYNTH_PROFILE_1: &str = "/nix/store/11111111111111111111111111111111-profile";
    const SYNTH_PROFILE_2: &str = "/nix/store/22222222222222222222222222222222-profile";

    #[test]
    fn manifest_v3_roundtrip_matches_nix_schema() {
        let nix_json = format!(
            r#"{{"elements":{{"gh":{{"active":true,"attrPath":"legacyPackages.x86_64-linux.gh","originalUrl":"flake:j","outputs":null,"priority":5,"storePaths":["{SYNTH_HELLO}"],"url":"github:owner/repo/0123456789abcdef0123456789abcdef01234567?narHash=sha256-test"}},"plain":{{"active":true,"priority":5,"storePaths":["{SYNTH_JQ}"]}}}},"version":3}}"#
        );
        let parsed = ProfileManifest::from_json_str(&nix_json).unwrap();
        assert_eq!(parsed.version, 3);
        assert_eq!(parsed.elements.len(), 2);

        let gh = &parsed.elements["gh"];
        assert!(gh.active);
        assert!(gh.is_flake());
        assert_eq!(gh.outputs, Some(ProfileOutputs::Default));
        assert_eq!(gh.priority, 5);

        let plain = &parsed.elements["plain"];
        assert!(!plain.is_flake());
        assert_eq!(plain.outputs, None);

        // Re-serialization must produce byte-for-byte identical canonical JSON!
        let reserialized = parsed.to_json_compact().unwrap();
        assert_eq!(reserialized, nix_json);
    }

    #[test]
    fn manifest_v3_preserves_explicit_outputs_and_unknown_fields() {
        let input = format!(
            r#"{{"elements":{{"tool":{{"active":true,"attrPath":"packages.x86_64-linux.tool","futureField":42,"originalUrl":"flake:nixpkgs","outputs":["bin","man"],"priority":3,"storePaths":["{SYNTH_RG}"],"url":"github:NixOS/nixpkgs/deadbeef"}}}} ,"version":3}}"#
        );
        let parsed = ProfileManifest::from_json_str(&input).unwrap();
        let tool = &parsed.elements["tool"];
        assert_eq!(
            tool.outputs,
            Some(ProfileOutputs::Names(vec![
                "bin".to_owned(),
                "man".to_owned()
            ]))
        );
        assert_eq!(tool.priority, 3);
        assert_eq!(
            tool.extra.get("futureField"),
            Some(&serde_json::Value::from(42))
        );

        let out_json: serde_json::Value =
            serde_json::from_str(&parsed.to_json_compact().unwrap()).unwrap();
        assert_eq!(out_json["elements"]["tool"]["futureField"], 42);
        assert_eq!(
            out_json["elements"]["tool"]["outputs"],
            serde_json::json!(["bin", "man"])
        );
    }

    #[test]
    fn manifest_v2_array_upgrades_cleanly_to_v3() {
        let v2 = format!(
            r#"{{"elements":[{{"active":true,"attrPath":"packages.x86_64-linux.hello","originalUrl":"flake:nixpkgs","outputs":null,"priority":5,"storePaths":["{SYNTH_HELLO}"],"url":"github:NixOS/nixpkgs/abc"}},{{"active":true,"priority":5,"storePaths":["{SYNTH_JQ}"]}}],"version":2}}"#
        );
        let parsed = ProfileManifest::from_json_str(&v2).unwrap();
        assert_eq!(parsed.version, 3);
        assert!(parsed.elements.contains_key("hello"));
        assert!(parsed.elements.contains_key("jq"));
    }

    #[test]
    fn element_naming_and_disambiguation() {
        assert_eq!(
            derive_element_name(
                Some("legacyPackages.x86_64-linux.gh"),
                &[SYNTH_HELLO.to_owned()],
                None
            ),
            "gh"
        );
        // `default` falls back to store path pname
        assert_eq!(
            derive_element_name(
                Some("packages.x86_64-linux.default"),
                &[SYNTH_RG.to_owned()],
                None
            ),
            "ripgrep"
        );
        let mut map = BTreeMap::new();
        let dummy = ProfileElement {
            active: true,
            attr_path: None,
            original_url: None,
            outputs: None,
            priority: 5,
            store_paths: vec![SYNTH_HELLO.to_owned()],
            url: None,
            extra: BTreeMap::new(),
        };
        map.insert("hello".to_owned(), dummy.clone());
        assert_eq!(disambiguate_element_name(&map, "hello"), "hello-1");
        map.insert("hello-1".to_owned(), dummy);
        assert_eq!(disambiguate_element_name(&map, "hello"), "hello-2");
    }

    #[test]
    fn element_selection_supports_name_store_path_regex_and_all() {
        let mut manifest = ProfileManifest::default();
        manifest.elements.insert(
            "hello".to_owned(),
            ProfileElement {
                active: true,
                attr_path: Some("packages.x86_64-linux.hello".to_owned()),
                original_url: Some("flake:nixpkgs".to_owned()),
                outputs: Some(ProfileOutputs::Default),
                priority: 5,
                store_paths: vec![SYNTH_HELLO.to_owned()],
                url: None,
                extra: BTreeMap::new(),
            },
        );
        manifest.elements.insert(
            "jq".to_owned(),
            ProfileElement {
                active: true,
                attr_path: Some("packages.x86_64-linux.jq".to_owned()),
                original_url: Some("flake:nixpkgs".to_owned()),
                outputs: Some(ProfileOutputs::Default),
                priority: 5,
                store_paths: vec![SYNTH_JQ.to_owned()],
                url: None,
                extra: BTreeMap::new(),
            },
        );

        assert_eq!(
            select_matching_elements(&manifest, &["hello".to_owned()], false, false).unwrap(),
            vec!["hello"]
        );
        assert_eq!(
            select_matching_elements(&manifest, &[SYNTH_JQ.to_owned()], false, false).unwrap(),
            vec!["jq"]
        );
        assert_eq!(
            select_matching_elements(&manifest, &["^j.*".to_owned()], false, true).unwrap(),
            vec!["jq"]
        );
        assert_eq!(
            select_matching_elements(&manifest, &[], true, false).unwrap(),
            vec!["hello", "jq"]
        );
        assert!(
            select_matching_elements(&manifest, &["missing".to_owned()], false, false).is_err()
        );
    }

    #[test]
    fn assemble_profile_dir_merges_dirs_respects_priority_and_detects_conflicts() {
        let tmp =
            std::env::temp_dir().join(format!("jix-profile-merge-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let pkg_a = tmp.join("pkg-a");
        let pkg_b = tmp.join("pkg-b");
        let pkg_prop = tmp.join("pkg-prop");
        let out_ok = tmp.join("out-ok");
        let out_conflict = tmp.join("out-conflict");

        std::fs::create_dir_all(pkg_a.join("bin")).unwrap();
        std::fs::create_dir_all(pkg_a.join("etc")).unwrap();
        std::fs::create_dir_all(pkg_a.join("nix-support")).unwrap();
        std::fs::write(pkg_a.join("bin/foo"), "from-a").unwrap();
        std::fs::write(pkg_a.join("bin/shared"), "from-a").unwrap();
        std::fs::write(pkg_a.join("etc/a.conf"), "a=1").unwrap();
        std::fs::write(pkg_a.join("manifest.json"), "{}").unwrap();
        std::fs::write(
            pkg_a.join("nix-support/propagated-user-env-packages"),
            format!("{}\n", pkg_prop.display()),
        )
        .unwrap();

        std::fs::create_dir_all(pkg_b.join("bin")).unwrap();
        std::fs::write(pkg_b.join("bin/bar"), "from-b").unwrap();
        std::fs::write(pkg_b.join("bin/shared"), "from-b").unwrap();

        std::fs::create_dir_all(pkg_prop.join("bin")).unwrap();
        std::fs::write(pkg_prop.join("bin/prop-tool"), "from-prop").unwrap();

        // 1. Different priorities (a=4 wins over b=5) -> succeeds!
        let mut manifest = ProfileManifest::default();
        manifest.elements.insert(
            "a".to_owned(),
            ProfileElement {
                active: true,
                attr_path: None,
                original_url: None,
                outputs: None,
                priority: 4,
                store_paths: vec![pkg_a.to_string_lossy().into_owned()],
                url: None,
                extra: BTreeMap::new(),
            },
        );
        manifest.elements.insert(
            "b".to_owned(),
            ProfileElement {
                active: true,
                attr_path: None,
                original_url: None,
                outputs: None,
                priority: 5,
                store_paths: vec![pkg_b.to_string_lossy().into_owned()],
                url: None,
                extra: BTreeMap::new(),
            },
        );

        assemble_profile_dir(&manifest, &out_ok).unwrap();

        // `bin` was provided by multiple packages -> expanded into a real directory
        assert!(out_ok.join("bin").symlink_metadata().unwrap().is_dir());
        assert_eq!(
            std::fs::read_link(out_ok.join("bin/foo")).unwrap(),
            pkg_a.join("bin/foo")
        );
        assert_eq!(
            std::fs::read_link(out_ok.join("bin/bar")).unwrap(),
            pkg_b.join("bin/bar")
        );
        // Priority 4 (`a`) won `bin/shared` over priority 5 (`b`)
        assert_eq!(
            std::fs::read_link(out_ok.join("bin/shared")).unwrap(),
            pkg_a.join("bin/shared")
        );
        // Propagated package binary was included
        assert_eq!(
            std::fs::read_link(out_ok.join("bin/prop-tool")).unwrap(),
            pkg_prop.join("bin/prop-tool")
        );
        // Single-provider `etc` remains a direct symlink (exact Nix behavior)
        assert!(
            out_ok
                .join("etc")
                .symlink_metadata()
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert_eq!(
            std::fs::read_link(out_ok.join("etc")).unwrap(),
            pkg_a.join("etc")
        );
        // `nix-support` was skipped; `manifest.json` is the profile's own v3 manifest
        assert!(!out_ok.join("nix-support").exists());
        let written_manifest = ProfileManifest::from_json_str(
            &std::fs::read_to_string(out_ok.join("manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(written_manifest.elements.len(), 2);

        // 2. Equal priority collision -> returns clear conflict error with `--priority` hint
        manifest.elements.get_mut("a").unwrap().priority = 5;
        let err = assemble_profile_dir(&manifest, &out_conflict).unwrap_err();
        assert!(err.contains("bin/shared"), "unexpected error: {err}");
        assert!(err.contains("--priority"), "expected priority hint: {err}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn generation_switch_rollback_and_wipe_work_atomically() {
        let tmp = std::env::temp_dir().join(format!("jix-profile-gen-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let profile = tmp.join("profiles/profile");

        let (g1, link1) = create_and_switch_generation(&profile, SYNTH_PROFILE_1, None).unwrap();
        assert_eq!(g1, 1);
        assert_eq!(
            std::fs::read_link(&profile).unwrap(),
            PathBuf::from("profile-1-link")
        );
        assert_eq!(
            std::fs::read_link(&link1).unwrap(),
            PathBuf::from(SYNTH_PROFILE_1)
        );

        let (g2, link2) = create_and_switch_generation(&profile, SYNTH_PROFILE_2, None).unwrap();
        assert_eq!(g2, 2);
        assert_eq!(
            std::fs::read_link(&profile).unwrap(),
            PathBuf::from("profile-2-link")
        );
        assert_eq!(
            std::fs::read_link(&link2).unwrap(),
            PathBuf::from(SYNTH_PROFILE_2)
        );

        // Rollback to previous (gen 1)
        assert_eq!(run_rollback(&profile, None, false), ExitCode::SUCCESS);
        assert_eq!(
            std::fs::read_link(&profile).unwrap(),
            PathBuf::from("profile-1-link")
        );

        // Wipe history removes non-current gen 2 while preserving current gen 1
        assert_eq!(run_wipe_history(&profile, None, false), ExitCode::SUCCESS);
        assert!(link1.symlink_metadata().is_ok());
        assert!(link2.symlink_metadata().is_err());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
