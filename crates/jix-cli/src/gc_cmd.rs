//! GC root inspector & smart garbage collector (`jix gc`, `jix store roots`).
//!
//! - Scans `/nix/var/nix/gcroots/auto/`, `.direnv/jix-gcroots/`, and system/user profile
//!   generations (`/nix/var/nix/profiles/`, `~/.local/state/nix/profiles/`).
//! - Queries closures via `NixDaemonClient::query_closure` (with deduplicated caching per
//!   resolved store path).
//! - Computes both **total closure bytes** and **unique reclaimable bytes** per GC root, plus
//!   exact combined reclaimable bytes for multi-root pruning plans.
//! - Flags broken/dangling and stale roots, renders ranked disk-space reports (or `--json`),
//!   and supports safe pruning with `--keep-generations`, `--older-than`, and `--dry-run`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::{SystemTime, UNIX_EPOCH};

use jix_vm::{JixConfig, NixDaemonClient};
use serde::Serialize;

use crate::closure_diff::format_bytes_human;

pub const AUTO_GCROOTS_DIR: &str = "/nix/var/nix/gcroots/auto";
pub const SYSTEM_PROFILES_DIR: &str = "/nix/var/nix/profiles";

/// Default age threshold (days) for flagging a non-profile root as stale in analysis reports.
const DEFAULT_STALE_DAYS: u64 = 30;

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RootOrigin {
    AutoGcRoot,
    DirenvJixRoot,
    ProfileGeneration {
        profile: String,
        generation: u64,
        is_current: bool,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum RootHealth {
    Active,
    Stale { reason: String },
    Broken { reason: String },
}

impl RootHealth {
    pub fn is_broken(&self) -> bool {
        matches!(self, Self::Broken { .. })
    }

    pub fn is_stale(&self) -> bool {
        matches!(self, Self::Stale { .. })
    }

    pub fn tag(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Stale { .. } => "stale",
            Self::Broken { .. } => "broken",
        }
    }
}

/// Raw discovered GC root before closure sizing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredRoot {
    /// Human-meaningful path (for auto roots, the indirect symlink path if present; else the link itself).
    pub display_path: PathBuf,
    /// Underlying symlink path on disk that can be removed during pruning (indirect path or link).
    pub prune_path: PathBuf,
    /// Optional auto-gcroot symlink in `/nix/var/nix/gcroots/auto/`.
    pub auto_link_path: Option<PathBuf>,
    /// Resolved `/nix/store/...` target path (when valid).
    pub store_path: Option<String>,
    pub origin: RootOrigin,
    pub health: RootHealth,
    /// Age of the root symlink in seconds (if mtime could be read).
    pub age_secs: Option<u64>,
}

/// Input to pure closure-sizing computation.
#[derive(Clone, Debug)]
pub struct RootClosureInput {
    pub root: DiscoveredRoot,
    pub closure_paths: Vec<String>,
}

/// Analyzed GC root with total closure size and unique reclaimable size.
#[derive(Clone, Debug, Serialize)]
pub struct GcRootAnalysis {
    pub display_path: String,
    pub prune_path: String,
    pub store_path: Option<String>,
    pub origin: RootOrigin,
    pub health: RootHealth,
    pub age_days: Option<u64>,
    pub closure_path_count: usize,
    pub unique_path_count: usize,
    pub total_bytes: u64,
    pub unique_bytes: u64,
    pub shared_bytes: u64,
    #[serde(skip)]
    pub age_secs: Option<u64>,
    #[serde(skip)]
    pub closure_paths: Vec<String>,
    #[serde(skip)]
    pub auto_link_path: Option<PathBuf>,
}

/// Aggregate GC analysis report.
#[derive(Clone, Debug, Serialize)]
pub struct GcReport {
    pub roots: Vec<GcRootAnalysis>,
    pub total_roots: usize,
    pub active_roots: usize,
    pub stale_roots: usize,
    pub broken_roots: usize,
    /// Deduplicated union size across all active/stale roots' closures.
    pub total_unique_store_bytes: u64,
    pub total_unique_store_paths: usize,
}

#[derive(Clone, Debug)]
pub struct GcOptions {
    pub analyze: bool,
    pub keep_generations: Option<usize>,
    pub older_than: Option<String>,
    pub dry_run: bool,
    pub no_gc: bool,
    pub json: bool,
    pub tui: bool,
    pub store_override: Option<String>,
}

/// Parse a human duration spec like `30d`, `2w`, `24h`, `60m`, or plain `14` (days) into seconds.
pub fn parse_older_than_secs(spec: &str) -> Result<u64, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("duration cannot be empty (expected e.g. '30d', '2w', '12h')".to_owned());
    }
    let last = trimmed.as_bytes()[trimmed.len() - 1];
    let (num_str, mult): (&str, u64) = match last {
        b'd' | b'D' => (&trimmed[..trimmed.len() - 1], 86_400),
        b'w' | b'W' => (&trimmed[..trimmed.len() - 1], 7 * 86_400),
        b'h' | b'H' => (&trimmed[..trimmed.len() - 1], 3_600),
        b'm' | b'M' => (&trimmed[..trimmed.len() - 1], 60),
        b's' | b'S' => (&trimmed[..trimmed.len() - 1], 1),
        b'0'..=b'9' => (trimmed, 86_400),
        _ => {
            return Err(format!(
                "invalid duration '{spec}' (expected e.g. '30d', '2w', '24h')"
            ));
        }
    };
    let val = num_str
        .parse::<u64>()
        .map_err(|_| format!("invalid number in duration '{spec}'"))?;
    Ok(val.saturating_mul(mult))
}

/// Parse a Nix profile generation symlink filename `<profile>-<N>-link` -> `(profile, N)`.
pub fn parse_profile_generation_name(file_name: &str) -> Option<(String, u64)> {
    let stem = file_name.strip_suffix("-link")?;
    let (profile, gen_str) = stem.rsplit_once('-')?;
    if profile.is_empty() || gen_str.is_empty() || !gen_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let gen_num = gen_str.parse::<u64>().ok()?;
    Some((profile.to_owned(), gen_num))
}

fn symlink_age_secs(path: &Path, now_secs: u64) -> Option<u64> {
    let meta = std::fs::symlink_metadata(path).ok()?;
    let modified = meta.modified().ok()?;
    let mtime_secs = modified.duration_since(UNIX_EPOCH).ok()?.as_secs();
    Some(now_secs.saturating_sub(mtime_secs))
}

fn classify_health(
    display_path: &Path,
    store_path: Option<&str>,
    broken_reason: Option<String>,
    origin: &RootOrigin,
    age_secs: Option<u64>,
    stale_threshold_secs: u64,
) -> RootHealth {
    if let Some(reason) = broken_reason {
        return RootHealth::Broken { reason };
    }
    let Some(sp) = store_path else {
        return RootHealth::Broken {
            reason: "does not resolve to a /nix/store path".to_owned(),
        };
    };
    if !sp.starts_with("/nix/store/") {
        return RootHealth::Broken {
            reason: format!("target '{sp}' is outside /nix/store"),
        };
    }

    let path_str = display_path.to_string_lossy();
    if path_str.starts_with("/tmp/") || path_str.starts_with("/var/tmp/") {
        return RootHealth::Stale {
            reason: "temporary directory root".to_owned(),
        };
    }

    if let RootOrigin::ProfileGeneration {
        is_current: false, ..
    } = origin
        && let Some(age) = age_secs
        && age >= stale_threshold_secs
    {
        return RootHealth::Stale {
            reason: format!("old generation ({}d old)", age / 86_400),
        };
    }

    if !matches!(
        origin,
        RootOrigin::ProfileGeneration {
            is_current: true,
            ..
        }
    ) && let Some(age) = age_secs
        && age >= stale_threshold_secs
    {
        return RootHealth::Stale {
            reason: format!(
                "older than {}d ({}d old)",
                stale_threshold_secs / 86_400,
                age / 86_400
            ),
        };
    }

    RootHealth::Active
}

/// Scan a `/nix/var/nix/gcroots/auto`-style directory of indirect GC root symlinks.
pub fn scan_auto_gcroots_dir(
    auto_dir: &Path,
    now_secs: u64,
    stale_threshold_secs: u64,
    out: &mut Vec<DiscoveredRoot>,
) {
    let Ok(rd) = std::fs::read_dir(auto_dir) else {
        return;
    };
    for entry in rd.flatten() {
        let auto_link = entry.path();
        let Ok(target) = std::fs::read_link(&auto_link) else {
            continue;
        };
        let target_abs = if target.is_absolute() {
            target
        } else {
            auto_dir.join(target)
        };
        let target_str = target_abs.to_string_lossy().into_owned();

        let (display_path, prune_path, store_path, broken_reason, age_secs) =
            if target_str.starts_with("/nix/store/") {
                let exists = target_abs.exists();
                let age = symlink_age_secs(&auto_link, now_secs);
                let broken = if exists {
                    None
                } else {
                    Some("store target no longer exists".to_owned())
                };
                (
                    auto_link.clone(),
                    auto_link.clone(),
                    Some(target_str),
                    broken,
                    age,
                )
            } else {
                // Indirect root: `/nix/var/nix/gcroots/auto/<hash>` -> `/path/to/result` -> `/nix/store/...`
                let age = symlink_age_secs(&target_abs, now_secs)
                    .or_else(|| symlink_age_secs(&auto_link, now_secs));
                if std::fs::symlink_metadata(&target_abs).is_err() {
                    (
                        target_abs.clone(),
                        auto_link.clone(),
                        None,
                        Some("indirect symlink target missing".to_owned()),
                        age,
                    )
                } else {
                    match std::fs::canonicalize(&target_abs) {
                        Ok(canon) => {
                            let canon_str = canon.to_string_lossy().into_owned();
                            if canon_str.starts_with("/nix/store/") {
                                (target_abs.clone(), target_abs, Some(canon_str), None, age)
                            } else {
                                (
                                    target_abs.clone(),
                                    target_abs,
                                    None,
                                    Some(format!("points outside /nix/store ({canon_str})")),
                                    age,
                                )
                            }
                        }
                        Err(_) => (
                            target_abs.clone(),
                            target_abs,
                            None,
                            Some("dangling symlink (store target missing)".to_owned()),
                            age,
                        ),
                    }
                }
            };

        let origin = RootOrigin::AutoGcRoot;
        let health = classify_health(
            &display_path,
            store_path.as_deref(),
            broken_reason,
            &origin,
            age_secs,
            stale_threshold_secs,
        );

        out.push(DiscoveredRoot {
            display_path,
            prune_path,
            auto_link_path: Some(auto_link),
            store_path,
            origin,
            health,
            age_secs,
        });
    }
}

/// Scan a `.direnv/jix-gcroots/` directory for direct GC root symlinks.
pub fn scan_direnv_gcroots_dir(
    dir: &Path,
    now_secs: u64,
    stale_threshold_secs: u64,
    out: &mut Vec<DiscoveredRoot>,
) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let link = entry.path();
        if link
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with('.'))
        {
            continue;
        }
        if std::fs::read_link(&link).is_err() {
            continue;
        }
        let age_secs = symlink_age_secs(&link, now_secs);
        let (store_path, broken_reason) = match std::fs::canonicalize(&link) {
            Ok(canon) => {
                let s = canon.to_string_lossy().into_owned();
                if s.starts_with("/nix/store/") {
                    (Some(s), None)
                } else {
                    (None, Some(format!("points outside /nix/store ({s})")))
                }
            }
            Err(_) => (
                None,
                Some("dangling .direnv/jix-gcroots symlink".to_owned()),
            ),
        };

        let origin = RootOrigin::DirenvJixRoot;
        let health = classify_health(
            &link,
            store_path.as_deref(),
            broken_reason,
            &origin,
            age_secs,
            stale_threshold_secs,
        );
        out.push(DiscoveredRoot {
            display_path: link.clone(),
            prune_path: link,
            auto_link_path: None,
            store_path,
            origin,
            health,
            age_secs,
        });
    }
}

/// Scan a Nix profiles directory (e.g. `/nix/var/nix/profiles` or `~/.local/state/nix/profiles`)
/// for `<profile>-<N>-link` generations.
pub fn scan_profiles_dir(
    profiles_dir: &Path,
    now_secs: u64,
    stale_threshold_secs: u64,
    out: &mut Vec<DiscoveredRoot>,
) {
    let Ok(rd) = std::fs::read_dir(profiles_dir) else {
        return;
    };

    // First determine which `<profile>-<N>-link` each active `<profile>` symlink points to.
    let mut current_targets: HashMap<String, String> = HashMap::new();
    let entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    for path in &entries {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if parse_profile_generation_name(fname).is_none()
            && let Ok(target) = std::fs::read_link(path)
            && let Some(target_name) = target.file_name().and_then(|s| s.to_str())
            && parse_profile_generation_name(target_name).is_some()
        {
            current_targets.insert(fname.to_owned(), target_name.to_owned());
        }
    }

    for path in entries {
        let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some((profile, generation)) = parse_profile_generation_name(fname) else {
            continue;
        };
        let is_current = current_targets
            .get(&profile)
            .is_some_and(|cur| cur == fname);
        let age_secs = symlink_age_secs(&path, now_secs);
        let (store_path, broken_reason) = match std::fs::canonicalize(&path) {
            Ok(canon) => {
                let s = canon.to_string_lossy().into_owned();
                if s.starts_with("/nix/store/") {
                    (Some(s), None)
                } else {
                    (None, Some(format!("points outside /nix/store ({s})")))
                }
            }
            Err(_) => (None, Some("dangling profile generation symlink".to_owned())),
        };
        let origin = RootOrigin::ProfileGeneration {
            profile,
            generation,
            is_current,
        };
        let health = classify_health(
            &path,
            store_path.as_deref(),
            broken_reason,
            &origin,
            age_secs,
            stale_threshold_secs,
        );
        out.push(DiscoveredRoot {
            display_path: path.clone(),
            prune_path: path,
            auto_link_path: None,
            store_path,
            origin,
            health,
            age_secs,
        });
    }
}

/// Discover all standard GC roots on the machine:
/// - `/nix/var/nix/gcroots/auto/`
/// - `.direnv/jix-gcroots/` (walking cwd and parent directories)
/// - `/nix/var/nix/profiles/` and `~/.local/state/nix/profiles/`
pub fn discover_system_roots(stale_threshold_secs: u64) -> Vec<DiscoveredRoot> {
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut roots = Vec::new();

    scan_auto_gcroots_dir(
        Path::new(AUTO_GCROOTS_DIR),
        now_secs,
        stale_threshold_secs,
        &mut roots,
    );

    // Search cwd and ancestor directories for `.direnv/jix-gcroots/`
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur: Option<&Path> = Some(cwd.as_path());
        while let Some(dir) = cur {
            let candidate = dir.join(".direnv").join("jix-gcroots");
            if candidate.is_dir() {
                scan_direnv_gcroots_dir(&candidate, now_secs, stale_threshold_secs, &mut roots);
            }
            cur = dir.parent();
        }
    }

    scan_profiles_dir(
        Path::new(SYSTEM_PROFILES_DIR),
        now_secs,
        stale_threshold_secs,
        &mut roots,
    );
    if let Ok(home) = std::env::var("HOME") {
        let user_profiles = PathBuf::from(&home).join(".local/state/nix/profiles");
        scan_profiles_dir(&user_profiles, now_secs, stale_threshold_secs, &mut roots);
    }

    // Deduplicate roots pointing to the same `display_path` (preferring DirenvJixRoot or
    // ProfileGeneration over a redundant AutoGcRoot pointing at the exact same file).
    let mut dedup: BTreeMap<PathBuf, DiscoveredRoot> = BTreeMap::new();
    for r in roots {
        dedup
            .entry(r.display_path.clone())
            .and_modify(|existing| {
                if existing.auto_link_path.is_none() && r.auto_link_path.is_some() {
                    existing.auto_link_path = r.auto_link_path.clone();
                }
                if matches!(existing.origin, RootOrigin::AutoGcRoot)
                    && !matches!(r.origin, RootOrigin::AutoGcRoot)
                {
                    existing.origin = r.origin.clone();
                }
            })
            .or_insert(r);
    }

    dedup.into_values().collect()
}

/// Pure closure-sizing algorithm: computes total closure bytes AND unique reclaimable bytes
/// per GC root, plus deduplicated union bytes across all roots.
pub fn analyze_root_closures(
    inputs: Vec<RootClosureInput>,
    path_sizes: &HashMap<String, u64>,
) -> GcReport {
    // Count how many roots reference each unique store path.
    let mut ref_counts: HashMap<String, usize> = HashMap::new();
    let mut deduped_closures: Vec<Vec<String>> = Vec::with_capacity(inputs.len());

    for input in &inputs {
        let mut seen = HashSet::with_capacity(input.closure_paths.len());
        let mut uniq = Vec::with_capacity(input.closure_paths.len());
        for p in &input.closure_paths {
            if seen.insert(p.as_str()) {
                *ref_counts.entry(p.clone()).or_insert(0) += 1;
                uniq.push(p.clone());
            }
        }
        deduped_closures.push(uniq);
    }

    let total_unique_store_paths = ref_counts.len();
    let total_unique_store_bytes: u64 = ref_counts
        .keys()
        .map(|p| path_sizes.get(p).copied().unwrap_or(0))
        .sum();

    let mut active_roots = 0usize;
    let mut stale_roots = 0usize;
    let mut broken_roots = 0usize;
    let mut roots = Vec::with_capacity(inputs.len());

    for (input, closure) in inputs.into_iter().zip(deduped_closures) {
        if input.root.health.is_broken() {
            broken_roots += 1;
        } else if input.root.health.is_stale() {
            stale_roots += 1;
        } else {
            active_roots += 1;
        }

        let mut total_bytes = 0u64;
        let mut unique_bytes = 0u64;
        let mut unique_path_count = 0usize;

        for p in &closure {
            let sz = path_sizes.get(p).copied().unwrap_or(0);
            total_bytes = total_bytes.saturating_add(sz);
            if ref_counts.get(p.as_str()).copied().unwrap_or(0) == 1 {
                unique_bytes = unique_bytes.saturating_add(sz);
                unique_path_count += 1;
            }
        }

        roots.push(GcRootAnalysis {
            display_path: input.root.display_path.to_string_lossy().into_owned(),
            prune_path: input.root.prune_path.to_string_lossy().into_owned(),
            store_path: input.root.store_path,
            origin: input.root.origin,
            health: input.root.health,
            age_days: input.root.age_secs.map(|s| s / 86_400),
            closure_path_count: closure.len(),
            unique_path_count,
            total_bytes,
            unique_bytes,
            shared_bytes: total_bytes.saturating_sub(unique_bytes),
            age_secs: input.root.age_secs,
            closure_paths: closure,
            auto_link_path: input.root.auto_link_path,
        });
    }

    // Rank descending by unique reclaimable bytes, then total closure bytes, then display path.
    roots.sort_by(|a, b| {
        b.unique_bytes
            .cmp(&a.unique_bytes)
            .then_with(|| b.total_bytes.cmp(&a.total_bytes))
            .then_with(|| a.display_path.cmp(&b.display_path))
    });

    let total_roots = roots.len();
    GcReport {
        roots,
        total_roots,
        active_roots,
        stale_roots,
        broken_roots,
        total_unique_store_bytes,
        total_unique_store_paths,
    }
}

/// Select indices into `report.roots` eligible for safe pruning given `--keep-generations`
/// and/or `--older-than`.
pub fn select_prune_candidates(
    roots: &[GcRootAnalysis],
    keep_generations: Option<usize>,
    older_than_secs: Option<u64>,
) -> Vec<(usize, String)> {
    let mut reasons: BTreeMap<usize, String> = BTreeMap::new();

    // 1. Broken/dangling roots are always safe to prune
    for (idx, r) in roots.iter().enumerate() {
        if let RootHealth::Broken { ref reason } = r.health {
            reasons.insert(idx, format!("broken ({reason})"));
        }
    }

    // 2. `--keep-generations <N>`: group profile generations by profile name, keep newest N
    //    (and NEVER prune the active/current generation).
    if let Some(keep_n) = keep_generations {
        let mut by_profile: BTreeMap<&str, Vec<(u64, bool, usize)>> = BTreeMap::new();
        for (idx, r) in roots.iter().enumerate() {
            if let RootOrigin::ProfileGeneration {
                ref profile,
                generation,
                is_current,
            } = r.origin
            {
                by_profile
                    .entry(profile.as_str())
                    .or_default()
                    .push((generation, is_current, idx));
            }
        }
        for (profile, mut gens) in by_profile {
            gens.sort_by_key(|a| std::cmp::Reverse(a.0));
            for (rank, (gen_num, is_current, idx)) in gens.into_iter().enumerate() {
                if !is_current && rank >= keep_n {
                    reasons.entry(idx).or_insert_with(|| {
                        format!(
                            "profile '{profile}' gen {gen_num} exceeds --keep-generations {keep_n}"
                        )
                    });
                }
            }
        }
    }

    // 3. `--older-than <duration>`: prune old non-current profile generations and old auto/direnv roots
    if let Some(max_age) = older_than_secs {
        for (idx, r) in roots.iter().enumerate() {
            let is_current_profile = matches!(
                r.origin,
                RootOrigin::ProfileGeneration {
                    is_current: true,
                    ..
                }
            );
            if is_current_profile {
                continue;
            }
            if let Some(age) = r.age_secs
                && age >= max_age
            {
                reasons
                    .entry(idx)
                    .or_insert_with(|| format!("older than threshold ({}d old)", age / 86_400));
            }
        }
    }

    reasons.into_iter().collect()
}

/// Compute the EXACT combined reclaimable bytes if all `prune_indices` are removed simultaneously
/// (capturing store paths shared exclusively among the pruned roots!).
pub fn compute_combined_reclaimable_bytes(
    roots: &[GcRootAnalysis],
    prune_indices: &HashSet<usize>,
    path_sizes: &HashMap<String, u64>,
) -> (u64, usize) {
    let mut kept_paths: HashSet<&str> = HashSet::new();
    for (idx, r) in roots.iter().enumerate() {
        if !prune_indices.contains(&idx) {
            for p in &r.closure_paths {
                kept_paths.insert(p.as_str());
            }
        }
    }
    let mut reclaimed: HashSet<&str> = HashSet::new();
    for &idx in prune_indices {
        if let Some(r) = roots.get(idx) {
            for p in &r.closure_paths {
                if !kept_paths.contains(p.as_str()) {
                    reclaimed.insert(p.as_str());
                }
            }
        }
    }
    let bytes: u64 = reclaimed
        .iter()
        .map(|p| path_sizes.get(*p).copied().unwrap_or(0))
        .sum();
    (bytes, reclaimed.len())
}

/// Query closures for all discovered roots via `NixDaemonClient::query_closure` (caching by
/// unique `/nix/store/...` root path).
fn query_all_root_closures(
    roots: Vec<DiscoveredRoot>,
    store_override: Option<&str>,
    cfg: &JixConfig,
) -> (Vec<RootClosureInput>, HashMap<String, u64>) {
    let mut daemon = NixDaemonClient::connect_configured(store_override, cfg).ok();
    let mut closure_cache: HashMap<String, Vec<String>> = HashMap::new();
    let mut path_sizes: HashMap<String, u64> = HashMap::new();
    let mut inputs = Vec::with_capacity(roots.len());

    for root in roots {
        let closure_paths = if let Some(ref sp) = root.store_path {
            if let Some(cached) = closure_cache.get(sp) {
                cached.clone()
            } else {
                let paths = if let Some(ref mut client) = daemon
                    && let Ok(infos) = client.query_closure(sp)
                {
                    let mut list = Vec::with_capacity(infos.len());
                    for info in infos {
                        path_sizes
                            .entry(info.store_path.clone())
                            .and_modify(|sz| {
                                if info.nar_size > *sz {
                                    *sz = info.nar_size;
                                }
                            })
                            .or_insert(info.nar_size);
                        list.push(info.store_path);
                    }
                    list
                } else {
                    // Fallback: `nix-store -qR` if daemon socket unavailable
                    Command::new("nix-store")
                        .args(["-qR", sp])
                        .output()
                        .ok()
                        .filter(|o| o.status.success())
                        .map(|o| {
                            String::from_utf8_lossy(&o.stdout)
                                .lines()
                                .map(str::trim)
                                .filter(|l| !l.is_empty())
                                .map(str::to_owned)
                                .collect()
                        })
                        .unwrap_or_default()
                };
                closure_cache.insert(sp.clone(), paths.clone());
                paths
            }
        } else {
            Vec::new()
        };

        inputs.push(RootClosureInput {
            root,
            closure_paths,
        });
    }

    (inputs, path_sizes)
}

/// Format ranked disk-space GC root report for terminal display.
pub fn format_gc_report(report: &GcReport, use_color: bool) -> String {
    let (bold, red, yellow, green, cyan, dim, reset) = if use_color {
        (
            "\x1b[1m", "\x1b[31m", "\x1b[33m", "\x1b[32m", "\x1b[36m", "\x1b[2m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "", "")
    };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "{bold}GC Roots Disk Usage Report{reset} ({} roots: {green}{} active{reset}, {yellow}{} stale{reset}, {red}{} broken{reset})",
        report.total_roots, report.active_roots, report.stale_roots, report.broken_roots
    );
    let _ = writeln!(
        out,
        "  Referenced store union: {bold}{}{reset} across {} unique store path(s)\n",
        format_bytes_human(report.total_unique_store_bytes),
        report.total_unique_store_paths
    );

    if report.roots.is_empty() {
        let _ = writeln!(out, "  (no GC roots discovered)");
        return out;
    }

    let _ = writeln!(
        out,
        "{bold}{:>10}  {:>10}  {:>6}  {:<8}  ROOT{reset}",
        "UNIQUE", "CLOSURE", "AGE", "STATUS"
    );
    let _ = writeln!(out, "{dim}{}{reset}", "-".repeat(78));

    for r in &report.roots {
        let uniq_s = format_bytes_human(r.unique_bytes);
        let tot_s = format_bytes_human(r.total_bytes);
        let age_s = r
            .age_days
            .map(|d| format!("{d}d"))
            .unwrap_or_else(|| "-".to_owned());
        let st_col = match r.health {
            RootHealth::Active => green,
            RootHealth::Stale { .. } => yellow,
            RootHealth::Broken { .. } => red,
        };
        let st_label = r.health.tag();
        let extra = match &r.health {
            RootHealth::Active => String::new(),
            RootHealth::Stale { reason } | RootHealth::Broken { reason } => {
                format!(" {dim}({reason}){reset}")
            }
        };
        let _ = writeln!(
            out,
            "{cyan}{:>10}{reset}  {:>10}  {:>6}  {st_col}{:<8}{reset}  {}{extra}",
            uniq_s, tot_s, age_s, st_label, r.display_path
        );
    }

    out
}

/// Entry point for `jix store roots [--json]`.
pub fn run_store_roots(json: bool, store_override: Option<&str>) -> ExitCode {
    let cfg = JixConfig::load();
    let discovered = discover_system_roots(DEFAULT_STALE_DAYS * 86_400);
    let (inputs, path_sizes) = query_all_root_closures(discovered, store_override, &cfg);
    let report = analyze_root_closures(inputs, &path_sizes);

    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: failed to serialize GC roots: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let use_color = std::io::stdout().is_terminal();
        print!("{}", format_gc_report(&report, use_color));
    }
    ExitCode::SUCCESS
}

/// Entry point for `jix gc [--tui] [--analyze] [--keep-generations N] [--older-than Nd] [--dry-run] [--json]`.
pub fn run_gc(opts: GcOptions) -> ExitCode {
    let older_than_secs = match opts.older_than.as_deref() {
        Some(spec) => match parse_older_than_secs(spec) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

    let stale_threshold_secs = older_than_secs.unwrap_or(DEFAULT_STALE_DAYS * 86_400);
    let cfg = JixConfig::load();
    let discovered = discover_system_roots(stale_threshold_secs);
    let (inputs, path_sizes) =
        query_all_root_closures(discovered, opts.store_override.as_deref(), &cfg);
    let report = analyze_root_closures(inputs, &path_sizes);

    if opts.tui && !opts.json {
        match crate::tui_explore::run_gc_tui(&report, path_sizes.clone(), opts.dry_run, opts.no_gc)
        {
            Ok(crate::tui_explore::GcTuiOutcome::FallbackNonTty)
            | Ok(crate::tui_explore::GcTuiOutcome::Quit) => return ExitCode::SUCCESS,
            Ok(crate::tui_explore::GcTuiOutcome::PruneIndices { indices, run_gc }) => {
                let candidates: Vec<(usize, String)> = indices
                    .into_iter()
                    .filter(|&idx| idx < report.roots.len())
                    .map(|idx| (idx, "marked in TUI".to_owned()))
                    .collect();
                let prune_set: HashSet<usize> = candidates.iter().map(|(i, _)| *i).collect();
                let (reclaim_bytes, reclaim_paths) =
                    compute_combined_reclaimable_bytes(&report.roots, &prune_set, &path_sizes);
                return execute_prune_plan(
                    &report,
                    &candidates,
                    reclaim_bytes,
                    reclaim_paths,
                    opts.dry_run,
                    run_gc && !opts.no_gc,
                    false,
                    true,
                    opts.store_override.as_deref(),
                    &cfg,
                );
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let has_prune_policy = opts.keep_generations.is_some() || older_than_secs.is_some();
    let candidates = if opts.analyze {
        Vec::new()
    } else {
        select_prune_candidates(&report.roots, opts.keep_generations, older_than_secs)
    };
    let prune_set: HashSet<usize> = candidates.iter().map(|(i, _)| *i).collect();
    let (reclaim_bytes, reclaim_paths) =
        compute_combined_reclaimable_bytes(&report.roots, &prune_set, &path_sizes);

    if opts.json {
        #[derive(Serialize)]
        struct PruneCandidateJson<'a> {
            display_path: &'a str,
            prune_path: &'a str,
            reason: &'a str,
            unique_bytes: u64,
        }
        #[derive(Serialize)]
        struct GcJsonOutput<'a> {
            report: &'a GcReport,
            dry_run: bool,
            analyze_only: bool,
            prune_candidates: Vec<PruneCandidateJson<'a>>,
            estimated_reclaimable_bytes: u64,
            estimated_reclaimable_paths: usize,
        }
        let pc: Vec<PruneCandidateJson<'_>> = candidates
            .iter()
            .map(|(idx, reason)| PruneCandidateJson {
                display_path: &report.roots[*idx].display_path,
                prune_path: &report.roots[*idx].prune_path,
                reason: reason.as_str(),
                unique_bytes: report.roots[*idx].unique_bytes,
            })
            .collect();
        let payload = GcJsonOutput {
            report: &report,
            dry_run: opts.dry_run,
            analyze_only: opts.analyze,
            prune_candidates: pc,
            estimated_reclaimable_bytes: reclaim_bytes,
            estimated_reclaimable_paths: reclaim_paths,
        };
        match serde_json::to_string_pretty(&payload) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
        if opts.analyze || opts.dry_run {
            return ExitCode::SUCCESS;
        }
    } else {
        let use_color = std::io::stdout().is_terminal();
        print!("{}", format_gc_report(&report, use_color));
    }

    if opts.analyze {
        return ExitCode::SUCCESS;
    }

    execute_prune_plan(
        &report,
        &candidates,
        reclaim_bytes,
        reclaim_paths,
        opts.dry_run,
        !opts.no_gc,
        opts.json,
        has_prune_policy,
        opts.store_override.as_deref(),
        &cfg,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_prune_plan(
    report: &GcReport,
    candidates: &[(usize, String)],
    reclaim_bytes: u64,
    reclaim_paths: usize,
    dry_run: bool,
    run_gc: bool,
    json: bool,
    has_prune_policy: bool,
    store_override: Option<&str>,
    cfg: &JixConfig,
) -> ExitCode {
    if !candidates.is_empty() {
        if !json {
            println!(
                "\n{} {} root(s) (estimated reclaimable: {} across {} store path(s)):",
                if dry_run {
                    "Dry-run: would prune"
                } else {
                    "Pruning"
                },
                candidates.len(),
                format_bytes_human(reclaim_bytes),
                reclaim_paths
            );
            for (idx, reason) in candidates {
                let r = &report.roots[*idx];
                println!(
                    "  - {} ({}, unique: {})",
                    r.display_path,
                    reason,
                    format_bytes_human(r.unique_bytes)
                );
            }
        }
    } else if !json && (dry_run || has_prune_policy) {
        println!("\nNo GC roots matched pruning criteria.");
    }

    if dry_run {
        if !json {
            println!("Dry-run complete (no roots removed and `nix-store --gc` not invoked).");
        }
        return ExitCode::SUCCESS;
    }

    // Safely remove selected symlink roots
    let mut removed = 0usize;
    let mut skipped_perm = 0usize;
    for (idx, _reason) in candidates {
        let r = &report.roots[*idx];
        let p = Path::new(&r.prune_path);
        match std::fs::remove_file(p) {
            Ok(()) => {
                removed += 1;
                if let Some(ref auto_link) = r.auto_link_path
                    && auto_link != p
                {
                    let _ = std::fs::remove_file(auto_link);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => {
                skipped_perm += 1;
                eprintln!(
                    "warning: permission denied removing '{}' (re-run with sudo for system roots)",
                    r.prune_path
                );
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                eprintln!("warning: could not remove '{}': {e}", r.prune_path);
            }
        }
    }

    if removed > 0 && !json {
        println!("Removed {removed} GC root symlink(s).");
    }
    if skipped_perm > 0 && !json {
        eprintln!("note: {skipped_perm} root(s) require elevated privileges to remove.");
    }

    if !run_gc {
        if !json {
            println!(
                "Skipped store garbage collection (--no-gc / unlink-only). Run `jix gc` later to reclaim ~{}.",
                format_bytes_human(reclaim_bytes)
            );
        }
        return ExitCode::SUCCESS;
    }

    // Run garbage collection natively over the nix-daemon socket (`wopCollectGarbage`),
    // falling back to `nix-store --gc` only if the daemon rejects or is unavailable.
    if !json {
        eprintln!("jix gc: collecting garbage natively via nix-daemon...");
    }
    match NixDaemonClient::connect_configured(store_override, cfg)
        .and_then(|mut client| client.collect_garbage_dead(!json))
    {
        Ok((deleted_paths, bytes_freed)) => {
            if !json {
                println!(
                    "jix gc: deleted {} store path(s), freed {}.",
                    deleted_paths.len(),
                    format_bytes_human(bytes_freed)
                );
            }
            ExitCode::SUCCESS
        }
        Err(daemon_err) => {
            if !json {
                eprintln!(
                    "jix gc: native daemon GC unavailable ({daemon_err}); falling back to `nix-store --gc`..."
                );
            }
            match Command::new("nix-store").arg("--gc").status() {
                Ok(st) if st.success() => ExitCode::SUCCESS,
                Ok(st) => {
                    let code = st.code().unwrap_or(1);
                    eprintln!("error: `nix-store --gc` exited with status {code}");
                    ExitCode::from(code as u8)
                }
                Err(e) => {
                    eprintln!("error: failed to execute `nix-store --gc`: {e}");
                    ExitCode::FAILURE
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_root(
        path: &str,
        origin: RootOrigin,
        health: RootHealth,
        age_days: Option<u64>,
    ) -> DiscoveredRoot {
        DiscoveredRoot {
            display_path: PathBuf::from(path),
            prune_path: PathBuf::from(path),
            auto_link_path: None,
            store_path: Some(format!(
                "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-{path}"
            )),
            origin,
            health,
            age_secs: age_days.map(|d| d * 86_400),
        }
    }

    #[test]
    fn unique_and_total_bytes_calculation_and_combined_reclaim() {
        let mut sizes = HashMap::new();
        sizes.insert("/nix/store/aaa-glibc".to_owned(), 100);
        sizes.insert("/nix/store/bbb-shared-old".to_owned(), 500);
        sizes.insert("/nix/store/ccc-root1-only".to_owned(), 300);
        sizes.insert("/nix/store/ddd-root2-only".to_owned(), 50);
        sizes.insert("/nix/store/eee-root3-only".to_owned(), 1000);

        let inputs = vec![
            RootClosureInput {
                root: mk_root(
                    "gen1",
                    RootOrigin::ProfileGeneration {
                        profile: "system".into(),
                        generation: 1,
                        is_current: false,
                    },
                    RootHealth::Active,
                    Some(60),
                ),
                closure_paths: vec![
                    "/nix/store/aaa-glibc".into(),
                    "/nix/store/bbb-shared-old".into(),
                    "/nix/store/ccc-root1-only".into(),
                ],
            },
            RootClosureInput {
                root: mk_root(
                    "gen2",
                    RootOrigin::ProfileGeneration {
                        profile: "system".into(),
                        generation: 2,
                        is_current: false,
                    },
                    RootHealth::Active,
                    Some(40),
                ),
                closure_paths: vec![
                    "/nix/store/aaa-glibc".into(),
                    "/nix/store/bbb-shared-old".into(),
                    "/nix/store/ddd-root2-only".into(),
                ],
            },
            RootClosureInput {
                root: mk_root(
                    "gen3",
                    RootOrigin::ProfileGeneration {
                        profile: "system".into(),
                        generation: 3,
                        is_current: true,
                    },
                    RootHealth::Active,
                    Some(1),
                ),
                closure_paths: vec![
                    "/nix/store/aaa-glibc".into(),
                    "/nix/store/eee-root3-only".into(),
                ],
            },
        ];

        let report = analyze_root_closures(inputs, &sizes);
        assert_eq!(report.total_roots, 3);
        assert_eq!(report.total_unique_store_paths, 5);
        assert_eq!(report.total_unique_store_bytes, 1950);

        // Ranked descending by unique_bytes: gen3 (1000), gen1 (300), gen2 (50)
        assert_eq!(report.roots[0].display_path, "gen3");
        assert_eq!(report.roots[0].unique_bytes, 1000);
        assert_eq!(report.roots[0].total_bytes, 1100);
        assert_eq!(report.roots[0].shared_bytes, 100);

        assert_eq!(report.roots[1].display_path, "gen1");
        assert_eq!(report.roots[1].unique_bytes, 300);
        assert_eq!(report.roots[1].total_bytes, 900);

        assert_eq!(report.roots[2].display_path, "gen2");
        assert_eq!(report.roots[2].unique_bytes, 50);
        assert_eq!(report.roots[2].total_bytes, 650);

        // Pruning BOTH gen1 and gen2 with --keep-generations 1 reclaims ccc(300) + ddd(50) + bbb(500) = 850!
        let selected = select_prune_candidates(&report.roots, Some(1), None);
        assert_eq!(selected.len(), 2);
        let prune_set: HashSet<usize> = selected.iter().map(|(i, _)| *i).collect();
        let (reclaimed_bytes, reclaimed_paths) =
            compute_combined_reclaimable_bytes(&report.roots, &prune_set, &sizes);
        assert_eq!(reclaimed_bytes, 850);
        assert_eq!(reclaimed_paths, 3);
    }

    #[test]
    fn parse_older_than_and_profile_generation_names() {
        assert_eq!(parse_older_than_secs("30d").unwrap(), 30 * 86_400);
        assert_eq!(parse_older_than_secs("2w").unwrap(), 14 * 86_400);
        assert_eq!(parse_older_than_secs("12h").unwrap(), 12 * 3_600);
        assert_eq!(parse_older_than_secs("7").unwrap(), 7 * 86_400);
        assert!(parse_older_than_secs("").is_err());
        assert!(parse_older_than_secs("abc").is_err());

        assert_eq!(
            parse_profile_generation_name("system-142-link"),
            Some(("system".to_owned(), 142))
        );
        assert_eq!(
            parse_profile_generation_name("home-manager-7-link"),
            Some(("home-manager".to_owned(), 7))
        );
        assert_eq!(parse_profile_generation_name("system"), None);
    }

    #[test]
    fn broken_and_stale_root_classification_on_filesystem() {
        let tmp = std::env::temp_dir().join(format!("jix-gc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let direnv_gc = tmp.join(".direnv/jix-gcroots");
        std::fs::create_dir_all(&direnv_gc).unwrap();

        #[cfg(unix)]
        {
            // Dangling symlink -> Broken
            let broken_link = direnv_gc.join("broken-shell");
            std::os::unix::fs::symlink("/nix/store/nonexistent-jix-test-path", &broken_link)
                .unwrap();

            let mut found = Vec::new();
            scan_direnv_gcroots_dir(&direnv_gc, 1_700_000_000, 30 * 86_400, &mut found);
            assert_eq!(found.len(), 1);
            assert!(found[0].health.is_broken());
            assert_eq!(found[0].origin, RootOrigin::DirenvJixRoot);
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
