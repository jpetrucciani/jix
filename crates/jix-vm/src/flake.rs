//! First-class Nix Flakes & `nix-command` evaluator (enabled by default in `jix`).
//!
//! Resolution priority for indirect flake refs (e.g. `nixpkgs#hello`):
//! 1. `NIX_PATH`'s `nixpkgs=` entry (canonicalized to its immutable `/nix/store/` path!)
//!    for `"nixpkgs"`, enabling instant L1.5 bytecode & `readDir` caching.
//! 2. User flake registry (`~/.config/nix/registry.json`).
//! 3. System flake registry (`/etc/nix/registry.json`).
//! 4. Remote URLs (`github:...`, `git+...`, etc.) resolved via `flake.lock` or
//!    `nix flake prefetch --json` into `/nix/store/`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use jix_syntax::Span;
use jix_value::{AttrEntry, Value, ValueTag};
use serde::Deserialize;

use crate::error::{EvalError, RuntimeErrorKind};
use crate::source::SourceId;
use crate::vm::{Vm, detect_current_system};

/// Parsed Nix installable (`<flake-ref>#<attr-path>`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Installable {
    pub flake_ref: String,
    pub attr_path: Option<String>,
}

/// Parse an installable string containing `#` (e.g. `.#default`, `nixpkgs#hello.outPath`).
pub fn parse_installable(spec: &str) -> Option<Installable> {
    let (fref, attr) = spec.split_once('#')?;
    let flake_ref = if fref.is_empty() {
        ".".to_owned()
    } else {
        fref.to_owned()
    };
    let attr_path = if attr.is_empty() {
        None
    } else {
        Some(attr.to_owned())
    };
    Some(Installable {
        flake_ref,
        attr_path,
    })
}

/// Split a Nix attribute path like `legacyPackages."x86_64-linux".hello` into segments.
pub fn split_attr_path(path: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = path.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => in_quotes = !in_quotes,
            '\\' if in_quotes => {
                if let Some(next) = chars.next() {
                    cur.push(next);
                }
            }
            '.' if !in_quotes => {
                if !cur.is_empty() {
                    parts.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

/// Resolved source tree metadata for a flake or non-flake input.
#[derive(Clone, Debug)]
pub struct FlakeSourceInfo {
    pub path: PathBuf,
    pub original_ref: String,
    pub rev: Option<String>,
    pub nar_hash: Option<String>,
    pub last_modified: i64,
}

/// Summary metadata returned by `jix flake metadata`.
#[derive(Clone, Debug)]
pub struct FlakeMetadata {
    pub resolved_path: PathBuf,
    pub original_ref: String,
    pub description: Option<String>,
    pub rev: Option<String>,
    pub nar_hash: Option<String>,
    pub inputs: Vec<(String, PathBuf)>,
}

#[derive(Deserialize)]
struct RegistryFile {
    #[serde(default)]
    flakes: Vec<RegistryEntry>,
}

#[derive(Deserialize)]
struct RegistryEntry {
    from: RegistryFrom,
    to: RegistryTo,
}

#[derive(Deserialize)]
struct RegistryFrom {
    id: Option<String>,
}

#[derive(Deserialize)]
struct RegistryTo {
    #[serde(rename = "type")]
    kind: Option<String>,
    path: Option<String>,
    owner: Option<String>,
    repo: Option<String>,
    #[serde(rename = "ref")]
    git_ref: Option<String>,
    rev: Option<String>,
    url: Option<String>,
}

#[derive(Deserialize)]
struct FlakeLock {
    nodes: BTreeMap<String, LockNode>,
    root: String,
}

#[derive(Deserialize)]
struct LockNode {
    #[serde(default)]
    flake: Option<bool>,
    #[serde(default)]
    inputs: BTreeMap<String, LockInputRef>,
    #[serde(default)]
    locked: Option<LockedSpec>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum LockInputRef {
    NodeName(String),
    Follows(Vec<String>),
}

#[derive(Deserialize, Clone, Debug)]
struct LockedSpec {
    #[serde(rename = "type")]
    kind: String,
    path: Option<String>,
    owner: Option<String>,
    repo: Option<String>,
    rev: Option<String>,
    url: Option<String>,
    dir: Option<String>,
    #[serde(rename = "narHash")]
    nar_hash: Option<String>,
    #[serde(rename = "lastModified")]
    last_modified: Option<i64>,
}

impl LockedSpec {
    /// Fast zero-subprocess lookup for locked flake inputs already present in `/nix/store`.
    /// Computes `/nix/store/<nix32-hash>-source` directly from `narHash` (matching Nix's
    /// content-addressed `"source"` fixed-output store path formula).
    fn try_resolve_local_store_path(&self) -> Option<FlakeSourceInfo> {
        let nar_hash = self.nar_hash.as_deref()?;
        let (algo, hex) = crate::nar::normalize_fod_hash(nar_hash, None).ok()?;
        if algo != "sha256" {
            return None;
        }
        let store_path = crate::builtins::make_store_path("/nix/store", "source", &hex, "source");
        let base = PathBuf::from(&store_path);
        if !base.exists() {
            return None;
        }
        let path = match &self.dir {
            Some(sub) if !sub.is_empty() => base.join(sub),
            _ => base,
        };
        if !path.exists() {
            return None;
        }
        Some(FlakeSourceInfo {
            path,
            original_ref: self.to_flake_url().unwrap_or_default(),
            rev: self.rev.clone(),
            nar_hash: Some(nar_hash.to_owned()),
            last_modified: self.last_modified.unwrap_or(0),
        })
    }

    fn to_flake_url(&self) -> Option<String> {
        match self.kind.as_str() {
            "path" => self.path.as_ref().map(|p| format!("path:{p}")),
            "github" => {
                let owner = self.owner.as_deref()?;
                let repo = self.repo.as_deref()?;
                if let Some(rev) = &self.rev {
                    Some(format!("github:{owner}/{repo}/{rev}"))
                } else {
                    Some(format!("github:{owner}/{repo}"))
                }
            }
            "gitlab" => {
                let owner = self.owner.as_deref()?;
                let repo = self.repo.as_deref()?;
                if let Some(rev) = &self.rev {
                    Some(format!("gitlab:{owner}/{repo}/{rev}"))
                } else {
                    Some(format!("gitlab:{owner}/{repo}"))
                }
            }
            "git" => {
                let url = self.url.as_deref()?;
                if let Some(rev) = &self.rev {
                    Some(format!("git+{url}?rev={rev}"))
                } else {
                    Some(format!("git+{url}"))
                }
            }
            "tarball" => self.url.clone(),
            _ => None,
        }
    }
}

/// Resolve a flake reference string into a local filesystem/store directory.
pub fn resolve_flake_source(
    vm: &Vm,
    raw_ref: &str,
    span: Span,
    source_id: SourceId,
) -> Result<FlakeSourceInfo, EvalError> {
    let trimmed = raw_ref.trim();
    // Strip optional query params for local path refs (`path:/foo?narHash=...`)
    let (base_ref, _query) = trimmed.split_once('?').unwrap_or((trimmed, ""));

    // 1. Explicit `path:` or filesystem paths (`.`, `./...`, `../...`, `/...`)
    if let Some(rest) = base_ref.strip_prefix("path:") {
        return resolve_local_dir(Path::new(rest), raw_ref, span, source_id);
    }
    if base_ref == "."
        || base_ref == ".."
        || base_ref.starts_with("./")
        || base_ref.starts_with("../")
        || base_ref.starts_with('/')
    {
        return resolve_local_dir(Path::new(base_ref), raw_ref, span, source_id);
    }

    // 2. Default `nixpkgs` resolution via `NIX_PATH`'s `nixpkgs=` entry!
    if base_ref == "nixpkgs"
        && let Some(np) = vm.default_nixpkgs_path()
        && np.exists()
    {
        return Ok(FlakeSourceInfo {
            path: np,
            original_ref: raw_ref.to_owned(),
            rev: None,
            nar_hash: None,
            last_modified: 0,
        });
    }

    // 3. Flake registries (`~/.config/nix/registry.json`, then `/etc/nix/registry.json`)
    if !base_ref.contains(':') {
        let (reg_id, _sub_ref) = base_ref.split_once('/').unwrap_or((base_ref, ""));
        if let Some(resolved) = lookup_registry(reg_id) {
            return resolve_flake_source(vm, &resolved, span, source_id);
        }
    }

    // 4. Remote flake URL (`github:...`, `git+...`, etc.):
    //    If it's `github:NixOS/nixpkgs` without a pinned rev and `NIX_PATH` has `nixpkgs=`,
    //    we can only substitute if explicitly unlocked; otherwise use `nix flake prefetch --json`.
    prefetch_flake_url(raw_ref, span, source_id)
}

fn resolve_local_dir(
    path: &Path,
    original_ref: &str,
    span: Span,
    source_id: SourceId,
) -> Result<FlakeSourceInfo, EvalError> {
    let canon = path.canonicalize().map_err(|e| {
        EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("cannot resolve flake path '{}': {e}", path.display()),
            source_id,
            span,
        )
    })?;
    Ok(FlakeSourceInfo {
        path: canon,
        original_ref: original_ref.to_owned(),
        rev: None,
        nar_hash: None,
        last_modified: 0,
    })
}

fn lookup_registry(id: &str) -> Option<String> {
    let mut candidates = Vec::new();
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(PathBuf::from(home).join(".config/nix/registry.json"));
    }
    candidates.push(PathBuf::from("/etc/nix/registry.json"));

    for reg_path in candidates {
        let Ok(text) = std::fs::read_to_string(&reg_path) else {
            continue;
        };
        let Ok(reg) = serde_json::from_str::<RegistryFile>(&text) else {
            continue;
        };
        for entry in reg.flakes {
            if entry.from.id.as_deref() == Some(id) {
                match entry.to.kind.as_deref() {
                    Some("path") => {
                        if let Some(p) = entry.to.path {
                            return Some(format!("path:{p}"));
                        }
                    }
                    Some("github") => {
                        if let (Some(owner), Some(repo)) = (entry.to.owner, entry.to.repo) {
                            if let Some(rev) = entry.to.rev.or(entry.to.git_ref) {
                                return Some(format!("github:{owner}/{repo}/{rev}"));
                            }
                            return Some(format!("github:{owner}/{repo}"));
                        }
                    }
                    Some("git") | Some("tarball") => {
                        if let Some(u) = entry.to.url {
                            return Some(u);
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    None
}

#[derive(Deserialize)]
struct PrefetchOutput {
    #[serde(rename = "storePath")]
    store_path: String,
    hash: Option<String>,
    locked: Option<LockedSpec>,
}

fn prefetch_flake_url(
    url: &str,
    span: Span,
    source_id: SourceId,
) -> Result<FlakeSourceInfo, EvalError> {
    let out = Command::new("nix")
        .args([
            "--extra-experimental-features",
            "nix-command flakes",
            "flake",
            "prefetch",
            "--json",
            url,
        ])
        .output()
        .map_err(|e| {
            EvalError::runtime(
                RuntimeErrorKind::IoError,
                format!("failed to invoke `nix flake prefetch` for '{url}': {e}"),
                source_id,
                span,
            )
        })?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("cannot fetch flake '{url}': {}", stderr.trim()),
            source_id,
            span,
        ));
    }
    let parsed: PrefetchOutput = serde_json::from_slice(&out.stdout).map_err(|e| {
        EvalError::runtime(
            RuntimeErrorKind::Other,
            format!("invalid JSON from `nix flake prefetch` for '{url}': {e}"),
            source_id,
            span,
        )
    })?;
    let rev = parsed.locked.as_ref().and_then(|l| l.rev.clone());
    let last_modified = parsed
        .locked
        .as_ref()
        .and_then(|l| l.last_modified)
        .unwrap_or(0);
    let nar_hash = parsed
        .hash
        .or_else(|| parsed.locked.and_then(|l| l.nar_hash));
    Ok(FlakeSourceInfo {
        path: PathBuf::from(parsed.store_path),
        original_ref: url.to_owned(),
        rev,
        nar_hash,
        last_modified,
    })
}

fn format_last_modified_date(secs: i64) -> String {
    if secs <= 0 {
        return "19700101000000".to_owned();
    }
    // Simple UTC YYYYMMDDHHMMSS conversion (Howard Hinnant civil-from-days algorithm).
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}{m:02}{d:02}{hh:02}{mm:02}{ss:02}")
}

/// Build the `sourceInfo` + base attributes (`outPath`, `lastModified`, `rev`, `narHash`, etc.).
fn build_source_info_attrset(vm: &mut Vm, info: &FlakeSourceInfo) -> Value {
    let out_path_str = info.path.to_string_lossy();
    let out_path_sid = vm.interner.intern(&out_path_str);
    let out_path_val = if out_path_str.starts_with("/nix/store/") {
        let ctx = vm
            .heap
            .contexts
            .single(jix_value::ContextElement::Plain(out_path_sid));
        vm.heap.make_string(out_path_sid, ctx)
    } else {
        Value::string_plain(out_path_sid)
    };
    let lm_date = format_last_modified_date(info.last_modified);

    let mut entries = vec![
        AttrEntry {
            key: vm.syms.out_path,
            value: out_path_val,
        },
        AttrEntry {
            key: vm.interner.intern("lastModified"),
            value: vm.heap.make_int(info.last_modified),
        },
        AttrEntry {
            key: vm.interner.intern("lastModifiedDate"),
            value: Value::string_plain(vm.interner.intern(&lm_date)),
        },
    ];
    if let Some(ref rev) = info.rev {
        entries.push(AttrEntry {
            key: vm.interner.intern("rev"),
            value: Value::string_plain(vm.interner.intern(rev)),
        });
        let short = &rev[..rev.len().min(7)];
        entries.push(AttrEntry {
            key: vm.interner.intern("shortRev"),
            value: Value::string_plain(vm.interner.intern(short)),
        });
    }
    if let Some(ref nh) = info.nar_hash {
        entries.push(AttrEntry {
            key: vm.interner.intern("narHash"),
            value: Value::string_plain(vm.interner.intern(nh)),
        });
    }
    Value::attrset(vm.heap.alloc_attrset(entries))
}

fn resolve_lock_node_name<'a>(lock: &'a FlakeLock, input_ref: &'a LockInputRef) -> Option<&'a str> {
    match input_ref {
        LockInputRef::NodeName(name) => Some(name.as_str()),
        LockInputRef::Follows(path) => {
            let mut cur = lock.root.as_str();
            for step in path {
                let node = lock.nodes.get(cur)?;
                let next_ref = node.inputs.get(step)?;
                cur = resolve_lock_node_name(lock, next_ref)?;
            }
            Some(cur)
        }
    }
}

fn eval_locked_node(
    vm: &mut Vm,
    lock: &FlakeLock,
    node_name: &str,
    node_cache: &mut BTreeMap<String, Value>,
    span: Span,
    source_id: SourceId,
) -> Result<Value, EvalError> {
    if let Some(&cached) = node_cache.get(node_name) {
        return Ok(cached);
    }

    let node = lock.nodes.get(node_name).ok_or_else(|| {
        EvalError::runtime(
            RuntimeErrorKind::Other,
            format!("missing flake.lock node '{node_name}'"),
            source_id,
            span,
        )
    })?;
    let locked = node.locked.as_ref().ok_or_else(|| {
        EvalError::runtime(
            RuntimeErrorKind::Other,
            format!("flake.lock node '{node_name}' has no locked entry"),
            source_id,
            span,
        )
    })?;

    // Fast path: resolve directly from `/nix/store/<narHash>-source` with ZERO subprocesses!
    let mut info = if let Some(local) = locked.try_resolve_local_store_path() {
        local
    } else {
        let url = locked.to_flake_url().ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::Other,
                format!(
                    "unsupported flake.lock input type '{}' for node '{node_name}'",
                    locked.kind
                ),
                source_id,
                span,
            )
        })?;
        resolve_flake_source(vm, &url, span, source_id)?
    };
    if info.rev.is_none() {
        info.rev = locked.rev.clone();
    }
    if info.nar_hash.is_none() {
        info.nar_hash = locked.nar_hash.clone();
    }
    if info.last_modified == 0
        && let Some(lm) = locked.last_modified
    {
        info.last_modified = lm;
    }

    if node.flake == Some(false) {
        let src_val = build_source_info_attrset(vm, &info);
        node_cache.insert(node_name.to_owned(), src_val);
        return Ok(src_val);
    }

    // Recursively evaluate sub-flake with its locked inputs from the root lockfile (memoized!).
    let mut sub_inputs: Vec<(String, Value)> = Vec::new();
    for (inp_name, inp_ref) in &node.inputs {
        if let Some(target_node) = resolve_lock_node_name(lock, inp_ref) {
            let val = eval_locked_node(vm, lock, target_node, node_cache, span, source_id)?;
            sub_inputs.push((inp_name.clone(), val));
        }
    }
    let val = eval_flake_dir_with_inputs(vm, &info, Some(sub_inputs), span, source_id)?;
    node_cache.insert(node_name.to_owned(), val);
    Ok(val)
}

/// Evaluate a flake reference (e.g. `"nixpkgs"`, `"."`, `"/etc/nixpkgs-path"`) and return its
/// full evaluated flake attrset (`self`).
pub fn eval_flake(
    vm: &mut Vm,
    flake_ref: &str,
    span: Span,
    source_id: SourceId,
) -> Result<Value, EvalError> {
    let info = resolve_flake_source(vm, flake_ref, span, source_id)?;
    eval_flake_dir_with_inputs(vm, &info, None, span, source_id)
}

/// Inspect flake metadata (`jix flake metadata`).
pub fn inspect_flake_metadata(vm: &mut Vm, flake_ref: &str) -> Result<FlakeMetadata, EvalError> {
    let span = Span::default();
    let info = resolve_flake_source(vm, flake_ref, span, 0)?;
    let flake_nix = info.path.join("flake.nix");
    let raw = vm.import_file(&flake_nix, &[], span, 0)?;
    let aid = vm.expect_attrset(raw, span, 0)?;
    let desc_sym = vm.interner.intern("description");
    let description = if let Some(dv) = vm.heap.attrset_get(aid, desc_sym) {
        let (sid, _) = vm.expect_string(dv, span, 0)?;
        Some(vm.interner.resolve(sid).to_owned())
    } else {
        None
    };

    let mut inputs = Vec::new();
    let lock_path = info.path.join("flake.lock");
    if lock_path.exists()
        && let Ok(text) = std::fs::read_to_string(&lock_path)
        && let Ok(lock) = serde_json::from_str::<FlakeLock>(&text)
        && let Some(root_node) = lock.nodes.get(&lock.root)
    {
        for (name, inp_ref) in &root_node.inputs {
            if let Some(node_name) = resolve_lock_node_name(&lock, inp_ref)
                && let Some(node) = lock.nodes.get(node_name)
                && let Some(locked) = &node.locked
            {
                if let Some(local) = locked.try_resolve_local_store_path() {
                    inputs.push((name.clone(), local.path));
                } else if let Some(url) = locked.to_flake_url()
                    && let Ok(src) = resolve_flake_source(vm, &url, span, 0)
                {
                    inputs.push((name.clone(), src.path));
                }
            }
        }
    }

    Ok(FlakeMetadata {
        resolved_path: info.path,
        original_ref: info.original_ref,
        description,
        rev: info.rev,
        nar_hash: info.nar_hash,
        inputs,
    })
}

fn eval_flake_dir_with_inputs(
    vm: &mut Vm,
    info: &FlakeSourceInfo,
    explicit_inputs: Option<Vec<(String, Value)>>,
    span: Span,
    source_id: SourceId,
) -> Result<Value, EvalError> {
    vm.pure_eval = true;
    if !vm.allowed_pure_roots.contains(&info.path) {
        vm.allowed_pure_roots.push(info.path.clone());
    }
    if explicit_inputs.is_none()
        && let Some(&cached) = vm.flake_cache.get(&info.path)
    {
        return Ok(cached);
    }

    let flake_nix = info.path.join("flake.nix");
    if !flake_nix.exists() {
        return Err(EvalError::runtime(
            RuntimeErrorKind::IoError,
            format!("'{}' does not contain a 'flake.nix'", info.path.display()),
            source_id,
            span,
        ));
    }

    let flake_expr = vm.import_file(&flake_nix, &[], span, source_id)?;
    let flake_aid = vm.expect_attrset(flake_expr, span, source_id)?;

    let outputs_sym = vm.interner.intern("outputs");
    let outputs_fn = vm.heap.attrset_get(flake_aid, outputs_sym).ok_or_else(|| {
        EvalError::runtime(
            RuntimeErrorKind::MissingAttribute,
            format!("flake '{}' is missing 'outputs'", info.path.display()),
            source_id,
            span,
        )
    })?;

    // Resolve inputs:
    // 1. Explicit locked inputs passed from parent lockfile
    // 2. Local `flake.lock` if present
    // 3. Unlocked `inputs` attrset in `flake.nix` (with `nixpkgs` defaulting to `NIX_PATH`'s `nixpkgs=`!)
    let resolved_inputs: Vec<(String, Value)> = if let Some(inps) = explicit_inputs {
        inps
    } else {
        let lock_path = info.path.join("flake.lock");
        if lock_path.exists() {
            let text = vm.vfs_read_to_string(&lock_path).map_err(|e| {
                EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("cannot read '{}': {e}", lock_path.display()),
                    source_id,
                    span,
                )
            })?;
            let lock: FlakeLock = serde_json::from_str(&text).map_err(|e| {
                EvalError::runtime(
                    RuntimeErrorKind::Other,
                    format!("invalid '{}': {e}", lock_path.display()),
                    source_id,
                    span,
                )
            })?;
            let mut list = Vec::new();
            let mut node_cache: BTreeMap<String, Value> = BTreeMap::new();
            if let Some(root_node) = lock.nodes.get(&lock.root) {
                for (inp_name, inp_ref) in &root_node.inputs {
                    if let Some(override_ref) = vm.flake_input_overrides.get(inp_name).cloned() {
                        let val = eval_flake(vm, &override_ref, span, source_id)?;
                        list.push((inp_name.clone(), val));
                    } else if let Some(target_node) = resolve_lock_node_name(&lock, inp_ref) {
                        let val = eval_locked_node(
                            vm,
                            &lock,
                            target_node,
                            &mut node_cache,
                            span,
                            source_id,
                        )?;
                        list.push((inp_name.clone(), val));
                    }
                }
            }
            list
        } else {
            resolve_unlocked_inputs(vm, flake_aid, span, source_id)?
        }
    };

    // Build `inputs` attrset + `outputs` call argument `{ self = self_thunk; ...inputs }`
    let self_thunk = vm.heap.alloc_placeholder_thunk();
    let self_sym = vm.interner.intern("self");
    let mut call_entries = Vec::with_capacity(resolved_inputs.len() + 1);
    let mut inputs_entries = Vec::with_capacity(resolved_inputs.len());
    call_entries.push(AttrEntry {
        key: self_sym,
        value: Value::thunk(self_thunk),
    });
    for (name, val) in resolved_inputs {
        let sym = vm.interner.intern(&name);
        call_entries.push(AttrEntry {
            key: sym,
            value: val,
        });
        inputs_entries.push(AttrEntry {
            key: sym,
            value: val,
        });
    }
    let call_arg = Value::attrset(vm.heap.alloc_attrset(call_entries));
    let inputs_attrset = Value::attrset(vm.heap.alloc_attrset(inputs_entries));

    // Call `outputs { self; ...inputs }`!
    let outputs_val = vm.call_value(outputs_fn, call_arg, span, source_id)?;
    let outputs_aid = vm.expect_attrset(outputs_val, span, source_id)?;

    // Build final `self` attrset: `base_self // outputs_result` + `outputs`, `inputs`, `sourceInfo`, `_type = "flake"`.
    let source_info_val = build_source_info_attrset(vm, info);
    let source_info_aid = source_info_val.as_attrset().unwrap();

    let mut meta_entries = vec![
        AttrEntry {
            key: vm.interner.intern("_type"),
            value: Value::string_plain(vm.interner.intern("flake")),
        },
        AttrEntry {
            key: vm.interner.intern("inputs"),
            value: inputs_attrset,
        },
        AttrEntry {
            key: outputs_sym,
            value: outputs_val,
        },
        AttrEntry {
            key: vm.interner.intern("sourceInfo"),
            value: source_info_val,
        },
    ];
    // Include top-level `outPath`, `lastModified`, `lastModifiedDate`, `rev`, `shortRev`, `narHash`
    for i in 0..vm.heap.attrset_len(source_info_aid) {
        meta_entries.push(AttrEntry {
            key: vm.heap.attrset_keys(source_info_aid)[i],
            value: vm.heap.attrset_values(source_info_aid)[i],
        });
    }
    let meta_aid = vm.heap.alloc_attrset(meta_entries);
    let merged_aid = vm.heap.attrset_update(meta_aid, outputs_aid);
    let final_self = Value::attrset(merged_aid);
    vm.heap.finish_thunk(self_thunk, final_self);

    vm.flake_cache.insert(info.path.clone(), final_self);
    Ok(final_self)
}

fn resolve_unlocked_inputs(
    vm: &mut Vm,
    flake_aid: jix_value::AttrSetId,
    span: Span,
    source_id: SourceId,
) -> Result<Vec<(String, Value)>, EvalError> {
    let inputs_sym = vm.interner.intern("inputs");
    let Some(inputs_val) = vm.heap.attrset_get(flake_aid, inputs_sym) else {
        return Ok(Vec::new());
    };
    let inputs_aid = vm.expect_attrset(inputs_val, span, source_id)?;
    let url_sym = vm.interner.intern("url");
    let flake_sym = vm.interner.intern("flake");
    let len = vm.heap.attrset_len(inputs_aid);

    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let key_sym = vm.heap.attrset_keys(inputs_aid)[i];
        let val = vm.heap.attrset_values(inputs_aid)[i];
        let inp_name = vm.interner.resolve(key_sym).to_owned();
        let spec_aid = vm.expect_attrset(val, span, source_id)?;

        let is_flake = if let Some(fv) = vm.heap.attrset_get(spec_aid, flake_sym) {
            vm.expect_bool(fv, span, source_id)?
        } else {
            true
        };

        let url = if let Some(uv) = vm.heap.attrset_get(spec_aid, url_sym) {
            let (sid, _) = vm.expect_string(uv, span, source_id)?;
            let raw_url = vm.interner.resolve(sid).to_owned();
            // For unlocked `nixpkgs` inputs when `NIX_PATH` specifies `nixpkgs=`, use it directly!
            if inp_name == "nixpkgs"
                && raw_url.starts_with("github:NixOS/nixpkgs")
                && vm.default_nixpkgs_path().is_some()
            {
                "nixpkgs".to_owned()
            } else {
                raw_url
            }
        } else {
            inp_name.clone()
        };

        let src = resolve_flake_source(vm, &url, span, source_id)?;
        let inp_val = if is_flake {
            eval_flake_dir_with_inputs(vm, &src, None, span, source_id)?
        } else {
            build_source_info_attrset(vm, &src)
        };
        out.push((inp_name, inp_val));
    }
    Ok(out)
}

fn select_attr_segments(
    vm: &mut Vm,
    root: Value,
    segments: &[String],
) -> Result<Option<Value>, EvalError> {
    let mut cur = vm.force(root)?;
    for seg in segments {
        let Some(aid) = cur.as_attrset() else {
            return Ok(None);
        };
        let sym = vm.interner.intern(seg);
        let Some(next) = vm.heap.attrset_get(aid, sym) else {
            return Ok(None);
        };
        cur = vm.force(next)?;
    }
    Ok(Some(cur))
}

/// Evaluate a flake installable (`nixpkgs#hello.outPath`, `.#devShells...`) using standard
/// `nix eval` resolution order:
/// 1. Direct attribute path on flake outputs (e.g. `nixpkgs#lib.version`).
/// 2. `packages.<system>.<attr>`
/// 3. `legacyPackages.<system>.<attr>`
pub fn eval_installable(
    vm: &mut Vm,
    inst: &Installable,
    prefer_packages: bool,
) -> Result<Value, EvalError> {
    let span = Span::default();
    let flake_val = eval_flake(vm, &inst.flake_ref, span, 0)?;
    let system = detect_current_system();

    let Some(ref raw_attr) = inst.attr_path else {
        if prefer_packages {
            let def_path = vec!["packages".to_owned(), system, "default".to_owned()];
            if let Some(v) = select_attr_segments(vm, flake_val, &def_path)? {
                return Ok(v);
            }
        }
        return Ok(flake_val);
    };

    let segs = split_attr_path(raw_attr);
    let mut candidates: Vec<Vec<String>> = Vec::with_capacity(3);
    if prefer_packages {
        let mut p1 = vec!["packages".to_owned(), system.clone()];
        p1.extend(segs.iter().cloned());
        candidates.push(p1);
        let mut p2 = vec!["legacyPackages".to_owned(), system];
        p2.extend(segs.iter().cloned());
        candidates.push(p2);
        candidates.push(segs.clone());
    } else {
        candidates.push(segs.clone());
        let mut p1 = vec!["packages".to_owned(), system.clone()];
        p1.extend(segs.iter().cloned());
        candidates.push(p1);
        let mut p2 = vec!["legacyPackages".to_owned(), system];
        p2.extend(segs.iter().cloned());
        candidates.push(p2);
    }

    for cand in &candidates {
        if let Some(v) = select_attr_segments(vm, flake_val, cand)? {
            return Ok(v);
        }
    }

    Err(EvalError::runtime(
        RuntimeErrorKind::MissingAttribute,
        format!(
            "flake '{}' does not provide attribute '{}'",
            inst.flake_ref, raw_attr
        ),
        0,
        span,
    ))
}

/// Produce a concise summary of a flake's outputs (`jix flake show`).
pub fn format_flake_show(vm: &mut Vm, flake_ref: &str) -> Result<String, EvalError> {
    let span = Span::default();
    let info = resolve_flake_source(vm, flake_ref, span, 0)?;
    let flake_val = eval_flake_dir_with_inputs(vm, &info, None, span, 0)?;
    let aid = vm.expect_attrset(flake_val, span, 0)?;
    let outputs_sym = vm.interner.intern("outputs");
    let out_val = vm.heap.attrset_get(aid, outputs_sym).unwrap_or(flake_val);
    let out_aid = vm.expect_attrset(out_val, span, 0)?;

    let mut keys: Vec<jix_arena::StringId> = vm.heap.attrset_keys(out_aid).to_vec();
    keys.sort_unstable_by(|&a, &b| vm.interner.resolve(a).cmp(vm.interner.resolve(b)));

    let mut lines = vec![format!("path:{}", info.path.display())];
    for (idx, key) in keys.iter().enumerate() {
        let kname = vm.interner.resolve(*key).to_owned();
        let branch = if idx + 1 == keys.len() {
            "└──"
        } else {
            "├──"
        };
        let val = vm.heap.attrset_get(out_aid, *key).unwrap();
        let kind_desc = match kname.as_str() {
            "legacyPackages" => "omitted (use '--legacy' or evaluate specific attrs)".to_owned(),
            _ => match vm.force(val) {
                Ok(v) => match v.tag() {
                    ValueTag::AttrSet => {
                        let sub = v.as_attrset().unwrap();
                        format!("attribute set ({} attrs)", vm.heap.attrset_len(sub))
                    }
                    ValueTag::Closure | ValueTag::Builtin => "function".to_owned(),
                    ValueTag::List => {
                        let lid = v.as_list().unwrap();
                        format!("list ({} items)", vm.heap.list(lid).len())
                    }
                    _ => v.type_name().to_owned(),
                },
                Err(e) => format!("<error: {e}>"),
            },
        };
        lines.push(format!("{branch} {kname}: {kind_desc}"));
    }
    Ok(lines.join("\n"))
}
