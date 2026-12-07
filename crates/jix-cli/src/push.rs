//! Parallel binary cache / remote Nix store push (`jix push`).
//!
//! Collects a derivation's output (or full transitive closure via `collect_drv_closure`),
//! checks `is_valid_path` on the destination store (`ssh-ng://...`, `unix://...`, etc.),
//! and streams missing local `/nix/store/...` paths as framed NARs via `add_path_to_store`
//! using bounded parallel workers.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use jix_vm::{JixConfig, NixDaemonClient, Vm, collect_drv_closure, load_drv};
use rayon::prelude::*;

/// Push a derivation's outputs (and optionally its full closure) to `to_store`.
pub fn run_push(
    vm: &Vm,
    root_drv: &str,
    to_store: &str,
    include_deps: bool,
) -> Result<String, String> {
    let targets = collect_push_targets(vm, root_drv, include_deps)?;
    if targets.is_empty() {
        return Err(format!("derivation '{root_drv}' has no output store paths"));
    }
    let paths: Vec<String> = targets.into_iter().map(|(p, _)| p).collect();
    push_store_paths(&paths, to_store, &vm.config)
}

/// Push the runtime closure of a realized output path (`out_path`) to `to_store`, falling back
/// to the `.drv` DAG closure if the local daemon closure query is unavailable.
pub fn run_push_runtime_closure(
    vm: &Vm,
    root_drv: &str,
    out_path: &str,
    to_store: &str,
    local_store_override: Option<&str>,
) -> Result<String, String> {
    let paths: Vec<String> = if let Ok(mut local) =
        NixDaemonClient::connect_configured(local_store_override, &vm.config)
        && let Ok(infos) = local.query_closure(out_path)
        && !infos.is_empty()
    {
        infos.into_iter().map(|i| i.store_path).collect()
    } else {
        collect_push_targets(vm, root_drv, true)?
            .into_iter()
            .map(|(p, _)| p)
            .collect()
    };
    push_store_paths(&paths, to_store, &vm.config)
}

/// Push an explicit list of local `/nix/store/...` paths to `to_store` (`ssh-ng://...`,
/// `unix://...`, etc.), skipping paths already valid on the remote store.
pub fn push_store_paths(
    paths: &[String],
    to_store: &str,
    cfg: &JixConfig,
) -> Result<String, String> {
    let t0 = Instant::now();
    if paths.is_empty() {
        return Err("no store paths to push".to_owned());
    }

    // 1. Single-connection remote validity check for the whole candidate set
    let mut remote = NixDaemonClient::connect_configured(Some(to_store), cfg)?;
    let mut already_present = 0usize;
    let mut missing_local: Vec<String> = Vec::new();
    let mut skipped_unbuilt: Vec<String> = Vec::new();
    let mut seen = HashSet::with_capacity(paths.len());

    for out_path in paths {
        if !seen.insert(out_path.as_str()) {
            continue;
        }
        match remote.is_valid_path(out_path) {
            Ok(true) => {
                already_present += 1;
            }
            Ok(false) => {
                if Path::new(out_path).exists() {
                    missing_local.push(out_path.clone());
                } else {
                    skipped_unbuilt.push(out_path.clone());
                }
            }
            Err(e) => {
                return Err(format!(
                    "failed checking validity of '{out_path}' on '{to_store}': {e}"
                ));
            }
        }
    }

    // 2. Upload missing valid local paths via streaming NARs (`wopAddToStore`)
    let mut uploaded = 0usize;
    if missing_local.len() == 1 {
        let out_path = &missing_local[0];
        let name = store_path_name(out_path);
        remote
            .add_path_to_store(name, Path::new(out_path), None)
            .map_err(|e| format!("failed uploading '{out_path}' to '{to_store}': {e}"))?;
        uploaded = 1;
    } else if missing_local.len() > 1 {
        drop(remote);
        // Bound concurrent connections to 4 so SSH / daemon isn't overwhelmed while still
        // parallelizing NAR serialization and network streaming.
        let num_workers = missing_local.len().min(4);
        let chunk_size = missing_local.len().div_ceil(num_workers);
        let chunks: Vec<&[String]> = missing_local.chunks(chunk_size).collect();

        let results: Vec<Result<usize, String>> = chunks
            .into_par_iter()
            .map(|batch| {
                let mut client = NixDaemonClient::connect_configured(Some(to_store), cfg)?;
                let mut count = 0usize;
                for out_path in batch {
                    let name = store_path_name(out_path);
                    client
                        .add_path_to_store(name, Path::new(out_path), None)
                        .map_err(|e| {
                            format!("failed uploading '{out_path}' to '{to_store}': {e}")
                        })?;
                    count += 1;
                }
                Ok(count)
            })
            .collect();

        for res in results {
            uploaded += res?;
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut out = String::new();
    let _ = writeln!(out, "jix push -> {to_store}");
    let _ = writeln!(out, "  already_present: {already_present}");
    let _ = writeln!(out, "  uploaded:        {uploaded}");
    if !skipped_unbuilt.is_empty() {
        let _ = writeln!(
            out,
            "  skipped_unbuilt: {} (build locally first before pushing)",
            skipped_unbuilt.len()
        );
    }
    let _ = writeln!(out, "  elapsed:         {elapsed_ms:.1}ms");
    Ok(out)
}

/// Gather deduplicated `(out_path, label)` pairs to push (in dependency-first order when
/// `include_deps` is true).
fn collect_push_targets(
    vm: &Vm,
    root_drv: &str,
    include_deps: bool,
) -> Result<Vec<(String, String)>, String> {
    // Validate root derivation exists / parses cleanly
    let parsed = load_drv(vm, root_drv)?;

    let mut seen = HashSet::new();
    let mut targets = Vec::new();
    if include_deps {
        for (_drv, out_path, label) in collect_drv_closure(vm, root_drv) {
            if !out_path.is_empty() && seen.insert(out_path.clone()) {
                targets.push((out_path, label));
            }
        }
    } else {
        let name = parsed
            .env
            .get("name")
            .cloned()
            .unwrap_or_else(|| store_path_name(root_drv).to_owned());
        for (out_name, (out_path, _, _)) in parsed.outputs {
            if !out_path.is_empty() && seen.insert(out_path.clone()) {
                let label = if out_name == "out" {
                    name.clone()
                } else {
                    format!("{name}:{out_name}")
                };
                targets.push((out_path, label));
            }
        }
    }
    Ok(targets)
}

/// Extract the `<name>` suffix from `/nix/store/<32-char-hash>-<name>`.
fn store_path_name(store_path: &str) -> &str {
    let base = store_path.rsplit('/').next().unwrap_or(store_path);
    if base.len() > 33 && base.as_bytes()[32] == b'-' {
        &base[33..]
    } else {
        base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jix_vm::PendingDrv;
    use std::collections::BTreeMap;

    fn fake_pending(drv_path: &str, aterm: &str) -> PendingDrv {
        PendingDrv {
            drv_path: drv_path.to_owned(),
            suffix: store_path_name(drv_path).to_owned(),
            aterm: aterm.to_owned(),
            modulo_hash: String::new(),
            refs: Vec::new(),
            input_drvs: Vec::new(),
            outputs: BTreeMap::new(),
        }
    }

    #[test]
    fn store_path_name_strips_hash_prefix() {
        assert_eq!(
            store_path_name("/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello-2.12.1"),
            "hello-2.12.1"
        );
        assert_eq!(store_path_name("/tmp/plain-file"), "plain-file");
    }

    #[test]
    fn collect_push_targets_respects_include_deps() {
        let mut vm = Vm::new();
        let dep_drv = "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-dep-1.0.drv";
        let root_drv = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-app-1.0.drv";

        let dep_aterm = r#"Derive([("out","/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-dep-1.0","","")],[],[],"x86_64-linux","/bin/sh",[],[("name","dep-1.0")])"#;
        let root_aterm = format!(
            r#"Derive([("out","/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-app-1.0","","")],[("{dep_drv}",["out"])],[],"x86_64-linux","/bin/sh",[],[("name","app-1.0")])"#
        );

        vm.pending_drvs
            .insert(dep_drv.to_owned(), fake_pending(dep_drv, dep_aterm));
        vm.pending_drvs
            .insert(root_drv.to_owned(), fake_pending(root_drv, &root_aterm));

        let root_only = collect_push_targets(&vm, root_drv, false).unwrap();
        assert_eq!(root_only.len(), 1);
        assert_eq!(
            root_only[0].0,
            "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-app-1.0"
        );

        let with_deps = collect_push_targets(&vm, root_drv, true).unwrap();
        assert_eq!(with_deps.len(), 2);
        assert_eq!(
            with_deps[0].0,
            "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-dep-1.0"
        );
        assert_eq!(
            with_deps[1].0,
            "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-app-1.0"
        );
    }
}
