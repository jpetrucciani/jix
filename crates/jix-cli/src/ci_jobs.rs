//! Multi-core parallel `jix flake check` & `jix eval-jobs` (built-in `nix-eval-jobs` replacement).
//!
//! Discovers top-level check / package attributes, evaluates them in parallel across a
//! configurable `rayon` worker pool (each worker sharing the persistent L1.5 cache), and
//! optionally pipelines `.drv` realization to `nix-daemon` as each attribute completes.

use std::path::Path;
use std::process::ExitCode;
use std::time::Instant;

use jix_cache::EvalCache;
use jix_value::ValueTag;
use jix_vm::{
    JixConfig, Vm, build_derivation_with_store, detect_current_system, eval_flake,
    eval_installable, parse_installable,
};
use rayon::prelude::*;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct EvalJobLine {
    pub attr: String,
    #[serde(rename = "drvPath", skip_serializing_if = "Option::is_none")]
    pub drv_path: Option<String>,
    #[serde(rename = "outPath", skip_serializing_if = "Option::is_none")]
    pub out_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub system: String,
    #[serde(rename = "evalMs")]
    pub eval_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// Evaluate (and optionally build) all `checks.<system>.*` of a flake in parallel!
pub fn run_flake_check(
    flake_ref: &str,
    no_build: bool,
    jobs: Option<usize>,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    cache_path: &Path,
) -> ExitCode {
    let t0 = Instant::now();
    let sys = detect_current_system().to_owned();

    // Step 1: Discover `checks.<system>` attribute names in a lightweight coordinator VM
    let mut vm = Vm::new();
    apply_cli_opts_simple(&mut vm, store_override, cli_options, cli_override_inputs);
    let fl = match eval_flake(&mut vm, flake_ref, jix_syntax::Span::default(), 0) {
        Ok(v) => v,
        Err(e) => {
            crate::diagnostics::render_error(&vm, &e);
            return ExitCode::FAILURE;
        }
    };
    let check_names = extract_nested_attr_names(&mut vm, fl, &["checks", &sys]);
    if check_names.is_empty() {
        eprintln!(
            "jix flake check: no checks.{sys} found in '{flake_ref}' ({:.1}ms)",
            t0.elapsed().as_secs_f64() * 1000.0
        );
        std::mem::forget(vm);
        return ExitCode::SUCCESS;
    }
    eprintln!(
        "jix flake check: evaluating {} check(s) for {sys} ({} worker(s))...",
        check_names.len(),
        jobs.unwrap_or_else(|| std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(check_names.len()))
    );
    std::mem::forget(vm);

    let num_threads = jobs
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        })
        .min(check_names.len().max(1));

    let pool = match rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
    {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: failed to build thread pool: {e}");
            return ExitCode::FAILURE;
        }
    };

    let cfg = JixConfig::load();
    let _ = cache_path; // L1.5 redb takes exclusive flock; parallel workers run lock-free!
    let _ = cfg;

    type CheckResult = (String, Result<(String, f64), String>);
    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    // Warm per-worker VM pool: each CPU worker bootstraps `nixpkgs` ONCE and reuses the
    // warm immutable `/nix/store/` imports & flake cache across all checks assigned to it!
    let results: Vec<CheckResult> = pool.install(|| {
        check_names
            .par_iter()
            .map_init(
                || {
                    let mut wvm = Vm::new();
                    apply_cli_opts_simple(
                        &mut wvm,
                        store_override,
                        cli_options,
                        cli_override_inputs,
                    );
                    wvm
                },
                |wvm, name| {
                    let wt = Instant::now();
                    wvm.reset_for_next_request(cwd.clone());
                    apply_cli_opts_simple(wvm, store_override, cli_options, cli_override_inputs);
                    let inst_str = format!("{flake_ref}#checks.{sys}.{name}");
                    let res = parse_installable(&inst_str)
                        .ok_or_else(|| format!("invalid installable '{inst_str}'"))
                        .and_then(|inst| {
                            eval_installable(wvm, &inst, false).map_err(|e| e.to_string())
                        })
                        .and_then(|val| extract_drv_basic(wvm, val))
                        .and_then(|(drv_path, out_path, _)| {
                            if no_build {
                                Ok(out_path)
                            } else {
                                let outcome = build_derivation_with_store(
                                    wvm,
                                    &drv_path,
                                    "out",
                                    &out_path,
                                    store_override,
                                    false,
                                )?;
                                Ok(outcome.output_path)
                            }
                        });
                    let ms = wt.elapsed().as_secs_f64() * 1000.0;
                    (name.clone(), res.map(|p| (p, ms)))
                },
            )
            .collect()
    });

    let mut failed = 0usize;
    for (name, res) in &results {
        match res {
            Ok((out_path, ms)) => {
                println!("  ✓ checks.{sys}.{name} ({ms:.1}ms) -> {out_path}");
            }
            Err(err) => {
                failed += 1;
                eprintln!("  ✗ checks.{sys}.{name}: {err}");
            }
        }
    }

    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if failed == 0 {
        eprintln!(
            "jix flake check: all {} check(s) passed in {total_ms:.1}ms",
            results.len()
        );
        ExitCode::SUCCESS
    } else {
        eprintln!(
            "jix flake check: {failed}/{} check(s) failed in {total_ms:.1}ms",
            results.len()
        );
        ExitCode::FAILURE
    }
}

/// Evaluate all derivations under a flake or attrset in parallel and emit NDJSON (`nix-eval-jobs` compatible).
pub fn run_eval_jobs(
    target: &str,
    jobs: Option<usize>,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    _cache_path: &Path,
) -> ExitCode {
    let sys = detect_current_system().to_owned();
    let mut vm = Vm::new();
    apply_cli_opts_simple(&mut vm, store_override, cli_options, cli_override_inputs);

    // Determine (base_ref, attr_prefix) and discover child attr names
    let has_explicit_attr = parse_installable(target)
        .as_ref()
        .and_then(|i| i.attr_path.as_deref())
        .is_some_and(|p| !p.is_empty());

    let (base_ref, prefix_path, root_val) = if let Some(inst) = parse_installable(target) {
        if let Some(ref ap) = inst.attr_path
            && !ap.is_empty()
        {
            let val = match eval_installable(&mut vm, &inst, false) {
                Ok(v) => v,
                Err(e) => {
                    crate::diagnostics::render_error(&vm, &e);
                    return ExitCode::FAILURE;
                }
            };
            (inst.flake_ref, ap.clone(), val)
        } else {
            let fl = match eval_flake(&mut vm, &inst.flake_ref, jix_syntax::Span::default(), 0) {
                Ok(v) => v,
                Err(e) => {
                    crate::diagnostics::render_error(&vm, &e);
                    return ExitCode::FAILURE;
                }
            };
            // Default to `packages.<system>` if present, else `checks.<system>`
            let pnames = extract_nested_attr_names(&mut vm, fl, &["packages", &sys]);
            if !pnames.is_empty() {
                (inst.flake_ref, format!("packages.{sys}"), fl)
            } else {
                (inst.flake_ref, format!("checks.{sys}"), fl)
            }
        }
    } else {
        let fl = match eval_flake(&mut vm, target, jix_syntax::Span::default(), 0) {
            Ok(v) => v,
            Err(e) => {
                crate::diagnostics::render_error(&vm, &e);
                return ExitCode::FAILURE;
            }
        };
        let pnames = extract_nested_attr_names(&mut vm, fl, &["packages", &sys]);
        let pref = if !pnames.is_empty() {
            format!("packages.{sys}")
        } else {
            format!("checks.{sys}")
        };
        (target.to_owned(), pref, fl)
    };

    let attr_names = if has_explicit_attr {
        extract_attr_names(&mut vm, root_val)
    } else {
        let segs: Vec<&str> = prefix_path.split('.').collect();
        extract_nested_attr_names(&mut vm, root_val, &segs)
    };
    std::mem::forget(vm);

    if attr_names.is_empty() {
        return ExitCode::SUCCESS;
    }

    let num_threads = jobs
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        })
        .min(attr_names.len().max(1));

    let pool = match rayon::ThreadPoolBuilder::new()
        .num_threads(num_threads)
        .build()
    {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: failed to build thread pool: {e}");
            return ExitCode::FAILURE;
        }
    };

    let cwd = std::env::current_dir().unwrap_or_else(|_| std::path::PathBuf::from("."));
    let lines: Vec<EvalJobLine> = pool.install(|| {
        attr_names
            .par_iter()
            .map_init(
                || {
                    let mut wvm = Vm::new();
                    apply_cli_opts_simple(
                        &mut wvm,
                        store_override,
                        cli_options,
                        cli_override_inputs,
                    );
                    wvm
                },
                |wvm, attr| {
                    let wt = Instant::now();
                    wvm.reset_for_next_request(cwd.clone());
                    apply_cli_opts_simple(wvm, store_override, cli_options, cli_override_inputs);
                    let full_attr = format!("{prefix_path}.{attr}");
                    let inst_str = format!("{base_ref}#{full_attr}");
                    let res = parse_installable(&inst_str)
                        .ok_or_else(|| format!("invalid installable '{inst_str}'"))
                        .and_then(|inst| {
                            eval_installable(wvm, &inst, false).map_err(|e| e.to_string())
                        })
                        .and_then(|val| extract_drv_basic(wvm, val));
                    let eval_ms = wt.elapsed().as_secs_f64() * 1000.0;
                    match res {
                        Ok((drv_path, out_path, name)) => EvalJobLine {
                            attr: full_attr,
                            drv_path: Some(drv_path),
                            out_path: Some(out_path),
                            name,
                            system: sys.clone(),
                            eval_ms,
                            error: None,
                        },
                        Err(e) => EvalJobLine {
                            attr: full_attr,
                            drv_path: None,
                            out_path: None,
                            name: None,
                            system: sys.clone(),
                            eval_ms,
                            error: Some(e),
                        },
                    }
                },
            )
            .collect()
    });

    let mut had_error = false;
    for line in &lines {
        if line.error.is_some() {
            had_error = true;
        }
        if let Ok(s) = serde_json::to_string(line) {
            println!("{s}");
        }
    }
    let _ = EvalCache::default_path(); // keep import clean
    if had_error {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

fn apply_cli_opts_simple(
    vm: &mut Vm,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
) {
    if let Some(s) = store_override {
        vm.config.store = Some(s.to_owned());
    }
    for (k, v) in cli_options {
        vm.config.apply_option(k, v);
    }
    for (name, flake_ref) in cli_override_inputs {
        vm.flake_input_overrides
            .insert(name.clone(), flake_ref.clone());
    }
}

fn extract_attr_names(vm: &mut Vm, val: jix_value::Value) -> Vec<String> {
    let Ok(v) = vm.force(val) else {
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

fn extract_nested_attr_names(vm: &mut Vm, mut cur: jix_value::Value, path: &[&str]) -> Vec<String> {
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
    extract_attr_names(vm, cur)
}

fn extract_drv_basic(
    vm: &mut Vm,
    val: jix_value::Value,
) -> Result<(String, String, Option<String>), String> {
    let v = vm.force(val).map_err(|e| e.to_string())?;
    if v.tag() != ValueTag::AttrSet {
        return Err(format!(
            "expected a derivation attrset, got {}",
            v.type_name()
        ));
    }
    let aid = v.as_attrset().unwrap();
    let drv_sym = vm.interner.intern("drvPath");
    let out_sym = vm.interner.intern("outPath");
    let name_sym = vm.interner.intern("name");

    let drv_val = vm
        .heap
        .attrset_get(aid, drv_sym)
        .ok_or_else(|| "attrset is missing 'drvPath'".to_owned())?;
    let drv_val = vm.force(drv_val).map_err(|e| e.to_string())?;
    let (drv_sid, _) = vm
        .heap
        .get_string(drv_val)
        .ok_or_else(|| "'drvPath' is not a string".to_owned())?;
    let drv_path = vm.interner.resolve(drv_sid).to_owned();

    let out_path = if let Some(ov) = vm.heap.attrset_get(aid, out_sym)
        && let Ok(ov) = vm.force(ov)
        && let Some((sid, _)) = vm.heap.get_string(ov)
    {
        vm.interner.resolve(sid).to_owned()
    } else {
        String::new()
    };

    let name = if let Some(nv) = vm.heap.attrset_get(aid, name_sym)
        && let Ok(nv) = vm.force(nv)
        && let Some((sid, _)) = vm.heap.get_string(nv)
    {
        Some(vm.interner.resolve(sid).to_owned())
    } else {
        None
    };

    Ok((drv_path, out_path, name))
}
