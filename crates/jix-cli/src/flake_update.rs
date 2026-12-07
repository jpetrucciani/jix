//! Smart `jix flake update --why-changed`.
//!
//! When `--why-changed` is enabled:
//! 1. Evaluates the target attribute (default: `packages.<system>.default`, falling back to
//!    first package / first check / `devShells.<system>.default`) BEFORE updating `flake.lock`
//!    and snapshots its `drvPath` + all in-memory `PendingDrv` ATerms.
//! 2. Runs `nix flake update` (optionally scoped to a single `input`).
//! 3. Re-evaluates the target AFTER updating, merges before+after `pending_drvs` into one VM,
//!    and runs `jix_vm::diff_derivations` to show exactly what will rebuild and why!

use std::collections::HashSet;
use std::path::Path;
use std::process::{Command, ExitCode};

use jix_value::Value;
use jix_vm::{
    Installable, Vm, collect_drv_closure, detect_current_system, diff_derivations, eval_flake,
    eval_installable,
};

/// Update a flake's lockfile and optionally explain every derivation rebuild triggered by the update.
pub fn run_flake_update(
    flake_dir: &Path,
    input: Option<&str>,
    why_changed: bool,
    target_attr: Option<&str>,
    store_override: Option<&str>,
    options: &[(String, String)],
) -> ExitCode {
    if !flake_dir.join("flake.nix").exists() {
        eprintln!("error: no 'flake.nix' found in '{}'", flake_dir.display());
        return ExitCode::FAILURE;
    }

    if !why_changed {
        return invoke_nix_flake_update(flake_dir, input);
    }

    let flake_ref = flake_dir.to_string_lossy().into_owned();
    let sys = detect_current_system().to_owned();

    // 1. Evaluate BEFORE snapshot
    let mut vm_before = Vm::new();
    apply_opts(&mut vm_before, store_override, options);

    let resolved_attr = match resolve_target_attr(&mut vm_before, &flake_ref, &sys, target_attr) {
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

    // 2. Run `nix flake update`
    let update_code = invoke_nix_flake_update(flake_dir, input);
    if update_code != ExitCode::SUCCESS {
        return update_code;
    }

    // 3. Evaluate AFTER snapshot & compute semantic derivation DAG diff
    eprintln!("jix flake update: re-evaluating '{resolved_attr}' after update...");
    let mut vm_after = Vm::new();
    apply_opts(&mut vm_after, store_override, options);

    let after_drv = match eval_attr_drv_path(&mut vm_after, &flake_ref, &resolved_attr) {
        Ok(d) => d,
        Err(msg) => {
            eprintln!("error evaluating '{resolved_attr}' after update: {msg}");
            return ExitCode::FAILURE;
        }
    };

    // Combine before + after pending_drvs in a single VM so `diff_derivations` and
    // `collect_drv_closure` can traverse both DAGs purely in memory.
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
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error diffing derivations: {e}");
            ExitCode::FAILURE
        }
    }
}

fn invoke_nix_flake_update(flake_dir: &Path, input: Option<&str>) -> ExitCode {
    let mut cmd = Command::new("nix");
    cmd.args([
        "--extra-experimental-features",
        "nix-command flakes",
        "flake",
        "update",
    ]);
    if let Some(inp) = input {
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
        "could not auto-detect a target derivation under packages.{sys} / checks.{sys} / devShells.{sys}; pass `--target <attr>`"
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
        .get_string(drv_v)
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
}
