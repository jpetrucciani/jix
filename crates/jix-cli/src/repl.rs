//! Interactive `jix repl` with persistent warm `Vm`, bindings, flake loading,
//! attribute browsing, derivation building, and in-session semantic `diff`.

use std::io::{self, BufRead, Write};
use std::path::Path;
use std::process::ExitCode;

use jix_cache::EvalCache;
use jix_vm::{JixConfig, Vm, build_derivation_with_store, diff_derivations, eval_flake};

pub fn run_repl(
    initial_files: &[String],
    use_cache: bool,
    store_override: Option<&str>,
    cli_options: &[(String, String)],
    cli_override_inputs: &[(String, String)],
    cache_path: &Path,
) -> ExitCode {
    let cfg = JixConfig::load();
    let db = if use_cache || cfg.enable_cache {
        EvalCache::open(cache_path).ok()
    } else {
        None
    };

    let mut vm = Vm::new();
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
    if let Some(ref d) = db
        && vm.config.enable_l15_cache
    {
        vm.attach_l15_cache(d);
    }

    println!(
        "jix repl {} (type :? for help, :q to quit)",
        env!("CARGO_PKG_VERSION")
    );

    for f in initial_files {
        load_into_scope(&mut vm, f);
    }

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut lines = stdin.lock().lines();

    loop {
        let _ = write!(stdout, "jix-repl> ");
        let _ = stdout.flush();

        let Some(Ok(raw_line)) = lines.next() else {
            println!();
            break;
        };
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }

        if line == ":q" || line == ":quit" {
            break;
        }
        if line == ":?" || line == ":help" {
            print_help();
            continue;
        }
        if let Some(arg) = line.strip_prefix(":l ") {
            load_into_scope(&mut vm, arg.trim());
            continue;
        }
        if let Some(arg) = line.strip_prefix(":lf ") {
            load_flake_into_scope(&mut vm, arg.trim());
            continue;
        }
        if let Some(expr) = line.strip_prefix(":p ") {
            match vm.eval_str(expr) {
                Ok(v) => match vm.format_value(v, true) {
                    Ok(s) => println!("{s}"),
                    Err(e) => crate::diagnostics::render_error(&vm, &e),
                },
                Err(e) => crate::diagnostics::render_error(&vm, &e),
            }
            continue;
        }
        if let Some(expr) = line.strip_prefix(":t ") {
            match vm.eval_str(expr) {
                Ok(v) => println!("{}", v.type_name()),
                Err(e) => crate::diagnostics::render_error(&vm, &e),
            }
            continue;
        }
        if let Some(expr) = line.strip_prefix(":a ") {
            match vm.eval_str(expr) {
                Ok(v) => {
                    if let Some(aid) = v.as_attrset() {
                        let mut keys: Vec<&str> = vm
                            .heap
                            .attrset_keys(aid)
                            .iter()
                            .map(|&k| vm.interner.resolve(k))
                            .collect();
                        keys.sort_unstable();
                        println!(
                            "{} attribute(s): {}",
                            keys.len(),
                            keys.iter().take(40).copied().collect::<Vec<_>>().join(", ")
                        );
                        if keys.len() > 40 {
                            println!("  ... and {} more", keys.len() - 40);
                        }
                    } else {
                        println!("not an attrset (got {})", v.type_name());
                    }
                }
                Err(e) => crate::diagnostics::render_error(&vm, &e),
            }
            continue;
        }
        if let Some(expr) = line.strip_prefix(":b ") {
            match vm.eval_str(expr) {
                Ok(v) => match extract_drv_from_val(&mut vm, v) {
                    Ok((drv_path, out_path)) => {
                        match build_derivation_with_store(
                            &vm,
                            &drv_path,
                            "out",
                            &out_path,
                            store_override,
                            true,
                        ) {
                            Ok(o) => println!("built -> {}", o.output_path),
                            Err(e) => eprintln!("error: {e}"),
                        }
                    }
                    Err(e) => eprintln!("error: {e}"),
                },
                Err(e) => crate::diagnostics::render_error(&vm, &e),
            }
            continue;
        }
        if let Some(rest) = line.strip_prefix(":diff ") {
            if let Some((a_expr, b_expr)) = rest.split_once('|') {
                let ra = vm.eval_str(a_expr.trim()).and_then(|v| {
                    extract_drv_from_val(&mut vm, v).map_err(|m| {
                        jix_vm::EvalError::runtime(
                            jix_vm::RuntimeErrorKind::TypeError,
                            m,
                            0,
                            jix_syntax::Span::default(),
                        )
                    })
                });
                let rb = vm.eval_str(b_expr.trim()).and_then(|v| {
                    extract_drv_from_val(&mut vm, v).map_err(|m| {
                        jix_vm::EvalError::runtime(
                            jix_vm::RuntimeErrorKind::TypeError,
                            m,
                            0,
                            jix_syntax::Span::default(),
                        )
                    })
                });
                match (ra, rb) {
                    (Ok((da, _)), Ok((db_path, _))) => {
                        match diff_derivations(&vm, &da, &db_path, 8) {
                            Ok(out) => print!("{out}"),
                            Err(e) => eprintln!("error: {e}"),
                        }
                    }
                    (Err(e), _) | (_, Err(e)) => crate::diagnostics::render_error(&vm, &e),
                }
            } else {
                eprintln!("usage: :diff <exprA> | <exprB>");
            }
            continue;
        }

        // Check for `ident = expr` binding (avoiding `==`, `!=`, `<=`, `>=`)
        if let Some((lhs, rhs)) = split_repl_binding(line) {
            match vm.eval_str(rhs) {
                Ok(v) => {
                    vm.define_global(lhs, v);
                    println!(
                        "{lhs} = {}",
                        vm.format_value(v, false)
                            .unwrap_or_else(|_| "<value>".into())
                    );
                }
                Err(e) => crate::diagnostics::render_error(&vm, &e),
            }
            continue;
        }

        match vm.eval_str(line) {
            Ok(v) => match vm.format_value(v, false) {
                Ok(s) => println!("{s}"),
                Err(e) => crate::diagnostics::render_error(&vm, &e),
            },
            Err(e) => crate::diagnostics::render_error(&vm, &e),
        }
    }

    if let Some(d) = db {
        vm.flush_l15_cache(&d);
    }
    std::mem::forget(vm);
    ExitCode::SUCCESS
}

fn print_help() {
    println!("Commands:");
    println!("  <expr>              Evaluate expression to WHNF");
    println!("  <name> = <expr>     Bind a variable in the REPL session");
    println!("  :l <path>           Load Nix file (e.g. `:l <nixpkgs>`) and bind its attributes");
    println!("  :lf <flake-ref>     Load flake (e.g. `:lf .`) and bind its outputs/inputs");
    println!("  :p <expr>           Deeply evaluate and print expression");
    println!("  :t <expr>           Show type of expression");
    println!("  :a <expr>           List attribute names of an attrset");
    println!("  :b <expr>           Build derivation via nix-daemon");
    println!("  :diff <a> | <b>     Semantic derivation diff between two expressions");
    println!("  :q                  Quit");
}

fn load_into_scope(vm: &mut Vm, target: &str) {
    let expr = if target.starts_with('<') && target.ends_with('>') {
        format!("import {target} {{}}")
    } else {
        format!("let v = import {target}; in if builtins.isFunction v then v {{}} else v")
    };
    match vm.eval_str(&expr) {
        Ok(v) => {
            if let Some(aid) = v.as_attrset() {
                let pairs: Vec<(String, jix_value::Value)> = vm
                    .heap
                    .attrset_keys(aid)
                    .iter()
                    .filter_map(|&k| {
                        vm.heap
                            .attrset_get(aid, k)
                            .map(|val| (vm.interner.resolve(k).to_owned(), val))
                    })
                    .collect();
                let count = pairs.len();
                for (k, val) in pairs {
                    vm.define_global(&k, val);
                }
                println!("Added {count} variables from {target}.");
            } else {
                println!("Loaded value ({}), not an attrset.", v.type_name());
            }
        }
        Err(e) => crate::diagnostics::render_error(vm, &e),
    }
}

fn load_flake_into_scope(vm: &mut Vm, flake_ref: &str) {
    match eval_flake(vm, flake_ref, jix_syntax::Span::default(), 0) {
        Ok(v) => {
            if let Some(aid) = v.as_attrset() {
                let pairs: Vec<(String, jix_value::Value)> = vm
                    .heap
                    .attrset_keys(aid)
                    .iter()
                    .filter_map(|&k| {
                        vm.heap
                            .attrset_get(aid, k)
                            .map(|val| (vm.interner.resolve(k).to_owned(), val))
                    })
                    .collect();
                let count = pairs.len();
                for (k, val) in pairs {
                    vm.define_global(&k, val);
                }
                vm.define_global("flake", v);
                println!("Added {count} flake outputs (+ `flake`) from {flake_ref}.");
            }
        }
        Err(e) => crate::diagnostics::render_error(vm, &e),
    }
}

fn split_repl_binding(line: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = line.split_once('=')?;
    if rhs.starts_with('=') {
        return None;
    }
    let lhs = lhs.trim();
    if lhs.is_empty() || lhs.ends_with('!') || lhs.ends_with('<') || lhs.ends_with('>') {
        return None;
    }
    let mut chars = lhs.chars();
    let first = chars.next()?;
    if !(first.is_ascii_alphabetic() || first == '_') {
        return None;
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '\'') {
        return None;
    }
    Some((lhs, rhs.trim()))
}

fn extract_drv_from_val(vm: &mut Vm, val: jix_value::Value) -> Result<(String, String), String> {
    let v = vm.force(val).map_err(|e| e.to_string())?;
    let Some(aid) = v.as_attrset() else {
        return Err(format!(
            "expected a derivation attrset, got {}",
            v.type_name()
        ));
    };
    let drv_sym = vm.interner.intern("drvPath");
    let out_sym = vm.interner.intern("outPath");
    let dv = vm
        .heap
        .attrset_get(aid, drv_sym)
        .ok_or_else(|| "attrset missing 'drvPath'".to_owned())?;
    let dv = vm.force(dv).map_err(|e| e.to_string())?;
    let (dsid, _) = vm
        .heap
        .get_string(dv)
        .ok_or_else(|| "'drvPath' is not a string".to_owned())?;
    let drv_path = vm.interner.resolve(dsid).to_owned();
    let out_path = vm
        .heap
        .attrset_get(aid, out_sym)
        .and_then(|ov| vm.force(ov).ok())
        .and_then(|ov| vm.heap.get_string(ov))
        .map(|(s, _)| vm.interner.resolve(s).to_owned())
        .unwrap_or_default();
    Ok((drv_path, out_path))
}
