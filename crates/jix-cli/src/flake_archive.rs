//! `jix flake archive` — archive a flake and all its locked inputs to the local store or a
//! remote binary cache (`s3://...`, `file://...`, `cachix://...`, `ssh-ng://...`), reusing
//! `jix push`'s parallel uploader, Ed25519 `.narinfo` signing, secret redaction, and live progress.

use std::path::PathBuf;
use std::process::ExitCode;

use jix_vm::{Vm, resolve_flake_archive_tree};

use crate::push::{self, PushCompression, PushOptions, PushProgressMode};

#[derive(Clone, Debug)]
pub struct FlakeArchiveOptions {
    pub flake_ref: String,
    pub to: Option<String>,
    pub endpoint: Option<String>,
    pub region: Option<String>,
    pub compression: Option<PushCompression>,
    pub secret_key_file: Option<PathBuf>,
    pub dry_run: bool,
    pub json: bool,
    pub progress: PushProgressMode,
    pub jobs: Option<usize>,
}

pub fn run_flake_archive(
    vm: &mut Vm,
    opts: &FlakeArchiveOptions,
    store_override: Option<&str>,
) -> ExitCode {
    let tree = match resolve_flake_archive_tree(vm, &opts.flake_ref, store_override) {
        Ok(t) => t,
        Err(msg) => {
            eprintln!("error: {msg}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(ref to_uri) = opts.to {
        let push_opts = PushOptions {
            to: to_uri.clone(),
            include_deps: false,
            endpoint: opts.endpoint.clone(),
            region: opts.region.clone(),
            compression: opts.compression,
            secret_key_file: opts.secret_key_file.clone(),
            dry_run: opts.dry_run,
            progress: opts.progress,
            json: opts.json,
            no_truncate: true,
            jobs: opts.jobs,
        };
        match push::push_store_paths_with_options(&tree.store_paths, &push_opts, &vm.config) {
            Ok(summary) => {
                if opts.json {
                    // Emit upstream-compatible `nix flake archive --json` structure alongside push summary
                    let push_val: serde_json::Value =
                        serde_json::from_str(&summary).unwrap_or(serde_json::Value::Null);
                    let doc = serde_json::json!({
                        "path": tree.root.path,
                        "inputs": tree.root.inputs,
                        "push": push_val,
                    });
                    if let Ok(s) = serde_json::to_string_pretty(&doc) {
                        println!("{s}");
                    }
                } else {
                    println!("{summary}");
                }
                ExitCode::SUCCESS
            }
            Err(msg) => {
                eprintln!("error: {msg}");
                ExitCode::FAILURE
            }
        }
    } else if opts.json {
        match serde_json::to_string_pretty(&tree.root) {
            Ok(s) => {
                println!("{s}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: failed serializing archive JSON: {e}");
                ExitCode::FAILURE
            }
        }
    } else {
        println!(
            "jix flake archive: {} ({} store path(s) ready)",
            tree.root.path,
            tree.store_paths.len()
        );
        ExitCode::SUCCESS
    }
}
