#![forbid(unsafe_code)]

mod builtins;
mod config;
mod daemon;
pub mod debug;
pub mod drv_diff;
mod error;
mod exec_builtin;
mod flake;
mod format;
pub mod http;
mod jix_builtins;
pub mod nar;
mod parallel;
pub mod profiler;
mod source;
pub mod toml;
mod vm;

pub use builtins::{BuiltinId, md5_hex, sha1_hex, sha256_hex, sha512_hex, to_nix_base32};
pub use config::{BuildProgressMode, JixConfig};
pub use daemon::{
    BatchStoreUploadItem, BuildOutcome, GcAction, MissingPaths, NixDaemonClient, PathInfo,
    PendingDrv, PendingStorePath, PendingTextFile, StoreUri, build_derivation_via_daemon,
    build_derivation_with_store, build_derivation_with_store_progress,
    build_derivations_with_store, build_derivations_with_store_check,
    build_derivations_with_store_progress, dry_run_derivations_with_store,
};
pub use debug::DebugFrame;
pub use drv_diff::{ParsedDrv, collect_drv_closure, diff_derivations, load_drv, parse_drv_aterm};
pub use error::{EvalError, RuntimeErrorKind, StackFrameInfo};
pub use flake::{
    FlakeArchiveNode, FlakeArchiveTree, FlakeMetadata, FlakeShowResult, FlakeSourceInfo,
    Installable, OutputSpec, ResolvedInstallable, eval_flake, eval_installable,
    eval_installable_resolved, extract_archive_to_dir, format_flake_show, format_flake_show_opts,
    inspect_flake_metadata, lookup_registry_target, parse_installable, resolve_flake_archive_tree,
    resolve_flake_source, split_attr_path, split_output_spec,
};
pub use format::{format_nix_value, json_to_value, value_to_json};
pub use nar::{convert_hash, normalize_fod_hash, write_nar_filtered};
pub use profiler::{EvalProfiler, ProfileRow, ProfileSnapshot};
pub use source::{SourceFile, SourceId, SourceMap};
pub use vm::{VirtualStoreMount, Vm, detect_current_system};
