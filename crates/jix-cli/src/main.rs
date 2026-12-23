#![forbid(unsafe_code)]
#![allow(unknown_lints)]
#![allow(clippy::large_unopt_stack_frames)]

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod bench_cmd;
mod bloat;
mod cache_status;
mod ci_jobs;
mod closure_diff;
mod completions;
mod debugger;
mod deploy;
mod devenv;
mod diagnostics;
mod diff;
mod doc_cmd;
mod doctor;
mod edit;
mod eval_daemon;
mod fix_hash;
mod flake_archive;
mod flake_diff;
mod flake_inputs;
mod flake_update;
mod fleet;
mod gc_cmd;
mod generations;
mod graph_cmd;
mod lint;
mod log_cmd;
mod lsp;
mod nix_compat;
mod options_cmd;
mod profile;
mod pull;
mod push;
mod rebuild;
mod repl;
mod sbom;
mod search;
mod test_cmd;
mod tui_explore;
mod tui_views;
mod watch;
mod which_cmd;
mod why_rebuild;

use std::collections::BTreeMap;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use clap::{Args, CommandFactory, Parser, Subcommand};
use jix_arena::Interner;
use jix_cache::EvalCache;
use jix_ir::compile;
use jix_syntax::parse;
use jix_value::Value;
use jix_vm::{
    JixConfig, Vm, build_derivation_with_store, build_derivations_with_store_check,
    diff_derivations, dry_run_derivations_with_store, eval_installable, format_flake_show_opts,
    inspect_flake_metadata, parse_installable,
};

#[derive(Args, Debug)]
struct GlobalNixArgs {
    /// Nix store / daemon URI (`daemon`, `unix:///path`, or `ssh-ng://[user@]host[:port]`)
    #[arg(long, global = true)]
    store: Option<String>,

    /// Allow impure evaluation (accepted for Nix CLI drop-in compatibility)
    #[arg(long, global = true)]
    impure: bool,

    /// Do not write `flake.lock` (accepted for Nix CLI drop-in compatibility; `jix eval`/`build` never mutate lockfiles)
    #[arg(long, global = true)]
    no_write_lock_file: bool,

    /// Show full unfiltered Nix evaluation stack traces on errors
    #[arg(long, global = true)]
    show_trace: bool,

    /// Pass a Nix expression argument (`--arg <name> <expr>`) when evaluating a function
    #[arg(long = "arg", global = true, num_args = 2, value_names = ["NAME", "EXPR"], action = clap::ArgAction::Append)]
    nix_args: Vec<String>,

    /// Pass a string argument (`--argstr <name> <value>`) when evaluating a function
    #[arg(long = "argstr", global = true, num_args = 2, value_names = ["NAME", "VALUE"], action = clap::ArgAction::Append)]
    nix_argstrs: Vec<String>,

    /// Override a Nix configuration setting (`--option <name> <value>`)
    #[arg(long = "option", global = true, num_args = 2, value_names = ["NAME", "VALUE"], action = clap::ArgAction::Append)]
    options: Vec<String>,

    /// Override a flake input (`--override-input <input> <flake-ref>`)
    #[arg(long = "override-input", global = true, num_args = 2, value_names = ["INPUT", "FLAKE_REF"], action = clap::ArgAction::Append)]
    override_inputs: Vec<String>,

    /// Experimental features (accepted for upstream Nix CLI drop-in compatibility; `flakes` & `nix-command` are always enabled)
    #[arg(long = "extra-experimental-features", alias = "experimental-features", global = true, value_name = "FEATURES", action = clap::ArgAction::Append)]
    extra_experimental_features: Vec<String>,

    /// Suppress non-essential build/fetch progress output (sets `build-progress = quiet`)
    #[arg(short = 'q', long, global = true)]
    quiet: bool,

    /// Increase logging verbosity (sets `build-progress = verbose`)
    #[arg(short = 'v', long, global = true)]
    verbose: bool,

    /// Enable verbose debug output and full traces
    #[arg(long, global = true)]
    debug: bool,

    /// Build progress / log format (`auto`, `plain`, `summary`, `full-summary`, `quiet`, `verbose`, `bar`, `bar-with-logs`, `raw`, `internal-json`)
    #[arg(long = "log-format", global = true, value_name = "FORMAT")]
    log_format: Option<String>,

    /// Disable remote substituters and network fetches where possible
    #[arg(long, global = true)]
    offline: bool,

    /// Consider cached remote flake/tarball fetches out of date
    #[arg(long, global = true)]
    refresh: bool,

    /// Do not update `flake.lock` (accepted for Nix CLI drop-in compatibility)
    #[arg(long = "no-update-lock-file", global = true)]
    no_update_lock_file: bool,

    /// Commit `flake.lock` changes (accepted for Nix CLI drop-in compatibility)
    #[arg(long = "commit-lock-file", global = true)]
    commit_lock_file: bool,

    /// Recreate `flake.lock` from scratch (accepted for Nix CLI drop-in compatibility)
    #[arg(long = "recreate-lock-file", global = true)]
    recreate_lock_file: bool,

    /// Accept `nixConfig` settings from `flake.nix`
    #[arg(long = "accept-flake-config", global = true)]
    accept_flake_config: bool,

    /// Maximum concurrent build jobs (`--max-jobs <N|auto>`)
    #[arg(long = "max-jobs", global = true, value_name = "N")]
    max_jobs: Option<String>,

    /// CPU cores per build (`--cores <N>`)
    #[arg(long = "cores", global = true, value_name = "N")]
    cores: Option<String>,

    /// Remote builders specification (`--builders <SPEC>`)
    #[arg(long = "builders", global = true, value_name = "SPEC")]
    builders: Option<String>,

    /// Substituter binary cache URLs (`--substituters <URLS>`)
    #[arg(long = "substituters", global = true, value_name = "URLS")]
    substituters: Option<String>,

    /// Extra substituter binary cache URLs (`--extra-substituters <URLS>`)
    #[arg(long = "extra-substituters", global = true, value_name = "URLS")]
    extra_substituters: Option<String>,
}

#[derive(Parser)]
#[command(
    name = "jix",
    version,
    about = "High-performance Rust Nix evaluator & flake-native CLI (flakes & nix-command enabled by default)"
)]
struct Cli {
    #[command(flatten)]
    global: Box<GlobalNixArgs>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Args)]
struct BuildCliArgs {
    /// Flake installable(s), `.nix` file(s), or attribute path(s) when `-f/--file` is set
    targets: Vec<String>,

    /// Read additional build targets (whitespace/newline separated) from stdin
    #[arg(long)]
    stdin: bool,

    /// Build a devShell closure manifest into a single `./result` store path (works for `default.nix`, `shell.nix`, and flakes!)
    #[arg(long)]
    dev: bool,

    /// Evaluate a `.nix` file (or directory's `default.nix`) and build positional attribute(s) (e.g. `jix build -f . buildInputs`)
    #[arg(short = 'f', long, value_name = "PATH")]
    file: Option<PathBuf>,

    /// Build an inline Nix expression returning a derivation (or list/attrset of derivations)
    #[arg(short = 'E', long)]
    expr: Option<String>,

    /// Do not create a `./result` symlink
    #[arg(long)]
    no_link: bool,

    /// Path of the output symlink (defaults to `./result`)
    #[arg(short = 'o', long, default_value = "result")]
    out_link: PathBuf,

    /// Print the realized store output path(s) to stdout
    #[arg(long)]
    print_out_paths: bool,

    /// Print build results as Nix-compatible JSON (`[{ drvPath, outputs }]`)
    #[arg(long)]
    json: bool,

    /// Re-run already-built derivations in `bmCheck` mode to verify reproducibility (`--rebuild` / `--check`)
    #[arg(long, visible_alias = "check")]
    rebuild: bool,

    /// Keep going in case of failed builds (forwards `keepGoing = true` to `nix-daemon`)
    #[arg(short = 'k', long)]
    keep_going: bool,

    /// Show what would be built or fetched without actually building anything
    #[arg(long)]
    dry_run: bool,

    /// Print full build logs to stderr while building (like `nix build -L`)
    #[arg(short = 'L', long)]
    print_build_logs: bool,

    /// Print evaluation & build timing statistics to stderr
    #[arg(long)]
    stats: bool,

    /// Enable persistent L1.5 immutable store bytecode/`readDir` cache (`redb`)
    #[arg(long)]
    cache: bool,

    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Subcommand)]
enum Commands {
    /// Evaluate a Nix expression, file, or flake installable (e.g. `nixpkgs#hello.name`, `.#attr`)
    Eval(Box<EvalCliArgs>),

    /// Build one or more derivations via local or remote `nix-daemon` (e.g. `jix build .#a .#b`, `jix build --dev`, `jix build -f . buildInputs`)
    Build(Box<BuildCliArgs>),

    /// Build and run a Nix application (e.g. `jix run nixpkgs#hello -- --greeting=hi`)
    Run(Box<RunCliArgs>),

    /// Start a shell (or execute `-c <cmd>`) with packages added to `PATH`
    Shell(Box<ShellCliArgs>),

    /// Enter a development shell (supports flakes, `shell.nix`, `default.nix`, and `-p` packages, with ~1 ms `--cache`)
    Develop(Box<DevelopCliArgs>),

    /// Print an eval-able bash dev environment script (drop-in for `direnv` / `nix print-dev-env`)
    PrintDevEnv(Box<PrintDevEnvCliArgs>),

    /// Print a ready-to-use `direnv` library (`use jix` and optional drop-in `use nix` / `use flake`)
    DirenvRc,

    /// Generate shell tab-completion scripts (`bash`, `zsh`, `fish`, `elvish`, `powershell`)
    Completions {
        /// Target shell (`bash`, `zsh`, `fish`, `elvish`, `powershell`)
        shell: clap_complete::Shell,
    },

    /// Hidden dynamic flake attribute completion helper invoked by shell completion hooks
    #[command(name = "__complete-attr", hide = true)]
    CompleteAttr {
        /// Partial installable prefix (e.g. `.#pac`, `nixpkgs#hel`)
        #[arg(default_value = "", allow_hyphen_values = true)]
        prefix: String,
    },

    /// Manage the resident warm `nixpkgs` evaluator server (`jixd`)
    Daemon {
        #[command(subcommand)]
        action: DaemonCommands,
    },

    /// Semantic derivation DAG diff: pinpoint why two derivations produce different hashes
    #[command(visible_alias = "why-changed")]
    DrvDiff(Box<DrvDiffCliArgs>),

    /// Semantic rebuild root-cause analyzer: rank leaf env/flag/source changes by blast radius and uncached impact
    #[command(name = "why-rebuild")]
    WhyRebuild(Box<why_rebuild::WhyRebuildCliArgs>),

    /// Compare package versions and sizes between two closures (`nvd`/`dix`-style; defaults old to `/run/current-system` if one target is given)
    DiffClosures {
        /// First store path / installable / `.nix` / `.drv` (or new target when only one argument is passed)
        target_a: String,

        /// Second store path / installable / `.nix` / `.drv` (if omitted, diffs `/run/current-system` -> `target_a`)
        target_b: Option<String>,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,

        /// Launch the interactive upgrade auditor TUI (sort by size delta, filter, why-depends)
        #[arg(long)]
        tui: bool,

        /// Add a Nix search path entry (`prefix=path` or `path`)
        #[arg(short = 'I')]
        include: Vec<String>,
    },

    /// Rebuild and optionally activate a NixOS or macOS `nix-darwin` system configuration (`switch`, `boot`, `test`, `build`, `dry-build`)
    Rebuild {
        /// Rebuild action (`switch`, `boot`, `test`, `build`, `dry-build`)
        #[arg(value_enum, default_value_t = rebuild::RebuildAction::Build)]
        action: rebuild::RebuildAction,

        /// Flake reference (e.g. `.#voyager`, `/etc/nixos#host`, or `.` to auto-detect hostname)
        #[arg(long, default_value = ".")]
        flake: String,

        /// Deploy remotely to `<user@host>` (diffs & pushes closure via `ssh-ng://`, activates via `ssh`)
        #[arg(long, value_name = "USER@HOST")]
        target_host: Option<String>,

        /// Target macOS `nix-darwin` (`darwinConfigurations.<host>.system`, auto-detected on macOS)
        #[arg(long)]
        darwin: bool,

        /// Print unified pre-flight summary (`cache-status` + `diff-closures`) without building or activating
        #[arg(long)]
        plan: bool,

        /// Show semantic derivation diff against `/run/current-system` before building
        #[arg(long, visible_alias = "why-changed")]
        diff: bool,

        /// Preview local/remote binary cache status before building
        #[arg(long)]
        cache_status: bool,

        /// Build and diff without activating via `switch-to-configuration`
        #[arg(long)]
        no_activate: bool,

        /// Evaluate, diff, and print activation commands without building or modifying the system
        #[arg(long)]
        dry_run: bool,

        /// Use `sudo` when activating (`switch`/`boot`/`test`; defaults to true when not root)
        #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        sudo: Option<bool>,

        /// Do not use `sudo` even when not root
        #[arg(long, conflicts_with = "sudo")]
        no_sudo: bool,

        /// Enable persistent L1.5 bytecode cache
        #[arg(long)]
        cache: bool,

        /// Evaluate through the resident warm `jix daemon` (`jixd`) when applicable
        #[arg(long)]
        daemon: bool,

        /// Do not create a `./result` symlink for `build`
        #[arg(long)]
        no_link: bool,

        /// Path of the output symlink for `build` (defaults to `./result`)
        #[arg(short = 'o', long, default_value = "result")]
        out_link: PathBuf,

        /// Add a Nix search path entry (`prefix=path` or `path`)
        #[arg(short = 'I')]
        include: Vec<String>,
    },

    /// Deploy multiple NixOS / `nix-darwin` hosts in parallel from one shared VM evaluation
    Deploy(Box<DeployCliArgs>),

    /// Colmena-compatible `hive.nix` & flake fleet manager (`eval`, `build`, `apply`, `exec`, `status --tui`)
    Fleet {
        #[command(subcommand)]
        action: Box<FleetCommands>,
    },

    /// Manage Nix user profiles (`list`, `add`, `remove`, `upgrade`, `history`, `diff-closures`, `rollback`, `wipe-history`)
    Profile(Box<profile::ProfileCliArgs>),

    /// Format Nix files using the flake's `formatter.<system>` (falls back to `nixpkgs-fmt` / `nixfmt`)
    #[command(visible_alias = "formatter")]
    Fmt(Box<nix_compat::FmtCliArgs>),

    /// Query information about store paths (`--json`, `--json-format 1|2`, `-r`, `-s`, `-S`, `-h`, `--sigs`)
    #[command(name = "path-info")]
    PathInfo(Box<nix_compat::PathInfoCliArgs>),

    /// Compute and convert cryptographic hashes (`file`, `path`, `convert`, `to-sri`, `to-base32`, `to-base64`, `to-base16`)
    Hash(Box<nix_compat::HashCliArgs>),

    /// Inspect Nix derivations (`show [-r]`)
    Derivation(Box<nix_compat::DerivationCliArgs>),

    /// Copy store paths between Nix stores (`--from`, `--to`, `--no-check-sigs`)
    Copy(Box<nix_compat::CopyCliArgs>),

    /// Generate and convert Nix Ed25519 binary cache signing keys (`generate-secret`, `convert-secret-to-public`)
    Key(Box<nix_compat::KeyCliArgs>),

    /// Create and inspect NAR archives (`pack` / `dump-path`, `ls`, `cat`)
    Nar(Box<nix_compat::NarCliArgs>),

    /// Inspect and validate merged `nix.conf` + `jix.conf` configuration (`show`, `check`)
    Config(Box<nix_compat::ConfigCliArgs>),

    /// Manage the user/system/global flake registry (`list`, `add`, `remove`, `pin`)
    Registry(Box<nix_compat::RegistryCliArgs>),

    /// Browse, diff, and roll back NixOS or Home-Manager generations (`list`, `diff`, `rollback`)
    Generations {
        #[command(subcommand)]
        action: Option<GenerationsCommands>,

        /// Custom Nix profile path (defaults to `/nix/var/nix/profiles/system`)
        #[arg(long, global = true, value_name = "PATH")]
        profile: Option<PathBuf>,

        /// Inspect the user's Home-Manager profile (`~/.local/state/nix/profiles/home-manager`)
        #[arg(long, global = true)]
        home_manager: bool,

        /// Output machine-readable JSON
        #[arg(long, global = true)]
        json: bool,

        /// Launch the interactive generation time-machine TUI (live closure diff, rollback, prune)
        #[arg(long, global = true)]
        tui: bool,

        /// Preview rollback / delete actions in `--tui` without modifying the profile
        #[arg(long, global = true)]
        dry_run: bool,
    },

    /// Locate which local `/nix/store`, custom flake (`jpkgs`), or `nix-index-database` package provides a binary in `<1 ms`
    Which {
        /// Command/binary name to locate (e.g. `rg`, `jq`, `hex`)
        cmd: String,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,

        /// Force rescanning `/nix/store/*/bin/` cache
        #[arg(long)]
        refresh: bool,

        /// Refresh the compiled `nix-index-database` + flake binary index before searching
        #[arg(short = 'u', long)]
        update: bool,
    },

    /// Native comma runner (also installed as `,`): run any binary from `/nix/store`, `nix-index-database`, or your flake
    #[command(name = ",", visible_alias = "comma")]
    Comma {
        /// Fetch & compile `nix-index-database` + configured `comma-flake` packages into `comma-index.redb`
        #[arg(short = 'u', long)]
        update: bool,

        /// Open interactive package chooser and remember the selection for `<cmd>`
        #[arg(short = 'c', long)]
        choose: bool,

        /// Run `<cmd>` from an explicit package attribute (e.g. `-p ripgrep rg`)
        #[arg(short = 'p', long)]
        package: Option<String>,

        /// Run `<cmd>` inside a minimal cleared environment
        #[arg(short = 'e', long = "empty")]
        empty_env: bool,

        /// Skip zero-eval direct `wopEnsurePath` substitution and evaluate from `--flake`
        #[arg(long)]
        pinned: bool,

        /// Disable direct `wopEnsurePath` substitution fast path
        #[arg(long)]
        no_substitute: bool,

        /// Flake reference to track for custom packages & builds (defaults to `jix.conf` `comma-flake`, i.e. `github:jpetrucciani/nix`)
        #[arg(long)]
        flake: Option<String>,

        /// Add a Nix search path entry (`prefix=path` or `path`)
        #[arg(short = 'I')]
        include: Vec<String>,

        /// Command/binary name to run (optional when passing `--update`)
        cmd: Option<String>,

        /// Arguments passed directly through to the command
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },

    /// Preview what will be reused locally, downloaded from binary caches, or built locally
    CacheStatus(Box<CacheStatusCliArgs>),

    /// Evaluate all flake packages/checks in parallel and emit NDJSON (`nix-eval-jobs` compatible)
    EvalJobs(Box<EvalJobsCliArgs>),

    /// Launch an interactive Nix REPL with persistent bindings, `:l`, `:lf`, `:b`, `:diff`
    Repl {
        /// Optional Nix files to load into scope on startup
        files: Vec<String>,

        /// Enable persistent L1.5 bytecode cache
        #[arg(long)]
        cache: bool,
    },

    /// Start the integrated Nix Language Server (`jix lsp`, JSON-RPC 2.0 over stdio)
    Lsp,

    /// Dependency-aware live watch mode: automatically watches files read by evaluation
    Watch(Box<WatchCliArgs>),

    /// Pre-build dependency chain explorer: show why a derivation depends on another
    WhyDepends(Box<WhyDependsCliArgs>),

    /// Pre-build or realized closure size & bloat breakdown (auto-resolves `./result`, flake, or `/run/current-system`)
    #[command(visible_alias = "bloat")]
    Size {
        /// Flake installable, `.nix` file, `./result`, `/run/current-system`, `/nix/store/*.drv`, or `/nix/store/...` path
        target: Option<String>,

        /// Inline Nix expression returning a derivation
        #[arg(short = 'E', long)]
        expr: Option<String>,

        /// Number of largest outputs to display
        #[arg(long, default_value_t = 20)]
        top: usize,

        /// Launch interactive `ncdu`-style closure explorer TUI (falls back to table if non-TTY)
        #[arg(long)]
        tui: bool,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,

        /// Add a Nix search path entry (`prefix=path` or `path`)
        #[arg(short = 'I')]
        include: Vec<String>,
    },

    /// Built-in static & performance linter for Nix files
    Lint(Box<LintCliArgs>),

    /// Parallel binary cache / remote store pusher (`s3://...`, `file:///...`, `cachix://...`, `ssh-ng://...`, `unix:///...`)
    Push {
        /// Target(s): `./result*` symlinks, `/nix/store/...` paths, flake installables, `.nix` files, or attrs with `-f`
        targets: Vec<String>,

        /// Realize and push the entire devShell closure (works identically for `default.nix`, `shell.nix`, and flakes!)
        #[arg(long)]
        dev: bool,

        /// Evaluate a `.nix` file (or directory's `default.nix`) and push positional attribute(s)
        #[arg(short = 'f', long, value_name = "PATH")]
        file: Option<PathBuf>,

        /// Inline Nix expression returning a derivation (or list/attrset of derivations)
        #[arg(short = 'E', long)]
        expr: Option<String>,

        /// Destination URI (`s3://...`, `file:///...`, `cachix://...`, `ssh-ng://...`, `unix:///...`; defaults to `$JIX_PUSH_URI` or `$POG_URI`)
        #[arg(long)]
        to: Option<String>,

        /// Custom S3-compatible endpoint URL (e.g. Cloudflare R2, MinIO)
        #[arg(long, value_name = "URL")]
        endpoint: Option<String>,

        /// AWS S3 region (defaults to URI `?region=`, `AWS_REGION`, `~/.aws/config`, or `us-east-1`)
        #[arg(long, value_name = "REGION")]
        region: Option<String>,

        /// NAR compression algorithm for `s3://`, `file://`, and `cachix://` uploads (`zstd`, `xz`, `none`; overrides URI `?compression=`)
        #[arg(long, value_enum)]
        compression: Option<push::PushCompression>,

        /// Optional Nix Ed25519 signing secret key file for `.narinfo` `Sig:` lines (overrides `$JIX_PUSH_SECRET_KEY_FILE` and URI `?secret-key=`)
        #[arg(long, value_name = "PATH")]
        secret_key_file: Option<PathBuf>,

        /// Live progress reporting mode on stderr (`auto`, `tty`, `plain`, `json` NDJSON, or `none`)
        #[arg(long, value_enum, default_value_t = push::PushProgressMode::Auto)]
        progress: push::PushProgressMode,

        /// Output structured machine-readable JSON (never truncates `--dry-run` path lists)
        #[arg(long)]
        json: bool,

        /// List every store path in `--dry-run` output without truncating after 20 entries
        #[arg(long)]
        no_truncate: bool,

        /// Parallel worker count for existence checks & uploads (default: 4, max: 32)
        #[arg(short = 'j', long)]
        jobs: Option<usize>,

        /// Preview store paths that would be pushed without uploading
        #[arg(long)]
        dry_run: bool,

        /// Push only the root output without transitive dependencies
        #[arg(long)]
        no_deps: bool,

        /// Add a Nix search path entry (`prefix=path` or `path`)
        #[arg(short = 'I')]
        include: Vec<String>,
    },

    /// Inspect build logs for a flake installable, `.nix` file, or `/nix/store/*.drv`
    Log {
        /// Flake installable (`nixpkgs#hello`), `.nix` file, `/nix/store/*.drv`, or store path (optional with `--tui`)
        target: Option<String>,

        /// Show only the last `N` lines of the build log
        #[arg(long, short = 'n')]
        tail: Option<usize>,

        /// Print raw build log verbatim without stripping `@nix` metadata or colorizing
        #[arg(long)]
        raw: bool,

        /// Launch the interactive build-log post-mortem browser & phase/error viewer TUI
        #[arg(long)]
        tui: bool,

        /// Resolve target via the resident warm `jix daemon` (`jixd`)
        #[arg(long)]
        daemon: bool,

        /// Add a Nix search path entry (`prefix=path` or `path`)
        #[arg(short = 'I')]
        include: Vec<String>,
    },

    /// Sub-15ms cached package search across nixpkgs or any flake
    Search {
        /// Search query terms (optional when `--tui` is set)
        query: Vec<String>,

        /// Flake reference to search (defaults to `nixpkgs`)
        #[arg(long, default_value = "nixpkgs")]
        flake: String,

        /// Maximum number of results to return
        #[arg(long, short = 'n', default_value_t = 20)]
        limit: usize,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,

        /// Launch the interactive fuzzy package browser TUI (`r` run, `s` shell, `/` search)
        #[arg(long)]
        tui: bool,

        /// Force rebuilding the cached search index
        #[arg(long)]
        refresh: bool,

        /// Add a Nix search path entry (`prefix=path` or `path`)
        #[arg(short = 'I')]
        include: Vec<String>,
    },

    /// Analyze GC root disk usage and safely prune stale roots/generations
    Gc {
        /// Read-only ranked disk-space analysis (total closure & unique reclaimable bytes per root)
        #[arg(long)]
        analyze: bool,

        /// Launch interactive `ncdu`-style GC root explorer TUI (falls back to table if non-TTY)
        #[arg(long)]
        tui: bool,

        /// Keep only the newest `N` generations per profile (never deletes the active generation)
        #[arg(long, value_name = "N")]
        keep_generations: Option<usize>,

        /// Prune roots and old generations older than duration (e.g. `30d`, `2w`, `24h`)
        #[arg(long, value_name = "DURATION")]
        older_than: Option<String>,

        /// Preview which roots/generations would be pruned and bytes reclaimed without deleting anything
        #[arg(long)]
        dry_run: bool,

        /// Unlink selected GC root symlinks without invoking store garbage collection
        #[arg(long, visible_alias = "unlink-only")]
        no_gc: bool,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Open a package or attribute definition in `$EDITOR` (`meta.position` / `unsafeGetAttrPos`)
    Edit {
        /// Flake installable (e.g. `nixpkgs#hello`, `.#packages.x86_64-linux.default`) or `.nix` file
        target: String,

        /// Print `<file>:<line>` to stdout instead of launching `$EDITOR`
        #[arg(long)]
        print: bool,

        /// Resolve position via the resident warm `jix daemon` (`jixd`)
        #[arg(long)]
        daemon: bool,

        /// Add a Nix search path entry (`prefix=path` or `path`)
        #[arg(short = 'I')]
        include: Vec<String>,
    },

    /// Explore NixOS / nix-darwin / Home Manager options (type, default, current value, declaration)
    Options(Box<OptionsCliArgs>),

    /// Render derivation, runtime closure, or NixOS module import dependency graphs (`tree`, `mermaid`, `dot`, `json`)
    Graph(Box<GraphCliArgs>),

    /// Inspect and manage the Nix store (`roots`, `add`, `delete`, `gc`, `diff-closures`, `dump-path`, `cat`, `ls`, `sign`, `prefetch-file`, `path-from-hash-part`, `optimise`)
    Store {
        #[command(subcommand)]
        action: Box<StoreCommands>,
    },

    /// Inspect, export, or import portable L1.5 bytecode caches (`jix cache info|export|import`)
    Cache {
        #[command(subcommand)]
        action: Box<CacheCommands>,
    },

    /// Inspect, check, lock, update, init, prefetch, or archive Nix flakes (`flakes` & `nix-command` enabled by default)
    Flake {
        #[command(subcommand)]
        action: Box<FlakeCommands>,
    },

    /// Differential test against upstream `nix-instantiate --eval --strict`
    Diff {
        /// Directory or `.nix` file containing test cases
        path: Option<PathBuf>,

        /// Differential-test a single inline expression
        #[arg(short = 'E', long)]
        expr: Option<String>,

        /// Compare JSON output (`--json`)
        #[arg(long)]
        json: bool,
    },

    /// Automatically fix fixed-output derivation (FOD) hash mismatches in `.nix` files
    FixHash(Box<FixHashCliArgs>),

    /// Generate a CycloneDX 1.5 or SPDX 2.3 SBOM from a closure (auto-resolves `./result`, flake, or `/run/current-system`)
    Sbom(Box<SbomCliArgs>),

    /// Scan a Nix closure for known CVEs via OSV.dev (auto-resolves `./result`, flake, or `/run/current-system`)
    Audit(Box<AuditCliArgs>),

    /// Parallel binary cache puller (`https://`, `s3://`, `file:///`, `cachix://`) with Ed25519 verification
    Pull(Box<pull::PullArgs>),

    /// Built-in parallel Nix unit-test runner with structural diffs, `expectedError`, `--watch`, `--json`, and `--junit`
    Test(Box<TestCliArgs>),

    /// Built-in Nix/flake evaluator benchmarker with `--compare-nix`, `--base <git-ref>`, `--profile-diff`, and CI regression gates
    Bench(Box<BenchCliArgs>),

    /// Instant offline documentation reader for `builtins.*`, `builtins.jix.*`, and `nixpkgs/lib` (RFC 145)
    Doc(Box<DocCliArgs>),

    /// One-command environment, `nix-daemon`, L1.5 cache, `jixd`, `flake.lock`, substituter, and `direnv` health check
    Doctor {
        /// Output machine-readable JSON report
        #[arg(long)]
        json: bool,
    },

    /// Dump compiled register bytecode for an expression
    DumpBc {
        /// Inline Nix expression to compile and disassemble
        #[arg(short = 'E', long)]
        expr: String,
    },
}

#[derive(Subcommand)]
enum DaemonCommands {
    /// Start the resident warm `jixd` eval server
    Start {
        /// Stay in the foreground instead of daemonizing
        #[arg(long)]
        foreground: bool,

        /// Pre-warm `NIX_PATH`'s `nixpkgs` on startup
        #[arg(long)]
        prewarm: bool,

        /// Pre-warm a specific flake or installable on startup (e.g. `.` or `~/cfg#nixosConfigurations.voyager.options`)
        #[arg(long = "prewarm-flake")]
        prewarm_flake: Option<String>,

        /// Automatically recycle the VM arena when RSS exceeds this MiB cap (0 disables)
        #[arg(long, default_value_t = 2048)]
        max_rss_mb: u64,

        /// Automatically exit after this many idle seconds with no requests (0 disables)
        #[arg(long, default_value_t = 0)]
        idle_timeout: u64,

        /// Optional Prometheus `/metrics` & JSON `/stats` HTTP listen address (e.g. `127.0.0.1:9191`)
        #[arg(long = "metrics-listen")]
        metrics_listen: Option<String>,

        /// Custom Unix socket path
        #[arg(long)]
        socket: Option<PathBuf>,
    },

    /// Stop a running `jixd` server
    Stop {
        /// Custom Unix socket path
        #[arg(long)]
        socket: Option<PathBuf>,
    },

    /// Check status and warm cache statistics of `jixd`
    Status {
        /// Custom Unix socket path
        #[arg(long)]
        socket: Option<PathBuf>,
    },
}

#[derive(Subcommand, Debug)]
enum WatchCommands {
    /// Watch & re-evaluate a Nix expression, file, or flake installable on every save
    Eval {
        target: Option<String>,
        #[arg(short = 'E', long)]
        expr: Option<String>,
        #[arg(long)]
        strict: bool,
        #[arg(long)]
        json: bool,
        #[arg(long)]
        raw: bool,
    },
    /// Watch & rebuild a derivation on every save
    Build {
        target: Option<String>,
        #[arg(short = 'E', long)]
        expr: Option<String>,
        #[arg(long)]
        no_link: bool,
        #[arg(short = 'o', long, default_value = "result")]
        out_link: PathBuf,
    },
    /// Watch & re-run `jix flake check` on every save
    Check {
        #[arg(default_value = ".")]
        flake_ref: String,
        #[arg(long)]
        no_build: bool,
        #[arg(short = 'j', long)]
        jobs: Option<usize>,
    },
}

#[derive(Subcommand)]
enum GenerationsCommands {
    /// List profile generations with timestamp, NixOS/HM label, current marker, and store path
    List,

    /// Compare two generations using native closure diff (`<genA> <genB>`, supports `current` & `prev`)
    Diff {
        /// Older generation number (or `prev` / `current`)
        gen_a: String,
        /// Newer generation number (or `current` / `prev`)
        gen_b: String,
    },

    /// Switch back to the previous (or specified) generation
    Rollback {
        /// Target generation number (defaults to the generation before current)
        generation: Option<u64>,

        /// Preview closure diff and rollback commands without modifying the system
        #[arg(long)]
        dry_run: bool,

        /// Do not prefix system rollback commands with `sudo`
        #[arg(long)]
        no_sudo: bool,
    },
}

#[derive(Subcommand)]
enum StoreCommands {
    /// List GC roots (`/nix/var/nix/gcroots/auto/`, `.direnv/jix-gcroots/`, profiles) ranked by reclaimable size
    Roots {
        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Add a file or directory to `/nix/store` (`--mode nar|flat`, `--name`)
    #[command(visible_alias = "add-path")]
    Add {
        /// Local file or directory to add
        path: PathBuf,

        /// Hashing mode (`nar` or `flat`)
        #[arg(long, default_value = "nar")]
        mode: String,

        /// Override store path name (defaults to basename)
        #[arg(long)]
        name: Option<String>,
    },

    /// Add a single file to `/nix/store` (flat-hashed; alias for `store add --mode flat`)
    #[command(name = "add-file")]
    AddFile {
        /// Local file to add
        path: PathBuf,

        /// Override store path name
        #[arg(long)]
        name: Option<String>,
    },

    /// Delete specific store paths from `/nix/store`
    Delete {
        /// Store paths to delete
        #[arg(required = true)]
        paths: Vec<String>,

        /// Ignore live GC roots (requires trusted user)
        #[arg(long)]
        ignore_liveness: bool,
    },

    /// Run store garbage collection (alias for `jix gc`)
    Gc {
        /// Preview what would be deleted without modifying the store
        #[arg(long)]
        dry_run: bool,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Show package & version differences between two store closures (alias for `jix diff-closures`)
    #[command(name = "diff-closures")]
    DiffClosures {
        /// Baseline store path, symlink, or installable
        from: String,

        /// Target store path, symlink, or installable
        to: String,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Serialise a store path to stdout in NAR format
    #[command(name = "dump-path")]
    DumpPath {
        /// Store path to dump
        path: PathBuf,
    },

    /// Print the contents of a file inside `/nix/store`
    Cat {
        /// Path inside `/nix/store`
        path: PathBuf,
    },

    /// List entries inside a `/nix/store` path
    Ls {
        /// Store path to inspect
        path: PathBuf,

        /// List subdirectories recursively
        #[arg(short = 'R', long)]
        recursive: bool,

        /// Long listing format
        #[arg(short = 'l', long)]
        long: bool,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Sign store paths using a local Ed25519 secret key
    Sign {
        /// Path to Nix secret signing key file
        #[arg(short = 'k', long = "key-file")]
        key_file: PathBuf,

        /// Sign full runtime dependency closure recursively
        #[arg(short = 'r', long)]
        recursive: bool,

        /// Store paths to sign
        #[arg(required = true)]
        paths: Vec<String>,
    },

    /// Verify NAR content integrity and Ed25519 signatures on store paths
    Verify {
        /// Verify full runtime dependency closure recursively
        #[arg(short = 'r', long)]
        recursive: bool,

        /// Minimum number of valid trusted signatures required (0 = locally built or >=1 valid sig)
        #[arg(short = 'n', long = "sigs-needed", default_value_t = 0)]
        sigs_needed: usize,

        /// Additional trusted Ed25519 public keys (`<name>:<base64>`)
        #[arg(long = "trusted-public-keys")]
        trusted_public_keys: Vec<String>,

        /// Skip on-disk NAR hash verification (check signatures/trust only)
        #[arg(long = "no-contents")]
        no_contents: bool,

        /// Skip Ed25519 signature/trust verification (check on-disk NAR hashes only)
        #[arg(long = "no-trust")]
        no_trust: bool,

        /// Store paths to verify
        #[arg(required = true)]
        paths: Vec<String>,
    },

    /// Download a remote file into `/nix/store` and print its hash + store path
    #[command(name = "prefetch-file")]
    PrefetchFile {
        /// Remote `http(s)://` URL to download
        url: String,

        /// Override store path name
        #[arg(long)]
        name: Option<String>,

        /// Expected SHA-256 hash (SRI, nix32, or hex)
        #[arg(long = "expected-hash")]
        expected_hash: Option<String>,

        /// Unpack downloaded archive into a directory store path
        #[arg(long)]
        unpack: bool,

        /// Output machine-readable JSON (`{ hash, storePath }`)
        #[arg(long)]
        json: bool,
    },

    /// Look up a full `/nix/store/<hash>-<name>` path from its 32-char hash part
    #[command(name = "path-from-hash-part")]
    PathFromHashPart {
        /// 32-character nixbase32 store hash prefix
        hash_part: String,
    },

    /// Deduplicate identical files in `/nix/store` via hard links
    Optimise,
}

#[derive(Subcommand)]
enum CacheCommands {
    /// Show L1.5 bytecode/readDir, L2, and `flake-sources` cache statistics
    Info {
        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Export immutable `/nix/store/` L1.5 bytecode & `readDir` cache entries to a portable bundle (`.gz` auto-compressed)
    Export {
        /// Output bundle file path (e.g. `nixpkgs-l15.jixl15.gz`)
        output: PathBuf,

        /// Optional substring filter to export only matching store roots (e.g. nixpkgs store hash)
        #[arg(long)]
        filter: Option<String>,

        /// Auto-detect store root filter from a flake's `flake.lock` (defaults to `--input nixpkgs`)
        #[arg(long)]
        flake: Option<String>,

        /// Flake input name to export when `--flake` is used (or implies `--flake .`, e.g. `--input nixpkgs`)
        #[arg(long)]
        input: Option<String>,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Import a portable L1.5 bytecode bundle from a local file or `http(s)://` URL into `eval.redb`
    Import {
        /// Local bundle path or `https://...` URL (raw, `.gz`, or `.zst`)
        source: String,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Prune dead `/nix/store/` roots, stale IR codec blobs, and oldest LRU roots, then compact `eval.redb`
    #[command(visible_alias = "prune")]
    Gc {
        /// Preview dead roots, stale codecs, and LRU evictions without modifying the cache
        #[arg(long)]
        dry_run: bool,

        /// Maximum L1.5 cache size in MiB before LRU-evicting oldest store roots (0 = no size cap; default 512 MiB)
        #[arg(long)]
        max_size_mb: Option<u64>,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum FlakeCommands {
    /// Show outputs provided by a flake (defaults to `.`)
    Show {
        /// Flake reference (e.g. `.`, `nixpkgs`, `/path/to/flake`)
        #[arg(default_value = ".")]
        flake_ref: String,

        /// Show outputs for all systems (not just the current system)
        #[arg(long)]
        all_systems: bool,

        /// Also show `legacyPackages` outputs
        #[arg(long)]
        legacy: bool,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Show metadata and resolved inputs for a flake (defaults to `.`)
    #[command(visible_alias = "info")]
    Metadata {
        /// Flake reference (e.g. `.`, `nixpkgs`, `/path/to/flake`)
        #[arg(default_value = ".")]
        flake_ref: String,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Create a flake in the current directory from a template (`-t <flake>#<template>`)
    Init {
        /// Template flake installable (defaults to `templates#default`)
        #[arg(short = 't', long, default_value = "templates#default")]
        template: String,
    },

    /// Create a flake in a new directory from a template (`-t <flake>#<template> <dir>`)
    New {
        /// Destination directory to create
        dest: PathBuf,

        /// Template flake installable (defaults to `templates#default`)
        #[arg(short = 't', long, default_value = "templates#default")]
        template: String,
    },

    /// Download the source tree denoted by a flake reference into `/nix/store`
    Prefetch {
        /// Flake reference to prefetch
        #[arg(default_value = ".")]
        flake_ref: String,

        /// Output machine-readable JSON (`{ hash, storePath, ... }`)
        #[arg(long)]
        json: bool,
    },

    /// Prefetch all locked inputs of a flake
    #[command(name = "prefetch-inputs")]
    PrefetchInputs {
        /// Flake reference (defaults to `.`)
        #[arg(default_value = ".")]
        flake_ref: String,
    },

    /// Clone a flake repository into a local destination directory
    Clone {
        /// Flake reference to clone
        flake_ref: String,

        /// Destination directory
        #[arg(short = 'f', long)]
        dest: PathBuf,
    },

    /// Evaluate and validate flake outputs & `checks.<system>.*` in parallel across CPU cores (defaults to `.`)
    Check {
        /// Flake reference (e.g. `.`, `/path/to/flake`)
        #[arg(default_value = ".")]
        flake_ref: String,

        /// Only evaluate outputs & checks without building derivations
        #[arg(long)]
        no_build: bool,

        /// Check outputs for all systems in the flake (not only the current system)
        #[arg(long)]
        all_systems: bool,

        /// Continue checking remaining outputs after a failure
        #[arg(short = 'k', long, default_value_t = true)]
        keep_going: bool,

        /// Output structured machine-readable JSON
        #[arg(long)]
        json: bool,

        /// Only check `checks.<system>.*` (shortcut for `--only checks`)
        #[arg(long)]
        checks_only: bool,

        /// Restrict checks to specific flake output sections (comma-separated: `checks,packages,devshells,apps,formatter,overlays,modules,templates,nixos`)
        #[arg(long, value_delimiter = ',')]
        only: Option<Vec<String>>,

        /// Parallel worker count (defaults to CPU cores)
        #[arg(short = 'j', long)]
        jobs: Option<usize>,
    },

    /// Archive a flake and all its locked inputs to the local store or a binary cache (`s3://`, `file://`, `cachix://`, `ssh-ng://`)
    Archive {
        /// Flake reference (defaults to `.`)
        #[arg(default_value = ".")]
        flake_ref: String,

        /// Optional destination URI (`s3://...`, `file:///...`, `cachix://...`, `ssh-ng://...`)
        #[arg(long)]
        to: Option<String>,

        /// Custom S3-compatible endpoint URL (e.g. Cloudflare R2, MinIO)
        #[arg(long, value_name = "URL")]
        endpoint: Option<String>,

        /// AWS S3 region
        #[arg(long, value_name = "REGION")]
        region: Option<String>,

        /// NAR compression algorithm (`zstd`, `xz`, `none`)
        #[arg(long, value_enum)]
        compression: Option<push::PushCompression>,

        /// Optional Nix Ed25519 signing secret key file (overrides `$JIX_PUSH_SECRET_KEY_FILE` and URI `?secret-key=`)
        #[arg(long, value_name = "PATH")]
        secret_key_file: Option<PathBuf>,

        /// Preview paths that would be archived without uploading
        #[arg(long)]
        dry_run: bool,

        /// Output upstream-compatible JSON (`{ "path": "...", "inputs": { ... } }`)
        #[arg(long)]
        json: bool,

        /// Live progress reporting mode on stderr (`auto`, `tty`, `plain`, `json`, `none`)
        #[arg(long, value_enum, default_value_t = push::PushProgressMode::Auto)]
        progress: push::PushProgressMode,

        /// Parallel worker count for existence checks & uploads (default: 4, max: 32)
        #[arg(short = 'j', long)]
        jobs: Option<usize>,
    },

    /// Lock any unlocked inputs in `flake.nix` natively in parallel without bumping already-locked inputs
    Lock {
        /// Flake directory (defaults to `.`)
        #[arg(long, default_value = ".")]
        dir: PathBuf,

        /// Preview newly locked inputs without writing `flake.lock`
        #[arg(long)]
        dry_run: bool,

        /// Force native resolution only (error instead of falling back to `nix flake lock`)
        #[arg(long)]
        native: bool,
    },

    /// Update `flake.lock` natively in parallel and optionally run semantic `--why-changed` diff
    Update {
        /// Specific flake input(s) to update (updates all if omitted)
        inputs: Vec<String>,

        /// Flake directory (defaults to `.`)
        #[arg(long, default_value = ".")]
        dir: PathBuf,

        /// Preview input changes without writing `flake.lock`
        #[arg(long)]
        dry_run: bool,

        /// Launch interactive TUI checklist to pick which outdated inputs to bump
        #[arg(short = 'i', long)]
        interactive: bool,

        /// Force native resolution only (error instead of falling back to `nix flake update`)
        #[arg(long)]
        native: bool,

        /// Run semantic derivation diff before & after update to preview rebuilds
        #[arg(long)]
        why_changed: bool,

        /// Target attribute to diff for `--why-changed` (defaults to `packages.<sys>.default`)
        #[arg(long)]
        target_attr: Option<String>,
    },

    /// Compare flake outputs between two git refs or flake refs (PR impact analyzer)
    Diff {
        /// Base git ref (e.g. `main`, `HEAD~1`) or flake ref (`path:/tmp/old`)
        base: String,

        /// Target git ref or flake ref (defaults to current working tree `.`)
        target: Option<String>,

        /// System to inspect (defaults to current system)
        #[arg(long)]
        system: Option<String>,

        /// Comma-separated sections (`packages,checks,devShells,nixosConfigurations,darwinConfigurations`)
        #[arg(long)]
        only: Option<String>,

        /// Run semantic `why-changed` diff on changed derivations
        #[arg(long = "why", visible_alias = "why-changed")]
        why: bool,

        /// Maximum number of changed derivations to run `--why` on (default: 5)
        #[arg(long, default_value_t = 5)]
        max_why: usize,

        /// Filter added/changed outputs to only those NOT already in `/nix/store` or configured binary caches
        #[arg(long)]
        uncached: bool,

        /// Build all added/changed outputs (or only uncached ones when combined with `--uncached`)
        #[arg(long)]
        build: bool,

        /// Additional binary cache substituter URL(s) to probe when `--uncached` is set
        #[arg(long = "substituter")]
        substituters: Vec<String>,

        /// Output machine-readable JSON (ideal for selective CI sharding)
        #[arg(long)]
        json: bool,
    },

    /// Inspect `flake.lock` inputs, detect duplicate revisions, suggest `.follows` fixes, or launch `--tui`
    Inputs {
        /// Flake directory (defaults to `.`)
        #[arg(default_value = ".")]
        dir: PathBuf,

        /// Launch interactive flake input explorer TUI (`d` dups, `s` sort, `f` follows fixes, `u` update)
        #[arg(long)]
        tui: bool,

        /// Show only duplicated inputs
        #[arg(long)]
        duplicates: bool,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args, Debug)]
struct EvalCliArgs {
    /// Flake installable (`nixpkgs#hello.name`, `.#attr`) or path to a `.nix` file
    target: Option<String>,

    /// Evaluate an inline Nix expression
    #[arg(short = 'E', long)]
    expr: Option<String>,

    /// Apply a Nix function expression to the evaluated result (e.g. `--apply builtins.attrNames`)
    #[arg(long, value_name = "EXPR")]
    apply: Option<String>,

    /// Recursively force lists and attribute sets
    #[arg(long)]
    strict: bool,

    /// Print output as JSON (implies `--strict`)
    #[arg(long)]
    json: bool,

    /// Print raw string output without quotes
    #[arg(long)]
    raw: bool,

    /// Write evaluated string or nested attrset of strings directly to a directory/file
    #[arg(long = "write-to", value_name = "PATH")]
    write_to: Option<PathBuf>,

    /// Print evaluation timing and heap statistics to stderr
    #[arg(long)]
    stats: bool,

    /// Print top slowest files, functions, and derivations profile report to stderr
    #[arg(long)]
    profile: bool,

    /// Open the interactive in-terminal profile flame explorer after evaluation (implies `--profile`)
    #[arg(long)]
    tui: bool,

    /// Export flamegraph profile (`.folded` collapsed stacks or `.json` Speedscope format)
    #[arg(long, value_name = "PATH")]
    flamegraph: Option<PathBuf>,

    /// Enable persistent lock-free L2 eval cache + L1.5 immutable store bytecode cache
    #[arg(long)]
    cache: bool,

    /// Evaluate through the resident warm `jix daemon` (`jixd`, auto-spawns if needed)
    #[arg(long)]
    daemon: bool,

    /// Drop into an interactive debugger (`jix-dbg> `) on evaluation errors
    #[arg(long)]
    debugger: bool,

    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct RunCliArgs {
    /// Flake installable (`nixpkgs#hello`, `.#default`) or `.nix` file
    #[arg(default_value = ".")]
    target: String,

    /// Enable persistent L1.5 cache
    #[arg(long)]
    cache: bool,

    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,

    /// Arguments passed through to the program
    #[arg(last = true)]
    args: Vec<String>,
}

#[derive(Args, Debug)]
struct ShellCliArgs {
    /// Flake installables (e.g. `nixpkgs#hello nixpkgs#jq`)
    targets: Vec<String>,

    /// Command to run inside the shell environment
    #[arg(short = 'c', long, num_args = 1.., allow_hyphen_values = true)]
    command: Option<Vec<String>>,

    /// Enable persistent L1.5 cache
    #[arg(long)]
    cache: bool,

    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct DevelopCliArgs {
    /// Flake installable (`.#dev`) or `.nix` file (auto-detects `shell.nix` / `flake.nix` / `default.nix`)
    target: Option<String>,

    /// Ad-hoc nixpkgs package(s) to include (drop-in for `nix-shell -p ...`)
    #[arg(short = 'p', long = "packages", num_args = 1.., action = clap::ArgAction::Append)]
    packages: Vec<String>,

    /// Command to run inside the devShell
    #[arg(short = 'c', long, num_args = 1.., allow_hyphen_values = true)]
    command: Option<Vec<String>>,

    /// Clear existing environment variables before entering the devShell (like `nix develop -i`)
    #[arg(short = 'i', long = "ignore-environment")]
    ignore_environment: bool,

    /// Keep specific environment variable(s) when using `--ignore-environment`
    #[arg(short = 'k', long = "keep", action = clap::ArgAction::Append)]
    keep: Vec<String>,

    /// Unset specific environment variable(s) inside the devShell
    #[arg(short = 'u', long = "unset", action = clap::ArgAction::Append)]
    unset: Vec<String>,

    /// Enable lock-free L2 dev-env cache (~1-2 ms shell entry!)
    #[arg(long)]
    cache: bool,

    /// Evaluate cache misses through the resident warm `jix daemon` (`jixd`)
    #[arg(long)]
    daemon: bool,

    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct PrintDevEnvCliArgs {
    /// Flake installable or `.nix` file (auto-detects `shell.nix` / `flake.nix` / `default.nix`)
    target: Option<String>,

    /// Ad-hoc nixpkgs package(s) to include (drop-in for `use nix -p ...`)
    #[arg(short = 'p', long = "packages", num_args = 1.., action = clap::ArgAction::Append)]
    packages: Vec<String>,

    /// Emit upstream-compatible `nix print-dev-env --json` structured output
    #[arg(long)]
    json: bool,

    /// Enable lock-free L2 dev-env cache (~1-2 ms on cache hit!)
    #[arg(long)]
    cache: bool,

    /// Evaluate cache misses through the resident warm `jix daemon` (`jixd`)
    #[arg(long)]
    daemon: bool,

    /// Print cache/eval timing to stderr
    #[arg(long)]
    stats: bool,

    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct DrvDiffCliArgs {
    /// First flake installable, `.nix` file, or `/nix/store/*.drv`
    target_a: Option<String>,

    /// Second flake installable, `.nix` file, or `/nix/store/*.drv`
    target_b: Option<String>,

    /// First inline Nix expression
    #[arg(long)]
    expr_a: Option<String>,

    /// Second inline Nix expression
    #[arg(long)]
    expr_b: Option<String>,

    /// Maximum recursive DAG diff depth
    #[arg(long, default_value_t = 8)]
    max_depth: usize,

    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct DeployCliArgs {
    /// Host names to deploy from `nixosConfigurations` / `darwinConfigurations` (all if omitted)
    hosts: Vec<String>,

    /// Flake reference containing host configurations (defaults to `.`)
    #[arg(long, default_value = ".")]
    flake: String,

    /// Activation action on each remote host (`switch`, `boot`, `test`, `build`, `dry-build`)
    #[arg(long, value_enum, default_value_t = rebuild::RebuildAction::Switch)]
    action: rebuild::RebuildAction,

    /// Map flake host name to SSH target (`--host-map web1=admin@10.0.0.10[:2222]`, repeatable)
    #[arg(long = "host-map", value_name = "NAME=USER@HOST", action = clap::ArgAction::Append)]
    host_maps: Vec<String>,

    /// Evaluate fleet, show remote closure diff matrix, and preview commands without deploying
    #[arg(long)]
    dry_run: bool,

    /// Automatically roll back to each host's previous `/run/current-system` if activation or `--health-cmd` fails
    #[arg(long)]
    rollback_on_fail: bool,

    /// Optional remote health-check command run via SSH after activation (triggers rollback on failure)
    #[arg(long, value_name = "CMD")]
    health_cmd: Option<String>,

    /// Target macOS `nix-darwin` configurations (`darwinConfigurations.<host>.system`)
    #[arg(long)]
    darwin: bool,

    /// Use `sudo` on remote hosts (defaults to true for non-root SSH users)
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    sudo: Option<bool>,

    /// Do not use `sudo` on remote hosts
    #[arg(long, conflicts_with = "sudo")]
    no_sudo: bool,

    /// Enable persistent L1.5 bytecode cache
    #[arg(long)]
    cache: bool,

    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug, Clone)]
struct FleetCommonCliArgs {
    /// Colmena-compatible `hive.nix` file (auto-detects `./hive.nix` if present)
    #[arg(short = 'f', long)]
    file: Option<PathBuf>,

    /// Flake reference containing `nixosConfigurations` / `darwinConfigurations`
    #[arg(long)]
    flake: Option<String>,

    /// Target host subset: names, globs, tags, or negations (e.g. `--on avalon,estero`, `--on @home,!canary`)
    #[arg(long)]
    on: Option<String>,

    /// Override SSH target for a host (`--host-map avalon=jacobi@100.125.216.33`, repeatable)
    #[arg(long = "host-map", value_name = "NAME=USER@HOST", action = clap::ArgAction::Append)]
    host_maps: Vec<String>,

    /// Allow impure builtins when evaluating a flake fleet
    #[arg(long)]
    impure: bool,

    /// Do not forward locally configured binary caches & trusted public keys to remote `buildOnTarget` hosts
    #[arg(long = "no-forward-caches")]
    no_forward_caches: bool,

    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

impl FleetCommonCliArgs {
    fn into_fleet_args(self) -> fleet::FleetCommonArgs {
        fleet::FleetCommonArgs {
            file: self.file,
            flake: self.flake,
            on: self.on,
            host_maps: self.host_maps,
            include: self.include,
            impure: self.impure,
            no_forward_caches: self.no_forward_caches,
        }
    }
}

#[derive(Subcommand, Debug)]
enum FleetCommands {
    /// Evaluate selected fleet nodes and show targets, build mode, tags, and `.drv` paths
    Eval {
        #[command(flatten)]
        common: FleetCommonCliArgs,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },

    /// Build selected fleet nodes (honors `deployment.buildOnTarget` via native `ssh-ng://`)
    Build {
        #[command(flatten)]
        common: FleetCommonCliArgs,

        /// Preview planned builds without running them
        #[arg(long)]
        dry_run: bool,

        /// Force local builds even when `deployment.buildOnTarget = true`
        #[arg(long, conflicts_with = "build_on_target")]
        local_build: bool,

        /// Force remote builds on target hosts via `ssh-ng://`
        #[arg(long, conflicts_with = "local_build")]
        build_on_target: bool,
    },

    /// Terraform-style fleet apply: show `diff-closures` plan, prompt `[y/N/d]` (or `-y`), build, and activate
    Apply {
        #[command(flatten)]
        common: FleetCommonCliArgs,

        /// Activation action (`switch`, `boot`, `test`, `build`, `dry-build`)
        #[arg(long, value_enum, default_value_t = rebuild::RebuildAction::Switch)]
        action: rebuild::RebuildAction,

        /// Skip interactive confirmation prompt (Terraform `-auto-approve` style)
        #[arg(short = 'y', long = "auto-approve", visible_alias = "yes")]
        auto_approve: bool,

        /// Show the `diff-closures` plan and exit without modifying any host
        #[arg(long)]
        dry_run: bool,

        /// Immediately display full per-package `nvd`-style diffs for every host
        #[arg(long)]
        show_diff: bool,

        /// Force local builds + parallel closure push
        #[arg(long, conflicts_with = "build_on_target")]
        local_build: bool,

        /// Force remote builds on target hosts via `ssh-ng://`
        #[arg(long, conflicts_with = "local_build")]
        build_on_target: bool,

        /// Optional remote health-check command run via SSH after activation
        #[arg(long, value_name = "CMD")]
        health_cmd: Option<String>,

        /// Roll back to previous `/run/current-system` if activation or `--health-cmd` fails
        #[arg(long)]
        rollback_on_fail: bool,

        /// Use `sudo` on remote hosts
        #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
        sudo: Option<bool>,

        /// Do not use `sudo` on remote hosts
        #[arg(long, conflicts_with = "sudo")]
        no_sudo: bool,
    },

    /// Run an ad-hoc command in parallel across selected fleet hosts via SSH (fast metadata-only eval)
    Exec {
        #[command(flatten)]
        common: FleetCommonCliArgs,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,

        /// Command and arguments to execute on each host (pass after `--`)
        #[arg(last = true, required = true)]
        command: Vec<String>,
    },

    /// Live fleet drift, reboot-needed, uptime & closure-diff dashboard (table, `--json`, or `--tui`)
    Status {
        #[command(flatten)]
        common: FleetCommonCliArgs,

        /// Launch interactive fleet status & drift TUI dashboard
        #[arg(long)]
        tui: bool,

        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args, Debug)]
struct OptionsCliArgs {
    /// Fuzzy or dotted option query (e.g. `services.caddy`, `programs.git`, `boot.loader`)
    query: Option<String>,

    /// Flake configuration target (auto-detects `.#nixosConfigurations.<host>` or `.#darwinConfigurations.<host>` if omitted)
    #[arg(short = 'F', long)]
    flake: Option<String>,

    /// Print only the evaluated current value of the top matching option
    #[arg(long)]
    value_only: bool,

    /// Open the top matching option's declaration in `$EDITOR`
    #[arg(long)]
    edit: bool,

    /// Launch the interactive fuzzy-search option explorer TUI
    #[arg(long)]
    tui: bool,

    /// Evaluate via the resident `jixd` daemon for instant repeat option queries
    #[arg(long)]
    daemon: bool,

    /// Maximum number of matching options to display
    #[arg(long, default_value_t = 25)]
    limit: usize,

    /// Output machine-readable JSON
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct GraphCliArgs {
    /// Flake installable, `.drv` path, store path, or NixOS config (defaults to `.#default`)
    target: Option<String>,

    /// Graph NixOS/Darwin/Home-Manager module declarations instead of derivation dependencies
    #[arg(long)]
    modules: bool,

    /// Walk runtime store references (via `nix-daemon`) instead of build-time `.drv` inputs
    #[arg(long)]
    runtime: bool,

    /// Output format: `tree` (default), `mermaid`, `dot`, or `json`
    #[arg(long, default_value = "tree")]
    format: String,

    /// Maximum traversal depth (default: 3)
    #[arg(long, default_value_t = 3)]
    depth: usize,

    /// Filter graph to paths leading to nodes matching this substring
    #[arg(long)]
    focus: Option<String>,

    /// Output machine-readable JSON (shorthand for `--format json`)
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct CacheStatusCliArgs {
    /// Flake installable (`nixpkgs#hello`, `.#default`) or `.nix` file
    target: Option<String>,
    /// Inline Nix expression returning a derivation
    #[arg(short = 'E', long)]
    expr: Option<String>,
    /// Additional substituter URL(s) to query
    #[arg(long = "substituter")]
    substituters: Vec<String>,
    /// Output machine-readable JSON
    #[arg(long)]
    json: bool,
    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct EvalJobsCliArgs {
    /// Flake reference or installable (e.g. `.`, `.#packages.x86_64-linux`)
    #[arg(default_value = ".")]
    target: String,
    /// Parallel worker count (defaults to CPU cores)
    #[arg(short = 'j', long)]
    jobs: Option<usize>,
}

#[derive(Args, Debug)]
struct WatchCliArgs {
    #[command(subcommand)]
    mode: WatchCommands,
    /// Polling interval in milliseconds
    #[arg(long, default_value_t = 250, global = true)]
    interval_ms: u64,
    /// Route watch evaluations through the resident warm `jix daemon` (`jixd`)
    #[arg(long, global = true)]
    daemon: bool,
    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I', global = true)]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct WhyDependsCliArgs {
    /// Flake installable / `.nix` file / `.drv` (or dependency needle when `--expr` is used)
    first: String,
    /// Substring/name of dependency to trace (e.g. `glibc`, `llvm`, `openssl`)
    second: Option<String>,
    /// Inline Nix expression returning a derivation
    #[arg(short = 'E', long)]
    expr: Option<String>,
    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct LintCliArgs {
    /// Files or directories to lint (defaults to `.`)
    paths: Vec<PathBuf>,
    /// Output findings as JSON
    #[arg(long)]
    json: bool,
    /// Exit with non-zero status on any warning
    #[arg(long)]
    deny_warnings: bool,
}

#[derive(Args, Debug)]
struct FixHashCliArgs {
    /// Flake installable (`.\#myPkg`) or `.nix` file (defaults to `.\#default` / `default.nix`)
    target: Option<String>,
    /// Evaluate a specific Nix file (like `nix-build -f`)
    #[arg(short = 'f', long)]
    file: Option<PathBuf>,
    /// Inline Nix expression returning a derivation
    #[arg(short = 'E', long)]
    expr: Option<String>,
    /// Explicit `.nix` file to patch instead of auto-detecting via `meta.position` / `TracedVfs`
    #[arg(long = "path")]
    patch_path: Option<PathBuf>,
    /// Preview the hash patch without modifying any files
    #[arg(long)]
    dry_run: bool,
    /// Maximum build-and-patch rounds for chained FODs (e.g. `src.hash` + `cargoHash`)
    #[arg(long, default_value_t = 5)]
    max_rounds: usize,
    /// Output machine-readable JSON
    #[arg(long)]
    json: bool,
    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct SbomCliArgs {
    /// Flake installable, `.nix` file, `./result`, `/run/current-system`, `/nix/store/*.drv`, or `/nix/store/...`
    target: Option<String>,
    /// Inline Nix expression returning a derivation
    #[arg(short = 'E', long)]
    expr: Option<String>,
    /// Output format: `cyclonedx`, `spdx`, or `table` (defaults to `table` on TTY, `cyclonedx` when piped or `-o`)
    #[arg(long)]
    format: Option<String>,
    /// Write SBOM directly to a file instead of stdout
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,
    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct AuditCliArgs {
    /// Flake installable, `.nix` file, `./result`, `/run/current-system`, `/nix/store/*.drv`, or `/nix/store/...`
    target: Option<String>,
    /// Inline Nix expression returning a derivation
    #[arg(short = 'E', long)]
    expr: Option<String>,
    /// Exit non-zero if any vulnerability meets or exceeds this severity (`low`, `medium`, `high`, `critical`)
    #[arg(long)]
    fail_on: Option<String>,
    /// Output machine-readable JSON
    #[arg(long)]
    json: bool,
    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct TestCliArgs {
    /// Test file(s), directories, or flake installables (auto-discovers `tests.nix`, `*_test.nix`, `*.test.nix` if omitted)
    targets: Vec<String>,
    /// Inline Nix test suite expression (e.g. `{ testAdd = { expr = 1 + 1; expected = 2; }; }`)
    #[arg(short = 'E', long)]
    expr: Option<String>,
    /// Regex filter matched against test case names
    #[arg(short = 'k', long)]
    filter: Option<String>,
    /// Parallel worker threads (defaults to CPU count)
    #[arg(short = 'j', long)]
    jobs: Option<usize>,
    /// Stop reporting after the first failing suite
    #[arg(long)]
    fail_fast: bool,
    /// Re-run tests automatically when Nix files change
    #[arg(short = 'w', long)]
    watch: bool,
    /// Output machine-readable JSON test report
    #[arg(long)]
    json: bool,
    /// Write JUnit XML report to a file (for GitHub Actions / GitLab CI)
    #[arg(long, value_name = "PATH")]
    junit: Option<PathBuf>,
    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct BenchCliArgs {
    /// Flake installable or `.nix` file to benchmark
    target: Option<String>,
    /// Inline Nix expression to benchmark
    #[arg(short = 'E', long)]
    expr: Option<String>,
    /// Number of measured runs
    #[arg(short = 'n', long, default_value_t = 5)]
    runs: usize,
    /// Number of unmeasured warmup runs
    #[arg(long, default_value_t = 1)]
    warmup: usize,
    /// Enable L2 + L1.5 cache during benchmark runs
    #[arg(long)]
    cache: bool,
    /// Enable L1.5 immutable store bytecode cache (defaults to enabled unless disabled)
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    l15_cache: bool,
    /// Recursively force lists and attribute sets (`--strict`)
    #[arg(long)]
    strict: bool,
    /// Benchmark side-by-side against upstream `nix` / `nix-instantiate` and verify output parity
    #[arg(long = "compare-nix")]
    compare_nix: bool,
    /// Compare against a baseline Git ref (e.g. `main`, `HEAD~1`) via a temporary worktree
    #[arg(long = "base", value_name = "GIT_REF")]
    base_ref: Option<String>,
    /// Diff per-file exclusive self-time profile against `--base`
    #[arg(long = "profile-diff")]
    profile_diff: bool,
    /// Fail with non-zero exit code if median eval regresses by more than `<PCT>%` vs `--base`
    #[arg(long = "max-regression", value_name = "PCT")]
    max_regression_pct: Option<f64>,
    /// Output machine-readable JSON benchmark report
    #[arg(long)]
    json: bool,
    /// Add a Nix search path entry (`prefix=path` or `path`)
    #[arg(short = 'I')]
    include: Vec<String>,
}

#[derive(Args, Debug)]
struct DocCliArgs {
    /// Function, builtin, or search query (e.g. `fromYAMLDocs`, `lib.recursiveUpdate`, `foldl'`, `yaml`)
    #[arg(default_value = "")]
    query: String,
    /// Scan RFC 145 `/** ... */` docs from a specific `.nix` file
    #[arg(short = 'f', long)]
    file: Option<PathBuf>,
    /// Scan RFC 145 `/** ... */` docs from a directory tree (defaults to `nixpkgs/lib`)
    #[arg(short = 'd', long)]
    dir: Option<PathBuf>,
    /// Optional flake reference for option documentation lookup
    #[arg(long)]
    flake: Option<String>,
    /// List all matching symbols (or all `builtins.jix.*` / `builtins.*` if query is empty)
    #[arg(short = 'l', long)]
    list: bool,
    /// Output machine-readable JSON
    #[arg(long)]
    json: bool,
}

pub(crate) fn cache_db_path(cfg: &JixConfig) -> PathBuf {
    if let Some(ref dir) = cfg.cache_dir {
        dir.join("eval.redb")
    } else {
        EvalCache::default_path()
    }
}

fn print_eval_stats(vm: &Vm, t0: std::time::Instant) {
    let hs = vm.heap.stats();
    let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let io_ms = vm.profile.io_ns as f64 / 1e6;
    let parse_ms = vm.profile.parse_ns as f64 / 1e6;
    let compile_ms = vm.profile.compile_ns as f64 / 1e6;
    let fetch_ms = vm.profile.fetch_ns as f64 / 1e6;
    let eval_ms = (total_ms - io_ms - parse_ms - compile_ms - fetch_ms).max(0.0);
    eprintln!(
        "jix stats: {:.2}ms (io={:.2}ms parse={:.2}ms compile={:.2}ms fetch={:.2}ms({}) eval={:.2}ms [readdir={:.2}ms({}) drv={:.2}ms({})] | files={} chunks={} l15_hits=bc:{}/rd:{}), arena={:.2}MB, thunks={}, closures={}, attrsets={}, lists={}",
        total_ms,
        io_ms,
        parse_ms,
        compile_ms,
        fetch_ms,
        vm.profile.fetch_calls,
        eval_ms,
        vm.profile.readdir_ns as f64 / 1e6,
        vm.profile.readdir_calls,
        vm.profile.drv_ns as f64 / 1e6,
        vm.profile.drv_calls,
        vm.profile.files_loaded,
        vm.chunks.len(),
        vm.profile.l15_bc_hits,
        vm.profile.l15_rd_hits,
        hs.arena_bytes as f64 / (1024.0 * 1024.0),
        hs.thunks,
        hs.closures,
        hs.attrsets,
        hs.lists
    );
}

fn apply_cli_overrides(
    vm: &mut Vm,
    store_override: Option<&str>,
    options: &[String],
    override_inputs: &[String],
) {
    if let Some(s) = store_override {
        vm.config.store = Some(s.to_owned());
    }
    for pair in options.as_chunks::<2>().0 {
        let [k, v] = pair;
        if k == "pure-eval" && (v == "false" || v == "0") {
            vm.allow_impure = true;
        }
        vm.config.apply_option(k, v);
    }
    for pair in override_inputs.as_chunks::<2>().0 {
        let [inp, fref] = pair;
        vm.flake_input_overrides.insert(inp.clone(), fref.clone());
    }
}

fn apply_cli_func_args(
    vm: &mut Vm,
    val: Value,
    nix_args: &[String],
    nix_argstrs: &[String],
) -> Result<Value, jix_vm::EvalError> {
    if nix_args.is_empty() && nix_argstrs.is_empty() {
        return Ok(val);
    }
    let mut pairs: Vec<(String, Value)> = Vec::new();
    for pair in nix_args.as_chunks::<2>().0 {
        let [name, expr_str] = pair;
        let v = vm.eval_str(expr_str)?;
        pairs.push((name.clone(), v));
    }
    for pair in nix_argstrs.as_chunks::<2>().0 {
        let [name, s] = pair;
        let sid = vm.interner.intern(s);
        pairs.push((name.clone(), Value::string_plain(sid)));
    }
    vm.call_with_attr_args(val, pairs)
}

pub(crate) fn apply_includes(vm: &mut Vm, include: Vec<String>) {
    for inc in include {
        if let Some((prefix, path)) = inc.split_once('=') {
            vm.add_search_path(prefix.to_owned(), PathBuf::from(path));
        } else {
            vm.add_search_path(String::new(), PathBuf::from(inc));
        }
    }
}

#[cfg(unix)]
fn create_out_link(out_path: &str, link_path: &Path) -> std::io::Result<()> {
    if link_path.symlink_metadata().is_ok() {
        let _ = std::fs::remove_file(link_path);
    }
    std::os::unix::fs::symlink(out_path, link_path)
}

#[cfg(not(unix))]
fn create_out_link(_out_path: &str, _link_path: &Path) -> std::io::Result<()> {
    Ok(())
}

/// Evaluate a target string / expr into a Nix `Value` (preferring `packages.<sys>` for builds).
/// Resolve a closure inspection target (`jix size`/`bloat`, `jix sbom`, `jix audit`):
/// 1. Direct `/nix/store/...` or symlink (`./result`, `/run/current-system`) without Nix eval
/// 2. When omitted: `./result` → local flake/`default.nix` → `/run/current-system`
fn resolve_closure_target(
    vm: &mut Vm,
    target: Option<&str>,
    expr: Option<&str>,
    nix_args: &[String],
    nix_argstrs: &[String],
    show_trace: bool,
) -> Result<String, ExitCode> {
    if expr.is_none()
        && let Some(t) = target
        && let Some(resolved) = bloat::resolve_direct_store_target(t)
    {
        return Ok(resolved);
    }
    if expr.is_none()
        && target.is_none()
        && let Ok(cwd) = std::env::current_dir()
        && let Some(auto) = bloat::auto_resolve_default_size_target(&cwd)
    {
        return Ok(auto);
    }
    let eval_res = eval_build_target(vm, target, expr)
        .and_then(|v| apply_cli_func_args(vm, v, nix_args, nix_argstrs));
    match eval_res {
        Ok(v) => match extract_drv_paths(vm, v) {
            Ok((d, _, _)) => Ok(d),
            Err(msg) => {
                eprintln!("error: {msg}");
                Err(ExitCode::FAILURE)
            }
        },
        Err(e) => {
            if target.is_none()
                && expr.is_none()
                && matches!(
                    e,
                    jix_vm::EvalError::Runtime {
                        kind: jix_vm::RuntimeErrorKind::MissingAttribute,
                        ..
                    }
                )
                && let Some(sys) = bloat::resolve_direct_store_target("/run/current-system")
            {
                Ok(sys)
            } else {
                diagnostics::render_error_opts(vm, &e, show_trace);
                Err(ExitCode::FAILURE)
            }
        }
    }
}

pub(crate) fn eval_build_target(
    vm: &mut Vm,
    target: Option<&str>,
    expr: Option<&str>,
) -> Result<Value, jix_vm::EvalError> {
    if let Some(e) = expr {
        vm.eval_str(e)
    } else if let Some(t) = target {
        if let Some(inst) = parse_installable(t) {
            eval_installable(vm, &inst, true)
        } else if Path::new(t).join("flake.nix").exists()
            || (!Path::new(t).exists() && !t.ends_with(".nix"))
        {
            let inst = jix_vm::Installable {
                flake_ref: t.to_owned(),
                attr_path: None,
            };
            eval_installable(vm, &inst, true)
        } else {
            vm.eval_file(Path::new(t))
        }
    } else if Path::new("flake.nix").exists() {
        let inst = jix_vm::Installable {
            flake_ref: ".".to_owned(),
            attr_path: None,
        };
        eval_installable(vm, &inst, true)
    } else {
        vm.eval_file(Path::new("default.nix"))
    }
}

/// Extract `(drvPath, outPath, mainProgram_hint)` from a derivation attrset value.
pub(crate) fn extract_drv_paths(
    vm: &mut Vm,
    val: Value,
) -> Result<(String, String, Option<String>), String> {
    let val = vm
        .force(val)
        .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
    let Some(aid) = val.as_attrset() else {
        return Err(format!(
            "target evaluated to a {}, expected a derivation attrset",
            val.type_name()
        ));
    };
    let drv_sym = vm.interner.intern("drvPath");
    let out_sym = vm.interner.intern("outPath");
    let drv_v = vm
        .heap
        .attrset_get(aid, drv_sym)
        .ok_or_else(|| "derivation attrset has no 'drvPath'".to_owned())?;
    let drv_v = vm
        .force(drv_v)
        .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
    let out_v = vm
        .heap
        .attrset_get(aid, out_sym)
        .ok_or_else(|| "derivation attrset has no 'outPath'".to_owned())?;
    let out_v = vm
        .force(out_v)
        .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;

    let drv_path = vm
        .heap
        .get_string(drv_v, &vm.interner)
        .map(|(sid, _)| vm.interner.resolve(sid).to_owned())
        .ok_or_else(|| "'drvPath' is not a string".to_owned())?;
    let out_path = vm
        .heap
        .get_string(out_v, &vm.interner)
        .map(|(sid, _)| vm.interner.resolve(sid).to_owned())
        .ok_or_else(|| "'outPath' is not a string".to_owned())?;

    // Determine mainProgram hint: `meta.mainProgram` > `pname` > parsed `name`.
    let mut main_prog: Option<String> = None;
    let meta_sym = vm.interner.intern("meta");
    if let Some(mv) = vm.heap.attrset_get(aid, meta_sym)
        && let Ok(mv) = vm.force(mv)
        && let Some(maid) = mv.as_attrset()
    {
        let mp_sym = vm.interner.intern("mainProgram");
        if let Some(mpv) = vm.heap.attrset_get(maid, mp_sym)
            && let Ok(mpv) = vm.force(mpv)
            && let Some((sid, _)) = vm.heap.get_string(mpv, &vm.interner)
        {
            main_prog = Some(vm.interner.resolve(sid).to_owned());
        }
    }
    if main_prog.is_none() {
        let pname_sym = vm.interner.intern("pname");
        if let Some(pv) = vm.heap.attrset_get(aid, pname_sym)
            && let Ok(pv) = vm.force(pv)
            && let Some((sid, _)) = vm.heap.get_string(pv, &vm.interner)
        {
            main_prog = Some(vm.interner.resolve(sid).to_owned());
        }
    }
    if main_prog.is_none() {
        let name_sym = vm.interner.intern("name");
        if let Some(nv) = vm.heap.attrset_get(aid, name_sym)
            && let Ok(nv) = vm.force(nv)
            && let Some((sid, _)) = vm.heap.get_string(nv, &vm.interner)
        {
            let full = vm.interner.resolve(sid);
            main_prog = Some(full.split('-').next().unwrap_or(full).to_owned());
        }
    }

    Ok((drv_path, out_path, main_prog))
}

/// Evaluate a `-f <path>` file (or `<dir>/default.nix`) and auto-call a top-level function with
/// `--arg`/`--argstr` or `{}` (matching `nix build -f . ...`).
pub(crate) fn eval_file_root(
    vm: &mut Vm,
    file: &Path,
    nix_args: &[String],
    nix_argstrs: &[String],
) -> Result<Value, jix_vm::EvalError> {
    let resolved = if file.is_dir() {
        file.join("default.nix")
    } else {
        file.to_path_buf()
    };
    let val = vm.eval_file(&resolved)?;
    if val.tag() == jix_value::ValueTag::Closure {
        if nix_args.is_empty() && nix_argstrs.is_empty() {
            vm.call_with_empty_set(val)
        } else {
            apply_cli_func_args(vm, val, nix_args, nix_argstrs)
        }
    } else {
        apply_cli_func_args(vm, val, nix_args, nix_argstrs)
    }
}

/// Select a dotted attribute path (e.g. `buildInputs`, `scripts.get_ops_secrets`) from a Nix value.
pub(crate) fn select_dotted_attr(
    vm: &mut Vm,
    root: Value,
    attr_path: &str,
) -> Result<Value, String> {
    let mut cur = vm
        .force(root)
        .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
    for seg in attr_path.split('.').filter(|s| !s.is_empty()) {
        let Some(aid) = cur.as_attrset() else {
            return Err(format!(
                "cannot select attribute '{seg}' in '{attr_path}' from a {}",
                cur.type_name()
            ));
        };
        let sym = vm.interner.intern(seg);
        let next = vm
            .heap
            .attrset_get(aid, sym)
            .ok_or_else(|| format!("attribute '{seg}' missing while selecting '{attr_path}'"))?;
        cur = vm
            .force(next)
            .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
    }
    Ok(cur)
}

/// Extract one or more `(drv_path, output_name, out_path)` build targets from a Nix value
/// (supports a single derivation, a nested list of derivations like `buildInputs`/`paths`,
/// `{ path = drv; }` `buildEnv` entries, or an attrset of derivations like `scripts`).
fn resolve_single_drv_output(
    vm: &mut Vm,
    aid: jix_value::AttrSetId,
    drv_path: &str,
    out_name: &str,
) -> Result<String, String> {
    // 1. Standard nixpkgs multi-output attr on the derivation attrset (e.g. `openssl.dev.outPath`)
    let sym = vm.interner.intern(out_name);
    if let Some(sub_v) = vm.heap.attrset_get(aid, sym)
        && let Ok(sub_forced) = vm.force(sub_v)
    {
        if let Some((sid, _)) = vm.heap.get_string(sub_forced, &vm.interner) {
            return Ok(vm.interner.resolve(sid).to_owned());
        }
        if let Some(sub_aid) = sub_forced.as_attrset() {
            let out_sym = vm.interner.intern("outPath");
            if let Some(op_v) = vm.heap.attrset_get(sub_aid, out_sym)
                && let Ok(op_forced) = vm.force(op_v)
                && let Some((sid, _)) = vm.heap.get_string(op_forced, &vm.interner)
            {
                return Ok(vm.interner.resolve(sid).to_owned());
            }
        }
    }
    // 2. Recorded in-memory PendingDrv outputs map
    if let Some(pending) = vm.pending_drvs.get(drv_path)
        && let Some(op) = pending.outputs.get(out_name)
    {
        return Ok(op.clone());
    }
    // 3. Fallback: parse `/nix/store/*.drv` ATerm
    if let Ok(parsed) = jix_vm::load_drv(vm, drv_path)
        && let Some((op, _, _)) = parsed.outputs.get(out_name)
    {
        return Ok(op.clone());
    }
    // Build a helpful error listing available outputs
    let mut avail: Vec<String> = Vec::new();
    if let Some(pending) = vm.pending_drvs.get(drv_path) {
        avail.extend(pending.outputs.keys().cloned());
    } else if let Ok(parsed) = jix_vm::load_drv(vm, drv_path) {
        avail.extend(parsed.outputs.keys().cloned());
    }
    avail.sort();
    if avail.is_empty() {
        Err(format!(
            "derivation '{drv_path}' has no output '{out_name}'"
        ))
    } else {
        Err(format!(
            "derivation '{drv_path}' has no output '{out_name}' (available: {})",
            avail.join(", ")
        ))
    }
}

fn collect_all_drv_output_names(
    vm: &mut Vm,
    aid: jix_value::AttrSetId,
    drv_path: &str,
) -> Vec<String> {
    let outs_sym = vm.interner.intern("outputs");
    if let Some(ov) = vm.heap.attrset_get(aid, outs_sym)
        && let Ok(forced) = vm.force(ov)
        && let Some(lid) = forced.as_list()
    {
        let items: Vec<_> = vm.heap.list(lid).to_vec();
        let names: Vec<String> = items
            .into_iter()
            .filter_map(|it| {
                let f = vm.force(it).ok()?;
                let (sid, _) = vm.heap.get_string(f, &vm.interner)?;
                Some(vm.interner.resolve(sid).to_owned())
            })
            .collect();
        if !names.is_empty() {
            return names;
        }
    }
    if let Some(pending) = vm.pending_drvs.get(drv_path)
        && !pending.outputs.is_empty()
    {
        let mut names: Vec<String> = pending.outputs.keys().cloned().collect();
        names.sort();
        return names;
    }
    if let Ok(parsed) = jix_vm::load_drv(vm, drv_path)
        && !parsed.outputs.is_empty()
    {
        return parsed.outputs.keys().cloned().collect();
    }
    vec!["out".to_owned()]
}

pub(crate) fn collect_drv_path_with_outputs(
    vm: &Vm,
    drv_path: &str,
    output_spec: &jix_vm::OutputSpec,
    dst: &mut Vec<(String, String, String)>,
) -> Result<(), String> {
    let parsed = jix_vm::load_drv(vm, drv_path)?;
    match output_spec {
        jix_vm::OutputSpec::Default => {
            if let Some((op, _, _)) = parsed.outputs.get("out") {
                dst.push((drv_path.to_owned(), "out".to_owned(), op.clone()));
            } else if let Some((name, (op, _, _))) = parsed.outputs.iter().next() {
                dst.push((drv_path.to_owned(), name.clone(), op.clone()));
            } else {
                dst.push((drv_path.to_owned(), "out".to_owned(), String::new()));
            }
        }
        jix_vm::OutputSpec::Names(names) => {
            for name in names {
                let Some((op, _, _)) = parsed.outputs.get(name) else {
                    let avail: Vec<&str> = parsed.outputs.keys().map(String::as_str).collect();
                    return Err(format!(
                        "derivation '{drv_path}' has no output '{name}' (available: {})",
                        avail.join(", ")
                    ));
                };
                dst.push((drv_path.to_owned(), name.clone(), op.clone()));
            }
        }
        jix_vm::OutputSpec::All => {
            for (name, (op, _, _)) in &parsed.outputs {
                dst.push((drv_path.to_owned(), name.clone(), op.clone()));
            }
        }
    }
    Ok(())
}

fn collect_build_targets_from_value(
    vm: &mut Vm,
    val: Value,
    dst: &mut Vec<(String, String, String)>,
    depth: usize,
) -> Result<(), String> {
    collect_build_targets_with_outputs(vm, val, &jix_vm::OutputSpec::Default, dst, depth)
}

pub(crate) fn collect_build_targets_with_outputs(
    vm: &mut Vm,
    val: Value,
    output_spec: &jix_vm::OutputSpec,
    dst: &mut Vec<(String, String, String)>,
    depth: usize,
) -> Result<(), String> {
    if depth > 16 {
        return Ok(());
    }
    let v = vm
        .force(val)
        .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
    if v.is_null() {
        return Ok(());
    }
    if let Some(lid) = v.as_list() {
        let items: Vec<_> = vm.heap.list(lid).to_vec();
        for item in items {
            collect_build_targets_with_outputs(vm, item, output_spec, dst, depth + 1)?;
        }
        return Ok(());
    }
    if let Some(aid) = v.as_attrset() {
        let drv_sym = vm.interner.intern("drvPath");
        if vm.heap.attrset_get(aid, drv_sym).is_some() {
            let (drv_path, out_path, _) = extract_drv_paths(vm, v)?;
            match output_spec {
                jix_vm::OutputSpec::Default => {
                    let on_sym = vm.interner.intern("outputName");
                    let out_name = vm
                        .heap
                        .attrset_get(aid, on_sym)
                        .and_then(|ov| vm.force(ov).ok())
                        .and_then(|ov| vm.heap.get_string(ov, &vm.interner))
                        .map(|(sid, _)| vm.interner.resolve(sid).to_owned())
                        .filter(|s| !s.is_empty())
                        .unwrap_or_else(|| "out".to_owned());
                    dst.push((drv_path, out_name, out_path));
                }
                jix_vm::OutputSpec::Names(names) => {
                    for out_name in names {
                        let op = resolve_single_drv_output(vm, aid, &drv_path, out_name)?;
                        dst.push((drv_path.clone(), out_name.clone(), op));
                    }
                }
                jix_vm::OutputSpec::All => {
                    let names = collect_all_drv_output_names(vm, aid, &drv_path);
                    for out_name in names {
                        let op = resolve_single_drv_output(vm, aid, &drv_path, &out_name)?;
                        dst.push((drv_path.clone(), out_name, op));
                    }
                }
            }
            return Ok(());
        }
        let path_sym = vm.interner.intern("path");
        if let Some(pv) = vm.heap.attrset_get(aid, path_sym) {
            return collect_build_targets_with_outputs(vm, pv, output_spec, dst, depth + 1);
        }
        // Plain attrset of derivations (e.g. `jix build -f . scripts`)
        let keys: Vec<_> = vm.heap.attrset_keys(aid).to_vec();
        for k in keys {
            if let Some(kv) = vm.heap.attrset_get(aid, k) {
                let forced = vm
                    .force(kv)
                    .map_err(|e| diagnostics::format_eval_error(vm, &e, false))?;
                if forced.as_attrset().is_some() || forced.as_list().is_some() {
                    collect_build_targets_with_outputs(vm, forced, output_spec, dst, depth + 1)?;
                }
            }
        }
        return Ok(());
    }
    if depth == 0 {
        return Err(format!(
            "target evaluated to a {}, expected a derivation, list of derivations, or attrset of derivations",
            v.type_name()
        ));
    }
    Ok(())
}

/// If `arg` is an existing local realized `/nix/store/...` path or a symlink (such as `./result`
/// or `./result-1`) resolving into `/nix/store/...` (and NOT a `.drv` or `.nix` file), return
/// its canonical `/nix/store/<hash>-<name>` root path.
fn resolve_local_store_path(arg: &str) -> Option<String> {
    if arg.ends_with(".drv") || arg.ends_with(".nix") || arg.contains('#') {
        return None;
    }
    let p = Path::new(arg);
    if !p.exists() {
        return None;
    }
    let canon = std::fs::canonicalize(p).ok()?;
    let s = canon.to_string_lossy();
    let rest = s.strip_prefix("/nix/store/")?;
    // Normalize subpaths inside a store entry back to `/nix/store/<hash>-<name>`
    let root_seg = rest.split('/').next()?;
    if root_seg.len() > 33 && root_seg.as_bytes()[32] == b'-' {
        Some(format!("/nix/store/{root_seg}"))
    } else {
        None
    }
}

fn run_shell_with_bins(bin_dirs: &[PathBuf], command: Option<Vec<String>>) -> ExitCode {
    run_shell_with_env(bin_dirs, &BTreeMap::new(), command)
}

fn to_pairs(flat: &[String]) -> Vec<(String, String)> {
    flat.as_chunks::<2>()
        .0
        .iter()
        .map(|[a, b]| (a.clone(), b.clone()))
        .collect()
}

pub(crate) fn apply_cli_overrides_pairs(
    vm: &mut Vm,
    store_override: Option<&str>,
    options: &[(String, String)],
    override_inputs: &[(String, String)],
) {
    if let Some(s) = store_override {
        vm.config.store = Some(s.to_owned());
    }
    for (k, v) in options {
        if k == "pure-eval" && (v == "false" || v == "0") {
            vm.allow_impure = true;
        }
        vm.config.apply_option(k, v);
    }
    for (inp, fref) in override_inputs {
        vm.flake_input_overrides.insert(inp.clone(), fref.clone());
    }
}

pub(crate) fn apply_cli_func_args_pairs(
    vm: &mut Vm,
    val: Value,
    nix_args: &[(String, String)],
    nix_argstrs: &[(String, String)],
) -> Result<Value, jix_vm::EvalError> {
    if nix_args.is_empty() && nix_argstrs.is_empty() {
        return Ok(val);
    }
    let mut pairs: Vec<(String, Value)> = Vec::new();
    for (name, expr_str) in nix_args {
        let v = vm.eval_str(expr_str)?;
        pairs.push((name.clone(), v));
    }
    for (name, s) in nix_argstrs {
        let sid = vm.interner.intern(s);
        pairs.push((name.clone(), Value::string_plain(sid)));
    }
    vm.call_with_attr_args(val, pairs)
}

fn finish_profiling(vm: &mut Vm, profile: bool, profile_tui: bool, flamegraph: Option<&Path>) {
    if let Some(prof) = vm.take_profiler() {
        if profile_tui {
            let snap = prof.snapshot(&vm.chunks, &vm.sources, &vm.interner);
            match tui_views::run_profile_tui(snap) {
                Ok(Some(tui_views::ProfileTuiAction::EditLocation { file, line })) => {
                    if let Err(e) = tui_views::launch_editor_at(&file, line) {
                        eprintln!("warning: {e}");
                    }
                }
                Ok(Some(_)) => {}
                Ok(None) => {
                    eprint!(
                        "{}",
                        prof.render_report(&vm.chunks, &vm.sources, &vm.interner, 20)
                    );
                }
                Err(e) => eprintln!("warning: failed launching profile TUI: {e}"),
            }
        } else if profile {
            eprint!(
                "{}",
                prof.render_report(&vm.chunks, &vm.sources, &vm.interner, 20)
            );
        }
        if let Some(fg_path) = flamegraph {
            let content = if fg_path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            {
                prof.to_speedscope_json(&vm.chunks, &vm.sources, &vm.interner)
            } else {
                prof.to_folded(&vm.chunks, &vm.sources, &vm.interner)
            };
            if let Err(e) = std::fs::write(fg_path, content) {
                eprintln!(
                    "warning: failed to write flamegraph '{}': {e}",
                    fg_path.display()
                );
            } else {
                eprintln!("jix: wrote flamegraph to {}", fg_path.display());
            }
        }
    }
}

fn run_shell_with_env(
    bin_dirs: &[PathBuf],
    extra_env: &BTreeMap<String, String>,
    command: Option<Vec<String>>,
) -> ExitCode {
    let cur_path = std::env::var("PATH").unwrap_or_default();
    let mut parts: Vec<String> = bin_dirs
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    if !cur_path.is_empty() {
        parts.push(cur_path);
    }
    let new_path = parts.join(":");

    let mut cmd = if let Some(argv) = command {
        let mut c = Command::new(&argv[0]);
        c.args(&argv[1..]);
        c
    } else {
        let sh = std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".to_owned());
        Command::new(sh)
    };
    cmd.env("PATH", new_path);
    cmd.env("IN_NIX_SHELL", "impure");
    cmd.env("IN_JIX_SHELL", "1");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }

    match cmd.status() {
        Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("error: failed to spawn shell/command: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Launch a full `jix develop` environment by evaluating the rendered dev-env bash script
/// (including `PATH`, `PKG_CONFIG_PATH`, `PYTHONPATH`, `NIX_CFLAGS_COMPILE`, `NIX_LDFLAGS`,
/// `CMAKE_PREFIX_PATH`, `XDG_DATA_DIRS`, custom env vars, AND executing `shellHook`) and
/// then `exec`ing into either `-c <cmd>` or the user's `$SHELL` (`fish`, `zsh`, `bash`, etc.).
fn run_dev_shell(
    res: &devenv::DevEnvResult,
    command: Option<Vec<String>>,
    ignore_environment: bool,
    keep: &[String],
    unset: &[String],
) -> ExitCode {
    let target_argv: Vec<String> = if let Some(argv) = command {
        argv
    } else {
        vec![std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".to_owned())]
    };

    let mut script = res.bash_script.clone();
    if !script.ends_with('\n') {
        script.push('\n');
    }
    for var in unset {
        if var.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') && !var.is_empty() {
            script.push_str("unset ");
            script.push_str(var);
            script.push('\n');
        }
    }
    script.push_str("exec \"$@\"\n");

    let mut cmd = Command::new("bash");
    if ignore_environment {
        let mut preserved: Vec<(String, String)> = Vec::new();
        for base_var in ["HOME", "USER", "TERM", "SHELL"] {
            if let Ok(val) = std::env::var(base_var) {
                preserved.push((base_var.to_owned(), val));
            }
        }
        for k in keep {
            if let Ok(val) = std::env::var(k) {
                preserved.push((k.clone(), val));
            }
        }
        cmd.env_clear();
        for (k, v) in preserved {
            cmd.env(k, v);
        }
        cmd.env("PATH", "/usr/bin:/bin");
        cmd.env("IN_NIX_SHELL", "pure");
    }
    for u in unset {
        cmd.env_remove(u);
    }
    cmd.arg("-c").arg(&script).arg("jix-develop");
    for arg in &target_argv {
        cmd.arg(arg);
    }

    match cmd.status() {
        Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("error: failed to spawn devShell via bash: {e}");
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    // BusyBox-style `argv[0]` dispatch for bundled symlinks:
    // - `jix-lsp` -> Nix Language Server over stdio (zero-wrapper VS Code / Zed integration)
    // - `,` / `jix-comma` -> Native ultra-fast comma runner (`nix-index-database` + `comma-flake`)
    if let Some(arg0) = std::env::args_os().next()
        && let Some(prog) = Path::new(&arg0).file_name().and_then(|s| s.to_str())
    {
        if prog == "jix-lsp" || prog == "jix-lsp.exe" {
            return lsp::run_lsp();
        }
        if prog == "," || prog == "jix-comma" || prog == "jix-comma.exe" {
            let raw: Vec<String> = std::env::args().skip(1).collect();
            let opts = match which_cmd::parse_comma_argv(&raw) {
                Ok(o) => o,
                Err(msg) => {
                    eprintln!("error: {msg}");
                    return ExitCode::FAILURE;
                }
            };
            let cfg = JixConfig::load();
            return which_cmd::run_comma_opts(
                opts,
                &cache_db_path(&cfg),
                None,
                &[],
                &[],
                &[],
                false,
                apply_cli_overrides_pairs,
                apply_includes,
                extract_drv_paths,
            );
        }
    }

    let cli = Cli::parse();
    let global = *cli.global;
    let cli_impure = global.impure;
    let cli_offline = global.offline;
    let store_override = global.store.as_deref();
    let show_trace = global.show_trace || global.debug;
    let nix_args = global.nix_args;
    let nix_argstrs = global.nix_argstrs;
    let mut cli_options = global.options;
    if cli_impure {
        cli_options.push("pure-eval".to_owned());
        cli_options.push("false".to_owned());
    }
    if global.quiet {
        cli_options.push("build-progress".to_owned());
        cli_options.push("quiet".to_owned());
    } else if global.verbose || global.debug {
        cli_options.push("build-progress".to_owned());
        cli_options.push("verbose".to_owned());
    }
    if let Some(ref fmt) = global.log_format {
        match fmt.trim().to_ascii_lowercase().as_str() {
            "bar-with-logs" => {
                cli_options.push("build-progress".to_owned());
                cli_options.push("auto".to_owned());
                cli_options.push("print-build-logs".to_owned());
                cli_options.push("true".to_owned());
            }
            "bar" => {
                cli_options.push("build-progress".to_owned());
                cli_options.push("auto".to_owned());
            }
            "raw" => {
                cli_options.push("build-progress".to_owned());
                cli_options.push("plain".to_owned());
            }
            "internal-json" => {
                cli_options.push("build-progress".to_owned());
                cli_options.push("quiet".to_owned());
            }
            other => {
                cli_options.push("build-progress".to_owned());
                cli_options.push(other.to_owned());
            }
        }
    }
    if global.offline {
        cli_options.push("offline".to_owned());
        cli_options.push("true".to_owned());
        cli_options.push("substituters".to_owned());
        cli_options.push(String::new());
    }
    if global.refresh {
        cli_options.push("refresh".to_owned());
        cli_options.push("true".to_owned());
    }
    if let Some(ref mj) = global.max_jobs {
        cli_options.push("max-jobs".to_owned());
        cli_options.push(mj.clone());
    }
    if let Some(ref c) = global.cores {
        cli_options.push("cores".to_owned());
        cli_options.push(c.clone());
    }
    if let Some(ref b) = global.builders {
        cli_options.push("builders".to_owned());
        cli_options.push(b.clone());
    }
    if let Some(ref s) = global.substituters {
        cli_options.push("substituters".to_owned());
        cli_options.push(s.clone());
    }
    if let Some(ref es) = global.extra_substituters {
        cli_options.push("extra-substituters".to_owned());
        cli_options.push(es.clone());
    }
    let _ = (
        &global.extra_experimental_features,
        global.no_update_lock_file,
        global.commit_lock_file,
        global.recreate_lock_file,
        global.accept_flake_config,
    );
    let cli_override_inputs = global.override_inputs;

    match cli.command {
        Commands::Eval(ev) => {
            let EvalCliArgs {
                target,
                expr,
                apply,
                strict,
                json,
                raw,
                write_to,
                stats,
                profile,
                tui,
                flamegraph,
                cache,
                daemon,
                debugger,
                include,
            } = *ev;
            let t0 = std::time::Instant::now();
            let mut cfg = JixConfig::load();
            for [k, v] in cli_options.as_chunks::<2>().0 {
                cfg.apply_option(k, v);
            }
            let want_profile = profile || tui;
            let use_cache = (cache || cfg.enable_cache) && !debugger && !tui && write_to.is_none();
            let use_daemon = (daemon || cfg.use_daemon)
                && apply.is_none()
                && write_to.is_none()
                && !want_profile
                && flamegraph.is_none()
                && !debugger;

            // Persistent lock-free L2 eval cache (~1 ms, zero writes!).
            // Key includes canonical `cwd`, `--override-input`, `--impure`, `-I`, `--arg`/`--argstr`,
            // `--option`, `--apply`, and `NIX_PATH` (verified in `tla/EvalCache.tla`: `NoCrossContextCacheHit`).
            let cache_handle = if use_cache {
                let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
                let key = build_eval_l2_key(
                    &cwd,
                    target.as_deref(),
                    expr.as_deref(),
                    apply.as_deref(),
                    cli_impure,
                    &include,
                    &cli_options,
                    &cli_override_inputs,
                    &nix_args,
                    &nix_argstrs,
                    strict,
                    json,
                    raw,
                );
                if let Ok(db) = EvalCache::open(&cache_db_path(&cfg)) {
                    if let Ok(Some(hit)) = db.lookup(&key) {
                        if raw {
                            print!("{hit}");
                        } else {
                            println!("{hit}");
                        }
                        if stats {
                            eprintln!(
                                "jix stats: {:.2}ms (L2 CACHE HIT)",
                                t0.elapsed().as_secs_f64() * 1000.0
                            );
                        }
                        return ExitCode::SUCCESS;
                    }
                    Some((db, key))
                } else {
                    None
                }
            } else {
                None
            };

            // Resident warm `jixd` fast path (keeps nixpkgs & flakes hot in RAM!)
            #[cfg(unix)]
            if use_daemon {
                let sock = eval_daemon::default_socket_path();
                if eval_daemon::unix::ensure_daemon_running(&sock).is_ok() {
                    let cwd = std::env::current_dir()
                        .unwrap_or_else(|_| PathBuf::from("."))
                        .to_string_lossy()
                        .into_owned();
                    let req = eval_daemon::DaemonRequest::Eval {
                        cwd,
                        target: target.clone(),
                        expr: expr.clone(),
                        strict,
                        json,
                        raw,
                        include: include.clone(),
                        nix_args: to_pairs(&nix_args),
                        nix_argstrs: to_pairs(&nix_argstrs),
                        options: to_pairs(&cli_options),
                        override_inputs: to_pairs(&cli_override_inputs),
                    };
                    if let Ok(eval_daemon::DaemonResponse::EvalResult {
                        ok,
                        stdout,
                        stderr,
                        eval_ms,
                    }) = eval_daemon::unix::send_request(&sock, &req)
                    {
                        print!("{stdout}");
                        if !stderr.is_empty() {
                            eprint!("{stderr}");
                        }
                        if stats {
                            eprintln!(
                                "jix stats: {:.2}ms (jixd warm eval={eval_ms:.2}ms)",
                                t0.elapsed().as_secs_f64() * 1000.0
                            );
                        }
                        return if ok {
                            ExitCode::SUCCESS
                        } else {
                            ExitCode::FAILURE
                        };
                    }
                }
            }
            #[cfg(not(unix))]
            let _ = use_daemon;

            let mut vm = Vm::new();
            vm.record_drvs = false;
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            if debugger {
                vm.enable_debug_mode();
            }
            if want_profile || flamegraph.is_some() {
                vm.enable_profiling_with_stacks(flamegraph.is_some());
            }
            let standalone_l15_db = if cache_handle.is_none() && vm.config.enable_l15_cache {
                let db_path = cache_db_path(&vm.config);
                if db_path.exists() {
                    EvalCache::open(&db_path).ok()
                } else {
                    None
                }
            } else {
                None
            };
            if let Some((ref db, _)) = cache_handle {
                vm.enable_vfs_tracing();
                if vm.config.enable_l15_cache {
                    vm.attach_l15_cache(db);
                }
            } else if let Some(ref db) = standalone_l15_db {
                vm.attach_l15_cache(db);
            }
            apply_includes(&mut vm, include.clone());

            enum EvalRenderOut {
                WrittenToDir,
                Raw(String),
                Formatted(String),
            }

            let run_eval_and_render = |vm: &mut Vm| -> Result<EvalRenderOut, jix_vm::EvalError> {
                let val = if let Some(ref e) = expr {
                    vm.eval_str(e)
                } else if let Some(ref t) = target {
                    if let Some(inst) = parse_installable(t) {
                        eval_installable(vm, &inst, false)
                    } else {
                        vm.eval_file(Path::new(t))
                    }
                } else {
                    vm.eval_file(Path::new("default.nix"))
                }
                .and_then(|v| apply_cli_func_args(vm, v, &nix_args, &nix_argstrs))
                .and_then(|v| {
                    if let Some(ref ap) = apply {
                        let apply_fn = vm.eval_str(ap)?;
                        vm.apply_value(apply_fn, v)
                    } else {
                        Ok(v)
                    }
                })?;

                if let Some(ref dest) = write_to {
                    nix_compat::write_eval_value_to_dir(vm, val, dest)?;
                    return Ok(EvalRenderOut::WrittenToDir);
                }
                if raw {
                    let forced = vm.force(val)?;
                    if let Some((sid, _)) = vm.heap.get_string(forced, &vm.interner) {
                        return Ok(EvalRenderOut::Raw(vm.interner.resolve(sid).to_owned()));
                    }
                    return Err(jix_vm::EvalError::runtime(
                        jix_vm::RuntimeErrorKind::TypeError,
                        "`--raw` requires a string result",
                        0,
                        jix_syntax::Span::default(),
                    ));
                }
                let rendered = if json {
                    vm.format_json(val)?
                } else {
                    vm.format_value(val, strict)?
                };
                Ok(EvalRenderOut::Formatted(rendered))
            };

            let mut render_res = run_eval_and_render(&mut vm);
            if render_res
                .as_ref()
                .err()
                .is_some_and(jix_vm::EvalError::is_needs_drv_recording)
            {
                // Rare IFD fallback (triggered either during WHNF eval OR during deep forcing
                // in `--strict`, `--json`, `--raw`, or `--write-to`): re-run cleanly with full
                // `.drv` ATerm recording enabled so IFD can upload and realize missing `.drv`s.
                let mut retry_vm = Vm::new();
                retry_vm.record_drvs = true;
                apply_cli_overrides(
                    &mut retry_vm,
                    store_override,
                    &cli_options,
                    &cli_override_inputs,
                );
                if debugger {
                    retry_vm.enable_debug_mode();
                }
                if want_profile || flamegraph.is_some() {
                    retry_vm.enable_profiling_with_stacks(flamegraph.is_some());
                }
                if let Some((ref db, _)) = cache_handle {
                    retry_vm.enable_vfs_tracing();
                    if retry_vm.config.enable_l15_cache {
                        retry_vm.attach_l15_cache(db);
                    }
                } else if let Some(ref db) = standalone_l15_db {
                    retry_vm.attach_l15_cache(db);
                }
                apply_includes(&mut retry_vm, include);
                render_res = run_eval_and_render(&mut retry_vm);
                std::mem::forget(vm);
                vm = retry_vm;
            }

            match render_res {
                Ok(EvalRenderOut::WrittenToDir) => {
                    finish_profiling(&mut vm, want_profile, tui, flamegraph.as_deref());
                    if stats {
                        print_eval_stats(&vm, t0);
                    }
                    std::mem::forget(vm);
                    ExitCode::SUCCESS
                }
                Ok(EvalRenderOut::Raw(out)) => {
                    print!("{out}");
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                    if let Some((db, key)) = cache_handle {
                        vm.flush_l15_cache(&db);
                        if let Some(vfs) = vm.take_vfs_trace() {
                            let _ = db.commit(&key, &vfs.into_entry(out));
                        }
                    } else if let Some(db) = standalone_l15_db {
                        vm.flush_l15_cache(&db);
                    }
                    finish_profiling(&mut vm, want_profile, tui, flamegraph.as_deref());
                    if stats {
                        print_eval_stats(&vm, t0);
                    }
                    std::mem::forget(vm);
                    ExitCode::SUCCESS
                }
                Ok(EvalRenderOut::Formatted(s)) => {
                    println!("{s}");
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                    if let Some((db, key)) = cache_handle {
                        vm.flush_l15_cache(&db);
                        if let Some(vfs) = vm.take_vfs_trace() {
                            let _ = db.commit(&key, &vfs.into_entry(s));
                        }
                    } else if let Some(db) = standalone_l15_db {
                        vm.flush_l15_cache(&db);
                    }
                    finish_profiling(&mut vm, want_profile, tui, flamegraph.as_deref());
                    if stats {
                        print_eval_stats(&vm, t0);
                    }
                    std::mem::forget(vm);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    if debugger {
                        debugger::run_debugger(&mut vm, &e, show_trace);
                    } else {
                        diagnostics::render_error_opts(&vm, &e, show_trace);
                    }
                    ExitCode::FAILURE
                }
            }
        }

        Commands::Build(b) => {
            let BuildCliArgs {
                mut targets,
                stdin,
                dev,
                file,
                expr,
                no_link,
                out_link,
                print_out_paths,
                json,
                rebuild,
                keep_going,
                dry_run,
                print_build_logs,
                stats,
                cache,
                include,
            } = *b;
            if stdin {
                use std::io::Read as _;
                let mut buf = String::new();
                if let Err(e) = std::io::stdin().read_to_string(&mut buf) {
                    eprintln!("error: failed to read --stdin targets: {e}");
                    return ExitCode::FAILURE;
                }
                targets.extend(buf.split_whitespace().map(str::to_owned));
            }
            let t0 = std::time::Instant::now();
            let mut cfg = JixConfig::load();
            if keep_going {
                cfg.keep_going = true;
            }
            if print_build_logs {
                cfg.print_build_logs = true;
            }

            // `jix build --dev [target]`: realize the entire devShell closure (tools, scripts,
            // propagated inputs, shellHook & env-var refs) into a single `<1ms` Nix store closure
            // manifest linked to `./result` — works identically for `default.nix`, `shell.nix`, and flakes!
            if dev {
                let dev_target = file
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned())
                    .or_else(|| targets.first().cloned());
                let use_cache = cache || cfg.enable_cache;
                let opt_pairs = to_pairs(&cli_options);
                let ov_pairs = to_pairs(&cli_override_inputs);
                let arg_pairs = to_pairs(&nix_args);
                let argstr_pairs = to_pairs(&nix_argstrs);
                let res = match devenv::compute_dev_env(
                    dev_target.as_deref(),
                    &[],
                    use_cache,
                    false,
                    &cfg,
                    &cache_db_path(&cfg),
                    store_override,
                    &opt_pairs,
                    &ov_pairs,
                    &include,
                    &arg_pairs,
                    &argstr_pairs,
                    cli_impure,
                    extract_drv_paths,
                    apply_cli_overrides_pairs,
                    apply_includes,
                ) {
                    Ok(r) => r,
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        return ExitCode::FAILURE;
                    }
                };
                let label = dev_target.clone().unwrap_or_else(|| {
                    std::env::current_dir()
                        .ok()
                        .and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()))
                        .unwrap_or_else(|| "dev".to_owned())
                });
                let manifest_path = match devenv::register_dev_env_manifest(
                    &label,
                    &res.realized_store_paths,
                    store_override,
                    &cfg,
                ) {
                    Ok(p) => p,
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        return ExitCode::FAILURE;
                    }
                };
                if !no_link && let Err(e) = create_out_link(&manifest_path, &out_link) {
                    eprintln!(
                        "warning: could not create symlink '{}': {e}",
                        out_link.display()
                    );
                }
                if print_out_paths || no_link {
                    println!("{manifest_path}");
                }
                let link_hint = if no_link {
                    String::new()
                } else {
                    format!(" → {}", out_link.display())
                };
                eprintln!(
                    "✓ dev-env closure ready ({} store paths){link_hint} ({manifest_path})",
                    res.realized_store_paths.len()
                );
                if stats {
                    eprintln!(
                        "jix build --dev: paths={} total={:.2}ms manifest={manifest_path}",
                        res.realized_store_paths.len(),
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                }
                return ExitCode::SUCCESS;
            }

            let db = if cache || cfg.enable_cache {
                EvalCache::open(&cache_db_path(&cfg)).ok()
            } else {
                None
            };

            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            if keep_going {
                vm.config.keep_going = true;
            }
            if print_build_logs {
                vm.config.print_build_logs = true;
            }
            if let Some(ref d) = db {
                vm.attach_l15_cache(d);
            }
            apply_includes(&mut vm, include);

            // Evaluate all targets in a SINGLE shared VM so nixpkgs & flake inputs are loaded once!
            let mut resolved_targets: Vec<(String, String, String)> = Vec::new();
            if let Some(ref fpath) = file {
                let root = match eval_file_root(&mut vm, fpath, &nix_args, &nix_argstrs) {
                    Ok(v) => v,
                    Err(e) => {
                        diagnostics::render_error_opts(&vm, &e, show_trace);
                        return ExitCode::FAILURE;
                    }
                };
                if targets.is_empty() {
                    if let Err(msg) =
                        collect_build_targets_from_value(&mut vm, root, &mut resolved_targets, 0)
                    {
                        eprintln!("error: {msg}");
                        return ExitCode::FAILURE;
                    }
                } else {
                    for attr in &targets {
                        let (attr_base, out_spec) = jix_vm::split_output_spec(attr);
                        let sub = match select_dotted_attr(&mut vm, root, attr_base) {
                            Ok(v) => v,
                            Err(msg) => {
                                eprintln!("error: {msg}");
                                return ExitCode::FAILURE;
                            }
                        };
                        if let Err(msg) = collect_build_targets_with_outputs(
                            &mut vm,
                            sub,
                            &out_spec,
                            &mut resolved_targets,
                            0,
                        ) {
                            eprintln!("error: {attr}: {msg}");
                            return ExitCode::FAILURE;
                        }
                    }
                }
            } else if targets.is_empty() {
                let val = match eval_build_target(&mut vm, None, expr.as_deref())
                    .and_then(|v| apply_cli_func_args(&mut vm, v, &nix_args, &nix_argstrs))
                {
                    Ok(v) => v,
                    Err(e) => {
                        diagnostics::render_error_opts(&vm, &e, show_trace);
                        return ExitCode::FAILURE;
                    }
                };
                if let Err(msg) =
                    collect_build_targets_from_value(&mut vm, val, &mut resolved_targets, 0)
                {
                    eprintln!("error: {msg}");
                    return ExitCode::FAILURE;
                }
            } else {
                for target in &targets {
                    let (base, out_spec) = jix_vm::split_output_spec(target);
                    if base.starts_with("/nix/store/") && base.ends_with(".drv") {
                        if let Err(msg) = collect_drv_path_with_outputs(
                            &vm,
                            base,
                            &out_spec,
                            &mut resolved_targets,
                        ) {
                            eprintln!("error: {target}: {msg}");
                            return ExitCode::FAILURE;
                        }
                        continue;
                    }
                    let val = match eval_build_target(&mut vm, Some(base), None)
                        .and_then(|v| apply_cli_func_args(&mut vm, v, &nix_args, &nix_argstrs))
                    {
                        Ok(v) => v,
                        Err(e) => {
                            diagnostics::render_error_opts(&vm, &e, show_trace);
                            return ExitCode::FAILURE;
                        }
                    };
                    if let Err(msg) = collect_build_targets_with_outputs(
                        &mut vm,
                        val,
                        &out_spec,
                        &mut resolved_targets,
                        0,
                    ) {
                        eprintln!("error: {target}: {msg}");
                        return ExitCode::FAILURE;
                    }
                }
            }

            // Deduplicate `(drv_path, output_name)` preserving exact order
            let mut seen_drvs = std::collections::HashSet::new();
            resolved_targets.retain(|(dp, out, _)| seen_drvs.insert((dp.clone(), out.clone())));
            if resolved_targets.is_empty() {
                eprintln!("error: no derivations found to build");
                return ExitCode::FAILURE;
            }

            if let Some(d) = db {
                vm.flush_l15_cache(&d);
            }
            let eval_elapsed = t0.elapsed();

            if dry_run {
                return match dry_run_derivations_with_store(&vm, &resolved_targets, store_override)
                {
                    Ok(missing) => {
                        eprint!("{}", missing.format_summary(resolved_targets.len()));
                        if print_out_paths {
                            for (_, _, out_path) in &resolved_targets {
                                println!("{out_path}");
                            }
                        }
                        if stats {
                            print_eval_stats(&vm, t0);
                        }
                        std::mem::forget(vm);
                        ExitCode::SUCCESS
                    }
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        ExitCode::FAILURE
                    }
                };
            }

            match build_derivations_with_store_check(
                &vm,
                &resolved_targets,
                store_override,
                true,
                rebuild,
            ) {
                Ok(outcomes) => {
                    if json {
                        // Group outputs per derivation in exact `nix build --json` format!
                        let mut grouped: Vec<(String, BTreeMap<String, String>)> = Vec::new();
                        for (idx, outcome) in outcomes.iter().enumerate() {
                            let (dp, out_name, _) = &resolved_targets[idx];
                            if let Some((_, outs)) = grouped.iter_mut().find(|(d, _)| d == dp) {
                                outs.insert(out_name.clone(), outcome.output_path.clone());
                            } else {
                                let mut outs = BTreeMap::new();
                                outs.insert(out_name.clone(), outcome.output_path.clone());
                                grouped.push((dp.clone(), outs));
                            }
                        }
                        let arr: Vec<serde_json::Value> = grouped
                            .into_iter()
                            .map(|(dp, outs)| {
                                serde_json::json!({
                                    "drvPath": dp,
                                    "outputs": outs,
                                })
                            })
                            .collect();
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&arr).unwrap_or_else(|_| "[]".to_owned())
                        );
                    } else {
                        for (idx, outcome) in outcomes.iter().enumerate() {
                            if !no_link {
                                let link_path = if idx == 0 {
                                    out_link.clone()
                                } else {
                                    PathBuf::from(format!("{}-{idx}", out_link.display()))
                                };
                                if let Err(e) = create_out_link(&outcome.output_path, &link_path) {
                                    eprintln!(
                                        "warning: could not create symlink '{}': {e}",
                                        link_path.display()
                                    );
                                }
                            }
                            if print_out_paths || no_link {
                                println!("{}", outcome.output_path);
                            }
                        }
                    }
                    let cached_count = outcomes.iter().filter(|o| o.was_already_valid).count();
                    let realized_count = outcomes.len().saturating_sub(cached_count);
                    if outcomes.len() > 1 {
                        let link_hint = if no_link {
                            String::new()
                        } else {
                            format!(
                                " → {}..{}-{}",
                                out_link.display(),
                                out_link.display(),
                                outcomes.len() - 1
                            )
                        };
                        if realized_count == 0 {
                            eprintln!(
                                "✓ all {} targets already in /nix/store{link_hint}",
                                outcomes.len()
                            );
                        } else if cached_count > 0 {
                            eprintln!(
                                "✓ {} targets ready ({realized_count} realized, {cached_count} already in /nix/store){link_hint}",
                                outcomes.len()
                            );
                        }
                    }
                    if stats {
                        print_eval_stats(&vm, t0);
                        let drvs_uploaded: usize = outcomes.iter().map(|o| o.drvs_uploaded).sum();
                        let srcs_uploaded: usize = outcomes.iter().map(|o| o.srcs_uploaded).sum();
                        let outs: Vec<&str> =
                            outcomes.iter().map(|o| o.output_path.as_str()).collect();
                        eprintln!(
                            "jix build: targets={} eval={:.2}ms total={:.2}ms cached_in_store={}/{} drvs_uploaded={} srcs_uploaded={} out={}",
                            outcomes.len(),
                            eval_elapsed.as_secs_f64() * 1000.0,
                            t0.elapsed().as_secs_f64() * 1000.0,
                            cached_count,
                            outcomes.len(),
                            drvs_uploaded,
                            srcs_uploaded,
                            outs.join(" "),
                        );
                    }
                    std::mem::forget(vm);
                    ExitCode::SUCCESS
                }
                Err(msg) => {
                    eprintln!("error: {msg}");
                    let failed_drv = resolved_targets
                        .first()
                        .map(|(dp, _, _)| dp.as_str())
                        .unwrap_or("");
                    log_cmd::report_build_failure(failed_drv, &msg);
                    ExitCode::FAILURE
                }
            }
        }

        Commands::Run(r) => {
            let RunCliArgs {
                target,
                cache,
                include,
                args,
            } = *r;
            let cfg = JixConfig::load();
            let db = if cache || cfg.enable_cache {
                EvalCache::open(&cache_db_path(&cfg)).ok()
            } else {
                None
            };
            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            if let Some(ref d) = db {
                vm.attach_l15_cache(d);
            }
            apply_includes(&mut vm, include);

            // Upstream `nix run` precedence: check `apps.<system>.<attr>` first!
            match nix_compat::try_run_flake_app(&mut vm, &target, &args, store_override) {
                Ok(Some(code)) => {
                    if let Some(d) = db {
                        vm.flush_l15_cache(&d);
                    }
                    std::mem::forget(vm);
                    return code;
                }
                Ok(None) => {}
                Err(msg) => {
                    eprintln!("error: {msg}");
                    std::mem::forget(vm);
                    return ExitCode::FAILURE;
                }
            }

            let val = match eval_build_target(&mut vm, Some(&target), None) {
                Ok(v) => v,
                Err(e) => {
                    diagnostics::render_error(&vm, &e);
                    return ExitCode::FAILURE;
                }
            };
            let (drv_path, out_path, main_prog) = match extract_drv_paths(&mut vm, val) {
                Ok(t) => t,
                Err(msg) => {
                    eprintln!("error: {msg}");
                    return ExitCode::FAILURE;
                }
            };
            if let Some(d) = db {
                vm.flush_l15_cache(&d);
            }
            let outcome = match build_derivation_with_store(
                &vm,
                &drv_path,
                "out",
                &out_path,
                store_override,
                true,
            ) {
                Ok(o) => o,
                Err(msg) => {
                    eprintln!("error: {msg}");
                    return ExitCode::FAILURE;
                }
            };

            let bin_dir = PathBuf::from(&outcome.output_path).join("bin");
            let exe = if let Some(ref prog) = main_prog
                && bin_dir.join(prog).exists()
            {
                bin_dir.join(prog)
            } else if let Ok(mut rd) = std::fs::read_dir(&bin_dir)
                && let Some(Ok(first)) = rd.next()
            {
                first.path()
            } else {
                eprintln!(
                    "error: cannot find executable in '{}' (hint: {:?})",
                    bin_dir.display(),
                    main_prog
                );
                return ExitCode::FAILURE;
            };

            std::mem::forget(vm);
            match Command::new(&exe).args(&args).status() {
                Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
                Err(e) => {
                    eprintln!("error: failed to execute '{}': {e}", exe.display());
                    ExitCode::FAILURE
                }
            }
        }

        Commands::Shell(s) => {
            let ShellCliArgs {
                targets,
                command,
                cache,
                include,
            } = *s;
            let cfg = JixConfig::load();
            let db = if cache || cfg.enable_cache {
                EvalCache::open(&cache_db_path(&cfg)).ok()
            } else {
                None
            };
            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            if let Some(ref d) = db {
                vm.attach_l15_cache(d);
            }
            apply_includes(&mut vm, include);

            let mut bin_dirs = Vec::new();
            for t in &targets {
                let val = match eval_build_target(&mut vm, Some(t), None) {
                    Ok(v) => v,
                    Err(e) => {
                        diagnostics::render_error(&vm, &e);
                        return ExitCode::FAILURE;
                    }
                };
                let (drv_path, out_path, _) = match extract_drv_paths(&mut vm, val) {
                    Ok(x) => x,
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        return ExitCode::FAILURE;
                    }
                };
                match build_derivation_with_store(
                    &vm,
                    &drv_path,
                    "out",
                    &out_path,
                    store_override,
                    true,
                ) {
                    Ok(o) => bin_dirs.push(PathBuf::from(o.output_path).join("bin")),
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            if let Some(d) = db {
                vm.flush_l15_cache(&d);
            }
            std::mem::forget(vm);
            run_shell_with_bins(&bin_dirs, command)
        }

        Commands::Develop(d) => {
            let DevelopCliArgs {
                target,
                packages,
                command,
                ignore_environment,
                keep,
                unset,
                cache,
                daemon,
                include,
            } = *d;
            let cfg = JixConfig::load();
            let use_cache = cache || cfg.enable_cache;
            let opt_pairs = to_pairs(&cli_options);
            let ov_pairs = to_pairs(&cli_override_inputs);
            let arg_pairs = to_pairs(&nix_args);
            let argstr_pairs = to_pairs(&nix_argstrs);
            match devenv::compute_dev_env(
                target.as_deref(),
                &packages,
                use_cache,
                daemon,
                &cfg,
                &cache_db_path(&cfg),
                store_override,
                &opt_pairs,
                &ov_pairs,
                &include,
                &arg_pairs,
                &argstr_pairs,
                cli_impure,
                extract_drv_paths,
                apply_cli_overrides_pairs,
                apply_includes,
            ) {
                Ok(res) => run_dev_shell(&res, command, ignore_environment, &keep, &unset),
                Err(msg) => {
                    eprintln!("error: {msg}");
                    ExitCode::FAILURE
                }
            }
        }

        Commands::PrintDevEnv(p) => {
            let PrintDevEnvCliArgs {
                target,
                packages,
                json,
                cache,
                daemon,
                stats,
                include,
            } = *p;
            let t0 = std::time::Instant::now();
            let cfg = JixConfig::load();
            let use_cache = cache || cfg.enable_cache;
            let opt_pairs = to_pairs(&cli_options);
            let ov_pairs = to_pairs(&cli_override_inputs);
            let arg_pairs = to_pairs(&nix_args);
            let argstr_pairs = to_pairs(&nix_argstrs);
            match devenv::compute_dev_env(
                target.as_deref(),
                &packages,
                use_cache,
                daemon,
                &cfg,
                &cache_db_path(&cfg),
                store_override,
                &opt_pairs,
                &ov_pairs,
                &include,
                &arg_pairs,
                &argstr_pairs,
                cli_impure,
                extract_drv_paths,
                apply_cli_overrides_pairs,
                apply_includes,
            ) {
                Ok(res) => {
                    if json {
                        println!("{}", res.render_nix_json());
                    } else {
                        print!("{}", res.bash_script);
                    }
                    if stats {
                        eprintln!(
                            "jix print-dev-env: {:.2}ms ({})",
                            t0.elapsed().as_secs_f64() * 1000.0,
                            if res.from_cache {
                                "L2 CACHE HIT"
                            } else {
                                "evaluated"
                            }
                        );
                    }
                    ExitCode::SUCCESS
                }
                Err(msg) => {
                    eprintln!("error: {msg}");
                    ExitCode::FAILURE
                }
            }
        }

        Commands::DirenvRc => {
            print!("{}", devenv::direnv_rc_snippet());
            ExitCode::SUCCESS
        }

        Commands::Completions { shell } => completions::run_completions(shell, &mut Cli::command()),

        Commands::CompleteAttr { prefix } => completions::run_complete_attr(&prefix),

        Commands::Daemon { action } => {
            #[cfg(not(unix))]
            {
                let _ = action;
                eprintln!("error: jix daemon requires Unix domain sockets");
                return ExitCode::FAILURE;
            }
            #[cfg(unix)]
            {
                let cfg = JixConfig::load();
                match action {
                    DaemonCommands::Start {
                        foreground,
                        prewarm,
                        prewarm_flake,
                        max_rss_mb,
                        idle_timeout,
                        metrics_listen,
                        socket,
                    } => {
                        let sock = socket.unwrap_or_else(eval_daemon::default_socket_path);
                        let effective_metrics =
                            metrics_listen.or_else(|| cfg.metrics_listen.clone());
                        if foreground {
                            match eval_daemon::unix::run_server_with_metrics(
                                &sock,
                                prewarm,
                                prewarm_flake,
                                max_rss_mb,
                                idle_timeout,
                                effective_metrics,
                                &cache_db_path(&cfg),
                                apply_cli_overrides_pairs,
                                apply_includes,
                                apply_cli_func_args_pairs,
                                extract_drv_paths,
                            ) {
                                Ok(()) => ExitCode::SUCCESS,
                                Err(e) => {
                                    eprintln!("error: {e}");
                                    ExitCode::FAILURE
                                }
                            }
                        } else {
                            let exe = match std::env::current_exe() {
                                Ok(e) => e,
                                Err(e) => {
                                    eprintln!("error: {e}");
                                    return ExitCode::FAILURE;
                                }
                            };
                            let mut cmd = Command::new(exe);
                            cmd.args([
                                "daemon",
                                "start",
                                "--foreground",
                                "--max-rss-mb",
                                &max_rss_mb.to_string(),
                                "--idle-timeout",
                                &idle_timeout.to_string(),
                                "--socket",
                            ])
                            .arg(&sock);
                            if prewarm {
                                cmd.arg("--prewarm");
                            }
                            if let Some(ref fref) = prewarm_flake {
                                cmd.args(["--prewarm-flake", fref]);
                            }
                            if let Some(ref ml) = effective_metrics {
                                cmd.args(["--metrics-listen", ml]);
                            }
                            cmd.stdin(std::process::Stdio::null())
                                .stdout(std::process::Stdio::null())
                                .stderr(std::process::Stdio::null());
                            match cmd.spawn() {
                                Ok(child) => {
                                    // Wait briefly for socket readiness
                                    for _ in 0..50 {
                                        if eval_daemon::unix::send_request(
                                            &sock,
                                            &eval_daemon::DaemonRequest::Ping,
                                        )
                                        .is_ok()
                                        {
                                            println!(
                                                "jix daemon started (pid={}, socket={})",
                                                child.id(),
                                                sock.display()
                                            );
                                            return ExitCode::SUCCESS;
                                        }
                                        std::thread::sleep(std::time::Duration::from_millis(20));
                                    }
                                    println!(
                                        "jix daemon spawned (pid={}, socket={})",
                                        child.id(),
                                        sock.display()
                                    );
                                    ExitCode::SUCCESS
                                }
                                Err(e) => {
                                    eprintln!("error: failed to spawn daemon: {e}");
                                    ExitCode::FAILURE
                                }
                            }
                        }
                    }
                    DaemonCommands::Stop { socket } => {
                        let sock = socket.unwrap_or_else(eval_daemon::default_socket_path);
                        match eval_daemon::unix::send_request(
                            &sock,
                            &eval_daemon::DaemonRequest::Shutdown,
                        ) {
                            Ok(_) => {
                                println!("jix daemon stopped ({})", sock.display());
                                ExitCode::SUCCESS
                            }
                            Err(e) => {
                                eprintln!("jix daemon not running: {e}");
                                ExitCode::FAILURE
                            }
                        }
                    }
                    DaemonCommands::Status { socket } => {
                        let sock = socket.unwrap_or_else(eval_daemon::default_socket_path);
                        match eval_daemon::unix::send_request(
                            &sock,
                            &eval_daemon::DaemonRequest::Ping,
                        ) {
                            Ok(eval_daemon::DaemonResponse::Pong {
                                pid,
                                uptime_secs,
                                requests_served,
                                chunks_loaded,
                                cached_imports,
                                cached_flakes,
                                rss_mb,
                                arena_mb,
                                max_rss_mb,
                                vm_recycles,
                            }) => {
                                println!("jix daemon: RUNNING");
                                println!("  socket:         {}", sock.display());
                                println!("  pid:            {pid}");
                                println!("  uptime:         {uptime_secs}s");
                                println!("  requests:       {requests_served}");
                                println!(
                                    "  memory:         {rss_mb:.1} MiB RSS / {arena_mb:.1} MiB arena (auto-recycle cap: {})",
                                    if max_rss_mb == 0 {
                                        "off".to_owned()
                                    } else {
                                        format!("{max_rss_mb} MiB, recycled {vm_recycles}x")
                                    }
                                );
                                println!("  cached imports: {cached_imports}");
                                println!("  cached flakes:  {cached_flakes}");
                                println!("  chunks in RAM:  {chunks_loaded}");
                                if let Ok(eval_daemon::DaemonResponse::Metrics { snapshot }) =
                                    eval_daemon::unix::send_request(
                                        &sock,
                                        &eval_daemon::DaemonRequest::Metrics,
                                    )
                                {
                                    if let Some(url) = snapshot.metrics_url {
                                        println!("  metrics:        {url}");
                                    }
                                    println!(
                                        "  cache hits:     warm_ram={} l15_bc={} l15_rd={} l2={} (invalidations={}, compactions={})",
                                        snapshot.cache_hits_total.warm_ram,
                                        snapshot.cache_hits_total.l15_bc,
                                        snapshot.cache_hits_total.l15_rd,
                                        snapshot.cache_hits_total.l2,
                                        snapshot.local_invalidations_total,
                                        snapshot.l15_compactions_total,
                                    );
                                }
                                ExitCode::SUCCESS
                            }
                            Ok(_) => ExitCode::SUCCESS,
                            Err(_) => {
                                println!("jix daemon: STOPPED ({})", sock.display());
                                ExitCode::FAILURE
                            }
                        }
                    }
                }
            }
        }

        Commands::WhyRebuild(wr) => why_rebuild::run_why_rebuild(
            *wr,
            cli_offline,
            store_override,
            &to_pairs(&cli_options),
            &to_pairs(&cli_override_inputs),
            &to_pairs(&nix_args),
            &to_pairs(&nix_argstrs),
            show_trace,
            eval_build_target,
            extract_drv_paths,
            apply_cli_overrides_pairs,
            apply_includes,
        ),

        Commands::DrvDiff(dd) => {
            let DrvDiffCliArgs {
                target_a,
                target_b,
                expr_a,
                expr_b,
                max_depth,
                include,
            } = *dd;
            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            apply_includes(&mut vm, include);

            let resolve_side =
                |vm: &mut Vm, target: Option<&str>, expr: Option<&str>| -> Result<String, String> {
                    if let Some(t) = target
                        && t.starts_with("/nix/store/")
                        && t.ends_with(".drv")
                    {
                        return Ok(t.to_owned());
                    }
                    let val = eval_build_target(vm, target, expr).map_err(|e| e.to_string())?;
                    let (drv, _, _) = extract_drv_paths(vm, val)?;
                    Ok(drv)
                };

            let da = match resolve_side(&mut vm, target_a.as_deref(), expr_a.as_deref()) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("error evaluating first target: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let db_path = match resolve_side(&mut vm, target_b.as_deref(), expr_b.as_deref()) {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("error evaluating second target: {e}");
                    return ExitCode::FAILURE;
                }
            };

            match diff_derivations(&vm, &da, &db_path, max_depth) {
                Ok(out) => {
                    print!("{out}");
                    std::mem::forget(vm);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }

        Commands::DiffClosures {
            target_a,
            target_b,
            json,
            tui,
            include,
        } => {
            let (raw_a, raw_b) = match target_b {
                Some(b) => (target_a, b),
                None => (closure_diff::DEFAULT_SYSTEM_PATH.to_owned(), target_a),
            };
            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            apply_includes(&mut vm, include);

            let (label_a, entries_a, kind_a) = match closure_diff::resolve_target_closure(
                &mut vm,
                &raw_a,
                store_override,
                eval_build_target,
                extract_drv_paths,
            ) {
                Ok(res) => res,
                Err(e) => {
                    eprintln!("error resolving first closure '{raw_a}': {e}");
                    return ExitCode::FAILURE;
                }
            };
            let (label_b, entries_b, kind_b) = match closure_diff::resolve_target_closure(
                &mut vm,
                &raw_b,
                store_override,
                eval_build_target,
                extract_drv_paths,
            ) {
                Ok(res) => res,
                Err(e) => {
                    eprintln!("error resolving second closure '{raw_b}': {e}");
                    return ExitCode::FAILURE;
                }
            };

            if kind_a != kind_b {
                let (built_arg, unbuilt_arg) =
                    if kind_a == closure_diff::ResolvedClosureKind::Runtime {
                        (&raw_a, &raw_b)
                    } else {
                        (&raw_b, &raw_a)
                    };
                eprintln!(
                    "error: cannot diff realized runtime closure '{built_arg}' against unbuilt build-time '.drv' DAG '{unbuilt_arg}'\n  hint: build '{unbuilt_arg}' first (`jix build {unbuilt_arg}`) for an exact runtime diff, or pass two `.drv` paths to compare build graphs"
                );
                std::mem::forget(vm);
                return ExitCode::FAILURE;
            }

            let report =
                closure_diff::compute_closure_diff(&label_a, &label_b, &entries_a, &entries_b);
            if tui && !json {
                let root_a = std::fs::canonicalize(&raw_a)
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| raw_a.clone());
                let root_b = std::fs::canonicalize(&raw_b)
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_else(|_| raw_b.clone());
                match tui_views::run_diff_closures_tui(
                    report.clone(),
                    &root_a,
                    &root_b,
                    store_override,
                ) {
                    Ok(true) => {
                        std::mem::forget(vm);
                        return ExitCode::SUCCESS;
                    }
                    Ok(false) => {}
                    Err(e) => {
                        eprintln!("error running diff-closures TUI: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            if json {
                match closure_diff::format_closure_diff_json(&report) {
                    Ok(s) => print!("{s}"),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            } else {
                let use_color = std::io::stdout().is_terminal();
                print!("{}", closure_diff::format_closure_diff(&report, use_color));
            }
            std::mem::forget(vm);
            ExitCode::SUCCESS
        }

        Commands::Rebuild {
            action,
            flake,
            target_host,
            darwin,
            plan,
            diff,
            cache_status,
            no_activate,
            dry_run,
            sudo,
            no_sudo,
            cache,
            daemon,
            no_link,
            out_link,
            include,
        } => {
            let cfg = JixConfig::load();
            let opts = rebuild::RebuildOptions {
                action,
                flake,
                target_host,
                darwin,
                plan,
                diff,
                cache_status,
                no_activate,
                dry_run,
                sudo,
                no_sudo,
                cache,
                daemon,
                no_link,
                out_link,
                include,
                store_override: store_override.map(str::to_owned),
                show_trace,
                cli_options: to_pairs(&cli_options),
                cli_override_inputs: to_pairs(&cli_override_inputs),
            };
            rebuild::run_rebuild(
                opts,
                &cache_db_path(&cfg),
                apply_cli_overrides_pairs,
                apply_includes,
                extract_drv_paths,
            )
        }

        Commands::Deploy(dp) => {
            let DeployCliArgs {
                hosts,
                flake,
                action,
                host_maps,
                dry_run,
                rollback_on_fail,
                health_cmd,
                darwin,
                sudo,
                no_sudo,
                cache,
                include,
            } = *dp;
            let cfg = JixConfig::load();
            let opts = deploy::DeployOptions {
                hosts,
                flake,
                action,
                host_maps,
                dry_run,
                rollback_on_fail,
                health_cmd,
                darwin,
                sudo,
                no_sudo,
                cache,
                include,
                store_override: store_override.map(str::to_owned),
                show_trace,
                cli_options: to_pairs(&cli_options),
                cli_override_inputs: to_pairs(&cli_override_inputs),
            };
            deploy::run_deploy(
                opts,
                &cache_db_path(&cfg),
                apply_cli_overrides_pairs,
                apply_includes,
                extract_drv_paths,
            )
        }

        Commands::Fleet { action } => match *action {
            FleetCommands::Eval { common, json } => fleet::run_fleet_eval(
                &common.into_fleet_args(),
                json,
                store_override,
                &cli_options,
                &cli_override_inputs,
                apply_cli_overrides,
                apply_includes,
                cache_db_path,
            ),
            FleetCommands::Build {
                common,
                dry_run,
                local_build,
                build_on_target,
            } => fleet::run_fleet_build(
                &common.into_fleet_args(),
                dry_run,
                local_build,
                build_on_target,
                store_override,
                &cli_options,
                &cli_override_inputs,
                apply_cli_overrides,
                apply_includes,
                cache_db_path,
            ),
            FleetCommands::Apply {
                common,
                action,
                auto_approve,
                dry_run,
                show_diff,
                local_build,
                build_on_target,
                health_cmd,
                rollback_on_fail,
                sudo,
                no_sudo,
            } => fleet::run_fleet_apply(
                &common.into_fleet_args(),
                &fleet::FleetApplyArgs {
                    action,
                    auto_approve,
                    dry_run,
                    show_diff,
                    force_local_build: local_build,
                    force_build_on_target: build_on_target,
                    health_cmd,
                    rollback_on_fail,
                    sudo,
                    no_sudo,
                },
                store_override,
                &cli_options,
                &cli_override_inputs,
                apply_cli_overrides,
                apply_includes,
                cache_db_path,
            ),
            FleetCommands::Exec {
                common,
                json,
                command,
            } => fleet::run_fleet_exec(
                &common.into_fleet_args(),
                &command,
                json,
                store_override,
                &cli_options,
                &cli_override_inputs,
                apply_cli_overrides,
                apply_includes,
                cache_db_path,
            ),
            FleetCommands::Status { common, tui, json } => fleet::run_fleet_status(
                &common.into_fleet_args(),
                tui,
                json,
                store_override,
                &cli_options,
                &cli_override_inputs,
                apply_cli_overrides,
                apply_includes,
                cache_db_path,
            ),
        },

        Commands::Profile(args) => profile::run_profile_command(
            *args,
            store_override,
            &to_pairs(&cli_options),
            &to_pairs(&cli_override_inputs),
            show_trace,
        ),

        Commands::Fmt(args) => nix_compat::run_fmt(
            *args,
            store_override,
            &to_pairs(&cli_options),
            &to_pairs(&cli_override_inputs),
            show_trace,
        ),

        Commands::PathInfo(args) => nix_compat::run_path_info(
            *args,
            store_override,
            &to_pairs(&cli_options),
            &to_pairs(&cli_override_inputs),
            show_trace,
        ),

        Commands::Hash(args) => nix_compat::run_hash(*args),

        Commands::Derivation(args) => nix_compat::run_derivation(
            *args,
            store_override,
            &to_pairs(&cli_options),
            &to_pairs(&cli_override_inputs),
            show_trace,
        ),

        Commands::Copy(args) => nix_compat::run_copy(
            *args,
            store_override,
            &to_pairs(&cli_options),
            &to_pairs(&cli_override_inputs),
            show_trace,
        ),

        Commands::Key(args) => nix_compat::run_key(*args),

        Commands::Nar(args) => nix_compat::run_nar(*args),

        Commands::Config(args) => {
            nix_compat::run_config(*args, store_override, &to_pairs(&cli_options))
        }

        Commands::Registry(args) => nix_compat::run_registry(*args),

        Commands::Generations {
            action,
            profile,
            home_manager,
            json,
            tui,
            dry_run,
        } => {
            if tui && action.is_none() && !json {
                generations::run_tui(profile.as_deref(), home_manager, dry_run, store_override)
            } else {
                match action.unwrap_or(GenerationsCommands::List) {
                    GenerationsCommands::List => {
                        if tui && !json {
                            generations::run_tui(
                                profile.as_deref(),
                                home_manager,
                                dry_run,
                                store_override,
                            )
                        } else {
                            generations::run_list(profile.as_deref(), home_manager, json)
                        }
                    }
                    GenerationsCommands::Diff { gen_a, gen_b } => generations::run_diff(
                        &gen_a,
                        &gen_b,
                        profile.as_deref(),
                        home_manager,
                        json,
                        store_override,
                    ),
                    GenerationsCommands::Rollback {
                        generation,
                        dry_run: sub_dry,
                        no_sudo,
                    } => generations::run_rollback(
                        generation,
                        dry_run || sub_dry,
                        profile.as_deref(),
                        home_manager,
                        no_sudo,
                        store_override,
                    ),
                }
            }
        }

        Commands::Which {
            cmd,
            json,
            refresh,
            update,
        } => {
            if update {
                let cfg = JixConfig::load();
                let flake = cfg.comma_flake.clone();
                if let Err(e) = which_cmd::update_comma_db(
                    &cfg,
                    &flake,
                    &cache_db_path(&cfg),
                    store_override,
                    &to_pairs(&cli_options),
                    &to_pairs(&cli_override_inputs),
                ) {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            }
            which_cmd::run_which(&cmd, json, refresh)
        }

        Commands::Comma {
            update,
            choose,
            package,
            empty_env,
            pinned,
            no_substitute,
            flake,
            include,
            cmd,
            args,
        } => {
            let cfg = JixConfig::load();
            let opts = which_cmd::CommaOptions {
                cmd,
                args,
                flake,
                package,
                choose,
                update,
                empty_env,
                pinned,
                no_substitute,
                help: false,
            };
            which_cmd::run_comma_opts(
                opts,
                &cache_db_path(&cfg),
                store_override,
                &to_pairs(&cli_options),
                &to_pairs(&cli_override_inputs),
                &include,
                show_trace,
                apply_cli_overrides_pairs,
                apply_includes,
                extract_drv_paths,
            )
        }

        Commands::CacheStatus(cs) => {
            let CacheStatusCliArgs {
                target,
                expr,
                substituters,
                json,
                include,
            } = *cs;
            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            apply_includes(&mut vm, include);

            let val = match eval_build_target(&mut vm, target.as_deref(), expr.as_deref())
                .and_then(|v| apply_cli_func_args(&mut vm, v, &nix_args, &nix_argstrs))
            {
                Ok(v) => v,
                Err(e) => {
                    diagnostics::render_error_opts(&vm, &e, show_trace);
                    return ExitCode::FAILURE;
                }
            };
            let (drv_path, _, _) = match extract_drv_paths(&mut vm, val) {
                Ok(t) => t,
                Err(msg) => {
                    eprintln!("error: {msg}");
                    return ExitCode::FAILURE;
                }
            };
            let report =
                cache_status::check_cache_status(&vm, &drv_path, store_override, &substituters);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_owned())
                );
            } else {
                cache_status::print_cache_status_report(&report);
            }
            std::mem::forget(vm);
            ExitCode::SUCCESS
        }

        Commands::EvalJobs(ej) => {
            let EvalJobsCliArgs { target, jobs } = *ej;
            let cfg = JixConfig::load();
            ci_jobs::run_eval_jobs(
                &target,
                jobs,
                store_override,
                &to_pairs(&cli_options),
                &to_pairs(&cli_override_inputs),
                &cache_db_path(&cfg),
            )
        }

        Commands::Repl { files, cache } => {
            let cfg = JixConfig::load();
            repl::run_repl(
                &files,
                cache,
                store_override,
                &to_pairs(&cli_options),
                &to_pairs(&cli_override_inputs),
                &cache_db_path(&cfg),
            )
        }

        Commands::Lsp => lsp::run_lsp(),

        Commands::Watch(w) => {
            let WatchCliArgs {
                mode,
                interval_ms,
                daemon,
                include,
            } = *w;
            let opt_pairs = to_pairs(&cli_options);
            let ov_pairs = to_pairs(&cli_override_inputs);
            match mode {
                WatchCommands::Eval {
                    target,
                    expr,
                    strict,
                    json,
                    raw,
                } => watch::run_watch(
                    watch::WatchMode::Eval { strict, json, raw },
                    target.as_deref(),
                    expr.as_deref(),
                    interval_ms,
                    daemon,
                    store_override,
                    &opt_pairs,
                    &ov_pairs,
                    &include,
                ),
                WatchCommands::Build {
                    target,
                    expr,
                    no_link,
                    out_link,
                } => watch::run_watch(
                    watch::WatchMode::Build { no_link, out_link },
                    target.as_deref(),
                    expr.as_deref(),
                    interval_ms,
                    daemon,
                    store_override,
                    &opt_pairs,
                    &ov_pairs,
                    &include,
                ),
                WatchCommands::Check {
                    flake_ref,
                    no_build,
                    jobs,
                } => watch::run_watch(
                    watch::WatchMode::Check { no_build, jobs },
                    Some(&flake_ref),
                    None,
                    interval_ms,
                    daemon,
                    store_override,
                    &opt_pairs,
                    &ov_pairs,
                    &include,
                ),
            }
        }

        Commands::WhyDepends(wd) => {
            let WhyDependsCliArgs {
                first,
                second,
                expr,
                include,
            } = *wd;
            let (target, needle) = if expr.is_some() {
                (None, first)
            } else if let Some(n) = second {
                (Some(first), n)
            } else {
                eprintln!(
                    "error: usage: `jix why-depends <target> <needle>` or `jix why-depends -E <expr> <needle>`"
                );
                return ExitCode::FAILURE;
            };
            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            apply_includes(&mut vm, include);
            let drv_path = if let Some(ref t) = target
                && t.starts_with("/nix/store/")
                && t.ends_with(".drv")
            {
                t.clone()
            } else {
                let val = match eval_build_target(&mut vm, target.as_deref(), expr.as_deref())
                    .and_then(|v| apply_cli_func_args(&mut vm, v, &nix_args, &nix_argstrs))
                {
                    Ok(v) => v,
                    Err(e) => {
                        diagnostics::render_error_opts(&vm, &e, show_trace);
                        return ExitCode::FAILURE;
                    }
                };
                match extract_drv_paths(&mut vm, val) {
                    Ok((d, _, _)) => d,
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        return ExitCode::FAILURE;
                    }
                }
            };
            match bloat::run_why_depends(&vm, &drv_path, &needle) {
                Ok(out) => {
                    print!("{out}");
                    std::mem::forget(vm);
                    ExitCode::SUCCESS
                }
                Err(msg) => {
                    eprintln!("error: {msg}");
                    ExitCode::FAILURE
                }
            }
        }

        Commands::Size {
            target,
            expr,
            top,
            tui,
            json,
            include,
        } => {
            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            apply_includes(&mut vm, include);
            let drv_or_store_path = match resolve_closure_target(
                &mut vm,
                target.as_deref(),
                expr.as_deref(),
                &nix_args,
                &nix_argstrs,
                show_trace,
            ) {
                Ok(p) => p,
                Err(code) => return code,
            };
            if tui && !json {
                match bloat::run_closure_size_tui(&vm, &drv_or_store_path, top, store_override) {
                    Ok(Some(fallback_out)) => {
                        print!("{fallback_out}");
                        std::mem::forget(vm);
                        ExitCode::SUCCESS
                    }
                    Ok(None) => {
                        std::mem::forget(vm);
                        ExitCode::SUCCESS
                    }
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        ExitCode::FAILURE
                    }
                }
            } else {
                match bloat::run_closure_size(&vm, &drv_or_store_path, top, store_override, json) {
                    Ok(out) => {
                        print!("{out}");
                        std::mem::forget(vm);
                        ExitCode::SUCCESS
                    }
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        ExitCode::FAILURE
                    }
                }
            }
        }

        Commands::Lint(l) => {
            let LintCliArgs {
                paths,
                json,
                deny_warnings,
            } = *l;
            lint::run_lint(&paths, json, deny_warnings)
        }

        Commands::Push {
            targets,
            dev,
            file,
            expr,
            to,
            endpoint,
            region,
            compression,
            secret_key_file,
            progress,
            json,
            no_truncate,
            jobs,
            dry_run,
            no_deps,
            include,
        } => {
            let cfg = JixConfig::load();
            let to_uri = match to
                .or_else(|| {
                    std::env::var("JIX_PUSH_URI")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                })
                .or_else(|| {
                    std::env::var("POG_URI")
                        .ok()
                        .filter(|s| !s.trim().is_empty())
                }) {
                Some(u) => u,
                None => {
                    eprintln!(
                        "error: no destination URI specified (pass --to <URI> or set JIX_PUSH_URI / POG_URI)"
                    );
                    return ExitCode::FAILURE;
                }
            };
            let push_opts = push::PushOptions {
                to: to_uri,
                include_deps: !no_deps,
                endpoint,
                region,
                compression,
                secret_key_file,
                dry_run,
                progress,
                json,
                no_truncate,
                jobs,
            };

            // `jix push --dev [target]`: realize the entire devShell closure and push it in one shot!
            if dev {
                let dev_target = file
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned())
                    .or_else(|| targets.first().cloned());
                let opt_pairs = to_pairs(&cli_options);
                let ov_pairs = to_pairs(&cli_override_inputs);
                let arg_pairs = to_pairs(&nix_args);
                let argstr_pairs = to_pairs(&nix_argstrs);
                let res = match devenv::compute_dev_env(
                    dev_target.as_deref(),
                    &[],
                    cfg.enable_cache,
                    false,
                    &cfg,
                    &cache_db_path(&cfg),
                    store_override,
                    &opt_pairs,
                    &ov_pairs,
                    &include,
                    &arg_pairs,
                    &argstr_pairs,
                    cli_impure,
                    extract_drv_paths,
                    apply_cli_overrides_pairs,
                    apply_includes,
                ) {
                    Ok(r) => r,
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        return ExitCode::FAILURE;
                    }
                };
                let label = dev_target.unwrap_or_else(|| {
                    std::env::current_dir()
                        .ok()
                        .and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned()))
                        .unwrap_or_else(|| "dev".to_owned())
                });
                let manifest_path = match devenv::register_dev_env_manifest(
                    &label,
                    &res.realized_store_paths,
                    store_override,
                    &cfg,
                ) {
                    Ok(p) => p,
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        return ExitCode::FAILURE;
                    }
                };
                return match push::run_push_store_roots(
                    &[manifest_path],
                    &push_opts,
                    &cfg,
                    store_override,
                ) {
                    Ok(summary) => {
                        println!("{summary}");
                        ExitCode::SUCCESS
                    }
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        ExitCode::FAILURE
                    }
                };
            }

            // Partition realized local store roots (`./result*`, `/nix/store/<hash>-<name>`) from
            // targets that need Nix evaluation (flake installables, `.nix` files, `-f`, `-E`, `.drv`).
            let mut store_roots: Vec<String> = Vec::new();
            let mut eval_targets: Vec<String> = Vec::new();
            if file.is_none() && expr.is_none() && !targets.is_empty() {
                for t in &targets {
                    if let Some(sp) = resolve_local_store_path(t) {
                        store_roots.push(sp);
                    } else {
                        eval_targets.push(t.clone());
                    }
                }
            } else {
                eval_targets = targets.clone();
            }

            // Fast path: all targets are already-realized `./result*` or `/nix/store/...` paths (zero eval!)
            if !store_roots.is_empty()
                && eval_targets.is_empty()
                && file.is_none()
                && expr.is_none()
            {
                return match push::run_push_store_roots(
                    &store_roots,
                    &push_opts,
                    &cfg,
                    store_override,
                ) {
                    Ok(summary) => {
                        println!("{summary}");
                        ExitCode::SUCCESS
                    }
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        ExitCode::FAILURE
                    }
                };
            }

            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            apply_includes(&mut vm, include);

            let mut drvs_to_push: Vec<(String, String, String)> = Vec::new();
            if let Some(ref fpath) = file {
                let root = match eval_file_root(&mut vm, fpath, &nix_args, &nix_argstrs) {
                    Ok(v) => v,
                    Err(e) => {
                        diagnostics::render_error_opts(&vm, &e, show_trace);
                        return ExitCode::FAILURE;
                    }
                };
                if eval_targets.is_empty() {
                    if let Err(msg) =
                        collect_build_targets_from_value(&mut vm, root, &mut drvs_to_push, 0)
                    {
                        eprintln!("error: {msg}");
                        return ExitCode::FAILURE;
                    }
                } else {
                    for attr in &eval_targets {
                        let (attr_base, out_spec) = jix_vm::split_output_spec(attr);
                        let sub = match select_dotted_attr(&mut vm, root, attr_base) {
                            Ok(v) => v,
                            Err(msg) => {
                                eprintln!("error: {msg}");
                                return ExitCode::FAILURE;
                            }
                        };
                        if let Err(msg) = collect_build_targets_with_outputs(
                            &mut vm,
                            sub,
                            &out_spec,
                            &mut drvs_to_push,
                            0,
                        ) {
                            eprintln!("error: {attr}: {msg}");
                            return ExitCode::FAILURE;
                        }
                    }
                }
            } else if eval_targets.is_empty() {
                let val = match eval_build_target(&mut vm, None, expr.as_deref())
                    .and_then(|v| apply_cli_func_args(&mut vm, v, &nix_args, &nix_argstrs))
                {
                    Ok(v) => v,
                    Err(e) => {
                        diagnostics::render_error_opts(&vm, &e, show_trace);
                        return ExitCode::FAILURE;
                    }
                };
                if let Err(msg) =
                    collect_build_targets_from_value(&mut vm, val, &mut drvs_to_push, 0)
                {
                    eprintln!("error: {msg}");
                    return ExitCode::FAILURE;
                }
            } else {
                for t in &eval_targets {
                    let (base, out_spec) = jix_vm::split_output_spec(t);
                    if base.starts_with("/nix/store/") && base.ends_with(".drv") {
                        if let Err(msg) =
                            collect_drv_path_with_outputs(&vm, base, &out_spec, &mut drvs_to_push)
                        {
                            eprintln!("error: {t}: {msg}");
                            return ExitCode::FAILURE;
                        }
                    } else {
                        let val = match eval_build_target(&mut vm, Some(base), None)
                            .and_then(|v| apply_cli_func_args(&mut vm, v, &nix_args, &nix_argstrs))
                        {
                            Ok(v) => v,
                            Err(e) => {
                                diagnostics::render_error_opts(&vm, &e, show_trace);
                                return ExitCode::FAILURE;
                            }
                        };
                        if let Err(msg) = collect_build_targets_with_outputs(
                            &mut vm,
                            val,
                            &out_spec,
                            &mut drvs_to_push,
                            0,
                        ) {
                            eprintln!("error: {t}: {msg}");
                            return ExitCode::FAILURE;
                        }
                    }
                }
            }

            // If we have a single `.drv` and no extra local store roots, keep `run_push` direct path
            if drvs_to_push.len() == 1 && store_roots.is_empty() {
                let res = push::run_push(&vm, &drvs_to_push[0].0, &push_opts);
                return match res {
                    Ok(summary) => {
                        println!("{summary}");
                        std::mem::forget(vm);
                        ExitCode::SUCCESS
                    }
                    Err(msg) => {
                        eprintln!("error: {msg}");
                        ExitCode::FAILURE
                    }
                };
            }

            // Combine all evaluated derivation outputs + local store roots into one unified push
            let mut combined_roots = store_roots;
            for (dp, _out_name, out_path) in &drvs_to_push {
                if !out_path.is_empty() && Path::new(out_path).exists() {
                    combined_roots.push(out_path.clone());
                } else if let Ok(parsed) = jix_vm::load_drv(&vm, dp) {
                    for (_, (op, _, _)) in parsed.outputs {
                        if !op.is_empty() {
                            combined_roots.push(op);
                        }
                    }
                }
            }
            match push::run_push_store_roots(
                &combined_roots,
                &push_opts,
                &vm.config,
                store_override,
            ) {
                Ok(summary) => {
                    println!("{summary}");
                    std::mem::forget(vm);
                    ExitCode::SUCCESS
                }
                Err(msg) => {
                    eprintln!("error: {msg}");
                    ExitCode::FAILURE
                }
            }
        }

        Commands::Log {
            target,
            tail,
            raw,
            tui,
            daemon,
            include,
        } => log_cmd::run_log(
            target.as_deref(),
            tail,
            raw,
            tui,
            daemon,
            store_override,
            &to_pairs(&cli_options),
            &to_pairs(&cli_override_inputs),
            &include,
            eval_build_target,
            extract_drv_paths,
            apply_cli_overrides_pairs,
            apply_includes,
        ),

        Commands::Search {
            query,
            flake,
            limit,
            json,
            tui,
            refresh,
            include,
        } => {
            let joined = query.join(" ");
            search::run_search(
                &joined,
                &flake,
                limit,
                json,
                refresh,
                tui,
                store_override,
                &to_pairs(&cli_options),
                &to_pairs(&cli_override_inputs),
                &include,
                apply_cli_overrides_pairs,
                apply_includes,
            )
        }

        Commands::Gc {
            analyze,
            tui,
            keep_generations,
            older_than,
            dry_run,
            no_gc,
            json,
        } => gc_cmd::run_gc(gc_cmd::GcOptions {
            analyze,
            keep_generations,
            older_than,
            dry_run,
            no_gc,
            json,
            tui,
            store_override: store_override.map(str::to_owned),
        }),

        Commands::Edit {
            target,
            print,
            daemon,
            include,
        } => edit::run_edit(
            &target,
            print,
            daemon,
            store_override,
            &to_pairs(&cli_options),
            &to_pairs(&cli_override_inputs),
            &include,
            apply_cli_overrides_pairs,
            apply_includes,
        ),

        Commands::Store { action } => match *action {
            StoreCommands::Roots { json } => gc_cmd::run_store_roots(json, store_override),
            StoreCommands::Add { path, mode, name } => nix_compat::run_store_add(
                &path,
                &mode,
                name.as_deref(),
                store_override,
                &to_pairs(&cli_options),
            ),
            StoreCommands::AddFile { path, name } => nix_compat::run_store_add(
                &path,
                "flat",
                name.as_deref(),
                store_override,
                &to_pairs(&cli_options),
            ),
            StoreCommands::Delete {
                paths,
                ignore_liveness,
            } => nix_compat::run_store_delete(
                &paths,
                ignore_liveness,
                store_override,
                &to_pairs(&cli_options),
            ),
            StoreCommands::Gc { dry_run, json } => gc_cmd::run_gc(gc_cmd::GcOptions {
                analyze: false,
                keep_generations: None,
                older_than: None,
                dry_run,
                no_gc: false,
                json,
                tui: false,
                store_override: store_override.map(str::to_owned),
            }),
            StoreCommands::DiffClosures { from, to, json } => {
                let cfg = JixConfig::load();
                match closure_diff::diff_store_closures(&from, &to, store_override, &cfg) {
                    Ok(report) => {
                        if json {
                            match closure_diff::format_closure_diff_json(&report) {
                                Ok(s) => println!("{s}"),
                                Err(e) => {
                                    eprintln!("error: {e}");
                                    return ExitCode::FAILURE;
                                }
                            }
                        } else {
                            let color = std::io::stdout().is_terminal();
                            print!("{}", closure_diff::format_closure_diff(&report, color));
                        }
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        ExitCode::FAILURE
                    }
                }
            }
            StoreCommands::DumpPath { path } => nix_compat::run_nar(nix_compat::NarCliArgs {
                action: nix_compat::NarCommands::Pack { path },
            }),
            StoreCommands::Cat { path } => match std::fs::read(&path) {
                Ok(bytes) => {
                    use std::io::Write as _;
                    let _ = std::io::stdout().write_all(&bytes);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("error: cannot read '{}': {e}", path.display());
                    ExitCode::FAILURE
                }
            },
            StoreCommands::Ls {
                path,
                recursive,
                long,
                json,
            } => nix_compat::run_nar(nix_compat::NarCliArgs {
                action: nix_compat::NarCommands::Ls {
                    nar: path,
                    path: "/".to_owned(),
                    recursive,
                    long,
                    json,
                },
            }),
            StoreCommands::Sign {
                key_file,
                recursive,
                paths,
            } => nix_compat::run_store_sign(
                &key_file,
                &paths,
                recursive,
                store_override,
                &to_pairs(&cli_options),
            ),
            StoreCommands::Verify {
                recursive,
                sigs_needed,
                trusted_public_keys,
                no_contents,
                no_trust,
                paths,
            } => nix_compat::run_store_verify(
                &paths,
                recursive,
                sigs_needed,
                &trusted_public_keys,
                no_contents,
                no_trust,
                store_override,
                &to_pairs(&cli_options),
            ),
            StoreCommands::PrefetchFile {
                url,
                name,
                expected_hash,
                unpack,
                json,
            } => nix_compat::run_store_prefetch_file(
                &url,
                name.as_deref(),
                expected_hash.as_deref(),
                unpack,
                json,
                store_override,
                &to_pairs(&cli_options),
            ),
            StoreCommands::PathFromHashPart { hash_part } => {
                nix_compat::run_store_path_from_hash_part(
                    &hash_part,
                    store_override,
                    &to_pairs(&cli_options),
                )
            }
            StoreCommands::Optimise => {
                nix_compat::run_store_optimise(store_override, &to_pairs(&cli_options))
            }
        },

        Commands::Cache { action } => {
            let cfg = JixConfig::load();
            let db_path = cache_db_path(&cfg);
            let cache = match EvalCache::open(&db_path) {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("error: failed opening cache '{}': {e}", db_path.display());
                    return ExitCode::FAILURE;
                }
            };
            let codec_ver = jix_ir::BYTECODE_CODEC_VERSION;
            match *action {
                CacheCommands::Info { json } => match cache.l15_stats(codec_ver) {
                    Ok(stats) => {
                        if json {
                            if let Ok(s) = serde_json::to_string_pretty(&stats) {
                                println!("{s}");
                            }
                        } else {
                            println!("jix cache info");
                            println!("  cache_dir:        {}", stats.cache_dir);
                            println!("  codec_version:    v{}", stats.codec_version);
                            println!(
                                "  l15_db_size:      {:.2} MiB ({})",
                                stats.db_size_bytes as f64 / (1024.0 * 1024.0),
                                stats.db_path
                            );
                            println!(
                                "  l15_bytecode:     {} entries ({:.2} MiB)",
                                stats.bytecode_entries,
                                stats.bytecode_bytes as f64 / (1024.0 * 1024.0)
                            );
                            println!(
                                "  l15_readdir:      {} entries ({:.2} MiB)",
                                stats.readdir_entries,
                                stats.readdir_bytes as f64 / (1024.0 * 1024.0)
                            );
                            println!("  l15_store_roots:  {}", stats.store_roots.len());
                            for r in stats.store_roots.iter().take(10) {
                                println!("    - {r}");
                            }
                            if stats.store_roots.len() > 10 {
                                println!("    ... and {} more", stats.store_roots.len() - 10);
                            }
                            println!("  l2_entries:       {}", stats.l2_entries);
                            println!("  flake_sources:    {}", stats.flake_sources);
                        }
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("error: failed inspecting cache: {e}");
                        ExitCode::FAILURE
                    }
                },
                CacheCommands::Export {
                    output,
                    filter,
                    flake,
                    input,
                    json,
                } => {
                    let effective_filter = if filter.is_some() {
                        filter
                    } else if flake.is_some() || input.is_some() {
                        let flake_ref = flake.as_deref().unwrap_or(".");
                        let input_name = input.as_deref().unwrap_or("nixpkgs");
                        let mut vm = Vm::new();
                        match inspect_flake_metadata(&mut vm, flake_ref) {
                            Ok(meta) => {
                                let found = meta
                                    .inputs
                                    .into_iter()
                                    .find(|(n, _)| n == input_name)
                                    .map(|(_, p)| p.display().to_string());
                                std::mem::forget(vm);
                                match found {
                                    Some(p) => Some(p),
                                    None => {
                                        eprintln!(
                                            "error: flake '{flake_ref}' has no locked input named '{input_name}'"
                                        );
                                        return ExitCode::FAILURE;
                                    }
                                }
                            }
                            Err(e) => {
                                diagnostics::render_error_opts(&vm, &e, show_trace);
                                return ExitCode::FAILURE;
                            }
                        }
                    } else {
                        None
                    };
                    match cache.export_l15_bundle(&output, codec_ver, effective_filter.as_deref()) {
                        Ok(stats) => {
                            if json {
                                if let Ok(s) = serde_json::to_string_pretty(&stats) {
                                    println!("{s}");
                                }
                            } else {
                                println!(
                                    "jix cache export -> {} (v{}, {} bytecode + {} readDir entries, {:.2} MiB{})",
                                    stats.path,
                                    stats.codec_version,
                                    stats.bytecode_entries,
                                    stats.readdir_entries,
                                    stats.bytes_written as f64 / (1024.0 * 1024.0),
                                    if stats.compressed_gzip { ", gzip" } else { "" },
                                );
                            }
                            ExitCode::SUCCESS
                        }
                        Err(e) => {
                            eprintln!("error: failed exporting L1.5 cache: {e}");
                            ExitCode::FAILURE
                        }
                    }
                }
                CacheCommands::Gc {
                    dry_run,
                    max_size_mb,
                    json,
                } => {
                    let max_bytes = match max_size_mb {
                        Some(0) => None,
                        Some(mb) => Some(mb.saturating_mul(1024 * 1024)),
                        None => (cfg.l15_max_bytes > 0).then_some(cfg.l15_max_bytes),
                    };
                    let empty_protect = std::collections::BTreeSet::new();
                    match cache.gc_l15_and_l2_with_policy(
                        dry_run,
                        Some(codec_ver),
                        max_bytes,
                        &empty_protect,
                    ) {
                        Ok(mut stats) => {
                            if !dry_run && let Ok(after) = cache.compact_db() {
                                stats.db_size_after_bytes = after;
                            }
                            if json {
                                if let Ok(s) = serde_json::to_string_pretty(&stats) {
                                    println!("{s}");
                                }
                            } else {
                                let mode = if dry_run { " --dry-run" } else { "" };
                                let before_mb =
                                    stats.db_size_before_bytes as f64 / (1024.0 * 1024.0);
                                let after_mb = stats.db_size_after_bytes as f64 / (1024.0 * 1024.0);
                                println!("jix cache gc{mode}");
                                println!("  dead_store_roots:  {}", stats.dead_store_roots);
                                println!(
                                    "  stale_codec_blobs: {} removed",
                                    stats.stale_codec_removed
                                );
                                println!("  lru_roots_evicted: {}", stats.lru_roots_evicted);
                                println!("  l15_bytecode:      {} removed", stats.bytecode_removed);
                                println!("  l15_readdir:       {} removed", stats.readdir_removed);
                                println!("  l2_entries:        {} removed", stats.l2_removed);
                                println!(
                                    "  l15_db_size:       {before_mb:.2} MiB -> {after_mb:.2} MiB"
                                );
                            }
                            ExitCode::SUCCESS
                        }
                        Err(e) => {
                            eprintln!("error: failed pruning cache: {e}");
                            ExitCode::FAILURE
                        }
                    }
                }
                CacheCommands::Import { source, json } => {
                    let bytes = if source.starts_with("http://") || source.starts_with("https://") {
                        match jix_vm::http::get_bytes(
                            &source,
                            &[],
                            Some(std::time::Duration::from_secs(120)),
                        ) {
                            Ok(r) if (200..300).contains(&r.status) => r.body,
                            Ok(r) => {
                                eprintln!(
                                    "error: failed downloading L1.5 cache bundle '{}': HTTP {}",
                                    source, r.status
                                );
                                return ExitCode::FAILURE;
                            }
                            Err(e) => {
                                eprintln!(
                                    "error: failed downloading L1.5 cache bundle '{source}': {e}"
                                );
                                return ExitCode::FAILURE;
                            }
                        }
                    } else {
                        let p = source.strip_prefix("file://").unwrap_or(source.as_str());
                        match std::fs::read(p) {
                            Ok(b) => b,
                            Err(e) => {
                                eprintln!("error: failed reading L1.5 bundle '{p}': {e}");
                                return ExitCode::FAILURE;
                            }
                        }
                    };
                    match cache.import_l15_bundle_bytes(&bytes, codec_ver) {
                        Ok(stats) => {
                            if json {
                                if let Ok(s) = serde_json::to_string_pretty(&stats) {
                                    println!("{s}");
                                }
                            } else if stats.skipped_version_mismatch {
                                eprintln!(
                                    "jix cache import: skipped bundle (codec v{} != expected v{})",
                                    stats.bundle_codec_version, stats.expected_codec_version
                                );
                            } else {
                                println!(
                                    "jix cache import <- {} (v{}, {} bytecode + {} readDir entries merged)",
                                    source,
                                    stats.bundle_codec_version,
                                    stats.bytecode_imported,
                                    stats.readdir_imported,
                                );
                            }
                            ExitCode::SUCCESS
                        }
                        Err(e) => {
                            eprintln!("error: failed importing L1.5 cache: {e}");
                            ExitCode::FAILURE
                        }
                    }
                }
            }
        }

        Commands::Flake { action } => {
            let cfg = JixConfig::load();
            match *action {
                FlakeCommands::Show {
                    flake_ref,
                    all_systems,
                    legacy,
                    json,
                } => {
                    let mut vm = Vm::new();
                    apply_cli_overrides(
                        &mut vm,
                        store_override,
                        &cli_options,
                        &cli_override_inputs,
                    );
                    match format_flake_show_opts(&mut vm, &flake_ref, all_systems, legacy) {
                        Ok(res) => {
                            if json {
                                println!(
                                    "{}",
                                    serde_json::to_string_pretty(&res.json).unwrap_or_default()
                                );
                            } else {
                                println!("{}", res.tree);
                            }
                            std::mem::forget(vm);
                            ExitCode::SUCCESS
                        }
                        Err(e) => {
                            diagnostics::render_error_opts(&vm, &e, show_trace);
                            ExitCode::FAILURE
                        }
                    }
                }
                FlakeCommands::Metadata { flake_ref, json } => {
                    let mut vm = Vm::new();
                    apply_cli_overrides(
                        &mut vm,
                        store_override,
                        &cli_options,
                        &cli_override_inputs,
                    );
                    match inspect_flake_metadata(&mut vm, &flake_ref) {
                        Ok(meta) => {
                            if json {
                                let inputs_map: BTreeMap<String, String> = meta
                                    .inputs
                                    .into_iter()
                                    .map(|(k, p)| (k, p.display().to_string()))
                                    .collect();
                                println!(
                                    "{}",
                                    serde_json::to_string_pretty(&serde_json::json!({
                                        "resolvedUrl": format!("path:{}", meta.resolved_path.display()),
                                        "path": meta.resolved_path.display().to_string(),
                                        "originalUrl": meta.original_ref,
                                        "description": meta.description,
                                        "revision": meta.rev,
                                        "narHash": meta.nar_hash,
                                        "inputs": inputs_map,
                                    }))
                                    .unwrap_or_default()
                                );
                            } else {
                                println!("Resolved URL:  path:{}", meta.resolved_path.display());
                                println!("Original ref:  {}", meta.original_ref);
                                if let Some(desc) = meta.description {
                                    println!("Description:   {desc}");
                                }
                                if let Some(rev) = meta.rev {
                                    println!("Revision:      {rev}");
                                }
                                if let Some(nh) = meta.nar_hash {
                                    println!("NAR Hash:      {nh}");
                                }
                                if !meta.inputs.is_empty() {
                                    println!("Inputs:");
                                    for (name, path) in meta.inputs {
                                        println!("  - {name}: {}", path.display());
                                    }
                                }
                            }
                            std::mem::forget(vm);
                            ExitCode::SUCCESS
                        }
                        Err(e) => {
                            diagnostics::render_error_opts(&vm, &e, show_trace);
                            ExitCode::FAILURE
                        }
                    }
                }
                FlakeCommands::Init { template } => nix_compat::run_flake_template(
                    &template,
                    Path::new("."),
                    false,
                    store_override,
                    &to_pairs(&cli_options),
                    &to_pairs(&cli_override_inputs),
                    show_trace,
                ),
                FlakeCommands::New { dest, template } => nix_compat::run_flake_template(
                    &template,
                    &dest,
                    true,
                    store_override,
                    &to_pairs(&cli_options),
                    &to_pairs(&cli_override_inputs),
                    show_trace,
                ),
                FlakeCommands::Prefetch { flake_ref, json } => nix_compat::run_flake_prefetch(
                    &flake_ref,
                    json,
                    store_override,
                    &to_pairs(&cli_options),
                    &to_pairs(&cli_override_inputs),
                    show_trace,
                ),
                FlakeCommands::PrefetchInputs { flake_ref } => {
                    nix_compat::run_flake_prefetch_inputs(
                        &flake_ref,
                        store_override,
                        &to_pairs(&cli_options),
                        &to_pairs(&cli_override_inputs),
                        show_trace,
                    )
                }
                FlakeCommands::Clone { flake_ref, dest } => nix_compat::run_flake_clone(
                    &flake_ref,
                    &dest,
                    store_override,
                    &to_pairs(&cli_options),
                    &to_pairs(&cli_override_inputs),
                    show_trace,
                ),
                FlakeCommands::Check {
                    flake_ref,
                    no_build,
                    all_systems,
                    keep_going,
                    json,
                    checks_only,
                    only,
                    jobs,
                } => ci_jobs::run_flake_check(
                    &flake_ref,
                    &ci_jobs::FlakeCheckOptions {
                        no_build,
                        all_systems,
                        jobs,
                        json,
                        keep_going,
                        only: if checks_only {
                            Some(vec!["checks".to_owned()])
                        } else {
                            only
                        },
                    },
                    store_override,
                    &to_pairs(&cli_options),
                    &to_pairs(&cli_override_inputs),
                    &cache_db_path(&cfg),
                ),
                FlakeCommands::Archive {
                    flake_ref,
                    to,
                    endpoint,
                    region,
                    compression,
                    secret_key_file,
                    dry_run,
                    json,
                    progress,
                    jobs,
                } => {
                    let mut vm = Vm::new();
                    apply_cli_overrides(
                        &mut vm,
                        store_override,
                        &cli_options,
                        &cli_override_inputs,
                    );
                    let code = flake_archive::run_flake_archive(
                        &mut vm,
                        &flake_archive::FlakeArchiveOptions {
                            flake_ref,
                            to,
                            endpoint,
                            region,
                            compression,
                            secret_key_file,
                            dry_run,
                            json,
                            progress,
                            jobs,
                        },
                        store_override,
                    );
                    std::mem::forget(vm);
                    code
                }
                FlakeCommands::Lock {
                    dir,
                    dry_run,
                    native,
                } => flake_update::run_flake_update_with_opts(
                    &dir,
                    &flake_update::FlakeUpdateOptions {
                        inputs: Vec::new(),
                        dry_run,
                        interactive: false,
                        native_only: native,
                        lock_only: true,
                        why_changed: false,
                        target_attr: None,
                        store_override: store_override.map(str::to_owned),
                        cli_options: to_pairs(&cli_options),
                    },
                ),
                FlakeCommands::Update {
                    inputs,
                    dir,
                    dry_run,
                    interactive,
                    native,
                    why_changed,
                    target_attr,
                } => flake_update::run_flake_update_with_opts(
                    &dir,
                    &flake_update::FlakeUpdateOptions {
                        inputs,
                        dry_run,
                        interactive,
                        native_only: native,
                        lock_only: false,
                        why_changed,
                        target_attr,
                        store_override: store_override.map(str::to_owned),
                        cli_options: to_pairs(&cli_options),
                    },
                ),
                FlakeCommands::Diff {
                    base,
                    target,
                    system,
                    only,
                    why,
                    max_why,
                    uncached,
                    build,
                    substituters,
                    json,
                } => {
                    let mut vm = Vm::new();
                    apply_cli_overrides(
                        &mut vm,
                        store_override,
                        &cli_options,
                        &cli_override_inputs,
                    );
                    let cache = EvalCache::open(&cache_db_path(&cfg)).ok();
                    if let Some(ref c) = cache {
                        vm.attach_l15_cache(c);
                    }
                    let code = flake_diff::run_flake_diff(
                        &mut vm,
                        &flake_diff::FlakeDiffOptions {
                            base,
                            target: target.unwrap_or_else(|| ".".to_owned()),
                            system,
                            only,
                            why,
                            max_why,
                            uncached,
                            build,
                            extra_substituters: substituters,
                            store_override: store_override.map(str::to_owned),
                            json,
                        },
                    );
                    if let Some(ref c) = cache {
                        vm.flush_l15_cache(c);
                    }
                    std::mem::forget(vm);
                    code
                }
                FlakeCommands::Inputs {
                    dir,
                    tui,
                    duplicates,
                    json,
                } => flake_inputs::run_flake_inputs(&dir, tui, duplicates, json),
            }
        }

        Commands::Options(args) => {
            let OptionsCliArgs {
                query,
                flake,
                value_only,
                edit,
                tui,
                daemon,
                limit,
                json,
            } = *args;
            let cfg = JixConfig::load();
            let use_daemon = daemon || cfg.use_daemon;
            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            let cache = if use_daemon {
                None
            } else {
                EvalCache::open(&cache_db_path(&vm.config)).ok()
            };
            if let Some(ref c) = cache {
                vm.attach_l15_cache(c);
            }
            let code = options_cmd::run_options(
                &mut vm,
                &options_cmd::OptionsQueryArgs {
                    query: query.unwrap_or_default(),
                    flake,
                    value_only,
                    edit,
                    tui,
                    daemon: use_daemon,
                    limit,
                    json,
                    include: Vec::new(),
                    options: to_pairs(&cli_options),
                    override_inputs: to_pairs(&cli_override_inputs),
                },
            );
            if let Some(ref c) = cache {
                vm.flush_l15_cache(c);
            }
            std::mem::forget(vm);
            code
        }

        Commands::Graph(args) => {
            let GraphCliArgs {
                target,
                modules,
                runtime,
                format,
                depth,
                focus,
                json,
            } = *args;
            let parsed_fmt = if json {
                graph_cmd::GraphFormat::Json
            } else {
                match graph_cmd::GraphFormat::parse(&format) {
                    Ok(f) => f,
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                }
            };
            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            let cache = EvalCache::open(&cache_db_path(&vm.config)).ok();
            if let Some(ref c) = cache {
                vm.attach_l15_cache(c);
            }
            let default_target = if modules {
                ".".to_owned()
            } else {
                ".#default".to_owned()
            };
            let code = graph_cmd::run_graph(
                &mut vm,
                &graph_cmd::GraphOptions {
                    target: target.unwrap_or(default_target),
                    modules,
                    runtime,
                    format: parsed_fmt,
                    depth,
                    focus,
                },
                store_override,
            );
            if let Some(ref c) = cache {
                vm.flush_l15_cache(c);
            }
            std::mem::forget(vm);
            code
        }

        Commands::Diff { path, expr, json } => {
            if let Some(e) = expr {
                match diff::diff_expr(&e, json) {
                    Ok((jix_d, nix_d)) => {
                        println!("MATCH (jix: {:.2?}, nix: {:.2?})", jix_d, nix_d);
                        ExitCode::SUCCESS
                    }
                    Err(fail) => {
                        eprintln!("MISMATCH for `{}`", fail.case);
                        eprintln!("  nix: {}", fail.expected);
                        eprintln!("  jix: {}", fail.actual);
                        ExitCode::FAILURE
                    }
                }
            } else if let Some(p) = path {
                let summary = diff::diff_directory(&p, json);
                for fail in &summary.failures {
                    eprintln!("FAIL: {}", fail.case);
                    eprintln!("  nix: {}", fail.expected);
                    eprintln!("  jix: {}", fail.actual);
                }
                println!(
                    "diff results: {} passed, {} failed, {} skipped (jix: {:.2?}, nix: {:.2?})",
                    summary.passed,
                    summary.failed,
                    summary.skipped,
                    summary.jix_total,
                    summary.nix_total
                );
                if summary.failed == 0 {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                }
            } else {
                eprintln!("error: provide either a path or `--expr` to `jix diff`");
                ExitCode::FAILURE
            }
        }

        Commands::FixHash(fh) => {
            let FixHashCliArgs {
                target,
                file,
                expr,
                patch_path,
                dry_run,
                max_rounds,
                json,
                include,
            } = *fh;
            fix_hash::run_fix_hash(
                &fix_hash::FixHashArgs {
                    target,
                    file,
                    expr,
                    patch_path,
                    dry_run,
                    max_rounds,
                    json,
                    include,
                },
                store_override,
                &cli_options,
                &cli_override_inputs,
                &nix_args,
                &nix_argstrs,
                show_trace,
                apply_cli_overrides,
                apply_includes,
                eval_build_target,
                apply_cli_func_args,
                extract_drv_paths,
                cache_db_path,
            )
        }

        Commands::Sbom(sb) => {
            let SbomCliArgs {
                target,
                expr,
                format,
                output,
                include,
            } = *sb;
            let parsed_fmt = match sbom::infer_sbom_format(format.as_deref(), output.as_deref()) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            apply_includes(&mut vm, include);
            let drv_or_store_path = match resolve_closure_target(
                &mut vm,
                target.as_deref(),
                expr.as_deref(),
                &nix_args,
                &nix_argstrs,
                show_trace,
            ) {
                Ok(p) => p,
                Err(code) => return code,
            };
            let code = sbom::run_sbom(
                &vm,
                &drv_or_store_path,
                parsed_fmt,
                output.as_deref(),
                store_override,
            );
            std::mem::forget(vm);
            code
        }

        Commands::Audit(au) => {
            let AuditCliArgs {
                target,
                expr,
                fail_on,
                json,
                include,
            } = *au;
            let offline = cli_offline;
            let threshold = match fail_on.as_deref() {
                Some(s) => match sbom::Severity::parse(s) {
                    Ok(sev) => Some(sev),
                    Err(e) => {
                        eprintln!("error: {e}");
                        return ExitCode::FAILURE;
                    }
                },
                None => None,
            };
            let mut vm = Vm::new();
            apply_cli_overrides(&mut vm, store_override, &cli_options, &cli_override_inputs);
            apply_includes(&mut vm, include);
            let drv_or_store_path = match resolve_closure_target(
                &mut vm,
                target.as_deref(),
                expr.as_deref(),
                &nix_args,
                &nix_argstrs,
                show_trace,
            ) {
                Ok(p) => p,
                Err(code) => return code,
            };
            let code = sbom::run_audit(
                &vm,
                &drv_or_store_path,
                offline,
                threshold,
                json,
                store_override,
            );
            std::mem::forget(vm);
            code
        }

        Commands::Pull(args) => pull::run_pull_cli(*args, store_override, global.quiet),

        Commands::Test(t) => {
            let TestCliArgs {
                targets,
                expr,
                filter,
                jobs,
                fail_fast,
                watch,
                json,
                junit,
                include,
            } = *t;
            test_cmd::run_test_cmd(test_cmd::TestOptions {
                targets,
                expr,
                filter,
                jobs: jobs.unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(4)
                }),
                fail_fast,
                watch,
                json,
                junit,
                include,
                options: to_pairs(&cli_options),
                override_inputs: to_pairs(&cli_override_inputs),
            })
        }

        Commands::Bench(b) => {
            let BenchCliArgs {
                target,
                expr,
                runs,
                warmup,
                cache,
                l15_cache,
                strict,
                compare_nix,
                base_ref,
                profile_diff,
                max_regression_pct,
                json,
                include,
            } = *b;
            bench_cmd::run_bench_cmd(bench_cmd::BenchOptions {
                target,
                expr,
                runs,
                warmup,
                cache,
                l15_cache,
                strict,
                impure: cli_impure,
                compare_nix,
                base_ref,
                profile_diff,
                max_regression_pct,
                json,
                include,
                options: to_pairs(&cli_options),
            })
        }

        Commands::Doc(d) => {
            let DocCliArgs {
                query,
                file,
                dir,
                flake,
                list,
                json,
            } = *d;
            doc_cmd::run_doc_cmd(doc_cmd::DocOptions {
                query,
                file,
                dir,
                flake,
                list,
                json,
            })
        }

        Commands::Doctor { json } => {
            let cfg = JixConfig::load();
            doctor::run_doctor_cmd(
                doctor::DoctorOptions {
                    offline: cli_offline,
                    json,
                },
                &cfg,
            )
        }

        Commands::DumpBc { expr } => {
            let ast = match parse(&expr) {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("parse error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let interner = Interner::new();
            let prog = match compile(&ast, &expr, &interner, 0, 0, &[]) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("compile error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            for ch in &prog.chunks {
                println!(
                    "=== chunk #{} (regs={}, upvals={}, consts={}) ===",
                    ch.id,
                    ch.num_regs,
                    ch.num_upvalues,
                    ch.constants.len()
                );
                for (pc, op) in ch.code.iter().enumerate() {
                    println!("  {pc:04}: {op:?}");
                }
            }
            ExitCode::SUCCESS
        }
    }
}

/// Build a context-qualified L2 eval cache key so two evaluations in different working directories
/// or with different `--override-input`, `--impure`, `-I`, `--arg`/`--argstr`, `--option`, `--apply`,
/// or `NIX_PATH` never collide in the shared L2 cache (`tla/EvalCache.tla`: `NoCrossContextCacheHit`).
#[allow(clippy::too_many_arguments)]
fn build_eval_l2_key(
    cwd: &Path,
    target: Option<&str>,
    expr: Option<&str>,
    apply: Option<&str>,
    impure: bool,
    include: &[String],
    cli_options: &[String],
    cli_override_inputs: &[String],
    nix_args: &[String],
    nix_argstrs: &[String],
    strict: bool,
    json: bool,
    raw: bool,
) -> String {
    use std::fmt::Write as _;
    let canon_cwd = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
    let mut key_str = format!("cwd:{}|", canon_cwd.display());
    if let Some(e) = expr {
        key_str.push_str("expr:");
        key_str.push_str(e);
    } else if let Some(t) = target {
        if parse_installable(t).is_some() {
            key_str.push_str("flake:");
            key_str.push_str(t);
        } else {
            let p = PathBuf::from(t);
            let resolved = if p.is_absolute() {
                p
            } else {
                canon_cwd.join(p)
            };
            let canon = resolved.canonicalize().unwrap_or(resolved);
            let _ = write!(key_str, "file:{}", canon.display());
        }
    } else {
        let resolved = canon_cwd.join("default.nix");
        let canon = resolved.canonicalize().unwrap_or(resolved);
        let _ = write!(key_str, "file:{}", canon.display());
    }
    if let Some(ap) = apply {
        key_str.push_str("|apply=");
        key_str.push_str(ap);
    }
    if impure {
        key_str.push_str("|impure=1");
    }
    if !include.is_empty() {
        key_str.push_str("|I=");
        key_str.push_str(&include.join(":"));
    }
    if !cli_options.is_empty() {
        let mut pairs = to_pairs(cli_options);
        pairs.sort_unstable();
        key_str.push_str("|opt=");
        for (k, v) in pairs {
            let _ = write!(key_str, "{k}={v};");
        }
    }
    if !cli_override_inputs.is_empty() {
        let mut pairs = to_pairs(cli_override_inputs);
        pairs.sort_unstable();
        key_str.push_str("|ov=");
        for (k, v) in pairs {
            let _ = write!(key_str, "{k}={v};");
        }
    }
    if !nix_args.is_empty() {
        key_str.push_str("|arg=");
        for (k, v) in to_pairs(nix_args) {
            let _ = write!(key_str, "{k}={v};");
        }
    }
    if !nix_argstrs.is_empty() {
        key_str.push_str("|argstr=");
        for (k, v) in to_pairs(nix_argstrs) {
            let _ = write!(key_str, "{k}={v};");
        }
    }
    if let Ok(np) = std::env::var("NIX_PATH")
        && !np.is_empty()
    {
        key_str.push_str("|NIX_PATH=");
        key_str.push_str(&np);
    }
    EvalCache::make_key(&key_str, strict, json, raw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_debug_assert_and_completions() {
        std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                Cli::command().debug_assert();
                for shell in [
                    clap_complete::Shell::Bash,
                    clap_complete::Shell::Zsh,
                    clap_complete::Shell::Fish,
                ] {
                    let mut buf = Vec::new();
                    let mut cmd = Cli::command();
                    clap_complete::generate(shell, &mut cmd, "jix", &mut buf);
                    let out = String::from_utf8(buf).expect("valid utf-8 completion script");
                    assert!(out.contains("jix"), "completion output missing 'jix'");
                    assert!(out.contains("repl"), "completion output missing 'repl'");
                    assert!(
                        out.contains("completions"),
                        "completion output missing 'completions'"
                    );
                    assert!(
                        out.contains("diff-closures"),
                        "completion output missing 'diff-closures'"
                    );
                    assert!(
                        out.contains("rebuild"),
                        "completion output missing 'rebuild'"
                    );
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn cli_parses_diff_closures_and_rebuild_variants() {
        // Single-target diff-closures defaults old to /run/current-system at runtime
        let cli = Cli::try_parse_from(["jix", "diff-closures", "./result", "--json"]).unwrap();
        match cli.command {
            Commands::DiffClosures {
                target_a,
                target_b,
                json,
                ..
            } => {
                assert_eq!(target_a, "./result");
                assert_eq!(target_b, None);
                assert!(json);
            }
            _ => panic!("expected DiffClosures"),
        }

        // Rebuild default action is Build
        let cli = Cli::try_parse_from(["jix", "rebuild", "--flake", ".#voyager"]).unwrap();
        match cli.command {
            Commands::Rebuild {
                action,
                flake,
                sudo,
                ..
            } => {
                assert_eq!(action, rebuild::RebuildAction::Build);
                assert_eq!(flake, ".#voyager");
                assert_eq!(sudo, None);
            }
            _ => panic!("expected Rebuild"),
        }

        // Rebuild switch with --why-changed, --cache-status, --dry-run, --sudo
        let cli = Cli::try_parse_from([
            "jix",
            "rebuild",
            "switch",
            "--flake",
            ".#voyager",
            "--why-changed",
            "--cache-status",
            "--dry-run",
            "--sudo",
            "--cache",
            "--daemon",
        ])
        .unwrap();
        match cli.command {
            Commands::Rebuild {
                action,
                diff,
                cache_status,
                dry_run,
                sudo,
                cache,
                daemon,
                ..
            } => {
                assert_eq!(action, rebuild::RebuildAction::Switch);
                assert!(diff);
                assert!(cache_status);
                assert!(dry_run);
                assert_eq!(sudo, Some(true));
                assert!(cache);
                assert!(daemon);
            }
            _ => panic!("expected Rebuild"),
        }

        // Rebuild dry-build
        let cli = Cli::try_parse_from(["jix", "rebuild", "dry-build", "--no-sudo"]).unwrap();
        match cli.command {
            Commands::Rebuild {
                action, no_sudo, ..
            } => {
                assert_eq!(action, rebuild::RebuildAction::DryBuild);
                assert!(no_sudo);
            }
            _ => panic!("expected Rebuild"),
        }

        // Rebuild remote --target-host & --plan
        let cli = Cli::try_parse_from([
            "jix",
            "rebuild",
            "switch",
            "--flake",
            ".#server",
            "--target-host",
            "root@10.0.0.5",
            "--plan",
        ])
        .unwrap();
        match cli.command {
            Commands::Rebuild {
                action,
                target_host,
                plan,
                ..
            } => {
                assert_eq!(action, rebuild::RebuildAction::Switch);
                assert_eq!(target_host.as_deref(), Some("root@10.0.0.5"));
                assert!(plan);
            }
            _ => panic!("expected Rebuild"),
        }
    }

    #[test]
    fn cli_parses_daily_driver_subcommands() {
        let cli =
            Cli::try_parse_from(["jix", "log", "nixpkgs#hello", "--tail", "50", "--raw"]).unwrap();
        match cli.command {
            Commands::Log {
                target, tail, raw, ..
            } => {
                assert_eq!(target.as_deref(), Some("nixpkgs#hello"));
                assert_eq!(tail, Some(50));
                assert!(raw);
            }
            _ => panic!("expected Log"),
        }

        let cli = Cli::try_parse_from([
            "jix",
            "search",
            "rust",
            "analyzer",
            "--flake",
            ".",
            "--limit",
            "5",
            "--json",
            "--refresh",
        ])
        .unwrap();
        match cli.command {
            Commands::Search {
                query,
                flake,
                limit,
                json,
                refresh,
                ..
            } => {
                assert_eq!(query, vec!["rust", "analyzer"]);
                assert_eq!(flake, ".");
                assert_eq!(limit, 5);
                assert!(json);
                assert!(refresh);
            }
            _ => panic!("expected Search"),
        }

        let cli = Cli::try_parse_from([
            "jix",
            "gc",
            "--analyze",
            "--keep-generations",
            "5",
            "--older-than",
            "30d",
            "--dry-run",
            "--json",
        ])
        .unwrap();
        match cli.command {
            Commands::Gc {
                analyze,
                tui,
                keep_generations,
                older_than,
                dry_run,
                no_gc,
                json,
            } => {
                assert!(analyze);
                assert!(!tui);
                assert_eq!(keep_generations, Some(5));
                assert_eq!(older_than.as_deref(), Some("30d"));
                assert!(dry_run);
                assert!(!no_gc);
                assert!(json);
            }
            _ => panic!("expected Gc"),
        }

        let cli = Cli::try_parse_from(["jix", "gc", "--tui", "--unlink-only"]).unwrap();
        match cli.command {
            Commands::Gc { tui, no_gc, .. } => {
                assert!(tui);
                assert!(no_gc);
            }
            _ => panic!("expected Gc"),
        }

        let cli = Cli::try_parse_from(["jix", "store", "roots", "--json"]).unwrap();
        match cli.command {
            Commands::Store { action } => match *action {
                StoreCommands::Roots { json } => assert!(json),
                _ => panic!("expected Store Roots"),
            },
            _ => panic!("expected Store"),
        }

        let cli = Cli::try_parse_from(["jix", "edit", "nixpkgs#hello", "--print"]).unwrap();
        match cli.command {
            Commands::Edit { target, print, .. } => {
                assert_eq!(target, "nixpkgs#hello");
                assert!(print);
            }
            _ => panic!("expected Edit"),
        }

        let cli = Cli::try_parse_from([
            "jix",
            "build",
            ".#strata.wsl",
            ".#strata",
            ".#sglang-omni.wsl",
            ".#vllm.wsl",
        ])
        .unwrap();
        match cli.command {
            Commands::Build(b) => {
                assert_eq!(
                    b.targets,
                    vec![
                        ".#strata.wsl",
                        ".#strata",
                        ".#sglang-omni.wsl",
                        ".#vllm.wsl"
                    ]
                );
            }
            _ => panic!("expected Build"),
        }

        let cli = Cli::try_parse_from(["jix", "eval", "--debugger", "-E", "1 + \"a\""]).unwrap();
        match cli.command {
            Commands::Eval(ev) => assert!(ev.debugger),
            _ => panic!("expected Eval"),
        }
    }

    #[test]
    fn cli_parses_tui_s3_cachix_and_darwin_flags() {
        // `jix gc --tui --dry-run`
        let cli = Cli::try_parse_from(["jix", "gc", "--tui", "--dry-run"]).unwrap();
        match cli.command {
            Commands::Gc { tui, dry_run, .. } => {
                assert!(tui);
                assert!(dry_run);
            }
            _ => panic!("expected Gc"),
        }

        // `jix size --tui` and `jix bloat --tui` alias
        let cli = Cli::try_parse_from(["jix", "size", "--tui", ".#default"]).unwrap();
        match cli.command {
            Commands::Size { target, tui, .. } => {
                assert_eq!(target.as_deref(), Some(".#default"));
                assert!(tui);
            }
            _ => panic!("expected Size"),
        }
        let cli = Cli::try_parse_from(["jix", "bloat", "--tui", ".#default"]).unwrap();
        match cli.command {
            Commands::Size { target, tui, .. } => {
                assert_eq!(target.as_deref(), Some(".#default"));
                assert!(tui);
            }
            _ => panic!("expected Size via bloat alias"),
        }

        // `jix push --to s3://... --endpoint ... --region ... --compression ... --secret-key-file ... --dry-run`
        let cli = Cli::try_parse_from([
            "jix",
            "push",
            "--to",
            "s3://my-cache/prefix",
            "--endpoint",
            "https://acct.r2.cloudflarestorage.com",
            "--region",
            "auto",
            "--compression",
            "xz",
            "--secret-key-file",
            "/etc/nix/signing.key",
            "--dry-run",
            ".#default",
        ])
        .unwrap();
        match cli.command {
            Commands::Push {
                targets,
                to,
                endpoint,
                region,
                compression,
                secret_key_file,
                dry_run,
                ..
            } => {
                assert_eq!(targets, vec![".#default"]);
                assert_eq!(to.as_deref(), Some("s3://my-cache/prefix"));
                assert_eq!(
                    endpoint.as_deref(),
                    Some("https://acct.r2.cloudflarestorage.com")
                );
                assert_eq!(region.as_deref(), Some("auto"));
                assert_eq!(compression, Some(push::PushCompression::Xz));
                assert_eq!(
                    secret_key_file.as_deref(),
                    Some(Path::new("/etc/nix/signing.key"))
                );
                assert!(dry_run);
            }
            _ => panic!("expected Push"),
        }

        // `jix build --dev`, `jix build -f . buildInputs`, `jix push --dev`, `jix push ./result ./result-1`
        let b_dev = Cli::try_parse_from(["jix", "build", "--dev", "-o", "result-dev"]).unwrap();
        match b_dev.command {
            Commands::Build(b) => {
                assert!(b.dev);
                assert_eq!(b.out_link, PathBuf::from("result-dev"));
            }
            _ => panic!("expected Build --dev"),
        }
        let b_file = Cli::try_parse_from(["jix", "build", "-f", ".", "buildInputs"]).unwrap();
        match b_file.command {
            Commands::Build(b) => {
                assert_eq!(b.file.as_deref(), Some(Path::new(".")));
                assert_eq!(b.targets, vec!["buildInputs"]);
            }
            _ => panic!("expected Build -f"),
        }
        let p_dev = Cli::try_parse_from(["jix", "push", "--dev", "--dry-run"]).unwrap();
        match p_dev.command {
            Commands::Push {
                dev, to, dry_run, ..
            } => {
                assert!(dev);
                assert_eq!(to, None);
                assert!(dry_run);
            }
            _ => panic!("expected Push --dev"),
        }
        let p_multi = Cli::try_parse_from(["jix", "push", "./result", "./result-1"]).unwrap();
        match p_multi.command {
            Commands::Push { targets, .. } => {
                assert_eq!(targets, vec!["./result", "./result-1"]);
            }
            _ => panic!("expected Push multi-target"),
        }

        // Nix CLI drop-in flags: `--apply`, `--no-write-lock-file`, `--keep-going`, `--dry-run`, `-L/--print-build-logs`
        let e_apply = Cli::try_parse_from([
            "jix",
            "eval",
            "--json",
            "--no-write-lock-file",
            "--apply",
            "builtins.attrNames",
            ".#packages.x86_64-linux",
        ])
        .unwrap();
        assert!(e_apply.global.no_write_lock_file);
        match e_apply.command {
            Commands::Eval(ev) => {
                assert!(ev.json);
                assert_eq!(ev.apply.as_deref(), Some("builtins.attrNames"));
                assert_eq!(ev.target.as_deref(), Some(".#packages.x86_64-linux"));
            }
            _ => panic!("expected Eval --apply"),
        }
        let b_flags = Cli::try_parse_from([
            "jix",
            "build",
            "--keep-going",
            "--dry-run",
            "-L",
            "--no-write-lock-file",
            ".#a",
            ".#b",
        ])
        .unwrap();
        assert!(b_flags.global.no_write_lock_file);
        match b_flags.command {
            Commands::Build(b) => {
                assert!(b.keep_going);
                assert!(b.dry_run);
                assert!(b.print_build_logs);
                assert_eq!(b.targets, vec![".#a", ".#b"]);
            }
            _ => panic!("expected Build compat flags"),
        }

        // `jix push --to cachix://...`
        let cli =
            Cli::try_parse_from(["jix", "push", "--to", "cachix://my-team", "--dry-run"]).unwrap();
        match cli.command {
            Commands::Push {
                to,
                compression,
                dry_run,
                ..
            } => {
                assert_eq!(to.as_deref(), Some("cachix://my-team"));
                assert_eq!(compression, None);
                assert!(dry_run);
            }
            _ => panic!("expected Push"),
        }

        // `jix rebuild switch --darwin --flake .#macbook`
        let cli = Cli::try_parse_from([
            "jix",
            "rebuild",
            "switch",
            "--darwin",
            "--flake",
            ".#macbook",
        ])
        .unwrap();
        match cli.command {
            Commands::Rebuild {
                action,
                flake,
                darwin,
                ..
            } => {
                assert_eq!(action, rebuild::RebuildAction::Switch);
                assert_eq!(flake, ".#macbook");
                assert!(darwin);
            }
            _ => panic!("expected Rebuild"),
        }
    }

    #[test]
    fn cli_parses_v020_flake_deploy_generations_which_and_comma() {
        // `jix flake lock --dry-run --native`
        let cli = Cli::try_parse_from(["jix", "flake", "lock", "--dry-run", "--native"]).unwrap();
        match cli.command {
            Commands::Flake { action } => match *action {
                FlakeCommands::Lock {
                    dry_run, native, ..
                } => {
                    assert!(dry_run);
                    assert!(native);
                }
                _ => panic!("expected Flake Lock"),
            },
            _ => panic!("expected Flake"),
        }

        // `jix flake update nixpkgs home-manager --dry-run --why-changed`
        let cli = Cli::try_parse_from([
            "jix",
            "flake",
            "update",
            "nixpkgs",
            "home-manager",
            "--dry-run",
            "--why-changed",
        ])
        .unwrap();
        match cli.command {
            Commands::Flake { action } => match *action {
                FlakeCommands::Update {
                    inputs,
                    dry_run,
                    why_changed,
                    ..
                } => {
                    assert_eq!(inputs, vec!["nixpkgs", "home-manager"]);
                    assert!(dry_run);
                    assert!(why_changed);
                }
                _ => panic!("expected Flake Update"),
            },
            _ => panic!("expected Flake"),
        }

        // `jix deploy web1 web2 --host-map web1=ops@10.0.0.1 --rollback-on-fail --health-cmd "true" --dry-run`
        let cli = Cli::try_parse_from([
            "jix",
            "deploy",
            "web1",
            "web2",
            "--flake",
            "/etc/fleet",
            "--host-map",
            "web1=ops@10.0.0.1",
            "--host-map",
            "web2=ops@10.0.0.2:2222",
            "--rollback-on-fail",
            "--health-cmd",
            "systemctl is-system-running",
            "--dry-run",
        ])
        .unwrap();
        match cli.command {
            Commands::Deploy(dp) => {
                assert_eq!(dp.hosts, vec!["web1", "web2"]);
                assert_eq!(dp.flake, "/etc/fleet");
                assert_eq!(
                    dp.host_maps,
                    vec!["web1=ops@10.0.0.1", "web2=ops@10.0.0.2:2222"]
                );
                assert!(dp.rollback_on_fail);
                assert_eq!(
                    dp.health_cmd.as_deref(),
                    Some("systemctl is-system-running")
                );
                assert!(dp.dry_run);
            }
            _ => panic!("expected Deploy"),
        }

        // `jix generations` (defaults to list), `diff`, and `rollback`
        let cli = Cli::try_parse_from(["jix", "generations", "--home-manager", "--json"]).unwrap();
        match cli.command {
            Commands::Generations {
                action,
                home_manager,
                json,
                ..
            } => {
                assert!(action.is_none());
                assert!(home_manager);
                assert!(json);
            }
            _ => panic!("expected Generations"),
        }

        let cli = Cli::try_parse_from(["jix", "generations", "diff", "140", "142"]).unwrap();
        match cli.command {
            Commands::Generations {
                action: Some(GenerationsCommands::Diff { gen_a, gen_b }),
                ..
            } => {
                assert_eq!(gen_a, "140");
                assert_eq!(gen_b, "142");
            }
            _ => panic!("expected Generations Diff"),
        }

        let cli =
            Cli::try_parse_from(["jix", "generations", "rollback", "140", "--dry-run"]).unwrap();
        match cli.command {
            Commands::Generations {
                action:
                    Some(GenerationsCommands::Rollback {
                        generation,
                        dry_run,
                        ..
                    }),
                ..
            } => {
                assert_eq!(generation, Some(140));
                assert!(dry_run);
            }
            _ => panic!("expected Generations Rollback"),
        }

        // `jix profile` (`list`, `add` / `install`, `remove`, `upgrade`, `history`, `diff-closures`, `rollback`, `wipe-history`)
        let cli = Cli::try_parse_from([
            "jix",
            "profile",
            "list",
            "--profile",
            "/tmp/my-prof",
            "--json",
        ])
        .unwrap();
        match cli.command {
            Commands::Profile(p) => {
                assert_eq!(p.profile.as_deref(), Some(Path::new("/tmp/my-prof")));
                assert!(matches!(
                    p.action,
                    profile::ProfileCommands::List { json: true }
                ));
            }
            _ => panic!("expected Profile List"),
        }
        let cli = Cli::try_parse_from([
            "jix",
            "profile",
            "install",
            "--priority",
            "4",
            "nixpkgs#hello",
            ".#tool^bin,man",
        ])
        .unwrap();
        match cli.command {
            Commands::Profile(p) => match p.action {
                profile::ProfileCommands::Add {
                    installables,
                    priority,
                    ..
                } => {
                    assert_eq!(priority, Some(4));
                    assert_eq!(installables, vec!["nixpkgs#hello", ".#tool^bin,man"]);
                }
                _ => panic!("expected Profile Add"),
            },
            _ => panic!("expected Profile"),
        }
        let cli = Cli::try_parse_from(["jix", "profile", "remove", "--regex", "^foo"]).unwrap();
        assert!(matches!(
            cli.command,
            Commands::Profile(p) if matches!(p.action, profile::ProfileCommands::Remove { regex: true, .. })
        ));
        let cli = Cli::try_parse_from(["jix", "profile", "upgrade", "--all"]).unwrap();
        assert!(matches!(
            cli.command,
            Commands::Profile(p) if matches!(p.action, profile::ProfileCommands::Upgrade { all: true, .. })
        ));
        let cli = Cli::try_parse_from(["jix", "profile", "rollback", "--to", "7"]).unwrap();
        assert!(matches!(
            cli.command,
            Commands::Profile(p) if matches!(p.action, profile::ProfileCommands::Rollback { to: Some(7), .. })
        ));
        let cli = Cli::try_parse_from([
            "jix",
            "profile",
            "wipe-history",
            "--older-than",
            "30d",
            "--dry-run",
        ])
        .unwrap();
        assert!(matches!(
            cli.command,
            Commands::Profile(p) if matches!(p.action, profile::ProfileCommands::WipeHistory { dry_run: true, .. })
        ));

        // `jix which rg --json`
        let cli = Cli::try_parse_from(["jix", "which", "rg", "--json", "--refresh", "-u"]).unwrap();
        match cli.command {
            Commands::Which {
                cmd,
                json,
                refresh,
                update,
            } => {
                assert_eq!(cmd, "rg");
                assert!(json);
                assert!(refresh);
                assert!(update);
            }
            _ => panic!("expected Which"),
        }

        // `jix , jq -r .version flake.lock` and `jix comma -c --pinned cowsay hi`
        let cli = Cli::try_parse_from(["jix", ",", "jq", "-r", ".version", "flake.lock"]).unwrap();
        match cli.command {
            Commands::Comma { cmd, args, .. } => {
                assert_eq!(cmd.as_deref(), Some("jq"));
                assert_eq!(args, vec!["-r", ".version", "flake.lock"]);
            }
            _ => panic!("expected Comma via `,`"),
        }
        let cli = Cli::try_parse_from([
            "jix", "comma", "-c", "--pinned", "--flake", "jpkgs", "cowsay", "hello",
        ])
        .unwrap();
        match cli.command {
            Commands::Comma {
                cmd,
                args,
                choose,
                pinned,
                flake,
                ..
            } => {
                assert_eq!(cmd.as_deref(), Some("cowsay"));
                assert_eq!(args, vec!["hello"]);
                assert!(choose);
                assert!(pinned);
                assert_eq!(flake.as_deref(), Some("jpkgs"));
            }
            _ => panic!("expected Comma via `comma`"),
        }

        // `jix print-dev-env -p jq curl --json --impure`
        let cli = Cli::try_parse_from([
            "jix",
            "print-dev-env",
            "-p",
            "jq",
            "curl",
            "--json",
            "--impure",
        ])
        .unwrap();
        assert!(cli.global.impure);
        match cli.command {
            Commands::PrintDevEnv(p) => {
                assert_eq!(p.packages, vec!["jq", "curl"]);
                assert!(p.json);
            }
            _ => panic!("expected PrintDevEnv"),
        }

        // `jix develop -p ripgrep -i -k TERM -u PYTHONPATH -c rg --version`
        let cli = Cli::try_parse_from([
            "jix",
            "develop",
            "-p",
            "ripgrep",
            "-i",
            "-k",
            "TERM",
            "-u",
            "PYTHONPATH",
            "-c",
            "rg",
            "--version",
        ])
        .unwrap();
        match cli.command {
            Commands::Develop(d) => {
                assert_eq!(d.packages, vec!["ripgrep"]);
                assert!(d.ignore_environment);
                assert_eq!(d.keep, vec!["TERM"]);
                assert_eq!(d.unset, vec!["PYTHONPATH"]);
                assert_eq!(
                    d.command,
                    Some(vec!["rg".to_owned(), "--version".to_owned()])
                );
            }
            _ => panic!("expected Develop"),
        }
    }

    #[test]
    fn cli_parses_v027_push_progress_cache_and_flake_archive() {
        // `jix push ./result --to file:///tmp/cache --progress json --dry-run --json --no-truncate`
        let cli = Cli::try_parse_from([
            "jix",
            "push",
            "./result",
            "--to",
            "file:///tmp/cache",
            "--progress",
            "json",
            "--dry-run",
            "--json",
            "--no-truncate",
        ])
        .unwrap();
        match cli.command {
            Commands::Push {
                to,
                progress,
                dry_run,
                json,
                no_truncate,
                ..
            } => {
                assert_eq!(to.as_deref(), Some("file:///tmp/cache"));
                assert_eq!(progress, push::PushProgressMode::Json);
                assert!(dry_run);
                assert!(json);
                assert!(no_truncate);
            }
            _ => panic!("expected Push"),
        }

        // `jix cache export /tmp/l15.jixl15.gz --filter nixpkgs --json`
        let cli = Cli::try_parse_from([
            "jix",
            "cache",
            "export",
            "/tmp/l15.jixl15.gz",
            "--filter",
            "nixpkgs",
            "--json",
        ])
        .unwrap();
        match cli.command {
            Commands::Cache { action } => match *action {
                CacheCommands::Export {
                    output,
                    filter,
                    json,
                    ..
                } => {
                    assert_eq!(output, PathBuf::from("/tmp/l15.jixl15.gz"));
                    assert_eq!(filter.as_deref(), Some("nixpkgs"));
                    assert!(json);
                }
                _ => panic!("expected Cache Export"),
            },
            _ => panic!("expected Cache"),
        }

        // `jix cache gc --dry-run --json`
        let cli = Cli::try_parse_from(["jix", "cache", "gc", "--dry-run", "--json"]).unwrap();
        match cli.command {
            Commands::Cache { action } => match *action {
                CacheCommands::Gc {
                    dry_run,
                    max_size_mb,
                    json,
                } => {
                    assert!(dry_run);
                    assert_eq!(max_size_mb, None);
                    assert!(json);
                }
                _ => panic!("expected Cache Gc"),
            },
            _ => panic!("expected Cache"),
        }

        // `jix flake check --no-build --checks-only --all-systems --json -j 4`
        let cli = Cli::try_parse_from([
            "jix",
            "flake",
            "check",
            "--no-build",
            "--checks-only",
            "--all-systems",
            "--json",
            "-j",
            "4",
        ])
        .unwrap();
        match cli.command {
            Commands::Flake { action } => match *action {
                FlakeCommands::Check {
                    no_build,
                    checks_only,
                    all_systems,
                    json,
                    jobs,
                    ..
                } => {
                    assert!(no_build);
                    assert!(checks_only);
                    assert!(all_systems);
                    assert!(json);
                    assert_eq!(jobs, Some(4));
                }
                _ => panic!("expected Flake Check"),
            },
            _ => panic!("expected Flake"),
        }

        // `jix flake archive . --to s3://my-bucket --dry-run --json --progress plain`
        let cli = Cli::try_parse_from([
            "jix",
            "flake",
            "archive",
            ".",
            "--to",
            "s3://my-bucket",
            "--dry-run",
            "--json",
            "--progress",
            "plain",
        ])
        .unwrap();
        match cli.command {
            Commands::Flake { action } => match *action {
                FlakeCommands::Archive {
                    flake_ref,
                    to,
                    dry_run,
                    json,
                    progress,
                    ..
                } => {
                    assert_eq!(flake_ref, ".");
                    assert_eq!(to.as_deref(), Some("s3://my-bucket"));
                    assert!(dry_run);
                    assert!(json);
                    assert_eq!(progress, push::PushProgressMode::Plain);
                }
                _ => panic!("expected Flake Archive"),
            },
            _ => panic!("expected Flake"),
        }
    }

    #[test]
    fn cli_parses_v028_flake_diff_interactive_update_options_and_graph() {
        let cli = Cli::try_parse_from([
            "jix",
            "flake",
            "diff",
            "main",
            ".",
            "--only",
            "packages,nixosConfigurations",
            "--why",
            "--json",
        ])
        .unwrap();
        match cli.command {
            Commands::Flake { action } => match *action {
                FlakeCommands::Diff {
                    base,
                    target,
                    only,
                    why,
                    json,
                    ..
                } => {
                    assert_eq!(base, "main");
                    assert_eq!(target.as_deref(), Some("."));
                    assert_eq!(only.as_deref(), Some("packages,nixosConfigurations"));
                    assert!(why);
                    assert!(json);
                }
                _ => panic!("expected Flake Diff"),
            },
            _ => panic!("expected Flake"),
        }

        let cli = Cli::try_parse_from(["jix", "flake", "update", "-i", "--why-changed"]).unwrap();
        match cli.command {
            Commands::Flake { action } => match *action {
                FlakeCommands::Update {
                    interactive,
                    why_changed,
                    ..
                } => {
                    assert!(interactive);
                    assert!(why_changed);
                }
                _ => panic!("expected Flake Update -i"),
            },
            _ => panic!("expected Flake"),
        }

        // Full Nix CLI conformance subcommands & drop-in global flags
        let cli = Cli::try_parse_from([
            "jix",
            "--extra-experimental-features",
            "nix-command flakes",
            "--offline",
            "--quiet",
            "build",
            "--json",
            ".#default",
        ])
        .unwrap();
        assert!(cli.global.offline);
        assert!(cli.global.quiet);
        assert!(matches!(cli.command, Commands::Build(b) if b.json));

        let b_check = Cli::try_parse_from(["jix", "build", "--rebuild", "--stdin"]).unwrap();
        assert!(matches!(b_check.command, Commands::Build(b) if b.rebuild && b.stdin));

        let b_check_alias = Cli::try_parse_from(["jix", "build", "--check", ".#a"]).unwrap();
        assert!(matches!(b_check_alias.command, Commands::Build(b) if b.rebuild));

        assert!(
            Cli::try_parse_from([
                "jix",
                "store",
                "verify",
                "-r",
                "--sigs-needed",
                "1",
                "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-demo"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "jix",
                "flake",
                "show",
                "--all-systems",
                "--legacy",
                "--json"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "jix",
                "why-rebuild",
                "--base",
                "origin/main",
                "--top",
                "5",
                "--no-cache-check",
                "--json",
                ".#default"
            ])
            .is_ok()
        );

        assert!(Cli::try_parse_from(["jix", "fmt", "--check", "."]).is_ok());
        assert!(
            Cli::try_parse_from([
                "jix",
                "path-info",
                "-rSh",
                "--json",
                "--json-format",
                "2",
                ".#a"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from(["jix", "hash", "path", "--type", "sha256", "--sri", "."]).is_ok()
        );
        assert!(
            Cli::try_parse_from([
                "jix",
                "hash",
                "convert",
                "--to",
                "nix32",
                "sha256-47DEQpj8HBSa+/TImW+5JCeuQeRkm5NMpJWZG3hSuFU="
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["jix", "derivation", "show", "-r", ".#default"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "jix",
                "copy",
                "--to",
                "file:///tmp/cache",
                "--dry-run",
                ".#default"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from(["jix", "key", "generate-secret", "--key-name", "test-1"]).is_ok()
        );
        assert!(Cli::try_parse_from(["jix", "nar", "pack", "."]).is_ok());
        assert!(Cli::try_parse_from(["jix", "config", "show", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["jix", "registry", "list"]).is_ok());
        assert!(Cli::try_parse_from(["jix", "flake", "info", "--json"]).is_ok());
        assert!(Cli::try_parse_from(["jix", "flake", "init", "-t", "templates#default"]).is_ok());
        assert!(Cli::try_parse_from(["jix", "store", "add-file", "flake.nix"]).is_ok());
        assert!(Cli::try_parse_from(["jix", "store", "optimise"]).is_ok());

        let cli = Cli::try_parse_from([
            "jix",
            "options",
            "services.caddy",
            "--flake",
            ".#voyager",
            "--value-only",
        ])
        .unwrap();
        match cli.command {
            Commands::Options(args) => {
                assert_eq!(args.query.as_deref(), Some("services.caddy"));
                assert_eq!(args.flake.as_deref(), Some(".#voyager"));
                assert!(args.value_only);
            }
            _ => panic!("expected Options"),
        }

        let cli = Cli::try_parse_from([
            "jix",
            "graph",
            ".#nixosConfigurations.voyager",
            "--modules",
            "--format",
            "mermaid",
            "--focus",
            "zfs",
        ])
        .unwrap();
        match cli.command {
            Commands::Graph(args) => {
                assert_eq!(
                    args.target.as_deref(),
                    Some(".#nixosConfigurations.voyager")
                );
                assert!(args.modules);
                assert_eq!(args.format, "mermaid");
                assert_eq!(args.focus.as_deref(), Some("zfs"));
            }
            _ => panic!("expected Graph"),
        }
    }

    #[test]
    fn output_selector_parsing_and_multi_output_collection() {
        use jix_vm::{OutputSpec, split_output_spec};

        assert_eq!(
            split_output_spec(".#skopeo^out"),
            (".#skopeo", OutputSpec::Names(vec!["out".into()]))
        );
        assert_eq!(
            split_output_spec("nixpkgs#openssl^bin,dev,lib"),
            (
                "nixpkgs#openssl",
                OutputSpec::Names(vec!["bin".into(), "dev".into(), "lib".into()])
            )
        );
        assert_eq!(
            split_output_spec("/nix/store/aaaa-foo.drv^*"),
            ("/nix/store/aaaa-foo.drv", OutputSpec::All)
        );
        assert_eq!(
            split_output_spec(".#\"quoted^attr\""),
            (".#\"quoted^attr\"", OutputSpec::Default)
        );
        assert_eq!(
            parse_installable(".#skopeo^out")
                .unwrap()
                .attr_path
                .as_deref(),
            Some("skopeo")
        );

        let mut vm = Vm::new();
        let val = vm
            .eval_str(
                r#"derivation {
                    name = "multi-demo";
                    system = "x86_64-linux";
                    builder = "/bin/sh";
                    outputs = [ "out" "bin" "dev" ];
                }"#,
            )
            .unwrap();

        let mut out_only = Vec::new();
        collect_build_targets_with_outputs(
            &mut vm,
            val,
            &OutputSpec::Names(vec!["bin".into(), "dev".into()]),
            &mut out_only,
            0,
        )
        .unwrap();
        assert_eq!(out_only.len(), 2);
        assert_eq!(out_only[0].1, "bin");
        assert!(out_only[0].2.ends_with("-multi-demo-bin"));
        assert_eq!(out_only[1].1, "dev");
        assert!(out_only[1].2.ends_with("-multi-demo-dev"));

        let mut all_outs = Vec::new();
        collect_build_targets_with_outputs(&mut vm, val, &OutputSpec::All, &mut all_outs, 0)
            .unwrap();
        assert_eq!(all_outs.len(), 3);
        let names: Vec<&str> = all_outs.iter().map(|(_, n, _)| n.as_str()).collect();
        assert_eq!(names, vec!["out", "bin", "dev"]);

        let mut bad = Vec::new();
        let err = collect_build_targets_with_outputs(
            &mut vm,
            val,
            &OutputSpec::Names(vec!["nonexistent".into()]),
            &mut bad,
            0,
        )
        .unwrap_err();
        assert!(err.contains("no output 'nonexistent'"), "got: {err}");
    }

    #[test]
    fn eval_l2_key_isolates_cwd_overrides_and_flags() {
        let base = build_eval_l2_key(
            Path::new("/tmp/repo-a"),
            Some(".#default"),
            None,
            None,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            false,
            true,
            false,
        );
        let diff_cwd = build_eval_l2_key(
            Path::new("/tmp/repo-b"),
            Some(".#default"),
            None,
            None,
            false,
            &[],
            &[],
            &[],
            &[],
            &[],
            false,
            true,
            false,
        );
        let diff_ov = build_eval_l2_key(
            Path::new("/tmp/repo-a"),
            Some(".#default"),
            None,
            None,
            false,
            &[],
            &[],
            &["nixpkgs".to_owned(), "path:/tmp/np".to_owned()],
            &[],
            &[],
            false,
            true,
            false,
        );
        let diff_impure = build_eval_l2_key(
            Path::new("/tmp/repo-a"),
            Some(".#default"),
            None,
            None,
            true,
            &[],
            &[],
            &[],
            &[],
            &[],
            false,
            true,
            false,
        );
        let diff_arg = build_eval_l2_key(
            Path::new("/tmp/repo-a"),
            Some(".#default"),
            None,
            None,
            false,
            &[],
            &[],
            &[],
            &["x".to_owned(), "1".to_owned()],
            &[],
            false,
            true,
            false,
        );
        assert_ne!(base, diff_cwd, "different cwd must not collide");
        assert_ne!(base, diff_ov, "different --override-input must not collide");
        assert_ne!(base, diff_impure, "--impure must not collide with pure");
        assert_ne!(base, diff_arg, "--arg must not collide");
    }

    #[test]
    fn cli_parses_new_subcommands_test_bench_doc_doctor_pull_and_metrics() {
        let cli_test = Cli::try_parse_from([
            "jix",
            "test",
            "-E",
            "{ testA = { expr = 1; expected = 1; }; }",
            "--filter",
            "testA",
            "--json",
        ])
        .expect("parse jix test");
        assert!(matches!(cli_test.command, Commands::Test(_)));

        let cli_bench = Cli::try_parse_from([
            "jix",
            "bench",
            "-E",
            "1 + 1",
            "--runs",
            "3",
            "--compare-nix",
            "--max-regression",
            "10",
        ])
        .expect("parse jix bench");
        assert!(matches!(cli_bench.command, Commands::Bench(_)));

        let cli_doc =
            Cli::try_parse_from(["jix", "doc", "fromYAMLDocs", "--json"]).expect("parse jix doc");
        assert!(matches!(cli_doc.command, Commands::Doc(_)));

        let cli_doctor =
            Cli::try_parse_from(["jix", "doctor", "--offline", "--json"]).expect("parse doctor");
        assert!(matches!(
            cli_doctor.command,
            Commands::Doctor { json: true }
        ));

        let cli_pull = Cli::try_parse_from([
            "jix",
            "pull",
            "--from",
            "https://cache.nixos.org",
            "--dry-run",
            ".#default",
        ])
        .expect("parse jix pull");
        assert!(matches!(cli_pull.command, Commands::Pull(_)));

        let cli_daemon = Cli::try_parse_from([
            "jix",
            "daemon",
            "start",
            "--foreground",
            "--metrics-listen",
            "127.0.0.1:9191",
        ])
        .expect("parse jix daemon start --metrics-listen");
        assert!(matches!(
            cli_daemon.command,
            Commands::Daemon {
                action: DaemonCommands::Start {
                    metrics_listen: Some(_),
                    ..
                }
            }
        ));
    }
}
