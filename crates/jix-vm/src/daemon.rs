//! Native Nix Daemon worker protocol client (`#![forbid(unsafe_code)]`).
//!
//! Speaks Nix worker protocol 1.35 (`0x0123`) over either:
//! - Local Unix socket (`daemon`, `auto`, `unix:///path/to/socket`, or `NIX_DAEMON_SOCKET_PATH`)
//! - Remote SSH daemon (`ssh-ng://[user@]host[:port]` via `ssh ... nix-daemon --stdio`)
//!
//! Supports `wopIsValidPath (1)`, `wopAddToStore (7, framed NAR)`, `wopAddTextToStore (8)`,
//! `wopBuildPaths (9)`, `wopAddIndirectRoot (12)`, `wopSetOptions (19)`,
//! `wopCollectGarbage (20)`, `wopQueryPathInfo (26)`, `wopQueryValidPaths (31)`,
//! `wopQueryMissing (40)`, and `wopAddMultipleToStore (44, batched framed upload)`.

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::io::{BufRead, BufReader, BufWriter, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::builtins::to_nix_base32;
use crate::config::{BuildProgressMode, JixConfig};
use crate::nar::{bytes_to_hex, write_nar_filtered, write_nar_regular_file};
use crate::vm::Vm;

const WORKER_MAGIC_1: u64 = 0x6e69_7863; // "nixc"
const WORKER_MAGIC_2: u64 = 0x6478_696f; // "dxio"
const TARGET_PROTOCOL: u64 = 0x0123; // Protocol 1.35

const WOP_IS_VALID_PATH: u64 = 1;
const WOP_ADD_TO_STORE: u64 = 7;
const WOP_ADD_TEXT_TO_STORE: u64 = 8;
const WOP_BUILD_PATHS: u64 = 9;
const WOP_ENSURE_PATH: u64 = 10;
const WOP_ADD_INDIRECT_ROOT: u64 = 12;
const WOP_SET_OPTIONS: u64 = 19;
const WOP_COLLECT_GARBAGE: u64 = 20;
const WOP_QUERY_PATH_INFO: u64 = 26;
const WOP_QUERY_PATH_FROM_HASH_PART: u64 = 29;
const WOP_QUERY_VALID_PATHS: u64 = 31;
const WOP_OPTIMISE_STORE: u64 = 34;
const WOP_ADD_SIGNATURES: u64 = 37;
const WOP_QUERY_MISSING: u64 = 40;
const WOP_ADD_MULTIPLE_TO_STORE: u64 = 44;

const STDERR_NEXT: u64 = 0x6f6c_6d67;
const STDERR_READ: u64 = 0x6461_7461;
const STDERR_WRITE: u64 = 0x6461_7416;
const STDERR_LAST: u64 = 0x616c_7473;
const STDERR_ERROR: u64 = 0x6378_7470;
const STDERR_START_ACTIVITY: u64 = 0x5354_5254;
const STDERR_STOP_ACTIVITY: u64 = 0x5354_4f50;
const STDERR_RESULT: u64 = 0x5253_4c54;

/// Parsed Nix store / daemon connection URI (`--store`, `NIX_REMOTE`, `nix.conf`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StoreUri {
    LocalDaemon(PathBuf),
    SshNg {
        target: String,
        port: Option<u16>,
        remote_store: Option<String>,
    },
}

impl StoreUri {
    pub fn default_socket_path() -> PathBuf {
        let sock = std::env::var("NIX_DAEMON_SOCKET_PATH")
            .unwrap_or_else(|_| "/nix/var/nix/daemon-socket/socket".to_owned());
        PathBuf::from(sock)
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        if s.is_empty() || s == "auto" || s == "daemon" {
            return Ok(Self::LocalDaemon(Self::default_socket_path()));
        }
        if let Some(rest) = s.strip_prefix("unix://") {
            let path = rest.split('?').next().unwrap_or(rest);
            let p = if path.is_empty() {
                Self::default_socket_path()
            } else {
                PathBuf::from(path)
            };
            return Ok(Self::LocalDaemon(p));
        }
        if let Some(rest) = s
            .strip_prefix("ssh-ng://")
            .or_else(|| s.strip_prefix("ssh://"))
        {
            let (authority, query) = rest.split_once('?').unwrap_or((rest, ""));
            let authority = authority.trim_end_matches('/');
            if authority.is_empty() {
                return Err(format!("missing host in remote daemon URI '{raw}'"));
            }
            let (target, port) = if let Some((h, p_str)) = authority.rsplit_once(':')
                && let Ok(p) = p_str.parse::<u16>()
            {
                (h.to_owned(), Some(p))
            } else {
                (authority.to_owned(), None)
            };
            let mut remote_store = None;
            for kv in query.split('&') {
                if let Some((k, v)) = kv.split_once('=')
                    && k == "remote-store"
                {
                    remote_store = Some(v.to_owned());
                }
            }
            return Ok(Self::SshNg {
                target,
                port,
                remote_store,
            });
        }
        Err(format!(
            "unsupported Nix store URI '{raw}' (expected 'daemon', 'unix:///...', or 'ssh-ng://[user@]host[:port]')"
        ))
    }
}

/// A derivation evaluated by `jix` that can be materialized into `/nix/store` via `nix-daemon`.
#[derive(Clone, Debug)]
pub struct PendingDrv {
    pub drv_path: String,
    pub suffix: String,
    pub aterm: String,
    pub modulo_hash: String,
    pub refs: Vec<String>,
    pub input_drvs: Vec<String>,
    pub outputs: BTreeMap<String, String>,
}

/// A `builtins.toFile` text artifact that can be materialized via `wopAddTextToStore`.
#[derive(Clone, Debug)]
pub struct PendingTextFile {
    pub store_path: String,
    pub name: String,
    pub content: String,
    pub refs: Vec<String>,
}

/// A local filesystem file/directory coerced to a Nix store path (with optional `filterSource` /
/// `builtins.path` predicate allow-list) that can be uploaded via `wopAddToStore` NAR streaming.
#[derive(Clone, Debug)]
pub struct PendingStorePath {
    pub fs_path: PathBuf,
    pub name: String,
    pub allowed_files: Option<BTreeSet<PathBuf>>,
    /// `true` for recursive NAR hashing (`fixed:r:sha256`, default), `false` for flat-file
    /// hashing (`fixed:sha256`, e.g. `builtins.path { recursive = false; }` / `builtins.fetchurl`).
    pub recursive: bool,
}

/// Result of building a derivation through `nix-daemon`.
#[derive(Clone, Debug)]
pub struct BuildOutcome {
    pub drv_path: String,
    pub output_path: String,
    pub was_already_valid: bool,
    pub drvs_uploaded: usize,
    pub srcs_uploaded: usize,
}

/// Garbage collection action for `wopCollectGarbage (20)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GcAction {
    ReturnLive = 0,
    ReturnDead = 1,
    DeleteDead = 2,
    DeleteSpecific = 3,
}

/// Metadata returned by `nix-daemon` for a valid `/nix/store/...` path (`wopQueryPathInfo`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PathInfo {
    pub store_path: String,
    pub deriver: String,
    pub nar_hash: String,
    pub references: Vec<String>,
    pub registration_time: u64,
    pub nar_size: u64,
    pub ultimate: bool,
    pub sigs: Vec<String>,
    pub ca: String,
}

/// Metadata returned by `nix-daemon` for `wopQueryMissing (40)` (used by `jix build --dry-run`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MissingPaths {
    pub will_build: Vec<String>,
    pub will_substitute: Vec<String>,
    pub unknown: Vec<String>,
    pub download_size: u64,
    pub nar_size: u64,
}

impl MissingPaths {
    /// Format an upstream-Nix-compatible `--dry-run` summary.
    pub fn format_summary(&self, total_targets: usize) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        if self.will_build.is_empty() && self.will_substitute.is_empty() && self.unknown.is_empty()
        {
            let _ = writeln!(
                out,
                "✓ all {total_targets} target(s) are already in /nix/store"
            );
            return out;
        }
        if !self.will_build.is_empty() {
            let _ = writeln!(
                out,
                "these {} derivation(s) will be built:",
                self.will_build.len()
            );
            for p in &self.will_build {
                let _ = writeln!(out, "  {p}");
            }
        }
        if !self.will_substitute.is_empty() {
            let _ = writeln!(
                out,
                "these {} path(s) will be fetched ({} download, {} unpacked):",
                self.will_substitute.len(),
                format_bytes(self.download_size),
                format_bytes(self.nar_size),
            );
            for p in &self.will_substitute {
                let _ = writeln!(out, "  {p}");
            }
        }
        if !self.unknown.is_empty() {
            let _ = writeln!(
                out,
                "don't know how to build these {} path(s):",
                self.unknown.len()
            );
            for p in &self.unknown {
                let _ = writeln!(out, "  {p}");
            }
        }
        out
    }
}

/// A store object ready to stream via `wopAddMultipleToStore (44)` (both content-addressed
/// `.drv`/source uploads and full input-addressed closure copies).
#[derive(Clone, Debug)]
pub struct BatchStoreUploadItem {
    pub store_path: String,
    pub deriver: String,
    pub references: Vec<String>,
    pub registration_time: u64,
    pub ultimate: bool,
    pub sigs: Vec<String>,
    pub nar: Vec<u8>,
    pub nar_hash_hex: String,
    pub ca: String,
}

fn append_wire_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn append_wire_str(buf: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    append_wire_u64(buf, bytes.len() as u64);
    buf.extend_from_slice(bytes);
    let pad = (8 - (bytes.len() % 8)) % 8;
    if pad > 0 {
        buf.extend_from_slice(&[0u8; 8][..pad]);
    }
}

fn append_wire_strings(buf: &mut Vec<u8>, items: &[String]) {
    append_wire_u64(buf, items.len() as u64);
    for s in items {
        append_wire_str(buf, s);
    }
}

fn format_ssh_stderr_suffix(lines: &[String], ssh_target: Option<&str>) -> String {
    if lines.is_empty() {
        return String::new();
    }
    let joined = lines.join(" | ");
    if joined.contains("Host key verification failed") {
        let hint = match ssh_target {
            Some(t) => format!(
                "; hint: verify host key with 'ssh {t}' once or configure StrictHostKeyChecking in ~/.ssh/config"
            ),
            None => {
                "; hint: verify host key with ssh once or configure StrictHostKeyChecking in ~/.ssh/config"
                    .to_owned()
            }
        };
        format!(" (ssh stderr: {joined}{hint})")
    } else {
        format!(" (ssh stderr: {joined})")
    }
}

/// Build the remote command executed over SSH for `ssh-ng://` stores.
///
/// Wraps `exec nix-daemon --stdio` in `sh -c` with standard NixOS / `nix-darwin` / macOS Nix
/// bin paths appended to `PATH` so non-interactive SSH sessions on macOS (where `sshd` sets a
/// minimal `/usr/bin:/bin:/usr/sbin:/sbin` `PATH`) and non-POSIX login shells (e.g. `fish`)
/// locate `nix-daemon` without requiring manual remote shell edits.
fn ssh_ng_remote_command(remote_store: Option<&str>, use_sudo: bool) -> String {
    const NIX_PATH: &str = "$PATH:/run/current-system/sw/bin:/nix/var/nix/profiles/default/bin";
    let prefix = if use_sudo { "sudo -n " } else { "" };
    match remote_store {
        Some(rs) => {
            let escaped = rs.replace('\'', "'\\''");
            format!(
                "sh -c 'PATH=\"{NIX_PATH}\" NIX_REMOTE=\"$1\" exec {prefix}nix-daemon --stdio' _ '{escaped}'"
            )
        }
        None => format!("sh -c 'PATH=\"{NIX_PATH}\" exec {prefix}nix-daemon --stdio'"),
    }
}

/// Transport-generic Nix daemon worker client (supports local Unix socket AND `ssh-ng://` stdio).
pub struct NixDaemonClient {
    reader: BufReader<Box<dyn Read>>,
    writer: BufWriter<Box<dyn Write>>,
    child: Option<Child>,
    ssh_stderr: Option<Arc<Mutex<Vec<String>>>>,
    ssh_target: Option<String>,
    is_remote: bool,
    remote_trusted: Option<bool>,
    proto: u64,
    print_build_logs: bool,
    build_progress: BuildProgressMode,
    pub daemon_nix_version: String,
}

impl Drop for NixDaemonClient {
    fn drop(&mut self) {
        if let Some(ref mut ch) = self.child {
            let _ = ch.kill();
            let _ = ch.wait();
        }
    }
}

impl NixDaemonClient {
    /// Connect using an explicit URI override, `NIX_REMOTE`, `nix.conf`, or default Unix socket.
    pub fn connect_configured(override_uri: Option<&str>, cfg: &JixConfig) -> Result<Self, String> {
        let raw = override_uri.or(cfg.store.as_deref()).unwrap_or("daemon");
        let uri = StoreUri::parse(raw)?;
        let mut client = Self::connect_uri(&uri)?;
        // On remote `ssh-ng://` targets (e.g. `jix fleet` with `buildOnTarget = true` on a
        // brand-new NixOS box before `trusted-users` has been applied), if the SSH user is
        // untrusted by the remote daemon and we have local binary caches to forward, try
        // non-interactive `sudo -n nix-daemon --stdio` so the daemon accepts our forwarded
        // `extra-substituters` and `extra-trusted-public-keys`.
        if let StoreUri::SshNg {
            ref target,
            port,
            ref remote_store,
        } = uri
            && cfg.forward_substituters
            && !cfg.offline
            && client.remote_trusted == Some(false)
            && cfg.has_custom_substituters()
            && !target.starts_with("root@")
            && let Ok(elevated) =
                Self::connect_ssh_ng_with_sudo(target, port, remote_store.as_deref(), true)
            && elevated.remote_trusted != Some(false)
        {
            client = elevated;
        }
        client.print_build_logs = cfg.print_build_logs;
        client.build_progress = cfg.build_progress;
        client.apply_config_options(cfg)?;
        Ok(client)
    }

    pub fn connect_default() -> Result<Self, String> {
        let cfg = JixConfig::load();
        Self::connect_configured(None, &cfg)
    }

    pub fn connect_uri(uri: &StoreUri) -> Result<Self, String> {
        match uri {
            StoreUri::LocalDaemon(socket_path) => Self::connect_unix(socket_path),
            StoreUri::SshNg {
                target,
                port,
                remote_store,
            } => Self::connect_ssh_ng(target, *port, remote_store.as_deref()),
        }
    }

    #[cfg(unix)]
    fn connect_unix(socket_path: &Path) -> Result<Self, String> {
        use std::os::unix::net::UnixStream;
        let stream = UnixStream::connect(socket_path).map_err(|e| {
            format!(
                "failed to connect to nix-daemon at '{}': {e}",
                socket_path.display()
            )
        })?;
        let read_stream = stream
            .try_clone()
            .map_err(|e| format!("failed to clone daemon socket: {e}"))?;
        Self::from_streams(Box::new(read_stream), Box::new(stream), None)
    }

    #[cfg(not(unix))]
    fn connect_unix(_socket_path: &Path) -> Result<Self, String> {
        Err(
            "local Unix nix-daemon sockets are only supported on Unix (use --store ssh-ng://host)"
                .to_owned(),
        )
    }

    fn connect_ssh_ng(
        target: &str,
        port: Option<u16>,
        remote_store: Option<&str>,
    ) -> Result<Self, String> {
        Self::connect_ssh_ng_with_sudo(target, port, remote_store, false)
    }

    fn connect_ssh_ng_with_sudo(
        target: &str,
        port: Option<u16>,
        remote_store: Option<&str>,
        use_sudo: bool,
    ) -> Result<Self, String> {
        let mut cmd = Command::new("ssh");
        // BatchMode=yes prevents OpenSSH from opening `/dev/tty` for interactive prompts
        // (host keys, passphrases, passwords) while honoring `~/.ssh/config` host key policy.
        cmd.args([
            "-x",
            "-a",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
        ]);
        if let Some(p) = port {
            cmd.arg("-p").arg(p.to_string());
        }
        cmd.arg(target);
        cmd.arg(ssh_ng_remote_command(remote_store, use_sudo));
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            format!("failed to spawn ssh for remote nix-daemon 'ssh-ng://{target}': {e}")
        })?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "failed to acquire ssh stdin".to_owned())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "failed to acquire ssh stdout".to_owned())?;
        let ssh_stderr = Arc::new(Mutex::new(Vec::<String>::new()));
        if let Some(err_pipe) = child.stderr.take() {
            let buf = Arc::clone(&ssh_stderr);
            std::thread::spawn(move || {
                for line in BufReader::new(err_pipe).lines().map_while(Result::ok) {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    if let Ok(mut guard) = buf.lock() {
                        if guard.len() >= 32 {
                            guard.remove(0);
                        }
                        guard.push(trimmed.to_owned());
                    }
                }
            });
        }
        let ssh_hint_target = match port {
            Some(p) => format!("-p {p} {target}"),
            None => target.to_owned(),
        };
        Self::from_streams_with_ssh_stderr(
            Box::new(stdout),
            Box::new(stdin),
            Some(child),
            Some(ssh_stderr),
            Some(ssh_hint_target),
        )
    }

    /// Construct a client over arbitrary `Read`/`Write` streams and perform the Nix 1.35 handshake.
    pub fn from_streams(
        reader: Box<dyn Read>,
        writer: Box<dyn Write>,
        child: Option<Child>,
    ) -> Result<Self, String> {
        Self::from_streams_with_ssh_stderr(reader, writer, child, None, None)
    }

    fn from_streams_with_ssh_stderr(
        reader: Box<dyn Read>,
        writer: Box<dyn Write>,
        child: Option<Child>,
        ssh_stderr: Option<Arc<Mutex<Vec<String>>>>,
        ssh_target: Option<String>,
    ) -> Result<Self, String> {
        let is_remote = ssh_target.is_some();
        let mut client = Self {
            reader: BufReader::new(reader),
            writer: BufWriter::new(writer),
            child,
            ssh_stderr,
            ssh_target,
            is_remote,
            remote_trusted: None,
            proto: TARGET_PROTOCOL,
            print_build_logs: false,
            build_progress: BuildProgressMode::Auto,
            daemon_nix_version: String::new(),
        };
        if let Err(e) = client.handshake() {
            let suffix = client.ssh_stderr_suffix();
            return Err(format!("{e}{suffix}"));
        }
        Ok(client)
    }

    fn ssh_stderr_suffix(&self) -> String {
        let Some(ref buf) = self.ssh_stderr else {
            return String::new();
        };
        // Give the background stderr reader a brief moment to collect SSH's final error line.
        std::thread::sleep(Duration::from_millis(20));
        let Ok(guard) = buf.lock() else {
            return String::new();
        };
        format_ssh_stderr_suffix(&guard, self.ssh_target.as_deref())
    }

    fn handshake(&mut self) -> Result<(), String> {
        self.w_u64(WORKER_MAGIC_1)?;
        self.flush()?;

        let magic2 = self.r_u64()?;
        if magic2 != WORKER_MAGIC_2 {
            return Err(format!(
                "unexpected nix-daemon magic: expected {WORKER_MAGIC_2:#x}, got {magic2:#x}"
            ));
        }
        let daemon_ver = self.r_u64()?;
        self.proto = daemon_ver.min(TARGET_PROTOCOL);
        self.w_u64(self.proto)?;
        if self.proto >= 0x010e {
            self.w_u64(0)?; // cpu_affinity = none
        }
        if self.proto >= 0x010b {
            self.w_u64(0)?; // reserve_space (obsolete)
        }
        self.flush()?;

        if self.proto >= 0x0121 {
            self.daemon_nix_version = self.r_string()?;
        }
        if self.proto >= 0x0123 {
            let trust = self.r_u64()?;
            self.remote_trusted = match trust {
                1 => Some(true),
                2 => Some(false),
                _ => None,
            };
        }
        self.process_stderr(false)?;
        Ok(())
    }

    /// Build the `(key, value)` `wopSetOptions` override pairs for this daemon connection.
    fn build_option_overrides(&self, cfg: &JixConfig) -> Vec<(String, String)> {
        let mut overrides: Vec<(String, String)> = Vec::new();
        if self.is_remote && cfg.forward_substituters && !cfg.offline {
            let subs = cfg.effective_substituters();
            if !subs.is_empty() {
                overrides.push(("extra-substituters".to_owned(), subs.join(" ")));
            }
            let keys = cfg.effective_trusted_public_keys();
            if !keys.is_empty() {
                overrides.push(("extra-trusted-public-keys".to_owned(), keys.join(" ")));
            }
        } else {
            if !cfg.extra_substituters.is_empty() {
                overrides.push((
                    "extra-substituters".to_owned(),
                    cfg.extra_substituters.join(" "),
                ));
            }
            if !cfg.extra_trusted_public_keys.is_empty() {
                overrides.push((
                    "extra-trusted-public-keys".to_owned(),
                    cfg.extra_trusted_public_keys.join(" "),
                ));
            }
        }
        if let Some(ref builders) = cfg.builders {
            overrides.push(("builders".to_owned(), builders.clone()));
        }
        overrides
    }

    /// Forward relevant `nix.conf` build options to the daemon via `wopSetOptions (19)`.
    fn apply_config_options(&mut self, cfg: &JixConfig) -> Result<(), String> {
        let overrides = self.build_option_overrides(cfg);
        if self.is_remote
            && cfg.forward_substituters
            && !cfg.offline
            && self.remote_trusted == Some(false)
            && cfg.has_custom_substituters()
        {
            let tgt = self.ssh_target.as_deref().unwrap_or("remote host");
            eprintln!(
                "jix: note: remote nix-daemon on {tgt} does not trust this SSH user yet; \
                 forwarded local binary caches may be ignored until 'trusted-users' includes this user \
                 (or connect as root / enable passwordless sudo)"
            );
        }
        if overrides.is_empty()
            && cfg.max_jobs.is_none()
            && cfg.cores.is_none()
            && !cfg.keep_going
            && !cfg.print_build_logs
        {
            return Ok(());
        }

        let default_jobs = std::thread::available_parallelism()
            .map(|n| n.get() as u64)
            .unwrap_or(1);

        // wopSetOptions (19) wire format (protocol >= 1.12)
        self.w_u64(WOP_SET_OPTIONS)?;
        self.w_u64(0)?; // keepFailed
        self.w_u64(u64::from(cfg.keep_going))?; // keepGoing
        self.w_u64(0)?; // tryFallback
        self.w_u64(3)?; // verbosity (lvlInfo — preserves actBuild/actSubstitute progress)
        self.w_u64(cfg.max_jobs.unwrap_or(default_jobs))?; // maxBuildJobs (never 0 unless explicitly requested)
        self.w_u64(0)?; // maxSilentTime
        self.w_u64(1)?; // useBuildHook (obsolete)
        self.w_u64(u64::from(cfg.print_build_logs))?; // verboseBuild
        self.w_u64(0)?; // logType (obsolete)
        self.w_u64(0)?; // printBuildTrace (obsolete)
        self.w_u64(cfg.cores.unwrap_or(0))?; // buildCores (0 = all cores in Nix)
        self.w_u64(1)?; // useSubstitutes
        self.w_u64(overrides.len() as u64)?;
        for (k, v) in &overrides {
            self.w_str(k)?;
            self.w_str(v)?;
        }
        self.flush()?;
        self.process_stderr(false)?;
        Ok(())
    }

    pub fn is_valid_path(&mut self, store_path: &str) -> Result<bool, String> {
        self.w_u64(WOP_IS_VALID_PATH)?;
        self.w_str(store_path)?;
        self.flush()?;
        self.process_stderr(false)?;
        Ok(self.r_u64()? != 0)
    }

    /// Batch-query which store paths in `store_paths` are already valid on the connected daemon
    /// (`wopQueryValidPaths (31)`), collapsing thousands of per-path RTTs into a single RPC.
    pub fn query_valid_paths(&mut self, store_paths: &[String]) -> Result<HashSet<String>, String> {
        if store_paths.is_empty() {
            return Ok(HashSet::new());
        }
        let mut valid = HashSet::new();
        for chunk in store_paths.chunks(4096) {
            self.w_u64(WOP_QUERY_VALID_PATHS)?;
            self.w_strings(chunk)?;
            if self.proto >= 0x011b {
                self.w_u64(0)?; // maybeSubstitute = false
            }
            self.flush()?;
            self.process_stderr(false)?;
            for p in self.r_strings()? {
                valid.insert(p);
            }
        }
        Ok(valid)
    }

    /// Upload a topologically ordered batch of content-addressed store objects (`.drv` ATerms,
    /// `builtins.toFile` texts, and local/virtual `inputSrcs`) in a single framed stream via
    /// `wopAddMultipleToStore (44)`.
    ///
    /// Sends `dont_check_sigs = 0` so content-addressed items (`text:sha256:...`,
    /// `fixed:r:sha256:...`, `fixed:sha256:...`) verify natively on the daemon without requiring
    /// `trusted-users` privileges.
    pub fn add_multiple_to_store(&mut self, items: &[BatchStoreUploadItem]) -> Result<(), String> {
        self.add_multiple_to_store_with_opts(items, false)
    }

    /// Upload a topologically ordered batch of store objects via `wopAddMultipleToStore (44)`,
    /// optionally setting `dont_check_sigs = true` (equivalent to `nix copy --no-check-sigs`
    /// when pushing locally built unsigned paths to a target host where the user is trusted).
    pub fn add_multiple_to_store_with_opts(
        &mut self,
        items: &[BatchStoreUploadItem],
        dont_check_sigs: bool,
    ) -> Result<(), String> {
        if items.is_empty() {
            return Ok(());
        }
        self.w_u64(WOP_ADD_MULTIPLE_TO_STORE)?;
        self.w_u64(0)?; // repair = false
        self.w_u64(u64::from(dont_check_sigs))?;

        const FRAME_CAP: usize = 64 * 1024;
        let mut frame_buf: Vec<u8> = Vec::with_capacity(FRAME_CAP);

        let flush_frame = |client: &mut Self, buf: &mut Vec<u8>| -> Result<(), String> {
            if buf.is_empty() {
                return Ok(());
            }
            client.w_u64(buf.len() as u64)?;
            client
                .writer
                .write_all(buf)
                .map_err(|e| format!("nix-daemon batch write error: {e}"))?;
            buf.clear();
            Ok(())
        };

        let write_framed =
            |client: &mut Self, buf: &mut Vec<u8>, mut data: &[u8]| -> Result<(), String> {
                while !data.is_empty() {
                    let avail = FRAME_CAP - buf.len();
                    if avail == 0 {
                        flush_frame(client, buf)?;
                    }
                    let avail = FRAME_CAP - buf.len();
                    if buf.is_empty() && data.len() >= FRAME_CAP {
                        let chunk = &data[..FRAME_CAP];
                        client.w_u64(chunk.len() as u64)?;
                        client
                            .writer
                            .write_all(chunk)
                            .map_err(|e| format!("nix-daemon batch write error: {e}"))?;
                        data = &data[FRAME_CAP..];
                    } else {
                        let take = avail.min(data.len());
                        buf.extend_from_slice(&data[..take]);
                        data = &data[take..];
                    }
                }
                Ok(())
            };

        let count_bytes = (items.len() as u64).to_le_bytes();
        write_framed(self, &mut frame_buf, &count_bytes)?;

        let mut meta_buf: Vec<u8> = Vec::with_capacity(512);
        for item in items {
            meta_buf.clear();
            append_wire_str(&mut meta_buf, &item.store_path);
            append_wire_str(&mut meta_buf, &item.deriver);
            append_wire_str(&mut meta_buf, &item.nar_hash_hex);
            append_wire_strings(&mut meta_buf, &item.references);
            append_wire_u64(&mut meta_buf, item.registration_time);
            append_wire_u64(&mut meta_buf, item.nar.len() as u64);
            append_wire_u64(&mut meta_buf, u64::from(item.ultimate));
            append_wire_strings(&mut meta_buf, &item.sigs);
            append_wire_str(&mut meta_buf, &item.ca);

            write_framed(self, &mut frame_buf, &meta_buf)?;
            write_framed(self, &mut frame_buf, &item.nar)?;
        }

        flush_frame(self, &mut frame_buf)?;
        self.w_u64(0)?; // end of FramedSink
        self.flush()?;
        self.process_stderr(false)?;
        Ok(())
    }

    /// Register an existing local symlink pointing into `/nix/store/...` as an indirect
    /// Nix GC root via `wopAddIndirectRoot (12)` (identical to `nix-direnv` / `nix-store --add-root --indirect`).
    pub fn add_indirect_root(&mut self, symlink_path: &str) -> Result<(), String> {
        self.w_u64(WOP_ADD_INDIRECT_ROOT)?;
        self.w_str(symlink_path)?;
        self.flush()?;
        self.process_stderr(false)?;
        let _ = self.r_u64()?;
        Ok(())
    }

    fn read_path_info_response(&mut self, store_path: &str) -> Result<Option<PathInfo>, String> {
        self.process_stderr(false)?;
        let valid = self.r_u64()?;
        if valid == 0 {
            return Ok(None);
        }
        let deriver = self.r_string()?;
        let nar_hash = self.r_string()?;
        let n_refs = self.r_u64()?;
        let mut references = Vec::with_capacity(n_refs as usize);
        for _ in 0..n_refs {
            references.push(self.r_string()?);
        }
        let registration_time = self.r_u64()?;
        let nar_size = self.r_u64()?;
        let mut ultimate = false;
        let mut sigs = Vec::new();
        let mut ca = String::new();
        if self.proto >= 0x0110 {
            ultimate = self.r_u64()? != 0;
            let n_sigs = self.r_u64()?;
            sigs.reserve(n_sigs as usize);
            for _ in 0..n_sigs {
                sigs.push(self.r_string()?);
            }
            ca = self.r_string()?;
        }
        Ok(Some(PathInfo {
            store_path: store_path.to_owned(),
            deriver,
            nar_hash,
            references,
            registration_time,
            nar_size,
            ultimate,
            sigs,
            ca,
        }))
    }

    /// Query full path metadata (deriver, references, NAR hash, unpacked NAR size, sigs, CA) via
    /// `wopQueryPathInfo (26)`. Returns `Ok(None)` if the store path is not valid.
    pub fn query_path_info(&mut self, store_path: &str) -> Result<Option<PathInfo>, String> {
        self.w_u64(WOP_QUERY_PATH_INFO)?;
        self.w_str(store_path)?;
        self.flush()?;
        self.read_path_info_response(store_path)
    }

    /// Pipelined batch `wopQueryPathInfo (26)` over the daemon stream (up to 64 requests per flush),
    /// returning metadata in the exact order of `store_paths`.
    pub fn query_path_infos(
        &mut self,
        store_paths: &[String],
    ) -> Result<Vec<Option<PathInfo>>, String> {
        let mut out = Vec::with_capacity(store_paths.len());
        for wave in store_paths.chunks(64) {
            for p in wave {
                self.w_u64(WOP_QUERY_PATH_INFO)?;
                self.w_str(p)?;
            }
            self.flush()?;
            for p in wave {
                out.push(self.read_path_info_response(p)?);
            }
        }
        Ok(out)
    }

    /// Walk the full transitive runtime closure of `root_path` natively via pipelined BFS waves of
    /// `wopQueryPathInfo (26)` (up to 64 paths per RTT) over a single persistent daemon connection,
    /// returning every reachable `PathInfo` with exact NAR sizes, references, and signatures.
    pub fn query_closure(&mut self, root_path: &str) -> Result<Vec<PathInfo>, String> {
        const WAVE_SIZE: usize = 64;
        let mut visited: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        let mut out: Vec<PathInfo> = Vec::new();
        let mut wave: Vec<String> = Vec::with_capacity(WAVE_SIZE);

        visited.insert(root_path.to_owned());
        queue.push_back(root_path.to_owned());

        while !queue.is_empty() {
            wave.clear();
            while wave.len() < WAVE_SIZE {
                let Some(cur) = queue.pop_front() else {
                    break;
                };
                wave.push(cur);
            }
            for cur in &wave {
                self.w_u64(WOP_QUERY_PATH_INFO)?;
                self.w_str(cur)?;
            }
            self.flush()?;
            for cur in &wave {
                if let Some(info) = self.read_path_info_response(cur)? {
                    for r in &info.references {
                        if visited.insert(r.clone()) {
                            queue.push_back(r.clone());
                        }
                    }
                    out.push(info);
                }
            }
        }

        if out.is_empty() {
            return Err(format!(
                "store path '{root_path}' is not valid in nix-daemon"
            ));
        }
        Ok(out)
    }

    /// Query the lowercase hex SHA-256 NAR hash of an existing store path via `wopQueryPathInfo (26)`.
    pub fn query_path_nar_hash_hex(&mut self, store_path: &str) -> Result<Option<String>, String> {
        let Some(info) = self.query_path_info(store_path)? else {
            return Ok(None);
        };
        // `nar_hash` is lowercase 64-char hex SHA-256 (or `sha256:...` on newer formats)
        let hex = info
            .nar_hash
            .strip_prefix("sha256:")
            .unwrap_or(&info.nar_hash);
        if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            Ok(Some(hex.to_ascii_lowercase()))
        } else {
            Ok(None)
        }
    }

    pub fn add_text_to_store(
        &mut self,
        suffix: &str,
        text: &str,
        refs: &[String],
    ) -> Result<String, String> {
        self.w_u64(WOP_ADD_TEXT_TO_STORE)?;
        self.w_str(suffix)?;
        self.w_str(text)?;
        self.w_strings(refs)?;
        self.flush()?;
        self.process_stderr(false)?;
        self.r_string()
    }

    /// Upload a local file/directory (optionally filtered) via `wopAddToStore (7)`:
    /// - `recursive == true`: sends `"fixed:r:sha256"` with a canonical NAR framed stream.
    /// - `recursive == false`: sends `"fixed:sha256"` with the raw flat file bytes framed stream
    ///   (`builtins.path { recursive = false; }` / `builtins.fetchurl`).
    pub fn add_path_to_store(
        &mut self,
        name: &str,
        fs_path: &Path,
        allowed: Option<&BTreeSet<PathBuf>>,
        recursive: bool,
    ) -> Result<String, String> {
        self.add_path_to_store_with_refs(name, fs_path, allowed, recursive, &[])
    }

    /// Upload a local file/directory (optionally filtered) with explicit runtime store references
    /// via `wopAddToStore (7)`. Used by `jix profile` to register a content-addressed
    /// `/nix/store/<hash>-profile` directory whose `references` keep all installed element store
    /// paths alive during Nix garbage collection.
    pub fn add_path_to_store_with_refs(
        &mut self,
        name: &str,
        fs_path: &Path,
        allowed: Option<&BTreeSet<PathBuf>>,
        recursive: bool,
        refs: &[String],
    ) -> Result<String, String> {
        let payload = if recursive {
            let mut nar_buf = Vec::with_capacity(4096);
            write_nar_filtered(&mut nar_buf, fs_path, allowed)
                .map_err(|e| format!("failed to serialize NAR for '{}': {e}", fs_path.display()))?;
            nar_buf
        } else {
            std::fs::read(fs_path)
                .map_err(|e| format!("failed to read flat file '{}': {e}", fs_path.display()))?
        };

        let ca_method = if recursive {
            "fixed:r:sha256"
        } else {
            "fixed:sha256"
        };

        self.w_u64(WOP_ADD_TO_STORE)?;
        self.w_str(name)?;
        self.w_str(ca_method)?;
        self.w_strings(refs)?;
        self.w_u64(0)?; // repair = false

        // Framed source: chunks of (u64 len, raw bytes without padding), terminated by 0u64.
        for chunk in payload.chunks(65_536) {
            self.w_u64(chunk.len() as u64)?;
            self.writer
                .write_all(chunk)
                .map_err(|e| format!("nix-daemon NAR write error: {e}"))?;
        }
        self.w_u64(0)?;
        self.flush()?;
        self.process_stderr(false)?;

        // ValidPathInfo response (protocol >= 1.25):
        let store_path = self.r_string()?;
        let _deriver = self.r_string()?;
        let _nar_hash = self.r_string()?;
        let n_refs = self.r_u64()?;
        for _ in 0..n_refs {
            let _ = self.r_string()?;
        }
        let _reg_time = self.r_u64()?;
        let _nar_size = self.r_u64()?;
        let _ultimate = self.r_u64()?;
        let n_sigs = self.r_u64()?;
        for _ in 0..n_sigs {
            let _ = self.r_string()?;
        }
        let _ca = self.r_string()?;
        Ok(store_path)
    }

    pub fn build_paths(&mut self, derived_paths: &[String], verbose: bool) -> Result<(), String> {
        self.build_paths_with_mode(derived_paths, 0, verbose, None)
    }

    /// Build `derived_paths` over the Nix worker protocol, optionally routing live compact
    /// single-line progress updates to `on_status` (with `verbose = false` so callers such as
    /// `jix fleet` retain sole ownership of stderr).
    pub fn build_paths_with_status(
        &mut self,
        derived_paths: &[String],
        verbose: bool,
        on_status: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(), String> {
        self.build_paths_with_mode(derived_paths, 0, verbose, on_status)
    }

    /// Build `derived_paths` with an explicit Nix `BuildMode` (`0 = bmNormal`, `1 = bmRepair`, `2 = bmCheck`).
    pub fn build_paths_with_mode(
        &mut self,
        derived_paths: &[String],
        build_mode: u64,
        verbose: bool,
        on_status: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(), String> {
        self.w_u64(WOP_BUILD_PATHS)?;
        self.w_strings(derived_paths)?;
        self.w_u64(build_mode)?;
        self.flush()?;
        self.process_stderr_with_callback(verbose, on_status)?;
        let _res = self.r_u64()?;
        Ok(())
    }

    /// Query which derivations would be built and which store paths would be substituted
    /// for `derived_paths` without building anything (`wopQueryMissing (40)`).
    pub fn query_missing(&mut self, derived_paths: &[String]) -> Result<MissingPaths, String> {
        self.w_u64(WOP_QUERY_MISSING)?;
        self.w_strings(derived_paths)?;
        self.flush()?;
        self.process_stderr(false)?;
        let will_build = self.r_strings()?;
        let will_substitute = self.r_strings()?;
        let unknown = self.r_strings()?;
        let download_size = self.r_u64()?;
        let nar_size = self.r_u64()?;
        Ok(MissingPaths {
            will_build,
            will_substitute,
            unknown,
            download_size,
            nar_size,
        })
    }

    /// Ensure a plain `/nix/store/<hash>-<name>` path is valid locally by substituting it
    /// directly from configured binary caches (`wopEnsurePath (10)` — zero Nix evaluation!).
    pub fn ensure_path(&mut self, store_path: &str, verbose: bool) -> Result<(), String> {
        self.w_u64(WOP_ENSURE_PATH)?;
        self.w_str(store_path)?;
        self.flush()?;
        self.process_stderr(verbose)?;
        let _res = self.r_u64()?;
        Ok(())
    }

    /// Run Nix store garbage collection natively over the daemon protocol via
    /// `wopCollectGarbage (20)` (protocol 1.35).
    ///
    /// Wire format:
    /// - Request: `opcode(20)`, `action`, `pathsToDelete`, `ignoreLiveness`, `maxFreed`,
    ///   and 3 obsolete `u64` zeros.
    /// - Stderr stream (`process_stderr`).
    /// - Response: `deleted_paths` (`Vec<String>`), `bytes_freed` (`u64`), and 1 obsolete `u64`.
    pub fn collect_garbage(
        &mut self,
        action: GcAction,
        paths_to_delete: &[String],
        ignore_liveness: bool,
        max_freed: u64,
        verbose: bool,
    ) -> Result<(Vec<String>, u64), String> {
        self.w_u64(WOP_COLLECT_GARBAGE)?;
        self.w_u64(action as u64)?;
        self.w_strings(paths_to_delete)?;
        self.w_u64(u64::from(ignore_liveness))?;
        self.w_u64(max_freed)?;
        self.w_u64(0)?; // obsolete
        self.w_u64(0)?; // obsolete
        self.w_u64(0)?; // obsolete
        self.flush()?;
        self.process_stderr(verbose)?;

        let deleted_paths = self.r_strings()?;
        let bytes_freed = self.r_u64()?;
        let _obsolete_blocks_freed = self.r_u64()?;
        Ok((deleted_paths, bytes_freed))
    }

    /// Look up a full `/nix/store/<hash>-<name>` path from its 32-char nixbase32 hash part
    /// via `wopQueryPathFromHashPart (29)`.
    pub fn query_path_from_hash_part(&mut self, hash_part: &str) -> Result<Option<String>, String> {
        self.w_u64(WOP_QUERY_PATH_FROM_HASH_PART)?;
        self.w_str(hash_part)?;
        self.flush()?;
        self.process_stderr(false)?;
        let path = self.r_string()?;
        if path.is_empty() {
            Ok(None)
        } else {
            Ok(Some(path))
        }
    }

    /// Attach one or more Ed25519 signatures to an existing store path via `wopAddSignatures (37)`.
    pub fn add_signatures(&mut self, store_path: &str, sigs: &[String]) -> Result<(), String> {
        self.w_u64(WOP_ADD_SIGNATURES)?;
        self.w_str(store_path)?;
        self.w_strings(sigs)?;
        self.flush()?;
        self.process_stderr(false)?;
        let _ = self.r_u64()?;
        Ok(())
    }

    /// Deduplicate identical files in the Nix store via hard links (`wopOptimiseStore (34)`).
    pub fn optimise_store(&mut self, verbose: bool) -> Result<(), String> {
        self.w_u64(WOP_OPTIMISE_STORE)?;
        self.flush()?;
        self.process_stderr(verbose)?;
        let _ = self.r_u64()?;
        Ok(())
    }

    /// Convenience wrapper for full dead-path garbage collection (`gcDeleteDead = 2`,
    /// `pathsToDelete = []`, `ignoreLiveness = false`, `maxFreed = u64::MAX`).
    pub fn collect_garbage_dead(&mut self, verbose: bool) -> Result<(Vec<String>, u64), String> {
        self.collect_garbage(GcAction::DeleteDead, &[], false, u64::MAX, verbose)
    }

    fn process_stderr(&mut self, print_logs: bool) -> Result<(), String> {
        self.process_stderr_with_callback(print_logs, None)
    }

    fn process_stderr_with_callback(
        &mut self,
        print_logs: bool,
        mut on_status: Option<&mut dyn FnMut(&str)>,
    ) -> Result<(), String> {
        let stderr_is_tty = std::io::stderr().is_terminal();
        let mode = self.build_progress;
        let effective_enabled = print_logs && mode != BuildProgressMode::Quiet;
        let use_tty_dashboard =
            stderr_is_tty && matches!(mode, BuildProgressMode::Auto | BuildProgressMode::Verbose);
        let mut renderer = BuildProgressRenderer::new(
            std::io::stderr(),
            effective_enabled,
            use_tty_dashboard,
            detect_terminal_width(),
        );
        renderer.mode = mode;
        renderer.color_summary = stderr_is_tty
            && matches!(
                mode,
                BuildProgressMode::Auto
                    | BuildProgressMode::Verbose
                    | BuildProgressMode::Summary
                    | BuildProgressMode::FullSummary
            );
        renderer.track_only = !effective_enabled && on_status.is_some();
        renderer.print_build_logs = self.print_build_logs;
        let shared = std::sync::Mutex::new((renderer, false));
        let cv = std::sync::Condvar::new();
        let mut last_cb_status = String::new();
        let mut last_log_emit = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);

        let mut emit_status = |force: bool| {
            let Some(cb) = on_status.as_deref_mut() else {
                return;
            };
            if !force && last_log_emit.elapsed() < Duration::from_millis(60) {
                return;
            }
            let status = shared
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .0
                .format_compact_status();
            if let Some(s) = status
                && s != last_cb_status
            {
                cb(&s);
                last_cb_status = s;
                last_log_emit = Instant::now();
            }
        };

        std::thread::scope(|scope| {
            // Keep the spinner & elapsed timers ticking smoothly during silent build phases
            // (e.g. Rust fat-LTO linking or long C++ compilation units).
            if use_tty_dashboard && effective_enabled {
                scope.spawn(|| {
                    let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
                    while !guard.1 {
                        let (next_guard, _) = cv
                            .wait_timeout(guard, std::time::Duration::from_millis(125))
                            .unwrap_or_else(|e| e.into_inner());
                        guard = next_guard;
                        if guard.1 {
                            break;
                        }
                        if !guard.0.active.is_empty() {
                            guard.0.render_dashboard();
                        }
                    }
                });
            }

            let mut recent_stderr: Vec<String> = Vec::new();
            let res: Result<(), String> = (|| loop {
                let msg = match self.r_u64() {
                    Ok(m) => m,
                    Err(e) => {
                        shared
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .0
                            .on_finish(true);
                        let suffix = self.ssh_stderr_suffix();
                        return Err(format!("{e}{suffix}"));
                    }
                };
                match msg {
                    STDERR_LAST => {
                        shared
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .0
                            .on_finish(false);
                        return Ok(());
                    }
                    STDERR_NEXT => {
                        let line = self.r_string()?;
                        if recent_stderr.len() >= 64 {
                            recent_stderr.remove(0);
                        }
                        recent_stderr.push(line.clone());
                        shared
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .0
                            .on_stderr_next(&line);
                        emit_status(false);
                    }
                    STDERR_START_ACTIVITY => {
                        let act = self.r_u64()?;
                        let _lvl = self.r_u64()?;
                        let typ = self.r_u64()?;
                        let text = self.r_string()?;
                        let fields = self.read_fields()?;
                        let parent = self.r_u64()?;
                        shared
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .0
                            .on_start_activity(act, parent, typ, &text, &fields);
                        emit_status(true);
                    }
                    STDERR_STOP_ACTIVITY => {
                        let act = self.r_u64()?;
                        shared
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .0
                            .on_stop_activity(act);
                        emit_status(true);
                    }
                    STDERR_RESULT => {
                        let act = self.r_u64()?;
                        let typ = self.r_u64()?;
                        let fields = self.read_fields()?;
                        shared
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .0
                            .on_result(act, typ, &fields);
                        emit_status(typ != RES_BUILD_LOG_LINE);
                    }
                    STDERR_WRITE => {
                        let _bytes = self.r_bytes()?;
                    }
                    STDERR_READ => {
                        let _n = self.r_u64()?;
                    }
                    STDERR_ERROR => {
                        shared
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .0
                            .on_finish(true);
                        if self.proto >= 0x011a {
                            let _err_type = self.r_string()?;
                            let _level = self.r_u64()?;
                            let _name = self.r_string()?;
                            let err_msg = self.r_string()?;
                            let have_pos = self.r_u64()?;
                            if have_pos != 0 {
                                let _file = self.r_string()?;
                                let _line = self.r_u64()?;
                                let _col = self.r_u64()?;
                            }
                            let n_traces = self.r_u64()?;
                            for _ in 0..n_traces {
                                let tp = self.r_u64()?;
                                if tp != 0 {
                                    let _file = self.r_string()?;
                                    let _line = self.r_u64()?;
                                    let _col = self.r_u64()?;
                                }
                                let _tmsg = self.r_string()?;
                            }
                            let err_out = if !err_msg.contains("got:")
                                && recent_stderr.iter().any(|l| {
                                    l.contains("hash mismatch")
                                        || l.contains("specified:")
                                        || l.contains("got:")
                                }) {
                                format!("nix-daemon error: {err_msg}\n{}", recent_stderr.join("\n"))
                            } else {
                                format!("nix-daemon error: {err_msg}")
                            };
                            return Err(err_out);
                        } else {
                            let err_msg = self.r_string()?;
                            let _status = self.r_u64()?;
                            let err_out = if !err_msg.contains("got:")
                                && recent_stderr.iter().any(|l| {
                                    l.contains("hash mismatch")
                                        || l.contains("specified:")
                                        || l.contains("got:")
                                }) {
                                format!("nix-daemon error: {err_msg}\n{}", recent_stderr.join("\n"))
                            } else {
                                format!("nix-daemon error: {err_msg}")
                            };
                            return Err(err_out);
                        }
                    }
                    other => {
                        shared
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .0
                            .on_finish(true);
                        return Err(format!("unexpected nix-daemon stderr opcode: {other:#x}"));
                    }
                }
            })();

            {
                let mut guard = shared.lock().unwrap_or_else(|e| e.into_inner());
                guard.1 = true;
            }
            cv.notify_one();
            res
        })
    }

    fn read_fields(&mut self) -> Result<Vec<String>, String> {
        let count = self.r_u64()?;
        let mut out = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let kind = self.r_u64()?;
            if kind == 0 {
                let n = self.r_u64()?;
                out.push(n.to_string());
            } else {
                out.push(self.r_string()?);
            }
        }
        Ok(out)
    }

    fn flush(&mut self) -> Result<(), String> {
        self.writer
            .flush()
            .map_err(|e| format!("nix-daemon write flush error: {e}"))
    }

    fn w_u64(&mut self, v: u64) -> Result<(), String> {
        self.writer
            .write_all(&v.to_le_bytes())
            .map_err(|e| format!("nix-daemon write error: {e}"))
    }

    fn w_str(&mut self, s: &str) -> Result<(), String> {
        let bytes = s.as_bytes();
        self.w_u64(bytes.len() as u64)?;
        self.writer
            .write_all(bytes)
            .map_err(|e| format!("nix-daemon write error: {e}"))?;
        let pad = (8 - (bytes.len() % 8)) % 8;
        if pad > 0 {
            let zeros = [0u8; 8];
            self.writer
                .write_all(&zeros[..pad])
                .map_err(|e| format!("nix-daemon write error: {e}"))?;
        }
        Ok(())
    }

    fn w_strings(&mut self, list: &[String]) -> Result<(), String> {
        self.w_u64(list.len() as u64)?;
        for s in list {
            self.w_str(s)?;
        }
        Ok(())
    }

    fn r_u64(&mut self) -> Result<u64, String> {
        let mut buf = [0u8; 8];
        self.reader
            .read_exact(&mut buf)
            .map_err(|e| format!("nix-daemon read error: {e}"))?;
        Ok(u64::from_le_bytes(buf))
    }

    fn r_bytes(&mut self) -> Result<Vec<u8>, String> {
        let len = self.r_u64()? as usize;
        let mut buf = vec![0u8; len];
        self.reader
            .read_exact(&mut buf)
            .map_err(|e| format!("nix-daemon read error: {e}"))?;
        let pad = (8 - (len % 8)) % 8;
        if pad > 0 {
            let mut z = [0u8; 8];
            self.reader
                .read_exact(&mut z[..pad])
                .map_err(|e| format!("nix-daemon read error: {e}"))?;
        }
        Ok(buf)
    }

    fn r_string(&mut self) -> Result<String, String> {
        let b = self.r_bytes()?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }

    fn r_strings(&mut self) -> Result<Vec<String>, String> {
        let count = self.r_u64()? as usize;
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.r_string()?);
        }
        Ok(out)
    }
}

const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
const MAX_VISIBLE_TASKS: usize = 12;

// Nix `ActivityType` IDs (from CppNix `src/libutil/logging.hh`):
const ACT_COPY_PATH: u64 = 100;
const ACT_FILE_TRANSFER: u64 = 101;
const ACT_REALISE: u64 = 102;
const ACT_COPY_PATHS: u64 = 103;
const ACT_BUILDS: u64 = 104;
const ACT_BUILD: u64 = 105;
const ACT_QUERY_PATH_INFO: u64 = 106;
const ACT_QUERY_PATH_INFOS: u64 = 107;
const ACT_SUBSTITUTE: u64 = 108;

// Nix `ResultType` IDs (from CppNix `src/libutil/logging.hh`):
const RES_BUILD_LOG_LINE: u64 = 101;
const RES_SET_PHASE: u64 = 104;
const RES_PROGRESS: u64 = 105;
const RES_SET_EXPECTED: u64 = 106;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActivityKind {
    Build,
    Fetch,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ProgressCounts {
    done: u64,
    expected: u64,
    running: u64,
    failed: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SubstituterStats {
    paths: usize,
    bytes: u64,
    queries: u64,
}

/// Extract a normalized substituter origin (`https://host[:port]`, `s3://bucket`, `file://...`)
/// from a raw URL or Nix activity text (e.g. `copying path '...' from 'https://cache.nixos.org'`).
fn extract_substituter_origin(raw: &str) -> Option<String> {
    let pos = raw.find("://")?;
    // Walk backwards from `://` to capture scheme (`https`, `http`, `s3`, `file`, `ssh-ng`).
    let start = raw[..pos]
        .rfind(|c: char| !c.is_ascii_alphanumeric() && c != '+' && c != '-' && c != '.')
        .map(|i| i + 1)
        .unwrap_or(0);
    let rest = &raw[start..];
    let end = rest
        .find(|c: char| c.is_whitespace() || matches!(c, '\'' | '"' | ')' | '>'))
        .unwrap_or(rest.len());
    let url = &rest[..end];
    let (scheme, after) = url.split_once("://")?;
    if scheme.is_empty() || after.is_empty() {
        return None;
    }
    if scheme == "file" {
        return Some(url.trim_end_matches('/').to_owned());
    }
    let host = after.split('/').next().unwrap_or(after);
    if host.is_empty() {
        return None;
    }
    Some(format!("{scheme}://{host}"))
}

fn is_narinfo_transfer(text: &str, fields: &[String]) -> bool {
    fields.iter().any(|f| f.contains(".narinfo")) || text.contains(".narinfo")
}

fn is_query_info_activity(typ: u64, text: &str) -> bool {
    matches!(typ, ACT_QUERY_PATH_INFO | ACT_QUERY_PATH_INFOS)
        || text.starts_with("querying info about ")
}

#[derive(Clone, Debug)]
struct ActiveTask {
    id: u64,
    kind: ActivityKind,
    label: String,
    started: Instant,
    phase: Option<String>,
    last_log: Option<String>,
    substituter: Option<String>,
}

/// Live `nom`-style multi-line ANSI TUI build progress renderer (with clean plain-text,
/// `summary`, `full-summary`, `quiet`, and `verbose` modes).
struct BuildProgressRenderer<W: Write> {
    writer: W,
    enabled: bool,
    track_only: bool,
    is_tty: bool,
    color_summary: bool,
    mode: BuildProgressMode,
    print_build_logs: bool,
    max_width: usize,
    started_at: Instant,
    active: Vec<ActiveTask>,
    built_count: usize,
    fetched_count: usize,
    seen_build_failed: u64,
    seen_fetch_failed: u64,
    realise_act_id: Option<u64>,
    builds_act_id: Option<u64>,
    fetches_act_id: Option<u64>,
    builds_progress: Option<ProgressCounts>,
    fetches_progress: Option<ProgressCounts>,
    expected_download_bytes: u64,
    completed_download_bytes: u64,
    file_transfers: BTreeMap<u64, u64>,
    file_transfer_origins: BTreeMap<u64, String>,
    substituter_stats: BTreeMap<String, SubstituterStats>,
    total_cache_queries: u64,
    completed_builds: Vec<(String, f64)>,
    completed_fetches: Vec<(String, f64)>,
    last_generic_activity: Option<String>,
    had_activity: bool,
    rendered_lines: usize,
    spinner_tick: usize,
}

impl<W: Write> BuildProgressRenderer<W> {
    fn new(writer: W, enabled: bool, is_tty: bool, max_width: usize) -> Self {
        Self {
            writer,
            enabled,
            track_only: false,
            is_tty,
            color_summary: is_tty,
            mode: BuildProgressMode::Auto,
            print_build_logs: false,
            max_width: max_width.max(40),
            started_at: Instant::now(),
            active: Vec::new(),
            built_count: 0,
            fetched_count: 0,
            seen_build_failed: 0,
            seen_fetch_failed: 0,
            realise_act_id: None,
            builds_act_id: None,
            fetches_act_id: None,
            builds_progress: None,
            fetches_progress: None,
            expected_download_bytes: 0,
            completed_download_bytes: 0,
            file_transfers: BTreeMap::new(),
            file_transfer_origins: BTreeMap::new(),
            substituter_stats: BTreeMap::new(),
            total_cache_queries: 0,
            completed_builds: Vec::new(),
            completed_fetches: Vec::new(),
            last_generic_activity: None,
            had_activity: false,
            rendered_lines: 0,
            spinner_tick: 0,
        }
    }

    fn is_summary_only(&self) -> bool {
        matches!(
            self.mode,
            BuildProgressMode::Summary | BuildProgressMode::FullSummary
        )
    }

    /// Format a compact single-line live status string describing what this daemon connection
    /// is currently building/fetching (for multi-host UIs like `jix fleet`).
    fn format_compact_status(&self) -> Option<String> {
        let (built_done, built_total, fetched_done, fetched_total, _, _) = self.progress_totals();

        let mut counts: Vec<String> = Vec::new();
        if let Some(tot) = built_total {
            counts.push(format!("{built_done}/{tot} built"));
        } else if built_done > 0 {
            counts.push(format!("{built_done} built"));
        }
        if let Some(tot) = fetched_total {
            if self.expected_download_bytes >= 1024 {
                let dl_done = self
                    .current_download_bytes()
                    .min(self.expected_download_bytes);
                counts.push(format!(
                    "{fetched_done}/{tot} fetched ({}/{})",
                    format_bytes(dl_done),
                    format_bytes(self.expected_download_bytes)
                ));
            } else {
                counts.push(format!("{fetched_done}/{tot} fetched"));
            }
        } else if fetched_done > 0 {
            counts.push(format!("{fetched_done} fetched"));
        }
        let prefix = if counts.is_empty() {
            String::new()
        } else {
            format!("[{}] ", counts.join(" · "))
        };

        let builds: Vec<&ActiveTask> = self
            .active
            .iter()
            .filter(|t| t.kind == ActivityKind::Build)
            .collect();
        let fetches: Vec<&ActiveTask> = self
            .active
            .iter()
            .filter(|t| t.kind == ActivityKind::Fetch)
            .collect();

        if let Some(primary) = builds.last() {
            let extra = if builds.len() > 1 {
                format!(" (+{})", builds.len() - 1)
            } else {
                String::new()
            };
            let phase = primary
                .phase
                .as_deref()
                .map(|p| format!(" [{p}]"))
                .unwrap_or_default();
            let log = primary
                .last_log
                .as_deref()
                .map(|l| format!(" · {l}"))
                .unwrap_or_default();
            return Some(format!(
                "{prefix}building {}{extra}{phase}{log}",
                primary.label
            ));
        }

        if let Some(primary) = fetches.last() {
            let extra = if fetches.len() > 1 {
                format!(" (+{})", fetches.len() - 1)
            } else {
                String::new()
            };
            return Some(format!("{prefix}fetching {}{extra}", primary.label));
        }

        if let Some(ref msg) = self.last_generic_activity {
            return Some(format!("{prefix}{msg}"));
        }
        if !prefix.is_empty() {
            return Some(prefix.trim().to_owned());
        }
        None
    }

    fn clear_dashboard(&mut self) {
        if self.is_tty && self.rendered_lines > 0 {
            let buf = format!(
                "\x1b[?2026h\r\x1b[{}A\x1b[J\x1b[?2026l",
                self.rendered_lines
            );
            let _ = self.writer.write_all(buf.as_bytes());
            self.rendered_lines = 0;
        }
    }

    /// Atomically scroll a permanent completed/log line above the live dashboard and redraw
    /// the remaining active rows in a single synchronized-output write (zero flicker).
    fn emit_above_dashboard(&mut self, line: &str) {
        if !self.enabled {
            return;
        }
        if !self.is_tty {
            let _ = writeln!(self.writer, "{line}");
            return;
        }
        let lines = self.build_dashboard_lines();
        let mut buf = String::with_capacity(256 + line.len() + lines.len() * 128);
        buf.push_str("\x1b[?2026h");
        if self.rendered_lines > 0 {
            let _ = std::fmt::Write::write_fmt(
                &mut buf,
                format_args!("\r\x1b[{}A", self.rendered_lines),
            );
        } else {
            buf.push('\r');
        }
        let _ = std::fmt::Write::write_fmt(&mut buf, format_args!("\x1b[2K{line}\n"));
        for l in &lines {
            let _ = std::fmt::Write::write_fmt(&mut buf, format_args!("\x1b[2K{l}\n"));
        }
        buf.push_str("\x1b[J\x1b[?2026l");
        let _ = self.writer.write_all(buf.as_bytes());
        let _ = self.writer.flush();
        self.rendered_lines = lines.len();
    }

    fn progress_totals(
        &self,
    ) -> (
        usize,
        Option<usize>,
        usize,
        Option<usize>,
        Option<usize>,
        u64,
    ) {
        let built_failed = self.builds_progress.map(|p| p.failed).unwrap_or(0);
        let built_done = self
            .builds_progress
            .map(|p| p.done as usize)
            .unwrap_or(self.built_count)
            .max(self.built_count);
        let built_total = self
            .builds_progress
            .filter(|p| p.expected > 0)
            .map(|p| (p.expected as usize).max(built_done + built_failed as usize));

        let fetched_failed = self.fetches_progress.map(|p| p.failed).unwrap_or(0);
        let fetched_done = self
            .fetches_progress
            .map(|p| p.done as usize)
            .unwrap_or(self.fetched_count)
            .max(self.fetched_count);
        let fetched_total = self
            .fetches_progress
            .filter(|p| p.expected > 0)
            .map(|p| (p.expected as usize).max(fetched_done + fetched_failed as usize));

        let left_opt = if built_total.is_some() || fetched_total.is_some() {
            let b_left = built_total
                .map(|t| t.saturating_sub(built_done + built_failed as usize))
                .unwrap_or(0);
            let f_left = fetched_total
                .map(|t| t.saturating_sub(fetched_done + fetched_failed as usize))
                .unwrap_or(0);
            Some(b_left + f_left)
        } else {
            None
        };

        let failed_total = built_failed + fetched_failed;

        (
            built_done,
            built_total,
            fetched_done,
            fetched_total,
            left_opt,
            failed_total,
        )
    }

    fn current_download_bytes(&self) -> u64 {
        let inflight: u64 = self.file_transfers.values().copied().sum();
        self.completed_download_bytes.saturating_add(inflight)
    }

    fn render_dashboard(&mut self) {
        if !self.enabled || !self.is_tty {
            return;
        }
        let lines = self.build_dashboard_lines();
        if lines.is_empty() {
            self.clear_dashboard();
            let _ = self.writer.flush();
            return;
        }
        let mut buf = String::with_capacity(256 + lines.len() * 128);
        buf.push_str("\x1b[?2026h");
        if self.rendered_lines > 0 {
            let _ = std::fmt::Write::write_fmt(
                &mut buf,
                format_args!("\r\x1b[{}A", self.rendered_lines),
            );
        } else {
            buf.push('\r');
        }
        for line in &lines {
            let _ = std::fmt::Write::write_fmt(&mut buf, format_args!("\x1b[2K{line}\n"));
        }
        buf.push_str("\x1b[J\x1b[?2026l");
        let _ = self.writer.write_all(buf.as_bytes());
        self.rendered_lines = lines.len();
        let _ = self.writer.flush();
    }

    fn build_dashboard_lines(&mut self) -> Vec<String> {
        if self.active.is_empty() {
            return Vec::new();
        }
        let mut lines: Vec<String> = Vec::with_capacity(1 + self.active.len() * 2);
        // Reserve 2 columns so wide glyphs like `⚙` never trigger terminal auto-wrap.
        let safe_width = self.max_width.saturating_sub(2).max(36);

        // Header line with animated braille spinner, elapsed time, active/done/total & remaining counts
        let frame = SPINNER_FRAMES[self.spinner_tick % SPINNER_FRAMES.len()];
        self.spinner_tick = self.spinner_tick.wrapping_add(1);
        let elapsed = format_elapsed(self.started_at.elapsed().as_secs_f64());
        let active_n = self.active.len();
        let (built_done, built_total, fetched_done, fetched_total, left_opt, failed_total) =
            self.progress_totals();

        let built_str = match built_total {
            Some(tot) => format!("{built_done}/{tot}"),
            None => built_done.to_string(),
        };
        let fetched_str = match fetched_total {
            Some(tot) => format!("{fetched_done}/{tot}"),
            None => fetched_done.to_string(),
        };

        let dl_suffix_plain = if self.expected_download_bytes >= 1024 {
            let dl_done = self
                .current_download_bytes()
                .min(self.expected_download_bytes);
            format!(
                " ({}/{})",
                format_bytes(dl_done),
                format_bytes(self.expected_download_bytes)
            )
        } else {
            String::new()
        };
        let left_plain = left_opt.map(|n| format!(" · {n} left")).unwrap_or_default();
        let left_ansi = left_opt
            .map(|n| format!(" · \x1b[1;33m{n} left\x1b[0m"))
            .unwrap_or_default();
        let failed_plain = if failed_total > 0 {
            format!(" · ✗ failed {failed_total}")
        } else {
            String::new()
        };
        let failed_ansi = if failed_total > 0 {
            format!(" · \x1b[1;31m✗ failed {failed_total}\x1b[0m")
        } else {
            String::new()
        };

        let plain_full = format!(
            "{frame} jix build [{elapsed}] · ⚙ active {active_n} · ✓ built {built_str} · ↓ fetched {fetched_str}{dl_suffix_plain}{left_plain}{failed_plain}"
        );
        let plain_compact = format!(
            "{frame} jix build [{elapsed}] · ⚙ active {active_n} · ✓ built {built_str} · ↓ fetched {fetched_str}{left_plain}{failed_plain}"
        );

        if plain_full.chars().count() <= safe_width {
            let dl_ansi = if dl_suffix_plain.is_empty() {
                String::new()
            } else {
                format!("\x1b[2m{dl_suffix_plain}\x1b[0m")
            };
            lines.push(format!(
                "\x1b[1;36m{frame}\x1b[0m \x1b[1mjix build\x1b[0m \x1b[2m[{elapsed}]\x1b[0m · \x1b[33m⚙ active {active_n}\x1b[0m · \x1b[32m✓ built {built_str}\x1b[0m · \x1b[36m↓ fetched {fetched_str}\x1b[0m{dl_ansi}{left_ansi}{failed_ansi}"
            ));
        } else if plain_compact.chars().count() <= safe_width {
            lines.push(format!(
                "\x1b[1;36m{frame}\x1b[0m \x1b[1mjix build\x1b[0m \x1b[2m[{elapsed}]\x1b[0m · \x1b[33m⚙ active {active_n}\x1b[0m · \x1b[32m✓ built {built_str}\x1b[0m · \x1b[36m↓ fetched {fetched_str}\x1b[0m{left_ansi}{failed_ansi}"
            ));
        } else {
            lines.push(truncate_to_width(&plain_compact, safe_width));
        }

        // Tree of currently active derivations (builds & fetches)
        let visible = active_n.min(MAX_VISIBLE_TASKS);
        let hidden = active_n.saturating_sub(visible);

        for (idx, task) in self.active.iter().take(visible).enumerate() {
            let is_last = idx + 1 == visible && hidden == 0;
            let branch = if is_last { "└─" } else { "├─" };
            let sub = if is_last { "  " } else { "│ " };
            let (icon_plain, icon_ansi) = match task.kind {
                ActivityKind::Build => ("⚙", "\x1b[33m⚙\x1b[0m"),
                ActivityKind::Fetch => ("↓", "\x1b[36m↓\x1b[0m"),
            };
            let dur = format_elapsed(task.started.elapsed().as_secs_f64());
            let phase_plain = task
                .phase
                .as_deref()
                .map(|p| format!(" [{p}]"))
                .unwrap_or_default();
            let plain_task = format!(
                "  {branch} {icon_plain} {}{phase_plain} ({dur})",
                task.label
            );
            if plain_task.chars().count() <= safe_width {
                let phase_ansi = task
                    .phase
                    .as_deref()
                    .map(|p| format!(" \x1b[35m[{p}]\x1b[0m"))
                    .unwrap_or_default();
                lines.push(format!(
                    "  \x1b[2m{branch}\x1b[0m {icon_ansi} \x1b[1m{}\x1b[0m{phase_ansi} \x1b[2m({dur})\x1b[0m",
                    task.label
                ));
            } else {
                lines.push(truncate_to_width(&plain_task, safe_width));
            }

            if let Some(ref log) = task.last_log {
                let prefix = format!("  {sub} ↳ ");
                let avail = safe_width.saturating_sub(prefix.chars().count());
                let trunc_log = truncate_to_width(log, avail);
                lines.push(format!("  \x1b[2m{sub} ↳ {trunc_log}\x1b[0m"));
            }
        }

        if hidden > 0 {
            let overflow = format!("  └─ … and {hidden} more active");
            lines.push(format!(
                "\x1b[2m{}\x1b[0m",
                truncate_to_width(&overflow, safe_width)
            ));
        }

        lines
    }

    fn on_start_activity(&mut self, id: u64, parent: u64, typ: u64, text: &str, fields: &[String]) {
        if !self.enabled && !self.track_only {
            return;
        }
        let raw_label = if !text.is_empty() {
            text
        } else if let Some(first) = fields.first() {
            first.as_str()
        } else {
            ""
        };
        let verbose_mode = self.mode == BuildProgressMode::Verbose;
        let summary_only = self.is_summary_only();
        match typ {
            ACT_BUILD => {
                if self.active.iter().any(|t| t.id == id) {
                    return;
                }
                let short = shorten_drv_label(raw_label);
                if short.is_empty() {
                    return;
                }
                self.had_activity = true;
                self.active.push(ActiveTask {
                    id,
                    kind: ActivityKind::Build,
                    label: short.clone(),
                    started: Instant::now(),
                    phase: None,
                    last_log: None,
                    substituter: None,
                });
                if self.enabled && !summary_only {
                    if self.is_tty {
                        self.render_dashboard();
                    } else {
                        let _ = writeln!(self.writer, "  ⚙ building {short}...");
                    }
                }
            }
            ACT_SUBSTITUTE | ACT_COPY_PATH => {
                if self.active.iter().any(|t| t.id == id) {
                    return;
                }
                let sub_origin = fields
                    .get(1)
                    .and_then(|u| extract_substituter_origin(u))
                    .or_else(|| extract_substituter_origin(text));
                // `actCopyPath (100)` nested under an active `actSubstitute (108)` is the same
                // substitution transfer; avoid showing duplicate rows or double-counting fetches,
                // while backfilling the substituter origin if missing on the parent task.
                if typ == ACT_COPY_PATH
                    && parent != 0
                    && let Some(parent_task) = self.active.iter_mut().find(|t| t.id == parent)
                {
                    if parent_task.substituter.is_none() && sub_origin.is_some() {
                        parent_task.substituter = sub_origin;
                    }
                    return;
                }
                let short = shorten_drv_label(raw_label);
                if short.is_empty() {
                    return;
                }
                self.had_activity = true;
                self.active.push(ActiveTask {
                    id,
                    kind: ActivityKind::Fetch,
                    label: short.clone(),
                    started: Instant::now(),
                    phase: None,
                    last_log: None,
                    substituter: sub_origin,
                });
                if self.enabled && !summary_only {
                    if self.is_tty {
                        self.render_dashboard();
                    } else {
                        let _ = writeln!(self.writer, "  ↓ fetching {short}...");
                    }
                }
            }
            ACT_FILE_TRANSFER => {
                let narinfo = is_narinfo_transfer(text, fields);
                let origin = fields
                    .first()
                    .and_then(|u| extract_substituter_origin(u))
                    .or_else(|| extract_substituter_origin(text));
                if narinfo {
                    self.total_cache_queries = self.total_cache_queries.saturating_add(1);
                    if let Some(ref orig) = origin {
                        self.substituter_stats
                            .entry(orig.clone())
                            .or_default()
                            .queries += 1;
                    }
                } else {
                    self.file_transfers.insert(id, 0);
                    if let Some(orig) = origin {
                        self.file_transfer_origins.insert(id, orig);
                    }
                }
                if !text.is_empty() {
                    let clean = sanitize_single_line(text);
                    if !clean.is_empty() {
                        self.last_generic_activity = Some(clean.clone());
                    }
                    // Suppress `.narinfo` transfer spam unless `JIX_BUILD_PROGRESS=verbose`.
                    if self.enabled
                        && !summary_only
                        && (!narinfo || verbose_mode)
                        && (!self.is_tty || self.active.is_empty())
                    {
                        if self.is_tty {
                            self.emit_above_dashboard(&format!("  • {clean}"));
                        } else if verbose_mode {
                            let _ = writeln!(self.writer, "  • {text}");
                        }
                    }
                }
            }
            ACT_QUERY_PATH_INFO | ACT_QUERY_PATH_INFOS => {
                self.total_cache_queries = self.total_cache_queries.saturating_add(1);
                if let Some(orig) = fields
                    .get(1)
                    .and_then(|u| extract_substituter_origin(u))
                    .or_else(|| extract_substituter_origin(text))
                {
                    self.substituter_stats.entry(orig).or_default().queries += 1;
                }
                if !text.is_empty() {
                    let clean = sanitize_single_line(text);
                    if !clean.is_empty() {
                        self.last_generic_activity = Some(clean.clone());
                    }
                    if self.enabled && verbose_mode {
                        if self.is_tty {
                            self.emit_above_dashboard(&format!("  • {clean}"));
                        } else {
                            let _ = writeln!(self.writer, "  • {text}");
                        }
                    }
                }
            }
            // Top-level progress container activities (`actRealise`, `actCopyPaths`, `actBuilds`)
            ACT_REALISE => {
                self.realise_act_id = Some(id);
            }
            ACT_COPY_PATHS => {
                self.fetches_act_id = Some(id);
            }
            ACT_BUILDS => {
                self.builds_act_id = Some(id);
            }
            _ => {
                let query_info = is_query_info_activity(typ, text);
                if query_info {
                    self.total_cache_queries = self.total_cache_queries.saturating_add(1);
                    if let Some(orig) = extract_substituter_origin(text) {
                        self.substituter_stats.entry(orig).or_default().queries += 1;
                    }
                }
                if !text.is_empty() {
                    let clean = sanitize_single_line(text);
                    if !clean.is_empty() {
                        self.last_generic_activity = Some(clean.clone());
                    }
                    if self.enabled && !summary_only && (!query_info || verbose_mode) {
                        if self.is_tty {
                            self.emit_above_dashboard(&format!("  • {clean}"));
                        } else {
                            let _ = writeln!(self.writer, "  • {text}");
                        }
                    }
                }
            }
        }
    }

    fn on_stop_activity(&mut self, id: u64) {
        if !self.enabled && !self.track_only {
            return;
        }
        if let Some(bytes) = self.file_transfers.remove(&id) {
            self.completed_download_bytes = self.completed_download_bytes.saturating_add(bytes);
            if let Some(orig) = self.file_transfer_origins.remove(&id) {
                let entry = self.substituter_stats.entry(orig).or_default();
                entry.bytes = entry.bytes.saturating_add(bytes);
            }
        } else {
            self.file_transfer_origins.remove(&id);
        }
        if self.realise_act_id == Some(id) {
            self.realise_act_id = None;
        }
        if self.builds_act_id == Some(id) {
            self.builds_act_id = None;
        }
        if self.fetches_act_id == Some(id) {
            self.fetches_act_id = None;
        }
        let Some(pos) = self.active.iter().position(|t| t.id == id) else {
            return;
        };
        let task = self.active.remove(pos);
        let secs = task.started.elapsed().as_secs_f64();
        let summary_only = self.is_summary_only();
        match task.kind {
            ActivityKind::Build => {
                let cur_failed = self.builds_progress.map(|p| p.failed).unwrap_or(0);
                if cur_failed > self.seen_build_failed {
                    self.seen_build_failed += 1;
                    if self.enabled {
                        if self.is_tty {
                            self.emit_above_dashboard(&format!(
                                "\x1b[31m✗\x1b[0m failed {} \x1b[2m({secs:.2}s)\x1b[0m",
                                task.label
                            ));
                        } else {
                            let _ = writeln!(self.writer, "  ✗ failed {} ({secs:.2}s)", task.label);
                        }
                    }
                } else {
                    self.built_count += 1;
                    self.completed_builds.push((task.label.clone(), secs));
                    if self.enabled && !summary_only {
                        if self.is_tty {
                            self.emit_above_dashboard(&format!(
                                "\x1b[32m✓\x1b[0m built {} \x1b[2m({secs:.2}s)\x1b[0m",
                                task.label
                            ));
                        } else {
                            let (done, total, _, _, left, _) = self.progress_totals();
                            let progress_tag = total
                                .map(|tot| {
                                    let rem = left.unwrap_or_else(|| tot.saturating_sub(done));
                                    format!(" [{done}/{tot}, {rem} left]")
                                })
                                .unwrap_or_default();
                            let _ = writeln!(
                                self.writer,
                                "  ✓ built {} ({secs:.2}s){progress_tag}",
                                task.label
                            );
                        }
                    }
                }
            }
            ActivityKind::Fetch => {
                let cur_failed = self.fetches_progress.map(|p| p.failed).unwrap_or(0);
                if cur_failed > self.seen_fetch_failed {
                    self.seen_fetch_failed += 1;
                    if self.enabled {
                        if self.is_tty {
                            self.emit_above_dashboard(&format!(
                                "\x1b[31m✗\x1b[0m failed fetch {} \x1b[2m({secs:.2}s)\x1b[0m",
                                task.label
                            ));
                        } else {
                            let _ = writeln!(
                                self.writer,
                                "  ✗ failed fetch {} ({secs:.2}s)",
                                task.label
                            );
                        }
                    }
                } else {
                    self.fetched_count += 1;
                    self.completed_fetches.push((task.label.clone(), secs));
                    if let Some(orig) = task.substituter {
                        self.substituter_stats.entry(orig).or_default().paths += 1;
                    }
                    if self.enabled && !summary_only {
                        if self.is_tty {
                            self.emit_above_dashboard(&format!(
                                "\x1b[36m✓\x1b[0m fetched {} \x1b[2m({secs:.2}s)\x1b[0m",
                                task.label
                            ));
                        } else {
                            let (_, _, done, total, left, _) = self.progress_totals();
                            let progress_tag = total
                                .map(|tot| {
                                    let rem = left.unwrap_or_else(|| tot.saturating_sub(done));
                                    format!(" [{done}/{tot}, {rem} left]")
                                })
                                .unwrap_or_default();
                            let _ = writeln!(
                                self.writer,
                                "  ✓ fetched {} ({secs:.2}s){progress_tag}",
                                task.label
                            );
                        }
                    }
                }
            }
        }
    }

    fn on_result(&mut self, id: u64, typ: u64, fields: &[String]) {
        if !self.enabled && !self.track_only {
            return;
        }
        let summary_only = self.is_summary_only();
        match typ {
            RES_SET_PHASE => {
                if let Some(phase) = fields.first()
                    && !phase.is_empty()
                    && let Some(task) = self.active.iter_mut().find(|t| t.id == id)
                {
                    let clean_phase = sanitize_single_line(phase);
                    task.phase = Some(clean_phase.clone());
                    let label = task.label.clone();
                    if self.enabled && !summary_only {
                        if self.is_tty {
                            self.render_dashboard();
                        } else {
                            let _ = writeln!(self.writer, "    ↳ {label}: {clean_phase}");
                        }
                    }
                }
            }
            RES_PROGRESS => {
                let done = fields
                    .first()
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let expected = fields
                    .get(1)
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let running = fields
                    .get(2)
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let failed = fields
                    .get(3)
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let raw = ProgressCounts {
                    done,
                    expected,
                    running,
                    failed,
                };
                if self.builds_act_id == Some(id) {
                    let next = normalize_progress_update(self.builds_progress, raw);
                    let changed = self.builds_progress != Some(next);
                    self.builds_progress = Some(next);
                    if changed && self.enabled && self.is_tty && !self.active.is_empty() {
                        self.render_dashboard();
                    }
                } else if self.fetches_act_id == Some(id) {
                    let next = normalize_progress_update(self.fetches_progress, raw);
                    let changed = self.fetches_progress != Some(next);
                    self.fetches_progress = Some(next);
                    if changed && self.enabled && self.is_tty && !self.active.is_empty() {
                        self.render_dashboard();
                    }
                } else if let Some(slot) = self.file_transfers.get_mut(&id) {
                    *slot = done;
                }
            }
            RES_SET_EXPECTED => {
                if self.realise_act_id == Some(id)
                    && let Some(target_act) = fields.first().and_then(|s| s.parse::<u64>().ok())
                    && let Some(expected) = fields.get(1).and_then(|s| s.parse::<u64>().ok())
                    && target_act == ACT_FILE_TRANSFER
                {
                    self.expected_download_bytes = expected;
                }
            }
            RES_BUILD_LOG_LINE => {
                if let Some(log_line) = fields.first() {
                    let clean = sanitize_single_line(log_line);
                    if clean.is_empty() {
                        return;
                    }
                    if let Some(task) = self.active.iter_mut().find(|t| t.id == id) {
                        let label = task.label.clone();
                        task.last_log = Some(clean.clone());
                        if self.enabled {
                            if self.print_build_logs {
                                if self.is_tty {
                                    self.clear_dashboard();
                                    let _ = writeln!(self.writer, "\x1b[2m{label}>\x1b[0m {clean}");
                                    self.render_dashboard();
                                } else {
                                    let _ = writeln!(self.writer, "{label}> {clean}");
                                }
                            } else if !summary_only {
                                if self.is_tty {
                                    self.render_dashboard();
                                } else {
                                    let _ = writeln!(self.writer, "    │ {clean}");
                                }
                            }
                        }
                    } else if self.enabled && (!summary_only || self.print_build_logs) {
                        if self.is_tty {
                            self.clear_dashboard();
                            let _ = writeln!(self.writer, "    │ {clean}");
                            self.render_dashboard();
                        } else {
                            let _ = writeln!(self.writer, "    │ {clean}");
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn on_stderr_next(&mut self, line: &str) {
        if line.is_empty() {
            return;
        }
        if self.track_only && !self.enabled {
            let clean = sanitize_single_line(line);
            if !clean.is_empty() {
                self.last_generic_activity = Some(clean);
            }
            return;
        }
        if !self.enabled || self.is_summary_only() {
            return;
        }
        if self.is_tty {
            self.clear_dashboard();
            let _ = write!(self.writer, "{line}");
            if !line.ends_with('\n') {
                let _ = writeln!(self.writer);
            }
            self.render_dashboard();
        } else {
            let _ = write!(self.writer, "{line}");
            if !line.ends_with('\n') {
                let _ = writeln!(self.writer);
            }
        }
    }

    fn write_compact_summary(&mut self, secs: f64, is_error: bool) {
        let failed = (self.seen_build_failed + self.seen_fetch_failed) as usize;
        let succeeded = self.built_count + self.fetched_count;
        let total = succeeded + failed;
        let bytes = self.completed_download_bytes;
        let mut extras: Vec<String> = Vec::new();
        if bytes > 0 {
            extras.push(format_bytes(bytes));
        }
        if succeeded > 0 {
            let pct = (self.fetched_count as f64 / succeeded as f64) * 100.0;
            extras.push(format!("{pct:.1}% cached"));
        }
        let extra_str = if extras.is_empty() {
            String::new()
        } else {
            format!(" · {}", extras.join(" · "))
        };
        let fail_str = if failed > 0 {
            format!(", {failed} failed")
        } else {
            String::new()
        };
        let (icon, color) = if is_error || failed > 0 {
            ("✗", "\x1b[1;31m")
        } else {
            ("✓", "\x1b[1;32m")
        };
        if self.color_summary {
            let _ = writeln!(
                self.writer,
                "{color}{icon} jix:\x1b[0m {total} total ({} built, {} fetched{fail_str}{extra_str}) in {secs:.2}s",
                self.built_count, self.fetched_count
            );
        } else {
            let _ = writeln!(
                self.writer,
                "{icon} jix: {total} total ({} built, {} fetched{fail_str}{extra_str}) in {secs:.2}s",
                self.built_count, self.fetched_count
            );
        }
    }

    fn write_full_summary(&mut self, secs: f64, is_error: bool) {
        let failed = (self.seen_build_failed + self.seen_fetch_failed) as usize;
        let succeeded = self.built_count + self.fetched_count;
        let total = succeeded + failed;
        let bytes = self.completed_download_bytes;
        let (icon, status_color) = if is_error || failed > 0 {
            ("✗", "\x1b[1;31m")
        } else {
            ("✓", "\x1b[1;32m")
        };
        let (bold, green, dim, reset) = if self.color_summary {
            ("\x1b[1m", status_color, "\x1b[2m", "\x1b[0m")
        } else {
            ("", "", "", "")
        };

        let _ = writeln!(
            self.writer,
            "{green}{icon} jix build summary{reset} ({secs:.2}s):"
        );

        let mut pkg_parts = vec![
            format!("{} built", self.built_count),
            format!("{} fetched", self.fetched_count),
        ];
        if failed > 0 {
            pkg_parts.push(format!("{failed} failed"));
        }
        if succeeded > 0 {
            let pct = (self.fetched_count as f64 / succeeded as f64) * 100.0;
            pkg_parts.push(format!("{pct:.1}% cached"));
        }
        let _ = writeln!(
            self.writer,
            "  {bold}packages:{reset}      {total} total ({})",
            pkg_parts.join(" · ")
        );

        if bytes > 0 || self.total_cache_queries > 0 {
            let mut dl_parts = Vec::new();
            if bytes > 0 {
                let rate = if secs > 0.01 {
                    format!("{}/s", format_bytes((bytes as f64 / secs) as u64))
                } else {
                    String::new()
                };
                if rate.is_empty() {
                    dl_parts.push(format_bytes(bytes));
                } else {
                    dl_parts.push(format!("{} ({rate})", format_bytes(bytes)));
                }
            }
            if self.total_cache_queries > 0 {
                dl_parts.push(format!("{} cache queries", self.total_cache_queries));
            }
            let _ = writeln!(
                self.writer,
                "  {bold}downloads:{reset}     {}",
                dl_parts.join(" · ")
            );
        }

        let mut subs: Vec<(&String, &SubstituterStats)> = self
            .substituter_stats
            .iter()
            .filter(|(_, s)| s.paths > 0 || s.bytes > 0)
            .collect();
        subs.sort_by(|a, b| {
            b.1.paths
                .cmp(&a.1.paths)
                .then_with(|| b.1.bytes.cmp(&a.1.bytes))
                .then_with(|| a.0.cmp(b.0))
        });
        if !subs.is_empty() {
            let max_uri = subs
                .iter()
                .map(|(u, _)| u.len())
                .max()
                .unwrap_or(16)
                .min(64);
            let _ = writeln!(self.writer, "  {bold}substituters:{reset}");
            for (uri, st) in subs {
                let mut detail = format!("{} paths", st.paths);
                if st.bytes > 0 {
                    detail.push_str(&format!(" · {}", format_bytes(st.bytes)));
                }
                let _ = writeln!(self.writer, "    {uri:<max_uri$}  {detail}");
            }
        }

        if !self.completed_builds.is_empty() {
            let mut slowest = self.completed_builds.clone();
            slowest.sort_by(|a, b| b.1.total_cmp(&a.1));
            slowest.truncate(5);
            let max_name = slowest
                .iter()
                .map(|(n, _)| n.len())
                .max()
                .unwrap_or(12)
                .min(48);
            let _ = writeln!(self.writer, "  {bold}slowest builds:{reset}");
            for (name, dur) in slowest {
                let _ = writeln!(self.writer, "    {name:<max_name$}  {dim}{dur:.2}s{reset}");
            }
        }

        let mut slow_fetches: Vec<(String, f64)> = self
            .completed_fetches
            .iter()
            .filter(|(_, dur)| *dur >= 0.5)
            .cloned()
            .collect();
        if !slow_fetches.is_empty() {
            slow_fetches.sort_by(|a, b| b.1.total_cmp(&a.1));
            slow_fetches.truncate(5);
            let max_name = slow_fetches
                .iter()
                .map(|(n, _)| n.len())
                .max()
                .unwrap_or(12)
                .min(48);
            let _ = writeln!(self.writer, "  {bold}slowest fetches:{reset}");
            for (name, dur) in slow_fetches {
                let _ = writeln!(self.writer, "    {name:<max_name$}  {dim}{dur:.2}s{reset}");
            }
        }
    }

    fn on_finish(&mut self, is_error: bool) {
        // Always clear active/transfer state on finish — including in `track_only && !enabled`
        // mode (verified by `tla/BuildProgress.tla`: `CleanAfterFinish`).
        if self.enabled {
            self.clear_dashboard();
        }
        self.active.clear();
        self.file_transfers.clear();
        self.file_transfer_origins.clear();
        if !self.enabled {
            return;
        }
        let has_work = self.had_activity
            || self.built_count > 0
            || self.fetched_count > 0
            || self.seen_build_failed > 0
            || self.seen_fetch_failed > 0;
        if has_work {
            let secs = self.started_at.elapsed().as_secs_f64();
            match self.mode {
                BuildProgressMode::Summary => self.write_compact_summary(secs, is_error),
                BuildProgressMode::FullSummary => self.write_full_summary(secs, is_error),
                BuildProgressMode::Quiet => {}
                BuildProgressMode::Auto | BuildProgressMode::Plain | BuildProgressMode::Verbose
                    if !is_error =>
                {
                    if self.is_tty {
                        let _ = writeln!(
                            self.writer,
                            "\x1b[1;32m✓ finished:\x1b[0m {} built, {} fetched in {secs:.2}s",
                            self.built_count, self.fetched_count
                        );
                    } else {
                        let _ = writeln!(
                            self.writer,
                            "✓ finished: {} built, {} fetched in {secs:.2}s",
                            self.built_count, self.fetched_count
                        );
                    }
                }
                _ => {}
            }
        }
        let _ = self.writer.flush();
    }
}

fn detect_terminal_width() -> usize {
    if let Ok(s) = std::env::var("COLUMNS")
        && let Ok(w) = s.trim().parse::<usize>()
        && w >= 40
    {
        return w.clamp(40, 240);
    }
    #[cfg(unix)]
    {
        if let Ok(tty) = std::fs::File::open("/dev/tty")
            && let Ok(out) = Command::new("stty")
                .arg("size")
                .stdin(tty)
                .stderr(Stdio::null())
                .output()
            && out.status.success()
        {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Some(cols_s) = s.split_whitespace().nth(1)
                && let Ok(cols) = cols_s.parse::<usize>()
                && cols >= 40
            {
                return cols.clamp(40, 240);
            }
        }
    }
    100
}

fn format_elapsed(secs: f64) -> String {
    if secs < 60.0 {
        format!("{secs:.1}s")
    } else {
        let mins = (secs / 60.0).floor() as u64;
        let rem = secs - (mins as f64) * 60.0;
        format!("{mins}m{rem:04.1}s")
    }
}

/// Smooth out CppNix `Worker::updateProgress()`'s transient `+delta_done` spike on `expected`
/// when `doneBuilds++` / `doneSubstitutions++` runs just before `~Goal()` decrements `expected`.
fn normalize_progress_update(
    prev: Option<ProgressCounts>,
    mut raw: ProgressCounts,
) -> ProgressCounts {
    if let Some(p) = prev
        && raw.done > p.done
        && raw.running < p.running
        && raw.expected == p.expected.saturating_add(raw.done - p.done)
    {
        raw.expected = p.expected;
    }
    raw
}

fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if b < MIB {
        format!("{:.1} KiB", b / KIB)
    } else if b < GIB {
        format!("{:.1} MiB", b / MIB)
    } else {
        format!("{:.2} GiB", b / GIB)
    }
}

fn sanitize_single_line(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    chars.next();
                    for ch in chars.by_ref() {
                        if ('@'..='~').contains(&ch) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    chars.next();
                    while let Some(ch) = chars.next() {
                        if ch == '\x07' {
                            break;
                        }
                        if ch == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    chars.next();
                }
                None => {}
            }
        } else if c == '\t' {
            out.push(' ');
        } else if !c.is_control() {
            out.push(c);
        }
    }
    out.trim().to_owned()
}

fn truncate_to_width(s: &str, max_cols: usize) -> String {
    if max_cols == 0 {
        return String::new();
    }
    if s.chars().count() <= max_cols {
        return s.to_owned();
    }
    let mut out: String = s.chars().take(max_cols.saturating_sub(1)).collect();
    out.push('…');
    out
}

fn shorten_drv_label(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_start_matches("building ")
        .trim_start_matches("copying path ")
        .trim_start_matches("substituting ")
        .trim_end_matches("...")
        .trim_matches('\'')
        .trim_end_matches("...");
    if let Some(rest) = trimmed.strip_prefix("/nix/store/")
        && rest.len() > 33
        && rest.as_bytes()[32] == b'-'
    {
        return rest[33..]
            .strip_suffix(".drv")
            .unwrap_or(&rest[33..])
            .to_owned();
    }
    raw.to_owned()
}

/// Best-effort fast NAR hash lookup for an already-registered `/nix/store/<hash>-<name>` path
/// via the local `nix-daemon` Unix socket (`wopQueryPathInfo (26)`, ~0.2 ms vs ~1.9 s re-hashing
/// a 200+ MB store directory like `nixpkgs`). Returns `None` cleanly if the daemon is unavailable
/// or the path is not registered, letting the caller fall back to streaming local NAR hashing.
pub(crate) fn try_query_store_nar_hash_hex(store_path: &str) -> Option<String> {
    let mut client = NixDaemonClient::connect_unix(&StoreUri::default_socket_path()).ok()?;
    client.query_path_nar_hash_hex(store_path).ok().flatten()
}

/// Upload a single pending text/source artifact using legacy single-path RPCs (used only when
/// connected to an older daemon with protocol < 1.32 lacking `wopAddMultipleToStore`).
fn ensure_pending_ref(
    vm: &Vm,
    client: &mut NixDaemonClient,
    store_ref: &str,
    srcs_uploaded: &mut usize,
) -> Result<(), String> {
    if let Some(tf) = vm.pending_text_files.get(store_ref) {
        let _ = client.add_text_to_store(&tf.name, &tf.content, &tf.refs)?;
        *srcs_uploaded += 1;
    } else if let Some(sp) = vm.pending_store_paths.get(store_ref) {
        let _ = client.add_path_to_store(
            &sp.name,
            &sp.fs_path,
            sp.allowed_files.as_ref(),
            sp.recursive,
        )?;
        *srcs_uploaded += 1;
    } else if let Some(mount) = vm.virtual_store_mounts.get(store_ref) {
        let name = store_ref
            .strip_prefix("/nix/store/")
            .and_then(|rest| rest.get(33..))
            .unwrap_or("source");
        let _ = client.add_path_to_store(name, &mount.host_root, None, mount.recursive)?;
        *srcs_uploaded += 1;
    }
    Ok(())
}

#[derive(Clone, Debug)]
enum UploadNode {
    TextFile(String),
    StorePath(String),
    VirtualMount(String),
    LocalStoreSrc(String),
    Drv(String),
}

impl UploadNode {
    fn store_path(&self) -> &str {
        match self {
            Self::TextFile(p)
            | Self::StorePath(p)
            | Self::VirtualMount(p)
            | Self::LocalStoreSrc(p)
            | Self::Drv(p) => p,
        }
    }

    fn is_drv(&self) -> bool {
        matches!(self, Self::Drv(_))
    }
}

fn build_text_upload_item(
    store_path: &str,
    text: &str,
    refs: &[String],
) -> Result<BatchStoreUploadItem, String> {
    let text_digest = Sha256::digest(text.as_bytes());
    let mut nar = Vec::with_capacity(text.len() + 128);
    write_nar_regular_file(&mut nar, text.as_bytes())
        .map_err(|e| format!("failed to serialize text NAR for '{store_path}': {e}"))?;
    let nar_digest = Sha256::digest(&nar);
    let mut sorted_refs = refs.to_vec();
    sorted_refs.sort();
    sorted_refs.dedup();
    Ok(BatchStoreUploadItem {
        store_path: store_path.to_owned(),
        deriver: String::new(),
        references: sorted_refs,
        registration_time: 0,
        ultimate: false,
        sigs: Vec::new(),
        nar,
        nar_hash_hex: bytes_to_hex(&nar_digest),
        ca: format!("text:sha256:{}", to_nix_base32(&text_digest)),
    })
}

fn build_fs_upload_item(
    store_path: &str,
    fs_path: &Path,
    allowed: Option<&BTreeSet<PathBuf>>,
    recursive: bool,
) -> Result<BatchStoreUploadItem, String> {
    if recursive {
        let mut nar = Vec::with_capacity(4096);
        write_nar_filtered(&mut nar, fs_path, allowed)
            .map_err(|e| format!("failed to serialize NAR for '{}': {e}", fs_path.display()))?;
        let nar_digest = Sha256::digest(&nar);
        Ok(BatchStoreUploadItem {
            store_path: store_path.to_owned(),
            deriver: String::new(),
            references: Vec::new(),
            registration_time: 0,
            ultimate: false,
            sigs: Vec::new(),
            nar,
            nar_hash_hex: bytes_to_hex(&nar_digest),
            ca: format!("fixed:r:sha256:{}", to_nix_base32(&nar_digest)),
        })
    } else {
        let raw = std::fs::read(fs_path)
            .map_err(|e| format!("failed to read flat file '{}': {e}", fs_path.display()))?;
        let file_digest = Sha256::digest(&raw);
        let mut nar = Vec::with_capacity(raw.len() + 128);
        write_nar_regular_file(&mut nar, &raw).map_err(|e| {
            format!(
                "failed to serialize flat NAR for '{}': {e}",
                fs_path.display()
            )
        })?;
        let nar_digest = Sha256::digest(&nar);
        Ok(BatchStoreUploadItem {
            store_path: store_path.to_owned(),
            deriver: String::new(),
            references: Vec::new(),
            registration_time: 0,
            ultimate: false,
            sigs: Vec::new(),
            nar,
            nar_hash_hex: bytes_to_hex(&nar_digest),
            ca: format!("fixed:sha256:{}", to_nix_base32(&file_digest)),
        })
    }
}

/// Inspect an existing local `/nix/store/<hash>-<name>` path that is missing on a remote daemon
/// (e.g. a cached flake source or `fetchTarball`/`fetchurl` result) and build a self-verifying
/// `BatchStoreUploadItem` if it is content-addressed (`fixed:r:sha256` or `fixed:sha256`).
/// Returns `Ok(None)` for input-addressed paths (which the remote daemon should substitute).
fn try_build_local_store_src_item(
    store_path: &str,
) -> Result<Option<BatchStoreUploadItem>, String> {
    let Some(rest) = store_path.strip_prefix("/nix/store/") else {
        return Ok(None);
    };
    if rest.len() <= 33 || rest.as_bytes()[32] != b'-' {
        return Ok(None);
    }
    let name = &rest[33..];
    let fs_path = Path::new(store_path);
    if !fs_path.exists() {
        return Ok(None);
    }

    let mut nar = Vec::with_capacity(4096);
    write_nar_filtered(&mut nar, fs_path, None)
        .map_err(|e| format!("failed to serialize NAR for '{store_path}': {e}"))?;
    let nar_digest = Sha256::digest(&nar);
    let nar_hex = bytes_to_hex(&nar_digest);
    if crate::builtins::make_store_path("/nix/store", "source", &nar_hex, name) == store_path {
        return Ok(Some(BatchStoreUploadItem {
            store_path: store_path.to_owned(),
            deriver: String::new(),
            references: Vec::new(),
            registration_time: 0,
            ultimate: false,
            sigs: Vec::new(),
            nar,
            nar_hash_hex: nar_hex,
            ca: format!("fixed:r:sha256:{}", to_nix_base32(&nar_digest)),
        }));
    }

    if fs_path.is_file() {
        let raw = std::fs::read(fs_path)
            .map_err(|e| format!("failed to read local store file '{store_path}': {e}"))?;
        let file_digest = Sha256::digest(&raw);
        let file_hex = bytes_to_hex(&file_digest);
        let inner = bytes_to_hex(&Sha256::digest(
            format!("fixed:out:sha256:{file_hex}:").as_bytes(),
        ));
        if crate::builtins::make_store_path("/nix/store", "output:out", &inner, name) == store_path
        {
            return Ok(Some(BatchStoreUploadItem {
                store_path: store_path.to_owned(),
                deriver: String::new(),
                references: Vec::new(),
                registration_time: 0,
                ultimate: false,
                sigs: Vec::new(),
                nar,
                nar_hash_hex: nar_hex,
                ca: format!("fixed:sha256:{}", to_nix_base32(&file_digest)),
            }));
        }
    }

    Ok(None)
}

/// Collect the full transitive `.drv` + `inputSrcs` closure for `root_drvs` in topological
/// post-order, batch-query validity in a single `wopQueryValidPaths (31)` RPC, and upload all
/// missing items in batched framed `wopAddMultipleToStore (44)` streams (collapsing thousands
/// of serial SSH round-trips into a handful of fast streaming calls).
fn ensure_drv_closures_uploaded(
    vm: &Vm,
    client: &mut NixDaemonClient,
    root_drvs: &[&str],
    on_status: &mut Option<&mut dyn FnMut(&str)>,
) -> Result<(usize, usize), String> {
    let mut visited: HashSet<String> = HashSet::new();
    let mut ordered: Vec<UploadNode> = Vec::new();
    let mut must_exist_on_daemon: Vec<String> = Vec::new();

    fn visit_ref(
        vm: &Vm,
        store_ref: &str,
        visited: &mut HashSet<String>,
        ordered: &mut Vec<UploadNode>,
        must_exist: &mut Vec<String>,
    ) {
        if vm.pending_drvs.contains_key(store_ref) {
            visit_drv(vm, store_ref, visited, ordered, must_exist);
            return;
        }
        if !visited.insert(store_ref.to_owned()) {
            return;
        }
        if let Some(tf) = vm.pending_text_files.get(store_ref) {
            for r in &tf.refs {
                visit_ref(vm, r, visited, ordered, must_exist);
            }
            ordered.push(UploadNode::TextFile(tf.store_path.clone()));
        } else if vm.pending_store_paths.contains_key(store_ref) {
            ordered.push(UploadNode::StorePath(store_ref.to_owned()));
        } else if vm.virtual_store_mounts.contains_key(store_ref) {
            ordered.push(UploadNode::VirtualMount(store_ref.to_owned()));
        } else if store_ref.starts_with("/nix/store/")
            && !store_ref.ends_with(".drv")
            && Path::new(store_ref).exists()
        {
            ordered.push(UploadNode::LocalStoreSrc(store_ref.to_owned()));
        }
    }

    fn visit_drv(
        vm: &Vm,
        drv_path: &str,
        visited: &mut HashSet<String>,
        ordered: &mut Vec<UploadNode>,
        must_exist: &mut Vec<String>,
    ) {
        if !visited.insert(drv_path.to_owned()) {
            return;
        }
        let Some(pending) = vm.pending_drvs.get(drv_path) else {
            must_exist.push(drv_path.to_owned());
            return;
        };
        for r in &pending.refs {
            visit_ref(vm, r, visited, ordered, must_exist);
        }
        for child in &pending.input_drvs {
            visit_drv(vm, child, visited, ordered, must_exist);
        }
        ordered.push(UploadNode::Drv(drv_path.to_owned()));
    }

    for &dp in root_drvs {
        visit_drv(
            vm,
            dp,
            &mut visited,
            &mut ordered,
            &mut must_exist_on_daemon,
        );
    }

    let mut all_paths: Vec<String> = Vec::with_capacity(ordered.len() + must_exist_on_daemon.len());
    for node in &ordered {
        all_paths.push(node.store_path().to_owned());
    }
    all_paths.extend(must_exist_on_daemon.iter().cloned());

    if all_paths.len() >= 100
        && let Some(cb) = on_status.as_deref_mut()
    {
        cb(&format!("checking {} store paths...", all_paths.len()));
    }

    let valid = client.query_valid_paths(&all_paths)?;
    for p in &must_exist_on_daemon {
        if !valid.contains(p) {
            return Err(format!(
                "derivation '{p}' is not in /nix/store and was not recorded by evaluator"
            ));
        }
    }

    let missing: Vec<UploadNode> = ordered
        .into_iter()
        .filter(|n| !valid.contains(n.store_path()))
        .collect();
    if missing.is_empty() {
        return Ok((0, 0));
    }

    let total_drvs = missing.iter().filter(|n| n.is_drv()).count();
    let total_srcs = missing.len() - total_drvs;
    let mut drvs_uploaded: usize = 0;
    let mut srcs_uploaded: usize = 0;

    let emit_progress = |cb: &mut Option<&mut dyn FnMut(&str)>, drvs: usize, srcs: usize| {
        if let Some(cb) = cb.as_deref_mut() {
            if total_drvs > 0 {
                cb(&format!(
                    "uploading derivations ({drvs}/{total_drvs} drvs, {srcs}/{total_srcs} sources)..."
                ));
            } else {
                cb(&format!(
                    "uploading inputs ({srcs}/{total_srcs} sources)..."
                ));
            }
        }
    };

    emit_progress(on_status, 0, 0);

    // Protocol >= 1.32 (Nix 2.4+): stream batches via `wopAddMultipleToStore (44)`.
    if client.proto >= 0x0120 {
        const MAX_BATCH_ITEMS: usize = 512;
        const MAX_BATCH_BYTES: usize = 8 * 1024 * 1024;
        let mut batch: Vec<BatchStoreUploadItem> = Vec::with_capacity(MAX_BATCH_ITEMS);
        let mut batch_bytes: usize = 0;
        let mut batch_drvs: usize = 0;
        let mut batch_srcs: usize = 0;

        for node in &missing {
            let item = match node {
                UploadNode::TextFile(p) => {
                    let tf = &vm.pending_text_files[p];
                    build_text_upload_item(&tf.store_path, &tf.content, &tf.refs)?
                }
                UploadNode::StorePath(p) => {
                    let sp = &vm.pending_store_paths[p];
                    build_fs_upload_item(p, &sp.fs_path, sp.allowed_files.as_ref(), sp.recursive)?
                }
                UploadNode::VirtualMount(p) => {
                    let mount = &vm.virtual_store_mounts[p];
                    build_fs_upload_item(p, &mount.host_root, None, mount.recursive)?
                }
                UploadNode::LocalStoreSrc(p) => {
                    let Some(item) = try_build_local_store_src_item(p)? else {
                        continue;
                    };
                    item
                }
                UploadNode::Drv(p) => {
                    let pending = &vm.pending_drvs[p];
                    build_text_upload_item(&pending.drv_path, &pending.aterm, &pending.refs)?
                }
            };

            if !batch.is_empty()
                && (batch.len() >= MAX_BATCH_ITEMS
                    || batch_bytes + item.nar.len() > MAX_BATCH_BYTES)
            {
                client.add_multiple_to_store(&batch)?;
                drvs_uploaded += batch_drvs;
                srcs_uploaded += batch_srcs;
                batch.clear();
                batch_bytes = 0;
                batch_drvs = 0;
                batch_srcs = 0;
                emit_progress(on_status, drvs_uploaded, srcs_uploaded);
            }

            batch_bytes += item.nar.len();
            if node.is_drv() {
                batch_drvs += 1;
            } else {
                batch_srcs += 1;
            }
            batch.push(item);
        }

        if !batch.is_empty() {
            client.add_multiple_to_store(&batch)?;
            drvs_uploaded += batch_drvs;
            srcs_uploaded += batch_srcs;
            emit_progress(on_status, drvs_uploaded, srcs_uploaded);
        }
    } else {
        // Legacy fallback for Nix daemons older than protocol 1.32.
        let mut last_emit = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);
        for node in &missing {
            match node {
                UploadNode::TextFile(p)
                | UploadNode::StorePath(p)
                | UploadNode::VirtualMount(p) => {
                    ensure_pending_ref(vm, client, p, &mut srcs_uploaded)?;
                }
                UploadNode::LocalStoreSrc(p) => {
                    if let Some(item) = try_build_local_store_src_item(p)? {
                        let name = p
                            .strip_prefix("/nix/store/")
                            .and_then(|rest| rest.get(33..))
                            .unwrap_or("source");
                        let recursive = item.ca.starts_with("fixed:r:");
                        let _ = client.add_path_to_store(name, Path::new(p), None, recursive)?;
                        srcs_uploaded += 1;
                    }
                }
                UploadNode::Drv(p) => {
                    let pending = &vm.pending_drvs[p];
                    let _ =
                        client.add_text_to_store(&pending.suffix, &pending.aterm, &pending.refs)?;
                    drvs_uploaded += 1;
                }
            }
            if last_emit.elapsed() >= Duration::from_millis(120) {
                emit_progress(on_status, drvs_uploaded, srcs_uploaded);
                last_emit = Instant::now();
            }
        }
        emit_progress(on_status, drvs_uploaded, srcs_uploaded);
    }

    Ok((drvs_uploaded, srcs_uploaded))
}

/// Materialize any missing local `inputSrcs`, `builtins.toFile` texts, and `.drv` ATerms
/// into `/nix/store` via `nix-daemon` (local or remote `ssh-ng://`) and realize `output`.
pub fn build_derivation_via_daemon(
    vm: &Vm,
    drv_path: &str,
    output: &str,
    expected_out_path: &str,
    verbose: bool,
) -> Result<BuildOutcome, String> {
    build_derivation_with_store(vm, drv_path, output, expected_out_path, None, verbose)
}

pub fn build_derivation_with_store(
    vm: &Vm,
    drv_path: &str,
    output: &str,
    expected_out_path: &str,
    store_override: Option<&str>,
    verbose: bool,
) -> Result<BuildOutcome, String> {
    build_derivation_with_store_inner(
        vm,
        drv_path,
        output,
        expected_out_path,
        store_override,
        verbose,
        false,
        None,
    )
}

/// Like [`build_derivation_with_store`], but suppresses direct stderr TUI output and streams
/// live single-line status updates (uploading `.drv`s, active builds/fetches, phases, counts,
/// and latest build log lines) to `on_status`.
pub fn build_derivation_with_store_progress(
    vm: &Vm,
    drv_path: &str,
    output: &str,
    expected_out_path: &str,
    store_override: Option<&str>,
    mut on_status: impl FnMut(&str),
) -> Result<BuildOutcome, String> {
    build_derivation_with_store_inner(
        vm,
        drv_path,
        output,
        expected_out_path,
        store_override,
        false,
        false,
        Some(&mut on_status),
    )
}

#[allow(clippy::too_many_arguments)]
fn build_derivation_with_store_inner(
    vm: &Vm,
    drv_path: &str,
    output: &str,
    expected_out_path: &str,
    store_override: Option<&str>,
    verbose: bool,
    check_mode: bool,
    mut on_status: Option<&mut dyn FnMut(&str)>,
) -> Result<BuildOutcome, String> {
    if let Some(cb) = on_status.as_deref_mut() {
        let store_label = store_override
            .or(vm.config.store.as_deref())
            .unwrap_or("local daemon");
        cb(&format!("connecting to {store_label}..."));
    }
    let mut client = NixDaemonClient::connect_configured(store_override, &vm.config)?;

    if let Some(cb) = on_status.as_deref_mut() {
        cb("checking store...");
    }
    // Fast path: if the target output path is already valid in `/nix/store`, skip uploading & building!
    // Skipped in `--rebuild`/`--check` (`bmCheck = 2`) mode so Nix re-executes the build to verify determinism.
    if !check_mode && !expected_out_path.is_empty() && client.is_valid_path(expected_out_path)? {
        return Ok(BuildOutcome {
            drv_path: drv_path.to_owned(),
            output_path: expected_out_path.to_owned(),
            was_already_valid: true,
            drvs_uploaded: 0,
            srcs_uploaded: 0,
        });
    }

    let (drvs_uploaded, srcs_uploaded) =
        ensure_drv_closures_uploaded(vm, &mut client, &[drv_path], &mut on_status)?;
    if let Some(cb) = on_status.as_deref_mut() {
        let short = shorten_drv_label(drv_path);
        cb(&format!("realising {short}..."));
    }
    let derived = format!("{drv_path}!{output}");
    let build_mode = if check_mode { 2 } else { 0 };
    client.build_paths_with_mode(&[derived], build_mode, verbose, on_status)?;

    Ok(BuildOutcome {
        drv_path: drv_path.to_owned(),
        output_path: expected_out_path.to_owned(),
        was_already_valid: false,
        drvs_uploaded,
        srcs_uploaded,
    })
}

/// Materialize and build multiple `(drv_path, output, expected_out_path)` targets in a SINGLE
/// `nix-daemon` `WOP_BUILD_PATHS` session so shared dependencies are uploaded once and all
/// missing derivations build in parallel inside one unified live `nom` TUI dashboard.
pub fn build_derivations_with_store(
    vm: &Vm,
    targets: &[(String, String, String)],
    store_override: Option<&str>,
    verbose: bool,
) -> Result<Vec<BuildOutcome>, String> {
    build_derivations_with_store_inner(vm, targets, store_override, verbose, false, None)
}

/// Like [`build_derivations_with_store`], with optional `bmCheck` (`--rebuild` / `--check`)
/// reproducibility verification mode.
pub fn build_derivations_with_store_check(
    vm: &Vm,
    targets: &[(String, String, String)],
    store_override: Option<&str>,
    verbose: bool,
    check_mode: bool,
) -> Result<Vec<BuildOutcome>, String> {
    build_derivations_with_store_inner(vm, targets, store_override, verbose, check_mode, None)
}

/// Like [`build_derivations_with_store`], streaming compact live status lines to `on_status`
/// without writing directly to stderr.
pub fn build_derivations_with_store_progress(
    vm: &Vm,
    targets: &[(String, String, String)],
    store_override: Option<&str>,
    mut on_status: impl FnMut(&str),
) -> Result<Vec<BuildOutcome>, String> {
    build_derivations_with_store_inner(
        vm,
        targets,
        store_override,
        false,
        false,
        Some(&mut on_status),
    )
}

fn build_derivations_with_store_inner(
    vm: &Vm,
    targets: &[(String, String, String)],
    store_override: Option<&str>,
    verbose: bool,
    check_mode: bool,
    mut on_status: Option<&mut dyn FnMut(&str)>,
) -> Result<Vec<BuildOutcome>, String> {
    if targets.is_empty() {
        return Ok(Vec::new());
    }
    if targets.len() == 1 {
        let (ref dp, ref out, ref exp) = targets[0];
        return Ok(vec![build_derivation_with_store_inner(
            vm,
            dp,
            out,
            exp,
            store_override,
            verbose,
            check_mode,
            on_status,
        )?]);
    }

    let mut client = NixDaemonClient::connect_configured(store_override, &vm.config)?;
    let mut outcomes: Vec<Option<BuildOutcome>> = vec![None; targets.len()];
    let mut to_build: Vec<(usize, String, String, String)> = Vec::new();

    if check_mode {
        for (idx, (dp, out, exp)) in targets.iter().enumerate() {
            to_build.push((idx, dp.clone(), out.clone(), exp.clone()));
        }
    } else {
        let exp_paths: Vec<String> = targets
            .iter()
            .filter(|(_, _, exp)| !exp.is_empty())
            .map(|(_, _, exp)| exp.clone())
            .collect();
        let valid_exps = client.query_valid_paths(&exp_paths)?;

        for (idx, (dp, out, exp)) in targets.iter().enumerate() {
            if !exp.is_empty() && valid_exps.contains(exp) {
                outcomes[idx] = Some(BuildOutcome {
                    drv_path: dp.clone(),
                    output_path: exp.clone(),
                    was_already_valid: true,
                    drvs_uploaded: 0,
                    srcs_uploaded: 0,
                });
            } else {
                to_build.push((idx, dp.clone(), out.clone(), exp.clone()));
            }
        }
    }

    if !to_build.is_empty() {
        let root_drvs: Vec<&str> = to_build.iter().map(|(_, dp, _, _)| dp.as_str()).collect();
        let (drvs_uploaded, srcs_uploaded) =
            ensure_drv_closures_uploaded(vm, &mut client, &root_drvs, &mut on_status)?;

        let mut derived_paths: Vec<String> = Vec::with_capacity(to_build.len());
        let mut resolved_builds: Vec<(usize, String, String)> = Vec::with_capacity(to_build.len());
        for (idx, dp, out, exp) in to_build {
            derived_paths.push(format!("{dp}!{out}"));
            resolved_builds.push((idx, dp, exp));
        }

        if let Some(cb) = on_status.as_deref_mut() {
            cb(&format!(
                "realising {} derivation(s)...",
                derived_paths.len()
            ));
        }
        let build_mode = if check_mode { 2 } else { 0 };
        client.build_paths_with_mode(&derived_paths, build_mode, verbose, on_status)?;

        for (pos, (idx, actual_drv, exp)) in resolved_builds.into_iter().enumerate() {
            outcomes[idx] = Some(BuildOutcome {
                drv_path: actual_drv,
                output_path: exp,
                was_already_valid: false,
                drvs_uploaded: if pos == 0 { drvs_uploaded } else { 0 },
                srcs_uploaded: if pos == 0 { srcs_uploaded } else { 0 },
            });
        }
    }

    Ok(outcomes.into_iter().flatten().collect())
}

/// Upload any missing `.drv` / `inputSrcs` metadata for `targets` and query `nix-daemon`
/// (`wopQueryMissing (40)`) for what would be built or substituted without building anything.
pub fn dry_run_derivations_with_store(
    vm: &Vm,
    targets: &[(String, String, String)],
    store_override: Option<&str>,
) -> Result<MissingPaths, String> {
    if targets.is_empty() {
        return Ok(MissingPaths::default());
    }
    let mut client = NixDaemonClient::connect_configured(store_override, &vm.config)?;

    let exp_paths: Vec<String> = targets
        .iter()
        .filter(|(_, _, exp)| !exp.is_empty())
        .map(|(_, _, exp)| exp.clone())
        .collect();
    let valid_exps = client.query_valid_paths(&exp_paths)?;

    let mut pending_targets: Vec<(&str, &str)> = Vec::new();
    for (dp, out, exp) in targets {
        if !exp.is_empty() && valid_exps.contains(exp) {
            continue;
        }
        pending_targets.push((dp.as_str(), out.as_str()));
    }

    if pending_targets.is_empty() {
        return Ok(MissingPaths::default());
    }

    let root_drvs: Vec<&str> = pending_targets.iter().map(|(dp, _)| *dp).collect();
    let mut no_status: Option<&mut dyn FnMut(&str)> = None;
    let _ = ensure_drv_closures_uploaded(vm, &mut client, &root_drvs, &mut no_status)?;

    let derived_paths: Vec<String> = pending_targets
        .into_iter()
        .map(|(dp, out)| format!("{dp}!{out}"))
        .collect();
    client.query_missing(&derived_paths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parse_store_uris() {
        assert!(matches!(
            StoreUri::parse("daemon").unwrap(),
            StoreUri::LocalDaemon(_)
        ));
        assert_eq!(
            StoreUri::parse("unix:///tmp/my.sock").unwrap(),
            StoreUri::LocalDaemon(PathBuf::from("/tmp/my.sock"))
        );
        assert_eq!(
            StoreUri::parse("ssh-ng://builder@buildbox:2222?remote-store=auto").unwrap(),
            StoreUri::SshNg {
                target: "builder@buildbox".to_owned(),
                port: Some(2222),
                remote_store: Some("auto".to_owned()),
            }
        );
    }

    #[test]
    fn mock_stdio_remote_daemon_handshake_and_is_valid_path() {
        // Build a mock server reply for handshake + wopIsValidPath(true)
        let mut reply = Vec::new();
        reply.extend_from_slice(&WORKER_MAGIC_2.to_le_bytes());
        reply.extend_from_slice(&0x0126u64.to_le_bytes()); // daemon 1.38
        // daemon_nix_version = "2.34.9"
        reply.extend_from_slice(&6u64.to_le_bytes());
        reply.extend_from_slice(b"2.34.9\0\0");
        // trust = 1
        reply.extend_from_slice(&1u64.to_le_bytes());
        // STDERR_LAST
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());
        // wopIsValidPath response: STDERR_LAST + 1u64
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());
        reply.extend_from_slice(&1u64.to_le_bytes());

        let reader = Box::new(Cursor::new(reply));
        let writer = Box::new(Vec::<u8>::new());
        let mut client = NixDaemonClient::from_streams(reader, writer, None).unwrap();
        assert_eq!(client.daemon_nix_version, "2.34.9");
        assert!(client.is_valid_path("/nix/store/aaa-test").unwrap());
    }

    fn push_wire_str(buf: &mut Vec<u8>, s: &str) {
        let b = s.as_bytes();
        buf.extend_from_slice(&(b.len() as u64).to_le_bytes());
        buf.extend_from_slice(b);
        let pad = (8 - (b.len() % 8)) % 8;
        buf.extend(std::iter::repeat_n(0u8, pad));
    }

    fn push_mock_path_info(
        buf: &mut Vec<u8>,
        deriver: &str,
        nar_hash: &str,
        refs: &[&str],
        nar_size: u64,
    ) {
        buf.extend_from_slice(&STDERR_LAST.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // valid = true
        push_wire_str(buf, deriver);
        push_wire_str(buf, nar_hash);
        buf.extend_from_slice(&(refs.len() as u64).to_le_bytes());
        for r in refs {
            push_wire_str(buf, r);
        }
        buf.extend_from_slice(&1700000000u64.to_le_bytes()); // reg_time
        buf.extend_from_slice(&nar_size.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes()); // ultimate
        buf.extend_from_slice(&0u64.to_le_bytes()); // sigs
        push_wire_str(buf, ""); // ca
    }

    #[test]
    fn mock_query_closure_walks_references_and_sizes() {
        let mut reply = Vec::new();
        reply.extend_from_slice(&WORKER_MAGIC_2.to_le_bytes());
        reply.extend_from_slice(&0x0123u64.to_le_bytes());
        push_wire_str(&mut reply, "2.24.0");
        reply.extend_from_slice(&1u64.to_le_bytes());
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());

        let root = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-app-1.0";
        let dep = "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-lib-2.0";
        push_mock_path_info(
            &mut reply,
            "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-app-1.0.drv",
            "0000000000000000000000000000000000000000000000000000000000000001",
            &[root, dep],
            4096,
        );
        push_mock_path_info(
            &mut reply,
            "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-lib-2.0.drv",
            "0000000000000000000000000000000000000000000000000000000000000002",
            &[dep],
            8192,
        );

        let reader = Box::new(Cursor::new(reply));
        let writer = Box::new(Vec::<u8>::new());
        let mut client = NixDaemonClient::from_streams(reader, writer, None).unwrap();
        let closure = client.query_closure(root).unwrap();
        assert_eq!(closure.len(), 2);
        assert_eq!(closure[0].store_path, root);
        assert_eq!(closure[0].nar_size, 4096);
        assert_eq!(closure[1].store_path, dep);
        assert_eq!(closure[1].nar_size, 8192);
    }

    #[test]
    fn tui_helpers_truncate_sanitize_and_format() {
        assert_eq!(
            shorten_drv_label(
                "building '/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-openssl-3.3.2.drv'..."
            ),
            "openssl-3.3.2"
        );
        assert_eq!(
            shorten_drv_label(
                "substituting '/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-curl-8.9.1'"
            ),
            "curl-8.9.1"
        );
        assert_eq!(truncate_to_width("hello", 10), "hello");
        assert_eq!(truncate_to_width("abcdefghij", 5), "abcd…");
        assert_eq!(truncate_to_width("🦀🔥✨🎉🚀", 3), "🦀🔥…");
        assert_eq!(
            sanitize_single_line("\x1b[31merror:\x1b[0m\tcompiling\r\n"),
            "error: compiling"
        );
        assert_eq!(format_elapsed(3.45), "3.5s");
        assert_eq!(format_elapsed(125.2), "2m05.2s");
    }

    #[test]
    fn renderer_plain_mode_has_zero_ansi_and_clean_summary() {
        let mut r = BuildProgressRenderer::new(Vec::<u8>::new(), true, false, 100);
        r.on_start_activity(
            1,
            0,
            ACT_BUILD,
            "building '/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-hello-2.12.drv'",
            &[],
        );
        r.on_result(1, RES_SET_PHASE, &["buildPhase".to_owned()]);
        r.on_result(
            1,
            RES_BUILD_LOG_LINE,
            &["cc -O2 hello.c -o hello".to_owned()],
        );
        // Top-level `actBuilds` (104) container with empty text must be ignored (no blank phantom task).
        r.on_start_activity(99, 0, ACT_BUILDS, "", &[]);
        r.on_start_activity(
            2,
            0,
            ACT_SUBSTITUTE,
            "substituting '/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-glibc-2.39'",
            &[],
        );
        // Nested `actCopyPath` (100) under active `actSubstitute` (2) must NOT double-count fetches.
        r.on_start_activity(
            3,
            2,
            ACT_COPY_PATH,
            "copying path '/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-glibc-2.39' from 'https://cache.nixos.org'",
            &[],
        );
        r.on_stop_activity(3);
        r.on_stop_activity(2);
        r.on_stop_activity(1);
        r.on_stop_activity(99);
        r.on_finish(false);

        let out = String::from_utf8(r.writer).unwrap();
        assert!(
            !out.contains('\x1b'),
            "plain mode must emit zero ANSI escapes, got:\n{out}"
        );
        assert!(out.contains("building hello-2.12..."));
        assert!(out.contains("hello-2.12: buildPhase"));
        assert!(out.contains("cc -O2 hello.c -o hello"));
        assert!(out.contains("fetching glibc-2.39..."));
        assert!(out.contains("✓ fetched glibc-2.39"));
        assert!(out.contains("✓ built hello-2.12"));
        assert!(out.contains("✓ finished: 1 built, 1 fetched in"));
    }

    #[test]
    fn renderer_tty_mode_draws_clears_and_scrolls_completed() {
        let mut r = BuildProgressRenderer::new(Vec::<u8>::new(), true, true, 100);
        r.on_start_activity(
            10,
            0,
            ACT_BUILD,
            "building '/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-openssl-3.3.2.drv'",
            &[],
        );
        assert_eq!(r.rendered_lines, 2); // header + 1 active build

        r.on_result(10, RES_SET_PHASE, &["configurePhase".to_owned()]);
        assert_eq!(r.rendered_lines, 2);

        r.on_result(
            10,
            RES_BUILD_LOG_LINE,
            &[
                "very long build log line that should definitely be truncated cleanly to fit within one hundred columns easily yes indeed"
                    .to_owned(),
            ],
        );
        assert_eq!(r.rendered_lines, 3); // header + task + log line

        // Container `actBuilds` (104) should NOT add a phantom line to the TUI tree
        r.on_start_activity(99, 0, ACT_BUILDS, "", &[]);
        assert_eq!(r.rendered_lines, 3);

        r.on_start_activity(
            11,
            0,
            ACT_SUBSTITUTE,
            "substituting '/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-zlib-1.3.1'",
            &[],
        );
        assert_eq!(r.rendered_lines, 4); // header + openssl + openssl log + zlib

        r.on_stop_activity(11);
        assert_eq!(r.rendered_lines, 3); // zlib scrolled above, openssl + log remain
        assert_eq!(r.fetched_count, 1);

        r.on_stop_activity(10);
        assert_eq!(r.rendered_lines, 0); // dashboard cleared when no active tasks
        assert_eq!(r.built_count, 1);

        r.on_finish(false);
        assert_eq!(r.rendered_lines, 0);

        let out = String::from_utf8(r.writer).unwrap();
        // Verify synchronized ANSI redraw sequence, braille spinner, phase, truncation, completed lines & summary
        assert!(
            out.contains("\x1b[?2026h\r\x1b[2A"),
            "missing 2-line synchronized redraw:\n{out}"
        );
        assert!(
            out.contains("\x1b[?2026h\r\x1b[3A"),
            "missing 3-line synchronized redraw:\n{out}"
        );
        assert!(
            out.contains("\x1b[?2026h\r\x1b[4A"),
            "missing 4-line synchronized redraw:\n{out}"
        );
        assert!(
            out.contains("\x1b[J\x1b[?2026l"),
            "missing trailing clear + sync end:\n{out}"
        );
        assert!(out.contains('⠋'), "missing braille spinner frame:\n{out}");
        assert!(out.contains("configurePhase"), "missing phase:\n{out}");
        assert!(out.contains('…'), "missing truncated log ellipsis:\n{out}");
        assert!(
            out.contains("fetched zlib-1.3.1"),
            "missing fetched line:\n{out}"
        );
        assert!(
            out.contains("built openssl-3.3.2"),
            "missing built line:\n{out}"
        );
        assert!(out.contains("✓ finished:"), "missing final summary:\n{out}");
        assert!(out.contains("1 built, 1 fetched in"));
    }

    #[test]
    fn renderer_tty_tracks_expected_totals_remaining_and_download_bytes() {
        let mut r = BuildProgressRenderer::new(Vec::<u8>::new(), true, true, 120);
        // Nix daemon top-level container activities
        r.on_start_activity(100, 0, ACT_REALISE, "", &[]);
        r.on_start_activity(101, 0, ACT_BUILDS, "", &[]);
        r.on_start_activity(102, 0, ACT_COPY_PATHS, "", &[]);
        // Expected totals: 291/315 builds, 26/28 fetches, 10 MiB expected download
        r.on_result(
            101,
            RES_PROGRESS,
            &[
                "291".to_owned(),
                "315".to_owned(),
                "1".to_owned(),
                "0".to_owned(),
            ],
        );
        r.on_result(
            102,
            RES_PROGRESS,
            &[
                "26".to_owned(),
                "28".to_owned(),
                "0".to_owned(),
                "0".to_owned(),
            ],
        );
        r.on_result(
            100,
            RES_SET_EXPECTED,
            &[
                ACT_FILE_TRANSFER.to_string(),
                (10 * 1024 * 1024).to_string(),
            ],
        );
        r.on_start_activity(103, 0, ACT_FILE_TRANSFER, "downloading nar", &[]);
        r.on_result(
            103,
            RES_PROGRESS,
            &[
                (4 * 1024 * 1024).to_string(),
                (10 * 1024 * 1024).to_string(),
                "1".to_owned(),
                "0".to_owned(),
            ],
        );
        r.on_start_activity(
            200,
            0,
            ACT_BUILD,
            "building '/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-cython-3.3.1.drv'",
            &[],
        );
        r.on_result(200, RES_SET_PHASE, &["buildPhase".to_owned()]);
        // Simulate CppNix transient +1 spike when build finishes before ~DerivationGoal():
        // done 291->292, running 1->0, expected 315->316 should normalize back to 292/315 (not 292/316).
        r.on_result(
            101,
            RES_PROGRESS,
            &[
                "292".to_owned(),
                "316".to_owned(),
                "0".to_owned(),
                "0".to_owned(),
            ],
        );
        r.on_stop_activity(103);
        r.on_stop_activity(200);
        r.on_finish(false);

        let out = String::from_utf8(r.writer).unwrap();
        assert!(
            out.contains("✓ built 291/315"),
            "expected done/total build count:\n{out}"
        );
        assert!(
            out.contains("✓ built 292/315"),
            "expected smoothed 292/315 without transient +1 spike:\n{out}"
        );
        assert!(
            !out.contains("292/316"),
            "transient +1 spike should be smoothed out:\n{out}"
        );
        assert!(
            out.contains("↓ fetched 26/28"),
            "expected done/total fetch count:\n{out}"
        );
        assert!(
            out.contains("4.0 MiB/10.0 MiB"),
            "expected download bytes progress:\n{out}"
        );
        assert!(
            out.contains("26 left"),
            "expected 24 builds + 2 fetches = 26 left:\n{out}"
        );
        assert!(
            out.contains("[buildPhase]"),
            "expected buildPhase badge from RES_SET_PHASE (104):\n{out}"
        );
    }

    #[test]
    fn renderer_tty_clears_dashboard_on_error() {
        let mut r = BuildProgressRenderer::new(Vec::<u8>::new(), true, true, 100);
        r.on_start_activity(
            1,
            0,
            ACT_BUILD,
            "building '/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-broken-1.0.drv'",
            &[],
        );
        assert_eq!(r.rendered_lines, 2);
        r.on_finish(true);
        assert_eq!(r.rendered_lines, 0);
        let out = String::from_utf8(r.writer).unwrap();
        assert!(out.contains("\x1b[2A\x1b[J"));
        assert!(!out.contains("✓ finished:"));
    }

    #[test]
    fn mock_stdio_daemon_collect_garbage_wire_framing() {
        use std::sync::{Arc, Mutex};

        struct SharedBuf(Arc<Mutex<Vec<u8>>>);
        impl Write for SharedBuf {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        // Mock server reply: handshake + wopCollectGarbage + follow-up wopIsValidPath
        let mut reply = Vec::new();
        reply.extend_from_slice(&WORKER_MAGIC_2.to_le_bytes());
        reply.extend_from_slice(&0x0123u64.to_le_bytes()); // protocol 1.35
        push_wire_str(&mut reply, "2.24.0");
        reply.extend_from_slice(&1u64.to_le_bytes()); // trust
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());

        // wopCollectGarbage reply: optional STDERR_NEXT log + STDERR_LAST + deleted paths + bytes_freed + obsolete 0
        reply.extend_from_slice(&STDERR_NEXT.to_le_bytes());
        push_wire_str(&mut reply, "finding garbage collector roots...\n");
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());
        let p1 = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-old-pkg-1.0";
        let p2 = "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-unused-lib-2.0";
        reply.extend_from_slice(&2u64.to_le_bytes());
        push_wire_str(&mut reply, p1);
        push_wire_str(&mut reply, p2);
        reply.extend_from_slice(&12_345_678u64.to_le_bytes()); // bytes_freed
        reply.extend_from_slice(&0u64.to_le_bytes()); // obsolete blocks_freed

        // Follow-up wopIsValidPath(false) proves stream alignment stayed exact
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());
        reply.extend_from_slice(&0u64.to_le_bytes());

        let sent = Arc::new(Mutex::new(Vec::<u8>::new()));
        let reader = Box::new(Cursor::new(reply));
        let writer = Box::new(SharedBuf(Arc::clone(&sent)));

        let mut client = NixDaemonClient::from_streams(reader, writer, None).unwrap();
        let handshake_len = sent.lock().unwrap().len();

        let (deleted, bytes_freed) = client.collect_garbage_dead(false).unwrap();
        assert_eq!(deleted, vec![p1.to_owned(), p2.to_owned()]);
        assert_eq!(bytes_freed, 12_345_678);

        // Verify exact request wire framing for wopCollectGarbage (opcode 20):
        // [opcode=20, action=2, pathsToDelete.len=0, ignoreLiveness=0, maxFreed=u64::MAX, 0, 0, 0]
        let sent_bytes = sent.lock().unwrap();
        let req_bytes = &sent_bytes[handshake_len..];
        assert_eq!(req_bytes.len(), 8 * 8);
        let words: Vec<u64> = req_bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        assert_eq!(words, vec![WOP_COLLECT_GARBAGE, 2, 0, 0, u64::MAX, 0, 0, 0]);
        drop(sent_bytes);

        // Stream stays perfectly aligned for subsequent RPCs
        assert!(!client.is_valid_path(p1).unwrap());
    }

    #[test]
    fn mock_stdio_daemon_ensure_path_wire_framing() {
        use std::sync::{Arc, Mutex};

        struct SharedBuf(Arc<Mutex<Vec<u8>>>);
        impl Write for SharedBuf {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let target = "/nix/store/00000000000000000000000000000000-jq-1.8.2-bin";
        let mut reply = Vec::new();
        reply.extend_from_slice(&WORKER_MAGIC_2.to_le_bytes());
        reply.extend_from_slice(&0x0123u64.to_le_bytes());
        push_wire_str(&mut reply, "2.24.0");
        reply.extend_from_slice(&1u64.to_le_bytes());
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());

        // wopEnsurePath reply: STDERR_LAST + u64(1)
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());
        reply.extend_from_slice(&1u64.to_le_bytes());

        // Follow-up wopIsValidPath(true)
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());
        reply.extend_from_slice(&1u64.to_le_bytes());

        let sent = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut client = NixDaemonClient::from_streams(
            Box::new(Cursor::new(reply)),
            Box::new(SharedBuf(Arc::clone(&sent))),
            None,
        )
        .unwrap();
        let hs_len = sent.lock().unwrap().len();

        client.ensure_path(target, false).unwrap();

        let sent_bytes = sent.lock().unwrap();
        let req_bytes = &sent_bytes[hs_len..];
        let opcode = u64::from_le_bytes(req_bytes[..8].try_into().unwrap());
        assert_eq!(opcode, WOP_ENSURE_PATH);
        let str_len = u64::from_le_bytes(req_bytes[8..16].try_into().unwrap()) as usize;
        assert_eq!(str_len, target.len());
        assert_eq!(&req_bytes[16..16 + str_len], target.as_bytes());
        drop(sent_bytes);

        assert!(client.is_valid_path(target).unwrap());
    }

    #[test]
    fn mock_stdio_daemon_query_missing_wire_framing() {
        use std::sync::{Arc, Mutex};

        struct SharedBuf(Arc<Mutex<Vec<u8>>>);
        impl Write for SharedBuf {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let target = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-demo-1.0.drv!out";
        let mut reply = Vec::new();
        reply.extend_from_slice(&WORKER_MAGIC_2.to_le_bytes());
        reply.extend_from_slice(&0x0123u64.to_le_bytes());
        push_wire_str(&mut reply, "2.24.0");
        reply.extend_from_slice(&1u64.to_le_bytes());
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());

        // wopQueryMissing reply: STDERR_LAST + will_build + will_substitute + unknown + dl_size + nar_size
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());
        reply.extend_from_slice(&1u64.to_le_bytes());
        push_wire_str(
            &mut reply,
            "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-demo-1.0.drv",
        );
        reply.extend_from_slice(&1u64.to_le_bytes());
        push_wire_str(
            &mut reply,
            "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-dep-2.0",
        );
        reply.extend_from_slice(&0u64.to_le_bytes());
        reply.extend_from_slice(&(2 * 1024 * 1024u64).to_le_bytes());
        reply.extend_from_slice(&(8 * 1024 * 1024u64).to_le_bytes());

        let sent = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut client = NixDaemonClient::from_streams(
            Box::new(Cursor::new(reply)),
            Box::new(SharedBuf(Arc::clone(&sent))),
            None,
        )
        .unwrap();
        let hs_len = sent.lock().unwrap().len();

        let missing = client.query_missing(&[target.to_owned()]).unwrap();
        assert_eq!(missing.will_build.len(), 1);
        assert_eq!(missing.will_substitute.len(), 1);
        assert!(missing.unknown.is_empty());
        assert_eq!(missing.download_size, 2 * 1024 * 1024);
        assert_eq!(missing.nar_size, 8 * 1024 * 1024);
        let summary = missing.format_summary(1);
        assert!(summary.contains("these 1 derivation(s) will be built:"));
        assert!(
            summary
                .contains("these 1 path(s) will be fetched (2.0 MiB download, 8.0 MiB unpacked):")
        );

        let sent_bytes = sent.lock().unwrap();
        let req_bytes = &sent_bytes[hs_len..];
        let opcode = u64::from_le_bytes(req_bytes[..8].try_into().unwrap());
        assert_eq!(opcode, WOP_QUERY_MISSING);
    }

    #[test]
    fn renderer_does_not_count_failed_build_as_built_and_clears_active_on_error() {
        let mut r = BuildProgressRenderer::new(Vec::<u8>::new(), true, false, 100);
        r.on_start_activity(10, 0, ACT_BUILDS, "", &[]);
        r.on_result(
            10,
            RES_PROGRESS,
            &["0".into(), "2".into(), "1".into(), "0".into()],
        );
        r.on_start_activity(
            11,
            10,
            ACT_BUILD,
            "building '/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-broken-1.0.drv'",
            &[],
        );
        // Simulate `--keep-going` build failure: daemon increments `failed` before STOP_ACTIVITY.
        r.on_result(
            10,
            RES_PROGRESS,
            &["0".into(), "2".into(), "0".into(), "1".into()],
        );
        r.on_stop_activity(11);

        assert_eq!(
            r.built_count, 0,
            "failed build must NEVER be counted as succeeded (`tla/BuildProgress.tla`)"
        );
        assert_eq!(r.seen_build_failed, 1);
        let (done, total, _, _, left, failed) = r.progress_totals();
        assert_eq!(done, 0);
        assert_eq!(total, Some(2));
        assert_eq!(failed, 1);
        assert_eq!(left, Some(1));

        // Second build succeeds -> 0 left!
        r.on_start_activity(
            12,
            10,
            ACT_BUILD,
            "building '/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-ok-1.0.drv'",
            &[],
        );
        r.on_result(
            10,
            RES_PROGRESS,
            &["1".into(), "2".into(), "0".into(), "1".into()],
        );
        r.on_stop_activity(12);
        let (done2, total2, _, _, left2, failed2) = r.progress_totals();
        assert_eq!(done2, 1);
        assert_eq!(total2, Some(2));
        assert_eq!(failed2, 1);
        assert_eq!(left2, Some(0));

        // Error finish with an active task clears `active` & `file_transfers` cleanly.
        r.on_start_activity(
            13,
            10,
            ACT_BUILD,
            "building '/nix/store/cccccccccccccccccccccccccccccccc-aborted-1.0.drv'",
            &[],
        );
        r.on_start_activity(14, 0, ACT_FILE_TRANSFER, "", &[]);
        r.on_finish(true);
        assert!(r.active.is_empty());
        assert!(r.file_transfers.is_empty());
        assert_eq!(r.rendered_lines, 0);

        let text = String::from_utf8(r.writer).unwrap();
        assert!(text.contains("✗ failed broken-1.0"), "got:\n{text}");
        assert!(text.contains("✓ built ok-1.0"), "got:\n{text}");
        assert!(!text.contains("✓ built broken-1.0"), "got:\n{text}");
    }

    #[test]
    fn renderer_track_only_formats_compact_status_without_writing_stderr() {
        let mut r = BuildProgressRenderer::new(Vec::<u8>::new(), false, true, 100);
        r.track_only = true;
        r.on_start_activity(1, 0, ACT_BUILDS, "", &[]);
        r.on_start_activity(2, 0, ACT_COPY_PATHS, "", &[]);
        r.on_result(
            1,
            RES_PROGRESS,
            &["2".into(), "5".into(), "1".into(), "0".into()],
        );
        r.on_result(
            2,
            RES_PROGRESS,
            &["8".into(), "10".into(), "1".into(), "0".into()],
        );
        r.on_start_activity(
            10,
            1,
            ACT_BUILD,
            "building '/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-linux-6.12.18.drv'",
            &[],
        );
        r.on_result(10, RES_SET_PHASE, &["buildPhase".into()]);
        r.on_result(10, RES_BUILD_LOG_LINE, &["  CC  drivers/net/veth.o".into()]);

        let s = r.format_compact_status().unwrap();
        assert_eq!(
            s,
            "[2/5 built · 8/10 fetched] building linux-6.12.18 [buildPhase] · CC  drivers/net/veth.o"
        );

        // Multiple active builds show `(+N)` count and never write to stderr in track_only mode.
        r.on_start_activity(
            11,
            1,
            ACT_BUILD,
            "building '/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-mesa-25.0.drv'",
            &[],
        );
        let s2 = r.format_compact_status().unwrap();
        assert!(s2.contains("building mesa-25.0 (+1)"), "got: {s2}");

        assert!(
            r.writer.is_empty(),
            "track_only mode must never write directly to stderr"
        );
    }

    #[test]
    fn ssh_stderr_suffix_adds_host_key_hint() {
        assert_eq!(
            format_ssh_stderr_suffix(&[], Some("jacobi@100.125.216.33")),
            ""
        );

        let auth_err = format_ssh_stderr_suffix(
            &["Permission denied (publickey).".into()],
            Some("jacobi@100.125.216.33"),
        );
        assert_eq!(auth_err, " (ssh stderr: Permission denied (publickey).)");

        let host_key_err = format_ssh_stderr_suffix(
            &[
                "No ED25519 host key is known for 100.125.216.33 and you have requested strict checking."
                    .into(),
                "Host key verification failed.".into(),
            ],
            Some("jacobi@100.125.216.33"),
        );
        assert!(host_key_err.contains("Host key verification failed."));
        assert!(host_key_err.contains("ssh jacobi@100.125.216.33"));
        assert!(host_key_err.contains("~/.ssh/config"));

        let custom_port_err = format_ssh_stderr_suffix(
            &["Host key verification failed.".into()],
            Some("-p 2222 root@10.0.0.5"),
        );
        assert!(custom_port_err.contains("ssh -p 2222 root@10.0.0.5"));
    }

    #[test]
    fn mock_stdio_query_valid_paths_and_add_multiple_wire_framing() {
        let mut reply = Vec::new();
        // Handshake
        reply.extend_from_slice(&WORKER_MAGIC_2.to_le_bytes());
        reply.extend_from_slice(&0x0123u64.to_le_bytes()); // 1.35
        reply.extend_from_slice(&6u64.to_le_bytes());
        reply.extend_from_slice(b"2.34.9\0\0");
        reply.extend_from_slice(&1u64.to_le_bytes());
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());

        // wopQueryValidPaths (31) reply: STDERR_LAST + 1 valid path
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());
        let p_valid = "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-a.drv";
        append_wire_strings(&mut reply, &[p_valid.to_owned()]);

        // wopAddMultipleToStore (44) reply: STDERR_LAST (no extra payload)
        reply.extend_from_slice(&STDERR_LAST.to_le_bytes());

        #[derive(Clone)]
        struct SharedSink(Arc<Mutex<Vec<u8>>>);
        impl Write for SharedSink {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let captured = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut client = NixDaemonClient::from_streams(
            Box::new(Cursor::new(reply)),
            Box::new(SharedSink(Arc::clone(&captured))),
            None,
        )
        .unwrap();

        let q_start = captured.lock().unwrap().len();
        let valid = client
            .query_valid_paths(&[
                p_valid.to_owned(),
                "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-b.drv".to_owned(),
            ])
            .unwrap();
        assert_eq!(valid.len(), 1);
        assert!(valid.contains(p_valid));

        let q_bytes = captured.lock().unwrap()[q_start..].to_vec();
        let q_op = u64::from_le_bytes(q_bytes[..8].try_into().unwrap());
        assert_eq!(q_op, WOP_QUERY_VALID_PATHS);

        let add_start = captured.lock().unwrap().len();
        let item = build_text_upload_item(
            "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-b.drv",
            "Derive([],[],[],\"x86_64-linux\",\"/bin/sh\",[],[])",
            &[p_valid.to_owned()],
        )
        .unwrap();
        assert!(item.ca.starts_with("text:sha256:"));
        client.add_multiple_to_store(&[item]).unwrap();

        let add_bytes = captured.lock().unwrap()[add_start..].to_vec();
        let add_op = u64::from_le_bytes(add_bytes[..8].try_into().unwrap());
        let repair = u64::from_le_bytes(add_bytes[8..16].try_into().unwrap());
        let dont_check_sigs = u64::from_le_bytes(add_bytes[16..24].try_into().unwrap());
        assert_eq!(add_op, WOP_ADD_MULTIPLE_TO_STORE);
        assert_eq!(repair, 0);
        assert_eq!(dont_check_sigs, 0);
        // Must end with 0u64 framed terminator.
        let tail = u64::from_le_bytes(add_bytes[add_bytes.len() - 8..].try_into().unwrap());
        assert_eq!(tail, 0);
    }

    #[test]
    fn live_daemon_batch_query_and_add_multiple_roundtrip() {
        let Ok(mut client) = NixDaemonClient::connect_default() else {
            return;
        };

        let tmp =
            std::env::temp_dir().join(format!("jix-batch-daemon-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(tmp.join("dir")).unwrap();
        let flat_path = tmp.join("flat.txt");
        let dir_file = tmp.join("dir/hello.txt");
        std::fs::write(&flat_path, b"jix flat file batch test\n").unwrap();
        std::fs::write(&dir_file, b"jix recursive dir batch test\n").unwrap();

        // 1. Recursive dir item (`fixed:r:sha256:...`)
        let dir_store_path =
            crate::nar::compute_nar_store_path(&tmp.join("dir"), Some("jix-batch-dir")).unwrap();
        let dir_item = build_fs_upload_item(&dir_store_path, &tmp.join("dir"), None, true).unwrap();

        // 2. Flat file item (`fixed:sha256:...`)
        let flat_digest = bytes_to_hex(&Sha256::digest(b"jix flat file batch test\n"));
        let flat_inner = bytes_to_hex(&Sha256::digest(
            format!("fixed:out:sha256:{flat_digest}:").as_bytes(),
        ));
        let flat_store_path = crate::builtins::make_store_path(
            "/nix/store",
            "output:out",
            &flat_inner,
            "jix-batch-flat",
        );
        let flat_item = build_fs_upload_item(&flat_store_path, &flat_path, None, false).unwrap();

        // 3. Text item referencing the dir & flat file (`text:sha256:...`)
        let text_content = format!("refs: {dir_store_path} {flat_store_path}\n");
        let mut refs = vec![dir_store_path.clone(), flat_store_path.clone()];
        refs.sort();
        let text_digest = bytes_to_hex(&Sha256::digest(text_content.as_bytes()));
        let mut type_str = String::from("text");
        for r in &refs {
            type_str.push(':');
            type_str.push_str(r);
        }
        let text_store_path = crate::builtins::make_store_path(
            "/nix/store",
            &type_str,
            &text_digest,
            "jix-batch-text",
        );
        let text_item = build_text_upload_item(&text_store_path, &text_content, &refs).unwrap();

        // Upload all 3 in a single `wopAddMultipleToStore` RPC!
        client
            .add_multiple_to_store(&[dir_item, flat_item, text_item])
            .expect("live nix-daemon should accept batch addMultipleToStore for CA items");

        // Verify all 3 are now valid in a single `wopQueryValidPaths` RPC!
        let valid = client
            .query_valid_paths(&[
                dir_store_path.clone(),
                flat_store_path.clone(),
                text_store_path.clone(),
                "/nix/store/00000000000000000000000000000000-nonexistent".to_owned(),
            ])
            .unwrap();
        assert!(valid.contains(&dir_store_path));
        assert!(valid.contains(&flat_store_path));
        assert!(valid.contains(&text_store_path));
        assert_eq!(valid.len(), 3);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn build_progress_modes_filter_narinfo_spam_and_render_summaries() {
        let drive = |mode: BuildProgressMode| -> String {
            let enabled = mode != BuildProgressMode::Quiet;
            let mut r = BuildProgressRenderer::new(Vec::<u8>::new(), enabled, false, 100);
            r.mode = mode;
            r.color_summary = false;

            // Typical noisy narinfo queries & downloads from nix-daemon
            r.on_start_activity(1, 0, 0, "querying info about missing paths", &[]);
            r.on_start_activity(
                2,
                0,
                ACT_QUERY_PATH_INFO,
                "querying info about '/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-go-1.27' on 'https://cache.nixos.org'",
                &[
                    "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-go-1.27".into(),
                    "https://cache.nixos.org".into(),
                ],
            );
            r.on_stop_activity(2);
            r.on_start_activity(
                3,
                0,
                ACT_FILE_TRANSFER,
                "downloading 'https://cache.nixos.org/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.narinfo'",
                &["https://cache.nixos.org/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.narinfo".into()],
            );
            r.on_stop_activity(3);

            // Real fetch #1 from cache.nixos.org (2 MiB NAR)
            r.on_start_activity(
                10,
                0,
                ACT_SUBSTITUTE,
                "substituting '/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-go-1.27'",
                &[
                    "/nix/store/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-go-1.27".into(),
                    "https://cache.nixos.org".into(),
                ],
            );
            r.on_start_activity(
                11,
                10,
                ACT_FILE_TRANSFER,
                "downloading 'https://cache.nixos.org/nar/abc.nar.xz'",
                &["https://cache.nixos.org/nar/abc.nar.xz".into()],
            );
            r.on_result(11, RES_PROGRESS, &["2097152".into(), "2097152".into()]);
            r.on_stop_activity(11);
            r.on_stop_activity(10);

            // Real fetch #2 from S3 cache (4 MiB NAR)
            r.on_start_activity(
                20,
                0,
                ACT_SUBSTITUTE,
                "substituting '/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-ops-env'",
                &[
                    "/nix/store/bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-ops-env".into(),
                    "https://blackedge-nix.s3.us-east-2.amazonaws.com".into(),
                ],
            );
            r.on_start_activity(
                21,
                20,
                ACT_FILE_TRANSFER,
                "downloading 'https://blackedge-nix.s3.us-east-2.amazonaws.com/nar/xyz.nar.zst'",
                &["https://blackedge-nix.s3.us-east-2.amazonaws.com/nar/xyz.nar.zst".into()],
            );
            r.on_result(21, RES_PROGRESS, &["4194304".into(), "4194304".into()]);
            r.on_stop_activity(21);
            r.on_stop_activity(20);

            // Real local build
            r.on_start_activity(
                30,
                0,
                ACT_BUILD,
                "building '/nix/store/cccccccccccccccccccccccccccccccc-check_tests-0.0.0.drv'",
                &[],
            );
            r.on_stop_activity(30);
            r.on_finish(false);
            String::from_utf8(r.writer).unwrap()
        };

        // 1. Auto/Plain drops `.narinfo` & `querying info` spam, keeps builds & fetches
        let plain = drive(BuildProgressMode::Auto);
        assert!(!plain.contains("querying info"), "got:\n{plain}");
        assert!(!plain.contains(".narinfo"), "got:\n{plain}");
        assert!(plain.contains("↓ fetching go-1.27"), "got:\n{plain}");
        assert!(
            plain.contains("⚙ building check_tests-0.0.0"),
            "got:\n{plain}"
        );
        assert!(
            plain.contains("✓ finished: 1 built, 2 fetched in"),
            "got:\n{plain}"
        );

        // 2. Verbose preserves full `.narinfo` & `querying info` stream
        let verbose = drive(BuildProgressMode::Verbose);
        assert!(
            verbose.contains("querying info about missing paths"),
            "got:\n{verbose}"
        );
        assert!(verbose.contains(".narinfo"), "got:\n{verbose}");

        // 3. Summary emits only the single compact total line
        let summary = drive(BuildProgressMode::Summary);
        assert_eq!(summary.lines().count(), 1, "got:\n{summary}");
        assert!(
            summary.contains("3 total (1 built, 2 fetched"),
            "got:\n{summary}"
        );
        assert!(summary.contains("6.0 MiB"), "got:\n{summary}");
        assert!(summary.contains("66.7% cached"), "got:\n{summary}");

        // 4. FullSummary emits totals, downloads, per-substituter breakdown, and slowest builds
        let full = drive(BuildProgressMode::FullSummary);
        assert!(!full.contains("↓ fetching"), "got:\n{full}");
        assert!(
            full.contains("3 total (1 built · 2 fetched · 66.7% cached)"),
            "got:\n{full}"
        );
        assert!(full.contains("6.0 MiB"), "got:\n{full}");
        assert!(full.contains("3 cache queries"), "got:\n{full}");
        assert!(
            full.contains("https://blackedge-nix.s3.us-east-2.amazonaws.com"),
            "got:\n{full}"
        );
        assert!(full.contains("1 paths · 4.0 MiB"), "got:\n{full}");
        assert!(full.contains("https://cache.nixos.org"), "got:\n{full}");
        assert!(full.contains("1 paths · 2.0 MiB"), "got:\n{full}");
        assert!(full.contains("slowest builds:"), "got:\n{full}");
        assert!(full.contains("check_tests-0.0.0"), "got:\n{full}");

        // 5. Quiet emits zero bytes
        let quiet = drive(BuildProgressMode::Quiet);
        assert!(quiet.is_empty(), "expected silent output, got:\n{quiet}");
    }

    #[test]
    fn ssh_ng_remote_command_includes_macos_nix_paths() {
        let plain = ssh_ng_remote_command(None, false);
        assert!(plain.starts_with("sh -c '"));
        assert!(plain.contains("/run/current-system/sw/bin"));
        assert!(plain.contains("/nix/var/nix/profiles/default/bin"));
        assert!(plain.contains("exec nix-daemon --stdio"));

        let sudo = ssh_ng_remote_command(None, true);
        assert!(sudo.contains("exec sudo -n nix-daemon --stdio"));

        let custom = ssh_ng_remote_command(Some("local"), false);
        assert!(custom.contains("NIX_REMOTE=\"$1\""));
        assert!(custom.ends_with("_ 'local'"));
    }

    #[test]
    fn remote_daemon_forwards_local_substituters_and_keys() {
        let mut cfg = JixConfig {
            substituters: vec![
                "https://cache.nixos.org".into(),
                "https://cache.g7c.us".into(),
            ],
            extra_substituters: vec!["https://cache.g7c.us".into(), "https://s3.example".into()],
            trusted_public_keys: vec![
                "cache.nixos.org-1:6NCHdD59X431o0gWypbMrAURkbJ16ZPMQFGspcDShjY=".into(),
                "cache.g7c.us:dSWpE2B5zK/Fahd7npIQWM4izRnVL+a4LiCAnrjdoFY=".into(),
            ],
            ..Default::default()
        };
        assert!(cfg.has_custom_substituters());

        let make_client = |is_remote: bool| NixDaemonClient {
            reader: BufReader::new(Box::new(std::io::empty())),
            writer: BufWriter::new(Box::new(std::io::sink())),
            child: None,
            ssh_stderr: None,
            ssh_target: is_remote.then(|| "root@newbox".into()),
            is_remote,
            remote_trusted: Some(true),
            proto: TARGET_PROTOCOL,
            print_build_logs: false,
            build_progress: BuildProgressMode::Auto,
            daemon_nix_version: String::new(),
        };

        let remote_ov = make_client(true).build_option_overrides(&cfg);
        assert_eq!(
            remote_ov,
            vec![
                (
                    "extra-substituters".to_owned(),
                    "https://cache.nixos.org https://cache.g7c.us https://s3.example".to_owned(),
                ),
                (
                    "extra-trusted-public-keys".to_owned(),
                    "cache.nixos.org-1:6NCHdD59X431o0gWypbMrAURkbJ16ZPMQFGspcDShjY= cache.g7c.us:dSWpE2B5zK/Fahd7npIQWM4izRnVL+a4LiCAnrjdoFY=".to_owned(),
                ),
            ]
        );

        // Local daemon only forwards explicit `extra-*`, not base `substituters`.
        let local_ov = make_client(false).build_option_overrides(&cfg);
        assert_eq!(
            local_ov,
            vec![(
                "extra-substituters".to_owned(),
                "https://cache.g7c.us https://s3.example".to_owned(),
            )]
        );

        // Opt-out via `forward_substituters = false` disables forwarding base local caches.
        cfg.forward_substituters = false;
        let disabled_ov = make_client(true).build_option_overrides(&cfg);
        assert_eq!(disabled_ov, local_ov);
    }
}
