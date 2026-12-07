//! Native Nix Daemon worker protocol client (`#![forbid(unsafe_code)]`).
//!
//! Speaks Nix worker protocol 1.35 (`0x0123`) over either:
//! - Local Unix socket (`daemon`, `auto`, `unix:///path/to/socket`, or `NIX_DAEMON_SOCKET_PATH`)
//! - Remote SSH daemon (`ssh-ng://[user@]host[:port]` via `ssh ... nix-daemon --stdio`)
//!
//! Supports `wopIsValidPath (1)`, `wopAddToStore (7, framed NAR)`, `wopAddTextToStore (8)`,
//! `wopBuildPaths (9)`, and `wopSetOptions (19)`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

use crate::config::JixConfig;
use crate::nar::write_nar_filtered;
use crate::vm::Vm;

const WORKER_MAGIC_1: u64 = 0x6e69_7863; // "nixc"
const WORKER_MAGIC_2: u64 = 0x6478_696f; // "dxio"
const TARGET_PROTOCOL: u64 = 0x0123; // Protocol 1.35

const WOP_IS_VALID_PATH: u64 = 1;
const WOP_ADD_TO_STORE: u64 = 7;
const WOP_ADD_TEXT_TO_STORE: u64 = 8;
const WOP_BUILD_PATHS: u64 = 9;
const WOP_SET_OPTIONS: u64 = 19;
const WOP_QUERY_PATH_INFO: u64 = 26;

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

/// Transport-generic Nix daemon worker client (supports local Unix socket AND `ssh-ng://` stdio).
pub struct NixDaemonClient {
    reader: BufReader<Box<dyn Read>>,
    writer: BufWriter<Box<dyn Write>>,
    child: Option<Child>,
    proto: u64,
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
        let mut cmd = Command::new("ssh");
        cmd.arg("-x").arg("-a").arg("-T");
        if let Some(p) = port {
            cmd.arg("-p").arg(p.to_string());
        }
        cmd.arg(target);
        if let Some(rs) = remote_store {
            cmd.arg(format!("NIX_REMOTE={rs} nix-daemon --stdio"));
        } else {
            cmd.arg("nix-daemon --stdio");
        }
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());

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
        Self::from_streams(Box::new(stdout), Box::new(stdin), Some(child))
    }

    /// Construct a client over arbitrary `Read`/`Write` streams and perform the Nix 1.35 handshake.
    pub fn from_streams(
        reader: Box<dyn Read>,
        writer: Box<dyn Write>,
        child: Option<Child>,
    ) -> Result<Self, String> {
        let mut client = Self {
            reader: BufReader::new(reader),
            writer: BufWriter::new(writer),
            child,
            proto: TARGET_PROTOCOL,
            daemon_nix_version: String::new(),
        };
        client.handshake()?;
        Ok(client)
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
            let _trust = self.r_u64()?;
        }
        self.process_stderr(false)?;
        Ok(())
    }

    /// Forward relevant `nix.conf` build options to the daemon via `wopSetOptions (19)`.
    fn apply_config_options(&mut self, cfg: &JixConfig) -> Result<(), String> {
        let mut overrides: Vec<(String, String)> = Vec::new();
        if !cfg.extra_substituters.is_empty() {
            overrides.push((
                "extra-substituters".to_owned(),
                cfg.extra_substituters.join(" "),
            ));
        }
        if let Some(ref builders) = cfg.builders {
            overrides.push(("builders".to_owned(), builders.clone()));
        }
        if overrides.is_empty() && cfg.max_jobs.is_none() && cfg.cores.is_none() {
            return Ok(());
        }

        let default_jobs = std::thread::available_parallelism()
            .map(|n| n.get() as u64)
            .unwrap_or(1);

        // wopSetOptions (19) wire format (protocol >= 1.12)
        self.w_u64(WOP_SET_OPTIONS)?;
        self.w_u64(0)?; // keepFailed
        self.w_u64(0)?; // keepGoing
        self.w_u64(0)?; // tryFallback
        self.w_u64(1)?; // verbosity (lvlError/lvlInfo)
        self.w_u64(cfg.max_jobs.unwrap_or(default_jobs))?; // maxBuildJobs (never 0 unless explicitly requested)
        self.w_u64(0)?; // maxSilentTime
        self.w_u64(1)?; // useBuildHook (obsolete)
        self.w_u64(0)?; // verboseBuild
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

    /// Query the lowercase hex SHA-256 NAR hash of an existing store path via `wopQueryPathInfo (26)`.
    pub fn query_path_nar_hash_hex(&mut self, store_path: &str) -> Result<Option<String>, String> {
        self.w_u64(WOP_QUERY_PATH_INFO)?;
        self.w_str(store_path)?;
        self.flush()?;
        self.process_stderr(false)?;
        let valid = self.r_u64()?;
        if valid == 0 {
            return Ok(None);
        }
        let _deriver = self.r_string()?;
        let nar_hash = self.r_string()?;
        let n_refs = self.r_u64()?;
        for _ in 0..n_refs {
            let _ = self.r_string()?;
        }
        let _reg_time = self.r_u64()?;
        let _nar_size = self.r_u64()?;
        if self.proto >= 0x0110 {
            let _ultimate = self.r_u64()?;
            let n_sigs = self.r_u64()?;
            for _ in 0..n_sigs {
                let _ = self.r_string()?;
            }
            let _ca = self.r_string()?;
        }
        // `nar_hash` is lowercase 64-char hex SHA-256 (or `sha256:...` on newer formats)
        let hex = nar_hash.strip_prefix("sha256:").unwrap_or(&nar_hash);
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

    /// Upload a local file/directory (optionally filtered) as a canonical NAR stream via
    /// `wopAddToStore (7)` (`fixed:r:sha256`, framed source).
    pub fn add_path_to_store(
        &mut self,
        name: &str,
        fs_path: &Path,
        allowed: Option<&BTreeSet<PathBuf>>,
    ) -> Result<String, String> {
        // Stream NAR into framed chunks directly to the daemon socket (zero temp files!).
        let mut nar_buf = Vec::with_capacity(4096);
        write_nar_filtered(&mut nar_buf, fs_path, allowed)
            .map_err(|e| format!("failed to serialize NAR for '{}': {e}", fs_path.display()))?;

        self.w_u64(WOP_ADD_TO_STORE)?;
        self.w_str(name)?;
        self.w_str("fixed:r:sha256")?;
        self.w_strings(&[])?; // refs
        self.w_u64(0)?; // repair = false

        // Framed source: chunks of (u64 len, raw bytes without padding), terminated by 0u64.
        for chunk in nar_buf.chunks(65_536) {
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
        self.w_u64(WOP_BUILD_PATHS)?;
        self.w_strings(derived_paths)?;
        self.w_u64(0)?; // bmNormal
        self.flush()?;
        self.process_stderr(verbose)?;
        let _res = self.r_u64()?;
        Ok(())
    }

    fn process_stderr(&mut self, print_logs: bool) -> Result<(), String> {
        // Track active nix-daemon build/substitute activities for `nom`-style live progress!
        let mut activities: std::collections::HashMap<u64, (u64, String, std::time::Instant)> =
            std::collections::HashMap::new();
        let mut built_count: usize = 0;
        let mut sub_count: usize = 0;

        loop {
            let msg = self.r_u64()?;
            match msg {
                STDERR_LAST => {
                    if print_logs && (built_count > 0 || sub_count > 0) {
                        eprintln!(
                            "jix build: ✓ finished ({built_count} built, {sub_count} downloaded)"
                        );
                    }
                    return Ok(());
                }
                STDERR_NEXT => {
                    let line = self.r_string()?;
                    if print_logs && !line.is_empty() {
                        eprint!("{line}");
                        if !line.ends_with('\n') {
                            eprintln!();
                        }
                    }
                }
                STDERR_START_ACTIVITY => {
                    let act = self.r_u64()?;
                    let _lvl = self.r_u64()?;
                    let typ = self.r_u64()?;
                    let text = self.r_string()?;
                    let fields = self.read_fields()?;
                    let _parent = self.r_u64()?;
                    if print_logs {
                        // Nix activity types: 100=CopyPath, 101=FileTransfer, 104=Substitute, 105=Build
                        let label = if !text.is_empty() {
                            text.clone()
                        } else if let Some(first) = fields.first() {
                            first.clone()
                        } else {
                            String::new()
                        };
                        match typ {
                            105 => {
                                let short = shorten_drv_label(&label);
                                activities
                                    .insert(act, (typ, short.clone(), std::time::Instant::now()));
                                eprintln!("  ⚙ building {short}...");
                            }
                            104 | 100 => {
                                let short = shorten_drv_label(&label);
                                activities
                                    .insert(act, (typ, short.clone(), std::time::Instant::now()));
                                eprintln!("  ↓ fetching {short}...");
                            }
                            _ => {
                                if !text.is_empty() {
                                    eprintln!("  • {text}");
                                }
                            }
                        }
                    }
                }
                STDERR_STOP_ACTIVITY => {
                    let act = self.r_u64()?;
                    if print_logs && let Some((typ, label, started)) = activities.remove(&act) {
                        let secs = started.elapsed().as_secs_f64();
                        match typ {
                            105 => {
                                built_count += 1;
                                eprintln!("  ✓ built {label} ({secs:.2}s)");
                            }
                            104 | 100 => {
                                sub_count += 1;
                                eprintln!("  ✓ fetched {label} ({secs:.2}s)");
                            }
                            _ => {}
                        }
                    }
                }
                STDERR_RESULT => {
                    let act = self.r_u64()?;
                    let typ = self.r_u64()?;
                    let fields = self.read_fields()?;
                    if print_logs {
                        // Nix result types: 101=BuildLogLine, 106=SetPhase
                        if typ == 106
                            && let Some(phase) = fields.first()
                            && let Some((_, label, _)) = activities.get(&act)
                        {
                            eprintln!("    ↳ {label}: {phase}");
                        } else if typ == 101
                            && let Some(log_line) = fields.first()
                            && !log_line.is_empty()
                        {
                            eprintln!("    │ {log_line}");
                        }
                    }
                }
                STDERR_WRITE => {
                    let _bytes = self.r_bytes()?;
                }
                STDERR_READ => {
                    let _n = self.r_u64()?;
                }
                STDERR_ERROR => {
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
                        return Err(format!("nix-daemon error: {err_msg}"));
                    } else {
                        let err_msg = self.r_string()?;
                        let _status = self.r_u64()?;
                        return Err(format!("nix-daemon error: {err_msg}"));
                    }
                }
                other => {
                    return Err(format!("unexpected nix-daemon stderr opcode: {other:#x}"));
                }
            }
        }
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
}

fn shorten_drv_label(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_start_matches("building ")
        .trim_start_matches("copying path ")
        .trim_start_matches("substituting ")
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
    let mut client = NixDaemonClient::connect_configured(store_override, &vm.config)?;

    // Fast path: if the target output path is already valid in `/nix/store`, skip uploading & building!
    if !expected_out_path.is_empty() && client.is_valid_path(expected_out_path)? {
        return Ok(BuildOutcome {
            drv_path: drv_path.to_owned(),
            output_path: expected_out_path.to_owned(),
            was_already_valid: true,
            drvs_uploaded: 0,
            srcs_uploaded: 0,
        });
    }

    let mut visited: HashSet<String> = HashSet::new();
    let mut drvs_uploaded: usize = 0;
    let mut srcs_uploaded: usize = 0;

    fn ensure_drv(
        vm: &Vm,
        client: &mut NixDaemonClient,
        drv_path: &str,
        visited: &mut HashSet<String>,
        drvs_uploaded: &mut usize,
        srcs_uploaded: &mut usize,
    ) -> Result<String, String> {
        if !visited.insert(drv_path.to_owned()) {
            return Ok(drv_path.to_owned());
        }
        if client.is_valid_path(drv_path)? {
            return Ok(drv_path.to_owned());
        }
        let Some(pending) = vm.pending_drvs.get(drv_path) else {
            return Err(format!(
                "derivation '{drv_path}' is not in /nix/store and was not recorded by evaluator"
            ));
        };

        // Upload any missing referenced `builtins.toFile` or local NAR `inputSrcs` first!
        for r in &pending.refs {
            if let Some(tf) = vm.pending_text_files.get(r) {
                if !client.is_valid_path(&tf.store_path)? {
                    let _ = client.add_text_to_store(&tf.name, &tf.content, &tf.refs)?;
                    *srcs_uploaded += 1;
                }
            } else if let Some(sp) = vm.pending_store_paths.get(r)
                && !client.is_valid_path(r)?
            {
                let _ =
                    client.add_path_to_store(&sp.name, &sp.fs_path, sp.allowed_files.as_ref())?;
                *srcs_uploaded += 1;
            }
        }

        // Recursively upload any missing child derivations first (post-order topological upload).
        for child in &pending.input_drvs {
            ensure_drv(vm, client, child, visited, drvs_uploaded, srcs_uploaded)?;
        }

        let actual = client.add_text_to_store(&pending.suffix, &pending.aterm, &pending.refs)?;
        *drvs_uploaded += 1;
        Ok(actual)
    }

    let actual_drv = ensure_drv(
        vm,
        &mut client,
        drv_path,
        &mut visited,
        &mut drvs_uploaded,
        &mut srcs_uploaded,
    )?;
    let derived = format!("{actual_drv}!{output}");
    client.build_paths(&[derived], verbose)?;

    Ok(BuildOutcome {
        drv_path: actual_drv,
        output_path: expected_out_path.to_owned(),
        was_already_valid: false,
        drvs_uploaded,
        srcs_uploaded,
    })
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
}
