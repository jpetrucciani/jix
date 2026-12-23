#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use redb::backends::FileBackend;
use redb::{
    Database, DatabaseError, ReadOnlyTable, ReadTransaction, ReadableTable, StorageBackend,
    TableDefinition,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

const BYTECODE_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("bytecode_l15_v1");
const READDIR_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("readdir_l15_v1");
const ROOT_LAST_USED_TABLE: TableDefinition<&str, u64> = TableDefinition::new("root_lru_l15_v1");
const L15_BUNDLE_MAGIC: &[u8; 8] = b"JIXL15\x00\x01";

/// Default upper size bound for persistent `eval.redb` before automatic dead-root,
/// stale-codec, and store-root LRU eviction triggers (512 MiB).
pub const DEFAULT_L15_MAX_BYTES: u64 = 512 * 1024 * 1024;

fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Collapse any path inside an immutable content-addressed Nix store object
/// (`/nix/store/<32-char-nix32>-<name>/...`) to its top-level store root
/// (`/nix/store/<32-char-nix32>-<name>`).
///
/// Nix store objects are atomically immutable: if the store root exists on disk,
/// every file and directory inside it is unchanged; if garbage-collected, the root
/// is gone. Collapsing subpaths avoids SHA-256 hashing thousands of immutable files
/// on cache miss and reduces L2 cache validation from thousands of `stat()` calls
/// down to ~5-20 store-root checks.
pub fn immutable_store_root(path: &Path) -> Option<String> {
    let s = path.to_str()?;
    let rest = s.strip_prefix("/nix/store/")?;
    let root_name = rest.split('/').next()?;
    if root_name.len() > 33 && root_name.as_bytes()[32] == b'-' {
        Some(format!("/nix/store/{root_name}"))
    } else {
        None
    }
}

/// Directory entry kind byte for compact L1.5 `readDir` serialization.
pub const DIR_KIND_DIRECTORY: u8 = 1;
pub const DIR_KIND_REGULAR: u8 = 2;
pub const DIR_KIND_SYMLINK: u8 = 3;
pub const DIR_KIND_UNKNOWN: u8 = 4;

#[derive(Debug, Error)]
pub enum CacheError {
    #[error("cache database error: {0}")]
    Db(String),
    #[error("cache serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("cache io error: {0}")]
    Io(#[from] io::Error),
}

/// SHA-256 hex digest of arbitrary bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// VFS file-read tracer implementing the formally verified `HashAtRead = TRUE`
/// protocol (`tla/EvalCache.tla`).
///
/// Every file read hashes the **exact bytes returned to the evaluator** rather
/// than re-hashing disk at commit time, guaranteeing `NoStaleCacheHit` even
/// under concurrent external file edits.
#[derive(Clone, Debug, Default)]
pub struct TracedVfs {
    pub file_hashes: BTreeMap<String, String>,
    pub dir_hashes: BTreeMap<String, String>,
    pub exists_checks: BTreeMap<String, bool>,
}

impl TracedVfs {
    pub fn new() -> Self {
        Self::default()
    }

    /// Read a UTF-8 file from disk and record the SHA-256 of the exact bytes read
    /// (or collapse immutable `/nix/store/<hash>-<name>/...` paths to their store root).
    pub fn read_to_string(&mut self, path: &Path) -> io::Result<String> {
        let bytes = std::fs::read(path)?;
        if let Some(root) = immutable_store_root(path) {
            self.file_hashes
                .entry(root)
                .or_insert_with(|| "immutable-store".to_owned());
        } else {
            let hash = sha256_hex(&bytes);
            let key = path.to_string_lossy().into_owned();
            self.file_hashes.entry(key).or_insert(hash);
        }
        String::from_utf8(bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))
    }

    /// Read raw bytes from disk and record the SHA-256 of the exact bytes read
    /// (or collapse immutable `/nix/store/<hash>-<name>/...` paths to their store root).
    pub fn read_bytes(&mut self, path: &Path) -> io::Result<Vec<u8>> {
        let bytes = std::fs::read(path)?;
        if let Some(root) = immutable_store_root(path) {
            self.file_hashes
                .entry(root)
                .or_insert_with(|| "immutable-store".to_owned());
        } else {
            let hash = sha256_hex(&bytes);
            let key = path.to_string_lossy().into_owned();
            self.file_hashes.entry(key).or_insert(hash);
        }
        Ok(bytes)
    }

    /// Record a `pathExists` check.
    pub fn path_exists(&mut self, path: &Path) -> bool {
        let exists = path.exists();
        if exists && let Some(root) = immutable_store_root(path) {
            self.exists_checks.entry(root).or_insert(true);
        } else {
            let key = path.to_string_lossy().into_owned();
            self.exists_checks.entry(key).or_insert(exists);
        }
        exists
    }

    /// Read a directory listing and record a deterministic hash of its sorted entries
    /// (or collapse immutable `/nix/store/<hash>-<name>/...` paths to their store root).
    pub fn read_dir_entries(&mut self, path: &Path) -> io::Result<Vec<(String, String)>> {
        let rd = std::fs::read_dir(path)?;
        let mut entries = Vec::new();
        for entry in rd {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let ft = entry.file_type()?;
            let kind = if ft.is_dir() {
                "directory"
            } else if ft.is_symlink() {
                "symlink"
            } else if ft.is_file() {
                "regular"
            } else {
                "unknown"
            };
            entries.push((name, kind.to_owned()));
        }
        entries.sort_unstable();
        if let Some(root) = immutable_store_root(path) {
            self.dir_hashes
                .entry(root)
                .or_insert_with(|| "immutable-store".to_owned());
        } else {
            let mut hasher = Sha256::new();
            for (n, k) in &entries {
                hasher.update(n.as_bytes());
                hasher.update(b":");
                hasher.update(k.as_bytes());
                hasher.update(b"\n");
            }
            let digest = hasher.finalize();
            let mut hex = String::with_capacity(64);
            for b in digest {
                use std::fmt::Write;
                let _ = write!(hex, "{b:02x}");
            }
            let key = path.to_string_lossy().into_owned();
            self.dir_hashes.entry(key).or_insert(hex);
        }
        Ok(entries)
    }

    /// Record an immutable `/nix/store/` file dependency satisfied from L1.5 bytecode cache.
    pub fn record_immutable_store_file(&mut self, path: &Path) {
        let key = immutable_store_root(path).unwrap_or_else(|| path.to_string_lossy().into_owned());
        self.file_hashes
            .entry(key)
            .or_insert_with(|| "immutable-store".to_owned());
    }

    /// Record an immutable `/nix/store/` directory dependency satisfied from L1.5 `readDir` cache.
    pub fn record_immutable_store_dir(&mut self, path: &Path) {
        let key = immutable_store_root(path).unwrap_or_else(|| path.to_string_lossy().into_owned());
        self.dir_hashes
            .entry(key)
            .or_insert_with(|| "immutable-store".to_owned());
    }

    /// Record an existence check inside an immutable `/nix/store/` root (real or virtually mounted).
    pub fn record_immutable_store_exists(&mut self, path: &Path, exists: bool) {
        if exists && let Some(root) = immutable_store_root(path) {
            self.exists_checks.entry(root).or_insert(true);
        } else {
            let key = path.to_string_lossy().into_owned();
            self.exists_checks.entry(key).or_insert(exists);
        }
    }

    /// Build a `CacheEntry` from this VFS trace and the evaluated output string.
    pub fn into_entry(self, output: String) -> CacheEntry {
        CacheEntry {
            output,
            file_deps: self.file_hashes.into_iter().collect(),
            dir_deps: self.dir_hashes.into_iter().collect(),
            exists_deps: self.exists_checks.into_iter().collect(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CacheEntry {
    pub output: String,
    pub file_deps: Vec<(String, String)>,
    pub dir_deps: Vec<(String, String)>,
    pub exists_deps: Vec<(String, bool)>,
}

/// Zero-`fsync` wrapper around `redb::backends::FileBackend` for the regenerable L1.5
/// bytecode/`readDir` cache. Preserves `FileBackend`'s exclusive file locking and lock-free
/// `pread`/`pwrite` I/O while skipping `fdatasync`/`F_FULLFSYNC` stalls (30–300 ms on
/// cold-to-warm commits) since L1.5 entries can always be deterministically recompiled.
#[derive(Debug)]
struct NoSyncFileBackend(FileBackend);

impl StorageBackend for NoSyncFileBackend {
    fn len(&self) -> io::Result<u64> {
        self.0.len()
    }

    fn read(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        self.0.read(offset, len)
    }

    fn set_len(&self, len: u64) -> io::Result<()> {
        self.0.set_len(len)
    }

    fn sync_data(&self, _eventual: bool) -> io::Result<()> {
        Ok(())
    }

    fn write(&self, offset: u64, data: &[u8]) -> io::Result<()> {
        self.0.write(offset, data)
    }
}

fn open_nosync_db(path: &Path) -> Result<Database, String> {
    let open_once = || -> Result<Database, DatabaseError> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;
        let backend = NoSyncFileBackend(FileBackend::new(file)?);
        Database::builder().create_with_backend(backend)
    };
    match open_once() {
        Ok(db) => Ok(db),
        Err(DatabaseError::DatabaseAlreadyOpen) => Err("database already open".to_owned()),
        Err(_) => {
            // Regenerable bytecode cache: if power loss ever leaves `eval.redb` corrupt,
            // wipe and recreate cleanly rather than failing evaluation.
            let _ = std::fs::remove_file(path);
            open_once().map_err(|e| e.to_string())
        }
    }
}

struct SharedL15Db {
    db_path: PathBuf,
    db: OnceLock<Result<Database, String>>,
}

impl SharedL15Db {
    fn get_or_open(&self) -> Result<&Database, CacheError> {
        let res = self.db.get_or_init(|| open_nosync_db(&self.db_path));
        res.as_ref().map_err(|e| CacheError::Db(e.clone()))
    }
}

/// Persistent L2 evaluation cache (lock-free atomic files under `<cache_dir>/l2/`) +
/// lazily opened `redb` L1.5 immutable `/nix/store/` bytecode & `readDir` cache (`SPEC.md` Section 4).
///
/// Keeping L2 hits out of `redb` guarantees that read-only L2 cache hits perform ZERO
/// exclusive file locks, ZERO disk writes, and ZERO `fsync`s (immune to `redb` dirty-close
/// recovery or concurrent `jix` invocations).
pub struct EvalCache {
    db_path: PathBuf,
    l2_dir: PathBuf,
    flake_sources_dir: PathBuf,
    shared_db: Arc<SharedL15Db>,
}

impl EvalCache {
    pub fn open(path: &Path) -> Result<Self, CacheError> {
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;
        Ok(Self {
            db_path: path.to_path_buf(),
            l2_dir: parent.join("l2"),
            flake_sources_dir: parent.join("flake-sources"),
            shared_db: Arc::new(SharedL15Db {
                db_path: path.to_path_buf(),
                db: OnceLock::new(),
            }),
        })
    }

    fn l15_db(&self) -> Result<&Database, CacheError> {
        self.shared_db.get_or_open()
    }

    fn l2_entry_path(&self, key: &str) -> PathBuf {
        self.l2_dir.join(format!("{key}.json"))
    }

    pub fn default_cache_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("JIX_CACHE_DIR")
            && !dir.trim().is_empty()
        {
            return PathBuf::from(dir.trim());
        }
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
            && !xdg.trim().is_empty()
        {
            return PathBuf::from(xdg.trim()).join("jix");
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.trim().is_empty()
        {
            return PathBuf::from(home.trim()).join(".cache/jix");
        }
        PathBuf::from("/tmp/jix-cache")
    }

    pub fn default_path() -> PathBuf {
        Self::default_cache_dir().join("eval.redb")
    }

    pub fn default_flake_sources_dir() -> PathBuf {
        Self::default_cache_dir().join("flake-sources")
    }

    fn path_exists_with_virtual_store(&self, path_str: &str) -> bool {
        if Path::new(path_str).exists() {
            return true;
        }
        if let Some(rest) = path_str.strip_prefix("/nix/store/") {
            return self.flake_sources_dir.join(rest).exists();
        }
        false
    }

    /// Compute a deterministic lookup key for an evaluation request (version-scoped so upgrading
    /// `jix` automatically invalidates stale L2 entries from older evaluator versions).
    pub fn make_key(expr_or_path: &str, strict: bool, json: bool, raw: bool) -> String {
        let ver = env!("CARGO_PKG_VERSION");
        let payload = format!("v2|{ver}|strict={strict}|json={json}|raw={raw}|{expr_or_path}");
        sha256_hex(payload.as_bytes())
    }

    /// Look up a cached evaluation output and validate every tracked VFS dependency.
    ///
    /// Lock-free & read-only: reads `<cache_dir>/l2/<key>.json` without touching `eval.redb`.
    /// Immutable `/nix/store/<hash>-<name>` store roots are verified via existence check;
    /// mutable workspace files outside `/nix/store/` are re-hashed with SHA-256 to guarantee
    /// `NoStaleCacheHit`.
    pub fn lookup(&self, key: &str) -> Result<Option<String>, CacheError> {
        let path = self.l2_entry_path(key);
        let raw = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(CacheError::Io(e)),
        };
        let Ok(entry) = serde_json::from_str::<CacheEntry>(&raw) else {
            return Ok(None);
        };

        // Validate every recorded file dependency
        for (path_str, expected_hash) in &entry.file_deps {
            let p = Path::new(path_str);
            if path_str.starts_with("/nix/store/") {
                if !self.path_exists_with_virtual_store(path_str) {
                    return Ok(None);
                }
            } else {
                let Ok(bytes) = std::fs::read(p) else {
                    return Ok(None);
                };
                if &sha256_hex(&bytes) != expected_hash {
                    return Ok(None);
                }
            }
        }

        // Validate directory dependencies
        for (dir_str, expected_hash) in &entry.dir_deps {
            let p = Path::new(dir_str);
            if dir_str.starts_with("/nix/store/") {
                if !self.path_exists_with_virtual_store(dir_str) {
                    return Ok(None);
                }
            } else {
                let mut vfs = TracedVfs::new();
                if vfs.read_dir_entries(p).is_err() {
                    return Ok(None);
                }
                if vfs.dir_hashes.get(dir_str) != Some(expected_hash) {
                    return Ok(None);
                }
            }
        }

        // Validate existence checks
        for (path_str, expected_exists) in &entry.exists_deps {
            if self.path_exists_with_virtual_store(path_str) != *expected_exists {
                return Ok(None);
            }
        }

        Ok(Some(entry.output))
    }

    /// Atomically commit a completed L2 evaluation entry (write temp file + rename).
    pub fn commit(&self, key: &str, entry: &CacheEntry) -> Result<(), CacheError> {
        std::fs::create_dir_all(&self.l2_dir)?;
        let json = serde_json::to_string(entry)?;
        let tmp = self
            .l2_dir
            .join(format!(".{key}.{}.tmp", std::process::id()));
        let dst = self.l2_entry_path(key);
        std::fs::write(&tmp, json.as_bytes())?;
        if let Err(e) = std::fs::rename(&tmp, &dst) {
            let _ = std::fs::remove_file(&tmp);
            return Err(CacheError::Io(e));
        }
        Ok(())
    }

    /// Open a lazily initialized shared read view for fast L1.5 bytecode + `readDir` lookups.
    /// Does not open or create `eval.redb` until the first `/nix/store/` query occurs.
    pub fn open_l15_reader(&self) -> Option<L15Reader> {
        Some(L15Reader::new_lazy(Arc::clone(&self.shared_db)))
    }

    /// Batch-commit newly compiled immutable `/nix/store/` bytecode blobs and `readDir`
    /// listings in ONE `redb` write transaction with `quick_repair(true)` so `Database::drop`
    /// does not need a second write transaction / `fsync`!
    pub fn commit_l15_batch(
        &self,
        bytecodes: &[(String, Vec<u8>)],
        readdirs: &[(String, Vec<(String, u8)>)],
    ) -> Result<(), CacheError> {
        if bytecodes.is_empty() && readdirs.is_empty() {
            return Ok(());
        }
        let db = self.l15_db()?;
        let mut write_txn = db
            .begin_write()
            .map_err(|e| CacheError::Db(e.to_string()))?;
        write_txn.set_quick_repair(true);
        let mut touched_roots: BTreeSet<String> = BTreeSet::new();
        if !bytecodes.is_empty() {
            let mut table = write_txn
                .open_table(BYTECODE_TABLE)
                .map_err(|e| CacheError::Db(e.to_string()))?;
            for (k, blob) in bytecodes {
                table
                    .insert(k.as_str(), blob.as_slice())
                    .map_err(|e| CacheError::Db(e.to_string()))?;
                if let Some(root) = immutable_store_root(Path::new(k)) {
                    touched_roots.insert(root);
                }
            }
        }
        if !readdirs.is_empty() {
            let mut table = write_txn
                .open_table(READDIR_TABLE)
                .map_err(|e| CacheError::Db(e.to_string()))?;
            let mut buf = Vec::with_capacity(512);
            for (k, entries) in readdirs {
                encode_readdir_entries(entries, &mut buf);
                table
                    .insert(k.as_str(), buf.as_slice())
                    .map_err(|e| CacheError::Db(e.to_string()))?;
                if let Some(root) = immutable_store_root(Path::new(k)) {
                    touched_roots.insert(root);
                }
            }
        }
        if !touched_roots.is_empty() {
            let now = now_unix_secs();
            let mut lru_table = write_txn
                .open_table(ROOT_LAST_USED_TABLE)
                .map_err(|e| CacheError::Db(e.to_string()))?;
            for root in &touched_roots {
                lru_table
                    .insert(root.as_str(), now)
                    .map_err(|e| CacheError::Db(e.to_string()))?;
            }
        }
        write_txn
            .commit()
            .map_err(|e| CacheError::Db(e.to_string()))?;
        Ok(())
    }

    /// Opportunistically enforce `max_bytes` on `eval.redb` after an L1.5 batch commit:
    /// checks file size in O(1) (~2 µs) and only runs dead-root / stale-codec / store-root
    /// LRU pruning when the DB exceeds `max_bytes`.
    pub fn maybe_auto_gc_l15(
        &self,
        current_codec_version: u32,
        max_bytes: u64,
        protect_roots: &BTreeSet<String>,
    ) -> Result<Option<CacheGcStats>, CacheError> {
        if max_bytes == 0 {
            return Ok(None);
        }
        let db_len = std::fs::metadata(&self.db_path)
            .map(|m| m.len())
            .unwrap_or(0);
        if db_len <= max_bytes {
            return Ok(None);
        }
        let stats = self.gc_l15_and_l2_with_policy(
            false,
            Some(current_codec_version),
            Some(max_bytes),
            protect_roots,
        )?;
        Ok(Some(stats))
    }

    /// Inspect L1.5 + L2 + `flake-sources` cache statistics without mutating `eval.redb`.
    pub fn l15_stats(&self, codec_version: u32) -> Result<L15CacheStats, CacheError> {
        let mut bc_entries = 0usize;
        let mut rd_entries = 0usize;
        let mut bc_bytes = 0u64;
        let mut rd_bytes = 0u64;
        let mut store_roots = BTreeSet::new();

        if self.db_path.exists() {
            let db = self.l15_db()?;
            let txn = db.begin_read().map_err(|e| CacheError::Db(e.to_string()))?;
            if let Ok(table) = txn.open_table(BYTECODE_TABLE) {
                for item in table.iter().map_err(|e| CacheError::Db(e.to_string()))? {
                    let (k, v) = item.map_err(|e| CacheError::Db(e.to_string()))?;
                    bc_entries += 1;
                    bc_bytes += v.value().len() as u64;
                    if let Some(root) = immutable_store_root(Path::new(k.value())) {
                        store_roots.insert(root);
                    }
                }
            }
            if let Ok(table) = txn.open_table(READDIR_TABLE) {
                for item in table.iter().map_err(|e| CacheError::Db(e.to_string()))? {
                    let (k, v) = item.map_err(|e| CacheError::Db(e.to_string()))?;
                    rd_entries += 1;
                    rd_bytes += v.value().len() as u64;
                    if let Some(root) = immutable_store_root(Path::new(k.value())) {
                        store_roots.insert(root);
                    }
                }
            }
        }

        let db_size_bytes = std::fs::metadata(&self.db_path)
            .map(|m| m.len())
            .unwrap_or(0);
        let l2_entries = std::fs::read_dir(&self.l2_dir)
            .map(|rd| {
                rd.filter_map(Result::ok)
                    .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("json"))
                    .count()
            })
            .unwrap_or(0);
        let flake_sources = std::fs::read_dir(&self.flake_sources_dir)
            .map(|rd| {
                rd.filter_map(Result::ok)
                    .filter(|e| !e.file_name().to_str().is_some_and(|n| n.starts_with('.')))
                    .count()
            })
            .unwrap_or(0);

        Ok(L15CacheStats {
            cache_dir: self
                .db_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .display()
                .to_string(),
            db_path: self.db_path.display().to_string(),
            db_size_bytes,
            codec_version,
            bytecode_entries: bc_entries,
            bytecode_bytes: bc_bytes,
            readdir_entries: rd_entries,
            readdir_bytes: rd_bytes,
            store_roots: store_roots.into_iter().collect(),
            l2_entries,
            flake_sources,
        })
    }

    /// Export immutable `/nix/store/` L1.5 bytecode & `readDir` entries into a portable,
    /// deterministic binary bundle (gzip-compressed automatically when `out_path` ends with `.gz`).
    ///
    /// Entries are keyed strictly by `/nix/store/<hash>-<name>/<rel>` + `codec_version`, so
    /// exported bundles can be shared across CI runners, repos, and patch releases of `jix`.
    pub fn export_l15_bundle(
        &self,
        out_path: &Path,
        codec_version: u32,
        filter_substr: Option<&str>,
    ) -> Result<L15BundleStats, CacheError> {
        let mut bc_items: Vec<(String, Vec<u8>)> = Vec::new();
        let mut rd_items: Vec<(String, Vec<u8>)> = Vec::new();

        if self.db_path.exists() {
            let db = self.l15_db()?;
            let txn = db.begin_read().map_err(|e| CacheError::Db(e.to_string()))?;
            if let Ok(table) = txn.open_table(BYTECODE_TABLE) {
                for item in table.iter().map_err(|e| CacheError::Db(e.to_string()))? {
                    let (k, v) = item.map_err(|e| CacheError::Db(e.to_string()))?;
                    let ks = k.value();
                    if !ks.starts_with("/nix/store/") {
                        continue;
                    }
                    if let Some(f) = filter_substr
                        && !ks.contains(f)
                    {
                        continue;
                    }
                    bc_items.push((ks.to_owned(), v.value().to_vec()));
                }
            }
            if let Ok(table) = txn.open_table(READDIR_TABLE) {
                for item in table.iter().map_err(|e| CacheError::Db(e.to_string()))? {
                    let (k, v) = item.map_err(|e| CacheError::Db(e.to_string()))?;
                    let ks = k.value();
                    if !ks.starts_with("/nix/store/") {
                        continue;
                    }
                    if let Some(f) = filter_substr
                        && !ks.contains(f)
                    {
                        continue;
                    }
                    rd_items.push((ks.to_owned(), v.value().to_vec()));
                }
            }
        }

        let mut raw = Vec::with_capacity(64 * 1024);
        raw.extend_from_slice(L15_BUNDLE_MAGIC);
        raw.extend_from_slice(&codec_version.to_le_bytes());
        raw.extend_from_slice(&(bc_items.len() as u32).to_le_bytes());
        raw.extend_from_slice(&(rd_items.len() as u32).to_le_bytes());
        for (k, v) in &bc_items {
            write_bundle_kv(&mut raw, k.as_bytes(), v);
        }
        for (k, v) in &rd_items {
            write_bundle_kv(&mut raw, k.as_bytes(), v);
        }

        let use_gzip = out_path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n.ends_with(".gz"));
        let final_bytes = if use_gzip {
            let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
            enc.write_all(&raw)?;
            enc.finish()?
        } else {
            raw
        };

        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = out_path.with_extension(format!("tmp.{}", std::process::id()));
        std::fs::write(&tmp, &final_bytes)?;
        if let Err(e) = std::fs::rename(&tmp, out_path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(CacheError::Io(e));
        }

        Ok(L15BundleStats {
            path: out_path.display().to_string(),
            codec_version,
            bytecode_entries: bc_items.len(),
            readdir_entries: rd_items.len(),
            bytes_written: final_bytes.len() as u64,
            compressed_gzip: use_gzip,
        })
    }

    /// Import a portable L1.5 bundle (raw, `.gz`, or `.zst`) into `eval.redb` in a single atomic
    /// write transaction. Safely skips bundles with a different `codec_version`.
    pub fn import_l15_bundle_bytes(
        &self,
        raw_input: &[u8],
        expected_codec_version: u32,
    ) -> Result<L15ImportStats, CacheError> {
        let decompressed: Vec<u8> = if raw_input.len() >= 2 && raw_input[..2] == [0x1F, 0x8B] {
            let mut dec = flate2::read::MultiGzDecoder::new(raw_input);
            let mut buf = Vec::new();
            dec.read_to_end(&mut buf)?;
            buf
        } else if raw_input.len() >= 4 && raw_input[..4] == [0x28, 0xB5, 0x2F, 0xFD] {
            let mut dec = ruzstd::StreamingDecoder::new(raw_input)
                .map_err(|e| CacheError::Db(format!("zstd decode error: {e}")))?;
            let mut buf = Vec::new();
            dec.read_to_end(&mut buf)?;
            buf
        } else {
            raw_input.to_vec()
        };

        if decompressed.len() < 20 || &decompressed[..8] != L15_BUNDLE_MAGIC {
            return Err(CacheError::Db(
                "invalid L1.5 cache bundle (bad magic header)".to_owned(),
            ));
        }
        let bundle_codec = u32::from_le_bytes(decompressed[8..12].try_into().unwrap());
        let bc_count = u32::from_le_bytes(decompressed[12..16].try_into().unwrap()) as usize;
        let rd_count = u32::from_le_bytes(decompressed[16..20].try_into().unwrap()) as usize;

        if bundle_codec != expected_codec_version {
            return Ok(L15ImportStats {
                bundle_codec_version: bundle_codec,
                expected_codec_version,
                bytecode_imported: 0,
                readdir_imported: 0,
                skipped_version_mismatch: true,
            });
        }

        let mut pos = 20usize;
        let mut bc_items = Vec::with_capacity(bc_count);
        for _ in 0..bc_count {
            let (k, v) = read_bundle_kv(&decompressed, &mut pos)?;
            if k.starts_with("/nix/store/") {
                bc_items.push((k, v));
            }
        }
        let mut rd_items = Vec::with_capacity(rd_count);
        for _ in 0..rd_count {
            let (k, v) = read_bundle_kv(&decompressed, &mut pos)?;
            if k.starts_with("/nix/store/") {
                rd_items.push((k, v));
            }
        }

        if !bc_items.is_empty() || !rd_items.is_empty() {
            let db = self.l15_db()?;
            let mut write_txn = db
                .begin_write()
                .map_err(|e| CacheError::Db(e.to_string()))?;
            write_txn.set_quick_repair(true);
            if !bc_items.is_empty() {
                let mut table = write_txn
                    .open_table(BYTECODE_TABLE)
                    .map_err(|e| CacheError::Db(e.to_string()))?;
                for (k, v) in &bc_items {
                    table
                        .insert(*k, *v)
                        .map_err(|e| CacheError::Db(e.to_string()))?;
                }
            }
            if !rd_items.is_empty() {
                let mut table = write_txn
                    .open_table(READDIR_TABLE)
                    .map_err(|e| CacheError::Db(e.to_string()))?;
                for (k, v) in &rd_items {
                    table
                        .insert(*k, *v)
                        .map_err(|e| CacheError::Db(e.to_string()))?;
                }
            }
            write_txn
                .commit()
                .map_err(|e| CacheError::Db(e.to_string()))?;
        }

        Ok(L15ImportStats {
            bundle_codec_version: bundle_codec,
            expected_codec_version,
            bytecode_imported: bc_items.len(),
            readdir_imported: rd_items.len(),
            skipped_version_mismatch: false,
        })
    }

    /// Marker path recording that a remote L1.5 read-through bundle was already bootstrapped.
    pub fn l15_bootstrap_marker(&self, url: &str, codec_version: u32) -> PathBuf {
        let key = sha256_hex(format!("l15-v{codec_version}|{url}").as_bytes());
        self.db_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!(".l15-bootstrap-{}.done", &key[..16]))
    }

    /// Exclusive lockfile path serializing concurrent `JIX_L15_CACHE_URL` bootstraps
    /// across processes (`tla/L15CacheBootstrap.tla`).
    pub fn l15_bootstrap_lock(&self, url: &str, codec_version: u32) -> PathBuf {
        let key = sha256_hex(format!("l15-v{codec_version}|{url}").as_bytes());
        self.db_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(format!(".l15-bootstrap-{}.lock", &key[..16]))
    }

    /// Prune L1.5 bytecode/`readDir` entries and L2 JSON files referencing `/nix/store/` roots
    /// that no longer exist on disk (or in `<cache_dir>/flake-sources/`).
    pub fn gc_l15_and_l2(&self, dry_run: bool) -> Result<CacheGcStats, CacheError> {
        self.gc_l15_and_l2_with_policy(dry_run, None, None, &BTreeSet::new())
    }

    /// Policy-driven GC for L1.5 + L2:
    /// 1. Removes entries referencing dead `/nix/store/` roots no longer on disk.
    /// 2. When `current_codec_version` is `Some(v)`, removes bytecode blobs encoded with an
    ///    older/mismatched IR codec version.
    /// 3. When `max_bytes` is `Some(limit)` and live L1.5 payload exceeds `limit` (or `eval.redb`
    ///    exceeds `limit` with evictable roots), LRU-evicts oldest store roots (by
    ///    `ROOT_LAST_USED_TABLE`, skipping `protect_roots`) down to 70% of `limit`.
    pub fn gc_l15_and_l2_with_policy(
        &self,
        dry_run: bool,
        current_codec_version: Option<u32>,
        max_bytes: Option<u64>,
        protect_roots: &BTreeSet<String>,
    ) -> Result<CacheGcStats, CacheError> {
        let db_size_before = std::fs::metadata(&self.db_path)
            .map(|m| m.len())
            .unwrap_or(0);
        let mut dead_roots = BTreeSet::new();
        let mut dead_bc_keys: Vec<String> = Vec::new();
        let mut dead_rd_keys: Vec<String> = Vec::new();
        let mut stale_codec_removed = 0usize;
        let mut lru_roots_evicted = 0usize;
        let mut evicted_roots: BTreeSet<String> = BTreeSet::new();
        let mut root_alive_cache: BTreeMap<String, bool> = BTreeMap::new();

        if self.db_path.exists() {
            let db = self.l15_db()?;
            let txn = db.begin_read().map_err(|e| CacheError::Db(e.to_string()))?;

            let mut root_lru: BTreeMap<String, u64> = BTreeMap::new();
            if let Ok(lru_tbl) = txn.open_table(ROOT_LAST_USED_TABLE) {
                for item in lru_tbl.iter().map_err(|e| CacheError::Db(e.to_string()))? {
                    let (k, v) = item.map_err(|e| CacheError::Db(e.to_string()))?;
                    root_lru.insert(k.value().to_owned(), v.value());
                }
            }

            // Per-live-root inventory for optional LRU eviction
            #[derive(Default)]
            struct RootBucket {
                bytes: u64,
                bc_keys: Vec<String>,
                rd_keys: Vec<String>,
            }
            let mut live_buckets: BTreeMap<String, RootBucket> = BTreeMap::new();
            let mut total_live_bytes = 0u64;

            if let Ok(table) = txn.open_table(BYTECODE_TABLE) {
                for item in table.iter().map_err(|e| CacheError::Db(e.to_string()))? {
                    let (k, v) = item.map_err(|e| CacheError::Db(e.to_string()))?;
                    let ks = k.value();
                    let blob = v.value();
                    let root_opt = immutable_store_root(Path::new(ks));
                    if let Some(ref root) = root_opt {
                        let alive = *root_alive_cache
                            .entry(root.clone())
                            .or_insert_with(|| self.path_exists_with_virtual_store(root));
                        if !alive {
                            dead_roots.insert(root.clone());
                            dead_bc_keys.push(ks.to_owned());
                            continue;
                        }
                    }
                    if let Some(cur_ver) = current_codec_version {
                        let blob_ver = if blob.len() >= 8 {
                            Some(u32::from_le_bytes([blob[4], blob[5], blob[6], blob[7]]))
                        } else {
                            None
                        };
                        if blob_ver != Some(cur_ver) {
                            stale_codec_removed += 1;
                            dead_bc_keys.push(ks.to_owned());
                            continue;
                        }
                    }
                    let sz = blob.len() as u64 + ks.len() as u64;
                    total_live_bytes += sz;
                    if let Some(root) = root_opt
                        && max_bytes.is_some()
                    {
                        let b = live_buckets.entry(root).or_default();
                        b.bytes += sz;
                        b.bc_keys.push(ks.to_owned());
                    }
                }
            }
            if let Ok(table) = txn.open_table(READDIR_TABLE) {
                for item in table.iter().map_err(|e| CacheError::Db(e.to_string()))? {
                    let (k, v) = item.map_err(|e| CacheError::Db(e.to_string()))?;
                    let ks = k.value();
                    let blob = v.value();
                    let root_opt = immutable_store_root(Path::new(ks));
                    if let Some(ref root) = root_opt {
                        let alive = *root_alive_cache
                            .entry(root.clone())
                            .or_insert_with(|| self.path_exists_with_virtual_store(root));
                        if !alive {
                            dead_roots.insert(root.clone());
                            dead_rd_keys.push(ks.to_owned());
                            continue;
                        }
                    }
                    let sz = blob.len() as u64 + ks.len() as u64;
                    total_live_bytes += sz;
                    if let Some(root) = root_opt
                        && max_bytes.is_some()
                    {
                        let b = live_buckets.entry(root).or_default();
                        b.bytes += sz;
                        b.rd_keys.push(ks.to_owned());
                    }
                }
            }
            drop(txn);

            // Store-root LRU eviction when over budget
            if let Some(limit) = max_bytes
                && total_live_bytes > limit
            {
                let target = (limit * 7) / 10;
                let mut candidates: Vec<(u64, String)> = live_buckets
                    .keys()
                    .filter(|r| !protect_roots.contains(*r))
                    .map(|r| (root_lru.get(r).copied().unwrap_or(0), r.clone()))
                    .collect();
                candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                for (_, root) in candidates {
                    if total_live_bytes <= target {
                        break;
                    }
                    if let Some(bucket) = live_buckets.remove(&root) {
                        total_live_bytes = total_live_bytes.saturating_sub(bucket.bytes);
                        dead_bc_keys.extend(bucket.bc_keys);
                        dead_rd_keys.extend(bucket.rd_keys);
                        evicted_roots.insert(root);
                        lru_roots_evicted += 1;
                    }
                }
            }

            if !dry_run
                && (!dead_bc_keys.is_empty()
                    || !dead_rd_keys.is_empty()
                    || !dead_roots.is_empty()
                    || !evicted_roots.is_empty())
            {
                let mut write_txn = db
                    .begin_write()
                    .map_err(|e| CacheError::Db(e.to_string()))?;
                write_txn.set_quick_repair(true);
                if !dead_bc_keys.is_empty() {
                    let mut table = write_txn
                        .open_table(BYTECODE_TABLE)
                        .map_err(|e| CacheError::Db(e.to_string()))?;
                    for k in &dead_bc_keys {
                        let _ = table.remove(k.as_str());
                    }
                }
                if !dead_rd_keys.is_empty() {
                    let mut table = write_txn
                        .open_table(READDIR_TABLE)
                        .map_err(|e| CacheError::Db(e.to_string()))?;
                    for k in &dead_rd_keys {
                        let _ = table.remove(k.as_str());
                    }
                }
                if !dead_roots.is_empty() || !evicted_roots.is_empty() {
                    let mut lru_table = write_txn
                        .open_table(ROOT_LAST_USED_TABLE)
                        .map_err(|e| CacheError::Db(e.to_string()))?;
                    for r in dead_roots.iter().chain(evicted_roots.iter()) {
                        let _ = lru_table.remove(r.as_str());
                    }
                }
                write_txn
                    .commit()
                    .map_err(|e| CacheError::Db(e.to_string()))?;
            }
        }

        // Prune stale or corrupt L2 JSON entries
        let mut l2_removed = 0usize;
        if let Ok(rd) = std::fs::read_dir(&self.l2_dir) {
            for entry in rd.filter_map(Result::ok) {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) != Some("json") {
                    continue;
                }
                let is_stale = match std::fs::read_to_string(&p)
                    .ok()
                    .and_then(|s| serde_json::from_str::<CacheEntry>(&s).ok())
                {
                    None => true,
                    Some(ce) => {
                        let dead_file = ce.file_deps.iter().any(|(fp, _)| {
                            fp.starts_with("/nix/store/")
                                && !self.path_exists_with_virtual_store(fp)
                        });
                        let dead_dir = ce.dir_deps.iter().any(|(dp, _)| {
                            dp.starts_with("/nix/store/")
                                && !self.path_exists_with_virtual_store(dp)
                        });
                        dead_file || dead_dir
                    }
                };
                if is_stale {
                    l2_removed += 1;
                    if !dry_run {
                        let _ = std::fs::remove_file(&p);
                    }
                }
            }
        }

        let db_size_after = std::fs::metadata(&self.db_path)
            .map(|m| m.len())
            .unwrap_or(0);
        Ok(CacheGcStats {
            dry_run,
            db_size_before_bytes: db_size_before,
            db_size_after_bytes: db_size_after,
            dead_store_roots: dead_roots.len(),
            stale_codec_removed,
            lru_roots_evicted,
            bytecode_removed: dead_bc_keys.len(),
            readdir_removed: dead_rd_keys.len(),
            l2_removed,
        })
    }

    /// Standalone compaction helper (requires owning `EvalCache` so `redb::Database::compact`
    /// can reclaim freed pages on disk after `gc_l15_and_l2`).
    pub fn compact_db(self) -> Result<u64, CacheError> {
        let db_path = self.db_path;
        if let Ok(mut shared) = Arc::try_unwrap(self.shared_db) {
            if let Some(Ok(db)) = shared.db.get_mut() {
                let _ = db.compact();
            } else if db_path.exists()
                && let Ok(mut db) = open_nosync_db(&db_path)
            {
                let _ = db.compact();
            }
        }
        Ok(std::fs::metadata(&db_path).map(|m| m.len()).unwrap_or(0))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CacheGcStats {
    pub dry_run: bool,
    pub db_size_before_bytes: u64,
    pub db_size_after_bytes: u64,
    pub dead_store_roots: usize,
    pub stale_codec_removed: usize,
    pub lru_roots_evicted: usize,
    pub bytecode_removed: usize,
    pub readdir_removed: usize,
    pub l2_removed: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct L15CacheStats {
    pub cache_dir: String,
    pub db_path: String,
    pub db_size_bytes: u64,
    pub codec_version: u32,
    pub bytecode_entries: usize,
    pub bytecode_bytes: u64,
    pub readdir_entries: usize,
    pub readdir_bytes: u64,
    pub store_roots: Vec<String>,
    pub l2_entries: usize,
    pub flake_sources: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct L15BundleStats {
    pub path: String,
    pub codec_version: u32,
    pub bytecode_entries: usize,
    pub readdir_entries: usize,
    pub bytes_written: u64,
    pub compressed_gzip: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct L15ImportStats {
    pub bundle_codec_version: u32,
    pub expected_codec_version: u32,
    pub bytecode_imported: usize,
    pub readdir_imported: usize,
    pub skipped_version_mismatch: bool,
}

fn write_bundle_kv(out: &mut Vec<u8>, key: &[u8], val: &[u8]) {
    out.extend_from_slice(&(key.len() as u32).to_le_bytes());
    out.extend_from_slice(&(val.len() as u32).to_le_bytes());
    out.extend_from_slice(key);
    out.extend_from_slice(val);
}

fn read_bundle_kv<'a>(data: &'a [u8], pos: &mut usize) -> Result<(&'a str, &'a [u8]), CacheError> {
    if *pos + 8 > data.len() {
        return Err(CacheError::Db("truncated L1.5 bundle header".to_owned()));
    }
    let klen = u32::from_le_bytes(data[*pos..*pos + 4].try_into().unwrap()) as usize;
    let vlen = u32::from_le_bytes(data[*pos + 4..*pos + 8].try_into().unwrap()) as usize;
    *pos += 8;
    if *pos + klen + vlen > data.len() {
        return Err(CacheError::Db("truncated L1.5 bundle payload".to_owned()));
    }
    let k = std::str::from_utf8(&data[*pos..*pos + klen])
        .map_err(|e| CacheError::Db(format!("invalid UTF-8 key in L1.5 bundle: {e}")))?;
    *pos += klen;
    let v = &data[*pos..*pos + vlen];
    *pos += vlen;
    Ok((k, v))
}

struct L15ReaderInner {
    bc_table: Option<ReadOnlyTable<&'static str, &'static [u8]>>,
    rd_table: Option<ReadOnlyTable<&'static str, &'static [u8]>>,
    _txn: ReadTransaction,
}

/// Shared lazily-initialized read-only view into the L1.5 immutable `/nix/store/`
/// bytecode & `readDir` tables.
///
/// Pure expressions that never query `/nix/store/` never open or mmap `eval.redb`,
/// and cold runs where `eval.redb` does not yet exist skip opening it until commit.
pub struct L15Reader {
    shared: Arc<SharedL15Db>,
    inner: OnceLock<Option<L15ReaderInner>>,
}

impl L15Reader {
    fn new_lazy(shared: Arc<SharedL15Db>) -> Self {
        Self {
            shared,
            inner: OnceLock::new(),
        }
    }

    fn ensure_inner(&self) -> Option<&L15ReaderInner> {
        self.inner
            .get_or_init(|| {
                if !self.shared.db_path.exists() {
                    return None;
                }
                let db = self.shared.get_or_open().ok()?;
                let txn = db.begin_read().ok()?;
                let bc_table = txn.open_table(BYTECODE_TABLE).ok();
                let rd_table = txn.open_table(READDIR_TABLE).ok();
                Some(L15ReaderInner {
                    bc_table,
                    rd_table,
                    _txn: txn,
                })
            })
            .as_ref()
    }

    pub fn get_bytecode(&self, key: &str) -> Option<Vec<u8>> {
        let table = self.ensure_inner()?.bc_table.as_ref()?;
        let guard = table.get(key).ok()??;
        Some(guard.value().to_vec())
    }

    pub fn get_readdir(&self, dir_key: &str) -> Option<Vec<(String, u8)>> {
        let table = self.ensure_inner()?.rd_table.as_ref()?;
        let guard = table.get(dir_key).ok()??;
        decode_readdir_entries(guard.value())
    }

    /// Bulk-load every cached `readDir` entry under an immutable `/nix/store/<hash>-<name>` root
    /// in a single `redb` B-tree range scan (collapses 1,000–2,500 individual B-tree lookups
    /// across `pkgs/by-name/{aa..zz}` into one sub-millisecond sequential scan).
    pub fn preload_readdir_prefix(&self, store_root: &str) -> Vec<(String, Vec<(String, u8)>)> {
        let Some(table) = self.ensure_inner().and_then(|i| i.rd_table.as_ref()) else {
            return Vec::new();
        };
        let end_bound = format!("{store_root}\u{10FFFF}");
        let Ok(iter) = table.range(store_root..end_bound.as_str()) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for item in iter.flatten() {
            let k = item.0.value();
            let matches_root = k == store_root
                || k.as_bytes()
                    .get(store_root.len())
                    .is_some_and(|&b| b == b'/');
            if matches_root && let Some(entries) = decode_readdir_entries(item.1.value()) {
                out.push((k.to_owned(), entries));
            }
        }
        out
    }
}

fn encode_readdir_entries(entries: &[(String, u8)], out: &mut Vec<u8>) {
    out.clear();
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (name, kind) in entries {
        let nb = name.as_bytes();
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.push(*kind);
        out.extend_from_slice(nb);
    }
}

fn decode_readdir_entries(bytes: &[u8]) -> Option<Vec<(String, u8)>> {
    if bytes.len() < 4 {
        return None;
    }
    let count = u32::from_le_bytes(bytes[0..4].try_into().ok()?) as usize;
    let mut pos = 4usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let len = u16::from_le_bytes(bytes.get(pos..pos + 2)?.try_into().ok()?) as usize;
        pos += 2;
        let kind = *bytes.get(pos)?;
        pos += 1;
        let s = std::str::from_utf8(bytes.get(pos..pos + len)?).ok()?;
        pos += len;
        out.push((s.to_owned(), kind));
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_prevents_stale_hit_on_mid_eval_edit_and_emits_conform_trace() {
        let dir = std::env::temp_dir().join(format!("jix-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let f1 = dir.join("f1.nix");
        let f2 = dir.join("f2.nix");
        std::fs::write(&f1, "1").unwrap();
        std::fs::write(&f2, "1").unwrap();

        let db_path = dir.join("eval.redb");
        let cache = EvalCache::open(&db_path).unwrap();
        let key = EvalCache::make_key("test-expr", true, false, false);

        // Record everystate conform trace matching `tla/EvalCache.tla`!
        let mut trace = Vec::new();
        trace.push(r#"{"state":{"diskVer":{"f1":1,"f2":1},"evalPhase":"Idle","cachePresent":false,"lastLookupStale":false}}"#.to_owned());

        // 1. StartEval
        let mut vfs = TracedVfs::new();
        trace.push(r#"{"action":"StartEval","state":{"evalPhase":"Running"}}"#.to_owned());

        // 2. ReadFile(f1) -> sees v1 ("1"), hashes "1" at read time!
        let v1 = vfs.read_to_string(&f1).unwrap();
        assert_eq!(v1, "1");
        trace.push(r#"{"action":"ReadFile","state":{"readVer":{"f1":1,"f2":0},"recordedHash":{"f1":1,"f2":0}}}"#.to_owned());

        // 3. External editor modifies f1 to v2 ("2") MID-EVALUATION!
        std::fs::write(&f1, "2").unwrap();
        trace.push(r#"{"action":"ModifyFile","state":{"diskVer":{"f1":2,"f2":1}}}"#.to_owned());

        // 4. ReadFile(f2) -> sees v1 ("1")
        let v2 = vfs.read_to_string(&f2).unwrap();
        assert_eq!(v2, "1");
        trace.push(r#"{"action":"ReadFile","state":{"readVer":{"f1":1,"f2":1},"recordedHash":{"f1":1,"f2":1}}}"#.to_owned());

        // 5. CommitCache with HashAtRead trace -> commits key (f1@v1, f2@v1), NOT (f1@v2, f2@v1)!
        let entry = vfs.into_entry("2".to_owned());
        cache.commit(&key, &entry).unwrap();
        trace.push(r#"{"action":"CommitCache","state":{"evalPhase":"Idle","cachePresent":true,"cacheKey":{"f1":1,"f2":1},"cacheVal":{"f1":1,"f2":1}}}"#.to_owned());

        // 6. CacheLookup against current disk (f1@v2, f2@v1) -> MUST MISS (no stale hit!)
        assert_eq!(cache.lookup(&key).unwrap(), None);
        trace.push(r#"{"action":"CacheLookup","state":{"lastLookupStale":false}}"#.to_owned());

        // Now re-evaluate cleanly on (f1@v2, f2@v1) and verify warm hit!
        let mut vfs2 = TracedVfs::new();
        let _ = vfs2.read_to_string(&f1).unwrap();
        let _ = vfs2.read_to_string(&f2).unwrap();
        cache
            .commit(&key, &vfs2.into_entry("3".to_owned()))
            .unwrap();
        assert_eq!(cache.lookup(&key).unwrap(), Some("3".to_owned()));

        let trace_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tla/cache_trace.jsonl");
        std::fs::write(&trace_path, trace.join("\n") + "\n").unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn l2_hit_does_not_touch_redb_or_write_disk() {
        let dir = std::env::temp_dir().join(format!("jix-l2-ro-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let db_path = dir.join("eval.redb");
        let cache = EvalCache::open(&db_path).unwrap();
        let key = EvalCache::make_key("ro-test", false, true, false);
        cache
            .commit(
                &key,
                &CacheEntry {
                    output: "42".to_owned(),
                    file_deps: vec![],
                    dir_deps: vec![],
                    exists_deps: vec![],
                },
            )
            .unwrap();
        // L2 commit + lookup must NEVER create or open `eval.redb`!
        assert!(!db_path.exists());

        let cache2 = EvalCache::open(&db_path).unwrap();
        assert_eq!(cache2.lookup(&key).unwrap(), Some("42".to_owned()));
        assert!(!db_path.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn immutable_store_root_collapses_subpaths() {
        assert_eq!(
            immutable_store_root(Path::new(
                "/nix/store/00000000000000000000000000000000-source/pkgs/top-level/all-packages.nix"
            ))
            .as_deref(),
            Some("/nix/store/00000000000000000000000000000000-source")
        );
        assert_eq!(
            immutable_store_root(Path::new(
                "/nix/store/00000000000000000000000000000000-source"
            ))
            .as_deref(),
            Some("/nix/store/00000000000000000000000000000000-source")
        );
        assert_eq!(immutable_store_root(Path::new("/tmp/foo.nix")), None);
        assert_eq!(
            immutable_store_root(Path::new("/nix/store/short-name")),
            None
        );
    }

    #[test]
    fn l2_cache_validates_virtual_store_mounts_in_flake_sources_dir() {
        let dir = std::env::temp_dir().join(format!("jix-l2-vstore-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let fake_store_name = "00000000000000000000000000000000-source";
        let host_root = dir.join("flake-sources").join(fake_store_name);
        std::fs::create_dir_all(&host_root).unwrap();
        std::fs::write(host_root.join("flake.nix"), "{ }\n").unwrap();

        let cache = EvalCache::open(&dir.join("eval.redb")).unwrap();
        let key = EvalCache::make_key("vstore-test", false, true, false);
        let mut vfs = TracedVfs::new();
        let logical = PathBuf::from(format!("/nix/store/{fake_store_name}/flake.nix"));
        vfs.record_immutable_store_file(&logical);
        vfs.record_immutable_store_dir(Path::new(&format!("/nix/store/{fake_store_name}")));
        vfs.record_immutable_store_exists(&logical, true);
        vfs.record_immutable_store_exists(
            Path::new(&format!("/nix/store/{fake_store_name}/missing.nix")),
            false,
        );
        cache
            .commit(&key, &vfs.into_entry("{\"ok\":true}".to_owned()))
            .unwrap();

        assert_eq!(
            cache.lookup(&key).unwrap(),
            Some("{\"ok\":true}".to_owned()),
            "L2 cache should validate virtual store roots under <cache_dir>/flake-sources/"
        );

        std::fs::remove_dir_all(&host_root).unwrap();
        assert_eq!(
            cache.lookup(&key).unwrap(),
            None,
            "L2 cache should invalidate once virtual store root is evicted"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn l15_bundle_export_import_roundtrip_and_version_guard() {
        let dir = std::env::temp_dir().join(format!("jix-l15-bundle-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let src_dir = dir.join("src");
        let dst_dir = dir.join("dst");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::create_dir_all(&dst_dir).unwrap();

        let src_cache = EvalCache::open(&src_dir.join("eval.redb")).unwrap();
        let bc_key =
            "/nix/store/00000000000000000000000000000000-source/pkgs/top-level/default.nix";
        let other_key = "/nix/store/11111111111111111111111111111111-other/flake.nix";
        let rd_key = "/nix/store/00000000000000000000000000000000-source/pkgs";
        src_cache
            .commit_l15_batch(
                &[
                    (bc_key.to_owned(), b"JIXB_FAKE_BLOB_1".to_vec()),
                    (other_key.to_owned(), b"JIXB_FAKE_BLOB_2".to_vec()),
                ],
                &[(
                    rd_key.to_owned(),
                    vec![("top-level".to_owned(), DIR_KIND_DIRECTORY)],
                )],
            )
            .unwrap();

        let bundle_path = dir.join("nixpkgs-l15.jixl15.gz");
        let exported = src_cache
            .export_l15_bundle(
                &bundle_path,
                5,
                Some("00000000000000000000000000000000-source"),
            )
            .unwrap();
        assert!(exported.compressed_gzip);
        assert_eq!(exported.bytecode_entries, 1);
        assert_eq!(exported.readdir_entries, 1);

        let bundle_bytes = std::fs::read(&bundle_path).unwrap();
        let dst_cache = EvalCache::open(&dst_dir.join("eval.redb")).unwrap();

        // Version mismatch safely skips without erroring or polluting dst_cache
        let mismatch = dst_cache
            .import_l15_bundle_bytes(&bundle_bytes, 99)
            .unwrap();
        assert!(mismatch.skipped_version_mismatch);
        assert_eq!(mismatch.bytecode_imported, 0);

        // Matching codec version imports all filtered entries cleanly
        let imported = dst_cache.import_l15_bundle_bytes(&bundle_bytes, 5).unwrap();
        assert!(!imported.skipped_version_mismatch);
        assert_eq!(imported.bytecode_imported, 1);
        assert_eq!(imported.readdir_imported, 1);

        let reader = dst_cache.open_l15_reader().unwrap();
        assert_eq!(
            reader.get_bytecode(bc_key).as_deref(),
            Some(&b"JIXB_FAKE_BLOB_1"[..])
        );
        assert_eq!(reader.get_bytecode(other_key), None);
        assert_eq!(
            reader.get_readdir(rd_key),
            Some(vec![("top-level".to_owned(), DIR_KIND_DIRECTORY)])
        );

        let stats = dst_cache.l15_stats(5).unwrap();
        assert_eq!(stats.bytecode_entries, 1);
        assert_eq!(stats.readdir_entries, 1);
        assert_eq!(
            stats.store_roots,
            vec!["/nix/store/00000000000000000000000000000000-source"]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_gc_prunes_dead_store_roots_and_stale_l2_entries() {
        let dir = std::env::temp_dir().join(format!("jix-cache-gc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let alive_name = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-alive";
        let dead_name = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-dead";
        std::fs::create_dir_all(dir.join("flake-sources").join(alive_name)).unwrap();

        let cache = EvalCache::open(&dir.join("eval.redb")).unwrap();
        let alive_bc = format!("/nix/store/{alive_name}/default.nix");
        let dead_bc = format!("/nix/store/{dead_name}/default.nix");
        let dead_rd = format!("/nix/store/{dead_name}/pkgs");
        cache
            .commit_l15_batch(
                &[
                    (alive_bc.clone(), b"ALIVE".to_vec()),
                    (dead_bc.clone(), b"DEAD".to_vec()),
                ],
                &[(dead_rd.clone(), vec![("a".to_owned(), DIR_KIND_REGULAR)])],
            )
            .unwrap();

        let k_alive = EvalCache::make_key("alive", false, false, false);
        let k_dead = EvalCache::make_key("dead", false, false, false);
        cache
            .commit(
                &k_alive,
                &CacheEntry {
                    output: "1".to_owned(),
                    file_deps: vec![(
                        format!("/nix/store/{alive_name}"),
                        "immutable-store".to_owned(),
                    )],
                    dir_deps: vec![],
                    exists_deps: vec![],
                },
            )
            .unwrap();
        cache
            .commit(
                &k_dead,
                &CacheEntry {
                    output: "2".to_owned(),
                    file_deps: vec![(
                        format!("/nix/store/{dead_name}"),
                        "immutable-store".to_owned(),
                    )],
                    dir_deps: vec![],
                    exists_deps: vec![],
                },
            )
            .unwrap();

        let dry = cache.gc_l15_and_l2(true).unwrap();
        assert_eq!(dry.dead_store_roots, 1);
        assert_eq!(dry.bytecode_removed, 1);
        assert_eq!(dry.readdir_removed, 1);
        assert_eq!(dry.l2_removed, 1);

        let real = cache.gc_l15_and_l2(false).unwrap();
        assert_eq!(real.dead_store_roots, 1);
        assert_eq!(real.bytecode_removed, 1);
        assert_eq!(real.readdir_removed, 1);
        assert_eq!(real.l2_removed, 1);

        let reader = cache.open_l15_reader().unwrap();
        assert_eq!(
            reader.get_bytecode(&alive_bc).as_deref(),
            Some(&b"ALIVE"[..])
        );
        assert_eq!(reader.get_bytecode(&dead_bc), None);
        assert_eq!(reader.get_readdir(&dead_rd), None);
        drop(reader);
        assert_eq!(cache.lookup(&k_alive).unwrap(), Some("1".to_owned()));
        assert_eq!(cache.lookup(&k_dead).unwrap(), None);

        let _ = cache.compact_db().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn l15_reader_is_lazy_and_nosync_commits_persist_across_reopen() {
        let dir =
            std::env::temp_dir().join(format!("jix-cache-l15-lazy-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let db_path = dir.join("eval.redb");
        let cache = EvalCache::open(&db_path).unwrap();
        let reader = cache.open_l15_reader().unwrap();
        // Opening a reader without querying or when `eval.redb` does not yet exist must not create it.
        assert!(!db_path.exists());
        assert_eq!(
            reader.get_bytecode("/nix/store/00000000000000000000000000000000-none/default.nix"),
            None
        );
        assert!(!db_path.exists());
        drop(reader);

        let bc_key = "/nix/store/11111111111111111111111111111111-pkg/default.nix".to_owned();
        cache
            .commit_l15_batch(&[(bc_key.clone(), b"BC_PAYLOAD".to_vec())], &[])
            .unwrap();
        assert!(db_path.exists());
        drop(cache);

        // Reopen fresh EvalCache and confirm the nosync commit persisted cleanly.
        let cache2 = EvalCache::open(&db_path).unwrap();
        let reader2 = cache2.open_l15_reader().unwrap();
        assert_eq!(
            reader2.get_bytecode(&bc_key).as_deref(),
            Some(&b"BC_PAYLOAD"[..])
        );
        drop(reader2);
        drop(cache2);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_gc_prunes_stale_codec_and_evicts_lru_roots() {
        let dir =
            std::env::temp_dir().join(format!("jix-cache-lru-gc-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let flake_sources = dir.join("flake-sources");
        let root_old_name = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-old-root";
        let root_mid_name = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb-mid-root";
        let root_new_name = "cccccccccccccccccccccccccccccccc-new-root";
        for r in [root_old_name, root_mid_name, root_new_name] {
            std::fs::create_dir_all(flake_sources.join(r)).unwrap();
        }

        let db_path = dir.join("eval.redb");
        let cache = EvalCache::open(&db_path).unwrap();

        let make_blob = |ver: u32, payload_len: usize| {
            let mut b = Vec::with_capacity(8 + payload_len);
            b.extend_from_slice(b"JIXB");
            b.extend_from_slice(&ver.to_le_bytes());
            b.resize(8 + payload_len, 0xAB);
            b
        };

        let old_k = format!("/nix/store/{root_old_name}/a.nix");
        let mid_k = format!("/nix/store/{root_mid_name}/b.nix");
        let new_k = format!("/nix/store/{root_new_name}/c.nix");
        let stale_k = format!("/nix/store/{root_new_name}/stale.nix");

        // Commit old root first, then mid, then new (with distinct timestamps via explicit LRU table)
        cache
            .commit_l15_batch(
                &[
                    (old_k.clone(), make_blob(9, 4000)),
                    (mid_k.clone(), make_blob(9, 4000)),
                    (new_k.clone(), make_blob(9, 4000)),
                    (stale_k.clone(), make_blob(8, 2000)),
                ],
                &[],
            )
            .unwrap();
        // Set deterministic distinct LRU timestamps: old=100, mid=200, new=300
        {
            let db = cache.l15_db().unwrap();
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(ROOT_LAST_USED_TABLE).unwrap();
                t.insert(format!("/nix/store/{root_old_name}").as_str(), 100u64)
                    .unwrap();
                t.insert(format!("/nix/store/{root_mid_name}").as_str(), 200u64)
                    .unwrap();
                t.insert(format!("/nix/store/{root_new_name}").as_str(), 300u64)
                    .unwrap();
            }
            wtxn.commit().unwrap();
        }

        // Policy: codec v9, budget 8000 bytes (target 70% = 5600 bytes) ->
        // removes stale_k (v8) + evicts old & mid roots, keeping newest root `new_k`!
        let stats = cache
            .gc_l15_and_l2_with_policy(false, Some(9), Some(8000), &BTreeSet::new())
            .unwrap();
        assert_eq!(stats.stale_codec_removed, 1);
        assert_eq!(stats.lru_roots_evicted, 2);
        assert_eq!(stats.bytecode_removed, 3);

        let reader = cache.open_l15_reader().unwrap();
        assert_eq!(reader.get_bytecode(&stale_k), None);
        assert_eq!(reader.get_bytecode(&old_k), None);
        assert_eq!(reader.get_bytecode(&mid_k), None);
        assert!(reader.get_bytecode(&new_k).is_some());
        drop(reader);

        let _ = cache.compact_db().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
