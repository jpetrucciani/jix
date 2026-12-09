#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use redb::{Database, ReadOnlyTable, ReadTransaction, TableDefinition};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

const BYTECODE_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("bytecode_l15_v1");
const READDIR_TABLE: TableDefinition<&str, &[u8]> = TableDefinition::new("readdir_l15_v1");

/// Collapse any path inside an immutable content-addressed Nix store object
/// (`/nix/store/<32-char-nix32>-<name>/...`) to its top-level store root
/// (`/nix/store/<32-char-nix32>-<name>`).
///
/// Nix store objects are atomically immutable: if the store root exists on disk,
/// every file and directory inside it is unchanged; if garbage-collected, the root
/// is gone. Collapsing subpaths avoids SHA-256 hashing thousands of immutable files
/// on cache miss and reduces L2 cache validation from thousands of `stat()` calls
/// down to ~5-20 store-root checks.
fn immutable_store_root(path: &Path) -> Option<String> {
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
    db: OnceLock<Result<Database, String>>,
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
            db: OnceLock::new(),
        })
    }

    fn l15_db(&self) -> Result<&Database, CacheError> {
        let res = self
            .db
            .get_or_init(|| Database::create(&self.db_path).map_err(|e| e.to_string()));
        res.as_ref().map_err(|e| CacheError::Db(e.clone()))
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

    /// Open a single shared read transaction for fast L1.5 bytecode + `readDir` lookups.
    pub fn open_l15_reader(&self) -> Option<L15Reader> {
        let db = self.l15_db().ok()?;
        let txn = db.begin_read().ok()?;
        Some(L15Reader::new(txn))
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
        if !bytecodes.is_empty() {
            let mut table = write_txn
                .open_table(BYTECODE_TABLE)
                .map_err(|e| CacheError::Db(e.to_string()))?;
            for (k, blob) in bytecodes {
                table
                    .insert(k.as_str(), blob.as_slice())
                    .map_err(|e| CacheError::Db(e.to_string()))?;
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
            }
        }
        write_txn
            .commit()
            .map_err(|e| CacheError::Db(e.to_string()))?;
        Ok(())
    }
}

/// Shared read-only view into the L1.5 immutable `/nix/store/` bytecode & `readDir` tables.
pub struct L15Reader {
    bc_table: Option<ReadOnlyTable<&'static str, &'static [u8]>>,
    rd_table: Option<ReadOnlyTable<&'static str, &'static [u8]>>,
    _txn: ReadTransaction,
}

impl L15Reader {
    fn new(txn: ReadTransaction) -> Self {
        let bc_table = txn.open_table(BYTECODE_TABLE).ok();
        let rd_table = txn.open_table(READDIR_TABLE).ok();
        Self {
            bc_table,
            rd_table,
            _txn: txn,
        }
    }

    pub fn get_bytecode(&self, key: &str) -> Option<Vec<u8>> {
        let table = self.bc_table.as_ref()?;
        let guard = table.get(key).ok()??;
        Some(guard.value().to_vec())
    }

    pub fn get_readdir(&self, dir_key: &str) -> Option<Vec<(String, u8)>> {
        let table = self.rd_table.as_ref()?;
        let guard = table.get(dir_key).ok()??;
        decode_readdir_entries(guard.value())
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
                "/nix/store/vzxfficc025waf1gz77hqpm83n88py69-source/pkgs/top-level/all-packages.nix"
            ))
            .as_deref(),
            Some("/nix/store/vzxfficc025waf1gz77hqpm83n88py69-source")
        );
        assert_eq!(
            immutable_store_root(Path::new(
                "/nix/store/vzxfficc025waf1gz77hqpm83n88py69-source"
            ))
            .as_deref(),
            Some("/nix/store/vzxfficc025waf1gz77hqpm83n88py69-source")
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
}
