use std::path::{Path, PathBuf};
use std::sync::Arc;

pub type SourceId = u32;

#[derive(Clone, Debug)]
pub struct SourceFile {
    pub id: SourceId,
    pub name: String,
    pub path: Option<PathBuf>,
    pub text: Arc<str>,
    /// Compact O(log L) line-start byte offsets for ASCII-only files whose `text` was released.
    pub line_starts: Option<Box<[u32]>>,
    /// Retained AST ONLY for giant files that emitted lazily-compiled deferred attrset thunks.
    pub ast: Option<Arc<jix_syntax::Ast>>,
}

/// Compute line-start byte offsets if `text` is pure ASCII (so byte offset == char column).
/// Returns `None` if any non-ASCII byte is present, signaling callers to retain `text` for
/// exact UTF-8 character column computation.
pub fn compute_ascii_line_starts(text: &str) -> Option<Box<[u32]>> {
    let bytes = text.as_bytes();
    if !bytes.is_ascii() {
        return None;
    }
    let mut starts = Vec::with_capacity((bytes.len() / 32).max(4));
    starts.push(0);
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\n' {
            starts.push((i + 1) as u32);
        }
    }
    Some(starts.into_boxed_slice())
}

/// Compute 1-based `(line, column)` in O(log L) from an ASCII `line_starts` table.
#[inline]
pub fn line_col_from_starts(starts: &[u32], byte_off: u32) -> (i64, i64) {
    let idx = starts.partition_point(|&s| s <= byte_off).saturating_sub(1);
    let line = (idx + 1) as i64;
    let col = (byte_off.saturating_sub(starts[idx]) + 1) as i64;
    (line, col)
}

#[derive(Default, Debug)]
pub struct SourceMap {
    files: Vec<SourceFile>,
}

impl SourceMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(
        &mut self,
        name: impl Into<String>,
        path: Option<PathBuf>,
        text: String,
    ) -> SourceId {
        let id = self.files.len() as SourceId;
        self.files.push(SourceFile {
            id,
            name: name.into(),
            path,
            text: Arc::from(text),
            line_starts: None,
            ast: None,
        });
        id
    }

    pub fn add_with_line_starts(
        &mut self,
        name: impl Into<String>,
        path: Option<PathBuf>,
        text: String,
        line_starts: Option<Box<[u32]>>,
    ) -> SourceId {
        let id = self.files.len() as SourceId;
        self.files.push(SourceFile {
            id,
            name: name.into(),
            path,
            text: Arc::from(text),
            line_starts,
            ast: None,
        });
        id
    }

    pub fn set_ast(&mut self, id: SourceId, ast: Arc<jix_syntax::Ast>) {
        if let Some(f) = self.files.get_mut(id as usize) {
            f.ast = Some(ast);
        }
    }

    /// Release retained UTF-8 source text for compiled ASCII immutable `/nix/store/` files,
    /// replacing it with a compact O(log L) `line_starts` table (zero disk re-reads for
    /// `builtins.unsafeGetAttrPos`, while error snippets lazily re-read from `path` if needed).
    pub fn clear_text(&mut self, id: SourceId) {
        if let Some(f) = self.files.get_mut(id as usize)
            && !f.text.is_empty()
            && let Some(starts) = compute_ascii_line_starts(&f.text)
        {
            f.line_starts = Some(starts);
            f.text = Arc::from("");
        }
    }

    pub fn get(&self, id: SourceId) -> Option<&SourceFile> {
        self.files.get(id as usize)
    }

    pub fn len(&self) -> usize {
        self.files.len()
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    /// Base directory for resolving relative path literals in `id`.
    pub fn base_dir(&self, id: SourceId, fallback: &Path) -> PathBuf {
        if let Some(f) = self.get(id)
            && let Some(ref p) = f.path
            && let Some(parent) = p.parent()
        {
            return parent.to_path_buf();
        }
        fallback.to_path_buf()
    }
}
