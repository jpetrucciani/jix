use std::path::{Path, PathBuf};
use std::sync::Arc;

pub type SourceId = u32;

#[derive(Clone, Debug)]
pub struct SourceFile {
    pub id: SourceId,
    pub name: String,
    pub path: Option<PathBuf>,
    pub text: Arc<str>,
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
        });
        id
    }

    pub fn get(&self, id: SourceId) -> Option<&SourceFile> {
        self.files.get(id as usize)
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
