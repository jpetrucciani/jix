//! Built-in low-overhead Nix evaluator profiler & flamegraph exporter.
//!
//! Zero cost when disabled (`vm.profiler.is_none()`). When enabled via `--profile`
//! or `--flamegraph <path>`, tracks per-file, per-chunk, and per-derivation inclusive
//! and exclusive time, plus collapsed call stacks exportable to `.folded` or Speedscope JSON.

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use jix_arena::{FxHashMap, Interner};
use jix_ir::{Chunk, ChunkId};

use crate::source::{SourceId, SourceMap};

#[derive(Clone, Debug, Default)]
pub struct StatBucket {
    pub calls: u64,
    pub inclusive_ns: u64,
    pub exclusive_ns: u64,
}

#[derive(Clone, Debug)]
pub struct DrvProfileEntry {
    pub name: String,
    pub out_path: String,
    pub inclusive_ns: u64,
}

/// Structured row in a `ProfileSnapshot` for interactive TUI / JSON exploration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileRow {
    pub label: String,
    pub self_ns: u64,
    pub total_ns: u64,
    pub calls: u64,
    pub file_path: Option<String>,
    pub line: usize,
}

/// Complete structured profiling snapshot exported by `EvalProfiler::snapshot`.
#[derive(Clone, Debug, Default)]
pub struct ProfileSnapshot {
    pub total_calls: u64,
    pub total_self_ns: u64,
    pub files: Vec<ProfileRow>,
    pub functions: Vec<ProfileRow>,
    pub derivations: Vec<ProfileRow>,
}

#[derive(Clone, Copy, Debug)]
struct ActiveFrame {
    chunk_id: ChunkId,
    source_id: SourceId,
    enter: Instant,
    child_ns: u64,
}

#[derive(Default)]
pub struct EvalProfiler {
    frames: Vec<ActiveFrame>,
    pub by_chunk: FxHashMap<ChunkId, StatBucket>,
    pub by_file: FxHashMap<SourceId, StatBucket>,
    /// Collapsed `ChunkId` stacks -> exclusive microseconds (populated only when `collect_stacks`).
    pub folded_chunk_stacks: FxHashMap<Vec<ChunkId>, u64>,
    pub drv_entries: Vec<DrvProfileEntry>,
    pub total_calls: u64,
    collect_stacks: bool,
}

impl EvalProfiler {
    pub fn new() -> Self {
        Self::with_stacks(false)
    }

    pub fn with_stacks(collect_stacks: bool) -> Self {
        Self {
            frames: Vec::with_capacity(128),
            by_chunk: FxHashMap::default(),
            by_file: FxHashMap::default(),
            folded_chunk_stacks: FxHashMap::default(),
            drv_entries: Vec::new(),
            total_calls: 0,
            collect_stacks,
        }
    }

    #[inline]
    pub fn enter_chunk(&mut self, chunk_id: ChunkId, source_id: SourceId) {
        self.total_calls += 1;
        self.frames.push(ActiveFrame {
            chunk_id,
            source_id,
            enter: Instant::now(),
            child_ns: 0,
        });
    }

    #[inline]
    pub fn exit_chunk(&mut self) {
        let Some(frame) = self.frames.pop() else {
            return;
        };
        let elapsed = frame.enter.elapsed().as_nanos() as u64;
        let excl = elapsed.saturating_sub(frame.child_ns);

        if let Some(parent) = self.frames.last_mut() {
            parent.child_ns = parent.child_ns.saturating_add(elapsed);
        }

        let cb = self.by_chunk.entry(frame.chunk_id).or_default();
        cb.calls += 1;
        cb.inclusive_ns = cb.inclusive_ns.saturating_add(elapsed);
        cb.exclusive_ns = cb.exclusive_ns.saturating_add(excl);

        let fb = self.by_file.entry(frame.source_id).or_default();
        fb.calls += 1;
        fb.inclusive_ns = fb.inclusive_ns.saturating_add(elapsed);
        fb.exclusive_ns = fb.exclusive_ns.saturating_add(excl);

        // Record collapsed ChunkId stack weight only when `--flamegraph` is active (skip noise < 1us).
        if self.collect_stacks {
            let excl_us = excl / 1_000;
            if excl_us > 0 {
                let mut key = Vec::with_capacity(self.frames.len() + 1);
                for f in &self.frames {
                    key.push(f.chunk_id);
                }
                key.push(frame.chunk_id);
                *self.folded_chunk_stacks.entry(key).or_insert(0) += excl_us;
            }
        }
    }

    pub fn record_drv(&mut self, name: String, out_path: String, inclusive_ns: u64) {
        self.drv_entries.push(DrvProfileEntry {
            name,
            out_path,
            inclusive_ns,
        });
    }

    /// Build a structured `ProfileSnapshot` (files, functions/thunks with exact `file:line`, and
    /// derivations) for the interactive `jix eval --profile --tui` flame explorer.
    pub fn snapshot(
        &self,
        chunks: &[Chunk],
        sources: &SourceMap,
        interner: &Interner,
    ) -> ProfileSnapshot {
        let mut files: Vec<ProfileRow> = self
            .by_file
            .iter()
            .map(|(&sid, b)| {
                let (label, file_path) = match sources.get(sid) {
                    Some(f) => {
                        let real = if Path::new(&f.name).exists() {
                            Some(f.name.clone())
                        } else {
                            None
                        };
                        (shorten_store_path(&f.name), real)
                    }
                    None => (format!("<source #{sid}>"), None),
                };
                ProfileRow {
                    label,
                    self_ns: b.exclusive_ns,
                    total_ns: b.inclusive_ns,
                    calls: b.calls,
                    file_path,
                    line: 1,
                }
            })
            .collect();
        files.sort_by_key(|r| std::cmp::Reverse(r.self_ns));
        let total_self_ns: u64 = files.iter().map(|r| r.self_ns).sum();

        let mut functions: Vec<ProfileRow> = self
            .by_chunk
            .iter()
            .map(|(&cid, b)| {
                let (label, file_path, line) = match chunks.get(cid as usize) {
                    Some(ch) => {
                        let lbl = format_chunk_label(ch, sources, interner);
                        let (fp, ln) = match sources.get(ch.source_id) {
                            Some(f) => {
                                let ln = if !f.text.is_empty() {
                                    let pos = (ch.span.start as usize).min(f.text.len());
                                    f.text[..pos].bytes().filter(|&x| x == b'\n').count() + 1
                                } else {
                                    1
                                };
                                let real = if Path::new(&f.name).exists() {
                                    Some(f.name.clone())
                                } else {
                                    None
                                };
                                (real, ln)
                            }
                            None => (None, 1),
                        };
                        (lbl, fp, ln)
                    }
                    None => (format!("chunk#{cid}"), None, 1),
                };
                ProfileRow {
                    label,
                    self_ns: b.exclusive_ns,
                    total_ns: b.inclusive_ns,
                    calls: b.calls,
                    file_path,
                    line,
                }
            })
            .collect();
        functions.sort_by_key(|r| std::cmp::Reverse(r.self_ns));

        let mut derivations: Vec<ProfileRow> = self
            .drv_entries
            .iter()
            .map(|d| ProfileRow {
                label: format!("{} ({})", d.name, d.out_path),
                self_ns: d.inclusive_ns,
                total_ns: d.inclusive_ns,
                calls: 1,
                file_path: None,
                line: 1,
            })
            .collect();
        derivations.sort_by_key(|r| std::cmp::Reverse(r.total_ns));

        ProfileSnapshot {
            total_calls: self.total_calls,
            total_self_ns,
            files,
            functions,
            derivations,
        }
    }

    /// Render a crisp terminal profiling summary (Top Files, Top Functions/Chunks, Top Derivations).
    pub fn render_report(
        &self,
        chunks: &[Chunk],
        sources: &SourceMap,
        interner: &Interner,
        top_n: usize,
    ) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "\n=== jix eval profile ({} chunk invocations, {} derivations) ===",
            self.total_calls,
            self.drv_entries.len()
        );

        // Top files by exclusive time
        let mut files: Vec<(SourceId, &StatBucket)> =
            self.by_file.iter().map(|(&id, b)| (id, b)).collect();
        files.sort_by_key(|a| std::cmp::Reverse(a.1.exclusive_ns));

        let _ = writeln!(out, "\nTop {top_n} Files (by self/exclusive time):");
        let _ = writeln!(
            out,
            "  {:>9}  {:>9}  {:>8}  File",
            "Self ms", "Total ms", "Calls"
        );
        let _ = writeln!(out, "  {}", "-".repeat(72));
        for (sid, b) in files.into_iter().take(top_n) {
            let name = sources
                .get(sid)
                .map(|f| shorten_store_path(&f.name))
                .unwrap_or_else(|| format!("<source #{sid}>"));
            let _ = writeln!(
                out,
                "  {:>9.2}  {:>9.2}  {:>8}  {name}",
                b.exclusive_ns as f64 / 1e6,
                b.inclusive_ns as f64 / 1e6,
                b.calls
            );
        }

        // Top chunks/functions by exclusive time
        let mut fn_rows: Vec<(ChunkId, &StatBucket)> =
            self.by_chunk.iter().map(|(&id, b)| (id, b)).collect();
        fn_rows.sort_by_key(|a| std::cmp::Reverse(a.1.exclusive_ns));

        let _ = writeln!(
            out,
            "\nTop {top_n} Functions / Thunks (by self/exclusive time):"
        );
        let _ = writeln!(
            out,
            "  {:>9}  {:>9}  {:>8}  Function / Location",
            "Self ms", "Total ms", "Calls"
        );
        let _ = writeln!(out, "  {}", "-".repeat(72));
        for (cid, b) in fn_rows.into_iter().take(top_n) {
            let label = chunks
                .get(cid as usize)
                .map(|ch| format_chunk_label(ch, sources, interner))
                .unwrap_or_else(|| format!("chunk#{cid}"));
            let _ = writeln!(
                out,
                "  {:>9.2}  {:>9.2}  {:>8}  {label}",
                b.exclusive_ns as f64 / 1e6,
                b.inclusive_ns as f64 / 1e6,
                b.calls
            );
        }

        // Top derivations by inclusive time
        if !self.drv_entries.is_empty() {
            let mut drvs = self.drv_entries.clone();
            drvs.sort_by_key(|a| std::cmp::Reverse(a.inclusive_ns));
            let _ = writeln!(
                out,
                "\nTop {} Derivations (by inclusive eval time):",
                top_n.min(15)
            );
            let _ = writeln!(out, "  {:>9}  Derivation", "Total ms");
            let _ = writeln!(out, "  {}", "-".repeat(72));
            for d in drvs.into_iter().take(top_n.min(15)) {
                let _ = writeln!(
                    out,
                    "  {:>9.2}  {} ({})",
                    d.inclusive_ns as f64 / 1e6,
                    d.name,
                    d.out_path
                );
            }
        }
        out
    }

    /// Export collapsed stacks (`.folded` format compatible with `flamegraph.pl`, `inferno`, Speedscope).
    pub fn to_folded(&self, chunks: &[Chunk], sources: &SourceMap, interner: &Interner) -> String {
        let mut label_cache: FxHashMap<ChunkId, String> = FxHashMap::default();
        let mut rows: Vec<(String, u64)> = Vec::with_capacity(self.folded_chunk_stacks.len());
        for (stack, &weight) in &self.folded_chunk_stacks {
            let mut key = String::with_capacity(stack.len() * 32);
            for (i, &cid) in stack.iter().enumerate() {
                if i > 0 {
                    key.push(';');
                }
                let lbl = label_cache.entry(cid).or_insert_with(|| {
                    chunks
                        .get(cid as usize)
                        .map(|ch| format_chunk_label(ch, sources, interner))
                        .unwrap_or_else(|| format!("chunk#{cid}"))
                });
                key.push_str(lbl);
            }
            rows.push((key, weight));
        }
        rows.sort_by_key(|a| std::cmp::Reverse(a.1));
        let mut out = String::new();
        for (stack, weight) in rows {
            let _ = writeln!(out, "{stack} {weight}");
        }
        out
    }

    /// Export native Speedscope JSON profile (drag-and-drop into https://www.speedscope.app/).
    pub fn to_speedscope_json(
        &self,
        chunks: &[Chunk],
        sources: &SourceMap,
        interner: &Interner,
    ) -> String {
        let mut frame_ids: FxHashMap<ChunkId, usize> = FxHashMap::default();
        let mut frames: Vec<String> = Vec::new();
        let mut samples: Vec<(Vec<usize>, u64)> = Vec::new();
        let mut total_us: u64 = 0;

        for (stack, &weight) in &self.folded_chunk_stacks {
            if weight == 0 {
                continue;
            }
            let mut idxs = Vec::with_capacity(stack.len());
            for &cid in stack {
                let id = if let Some(&existing) = frame_ids.get(&cid) {
                    existing
                } else {
                    let id = frames.len();
                    frame_ids.insert(cid, id);
                    let lbl = chunks
                        .get(cid as usize)
                        .map(|ch| format_chunk_label(ch, sources, interner))
                        .unwrap_or_else(|| format!("chunk#{cid}"));
                    frames.push(lbl);
                    id
                };
                idxs.push(id);
            }
            total_us += weight;
            samples.push((idxs, weight));
        }

        let mut out = String::new();
        out.push_str(r#"{"$schema":"https://www.speedscope.app/file-format-schema.json","version":"0.0.1","exporter":"jix","name":"jix eval profile","shared":{"frames":["#);
        for (i, name) in frames.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let escaped = serde_json::to_string(name).unwrap_or_else(|_| "\"?\"".to_owned());
            let _ = write!(out, r#"{{"name":{escaped}}}"#);
        }
        out.push_str(r#"]},"profiles":[{"type":"sampled","name":"jix eval","unit":"microseconds","startValue":0,"endValue":"#);
        let _ = write!(out, "{total_us}");
        out.push_str(r#","samples":["#);
        for (i, (idxs, _)) in samples.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push('[');
            for (j, id) in idxs.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{id}");
            }
            out.push(']');
        }
        out.push_str(r#"],"weights":["#);
        for (i, (_, w)) in samples.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{w}");
        }
        out.push_str(r#"]}]}"#);
        out
    }
}

fn shorten_store_path(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("/nix/store/")
        && rest.len() > 33
        && rest.as_bytes()[32] == b'-'
    {
        let after_hash = &rest[33..];
        return format!("<store:{after_hash}>");
    }
    name.to_owned()
}

fn format_chunk_label(chunk: &Chunk, sources: &SourceMap, interner: &Interner) -> String {
    let (file_name, line) = if let Some(f) = sources.get(chunk.source_id) {
        let short = shorten_store_path(&f.name);
        let ln = if !f.text.is_empty() {
            let pos = (chunk.span.start as usize).min(f.text.len());
            f.text[..pos].bytes().filter(|&b| b == b'\n').count() + 1
        } else {
            0
        };
        (short, ln)
    } else {
        (format!("<source #{}>", chunk.source_id), 0)
    };
    let fn_name = chunk.name.map(|s| interner.resolve(s)).unwrap_or("<anon>");
    if line > 0 {
        format!("{file_name}:{line} ({fn_name})")
    } else {
        format!("{file_name} ({fn_name})")
    }
}
