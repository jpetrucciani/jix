#![forbid(unsafe_code)]
//! `jix sbom` & `jix audit` — Instant Nix closure SBOM generator (CycloneDX 1.5 / SPDX 2.3)
//! and live vulnerability scanner powered by OSV.dev batch queries via in-process Rust HTTPS.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::io::IsTerminal;
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use jix_vm::drv_diff::load_drv;
use jix_vm::{NixDaemonClient, Vm};
use rayon::prelude::*;
use serde::Serialize;
use serde_json::Value as JsonValue;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SbomFormat {
    CycloneDx,
    Spdx,
    Table,
}

impl SbomFormat {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cyclonedx" | "cdx" => Ok(Self::CycloneDx),
            "spdx" => Ok(Self::Spdx),
            "table" | "text" => Ok(Self::Table),
            other => Err(format!(
                "unknown SBOM format '{other}' (expected: cyclonedx, spdx, table)"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum Severity {
    Unknown = 0,
    Low = 1,
    Medium = 2,
    High = 3,
    Critical = 4,
}

impl Severity {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "low" => Ok(Self::Low),
            "medium" | "moderate" => Ok(Self::Medium),
            "high" => Ok(Self::High),
            "critical" => Ok(Self::Critical),
            other => Err(format!(
                "unknown severity '{other}' (expected: low, medium, high, critical)"
            )),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Critical => "CRITICAL",
            Self::High => "HIGH",
            Self::Medium => "MEDIUM",
            Self::Low => "LOW",
            Self::Unknown => "UNKNOWN",
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct SbomComponent {
    pub bom_ref: String,
    pub pname: String,
    pub version: String,
    pub purl: String,
    pub ecosystem: Option<String>,
    pub ecosystem_name: Option<String>,
    pub nar_size: u64,
    pub store_paths: Vec<String>,
    pub outputs: Vec<String>,
    pub nar_hashes: Vec<String>,
    pub depends_on: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SbomDocument {
    pub root_name: String,
    pub root_target: String,
    pub generated_at_unix: u64,
    pub total_store_paths: usize,
    pub total_bytes: u64,
    pub components: Vec<SbomComponent>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AuditFinding {
    pub id: String,
    pub aliases: Vec<String>,
    pub package: String,
    pub version: String,
    pub ecosystem: String,
    pub severity: Severity,
    pub summary: String,
    pub fixed_in: Option<String>,
    pub reference_url: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AuditReport {
    pub target: String,
    pub root_name: String,
    pub total_components: usize,
    pub queried_components: usize,
    pub offline: bool,
    pub findings: Vec<AuditFinding>,
}

const KNOWN_OUTPUT_SUFFIXES: &[&str] = &[
    "bin", "lib", "dev", "man", "doc", "out", "data", "debug", "static", "info", "include",
    "share", "lib32", "py", "pam", "etc", "systemd", "terminfo", "locales",
];

/// Strip `/nix/store/<32-char-hash>-` prefix from a store path.
pub fn store_short_name(store_path: &str) -> &str {
    let base = store_path.rsplit('/').next().unwrap_or(store_path);
    if base.len() > 33 && base.as_bytes()[32] == b'-' {
        &base[33..]
    } else {
        base
    }
}

/// Parse a Nix store derivation/output name (without hash prefix) into `(pname, version, output)`.
///
/// Follows Nix's `DrvName` splitting rule (first `-` followed by a digit) while cleanly
/// collapsing multi-output suffixes like `openssl-3.4.0-bin` / `openssl-3.4.0-dev`.
pub fn parse_nix_package_name(raw_name: &str) -> (String, String, Option<String>) {
    let trimmed = raw_name.strip_suffix(".drv").unwrap_or(raw_name);
    let mut name_part = trimmed;
    let mut output: Option<String> = None;

    if let Some((stem, suffix)) = trimmed.rsplit_once('-')
        && KNOWN_OUTPUT_SUFFIXES.contains(&suffix)
        && stem.contains('-')
        && stem
            .rsplit_once('-')
            .is_some_and(|(_, v)| v.bytes().next().is_some_and(|b| b.is_ascii_digit()))
    {
        name_part = stem;
        output = Some(suffix.to_owned());
    }

    let bytes = name_part.as_bytes();
    for i in 0..bytes.len().saturating_sub(1) {
        if bytes[i] == b'-' && bytes[i + 1].is_ascii_digit() {
            // Avoid splitting inside `python3.12-foo-1.0` at `-12`? (No, `3.12` has a dot, not `-`.)
            // Check if there is ANOTHER `-<digit>` later AND this segment has no dot/looks like part of name
            // e.g. `foo-2-bar-1.0` -> keep searching if the candidate version contains a letter followed by `-<digit>`.
            let candidate_ver = &name_part[i + 1..];
            if has_later_version_split(candidate_ver) {
                continue;
            }
            let pname = name_part[..i].to_owned();
            let version = candidate_ver.to_owned();
            return (pname, version, output);
        }
    }

    (name_part.to_owned(), String::new(), output)
}

fn has_later_version_split(ver: &str) -> bool {
    let b = ver.as_bytes();
    for i in 0..b.len().saturating_sub(1) {
        if b[i] == b'-' && b[i + 1].is_ascii_digit() {
            // If prefix before this `-` contains letters (like `2-bar` or `v2-rc`), only treat as name
            // if it looks like a hyphenated word (`bar`), not a pre-release tag (`rc1`, `pre1`, `alpha`).
            let prefix = &ver[..i];
            if let Some((_, seg)) = prefix.rsplit_once('-')
                && seg.len() >= 3
                && seg.bytes().all(|c| c.is_ascii_alphabetic())
                && !matches!(
                    seg.to_ascii_lowercase().as_str(),
                    "pre" | "dev" | "rc" | "alpha" | "beta" | "unstable" | "git" | "post"
                )
            {
                return true;
            }
        }
    }
    false
}

/// Infer upstream ecosystem & PURL from a Nix `(pname, version)` pair.
pub fn infer_ecosystem_and_purl(
    pname: &str,
    version: &str,
) -> (Option<String>, Option<String>, String) {
    let ver_suffix = if version.is_empty() {
        String::new()
    } else {
        format!("@{version}")
    };

    // Python packages: `python3.12-urllib3`, `python3.11-cryptography`, etc.
    if let Some(rest) = pname.strip_prefix("python3.")
        && let Some((_, py_pkg)) = rest.split_once('-')
        && !py_pkg.is_empty()
    {
        return (
            Some("PyPI".to_owned()),
            Some(py_pkg.to_owned()),
            format!("pkg:pypi/{py_pkg}{ver_suffix}"),
        );
    }

    // Ruby gems: `ruby3.3-nokogiri`
    if let Some(rest) = pname.strip_prefix("ruby")
        && rest.bytes().next().is_some_and(|b| b.is_ascii_digit())
        && let Some((_, gem)) = rest.split_once('-')
        && !gem.is_empty()
    {
        return (
            Some("RubyGems".to_owned()),
            Some(gem.to_owned()),
            format!("pkg:gem/{gem}{ver_suffix}"),
        );
    }

    // Linux kernel: `linux-6.12.5`
    if pname == "linux" && !version.is_empty() {
        return (
            Some("Linux".to_owned()),
            Some("Kernel".to_owned()),
            format!("pkg:generic/linux{ver_suffix}"),
        );
    }

    // Well-known OSS-Fuzz / upstream packages tracked accurately by OSV.dev
    let lower = pname.to_ascii_lowercase();
    let oss_fuzz_pkg = match lower.as_str() {
        "openssl" | "curl" | "zlib" | "sqlite" | "libxml2" | "expat" | "ffmpeg" | "gnutls"
        | "libpng" | "libwebp" | "libjpeg-turbo" | "pcre2" | "zstd" | "libarchive"
        | "imagemagick" | "git" | "nginx" | "redis" | "postgresql" | "openssh" | "sudo" | "jq"
        | "xz" | "bzip2" | "libtiff" | "freetype" | "harfbuzz" | "cairo" | "glib" | "systemd"
        | "glibc" | "bind" | "dnsmasq" | "haproxy" | "envoy" | "caddy" | "containerd" | "runc"
        | "kubernetes" | "etcd" | "grafana" | "prometheus" | "vault" | "consul" | "terraform"
        | "opentofu" => Some(lower.clone()),
        _ => None,
    };

    if let Some(pkg) = oss_fuzz_pkg {
        let eco = match pkg.as_str() {
            "caddy" | "containerd" | "runc" | "kubernetes" | "etcd" | "grafana" | "prometheus"
            | "vault" | "consul" | "terraform" | "opentofu" => "Go",
            _ => "OSS-Fuzz",
        };
        let eco_name = match pkg.as_str() {
            "caddy" => "github.com/caddyserver/caddy/v2".to_owned(),
            "containerd" => "github.com/containerd/containerd".to_owned(),
            "runc" => "github.com/opencontainers/runc".to_owned(),
            "etcd" => "go.etcd.io/etcd/v3".to_owned(),
            "grafana" => "github.com/grafana/grafana".to_owned(),
            "prometheus" => "github.com/prometheus/prometheus".to_owned(),
            "vault" => "github.com/hashicorp/vault".to_owned(),
            "consul" => "github.com/hashicorp/consul".to_owned(),
            "terraform" => "github.com/hashicorp/terraform".to_owned(),
            "opentofu" => "github.com/opentofu/opentofu".to_owned(),
            _ => pkg.clone(),
        };
        return (
            Some(eco.to_owned()),
            Some(eco_name),
            format!("pkg:nix/{pname}{ver_suffix}"),
        );
    }

    (None, None, format!("pkg:nix/{pname}{ver_suffix}"))
}

/// Build an `SbomDocument` from either a realized `/nix/store/...` runtime closure (via
/// `nix-daemon`) or a pre-build `.drv` DAG.
pub fn build_sbom(
    vm: &Vm,
    drv_or_store_path: &str,
    store_override: Option<&str>,
) -> Result<SbomDocument, String> {
    let generated_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    // Determine primary store path (direct or root drv's `out`)
    let (root_name, primary_out) = if drv_or_store_path.ends_with(".drv") {
        let parsed = load_drv(vm, drv_or_store_path)?;
        let name = parsed
            .env
            .get("name")
            .cloned()
            .unwrap_or_else(|| store_short_name(drv_or_store_path).to_owned());
        let out_p = parsed
            .outputs
            .get("out")
            .or_else(|| parsed.outputs.values().next())
            .map(|(p, _, _)| p.clone());
        (name, out_p)
    } else {
        (
            store_short_name(drv_or_store_path).to_owned(),
            Some(drv_or_store_path.to_owned()),
        )
    };

    struct RawNode {
        store_path: String,
        nar_size: u64,
        nar_hash: Option<String>,
        refs: Vec<String>,
    }

    let raw_nodes: Vec<RawNode> = if let Some(ref out_p) = primary_out
        && let Ok(mut client) = NixDaemonClient::connect_configured(store_override, &vm.config)
        && let Ok(infos) = client.query_closure(out_p)
        && !infos.is_empty()
    {
        infos
            .into_iter()
            .map(|i| RawNode {
                store_path: i.store_path,
                nar_size: i.nar_size,
                nar_hash: if i.nar_hash.is_empty() {
                    None
                } else {
                    Some(i.nar_hash)
                },
                refs: i.references,
            })
            .collect()
    } else if drv_or_store_path.ends_with(".drv") {
        // Pre-build fallback: walk `.drv` DAG
        let mut stack = vec![drv_or_store_path.to_owned()];
        let mut visited = HashSet::new();
        let mut nodes = Vec::new();
        let mut drv_to_out: HashMap<String, String> = HashMap::new();
        let mut drv_edges: Vec<(String, Vec<String>)> = Vec::new();

        while let Some(drv) = stack.pop() {
            if !visited.insert(drv.clone()) {
                continue;
            }
            let Ok(parsed) = load_drv(vm, &drv) else {
                continue;
            };
            let out_p = parsed
                .outputs
                .get("out")
                .or_else(|| parsed.outputs.values().next())
                .map(|(p, _, _)| p.clone())
                .unwrap_or_else(|| drv.clone());
            drv_to_out.insert(drv.clone(), out_p.clone());
            let deps: Vec<String> = parsed.input_drvs.keys().cloned().collect();
            for d in &deps {
                if !visited.contains(d) {
                    stack.push(d.clone());
                }
            }
            drv_edges.push((out_p, deps));
        }
        for (out_p, dep_drvs) in drv_edges {
            let refs: Vec<String> = dep_drvs
                .into_iter()
                .filter_map(|d| drv_to_out.get(&d).cloned())
                .collect();
            nodes.push(RawNode {
                store_path: out_p,
                nar_size: 0,
                nar_hash: None,
                refs,
            });
        }
        nodes
    } else {
        return Err(format!(
            "store path '{drv_or_store_path}' is not valid in nix-daemon and is not a .drv"
        ));
    };

    let total_store_paths = raw_nodes.len();
    let total_bytes: u64 = raw_nodes.iter().map(|n| n.nar_size).sum();

    // Group multi-output store paths (`openssl-3.4.0-bin`, `openssl-3.4.0-lib`) into components
    let mut store_to_bom_ref: HashMap<String, String> = HashMap::with_capacity(raw_nodes.len());
    let mut grouped: BTreeMap<(String, String), SbomComponent> = BTreeMap::new();

    for n in &raw_nodes {
        let short = store_short_name(&n.store_path);
        let (pname, version, output) = parse_nix_package_name(short);
        let key = (pname.clone(), version.clone());
        let bom_ref = if version.is_empty() {
            format!("nix:{pname}")
        } else {
            format!("nix:{pname}@{version}")
        };
        store_to_bom_ref.insert(n.store_path.clone(), bom_ref.clone());

        let entry = grouped.entry(key).or_insert_with(|| {
            let (ecosystem, ecosystem_name, purl) = infer_ecosystem_and_purl(&pname, &version);
            SbomComponent {
                bom_ref,
                pname,
                version,
                purl,
                ecosystem,
                ecosystem_name,
                nar_size: 0,
                store_paths: Vec::new(),
                outputs: Vec::new(),
                nar_hashes: Vec::new(),
                depends_on: Vec::new(),
            }
        });
        entry.nar_size = entry.nar_size.saturating_add(n.nar_size);
        entry.store_paths.push(n.store_path.clone());
        if let Some(o) = output
            && !entry.outputs.contains(&o)
        {
            entry.outputs.push(o);
        }
        if let Some(ref h) = n.nar_hash
            && !entry.nar_hashes.contains(h)
        {
            entry.nar_hashes.push(h.clone());
        }
    }

    // Wire deduplicated component-level dependency graph
    let mut dep_sets: HashMap<String, BTreeSet<String>> = HashMap::new();
    for n in &raw_nodes {
        let Some(src_ref) = store_to_bom_ref.get(&n.store_path) else {
            continue;
        };
        let set = dep_sets.entry(src_ref.clone()).or_default();
        for r in &n.refs {
            if let Some(dst_ref) = store_to_bom_ref.get(r)
                && dst_ref != src_ref
            {
                set.insert(dst_ref.clone());
            }
        }
    }

    let mut components: Vec<SbomComponent> = grouped
        .into_values()
        .map(|mut c| {
            c.store_paths.sort();
            c.outputs.sort();
            if let Some(deps) = dep_sets.remove(&c.bom_ref) {
                c.depends_on = deps.into_iter().collect();
            }
            c
        })
        .collect();

    components.sort_by(|a, b| {
        a.pname
            .cmp(&b.pname)
            .then_with(|| a.version.cmp(&b.version))
    });

    Ok(SbomDocument {
        root_name,
        root_target: drv_or_store_path.to_owned(),
        generated_at_unix,
        total_store_paths,
        total_bytes,
        components,
    })
}

pub fn format_cyclonedx_json(doc: &SbomDocument) -> Result<String, String> {
    let components: Vec<JsonValue> = doc
        .components
        .iter()
        .map(|c| {
            let mut props = vec![serde_json::json!({
                "name": "nix:narSize",
                "value": c.nar_size.to_string(),
            })];
            for sp in &c.store_paths {
                props.push(serde_json::json!({
                    "name": "nix:storePath",
                    "value": sp,
                }));
            }
            serde_json::json!({
                "type": "library",
                "bom-ref": c.bom_ref,
                "name": c.pname,
                "version": c.version,
                "purl": c.purl,
                "properties": props,
            })
        })
        .collect();

    let dependencies: Vec<JsonValue> = doc
        .components
        .iter()
        .map(|c| {
            serde_json::json!({
                "ref": c.bom_ref,
                "dependsOn": c.depends_on,
            })
        })
        .collect();

    let root = serde_json::json!({
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "version": 1,
        "metadata": {
            "tools": [{
                "vendor": "jix",
                "name": "jix",
                "version": env!("CARGO_PKG_VERSION"),
            }],
            "component": {
                "type": "application",
                "name": doc.root_name,
                "properties": [
                    { "name": "nix:target", "value": doc.root_target },
                    { "name": "nix:storePaths", "value": doc.total_store_paths.to_string() },
                    { "name": "nix:totalNarBytes", "value": doc.total_bytes.to_string() },
                ],
            },
        },
        "components": components,
        "dependencies": dependencies,
    });

    let mut s =
        serde_json::to_string_pretty(&root).map_err(|e| format!("JSON serialize error: {e}"))?;
    s.push('\n');
    Ok(s)
}

fn spdx_safe_id(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 12);
    out.push_str("SPDXRef-");
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '.' || ch == '-' {
            out.push(ch);
        } else {
            out.push('-');
        }
    }
    out
}

pub fn format_spdx_json(doc: &SbomDocument) -> Result<String, String> {
    let mut packages: Vec<JsonValue> = Vec::with_capacity(doc.components.len());
    let mut relationships: Vec<JsonValue> = Vec::new();
    let mut id_map: HashMap<&str, String> = HashMap::with_capacity(doc.components.len());

    for (idx, c) in doc.components.iter().enumerate() {
        let spdx_id = format!("{}-{idx}", spdx_safe_id(&c.bom_ref));
        id_map.insert(c.bom_ref.as_str(), spdx_id.clone());
        packages.push(serde_json::json!({
            "SPDXID": spdx_id,
            "name": c.pname,
            "versionInfo": c.version,
            "downloadLocation": "NOASSERTION",
            "filesAnalyzed": false,
            "externalRefs": [{
                "referenceCategory": "PACKAGE-MANAGER",
                "referenceType": "purl",
                "referenceLocator": c.purl,
            }],
        }));
    }

    for c in &doc.components {
        if let Some(src_id) = id_map.get(c.bom_ref.as_str()) {
            for dep in &c.depends_on {
                if let Some(dst_id) = id_map.get(dep.as_str()) {
                    relationships.push(serde_json::json!({
                        "spdxElementId": src_id,
                        "relationshipType": "DEPENDS_ON",
                        "relatedSpdxElement": dst_id,
                    }));
                }
            }
        }
    }

    let spdx = serde_json::json!({
        "spdxVersion": "SPDX-2.3",
        "dataLicense": "CC0-1.0",
        "SPDXID": "SPDXRef-DOCUMENT",
        "name": doc.root_name,
        "documentNamespace": format!("https://jix.gemologic.dev/spdx/{}-{}", doc.root_name, doc.generated_at_unix),
        "creationInfo": {
            "creators": [format!("Tool: jix-{}", env!("CARGO_PKG_VERSION"))],
        },
        "packages": packages,
        "relationships": relationships,
    });

    let mut s =
        serde_json::to_string_pretty(&spdx).map_err(|e| format!("JSON serialize error: {e}"))?;
    s.push('\n');
    Ok(s)
}

fn human_bytes(bytes: u64) -> String {
    const UNITS: &[&str] = &["B", "KiB", "MiB", "GiB", "TiB"];
    let mut val = bytes as f64;
    let mut idx = 0usize;
    while val >= 1024.0 && idx + 1 < UNITS.len() {
        val /= 1024.0;
        idx += 1;
    }
    if idx == 0 {
        format!("{bytes} B")
    } else {
        format!("{val:.1} {}", UNITS[idx])
    }
}

pub fn format_sbom_table(doc: &SbomDocument, use_color: bool) -> String {
    let (bold, dim, cyan, reset) = if use_color {
        ("\x1b[1m", "\x1b[2m", "\x1b[36m", "\x1b[0m")
    } else {
        ("", "", "", "")
    };
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{bold}SBOM: {}{reset} ({} components across {} store paths, {})",
        doc.root_name,
        doc.components.len(),
        doc.total_store_paths,
        human_bytes(doc.total_bytes)
    );
    let _ = writeln!(
        out,
        "\n{dim}  {:<32} {:<16} {:<10} {:>10}  PURL{reset}",
        "COMPONENT", "VERSION", "ECOSYSTEM", "SIZE"
    );
    let _ = writeln!(out, "{dim}  {}{reset}", "-".repeat(100));
    for c in &doc.components {
        let ver = if c.version.is_empty() {
            "-"
        } else {
            &c.version
        };
        let eco = c.ecosystem.as_deref().unwrap_or("nix");
        let _ = writeln!(
            out,
            "  {:<32} {cyan}{:<16}{reset} {:<10} {:>10}  {dim}{}{reset}",
            crate::tui_explore::truncate_chars(&c.pname, 32),
            crate::tui_explore::truncate_chars(ver, 16),
            eco,
            human_bytes(c.nar_size),
            c.purl
        );
    }
    out
}

pub fn run_sbom(
    vm: &Vm,
    drv_or_store_path: &str,
    format: SbomFormat,
    output: Option<&Path>,
    store_override: Option<&str>,
) -> ExitCode {
    let doc = match build_sbom(vm, drv_or_store_path, store_override) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let rendered = match format {
        SbomFormat::CycloneDx => format_cyclonedx_json(&doc),
        SbomFormat::Spdx => format_spdx_json(&doc),
        SbomFormat::Table => Ok(format_sbom_table(
            &doc,
            output.is_none() && std::io::stdout().is_terminal(),
        )),
    };

    let text = match rendered {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(out_path) = output {
        if let Err(e) = std::fs::write(out_path, text.as_bytes()) {
            eprintln!("error writing '{}': {e}", out_path.display());
            return ExitCode::FAILURE;
        }
        println!(
            "jix sbom: wrote {} ({} components, {} store paths)",
            out_path.display(),
            doc.components.len(),
            doc.total_store_paths
        );
    } else {
        print!("{text}");
    }
    ExitCode::SUCCESS
}

// ============================================================================
// Live Vulnerability Audit (`jix audit`) via OSV.dev batch API
// ============================================================================

fn parse_osv_severity(vuln: &JsonValue) -> Severity {
    // 1. Check `database_specific.severity` (GitHub / GHSA style: "CRITICAL", "HIGH", "MODERATE", "LOW")
    if let Some(sev_str) = vuln
        .get("database_specific")
        .and_then(|d| d.get("severity"))
        .and_then(JsonValue::as_str)
        && let Ok(s) = Severity::parse(sev_str)
    {
        return s;
    }
    // 2. Check `ecosystem_specific.severity`
    if let Some(sev_str) = vuln
        .get("affected")
        .and_then(JsonValue::as_array)
        .and_then(|a| a.first())
        .and_then(|x| x.get("ecosystem_specific"))
        .and_then(|e| e.get("severity"))
        .and_then(JsonValue::as_str)
        && let Ok(s) = Severity::parse(sev_str)
    {
        return s;
    }
    // 3. Fallback: inspect CVSS score numeric if present
    if let Some(sevs) = vuln.get("severity").and_then(JsonValue::as_array) {
        for s in sevs {
            if let Some(score) = s.get("score").and_then(JsonValue::as_str)
                && let Ok(num) = score.parse::<f64>()
            {
                return if num >= 9.0 {
                    Severity::Critical
                } else if num >= 7.0 {
                    Severity::High
                } else if num >= 4.0 {
                    Severity::Medium
                } else {
                    Severity::Low
                };
            }
        }
    }
    Severity::Unknown
}

fn extract_fixed_version(vuln: &JsonValue, pkg_name: &str) -> Option<String> {
    let affected = vuln.get("affected")?.as_array()?;
    let mut best: Option<String> = None;
    for a in affected {
        let name_matches = a
            .get("package")
            .and_then(|p| p.get("name"))
            .and_then(JsonValue::as_str)
            .is_none_or(|n| n.eq_ignore_ascii_case(pkg_name));
        if !name_matches {
            continue;
        }
        let Some(ranges) = a.get("ranges").and_then(JsonValue::as_array) else {
            continue;
        };
        for r in ranges {
            let Some(events) = r.get("events").and_then(JsonValue::as_array) else {
                continue;
            };
            for ev in events {
                if let Some(fixed) = ev.get("fixed").and_then(JsonValue::as_str)
                    && !fixed.is_empty()
                {
                    best = Some(fixed.to_owned());
                }
            }
        }
    }
    best
}

fn query_osv_batch(components: &[&SbomComponent]) -> Result<Vec<AuditFinding>, String> {
    if components.is_empty() {
        return Ok(Vec::new());
    }

    // Chunk into batches of 500 queries per POST (OSV supports up to 1,000)
    const BATCH_SIZE: usize = 500;
    let mut matched_ids: Vec<(String, String, String, String, String)> = Vec::new(); // (vuln_id, pkg, eco_name, ver, eco)

    for chunk in components.chunks(BATCH_SIZE) {
        let queries: Vec<JsonValue> = chunk
            .iter()
            .map(|c| {
                let eco = c.ecosystem.as_deref().unwrap_or("");
                let name = c.ecosystem_name.as_deref().unwrap_or(&c.pname);
                serde_json::json!({
                    "version": c.version,
                    "package": {
                        "name": name,
                        "ecosystem": eco,
                    }
                })
            })
            .collect();
        let body = serde_json::to_vec(&serde_json::json!({ "queries": queries }))
            .map_err(|e| format!("failed to serialize OSV batch request: {e}"))?;
        let resp = jix_vm::http::post_json(
            "https://api.osv.dev/v1/querybatch",
            &body,
            Some(Duration::from_secs(20)),
        )
        .map_err(|e| format!("OSV.dev query failed: {e}"))?;
        if resp.status != 200 {
            return Err(format!(
                "OSV.dev returned HTTP {}: {}",
                resp.status,
                String::from_utf8_lossy(&resp.body)
            ));
        }
        let parsed: JsonValue = serde_json::from_slice(&resp.body)
            .map_err(|e| format!("invalid OSV.dev batch response: {e}"))?;
        if let Some(results) = parsed.get("results").and_then(JsonValue::as_array) {
            for (comp, res) in chunk.iter().zip(results.iter()) {
                if let Some(vulns) = res.get("vulns").and_then(JsonValue::as_array) {
                    for v in vulns {
                        if let Some(id) = v.get("id").and_then(JsonValue::as_str) {
                            matched_ids.push((
                                id.to_owned(),
                                comp.pname.clone(),
                                comp.ecosystem_name
                                    .clone()
                                    .unwrap_or_else(|| comp.pname.clone()),
                                comp.version.clone(),
                                comp.ecosystem.clone().unwrap_or_else(|| "nix".to_owned()),
                            ));
                        }
                    }
                }
            }
        }
    }

    if matched_ids.is_empty() {
        return Ok(Vec::new());
    }

    // Deduplicate vuln IDs before fetching full details in parallel
    let unique_ids: Vec<String> = matched_ids
        .iter()
        .map(|(id, _, _, _, _)| id.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let details_map: HashMap<String, JsonValue> = unique_ids
        .into_par_iter()
        .filter_map(|id| {
            let url = format!("https://api.osv.dev/v1/vulns/{id}");
            let resp = jix_vm::http::get_bytes(&url, &[], Some(Duration::from_secs(12))).ok()?;
            if resp.status != 200 {
                return None;
            }
            let doc: JsonValue = serde_json::from_slice(&resp.body).ok()?;
            Some((id, doc))
        })
        .collect();

    let mut by_canonical: HashMap<(String, String), AuditFinding> = HashMap::new();

    for (id, pkg, eco_name, ver, eco) in matched_ids {
        let detail = details_map.get(&id);
        let aliases: Vec<String> = detail
            .and_then(|d| d.get("aliases"))
            .and_then(JsonValue::as_array)
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let canonical_id = aliases
            .iter()
            .find(|a| a.starts_with("CVE-"))
            .cloned()
            .unwrap_or_else(|| id.clone());
        let severity = detail.map(parse_osv_severity).unwrap_or(Severity::Unknown);
        let summary = detail
            .and_then(|d| d.get("summary").or_else(|| d.get("details")))
            .and_then(JsonValue::as_str)
            .map(|s| s.lines().next().unwrap_or("").trim().to_owned())
            .unwrap_or_default();
        let fixed_in = detail.and_then(|d| extract_fixed_version(d, &eco_name));
        let reference_url = detail
            .and_then(|d| d.get("references"))
            .and_then(JsonValue::as_array)
            .and_then(|r| r.first())
            .and_then(|r| r.get("url"))
            .and_then(JsonValue::as_str)
            .map(str::to_owned)
            .or_else(|| Some(format!("https://osv.dev/vulnerability/{id}")));

        let candidate = AuditFinding {
            id,
            aliases,
            package: pkg.clone(),
            version: ver,
            ecosystem: eco,
            severity,
            summary,
            fixed_in,
            reference_url,
        };
        let key = (canonical_id, pkg);
        match by_canonical.get_mut(&key) {
            Some(existing) => {
                // Keep the richer entry (higher severity, non-empty summary/fixed_in)
                if candidate.severity > existing.severity {
                    let prev_fixed = existing.fixed_in.take();
                    *existing = candidate;
                    if existing.fixed_in.is_none() {
                        existing.fixed_in = prev_fixed;
                    }
                } else {
                    if existing.fixed_in.is_none() {
                        existing.fixed_in = candidate.fixed_in;
                    }
                    if existing.summary.is_empty() {
                        existing.summary = candidate.summary;
                    }
                }
            }
            None => {
                by_canonical.insert(key, candidate);
            }
        }
    }

    let mut findings: Vec<AuditFinding> = by_canonical.into_values().collect();

    findings.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then_with(|| a.package.cmp(&b.package))
            .then_with(|| a.id.cmp(&b.id))
    });
    Ok(findings)
}

pub fn format_audit_report(report: &AuditReport, use_color: bool) -> String {
    let (bold, dim, red, yellow, cyan, green, reset) = if use_color {
        (
            "\x1b[1m", "\x1b[2m", "\x1b[31m", "\x1b[33m", "\x1b[36m", "\x1b[32m", "\x1b[0m",
        )
    } else {
        ("", "", "", "", "", "", "")
    };

    let mut out = String::new();
    let mode_tag = if report.offline {
        " (offline)"
    } else {
        " (OSV.dev)"
    };
    let _ = writeln!(
        out,
        "{bold}jix audit{reset}{mode_tag}: {} — {} components ({} checked against OSV)",
        report.root_name, report.total_components, report.queried_components
    );

    if report.findings.is_empty() {
        let _ = writeln!(out, "\n  {green}✓ No known vulnerabilities found.{reset}");
        return out;
    }

    let mut counts = [0usize; 5];
    for f in &report.findings {
        counts[f.severity as usize] += 1;
    }
    let _ = writeln!(
        out,
        "  Found {bold}{}{reset} vulnerabilit{}: {red}{} critical{reset}, {red}{} high{reset}, {yellow}{} medium{reset}, {cyan}{} low{reset}, {dim}{} unknown{reset}\n",
        report.findings.len(),
        if report.findings.len() == 1 {
            "y"
        } else {
            "ies"
        },
        counts[Severity::Critical as usize],
        counts[Severity::High as usize],
        counts[Severity::Medium as usize],
        counts[Severity::Low as usize],
        counts[Severity::Unknown as usize],
    );

    let _ = writeln!(
        out,
        "{dim}  {:<9} {:<24} {:<12} {:<20} {:<12} SUMMARY{reset}",
        "SEVERITY", "PACKAGE", "VERSION", "ID", "FIXED IN"
    );
    let _ = writeln!(out, "{dim}  {}{reset}", "-".repeat(110));

    for f in &report.findings {
        let sev_col = match f.severity {
            Severity::Critical | Severity::High => red,
            Severity::Medium => yellow,
            Severity::Low => cyan,
            Severity::Unknown => dim,
        };
        let display_id = f
            .aliases
            .iter()
            .find(|a| a.starts_with("CVE-"))
            .unwrap_or(&f.id);
        let fixed = f.fixed_in.as_deref().unwrap_or("-");
        let _ = writeln!(
            out,
            "  {sev_col}{:<9}{reset} {:<24} {:<12} {:<20} {green}{:<12}{reset} {}",
            f.severity.label(),
            crate::tui_explore::truncate_chars(&f.package, 24),
            crate::tui_explore::truncate_chars(&f.version, 12),
            crate::tui_explore::truncate_chars(display_id, 20),
            crate::tui_explore::truncate_chars(fixed, 12),
            crate::tui_explore::truncate_chars(&f.summary, 48),
        );
    }
    out
}

pub fn run_audit(
    vm: &Vm,
    drv_or_store_path: &str,
    offline: bool,
    fail_on: Option<Severity>,
    json: bool,
    store_override: Option<&str>,
) -> ExitCode {
    let doc = match build_sbom(vm, drv_or_store_path, store_override) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let queryable: Vec<&SbomComponent> = doc
        .components
        .iter()
        .filter(|c| c.ecosystem.is_some() && !c.version.is_empty())
        .collect();

    let findings = if offline {
        Vec::new()
    } else {
        match query_osv_batch(&queryable) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    };

    let report = AuditReport {
        target: doc.root_target,
        root_name: doc.root_name,
        total_components: doc.components.len(),
        queried_components: queryable.len(),
        offline,
        findings,
    };

    if json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error serializing JSON: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        print!(
            "{}",
            format_audit_report(&report, std::io::stdout().is_terminal())
        );
    }

    if let Some(threshold) = fail_on
        && report.findings.iter().any(|f| f.severity >= threshold)
    {
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

/// Resolve an SBOM/audit target path (explicit store path/symlink, auto-resolved `./result`
/// or `/run/current-system`, or evaluated flake/derivation).
pub fn infer_sbom_format(
    explicit: Option<&str>,
    output: Option<&Path>,
) -> Result<SbomFormat, String> {
    if let Some(f) = explicit {
        return SbomFormat::parse(f);
    }
    if let Some(p) = output {
        let s = p.to_string_lossy().to_ascii_lowercase();
        if s.contains("spdx") {
            return Ok(SbomFormat::Spdx);
        }
        return Ok(SbomFormat::CycloneDx);
    }
    if std::io::stdout().is_terminal() {
        Ok(SbomFormat::Table)
    } else {
        Ok(SbomFormat::CycloneDx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nix_package_names_and_multi_outputs() {
        assert_eq!(
            parse_nix_package_name("openssl-3.4.0-bin"),
            ("openssl".into(), "3.4.0".into(), Some("bin".into()))
        );
        assert_eq!(
            parse_nix_package_name("python3.12-urllib3-2.3.0"),
            ("python3.12-urllib3".into(), "2.3.0".into(), None)
        );
        assert_eq!(
            parse_nix_package_name("curl-8.11.1-dev"),
            ("curl".into(), "8.11.1".into(), Some("dev".into()))
        );
        assert_eq!(
            parse_nix_package_name("linux-6.12.5"),
            ("linux".into(), "6.12.5".into(), None)
        );
    }

    #[test]
    fn infers_ecosystems_and_generates_valid_cyclonedx_and_spdx() {
        let (eco, eco_name, purl) = infer_ecosystem_and_purl("python3.12-requests", "2.32.3");
        assert_eq!(eco.as_deref(), Some("PyPI"));
        assert_eq!(eco_name.as_deref(), Some("requests"));
        assert_eq!(purl, "pkg:pypi/requests@2.32.3");

        let (eco2, _, purl2) = infer_ecosystem_and_purl("openssl", "3.4.0");
        assert_eq!(eco2.as_deref(), Some("OSS-Fuzz"));
        assert_eq!(purl2, "pkg:nix/openssl@3.4.0");

        let doc = SbomDocument {
            root_name: "demo-1.0".into(),
            root_target: "/nix/store/aaaa-demo-1.0".into(),
            generated_at_unix: 1700000000,
            total_store_paths: 2,
            total_bytes: 1024,
            components: vec![SbomComponent {
                bom_ref: "nix:openssl@3.4.0".into(),
                pname: "openssl".into(),
                version: "3.4.0".into(),
                purl: "pkg:nix/openssl@3.4.0".into(),
                ecosystem: Some("OSS-Fuzz".into()),
                ecosystem_name: Some("openssl".into()),
                nar_size: 1024,
                store_paths: vec!["/nix/store/bbbb-openssl-3.4.0".into()],
                outputs: vec!["out".into()],
                nar_hashes: vec![],
                depends_on: vec![],
            }],
        };

        let cdx: JsonValue = serde_json::from_str(&format_cyclonedx_json(&doc).unwrap()).unwrap();
        assert_eq!(cdx["bomFormat"], "CycloneDX");
        assert_eq!(cdx["specVersion"], "1.5");
        assert_eq!(cdx["components"].as_array().unwrap().len(), 1);

        let spdx: JsonValue = serde_json::from_str(&format_spdx_json(&doc).unwrap()).unwrap();
        assert_eq!(spdx["spdxVersion"], "SPDX-2.3");
        assert_eq!(spdx["packages"].as_array().unwrap().len(), 1);
    }
}
