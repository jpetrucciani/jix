//! Configuration loader for `/etc/nix/nix.conf`, `~/.config/nix/nix.conf`, `NIX_CONFIG`,
//! plus `jix`-specific `/etc/nix/jix.conf` & `~/.config/jix/jix.conf` (`#![forbid(unsafe_code)]`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Default flake tracked by `jix ,` / `,` and `jix which` (includes custom packages & overlays
/// alongside upstream `nixpkgs`; override with `comma-flake = ...` in `jix.conf` or `JIX_COMMA_FLAKE`).
pub const DEFAULT_COMMA_FLAKE: &str = "github:jpetrucciani/nix";

/// Controls stderr progress output during `nix-daemon` builds and substitutions.
///
/// Configured via `build-progress = ...` in `jix.conf` (or `--option build-progress ...`)
/// and overridden by `JIX_BUILD_PROGRESS` (or `JIX_QUIET=1` as a shorthand for `quiet`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BuildProgressMode {
    /// TTY: live `nom`-style TUI dashboard; non-TTY: clean build & fetch lines (no `.narinfo` spam).
    #[default]
    Auto,
    /// Clean non-TTY line-by-line build & fetch output (no ANSI escapes, no `.narinfo` spam).
    Plain,
    /// Quiet during builds/fetches (still prints errors on failure), plus one compact total summary line.
    Summary,
    /// Quiet during builds/fetches (still prints errors on failure), plus a structured breakdown
    /// (totals, cache hit rate, download bytes/throughput, per-substituter stats, slowest builds/fetches).
    FullSummary,
    /// Completely silent on stderr (only fatal errors reported by the caller).
    Quiet,
    /// Full stream including every `querying info` and `.narinfo` download activity line.
    Verbose,
}

impl BuildProgressMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "plain" => Some(Self::Plain),
            "summary" => Some(Self::Summary),
            "full-summary" | "full_summary" | "full" => Some(Self::FullSummary),
            "quiet" | "none" | "silent" => Some(Self::Quiet),
            "verbose" => Some(Self::Verbose),
            _ => None,
        }
    }
}

/// Unified runtime configuration loaded from `nix.conf` + `jix.conf` + environment variables.
#[derive(Clone, Debug)]
pub struct JixConfig {
    // --- Standard Nix options (from `nix.conf` / `NIX_CONFIG`) ---
    pub store: Option<String>,
    pub system: Option<String>,
    pub nix_path: Vec<String>,
    pub substituters: Vec<String>,
    pub extra_substituters: Vec<String>,
    pub trusted_public_keys: Vec<String>,
    pub extra_trusted_public_keys: Vec<String>,
    pub max_jobs: Option<u64>,
    pub cores: Option<u64>,
    pub keep_going: bool,
    pub print_build_logs: bool,
    pub offline: bool,
    pub refresh: bool,
    pub builders: Option<String>,
    pub flake_registry: Option<String>,
    pub allow_import_from_derivation: bool,
    pub raw_nix_settings: BTreeMap<String, String>,

    // --- `jix`-specific options (from `/etc/nix/jix.conf` & `~/.config/jix/jix.conf`) ---
    pub enable_cache: bool,
    pub enable_l15_cache: bool,
    pub l15_max_bytes: u64,
    pub l15_cache_url: Option<String>,
    pub use_daemon: bool,
    pub metrics_listen: Option<String>,
    pub forward_substituters: bool,
    pub build_progress: BuildProgressMode,
    pub cache_dir: Option<PathBuf>,
    pub default_nixpkgs: Option<PathBuf>,
    pub comma_flake: String,
    pub comma_index_url: Option<String>,
    pub comma_auto_update_days: u64,
}

impl Default for JixConfig {
    fn default() -> Self {
        Self {
            store: None,
            system: None,
            nix_path: Vec::new(),
            substituters: Vec::new(),
            extra_substituters: Vec::new(),
            trusted_public_keys: Vec::new(),
            extra_trusted_public_keys: Vec::new(),
            max_jobs: None,
            cores: None,
            keep_going: false,
            print_build_logs: false,
            offline: false,
            refresh: false,
            builders: None,
            flake_registry: None,
            allow_import_from_derivation: true,
            raw_nix_settings: BTreeMap::new(),
            enable_cache: false,
            enable_l15_cache: true,
            l15_max_bytes: jix_cache::DEFAULT_L15_MAX_BYTES,
            l15_cache_url: None,
            use_daemon: false,
            metrics_listen: None,
            forward_substituters: true,
            build_progress: BuildProgressMode::Auto,
            cache_dir: None,
            default_nixpkgs: None,
            comma_flake: DEFAULT_COMMA_FLAKE.to_owned(),
            comma_index_url: None,
            comma_auto_update_days: 7,
        }
    }
}

impl JixConfig {
    /// Load configuration in standard precedence order (later overrides earlier):
    /// 1. `/etc/nix/nix.conf`
    /// 2. `~/.config/nix/nix.conf`
    /// 3. `NIX_CONFIG` environment variable
    /// 4. `/etc/nix/jix.conf`
    /// 5. `~/.config/jix/jix.conf`
    /// 6. Explicit env vars (`NIX_REMOTE`, `JIX_CACHE_DIR`)
    pub fn load() -> Self {
        let mut cfg = Self::default();
        let home = std::env::var("HOME").ok().map(PathBuf::from);
        let xdg = std::env::var("XDG_CONFIG_HOME")
            .ok()
            .map(PathBuf::from)
            .or_else(|| home.as_ref().map(|h| h.join(".config")));

        cfg.load_nix_conf_file(Path::new("/etc/nix/nix.conf"));
        if let Some(ref dir) = xdg {
            cfg.load_nix_conf_file(&dir.join("nix/nix.conf"));
        }
        if let Ok(env_conf) = std::env::var("NIX_CONFIG") {
            cfg.parse_nix_conf_str(&env_conf, None);
        }

        cfg.load_jix_conf_file(Path::new("/etc/nix/jix.conf"));
        if let Some(ref dir) = xdg {
            cfg.load_jix_conf_file(&dir.join("jix/jix.conf"));
        }

        if let Ok(remote) = std::env::var("NIX_REMOTE")
            && !remote.trim().is_empty()
        {
            cfg.store = Some(remote.trim().to_owned());
        }
        if let Ok(cdir) = std::env::var("JIX_CACHE_DIR")
            && !cdir.trim().is_empty()
        {
            cfg.cache_dir = Some(PathBuf::from(cdir.trim()));
        }
        if let Ok(cf) = std::env::var("JIX_COMMA_FLAKE")
            && !cf.trim().is_empty()
        {
            cfg.comma_flake = cf.trim().to_owned();
        }
        if let Ok(ci) = std::env::var("JIX_COMMA_INDEX_URL")
            && !ci.trim().is_empty()
        {
            cfg.comma_index_url = Some(ci.trim().to_owned());
        }
        if let Ok(l15_url) = std::env::var("JIX_L15_CACHE_URL")
            && !l15_url.trim().is_empty()
        {
            cfg.l15_cache_url = Some(l15_url.trim().to_owned());
        }
        if let Ok(q) = std::env::var("JIX_QUIET")
            && matches!(q.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
        {
            cfg.build_progress = BuildProgressMode::Quiet;
        }
        if let Ok(bp) = std::env::var("JIX_BUILD_PROGRESS")
            && let Some(mode) = BuildProgressMode::parse(&bp)
        {
            cfg.build_progress = mode;
        }
        if let Ok(ml) = std::env::var("JIX_METRICS_LISTEN")
            && !ml.trim().is_empty()
        {
            cfg.metrics_listen = Some(ml.trim().to_owned());
        }

        cfg
    }

    pub fn apply_option(&mut self, k: &str, v: &str) {
        match k {
            "store" => self.store = Some(v.to_owned()),
            "max-jobs" => self.max_jobs = v.parse().ok(),
            "cores" => self.cores = v.parse().ok(),
            "keep-going" => self.keep_going = matches!(v, "true" | "1" | "yes"),
            "print-build-logs" => self.print_build_logs = matches!(v, "true" | "1" | "yes"),
            "offline" => {
                self.offline = matches!(v, "true" | "1" | "yes");
                if self.offline {
                    self.substituters.clear();
                    self.extra_substituters.clear();
                }
            }
            "refresh" => self.refresh = matches!(v, "true" | "1" | "yes"),
            "builders" => self.builders = Some(v.to_owned()),
            "default-nixpkgs" => self.default_nixpkgs = Some(PathBuf::from(v)),
            "comma-flake" => self.comma_flake = v.to_owned(),
            "comma-index-url" => self.comma_index_url = Some(v.to_owned()),
            "comma-auto-update-days" => {
                if let Ok(d) = v.parse::<u64>() {
                    self.comma_auto_update_days = d;
                }
            }
            "use-daemon" => self.use_daemon = matches!(v, "true" | "1" | "yes"),
            "metrics-listen" | "metrics_listen" => {
                self.metrics_listen = if v.trim().is_empty() {
                    None
                } else {
                    Some(v.trim().to_owned())
                };
            }
            "build-progress" | "build_progress" => {
                if let Some(mode) = BuildProgressMode::parse(v) {
                    self.build_progress = mode;
                }
            }
            "enable-cache" | "cache" | "l2-cache" => {
                self.enable_cache = matches!(v, "true" | "1" | "yes");
            }
            "l15-cache" | "bytecode-cache" => {
                self.enable_l15_cache = matches!(v, "true" | "1" | "yes");
            }
            "l15-max-size-mb" => {
                if let Ok(mb) = v.parse::<u64>() {
                    self.l15_max_bytes = mb.saturating_mul(1024 * 1024);
                }
            }
            "l15-cache-url" => {
                self.l15_cache_url = if v.trim().is_empty() {
                    None
                } else {
                    Some(v.trim().to_owned())
                };
            }
            "forward-substituters" | "forward_substituters" | "forward-caches" => {
                self.forward_substituters = matches!(v, "true" | "1" | "yes");
            }
            "extra-substituters" => {
                self.extra_substituters
                    .extend(v.split_whitespace().map(str::to_owned));
            }
            "substituters" => {
                self.substituters = v.split_whitespace().map(str::to_owned).collect();
            }
            "trusted-public-keys" => {
                self.trusted_public_keys = v.split_whitespace().map(str::to_owned).collect();
            }
            "extra-trusted-public-keys" => {
                self.extra_trusted_public_keys
                    .extend(v.split_whitespace().map(str::to_owned));
            }
            _ => {
                self.raw_nix_settings.insert(k.to_owned(), v.to_owned());
            }
        }
    }

    /// Return the directory where Nix-less fetched flake sources are stored (`<cache_dir>/flake-sources`).
    pub fn flake_sources_dir(&self) -> PathBuf {
        self.cache_dir
            .clone()
            .unwrap_or_else(jix_cache::EvalCache::default_cache_dir)
            .join("flake-sources")
    }

    /// Return all effective `substituters` from `nix.conf` / `NIX_CONFIG` / `--option`
    /// (deduped union of `substituters` and `extra-substituters`, skipping empty/`auto`).
    pub fn effective_substituters(&self) -> Vec<String> {
        let mut out = Vec::new();
        for s in self
            .substituters
            .iter()
            .chain(self.extra_substituters.iter())
        {
            let trimmed = s.trim();
            if trimmed.is_empty() || trimmed == "auto" {
                continue;
            }
            if !out.iter().any(|x: &String| x == trimmed) {
                out.push(trimmed.to_owned());
            }
        }
        out
    }

    /// True if local config specifies any substituter beyond `https://cache.nixos.org`
    /// or any extra trusted public key beyond `cache.nixos.org-1:...`.
    pub fn has_custom_substituters(&self) -> bool {
        let has_custom_sub = self.effective_substituters().iter().any(|u| {
            let norm = u.trim_end_matches('/');
            norm != "https://cache.nixos.org" && norm != "http://cache.nixos.org"
        });
        let has_custom_key = self
            .effective_trusted_public_keys()
            .iter()
            .any(|k| !k.starts_with("cache.nixos.org-1:"));
        has_custom_sub || has_custom_key
    }

    /// Return all effective `trusted-public-keys` from `nix.conf` / `NIX_CONFIG` / `--option`,
    /// defaulting to `cache.nixos.org-1` when `trusted-public-keys` was not explicitly overridden.
    pub fn effective_trusted_public_keys(&self) -> Vec<String> {
        let mut keys = if self.trusted_public_keys.is_empty() {
            vec!["cache.nixos.org-1:6NCHdD59X431o0gWypbMrAURkbJ16ZPMQFGspcDShjY=".to_owned()]
        } else {
            self.trusted_public_keys.clone()
        };
        for extra in &self.extra_trusted_public_keys {
            if !keys.contains(extra) {
                keys.push(extra.clone());
            }
        }
        keys
    }

    /// Look up an HTTP access token for `host` (e.g. `"github.com"`, `"gitlab.com"`) from
    /// `nix.conf`'s `access-tokens` / `extra-access-tokens` settings or standard CI env vars.
    pub fn access_token_for_host(&self, host: &str) -> Option<String> {
        for key in ["extra-access-tokens", "access-tokens"] {
            if let Some(val) = self.raw_nix_settings.get(key) {
                for entry in val.split_whitespace() {
                    if let Some((h, tok)) = entry.split_once('=')
                        && h.eq_ignore_ascii_case(host)
                        && !tok.is_empty()
                    {
                        return Some(tok.to_owned());
                    }
                }
            }
        }
        if host.eq_ignore_ascii_case("github.com") {
            for var in ["GITHUB_TOKEN", "GH_TOKEN"] {
                if let Ok(tok) = std::env::var(var)
                    && !tok.trim().is_empty()
                {
                    return Some(tok.trim().to_owned());
                }
            }
        } else if host.eq_ignore_ascii_case("gitlab.com") {
            for var in ["GITLAB_TOKEN", "CI_JOB_TOKEN"] {
                if let Ok(tok) = std::env::var(var)
                    && !tok.trim().is_empty()
                {
                    return Some(tok.trim().to_owned());
                }
            }
        }
        None
    }

    fn load_nix_conf_file(&mut self, path: &Path) {
        if let Ok(text) = std::fs::read_to_string(path) {
            self.parse_nix_conf_str(&text, path.parent());
        }
    }

    fn load_jix_conf_file(&mut self, path: &Path) {
        if let Ok(text) = std::fs::read_to_string(path) {
            self.parse_jix_conf_str(&text);
        }
    }

    pub fn parse_nix_conf_str(&mut self, text: &str, base_dir: Option<&Path>) {
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(inc) = line
                .strip_prefix("include ")
                .or_else(|| line.strip_prefix("!include "))
            {
                let inc_path = Path::new(inc.trim());
                let full = if inc_path.is_absolute() {
                    inc_path.to_path_buf()
                } else if let Some(b) = base_dir {
                    b.join(inc_path)
                } else {
                    inc_path.to_path_buf()
                };
                self.load_nix_conf_file(&full);
                continue;
            }
            let Some((raw_k, raw_v)) = line.split_once('=') else {
                continue;
            };
            let k = raw_k.trim();
            let v = raw_v.trim();
            self.raw_nix_settings.insert(k.to_owned(), v.to_owned());
            match k {
                "store" => self.store = Some(v.to_owned()),
                "system" => self.system = Some(v.to_owned()),
                "nix-path" => {
                    self.nix_path = v.split_whitespace().map(str::to_owned).collect();
                }
                "extra-nix-path" => {
                    self.nix_path
                        .extend(v.split_whitespace().map(str::to_owned));
                }
                "substituters" => {
                    self.substituters = v.split_whitespace().map(str::to_owned).collect();
                }
                "forward-substituters" | "forward_substituters" | "forward-caches" => {
                    self.forward_substituters = matches!(v, "true" | "1" | "yes");
                }
                "extra-substituters" => {
                    self.extra_substituters
                        .extend(v.split_whitespace().map(str::to_owned));
                }
                "trusted-public-keys" => {
                    self.trusted_public_keys = v.split_whitespace().map(str::to_owned).collect();
                }
                "extra-trusted-public-keys" => {
                    self.extra_trusted_public_keys
                        .extend(v.split_whitespace().map(str::to_owned));
                }
                "max-jobs" => {
                    if let Ok(n) = v.parse::<u64>() {
                        self.max_jobs = Some(n);
                    }
                }
                "cores" => {
                    if let Ok(n) = v.parse::<u64>() {
                        self.cores = Some(n);
                    }
                }
                "builders" => self.builders = Some(v.to_owned()),
                "flake-registry" => self.flake_registry = Some(v.to_owned()),
                "allow-import-from-derivation" => {
                    self.allow_import_from_derivation = matches!(v, "true" | "1" | "yes");
                }
                _ => {}
            }
        }
    }

    pub fn parse_jix_conf_str(&mut self, text: &str) {
        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let Some((raw_k, raw_v)) = line.split_once('=') else {
                continue;
            };
            let k = raw_k.trim();
            let v = raw_v.trim();
            match k {
                "cache" | "l2-cache" => self.enable_cache = matches!(v, "true" | "1" | "yes"),
                "l15-cache" | "bytecode-cache" => {
                    self.enable_l15_cache = matches!(v, "true" | "1" | "yes")
                }
                "l15-max-size-mb" => {
                    if let Ok(mb) = v.parse::<u64>() {
                        self.l15_max_bytes = mb.saturating_mul(1024 * 1024);
                    }
                }
                "forward-substituters" | "forward_substituters" | "forward-caches" => {
                    self.forward_substituters = matches!(v, "true" | "1" | "yes");
                }
                "l15-cache-url" => self.l15_cache_url = Some(v.to_owned()),
                "daemon" | "use-daemon" => self.use_daemon = matches!(v, "true" | "1" | "yes"),
                "metrics-listen" | "metrics_listen" => {
                    self.metrics_listen = if v.trim().is_empty() {
                        None
                    } else {
                        Some(v.trim().to_owned())
                    };
                }
                "build-progress" | "build_progress" => {
                    if let Some(mode) = BuildProgressMode::parse(v) {
                        self.build_progress = mode;
                    }
                }
                "cache-dir" => self.cache_dir = Some(PathBuf::from(v)),
                "default-nixpkgs" => self.default_nixpkgs = Some(PathBuf::from(v)),
                "comma-flake" => self.comma_flake = v.to_owned(),
                "comma-index-url" => self.comma_index_url = Some(v.to_owned()),
                "comma-auto-update-days" => {
                    if let Ok(d) = v.parse::<u64>() {
                        self.comma_auto_update_days = d;
                    }
                }
                "store" => self.store = Some(v.to_owned()),
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_nix_and_jix_conf() {
        let mut cfg = JixConfig::default();
        cfg.parse_nix_conf_str(
            r#"
            # standard nix.conf
            substituters = https://cache.nixos.org
            extra-substituters = https://nix-community.cachix.org
            max-jobs = 8
            cores = 4
            store = ssh-ng://builder@remote-host
            allow-import-from-derivation = false
            "#,
            None,
        );
        assert_eq!(cfg.substituters, vec!["https://cache.nixos.org"]);
        assert_eq!(
            cfg.extra_substituters,
            vec!["https://nix-community.cachix.org"]
        );
        assert_eq!(cfg.max_jobs, Some(8));
        assert_eq!(cfg.cores, Some(4));
        assert_eq!(cfg.store.as_deref(), Some("ssh-ng://builder@remote-host"));
        assert!(!cfg.allow_import_from_derivation);

        cfg.parse_jix_conf_str(
            r#"
            cache = true
            default-nixpkgs = /etc/nixpkgs-path
            "#,
        );
        assert!(cfg.enable_cache);
        assert!(cfg.enable_l15_cache);
        assert_eq!(
            cfg.default_nixpkgs,
            Some(PathBuf::from("/etc/nixpkgs-path"))
        );

        cfg.parse_jix_conf_str("l15-cache = false\n");
        assert!(!cfg.enable_l15_cache);
        cfg.apply_option("l15-cache", "true");
        assert!(cfg.enable_l15_cache);
        cfg.apply_option("l15-cache", "false");
        assert!(!cfg.enable_l15_cache);

        assert_eq!(cfg.build_progress, BuildProgressMode::Auto);
        cfg.parse_jix_conf_str("build-progress = full-summary\n");
        assert_eq!(cfg.build_progress, BuildProgressMode::FullSummary);
        cfg.parse_jix_conf_str("build_progress = summary\n");
        assert_eq!(cfg.build_progress, BuildProgressMode::Summary);
        cfg.apply_option("build-progress", "quiet");
        assert_eq!(cfg.build_progress, BuildProgressMode::Quiet);
        assert_eq!(
            BuildProgressMode::parse("full_summary"),
            Some(BuildProgressMode::FullSummary)
        );
        assert_eq!(
            BuildProgressMode::parse("none"),
            Some(BuildProgressMode::Quiet)
        );
        assert_eq!(
            BuildProgressMode::parse("verbose"),
            Some(BuildProgressMode::Verbose)
        );

        assert_eq!(cfg.metrics_listen, None);
        cfg.parse_jix_conf_str("metrics-listen = 127.0.0.1:9191\n");
        assert_eq!(cfg.metrics_listen.as_deref(), Some("127.0.0.1:9191"));
        cfg.apply_option("metrics-listen", "0.0.0.0:9292");
        assert_eq!(cfg.metrics_listen.as_deref(), Some("0.0.0.0:9292"));
        cfg.apply_option("metrics-listen", "");
        assert_eq!(cfg.metrics_listen, None);
    }
}
