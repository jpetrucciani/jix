//! Resident warm Nix evaluator server (`jix daemon` / `jix eval --daemon`).
//!
//! Keeps a persistent `Vm` in RAM with immutable `/nix/store/` `import_cache`,
//! `flake_cache`, `nar_path_cache`, and compiled bytecode hot across CLI invocations.
//! Even brand-new, uncached expressions against `nixpkgs` evaluate in tens of milliseconds
//! instead of re-bootstrapping `nixpkgs` (~850 ms) on every command.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime};

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum DaemonRequest {
    Ping,
    Metrics,
    Shutdown,
    Eval {
        cwd: String,
        target: Option<String>,
        expr: Option<String>,
        strict: bool,
        json: bool,
        raw: bool,
        include: Vec<String>,
        nix_args: Vec<(String, String)>,
        nix_argstrs: Vec<(String, String)>,
        options: Vec<(String, String)>,
        override_inputs: Vec<(String, String)>,
    },
    DevEnv {
        cwd: String,
        resolved_target: String,
        #[serde(default)]
        packages: Vec<String>,
        use_cache: bool,
        store_override: Option<String>,
        include: Vec<String>,
        options: Vec<(String, String)>,
        override_inputs: Vec<(String, String)>,
        #[serde(default)]
        nix_args: Vec<(String, String)>,
        #[serde(default)]
        nix_argstrs: Vec<(String, String)>,
        #[serde(default)]
        impure: bool,
    },
    WatchEval {
        cwd: String,
        target: Option<String>,
        expr: Option<String>,
        strict: bool,
        json: bool,
        raw: bool,
        include: Vec<String>,
        options: Vec<(String, String)>,
        override_inputs: Vec<(String, String)>,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum DaemonResponse {
    Pong {
        pid: u32,
        uptime_secs: u64,
        requests_served: u64,
        chunks_loaded: usize,
        cached_imports: usize,
        cached_flakes: usize,
        rss_mb: f64,
        arena_mb: f64,
        max_rss_mb: u64,
        vm_recycles: u64,
    },
    ShuttingDown,
    EvalResult {
        ok: bool,
        stdout: String,
        stderr: String,
        eval_ms: f64,
    },
    DevEnvResult {
        ok: bool,
        result: Option<crate::devenv::DevEnvResult>,
        stderr: String,
        eval_ms: f64,
    },
    WatchEvalResult {
        ok: bool,
        stdout: String,
        stderr: String,
        eval_ms: f64,
        mutable_paths: Vec<String>,
    },
    Metrics {
        snapshot: DaemonStatsSnapshot,
    },
}

/// Prometheus histogram bucket upper bounds (seconds) for `jixd_eval_duration_seconds`.
pub const EVAL_DURATION_BUCKETS: [f64; 11] = [
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
];
const EVAL_DURATION_BUCKET_LABELS: [&str; 11] = [
    "0.005", "0.01", "0.025", "0.05", "0.1", "0.25", "0.5", "1.0", "2.5", "5.0", "10.0",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestKind {
    Eval,
    DevEnv,
    Watch,
    Ping,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct RequestCountersSnapshot {
    pub eval_ok: u64,
    pub eval_err: u64,
    pub devenv_ok: u64,
    pub devenv_err: u64,
    pub watch_ok: u64,
    pub watch_err: u64,
    pub ping_ok: u64,
    pub ping_err: u64,
    pub total: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct CacheHitsSnapshot {
    pub warm_ram: u64,
    pub l15_bc: u64,
    pub l15_rd: u64,
    pub l2: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct EvalDurationSnapshot {
    pub count: u64,
    pub sum_seconds: f64,
    pub buckets: Vec<(String, u64)>,
}

/// Rich JSON stats snapshot served by `GET /stats` (and `DaemonRequest::Metrics`).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct DaemonStatsSnapshot {
    pub pid: u32,
    pub uptime_seconds: u64,
    #[serde(default)]
    pub metrics_url: Option<String>,
    pub requests_total: RequestCountersSnapshot,
    pub cache_hits_total: CacheHitsSnapshot,
    pub eval_duration_seconds: EvalDurationSnapshot,
    pub vm_recycles_total: u64,
    pub l15_compactions_total: u64,
    pub local_invalidations_total: u64,
    pub rss_bytes: u64,
    pub arena_bytes: u64,
    pub chunks_loaded: u64,
    pub cached_imports: u64,
    pub cached_flakes: u64,
    pub eval_drvs_total: u64,
    pub max_rss_mb: u64,
}

/// Lock-free atomic metrics shared between the `jixd` eval loop and the lightweight
/// Prometheus `/metrics` & `/stats` HTTP server thread.
pub struct DaemonMetrics {
    started: Instant,
    max_rss_mb: u64,
    metrics_url: std::sync::RwLock<Option<String>>,

    req_eval_ok: AtomicU64,
    req_eval_err: AtomicU64,
    req_devenv_ok: AtomicU64,
    req_devenv_err: AtomicU64,
    req_watch_ok: AtomicU64,
    req_watch_err: AtomicU64,
    req_ping_ok: AtomicU64,
    req_ping_err: AtomicU64,

    cache_warm_ram: AtomicU64,
    cache_l15_bc: AtomicU64,
    cache_l15_rd: AtomicU64,
    cache_l2: AtomicU64,

    eval_hist_buckets: [AtomicU64; 11],
    eval_duration_sum_ns: AtomicU64,
    eval_duration_count: AtomicU64,

    vm_recycles_total: AtomicU64,
    l15_compactions_total: AtomicU64,
    local_invalidations_total: AtomicU64,

    rss_bytes: AtomicU64,
    arena_bytes: AtomicU64,
    chunks_loaded: AtomicU64,
    cached_imports: AtomicU64,
    cached_flakes: AtomicU64,
    eval_drvs_total: AtomicU64,
}

impl DaemonMetrics {
    pub fn new(max_rss_mb: u64, metrics_url: Option<String>) -> Self {
        Self {
            started: Instant::now(),
            max_rss_mb,
            metrics_url: std::sync::RwLock::new(metrics_url),
            req_eval_ok: AtomicU64::new(0),
            req_eval_err: AtomicU64::new(0),
            req_devenv_ok: AtomicU64::new(0),
            req_devenv_err: AtomicU64::new(0),
            req_watch_ok: AtomicU64::new(0),
            req_watch_err: AtomicU64::new(0),
            req_ping_ok: AtomicU64::new(0),
            req_ping_err: AtomicU64::new(0),
            cache_warm_ram: AtomicU64::new(0),
            cache_l15_bc: AtomicU64::new(0),
            cache_l15_rd: AtomicU64::new(0),
            cache_l2: AtomicU64::new(0),
            eval_hist_buckets: std::array::from_fn(|_| AtomicU64::new(0)),
            eval_duration_sum_ns: AtomicU64::new(0),
            eval_duration_count: AtomicU64::new(0),
            vm_recycles_total: AtomicU64::new(0),
            l15_compactions_total: AtomicU64::new(0),
            local_invalidations_total: AtomicU64::new(0),
            rss_bytes: AtomicU64::new(current_rss_bytes()),
            arena_bytes: AtomicU64::new(0),
            chunks_loaded: AtomicU64::new(0),
            cached_imports: AtomicU64::new(0),
            cached_flakes: AtomicU64::new(0),
            eval_drvs_total: AtomicU64::new(0),
        }
    }

    pub fn set_metrics_url(&self, url: Option<String>) {
        if let Ok(mut guard) = self.metrics_url.write() {
            *guard = url;
        }
    }

    pub fn metrics_url(&self) -> Option<String> {
        self.metrics_url.read().ok().and_then(|g| g.clone())
    }

    pub fn record_request(&self, kind: RequestKind, ok: bool) {
        let counter = match (kind, ok) {
            (RequestKind::Eval, true) => &self.req_eval_ok,
            (RequestKind::Eval, false) => &self.req_eval_err,
            (RequestKind::DevEnv, true) => &self.req_devenv_ok,
            (RequestKind::DevEnv, false) => &self.req_devenv_err,
            (RequestKind::Watch, true) => &self.req_watch_ok,
            (RequestKind::Watch, false) => &self.req_watch_err,
            (RequestKind::Ping, true) => &self.req_ping_ok,
            (RequestKind::Ping, false) => &self.req_ping_err,
        };
        counter.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_cache_warm_ram(&self) {
        self.cache_warm_ram.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_cache_l15_bc(&self, n: u64) {
        if n > 0 {
            self.cache_l15_bc.fetch_add(n, Ordering::Relaxed);
        }
    }

    pub fn record_cache_l15_rd(&self, n: u64) {
        if n > 0 {
            self.cache_l15_rd.fetch_add(n, Ordering::Relaxed);
        }
    }

    pub fn record_cache_l2(&self) {
        self.cache_l2.fetch_add(1, Ordering::Relaxed);
    }

    pub fn observe_eval_duration(&self, secs: f64) {
        let clamped = if secs.is_finite() && secs >= 0.0 {
            secs
        } else {
            0.0
        };
        for (i, &le) in EVAL_DURATION_BUCKETS.iter().enumerate() {
            if clamped <= le {
                self.eval_hist_buckets[i].fetch_add(1, Ordering::Relaxed);
            }
        }
        let ns = (clamped * 1e9).min(u64::MAX as f64) as u64;
        self.eval_duration_sum_ns.fetch_add(ns, Ordering::Relaxed);
        self.eval_duration_count.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_vm_recycle(&self) {
        self.vm_recycles_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_l15_compaction(&self) {
        self.l15_compactions_total.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_local_invalidation(&self) {
        self.local_invalidations_total
            .fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_eval_drvs(&self, n: u64) {
        if n > 0 {
            self.eval_drvs_total.fetch_add(n, Ordering::Relaxed);
        }
    }

    pub fn update_vm_gauges(
        &self,
        arena_bytes: u64,
        chunks_loaded: u64,
        cached_imports: u64,
        cached_flakes: u64,
    ) {
        self.rss_bytes.store(current_rss_bytes(), Ordering::Relaxed);
        self.arena_bytes.store(arena_bytes, Ordering::Relaxed);
        self.chunks_loaded.store(chunks_loaded, Ordering::Relaxed);
        self.cached_imports.store(cached_imports, Ordering::Relaxed);
        self.cached_flakes.store(cached_flakes, Ordering::Relaxed);
    }

    #[cfg(test)]
    pub fn l15_compactions_total(&self) -> u64 {
        self.l15_compactions_total.load(Ordering::Relaxed)
    }

    pub fn snapshot(&self) -> DaemonStatsSnapshot {
        let live_rss = current_rss_bytes();
        if live_rss > 0 {
            self.rss_bytes.store(live_rss, Ordering::Relaxed);
        }
        let eval_ok = self.req_eval_ok.load(Ordering::Relaxed);
        let eval_err = self.req_eval_err.load(Ordering::Relaxed);
        let devenv_ok = self.req_devenv_ok.load(Ordering::Relaxed);
        let devenv_err = self.req_devenv_err.load(Ordering::Relaxed);
        let watch_ok = self.req_watch_ok.load(Ordering::Relaxed);
        let watch_err = self.req_watch_err.load(Ordering::Relaxed);
        let ping_ok = self.req_ping_ok.load(Ordering::Relaxed);
        let ping_err = self.req_ping_err.load(Ordering::Relaxed);
        let count = self.eval_duration_count.load(Ordering::Relaxed);
        let sum_seconds = self.eval_duration_sum_ns.load(Ordering::Relaxed) as f64 / 1e9;
        let mut buckets = Vec::with_capacity(EVAL_DURATION_BUCKETS.len() + 1);
        for (i, label) in EVAL_DURATION_BUCKET_LABELS.iter().enumerate() {
            buckets.push((
                (*label).to_owned(),
                self.eval_hist_buckets[i].load(Ordering::Relaxed),
            ));
        }
        buckets.push(("+Inf".to_owned(), count));

        DaemonStatsSnapshot {
            pid: std::process::id(),
            uptime_seconds: self.started.elapsed().as_secs(),
            metrics_url: self.metrics_url(),
            requests_total: RequestCountersSnapshot {
                eval_ok,
                eval_err,
                devenv_ok,
                devenv_err,
                watch_ok,
                watch_err,
                ping_ok,
                ping_err,
                total: eval_ok
                    + eval_err
                    + devenv_ok
                    + devenv_err
                    + watch_ok
                    + watch_err
                    + ping_ok
                    + ping_err,
            },
            cache_hits_total: CacheHitsSnapshot {
                warm_ram: self.cache_warm_ram.load(Ordering::Relaxed),
                l15_bc: self.cache_l15_bc.load(Ordering::Relaxed),
                l15_rd: self.cache_l15_rd.load(Ordering::Relaxed),
                l2: self.cache_l2.load(Ordering::Relaxed),
            },
            eval_duration_seconds: EvalDurationSnapshot {
                count,
                sum_seconds,
                buckets,
            },
            vm_recycles_total: self.vm_recycles_total.load(Ordering::Relaxed),
            l15_compactions_total: self.l15_compactions_total.load(Ordering::Relaxed),
            local_invalidations_total: self.local_invalidations_total.load(Ordering::Relaxed),
            rss_bytes: self.rss_bytes.load(Ordering::Relaxed),
            arena_bytes: self.arena_bytes.load(Ordering::Relaxed),
            chunks_loaded: self.chunks_loaded.load(Ordering::Relaxed),
            cached_imports: self.cached_imports.load(Ordering::Relaxed),
            cached_flakes: self.cached_flakes.load(Ordering::Relaxed),
            eval_drvs_total: self.eval_drvs_total.load(Ordering::Relaxed),
            max_rss_mb: self.max_rss_mb,
        }
    }

    /// Render Prometheus text exposition format (`text/plain; version=0.0.4; charset=utf-8`).
    pub fn render_prometheus(&self) -> String {
        let s = self.snapshot();
        let mut out = String::with_capacity(2048);

        let _ = writeln!(
            out,
            "# HELP jixd_requests_total Total jixd requests handled by kind and status."
        );
        let _ = writeln!(out, "# TYPE jixd_requests_total counter");
        let _ = writeln!(
            out,
            "jixd_requests_total{{kind=\"eval\",status=\"ok\"}} {}",
            s.requests_total.eval_ok
        );
        let _ = writeln!(
            out,
            "jixd_requests_total{{kind=\"eval\",status=\"err\"}} {}",
            s.requests_total.eval_err
        );
        let _ = writeln!(
            out,
            "jixd_requests_total{{kind=\"devenv\",status=\"ok\"}} {}",
            s.requests_total.devenv_ok
        );
        let _ = writeln!(
            out,
            "jixd_requests_total{{kind=\"devenv\",status=\"err\"}} {}",
            s.requests_total.devenv_err
        );
        let _ = writeln!(
            out,
            "jixd_requests_total{{kind=\"watch\",status=\"ok\"}} {}",
            s.requests_total.watch_ok
        );
        let _ = writeln!(
            out,
            "jixd_requests_total{{kind=\"watch\",status=\"err\"}} {}",
            s.requests_total.watch_err
        );
        let _ = writeln!(
            out,
            "jixd_requests_total{{kind=\"ping\",status=\"ok\"}} {}",
            s.requests_total.ping_ok
        );
        let _ = writeln!(
            out,
            "jixd_requests_total{{kind=\"ping\",status=\"err\"}} {}",
            s.requests_total.ping_err
        );

        let _ = writeln!(
            out,
            "# HELP jixd_cache_hits_total Total jixd cache hits by tier."
        );
        let _ = writeln!(out, "# TYPE jixd_cache_hits_total counter");
        let _ = writeln!(
            out,
            "jixd_cache_hits_total{{tier=\"warm_ram\"}} {}",
            s.cache_hits_total.warm_ram
        );
        let _ = writeln!(
            out,
            "jixd_cache_hits_total{{tier=\"l15_bc\"}} {}",
            s.cache_hits_total.l15_bc
        );
        let _ = writeln!(
            out,
            "jixd_cache_hits_total{{tier=\"l15_rd\"}} {}",
            s.cache_hits_total.l15_rd
        );
        let _ = writeln!(
            out,
            "jixd_cache_hits_total{{tier=\"l2\"}} {}",
            s.cache_hits_total.l2
        );

        let _ = writeln!(
            out,
            "# HELP jixd_eval_duration_seconds Evaluation request duration in seconds."
        );
        let _ = writeln!(out, "# TYPE jixd_eval_duration_seconds histogram");
        for (le, cnt) in &s.eval_duration_seconds.buckets {
            let _ = writeln!(
                out,
                "jixd_eval_duration_seconds_bucket{{le=\"{le}\"}} {cnt}"
            );
        }
        let _ = writeln!(
            out,
            "jixd_eval_duration_seconds_sum {:.6}",
            s.eval_duration_seconds.sum_seconds
        );
        let _ = writeln!(
            out,
            "jixd_eval_duration_seconds_count {}",
            s.eval_duration_seconds.count
        );

        let _ = writeln!(
            out,
            "# HELP jixd_vm_recycles_total Total VM arena recycles triggered by RSS cap."
        );
        let _ = writeln!(out, "# TYPE jixd_vm_recycles_total counter");
        let _ = writeln!(out, "jixd_vm_recycles_total {}", s.vm_recycles_total);

        let _ = writeln!(
            out,
            "# HELP jixd_l15_compactions_total Total eval.redb compactions performed."
        );
        let _ = writeln!(out, "# TYPE jixd_l15_compactions_total counter");
        let _ = writeln!(
            out,
            "jixd_l15_compactions_total {}",
            s.l15_compactions_total
        );

        let _ = writeln!(
            out,
            "# HELP jixd_local_invalidations_total Total mutable local-file cache invalidations."
        );
        let _ = writeln!(out, "# TYPE jixd_local_invalidations_total counter");
        let _ = writeln!(
            out,
            "jixd_local_invalidations_total {}",
            s.local_invalidations_total
        );

        let _ = writeln!(
            out,
            "# HELP jixd_rss_bytes Current daemon resident set size in bytes."
        );
        let _ = writeln!(out, "# TYPE jixd_rss_bytes gauge");
        let _ = writeln!(out, "jixd_rss_bytes {}", s.rss_bytes);

        let _ = writeln!(
            out,
            "# HELP jixd_arena_bytes Current VM bump-arena allocation size in bytes."
        );
        let _ = writeln!(out, "# TYPE jixd_arena_bytes gauge");
        let _ = writeln!(out, "jixd_arena_bytes {}", s.arena_bytes);

        let _ = writeln!(
            out,
            "# HELP jixd_chunks_loaded Number of compiled bytecode chunks resident in VM RAM."
        );
        let _ = writeln!(out, "# TYPE jixd_chunks_loaded gauge");
        let _ = writeln!(out, "jixd_chunks_loaded {}", s.chunks_loaded);

        let _ = writeln!(
            out,
            "# HELP jixd_cached_imports Number of evaluated import entries cached in VM RAM."
        );
        let _ = writeln!(out, "# TYPE jixd_cached_imports gauge");
        let _ = writeln!(out, "jixd_cached_imports {}", s.cached_imports);

        let _ = writeln!(
            out,
            "# HELP jixd_cached_flakes Number of evaluated flakes cached in VM RAM."
        );
        let _ = writeln!(out, "# TYPE jixd_cached_flakes gauge");
        let _ = writeln!(out, "jixd_cached_flakes {}", s.cached_flakes);

        let _ = writeln!(
            out,
            "# HELP jixd_uptime_seconds Elapsed uptime of the jixd process in seconds."
        );
        let _ = writeln!(out, "# TYPE jixd_uptime_seconds gauge");
        let _ = writeln!(out, "jixd_uptime_seconds {}", s.uptime_seconds);

        let _ = writeln!(
            out,
            "# HELP jixd_eval_drvs_total Total derivations evaluated across daemon requests."
        );
        let _ = writeln!(out, "# TYPE jixd_eval_drvs_total counter");
        let _ = writeln!(out, "jixd_eval_drvs_total {}", s.eval_drvs_total);

        out
    }

    pub fn render_stats_json(&self) -> String {
        serde_json::to_string_pretty(&self.snapshot()).unwrap_or_else(|_| "{}".to_owned())
    }
}

/// Lightweight stdlib-only HTTP server thread exposing `/metrics`, `/stats`, and `/healthz`.
pub struct MetricsHttpServer {
    stop: Arc<AtomicBool>,
    #[allow(dead_code)]
    bound_addr: String,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl MetricsHttpServer {
    pub fn start(listen_addr: &str, metrics: Arc<DaemonMetrics>) -> Result<Self, String> {
        let listener = TcpListener::bind(listen_addr)
            .map_err(|e| format!("failed to bind metrics listener '{listen_addr}': {e}"))?;
        let bound_addr = listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| listen_addr.to_owned());
        metrics.set_metrics_url(Some(format!("http://{bound_addr}/metrics")));
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("failed to configure metrics listener: {e}"))?;

        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("jixd-metrics".to_owned())
            .spawn(move || {
                while !stop_bg.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let _ = stream.set_nonblocking(false);
                            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                            let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                            handle_metrics_http_conn(stream, &metrics);
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(25));
                        }
                        Err(_) => {
                            std::thread::sleep(Duration::from_millis(25));
                        }
                    }
                }
            })
            .map_err(|e| format!("failed to spawn jixd metrics thread: {e}"))?;

        Ok(Self {
            stop,
            bound_addr,
            thread: Some(thread),
        })
    }

    #[allow(dead_code)]
    pub fn bound_addr(&self) -> &str {
        &self.bound_addr
    }
}

impl Drop for MetricsHttpServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
    }
}

fn handle_metrics_http_conn(mut stream: TcpStream, metrics: &DaemonMetrics) {
    let Ok(cloned) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(cloned);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).is_err() || req_line.trim().is_empty() {
        return;
    }
    // Drain request headers up to blank line (bounded to avoid slowloris/unbounded reads).
    for _ in 0..64 {
        let mut hdr = String::new();
        match reader.read_line(&mut hdr) {
            Ok(0) | Err(_) => break,
            Ok(_) if hdr == "\r\n" || hdr == "\n" => break,
            Ok(_) => {}
        }
    }

    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_target = parts.next().unwrap_or("");
    let path = raw_target.split('?').next().unwrap_or(raw_target);

    let (status, content_type, body) = if method != "GET" && method != "HEAD" {
        (
            "405 Method Not Allowed",
            "text/plain; charset=utf-8",
            "method not allowed\n".to_owned(),
        )
    } else {
        match path {
            "/metrics" => (
                "200 OK",
                "text/plain; version=0.0.4; charset=utf-8",
                metrics.render_prometheus(),
            ),
            "/stats" | "/stats.json" => (
                "200 OK",
                "application/json; charset=utf-8",
                metrics.render_stats_json(),
            ),
            "/healthz" => ("200 OK", "text/plain; charset=utf-8", "ok\n".to_owned()),
            _ => (
                "404 Not Found",
                "text/plain; charset=utf-8",
                "not found\n".to_owned(),
            ),
        }
    };

    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    if method != "HEAD" {
        let _ = stream.write_all(body.as_bytes());
    }
    let _ = stream.flush();
}

/// Read current process resident set size (RSS) in bytes from `/proc/self/status` on Linux.
pub fn current_rss_bytes() -> u64 {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:")
                && let Some(kb_str) = rest.split_whitespace().next()
                && let Ok(kb) = kb_str.parse::<u64>()
            {
                return kb.saturating_mul(1024);
            }
        }
    }
    0
}

/// Read current process resident set size (RSS) in MiB from `/proc/self/status` on Linux.
pub fn current_rss_mb() -> f64 {
    current_rss_bytes() as f64 / (1024.0 * 1024.0)
}

pub fn default_socket_path() -> PathBuf {
    if let Ok(p) = std::env::var("JIX_DAEMON_SOCKET") {
        return PathBuf::from(p);
    }
    let cache = jix_cache::EvalCache::default_path();
    let dir = cache.parent().unwrap_or_else(|| Path::new("/tmp"));
    dir.join("jixd.sock")
}

/// Fast filesystem stat fingerprint used by `jixd` to keep local workspace `flake_cache`
/// and `import_cache` entries warm in RAM across requests whenever zero mutable files changed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct MutableStamp {
    exists: bool,
    is_dir: bool,
    len: u64,
    modified: Option<SystemTime>,
    dir_entries_hash: u64,
}

type DaemonEnvKey = (Vec<(String, String)>, Vec<(String, String)>, Vec<String>);

#[derive(Default, Debug)]
pub(crate) struct MutableCacheState {
    stamps: HashMap<PathBuf, MutableStamp>,
    last_env_key: Option<DaemonEnvKey>,
    /// Set if a large mutable directory tree (> 512 entries) was hashed into `nar_path_cache`,
    /// forcing a conservative mutable cache clear on the next request to guarantee zero staleness.
    tainted_large_dir: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum MutableCacheAction {
    /// Zero tracked mutable files changed and env matches: keep all mutable caches warm.
    ReuseAll,
    /// Only a subset of tracked mutable files changed: selectively evict only these paths.
    EvictPaths(Vec<PathBuf>),
    /// Env changed, large-dir tainted, or no prior stamps: evict all mutable entries.
    ResetAll,
}

impl MutableCacheState {
    pub(crate) fn clear(&mut self) {
        self.stamps.clear();
        self.last_env_key = None;
        self.tainted_large_dir = false;
    }

    pub(crate) fn remove_paths(&mut self, paths: &[PathBuf]) {
        for p in paths {
            self.stamps.remove(p);
        }
    }

    pub(crate) fn has_stamps(&self) -> bool {
        !self.stamps.is_empty()
    }

    pub(crate) fn stamp_path(path: &Path) -> MutableStamp {
        match std::fs::metadata(path) {
            Ok(meta) => {
                let is_dir = meta.is_dir();
                let dir_entries_hash = if is_dir {
                    let mut names = Vec::new();
                    if let Ok(rd) = std::fs::read_dir(path) {
                        for entry in rd.flatten() {
                            names.push(entry.file_name().to_string_lossy().into_owned());
                        }
                    }
                    names.sort_unstable();
                    let mut hasher = std::collections::hash_map::DefaultHasher::new();
                    names.hash(&mut hasher);
                    hasher.finish()
                } else {
                    0
                };
                MutableStamp {
                    exists: true,
                    is_dir,
                    len: meta.len(),
                    modified: meta.modified().ok(),
                    dir_entries_hash,
                }
            }
            Err(_) => MutableStamp {
                exists: false,
                is_dir: false,
                len: 0,
                modified: None,
                dir_entries_hash: 0,
            },
        }
    }

    pub(crate) fn check_and_diff(&self, env_key: &DaemonEnvKey) -> MutableCacheAction {
        if self.tainted_large_dir
            || self.stamps.is_empty()
            || self.last_env_key.as_ref() != Some(env_key)
        {
            return MutableCacheAction::ResetAll;
        }
        let mut changed = Vec::new();
        for (path, prev) in &self.stamps {
            if Self::stamp_path(path) != *prev {
                changed.push(path.clone());
            }
        }
        if changed.is_empty() {
            MutableCacheAction::ReuseAll
        } else {
            MutableCacheAction::EvictPaths(changed)
        }
    }

    #[cfg(test)]
    pub(crate) fn can_reuse(&self, env_key: &DaemonEnvKey) -> bool {
        matches!(self.check_and_diff(env_key), MutableCacheAction::ReuseAll)
    }

    pub(crate) fn record_paths(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        for p in paths {
            if p.starts_with("/nix/store/") || p.as_os_str().is_empty() {
                continue;
            }
            self.stamps
                .entry(p.clone())
                .or_insert_with(|| Self::stamp_path(&p));
        }
    }

    /// Track mutable paths cached in `nar_path_cache` (recursively stamping small directories
    /// up to 512 entries, or tainting if a huge directory tree was hashed).
    pub(crate) fn record_nar_paths(&mut self, paths: impl IntoIterator<Item = PathBuf>) {
        const MAX_DIR_ENTRIES: usize = 512;
        for root in paths {
            if root.starts_with("/nix/store/") || root.as_os_str().is_empty() {
                continue;
            }
            let st = Self::stamp_path(&root);
            let is_dir = st.is_dir;
            self.stamps.entry(root.clone()).or_insert(st);
            if is_dir {
                let mut stack = vec![root];
                let mut seen = 0usize;
                while let Some(dir) = stack.pop() {
                    let Ok(rd) = std::fs::read_dir(&dir) else {
                        self.tainted_large_dir = true;
                        return;
                    };
                    for entry in rd.flatten() {
                        seen += 1;
                        if seen > MAX_DIR_ENTRIES {
                            self.tainted_large_dir = true;
                            return;
                        }
                        let p = entry.path();
                        let s = Self::stamp_path(&p);
                        if s.is_dir {
                            stack.push(p.clone());
                        }
                        self.stamps.entry(p).or_insert(s);
                    }
                }
            }
        }
    }

    pub(crate) fn set_env_key(&mut self, env_key: DaemonEnvKey) {
        self.last_env_key = Some(env_key);
    }
}

#[cfg(unix)]
pub mod unix {
    use super::*;
    use std::os::unix::net::{UnixListener, UnixStream};
    use std::process::{Command, Stdio};

    use jix_cache::EvalCache;
    use jix_vm::{JixConfig, Vm, eval_installable, parse_installable};

    fn sync_vm_gauges(vm: &Vm, metrics: &DaemonMetrics) {
        let hs = vm.heap.stats();
        metrics.update_vm_gauges(
            hs.arena_bytes as u64,
            vm.chunks.len() as u64,
            vm.cached_import_count() as u64,
            vm.cached_flake_count() as u64,
        );
    }

    fn flush_and_compact_eval_cache(
        vm_slot: &mut Option<Vm>,
        cache_path: &Path,
        enable_l15_cache: bool,
        metrics: &DaemonMetrics,
    ) {
        if let Some(mut old_vm) = vm_slot.take() {
            if enable_l15_cache && let Ok(db) = EvalCache::open(cache_path) {
                old_vm.flush_l15_cache(&db);
            }
            // Drop `Vm` before opening for compaction so `L15Reader` releases its `redb` handle.
            drop(old_vm);
        }
        if cache_path.exists()
            && let Ok(db) = EvalCache::open(cache_path)
            && db.compact_db().is_ok()
        {
            metrics.record_l15_compaction();
        }
    }

    pub fn send_request(sock: &Path, req: &DaemonRequest) -> Result<DaemonResponse, String> {
        send_request_inner(sock, req, None)
    }

    pub fn send_request_with_timeout(
        sock: &Path,
        req: &DaemonRequest,
        timeout: Duration,
    ) -> Result<DaemonResponse, String> {
        send_request_inner(sock, req, Some(timeout))
    }

    fn send_request_inner(
        sock: &Path,
        req: &DaemonRequest,
        timeout: Option<Duration>,
    ) -> Result<DaemonResponse, String> {
        let mut stream =
            UnixStream::connect(sock).map_err(|e| format!("cannot connect to jixd: {e}"))?;
        if let Some(t) = timeout {
            let _ = stream.set_read_timeout(Some(t));
            let _ = stream.set_write_timeout(Some(t));
        }
        let line = serde_json::to_string(req).map_err(|e| e.to_string())?;
        stream
            .write_all(line.as_bytes())
            .and_then(|_| stream.write_all(b"\n"))
            .and_then(|_| stream.flush())
            .map_err(|e| format!("write to jixd failed: {e}"))?;

        let mut reader = BufReader::new(stream);
        let mut resp_line = String::new();
        reader
            .read_line(&mut resp_line)
            .map_err(|e| format!("read from jixd failed: {e}"))?;
        serde_json::from_str(&resp_line).map_err(|e| format!("invalid jixd response: {e}"))
    }

    /// Ensure `jixd` is running, auto-spawning a detached background daemon if needed.
    pub fn ensure_daemon_running(sock: &Path) -> Result<(), String> {
        if send_request(sock, &DaemonRequest::Ping).is_ok() {
            return Ok(());
        }
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let mut cmd = Command::new(exe);
        cmd.args(["daemon", "start", "--foreground", "--socket"])
            .arg(sock)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd.spawn()
            .map_err(|e| format!("failed to auto-spawn jix daemon: {e}"))?;

        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if send_request(sock, &DaemonRequest::Ping).is_ok() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        Err(format!(
            "timed out waiting for jix daemon at '{}'",
            sock.display()
        ))
    }

    /// Fire-and-forget non-blocking auto-start for `jix lsp`.
    /// Checks socket connectability in ~10 µs (safe even while an existing daemon is busy warming
    /// a flake) and spawns `jix daemon start --foreground --idle-timeout <secs>` if none is listening.
    /// Returns `true` if a new daemon was spawned.
    pub fn spawn_daemon_background(
        sock: &Path,
        prewarm_flake: Option<&str>,
        idle_timeout_secs: u64,
    ) -> bool {
        if sock.exists() && UnixStream::connect(sock).is_ok() {
            return false;
        }
        let Ok(exe) = std::env::current_exe() else {
            return false;
        };
        let mut cmd = Command::new(exe);
        cmd.args([
            "daemon",
            "start",
            "--foreground",
            "--idle-timeout",
            &idle_timeout_secs.to_string(),
            "--socket",
        ])
        .arg(sock);
        if let Some(fref) = prewarm_flake {
            cmd.args(["--prewarm-flake", fref]);
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        match cmd.spawn() {
            Ok(mut child) => {
                // Reap the child in the background so idle-exiting daemons never linger as
                // `<defunct>` zombies while `jix lsp` stays open.
                let _ = std::thread::Builder::new()
                    .name("jixd-reaper".to_owned())
                    .spawn(move || {
                        let _ = child.wait();
                    });
                true
            }
            Err(_) => false,
        }
    }

    /// Run the resident eval daemon loop in the foreground (backward-compatible entrypoint;
    /// honors `metrics-listen` from `jix.conf` / `JIX_METRICS_LISTEN`).
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn run_server(
        sock: &Path,
        prewarm: bool,
        prewarm_flake: Option<String>,
        max_rss_mb: u64,
        idle_timeout_secs: u64,
        cache_path: &Path,
        apply_overrides_fn: impl Fn(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
        apply_includes_fn: impl Fn(&mut Vm, Vec<String>),
        apply_args_fn: impl Fn(
            &mut Vm,
            jix_value::Value,
            &[(String, String)],
            &[(String, String)],
        ) -> Result<jix_value::Value, jix_vm::EvalError>,
        extract_drv_fn: impl Fn(
            &mut Vm,
            jix_value::Value,
        ) -> Result<(String, String, Option<String>), String>,
    ) -> Result<(), String> {
        run_server_with_metrics(
            sock,
            prewarm,
            prewarm_flake,
            max_rss_mb,
            idle_timeout_secs,
            None,
            cache_path,
            apply_overrides_fn,
            apply_includes_fn,
            apply_args_fn,
            extract_drv_fn,
        )
    }

    /// Run the resident eval daemon loop in the foreground with an optional explicit
    /// `--metrics-listen <addr>` override (takes precedence over `jix.conf` / `JIX_METRICS_LISTEN`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_server_with_metrics(
        sock: &Path,
        prewarm: bool,
        prewarm_flake: Option<String>,
        max_rss_mb: u64,
        idle_timeout_secs: u64,
        metrics_listen: Option<String>,
        cache_path: &Path,
        apply_overrides_fn: impl Fn(&mut Vm, Option<&str>, &[(String, String)], &[(String, String)]),
        apply_includes_fn: impl Fn(&mut Vm, Vec<String>),
        apply_args_fn: impl Fn(
            &mut Vm,
            jix_value::Value,
            &[(String, String)],
            &[(String, String)],
        ) -> Result<jix_value::Value, jix_vm::EvalError>,
        extract_drv_fn: impl Fn(
            &mut Vm,
            jix_value::Value,
        ) -> Result<(String, String, Option<String>), String>,
    ) -> Result<(), String> {
        if let Some(parent) = sock.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if sock.exists() {
            if send_request(sock, &DaemonRequest::Ping).is_ok() {
                return Err(format!(
                    "jix daemon is already running at '{}'",
                    sock.display()
                ));
            }
            let _ = std::fs::remove_file(sock);
        }

        let listener = UnixListener::bind(sock)
            .map_err(|e| format!("failed to bind '{}': {e}", sock.display()))?;
        if idle_timeout_secs > 0 {
            let _ = listener.set_nonblocking(true);
        }
        let started = Instant::now();
        let mut requests_served: u64 = 0;
        let mut vm_recycles: u64 = 0;
        let mut mutable_cache = MutableCacheState::default();

        let cfg = JixConfig::load();
        let effective_metrics_listen = metrics_listen.or_else(|| cfg.metrics_listen.clone());
        let metrics = Arc::new(DaemonMetrics::new(max_rss_mb, None));
        let _metrics_server = effective_metrics_listen.as_deref().and_then(|addr| {
            match MetricsHttpServer::start(addr, Arc::clone(&metrics)) {
                Ok(srv) => Some(srv),
                Err(e) => {
                    eprintln!("warning: {e}");
                    None
                }
            }
        });

        let make_fresh_vm =
            |do_prewarm: bool, flake_opt: Option<&str>, mcache: &mut MutableCacheState| -> Vm {
                mcache.clear();
                let mut v = Vm::new();
                if let Ok(db) = EvalCache::open(cache_path)
                    && cfg.enable_l15_cache
                {
                    v.attach_l15_cache(&db);
                    if do_prewarm && let Some(np) = v.default_nixpkgs_path() {
                        let expr = format!("import {} {{}}", np.display());
                        let _ = v.eval_str(&expr);
                        v.flush_l15_cache(&db);
                        v.attach_l15_cache(&db);
                    }
                }
                if let Some(fref) = flake_opt {
                    v.enable_vfs_tracing();
                    if let Some(inst) = parse_installable(fref) {
                        let _ = eval_installable(&mut v, &inst, false);
                    } else {
                        let _ = jix_vm::eval_flake(&mut v, fref, jix_syntax::Span::default(), 0);
                    }
                    if let Some(vfs) = v.take_vfs_trace() {
                        mcache.record_paths(crate::watch::collect_mutable_paths(&vfs));
                        mcache.record_nar_paths(v.mutable_nar_paths());
                        mcache.set_env_key((Vec::new(), Vec::new(), Vec::new()));
                    }
                    if let Ok(db) = EvalCache::open(cache_path)
                        && cfg.enable_l15_cache
                    {
                        v.flush_l15_cache(&db);
                    }
                }
                v
            };
        let mut vm_slot = Some(make_fresh_vm(
            prewarm,
            prewarm_flake.as_deref(),
            &mut mutable_cache,
        ));
        if let Some(ref vm) = vm_slot {
            sync_vm_gauges(vm, &metrics);
        }
        let mut last_activity = Instant::now();

        loop {
            let stream = match listener.accept() {
                Ok((s, _)) => {
                    let _ = s.set_nonblocking(false);
                    s
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if idle_timeout_secs > 0
                        && last_activity.elapsed() >= Duration::from_secs(idle_timeout_secs)
                    {
                        flush_and_compact_eval_cache(
                            &mut vm_slot,
                            cache_path,
                            cfg.enable_l15_cache,
                            &metrics,
                        );
                        let _ = std::fs::remove_file(sock);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(250));
                    continue;
                }
                Err(_) => continue,
            };
            last_activity = Instant::now();
            let mut reader = BufReader::new(match stream.try_clone() {
                Ok(s) => s,
                Err(_) => continue,
            });
            let mut line = String::new();
            if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
                continue;
            }
            let req: DaemonRequest = match serde_json::from_str(&line) {
                Ok(r) => r,
                Err(_) => continue,
            };

            let mut writer = stream;
            let vm = vm_slot.as_mut().expect("daemon VM initialized");
            let mut should_recycle = false;
            match req {
                DaemonRequest::Ping => {
                    metrics.record_request(RequestKind::Ping, true);
                    sync_vm_gauges(vm, &metrics);
                    let hs = vm.heap.stats();
                    let resp = DaemonResponse::Pong {
                        pid: std::process::id(),
                        uptime_secs: started.elapsed().as_secs(),
                        requests_served,
                        chunks_loaded: vm.chunks.len(),
                        cached_imports: vm.cached_import_count(),
                        cached_flakes: vm.cached_flake_count(),
                        rss_mb: current_rss_mb(),
                        arena_mb: hs.arena_bytes as f64 / (1024.0 * 1024.0),
                        max_rss_mb,
                        vm_recycles,
                    };
                    if let Ok(s) = serde_json::to_string(&resp) {
                        let _ = writeln!(writer, "{s}");
                    }
                }
                DaemonRequest::Metrics => {
                    metrics.record_request(RequestKind::Ping, true);
                    sync_vm_gauges(vm, &metrics);
                    let resp = DaemonResponse::Metrics {
                        snapshot: metrics.snapshot(),
                    };
                    if let Ok(s) = serde_json::to_string(&resp) {
                        let _ = writeln!(writer, "{s}");
                    }
                }
                DaemonRequest::Shutdown => {
                    let _ = writeln!(
                        writer,
                        "{}",
                        serde_json::to_string(&DaemonResponse::ShuttingDown).unwrap_or_default()
                    );
                    flush_and_compact_eval_cache(
                        &mut vm_slot,
                        cache_path,
                        cfg.enable_l15_cache,
                        &metrics,
                    );
                    let _ = std::fs::remove_file(sock);
                    break;
                }
                DaemonRequest::Eval {
                    cwd,
                    target,
                    expr,
                    strict,
                    json,
                    raw,
                    include,
                    nix_args,
                    nix_argstrs,
                    options,
                    override_inputs,
                } => {
                    requests_served += 1;
                    let t0 = Instant::now();
                    let env_key = (options.clone(), override_inputs.clone(), include.clone());
                    match mutable_cache.check_and_diff(&env_key) {
                        MutableCacheAction::ReuseAll => {
                            vm.reset_for_next_request_keep_mutable(PathBuf::from(&cwd));
                            metrics.record_cache_warm_ram();
                        }
                        MutableCacheAction::EvictPaths(changed) => {
                            vm.reset_for_next_request_evict_paths(PathBuf::from(&cwd), &changed);
                            mutable_cache.remove_paths(&changed);
                            metrics.record_local_invalidation();
                        }
                        MutableCacheAction::ResetAll => {
                            let had_stamps = mutable_cache.has_stamps();
                            vm.reset_for_next_request(PathBuf::from(&cwd));
                            mutable_cache.clear();
                            if had_stamps {
                                metrics.record_local_invalidation();
                            }
                        }
                    }
                    mutable_cache.set_env_key(env_key);
                    apply_overrides_fn(vm, None, &options, &override_inputs);
                    apply_includes_fn(vm, include);
                    vm.enable_vfs_tracing();

                    let val_res = if let Some(ref e) = expr {
                        vm.eval_str(e)
                    } else if let Some(ref t) = target {
                        if let Some(inst) = parse_installable(t) {
                            eval_installable(vm, &inst, false)
                        } else {
                            let p = Path::new(t);
                            let full = if p.is_absolute() {
                                p.to_path_buf()
                            } else {
                                PathBuf::from(&cwd).join(p)
                            };
                            vm.eval_file(&full)
                        }
                    } else {
                        vm.eval_file(&PathBuf::from(&cwd).join("default.nix"))
                    }
                    .and_then(|v| apply_args_fn(vm, v, &nix_args, &nix_argstrs));

                    let resp = match val_res {
                        Err(e) => DaemonResponse::EvalResult {
                            ok: false,
                            stdout: String::new(),
                            stderr: format!("error: {e}\n"),
                            eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        },
                        Ok(val) => {
                            if raw {
                                if let Some((sid, _)) = vm.heap.get_string(val, &vm.interner) {
                                    DaemonResponse::EvalResult {
                                        ok: true,
                                        stdout: vm.interner.resolve(sid).to_owned(),
                                        stderr: String::new(),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                    }
                                } else {
                                    DaemonResponse::EvalResult {
                                        ok: false,
                                        stdout: String::new(),
                                        stderr: "error: `--raw` requires a string result\n"
                                            .to_owned(),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                    }
                                }
                            } else {
                                let formatted = if json {
                                    vm.format_json(val)
                                } else {
                                    vm.format_value(val, strict)
                                };
                                match formatted {
                                    Ok(s) => DaemonResponse::EvalResult {
                                        ok: true,
                                        stdout: format!("{s}\n"),
                                        stderr: String::new(),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                    },
                                    Err(e) => DaemonResponse::EvalResult {
                                        ok: false,
                                        stdout: String::new(),
                                        stderr: format!("error: {e}\n"),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                    },
                                }
                            }
                        }
                    };
                    let ok = matches!(resp, DaemonResponse::EvalResult { ok: true, .. });
                    metrics.record_request(RequestKind::Eval, ok);
                    metrics.observe_eval_duration(t0.elapsed().as_secs_f64());
                    metrics.record_cache_l15_bc(vm.profile.l15_bc_hits as u64);
                    metrics.record_cache_l15_rd(vm.profile.l15_rd_hits as u64);
                    metrics.record_eval_drvs(vm.profile.drv_calls as u64);
                    if let Some(vfs) = vm.take_vfs_trace() {
                        mutable_cache.record_paths(crate::watch::collect_mutable_paths(&vfs));
                    }
                    mutable_cache.record_nar_paths(vm.mutable_nar_paths());
                    sync_vm_gauges(vm, &metrics);
                    if let Ok(s) = serde_json::to_string(&resp) {
                        let _ = writeln!(writer, "{s}");
                    }
                    should_recycle = max_rss_mb > 0 && current_rss_mb() >= max_rss_mb as f64;
                }
                DaemonRequest::DevEnv {
                    cwd,
                    resolved_target,
                    packages,
                    use_cache,
                    store_override,
                    include,
                    options,
                    override_inputs,
                    nix_args,
                    nix_argstrs,
                    impure,
                } => {
                    requests_served += 1;
                    let t0 = Instant::now();
                    let cwd_path = PathBuf::from(&cwd);
                    let had_stamps = mutable_cache.has_stamps();
                    mutable_cache.clear();
                    if had_stamps {
                        metrics.record_local_invalidation();
                    }
                    vm.reset_for_next_request(cwd_path.clone());
                    apply_overrides_fn(vm, store_override.as_deref(), &options, &override_inputs);
                    apply_includes_fn(vm, include.clone());
                    vm.allow_impure = impure;
                    vm.enable_vfs_tracing();

                    let resp = match crate::devenv::compute_dev_env_in_vm(
                        vm,
                        &cwd_path,
                        &resolved_target,
                        &packages,
                        &nix_args,
                        &nix_argstrs,
                        cache_path,
                        store_override.as_deref(),
                        false,
                        &extract_drv_fn,
                    ) {
                        Ok(result) => {
                            if result.from_cache {
                                metrics.record_cache_l2();
                            }
                            if use_cache
                                && let Some(vfs) = vm.take_vfs_trace()
                                && let Ok(db) = EvalCache::open(cache_path)
                            {
                                let key = crate::devenv::make_dev_env_cache_key(
                                    &resolved_target,
                                    &packages,
                                    &options,
                                    &override_inputs,
                                    &include,
                                    &nix_args,
                                    &nix_argstrs,
                                    impure,
                                );
                                crate::devenv::commit_cached_dev_env(&db, &key, &result, vfs);
                            }
                            DaemonResponse::DevEnvResult {
                                ok: true,
                                result: Some(result),
                                stderr: String::new(),
                                eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                            }
                        }
                        Err(e) => DaemonResponse::DevEnvResult {
                            ok: false,
                            result: None,
                            stderr: format!("error: {e}\n"),
                            eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                        },
                    };
                    let ok = matches!(resp, DaemonResponse::DevEnvResult { ok: true, .. });
                    metrics.record_request(RequestKind::DevEnv, ok);
                    metrics.observe_eval_duration(t0.elapsed().as_secs_f64());
                    metrics.record_cache_l15_bc(vm.profile.l15_bc_hits as u64);
                    metrics.record_cache_l15_rd(vm.profile.l15_rd_hits as u64);
                    metrics.record_eval_drvs(vm.profile.drv_calls as u64);
                    sync_vm_gauges(vm, &metrics);
                    if let Ok(s) = serde_json::to_string(&resp) {
                        let _ = writeln!(writer, "{s}");
                    }
                    should_recycle = max_rss_mb > 0 && current_rss_mb() >= max_rss_mb as f64;
                }
                DaemonRequest::WatchEval {
                    cwd,
                    target,
                    expr,
                    strict,
                    json,
                    raw,
                    include,
                    options,
                    override_inputs,
                } => {
                    requests_served += 1;
                    let t0 = Instant::now();
                    let env_key = (options.clone(), override_inputs.clone(), include.clone());
                    match mutable_cache.check_and_diff(&env_key) {
                        MutableCacheAction::ReuseAll => {
                            vm.reset_for_next_request_keep_mutable(PathBuf::from(&cwd));
                            metrics.record_cache_warm_ram();
                        }
                        MutableCacheAction::EvictPaths(changed) => {
                            vm.reset_for_next_request_evict_paths(PathBuf::from(&cwd), &changed);
                            mutable_cache.remove_paths(&changed);
                            metrics.record_local_invalidation();
                        }
                        MutableCacheAction::ResetAll => {
                            let had_stamps = mutable_cache.has_stamps();
                            vm.reset_for_next_request(PathBuf::from(&cwd));
                            mutable_cache.clear();
                            if had_stamps {
                                metrics.record_local_invalidation();
                            }
                        }
                    }
                    mutable_cache.set_env_key(env_key);
                    apply_overrides_fn(vm, None, &options, &override_inputs);
                    apply_includes_fn(vm, include);
                    vm.enable_vfs_tracing();

                    let val_res = if let Some(ref e) = expr {
                        vm.eval_str(e)
                    } else if let Some(ref t) = target {
                        if let Some(inst) = parse_installable(t) {
                            eval_installable(vm, &inst, false)
                        } else {
                            let p = Path::new(t);
                            let full = if p.is_absolute() {
                                p.to_path_buf()
                            } else {
                                PathBuf::from(&cwd).join(p)
                            };
                            vm.eval_file(&full)
                        }
                    } else {
                        vm.eval_file(&PathBuf::from(&cwd).join("default.nix"))
                    };

                    let mut collected_mutable = Vec::new();
                    if let Some(vfs) = vm.take_vfs_trace() {
                        collected_mutable.extend(crate::watch::collect_mutable_paths(&vfs));
                    }
                    let mutable_paths: Vec<String> = collected_mutable
                        .iter()
                        .map(|p| p.to_string_lossy().into_owned())
                        .collect();
                    mutable_cache.record_paths(collected_mutable);
                    mutable_cache.record_nar_paths(vm.mutable_nar_paths());

                    let resp = match val_res {
                        Err(e) => DaemonResponse::WatchEvalResult {
                            ok: false,
                            stdout: String::new(),
                            stderr: format!("error: {e}\n"),
                            eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                            mutable_paths,
                        },
                        Ok(val) => {
                            if raw {
                                if let Some((sid, _)) = vm.heap.get_string(val, &vm.interner) {
                                    DaemonResponse::WatchEvalResult {
                                        ok: true,
                                        stdout: vm.interner.resolve(sid).to_owned(),
                                        stderr: String::new(),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                        mutable_paths,
                                    }
                                } else {
                                    DaemonResponse::WatchEvalResult {
                                        ok: false,
                                        stdout: String::new(),
                                        stderr: "error: `--raw` requires a string result\n"
                                            .to_owned(),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                        mutable_paths,
                                    }
                                }
                            } else {
                                let formatted = if json {
                                    vm.format_json(val)
                                } else {
                                    vm.format_value(val, strict)
                                };
                                match formatted {
                                    Ok(s) => DaemonResponse::WatchEvalResult {
                                        ok: true,
                                        stdout: format!("{s}\n"),
                                        stderr: String::new(),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                        mutable_paths,
                                    },
                                    Err(e) => DaemonResponse::WatchEvalResult {
                                        ok: false,
                                        stdout: String::new(),
                                        stderr: format!("error: {e}\n"),
                                        eval_ms: t0.elapsed().as_secs_f64() * 1000.0,
                                        mutable_paths,
                                    },
                                }
                            }
                        }
                    };
                    let ok = matches!(resp, DaemonResponse::WatchEvalResult { ok: true, .. });
                    metrics.record_request(RequestKind::Watch, ok);
                    metrics.observe_eval_duration(t0.elapsed().as_secs_f64());
                    metrics.record_cache_l15_bc(vm.profile.l15_bc_hits as u64);
                    metrics.record_cache_l15_rd(vm.profile.l15_rd_hits as u64);
                    metrics.record_eval_drvs(vm.profile.drv_calls as u64);
                    sync_vm_gauges(vm, &metrics);
                    if let Ok(s) = serde_json::to_string(&resp) {
                        let _ = writeln!(writer, "{s}");
                    }
                    should_recycle = max_rss_mb > 0 && current_rss_mb() >= max_rss_mb as f64;
                }
            }
            // Auto-recycle the append-only VM arena cleanly between requests if RSS exceeds cap,
            // compacting `eval.redb` once the old VM's L1.5 reader releases its file handle!
            if should_recycle {
                flush_and_compact_eval_cache(
                    &mut vm_slot,
                    cache_path,
                    cfg.enable_l15_cache,
                    &metrics,
                );
                vm_slot = Some(make_fresh_vm(false, None, &mut mutable_cache));
                vm_recycles += 1;
                metrics.record_vm_recycle();
                if let Some(ref fresh) = vm_slot {
                    sync_vm_gauges(fresh, &metrics);
                }
            }
            last_activity = Instant::now();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mutable_cache_invalidates_on_edit_delete_dir_change_and_env_change() {
        let dir = std::env::temp_dir().join(format!(
            "jix_daemon_mcache_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("flake.nix");
        std::fs::write(&f, "{ outputs = _: {}; }\n").unwrap();

        let env_a: DaemonEnvKey = (vec![], vec![], vec![]);
        let env_b: DaemonEnvKey = (
            vec![("system".into(), "aarch64-linux".into())],
            vec![],
            vec![],
        );

        let mut cache = MutableCacheState::default();
        assert!(!cache.can_reuse(&env_a));

        cache.record_paths([f.clone(), dir.clone()]);
        cache.set_env_key(env_a.clone());
        assert!(cache.can_reuse(&env_a));
        assert!(!cache.can_reuse(&env_b));

        // Modify file length -> must invalidate immediately
        std::fs::write(&f, "{ outputs = _: { x = 1; }; }\n").unwrap();
        assert!(!cache.can_reuse(&env_a));

        // Re-record clean state
        cache.clear();
        cache.record_paths([f.clone(), dir.clone()]);
        cache.set_env_key(env_a.clone());
        assert!(cache.can_reuse(&env_a));

        // Adding a new file in the tracked directory -> dir_entries_hash changes -> invalidates!
        let extra = dir.join("new.nix");
        std::fs::write(&extra, "1\n").unwrap();
        assert!(!cache.can_reuse(&env_a));

        // Re-record and delete -> must invalidate!
        cache.clear();
        cache.record_paths([extra.clone()]);
        cache.set_env_key(env_a.clone());
        assert!(cache.can_reuse(&env_a));
        std::fs::remove_file(&extra).unwrap();
        assert!(!cache.can_reuse(&env_a));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn daemon_idle_timeout_exits_and_removes_socket() {
        let dir = std::env::temp_dir().join(format!(
            "jix_daemon_idle_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("jixd.sock");
        let cache_db = dir.join("eval.redb");

        let sock_srv = sock.clone();
        let cache_srv = cache_db.clone();
        let handle = std::thread::spawn(move || {
            unix::run_server(
                &sock_srv,
                false,
                None,
                0,
                1, // 1-second idle timeout
                &cache_srv,
                |_, _, _, _| {},
                |_, _| {},
                |_, v, _, _| Ok(v),
                |_, _| Err("unused".into()),
            )
        });

        // Wait briefly for socket bind, send a Ping, then let it idle out.
        let mut pinged = false;
        for _ in 0..40 {
            if matches!(
                unix::send_request(&sock, &DaemonRequest::Ping),
                Ok(DaemonResponse::Pong { .. })
            ) {
                pinged = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(pinged, "daemon never became ready at {}", sock.display());

        let res = handle.join().expect("daemon thread panicked");
        assert!(res.is_ok(), "daemon exited with error: {res:?}");
        assert!(
            !sock.exists(),
            "socket should be cleaned up on idle exit: {}",
            sock.display()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mutable_cache_diff_reports_only_changed_paths() {
        let dir = std::env::temp_dir().join(format!(
            "jix_daemon_diff_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let fa = dir.join("a.nix");
        let fb = dir.join("b.nix");
        std::fs::write(&fa, "1\n").unwrap();
        std::fs::write(&fb, "2\n").unwrap();

        let env: DaemonEnvKey = (vec![], vec![], vec![]);
        let mut cache = MutableCacheState::default();
        cache.record_paths([fa.clone(), fb.clone()]);
        cache.set_env_key(env.clone());
        assert_eq!(cache.check_and_diff(&env), MutableCacheAction::ReuseAll);

        // Edit ONLY `b.nix`: diff MUST report only `b.nix` and keep `a.nix`!
        std::fs::write(&fb, "2000\n").unwrap();
        assert_eq!(
            cache.check_and_diff(&env),
            MutableCacheAction::EvictPaths(vec![fb.clone()])
        );

        cache.remove_paths(std::slice::from_ref(&fb));
        assert_eq!(cache.check_and_diff(&env), MutableCacheAction::ReuseAll);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prometheus_metrics_and_stats_json_http_endpoints() {
        use std::io::Read;

        let metrics = Arc::new(DaemonMetrics::new(2048, None));
        metrics.record_request(RequestKind::Eval, true);
        metrics.record_request(RequestKind::Eval, true);
        metrics.record_request(RequestKind::Eval, false);
        metrics.record_request(RequestKind::DevEnv, true);
        metrics.record_request(RequestKind::Watch, true);
        metrics.record_request(RequestKind::Ping, true);
        metrics.record_cache_warm_ram();
        metrics.record_cache_l15_bc(12);
        metrics.record_cache_l15_rd(5);
        metrics.record_cache_l2();
        metrics.observe_eval_duration(0.002); // <= 0.005
        metrics.observe_eval_duration(0.040); // <= 0.05
        metrics.observe_eval_duration(1.500); // <= 2.5
        metrics.observe_eval_duration(12.000); // > 10.0 (+Inf only)
        metrics.record_vm_recycle();
        metrics.record_l15_compaction();
        metrics.record_local_invalidation();
        metrics.record_eval_drvs(7);
        metrics.update_vm_gauges(4 * 1024 * 1024, 321, 14, 2);

        let server = MetricsHttpServer::start("127.0.0.1:0", Arc::clone(&metrics))
            .expect("metrics HTTP server failed to bind");
        let addr = server.bound_addr().to_owned();

        let http_get = |path: &str| -> (String, String) {
            let mut stream = TcpStream::connect(&addr).expect("connect metrics HTTP");
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let req =
                format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
            stream.write_all(req.as_bytes()).unwrap();
            stream.flush().unwrap();
            let mut raw = String::new();
            stream.read_to_string(&mut raw).unwrap();
            let (hdr, body) = raw
                .split_once("\r\n\r\n")
                .expect("valid HTTP response with CRLFCRLF");
            (hdr.to_owned(), body.to_owned())
        };

        // 1. `/metrics` Prometheus exposition format
        let (hdr, body) = http_get("/metrics");
        assert!(hdr.starts_with("HTTP/1.1 200 OK"), "{hdr}");
        assert!(
            hdr.contains("Content-Type: text/plain; version=0.0.4; charset=utf-8"),
            "{hdr}"
        );
        for expected in [
            "# HELP jixd_requests_total",
            "# TYPE jixd_requests_total counter",
            "jixd_requests_total{kind=\"eval\",status=\"ok\"} 2",
            "jixd_requests_total{kind=\"eval\",status=\"err\"} 1",
            "jixd_requests_total{kind=\"devenv\",status=\"ok\"} 1",
            "jixd_requests_total{kind=\"watch\",status=\"ok\"} 1",
            "jixd_requests_total{kind=\"ping\",status=\"ok\"} 1",
            "# TYPE jixd_cache_hits_total counter",
            "jixd_cache_hits_total{tier=\"warm_ram\"} 1",
            "jixd_cache_hits_total{tier=\"l15_bc\"} 12",
            "jixd_cache_hits_total{tier=\"l15_rd\"} 5",
            "jixd_cache_hits_total{tier=\"l2\"} 1",
            "# TYPE jixd_eval_duration_seconds histogram",
            "jixd_eval_duration_seconds_bucket{le=\"0.005\"} 1",
            "jixd_eval_duration_seconds_bucket{le=\"0.05\"} 2",
            "jixd_eval_duration_seconds_bucket{le=\"2.5\"} 3",
            "jixd_eval_duration_seconds_bucket{le=\"10.0\"} 3",
            "jixd_eval_duration_seconds_bucket{le=\"+Inf\"} 4",
            "jixd_eval_duration_seconds_count 4",
            "jixd_vm_recycles_total 1",
            "jixd_l15_compactions_total 1",
            "jixd_local_invalidations_total 1",
            "jixd_arena_bytes 4194304",
            "jixd_chunks_loaded 321",
            "jixd_cached_imports 14",
            "jixd_cached_flakes 2",
            "jixd_eval_drvs_total 7",
            "# TYPE jixd_uptime_seconds gauge",
            "# TYPE jixd_rss_bytes gauge",
        ] {
            assert!(body.contains(expected), "missing `{expected}` in:\n{body}");
        }

        // 2. `/stats` and `/stats.json` JSON endpoints
        for route in ["/stats", "/stats.json"] {
            let (shdr, sbody) = http_get(route);
            assert!(shdr.starts_with("HTTP/1.1 200 OK"), "{shdr}");
            assert!(shdr.contains("application/json"), "{shdr}");
            let snap: DaemonStatsSnapshot =
                serde_json::from_str(&sbody).expect("valid DaemonStatsSnapshot JSON");
            assert_eq!(snap.requests_total.eval_ok, 2);
            assert_eq!(snap.requests_total.eval_err, 1);
            assert_eq!(snap.requests_total.total, 6);
            assert_eq!(snap.cache_hits_total.warm_ram, 1);
            assert_eq!(snap.cache_hits_total.l15_bc, 12);
            assert_eq!(snap.cache_hits_total.l15_rd, 5);
            assert_eq!(snap.cache_hits_total.l2, 1);
            assert_eq!(snap.eval_duration_seconds.count, 4);
            assert!((snap.eval_duration_seconds.sum_seconds - 13.542).abs() < 0.01);
            assert_eq!(snap.vm_recycles_total, 1);
            assert_eq!(snap.l15_compactions_total, 1);
            assert_eq!(snap.local_invalidations_total, 1);
            assert_eq!(snap.eval_drvs_total, 7);
            assert_eq!(
                snap.metrics_url.as_deref(),
                Some(format!("http://{addr}/metrics").as_str())
            );
        }

        // 3. `/healthz` and 404
        let (hhdr, hbody) = http_get("/healthz");
        assert!(hhdr.starts_with("HTTP/1.1 200 OK"), "{hhdr}");
        assert_eq!(hbody, "ok\n");
        let (nhdr, _) = http_get("/does-not-exist");
        assert!(nhdr.starts_with("HTTP/1.1 404"), "{nhdr}");

        assert_eq!(metrics.l15_compactions_total(), 1);
        drop(server);
    }

    #[cfg(unix)]
    #[test]
    fn daemon_selective_local_invalidation_metrics_rpc_and_shutdown_compaction() {
        let dir = std::env::temp_dir().join(format!(
            "jix_daemon_sel_inv_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("jixd.sock");
        let cache_db = dir.join("eval.redb");
        let fa = dir.join("a.nix");
        let fb = dir.join("b.nix");
        let fp = dir.join("parent.nix");
        std::fs::write(&fa, "42\n").unwrap();
        std::fs::write(&fb, "100\n").unwrap();
        std::fs::write(&fp, "(import ./b.nix) + 1\n").unwrap();

        // Pre-create `eval.redb` so shutdown compaction exercises `compact_db()`.
        {
            let db = jix_cache::EvalCache::open(&cache_db).unwrap();
            let _ = db.commit_l15_batch(
                &[],
                &[(
                    "/nix/store/00000000000000000000000000000000-test".to_owned(),
                    vec![],
                )],
            );
        }

        let sock_srv = sock.clone();
        let cache_srv = cache_db.clone();
        let handle = std::thread::spawn(move || {
            unix::run_server_with_metrics(
                &sock_srv,
                false,
                None,
                0,
                15,
                Some("127.0.0.1:0".to_owned()),
                &cache_srv,
                |_, _, _, _| {},
                |_, _| {},
                |_, v, _, _| Ok(v),
                |_, _| Err("unused".into()),
            )
        });

        let mut ready = false;
        for _ in 0..80 {
            if matches!(
                unix::send_request(&sock, &DaemonRequest::Ping),
                Ok(DaemonResponse::Pong { .. })
            ) {
                ready = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        assert!(ready, "daemon failed to start");

        let cwd = dir.to_string_lossy().into_owned();
        let make_eval = |expr: String| DaemonRequest::Eval {
            cwd: cwd.clone(),
            target: None,
            expr: Some(expr),
            strict: false,
            json: false,
            raw: false,
            include: vec![],
            nix_args: vec![],
            nix_argstrs: vec![],
            options: vec![],
            override_inputs: vec![],
        };

        // 1. Evaluate both `a.nix` and `parent.nix` (imports `b.nix`)
        let r1 = unix::send_request(
            &sock,
            &make_eval(format!(
                "(import {}) + (import {})",
                fa.display(),
                fp.display()
            )),
        )
        .unwrap();
        assert!(
            matches!(r1, DaemonResponse::EvalResult { ok: true, ref stdout, .. } if stdout == "143\n"),
            "unexpected r1: {r1:?}"
        );

        // 2. Re-evaluate with ZERO edits -> must hit `warm_ram`!
        let r2 = unix::send_request(
            &sock,
            &make_eval(format!(
                "(import {}) + (import {})",
                fa.display(),
                fp.display()
            )),
        )
        .unwrap();
        assert!(
            matches!(r2, DaemonResponse::EvalResult { ok: true, ref stdout, .. } if stdout == "143\n"),
            "unexpected r2: {r2:?}"
        );

        // 3. Edit ONLY `b.nix` (different length so stamp changes immediately)
        std::fs::write(&fb, "2000\n").unwrap();
        let r3 = unix::send_request(
            &sock,
            &make_eval(format!(
                "(import {}) + (import {})",
                fa.display(),
                fp.display()
            )),
        )
        .unwrap();
        assert!(
            matches!(r3, DaemonResponse::EvalResult { ok: true, ref stdout, .. } if stdout == "2043\n"),
            "unexpected r3 after selective invalidation: {r3:?}"
        );

        // 4. Query `DaemonRequest::Metrics` RPC and verify rich live counters + metrics URL!
        let mresp = unix::send_request(&sock, &DaemonRequest::Metrics).unwrap();
        match mresp {
            DaemonResponse::Metrics { snapshot } => {
                assert_eq!(snapshot.requests_total.eval_ok, 3);
                assert!(snapshot.cache_hits_total.warm_ram >= 1);
                assert!(snapshot.local_invalidations_total >= 1);
                assert!(snapshot.cached_imports >= 3);
                assert!(
                    snapshot
                        .metrics_url
                        .as_deref()
                        .is_some_and(|u| u.starts_with("http://127.0.0.1:"))
                );
            }
            other => panic!("expected DaemonResponse::Metrics, got {other:?}"),
        }

        // 5. Clean shutdown -> compacts `eval.redb` and cleans up socket!
        let sresp = unix::send_request(&sock, &DaemonRequest::Shutdown).unwrap();
        assert!(matches!(sresp, DaemonResponse::ShuttingDown));
        let res = handle.join().expect("daemon thread panicked");
        assert!(res.is_ok(), "daemon exited with error: {res:?}");
        assert!(!sock.exists());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
