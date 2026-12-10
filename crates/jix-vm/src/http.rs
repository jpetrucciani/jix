//! Shared in-process HTTP/HTTPS client (`ureq` 3 + `rustls` + embedded `webpki-roots`).
//!
//! Replaces external `curl` subprocess invocations across `jix`:
//! - Makes `JIX_NO_NIX=1` completely zero-external-binary (works even with `PATH=""`).
//! - Provides persistent TCP/TLS keep-alive connection pooling across S3/R2 `HEAD`/`PUT`,
//!   binary-cache `.narinfo` queries, GitHub/GitLab API requests, and tarball downloads.
//! - Sends exact `Content-Length` without `Transfer-Encoding: chunked` or `Expect: 100-continue`
//!   for full Cloudflare R2 / S3 compatibility, with zero temporary upload files.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;

pub use ureq::Agent;
use ureq::config::Config;
use ureq::tls::{RootCerts, TlsConfig};

/// Default User-Agent sent on outbound HTTP requests.
pub const USER_AGENT: &str = concat!("jix/", env!("CARGO_PKG_VERSION"));

static SHARED_AGENT: OnceLock<Agent> = OnceLock::new();

#[allow(deprecated)]
fn ensure_crypto_provider() {
    let _ = rustls::crypto::ring::default_provider().install_default();
}

/// Build a configured `ureq::Agent` using `rustls` (`ring` provider) + embedded `webpki-roots`.
fn build_agent() -> Agent {
    ensure_crypto_provider();
    let tls = TlsConfig::builder().root_certs(RootCerts::WebPki).build();
    let cfg = Config::builder()
        .tls_config(tls)
        .http_status_as_error(false)
        .user_agent(USER_AGENT)
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .timeout_recv_body(Some(Duration::from_secs(300)))
        .timeout_send_body(Some(Duration::from_secs(300)))
        .max_redirects(10)
        .max_idle_connections(64)
        .max_idle_connections_per_host(16)
        .build();
    Agent::new_with_config(cfg)
}

/// Shared process-wide pooled HTTP agent.
pub fn agent() -> &'static Agent {
    SHARED_AGENT.get_or_init(build_agent)
}

/// Build an isolated pooled `Agent` with custom connect/global timeouts (useful when a
/// caller needs a tighter timeout such as `.narinfo` probing or S3 `HEAD`).
pub fn agent_with_timeout(connect: Duration, global: Duration) -> Agent {
    ensure_crypto_provider();
    let tls = TlsConfig::builder().root_certs(RootCerts::WebPki).build();
    let cfg = Config::builder()
        .tls_config(tls)
        .http_status_as_error(false)
        .user_agent(USER_AGENT)
        .timeout_connect(Some(connect))
        .timeout_global(Some(global))
        .max_redirects(10)
        .max_idle_connections(32)
        .max_idle_connections_per_host(16)
        .build();
    Agent::new_with_config(cfg)
}

/// Response returned by in-process HTTP helpers.
#[derive(Debug)]
pub struct HttpResponse {
    pub status: u16,
    pub body: Vec<u8>,
}

/// Perform an HTTP `GET` and read the complete response body into memory.
pub fn get_bytes(
    url: &str,
    headers: &[(&str, &str)],
    timeout_global: Option<Duration>,
) -> Result<HttpResponse, String> {
    get_bytes_with_agent(agent(), url, headers, timeout_global)
}

/// Perform an HTTP `GET` using an explicit `Agent`.
pub fn get_bytes_with_agent(
    client: &Agent,
    url: &str,
    headers: &[(&str, &str)],
    timeout_global: Option<Duration>,
) -> Result<HttpResponse, String> {
    let mut req = client.get(url);
    if let Some(t) = timeout_global {
        req = req.config().timeout_global(Some(t)).build();
    }
    for &(k, v) in headers {
        req = req.header(k, v);
    }
    let mut resp = req.call().map_err(|e| format!("{e}"))?;
    let status = resp.status().as_u16();
    // Allow large responses (e.g., nix-index-database or L1.5 bundles up to 512 MiB).
    let mut body = Vec::new();
    resp.body_mut()
        .as_reader()
        .take(512 * 1024 * 1024)
        .read_to_end(&mut body)
        .map_err(|e| format!("failed reading response body: {e}"))?;
    Ok(HttpResponse { status, body })
}

/// Perform an HTTP `POST` with a JSON body and read the complete response body into memory.
pub fn post_json(
    url: &str,
    json_body: &[u8],
    timeout_global: Option<Duration>,
) -> Result<HttpResponse, String> {
    let mut req = agent()
        .post(url)
        .header("Content-Type", "application/json")
        .header("Accept", "application/json");
    if let Some(t) = timeout_global {
        req = req.config().timeout_global(Some(t)).build();
    }
    let mut resp = req.send(json_body).map_err(|e| format!("{e}"))?;
    let status = resp.status().as_u16();
    let mut body = Vec::new();
    resp.body_mut()
        .as_reader()
        .read_to_end(&mut body)
        .map_err(|e| format!("failed reading response body: {e}"))?;
    Ok(HttpResponse { status, body })
}

/// Stream an HTTP `GET` response directly to a file on disk (zero full-body buffering).
pub fn get_to_file(
    url: &str,
    headers: &[(&str, &str)],
    dst: &Path,
    timeout_global: Option<Duration>,
) -> Result<u16, String> {
    let mut req = agent().get(url);
    if let Some(t) = timeout_global {
        req = req.config().timeout_global(Some(t)).build();
    }
    for &(k, v) in headers {
        req = req.header(k, v);
    }
    let mut resp = req.call().map_err(|e| format!("{e}"))?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        // Drain a snippet of error body so the connection can be reused cleanly.
        let mut err_buf = Vec::new();
        let _ = resp
            .body_mut()
            .as_reader()
            .take(4096)
            .read_to_end(&mut err_buf);
        let snippet = String::from_utf8_lossy(&err_buf);
        let snippet = snippet.trim();
        if snippet.is_empty() {
            return Err(format!("HTTP {status}"));
        }
        return Err(format!("HTTP {status}: {snippet}"));
    }
    let mut file =
        File::create(dst).map_err(|e| format!("cannot create '{}': {e}", dst.display()))?;
    io::copy(&mut resp.body_mut().as_reader(), &mut file)
        .map_err(|e| format!("failed writing download to '{}': {e}", dst.display()))?;
    Ok(status)
}

/// Split a `"Name: Value"` header string into `("Name", "Value")` for `http::*` helpers.
pub fn split_header_line(hdr: &str) -> Option<(&str, &str)> {
    let (k, v) = hdr.split_once(':')?;
    Some((k.trim(), v.trim()))
}

/// Download a URL to `dst` with automatic exponential-backoff retries on transient errors.
pub fn get_to_file_retry(
    url: &str,
    headers: &[(&str, &str)],
    dst: &Path,
    timeout_global: Option<Duration>,
    retries: u32,
) -> Result<u16, String> {
    let mut last_err = String::new();
    for attempt in 0..=retries {
        if attempt > 0 {
            std::thread::sleep(Duration::from_millis(500 * (1u64 << (attempt - 1))));
        }
        match get_to_file(url, headers, dst, timeout_global) {
            Ok(st) => return Ok(st),
            Err(e) => {
                // Do not retry fatal 4xx errors other than 408 / 429
                let fatal_4xx = e.starts_with("HTTP 4")
                    && !e.starts_with("HTTP 408")
                    && !e.starts_with("HTTP 429");
                if fatal_4xx {
                    return Err(e);
                }
                last_err = e;
            }
        }
    }
    Err(last_err)
}

/// Perform an HTTP `HEAD` and return the HTTP status code.
pub fn head_status(
    url: &str,
    headers: &[(&str, &str)],
    timeout_global: Option<Duration>,
) -> Result<u16, String> {
    head_status_with_agent(agent(), url, headers, timeout_global)
}

/// Perform an HTTP `HEAD` using an explicit `Agent` (preserving keep-alive connection pooling).
pub fn head_status_with_agent(
    client: &Agent,
    url: &str,
    headers: &[(&str, &str)],
    timeout_global: Option<Duration>,
) -> Result<u16, String> {
    let mut req = client.head(url);
    if let Some(t) = timeout_global {
        req = req.config().timeout_global(Some(t)).build();
    }
    for &(k, v) in headers {
        req = req.header(k, v);
    }
    let mut resp = req.call().map_err(|e| format!("{e}"))?;
    let status = resp.status().as_u16();
    // Ensure body reader is consumed/closed cleanly so the pooled socket can be reused.
    let _ = io::copy(&mut resp.body_mut().as_reader().take(4096), &mut io::sink());
    Ok(status)
}

/// Perform an HTTP `PUT` with an exact-length byte slice (no chunked framing, no `Expect: 100-continue`).
pub fn put_bytes(
    url: &str,
    headers: &[(&str, &str)],
    body: &[u8],
    timeout_global: Option<Duration>,
) -> Result<HttpResponse, String> {
    put_bytes_with_agent(agent(), url, headers, body, timeout_global)
}

/// Perform an HTTP `PUT` using an explicit `Agent`.
pub fn put_bytes_with_agent(
    client: &Agent,
    url: &str,
    headers: &[(&str, &str)],
    body: &[u8],
    timeout_global: Option<Duration>,
) -> Result<HttpResponse, String> {
    let mut req = client.put(url);
    if let Some(t) = timeout_global {
        req = req.config().timeout_global(Some(t)).build();
    }
    for &(k, v) in headers {
        req = req.header(k, v);
    }
    let mut resp = req.send(body).map_err(|e| format!("{e}"))?;
    let status = resp.status().as_u16();
    let mut resp_body = Vec::new();
    let _ = resp
        .body_mut()
        .as_reader()
        .take(64 * 1024)
        .read_to_end(&mut resp_body);
    Ok(HttpResponse {
        status,
        body: resp_body,
    })
}

/// Perform an HTTP `POST` with an exact-length byte slice.
pub fn post_bytes(
    url: &str,
    headers: &[(&str, &str)],
    body: &[u8],
    timeout_global: Option<Duration>,
) -> Result<HttpResponse, String> {
    let mut req = agent().post(url);
    if let Some(t) = timeout_global {
        req = req.config().timeout_global(Some(t)).build();
    }
    for &(k, v) in headers {
        req = req.header(k, v);
    }
    let mut resp = req.send(body).map_err(|e| format!("{e}"))?;
    let status = resp.status().as_u16();
    let mut resp_body = Vec::new();
    let _ = resp
        .body_mut()
        .as_reader()
        .take(16 * 1024 * 1024)
        .read_to_end(&mut resp_body);
    Ok(HttpResponse {
        status,
        body: resp_body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;

    #[test]
    fn http_get_head_put_reuse_keepalive_and_send_exact_content_length() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();

        let server = std::thread::spawn(move || {
            let mut conns = 0usize;
            let mut handled = 0usize;
            let mut put_headers = String::new();
            let mut put_body = Vec::new();
            while handled < 3 {
                let (mut stream, _) = listener.accept().unwrap();
                conns += 1;
                loop {
                    let mut hdr = Vec::new();
                    let mut b = [0u8; 1];
                    let mut eof = false;
                    while !hdr.ends_with(b"\r\n\r\n") {
                        match stream.read(&mut b) {
                            Ok(0) | Err(_) => {
                                eof = true;
                                break;
                            }
                            Ok(_) => hdr.push(b[0]),
                        }
                    }
                    if eof || hdr.is_empty() {
                        break;
                    }
                    let hdr_str = String::from_utf8_lossy(&hdr).into_owned();
                    let mut cl = 0usize;
                    for line in hdr_str.lines().skip(1) {
                        if let Some((k, v)) = line.split_once(':')
                            && k.eq_ignore_ascii_case("content-length")
                        {
                            cl = v.trim().parse().unwrap_or(0);
                        }
                    }
                    let mut body = vec![0u8; cl];
                    if cl > 0 {
                        stream.read_exact(&mut body).unwrap();
                    }
                    let first = hdr_str.lines().next().unwrap_or("");
                    if first.starts_with("HEAD ") {
                        stream
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: keep-alive\r\n\r\n",
                            )
                            .unwrap();
                    } else if first.starts_with("PUT ") {
                        put_headers = hdr_str;
                        put_body = body;
                        stream
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nok",
                            )
                            .unwrap();
                    } else {
                        stream
                            .write_all(
                                b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: keep-alive\r\n\r\nhello",
                            )
                            .unwrap();
                    }
                    handled += 1;
                    if handled >= 3 {
                        break;
                    }
                }
            }
            (conns, put_headers, put_body)
        });

        let client = agent_with_timeout(Duration::from_secs(5), Duration::from_secs(10));
        let st =
            head_status_with_agent(&client, &format!("http://{addr}/exists"), &[], None).unwrap();
        assert_eq!(st, 200);

        let payload = vec![0x42u8; 16 * 1024];
        let put_resp = put_bytes_with_agent(
            &client,
            &format!("http://{addr}/upload"),
            &[("Content-Type", "application/octet-stream")],
            &payload,
            None,
        )
        .unwrap();
        assert_eq!(put_resp.status, 200);
        assert_eq!(put_resp.body, b"ok");

        let get_resp =
            get_bytes_with_agent(&client, &format!("http://{addr}/get"), &[], None).unwrap();
        assert_eq!(get_resp.status, 200);
        assert_eq!(get_resp.body, b"hello");

        let (conns, put_hdrs, put_body) = server.join().unwrap();
        assert_eq!(
            conns, 1,
            "expected all 3 requests to reuse 1 keep-alive TCP socket"
        );
        let lower = put_hdrs.to_ascii_lowercase();
        assert!(lower.contains("content-length: 16384\r\n"), "{put_hdrs}");
        assert!(!lower.contains("transfer-encoding:"), "{put_hdrs}");
        assert!(!lower.contains("expect:"), "{put_hdrs}");
        assert_eq!(put_body, payload);
    }
}
