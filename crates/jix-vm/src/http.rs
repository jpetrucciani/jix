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

/// HTTP metadata collected across a manual redirect chain (matching Nix's `TarballInputScheme`):
/// - `final_url`: final URL after following HTTP 3xx `Location` redirects
/// - `immutable_url`: URL extracted from any `Link: <...>; rel="immutable"` header on any hop
/// - `last_modified`: raw `Last-Modified` header on the final response (if present)
/// - `etag`: raw `ETag` header on the final response (if present)
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DownloadMetadata {
    pub status: u16,
    pub final_url: String,
    pub immutable_url: Option<String>,
    pub last_modified: Option<String>,
    pub etag: Option<String>,
}

/// Parse an RFC 8288 `Link` header value and return the first link whose `rel` parameter
/// includes `"immutable"` (e.g. `Link: <https://releases.nixos.org/...?rev=...>; rel="immutable"`).
pub fn parse_link_immutable(header: &str) -> Option<String> {
    // Split comma-separated link entries while ignoring commas inside `<...>` or `"..."`.
    let mut entries: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut in_angle = false;
    let mut in_quote = false;
    for (idx, b) in header.bytes().enumerate() {
        match b {
            b'<' if !in_quote => in_angle = true,
            b'>' if !in_quote => in_angle = false,
            b'"' if !in_angle => in_quote = !in_quote,
            b',' if !in_angle && !in_quote => {
                entries.push(&header[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    entries.push(&header[start..]);

    for entry in entries {
        let trimmed = entry.trim();
        let Some(after_lt) = trimmed.strip_prefix('<') else {
            continue;
        };
        let Some((url_part, params_part)) = after_lt.split_once('>') else {
            continue;
        };
        for param in params_part.split(';') {
            let p = param.trim();
            if let Some((k, v)) = p.split_once('=')
                && k.trim().eq_ignore_ascii_case("rel")
            {
                let v = v.trim().trim_matches('"');
                if v.split_whitespace()
                    .any(|tok| tok.eq_ignore_ascii_case("immutable"))
                {
                    let url = url_part.trim();
                    if !url.is_empty() {
                        return Some(url.to_owned());
                    }
                }
            }
        }
    }
    None
}

fn resolve_redirect_url(current_url: &str, location: &str) -> String {
    let loc = location.trim();
    if loc.starts_with("http://") || loc.starts_with("https://") {
        return loc.to_owned();
    }
    // Extract scheme + authority (`https://host[:port]`) from `current_url`.
    if let Some(scheme_end) = current_url.find("://") {
        let after_scheme = &current_url[scheme_end + 3..];
        let auth_end = after_scheme
            .find(['/', '?', '#'])
            .map(|i| scheme_end + 3 + i)
            .unwrap_or(current_url.len());
        let origin = &current_url[..auth_end];
        if loc.starts_with("//") {
            let scheme = &current_url[..scheme_end];
            return format!("{scheme}:{loc}");
        }
        if loc.starts_with('/') {
            return format!("{origin}{loc}");
        }
        let base_dir = current_url[..current_url.rfind('/').unwrap_or(auth_end)].to_owned();
        return format!("{base_dir}/{loc}");
    }
    loc.to_owned()
}

fn extract_immutable_link_from_headers(headers: &ureq::http::HeaderMap) -> Option<String> {
    for val in headers.get_all("link") {
        if let Ok(s) = val.to_str()
            && let Some(found) = parse_link_immutable(s)
        {
            return Some(found);
        }
    }
    None
}

/// Perform an HTTP `HEAD` following up to 10 redirects manually so intermediate 3xx headers
/// (specifically `Link: <...>; rel="immutable"` on `channels.nixos.org`) are preserved.
pub fn head_with_metadata(
    url: &str,
    headers: &[(&str, &str)],
    timeout_global: Option<Duration>,
) -> Result<DownloadMetadata, String> {
    let mut current_url = url.to_owned();
    let mut immutable_url: Option<String> = None;

    for _hop in 0..=10 {
        let mut req = agent().head(&current_url);
        let mut cfg_b = req.config().max_redirects(0);
        if let Some(t) = timeout_global {
            cfg_b = cfg_b.timeout_global(Some(t));
        }
        req = cfg_b.build();
        for &(k, v) in headers {
            req = req.header(k, v);
        }
        let mut resp = req.call().map_err(|e| format!("{e}"))?;
        let status = resp.status().as_u16();
        if immutable_url.is_none() {
            immutable_url = extract_immutable_link_from_headers(resp.headers());
        }
        let location = resp
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let last_modified = resp
            .headers()
            .get("last-modified")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let etag = resp
            .headers()
            .get("etag")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let _ = io::copy(&mut resp.body_mut().as_reader().take(4096), &mut io::sink());

        if matches!(status, 301 | 302 | 303 | 307 | 308)
            && let Some(loc) = location
        {
            current_url = resolve_redirect_url(&current_url, &loc);
            continue;
        }
        return Ok(DownloadMetadata {
            status,
            final_url: current_url,
            immutable_url,
            last_modified,
            etag,
        });
    }
    Err(format!("too many redirects for '{url}'"))
}

/// Stream an HTTP `GET` to `dst` while manually following redirects (up to 10 hops) so
/// intermediate `Link: <...>; rel="immutable"`, final `Location`, and `Last-Modified` headers
/// are captured alongside the downloaded file.
pub fn get_to_file_with_metadata(
    url: &str,
    headers: &[(&str, &str)],
    dst: &Path,
    timeout_global: Option<Duration>,
) -> Result<DownloadMetadata, String> {
    let mut current_url = url.to_owned();
    let mut immutable_url: Option<String> = None;

    for _hop in 0..=10 {
        let mut req = agent().get(&current_url);
        let mut cfg_b = req.config().max_redirects(0);
        if let Some(t) = timeout_global {
            cfg_b = cfg_b.timeout_global(Some(t));
        }
        req = cfg_b.build();
        for &(k, v) in headers {
            req = req.header(k, v);
        }
        let mut resp = req.call().map_err(|e| format!("{e}"))?;
        let status = resp.status().as_u16();
        if immutable_url.is_none() {
            immutable_url = extract_immutable_link_from_headers(resp.headers());
        }
        let location = resp
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let last_modified = resp
            .headers()
            .get("last-modified")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let etag = resp
            .headers()
            .get("etag")
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);

        if matches!(status, 301 | 302 | 303 | 307 | 308)
            && let Some(loc) = location
        {
            let _ = io::copy(&mut resp.body_mut().as_reader().take(4096), &mut io::sink());
            current_url = resolve_redirect_url(&current_url, &loc);
            continue;
        }
        if !(200..300).contains(&status) {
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
        return Ok(DownloadMetadata {
            status,
            final_url: current_url,
            immutable_url,
            last_modified,
            etag,
        });
    }
    Err(format!("too many redirects for '{url}'"))
}

/// Download a URL to `dst` with metadata capture and exponential-backoff retries on transient errors.
pub fn get_to_file_with_metadata_retry(
    url: &str,
    headers: &[(&str, &str)],
    dst: &Path,
    timeout_global: Option<Duration>,
    retries: u32,
) -> Result<DownloadMetadata, String> {
    let mut last_err = String::new();
    for attempt in 0..=retries {
        if attempt > 0 {
            std::thread::sleep(Duration::from_millis(500 * (1u64 << (attempt - 1))));
        }
        match get_to_file_with_metadata(url, headers, dst, timeout_global) {
            Ok(meta) => return Ok(meta),
            Err(e) => {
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

    #[test]
    fn link_immutable_parser_and_redirect_metadata_capture() {
        assert_eq!(
            parse_link_immutable(
                "<https://releases.nixos.org/nixos/unstable-small/nixos-27.05pre1139818.2e7ac78f4217/nixexprs.tar.zst?rev=2e7ac78f4217786e2088734d25838c73efc5a275&lastModified=1796898577>; rel=\"immutable\""
            ).as_deref(),
            Some("https://releases.nixos.org/nixos/unstable-small/nixos-27.05pre1139818.2e7ac78f4217/nixexprs.tar.zst?rev=2e7ac78f4217786e2088734d25838c73efc5a275&lastModified=1796898577")
        );
        assert_eq!(
            parse_link_immutable(
                "<https://example.com/a>; rel=\"canonical\", <https://example.com/b?rev=abc>; rel=immutable"
            )
            .as_deref(),
            Some("https://example.com/b?rev=abc")
        );
        assert_eq!(
            parse_link_immutable("<https://example.com/a>; rel=\"canonical\""),
            None
        );

        // Local 302 redirect server mimicking channels.nixos.org -> releases.nixos.org
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            for _ in 0..4 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req_buf = [0u8; 2048];
                let n = stream.read(&mut req_buf).unwrap();
                let req = String::from_utf8_lossy(&req_buf[..n]);
                let first = req.lines().next().unwrap_or("");
                if first.contains(" /channel ") {
                    let resp = format!(
                        "HTTP/1.1 302 Found\r\n\
                         Location: http://{addr}/release/nixexprs.tar.zst\r\n\
                         Link: <http://{addr}/release/nixexprs.tar.zst?rev=deadbeef&lastModified=1796898577>; rel=\"immutable\"\r\n\
                         Content-Length: 0\r\nConnection: close\r\n\r\n"
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                } else if first.starts_with("HEAD ") {
                    let resp = "HTTP/1.1 200 OK\r\n\
                         Last-Modified: Thu, 10 Dec 2026 14:00:29 GMT\r\n\
                         ETag: \"abc123\"\r\n\
                         Content-Length: 4\r\nConnection: close\r\n\r\n";
                    stream.write_all(resp.as_bytes()).unwrap();
                } else {
                    let resp = "HTTP/1.1 200 OK\r\n\
                         Last-Modified: Thu, 10 Dec 2026 14:00:29 GMT\r\n\
                         Content-Length: 4\r\nConnection: close\r\n\r\ndata";
                    stream.write_all(resp.as_bytes()).unwrap();
                }
            }
        });

        let head = head_with_metadata(&format!("http://{addr}/channel"), &[], None).unwrap();
        assert_eq!(head.status, 200);
        assert_eq!(
            head.final_url,
            format!("http://{addr}/release/nixexprs.tar.zst")
        );
        assert_eq!(
            head.immutable_url.as_deref(),
            Some(
                format!(
                    "http://{addr}/release/nixexprs.tar.zst?rev=deadbeef&lastModified=1796898577"
                )
                .as_str()
            )
        );
        assert_eq!(
            head.last_modified.as_deref(),
            Some("Thu, 10 Dec 2026 14:00:29 GMT")
        );

        let tmp = std::env::temp_dir().join(format!("jix-http-meta-{}.bin", std::process::id()));
        let got =
            get_to_file_with_metadata(&format!("http://{addr}/channel"), &[], &tmp, None).unwrap();
        assert_eq!(got.status, 200);
        assert_eq!(got.final_url, head.final_url);
        assert_eq!(got.immutable_url, head.immutable_url);
        assert_eq!(std::fs::read(&tmp).unwrap(), b"data");
        let _ = std::fs::remove_file(&tmp);
        server.join().unwrap();
    }
}
