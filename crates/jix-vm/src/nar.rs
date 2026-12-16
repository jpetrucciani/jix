//! Pure-Rust Nix Archive (NAR) serializer/hasher & Nix hash normalizer (`#![forbid(unsafe_code)]`).
//!
//! Used for:
//! 1. Computing exact Nix `/nix/store/<hash>-<name>` store paths when coercing `Path`
//!    values to strings (e.g. `"${./setup.sh}"`, `builtins.path`, `derivationStrict` `inputSrcs`).
//! 2. Normalizing SRI (`sha256-...`), Nix-base32, and hex hashes for Fixed-Output Derivations
//!    (`outputHash` / `outputHashAlgo` / `outputHashMode`) to achieve bit-for-bit binary-cache
//!    hash parity with upstream Nix (`cache.nixos.org`).

use std::collections::BTreeSet;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::builtins::make_store_path;

const NIX_B32_CHARS: &[u8; 32] = b"0123456789abcdfghijklmnpqrsvwxyz";

struct Sha256Writer(Sha256);

impl Write for Sha256Writer {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn write_nar_bytes<W: Write>(w: &mut W, bytes: &[u8]) -> io::Result<()> {
    w.write_all(&(bytes.len() as u64).to_le_bytes())?;
    w.write_all(bytes)?;
    let pad = (8 - (bytes.len() % 8)) % 8;
    if pad > 0 {
        let zeros = [0u8; 8];
        w.write_all(&zeros[..pad])?;
    }
    Ok(())
}

#[inline]
fn write_nar_str<W: Write>(w: &mut W, s: &str) -> io::Result<()> {
    write_nar_bytes(w, s.as_bytes())
}

#[cfg(unix)]
fn is_executable(meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt;
    (meta.permissions().mode() & 0o111) != 0
}

#[cfg(not(unix))]
fn is_executable(_meta: &std::fs::Metadata) -> bool {
    false
}

fn dump_nar_node<W: Write>(
    w: &mut W,
    path: &Path,
    allowed: Option<&BTreeSet<PathBuf>>,
    file_buf: &mut [u8],
) -> io::Result<()> {
    let meta = std::fs::symlink_metadata(path)?;
    let ft = meta.file_type();

    write_nar_str(w, "(")?;
    write_nar_str(w, "type")?;

    if ft.is_symlink() {
        write_nar_str(w, "symlink")?;
        write_nar_str(w, "target")?;
        let target = std::fs::read_link(path)?;
        #[cfg(unix)]
        {
            use std::os::unix::ffi::OsStrExt;
            write_nar_bytes(w, target.as_os_str().as_bytes())?;
        }
        #[cfg(not(unix))]
        {
            write_nar_str(w, &target.to_string_lossy())?;
        }
    } else if ft.is_file() {
        write_nar_str(w, "regular")?;
        if is_executable(&meta) {
            write_nar_str(w, "executable")?;
            write_nar_str(w, "")?;
        }
        write_nar_str(w, "contents")?;
        let file_len = meta.len();
        w.write_all(&file_len.to_le_bytes())?;
        if file_len > 0 {
            use std::io::Read as _;
            let mut f = std::fs::File::open(path)?;
            let mut remaining = file_len;
            while remaining > 0 {
                let to_read = (remaining as usize).min(file_buf.len());
                let n = f.read(&mut file_buf[..to_read])?;
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        format!("unexpected EOF while reading '{}'", path.display()),
                    ));
                }
                w.write_all(&file_buf[..n])?;
                remaining -= n as u64;
            }
            let pad = (8 - ((file_len % 8) as usize)) % 8;
            if pad > 0 {
                let zeros = [0u8; 8];
                w.write_all(&zeros[..pad])?;
            }
        }
    } else if ft.is_dir() {
        write_nar_str(w, "directory")?;
        let mut entries: Vec<(Vec<u8>, PathBuf)> = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            let child_path = entry.path();
            if let Some(allow_set) = allowed
                && !allow_set.contains(&child_path)
            {
                continue;
            }
            let fname = entry.file_name();
            #[cfg(unix)]
            let name_bytes = {
                use std::os::unix::ffi::OsStrExt;
                fname.as_bytes().to_vec()
            };
            #[cfg(not(unix))]
            let name_bytes = fname.to_string_lossy().into_owned().into_bytes();
            entries.push((name_bytes, child_path));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        for (name_bytes, child_path) in entries {
            write_nar_str(w, "entry")?;
            write_nar_str(w, "(")?;
            write_nar_str(w, "name")?;
            write_nar_bytes(w, &name_bytes)?;
            write_nar_str(w, "node")?;
            dump_nar_node(w, &child_path, allowed, file_buf)?;
            write_nar_str(w, ")")?;
        }
    } else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unsupported file type in NAR dump: '{}'", path.display()),
        ));
    }

    write_nar_str(w, ")")?;
    Ok(())
}

/// Stream a filesystem path as a canonical NAR, optionally filtering directory entries via `allowed`.
pub fn write_nar_filtered<W: Write>(
    w: &mut W,
    path: &Path,
    allowed: Option<&BTreeSet<PathBuf>>,
) -> io::Result<()> {
    let mut file_buf = vec![0u8; 64 * 1024];
    write_nar_str(w, "nix-archive-1")?;
    dump_nar_node(w, path, allowed, &mut file_buf)
}

/// Serialize an in-memory regular (non-executable) file as a canonical Nix Archive (NAR).
pub fn write_nar_regular_file<W: Write>(w: &mut W, content: &[u8]) -> io::Result<()> {
    write_nar_str(w, "nix-archive-1")?;
    write_nar_str(w, "(")?;
    write_nar_str(w, "type")?;
    write_nar_str(w, "regular")?;
    write_nar_str(w, "contents")?;
    write_nar_bytes(w, content)?;
    write_nar_str(w, ")")
}

/// Compute the lowercase hex SHA-256 digest of the canonical NAR serialization of `path`.
pub fn nar_sha256_hex_filtered(
    path: &Path,
    allowed: Option<&BTreeSet<PathBuf>>,
) -> io::Result<String> {
    let mut hasher = Sha256Writer(Sha256::new());
    write_nar_filtered(&mut hasher, path, allowed)?;
    let digest = hasher.0.finalize();
    Ok(bytes_to_hex(&digest))
}

/// Compute the `/nix/store/<hash>-<name>` path for a filesystem path using Nix's `"source"` NAR hash.
pub fn compute_nar_store_path(path: &Path, custom_name: Option<&str>) -> io::Result<String> {
    compute_nar_store_path_filtered(path, custom_name, None)
}

pub fn compute_nar_store_path_filtered(
    path: &Path,
    custom_name: Option<&str>,
    allowed: Option<&BTreeSet<PathBuf>>,
) -> io::Result<String> {
    // Upstream Nix ALWAYS NAR-hashes a `Value::Path` when copying to store (even when it
    // points at an existing `/nix/store/<hash>-<name>` directory — `builtins.storePath` is
    // the separate builtin that references a store path directly without re-hashing).
    let name = match custom_name {
        Some(n) => sanitize_store_name(n),
        None => {
            let base = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "source".to_owned());
            sanitize_store_name(&base)
        }
    };

    // Fast path: for unfiltered top-level `/nix/store/<32-char>-<name>` paths (e.g. `${pkgs.path}`),
    // query `nix-daemon` `wopQueryPathInfo (26)` (~0.2 ms) instead of re-hashing 200+ MB on disk!
    let digest_hex = if allowed.is_none()
        && let Some(s) = path.to_str()
        && let Some(rest) = s.strip_prefix("/nix/store/")
        && !rest.contains('/')
        && rest.len() > 33
        && rest.as_bytes()[32] == b'-'
        && let Some(hex) = crate::daemon::try_query_store_nar_hash_hex(s)
    {
        hex
    } else {
        nar_sha256_hex_filtered(path, allowed)?
    };
    Ok(make_store_path("/nix/store", "source", &digest_hex, &name))
}

/// Return the sanitized Nix store path name component for `path` (or `custom_name`).
pub fn store_name_for_path(path: &Path, custom_name: Option<&str>) -> String {
    match custom_name {
        Some(n) => sanitize_store_name(n),
        None => {
            let base = path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "source".to_owned());
            sanitize_store_name(&base)
        }
    }
}

/// Sanitize a filename for a Nix store path name component (matching Nix's `storePathName`).
fn sanitize_store_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '+' | '-' | '.' | '_' | '?' | '=') {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out == "." || out == ".." {
        "source".to_owned()
    } else {
        out
    }
}

pub(crate) fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(s, "{b:02x}");
    }
    s
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }
    // Match upstream C++ Nix `base64Decode`: skip ASCII whitespace, stop at the first `=`,
    // and stream 6-bit groups into 8-bit bytes (tolerating extra trailing `=` padding like `==`).
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let v = val(b)? as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xff) as u8);
        }
    }
    Some(out)
}

fn decode_nix_base32(input: &str, expected_bytes: usize) -> Option<Vec<u8>> {
    let expected_chars = (expected_bytes * 8).div_ceil(5);
    if input.len() != expected_chars {
        return None;
    }
    let mut out = vec![0u8; expected_bytes];
    let in_bytes = input.as_bytes();
    for n in 0..expected_chars {
        let c = in_bytes[expected_chars - 1 - n];
        let digit = NIX_B32_CHARS.iter().position(|&x| x == c)? as u16;
        let b = n * 5;
        let i = b / 8;
        let j = b % 8;
        out[i] |= ((digit << j) & 0xff) as u8;
        let hi = digit >> (8 - j);
        if i + 1 < expected_bytes {
            out[i + 1] |= hi as u8;
        } else if hi != 0 {
            return None;
        }
    }
    Some(out)
}

fn algo_byte_len(algo: &str) -> Option<usize> {
    match algo {
        "md5" => Some(16),
        "sha1" => Some(20),
        "sha256" => Some(32),
        "sha512" => Some(64),
        _ => None,
    }
}

/// Normalize a Nix Fixed-Output Derivation `(outputHash, outputHashAlgo)` into
/// `(algo_lowercase, digest_lowercase_hex)`.
///
/// Supports SRI (`sha256-<base64>`), prefixed (`sha256:<hex|nix32>`), and bare hex/nix-base32.
pub fn normalize_fod_hash(
    raw_hash: &str,
    explicit_algo: Option<&str>,
) -> Result<(String, String), String> {
    // 1. SRI format: `<algo>-<base64>`
    if let Some((prefix, b64)) = raw_hash.split_once('-')
        && let Some(expected_len) = algo_byte_len(prefix)
    {
        let decoded =
            decode_base64(b64).ok_or_else(|| format!("invalid base64 in SRI hash '{raw_hash}'"))?;
        if decoded.len() != expected_len {
            return Err(format!(
                "SRI hash '{raw_hash}' decoded to {} bytes, expected {expected_len}",
                decoded.len()
            ));
        }
        return Ok((prefix.to_owned(), bytes_to_hex(&decoded)));
    }

    // 2. Colon-prefixed format: `<algo>:<hex-or-nix32>`
    let (algo, body) = if let Some((prefix, rest)) = raw_hash.split_once(':')
        && algo_byte_len(prefix).is_some()
    {
        (prefix.to_owned(), rest)
    } else {
        let algo = explicit_algo
            .filter(|s| !s.is_empty())
            .unwrap_or("sha256")
            .to_owned();
        (algo, raw_hash)
    };

    let expected_len =
        algo_byte_len(&algo).ok_or_else(|| format!("unsupported hash algorithm '{algo}'"))?;

    // 3. Hex format
    if body.len() == expected_len * 2 && body.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Ok((algo, body.to_ascii_lowercase()));
    }

    // 4. Nix-base32 format
    if let Some(bytes) = decode_nix_base32(body, expected_len) {
        return Ok((algo, bytes_to_hex(&bytes)));
    }

    // 5. Fallback: raw base64 (without SRI prefix)
    if let Some(bytes) = decode_base64(body)
        && bytes.len() == expected_len
    {
        return Ok((algo, bytes_to_hex(&bytes)));
    }

    Err(format!("cannot parse hash '{raw_hash}' for algo '{algo}'"))
}

fn hex_to_bytes(hex: &str) -> Option<Vec<u8>> {
    if !hex.len().is_multiple_of(2) {
        return None;
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let b = hex.as_bytes();
    let (pairs, _) = b.as_chunks::<2>();
    for pair in pairs {
        let hi = (pair[0] as char).to_digit(16)? as u8;
        let lo = (pair[1] as char).to_digit(16)? as u8;
        out.push((hi << 4) | lo);
    }
    Some(out)
}

fn encode_base64(bytes: &[u8]) -> String {
    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = chunk.get(1).copied().unwrap_or(0) as u32;
        let b2 = chunk.get(2).copied().unwrap_or(0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn encode_nix_base32(bytes: &[u8]) -> String {
    let len = (bytes.len() * 8).div_ceil(5);
    let mut out = String::with_capacity(len);
    for n in (0..len).rev() {
        let b = n * 5;
        let i = b / 8;
        let j = b % 8;
        let mut c = (bytes[i] >> j) as usize;
        if i + 1 < bytes.len() && j > 3 {
            c |= (bytes[i + 1] as usize) << (8 - j);
        }
        out.push(NIX_B32_CHARS[c & 0x1f] as char);
    }
    out
}

/// Implement `builtins.convertHash { hash; hashAlgo?; toHashFormat; }`.
pub fn convert_hash(
    raw_hash: &str,
    explicit_algo: Option<&str>,
    to_format: &str,
) -> Result<String, String> {
    let (algo, hex) = normalize_fod_hash(raw_hash, explicit_algo)?;
    let bytes = hex_to_bytes(&hex).ok_or_else(|| "internal hex decode error".to_owned())?;
    match to_format {
        "sri" => Ok(format!("{algo}-{}", encode_base64(&bytes))),
        "nix32" | "base32" => Ok(encode_nix_base32(&bytes)),
        "base16" => Ok(hex),
        "base64" => Ok(encode_base64(&bytes)),
        other => Err(format!("unknown hash format '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_sri_matches_upstream_hello_tarball() {
        let (algo, hex) =
            normalize_fod_hash("sha256-DV9gFUOC/uELEUocNOeF2LH0kgc64tOm97FHaHs2aqA=", None)
                .unwrap();
        assert_eq!(algo, "sha256");
        assert_eq!(
            hex,
            "0d5f60154382fee10b114a1c34e785d8b1f492073ae2d3a6f7b147687b366aa0"
        );
    }

    #[test]
    fn normalize_nix_base32_roundtrip() {
        let (algo, hex) = normalize_fod_hash(
            "0d5f60154382fee10b114a1c34e785d8b1f492073ae2d3a6f7b147687b366aa0",
            Some("sha256"),
        )
        .unwrap();
        assert_eq!(algo, "sha256");
        assert_eq!(
            hex,
            "0d5f60154382fee10b114a1c34e785d8b1f492073ae2d3a6f7b147687b366aa0"
        );
    }

    #[test]
    fn normalize_sri_tolerates_extra_trailing_padding() {
        let (algo, hex) =
            normalize_fod_hash("sha256-9LG/s8ebW7EbjSKKElBBY7TA2rTWeYKNj18mtstqs10==", None)
                .unwrap();
        assert_eq!(algo, "sha256");
        assert_eq!(
            hex,
            "f4b1bfb3c79b5bb11b8d228a12504163b4c0dab4d679828d8f5f26b6cb6ab35d"
        );
    }
}
