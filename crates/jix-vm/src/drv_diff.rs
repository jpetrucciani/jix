//! Nix `.drv` ATerm parser & semantic derivation DAG differ (`jix diff` & `jix print-dev-env`).
//!
//! Reads `.drv` ATerms from either the in-memory `Vm::pending_drvs` map (zero disk writes!)
//! or existing `/nix/store/*.drv` files, and recursively pinpoints the exact root-cause
//! differences (env vars, builder/args, inputSrcs, or upstream inputDrvs) between two derivations.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;

use crate::vm::Vm;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedDrv {
    pub outputs: BTreeMap<String, (String, String, String)>,
    pub input_drvs: BTreeMap<String, Vec<String>>,
    pub input_srcs: Vec<String>,
    pub platform: String,
    pub builder: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
}

/// Parse a Nix ATerm `Derive([...],[...],[...],"...","...",[...],[...])`.
pub fn parse_drv_aterm(s: &str) -> Result<ParsedDrv, String> {
    let mut p = Parser {
        bytes: s.as_bytes(),
        pos: 0,
    };
    p.expect_bytes(b"Derive(")?;

    // 1. Outputs: [("name","path","hashAlgo","hash"), ...]
    p.expect_byte(b'[')?;
    let mut outputs = BTreeMap::new();
    while !p.peek_byte(b']') {
        if !outputs.is_empty() {
            p.expect_byte(b',')?;
        }
        p.expect_byte(b'(')?;
        let name = p.parse_str()?;
        p.expect_byte(b',')?;
        let path = p.parse_str()?;
        p.expect_byte(b',')?;
        let algo = p.parse_str()?;
        p.expect_byte(b',')?;
        let hash = p.parse_str()?;
        p.expect_byte(b')')?;
        outputs.insert(name, (path, algo, hash));
    }
    p.expect_byte(b']')?;
    p.expect_byte(b',')?;

    // 2. inputDrvs: [("/nix/store/...drv",["out",...]), ...]
    p.expect_byte(b'[')?;
    let mut input_drvs = BTreeMap::new();
    while !p.peek_byte(b']') {
        if !input_drvs.is_empty() {
            p.expect_byte(b',')?;
        }
        p.expect_byte(b'(')?;
        let drv = p.parse_str()?;
        p.expect_byte(b',')?;
        let outs = p.parse_str_list()?;
        p.expect_byte(b')')?;
        input_drvs.insert(drv, outs);
    }
    p.expect_byte(b']')?;
    p.expect_byte(b',')?;

    // 3. inputSrcs: ["/nix/store/...", ...]
    let input_srcs = p.parse_str_list()?;
    p.expect_byte(b',')?;

    // 4. platform
    let platform = p.parse_str()?;
    p.expect_byte(b',')?;

    // 5. builder
    let builder = p.parse_str()?;
    p.expect_byte(b',')?;

    // 6. args
    let args = p.parse_str_list()?;
    p.expect_byte(b',')?;

    // 7. env: [("k","v"), ...]
    p.expect_byte(b'[')?;
    let mut env = BTreeMap::new();
    while !p.peek_byte(b']') {
        if !env.is_empty() {
            p.expect_byte(b',')?;
        }
        p.expect_byte(b'(')?;
        let k = p.parse_str()?;
        p.expect_byte(b',')?;
        let v = p.parse_str()?;
        p.expect_byte(b')')?;
        env.insert(k, v);
    }
    p.expect_byte(b']')?;
    p.expect_byte(b')')?;

    Ok(ParsedDrv {
        outputs,
        input_drvs,
        input_srcs,
        platform,
        builder,
        args,
        env,
    })
}

/// Load a `ParsedDrv` from `vm.pending_drvs` first, falling back to reading `/nix/store/*.drv`.
pub fn load_drv(vm: &Vm, drv_path: &str) -> Result<ParsedDrv, String> {
    if let Some(pending) = vm.pending_drvs.get(drv_path) {
        return parse_drv_aterm(&pending.aterm);
    }
    let text = std::fs::read_to_string(drv_path)
        .map_err(|e| format!("cannot read derivation '{drv_path}': {e}"))?;
    parse_drv_aterm(&text)
}

/// Collect the full transitive closure of `(drv_path, out_path, name)` reachable from `root_drv`.
pub fn collect_drv_closure(vm: &Vm, root_drv: &str) -> Vec<(String, String, String)> {
    let mut visited = HashSet::new();
    let mut out = Vec::new();
    fn walk(
        vm: &Vm,
        drv_path: &str,
        visited: &mut HashSet<String>,
        out: &mut Vec<(String, String, String)>,
    ) {
        if !visited.insert(drv_path.to_owned()) {
            return;
        }
        if let Ok(parsed) = load_drv(vm, drv_path) {
            for dep in parsed.input_drvs.keys() {
                walk(vm, dep, visited, out);
            }
            let name = parsed
                .env
                .get("name")
                .cloned()
                .unwrap_or_else(|| drv_short_name(drv_path).to_owned());
            for (out_name, (out_path, _, _)) in &parsed.outputs {
                if !out_path.is_empty() {
                    let label = if out_name == "out" {
                        name.clone()
                    } else {
                        format!("{name}:{out_name}")
                    };
                    out.push((drv_path.to_owned(), out_path.clone(), label));
                }
            }
        }
    }
    walk(vm, root_drv, &mut visited, &mut out);
    out
}

/// Produce a human-readable semantic diff between two derivations (like `nix-diff`, built-in).
pub fn diff_derivations(
    vm: &Vm,
    drv_a: &str,
    drv_b: &str,
    max_depth: usize,
) -> Result<String, String> {
    if drv_a == drv_b {
        return Ok(format!("Derivations are identical:\n  {drv_a}\n"));
    }
    let mut out = String::new();
    let mut seen = HashSet::new();
    diff_rec(vm, drv_a, drv_b, 0, max_depth, &mut seen, &mut out)?;
    Ok(out)
}

fn diff_rec(
    vm: &Vm,
    drv_a: &str,
    drv_b: &str,
    depth: usize,
    max_depth: usize,
    seen: &mut HashSet<(String, String)>,
    out: &mut String,
) -> Result<(), String> {
    let indent = "  ".repeat(depth);
    let _ = writeln!(out, "{indent}- {drv_a}");
    let _ = writeln!(out, "{indent}+ {drv_b}");

    if !seen.insert((drv_a.to_owned(), drv_b.to_owned())) {
        let _ = writeln!(out, "{indent}  (already diffed above)");
        return Ok(());
    }
    if depth >= max_depth {
        let _ = writeln!(out, "{indent}  (max diff depth reached)");
        return Ok(());
    }

    let a = load_drv(vm, drv_a)?;
    let b = load_drv(vm, drv_b)?;

    if a.platform != b.platform {
        let _ = writeln!(
            out,
            "{indent}  • platform changed: {} -> {}",
            a.platform, b.platform
        );
    }
    if a.builder != b.builder {
        let _ = writeln!(
            out,
            "{indent}  • builder changed: {} -> {}",
            a.builder, b.builder
        );
    }
    if a.args != b.args {
        let _ = writeln!(out, "{indent}  • args changed:");
        let _ = writeln!(out, "{indent}    - {:?}", a.args);
        let _ = writeln!(out, "{indent}    + {:?}", b.args);
    }

    // Input srcs diff
    let srcs_a: BTreeSet<&str> = a.input_srcs.iter().map(|s| s.as_str()).collect();
    let srcs_b: BTreeSet<&str> = b.input_srcs.iter().map(|s| s.as_str()).collect();
    if srcs_a != srcs_b {
        let _ = writeln!(out, "{indent}  • inputSrcs changed:");
        for s in srcs_a.difference(&srcs_b) {
            let _ = writeln!(out, "{indent}    - {s}");
        }
        for s in srcs_b.difference(&srcs_a) {
            let _ = writeln!(out, "{indent}    + {s}");
        }
    }

    // Map old/new output store paths so we can distinguish pure cascading hash changes from real env edits!
    let mut renamed_paths: BTreeMap<String, String> = BTreeMap::new();
    let by_name_a = group_drvs_by_short_name(&a.input_drvs);
    let by_name_b = group_drvs_by_short_name(&b.input_drvs);

    let all_names: BTreeSet<&str> = by_name_a.keys().chain(by_name_b.keys()).copied().collect();

    let mut paired_changes: Vec<(&str, &str)> = Vec::new();
    let mut added_drvs: Vec<&str> = Vec::new();
    let mut removed_drvs: Vec<&str> = Vec::new();

    for name in all_names {
        let la = by_name_a.get(name).map(|v| v.as_slice()).unwrap_or(&[]);
        let lb = by_name_b.get(name).map(|v| v.as_slice()).unwrap_or(&[]);
        if la == lb {
            continue;
        }
        if la.len() == 1 && lb.len() == 1 {
            paired_changes.push((la[0], lb[0]));
            if let (Ok(pa), Ok(pb)) = (load_drv(vm, la[0]), load_drv(vm, lb[0])) {
                for (oname, (op_a, _, _)) in &pa.outputs {
                    if let Some((op_b, _, _)) = pb.outputs.get(oname)
                        && !op_a.is_empty()
                        && !op_b.is_empty()
                    {
                        renamed_paths.insert(op_a.clone(), op_b.clone());
                    }
                }
            }
        } else {
            let sa: BTreeSet<&str> = la.iter().copied().collect();
            let sb: BTreeSet<&str> = lb.iter().copied().collect();
            for r in sa.difference(&sb) {
                removed_drvs.push(r);
            }
            for add in sb.difference(&sa) {
                added_drvs.push(add);
            }
        }
    }

    // Env var diff (filtering out pure self-output path updates & cascading input path renames)
    let mut env_keys: BTreeSet<&str> = a
        .env
        .keys()
        .chain(b.env.keys())
        .map(|s| s.as_str())
        .collect();
    for out_name in a.outputs.keys() {
        env_keys.remove(out_name.as_str());
    }
    let mut env_diffs = Vec::new();
    for k in env_keys {
        let va = a.env.get(k);
        let vb = b.env.get(k);
        if va == vb {
            continue;
        }
        match (va, vb) {
            (Some(sa), Some(sb)) => {
                // Normalize known renamed input store paths to check if this env var itself changed
                let mut norm_a = sa.clone();
                for (old_p, new_p) in &renamed_paths {
                    if norm_a.contains(old_p) {
                        norm_a = norm_a.replace(old_p, new_p);
                    }
                }
                if norm_a != *sb {
                    env_diffs.push((k, Some(sa.as_str()), Some(sb.as_str())));
                }
            }
            (Some(sa), None) => env_diffs.push((k, Some(sa.as_str()), None)),
            (None, Some(sb)) => env_diffs.push((k, None, Some(sb.as_str()))),
            (None, None) => {}
        }
    }

    if !env_diffs.is_empty() {
        let _ = writeln!(out, "{indent}  • environment changed:");
        for (k, va, vb) in env_diffs {
            match (va, vb) {
                (Some(sa), Some(sb)) => {
                    let _ = writeln!(out, "{indent}    {k}:");
                    format_string_diff(sa, sb, &format!("{indent}      "), out);
                }
                (Some(sa), None) => {
                    let _ = writeln!(out, "{indent}    - {k} = {}", preview_str(sa));
                }
                (None, Some(sb)) => {
                    let _ = writeln!(out, "{indent}    + {k} = {}", preview_str(sb));
                }
                _ => {}
            }
        }
    }

    if !removed_drvs.is_empty() || !added_drvs.is_empty() {
        let _ = writeln!(out, "{indent}  • inputDrvs added/removed:");
        for r in removed_drvs {
            let _ = writeln!(out, "{indent}    - {r}");
        }
        for add in added_drvs {
            let _ = writeln!(out, "{indent}    + {add}");
        }
    }

    if !paired_changes.is_empty() {
        let _ = writeln!(
            out,
            "{indent}  • {} input derivation(s) changed:",
            paired_changes.len()
        );
        for (da, db) in paired_changes {
            diff_rec(vm, da, db, depth + 2, max_depth, seen, out)?;
        }
    }

    Ok(())
}

fn drv_short_name(drv_path: &str) -> &str {
    let base = drv_path.rsplit('/').next().unwrap_or(drv_path);
    let no_hash = if base.len() > 33 && base.as_bytes()[32] == b'-' {
        &base[33..]
    } else {
        base
    };
    no_hash.strip_suffix(".drv").unwrap_or(no_hash)
}

fn group_drvs_by_short_name<'a>(
    drvs: &'a BTreeMap<String, Vec<String>>,
) -> BTreeMap<&'a str, Vec<&'a str>> {
    let mut map: BTreeMap<&'a str, Vec<&'a str>> = BTreeMap::new();
    for k in drvs.keys() {
        map.entry(drv_short_name(k)).or_default().push(k.as_str());
    }
    map
}

fn preview_str(s: &str) -> String {
    if s.len() <= 160 && !s.contains('\n') {
        format!("{s:?}")
    } else {
        let first = s.lines().next().unwrap_or("");
        format!(
            "{:?}… ({} bytes, {} lines)",
            &first[..first.len().min(80)],
            s.len(),
            s.lines().count()
        )
    }
}

fn format_string_diff(a: &str, b: &str, prefix: &str, out: &mut String) {
    if !a.contains('\n') && !b.contains('\n') {
        let _ = writeln!(out, "{prefix}- {}", preview_str(a));
        let _ = writeln!(out, "{prefix}+ {}", preview_str(b));
        return;
    }
    let la: Vec<&str> = a.lines().collect();
    let lb: Vec<&str> = b.lines().collect();
    let sa: HashSet<&str> = la.iter().copied().collect();
    let sb: HashSet<&str> = lb.iter().copied().collect();
    let mut shown = 0usize;
    for line in &la {
        if !sb.contains(line) {
            let _ = writeln!(out, "{prefix}- {line}");
            shown += 1;
            if shown >= 20 {
                let _ = writeln!(out, "{prefix}  ... (truncated)");
                return;
            }
        }
    }
    for line in &lb {
        if !sa.contains(line) {
            let _ = writeln!(out, "{prefix}+ {line}");
            shown += 1;
            if shown >= 40 {
                let _ = writeln!(out, "{prefix}  ... (truncated)");
                return;
            }
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn peek_byte(&self, b: u8) -> bool {
        self.bytes.get(self.pos) == Some(&b)
    }

    fn expect_byte(&mut self, b: u8) -> Result<(), String> {
        if self.bytes.get(self.pos) == Some(&b) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!(
                "ATerm parse error at offset {}: expected '{}'",
                self.pos, b as char
            ))
        }
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + expected.len()) == Some(expected) {
            self.pos += expected.len();
            Ok(())
        } else {
            Err(format!(
                "ATerm parse error at offset {}: expected '{}'",
                self.pos,
                String::from_utf8_lossy(expected)
            ))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = Vec::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(String::from_utf8_lossy(&out).into_owned());
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape in ATerm string".to_owned());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'\\' => out.push(b'\\'),
                    b'"' => out.push(b'"'),
                    other => out.push(other),
                }
            } else {
                out.push(b);
            }
        }
        Err("unterminated ATerm string".to_owned())
    }

    fn parse_str_list(&mut self) -> Result<Vec<String>, String> {
        self.expect_byte(b'[')?;
        let mut out = Vec::new();
        while !self.peek_byte(b']') {
            if !out.is_empty() {
                self.expect_byte(b',')?;
            }
            out.push(self.parse_str()?);
        }
        self.expect_byte(b']')?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_aterm_roundtrip() {
        let aterm = r#"Derive([("out","/nix/store/aaaa-foo","","")],[("/nix/store/bbbb-bar.drv",["out"])],["/nix/store/cccc-src"],"x86_64-linux","/bin/sh",["-c","echo hi"],[("name","foo"),("msg","line1\nline2")])"#;
        let parsed = parse_drv_aterm(aterm).unwrap();
        assert_eq!(parsed.platform, "x86_64-linux");
        assert_eq!(parsed.builder, "/bin/sh");
        assert_eq!(parsed.args, vec!["-c", "echo hi"]);
        assert_eq!(
            parsed.env.get("msg").map(String::as_str),
            Some("line1\nline2")
        );
        assert_eq!(parsed.input_drvs.len(), 1);
        assert_eq!(parsed.input_srcs, vec!["/nix/store/cccc-src"]);
    }
}
