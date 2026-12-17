#![forbid(unsafe_code)]

use std::process::Command;

use jix_vm::Vm;

fn run_nix(expr: &str) -> Result<String, String> {
    let out = Command::new("nix-instantiate")
        .args(["--eval", "--strict", "-E", expr])
        .output()
        .expect("nix-instantiate must be installed for differential tests");
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).trim().to_owned())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).trim().to_owned())
    }
}

fn run_jix(expr: &str) -> Result<String, String> {
    let mut vm = Vm::new();
    let val = vm.eval_str(expr).map_err(|e| e.to_string())?;
    vm.format_value(val, true).map_err(|e| e.to_string())
}

fn assert_diff_eq(expr: &str) {
    let nix = run_nix(expr);
    let jix = run_jix(expr);
    match (nix, jix) {
        (Ok(n), Ok(j)) => assert_eq!(j, n, "mismatch for expression:\n  {expr}"),
        (Err(_), Err(_)) => {}
        (Ok(n), Err(je)) => {
            panic!("jix errored when nix succeeded for:\n  {expr}\n  nix: {n}\n  jix err: {je}")
        }
        (Err(ne), Ok(j)) => {
            panic!("jix succeeded when nix errored for:\n  {expr}\n  nix err: {ne}\n  jix: {j}")
        }
    }
}

#[test]
fn differential_arithmetic_and_operators() {
    let cases = [
        "1 + 2 * 3 - 4",
        "(-5) / 2",
        "5 / (-2)",
        "1.5 + 2",
        "1 + 2.5",
        "10.0 / 4",
        "1 == 1.0",
        "1 < 2 && 2 <= 2 && 3 > 2 && 3 >= 3",
        "false -> (throw \"not evaluated\")",
        "true -> false",
        "true || (throw \"not evaluated\")",
        "false && (throw \"not evaluated\")",
        "!true == false",
        "[ 1 2 ] ++ [ 3 4 ] ++ [ 5 ]",
        "[ 1 2 ] < [ 1 3 ]",
        "[ 1 2 ] < [ 1 2 0 ]",
        "\"abc\" < \"abd\"",
        "1-2",
        "(let a-b = 10; in a-b - 3)",
    ];
    for c in cases {
        assert_diff_eq(c);
    }
}

#[test]
fn differential_strings_and_indented_strings() {
    let cases = [
        r#""hello\nworld\t\"\\""#,
        r#""a ${"b ${"c"}"} d""#,
        r#""escaped \${not_interp}""#,
        "''\n  a\n    b\n  ''",
        "''\n  line1\n\n    line2\n  ''",
        "''\n  ''$foo '''bar'' ''\\n\n  ''",
        "let x = \"world\"; in ''\n  hello\n    ${x}\n  ''",
        "https://example.com/foo?bar=1",
        r#"let s = { __toString = self: "custom:${self.x}"; x = "ok"; }; in "v=${s}""#,
        r#"builtins.toString [ 1 true false null "a" [ 2 3 ] ]"#,
    ];
    for c in cases {
        assert_diff_eq(c);
    }
}

#[test]
fn differential_let_rec_inherit_and_with() {
    let cases = [
        "let x = 1; y = x + 2; in x + y",
        "let x = y + 1; y = 2; in x",
        "let x = throw \"boom\"; y = 7; in y",
        "rec { a = b + 1; b = c * 2; c = 10; }",
        "let { body = a + b; a = 10; b = 32; }",
        "let x = 1; y = 2; in { inherit x y; }",
        "let s = { a = 10; b = 20; }; in { inherit (s) a b; }",
        "let s = { a = 1; }; in rec { inherit (s) a; b = a + 1; }",
        "let x = 5; in rec { inherit x; y = x + 1; }",
        "with { a = 1; b = 2; }; a + b",
        "with { a = 1; }; with { a = 2; b = 3; }; a + b",
        "let a = 100; in with { a = 1; b = 2; }; a + b",
        "with { true = 42; x = 1; }; [ true x ]",
        "with throw \"lazy\"; 42",
        "let f = with { x = 10; }; y: x + y; in f 5",
    ];
    for c in cases {
        assert_diff_eq(c);
    }
}

#[test]
fn differential_attrsets_and_selection() {
    let cases = [
        "{ a.b.c = 1; a.b.d = 2; a.e = 3; }",
        "{ a = { b = 1; }; a.c = 2; }",
        "let k = \"dyn\"; in { ${k} = 1; ${null} = 2; \"a-${k}\" = 3; }",
        "({ a = 1; b = 2; } // { b = 20; c = 3; })",
        "{ a.b = 1; }.a.b",
        "{ a = 1; }.b.c or 42",
        "(1).a or 99",
        "{ a = { b = 1; }; }.a.c or { d = 2; }.d",
        "{ a.b = throw \"lazy\"; } ? a.b",
        "{ a = 1; } ? a.b",
        "let x = { a = 1; \"or\" = 2; }; in [ x.a x.or ]",
    ];
    for c in cases {
        assert_diff_eq(c);
    }
}

#[test]
fn differential_lambdas_patterns_and_functors() {
    let cases = [
        "(x: y: x + y) 3 4",
        "({ a, b }: a + b) { a = 10; b = 20; }",
        "({ a ? b + 1, b ? 2 }: a) {}",
        "({ a ? b + 1, b ? 2 }: a) { b = 10; }",
        "({ a ? 1, ... } @ args: args.a or a + args.extra) { extra = 5; }",
        "(args @ { a, ... }: a + args.b) { a = 3; b = 4; }",
        "builtins.functionArgs ({ a, b ? 1, c ? a, ... }: a)",
        "let f = { __functor = self: x: self.base + x; base = 10; }; in f 5",
        // Fixed-point combinator (core of nixpkgs `lib.fix`!)
        "let fix = f: let x = f x; in x; in fix (self: { a = 1; b = self.a + 2; c = self.b * 3; })",
        // Recursive fibonacci
        "let fib = n: if n <= 1 then n else fib (n - 1) + fib (n - 2); in fib 12",
    ];
    for c in cases {
        assert_diff_eq(c);
    }
}

#[test]
fn differential_builtins() {
    let cases = [
        "builtins.attrNames { z = 1; a = 2; m = 3; }",
        "builtins.attrValues { z = 1; a = 2; m = 3; }",
        "builtins.getAttr \"b\" { a = 1; b = 2; }",
        "builtins.hasAttr \"b\" { a = 1; b = 2; }",
        "builtins.removeAttrs { a = 1; b = 2; c = 3; } [ \"b\" \"missing\" ]",
        "builtins.intersectAttrs { a = 1; b = 2; } { b = 20; c = 30; }",
        "builtins.mapAttrs (n: v: \"${n}=${toString v}\") { a = 1; b = 2; }",
        "builtins.listToAttrs [ { name = \"a\"; value = 1; } { name = \"b\"; value = 2; } { name = \"a\"; value = 99; } ]",
        "builtins.catAttrs \"a\" [ { a = 1; } { b = 2; } { a = 3; } ]",
        "builtins.zipAttrsWith (n: vs: vs) [ { a = 1; } { a = 2; b = 3; } ]",
        "builtins.map (x: x * x) [ 1 2 3 4 ]",
        "builtins.filter (x: x > 2) [ 1 2 3 4 5 ]",
        "builtins.concatMap (x: [ x (x * 10) ]) [ 1 2 3 ]",
        "builtins.concatLists [ [ 1 2 ] [] [ 3 4 ] ]",
        "builtins.genList (i: i * 2) 5",
        "builtins.foldl' (acc: x: acc + x) 0 [ 1 2 3 4 5 ]",
        "builtins.sort (a: b: a < b) [ 5 2 8 1 9 2 3 ]",
        "builtins.partition (x: x > 3) [ 1 2 3 4 5 ]",
        "builtins.groupBy (x: if x > 2 then \"big\" else \"small\") [ 1 2 3 4 ]",
        "builtins.all (x: x > 0) [ 1 2 3 ]",
        "builtins.any (x: x == 2) [ 1 2 3 ]",
        "builtins.elem 2 [ 1 2 3 ]",
        "builtins.elemAt [ 10 20 30 ] 1",
        "builtins.head [ 1 2 3 ]",
        "builtins.tail [ 1 2 3 ]",
        "builtins.length [ 1 2 3 ]",
        "builtins.stringLength \"hello\"",
        "builtins.substring 1 3 \"abcdef\"",
        "builtins.substring 2 (-1) \"abcdef\"",
        "builtins.concatStringsSep \", \" [ \"a\" \"b\" \"c\" ]",
        "builtins.replaceStrings [ \"oo\" \"a\" ] [ \"0\" \"@\" ] \"foobar\"",
        "builtins.match \"([a-z]+)-([0-9]+)\" \"foo-123\"",
        "builtins.split \"([0-9]+)\" \"a12b34c\"",
        "builtins.hashString \"sha256\" \"hello world\"",
        "builtins.parseDrvName \"my-pkg-1.2.3-rc1\"",
        "builtins.splitVersion \"1.2.3-pre4\"",
        "[ (builtins.compareVersions \"1.2\" \"1.10\") (builtins.compareVersions \"1.0pre1\" \"1.0\") (builtins.compareVersions \"2.0\" \"2.0\") ]",
        "builtins.baseNameOf \"/a/b/c.nix\"",
        "builtins.dirOf \"/a/b/c.nix\"",
        "builtins.placeholder \"out\"",
        "builtins.toJSON { b = [ 1 true null \"hi\" ]; a = 42; }",
        "builtins.fromJSON (builtins.toJSON { b = [ 1 true null \"hi\" ]; a = 42; })",
        "builtins.toXML { a = []; b = {}; c = [ [] {} ]; d = { x = {}; y = []; z = 42; }; }",
        "builtins.tryEval (throw \"catch me\")",
        "builtins.tryEval (assert false; 1)",
        "builtins.tryEval 42",
        "builtins.genericClosure { startSet = [ { key = 1; } ]; operator = item: if item.key < 4 then [ { key = item.key + 1; } ] else []; }",
        "[ (builtins.typeOf null) (builtins.typeOf true) (builtins.typeOf 1) (builtins.typeOf 1.5) (builtins.typeOf \"s\") (builtins.typeOf [ ]) (builtins.typeOf { }) (builtins.typeOf (x: x)) ]",
    ];
    for c in cases {
        assert_diff_eq(c);
    }
}

#[test]
fn differential_derivation_hashes() {
    // Verify that jix's `derivation` + `derivationStrict` computes the EXACT same
    // `.drv` and `outPath` store hashes and string contexts as upstream Nix!
    let expr = r#"
      let
        d = derivation {
          name = "jix-diff-test";
          system = "x86_64-linux";
          builder = "/bin/sh";
          args = [ "-c" "echo hi > $out" ];
        };
      in {
        outPath = builtins.unsafeDiscardStringContext d.outPath;
        drvPath = builtins.unsafeDiscardStringContext d.drvPath;
        hasCtx = builtins.hasContext d.outPath;
      }
    "#;
    assert_diff_eq(expr);

    // Multi-stage dependent derivation DAG: verifies exact `hashDerivationModulo`
    // and `text:ref1:ref2:...` `.drv` store path hashing against upstream Nix!
    let dag_expr = r#"
      let
        a = derivation {
          name = "jix-dag-a";
          system = "x86_64-linux";
          builder = "/bin/sh";
          args = [ "-c" "echo A > $out" ];
        };
        b = derivation {
          name = "jix-dag-b";
          system = "x86_64-linux";
          builder = "/bin/sh";
          args = [ "-c" "echo ${a} > $out" ];
        };
      in {
        a_out = builtins.unsafeDiscardStringContext a.outPath;
        a_drv = builtins.unsafeDiscardStringContext a.drvPath;
        b_out = builtins.unsafeDiscardStringContext b.outPath;
        b_drv = builtins.unsafeDiscardStringContext b.drvPath;
      }
    "#;
    assert_diff_eq(dag_expr);
}

#[test]
fn differential_error_cases() {
    let fail_cases = [
        "1 + \"a\"",
        "1 / 0",
        "assert false; 1",
        "throw \"boom\"",
        "abort \"fatal\"",
        "builtins.tryEval (abort \"not caught\")",
        "builtins.tryEval (1 + \"a\")",
        "let x = x; in x",
        "({ a }: a) {}",
        "({ a }: a) { a = 1; b = 2; }",
        "{ a = 1; a = 2; }",
        "builtins.head []",
        "builtins.elemAt [ 1 ] 5",
    ];
    for c in fail_cases {
        assert_diff_eq(c);
    }
}

#[test]
fn differential_regressions_and_edge_cases() {
    let cases = [
        // Lexical `with` isolation (caller `with` must not leak into callees/thunks)
        "let f = x: with { a = 1; }; a + x; in with { a = 999; }; f 10",
        // Deep tail recursion (exercises Op::TailCall in O(1) stack space!)
        "let countdown = n: if n == 0 then 0 else countdown (n - 1); in countdown 2500",
        // Large 64-bit ints beyond 47-bit NaN-boxed inline range (exercises BigInt boxing)
        "(100000000000000 * 1000) + 7",
        "(-100000000000000 * 1000) - 9",
        // Search path tryEval catchability
        "builtins.tryEval <jix-nonexistent-search-path>",
        // Parallel deepSeq on independent recursive thunks
        "let fib = n: if n <= 1 then n else fib (n - 1) + fib (n - 2); xs = builtins.genList (i: fib 15 + i) 12; in builtins.deepSeq xs xs",
        // Extra builtins used by nixpkgs
        "builtins.addErrorContext \"ctx\" 42",
        "builtins.hashString \"sha512\" \"jix\"",
        "builtins.tryEval (builtins.unsafeGetAttrPos \"a\" { a = 1; })",
        // Daily-driver builtins: fromTOML, convertHash, derivation equality
        "builtins.fromTOML \"[pkg]\\nname = \\\"jix\\\"\\nver = 2\\n[pkg.flags]\\nfast = true\\n\"",
        "builtins.convertHash { hash = \"0000000000000000000000000000000000000000000000000000\"; hashAlgo = \"sha256\"; toHashFormat = \"sri\"; }",
        "({ type = \"derivation\"; outPath = \"/a\"; f = x: x; } == { type = \"derivation\"; outPath = \"/a\"; g = y: y; })",
        "({ type = \"derivation\"; outPath = \"/a\"; } == { type = \"derivation\"; outPath = \"/b\"; })",
        // Lazy nested dynamic attrsets (regression from nixpkgs opentelemetry-api `passthru.tests.${self.pname}`)
        "({ a.${throw \"boom\"} = 1; b = 2; }).b",
        // Nix `$$` maximal-munch rule in strings (regression from nixpkgs libressl `$${ldLibPathEnvName}`)
        "let x = \"HI\"; in { dq = \"$${x}\"; dq3 = \"$$${x}\"; ind = ''$${x}''; ind3 = ''$$${x}''; }",
        // Curried 2-arg foldl'/sort fast paths + lexical path normalization (NixOS voyager parity regressions)
        "builtins.foldl' (a: b: a + b) 0 (builtins.genList (i: i * 2) 128)",
        "builtins.sort (a: b: a < b) (builtins.genList (i: 128 - i) 64)",
        "builtins.sort (a: b: a > b) (builtins.genList (i: i) 64)",
        "builtins.pathExists (\"/etc/passwd/../passwd\")",
    ];
    for c in cases {
        assert_diff_eq(c);
    }

    // Real nixpkgs/lib + NixOS evalModules differential check when nixpkgs is present
    if std::path::Path::new("/etc/nixpkgs-path/lib").exists() {
        assert_diff_eq(
            r#"let lib = import /etc/nixpkgs-path/lib; in {
                 rev = lib.reverseList [ 1 2 3 ];
                 flat = lib.flatten [ 1 [ 2 [ 3 ] ] ];
                 fixed = lib.fix (self: { a = 1; b = self.a + 2; });
               }"#,
        );
        assert_diff_eq(
            r#"let
                 lib = import /etc/nixpkgs-path/lib;
                 m = lib.evalModules {
                   modules = [
                     ({ lib, ... }: { options.x = lib.mkOption { type = lib.types.int; default = 1; }; })
                     ({ lib, ... }: { config.x = lib.mkForce 99; })
                   ];
                 };
               in m.config"#,
        );
        // Full 621-derivation nixpkgs binary-cache hash parity check (`hello.outPath` & `hello.drvPath`)!
        // Run on a 16 MB stack so unoptimized `cargo test` debug frames don't hit the 2 MB test-thread cap.
        std::thread::Builder::new()
            .stack_size(16 * 1024 * 1024)
            .spawn(|| {
                assert_diff_eq(
                    r#"let p = import /etc/nixpkgs-path {}; in {
                         out = builtins.unsafeDiscardStringContext p.hello.outPath;
                         drv = builtins.unsafeDiscardStringContext p.hello.drvPath;
                       }"#,
                );
            })
            .unwrap()
            .join()
            .unwrap();
    }
}

#[test]
fn differential_filtered_builtins_path_repath_and_readdir() {
    // Run jix BEFORE nix-instantiate on a unique temp tree so the filtered store path does
    // not yet exist in `/nix/store`: guarantees jix's pending-store-path view matches Nix
    // bit-for-bit across `readDir`, `pathExists`, nested `builtins.path`, and `filterSource`.
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir =
        std::env::temp_dir().join(format!("jix_diff_filtered_{}_{nonce}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join(".direnv")).unwrap();
    std::fs::write(dir.join("uv.lock"), format!("nonce = {nonce}\n")).unwrap();
    std::fs::write(dir.join("pyproject.toml"), "[project]\nname = \"demo\"\n").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(
        "/nonexistent/sandbox-missing/python",
        dir.join(".direnv/python"),
    )
    .unwrap();

    let expr = format!(
        r#"let
          src1 = builtins.path {{
            path = {root};
            name = "source";
            filter = p: _t:
              let b = builtins.baseNameOf p; in b == "uv.lock" || b == "pyproject.toml";
          }};
          src2 = builtins.path {{ path = src1; name = "source"; }};
          src3 = builtins.path {{
            path = src1;
            name = "only-lock";
            filter = p: _t: builtins.baseNameOf p == "uv.lock";
          }};
        in {{
          s1 = builtins.unsafeDiscardStringContext src1;
          s2 = builtins.unsafeDiscardStringContext src2;
          s3 = builtins.unsafeDiscardStringContext src3;
          rd = builtins.readDir src1;
          hasDirenv = builtins.pathExists "${{src1}}/.direnv";
          hasLock = builtins.pathExists "${{src1}}/uv.lock";
        }}"#,
        root = dir.display()
    );

    let jix = run_jix(&expr).expect("jix evaluation failed");
    let out = Command::new("nix-instantiate")
        .args(["--eval", "--strict", "--read-write-mode", "-E", &expr])
        .output()
        .expect("nix-instantiate must be installed for differential tests");
    assert!(
        out.status.success(),
        "nix-instantiate failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let nix = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    assert_eq!(jix, nix, "filtered builtins.path parity mismatch");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn differential_lazy_attrset_ifd_strict_json_and_write_to() {
    // End-to-end differential regression test for IFD inside a lazy attrset
    // (e.g. `{ baseBin = "${builtins.readFile profileDefault}/bin"; }`) evaluated via
    // `jix eval --strict`, `--json`, and `--write-to` when the `.drv` is not yet in `/nix/store`.
    let nixpkgs = std::path::Path::new("/etc/nixpkgs-path");
    let daemon_sock = std::path::Path::new("/nix/var/nix/daemon-socket/socket");
    if !nixpkgs.exists() || !daemon_sock.exists() {
        return;
    }

    let exe = env!("CARGO_BIN_EXE_jix");
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!("jix-diff-ifd-{}-{nonce}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);

    let make_expr = |tag: &str, payload: &str| {
        format!(
            r#"let
              pkgs = import /etc/nixpkgs-path {{}};
              profileDefault = pkgs.runCommand "jix-ifd-{tag}-{pid}-{nonce}" {{}} ''
                echo -n "{payload}" > $out
              '';
            in {{
              baseBin = "${{builtins.readFile profileDefault}}/bin";
            }}"#,
            pid = std::process::id(),
        )
    };

    // 1. `--strict` (brand-new never-built `.drv` realized on the fly by `jix eval`)
    let expr_strict = make_expr("strict", "/nix/store/fake-profile-strict");
    let jix_strict = Command::new(exe)
        .args([
            "eval",
            "--option",
            "cache",
            "false",
            "--strict",
            "-E",
            &expr_strict,
        ])
        .output()
        .expect("run jix eval --strict");
    assert!(
        jix_strict.status.success(),
        "jix eval --strict IFD failed: {}",
        String::from_utf8_lossy(&jix_strict.stderr)
    );
    let nix_strict = Command::new("nix-instantiate")
        .args([
            "--eval",
            "--strict",
            "--read-write-mode",
            "-E",
            &expr_strict,
        ])
        .output()
        .expect("run nix-instantiate --strict");
    assert!(
        nix_strict.status.success(),
        "nix-instantiate failed: {}",
        String::from_utf8_lossy(&nix_strict.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&jix_strict.stdout).trim(),
        String::from_utf8_lossy(&nix_strict.stdout).trim(),
        "jix eval --strict IFD parity mismatch"
    );

    // 2. `--json` (brand-new never-built `.drv` realized on the fly by `jix eval --json`)
    let expr_json = make_expr("json", "/nix/store/fake-profile-json");
    let jix_json = Command::new(exe)
        .args([
            "eval", "--option", "cache", "false", "--json", "-E", &expr_json,
        ])
        .output()
        .expect("run jix eval --json");
    assert!(
        jix_json.status.success(),
        "jix eval --json IFD failed: {}",
        String::from_utf8_lossy(&jix_json.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&jix_json.stdout).trim(),
        r#"{"baseBin":"/nix/store/fake-profile-json/bin"}"#,
    );

    // 3. `--write-to` (brand-new never-built `.drv` realized on the fly by `jix eval --write-to`)
    let expr_write = make_expr("write", "/nix/store/fake-profile-write");
    let out_dir = tmp.join("written");
    let jix_write = Command::new(exe)
        .args([
            "eval",
            "--option",
            "cache",
            "false",
            "--write-to",
            &out_dir.display().to_string(),
            "-E",
            &expr_write,
        ])
        .output()
        .expect("run jix eval --write-to");
    assert!(
        jix_write.status.success(),
        "jix eval --write-to IFD failed: {}",
        String::from_utf8_lossy(&jix_write.stderr)
    );
    assert_eq!(
        std::fs::read_to_string(out_dir.join("baseBin")).unwrap(),
        "/nix/store/fake-profile-write/bin",
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
