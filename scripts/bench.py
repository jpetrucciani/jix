#!/usr/bin/env python3
"""Standardized end-to-end benchmark harness: vanilla nix-instantiate vs jix."""

import json
import os
import statistics
import subprocess
import sys
import time

JIX = os.path.abspath("target/release/jix")
NIX = "nix-instantiate"

BENCHMARKS = [
    (
        "fib-25",
        "let fib = n: if n <= 1 then n else fib (n - 1) + fib (n - 2); in fib 25",
        True,
    ),
    (
        "list-pipeline",
        """let
             xs = builtins.genList (i: (i * 7919) - (i / 3) * 1000) 4000;
             ys = builtins.filter (x: x > 0) (builtins.map (x: x + 1) xs);
             sorted = builtins.sort (a: b: a < b) ys;
           in builtins.foldl' (acc: x: acc + x) 0 sorted""",
        True,
    ),
    (
        "attrset-heavy",
        """let
             entries = builtins.genList (i: { name = "key_${toString i}"; value = i * 3; }) 2000;
             s1 = builtins.listToAttrs entries;
             s2 = builtins.mapAttrs (n: v: v + 1) s1;
             s3 = s1 // s2;
             vals = builtins.attrValues s3;
           in builtins.foldl' (a: b: a + b) 0 vals""",
        True,
    ),
    (
        "string-json",
        """let
             items = builtins.genList (i: "item-${toString i}-foo-bar") 1500;
             joined = builtins.concatStringsSep "," items;
             replaced = builtins.replaceStrings [ "foo" "bar" ] [ "baz" "qux" ] joined;
             j = builtins.toJSON { text = replaced; count = builtins.stringLength replaced; };
           in (builtins.fromJSON j).count""",
        True,
    ),
    (
        "nixpkgs-lib",
        """let lib = import /etc/nixpkgs-path/lib; in {
             rev = lib.reverseList [ 1 2 3 4 5 6 7 8 ];
             flat = lib.flatten [ 1 [ 2 [ 3 [ 4 5 ] ] ] 6 ];
             fixed = lib.fix (self: { a = 1; b = self.a + 2; c = self.b * 10; });
             attrs = lib.filterAttrs (n: v: v > 1) { a = 1; b = 2; c = 3; d = 4; };
             sys = (lib.systems.elaborate { system = "x86_64-linux"; }).system;
           }""",
        True,
    ),
    (
        "nixpkgs-evalModules",
        """let
             lib = import /etc/nixpkgs-path/lib;
             m = lib.evalModules {
               modules = [
                 ({ lib, ... }: {
                   options.foo = lib.mkOption { type = lib.types.int; default = 1; };
                   options.bar = lib.mkOption { type = lib.types.listOf lib.types.str; default = []; };
                   options.nested.enabled = lib.mkOption { type = lib.types.bool; default = false; };
                 })
                 ({ lib, ... }: {
                   config.foo = lib.mkForce 42;
                   config.bar = [ "a" "b" ];
                   config.nested.enabled = lib.mkDefault true;
                 })
                 ({ lib, ... }: {
                   config.bar = lib.mkIf true [ "c" "d" ];
                 })
               ];
             };
           in m.config""",
        True,
    ),
    (
        "nixpkgs-hello-name",
        """(import /etc/nixpkgs-path { overlays = []; config = {}; }).hello.name""",
        True,
    ),
    (
        "nixpkgs-hello-outPath",
        """(import /etc/nixpkgs-path { overlays = []; config = {}; }).hello.outPath""",
        False,
    ),
    (
        "parallel-fanout",
        """let
             fib = n: if n <= 1 then n else fib (n - 1) + fib (n - 2);
             xs = builtins.genList (i: fib 21 + i) 16;
           in builtins.deepSeq xs (builtins.foldl' (a: b: a + b) 0 xs)""",
        True,
    ),
]


def run_timed(cmd, runs=5, warmup=1):
    out_text = None
    for _ in range(warmup):
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        out_text = p.stdout.strip()
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, check=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times.append(dt_ms)
        out_text = p.stdout.strip()
    return statistics.median(times), min(times), out_text


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else "gen"
    extra_jix_args = sys.argv[2:]
    results = {}

    print(f"=== Benchmarking: {label} (extra args: {extra_jix_args}) ===")
    print(
        f"{'Benchmark':<24} {'Nix (ms)':>10} {'jix (ms)':>10} {'Speedup':>10} {'Match':>8}"
    )
    print("-" * 68)

    for name, expr, check_exact in BENCHMARKS:
        nix_cmd = [NIX, "--eval", "--strict", "-E", expr]
        jix_cmd = [JIX, "eval", "--strict", *extra_jix_args, "-E", expr]

        nix_med, nix_min, nix_out = run_timed(nix_cmd, runs=5, warmup=1)
        jix_med, jix_min, jix_out = run_timed(jix_cmd, runs=5, warmup=1)

        matched = (
            (jix_out == nix_out) if check_exact else jix_out.endswith('-hello-2.12.3"')
        )
        speedup = nix_med / jix_med if jix_med > 0 else 0.0
        status = "OK" if matched else "DIFF!"
        print(
            f"{name:<24} {nix_med:>10.2f} {jix_med:>10.2f} {speedup:>9.2f}x {status:>8}"
        )
        if not matched:
            print(f"  NIX: {nix_out[:120]}")
            print(f"  JIX: {jix_out[:120]}")

        results[name] = {
            "nix_ms": round(nix_med, 2),
            "jix_ms": round(jix_med, 2),
            "jix_min_ms": round(jix_min, 2),
            "speedup": round(speedup, 2),
            "match": matched,
        }

    os.makedirs("benchmarks", exist_ok=True)
    out_path = f"benchmarks/{label}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
