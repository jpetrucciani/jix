{ pkgs ? import
    (fetchTarball {
      # nixup: pin=jpetrucciani/nix;
      name = "jpetrucciani-2026-12-06";
      url = "https://github.com/jpetrucciani/nix/archive/25e0ac4e8560434f14aac4f221969c3ed6df98c2.tar.gz";
      sha256 = "0iz683f0s462hafr7d520lbzbf2gv6i7qqp7cl9knwyg079khipr";
    })
    { overlays = [ _rust ]; }
, _rust ? import
    (fetchTarball {
      name = "oxalica-2026-12-06";
      url = "https://github.com/oxalica/rust-overlay/archive/3634862b2b099c01fad1fad1be7896458f22a279.tar.gz";
      sha256 = "1g2r50k2risn9w4qj3mp5aj44n92b0qcj114i1bvnr3xas6w9dg9";
    })
}:
let
  name = "jix";
  target = "x86_64-unknown-linux-musl";
  rust = pkgs.rust-bin.selectLatestNightlyWith (toolchain: toolchain.default.override {
    extensions = [ "rust-src" "rustc-dev" "rust-analyzer" ];
    targets = [ target ];
  });

  jfmt = pkgs.jfmt {
    extraGlobalExcludes = [
      "tests/e2e/**"
      "tla/**"
      "benchmarks/**"
      "Cargo.lock"
      "docs/node_modules/**"
      "docs/.vitepress/cache/**"
      "docs/.vitepress/dist/**"
      "docs/pnpm-lock.yaml"
    ];
    extraPrograms = {
      rustfmt = {
        enable = true;
        package = rust;
        edition = "2024";
      };
    };
  };

  envVars = {
    NIXUP = "0.0.15";
  };
  tools = with pkgs; {
    cli = [
      jfmt
      nixup
    ];
    rust = [
      cargo-zigbuild
      rust
      pkg-config
      openssl
    ];
    scripts = pkgs.lib.attrsets.attrValues scripts;
  };

  scripts = with pkgs; { };
  paths = pkgs.lib.flatten [ (builtins.attrValues tools) ];
  env = pkgs.buildEnv {
    inherit name paths; buildInputs = paths;
  };
in
(env.overrideAttrs (old: {
  inherit name;
  env = (old.env or { }) // envVars;
})) // { inherit scripts; }
