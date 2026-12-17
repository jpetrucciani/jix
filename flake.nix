{
  description = "jix — High-performance Rust Nix evaluator, flake CLI & dev-env engine";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    let
      cargoToml = builtins.fromTOML (builtins.readFile ./Cargo.toml);
      mkJix = pkgs: pkgs.rustPlatform.buildRustPackage {
        pname = "jix";
        version = cargoToml.workspace.package.version;
        src = self;
        cargoLock.lockFile = ./Cargo.lock;
        cargoBuildFlags = [
          "-p"
          "jix-cli"
          "--features"
          "jit"
        ];
        # Differential & E2E tests invoke nix-instantiate; run in dev/CI instead of sandboxed build.
        doCheck = false;

        nativeBuildInputs = [ pkgs.installShellFiles ];

        postInstall = ''
          ln -s jix $out/bin/jix-lsp
          ln -s jix $out/bin/jix-comma

          mkdir -p $out/share/jix-direnv
          $out/bin/jix direnv-rc > $out/share/jix-direnv/direnvrc
          substituteInPlace $out/share/jix-direnv/direnvrc \
            --replace-fail 'jix print-dev-env' "$out/bin/jix print-dev-env"

          installShellCompletion --cmd jix \
            --bash <($out/bin/jix completions bash) \
            --fish <($out/bin/jix completions fish) \
            --zsh <($out/bin/jix completions zsh)
        '';

        meta = {
          description = "High-performance Rust Nix evaluator, flake CLI, and instant direnv dev-env engine";
          homepage = "https://github.com/jpetrucciani/jix";
          license = pkgs.lib.licenses.mit;
          mainProgram = "jix";
        };
      };

      mkJixPgo = pkgs:
        let
          base = mkJix pkgs;
          llvmPkg = pkgs.rustc.llvmPackages.llvm or pkgs.llvmPackages.llvm;
          trainingFile = ./scripts/pgo-train.nix;
        in
        base.overrideAttrs (old: {
          pname = "jix-pgo";
          nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [ llvmPkg ];
          preBuild = (old.preBuild or "") + ''
            pgoDir="$TMPDIR/jix-pgo-data"
            pgoTargetDir="$TMPDIR/jix-pgo-target"
            mkdir -p "$pgoDir"

            echo "PGO stage 1: building instrumented jix binary..."
            RUSTFLAGS="''${RUSTFLAGS:-} -Cprofile-generate=$pgoDir" \
              cargo build --release --offline --frozen -j "$NIX_BUILD_CORES" \
                --target-dir "$pgoTargetDir" -p jix-cli --features jit

            pgoBin="$pgoTargetDir/release/jix"

            echo "PGO stage 2: collecting profiles on realistic nixpkgs/NixOS/drv workload..."
            for run in 1 2 3 4; do
              JIX_NO_NIX=1 LLVM_PROFILE_FILE="$pgoDir/jix-''${run}-%p-%m.profraw" \
                "$pgoBin" eval --json "${trainingFile}" > /dev/null
            done
            JIX_NO_NIX=1 LLVM_PROFILE_FILE="$pgoDir/jix-strict-%p-%m.profraw" \
              "$pgoBin" eval --strict "${trainingFile}" > /dev/null
            LLVM_PROFILE_FILE="$pgoDir/jix-fold-%p-%m.profraw" \
              "$pgoBin" eval --expr "builtins.foldl' (a: b: a + b) 0 (builtins.genList (i: i * 3 + 1) 10000)" > /dev/null
            LLVM_PROFILE_FILE="$pgoDir/jix-lint-%p-%m.profraw" \
              "$pgoBin" lint "${trainingFile}" > /dev/null || true

            echo "PGO stage 3: merging profile data with llvm-profdata..."
            llvm-profdata merge -o "$pgoDir/merged.profdata" "$pgoDir"/*.profraw
            rm -rf "$pgoTargetDir"

            echo "PGO stage 4: handing off merged profile to cargoBuildHook (-Cprofile-use)..."
            export RUSTFLAGS="''${RUSTFLAGS:-} -Cprofile-use=$pgoDir/merged.profdata"
          '';
          meta = (old.meta or { }) // {
            description = "High-performance Rust Nix evaluator, flake CLI, and instant direnv dev-env engine (PGO-optimized)";
          };
        });

      nixosModule =
        { pkgs, lib, ... }:
        {
          key = "jix-nixos-module";
          imports = [ ./nix/nixos-module.nix ];
          programs.jix.package = lib.mkDefault (mkJix pkgs);
        };

      hmModule =
        { pkgs, lib, ... }:
        {
          key = "jix-hm-module";
          imports = [ ./nix/hm-module.nix ];
          programs.jix.package = lib.mkDefault (mkJix pkgs);
        };
    in
    flake-utils.lib.eachDefaultSystem
      (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          jix = mkJix pkgs;
          jix-pgo = mkJixPgo pkgs;
        in
        {
          packages = {
            inherit jix jix-pgo;
            default = jix;
          };

          devShells.default = pkgs.mkShell {
            packages = with pkgs; [
              rustc
              cargo
              rustfmt
              clippy
              rust-analyzer
              cargo-nextest
              nix
            ];
          };
        }) // {
      overlays = {
        default = _final: prev: {
          jix = mkJix prev;
          jix-pgo = mkJixPgo prev;
        };
        jix-builtins = import ./nix/jix-builtins-overlay.nix;
      };

      lib = {
        jixOverlay = import ./nix/jix-builtins-overlay.nix;
      };

      nixosModules = {
        jix = nixosModule;
        default = nixosModule;
      };

      homeManagerModules = {
        jix = hmModule;
        default = hmModule;
      };
    };
}
