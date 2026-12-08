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
        in
        {
          packages = {
            inherit jix;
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
      overlays.default = _final: prev: {
        jix = mkJix prev;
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
