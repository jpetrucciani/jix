{ lib
, config
, pkgs
, ...
}:
let
  cfg = config.programs.jix;

  formatConfValue =
    v:
    if lib.isBool v then
      (if v then "true" else "false")
    else
      toString v;

  renderJixConf =
    settings:
    lib.concatStringsSep "\n"
      (
        lib.mapAttrsToList (k: v: "${k} = ${formatConfValue v}") settings
      )
    + "\n";

  jixBin = lib.getExe' cfg.package "jix";

  commaPkg = pkgs.runCommandLocal "jix-comma" { } ''
    mkdir -p $out/bin
    ln -s ${jixBin} $out/bin/,
  '';

  effectiveSettings =
    cfg.settings
    // lib.optionalAttrs (cfg.comma.flake != null) {
      comma-flake = cfg.comma.flake;
    };

  daemonArgs = [
    jixBin
    "daemon"
    "start"
    "--foreground"
    "--max-rss-mb"
    (toString cfg.daemon.maxRssMb)
  ]
  ++ lib.optional cfg.daemon.prewarm "--prewarm";
in
{
  options.programs.jix = {
    enable = lib.mkEnableOption "jix, a high-performance Rust Nix evaluator, flake CLI, and instant direnv dev-env engine";

    package = lib.mkOption {
      type = lib.types.package;
      default = pkgs.jix;
      defaultText = lib.literalExpression "pkgs.jix";
      description = ''
        The jix package to install (includes `jix`, `jix-lsp`, shell completions,
        and `share/jix-direnv/direnvrc`).
      '';
    };

    overrideDirenv = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = ''
        Whether to set `JIX_OVERRIDE_DIRENV=1` in session variables so existing
        `.envrc` files using `use nix` or `use flake` automatically try `jix`
        first and fall back cleanly to upstream Nix on error.
      '';
    };

    direnvIntegration = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = ''
        Whether to source jix's `direnvrc` in `programs.direnv.stdlib`,
        providing `use jix` (and optional `JIX_OVERRIDE_DIRENV=1` wrapping).
      '';
    };

    comma = {
      enable = lib.mkEnableOption "installing jix's native `,` command symlink (`bin/, -> jix`)";

      flake = lib.mkOption {
        type = lib.types.nullOr lib.types.str;
        default = null;
        example = "github:jpetrucciani/nix";
        description = ''
          Optional flake reference written as `comma-flake` in `~/.config/jix/jix.conf`
          for indexing custom packages and building missing binaries via `,` / `jix ,`.
        '';
      };
    };

    daemon = {
      enable = lib.mkEnableOption "the resident warm jix evaluator user daemon (`jixd`)";

      maxRssMb = lib.mkOption {
        type = lib.types.ints.unsigned;
        default = 2048;
        description = ''
          Maximum RSS memory cap in MiB before `jixd` automatically recycles its
          VM arena between requests (`0` disables automatic recycling).
        '';
      };

      prewarm = lib.mkOption {
        type = lib.types.bool;
        default = false;
        description = ''
          Whether to pass `--prewarm` to `jix daemon start` so `NIX_PATH`'s
          `nixpkgs` is pre-warmed in RAM on daemon startup.
        '';
      };
    };

    settings = lib.mkOption {
      type =
        with lib.types;
        attrsOf (oneOf [
          bool
          int
          str
          path
        ]);
      default = { };
      example = {
        cache = true;
        l15-cache = true;
        use-daemon = true;
      };
      description = ''
        User `jix` configuration written to `$XDG_CONFIG_HOME/jix/jix.conf`
        (`~/.config/jix/jix.conf`) in `key = value` format. Supported keys
        include `cache`, `l15-cache`, `use-daemon`, `cache-dir`,
        `default-nixpkgs`, and `store`.
      '';
    };
  };

  config = lib.mkIf cfg.enable {
    home.packages = [ cfg.package ] ++ lib.optional cfg.comma.enable commaPkg;

    home.sessionVariables = lib.mkIf cfg.overrideDirenv {
      JIX_OVERRIDE_DIRENV = "1";
    };

    programs.direnv.stdlib = lib.mkIf cfg.direnvIntegration (
      lib.mkAfter ''
        # jix direnv integration (`use jix` and optional `JIX_OVERRIDE_DIRENV=1`)
        source ${cfg.package}/share/jix-direnv/direnvrc
      ''
    );

    xdg.configFile."jix/jix.conf" = lib.mkIf (effectiveSettings != { }) {
      text = renderJixConf effectiveSettings;
    };

    systemd.user.services.jixd = lib.mkIf (cfg.daemon.enable && pkgs.stdenv.isLinux) {
      Unit = {
        Description = "jix resident warm Nix evaluator daemon (jixd)";
      };
      Service = {
        Type = "simple";
        ExecStart = lib.concatStringsSep " " daemonArgs;
        ExecStop = "${jixBin} daemon stop";
        Restart = "on-failure";
        RestartSec = 2;
      };
      Install = {
        WantedBy = [ "default.target" ];
      };
    };

    launchd.agents.jixd = lib.mkIf (cfg.daemon.enable && pkgs.stdenv.isDarwin) {
      enable = true;
      config = {
        ProgramArguments = daemonArgs;
        RunAtLoad = true;
        KeepAlive = {
          Crashed = true;
          SuccessfulExit = false;
        };
        ProcessType = "Background";
      };
    };
  };
}
