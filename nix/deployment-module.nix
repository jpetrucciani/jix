{ lib, config, ... }:
{
  options.deployment = {
    targetHost = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = config.networking.hostName or null;
      description = "SSH / ssh-ng:// destination host or IP for `jix fleet`.";
    };
    targetUser = lib.mkOption {
      type = lib.types.str;
      default = "root";
      description = "SSH user for `jix fleet` connections.";
    };
    targetPort = lib.mkOption {
      type = lib.types.nullOr lib.types.port;
      default = null;
      description = "Optional SSH port for `jix fleet` connections.";
    };
    buildOnTarget = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Build remotely on the target host via `ssh-ng://` instead of building locally and pushing.";
    };
    tags = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      description = "Tags used for `jix fleet --on @tag` filtering.";
    };
    allowLocalDeployment = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Allow deploying directly when running on this host.";
    };
    privilegeEscalationCommand = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ "sudo" "-H" "--" ];
      description = ''Privilege escalation command used for remote activation when `targetUser != "root"`.'';
    };
  };
}
