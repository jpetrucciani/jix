# Fleet Manager (`jix fleet`)

`jix fleet` is a fast, zero-migration fleet manager that evaluates **existing Colmena `hive.nix` files unmodified** as well as flake `nixosConfigurations` and `darwinConfigurations` — all inside a single shared `Vm` with warm L1.5 bytecode caching.

It combines:
- **Colmena `hive.nix` compatibility** (`meta`, `defaults`, per-node modules, lazy `nodes`, and `deployment.*` metadata)
- **Terraform-style `apply`** (`nvd` `diff-closures` matrix → `[y/N/d(iff)]` confirmation → `-y` / `--auto-approve`)
- **Colmena-style live streaming progress UI** (sticky summary header, permanent `✓`/`✗` milestones, and live per-host spinning systemd lines)
- **Parallel native `ssh-ng://` `buildOnTarget`** (pipelining straight into activation as each host finishes)
- **Interactive drift & health TUI** (`jix fleet status --tui`) and fast metadata-only `jix fleet exec`

---

## Configuration Sources

When neither `-f` nor `--flake` is passed, `jix fleet` auto-detects:
1. `./hive.nix` (Colmena hive mode)
2. `./flake.nix` (flake `nixosConfigurations` / `darwinConfigurations` mode)

### Colmena `hive.nix` Compatibility (Zero Migration)

Existing Colmena hives work as-is without modifying a single line:

```nix
# hive.nix (standard Colmena format)
let
  pins = import ../shared/pins.nix;
  nixpkgs = pins.pkgs_x86;
in
{
  meta = {
    inherit nixpkgs;
    name = "petronet";
  };

  defaults = { config, modulesPath, ... }: {
    deployment.buildOnTarget = true;
    deployment.targetUser = "jacobi";
    # shared NixOS modules & config...
  };

  avalon = _: {
    deployment.targetHost = "100.125.216.33";
    deployment.tags = [ "home" "petro" ];
    networking.hostName = "avalon";
    # ...
  };

  estero = _: {
    deployment.targetHost = "100.87.18.20";
    deployment.tags = [ "home" "petro" ];
    deployment.buildOnTarget = nixpkgs.lib.mkForce false; # build locally + push
    networking.hostName = "estero";
    # ...
  };
}
```

#### Supported `meta` & `deployment.*` Options

| Option | Default | Behavior |
| --- | --- | --- |
| `meta.nixpkgs` | `<nixpkgs>` | Evaluated `pkgs` attrset, path, or function |
| `meta.nodeNixpkgs.<node>` | `meta.nixpkgs` | Per-node nixpkgs override |
| `meta.specialArgs` / `meta.nodeSpecialArgs.<node>` | `{}` | Passed into NixOS module evaluation alongside `name` and lazy `nodes` |
| `defaults` / `network.defaults` | `{}` | Shared NixOS module applied to every node |
| `deployment.targetHost` | node name | SSH / `ssh-ng://` destination host or IP |
| `deployment.targetUser` | `"root"` | SSH user |
| `deployment.targetPort` | `null` (22) | Optional SSH port |
| `deployment.buildOnTarget` | `false` *(auto `true` cross-OS in flake mode)* | `true` builds directly on the host via native `ssh-ng://`; `false` batch-builds locally and pushes closure in parallel |
| `deployment.tags` | `[]` | Enables `--on @tag` filtering |
| `deployment.allowLocalDeployment` | `false` | When `true` on a matching OS/host (or `targetHost = null`), probes, builds, activates, and runs `exec` locally without SSH |
| `deployment.privilegeEscalationCommand` | `[ "sudo" "-H" "--" ]` | Prefix used for activation & rollback when non-root (`[]` disables escalation) |

### Flake Fleets (`--flake`)

Works directly against standard `nixosConfigurations` and `darwinConfigurations` with zero flake-input coupling. Host configurations stay in `nixosConfigurations.<host>` / `darwinConfigurations.<host>`, and optional deploy metadata can be declared in a top-level `fleet` output using the same Colmena option names:

```nix
# flake.nix
{
  outputs = { ... }: {
    nixosConfigurations.voyager = ...;
    darwinConfigurations.styx = ...;
    darwinConfigurations.pluto = ...;

    fleet = {
      defaults = {
        targetUser = "jacobi";
      };
      voyager = {
        targetHost = "100.64.0.10";
        tags = [ "nixos" "server" ];
      };
      styx = {
        targetHost = "100.102.221.30"; # cross-OS Linux -> Darwin auto-defaults buildOnTarget = true
        tags = [ "darwin" "server" ];
      };
      pluto = {
        targetHost = null;             # local-only: deploys locally when running on pluto (macOS)
        allowLocalDeployment = true;
        tags = [ "darwin" "laptop" ];
      };
    };
  };
}
```

```bash
jix fleet eval --flake ~/cfg --on voyager,styx
jix fleet apply --flake ~/cfg --on @darwin
jix fleet exec --flake ~/cfg --on @server -- uptime
jix fleet status --flake ~/cfg --tui
```

#### Flake Metadata Precedence & Laziness

- **Hosts defined in `flake.fleet.<host>`:** resolve strictly from `--host-map` → `flake.fleet.<host>` → `flake.fleet.defaults` → built-in defaults. `jix fleet exec` and `--on @tag` filtering **never evaluate** `nixosConfigurations` / `darwinConfigurations` for those hosts, and `exec` / `eval` / `apply` always see identical metadata.
- **Hosts omitted from `flake.fleet`:** fall back passively to `--host-map` → `config.deployment.*` (if defined, e.g. Colmena modules) → `flake.fleet.defaults` → built-in defaults.
- **Cross-OS `buildOnTarget`:** when `buildOnTarget` is omitted on a remote host whose OS differs from the local machine (e.g. Linux → `darwinConfigurations`, or macOS → `nixosConfigurations`), `jix` defaults `buildOnTarget = true` so the target builds natively over `ssh-ng://`. Override explicitly via `buildOnTarget = false` or `--local-build`.
- **Safe `allowLocalDeployment`:** local activation only triggers when `allowLocalDeployment = true`, the target OS matches the local machine, and either `targetHost = null`, `targetHost` is `localhost`/`127.0.0.1`/`::1`, or the host/node name matches the local hostname. Hosts with `targetHost = null` are safely marked `local-only` from other machines instead of attempting SSH.

---

## Lazy Subset Selection (`--on`)

Every `jix fleet` subcommand accepts `--on <selector>` with comma-separated terms:

| Pattern | Meaning | Evaluation Cost |
| --- | --- | --- |
| `--on avalon,estero` | Exact node names | **Lazy:** unselected nodes are never evaluated |
| `--on 'k8s-*'` | Wildcard globs (`*`, `?`) | **Lazy:** unselected nodes are never evaluated |
| `--on @petro` | Nodes containing tag `petro` | **Lazy with `flake.fleet`:** checks `flake.fleet.<host>.tags` without evaluating system configs; in `hive.nix` / passive flake mode evaluates only `config.deployment.tags` before forcing `toplevel` on matched nodes |
| `--on @prod,!canary,!@staging` | Combine tags, names, and `!` exclusions | Skips excluded nodes cleanly |

---

## Subcommands

### `jix fleet eval`

Evaluates selected nodes in one shared `Vm` and prints their target, build mode (`remote` vs `local`), tags, and `.drv` path (zero SSH):

```bash
jix fleet eval -f ./hive.nix
jix fleet eval -f ./hive.nix --on avalon --json
```

### `jix fleet build`

Evaluates and builds selected hosts, honoring `deployment.buildOnTarget`:
- Local-build hosts batch into a single `build_derivations_with_store` session.
- Remote `buildOnTarget = true` hosts build **in parallel** over native `ssh-ng://`.

```bash
jix fleet build -f ./hive.nix --on avalon,estero
jix fleet build -f ./hive.nix --dry-run
jix fleet build -f ./hive.nix --local-build         # override buildOnTarget -> local
jix fleet build -f ./hive.nix --build-on-target     # override -> remote ssh-ng://
jix fleet build -f ./hive.nix --no-forward-caches   # skip forwarding local substituters/keys
```

### `jix fleet apply` (Terraform-Style Plan, Confirm & Live Stream)

1. Evaluates selected nodes in one shared `Vm`.
2. Probes live `/run/current-system` closures on all hosts in parallel via `ssh-ng://` and prints a unified `nvd`-style **`diff-closures` matrix** (`UPG / DWN / ADD / REM / SIZE DELTA`).
3. Prompts before mutating any host:
   ```text
   Apply this plan to 2 host(s) [action: switch]? [y/N/d(iff)]:
   ```
   Press `d` to inspect full per-package version diffs for every host before confirming, or pass **`-y` / `--auto-approve`** (`--yes`) to skip the prompt.
4. Pipelines builds + closure pushes + streaming SSH activation (`restarting systemd...`, `restarting the following units: ...`), optional `--health-cmd`, and automatic `--rollback-on-fail` inside a live Colmena-style multi-line progress view:

```text
 INFO Using configuration: /home/jacobi/dev/ops/petro/hive.nix
        (...) ✓  2s Evaluated avalon, estero
        (...) ✓  1s Probed live closures on 2 host(s)
              ⠹ 48s 2 running, 2 succeeded
       avalon ✓ 31s Built "/nix/store/...-nixos-system-avalon-..." on target node
       estero ✓ 39s Built "/nix/store/...-nixos-system-estero-..." on target node
       avalon ⠦ 17s restarting the following units: syncthing.service, tailscaled.service
       estero ⠦  9s restarting systemd...
```

```bash
# Interactive Terraform-style plan + diff + confirm
jix fleet apply -f ./hive.nix --on avalon,estero --rollback-on-fail

# Non-interactive CI / script apply
jix fleet apply -f ./hive.nix --on @home -y --action switch --health-cmd "systemctl is-system-running --wait"

# Plan-only dry run with full per-package diffs
jix fleet apply -f ./hive.nix --dry-run --show-diff
```

### `jix fleet exec`

Runs an ad-hoc shell command in parallel across selected hosts via SSH (or locally via `sh -c` for `allowLocalDeployment` local hosts). Uses a **metadata-only fast evaluation** — never forces `system.build.toplevel.drvPath`, and for hosts in `flake.fleet` skips evaluating `nixosConfigurations` / `darwinConfigurations` completely — so it starts executing in milliseconds:

```bash
jix fleet exec -f ./hive.nix --on avalon,estero -- uptime
jix fleet exec -f ./hive.nix --on @home --json -- df -h /nix/store
```

### `jix fleet status [--tui]`

Probes all selected hosts in parallel over SSH + `ssh-ng://` for:
- Live closure drift vs your `hive.nix` / flake (`UPG`, `DWN`, `ADD`, `REM`, `SIZE DELTA`)
- **Reboot-needed** detection (comparing `/run/booted-system/kernel` vs `/run/current-system/kernel`)
- Uptime and `/nix/store` free space

```bash
# Table or JSON report
jix fleet status -f ./hive.nix
jix fleet status -f ./hive.nix --json

# Interactive TUI dashboard
jix fleet status -f ./hive.nix --tui
```

#### `jix fleet status --tui` Keybindings

| Key | Action |
| --- | --- |
| `j` / `k` / `↑` `↓` | Move selection cursor (`g` / `G` top/bottom) |
| `f` | Cycle filter: `all` → `drifted` → `reboot-needed` |
| `/` | Live search by host name, IP, or tag |
| `d` / `Enter` | Toggle full per-package `nvd` closure diff for selected host |
| `a` | Apply selected host (exits TUI cleanly, prompts `[y/N]`, then refreshes) |
| `r` | Re-probe all hosts live |
| `q` / `Esc` | Close diff / clear search / quit |

## SSH, Permissions & Rollback Notes

- **Non-interactive SSH (`BatchMode=yes`):** All concurrent `jix fleet` SSH and `ssh-ng://` calls run with `-o BatchMode=yes` and honor your `~/.ssh/config` host-key policy without forcing `StrictHostKeyChecking=accept-new`. If a host key is unknown, `jix` fails fast with a copy-pasteable `ssh <user>@<host>` verification hint instead of hanging on `/dev/tty`.
- **Fast Tailscale & WAN transfers:** Both `buildOnTarget = true` (`.drv` uploads) and `buildOnTarget = false` (local-build closure pushes) use 1-RTT `wopQueryValidPaths` + topologically batched `wopAddMultipleToStore` streaming, and `jix fleet status` / `apply` collects each host's live closure inside the single probe SSH round-trip.
- **Local binary-cache forwarding (`buildOnTarget = true`):** By default (`forward-substituters = true`), `jix` forwards your locally configured `substituters` and `trusted-public-keys` to remote `ssh-ng://` daemons so even a freshly provisioned NixOS host can pull from your binary caches on its first apply. If the remote daemon reports your non-root SSH user as untrusted, `jix` automatically retries via non-interactive `sudo -n nix-daemon --stdio` and falls back cleanly if passwordless `sudo` is unavailable. Pass `--no-forward-caches` (or `--option forward-substituters false`) to opt out.
- **Client-build + push (`buildOnTarget = false` / `--local-build`):** Pushing unsigned locally-built paths requires your SSH user to be in `nix.settings.trusted-users` on the target host (or signing with `--secret-key-file` / `JIX_PUSH_SECRET_KEY_FILE` paired with `trusted-public-keys`).
- **Remote macOS (`nix-darwin`) targets:** `jix` automatically prepends `/run/current-system/sw/bin` and `/nix/var/nix/profiles/default/bin` to `PATH` for `ssh-ng://`, live probes, and remote `nix-env --set` so stock macOS `sshd` and `sudo` `secure_path` work without editing remote shell configs. For unattended remote activation under `BatchMode=yes`, grant passwordless `sudo` on the Mac (e.g. `/etc/sudoers.d/jix-fleet`, mode `0440`):
  ```text
  <user> ALL=(root) NOPASSWD: /nix/var/nix/profiles/default/bin/nix-env, /run/current-system/sw/bin/nix-env, /nix/store/*-darwin-system-*/activate
  ```
- **Action-aware `--rollback-on-fail`:** Formally verified in `tla/FleetDeploy.tla` — rollback strictly matches the failed action (`switch` restores profile + services, `boot` restores profile + bootloader without restarting services, `test` restores live services without touching `/nix/var/nix/profiles/system`, and rollback is skipped if `nix-env --set` failed before mutating the host).
