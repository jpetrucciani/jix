# Self-contained pure-Nix PGO training workload exercising real-world nixpkgs,
# NixOS module evaluation, overlay fixed-points, uv2nix DAG traversal, and
# derivation hashing hot paths without requiring network or external inputs.
let
  fix = f: let x = f x; in x;

  extends =
    overlay: f: self:
    let
      super = f self;
    in
    super // overlay self super;

  makeExtensible =
    rattrs:
    let
      makeExtensibleWithCustomName =
        extenderName: rattrs:
        fix (
          self:
          (rattrs self)
          // {
            ${extenderName} = f: makeExtensibleWithCustomName extenderName (extends f rattrs);
          }
        );
    in
    makeExtensibleWithCustomName "extend" rattrs;

  recursiveUpdate =
    lhs: rhs:
    let
      f =
        attrPath:
        builtins.zipAttrsWith (
          n: values:
          if builtins.length values == 1 then
            builtins.head values
          else if builtins.all builtins.isAttrs values then
            f (attrPath ++ [ n ]) values
          else
            builtins.elemAt values (builtins.length values - 1)
        );
    in
    f [ ] [ lhs rhs ];

  # Mini NixOS module primitives (mkIf, mkMerge, mkOrder, mkDefault, mergeDefinitions)
  mkIf = condition: content: {
    _type = "if";
    inherit condition content;
  };
  mkMerge = contents: {
    _type = "merge";
    inherit contents;
  };
  mkOrder = priority: content: {
    _type = "order";
    inherit priority content;
  };
  mkDefault = mkOrder 1000;
  mkForce = mkOrder 50;

  dischargeProperties =
    def:
    if builtins.isAttrs def && (def._type or null) == "if" then
      if def.condition then dischargeProperties def.content else [ ]
    else if builtins.isAttrs def && (def._type or null) == "merge" then
      builtins.concatMap dischargeProperties def.contents
    else if builtins.isAttrs def && (def._type or null) == "order" then
      map
        (d: {
          inherit (def) priority;
          inherit (d) value;
        })
        (dischargeProperties def.content)
    else
      [
        {
          priority = 100;
          value = def;
        }
      ];

  mergeOptionDefs =
    defs:
    let
      flat = builtins.concatMap dischargeProperties defs;
      minPrio = builtins.foldl' (m: d: if d.priority < m then d.priority else m) 999999 flat;
      winners = builtins.filter (d: d.priority == minPrio) flat;
    in
    if winners == [ ] then
      null
    else if builtins.all (w: builtins.isAttrs w.value) winners then
      builtins.foldl' recursiveUpdate { } (map (w: w.value) winners)
    else if builtins.all (w: builtins.isList w.value) winners then
      builtins.concatLists (map (w: w.value) winners)
    else
      (builtins.elemAt winners (builtins.length winners - 1)).value;

  # 1. Stacked nixpkgs-style overlay fixed-point (8 overlays x 250 packages)
  basePackages = makeExtensible (
    self:
    builtins.listToAttrs (
      builtins.genList
        (i: {
          name = "pkg_${toString i}";
          value = {
            pname = "pkg-${toString i}";
            version = "1.${toString (i / 10)}.${toString (i - (i / 10) * 10)}";
            deps =
              if i == 0 then
                [ ]
              else if i == 1 then
                [ "pkg_0" ]
              else
                [
                  "pkg_${toString (i - 1)}"
                  "pkg_${toString (i / 2)}"
                ];
            flags = [
              "O2"
              "tier-${toString (i / 50)}"
            ];
            meta = {
              broken = false;
              priority = (i * 37 + 13) - ((i * 37 + 13) / 97) * 97;
            };
          };
        }) 250
    )
  );

  appliedOverlays = builtins.foldl'
    (
      acc: layer:
        acc.extend (
          final: prev:
            builtins.mapAttrs
              (
                name: pkg:
                  if builtins.isAttrs pkg && (pkg ? pname) then
                    pkg
                    // {
                      version = "${pkg.version}-ov${toString layer}";
                      flags = pkg.flags ++ [ "ov${toString layer}" ];
                      extra = {
                        inherit layer;
                        siblingCount = builtins.length (builtins.attrNames prev);
                      };
                    }
                  else
                    pkg
              )
              prev
        )
    )
    basePackages
    (builtins.genList (l: l) 6);

  # 2. Mini NixOS module system evaluation across 300 modules with mkIf/mkMerge/mkDefault
  moduleDefs = builtins.genList
    (
      i:
      mkMerge [
        (mkDefault {
          enable = false;
          port = 8000 + i;
          tags = [ "default" ];
        })
        (mkIf ((i - (i / 2) * 2) == 0) {
          enable = true;
          tags = [
            "even"
            "group-${toString (i / 30)}"
          ];
          nested = {
            host = "node-${toString i}.internal";
            workers = (i - (i / 8) * 8) + 1;
          };
        })
        (mkIf (i > 250) (mkForce {
          enable = true;
          port = 9000 + i;
          tags = [ "high-priority" ];
        }))
      ]
    ) 300;

  evaluatedModules = map (d: mergeOptionDefs [ d ]) moduleDefs;

  # 3. Dependency DAG closure via builtins.genericClosure (uv2nix / pythonClosure hot path)
  closure = builtins.genericClosure {
    startSet = [
      {
        key = "pkg_249";
        pkg = appliedOverlays.pkg_249;
      }
      {
        key = "pkg_180";
        pkg = appliedOverlays.pkg_180;
      }
    ];
    operator =
      item:
      map
        (depName: {
          key = depName;
          pkg = appliedOverlays.${depName};
        })
        item.pkg.deps;
  };

  # 4. Derivation construction, string context propagation, hashing, and unsafeGetAttrPos
  mkDrv =
    { name
    , version ? "1.0.0"
    , deps ? [ ]
    , extraEnv ? { }
    , ...
    }@args:
    let
      depStr = builtins.concatStringsSep ":" (map (d: "${d}/bin") deps);
    in
    builtins.derivation (
      {
        name = "${name}-${version}";
        system = "x86_64-linux";
        builder = "/bin/sh";
        args = [
          "-c"
          "echo ${name} ${depStr} > $out"
        ];
        DEP_PATH = depStr;
        ARG_COUNT = toString (builtins.length (builtins.attrNames args));
      }
      // extraEnv
    );

  drvChain = builtins.foldl'
    (
      acc: i:
        let
          prev = if acc == [ ] then [ ] else [ (builtins.head acc) ];
          d = mkDrv {
            name = "pgo-drv-${toString i}";
            version = "0.${toString i}.0";
            deps = prev;
            extraEnv = {
              HASH_TAG = builtins.substring 0 12 (builtins.hashString "sha256" "drv-${toString i}");
            };
          };
        in
        [ d ] ++ acc
    ) [ ]
    (builtins.genList (i: i) 40);

  # 5. with-scope, tryEval, groupBy, replaceStrings, match/split, sort, toJSON/fromJSON
  grouped = builtins.groupBy (m: if m.enable then "enabled" else "disabled") evaluatedModules;
  sortedClosure = builtins.sort (a: b: a.key < b.key) closure;
  tryOk = builtins.tryEval (throw "expected-for-pgo");
  posCheck = with appliedOverlays.pkg_0; {
    inherit pname version;
    hasPos = (builtins.unsafeGetAttrPos "pname" appliedOverlays.pkg_0) != null;
    curPosLine = (let inherit (__curPos) line; in line) > 0;
  };
  topDrvPath = builtins.unsafeDiscardStringContext (builtins.head drvChain).drvPath;
  topOutPath = builtins.unsafeDiscardStringContext (builtins.head drvChain).outPath;
  labelsJoined = builtins.concatStringsSep ";" (
    map (c: builtins.replaceStrings [ "_" ] [ "-" ] c.key) sortedClosure
  );
  matchedKeys = builtins.filter (s: builtins.match "pkg-[0-9]+" s != null) (
    builtins.filter builtins.isString (builtins.split ";" labelsJoined)
  );

  # 6. Modern nixpkgs `hasPrefix`/`hasSuffix` + `optional*` combinators + `zipAttrsWith` fanout
  hasPrefix =
    pref:
    let
      getGivenPrefix = builtins.substring 0 (builtins.stringLength pref);
    in
    if builtins.isPath pref then
      throw "path"
    else
      str: getGivenPrefix str == pref;
  hasSuffix =
    suffix:
    let
      lenSuffix = builtins.stringLength suffix;
    in
    if builtins.isPath suffix then
      throw "path"
    else
      content:
      let
        lenContent = builtins.stringLength content;
      in
      lenContent >= lenSuffix
      && builtins.substring (lenContent - lenSuffix) lenContent content == suffix;
  optional = cond: elem: if cond then [ elem ] else [ ];
  optionalString = cond: s: if cond then s else "";
  optionalAttrs = cond: as: if cond then as else { };
  strSamples = builtins.genList (i: "pkg-${toString i}-mod.nix") 2000;
  prefixSuffixCount = builtins.length (
    builtins.filter (s: hasPrefix "pkg-1" s && hasSuffix ".nix" s) strSamples
  );
  optCount = builtins.length (
    builtins.concatLists (builtins.genList (i: optional (i < 500) i) 1000)
  );
  optStrLen = builtins.stringLength (
    builtins.concatStringsSep "," (
      builtins.genList (i: optionalString (i < 200) "x") 400
    )
  );
  optAttrCount = builtins.length (
    builtins.attrNames (
      builtins.foldl' (a: b: a // b) { } (
        builtins.genList (i: optionalAttrs (i < 100) { "k${toString i}" = i; }) 200
      )
    )
  );
in
builtins.fromJSON (
  builtins.toJSON {
    closureLen = builtins.length sortedClosure;
    enabledModules = builtins.length grouped.enabled;
    disabledModules = builtins.length grouped.disabled;
    drvCount = builtins.length drvChain;
    topDrvLen = builtins.stringLength topDrvPath;
    topOutLen = builtins.stringLength topOutPath;
    matchedCount = builtins.length matchedKeys;
    tryFailed = !tryOk.success;
    inherit prefixSuffixCount optCount optStrLen optAttrCount;
    inherit (posCheck) pname hasPos curPosLine;
  }
)
