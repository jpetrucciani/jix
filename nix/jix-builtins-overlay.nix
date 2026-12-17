# Nixpkgs overlay exposing `pkgs.jixLib` (all `builtins.jix.*` native extensions with safe
# pure-Nix fallbacks for upstream Nix) and transparently accelerating `pkgs.lib.recursiveUpdate`
# when evaluated with `jix`.
#
# Usage in a flake:
#   pkgs = import nixpkgs {
#     inherit system;
#     overlays = [ jix.overlays.jix-builtins ];
#   };
#   yaml = pkgs.jixLib.toYAML { hello = "world"; items = [ 1 2 3 ]; };
_final: prev:
let
  hasJix = builtins ? jix;
  jix = if hasJix then builtins.jix else { };

  # ===========================================================================
  # Pure-Nix helpers (zero nixpkgs `lib` dependency so the overlay works standalone)
  # ===========================================================================

  strChars =
    s:
    builtins.genList (i: builtins.substring i 1 s) (builtins.stringLength s);

  repeatStr =
    n: s:
    builtins.concatStringsSep "" (builtins.genList (_: s) n);

  indentStr = n: repeatStr n " ";

  hasPrefix =
    prefix: s:
    let
      plen = builtins.stringLength prefix;
    in
    builtins.stringLength s >= plen && builtins.substring 0 plen s == prefix;

  hasSuffix =
    suffix: s:
    let
      slen = builtins.stringLength s;
      suflen = builtins.stringLength suffix;
    in
    slen >= suflen && builtins.substring (slen - suflen) suflen s == suffix;

  trimStr =
    s:
    let
      m = builtins.match "[ \t\r\n]*(.*[^ \t\r\n])[ \t\r\n]*" s;
    in
    if m == null then "" else builtins.head m;

  splitLines =
    s:
    let
      raw = builtins.split "\r?\n" s;
      onlyStrings = builtins.filter builtins.isString raw;
    in
    onlyStrings;

  isCoercibleSet = v: builtins.isAttrs v && ((v ? outPath) || (v ? __toString));

  isPlainAttrs = v: builtins.isAttrs v && !(isCoercibleSet v);

  toScalarStr =
    v:
    if v == null then
      ""
    else if builtins.isBool v then
      if v then "true" else "false"
    else if builtins.isInt v || builtins.isFloat v then
      toString v
    else if builtins.isString v || builtins.isPath v || isCoercibleSet v then
      toString v
    else
      throw "jixLib: expected a scalar value, got ${builtins.typeOf v}";

  # ===========================================================================
  # Pure-Nix fallback: `deepMerge` (lazy recursive attrset merge)
  # ===========================================================================

  fallbackDeepMerge =
    lhs: rhs:
    if builtins.isAttrs lhs && builtins.isAttrs rhs then
      let
        keys = builtins.attrNames (lhs // rhs);
      in
      builtins.listToAttrs (
        map (name: {
          inherit name;
          value =
            if (lhs ? ${name}) && (rhs ? ${name}) then
              if builtins.isAttrs lhs.${name} && builtins.isAttrs rhs.${name} then
                fallbackDeepMerge lhs.${name} rhs.${name}
              else
                rhs.${name}
            else if rhs ? ${name} then
              rhs.${name}
            else
              lhs.${name};
        }) keys
      )
    else
      rhs;

  # ===========================================================================
  # Pure-Nix fallback: `toJSONPretty` (2-space indented JSON)
  # ===========================================================================

  jsonNormalize =
    v:
    if isCoercibleSet v || builtins.isPath v then
      toString v
    else
      v;

  formatJsonPretty =
    indent: rawVal:
    let
      v = jsonNormalize rawVal;
    in
    if builtins.isList v then
      if v == [ ] then
        "[]"
      else
        let
          inner = indentStr (indent + 2);
          items = map (item: "${inner}${formatJsonPretty (indent + 2) item}") v;
        in
        "[\n${builtins.concatStringsSep ",\n" items}\n${indentStr indent}]"
    else if isPlainAttrs v then
      let
        keys = builtins.attrNames v;
      in
      if keys == [ ] then
        "{}"
      else
        let
          inner = indentStr (indent + 2);
          entries = map (
            k: "${inner}${builtins.toJSON k}: ${formatJsonPretty (indent + 2) v.${k}}"
          ) keys;
        in
        "{\n${builtins.concatStringsSep ",\n" entries}\n${indentStr indent}}"
    else
      builtins.toJSON v;

  fallbackToJSONPretty = v: formatJsonPretty 0 v;

  # ===========================================================================
  # Pure-Nix fallback: YAML 1.2 (`toYAML`, `toYAMLDoc`, `toYAMLDocs`)
  # ===========================================================================

  yamlReserved = {
    "null" = true;
    "~" = true;
    "true" = true;
    "false" = true;
    "yes" = true;
    "no" = true;
    "on" = true;
    "off" = true;
    "y" = true;
    "n" = true;
    ".nan" = true;
    ".inf" = true;
    "+.inf" = true;
    "-.inf" = true;
    "---" = true;
    "..." = true;
  };

  asciiLower =
    builtins.replaceStrings
      [
        "A" "B" "C" "D" "E" "F" "G" "H" "I" "J" "K" "L" "M"
        "N" "O" "P" "Q" "R" "S" "T" "U" "V" "W" "X" "Y" "Z"
      ]
      [
        "a" "b" "c" "d" "e" "f" "g" "h" "i" "j" "k" "l" "m"
        "n" "o" "p" "q" "r" "s" "t" "u" "v" "w" "x" "y" "z"
      ];

  yamlNeedsQuotes =
    isKey: s:
    let
      lower = asciiLower s;
    in
    if s == "" then
      true
    else if (yamlReserved ? ${lower}) then
      true
    else if builtins.match "[+-]?([0-9]+(\\.[0-9]+)?([eE][+-]?[0-9]+)?|0[xXoObB][0-9a-fA-F_]+)" s != null then
      true
    else if builtins.match "([ \t\r\n].*|.*[ \t\r\n])" s != null then
      true
    else if builtins.match "[][?:,{}#&*!|>'\"%@`-].*" s != null then
      true
    else if builtins.match ".*[][\n\r\t{},\"'\\\\].*" s != null then
      true
    else if isKey && builtins.match ".*:.*" s != null then
      true
    else if (!isKey) && builtins.match ".*(:[ \t]|:$|[ \t]#).*" s != null then
      true
    else
      false;

  formatYamlScalar =
    indent: allowBlock: s:
    if allowBlock && builtins.match ".*\n.*" s != null && builtins.match ".*[\r\t].*" s == null then
      let
        trailingNl = hasSuffix "\n" s;
        doubleTrailingNl = hasSuffix "\n\n" s;
        chomp =
          if !trailingNl then
            "|-"
          else if doubleTrailingNl then
            "|+"
          else
            "|";
        body =
          if trailingNl && !doubleTrailingNl then
            builtins.substring 0 (builtins.stringLength s - 1) s
          else
            s;
        lines = builtins.filter builtins.isString (builtins.split "\n" body);
        nonEmpty = builtins.filter (l: l != "") lines;
        needsIndentInd = nonEmpty != [ ] && hasPrefix " " (builtins.head nonEmpty);
        header = chomp + (if needsIndentInd then "2" else "");
        pad = indentStr indent;
        rendered = map (l: if l == "" then "" else "${pad}${l}") lines;
      in
      "${header}\n${builtins.concatStringsSep "\n" rendered}"
    else if yamlNeedsQuotes false s then
      builtins.toJSON s
    else
      s;

  formatYamlKey = k: if yamlNeedsQuotes true k then builtins.toJSON k else k;

  formatYamlMapEntries =
    indent: firstAlreadyIndented: attrs:
    let
      keys = builtins.attrNames attrs;
      pad = indentStr indent;
      renderEntry =
        idx: k:
        let
          v = attrs.${k};
          prefix = if idx == 0 && firstAlreadyIndented then "" else "\n${pad}";
          kStr = formatYamlKey k;
        in
        if isPlainAttrs v && builtins.attrNames v != [ ] then
          "${prefix}${kStr}:${formatYamlValue (indent + 2) false v}"
        else if builtins.isList v && v != [ ] then
          "${prefix}${kStr}:${formatYamlValue indent false v}"
        else
          "${prefix}${kStr}: ${formatYamlValue (indent + 2) false v}";
    in
    builtins.concatStringsSep "" (builtins.genList (i: renderEntry i (builtins.elemAt keys i)) (builtins.length keys));

  formatYamlValue =
    indent: atLineStart: rawVal:
    let
      v = if isCoercibleSet rawVal || builtins.isPath rawVal then toString rawVal else rawVal;
      pad = indentStr indent;
    in
    if v == null then
      "null"
    else if builtins.isBool v then
      if v then "true" else "false"
    else if builtins.isInt v || builtins.isFloat v then
      toString v
    else if builtins.isString v then
      formatYamlScalar (indent + 2) (!atLineStart) v
    else if builtins.isList v then
      if v == [ ] then
        "[]"
      else
        let
          renderItem =
            idx: item:
            let
              lead = if idx == 0 && atLineStart then "" else "\n${pad}";
            in
            if isPlainAttrs item && builtins.attrNames item != [ ] then
              "${lead}- ${formatYamlMapEntries (indent + 2) true item}"
            else if builtins.isList item && item != [ ] then
              "${lead}-${formatYamlValue (indent + 2) false item}"
            else
              "${lead}- ${formatYamlValue (indent + 2) false item}";
        in
        builtins.concatStringsSep "" (builtins.genList (i: renderItem i (builtins.elemAt v i)) (builtins.length v))
    else if isPlainAttrs v then
      if builtins.attrNames v == [ ] then
        "{}"
      else
        let
          lead = if atLineStart then "" else "\n${pad}";
        in
        "${lead}${formatYamlMapEntries indent true v}"
    else
      throw "jixLib.toYAML: cannot serialize value of type '${builtins.typeOf v}'";

  fallbackToYAML = v: "${formatYamlValue 0 true v}\n";
  fallbackToYAMLDoc = v: "---\n${fallbackToYAML v}";
  fallbackToYAMLDocs =
    vs:
    if !builtins.isList vs then
      throw "jixLib.toYAMLDocs: expected a list"
    else
      builtins.concatStringsSep "" (map fallbackToYAMLDoc vs);

  # ===========================================================================
  # Pure-Nix fallback: TOML v1.0 (`toTOML`)
  # ===========================================================================

  isBareTomlKey = k: k != "" && builtins.match "[A-Za-z0-9_-]+" k != null;
  formatTomlKey = k: if isBareTomlKey k then k else builtins.toJSON k;
  isArrayOfTables = v: builtins.isList v && v != [ ] && builtins.all isPlainAttrs v;

  formatTomlInline =
    rawVal:
    let
      v = if isCoercibleSet rawVal || builtins.isPath rawVal then toString rawVal else rawVal;
    in
    if v == null then
      throw "jixLib.toTOML: TOML does not support null values"
    else if builtins.isBool v then
      if v then "true" else "false"
    else if builtins.isInt v then
      toString v
    else if builtins.isFloat v then
      let
        s = toString v;
      in
      if builtins.match ".*[.eE].*" s != null then s else "${s}.0"
    else if builtins.isString v then
      builtins.toJSON v
    else if builtins.isList v then
      "[${builtins.concatStringsSep ", " (map formatTomlInline v)}]"
    else if isPlainAttrs v then
      let
        keys = builtins.attrNames v;
        pairs = map (k: "${formatTomlKey k} = ${formatTomlInline v.${k}}") keys;
      in
      "{${builtins.concatStringsSep ", " pairs}}"
    else
      throw "jixLib.toTOML: cannot serialize value of type '${builtins.typeOf v}'";

  formatTomlTable =
    path: attrs:
    let
      keys = builtins.attrNames attrs;
      scalarKeys = builtins.filter (
        k:
        let
          v = attrs.${k};
        in
        !(isPlainAttrs v) && !(isArrayOfTables v)
      ) keys;
      tableKeys = builtins.filter (
        k:
        let
          v = attrs.${k};
        in
        isPlainAttrs v || isArrayOfTables v
      ) keys;

      scalarLines = builtins.concatStringsSep "" (
        map (k: "${formatTomlKey k} = ${formatTomlInline attrs.${k}}\n") scalarKeys
      );

      appendSection =
        acc: section:
        if section == "" then
          acc
        else if acc == "" then
          section
        else if hasSuffix "\n\n" acc then
          acc + section
        else
          "${acc}\n${section}";

      renderTableKey =
        acc: k:
        let
          v = attrs.${k};
          childPath = path ++ [ k ];
          headerPath = builtins.concatStringsSep "." (map formatTomlKey childPath);
        in
        if isPlainAttrs v then
          let
            subKeys = builtins.attrNames v;
            hasDirect =
              subKeys == [ ]
              || builtins.any (
                sk:
                let
                  sv = v.${sk};
                in
                !(isPlainAttrs sv) && !(isArrayOfTables sv)
              ) subKeys;
            body = formatTomlTable childPath v;
            chunk = if hasDirect then "[${headerPath}]\n${body}" else body;
          in
          appendSection acc chunk
        else
          builtins.foldl' (
            a: item: appendSection a "[[${headerPath}]]\n${formatTomlTable childPath item}"
          ) acc v;
    in
    builtins.foldl' renderTableKey scalarLines tableKeys;

  fallbackToTOML =
    v:
    if !isPlainAttrs v then
      throw "jixLib.toTOML: expects an attrset at the root"
    else
      formatTomlTable [ ] v;

  # ===========================================================================
  # Pure-Nix fallback: RFC 4180 CSV (`fromCSVRows`, `fromCSV`, `toCSV`)
  # ===========================================================================

  csvQuoteField =
    s:
    if builtins.match ".*[,\"\n\r].*" s != null then
      "\"${builtins.replaceStrings [ "\"" ] [ "\"\"" ] s}\""
    else
      s;

  fallbackToCSV =
    rows:
    if !builtins.isList rows then
      throw "jixLib.toCSV: expects a list of lists or a list of attrsets"
    else if rows == [ ] then
      ""
    else if isPlainAttrs (builtins.head rows) then
      let
        allCols = builtins.attrNames (
          builtins.foldl' (acc: r: acc // r) { } rows
        );
        headerLine = builtins.concatStringsSep "," (map csvQuoteField allCols);
        dataLines = map (
          r:
          builtins.concatStringsSep "," (
            map (c: if r ? ${c} then csvQuoteField (toScalarStr r.${c}) else "") allCols
          )
        ) rows;
      in
      "${builtins.concatStringsSep "\n" ([ headerLine ] ++ dataLines)}\n"
    else
      let
        dataLines = map (
          r: builtins.concatStringsSep "," (map (cell: csvQuoteField (toScalarStr cell)) r)
        ) rows;
      in
      "${builtins.concatStringsSep "\n" dataLines}\n";

  parseCsvState =
    input:
    let
      utf8Bom = builtins.fromJSON "\"\\uFEFF\"";
      clean =
        if hasPrefix utf8Bom input then
          builtins.substring 3 (builtins.stringLength input - 3) input
        else
          input;
      len = builtins.stringLength clean;
      go =
        i: inQuote: curField: curRow: rows:
        if i >= len then
          if inQuote then
            throw "jixLib.fromCSV: unterminated quoted field"
          else if curField != "" || curRow != [ ] then
            rows ++ [ (curRow ++ [ curField ]) ]
          else
            rows
        else
          let
            ch = builtins.substring i 1 clean;
            nextCh = if i + 1 < len then builtins.substring (i + 1) 1 clean else "";
          in
          if inQuote then
            if ch == "\"" then
              if nextCh == "\"" then
                go (i + 2) true (curField + "\"") curRow rows
              else
                go (i + 1) false curField curRow rows
            else
              go (i + 1) true (curField + ch) curRow rows
          else if ch == "\"" && curField == "" then
            go (i + 1) true "" curRow rows
          else if ch == "," then
            let
              nextRow = curRow ++ [ curField ];
            in
            if i + 1 == len then
              rows ++ [ (nextRow ++ [ "" ]) ]
            else
              go (i + 1) false "" nextRow rows
          else if ch == "\r" then
            let
              step = if nextCh == "\n" then 2 else 1;
            in
            go (i + step) false "" [ ] (rows ++ [ (curRow ++ [ curField ]) ])
          else if ch == "\n" then
            go (i + 1) false "" [ ] (rows ++ [ (curRow ++ [ curField ]) ])
          else
            go (i + 1) false (curField + ch) curRow rows;
    in
    if clean == "" then [ ] else go 0 false "" [ ] [ ];

  fallbackFromCSVRows = parseCsvState;

  fallbackFromCSV =
    input:
    let
      rows = fallbackFromCSVRows input;
    in
    if builtins.length rows <= 1 then
      [ ]
    else
      let
        headers = builtins.head rows;
        nHeaders = builtins.length headers;
        dataRows = builtins.tail rows;
      in
      map (
        row:
        let
          rlen = builtins.length row;
        in
        builtins.listToAttrs (
          builtins.genList (i: {
            name = builtins.elemAt headers i;
            value = if i < rlen then builtins.elemAt row i else "";
          }) nHeaders
        )
      ) dataRows;

  # ===========================================================================
  # Pure-Nix fallback: INI (`toINI`, `fromINI`) & `.env` (`fromEnv`)
  # ===========================================================================

  emitIniKv =
    k: v:
    if builtins.isList v then
      builtins.concatStringsSep "" (map (item: "${k}=${toScalarStr item}\n") v)
    else
      "${k}=${toScalarStr v}\n";

  fallbackToINI =
    attrs:
    if !isPlainAttrs attrs then
      throw "jixLib.toINI: expects an attrset of sections"
    else
      let
        keys = builtins.attrNames attrs;
        globalKeys = builtins.filter (k: !(isPlainAttrs attrs.${k})) keys;
        sectionKeys = builtins.filter (k: isPlainAttrs attrs.${k}) keys;
        globalOut = builtins.concatStringsSep "" (map (k: emitIniKv k attrs.${k}) globalKeys);
        appendSec =
          acc: sec:
          let
            kvs = attrs.${sec};
            body = builtins.concatStringsSep "" (
              map (k: emitIniKv k kvs.${k}) (builtins.attrNames kvs)
            );
            sep = if acc == "" || hasSuffix "\n\n" acc then "" else "\n";
          in
          "${acc}${sep}[${sec}]\n${body}";
      in
      builtins.foldl' appendSec globalOut sectionKeys;

  stripQuotes =
    s:
    let
      len = builtins.stringLength s;
    in
    if len >= 2 && hasPrefix "\"" s && hasSuffix "\"" s then
      builtins.fromJSON s
    else if len >= 2 && hasPrefix "'" s && hasSuffix "'" s then
      builtins.substring 1 (len - 2) s
    else
      s;

  fallbackFromINI =
    input:
    let
      lines = splitLines input;
      step =
        state: rawLine:
        let
          line = trimStr rawLine;
        in
        if line == "" || hasPrefix "#" line || hasPrefix ";" line then
          state
        else if hasPrefix "[" line && hasSuffix "]" line then
          let
            sec = trimStr (builtins.substring 1 (builtins.stringLength line - 2) line);
          in
          state // { currentSection = sec; }
        else
          let
            m = builtins.match "([^=:]+)[=:](.*)" line;
          in
          if m == null then
            throw "jixLib.fromINI: invalid INI line: ${line}"
          else
            let
              k = trimStr (builtins.elemAt m 0);
              v = stripQuotes (trimStr (builtins.elemAt m 1));
            in
            if state.currentSection == null then
              state // { root = state.root // { ${k} = v; }; }
            else
              let
                sec = state.currentSection;
                existing = if (state.root ? ${sec}) && isPlainAttrs state.root.${sec} then state.root.${sec} else { };
              in
              state // { root = state.root // { ${sec} = existing // { ${k} = v; }; }; };
      final = builtins.foldl' step {
        currentSection = null;
        root = { };
      } lines;
    in
    final.root;

  fallbackFromEnv =
    input:
    let
      lines = splitLines input;
      step =
        acc: rawLine:
        let
          t0 = trimStr rawLine;
          line = if hasPrefix "export " t0 then trimStr (builtins.substring 7 (builtins.stringLength t0 - 7) t0) else t0;
        in
        if line == "" || hasPrefix "#" line then
          acc
        else
          let
            m = builtins.match "([^=]+)=(.*)" line;
          in
          if m == null then
            throw "jixLib.fromEnv: invalid .env line: ${line}"
          else
            let
              k = trimStr (builtins.elemAt m 0);
              rawVal = trimStr (builtins.elemAt m 1);
              val =
                if hasPrefix "\"" rawVal || hasPrefix "'" rawVal then
                  stripQuotes rawVal
                else
                  let
                    # Strip unquoted inline comment preceded by whitespace
                    cm = builtins.match "(.*)[ \t]+#.*" rawVal;
                  in
                  trimStr (if cm == null then rawVal else builtins.head cm);
            in
            acc // { ${k} = val; };
    in
    builtins.foldl' step { } lines;

  # ===========================================================================
  # Pure-Nix fallbacks: ASCII Hex, Base64, URL Codec, Glob Matcher
  # ===========================================================================

  # Build ASCII lookup table (codes 1..127; Nix strings cannot contain NUL) via JSON escapes.
  asciiTable =
    let
      hexNibbles = [ "0" "1" "2" "3" "4" "5" "6" "7" "8" "9" "a" "b" "c" "d" "e" "f" ];
      mkChar =
        code:
        let
          hi = builtins.elemAt hexNibbles (code / 16);
          lo = builtins.elemAt hexNibbles (code - (code / 16) * 16);
        in
        builtins.fromJSON "\"\\u00${hi}${lo}\"";
    in
    builtins.genList (i: if i == 0 then "" else mkChar i) 128;

  charToByte =
    builtins.listToAttrs (
      builtins.genList (i: {
        name = builtins.elemAt asciiTable (i + 1);
        value = i + 1;
      }) 127
    );

  byteOf =
    ch:
    if charToByte ? ${ch} then
      charToByte.${ch}
    else
      throw "jixLib: pure-Nix fallback only supports ASCII bytes (evaluate with jix for full binary/UTF-8 support)";

  hexDigitsLower = [ "0" "1" "2" "3" "4" "5" "6" "7" "8" "9" "a" "b" "c" "d" "e" "f" ];
  hexDigitsUpper = [ "0" "1" "2" "3" "4" "5" "6" "7" "8" "9" "A" "B" "C" "D" "E" "F" ];

  hexValMap = {
    "0" = 0; "1" = 1; "2" = 2; "3" = 3; "4" = 4;
    "5" = 5; "6" = 6; "7" = 7; "8" = 8; "9" = 9;
    "a" = 10; "b" = 11; "c" = 12; "d" = 13; "e" = 14; "f" = 15;
    "A" = 10; "B" = 11; "C" = 12; "D" = 13; "E" = 14; "F" = 15;
  };

  fallbackToHex =
    s:
    builtins.concatStringsSep "" (
      map (
        ch:
        let
          b = byteOf ch;
        in
        "${builtins.elemAt hexDigitsLower (b / 16)}${builtins.elemAt hexDigitsLower (b - (b / 16) * 16)}"
      ) (strChars s)
    );

  fallbackFromHex =
    s:
    let
      len = builtins.stringLength s;
    in
    if (len - (len / 2) * 2) != 0 then
      throw "jixLib.fromHex: hex string must have even length"
    else
      builtins.concatStringsSep "" (
        builtins.genList (
          i:
          let
            hi = hexValMap.${builtins.substring (i * 2) 1 s};
            lo = hexValMap.${builtins.substring (i * 2 + 1) 1 s};
            code = hi * 16 + lo;
          in
          builtins.elemAt asciiTable code
        ) (len / 2)
      );

  b64Alphabet = strChars "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  b64ValMap =
    builtins.listToAttrs (
      builtins.genList (i: {
        name = builtins.elemAt b64Alphabet i;
        value = i;
      }) 64
    )
    // {
      "-" = 62;
      "_" = 63;
    };

  fallbackToBase64 =
    s:
    let
      bytes = map byteOf (strChars s);
      len = builtins.length bytes;
      nFull = len / 3;
      rem = len - nFull * 3;
      encFull = builtins.genList (
        i:
        let
          b0 = builtins.elemAt bytes (i * 3);
          b1 = builtins.elemAt bytes (i * 3 + 1);
          b2 = builtins.elemAt bytes (i * 3 + 2);
          n = b0 * 65536 + b1 * 256 + b2;
          c0 = builtins.elemAt b64Alphabet (n / 262144);
          c1 = builtins.elemAt b64Alphabet ((n / 4096) - (n / 262144) * 64);
          c2 = builtins.elemAt b64Alphabet ((n / 64) - (n / 4096) * 64);
          c3 = builtins.elemAt b64Alphabet (n - (n / 64) * 64);
        in
        "${c0}${c1}${c2}${c3}"
      ) nFull;
      tailStr =
        if rem == 0 then
          ""
        else if rem == 1 then
          let
            b0 = builtins.elemAt bytes (nFull * 3);
            n = b0 * 65536;
            c0 = builtins.elemAt b64Alphabet (n / 262144);
            c1 = builtins.elemAt b64Alphabet ((n / 4096) - (n / 262144) * 64);
          in
          "${c0}${c1}=="
        else
          let
            b0 = builtins.elemAt bytes (nFull * 3);
            b1 = builtins.elemAt bytes (nFull * 3 + 1);
            n = b0 * 65536 + b1 * 256;
            c0 = builtins.elemAt b64Alphabet (n / 262144);
            c1 = builtins.elemAt b64Alphabet ((n / 4096) - (n / 262144) * 64);
            c2 = builtins.elemAt b64Alphabet ((n / 64) - (n / 4096) * 64);
          in
          "${c0}${c1}${c2}=";
    in
    (builtins.concatStringsSep "" encFull) + tailStr;

  fallbackFromBase64 =
    s:
    let
      cleanChars = builtins.filter (c: c != " " && c != "\t" && c != "\r" && c != "\n" && c != "=") (strChars s);
      vals = map (c: b64ValMap.${c}) cleanChars;
      len = builtins.length vals;
      nFull = len / 4;
      rem = len - nFull * 4;
      decFull = builtins.genList (
        i:
        let
          v0 = builtins.elemAt vals (i * 4);
          v1 = builtins.elemAt vals (i * 4 + 1);
          v2 = builtins.elemAt vals (i * 4 + 2);
          v3 = builtins.elemAt vals (i * 4 + 3);
          n = v0 * 262144 + v1 * 4096 + v2 * 64 + v3;
          b0 = n / 65536;
          b1 = (n / 256) - b0 * 256;
          b2 = n - (n / 256) * 256;
        in
        "${builtins.elemAt asciiTable b0}${builtins.elemAt asciiTable b1}${builtins.elemAt asciiTable b2}"
      ) nFull;
      tailStr =
        if rem == 0 then
          ""
        else if rem == 2 then
          let
            v0 = builtins.elemAt vals (nFull * 4);
            v1 = builtins.elemAt vals (nFull * 4 + 1);
            b0 = (v0 * 262144 + v1 * 4096) / 65536;
          in
          builtins.elemAt asciiTable b0
        else if rem == 3 then
          let
            v0 = builtins.elemAt vals (nFull * 4);
            v1 = builtins.elemAt vals (nFull * 4 + 1);
            v2 = builtins.elemAt vals (nFull * 4 + 2);
            n = v0 * 262144 + v1 * 4096 + v2 * 64;
            b0 = n / 65536;
            b1 = (n / 256) - b0 * 256;
          in
          "${builtins.elemAt asciiTable b0}${builtins.elemAt asciiTable b1}"
        else
          throw "jixLib.fromBase64: invalid base64 length";
    in
    (builtins.concatStringsSep "" decFull) + tailStr;

  fallbackUrlEncode =
    s:
    builtins.concatStringsSep "" (
      map (
        ch:
        if builtins.match "[A-Za-z0-9_.~-]" ch != null then
          ch
        else
          let
            b = byteOf ch;
          in
          "%${builtins.elemAt hexDigitsUpper (b / 16)}${builtins.elemAt hexDigitsUpper (b - (b / 16) * 16)}"
      ) (strChars s)
    );

  fallbackUrlDecode =
    s:
    let
      len = builtins.stringLength s;
      go =
        i: acc:
        if i >= len then
          acc
        else
          let
            ch = builtins.substring i 1 s;
          in
          if ch == "%" && i + 2 < len then
            let
              hi = hexValMap.${builtins.substring (i + 1) 1 s};
              lo = hexValMap.${builtins.substring (i + 2) 1 s};
            in
            go (i + 3) (acc + builtins.elemAt asciiTable (hi * 16 + lo))
          else
            go (i + 1) (acc + ch);
    in
    go 0 "";

  # Pure-Nix glob matcher supporting `*`, `**`, `?`, `[abc]`, `[!abc]` via POSIX ERE translation.
  globToRegex =
    pat:
    let
      len = builtins.stringLength pat;
      escapeChar =
        c:
        if builtins.match "[.^$+(){}|\\\\]" c != null then
          "\\" + c
        else
          c;
      go =
        i: acc:
        if i >= len then
          acc
        else
          let
            c = builtins.substring i 1 pat;
            next = if i + 1 < len then builtins.substring (i + 1) 1 pat else "";
            next2 = if i + 2 < len then builtins.substring (i + 2) 1 pat else "";
          in
          if c == "*" && next == "*" then
            if next2 == "/" then
              go (i + 3) (acc + "(.*/)?")
            else
              go (i + 2) (acc + ".*")
          else if c == "*" then
            go (i + 1) (acc + "[^/]*")
          else if c == "?" then
            go (i + 1) (acc + "[^/]")
          else if c == "[" then
            let
              # Locate closing `]`
              findClose =
                j:
                if j >= len then
                  null
                else if builtins.substring j 1 pat == "]" && j > i + 1 then
                  j
                else
                  findClose (j + 1);
              closeIdx = findClose (i + 1);
            in
            if closeIdx == null then
              go (i + 1) (acc + "\\[")
            else
              let
                body = builtins.substring (i + 1) (closeIdx - i - 1) pat;
                neg = hasPrefix "!" body || hasPrefix "^" body;
                inner = if neg then builtins.substring 1 (builtins.stringLength body - 1) body else body;
              in
              go (closeIdx + 1) (acc + (if neg then "[^${inner}]" else "[${inner}]"))
          else
            go (i + 1) (acc + escapeChar c);
    in
    go 0 "";

  fallbackGlobMatch = pat: text: builtins.match (globToRegex pat) text != null;

  fallbackFromYAML =
    s:
    let
      trimmed = trimStr s;
      tryJson = builtins.tryEval (builtins.fromJSON trimmed);
    in
    if trimmed == "" then
      null
    else if tryJson.success then
      tryJson.value
    else
      throw "jixLib.fromYAML: full YAML parsing requires evaluating with jix (builtins.jix.fromYAML)";

  fallbackFromYAMLDocs =
    s:
    let
      trimmed = trimStr s;
      tryJson = builtins.tryEval (builtins.fromJSON trimmed);
    in
    if trimmed == "" then
      [ ]
    else if tryJson.success then
      [ tryJson.value ]
    else
      throw "jixLib.fromYAMLDocs: full multi-doc YAML parsing requires evaluating with jix (builtins.jix.fromYAMLDocs)";

  # ===========================================================================
  # Exposed `pkgs.jixLib` surface (auto-accelerated by `builtins.jix.*` when available)
  # ===========================================================================

  jixLib = {
    inherit hasJix;
    version = if hasJix then jix.version else null;

    toYAML = jix.toYAML or fallbackToYAML;
    toYAMLDoc = jix.toYAMLDoc or fallbackToYAMLDoc;
    toYAMLDocs = jix.toYAMLDocs or fallbackToYAMLDocs;
    fromYAML = jix.fromYAML or fallbackFromYAML;
    fromYAMLDocs = jix.fromYAMLDocs or fallbackFromYAMLDocs;

    toTOML = jix.toTOML or fallbackToTOML;
    fromTOML = jix.fromTOML or builtins.fromTOML;

    toJSONPretty = jix.toJSONPretty or fallbackToJSONPretty;

    fromCSV = jix.fromCSV or fallbackFromCSV;
    fromCSVRows = jix.fromCSVRows or fallbackFromCSVRows;
    toCSV = jix.toCSV or fallbackToCSV;

    fromINI = jix.fromINI or fallbackFromINI;
    toINI = jix.toINI or fallbackToINI;

    fromEnv = jix.fromEnv or fallbackFromEnv;

    toBase64 = jix.toBase64 or fallbackToBase64;
    fromBase64 = jix.fromBase64 or fallbackFromBase64;
    toHex = jix.toHex or fallbackToHex;
    fromHex = jix.fromHex or fallbackFromHex;
    urlEncode = jix.urlEncode or fallbackUrlEncode;
    urlDecode = jix.urlDecode or fallbackUrlDecode;

    deepMerge = jix.deepMerge or fallbackDeepMerge;
    globMatch = jix.globMatch or fallbackGlobMatch;
  };
in
{
  inherit jixLib;
}
// (
  if hasJix && (prev ? lib) then
    {
      lib =
        if prev.lib ? extend then
          prev.lib.extend (_lfinal: _lprev: {
            recursiveUpdate = jix.deepMerge;
          })
        else
          prev.lib // { recursiveUpdate = jix.deepMerge; };
    }
  else
    { }
)
