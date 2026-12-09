//! `jix graph [target]` — Visual dependency graph for derivations, runtime store closures,
//! and NixOS/Darwin/Home-Manager module imports (`--modules`), rendered as Unicode tree,
//! Mermaid `flowchart LR`, Graphviz DOT, or JSON.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;
use std::process::ExitCode;

use jix_vm::{NixDaemonClient, Vm, eval_installable, load_drv, parse_installable};
use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphFormat {
    Tree,
    Mermaid,
    Dot,
    Json,
}

impl GraphFormat {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tree" | "ascii" => Ok(Self::Tree),
            "mermaid" | "mmd" => Ok(Self::Mermaid),
            "dot" | "graphviz" => Ok(Self::Dot),
            "json" => Ok(Self::Json),
            other => Err(format!(
                "invalid graph format '{other}' (expected one of: tree, mermaid, dot, json)"
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub struct GraphOptions {
    pub target: String,
    pub modules: bool,
    pub runtime: bool,
    pub format: GraphFormat,
    pub depth: usize,
    pub focus: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct DepGraph {
    pub root: String,
    pub mode: String,
    pub nodes: BTreeMap<String, String>,
    pub edges: Vec<(String, String)>,
}

impl DepGraph {
    /// Filter edges & nodes to only paths from `root` that reach a node whose label or id
    /// contains `focus` (case-insensitive).
    pub fn filter_focus(&self, focus: &str) -> Self {
        let needle = focus.to_ascii_lowercase();
        let mut rev_adj: HashMap<&str, Vec<&str>> = HashMap::new();
        for (u, v) in &self.edges {
            rev_adj.entry(v.as_str()).or_default().push(u.as_str());
        }

        let mut keep: HashSet<String> = HashSet::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        for (id, label) in &self.nodes {
            if (id.to_ascii_lowercase().contains(&needle)
                || label.to_ascii_lowercase().contains(&needle))
                && keep.insert(id.clone())
            {
                queue.push_back(id.clone());
            }
        }
        while let Some(cur) = queue.pop_front() {
            if let Some(parents) = rev_adj.get(cur.as_str()) {
                for &p in parents {
                    if keep.insert(p.to_owned()) {
                        queue.push_back(p.to_owned());
                    }
                }
            }
        }
        keep.insert(self.root.clone());

        let nodes = self
            .nodes
            .iter()
            .filter(|(k, _)| keep.contains(*k))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let edges = self
            .edges
            .iter()
            .filter(|(u, v)| keep.contains(u) && keep.contains(v))
            .cloned()
            .collect();

        Self {
            root: self.root.clone(),
            mode: self.mode.clone(),
            nodes,
            edges,
        }
    }

    pub fn render_tree(&self, max_depth: usize) -> String {
        let mut adj: HashMap<&str, Vec<&str>> = HashMap::new();
        for (u, v) in &self.edges {
            adj.entry(u.as_str()).or_default().push(v.as_str());
        }
        for list in adj.values_mut() {
            list.sort_unstable();
            list.dedup();
        }

        let mut out = String::new();
        let root_label = self
            .nodes
            .get(&self.root)
            .map(String::as_str)
            .unwrap_or(&self.root);
        let _ = writeln!(out, "{root_label}");

        let mut expanded: HashSet<&str> = HashSet::new();
        expanded.insert(self.root.as_str());
        self.render_tree_children(&self.root, &adj, "", 0, max_depth, &mut expanded, &mut out);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn render_tree_children<'a>(
        &'a self,
        node: &'a str,
        adj: &HashMap<&'a str, Vec<&'a str>>,
        prefix: &str,
        depth: usize,
        max_depth: usize,
        expanded: &mut HashSet<&'a str>,
        out: &mut String,
    ) {
        let Some(children) = adj.get(node) else {
            return;
        };
        if depth >= max_depth {
            if !children.is_empty() {
                let _ = writeln!(out, "{prefix}└── … ({} more)", children.len());
            }
            return;
        }
        let total = children.len();
        for (idx, &child) in children.iter().enumerate() {
            let is_last = idx + 1 == total;
            let branch = if is_last { "└── " } else { "├── " };
            let next_prefix = if is_last {
                format!("{prefix}    ")
            } else {
                format!("{prefix}│   ")
            };
            let label = self.nodes.get(child).map(String::as_str).unwrap_or(child);
            if !expanded.insert(child) {
                let _ = writeln!(out, "{prefix}{branch}{label} (*)");
                continue;
            }
            let _ = writeln!(out, "{prefix}{branch}{label}");
            self.render_tree_children(
                child,
                adj,
                &next_prefix,
                depth + 1,
                max_depth,
                expanded,
                out,
            );
        }
    }

    pub fn render_mermaid(&self) -> String {
        let mut out = String::from("flowchart LR\n");
        let mut id_map: HashMap<&str, String> = HashMap::new();
        for (idx, (id, label)) in self.nodes.iter().enumerate() {
            let short = format!("n{idx}");
            let safe = label.replace('"', "'");
            let _ = writeln!(out, "  {short}[\"{safe}\"]");
            id_map.insert(id.as_str(), short);
        }
        for (u, v) in &self.edges {
            if let (Some(a), Some(b)) = (id_map.get(u.as_str()), id_map.get(v.as_str())) {
                let _ = writeln!(out, "  {a} --> {b}");
            }
        }
        out
    }

    pub fn render_dot(&self) -> String {
        let mut out = String::from("digraph jix {\n  rankdir=LR;\n");
        let mut id_map: HashMap<&str, String> = HashMap::new();
        for (idx, (id, label)) in self.nodes.iter().enumerate() {
            let short = format!("n{idx}");
            let safe = label.replace('"', "\\\"");
            let _ = writeln!(out, "  {short} [label=\"{safe}\"];");
            id_map.insert(id.as_str(), short);
        }
        for (u, v) in &self.edges {
            if let (Some(a), Some(b)) = (id_map.get(u.as_str()), id_map.get(v.as_str())) {
                let _ = writeln!(out, "  {a} -> {b};");
            }
        }
        out.push_str("}\n");
        out
    }
}

fn short_store_label(path: &str) -> String {
    let base = path.strip_prefix("/nix/store/").unwrap_or(path);
    if base.len() > 33 && base.as_bytes().get(32) == Some(&b'-') {
        base[33..]
            .strip_suffix(".drv")
            .unwrap_or(&base[33..])
            .to_owned()
    } else {
        base.strip_suffix(".drv").unwrap_or(base).to_owned()
    }
}

fn build_drv_graph(vm: &Vm, root_drv: &str, max_depth: usize) -> Result<DepGraph, String> {
    let mut nodes: BTreeMap<String, String> = BTreeMap::new();
    let mut edges: Vec<(String, String)> = Vec::new();
    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<(String, usize)> = VecDeque::new();

    nodes.insert(root_drv.to_owned(), short_store_label(root_drv));
    visited.insert(root_drv.to_owned());
    queue.push_back((root_drv.to_owned(), 0));

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= max_depth {
            continue;
        }
        let Ok(parsed) = load_drv(vm, &cur) else {
            continue;
        };
        for dep_drv in parsed.input_drvs.keys() {
            nodes
                .entry(dep_drv.clone())
                .or_insert_with(|| short_store_label(dep_drv));
            edges.push((cur.clone(), dep_drv.clone()));
            if visited.insert(dep_drv.clone()) {
                queue.push_back((dep_drv.clone(), depth + 1));
            }
        }
    }

    Ok(DepGraph {
        root: root_drv.to_owned(),
        mode: "drv".to_owned(),
        nodes,
        edges,
    })
}

fn build_runtime_graph(
    vm: &Vm,
    root_out: &str,
    max_depth: usize,
    store_override: Option<&str>,
) -> Result<DepGraph, String> {
    let mut daemon = NixDaemonClient::connect_configured(store_override, &vm.config)
        .map_err(|e| format!("cannot connect to nix-daemon for --runtime graph: {e}"))?;
    let infos = daemon
        .query_closure(root_out)
        .map_err(|e| format!("failed querying runtime closure for '{root_out}': {e}"))?;

    let mut ref_map: HashMap<String, Vec<String>> = HashMap::new();
    for info in infos {
        ref_map.insert(info.store_path, info.references);
    }

    let mut nodes: BTreeMap<String, String> = BTreeMap::new();
    let mut edges: Vec<(String, String)> = Vec::new();
    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<(String, usize)> = VecDeque::new();

    nodes.insert(root_out.to_owned(), short_store_label(root_out));
    visited.insert(root_out.to_owned());
    queue.push_back((root_out.to_owned(), 0));

    while let Some((cur, depth)) = queue.pop_front() {
        if depth >= max_depth {
            continue;
        }
        if let Some(refs) = ref_map.get(&cur) {
            for r in refs {
                if r == &cur {
                    continue;
                }
                nodes
                    .entry(r.clone())
                    .or_insert_with(|| short_store_label(r));
                edges.push((cur.clone(), r.clone()));
                if visited.insert(r.clone()) {
                    queue.push_back((r.clone(), depth + 1));
                }
            }
        }
    }

    Ok(DepGraph {
        root: root_out.to_owned(),
        mode: "runtime".to_owned(),
        nodes,
        edges,
    })
}

fn build_modules_graph(vm: &mut Vm, target: &str) -> Result<DepGraph, String> {
    let (flake_ref, attr_opt) = crate::options_cmd::resolve_options_flake_target(Some(target));
    let flake_json = serde_json::to_string(&flake_ref).unwrap_or_else(|_| "\".\"".to_owned());
    let attr_expr = match attr_opt {
        Some(ref a) => {
            let parts: Vec<String> = a
                .split('.')
                .filter(|s| !s.is_empty())
                .map(|s| serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\"")))
                .collect();
            format!("[ {} ]", parts.join(" "))
        }
        None => "[ ]".to_owned(),
    };

    let expr = format!(
        r#"let
  flake = builtins.getFlake {flake_json};
  getPath = set: path:
    builtins.foldl' (acc: k:
      if acc == null || !builtins.isAttrs acc || !(acc ? ${{k}}) then null else acc.${{k}}
    ) set path;
  parts = {attr_expr};
  cfg =
    let direct = if parts == [] then null else getPath flake parts; in
    if direct != null && (direct ? options) then direct
    else if builtins.length parts == 1 then
      let h = builtins.head parts; in
      if (flake.nixosConfigurations or {{}}) ? ${{h}} then flake.nixosConfigurations.${{h}}
      else if (flake.darwinConfigurations or {{}}) ? ${{h}} then flake.darwinConfigurations.${{h}}
      else if (flake.homeConfigurations or {{}}) ? ${{h}} then flake.homeConfigurations.${{h}}
      else throw "configuration '${{h}}' not found"
    else
      let
        nixos = flake.nixosConfigurations or {{}};
        darwin = flake.darwinConfigurations or {{}};
      in
      if builtins.attrNames nixos != [] then nixos.${{builtins.head (builtins.attrNames nixos)}}
      else if builtins.attrNames darwin != [] then darwin.${{builtins.head (builtins.attrNames darwin)}}
      else throw "no nixosConfigurations or darwinConfigurations found in flake";

  collectDecls = depth: node: acc:
    if depth > 4 || !builtins.isAttrs node then acc
    else if (node._type or null) == "option" then
      let r = builtins.tryEval (map toString (node.declarations or [])); in
      if r.success then acc ++ r.value else acc
    else
      let ks = builtins.filter (k: k != "_module" && k != "_type") (builtins.attrNames node); in
      builtins.foldl' (a: k:
        let c = builtins.tryEval node.${{k}}; in
        if !c.success then a else collectDecls (depth + 1) c.value a
      ) acc ks;

  rawDecls = collectDecls 0 cfg.options [];
in
builtins.toJSON rawDecls
"#
    );

    let val = vm.eval_str(&expr).map_err(|e| format!("{e}"))?;
    let (json_id, _) = vm
        .expect_string(val, jix_syntax::Span::default(), 0)
        .map_err(|e| format!("{e}"))?;
    let decls: Vec<String> = serde_json::from_str(vm.interner.resolve(json_id))
        .map_err(|e| format!("failed parsing module declarations: {e}"))?;

    let root_id = format!("config:{target}");
    let mut nodes: BTreeMap<String, String> = BTreeMap::new();
    let mut edges: Vec<(String, String)> = Vec::new();
    let mut seen_edges: HashSet<(String, String)> = HashSet::new();
    nodes.insert(root_id.clone(), target.to_owned());

    // Group module declaration paths into top-level namespaces (flake modules vs nixpkgs/nixos/modules/<group>)
    let mut unique_decls: Vec<String> = decls;
    unique_decls.sort();
    unique_decls.dedup();

    for decl in unique_decls {
        let (group_id, group_label, mod_label) = if let Some(idx) = decl.find("/nixos/modules/") {
            let rel = &decl[idx + "/nixos/modules/".len()..];
            let top = rel.split('/').next().unwrap_or("nixos");
            (
                format!("group:nixos/{top}"),
                format!("nixos/modules/{top}"),
                rel.to_owned(),
            )
        } else if let Some(idx) = decl.find("/modules/") {
            let rel = &decl[idx + "/modules/".len()..];
            let top = rel.split('/').next().unwrap_or("modules");
            (
                format!("group:modules/{top}"),
                format!("modules/{top}"),
                rel.to_owned(),
            )
        } else {
            let label = short_store_label(&decl);
            (
                "group:flake-local".to_owned(),
                "flake / local modules".to_owned(),
                label,
            )
        };

        nodes.entry(group_id.clone()).or_insert(group_label);
        nodes.entry(decl.clone()).or_insert(mod_label);

        if seen_edges.insert((root_id.clone(), group_id.clone())) {
            edges.push((root_id.clone(), group_id.clone()));
        }
        if seen_edges.insert((group_id.clone(), decl.clone())) {
            edges.push((group_id, decl));
        }
    }

    Ok(DepGraph {
        root: root_id,
        mode: "modules".to_owned(),
        nodes,
        edges,
    })
}

pub fn run_graph(vm: &mut Vm, opts: &GraphOptions, store_override: Option<&str>) -> ExitCode {
    let graph_res = if opts.modules {
        build_modules_graph(vm, &opts.target)
    } else if opts.target.starts_with("/nix/store/") && opts.target.ends_with(".drv") {
        build_drv_graph(vm, &opts.target, opts.depth)
    } else if opts.target.starts_with("/nix/store/") {
        build_runtime_graph(vm, &opts.target, opts.depth, store_override)
    } else {
        let Some(inst) = parse_installable(&opts.target) else {
            eprintln!("error: invalid installable '{}'", opts.target);
            return ExitCode::FAILURE;
        };
        match eval_installable(vm, &inst, false) {
            Ok(val) => {
                let forced = match vm.force(val) {
                    Ok(v) => v,
                    Err(e) => {
                        crate::diagnostics::render_error(vm, &e);
                        return ExitCode::FAILURE;
                    }
                };
                let key = if opts.runtime { "outPath" } else { "drvPath" };
                let Some(aid) = forced.as_attrset() else {
                    eprintln!("error: '{}' did not evaluate to a derivation", opts.target);
                    return ExitCode::FAILURE;
                };
                let sym = vm.interner.intern(key);
                let Some(raw) = vm.heap.attrset_get(aid, sym) else {
                    eprintln!("error: '{}' has no `{key}` attribute", opts.target);
                    return ExitCode::FAILURE;
                };
                let path_val = match vm.force(raw) {
                    Ok(v) => v,
                    Err(e) => {
                        crate::diagnostics::render_error(vm, &e);
                        return ExitCode::FAILURE;
                    }
                };
                let path_str = match vm.expect_string(path_val, jix_syntax::Span::default(), 0) {
                    Ok((sid, _)) => vm.interner.resolve(sid).to_owned(),
                    Err(e) => {
                        crate::diagnostics::render_error(vm, &e);
                        return ExitCode::FAILURE;
                    }
                };
                if opts.runtime {
                    build_runtime_graph(vm, &path_str, opts.depth, store_override)
                } else {
                    build_drv_graph(vm, &path_str, opts.depth)
                }
            }
            Err(e) => {
                crate::diagnostics::render_error(vm, &e);
                return ExitCode::FAILURE;
            }
        }
    };

    let mut graph = match graph_res {
        Ok(g) => g,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(ref focus) = opts.focus {
        graph = graph.filter_focus(focus);
    }

    match opts.format {
        GraphFormat::Tree => print!("{}", graph.render_tree(opts.depth)),
        GraphFormat::Mermaid => print!("{}", graph.render_mermaid()),
        GraphFormat::Dot => print!("{}", graph.render_dot()),
        GraphFormat::Json => match serde_json::to_string_pretty(&graph) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("error serializing graph JSON: {e}");
                return ExitCode::FAILURE;
            }
        },
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_graph() -> DepGraph {
        let mut nodes = BTreeMap::new();
        nodes.insert("root".into(), "myapp-1.0".into());
        nodes.insert("ssl".into(), "openssl-3.3".into());
        nodes.insert("glibc".into(), "glibc-2.40".into());
        nodes.insert("zlib".into(), "zlib-1.3".into());
        DepGraph {
            root: "root".into(),
            mode: "drv".into(),
            nodes,
            edges: vec![
                ("root".into(), "ssl".into()),
                ("root".into(), "zlib".into()),
                ("ssl".into(), "glibc".into()),
                ("zlib".into(), "glibc".into()),
            ],
        }
    }

    #[test]
    fn dep_graph_renders_tree_mermaid_dot_and_focus() {
        let g = sample_graph();

        let tree = g.render_tree(3);
        assert!(tree.contains("myapp-1.0"), "{tree}");
        assert!(tree.contains("openssl-3.3"), "{tree}");
        assert!(
            tree.contains("glibc-2.40 (*)"),
            "shared node dedup:\n{tree}"
        );

        let mmd = g.render_mermaid();
        assert!(mmd.starts_with("flowchart LR\n"), "{mmd}");
        assert!(mmd.contains("[\"myapp-1.0\"]"), "{mmd}");
        assert!(mmd.contains("-->"), "{mmd}");

        let dot = g.render_dot();
        assert!(dot.starts_with("digraph jix {"), "{dot}");
        assert!(dot.contains("->"), "{dot}");

        let focused = g.filter_focus("openssl");
        assert!(focused.nodes.contains_key("root"));
        assert!(focused.nodes.contains_key("ssl"));
        assert!(!focused.nodes.contains_key("zlib"));
        assert!(!focused.nodes.contains_key("glibc"));
    }

    #[test]
    fn graph_format_parser_works() {
        assert_eq!(GraphFormat::parse("tree").unwrap(), GraphFormat::Tree);
        assert_eq!(GraphFormat::parse("mermaid").unwrap(), GraphFormat::Mermaid);
        assert_eq!(GraphFormat::parse("dot").unwrap(), GraphFormat::Dot);
        assert_eq!(GraphFormat::parse("json").unwrap(), GraphFormat::Json);
        assert!(GraphFormat::parse("yaml").is_err());
    }
}
