use jix_syntax::{Ast, BinaryOp, Expr, ExprId, StringPart};

/// Basic strictness and WHNF analysis over the flat AST.
///
/// Identifies:
/// 1. Expressions guaranteed to be already in WHNF (so we skip allocating a thunk).
/// 2. Subexpressions in strict evaluation positions (e.g. arithmetic operands,
///    `if`/`assert` conditions, callees, attrset targets).
pub struct StrictnessInfo {
    strict_flags: Vec<bool>,
}

impl StrictnessInfo {
    pub fn analyze(ast: &Ast) -> Self {
        let mut info = Self {
            strict_flags: vec![false; ast.exprs.len()],
        };
        info.mark_strict(ast, ast.root);
        info
    }

    #[inline]
    pub fn is_strict(&self, id: ExprId) -> bool {
        self.strict_flags[id.0 as usize]
    }

    fn mark_strict(&mut self, ast: &Ast, id: ExprId) {
        self.strict_flags[id.0 as usize] = true;
        match ast.expr(id) {
            Expr::Unary { operand, .. } => self.mark_strict(ast, operand),
            Expr::Binary { op, lhs, rhs } => {
                self.mark_strict(ast, lhs);
                match op {
                    // Short-circuiting operators only evaluate RHS conditionally.
                    BinaryOp::And | BinaryOp::Or | BinaryOp::Impl => {}
                    _ => self.mark_strict(ast, rhs),
                }
            }
            Expr::If { cond, .. } => self.mark_strict(ast, cond),
            Expr::Assert { cond, body } => {
                self.mark_strict(ast, cond);
                self.mark_strict(ast, body);
            }
            Expr::LetIn { body, .. } => self.mark_strict(ast, body),
            Expr::With { body, .. } => self.mark_strict(ast, body),
            Expr::Apply { func, .. } => self.mark_strict(ast, func),
            Expr::Select { target, .. } | Expr::HasAttr { target, .. } => {
                self.mark_strict(ast, target);
            }
            Expr::String(r) | Expr::Path { parts: r, .. } => {
                for &part in ast.string_parts(r) {
                    if let StringPart::Interp(e) = part {
                        self.mark_strict(ast, e);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Returns `true` if evaluating `expr` is guaranteed to force `param_name`
/// BEFORE any other expression that could fail or diverge (100% sound under
/// Nix's call-by-need semantics and error ordering).
pub fn is_param_strict(ast: &Ast, src: &str, param_name: &str, id: ExprId) -> bool {
    is_param_strict_with_builtins(ast, src, param_name, id, false)
}

/// Like `is_param_strict`, and when `builtins_unshadowed` is `true`, also recognizes
/// direct calls to strict 1-arg builtins (`isNull`, `toString`, `builtins.isAttrs`,
/// `builtins.length`, `builtins.typeOf`, etc.) and leading string interpolations.
pub fn is_param_strict_with_builtins(
    ast: &Ast,
    src: &str,
    param_name: &str,
    id: ExprId,
    builtins_unshadowed: bool,
) -> bool {
    match ast.expr(id) {
        Expr::Ident(span) => span.slice(src) == param_name,
        Expr::Unary { operand, .. } => {
            is_param_strict_with_builtins(ast, src, param_name, operand, builtins_unshadowed)
        }
        Expr::Binary { op, lhs, rhs } => {
            if is_param_strict_with_builtins(ast, src, param_name, lhs, builtins_unshadowed) {
                return true;
            }
            // Only inspect `rhs` if `op` is non-short-circuiting and `lhs` is a pure literal
            // (cannot fail or diverge before `rhs` is evaluated).
            if !matches!(op, BinaryOp::And | BinaryOp::Or | BinaryOp::Impl)
                && is_pure_literal(ast, lhs)
            {
                return is_param_strict_with_builtins(
                    ast,
                    src,
                    param_name,
                    rhs,
                    builtins_unshadowed,
                );
            }
            false
        }
        Expr::If { cond, .. } => {
            is_param_strict_with_builtins(ast, src, param_name, cond, builtins_unshadowed)
        }
        Expr::Assert { cond, .. } => {
            is_param_strict_with_builtins(ast, src, param_name, cond, builtins_unshadowed)
        }
        Expr::Select { target, .. } | Expr::HasAttr { target, .. } => {
            is_param_strict_with_builtins(ast, src, param_name, target, builtins_unshadowed)
        }
        Expr::String(r) | Expr::Path { parts: r, .. } => {
            for &part in ast.string_parts(r) {
                if let StringPart::Interp(e) = part {
                    return is_param_strict_with_builtins(
                        ast,
                        src,
                        param_name,
                        e,
                        builtins_unshadowed,
                    );
                }
            }
            false
        }
        Expr::Apply { func, arg } => {
            if is_param_strict_with_builtins(ast, src, param_name, func, builtins_unshadowed) {
                return true;
            }
            if builtins_unshadowed && is_strict_unary_builtin_expr(ast, src, func) {
                return is_param_strict_with_builtins(
                    ast,
                    src,
                    param_name,
                    arg,
                    builtins_unshadowed,
                );
            }
            false
        }
        Expr::LetIn { bindings, body } => {
            // `let` bindings are lazy; if none shadow `param_name` (or `builtins`), check `body`.
            let mut b_unshadowed = builtins_unshadowed;
            for b in ast.bindings(bindings) {
                match *b {
                    jix_syntax::Binding::Attr { path, .. } => {
                        let segs = ast.attr_segments(path);
                        if let Some(jix_syntax::AttrSegment::Ident(s)) = segs.first() {
                            let nm = s.slice(src);
                            if nm == param_name {
                                return false;
                            }
                            if nm == "builtins" {
                                b_unshadowed = false;
                            }
                        }
                    }
                    jix_syntax::Binding::Inherit { attrs, .. } => {
                        for seg in ast.attr_segments(attrs) {
                            if let jix_syntax::AttrSegment::Ident(s) = *seg {
                                let nm = s.slice(src);
                                if nm == param_name {
                                    return false;
                                }
                                if nm == "builtins" {
                                    b_unshadowed = false;
                                }
                            }
                        }
                    }
                }
            }
            is_param_strict_with_builtins(ast, src, param_name, body, b_unshadowed)
        }
        _ => false,
    }
}

fn is_strict_unary_builtin_expr(ast: &Ast, src: &str, func: ExprId) -> bool {
    match ast.expr(func) {
        Expr::Select {
            target,
            path,
            default: None,
        } => {
            if let Expr::Ident(ts) = ast.expr(target)
                && ts.slice(src) == "builtins"
                && let [jix_syntax::AttrSegment::Ident(bs)] = ast.attr_segments(path)
            {
                matches!(
                    bs.slice(src),
                    "isNull"
                        | "isBool"
                        | "isInt"
                        | "isFloat"
                        | "isString"
                        | "isPath"
                        | "isList"
                        | "isAttrs"
                        | "isFunction"
                        | "typeOf"
                        | "length"
                        | "head"
                        | "tail"
                        | "attrNames"
                        | "attrValues"
                        | "toString"
                        | "stringLength"
                        | "baseNameOf"
                        | "dirOf"
                )
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Returns `true` if evaluating `expr` is trivially in WHNF and side-effect-free
/// to compute eagerly without wrapping in a thunk.
pub fn is_trivially_whnf(ast: &Ast, id: ExprId) -> bool {
    match ast.expr(id) {
        Expr::Int(_) | Expr::Float(_) | Expr::Uri(_) | Expr::Lambda { .. } => true,
        Expr::List(r) => {
            r.len == 0 || (r.len <= 8 && ast.expr_list(r).iter().all(|&e| is_pure_literal(ast, e)))
        }
        Expr::AttrSet {
            is_legacy_let: false,
            bindings,
            ..
        } => bindings.len == 0,
        Expr::String(r) => ast
            .string_parts(r)
            .iter()
            .all(|p| matches!(p, StringPart::Literal(_))),
        Expr::Path { parts, .. } => ast
            .string_parts(parts)
            .iter()
            .all(|p| matches!(p, StringPart::Literal(_))),
        _ => false,
    }
}

/// Returns `true` if `expr` is a pure constant literal that does not reference
/// any variables or upvalues (safe to evaluate eagerly even inside recursive `let`/`rec`).
pub fn is_pure_literal(ast: &Ast, id: ExprId) -> bool {
    match ast.expr(id) {
        Expr::Int(_) | Expr::Float(_) | Expr::Uri(_) => true,
        Expr::List(r) => {
            r.len == 0 || (r.len <= 8 && ast.expr_list(r).iter().all(|&e| is_pure_literal(ast, e)))
        }
        Expr::AttrSet {
            is_legacy_let: false,
            bindings,
            ..
        } => bindings.len == 0,
        Expr::String(r) => ast
            .string_parts(r)
            .iter()
            .all(|p| matches!(p, StringPart::Literal(_))),
        _ => false,
    }
}

/// Returns `true` if `expr` is a pure constant literal OR a shallow non-recursive static
/// attrset record (allowing shallow lists of pure records like `maintainer-list.nix`'s
/// `keys = [ { fingerprint = "..."; } ]`) so giant data tables compile eagerly in one pass.
pub fn is_pure_record_literal(ast: &Ast, id: ExprId) -> bool {
    is_pure_record_literal_depth(ast, id, 3)
}

fn is_pure_record_literal_depth(ast: &Ast, id: ExprId, depth: u8) -> bool {
    if is_pure_literal(ast, id) {
        return true;
    }
    if depth == 0 {
        return false;
    }
    match ast.expr(id) {
        Expr::AttrSet {
            is_rec: false,
            is_legacy_let: false,
            bindings,
        } if bindings.len > 0 && bindings.len <= 16 => {
            ast.bindings(bindings).iter().all(|b| match *b {
                jix_syntax::Binding::Attr { path, value, .. } => {
                    ast.attr_segments(path)
                        .iter()
                        .all(|seg| !matches!(seg, jix_syntax::AttrSegment::Dynamic { .. }))
                        && is_pure_record_literal_depth(ast, value, depth - 1)
                }
                jix_syntax::Binding::Inherit { .. } => false,
            })
        }
        Expr::List(r) if r.len > 0 && r.len <= 8 => ast
            .expr_list(r)
            .iter()
            .all(|&e| is_pure_record_literal_depth(ast, e, depth - 1)),
        _ => false,
    }
}
