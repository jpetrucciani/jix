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
    match ast.expr(id) {
        Expr::Ident(span) => span.slice(src) == param_name,
        Expr::Unary { operand, .. } => is_param_strict(ast, src, param_name, operand),
        Expr::Binary { op, lhs, rhs } => {
            if is_param_strict(ast, src, param_name, lhs) {
                return true;
            }
            // Only inspect `rhs` if `op` is non-short-circuiting and `lhs` is a pure literal
            // (cannot fail or diverge before `rhs` is evaluated).
            if !matches!(op, BinaryOp::And | BinaryOp::Or | BinaryOp::Impl)
                && is_pure_literal(ast, lhs)
            {
                return is_param_strict(ast, src, param_name, rhs);
            }
            false
        }
        Expr::If { cond, .. } => is_param_strict(ast, src, param_name, cond),
        Expr::Assert { cond, .. } => is_param_strict(ast, src, param_name, cond),
        Expr::Select { target, .. } | Expr::HasAttr { target, .. } => {
            is_param_strict(ast, src, param_name, target)
        }
        Expr::Apply { func, .. } => is_param_strict(ast, src, param_name, func),
        Expr::LetIn { bindings, body } => {
            // `let` bindings are lazy; if none shadow `param_name`, check `body`.
            for b in ast.bindings(bindings) {
                match *b {
                    jix_syntax::Binding::Attr { path, .. } => {
                        let segs = ast.attr_segments(path);
                        if let Some(jix_syntax::AttrSegment::Ident(s)) = segs.first()
                            && s.slice(src) == param_name
                        {
                            return false;
                        }
                    }
                    jix_syntax::Binding::Inherit { attrs, .. } => {
                        for seg in ast.attr_segments(attrs) {
                            if let jix_syntax::AttrSegment::Ident(s) = *seg
                                && s.slice(src) == param_name
                            {
                                return false;
                            }
                        }
                    }
                }
            }
            is_param_strict(ast, src, param_name, body)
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
