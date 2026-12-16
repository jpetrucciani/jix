use crate::Span;

/// Index into `Ast::exprs` and `Ast::spans`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct ExprId(pub u32);

/// Index into `Ast::strings` (unescaped string pool).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct StrPoolId(pub u32);

/// Compact slice range `(start, len)` into one of `Ast`'s flat storage vectors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Range {
    pub start: u32,
    pub len: u32,
}

impl Range {
    #[inline]
    pub const fn new(start: usize, len: usize) -> Self {
        Self {
            start: start as u32,
            len: len as u32,
        }
    }

    #[inline]
    pub const fn as_usize_range(self) -> std::ops::Range<usize> {
        let s = self.start as usize;
        s..(s + self.len as usize)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Not,
    Neg,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Impl,
    Or,
    And,
    Eq,
    Neq,
    Lt,
    Le,
    Gt,
    Ge,
    Update,
    Add,
    Sub,
    Mul,
    Div,
    Concat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StringPart {
    Literal(StrPoolId),
    Interp(ExprId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttrSegment {
    /// Static identifier or `or` keyword (`a`, `or`).
    Ident(Span),
    /// String key (`"foo"` or `"foo-${x}"`).
    String { parts: Range, span: Span },
    /// Dynamic key (`${expr}`).
    Dynamic { expr: ExprId, span: Span },
}

impl AttrSegment {
    pub fn span(self) -> Span {
        match self {
            AttrSegment::Ident(s) => s,
            AttrSegment::String { span, .. } => span,
            AttrSegment::Dynamic { span, .. } => span,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    /// `a.b.c = value;`
    Attr {
        path: Range, // Range into `Ast::attr_segments`
        value: ExprId,
        span: Span,
    },
    /// `inherit a b;` or `inherit (from) a b;`
    Inherit {
        from: Option<ExprId>,
        attrs: Range, // Range into `Ast::attr_segments`
        span: Span,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormalParam {
    pub name: Span,
    pub default: Option<ExprId>,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Param {
    Ident(Span),
    Pattern {
        bind: Option<Span>,
        formals: Range, // Range into `Ast::formal_params`
        ellipsis: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Expr {
    Int(i64),
    Float(f64),
    Ident(Span),
    /// Double-quoted or indented string (range into `Ast::string_parts`).
    String(Range),
    /// Path literal or interpolated path (range into `Ast::string_parts`).
    Path {
        parts: Range,
        is_home: bool,
    },
    /// Search path like `<nixpkgs/lib>`; `Span` covers the inner text `nixpkgs/lib`.
    SearchPath(Span),
    /// Legacy unquoted URI (evaluates to a string).
    Uri(Span),
    /// List `[ e1 e2 ... ]` (range into `Ast::expr_lists`).
    List(Range),
    /// Attribute set `{ ... }`, `rec { ... }`, or legacy `let { ... }`.
    AttrSet {
        is_rec: bool,
        is_legacy_let: bool,
        bindings: Range, // Range into `Ast::bindings`
    },
    LetIn {
        bindings: Range, // Range into `Ast::bindings`
        body: ExprId,
    },
    With {
        env: ExprId,
        body: ExprId,
    },
    Assert {
        cond: ExprId,
        body: ExprId,
    },
    If {
        cond: ExprId,
        then_branch: ExprId,
        else_branch: ExprId,
    },
    Lambda {
        param: Param,
        body: ExprId,
    },
    Apply {
        func: ExprId,
        arg: ExprId,
    },
    Select {
        target: ExprId,
        path: Range, // Range into `Ast::attr_segments`
        default: Option<ExprId>,
    },
    HasAttr {
        target: ExprId,
        path: Range, // Range into `Ast::attr_segments`
    },
    Unary {
        op: UnaryOp,
        operand: ExprId,
    },
    Binary {
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
    },
    /// Unparsed raw RHS expression span produced by `parse_lazy` for giant attrsets;
    /// parsed on demand via `parse_slice(full_src, span)` on first `Vm::force()`.
    LazySource(Span),
}

/// Flat, arena-allocated AST with parallel byte spans.
#[derive(Clone, Debug)]
pub struct Ast {
    pub exprs: Vec<Expr>,
    pub spans: Vec<Span>,
    pub expr_lists: Vec<ExprId>,
    pub bindings: Vec<Binding>,
    pub attr_segments: Vec<AttrSegment>,
    pub formal_params: Vec<FormalParam>,
    pub string_parts: Vec<StringPart>,
    pub strings: Vec<String>,
    pub root: ExprId,
}

impl Ast {
    pub fn new() -> Self {
        Self {
            exprs: Vec::new(),
            spans: Vec::new(),
            expr_lists: Vec::new(),
            bindings: Vec::new(),
            attr_segments: Vec::new(),
            formal_params: Vec::new(),
            string_parts: Vec::new(),
            strings: Vec::new(),
            root: ExprId(0),
        }
    }

    #[inline]
    pub fn alloc_expr(&mut self, expr: Expr, span: Span) -> ExprId {
        let id = ExprId(self.exprs.len() as u32);
        self.exprs.push(expr);
        self.spans.push(span);
        id
    }

    #[inline]
    pub fn alloc_str(&mut self, s: String) -> StrPoolId {
        let id = StrPoolId(self.strings.len() as u32);
        self.strings.push(s);
        id
    }

    #[inline]
    pub fn expr(&self, id: ExprId) -> Expr {
        self.exprs[id.0 as usize]
    }

    #[inline]
    pub fn span(&self, id: ExprId) -> Span {
        self.spans[id.0 as usize]
    }

    #[inline]
    pub fn str(&self, id: StrPoolId) -> &str {
        &self.strings[id.0 as usize]
    }

    #[inline]
    pub fn expr_list(&self, r: Range) -> &[ExprId] {
        &self.expr_lists[r.as_usize_range()]
    }

    #[inline]
    pub fn bindings(&self, r: Range) -> &[Binding] {
        &self.bindings[r.as_usize_range()]
    }

    #[inline]
    pub fn attr_segments(&self, r: Range) -> &[AttrSegment] {
        &self.attr_segments[r.as_usize_range()]
    }

    #[inline]
    pub fn formal_params(&self, r: Range) -> &[FormalParam] {
        &self.formal_params[r.as_usize_range()]
    }

    #[inline]
    pub fn string_parts(&self, r: Range) -> &[StringPart] {
        &self.string_parts[r.as_usize_range()]
    }
}

impl Default for Ast {
    fn default() -> Self {
        Self::new()
    }
}
