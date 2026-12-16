use thiserror::Error;

use crate::ast::{
    Ast, AttrSegment, BinaryOp, Binding, Expr, ExprId, FormalParam, Param, Range, StringPart,
    UnaryOp,
};
use crate::lexer::{LexError, tokenize, tokenize_lazy, tokenize_range};
use crate::span::Span;
use crate::token::{Token, TokenKind};

#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[error("{message}")]
pub struct ParseError {
    pub message: String,
    pub span: Span,
}

impl From<LexError> for ParseError {
    fn from(e: LexError) -> Self {
        Self {
            message: e.message,
            span: e.span,
        }
    }
}

/// Parse a Nix source string into a flat arena `Ast`.
pub fn parse(src: &str) -> Result<Ast, ParseError> {
    let tokens = tokenize(src)?;
    parse_tokens(src, tokens)
}

/// Parse a Nix source string while skipping top-level non-`rec` attrset binding RHS bodies
/// into `Expr::LazySource(Span)` nodes (for giant immutable files like `hackage-packages.nix`
/// and `all-packages.nix`). Automatically falls back to full `parse(src)` on any ambiguity.
pub fn parse_lazy(src: &str) -> Result<Ast, ParseError> {
    if let Some(tokens) = tokenize_lazy(src)?
        && let Ok(ast) = parse_tokens(src, tokens)
    {
        return Ok(ast);
    }
    parse(src)
}

/// Parse ONLY byte slice `span` of `full_src`, preserving exact original file byte offsets
/// in every AST node and span (so `unsafeGetAttrPos`, `__curPos`, and error locations are
/// 100% identical to parsing the entire file).
pub fn parse_slice(full_src: &str, span: Span) -> Result<Ast, ParseError> {
    let tokens = tokenize_range(full_src, span.start as usize, span.end as usize)?;
    parse_tokens(full_src, tokens)
}

fn parse_tokens(src: &str, tokens: Vec<Token>) -> Result<Ast, ParseError> {
    let est = tokens.len();
    let mut ast = Ast::new();
    ast.exprs.reserve(est / 2 + 8);
    ast.spans.reserve(est / 2 + 8);
    let mut parser = Parser {
        src,
        tokens,
        pos: 0,
        ast,
    };
    let root = parser.parse_expr()?;
    if parser.peek().kind != TokenKind::Eof {
        let tok = parser.peek();
        return Err(ParseError {
            message: format!("unexpected trailing token {:?}", tok.span.slice(parser.src)),
            span: tok.span,
        });
    }
    parser.ast.root = root;
    Ok(parser.ast)
}

struct Parser<'a> {
    src: &'a str,
    tokens: Vec<Token>,
    pos: usize,
    ast: Ast,
}

impl<'a> Parser<'a> {
    #[inline]
    fn peek(&self) -> Token {
        self.tokens[self.pos]
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Token {
        self.tokens
            .get(self.pos + offset)
            .copied()
            .unwrap_or_else(|| *self.tokens.last().unwrap())
    }

    #[inline]
    fn bump(&mut self) -> Token {
        let tok = self.tokens[self.pos];
        if tok.kind != TokenKind::Eof {
            self.pos += 1;
        }
        tok
    }

    fn expect(&mut self, expected: TokenKind, what: &str) -> Result<Token, ParseError> {
        let tok = self.peek();
        if tok.kind == expected {
            Ok(self.bump())
        } else {
            Err(ParseError {
                message: format!(
                    "expected {what}, found '{}'",
                    if tok.kind == TokenKind::Eof {
                        "<eof>"
                    } else {
                        tok.span.slice(self.src)
                    }
                ),
                span: tok.span,
            })
        }
    }

    /// Top-level expression (prefix forms + binary expressions).
    fn parse_expr(&mut self) -> Result<ExprId, ParseError> {
        let tok = self.peek();
        match tok.kind {
            TokenKind::Let if self.peek_at(1).kind != TokenKind::LBrace => self.parse_let_in(),
            TokenKind::With => self.parse_with(),
            TokenKind::Assert => self.parse_assert(),
            TokenKind::If => self.parse_if(),
            TokenKind::Ident
                if matches!(self.peek_at(1).kind, TokenKind::Colon | TokenKind::At) =>
            {
                self.parse_lambda()
            }
            TokenKind::LBrace if self.is_pattern_lambda() => self.parse_lambda(),
            _ => self.parse_impl(),
        }
    }

    fn is_pattern_lambda(&self) -> bool {
        if self.peek().kind != TokenKind::LBrace {
            return false;
        }
        // O(1) prefix reject: a Nix pattern lambda `{ ... }:` / `{ ... }@args:` can ONLY
        // begin with `}`, `...`, or `Ident` followed by `,` / `?` / `}`. Rejecting every
        // `{ a = ...; }`, `{ a.b = ...; }`, `{ inherit ...; }`, `{ "k" = ...; }` in O(1)
        // eliminates O(N * depth) token rescanning on giant attrsets like `all-packages.nix`
        // and `hackage-packages.nix`.
        match self.peek_at(1).kind {
            TokenKind::RBrace => {
                return matches!(self.peek_at(2).kind, TokenKind::Colon | TokenKind::At);
            }
            TokenKind::Ellipsis => {
                return self.peek_at(2).kind == TokenKind::RBrace
                    && matches!(self.peek_at(3).kind, TokenKind::Colon | TokenKind::At);
            }
            TokenKind::Ident => {
                if !matches!(
                    self.peek_at(2).kind,
                    TokenKind::Comma | TokenKind::Question | TokenKind::RBrace
                ) {
                    return false;
                }
            }
            _ => return false,
        }
        let mut i = self.pos + 1;
        let mut depth = 1u32;
        while i < self.tokens.len() {
            match self.tokens[i].kind {
                TokenKind::LBrace => depth += 1,
                TokenKind::RBrace => {
                    depth -= 1;
                    if depth == 0 {
                        let after = self.tokens.get(i + 1).map(|t| t.kind);
                        return matches!(after, Some(TokenKind::Colon | TokenKind::At));
                    }
                }
                TokenKind::Eof => return false,
                _ => {}
            }
            i += 1;
        }
        false
    }

    fn parse_let_in(&mut self) -> Result<ExprId, ParseError> {
        let start = self.bump().span; // `let`
        let bindings = self.parse_bindings(TokenKind::In)?;
        self.expect(TokenKind::In, "'in'")?;
        let body = self.parse_expr()?;
        let span = start.merge(self.ast.span(body));
        Ok(self.ast.alloc_expr(Expr::LetIn { bindings, body }, span))
    }

    fn parse_with(&mut self) -> Result<ExprId, ParseError> {
        let start = self.bump().span; // `with`
        let env = self.parse_expr()?;
        self.expect(TokenKind::Semi, "';'")?;
        let body = self.parse_expr()?;
        let span = start.merge(self.ast.span(body));
        Ok(self.ast.alloc_expr(Expr::With { env, body }, span))
    }

    fn parse_assert(&mut self) -> Result<ExprId, ParseError> {
        let start = self.bump().span; // `assert`
        let cond = self.parse_expr()?;
        self.expect(TokenKind::Semi, "';'")?;
        let body = self.parse_expr()?;
        let span = start.merge(self.ast.span(body));
        Ok(self.ast.alloc_expr(Expr::Assert { cond, body }, span))
    }

    fn parse_if(&mut self) -> Result<ExprId, ParseError> {
        let start = self.bump().span; // `if`
        let cond = self.parse_expr()?;
        self.expect(TokenKind::Then, "'then'")?;
        let then_branch = self.parse_expr()?;
        self.expect(TokenKind::Else, "'else'")?;
        let else_branch = self.parse_expr()?;
        let span = start.merge(self.ast.span(else_branch));
        Ok(self.ast.alloc_expr(
            Expr::If {
                cond,
                then_branch,
                else_branch,
            },
            span,
        ))
    }

    fn parse_lambda(&mut self) -> Result<ExprId, ParseError> {
        let start = self.peek().span;
        let param = if self.peek().kind == TokenKind::Ident {
            let ident = self.bump().span;
            if self.peek().kind == TokenKind::At {
                self.bump(); // `@`
                let (formals, ellipsis) = self.parse_formals()?;
                Param::Pattern {
                    bind: Some(ident),
                    formals,
                    ellipsis,
                }
            } else {
                Param::Ident(ident)
            }
        } else {
            let (formals, ellipsis) = self.parse_formals()?;
            let bind = if self.peek().kind == TokenKind::At {
                self.bump(); // `@`
                Some(self.expect(TokenKind::Ident, "identifier after '@'")?.span)
            } else {
                None
            };
            Param::Pattern {
                bind,
                formals,
                ellipsis,
            }
        };

        self.expect(TokenKind::Colon, "':'")?;
        let body = self.parse_expr()?;
        let span = start.merge(self.ast.span(body));
        Ok(self.ast.alloc_expr(Expr::Lambda { param, body }, span))
    }

    fn parse_formals(&mut self) -> Result<(Range, bool), ParseError> {
        self.expect(TokenKind::LBrace, "'{'")?;
        let mut formals = Vec::new();
        let mut ellipsis = false;

        while self.peek().kind != TokenKind::RBrace {
            if self.peek().kind == TokenKind::Ellipsis {
                self.bump();
                ellipsis = true;
                // No trailing comma after `...` in Nix
                break;
            }
            let name_tok = self.expect(TokenKind::Ident, "parameter name")?;
            let mut fspan = name_tok.span;
            let default = if self.peek().kind == TokenKind::Question {
                self.bump();
                let def_expr = self.parse_expr()?;
                fspan = fspan.merge(self.ast.span(def_expr));
                Some(def_expr)
            } else {
                None
            };
            formals.push(FormalParam {
                name: name_tok.span,
                default,
                span: fspan,
            });
            if self.peek().kind == TokenKind::Comma {
                self.bump();
            } else {
                break;
            }
        }

        self.expect(TokenKind::RBrace, "'}'")?;
        let start = self.ast.formal_params.len();
        self.ast.formal_params.extend(formals);
        Ok((
            Range::new(start, self.ast.formal_params.len() - start),
            ellipsis,
        ))
    }

    // --- Precedence climbing (exact Nix grammar order) ---

    // 1. `->` right-associative
    fn parse_impl(&mut self) -> Result<ExprId, ParseError> {
        let lhs = self.parse_or()?;
        if self.peek().kind == TokenKind::Impl {
            self.bump();
            let rhs = self.parse_impl()?;
            let span = self.ast.span(lhs).merge(self.ast.span(rhs));
            Ok(self.ast.alloc_expr(
                Expr::Binary {
                    op: BinaryOp::Impl,
                    lhs,
                    rhs,
                },
                span,
            ))
        } else {
            Ok(lhs)
        }
    }

    // 2. `||` left-associative
    fn parse_or(&mut self) -> Result<ExprId, ParseError> {
        let mut lhs = self.parse_and()?;
        while self.peek().kind == TokenKind::OrOp {
            self.bump();
            let rhs = self.parse_and()?;
            let span = self.ast.span(lhs).merge(self.ast.span(rhs));
            lhs = self.ast.alloc_expr(
                Expr::Binary {
                    op: BinaryOp::Or,
                    lhs,
                    rhs,
                },
                span,
            );
        }
        Ok(lhs)
    }

    // 3. `&&` left-associative
    fn parse_and(&mut self) -> Result<ExprId, ParseError> {
        let mut lhs = self.parse_eq()?;
        while self.peek().kind == TokenKind::And {
            self.bump();
            let rhs = self.parse_eq()?;
            let span = self.ast.span(lhs).merge(self.ast.span(rhs));
            lhs = self.ast.alloc_expr(
                Expr::Binary {
                    op: BinaryOp::And,
                    lhs,
                    rhs,
                },
                span,
            );
        }
        Ok(lhs)
    }

    // 4. `==`, `!=` non-associative
    fn parse_eq(&mut self) -> Result<ExprId, ParseError> {
        let lhs = self.parse_cmp()?;
        let op = match self.peek().kind {
            TokenKind::Eq => BinaryOp::Eq,
            TokenKind::Neq => BinaryOp::Neq,
            _ => return Ok(lhs),
        };
        self.bump();
        let rhs = self.parse_cmp()?;
        let span = self.ast.span(lhs).merge(self.ast.span(rhs));
        Ok(self.ast.alloc_expr(Expr::Binary { op, lhs, rhs }, span))
    }

    // 5. `<`, `<=`, `>`, `>=` non-associative
    fn parse_cmp(&mut self) -> Result<ExprId, ParseError> {
        let lhs = self.parse_update()?;
        let op = match self.peek().kind {
            TokenKind::Lt => BinaryOp::Lt,
            TokenKind::Le => BinaryOp::Le,
            TokenKind::Gt => BinaryOp::Gt,
            TokenKind::Ge => BinaryOp::Ge,
            _ => return Ok(lhs),
        };
        self.bump();
        let rhs = self.parse_update()?;
        let span = self.ast.span(lhs).merge(self.ast.span(rhs));
        Ok(self.ast.alloc_expr(Expr::Binary { op, lhs, rhs }, span))
    }

    // 6. `//` right-associative
    fn parse_update(&mut self) -> Result<ExprId, ParseError> {
        let lhs = self.parse_not()?;
        if self.peek().kind == TokenKind::Update {
            self.bump();
            let rhs = self.parse_update()?;
            let span = self.ast.span(lhs).merge(self.ast.span(rhs));
            Ok(self.ast.alloc_expr(
                Expr::Binary {
                    op: BinaryOp::Update,
                    lhs,
                    rhs,
                },
                span,
            ))
        } else {
            Ok(lhs)
        }
    }

    // 7. `!` prefix (lower precedence than `+`/`-`!)
    fn parse_not(&mut self) -> Result<ExprId, ParseError> {
        if self.peek().kind == TokenKind::Bang {
            let start = self.bump().span;
            let operand = self.parse_not()?;
            let span = start.merge(self.ast.span(operand));
            Ok(self.ast.alloc_expr(
                Expr::Unary {
                    op: UnaryOp::Not,
                    operand,
                },
                span,
            ))
        } else {
            self.parse_add()
        }
    }

    // 8. `+`, `-` left-associative
    fn parse_add(&mut self) -> Result<ExprId, ParseError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Plus => BinaryOp::Add,
                TokenKind::Minus => BinaryOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_mul()?;
            let span = self.ast.span(lhs).merge(self.ast.span(rhs));
            lhs = self.ast.alloc_expr(Expr::Binary { op, lhs, rhs }, span);
        }
        Ok(lhs)
    }

    // 9. `*`, `/` left-associative
    fn parse_mul(&mut self) -> Result<ExprId, ParseError> {
        let mut lhs = self.parse_concat()?;
        loop {
            let op = match self.peek().kind {
                TokenKind::Star => BinaryOp::Mul,
                TokenKind::Slash => BinaryOp::Div,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_concat()?;
            let span = self.ast.span(lhs).merge(self.ast.span(rhs));
            lhs = self.ast.alloc_expr(Expr::Binary { op, lhs, rhs }, span);
        }
        Ok(lhs)
    }

    // 10. `++` right-associative
    fn parse_concat(&mut self) -> Result<ExprId, ParseError> {
        let lhs = self.parse_has_attr()?;
        if self.peek().kind == TokenKind::Concat {
            self.bump();
            let rhs = self.parse_concat()?;
            let span = self.ast.span(lhs).merge(self.ast.span(rhs));
            Ok(self.ast.alloc_expr(
                Expr::Binary {
                    op: BinaryOp::Concat,
                    lhs,
                    rhs,
                },
                span,
            ))
        } else {
            Ok(lhs)
        }
    }

    // 11. `?` has-attr (non-associative, RHS is attrpath)
    fn parse_has_attr(&mut self) -> Result<ExprId, ParseError> {
        let target = self.parse_neg()?;
        if self.peek().kind == TokenKind::Question {
            self.bump();
            let (path, end_span) = self.parse_attrpath()?;
            let span = self.ast.span(target).merge(end_span);
            Ok(self.ast.alloc_expr(Expr::HasAttr { target, path }, span))
        } else {
            Ok(target)
        }
    }

    // 12. unary `-`
    fn parse_neg(&mut self) -> Result<ExprId, ParseError> {
        if self.peek().kind == TokenKind::Minus {
            let start = self.bump().span;
            let operand = self.parse_neg()?;
            let span = start.merge(self.ast.span(operand));
            Ok(self.ast.alloc_expr(
                Expr::Unary {
                    op: UnaryOp::Neg,
                    operand,
                },
                span,
            ))
        } else {
            self.parse_app()
        }
    }

    // 13. Function application: left-associative `expr_select expr_select ...`
    // Nix legacy quirk: bare `or` is allowed as an argument in function application (`fold or []`).
    fn parse_app(&mut self) -> Result<ExprId, ParseError> {
        let mut func = self.parse_select()?;
        while self.can_start_simple() || self.peek().kind == TokenKind::Or {
            let arg = if self.peek().kind == TokenKind::Or {
                let tok = self.bump();
                self.ast.alloc_expr(Expr::Ident(tok.span), tok.span)
            } else {
                self.parse_select()?
            };
            let span = self.ast.span(func).merge(self.ast.span(arg));
            func = self.ast.alloc_expr(Expr::Apply { func, arg }, span);
        }
        Ok(func)
    }

    fn can_start_simple(&self) -> bool {
        matches!(
            self.peek().kind,
            TokenKind::Ident
                | TokenKind::Int
                | TokenKind::Float
                | TokenKind::StringStart
                | TokenKind::IndStringStart
                | TokenKind::Path
                | TokenKind::HomePath
                | TokenKind::PathStart
                | TokenKind::HomePathStart
                | TokenKind::SearchPath
                | TokenKind::Uri
                | TokenKind::LParen
                | TokenKind::LBracket
                | TokenKind::LBrace
                | TokenKind::Rec
        ) || (self.peek().kind == TokenKind::Let && self.peek_at(1).kind == TokenKind::LBrace)
    }

    // 14. Attribute selection: `expr_simple ('.' attrpath ('or' expr_select)?)?`
    fn parse_select(&mut self) -> Result<ExprId, ParseError> {
        let target = self.parse_simple()?;
        if self.peek().kind == TokenKind::Dot {
            self.bump();
            let (path, mut end_span) = self.parse_attrpath()?;
            let default = if self.peek().kind == TokenKind::Or {
                self.bump();
                let def = self.parse_select()?;
                end_span = self.ast.span(def);
                Some(def)
            } else {
                None
            };
            let span = self.ast.span(target).merge(end_span);
            Ok(self.ast.alloc_expr(
                Expr::Select {
                    target,
                    path,
                    default,
                },
                span,
            ))
        } else {
            Ok(target)
        }
    }

    // 15. Primary / simple expressions
    fn parse_simple(&mut self) -> Result<ExprId, ParseError> {
        let tok = self.peek();
        match tok.kind {
            TokenKind::Int => {
                self.bump();
                let text = tok.span.slice(self.src);
                let val: i64 = text.parse().map_err(|_| ParseError {
                    message: format!("invalid integer literal '{text}'"),
                    span: tok.span,
                })?;
                Ok(self.ast.alloc_expr(Expr::Int(val), tok.span))
            }
            TokenKind::Float => {
                self.bump();
                let text = tok.span.slice(self.src);
                let val: f64 = text.parse().map_err(|_| ParseError {
                    message: format!("invalid float literal '{text}'"),
                    span: tok.span,
                })?;
                Ok(self.ast.alloc_expr(Expr::Float(val), tok.span))
            }
            TokenKind::Ident => {
                self.bump();
                Ok(self.ast.alloc_expr(Expr::Ident(tok.span), tok.span))
            }
            TokenKind::Uri => {
                self.bump();
                Ok(self.ast.alloc_expr(Expr::Uri(tok.span), tok.span))
            }
            TokenKind::SearchPath => {
                self.bump();
                let inner = Span::new(tok.span.start + 1, tok.span.end - 1);
                Ok(self.ast.alloc_expr(Expr::SearchPath(inner), tok.span))
            }
            TokenKind::Path | TokenKind::HomePath => {
                self.bump();
                let is_home = tok.kind == TokenKind::HomePath;
                let text = tok.span.slice(self.src);
                let str_id = self.ast.alloc_str(text.to_owned());
                let start = self.ast.string_parts.len();
                self.ast.string_parts.push(StringPart::Literal(str_id));
                Ok(self.ast.alloc_expr(
                    Expr::Path {
                        parts: Range::new(start, 1),
                        is_home,
                    },
                    tok.span,
                ))
            }
            TokenKind::PathStart | TokenKind::HomePathStart => self.parse_interpolated_path(),
            TokenKind::StringStart => {
                let (parts, span) = self.parse_double_quoted_string()?;
                Ok(self.ast.alloc_expr(Expr::String(parts), span))
            }
            TokenKind::IndStringStart => {
                let (parts, span) = self.parse_indented_string()?;
                Ok(self.ast.alloc_expr(Expr::String(parts), span))
            }
            TokenKind::LParen => {
                let start = self.bump().span;
                let inner = self.parse_expr()?;
                let end = self.expect(TokenKind::RParen, "')'")?.span;
                // Keep inner ExprId (its span is preserved, or parenthesized expr is transparent)
                let _ = start.merge(end);
                Ok(inner)
            }
            TokenKind::LBracket => self.parse_list(),
            TokenKind::LBrace => self.parse_attrset(false, false, tok.span),
            TokenKind::Rec => {
                let start = self.bump().span;
                self.parse_attrset(true, false, start)
            }
            TokenKind::Let if self.peek_at(1).kind == TokenKind::LBrace => {
                let start = self.bump().span;
                self.parse_attrset(true, true, start)
            }
            TokenKind::LazyRhs => {
                self.bump();
                Ok(self.ast.alloc_expr(Expr::LazySource(tok.span), tok.span))
            }
            _ => Err(ParseError {
                message: format!(
                    "unexpected token '{}'",
                    if tok.kind == TokenKind::Eof {
                        "<eof>"
                    } else {
                        tok.span.slice(self.src)
                    }
                ),
                span: tok.span,
            }),
        }
    }

    fn parse_list(&mut self) -> Result<ExprId, ParseError> {
        let start = self.bump().span; // `[`
        let mut items = Vec::new();
        while self.peek().kind != TokenKind::RBracket && self.peek().kind != TokenKind::Eof {
            items.push(self.parse_select()?);
        }
        let end = self.expect(TokenKind::RBracket, "']'")?.span;
        let range_start = self.ast.expr_lists.len();
        self.ast.expr_lists.extend(items);
        let range = Range::new(range_start, self.ast.expr_lists.len() - range_start);
        Ok(self.ast.alloc_expr(Expr::List(range), start.merge(end)))
    }

    fn parse_attrset(
        &mut self,
        is_rec: bool,
        is_legacy_let: bool,
        start: Span,
    ) -> Result<ExprId, ParseError> {
        self.expect(TokenKind::LBrace, "'{'")?;
        let bindings = self.parse_bindings(TokenKind::RBrace)?;
        let end = self.expect(TokenKind::RBrace, "'}'")?.span;
        Ok(self.ast.alloc_expr(
            Expr::AttrSet {
                is_rec,
                is_legacy_let,
                bindings,
            },
            start.merge(end),
        ))
    }

    fn parse_bindings(&mut self, terminator: TokenKind) -> Result<Range, ParseError> {
        let mut local_bindings = Vec::new();
        while self.peek().kind != terminator && self.peek().kind != TokenKind::Eof {
            if self.peek().kind == TokenKind::Inherit {
                let start = self.bump().span;
                let from = if self.peek().kind == TokenKind::LParen {
                    self.bump();
                    let expr = self.parse_expr()?;
                    self.expect(TokenKind::RParen, "')'")?;
                    Some(expr)
                } else {
                    None
                };
                let mut attrs = Vec::new();
                while self.peek().kind != TokenKind::Semi && self.peek().kind != TokenKind::Eof {
                    attrs.push(self.parse_attr_segment()?);
                }
                let end = self.expect(TokenKind::Semi, "';'")?.span;
                let attr_start = self.ast.attr_segments.len();
                self.ast.attr_segments.extend(attrs);
                let attrs_range = Range::new(attr_start, self.ast.attr_segments.len() - attr_start);
                local_bindings.push(Binding::Inherit {
                    from,
                    attrs: attrs_range,
                    span: start.merge(end),
                });
            } else {
                let start = self.peek().span;
                let (path, _) = self.parse_attrpath()?;
                self.expect(TokenKind::Assign, "'='")?;
                let value = if self.peek().kind == TokenKind::LazyRhs {
                    let tok = self.bump();
                    self.ast.alloc_expr(Expr::LazySource(tok.span), tok.span)
                } else {
                    self.parse_expr()?
                };
                let end = self.expect(TokenKind::Semi, "';'")?.span;
                local_bindings.push(Binding::Attr {
                    path,
                    value,
                    span: start.merge(end),
                });
            }
        }
        let start = self.ast.bindings.len();
        self.ast.bindings.extend(local_bindings);
        Ok(Range::new(start, self.ast.bindings.len() - start))
    }

    fn parse_attrpath(&mut self) -> Result<(Range, Span), ParseError> {
        let mut segs = Vec::new();
        let first = self.parse_attr_segment()?;
        let mut end_span = first.span();
        segs.push(first);
        while self.peek().kind == TokenKind::Dot {
            self.bump();
            let seg = self.parse_attr_segment()?;
            end_span = seg.span();
            segs.push(seg);
        }
        let start = self.ast.attr_segments.len();
        self.ast.attr_segments.extend(segs);
        Ok((
            Range::new(start, self.ast.attr_segments.len() - start),
            end_span,
        ))
    }

    fn parse_attr_segment(&mut self) -> Result<AttrSegment, ParseError> {
        let tok = self.peek();
        match tok.kind {
            TokenKind::Ident | TokenKind::Or => {
                self.bump();
                Ok(AttrSegment::Ident(tok.span))
            }
            TokenKind::StringStart => {
                let (parts, span) = self.parse_double_quoted_string()?;
                Ok(AttrSegment::String { parts, span })
            }
            TokenKind::InterpStart => {
                let start = self.bump().span;
                let expr = self.parse_expr()?;
                let end = self.expect(TokenKind::InterpEnd, "'}'")?.span;
                Ok(AttrSegment::Dynamic {
                    expr,
                    span: start.merge(end),
                })
            }
            _ => Err(ParseError {
                message: format!(
                    "expected attribute name, found '{}'",
                    tok.span.slice(self.src)
                ),
                span: tok.span,
            }),
        }
    }

    fn parse_double_quoted_string(&mut self) -> Result<(Range, Span), ParseError> {
        let start = self.expect(TokenKind::StringStart, "'\"'")?.span;
        let mut parts = Vec::new();
        loop {
            match self.peek().kind {
                TokenKind::StringEnd => {
                    let end = self.bump().span;
                    let rstart = self.ast.string_parts.len();
                    self.ast.string_parts.extend(parts);
                    return Ok((
                        Range::new(rstart, self.ast.string_parts.len() - rstart),
                        start.merge(end),
                    ));
                }
                TokenKind::StringContent => {
                    let tok = self.bump();
                    let unescaped = unescape_double_quoted(tok.span.slice(self.src));
                    let sid = self.ast.alloc_str(unescaped);
                    parts.push(StringPart::Literal(sid));
                }
                TokenKind::InterpStart => {
                    self.bump();
                    let expr = self.parse_expr()?;
                    self.expect(TokenKind::InterpEnd, "'}'")?;
                    parts.push(StringPart::Interp(expr));
                }
                _ => {
                    let tok = self.peek();
                    return Err(ParseError {
                        message: "unterminated string literal".into(),
                        span: tok.span,
                    });
                }
            }
        }
    }

    fn parse_indented_string(&mut self) -> Result<(Range, Span), ParseError> {
        let start = self.expect(TokenKind::IndStringStart, "\"''\"")?.span;
        enum RawPart<'s> {
            Text(&'s str),
            Interp(ExprId),
        }
        let mut raw_parts: Vec<RawPart<'a>> = Vec::new();
        let end = loop {
            match self.peek().kind {
                TokenKind::IndStringEnd => {
                    break self.bump().span;
                }
                TokenKind::StringContent => {
                    let tok = self.bump();
                    raw_parts.push(RawPart::Text(tok.span.slice(self.src)));
                }
                TokenKind::InterpStart => {
                    self.bump();
                    let expr = self.parse_expr()?;
                    self.expect(TokenKind::InterpEnd, "'}'")?;
                    raw_parts.push(RawPart::Interp(expr));
                }
                _ => {
                    let tok = self.peek();
                    return Err(ParseError {
                        message: "unterminated indented string literal".into(),
                        span: tok.span,
                    });
                }
            }
        };

        // Strip Nix indented-string whitespace and unescape '' sequences.
        let stripped = strip_indented_string(
            raw_parts
                .into_iter()
                .map(|p| match p {
                    RawPart::Text(t) => RawIndPart::Text(t),
                    RawPart::Interp(e) => RawIndPart::Interp(e),
                })
                .collect(),
        );

        let mut parts = Vec::with_capacity(stripped.len());
        for p in stripped {
            match p {
                ProcessedIndPart::Text(s) => {
                    if !s.is_empty() {
                        let sid = self.ast.alloc_str(s);
                        parts.push(StringPart::Literal(sid));
                    }
                }
                ProcessedIndPart::Interp(e) => parts.push(StringPart::Interp(e)),
            }
        }

        let rstart = self.ast.string_parts.len();
        self.ast.string_parts.extend(parts);
        Ok((
            Range::new(rstart, self.ast.string_parts.len() - rstart),
            start.merge(end),
        ))
    }

    fn parse_interpolated_path(&mut self) -> Result<ExprId, ParseError> {
        let first = self.bump();
        let is_home = first.kind == TokenKind::HomePathStart;
        let start = first.span;
        let mut end = start;
        let mut parts = Vec::new();

        let sid = self.ast.alloc_str(first.span.slice(self.src).to_owned());
        parts.push(StringPart::Literal(sid));

        loop {
            match self.peek().kind {
                TokenKind::PathEnd => {
                    self.bump();
                    break;
                }
                TokenKind::PathContent => {
                    let tok = self.bump();
                    end = tok.span;
                    let sid = self.ast.alloc_str(tok.span.slice(self.src).to_owned());
                    parts.push(StringPart::Literal(sid));
                }
                TokenKind::InterpStart => {
                    self.bump();
                    let expr = self.parse_expr()?;
                    end = self.expect(TokenKind::InterpEnd, "'}'")?.span;
                    parts.push(StringPart::Interp(expr));
                }
                _ => break,
            }
        }

        let rstart = self.ast.string_parts.len();
        self.ast.string_parts.extend(parts);
        let range = Range::new(rstart, self.ast.string_parts.len() - rstart);
        Ok(self.ast.alloc_expr(
            Expr::Path {
                parts: range,
                is_home,
            },
            start.merge(end),
        ))
    }
}

fn unescape_double_quoted(raw: &str) -> String {
    if !raw.contains('\\') {
        return raw.to_owned();
    }
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => out.push(other),
                None => {}
            }
        } else {
            out.push(c);
        }
    }
    out
}

enum RawIndPart<'a> {
    Text(&'a str),
    Interp(ExprId),
}

enum ProcessedIndPart {
    Text(String),
    Interp(ExprId),
}

/// Exact Nix indented-string (`''...''`) indentation stripping & unescaping.
fn strip_indented_string(mut parts: Vec<RawIndPart<'_>>) -> Vec<ProcessedIndPart> {
    if parts.is_empty() {
        return Vec::new();
    }

    // Step 1: If the first part starts with spaces/tabs followed by '\n', drop that first line.
    if let RawIndPart::Text(first) = &mut parts[0] {
        let bytes = first.as_bytes();
        let mut i = 0;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        if bytes.get(i) == Some(&b'\n') {
            *first = &first[i + 1..];
        } else if bytes.get(i) == Some(&b'\r') && bytes.get(i + 1) == Some(&b'\n') {
            *first = &first[i + 2..];
        }
    }

    // Step 2: Compute minimum leading-space indentation across all non-empty lines.
    // A line is "at start of line" at the beginning of the string and immediately after '\n'.
    // Note: an interpolation counts as non-space content on the current line!
    let mut min_indent: usize = usize::MAX;
    let mut at_line_start = true;
    let mut cur_spaces: usize = 0;

    for part in &parts {
        match part {
            RawIndPart::Text(text) => {
                for b in text.bytes() {
                    if b == b'\n' {
                        // Line ended with only spaces (if at_line_start): ignore it for min_indent.
                        at_line_start = true;
                        cur_spaces = 0;
                    } else if at_line_start {
                        if b == b' ' {
                            cur_spaces += 1;
                        } else {
                            // First non-space character on this line.
                            min_indent = min_indent.min(cur_spaces);
                            at_line_start = false;
                        }
                    }
                }
            }
            RawIndPart::Interp(_) => {
                if at_line_start {
                    min_indent = min_indent.min(cur_spaces);
                    at_line_start = false;
                }
            }
        }
    }
    if min_indent == usize::MAX {
        min_indent = 0;
    }

    // Step 3: Strip `min_indent` leading spaces at the start of every line,
    // and strip trailing whitespace on the very last line if it contains only spaces.
    let mut stripped_parts: Vec<ProcessedIndPart> = Vec::with_capacity(parts.len());
    let mut at_line_start = true;
    let mut spaces_to_drop = min_indent;

    for part in parts {
        match part {
            RawIndPart::Text(text) => {
                let mut buf = String::with_capacity(text.len());
                for ch in text.chars() {
                    if ch == '\n' {
                        buf.push('\n');
                        at_line_start = true;
                        spaces_to_drop = min_indent;
                    } else if at_line_start && spaces_to_drop > 0 && ch == ' ' {
                        spaces_to_drop -= 1;
                    } else {
                        at_line_start = false;
                        buf.push(ch);
                    }
                }
                stripped_parts.push(ProcessedIndPart::Text(buf));
            }
            RawIndPart::Interp(e) => {
                at_line_start = false;
                stripped_parts.push(ProcessedIndPart::Interp(e));
            }
        }
    }

    // Strip trailing spaces after the last '\n' if the last part ends with only spaces
    // (e.g. closing `  ''` on its own line).
    let parts_len = stripped_parts.len();
    if let Some(ProcessedIndPart::Text(last)) = stripped_parts.last_mut() {
        let trim_start = last.rfind('\n').map(|idx| idx + 1).unwrap_or(0);
        if last[trim_start..].bytes().all(|b| b == b' ') {
            // Only strip if either there was a '\n' in this part OR this is the only/first part
            if trim_start > 0 || parts_len == 1 {
                last.truncate(trim_start);
            }
        }
    }

    // Step 4: Unescape `'''`, `''$`, `''\<c>`.
    for part in &mut stripped_parts {
        if let ProcessedIndPart::Text(s) = part {
            *s = unescape_indented(s);
        }
    }

    stripped_parts
}

fn unescape_indented(raw: &str) -> String {
    if !raw.contains("''") {
        return raw.to_owned();
    }
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\'' && bytes.get(i + 1) == Some(&b'\'') {
            match bytes.get(i + 2) {
                Some(b'\'') => {
                    out.push_str("''");
                    i += 3;
                }
                Some(b'$') => {
                    out.push('$');
                    i += 3;
                }
                Some(b'\\') => {
                    i += 3;
                    if let Some(ch) = raw[i..].chars().next() {
                        match ch {
                            'n' => out.push('\n'),
                            'r' => out.push('\r'),
                            't' => out.push('\t'),
                            other => out.push(other),
                        }
                        i += ch.len_utf8();
                    }
                }
                _ => {
                    out.push('\'');
                    i += 1;
                }
            }
        } else {
            let ch = raw[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_arithmetic_and_precedence() {
        let ast = parse("1 + 2 * 3").unwrap();
        match ast.expr(ast.root) {
            Expr::Binary {
                op: BinaryOp::Add,
                lhs,
                rhs,
            } => {
                assert_eq!(ast.expr(lhs), Expr::Int(1));
                assert!(matches!(
                    ast.expr(rhs),
                    Expr::Binary {
                        op: BinaryOp::Mul,
                        ..
                    }
                ));
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn parse_lambda_patterns_and_attrsets() {
        let ast = parse("{ a, b ? { x = 1; }, ... } @ args: args.a + b.x").unwrap();
        assert!(matches!(
            ast.expr(ast.root),
            Expr::Lambda {
                param: Param::Pattern {
                    bind: Some(_),
                    ellipsis: true,
                    ..
                },
                ..
            }
        ));

        let ast2 = parse("{ a = 1; b.c = 2; inherit a; inherit (x) y z; }").unwrap();
        assert!(matches!(
            ast2.expr(ast2.root),
            Expr::AttrSet { is_rec: false, .. }
        ));
    }

    #[test]
    fn parse_indented_string_stripping() {
        let src = "''\n  a\n    b\n  ''";
        let ast = parse(src).unwrap();
        match ast.expr(ast.root) {
            Expr::String(r) => {
                let parts = ast.string_parts(r);
                assert_eq!(parts.len(), 1);
                let StringPart::Literal(sid) = parts[0] else {
                    panic!("expected literal");
                };
                assert_eq!(ast.str(sid), "a\n  b\n");
            }
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn parse_nested_interpolation_and_paths() {
        let src = r#""outer ${"inner ${1 + 2}"} end""#;
        assert!(parse(src).is_ok());

        let path_src = "./foo/${bar}/baz.nix";
        let ast = parse(path_src).unwrap();
        assert!(matches!(
            ast.expr(ast.root),
            Expr::Path { is_home: false, .. }
        ));
    }

    #[test]
    fn parse_select_or_and_has_attr() {
        assert!(parse("a.b.c or d.e or 42").is_ok());
        assert!(parse("x ? a.\"b\".${c}").is_ok());
        assert!(parse("let x = 1; in x").is_ok());
        assert!(parse("let { body = x; x = 1; }").is_ok());
        assert!(parse("with pkgs; [ a b.c ]").is_ok());
    }

    #[test]
    fn parse_lazy_and_slice_exact_spans() {
        let src = r#"
{ lib, pkgs }:
let
  helper = { a = 1; };
in
self: with self; {
  inherit lib;
  inherit (pkgs) hello;
  simple = 1 + 2;
  "quoted-key" = let x = "a;b \"${ { c = 3; }.c }\""; y = ''
    indented; ''$ ''\n ''' ${ { d = 4; }.d }
  ''; in x + y;
  with_expr = with pkgs; assert true; let z = 1; in with lib; z;
  nested.sub = ./path/with/in/let/file.nix;
  legacy = let { body = 1; };
  uri_val = https://example.com/with/let/in?a=1&b=2;
  built_in_id = built-in + 1;
  # comment with ; and {
  /* block comment with ; and } */
  call = callPackage ({ mkDerivation, base }: mkDerivation { pname = "x"; }) {};
}
"#;
        let eager = parse(src).unwrap();
        let lazy = parse_lazy(src).unwrap();

        // Walk down to the AttrSet in both ASTs and compare every binding!
        fn unwrap_to_attrset(ast: &Ast) -> Range {
            let mut cur = ast.root;
            loop {
                match ast.expr(cur) {
                    Expr::Lambda { body, .. }
                    | Expr::LetIn { body, .. }
                    | Expr::With { body, .. } => cur = body,
                    Expr::AttrSet { bindings, .. } => return bindings,
                    other => panic!("unexpected root node: {other:?}"),
                }
            }
        }

        let eager_bs = eager.bindings(unwrap_to_attrset(&eager));
        let lazy_bs = lazy.bindings(unwrap_to_attrset(&lazy));
        assert_eq!(eager_bs.len(), lazy_bs.len());

        let mut lazy_count = 0usize;
        for (eb, lb) in eager_bs.iter().zip(lazy_bs.iter()) {
            match (eb, lb) {
                (Binding::Inherit { span: es, .. }, Binding::Inherit { span: ls, .. }) => {
                    assert_eq!(es, ls)
                }
                (
                    Binding::Attr {
                        value: ev,
                        span: es,
                        ..
                    },
                    Binding::Attr {
                        value: lv,
                        span: ls,
                        ..
                    },
                ) => {
                    assert_eq!(es, ls);
                    let Expr::LazySource(raw_span) = lazy.expr(*lv) else {
                        panic!("expected LazySource, got {:?}", lazy.expr(*lv));
                    };
                    lazy_count += 1;
                    let sub = parse_slice(src, raw_span).unwrap();
                    assert_eq!(sub.span(sub.root), eager.span(*ev));
                }
                other => panic!("binding mismatch: {other:?}"),
            }
        }
        assert_eq!(lazy_count, 8);
    }

    #[test]
    fn parse_lazy_edge_cases() {
        let src = r#"
self: {
  a = with let x = { y = 1; }; in x; y;
  b = "foo $${not_interp} $$${ { z = 2; }.z }";
  c = ''
    $${not_interp}
    $$${ { w = 3; }.w }
  '';
  d = rec { x = 1; y = x + 1; };
  e = a // { b = 2; };
  f = a/b/*comment*/;
}
"#;
        let eager = parse(src).unwrap();
        let lazy = parse_lazy(src).unwrap();
        let Expr::Lambda { body: eb, .. } = eager.expr(eager.root) else {
            panic!();
        };
        let Expr::Lambda { body: lb, .. } = lazy.expr(lazy.root) else {
            panic!();
        };
        let Expr::AttrSet { bindings: er, .. } = eager.expr(eb) else {
            panic!();
        };
        let Expr::AttrSet { bindings: lr, .. } = lazy.expr(lb) else {
            panic!();
        };
        let ebs = eager.bindings(er);
        let lbs = lazy.bindings(lr);
        assert_eq!(ebs.len(), 6);
        assert_eq!(lbs.len(), 6);
        for (eb, lb) in ebs.iter().zip(lbs.iter()) {
            let (Binding::Attr { value: ev, .. }, Binding::Attr { value: lv, .. }) = (eb, lb)
            else {
                panic!();
            };
            let Expr::LazySource(sp) = lazy.expr(*lv) else {
                panic!("expected LazySource");
            };
            let sub = parse_slice(src, sp).unwrap();
            assert_eq!(sub.span(sub.root), eager.span(*ev));
        }
    }
}
