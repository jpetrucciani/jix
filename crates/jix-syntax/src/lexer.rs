use thiserror::Error;

use crate::span::Span;
use crate::token::{Token, TokenKind};

#[derive(Clone, Debug, Error, PartialEq, Eq)]
#[error("{message}")]
pub struct LexError {
    pub message: String,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LexMode {
    Normal,
    Interpolation { brace_depth: u32 },
    DoubleQuoted,
    IndentedString,
    Path,
}

pub fn tokenize(src: &str) -> Result<Vec<Token>, LexError> {
    let mut lexer = Lexer::new(src);
    lexer.lex_all()
}

/// Lex ONLY byte range `[start..end)` of `src`, preserving exact original byte offsets in every `Span`.
pub fn tokenize_range(src: &str, start: usize, end: usize) -> Result<Vec<Token>, LexError> {
    let bounded = &src[..end];
    let mut lexer = Lexer {
        src: bounded,
        bytes: bounded.as_bytes(),
        pos: start,
        modes: vec![LexMode::Normal],
    };
    lexer.lex_range_all(start)
}

/// Fast-path lexer for giant attrset files (e.g. `hackage-packages.nix`, `all-packages.nix`,
/// `python-packages.nix`, `maintainer-list.nix`): skips balanced RHS expressions of top-level
/// non-`rec` attrset bindings at raw byte-scan speed, emitting a single `TokenKind::LazyRhs`
/// token per binding.
///
/// Returns `Ok(None)` if the file encounters any unexpected/unbalanced construct so the caller
/// can transparently fall back to full `tokenize(src)`.
pub fn tokenize_lazy(src: &str) -> Result<Option<Vec<Token>>, LexError> {
    let mut lexer = Lexer::new(src);
    lexer.lex_all_lazy()
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    modes: Vec<LexMode>,
}

impl<'a> Lexer<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            modes: vec![LexMode::Normal],
        }
    }

    fn lex_all(&mut self) -> Result<Vec<Token>, LexError> {
        self.lex_range_all(0)
    }

    fn lex_range_all(&mut self, start: usize) -> Result<Vec<Token>, LexError> {
        if let Some(rel) = self.bytes[start..].iter().position(|&b| b == 0) {
            let pos = start + rel;
            return Err(LexError {
                message: "unexpected NUL byte in Nix source".into(),
                span: self.span(pos, pos + 1),
            });
        }
        let mut tokens = Vec::with_capacity((self.bytes.len() - start) / 4 + 8);
        loop {
            let mode = *self.modes.last().unwrap_or(&LexMode::Normal);
            let tok = match mode {
                LexMode::Normal | LexMode::Interpolation { .. } => self.next_normal()?,
                LexMode::DoubleQuoted => self.next_double_quoted()?,
                LexMode::IndentedString => self.next_indented_string()?,
                LexMode::Path => self.next_path_part()?,
            };
            let is_eof = tok.kind == TokenKind::Eof;
            tokens.push(tok);
            if is_eof {
                break;
            }
        }
        Ok(tokens)
    }

    fn lex_all_lazy(&mut self) -> Result<Option<Vec<Token>>, LexError> {
        if let Some(pos) = self.bytes.iter().position(|&b| b == 0) {
            return Err(LexError {
                message: "unexpected NUL byte in Nix source".into(),
                span: self.span(pos, pos + 1),
            });
        }
        let mut tokens = Vec::with_capacity((self.bytes.len() / 32).clamp(64, 131_072));
        let mut paren_depth = 0u32;
        let mut bracket_depth = 0u32;
        let mut brace_depth = 0u32;
        let mut let_depth = 0u32;
        let mut in_lazy_attrset = false;
        let mut in_lazy_inherit = false;
        let mut lazy_inherit_parens = 0u32;
        let mut prev_kind: Option<TokenKind> = None;

        loop {
            let mode = *self.modes.last().unwrap_or(&LexMode::Normal);
            let tok = match mode {
                LexMode::Normal | LexMode::Interpolation { .. } => self.next_normal()?,
                LexMode::DoubleQuoted => self.next_double_quoted()?,
                LexMode::IndentedString => self.next_indented_string()?,
                LexMode::Path => self.next_path_part()?,
            };
            let kind = tok.kind;
            tokens.push(tok);
            if kind == TokenKind::Eof {
                if in_lazy_attrset {
                    return Ok(None);
                }
                break;
            }

            if self.modes.len() == 1 {
                if in_lazy_attrset {
                    if in_lazy_inherit {
                        match kind {
                            TokenKind::LParen => lazy_inherit_parens += 1,
                            TokenKind::RParen => {
                                lazy_inherit_parens = lazy_inherit_parens.saturating_sub(1);
                            }
                            TokenKind::Semi if lazy_inherit_parens == 0 => {
                                in_lazy_inherit = false;
                            }
                            _ => {}
                        }
                    } else {
                        match kind {
                            TokenKind::Inherit => {
                                in_lazy_inherit = true;
                                lazy_inherit_parens = 0;
                            }
                            TokenKind::RBrace => {
                                in_lazy_attrset = false;
                                brace_depth = 0;
                            }
                            TokenKind::Assign => {
                                self.skip_ws_and_comments()?;
                                let rhs_start = self.pos;
                                let Some(semi_pos) = self.skip_lazy_rhs() else {
                                    return Ok(None);
                                };
                                if semi_pos <= rhs_start {
                                    return Ok(None);
                                }
                                tokens.push(Token {
                                    kind: TokenKind::LazyRhs,
                                    span: self.span(rhs_start, semi_pos),
                                });
                                self.pos = semi_pos + 1;
                                tokens.push(Token {
                                    kind: TokenKind::Semi,
                                    span: self.span(semi_pos, semi_pos + 1),
                                });
                                prev_kind = Some(TokenKind::Semi);
                                continue;
                            }
                            _ => {}
                        }
                    }
                } else {
                    match kind {
                        TokenKind::LParen => paren_depth += 1,
                        TokenKind::RParen => paren_depth = paren_depth.saturating_sub(1),
                        TokenKind::LBracket => bracket_depth += 1,
                        TokenKind::RBracket => bracket_depth = bracket_depth.saturating_sub(1),
                        TokenKind::Let => {
                            if !self.next_non_ws_byte_is(self.pos, b'{') {
                                let_depth += 1;
                            }
                        }
                        TokenKind::In => let_depth = let_depth.saturating_sub(1),
                        TokenKind::LBrace => {
                            if brace_depth == 0
                                && paren_depth == 0
                                && bracket_depth == 0
                                && let_depth == 0
                                && !matches!(
                                    prev_kind,
                                    Some(TokenKind::Rec | TokenKind::Let | TokenKind::At)
                                )
                                && self.looks_like_attrset_body()
                            {
                                in_lazy_attrset = true;
                                brace_depth = 1;
                            } else {
                                brace_depth += 1;
                            }
                        }
                        TokenKind::RBrace => brace_depth = brace_depth.saturating_sub(1),
                        _ => {}
                    }
                }
                prev_kind = Some(kind);
            }
        }
        Ok(Some(tokens))
    }

    fn skip_ws_and_comments_from(&self, mut p: usize) -> Option<usize> {
        let bytes = self.bytes;
        let len = bytes.len();
        loop {
            while p < len && matches!(bytes[p], b' ' | b'\t' | b'\r' | b'\n') {
                p += 1;
            }
            if p >= len {
                return Some(p);
            }
            if bytes[p] == b'#' {
                while p < len {
                    let b = bytes[p];
                    p += 1;
                    if matches!(b, b'\n' | b'\r') {
                        break;
                    }
                }
            } else if bytes[p] == b'/' && bytes.get(p + 1) == Some(&b'*') {
                p += 2;
                let mut closed = false;
                while p + 1 < len {
                    if bytes[p] == b'*' && bytes[p + 1] == b'/' {
                        p += 2;
                        closed = true;
                        break;
                    }
                    p += 1;
                }
                if !closed {
                    return None;
                }
            } else {
                return Some(p);
            }
        }
    }

    fn next_non_ws_byte_is(&self, start: usize, expected: u8) -> bool {
        self.skip_ws_and_comments_from(start)
            .and_then(|p| self.bytes.get(p).copied())
            == Some(expected)
    }

    /// Returns `true` iff the `{` just consumed begins an attrset body (NOT an empty set or
    /// pattern lambda `{ a, b ? c, ... }:`).
    fn looks_like_attrset_body(&self) -> bool {
        let Some(p) = self.skip_ws_and_comments_from(self.pos) else {
            return false;
        };
        let bytes = self.bytes;
        let Some(&b) = bytes.get(p) else {
            return false;
        };
        if b == b'"' {
            return true;
        }
        if b == b'$' && bytes.get(p + 1) == Some(&b'{') {
            return true;
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            let mut end = p + 1;
            while end < bytes.len()
                && (bytes[end].is_ascii_alphanumeric() || matches!(bytes[end], b'_' | b'\'' | b'-'))
            {
                end += 1;
            }
            if &bytes[p..end] == b"inherit" {
                return true;
            }
            let Some(p2) = self.skip_ws_and_comments_from(end) else {
                return false;
            };
            return matches!(bytes.get(p2), Some(b'=' | b'.'));
        }
        false
    }

    /// Byte-level balanced Nix expression scanner: starting at the first byte of an attrset
    /// binding's RHS (`key = <RHS>;`), advances `self.pos` to the matching terminating `;`
    /// and returns its byte offset. Returns `None` on any unbalanced or malformed syntax.
    fn skip_lazy_rhs(&mut self) -> Option<usize> {
        #[derive(Clone, Copy)]
        enum SkipMode {
            Code { brace_depth: u32 },
            DoubleQuoted,
            IndentedString,
        }

        let bytes = self.bytes;
        let len = bytes.len();
        let mut pos = self.pos;
        let mut modes: Vec<SkipMode> = Vec::with_capacity(8);
        modes.push(SkipMode::Code { brace_depth: 0 });
        let mut paren_depth = 0u32;
        let mut bracket_depth = 0u32;
        let mut let_depth = 0u32;
        let mut pending_semi = 0u32;

        while pos < len {
            let is_outer = modes.len() == 1;
            match *modes.last().unwrap() {
                SkipMode::DoubleQuoted => {
                    let b = bytes[pos];
                    if b == b'"' {
                        pos += 1;
                        modes.pop();
                    } else if b == b'\\' {
                        pos += 1;
                        if pos >= len {
                            return None;
                        }
                        let ch = self.src[pos..].chars().next()?;
                        pos += ch.len_utf8();
                    } else if b == b'$' {
                        if bytes.get(pos + 1) == Some(&b'{') {
                            pos += 2;
                            modes.push(SkipMode::Code { brace_depth: 0 });
                        } else if bytes.get(pos + 1) == Some(&b'$') {
                            pos += 2;
                        } else {
                            pos += 1;
                        }
                    } else {
                        pos += 1;
                    }
                }
                SkipMode::IndentedString => {
                    let b = bytes[pos];
                    if b == b'$' {
                        if bytes.get(pos + 1) == Some(&b'{') {
                            pos += 2;
                            modes.push(SkipMode::Code { brace_depth: 0 });
                        } else if bytes.get(pos + 1) == Some(&b'$') {
                            pos += 2;
                        } else {
                            pos += 1;
                        }
                    } else if b == b'\'' && bytes.get(pos + 1) == Some(&b'\'') {
                        match bytes.get(pos + 2) {
                            Some(b'\'' | b'$') => pos += 3,
                            Some(b'\\') => {
                                pos += 3;
                                if pos >= len {
                                    return None;
                                }
                                let ch = self.src[pos..].chars().next()?;
                                pos += ch.len_utf8();
                            }
                            _ => {
                                pos += 2;
                                modes.pop();
                            }
                        }
                    } else {
                        pos += 1;
                    }
                }
                SkipMode::Code { brace_depth } => {
                    let b = bytes[pos];
                    match b {
                        b' ' | b'\t' | b'\r' | b'\n' => pos += 1,
                        b'#' => {
                            pos += 1;
                            while pos < len && !matches!(bytes[pos], b'\n' | b'\r') {
                                pos += 1;
                            }
                        }
                        b'/' => {
                            if bytes.get(pos + 1) == Some(&b'*') {
                                pos += 2;
                                let mut closed = false;
                                while pos + 1 < len {
                                    if bytes[pos] == b'*' && bytes[pos + 1] == b'/' {
                                        pos += 2;
                                        closed = true;
                                        break;
                                    }
                                    pos += 1;
                                }
                                if !closed {
                                    return None;
                                }
                            } else if bytes.get(pos + 1) == Some(&b'/') {
                                pos += 2;
                            } else {
                                pos += 1;
                                while pos < len
                                    && (is_path_char(bytes[pos])
                                        || (bytes[pos] == b'/'
                                            && bytes.get(pos + 1) != Some(&b'*')))
                                {
                                    pos += 1;
                                }
                            }
                        }
                        b'"' => {
                            pos += 1;
                            modes.push(SkipMode::DoubleQuoted);
                        }
                        b'\'' if bytes.get(pos + 1) == Some(&b'\'') => {
                            pos += 2;
                            modes.push(SkipMode::IndentedString);
                        }
                        b'{' => {
                            pos += 1;
                            if let Some(SkipMode::Code { brace_depth: bd }) = modes.last_mut() {
                                *bd += 1;
                            }
                        }
                        b'}' => {
                            pos += 1;
                            if brace_depth == 0 {
                                if is_outer {
                                    return None;
                                }
                                modes.pop();
                            } else if let Some(SkipMode::Code { brace_depth: bd }) =
                                modes.last_mut()
                            {
                                *bd -= 1;
                            }
                        }
                        b'(' => {
                            pos += 1;
                            if is_outer {
                                paren_depth += 1;
                            }
                        }
                        b')' => {
                            pos += 1;
                            if is_outer {
                                if paren_depth == 0 {
                                    return None;
                                }
                                paren_depth -= 1;
                            }
                        }
                        b'[' => {
                            pos += 1;
                            if is_outer {
                                bracket_depth += 1;
                            }
                        }
                        b']' => {
                            pos += 1;
                            if is_outer {
                                if bracket_depth == 0 {
                                    return None;
                                }
                                bracket_depth -= 1;
                            }
                        }
                        b';' => {
                            if is_outer
                                && brace_depth == 0
                                && paren_depth == 0
                                && bracket_depth == 0
                                && let_depth == 0
                            {
                                if pending_semi > 0 {
                                    pending_semi -= 1;
                                    pos += 1;
                                } else {
                                    self.pos = pos;
                                    return Some(pos);
                                }
                            } else {
                                pos += 1;
                            }
                        }
                        b'<' if bytes.get(pos + 1).is_some_and(|&c| is_path_char(c)) => {
                            let mut j = pos + 1;
                            while j < len && (is_path_char(bytes[j]) || bytes[j] == b'/') {
                                j += 1;
                            }
                            if bytes.get(j) == Some(&b'>') {
                                pos = j + 1;
                            } else {
                                pos += 1;
                            }
                        }
                        _ if b.is_ascii_alphabetic() || b == b'_' => {
                            let wstart = pos;
                            pos += 1;
                            while pos < len
                                && (bytes[pos].is_ascii_alphanumeric()
                                    || matches!(bytes[pos], b'_' | b'\'' | b'-'))
                            {
                                pos += 1;
                            }
                            // Relative path like `foo/with/bar`
                            if bytes.get(pos) == Some(&b'/')
                                && !matches!(bytes.get(pos + 1), Some(b'/' | b'*'))
                                && (bytes.get(pos + 1).is_some_and(|&c| is_path_char(c))
                                    || (bytes.get(pos + 1) == Some(&b'$')
                                        && bytes.get(pos + 2) == Some(&b'{')))
                            {
                                pos += 1;
                                while pos < len
                                    && (is_path_char(bytes[pos])
                                        || (bytes[pos] == b'/'
                                            && bytes.get(pos + 1) != Some(&b'*')))
                                {
                                    pos += 1;
                                }
                            } else if bytes.get(pos) == Some(&b':')
                                && bytes.get(pos + 1).is_some_and(|&c| is_uri_char(c))
                                && bytes[wstart..pos].iter().all(|&c| {
                                    c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.')
                                })
                            {
                                // Legacy URI literal
                                pos += 1;
                                while pos < len && is_uri_char(bytes[pos]) {
                                    pos += 1;
                                }
                            } else if is_outer
                                && brace_depth == 0
                                && paren_depth == 0
                                && bracket_depth == 0
                            {
                                let prev = wstart.checked_sub(1).map(|i| bytes[i]);
                                if !matches!(prev, Some(b'}' | b'.' | b'/')) {
                                    match &bytes[wstart..pos] {
                                        b"let" => {
                                            if !self.next_non_ws_byte_is(pos, b'{') {
                                                let_depth += 1;
                                            }
                                        }
                                        b"in" => {
                                            if let_depth == 0 {
                                                return None;
                                            }
                                            let_depth -= 1;
                                        }
                                        b"with" | b"assert" if let_depth == 0 => {
                                            pending_semi += 1;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        _ => pos += 1,
                    }
                }
            }
        }
        None
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn peek_at(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    #[inline]
    fn span(&self, start: usize, end: usize) -> Span {
        Span::new(start as u32, end as u32)
    }

    fn skip_ws_and_comments(&mut self) -> Result<(), LexError> {
        loop {
            while let Some(b) = self.peek() {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            match (self.peek(), self.peek_at(1)) {
                (Some(b'#'), _) => {
                    while let Some(b) = self.peek() {
                        self.pos += 1;
                        if matches!(b, b'\n' | b'\r') {
                            break;
                        }
                    }
                }
                (Some(b'/'), Some(b'*')) => {
                    let start = self.pos;
                    self.pos += 2;
                    let mut closed = false;
                    while self.pos + 1 < self.bytes.len() {
                        if self.bytes[self.pos] == b'*' && self.bytes[self.pos + 1] == b'/' {
                            self.pos += 2;
                            closed = true;
                            break;
                        }
                        self.pos += 1;
                    }
                    if !closed {
                        return Err(LexError {
                            message: "unterminated block comment".into(),
                            span: self.span(start, self.bytes.len()),
                        });
                    }
                }
                _ => break,
            }
        }
        Ok(())
    }

    fn next_normal(&mut self) -> Result<Token, LexError> {
        self.skip_ws_and_comments()?;
        let start = self.pos;
        let Some(b) = self.peek() else {
            return Ok(Token {
                kind: TokenKind::Eof,
                span: self.span(start, start),
            });
        };

        // Home path: ~/...
        if b == b'~'
            && self.peek_at(1) == Some(b'/')
            && let Some(tok) = self.try_lex_path(true)
        {
            return Ok(tok);
        }

        // Check for path literal before identifiers/numbers/dots/slashes.
        // A path has `[path_char]* / ([path_char]+ | ${)`.
        // Must not treat `//` or `/*` as a path.
        if is_path_start_byte(b)
            && let Some(tok) = self.try_lex_path(false)
        {
            return Ok(tok);
        }

        // Search path: <nixpkgs> or <nixpkgs/lib>
        if b == b'<'
            && let Some(tok) = self.try_lex_search_path()
        {
            return Ok(tok);
        }

        // Double-quoted string
        if b == b'"' {
            self.pos += 1;
            self.modes.push(LexMode::DoubleQuoted);
            return Ok(Token {
                kind: TokenKind::StringStart,
                span: self.span(start, self.pos),
            });
        }

        // Indented string ''...''
        if b == b'\'' && self.peek_at(1) == Some(b'\'') {
            self.pos += 2;
            self.modes.push(LexMode::IndentedString);
            return Ok(Token {
                kind: TokenKind::IndStringStart,
                span: self.span(start, self.pos),
            });
        }

        // Numbers (int or float: [0-9]+ or .[0-9]+)
        if b.is_ascii_digit() || (b == b'.' && self.peek_at(1).is_some_and(|c| c.is_ascii_digit()))
        {
            return Ok(self.lex_number());
        }

        // Identifiers, keywords, and URIs
        if b.is_ascii_alphabetic() || b == b'_' {
            // Check URI first: [a-zA-Z][a-zA-Z0-9+.-]*:[a-zA-Z0-9%/?:@&=+$,_.!~*'-]+
            if b.is_ascii_alphabetic()
                && let Some(tok) = self.try_lex_uri()
            {
                return Ok(tok);
            }
            return Ok(self.lex_ident_or_keyword());
        }

        // Braces (handle interpolation closing)
        if b == b'{' {
            self.pos += 1;
            if let Some(LexMode::Interpolation { brace_depth }) = self.modes.last_mut() {
                *brace_depth += 1;
            }
            return Ok(Token {
                kind: TokenKind::LBrace,
                span: self.span(start, self.pos),
            });
        }
        if b == b'}' {
            self.pos += 1;
            if let Some(LexMode::Interpolation { brace_depth }) = self.modes.last_mut() {
                if *brace_depth == 0 {
                    self.modes.pop();
                    return Ok(Token {
                        kind: TokenKind::InterpEnd,
                        span: self.span(start, self.pos),
                    });
                } else {
                    *brace_depth -= 1;
                }
            }
            return Ok(Token {
                kind: TokenKind::RBrace,
                span: self.span(start, self.pos),
            });
        }

        // Multi-char and single-char operators/punctuation
        let next = self.peek_at(1);
        let (kind, len) = match (b, next) {
            (b'.', Some(b'.')) if self.peek_at(2) == Some(b'.') => (TokenKind::Ellipsis, 3),
            (b'+', Some(b'+')) => (TokenKind::Concat, 2),
            (b'/', Some(b'/')) => (TokenKind::Update, 2),
            (b'=', Some(b'=')) => (TokenKind::Eq, 2),
            (b'!', Some(b'=')) => (TokenKind::Neq, 2),
            (b'<', Some(b'=')) => (TokenKind::Le, 2),
            (b'>', Some(b'=')) => (TokenKind::Ge, 2),
            (b'&', Some(b'&')) => (TokenKind::And, 2),
            (b'|', Some(b'|')) => (TokenKind::OrOp, 2),
            (b'-', Some(b'>')) => (TokenKind::Impl, 2),
            (b'$', Some(b'{')) => {
                self.pos += 2;
                self.modes.push(LexMode::Interpolation { brace_depth: 0 });
                return Ok(Token {
                    kind: TokenKind::InterpStart,
                    span: self.span(start, self.pos),
                });
            }
            (b'(', _) => (TokenKind::LParen, 1),
            (b')', _) => (TokenKind::RParen, 1),
            (b'[', _) => (TokenKind::LBracket, 1),
            (b']', _) => (TokenKind::RBracket, 1),
            (b'.', _) => (TokenKind::Dot, 1),
            (b',', _) => (TokenKind::Comma, 1),
            (b';', _) => (TokenKind::Semi, 1),
            (b':', _) => (TokenKind::Colon, 1),
            (b'@', _) => (TokenKind::At, 1),
            (b'?', _) => (TokenKind::Question, 1),
            (b'=', _) => (TokenKind::Assign, 1),
            (b'+', _) => (TokenKind::Plus, 1),
            (b'-', _) => (TokenKind::Minus, 1),
            (b'*', _) => (TokenKind::Star, 1),
            (b'/', _) => (TokenKind::Slash, 1),
            (b'!', _) => (TokenKind::Bang, 1),
            (b'<', _) => (TokenKind::Lt, 1),
            (b'>', _) => (TokenKind::Gt, 1),
            _ => {
                let ch = self.src[self.pos..].chars().next().unwrap_or('?');
                return Err(LexError {
                    message: format!("unexpected character '{ch}'"),
                    span: self.span(start, start + ch.len_utf8()),
                });
            }
        };

        self.pos += len;
        Ok(Token {
            kind,
            span: self.span(start, self.pos),
        })
    }

    fn try_lex_path(&mut self, is_home: bool) -> Option<Token> {
        let start = self.pos;
        let mut i = start;

        if is_home {
            // Starts with `~/`
            i += 1; // skip '~'
        } else {
            // Advance through initial path segment characters before first '/'
            while i < self.bytes.len() && is_path_char(self.bytes[i]) {
                i += 1;
            }
        }

        // Must immediately see a single '/' (not '//' and not '/*')
        if i >= self.bytes.len() || self.bytes[i] != b'/' {
            return None;
        }
        if self.bytes.get(i + 1) == Some(&b'/') || self.bytes.get(i + 1) == Some(&b'*') {
            return None;
        }

        // Verify at least one path char or `${` follows the '/'
        let after_slash = i + 1;
        let has_path_after = self
            .bytes
            .get(after_slash)
            .is_some_and(|&c| is_path_char(c));
        let has_interp_after = self.bytes.get(after_slash) == Some(&b'$')
            && self.bytes.get(after_slash + 1) == Some(&b'{');
        if !has_path_after && !has_interp_after {
            return None;
        }

        // Now consume all contiguous path characters and single/multiple slashes followed by path chars or `${`
        i = after_slash;
        loop {
            while i < self.bytes.len() && is_path_char(self.bytes[i]) {
                i += 1;
            }
            // Check if followed by `${` -> interpolated path!
            if self.bytes.get(i) == Some(&b'$') && self.bytes.get(i + 1) == Some(&b'{') {
                self.pos = i;
                self.modes.push(LexMode::Path);
                return Some(Token {
                    kind: if is_home {
                        TokenKind::HomePathStart
                    } else {
                        TokenKind::PathStart
                    },
                    span: self.span(start, i),
                });
            }
            // Check if followed by '/' + (path char | '/' | `${`)
            if self.bytes.get(i) == Some(&b'/') {
                // Skip one or more slashes if followed by path char or `${`
                let mut j = i;
                while j < self.bytes.len() && self.bytes[j] == b'/' {
                    j += 1;
                }
                let next_is_path = self.bytes.get(j).is_some_and(|&c| is_path_char(c));
                let next_is_interp =
                    self.bytes.get(j) == Some(&b'$') && self.bytes.get(j + 1) == Some(&b'{');
                if next_is_path || next_is_interp {
                    i = j;
                    continue;
                }
            }
            break;
        }

        self.pos = i;
        Some(Token {
            kind: if is_home {
                TokenKind::HomePath
            } else {
                TokenKind::Path
            },
            span: self.span(start, i),
        })
    }

    fn next_path_part(&mut self) -> Result<Token, LexError> {
        let start = self.pos;
        if self.peek() == Some(b'$') && self.peek_at(1) == Some(b'{') {
            self.pos += 2;
            self.modes.push(LexMode::Interpolation { brace_depth: 0 });
            return Ok(Token {
                kind: TokenKind::InterpStart,
                span: self.span(start, self.pos),
            });
        }

        // Consume path chars and slashes that are followed by path chars or `${`
        let mut i = start;
        loop {
            while i < self.bytes.len() && is_path_char(self.bytes[i]) {
                i += 1;
            }
            if self.bytes.get(i) == Some(&b'/') {
                let mut j = i;
                while j < self.bytes.len() && self.bytes[j] == b'/' {
                    j += 1;
                }
                let next_is_path = self.bytes.get(j).is_some_and(|&c| is_path_char(c));
                let next_is_interp =
                    self.bytes.get(j) == Some(&b'$') && self.bytes.get(j + 1) == Some(&b'{');
                if next_is_path || next_is_interp {
                    i = j;
                    continue;
                }
            }
            break;
        }

        if i > start {
            self.pos = i;
            return Ok(Token {
                kind: TokenKind::PathContent,
                span: self.span(start, i),
            });
        }

        // Path ended
        self.modes.pop();
        Ok(Token {
            kind: TokenKind::PathEnd,
            span: self.span(start, start),
        })
    }

    fn try_lex_search_path(&mut self) -> Option<Token> {
        let start = self.pos;
        let mut i = start + 1; // skip '<'
        if i >= self.bytes.len() || !is_path_char(self.bytes[i]) {
            return None;
        }
        while i < self.bytes.len() && (is_path_char(self.bytes[i]) || self.bytes[i] == b'/') {
            i += 1;
        }
        if self.bytes.get(i) == Some(&b'>') {
            self.pos = i + 1;
            return Some(Token {
                kind: TokenKind::SearchPath,
                span: self.span(start, self.pos),
            });
        }
        None
    }

    fn try_lex_uri(&mut self) -> Option<Token> {
        let start = self.pos;
        let mut i = start + 1;
        while i < self.bytes.len() {
            let b = self.bytes[i];
            if b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.') {
                i += 1;
            } else {
                break;
            }
        }
        if self.bytes.get(i) != Some(&b':') {
            return None;
        }
        let after_colon = i + 1;
        if !self.bytes.get(after_colon).is_some_and(|&c| is_uri_char(c)) {
            return None;
        }
        let mut j = after_colon;
        while j < self.bytes.len() && is_uri_char(self.bytes[j]) {
            j += 1;
        }
        self.pos = j;
        Some(Token {
            kind: TokenKind::Uri,
            span: self.span(start, j),
        })
    }

    fn lex_number(&mut self) -> Token {
        let start = self.pos;
        let mut is_float = false;

        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
        } else {
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.pos += 1;
            }
            // Float if followed by '.' and NOT '..' (Wait: `1.` is a float in Nix,
            // while `0.` is only float if followed by digit? Actually in Nix flex:
            // FLOAT = (([1-9][0-9]*\.[0-9]*)|(0?\.[0-9]+))([Ee][+-]?[0-9]+)?
            let slice_so_far = &self.src[start..self.pos];
            if self.peek() == Some(b'.') && self.peek_at(1) != Some(b'.') {
                let starts_nonzero = slice_so_far.as_bytes()[0] != b'0';
                let next_is_digit = self.peek_at(1).is_some_and(|b| b.is_ascii_digit());
                if next_is_digit || starts_nonzero {
                    is_float = true;
                    self.pos += 1;
                    while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                        self.pos += 1;
                    }
                }
            }
        }

        // Optional exponent on floats
        if is_float && matches!(self.peek(), Some(b'e' | b'E')) {
            let exp_start = self.pos;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if self.peek().is_some_and(|b| b.is_ascii_digit()) {
                while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                    self.pos += 1;
                }
            } else {
                // Roll back incomplete exponent
                self.pos = exp_start;
            }
        }

        Token {
            kind: if is_float {
                TokenKind::Float
            } else {
                TokenKind::Int
            },
            span: self.span(start, self.pos),
        }
    }

    fn lex_ident_or_keyword(&mut self) -> Token {
        let start = self.pos;
        self.pos += 1;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'\'' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let kind = match &self.src[start..self.pos] {
            "assert" => TokenKind::Assert,
            "else" => TokenKind::Else,
            "if" => TokenKind::If,
            "in" => TokenKind::In,
            "inherit" => TokenKind::Inherit,
            "let" => TokenKind::Let,
            "or" => TokenKind::Or,
            "rec" => TokenKind::Rec,
            "then" => TokenKind::Then,
            "with" => TokenKind::With,
            _ => TokenKind::Ident,
        };
        Token {
            kind,
            span: self.span(start, self.pos),
        }
    }

    fn next_double_quoted(&mut self) -> Result<Token, LexError> {
        let start = self.pos;
        let Some(b) = self.peek() else {
            return Err(LexError {
                message: "unterminated string literal".into(),
                span: self.span(start, start),
            });
        };

        if b == b'"' {
            self.pos += 1;
            self.modes.pop();
            return Ok(Token {
                kind: TokenKind::StringEnd,
                span: self.span(start, self.pos),
            });
        }

        if b == b'$' && self.peek_at(1) == Some(b'{') {
            self.pos += 2;
            self.modes.push(LexMode::Interpolation { brace_depth: 0 });
            return Ok(Token {
                kind: TokenKind::InterpStart,
                span: self.span(start, self.pos),
            });
        }

        while let Some(c) = self.peek() {
            if c == b'"' {
                break;
            }
            if c == b'$' {
                if self.peek_at(1) == Some(b'{') {
                    break;
                }
                // Nix lexer maximal-munch rule (`\$[^\{]`): `$$` consumes BOTH `$` bytes together,
                // so `$${x}` is literal `$${x}` while `$$${x}` interpolates as `$$` + `${x}`.
                self.pos += 1;
                if self.peek() == Some(b'$') {
                    self.pos += 1;
                }
                continue;
            }
            if c == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err(LexError {
                        message: "unterminated escape sequence in string".into(),
                        span: self.span(start, self.pos),
                    });
                }
                // Advance full UTF-8 char after backslash
                let ch = self.src[self.pos..].chars().next().unwrap();
                self.pos += ch.len_utf8();
            } else {
                self.pos += 1;
            }
        }

        Ok(Token {
            kind: TokenKind::StringContent,
            span: self.span(start, self.pos),
        })
    }

    fn next_indented_string(&mut self) -> Result<Token, LexError> {
        let start = self.pos;
        let Some(b) = self.peek() else {
            return Err(LexError {
                message: "unterminated indented string literal".into(),
                span: self.span(start, start),
            });
        };

        // Check for closing `''` (NOT followed by `'`, `$`, or `\`, which are escapes!)
        if b == b'\'' && self.peek_at(1) == Some(b'\'') {
            match self.peek_at(2) {
                Some(b'\'' | b'$' | b'\\') => {
                    // Escape sequence inside indented string — fall through to content loop
                }
                _ => {
                    self.pos += 2;
                    self.modes.pop();
                    return Ok(Token {
                        kind: TokenKind::IndStringEnd,
                        span: self.span(start, self.pos),
                    });
                }
            }
        }

        if b == b'$' && self.peek_at(1) == Some(b'{') {
            self.pos += 2;
            self.modes.push(LexMode::Interpolation { brace_depth: 0 });
            return Ok(Token {
                kind: TokenKind::InterpStart,
                span: self.span(start, self.pos),
            });
        }

        while let Some(c) = self.peek() {
            if c == b'$' {
                if self.peek_at(1) == Some(b'{') {
                    break;
                }
                // Nix lexer maximal-munch rule (`\$[^\{]`): `$$` consumes BOTH `$` bytes together,
                // so `$${x}` is literal `$${x}` while `$$${x}` interpolates as `$$` + `${x}`.
                self.pos += 1;
                if self.peek() == Some(b'$') {
                    self.pos += 1;
                }
                continue;
            }
            if c == b'\'' && self.peek_at(1) == Some(b'\'') {
                match self.peek_at(2) {
                    Some(b'\'') => {
                        // `'''` -> literal `''`
                        self.pos += 3;
                    }
                    Some(b'$') => {
                        // `''$` -> literal `$`
                        self.pos += 3;
                    }
                    Some(b'\\') => {
                        // `''\<char>`
                        self.pos += 3;
                        if self.pos >= self.bytes.len() {
                            return Err(LexError {
                                message: "unterminated escape in indented string".into(),
                                span: self.span(start, self.pos),
                            });
                        }
                        let ch = self.src[self.pos..].chars().next().unwrap();
                        self.pos += ch.len_utf8();
                    }
                    _ => break, // closing `''`
                }
            } else {
                self.pos += 1;
            }
        }

        Ok(Token {
            kind: TokenKind::StringContent,
            span: self.span(start, self.pos),
        })
    }
}

#[inline]
fn is_path_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-')
}

#[inline]
fn is_path_start_byte(b: u8) -> bool {
    is_path_char(b) || b == b'/'
}

#[inline]
fn is_uri_char(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'%' | b'/'
                | b'?'
                | b':'
                | b'@'
                | b'&'
                | b'='
                | b'+'
                | b'$'
                | b','
                | b'_'
                | b'.'
                | b'!'
                | b'~'
                | b'*'
                | b'\''
                | b'-'
        )
}
