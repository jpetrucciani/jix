use crate::Span;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenKind {
    // Keywords
    Assert,
    Else,
    If,
    In,
    Inherit,
    Let,
    Or,
    Rec,
    Then,
    With,

    // Delimiters & punctuation
    LParen,   // (
    RParen,   // )
    LBrace,   // {
    RBrace,   // }
    LBracket, // [
    RBracket, // ]
    Dot,      // .
    Ellipsis, // ...
    Comma,    // ,
    Semi,     // ;
    Colon,    // :
    At,       // @
    Question, // ?
    Assign,   // =

    // Operators
    Plus,   // +
    Concat, // ++
    Minus,  // -
    Star,   // *
    Slash,  // /
    Update, // //
    Bang,   // !
    Eq,     // ==
    Neq,    // !=
    Lt,     // <
    Le,     // <=
    Gt,     // >
    Ge,     // >=
    And,    // &&
    OrOp,   // ||
    Impl,   // ->

    // Atoms
    Ident,
    Int,
    Float,
    Path,       // Non-interpolated path (e.g. ./foo, /abs/path, a/b)
    HomePath,   // Non-interpolated ~/foo
    SearchPath, // <nixpkgs/lib>
    Uri,        // https://example.com

    // Strings & interpolated paths
    StringStart,    // "
    StringEnd,      // "
    IndStringStart, // ''
    IndStringEnd,   // ''
    StringContent,  // raw chunk inside "..." or ''...''
    PathStart,      // initial chunk of interpolated path (e.g. ./foo/)
    HomePathStart,  // initial chunk of interpolated ~/foo/
    PathContent,    // subsequent chunk inside interpolated path
    PathEnd,        // zero-width end marker for interpolated path
    InterpStart,    // ${
    InterpEnd,      // } closing an interpolation

    /// Raw skipped RHS source span inside a top-level non-`rec` attrset binding (`key = <RHS>;`)
    /// produced by `tokenize_lazy` for giant files (parsed on demand on first `Vm::force`).
    LazyRhs,

    Eof,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}
