#![forbid(unsafe_code)]

mod ast;
mod lexer;
mod parser;
mod span;
mod token;

pub use ast::{
    Ast, AttrSegment, BinaryOp, Binding, Expr, ExprId, FormalParam, Param, Range, StrPoolId,
    StringPart, UnaryOp,
};
pub use lexer::{LexError, tokenize, tokenize_lazy, tokenize_range};
pub use parser::{ParseError, parse, parse_lazy, parse_slice};
pub use span::Span;
pub use token::{Token, TokenKind};
