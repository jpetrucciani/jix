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
pub use lexer::{LexError, tokenize};
pub use parser::{ParseError, parse};
pub use span::Span;
pub use token::{Token, TokenKind};
