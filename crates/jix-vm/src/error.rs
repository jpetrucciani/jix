use jix_ir::CompileError;
use jix_syntax::{ParseError, Span};
use thiserror::Error;

use crate::source::SourceId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeErrorKind {
    TypeError,
    AssertionFailed,
    Thrown,
    Aborted,
    InfiniteRecursion,
    MissingAttribute,
    DuplicateAttribute,
    DivisionByZero,
    IoError,
    UndefinedVariable,
    /// Internal signal: IFD tried to realize a derivation while `vm.record_drvs == false`.
    NeedsDrvRecording,
    Other,
}

#[derive(Clone, Debug)]
pub struct StackFrameInfo {
    pub description: String,
    pub source_id: SourceId,
    pub span: Span,
}

#[derive(Clone, Debug, Error)]
pub enum EvalError {
    #[error("parse error: {err}")]
    Parse {
        err: ParseError,
        source_id: SourceId,
    },

    #[error("compile error: {err}")]
    Compile {
        err: CompileError,
        source_id: SourceId,
    },

    #[error("{message}")]
    Runtime {
        kind: RuntimeErrorKind,
        message: String,
        source_id: SourceId,
        span: Span,
        trace: Vec<StackFrameInfo>,
        hint: Option<String>,
    },
}

impl EvalError {
    pub fn runtime(
        kind: RuntimeErrorKind,
        message: impl Into<String>,
        source_id: SourceId,
        span: Span,
    ) -> Self {
        Self::Runtime {
            kind,
            message: message.into(),
            source_id,
            span,
            trace: Vec::new(),
            hint: None,
        }
    }

    pub fn with_hint(mut self, h: impl Into<String>) -> Self {
        if let EvalError::Runtime { hint, .. } = &mut self {
            *hint = Some(h.into());
        }
        self
    }

    pub fn hint(&self) -> Option<&str> {
        if let EvalError::Runtime { hint, .. } = self {
            hint.as_deref()
        } else {
            None
        }
    }

    /// In Nix, `builtins.tryEval` ONLY catches `throw` and `assert` failures.
    pub fn is_catchable(&self) -> bool {
        matches!(
            self,
            EvalError::Runtime {
                kind: RuntimeErrorKind::Thrown | RuntimeErrorKind::AssertionFailed,
                ..
            }
        )
    }

    /// True if IFD attempted to realize a `.drv` not yet in `/nix/store` while `record_drvs == false`.
    pub fn is_needs_drv_recording(&self) -> bool {
        matches!(
            self,
            EvalError::Runtime {
                kind: RuntimeErrorKind::NeedsDrvRecording,
                ..
            }
        )
    }

    pub fn span_and_source(&self) -> (SourceId, Span) {
        match self {
            EvalError::Parse { err, source_id } => (*source_id, err.span),
            EvalError::Compile { err, source_id } => (*source_id, err.span),
            EvalError::Runtime {
                source_id, span, ..
            } => (*source_id, *span),
        }
    }

    pub fn push_trace(&mut self, frame: StackFrameInfo) {
        if let EvalError::Runtime { trace, .. } = self {
            trace.push(frame);
        }
    }
}
