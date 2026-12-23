use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use jix_arena::{FxBuildHasher, FxHashMap, FxHashSet, StringId};
use jix_ir::ParamSpec;
use jix_syntax::Span;
use jix_value::{AttrEntry, AttrSetId, ContextElement, Value, ValueTag};
use rayon::prelude::*;
use regex::Regex;
use sha2::{Digest, Sha256};

use crate::builtins::{
    BuiltinId, compare_versions, compute_ca_placeholder, compute_placeholder, make_store_path,
    md5_hex, parse_drv_name, sha1_hex, sha256_hex, sha512_hex, split_version,
};
use crate::error::{EvalError, RuntimeErrorKind, StackFrameInfo};
use crate::format::{json_to_value, value_to_json, value_to_xml};
use crate::source::SourceId;
use crate::vm::{ResolvedStorePath, Vm, is_immutable_store_path, normalize_path_str};

impl Vm {
    pub(crate) fn exec_builtin(
        &mut self,
        id: BuiltinId,
        args: &[Value],
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        match id {
            BuiltinId::IsNull
            | BuiltinId::IsBool
            | BuiltinId::IsInt
            | BuiltinId::IsFloat
            | BuiltinId::IsString
            | BuiltinId::IsPath
            | BuiltinId::IsList
            | BuiltinId::IsAttrs
            | BuiltinId::IsFunction
            | BuiltinId::TypeOf
            | BuiltinId::Add
            | BuiltinId::Sub
            | BuiltinId::Mul
            | BuiltinId::Div
            | BuiltinId::LessThan
            | BuiltinId::Floor
            | BuiltinId::Ceil
            | BuiltinId::BitAnd
            | BuiltinId::BitOr
            | BuiltinId::BitXor
            | BuiltinId::Throw
            | BuiltinId::Abort
            | BuiltinId::TryEval
            | BuiltinId::Seq
            | BuiltinId::DeepSeq
            | BuiltinId::Trace
            | BuiltinId::AddErrorContext
            | BuiltinId::Warn
            | BuiltinId::TraceVerbose
            | BuiltinId::Break
            | BuiltinId::UnsafeGetAttrPos
            | BuiltinId::GenericClosure => self.exec_builtin_core(id, args, span, source_id),

            BuiltinId::Head
            | BuiltinId::Tail
            | BuiltinId::Length
            | BuiltinId::Elem
            | BuiltinId::ElemAt
            | BuiltinId::Filter
            | BuiltinId::Map
            | BuiltinId::ConcatMap
            | BuiltinId::ConcatLists
            | BuiltinId::GenList
            | BuiltinId::FoldlStrict
            | BuiltinId::Sort
            | BuiltinId::Partition
            | BuiltinId::GroupBy
            | BuiltinId::All
            | BuiltinId::Any
            | BuiltinId::ZipAttrsWith
            | BuiltinId::CatAttrs
            | BuiltinId::ListToAttrs
            | BuiltinId::AttrNames
            | BuiltinId::AttrValues
            | BuiltinId::GetAttr
            | BuiltinId::HasAttr
            | BuiltinId::RemoveAttrs
            | BuiltinId::IntersectAttrs
            | BuiltinId::MapAttrs
            | BuiltinId::FunctionArgs => self.exec_builtin_collections(id, args, span, source_id),

            BuiltinId::StringLength
            | BuiltinId::Substring
            | BuiltinId::ConcatStringsSep
            | BuiltinId::ReplaceStrings
            | BuiltinId::Split
            | BuiltinId::Match
            | BuiltinId::ToString
            | BuiltinId::HashString
            | BuiltinId::HashFile
            | BuiltinId::ParseDrvName
            | BuiltinId::CompareVersions
            | BuiltinId::SplitVersion
            | BuiltinId::BaseNameOf
            | BuiltinId::DirOf
            | BuiltinId::UnsafeDiscardStringContext
            | BuiltinId::UnsafeDiscardOutputDependency
            | BuiltinId::HasContext
            | BuiltinId::GetContext
            | BuiltinId::AppendContext
            | BuiltinId::Placeholder
            | BuiltinId::AddDrvOutputDependencies
            | BuiltinId::ToJSON
            | BuiltinId::FromJSON
            | BuiltinId::ToXML
            | BuiltinId::FromTOML
            | BuiltinId::ConvertHash => {
                self.exec_builtin_strings_and_formats(id, args, span, source_id)
            }

            BuiltinId::Import
            | BuiltinId::ScopedImport
            | BuiltinId::PathExists
            | BuiltinId::ReadFile
            | BuiltinId::ReadDir
            | BuiltinId::ReadFileType
            | BuiltinId::ToPath
            | BuiltinId::FindFile
            | BuiltinId::GetEnv
            | BuiltinId::ToFile
            | BuiltinId::Path
            | BuiltinId::FilterSource
            | BuiltinId::StorePath
            | BuiltinId::DerivationStrict
            | BuiltinId::Derivation
            | BuiltinId::GetFlake
            | BuiltinId::FetchTarball
            | BuiltinId::FetchGit
            | BuiltinId::FetchTree
            | BuiltinId::FetchUrl
            | BuiltinId::ParseFlakeRef
            | BuiltinId::FlakeRefToString
            | BuiltinId::FetchClosure
            | BuiltinId::LazyFlakeInput => {
                self.exec_builtin_io_and_flakes(id, args, span, source_id)
            }

            BuiltinId::JixToYAML
            | BuiltinId::JixToYAMLDoc
            | BuiltinId::JixToYAMLDocs
            | BuiltinId::JixFromYAML
            | BuiltinId::JixFromYAMLDocs
            | BuiltinId::JixToTOML
            | BuiltinId::JixToJSONPretty
            | BuiltinId::JixFromCSV
            | BuiltinId::JixFromCSVRows
            | BuiltinId::JixToCSV
            | BuiltinId::JixFromINI
            | BuiltinId::JixToINI
            | BuiltinId::JixFromEnv
            | BuiltinId::JixToBase64
            | BuiltinId::JixFromBase64
            | BuiltinId::JixToHex
            | BuiltinId::JixFromHex
            | BuiltinId::JixUrlEncode
            | BuiltinId::JixUrlDecode
            | BuiltinId::JixDeepMerge
            | BuiltinId::JixGlobMatch => self.exec_jix_builtin(id, args, span, source_id),
        }
    }

    #[inline(never)]
    fn exec_builtin_core(
        &mut self,
        id: BuiltinId,
        args: &[Value],
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        match id {
            // --- Type predicates ---
            BuiltinId::IsNull => Ok(Value::bool(self.force(args[0])?.is_null())),
            BuiltinId::IsBool => Ok(Value::bool(self.force(args[0])?.tag() == ValueTag::Bool)),
            BuiltinId::IsInt => Ok(Value::bool(self.force(args[0])?.tag() == ValueTag::Int)),
            BuiltinId::IsFloat => Ok(Value::bool(self.force(args[0])?.tag() == ValueTag::Float)),
            BuiltinId::IsString => Ok(Value::bool(self.force(args[0])?.tag() == ValueTag::String)),
            BuiltinId::IsPath => Ok(Value::bool(self.force(args[0])?.tag() == ValueTag::Path)),
            BuiltinId::IsList => Ok(Value::bool(self.force(args[0])?.tag() == ValueTag::List)),
            BuiltinId::IsAttrs => Ok(Value::bool(self.force(args[0])?.tag() == ValueTag::AttrSet)),
            BuiltinId::IsFunction => Ok(Value::bool(self.force(args[0])?.is_function())),
            BuiltinId::TypeOf => {
                let v = self.force(args[0])?;
                Ok(Value::string_plain(self.syms.type_name_sym(v.tag())))
            }

            // --- Arithmetic & bitwise ---
            BuiltinId::Add => self.op_add(args[0], args[1], span, source_id),
            BuiltinId::Sub => self.op_sub(args[0], args[1], span, source_id),
            BuiltinId::Mul => self.op_mul(args[0], args[1], span, source_id),
            BuiltinId::Div => self.op_div(args[0], args[1], span, source_id),
            BuiltinId::LessThan => {
                let ord = self.compare_values(args[0], args[1], span, source_id)?;
                Ok(Value::bool(ord == std::cmp::Ordering::Less))
            }
            BuiltinId::Floor => {
                let v = self.force(args[0])?;
                match v.tag() {
                    ValueTag::Int => Ok(v),
                    ValueTag::Float => {
                        let f = v.as_float().unwrap().floor();
                        if !f.is_finite()
                            || f < -9223372036854775808.0
                            || f >= 9223372036854775808.0
                        {
                            return Err(EvalError::runtime(
                                RuntimeErrorKind::Other,
                                format!("float {f} is out of range for builtins.floor"),
                                source_id,
                                span,
                            ));
                        }
                        Ok(self.heap.make_int(f as i64))
                    }
                    _ => Err(self.type_err("a number", v, span, source_id)),
                }
            }
            BuiltinId::Ceil => {
                let v = self.force(args[0])?;
                match v.tag() {
                    ValueTag::Int => Ok(v),
                    ValueTag::Float => {
                        let f = v.as_float().unwrap().ceil();
                        if !f.is_finite()
                            || f < -9223372036854775808.0
                            || f >= 9223372036854775808.0
                        {
                            return Err(EvalError::runtime(
                                RuntimeErrorKind::Other,
                                format!("float {f} is out of range for builtins.ceil"),
                                source_id,
                                span,
                            ));
                        }
                        Ok(self.heap.make_int(f as i64))
                    }
                    _ => Err(self.type_err("a number", v, span, source_id)),
                }
            }
            BuiltinId::BitAnd => {
                let a = self.expect_int(args[0], span, source_id)?;
                let b = self.expect_int(args[1], span, source_id)?;
                Ok(self.heap.make_int(a & b))
            }
            BuiltinId::BitOr => {
                let a = self.expect_int(args[0], span, source_id)?;
                let b = self.expect_int(args[1], span, source_id)?;
                Ok(self.heap.make_int(a | b))
            }
            BuiltinId::BitXor => {
                let a = self.expect_int(args[0], span, source_id)?;
                let b = self.expect_int(args[1], span, source_id)?;
                Ok(self.heap.make_int(a ^ b))
            }

            // --- Control & errors ---
            BuiltinId::Throw => {
                let (msg, _) = self.coerce_to_string(args[0], false, span, source_id)?;
                Err(EvalError::runtime(
                    RuntimeErrorKind::Thrown,
                    msg,
                    source_id,
                    span,
                ))
            }
            BuiltinId::Abort => {
                let (msg, _) = self.coerce_to_string(args[0], false, span, source_id)?;
                Err(EvalError::runtime(
                    RuntimeErrorKind::Aborted,
                    format!("evaluation aborted with the following error message: '{msg}'"),
                    source_id,
                    span,
                ))
            }
            BuiltinId::TryEval => {
                let success_key = self.syms.success;
                let value_key = self.syms.value;
                let (ok_val, res_val) = match self.force(args[0]) {
                    Ok(v) => (Value::bool(true), v),
                    Err(e) if e.is_catchable() => {
                        if self.debug_mode {
                            self.last_debug_trace.clear();
                        }
                        (Value::bool(false), Value::bool(false))
                    }
                    Err(e) => return Err(e),
                };
                let mut entries = [
                    AttrEntry {
                        key: success_key,
                        value: ok_val,
                    },
                    AttrEntry {
                        key: value_key,
                        value: res_val,
                    },
                ];
                if entries[0].key > entries[1].key {
                    entries.swap(0, 1);
                }
                Ok(Value::attrset(self.heap.alloc_attrset_sorted(&entries)))
            }
            BuiltinId::Seq => {
                let _ = self.force(args[0])?;
                self.force(args[1])
            }
            BuiltinId::DeepSeq => {
                self.deep_force(args[0])?;
                self.force(args[1])
            }
            BuiltinId::Trace => {
                let v = self.force(args[0])?;
                if let Some((s, _)) = self.heap.get_str(v, &self.interner) {
                    eprintln!("trace: {s}");
                } else {
                    let s = crate::format::format_nix_value(self, v, false)?;
                    eprintln!("trace: {s}");
                }
                self.force(args[1])
            }
            BuiltinId::AddErrorContext => {
                let (msg, _) = self.coerce_to_string(args[0], false, span, source_id)?;
                self.force(args[1]).map_err(|mut e| {
                    e.push_trace(StackFrameInfo {
                        description: msg,
                        source_id,
                        span,
                    });
                    e
                })
            }
            BuiltinId::Warn => {
                let (sid, _) = self.expect_string(args[0], span, source_id)?;
                eprintln!("warning: {}", self.interner.resolve(sid));
                self.force(args[1])
            }
            BuiltinId::TraceVerbose => self.force(args[1]),
            BuiltinId::Break => self.force(args[0]),
            BuiltinId::UnsafeGetAttrPos => {
                let (key_sid, _) = self.expect_string(args[0], span, source_id)?;
                let aid = self.expect_attrset(args[1], span, source_id)?;
                if self.heap.attrset_get(aid, key_sid).is_none() {
                    return Ok(Value::null());
                }
                Ok(self.lookup_attr_pos(aid, key_sid))
            }
            BuiltinId::GenericClosure => {
                let set = self.expect_attrset(args[0], span, source_id)?;
                let start_key = self.syms.start_set;
                let op_key = self.syms.operator;
                let key_sym = self.syms.key;

                let start_val = self.heap.attrset_get(set, start_key).ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::MissingAttribute,
                        "attribute 'startSet' missing in genericClosure",
                        source_id,
                        span,
                    )
                })?;
                let op_val = self.heap.attrset_get(set, op_key).ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::MissingAttribute,
                        "attribute 'operator' missing in genericClosure",
                        source_id,
                        span,
                    )
                })?;

                let start_lid = self.expect_list(start_val, span, source_id)?;
                let mut worklist: Vec<Value> = self.heap.list(start_lid).to_vec();
                let mut result: Vec<Value> = Vec::new();
                // O(1) hash fast paths for scalar keys (strings, ints, bools, null);
                // `seen_other` handles compound/path/float keys with exact `values_equal` semantics.
                let mut seen_strings: FxHashSet<StringId> = FxHashSet::default();
                let mut seen_ints: FxHashSet<i64> = FxHashSet::default();
                let mut seen_bools: u8 = 0;
                let mut seen_null = false;
                let mut seen_float = false;
                let mut seen_other: Vec<Value> = Vec::new();

                let mut idx = 0;
                while idx < worklist.len() {
                    let item = self.force(worklist[idx])?;
                    idx += 1;
                    let item_set = self.expect_attrset(item, span, source_id)?;
                    let k = self.heap.attrset_get(item_set, key_sym).ok_or_else(|| {
                        EvalError::runtime(
                            RuntimeErrorKind::MissingAttribute,
                            "attribute 'key' missing in genericClosure item",
                            source_id,
                            span,
                        )
                    })?;
                    let k = self.force(k)?;
                    let dup = match k.tag() {
                        ValueTag::String => {
                            let (sid, _) = self.heap.get_string(k, &self.interner).unwrap();
                            !seen_strings.insert(sid)
                        }
                        ValueTag::Int => {
                            let n = self.heap.get_int(k).unwrap();
                            if seen_ints.contains(&n) {
                                true
                            } else if seen_float {
                                let mut found = false;
                                for &existing in &seen_other {
                                    if self.values_equal(existing, k, span, source_id)? {
                                        found = true;
                                        break;
                                    }
                                }
                                if !found {
                                    seen_ints.insert(n);
                                }
                                found
                            } else {
                                seen_ints.insert(n);
                                false
                            }
                        }
                        ValueTag::Bool => {
                            let bit = if k.as_bool().unwrap() { 2 } else { 1 };
                            if (seen_bools & bit) != 0 {
                                true
                            } else {
                                seen_bools |= bit;
                                false
                            }
                        }
                        ValueTag::Null => {
                            if seen_null {
                                true
                            } else {
                                seen_null = true;
                                false
                            }
                        }
                        tag => {
                            let mut found = false;
                            if tag == ValueTag::Float {
                                let f = k.as_float().unwrap();
                                if f.fract() == 0.0
                                    && f >= i64::MIN as f64
                                    && f <= i64::MAX as f64
                                    && seen_ints.contains(&(f as i64))
                                {
                                    found = true;
                                }
                            }
                            if !found {
                                for &existing in &seen_other {
                                    if self.values_equal(existing, k, span, source_id)? {
                                        found = true;
                                        break;
                                    }
                                }
                            }
                            if !found {
                                if tag == ValueTag::Float {
                                    seen_float = true;
                                }
                                seen_other.push(k);
                            }
                            found
                        }
                    };
                    if dup {
                        continue;
                    }
                    result.push(item);

                    let next_list = self.call_value(op_val, item, span, source_id)?;
                    let next_lid = self.expect_list(next_list, span, source_id)?;
                    worklist.extend_from_slice(self.heap.list(next_lid));
                }

                Ok(Value::list(self.heap.alloc_list(&result)))
            }
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    fn exec_builtin_collections(
        &mut self,
        id: BuiltinId,
        args: &[Value],
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        match id {
            // --- Lists ---
            BuiltinId::Head => {
                let lid = self.expect_list(args[0], span, source_id)?;
                let slice = self.heap.list(lid);
                if slice.is_empty() {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        "'head' called on an empty list",
                        source_id,
                        span,
                    ));
                }
                self.force(slice[0])
            }
            BuiltinId::Tail => {
                let lid = self.expect_list(args[0], span, source_id)?;
                match self.heap.alloc_list_tail(lid) {
                    Some(tail_id) => Ok(Value::list(tail_id)),
                    None => Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        "'tail' called on an empty list",
                        source_id,
                        span,
                    )),
                }
            }
            BuiltinId::Length => {
                let lid = self.expect_list(args[0], span, source_id)?;
                Ok(Value::int_inline(self.heap.list(lid).len() as i64))
            }
            BuiltinId::Elem => {
                let needle = args[0];
                let lid = self.expect_list(args[1], span, source_id)?;
                let len = self.heap.list(lid).len();
                for i in 0..len {
                    let item = self.heap.list(lid)[i];
                    if self.values_equal_nested(needle, item)? {
                        return Ok(Value::bool(true));
                    }
                }
                Ok(Value::bool(false))
            }
            BuiltinId::ElemAt => {
                let lid = self.expect_list(args[0], span, source_id)?;
                let idx = self.expect_int(args[1], span, source_id)?;
                let slice = self.heap.list(lid);
                if idx < 0 || (idx as usize) >= slice.len() {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("list index {idx} is out of bounds"),
                        source_id,
                        span,
                    ));
                }
                self.force(slice[idx as usize])
            }
            BuiltinId::Filter => self.exec_builtin_filter(args[0], args[1], span, source_id),
            BuiltinId::Map => {
                let func = args[0];
                let lid = self.expect_list(args[1], span, source_id)?;
                let len = self.heap.list(lid).len();
                if len == 0 {
                    return Ok(self.empty_list_val());
                }
                let mut out = self.take_scratch_vals(len);
                for i in 0..len {
                    let item = self.heap.list(lid)[i];
                    // Nix `map` is lazy in its elements! Create a thunk `(func item)`!
                    let thunk = self.make_call_thunk(func, item, span, source_id);
                    out.push(thunk);
                }
                let res = Value::list(self.heap.alloc_list(&out));
                self.return_scratch_vals(out);
                Ok(res)
            }
            BuiltinId::ConcatMap => self.exec_builtin_concat_map(args[0], args[1], span, source_id),
            BuiltinId::ConcatLists => {
                let lid = self.expect_list(args[0], span, source_id)?;
                let len = self.heap.list(lid).len();
                if len == 0 {
                    return Ok(self.empty_list_val());
                }
                if len == 1 {
                    let elem = self.heap.list(lid)[0];
                    let inner_lid = self.expect_list(elem, span, source_id)?;
                    return Ok(Value::list(inner_lid));
                }
                let mut out = self.take_scratch_vals(len * 2);
                let mut par_triggered = false;
                for i in 0..len {
                    let t0 = (!par_triggered && i < 4 && len >= 32).then(std::time::Instant::now);
                    let elem = self.heap.list(lid)[i];
                    let inner_lid = match self.expect_list(elem, span, source_id) {
                        Ok(id) => id,
                        Err(e) => {
                            self.return_scratch_vals(out);
                            return Err(e);
                        }
                    };
                    out.extend_from_slice(self.heap.list(inner_lid));
                    if let Some(start) = t0
                        && Vm::should_parallel_force(len - i, start.elapsed().as_nanos() as u64)
                    {
                        par_triggered = true;
                        let rest = self.heap.list(lid)[i + 1..].to_vec();
                        self.speculative_parallel_force_values(&rest, 16);
                    }
                }
                let res = Value::list(self.heap.alloc_list(&out));
                self.return_scratch_vals(out);
                Ok(res)
            }
            BuiltinId::GenList => {
                let func = args[0];
                let len = self.expect_int(args[1], span, source_id)?;
                if !(0..=100_000_000).contains(&len) {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("cannot create list of size {len}"),
                        source_id,
                        span,
                    ));
                }
                if len == 0 {
                    return Ok(self.empty_list_val());
                }
                let mut out = self.take_scratch_vals(len as usize);
                for i in 0..len {
                    let iv = self.heap.make_int(i);
                    let thunk = self.make_call_thunk(func, iv, span, source_id);
                    out.push(thunk);
                }
                let res = Value::list(self.heap.alloc_list(&out));
                self.return_scratch_vals(out);
                Ok(res)
            }
            BuiltinId::FoldlStrict => {
                let op = self.force(args[0])?;
                let mut acc = args[1];
                let lid = self.expect_list(args[2], span, source_id)?;
                let len = self.heap.list(lid).len();

                // Native O(N) fast path for `lib.lists.unique`:
                // `foldl' (acc: e: if builtins.elem e acc then acc else acc ++ [ e ]) [ ] list`
                // Eliminates O(N^2) `acc ++ [ e ]` slice copies and O(N^2) `elem` scans while
                // preserving 100% exact Nix laziness, error order, and derivation `outPath` equality!
                if len >= 2 && self.detect_unique_fold_op(op) {
                    let init_forced = self.force(acc)?;
                    if let Some(init_lid) = init_forced.as_list()
                        && self.heap.list(init_lid).is_empty()
                    {
                        return self.exec_unique_list(lid, span, source_id);
                    }
                    acc = init_forced;
                }

                // Zero-init fast path for `a: b: a + b` / `a - b` / `a * b` (zero closure & vec allocs!)
                if len >= 16
                    && let Some(simple_op) = self.detect_simple_curried2_arith(op)
                {
                    let mut acc_forced = self.force(acc)?;
                    let mut idx = 0usize;
                    while idx < len {
                        let Some(a) = acc_forced.as_inline_int() else {
                            break;
                        };
                        let item = self.heap.list(lid)[idx];
                        let iv = self.force(item)?;
                        let Some(b) = iv.as_inline_int() else {
                            break;
                        };
                        let res = match simple_op {
                            SimpleBinArith::Add => a.checked_add(b),
                            SimpleBinArith::Sub => a.checked_sub(b),
                            SimpleBinArith::Mul => a.checked_mul(b),
                        };
                        let Some(next_v) = res.and_then(Value::try_inline_int) else {
                            break;
                        };
                        acc_forced = next_v;
                        idx += 1;
                    }
                    acc = acc_forced;
                    for i in idx..len {
                        let item = self.heap.list(lid)[i];
                        acc = self.call_value2(op, acc, item, span, source_id)?;
                        acc = self.force(acc)?;
                    }
                    return Ok(acc);
                }

                // General Cranelift JIT fast path for arbitrary multi-op numeric `a: b: body`
                #[cfg(feature = "jit")]
                if (len >= 16_384 || (len >= 256 && self.jit.is_some()))
                    && let Some(c2) = self.try_get_curried2_jit(op)
                    && !c2.inner.returns_bool
                {
                    let items = self.heap.list(lid).to_vec();
                    let mut acc_forced = self.force(acc)?;
                    let mut idx = 0usize;
                    while idx < len {
                        let Some(acc_int) = acc_forced.as_inline_int() else {
                            break;
                        };
                        let item_val = self.force(items[idx])?;
                        let Some(item_int) = item_val.as_inline_int() else {
                            break;
                        };
                        let Some(next_int) = jix_jit::JitEngine::call_int2(c2, acc_int, item_int)
                        else {
                            break;
                        };
                        acc_forced = Value::int_inline(next_int);
                        idx += 1;
                    }
                    acc = acc_forced;
                    for &item in &items[idx..] {
                        acc = self.call_value2(op, acc, item, span, source_id)?;
                        acc = self.force(acc)?;
                    }
                    return Ok(acc);
                }

                for i in 0..len {
                    let item = self.heap.list(lid)[i];
                    acc = self.call_value2(op, acc, item, span, source_id)?;
                    acc = self.force(acc)?;
                }
                Ok(acc)
            }
            BuiltinId::Sort => {
                let cmp = self.force(args[0])?;
                let lid = self.expect_list(args[1], span, source_id)?;
                let mut items: Vec<Value> = self.heap.list(lid).to_vec();

                // Zero-init fast path for `a: b: a < b` / `a > b` on inline integers (0 closure allocs!)
                if items.len() >= 16
                    && let Some(cmp_dir) = self.detect_simple_curried2_cmp(cmp)
                {
                    let mut all_ints = true;
                    let mut forced_ints = Vec::with_capacity(items.len());
                    for &it in &items {
                        let fv = self.force(it)?;
                        if let Some(n) = fv.as_inline_int() {
                            forced_ints.push((n, fv));
                        } else {
                            all_ints = false;
                            break;
                        }
                    }
                    if all_ints {
                        match cmp_dir {
                            SimpleBinCmp::Lt => forced_ints.sort_by_key(|&(n, _)| n),
                            SimpleBinCmp::Gt => {
                                forced_ints.sort_by_key(|&(a, _)| std::cmp::Reverse(a));
                            }
                        }
                        let sorted: Vec<Value> = forced_ints.into_iter().map(|(_, v)| v).collect();
                        return Ok(Value::list(self.heap.alloc_list(&sorted)));
                    }
                }

                #[cfg(feature = "jit")]
                if (items.len() >= 2048 || (items.len() >= 128 && self.jit.is_some()))
                    && let Some(c2) = self.try_get_curried2_jit(cmp)
                    && c2.inner.returns_bool
                {
                    let mut all_ints = true;
                    let mut forced_ints = Vec::with_capacity(items.len());
                    for &it in &items {
                        let fv = self.force(it)?;
                        if let Some(n) = fv.as_inline_int() {
                            forced_ints.push((n, fv));
                        } else {
                            all_ints = false;
                            break;
                        }
                    }
                    if all_ints {
                        let mut deopt = false;
                        forced_ints.sort_by(|&(a, _), &(b, _)| {
                            if deopt {
                                return std::cmp::Ordering::Equal;
                            }
                            match jix_jit::JitEngine::call_int2(c2, a, b) {
                                Some(1) => std::cmp::Ordering::Less,
                                Some(0) => match jix_jit::JitEngine::call_int2(c2, b, a) {
                                    Some(1) => std::cmp::Ordering::Greater,
                                    Some(0) => std::cmp::Ordering::Equal,
                                    _ => {
                                        deopt = true;
                                        std::cmp::Ordering::Equal
                                    }
                                },
                                _ => {
                                    deopt = true;
                                    std::cmp::Ordering::Equal
                                }
                            }
                        });
                        if !deopt {
                            let sorted: Vec<Value> =
                                forced_ints.into_iter().map(|(_, v)| v).collect();
                            return Ok(Value::list(self.heap.alloc_list(&sorted)));
                        }
                    }
                }

                self.merge_sort(&mut items, cmp, span, source_id)?;
                Ok(Value::list(self.heap.alloc_list(&items)))
            }
            BuiltinId::Partition => self.exec_builtin_partition(args[0], args[1], span, source_id),
            BuiltinId::GroupBy => self.exec_builtin_group_by(args[0], args[1], span, source_id),
            BuiltinId::All => {
                let pred = self.force(args[0])?;
                let lid = self.expect_list(args[1], span, source_id)?;
                let len = self.heap.list(lid).len();
                #[allow(unused_mut)]
                let mut start_idx = 0usize;
                #[cfg(feature = "jit")]
                if len >= 32
                    && {
                        let first = self.heap.list(lid)[0];
                        first.as_inline_int().is_some() || first.as_thunk().is_some()
                    }
                    && let Some((c1, int_upvals)) = self.try_get_int1_jit(pred)
                    && c1.returns_bool
                {
                    while start_idx < len {
                        let item = self.heap.list(lid)[start_idx];
                        let forced = self.force(item)?;
                        let Some(x) = forced.as_inline_int() else {
                            break;
                        };
                        let Some(ok) = jix_jit::JitEngine::call_int_with_upvals(
                            c1,
                            x,
                            &int_upvals[..c1.num_int_upvalues as usize],
                        ) else {
                            break;
                        };
                        if ok == 0 {
                            return Ok(Value::bool(false));
                        }
                        start_idx += 1;
                    }
                }
                for i in start_idx..len {
                    let item = self.heap.list(lid)[i];
                    let res = self.call_value(pred, item, span, source_id)?;
                    if !self.expect_bool(res, span, source_id)? {
                        return Ok(Value::bool(false));
                    }
                }
                Ok(Value::bool(true))
            }
            BuiltinId::Any => {
                let pred = self.force(args[0])?;
                let lid = self.expect_list(args[1], span, source_id)?;
                let len = self.heap.list(lid).len();
                #[allow(unused_mut)]
                let mut start_idx = 0usize;
                #[cfg(feature = "jit")]
                if len >= 32
                    && {
                        let first = self.heap.list(lid)[0];
                        first.as_inline_int().is_some() || first.as_thunk().is_some()
                    }
                    && let Some((c1, int_upvals)) = self.try_get_int1_jit(pred)
                    && c1.returns_bool
                {
                    while start_idx < len {
                        let item = self.heap.list(lid)[start_idx];
                        let forced = self.force(item)?;
                        let Some(x) = forced.as_inline_int() else {
                            break;
                        };
                        let Some(hit) = jix_jit::JitEngine::call_int_with_upvals(
                            c1,
                            x,
                            &int_upvals[..c1.num_int_upvalues as usize],
                        ) else {
                            break;
                        };
                        if hit != 0 {
                            return Ok(Value::bool(true));
                        }
                        start_idx += 1;
                    }
                }
                for i in start_idx..len {
                    let item = self.heap.list(lid)[i];
                    let res = self.call_value(pred, item, span, source_id)?;
                    if self.expect_bool(res, span, source_id)? {
                        return Ok(Value::bool(true));
                    }
                }
                Ok(Value::bool(false))
            }
            BuiltinId::ZipAttrsWith => {
                let f = args[0];
                let lid = self.expect_list(args[1], span, source_id)?;
                let num_sets = self.heap.list(lid).len();
                if num_sets == 0 {
                    return Ok(self.empty_attrset_val());
                }
                if num_sets == 1 {
                    // Single-set fast path (very common in `lib/modules.nix`):
                    // ZERO FxHashMap, ZERO sorting, ZERO per-key Vecs, ZERO key slice copy!
                    let s0 = self.heap.list(lid)[0];
                    let aid = self.expect_attrset(s0, span, source_id)?;
                    let keys_slice = self.heap.attrset_keys_slice(aid);
                    let len = keys_slice.len();
                    if len == 0 {
                        return Ok(self.empty_attrset_val());
                    }
                    let mut new_vals = self.take_scratch_vals(len);
                    for i in 0..len {
                        let key = self.heap.attrset_keys(aid)[i];
                        let val = self.heap.attrset_values(aid)[i];
                        let list_val = Value::list(self.heap.alloc_list(&[val]));
                        let thunk = self.make_call2_thunk(
                            f,
                            Value::string_plain(key),
                            list_val,
                            span,
                            source_id,
                        );
                        new_vals.push(thunk);
                    }
                    let res =
                        Value::attrset(self.heap.alloc_attrset_with_keys(keys_slice, &new_vals));
                    self.return_scratch_vals(new_vals);
                    return Ok(res);
                }
                if num_sets == 2 {
                    // Two-set sorted merge fast path: ZERO FxHashMap, ZERO per-key Vecs, ZERO final sort!
                    let s0 = self.heap.list(lid)[0];
                    let s1 = self.heap.list(lid)[1];
                    let a = self.expect_attrset(s0, span, source_id)?;
                    let b = self.expect_attrset(s1, span, source_id)?;
                    let alen = self.heap.attrset_len(a);
                    let blen = self.heap.attrset_len(b);
                    let mut out_keys = self.take_scratch_keys(alen + blen);
                    let mut out_vals = self.take_scratch_vals(alen + blen);
                    let (mut i, mut j) = (0usize, 0usize);
                    while i < alen && j < blen {
                        let ka = self.heap.attrset_keys(a)[i];
                        let kb = self.heap.attrset_keys(b)[j];
                        let (key, list_val) = if ka < kb {
                            let va = self.heap.attrset_values(a)[i];
                            i += 1;
                            (ka, Value::list(self.heap.alloc_list(&[va])))
                        } else if kb < ka {
                            let vb = self.heap.attrset_values(b)[j];
                            j += 1;
                            (kb, Value::list(self.heap.alloc_list(&[vb])))
                        } else {
                            let va = self.heap.attrset_values(a)[i];
                            let vb = self.heap.attrset_values(b)[j];
                            i += 1;
                            j += 1;
                            (ka, Value::list(self.heap.alloc_list(&[va, vb])))
                        };
                        let thunk = self.make_call2_thunk(
                            f,
                            Value::string_plain(key),
                            list_val,
                            span,
                            source_id,
                        );
                        out_keys.push(key);
                        out_vals.push(thunk);
                    }
                    while i < alen {
                        let key = self.heap.attrset_keys(a)[i];
                        let va = self.heap.attrset_values(a)[i];
                        i += 1;
                        let list_val = Value::list(self.heap.alloc_list(&[va]));
                        let thunk = self.make_call2_thunk(
                            f,
                            Value::string_plain(key),
                            list_val,
                            span,
                            source_id,
                        );
                        out_keys.push(key);
                        out_vals.push(thunk);
                    }
                    while j < blen {
                        let key = self.heap.attrset_keys(b)[j];
                        let vb = self.heap.attrset_values(b)[j];
                        j += 1;
                        let list_val = Value::list(self.heap.alloc_list(&[vb]));
                        let thunk = self.make_call2_thunk(
                            f,
                            Value::string_plain(key),
                            list_val,
                            span,
                            source_id,
                        );
                        out_keys.push(key);
                        out_vals.push(thunk);
                    }
                    let res = Value::attrset(self.heap.alloc_attrset_soa(&out_keys, &out_vals));
                    self.return_scratch_keys(out_keys);
                    self.return_scratch_vals(out_vals);
                    return Ok(res);
                }

                // Small k-way sorted merge fast path (`3 <= num_sets <= 8`):
                // Input attrset keys are already sorted by `StringId`, so merging with stack
                // arrays eliminates FxHashMap hashing, per-key `Vec` buckets, AND final sorting!
                if num_sets <= 8 {
                    let empty_aid = self.empty_attrset_val().as_attrset().unwrap();
                    let mut aids = [empty_aid; 8];
                    let mut lens = [0usize; 8];
                    let mut active = 0usize;
                    let mut max_len = 0usize;
                    for i in 0..num_sets {
                        let s = self.heap.list(lid)[i];
                        let aid = self.expect_attrset(s, span, source_id)?;
                        let l = self.heap.attrset_len(aid);
                        if l > 0 {
                            aids[active] = aid;
                            lens[active] = l;
                            max_len = max_len.max(l);
                            active += 1;
                        }
                    }
                    if active == 0 {
                        return Ok(self.empty_attrset_val());
                    }
                    let mut cursors = [0usize; 8];
                    let mut out_keys = self.take_scratch_keys(max_len);
                    let mut out_vals = self.take_scratch_vals(max_len);
                    let mut matched = [Value::null(); 8];
                    loop {
                        let mut min_key: Option<StringId> = None;
                        for k in 0..active {
                            if cursors[k] < lens[k] {
                                let key = self.heap.attrset_keys(aids[k])[cursors[k]];
                                min_key = Some(match min_key {
                                    Some(cur) if cur <= key => cur,
                                    _ => key,
                                });
                            }
                        }
                        let Some(target) = min_key else {
                            break;
                        };
                        let mut m = 0usize;
                        for k in 0..active {
                            if cursors[k] < lens[k]
                                && self.heap.attrset_keys(aids[k])[cursors[k]] == target
                            {
                                matched[m] = self.heap.attrset_values(aids[k])[cursors[k]];
                                m += 1;
                                cursors[k] += 1;
                            }
                        }
                        let list_val = Value::list(self.heap.alloc_list(&matched[..m]));
                        let thunk = self.make_call2_thunk(
                            f,
                            Value::string_plain(target),
                            list_val,
                            span,
                            source_id,
                        );
                        out_keys.push(target);
                        out_vals.push(thunk);
                    }
                    let res = Value::attrset(self.heap.alloc_attrset_soa(&out_keys, &out_vals));
                    self.return_scratch_keys(out_keys);
                    self.return_scratch_vals(out_vals);
                    return Ok(res);
                }

                // General path (`num_sets >= 3`): inline 1- and 2-element buckets avoid
                // hundreds of thousands of tiny heap `Vec<Value>` allocations in NixOS modules!
                enum ZipBucket {
                    One(Value),
                    Two(Value, Value),
                    Many(Vec<Value>),
                }

                let mut set_ids = Vec::with_capacity(num_sets);
                let mut max_keys = 0usize;
                let mut par_triggered = false;
                for i in 0..num_sets {
                    // Sample the first 4 sets AND every 8th set so fast leading stub modules
                    // (e.g. NixOS `assertions.nix` / `meta.nix`) don't prevent parallelizing
                    // the remaining 200+ heavy modules!
                    let t0 = (!par_triggered && num_sets >= 8 && (i < 4 || (i & 7) == 0))
                        .then(std::time::Instant::now);
                    let s = self.heap.list(lid)[i];
                    let aid = self.expect_attrset(s, span, source_id)?;
                    max_keys = max_keys.max(self.heap.attrset_len(aid));
                    set_ids.push(aid);
                    if let Some(start) = t0
                        && Vm::should_parallel_force(
                            num_sets - i,
                            start.elapsed().as_nanos() as u64,
                        )
                    {
                        par_triggered = true;
                        let rest: Vec<Value> = self.heap.list(lid)[i + 1..].to_vec();
                        self.speculative_parallel_force_values(&rest, 8);
                    }
                }
                let mut by_key: FxHashMap<StringId, ZipBucket> =
                    FxHashMap::with_capacity_and_hasher(max_keys, FxBuildHasher);
                for aid in set_ids {
                    let keys = self.heap.attrset_keys(aid);
                    let vals = self.heap.attrset_values(aid);
                    for (&key, &val) in keys.iter().zip(vals.iter()) {
                        match by_key.entry(key) {
                            std::collections::hash_map::Entry::Vacant(e) => {
                                e.insert(ZipBucket::One(val));
                            }
                            std::collections::hash_map::Entry::Occupied(mut e) => match e.get_mut()
                            {
                                ZipBucket::One(v0) => {
                                    let v0 = *v0;
                                    *e.get_mut() = ZipBucket::Two(v0, val);
                                }
                                ZipBucket::Two(v0, v1) => {
                                    let (v0, v1) = (*v0, *v1);
                                    *e.get_mut() = ZipBucket::Many(vec![v0, v1, val]);
                                }
                                ZipBucket::Many(v) => v.push(val),
                            },
                        }
                    }
                }
                let mut entries = Vec::with_capacity(by_key.len());
                for (key, bucket) in by_key {
                    let list_id = match bucket {
                        ZipBucket::One(v0) => self.heap.alloc_list(&[v0]),
                        ZipBucket::Two(v0, v1) => self.heap.alloc_list(&[v0, v1]),
                        ZipBucket::Many(vals) => self.heap.alloc_list(&vals),
                    };
                    let thunk = self.make_call2_thunk(
                        f,
                        Value::string_plain(key),
                        Value::list(list_id),
                        span,
                        source_id,
                    );
                    entries.push(AttrEntry { key, value: thunk });
                }
                Ok(Value::attrset(self.heap.alloc_attrset(entries)))
            }
            BuiltinId::CatAttrs => {
                let (key, _) = self.expect_string(args[0], span, source_id)?;
                let lid = self.expect_list(args[1], span, source_id)?;
                let sets: Vec<Value> = self.heap.list(lid).to_vec();
                let mut out = Vec::new();
                let mut par_triggered = false;
                for (i, &s) in sets.iter().enumerate() {
                    let t0 = (!par_triggered && sets.len() >= 16 && (i < 4 || (i & 7) == 0))
                        .then(std::time::Instant::now);
                    let aid = self.expect_attrset(s, span, source_id)?;
                    if let Some(v) = self.heap.attrset_get(aid, key) {
                        out.push(v);
                    }
                    if let Some(start) = t0
                        && Vm::should_parallel_force(
                            sets.len() - i,
                            start.elapsed().as_nanos() as u64,
                        )
                    {
                        par_triggered = true;
                        self.speculative_parallel_force_values(&sets[i + 1..], 8);
                    }
                }
                Ok(Value::list(self.heap.alloc_list(&out)))
            }
            BuiltinId::ListToAttrs => {
                let lid = self.expect_list(args[0], span, source_id)?;
                let len = self.heap.list(lid).len();
                let name_sym = self.syms.name;
                let value_sym = self.syms.value;
                let mut entries = Vec::with_capacity(len);
                let mut elem_origins: Vec<(StringId, AttrSetId)> = Vec::new();
                let mut any_origin = false;
                let mut uniform_origin: Option<(crate::vm::AttrSetOrigin, AttrSetId)> = None;
                let mut is_uniform = true;
                let mut record_elem_origin =
                    |key: StringId,
                     aid: AttrSetId,
                     orig: crate::vm::AttrSetOrigin,
                     entries_so_far: &[AttrEntry]| {
                        if !orig.is_none() {
                            any_origin = true;
                        }
                        if is_uniform {
                            match uniform_origin {
                                None => uniform_origin = Some((orig, aid)),
                                Some((first_orig, first_aid)) if first_orig != orig => {
                                    is_uniform = false;
                                    elem_origins.reserve(len);
                                    for prev in entries_so_far {
                                        elem_origins.push((prev.key, first_aid));
                                    }
                                    elem_origins.push((key, aid));
                                }
                                _ => {}
                            }
                        } else {
                            elem_origins.push((key, aid));
                        }
                    };
                if len <= 16 {
                    for i in 0..len {
                        let item = self.heap.list(lid)[i];
                        let aid = self.expect_attrset(item, span, source_id)?;
                        let n_val = self.heap.attrset_get(aid, name_sym).ok_or_else(|| {
                            EvalError::runtime(
                                RuntimeErrorKind::MissingAttribute,
                                "attribute 'name' missing in listToAttrs element",
                                source_id,
                                span,
                            )
                        })?;
                        let (key, _) = self.expect_string(n_val, span, source_id)?;
                        if entries.iter().any(|e: &AttrEntry| e.key == key) {
                            continue;
                        }
                        let v_val = self.heap.attrset_get(aid, value_sym).ok_or_else(|| {
                            EvalError::runtime(
                                RuntimeErrorKind::MissingAttribute,
                                "attribute 'value' missing in listToAttrs element",
                                source_id,
                                span,
                            )
                        })?;
                        let orig = self.attrset_origin(aid);
                        record_elem_origin(key, aid, orig, &entries);
                        entries.push(AttrEntry { key, value: v_val });
                    }
                } else {
                    let mut seen = FxHashSet::with_capacity_and_hasher(len, FxBuildHasher);
                    let mut par_triggered = false;
                    for i in 0..len {
                        let t0 =
                            (!par_triggered && i < 4 && len >= 32).then(std::time::Instant::now);
                        let item = self.heap.list(lid)[i];
                        let aid = self.expect_attrset(item, span, source_id)?;
                        if let Some(start) = t0 {
                            let sample_ns = start.elapsed().as_nanos() as u64;
                            if len >= 4096
                                || (sample_ns >= 8_000
                                    && Vm::should_parallel_force(len - i, sample_ns))
                            {
                                par_triggered = true;
                                let rest: Vec<Value> = self.heap.list(lid)[i + 1..].to_vec();
                                self.speculative_parallel_force_values(&rest, 16);
                            }
                        }
                        let n_val = self.heap.attrset_get(aid, name_sym).ok_or_else(|| {
                            EvalError::runtime(
                                RuntimeErrorKind::MissingAttribute,
                                "attribute 'name' missing in listToAttrs element",
                                source_id,
                                span,
                            )
                        })?;
                        let (key, _) = self.expect_string(n_val, span, source_id)?;
                        // Nix `listToAttrs` keeps the FIRST occurrence of duplicate names!
                        if !seen.insert(key) {
                            continue;
                        }
                        let v_val = self.heap.attrset_get(aid, value_sym).ok_or_else(|| {
                            EvalError::runtime(
                                RuntimeErrorKind::MissingAttribute,
                                "attribute 'value' missing in listToAttrs element",
                                source_id,
                                span,
                            )
                        })?;
                        let orig = self.attrset_origin(aid);
                        record_elem_origin(key, aid, orig, &entries);
                        entries.push(AttrEntry { key, value: v_val });
                    }
                }
                let res = self.heap.alloc_attrset(entries);
                if any_origin {
                    if is_uniform && let Some((_, sample_aid)) = uniform_origin {
                        self.record_attrset_origin(
                            res,
                            crate::vm::AttrSetOrigin::uniform_value_attr(sample_aid),
                        );
                    } else {
                        let slot = self.list_to_attrs_origins.len() as u32;
                        self.list_to_attrs_origins
                            .push(elem_origins.into_boxed_slice());
                        self.record_attrset_origin(
                            res,
                            crate::vm::AttrSetOrigin::per_key_value_attr(slot),
                        );
                    }
                }
                Ok(Value::attrset(res))
            }

            // --- AttrSets & Functions ---
            BuiltinId::AttrNames => {
                let aid = self.expect_attrset(args[0], span, source_id)?;
                let len = self.heap.attrset_len(aid);
                if len == 0 {
                    return Ok(self.empty_list_val());
                }
                // Sort directly by interned `&str` using pooled scratch buffers — zero heap allocs!
                let mut keys = self.take_scratch_keys(len);
                keys.extend_from_slice(self.heap.attrset_keys(aid));
                let interner = &self.interner;
                keys.sort_unstable_by(|&a, &b| interner.resolve(a).cmp(interner.resolve(b)));
                let mut vals = self.take_scratch_vals(len);
                for &k in &keys {
                    vals.push(Value::string_plain(k));
                }
                let res = Value::list(self.heap.alloc_list(&vals));
                self.return_scratch_vals(vals);
                self.return_scratch_keys(keys);
                Ok(res)
            }
            BuiltinId::AttrValues => {
                let aid = self.expect_attrset(args[0], span, source_id)?;
                let len = self.heap.attrset_len(aid);
                if len == 0 {
                    return Ok(self.empty_list_val());
                }
                // Sort `(StringId, Value)` directly by `&str` — zero `String` allocations!
                let mut pairs: Vec<(StringId, Value)> = self
                    .heap
                    .attrset_keys(aid)
                    .iter()
                    .copied()
                    .zip(self.heap.attrset_values(aid).iter().copied())
                    .collect();
                let interner = &self.interner;
                pairs.sort_unstable_by(|&(a, _), &(b, _)| {
                    interner.resolve(a).cmp(interner.resolve(b))
                });
                let mut vals = self.take_scratch_vals(len);
                for (_, v) in pairs {
                    vals.push(v);
                }
                let res = Value::list(self.heap.alloc_list(&vals));
                self.return_scratch_vals(vals);
                Ok(res)
            }
            BuiltinId::GetAttr => {
                let (key, _) = self.expect_string(args[0], span, source_id)?;
                let aid = self.expect_attrset(args[1], span, source_id)?;
                let val = self.heap.attrset_get(aid, key).ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::MissingAttribute,
                        format!("attribute '{}' missing", self.interner.resolve(key)),
                        source_id,
                        span,
                    )
                })?;
                self.force(val)
            }
            BuiltinId::HasAttr => {
                let (key, _) = self.expect_string(args[0], span, source_id)?;
                let aid = self.expect_attrset(args[1], span, source_id)?;
                Ok(Value::bool(self.heap.attrset_contains_key(aid, key)))
            }
            BuiltinId::RemoveAttrs => {
                let aid = self.expect_attrset(args[0], span, source_id)?;
                let lid = self.expect_list(args[1], span, source_id)?;
                if self.heap.attrset_len(aid) == 0 || self.heap.list(lid).is_empty() {
                    return Ok(Value::attrset(aid));
                }
                let res = if let Some(cached) = self.remove_attrs_list_cache.get(&lid) {
                    self.heap.attrset_remove_sorted(aid, cached)
                } else {
                    let len = self.heap.list(lid).len();
                    let mut remove_syms = self.take_scratch_keys(len);
                    for i in 0..len {
                        let rv = self.heap.list(lid)[i];
                        let (k, _) = self.expect_string(rv, span, source_id)?;
                        remove_syms.push(k);
                    }
                    remove_syms.sort_unstable();
                    remove_syms.dedup();
                    let res = self.heap.attrset_remove_sorted(aid, &remove_syms);
                    if len >= 4 {
                        self.remove_attrs_list_cache
                            .insert(lid, remove_syms.as_slice().into());
                    }
                    self.return_scratch_keys(remove_syms);
                    res
                };
                if res != aid && self.has_attrset_origin(aid) {
                    self.record_attrset_origin(res, crate::vm::AttrSetOrigin::derived(aid));
                }
                Ok(Value::attrset(res))
            }
            BuiltinId::IntersectAttrs => {
                let a = self.expect_attrset(args[0], span, source_id)?;
                let b = self.expect_attrset(args[1], span, source_id)?;
                let res = self.heap.attrset_intersect(a, b);
                if res != b && self.has_attrset_origin(b) {
                    self.record_attrset_origin(res, crate::vm::AttrSetOrigin::derived(b));
                }
                Ok(Value::attrset(res))
            }
            BuiltinId::MapAttrs => {
                let func = args[0];
                let aid = self.expect_attrset(args[1], span, source_id)?;
                // Reuse the exact immutable `ArenaSlice<StringId>` — ZERO key copy, ZERO orig_vals copy!
                let keys_slice = self.heap.attrset_keys_slice(aid);
                let len = keys_slice.len();
                if len == 0 {
                    return Ok(self.empty_attrset_val());
                }
                let mut new_vals = self.take_scratch_vals(len);
                for i in 0..len {
                    let key = self.heap.attrset_keys(aid)[i];
                    let val = self.heap.attrset_values(aid)[i];
                    let key_val = Value::string_plain(key);
                    let thunk = self.make_call2_thunk(func, key_val, val, span, source_id);
                    new_vals.push(thunk);
                }
                let res = Value::attrset(self.heap.alloc_attrset_with_keys(keys_slice, &new_vals));
                self.return_scratch_vals(new_vals);
                Ok(res)
            }
            BuiltinId::FunctionArgs => {
                let f = self.force(args[0])?;
                match f.tag() {
                    ValueTag::Closure => {
                        let cid = f.as_closure().unwrap();
                        let chunk_id = self.heap.closure_chunk(cid);
                        if let Some(&cached_aid) = self.function_args_cache.get(&chunk_id) {
                            return Ok(Value::attrset(cached_aid));
                        }
                        let res_aid = match &self.chunks[chunk_id as usize].param {
                            Some(ParamSpec::Pattern { formals, .. }) => {
                                let entries: Vec<AttrEntry> = formals
                                    .iter()
                                    .map(|fp| AttrEntry {
                                        key: fp.name,
                                        value: Value::bool(fp.has_default),
                                    })
                                    .collect();
                                let aid = self.heap.alloc_attrset(entries);
                                self.record_attrset_origin(
                                    aid,
                                    crate::vm::AttrSetOrigin::function_args(chunk_id),
                                );
                                self.function_args_cache.insert(chunk_id, aid);
                                aid
                            }
                            _ => return Ok(self.empty_attrset_val()),
                        };
                        Ok(Value::attrset(res_aid))
                    }
                    ValueTag::Builtin => {
                        if let Some((bid, _)) = self.heap.resolve_builtin(f)
                            && bid == BuiltinId::Derivation as u16
                        {
                            let aid = self.heap.alloc_attrset_sorted(&[AttrEntry {
                                key: self.syms.outputs,
                                value: Value::bool(true),
                            }]);
                            Ok(Value::attrset(aid))
                        } else {
                            Ok(self.empty_attrset_val())
                        }
                    }
                    ValueTag::AttrSet => {
                        let aid = f.as_attrset().unwrap();
                        if let Some(functor) = self.heap.attrset_get(aid, self.syms.functor) {
                            let applied = self.call_value(functor, f, span, source_id)?;
                            self.exec_builtin(BuiltinId::FunctionArgs, &[applied], span, source_id)
                        } else {
                            Err(self.type_err("a function", f, span, source_id))
                        }
                    }
                    _ => Err(self.type_err("a function", f, span, source_id)),
                }
            }
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    fn exec_builtin_strings_and_formats(
        &mut self,
        id: BuiltinId,
        args: &[Value],
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        match id {
            // --- Strings, regex, versions, contexts ---
            BuiltinId::StringLength => {
                let v = self.force(args[0])?;
                if let Some((s, _)) = self.heap.get_str(v, &self.interner) {
                    return Ok(self.heap.make_int(s.len() as i64));
                }
                let (s, _) = self.coerce_to_string(v, false, span, source_id)?;
                Ok(self.heap.make_int(s.len() as i64))
            }
            BuiltinId::Substring => {
                self.exec_builtin_substring(args[0], args[1], args[2], span, source_id)
            }
            BuiltinId::ConcatStringsSep => {
                self.exec_builtin_concat_strings_sep(args[0], args[1], span, source_id)
            }
            BuiltinId::ReplaceStrings => {
                let from_lid = self.expect_list(args[0], span, source_id)?;
                let to_lid = self.expect_list(args[1], span, source_id)?;
                let (input, mut ctx) = self.expect_string_owned(args[2], span, source_id)?;

                let from_vals: Vec<Value> = self.heap.list(from_lid).to_vec();
                let to_vals: Vec<Value> = self.heap.list(to_lid).to_vec();
                if from_vals.len() != to_vals.len() {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        "'from' and 'to' arguments to 'replaceStrings' have different lengths",
                        source_id,
                        span,
                    ));
                }
                let mut from_strs = Vec::with_capacity(from_vals.len());
                for fv in from_vals {
                    let (s, _) = self.expect_string_owned(fv, span, source_id)?;
                    from_strs.push(s);
                }
                // `to` elements are evaluated lazily ONLY when their matching `from` entry fires!
                let mut to_cache: Vec<Option<(String, u32)>> = vec![None; to_vals.len()];

                // Exact Nix `replaceStrings` greedy left-to-right scan (including empty pattern!).
                let mut out = String::with_capacity(input.len());
                let mut pos = 0;
                while pos <= input.len() {
                    let mut matched = false;
                    for (idx, pat) in from_strs.iter().enumerate() {
                        if input[pos..].starts_with(pat.as_str()) {
                            if to_cache[idx].is_none() {
                                let (rep, rctx) =
                                    self.expect_string_owned(to_vals[idx], span, source_id)?;
                                to_cache[idx] = Some((rep, rctx));
                            }
                            let (rep, rctx) = to_cache[idx].as_ref().unwrap();
                            out.push_str(rep);
                            ctx = self.heap.contexts.merge(ctx, *rctx);
                            if pat.is_empty() {
                                if pos < input.len() {
                                    let ch = input[pos..].chars().next().unwrap();
                                    out.push(ch);
                                    pos += ch.len_utf8();
                                } else {
                                    pos += 1;
                                }
                            } else {
                                pos += pat.len();
                            }
                            matched = true;
                            break;
                        }
                    }
                    if !matched {
                        if pos < input.len() {
                            let ch = input[pos..].chars().next().unwrap();
                            out.push(ch);
                            pos += ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                }
                Ok(self.heap.make_str(&out, ctx, &self.interner))
            }
            BuiltinId::Match => {
                let (pat_sid, _) = self.expect_string(args[0], span, source_id)?;
                let text_val = self.expect_string_val(args[1], span, source_id)?;
                let (text_ref, ctx) = self.heap.get_str(text_val, &self.interner).unwrap();
                // Hot NixOS/nixpkgs fast paths (300k+ calls per NixOS config in `lib/options.nix`
                // and `lib/strings.nix` — zero regex engine, zero HashMap lookup, zero allocation!):
                if pat_sid == self.syms.pat_nix_ident {
                    let bytes = text_ref.as_bytes();
                    let ok = !bytes.is_empty()
                        && (bytes[0].is_ascii_alphabetic() || bytes[0] == b'_')
                        && bytes[1..].iter().all(|&b| {
                            b.is_ascii_alphanumeric() || matches!(b, b'_' | b'\'' | b'-')
                        });
                    return Ok(if ok {
                        self.empty_list_val()
                    } else {
                        Value::null()
                    });
                }
                if pat_sid == self.syms.pat_angle_placeholder {
                    let bytes = text_ref.as_bytes();
                    if bytes.len() >= 2
                        && bytes[0] == b'<'
                        && bytes[bytes.len() - 1] == b'>'
                        && !bytes[1..bytes.len() - 1].contains(&b'\n')
                    {
                        let inner_owned = text_ref[1..text_ref.len() - 1].to_owned();
                        let inner_val = self.heap.make_str(&inner_owned, ctx, &self.interner);
                        return Ok(Value::list(self.heap.alloc_list(&[inner_val])));
                    }
                    return Ok(Value::null());
                }
                if !self.regex_cache.contains_key(&(pat_sid, true)) {
                    let pat = self.interner.resolve(pat_sid);
                    let anchored = format!("^(?:{pat})$");
                    let compiled = Regex::new(&anchored).map_err(|e| {
                        EvalError::runtime(
                            RuntimeErrorKind::Other,
                            format!("invalid regular expression '{pat}': {e}"),
                            source_id,
                            span,
                        )
                    })?;
                    self.regex_cache
                        .insert((pat_sid, true), std::sync::Arc::new(compiled));
                }
                let re = &self.regex_cache[&(pat_sid, true)];
                // Zero-capture regex fast path: use SIMD DFA `is_match` + singleton `[]`!
                if re.captures_len() == 1 {
                    let (text_ref, _) = self.heap.get_str(text_val, &self.interner).unwrap();
                    return Ok(if re.is_match(text_ref) {
                        self.empty_list_val()
                    } else {
                        Value::null()
                    });
                }
                let re = std::sync::Arc::clone(re);
                let matched_ranges: Option<Vec<Option<(usize, usize)>>> = {
                    let (text_ref, _) = self.heap.get_str(text_val, &self.interner).unwrap();
                    re.captures(text_ref).map(|caps| {
                        (1..caps.len())
                            .map(|i| caps.get(i).map(|m| (m.start(), m.end())))
                            .collect()
                    })
                };
                if let Some(ranges) = matched_ranges {
                    let text_owned = self
                        .heap
                        .get_str(text_val, &self.interner)
                        .unwrap()
                        .0
                        .to_owned();
                    let mut groups = Vec::with_capacity(ranges.len());
                    for r in ranges {
                        match r {
                            Some((s, e)) => {
                                groups.push(self.heap.make_str(
                                    &text_owned[s..e],
                                    ctx,
                                    &self.interner,
                                ));
                            }
                            None => groups.push(Value::null()),
                        }
                    }
                    Ok(Value::list(self.heap.alloc_list(&groups)))
                } else {
                    Ok(Value::null())
                }
            }
            BuiltinId::Split => {
                let (pat_sid, _) = self.expect_string(args[0], span, source_id)?;
                let (text, ctx) = self.expect_string_owned(args[1], span, source_id)?;
                let re = if let Some(cached) = self.regex_cache.get(&(pat_sid, false)) {
                    std::sync::Arc::clone(cached)
                } else {
                    let pat = self.interner.resolve(pat_sid);
                    let compiled = Regex::new(pat).map_err(|e| {
                        EvalError::runtime(
                            RuntimeErrorKind::Other,
                            format!("invalid regular expression '{pat}': {e}"),
                            source_id,
                            span,
                        )
                    })?;
                    let arc = std::sync::Arc::new(compiled);
                    self.regex_cache
                        .insert((pat_sid, false), std::sync::Arc::clone(&arc));
                    arc
                };
                let mut out = Vec::new();
                let mut last_end = 0usize;
                let mut last_was_nonempty_at_end = false;
                for caps in re.captures_iter(&text) {
                    let whole = caps.get(0).unwrap();
                    out.push(self.heap.make_str(
                        &text[last_end..whole.start()],
                        ctx,
                        &self.interner,
                    ));
                    let mut groups = Vec::with_capacity(caps.len().saturating_sub(1));
                    for i in 1..caps.len() {
                        match caps.get(i) {
                            Some(m) => {
                                groups.push(self.heap.make_str(m.as_str(), ctx, &self.interner));
                            }
                            None => groups.push(Value::null()),
                        }
                    }
                    out.push(Value::list(self.heap.alloc_list(&groups)));
                    last_was_nonempty_at_end =
                        whole.start() < whole.end() && whole.end() == text.len();
                    last_end = whole.end();
                }
                // Match POSIX/C++ `std::regex_iterator` trailing zero-width match at end of string
                // immediately following a non-empty match (e.g. `builtins.split "(.*)" "abc"`).
                if last_was_nonempty_at_end && let Some(caps) = re.captures(&text[text.len()..]) {
                    let empty_sid = self.interner.intern("");
                    out.push(self.heap.make_string(empty_sid, ctx));
                    let mut groups = Vec::with_capacity(caps.len().saturating_sub(1));
                    for i in 1..caps.len() {
                        match caps.get(i) {
                            Some(m) => {
                                groups.push(self.heap.make_str(m.as_str(), ctx, &self.interner));
                            }
                            None => groups.push(Value::null()),
                        }
                    }
                    out.push(Value::list(self.heap.alloc_list(&groups)));
                }
                out.push(self.heap.make_str(&text[last_end..], ctx, &self.interner));
                Ok(Value::list(self.heap.alloc_list(&out)))
            }
            BuiltinId::ToString => {
                let (s, ctx) = self.coerce_to_string(args[0], true, span, source_id)?;
                Ok(self.heap.make_str(&s, ctx, &self.interner))
            }
            BuiltinId::HashString => {
                let (algo, _) = self.expect_string_owned(args[0], span, source_id)?;
                let (data, _) = self.expect_string_owned(args[1], span, source_id)?;
                let hex = match algo.as_str() {
                    "md5" => md5_hex(data.as_bytes()),
                    "sha1" => sha1_hex(data.as_bytes()),
                    "sha256" => sha256_hex(data.as_bytes()),
                    "sha512" => sha512_hex(data.as_bytes()),
                    other => {
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::Other,
                            format!("unknown hash algorithm '{other}'"),
                            source_id,
                            span,
                        ));
                    }
                };
                Ok(Value::string_plain(self.interner.intern(&hex)))
            }
            BuiltinId::HashFile => {
                let (algo, _) = self.expect_string_owned(args[0], span, source_id)?;
                let path = self.extract_fs_path(args[1], span, source_id)?;
                let bytes = self.vfs_read_bytes(&path).map_err(|e| {
                    EvalError::runtime(
                        RuntimeErrorKind::IoError,
                        format!("reading '{}': {e}", path.display()),
                        source_id,
                        span,
                    )
                })?;
                let hex = match algo.as_str() {
                    "md5" => md5_hex(&bytes),
                    "sha1" => sha1_hex(&bytes),
                    "sha256" => sha256_hex(&bytes),
                    "sha512" => sha512_hex(&bytes),
                    other => {
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::Other,
                            format!("unknown hash algorithm '{other}'"),
                            source_id,
                            span,
                        ));
                    }
                };
                Ok(Value::string_plain(self.interner.intern(&hex)))
            }
            BuiltinId::ParseDrvName => {
                let (s, _) = self.expect_string_owned(args[0], span, source_id)?;
                let (name, version) = parse_drv_name(&s);
                let n_sid = self.interner.intern(&name);
                let v_sid = self.interner.intern(&version);
                let set = self.heap.alloc_attrset(vec![
                    AttrEntry {
                        key: self.interner.intern("name"),
                        value: Value::string_plain(n_sid),
                    },
                    AttrEntry {
                        key: self.interner.intern("version"),
                        value: Value::string_plain(v_sid),
                    },
                ]);
                Ok(Value::attrset(set))
            }
            BuiltinId::CompareVersions => {
                let (a, _) = self.expect_string_owned(args[0], span, source_id)?;
                let (b, _) = self.expect_string_owned(args[1], span, source_id)?;
                Ok(Value::int_inline(compare_versions(&a, &b)))
            }
            BuiltinId::SplitVersion => {
                let (s, _) = self.expect_string_owned(args[0], span, source_id)?;
                let parts: Vec<Value> = split_version(&s)
                    .into_iter()
                    .map(|p| Value::string_plain(self.interner.intern(&p)))
                    .collect();
                Ok(Value::list(self.heap.alloc_list(&parts)))
            }
            BuiltinId::BaseNameOf => {
                // Nix `baseNameOf` coerces with `copyToStore = false` and does NOT strip trailing `/`.
                let (s, ctx) =
                    self.coerce_to_string_opts(args[0], false, false, span, source_id)?;
                let base = match s.rfind('/') {
                    Some(idx) => &s[idx + 1..],
                    None => s.as_str(),
                };
                let sid = self.interner.intern(base);
                Ok(self.heap.make_string(sid, ctx))
            }
            BuiltinId::DirOf => {
                let v = self.force(args[0])?;
                if let Some(pid) = v.as_path() {
                    let p = self.heap.path(pid).to_owned();
                    let dir = dir_of_str(&p);
                    let new_pid = self.heap.alloc_path(&dir);
                    Ok(Value::path(new_pid))
                } else {
                    let (s, ctx) = self.coerce_to_string(v, false, span, source_id)?;
                    let dir = dir_of_str(&s);
                    let sid = self.interner.intern(&dir);
                    Ok(self.heap.make_string(sid, ctx))
                }
            }
            BuiltinId::UnsafeDiscardStringContext => {
                let v = self.force(args[0])?;
                if let Some(res) = self.heap.with_string_ctx(v, 0) {
                    Ok(res)
                } else {
                    let (s, _) = self.coerce_to_string(v, false, span, source_id)?;
                    Ok(self.heap.make_str(&s, 0, &self.interner))
                }
            }
            BuiltinId::UnsafeDiscardOutputDependency => {
                let (s, ctx) = self.coerce_to_string(args[0], false, span, source_id)?;
                let new_elems: BTreeSet<ContextElement> = self
                    .heap
                    .contexts
                    .get(ctx)
                    .iter()
                    .map(|&e| match e {
                        ContextElement::DrvOutput { drv_path, .. }
                        | ContextElement::AllDrvOutputs(drv_path) => {
                            ContextElement::Plain(drv_path)
                        }
                        other => other,
                    })
                    .collect();
                let new_ctx = self.heap.contexts.intern(new_elems);
                Ok(self.heap.make_str(&s, new_ctx, &self.interner))
            }
            BuiltinId::HasContext => {
                let sv = self.expect_string_val(args[0], span, source_id)?;
                let (_, ctx) = self.heap.get_str(sv, &self.interner).unwrap();
                Ok(Value::bool(ctx != 0))
            }
            BuiltinId::GetContext => {
                let sv = self.expect_string_val(args[0], span, source_id)?;
                let (_, ctx) = self.heap.get_str(sv, &self.interner).unwrap();
                let elems = self.heap.contexts.get(ctx).to_vec();
                let mut by_path: BTreeMap<StringId, (bool, bool, Vec<StringId>)> = BTreeMap::new();
                for elem in elems {
                    match elem {
                        ContextElement::Plain(p) => {
                            by_path.entry(p).or_insert((false, false, Vec::new())).0 = true;
                        }
                        ContextElement::AllDrvOutputs(p) => {
                            by_path.entry(p).or_insert((false, false, Vec::new())).1 = true;
                        }
                        ContextElement::DrvOutput { drv_path, output } => {
                            by_path
                                .entry(drv_path)
                                .or_insert((false, false, Vec::new()))
                                .2
                                .push(output);
                        }
                    }
                }
                let path_sym = self.interner.intern("path");
                let all_out_sym = self.interner.intern("allOutputs");
                let outputs_sym = self.interner.intern("outputs");
                let mut entries = Vec::with_capacity(by_path.len());
                for (p, (has_path, all_out, outs)) in by_path {
                    let mut sub = Vec::new();
                    if has_path {
                        sub.push(AttrEntry {
                            key: path_sym,
                            value: Value::bool(true),
                        });
                    }
                    if all_out {
                        sub.push(AttrEntry {
                            key: all_out_sym,
                            value: Value::bool(true),
                        });
                    }
                    if !outs.is_empty() {
                        let mut sorted_outs = outs;
                        sorted_outs.sort_by(|a, b| {
                            self.interner.resolve(*a).cmp(self.interner.resolve(*b))
                        });
                        let out_vals: Vec<Value> =
                            sorted_outs.into_iter().map(Value::string_plain).collect();
                        sub.push(AttrEntry {
                            key: outputs_sym,
                            value: Value::list(self.heap.alloc_list(&out_vals)),
                        });
                    }
                    entries.push(AttrEntry {
                        key: p,
                        value: Value::attrset(self.heap.alloc_attrset(sub)),
                    });
                }
                Ok(Value::attrset(self.heap.alloc_attrset(entries)))
            }
            BuiltinId::AppendContext => {
                let sv = self.expect_string_val(args[0], span, source_id)?;
                let (_, cur_ctx) = self.heap.get_str(sv, &self.interner).unwrap();
                let aid = self.expect_attrset(args[1], span, source_id)?;
                let mut elems: BTreeSet<ContextElement> =
                    self.heap.contexts.get(cur_ctx).iter().copied().collect();
                let path_sym = self.interner.intern("path");
                let all_out_sym = self.interner.intern("allOutputs");
                let outputs_sym = self.interner.intern("outputs");

                for entry in self.heap.attrset_entries_vec(aid) {
                    let sub_aid = self.expect_attrset(entry.value, span, source_id)?;
                    if let Some(pv) = self.heap.attrset_get(sub_aid, path_sym)
                        && self.expect_bool(pv, span, source_id)?
                    {
                        elems.insert(ContextElement::Plain(entry.key));
                    }
                    if let Some(av) = self.heap.attrset_get(sub_aid, all_out_sym)
                        && self.expect_bool(av, span, source_id)?
                    {
                        elems.insert(ContextElement::AllDrvOutputs(entry.key));
                    }
                    if let Some(ov) = self.heap.attrset_get(sub_aid, outputs_sym) {
                        let lid = self.expect_list(ov, span, source_id)?;
                        for item in self.heap.list(lid).to_vec() {
                            let (out_sym, _) = self.expect_string(item, span, source_id)?;
                            elems.insert(ContextElement::DrvOutput {
                                drv_path: entry.key,
                                output: out_sym,
                            });
                        }
                    }
                }
                let new_ctx = self.heap.contexts.intern(elems);
                Ok(self.heap.with_string_ctx(sv, new_ctx).unwrap())
            }
            BuiltinId::Placeholder => {
                let (out_name, _) = self.expect_string_owned(args[0], span, source_id)?;
                let ph = compute_placeholder(&out_name);
                Ok(Value::string_plain(self.interner.intern(&ph)))
            }
            BuiltinId::AddDrvOutputDependencies => {
                let sv = self.expect_string_val(args[0], span, source_id)?;
                let (_, ctx) = self.heap.get_str(sv, &self.interner).unwrap();
                let elems = self.heap.contexts.get(ctx);
                if elems.len() != 1 {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        "builtins.addDrvOutputDependencies requires a string with a single context element",
                        source_id,
                        span,
                    ));
                }
                let only = *elems.iter().next().unwrap();
                let drv_path = match only {
                    ContextElement::Plain(p) if self.interner.resolve(p).ends_with(".drv") => p,
                    ContextElement::AllDrvOutputs(p) => p,
                    _ => {
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::Other,
                            "builtins.addDrvOutputDependencies requires a single derivation path context",
                            source_id,
                            span,
                        ));
                    }
                };
                let mut new_elems = BTreeSet::new();
                new_elems.insert(ContextElement::AllDrvOutputs(drv_path));
                let new_ctx = self.heap.contexts.intern(new_elems);
                Ok(self.heap.with_string_ctx(sv, new_ctx).unwrap())
            }

            // --- JSON & XML ---
            BuiltinId::ToJSON => {
                let (jv, ctx) = value_to_json(self, args[0], span, source_id)?;
                let s = serde_json::to_string(&jv).map_err(|e| {
                    EvalError::runtime(RuntimeErrorKind::Other, e.to_string(), source_id, span)
                })?;
                Ok(self.heap.make_str(&s, ctx, &self.interner))
            }
            BuiltinId::FromJSON => {
                let (s, _) = self.expect_string_owned(args[0], span, source_id)?;
                let cache_key = if s.len() >= 256 {
                    use std::hash::{Hash, Hasher};
                    let mut h = jix_arena::FxHasher::default();
                    s.hash(&mut h);
                    let k = (1u8, s.len(), h.finish());
                    if let Some(&cached) = self.parsed_data_cache.get(&k) {
                        return Ok(cached);
                    }
                    Some(k)
                } else {
                    None
                };
                let jv: serde_json::Value = serde_json::from_str(&s).map_err(|e| {
                    EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("invalid JSON: {e}"),
                        source_id,
                        span,
                    )
                })?;
                let val = json_to_value(self, &jv);
                if let Some(k) = cache_key {
                    self.parsed_data_cache.insert(k, val);
                }
                Ok(val)
            }
            BuiltinId::ToXML => {
                let (xml, ctx) = value_to_xml(self, args[0], span, source_id)?;
                Ok(self.heap.make_str(&xml, ctx, &self.interner))
            }
            BuiltinId::FromTOML => {
                let (s, _) = self.expect_string_owned(args[0], span, source_id)?;
                let cache_key = if s.len() >= 256 {
                    use std::hash::{Hash, Hasher};
                    let mut h = jix_arena::FxHasher::default();
                    s.hash(&mut h);
                    let k = (2u8, s.len(), h.finish());
                    if let Some(&cached) = self.parsed_data_cache.get(&k) {
                        return Ok(cached);
                    }
                    Some(k)
                } else {
                    None
                };
                let val = crate::toml::parse_toml_to_value(&s, &mut self.heap, &self.interner)
                    .map_err(|e| {
                        EvalError::runtime(
                            RuntimeErrorKind::Other,
                            format!("invalid TOML: {e}"),
                            source_id,
                            span,
                        )
                    })?;
                if let Some(k) = cache_key {
                    self.parsed_data_cache.insert(k, val);
                }
                Ok(val)
            }
            BuiltinId::ConvertHash => {
                let aid = self.expect_attrset(args[0], span, source_id)?;
                let hash_sym = self.interner.intern("hash");
                let algo_sym = self.interner.intern("hashAlgo");
                let fmt_sym = self.interner.intern("toHashFormat");
                let hv = self.heap.attrset_get(aid, hash_sym).ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::MissingAttribute,
                        "attribute 'hash' missing in builtins.convertHash",
                        source_id,
                        span,
                    )
                })?;
                let fv = self.heap.attrset_get(aid, fmt_sym).ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::MissingAttribute,
                        "attribute 'toHashFormat' missing in builtins.convertHash",
                        source_id,
                        span,
                    )
                })?;
                let (raw_hash, _) = self.expect_string_owned(hv, span, source_id)?;
                let (to_fmt, _) = self.expect_string_owned(fv, span, source_id)?;
                let algo_opt = if let Some(av) = self.heap.attrset_get(aid, algo_sym) {
                    let av = self.force(av)?;
                    if av.is_null() {
                        None
                    } else {
                        let (a, _) = self.expect_string_owned(av, span, source_id)?;
                        Some(a)
                    }
                } else {
                    None
                };
                let converted = crate::nar::convert_hash(&raw_hash, algo_opt.as_deref(), &to_fmt)
                    .map_err(|msg| {
                    EvalError::runtime(RuntimeErrorKind::Other, msg, source_id, span)
                })?;
                Ok(Value::string_plain(self.interner.intern(&converted)))
            }
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    fn exec_builtin_io_and_flakes(
        &mut self,
        id: BuiltinId,
        args: &[Value],
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        match id {
            // --- Files / Paths / Imports ---
            BuiltinId::Import => {
                let path = self.extract_fs_path(args[0], span, source_id)?;
                self.import_file(&path, &[], span, source_id)
            }
            BuiltinId::ScopedImport => {
                let scope_aid = self.expect_attrset(args[0], span, source_id)?;
                let extra: Vec<(StringId, Value)> = self
                    .heap
                    .attrset_keys(scope_aid)
                    .iter()
                    .zip(self.heap.attrset_values(scope_aid).iter())
                    .map(|(&k, &v)| (k, v))
                    .collect();
                let path = self.extract_fs_path(args[1], span, source_id)?;
                self.import_file(&path, &extra, span, source_id)
            }
            BuiltinId::PathExists => {
                let path = self.extract_fs_path(args[0], span, source_id)?;
                if self.pure_eval && !self.allow_impure && !self.is_path_allowed_in_pure_eval(&path)
                {
                    return Ok(Value::bool(false));
                }
                self.record_local_dep(&path, Some(source_id));
                Ok(Value::bool(self.vfs_path_exists(&path)))
            }
            BuiltinId::ReadFile => {
                let path = self.extract_fs_path(args[0], span, source_id)?;
                self.record_local_dep(&path, Some(source_id));
                let text = self.vfs_read_to_string(&path).map_err(|e| {
                    EvalError::runtime(
                        RuntimeErrorKind::IoError,
                        format!("reading '{}': {e}", path.display()),
                        source_id,
                        span,
                    )
                })?;
                Ok(self.heap.make_str(&text, 0, &self.interner))
            }
            BuiltinId::ReadDir => {
                let t_rd = std::time::Instant::now();
                let path = self.extract_fs_path(args[0], span, source_id)?;
                self.record_local_dep(&path, Some(source_id));
                let path_str = path.to_string_lossy();
                let is_store_dir = path_str.starts_with("/nix/store/");

                enum ReadDirMode<'p> {
                    PendingFiltered(Vec<(String, String)>),
                    PendingUnfiltered,
                    Regular(Cow<'p, Path>),
                }
                let mode = match self.resolve_store_path(&path) {
                    ResolvedStorePath::FilteredOut => {
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::IoError,
                            format!(
                                "reading directory '{}': No such file or directory",
                                path.display()
                            ),
                            source_id,
                            span,
                        ));
                    }
                    ResolvedStorePath::Pending {
                        host_path,
                        allowed: Some(allow_set),
                    } => {
                        let raw = crate::vm::read_dir_entries_filtered(&host_path, Some(allow_set))
                            .map_err(|e| {
                                EvalError::runtime(
                                    RuntimeErrorKind::IoError,
                                    format!("reading directory '{}': {e}", path.display()),
                                    source_id,
                                    span,
                                )
                            })?;
                        ReadDirMode::PendingFiltered(raw)
                    }
                    ResolvedStorePath::Pending {
                        host_path: _,
                        allowed: None,
                    } => ReadDirMode::PendingUnfiltered,
                    ResolvedStorePath::VirtualMount(host) => ReadDirMode::Regular(Cow::Owned(host)),
                    ResolvedStorePath::Direct(p) => ReadDirMode::Regular(Cow::Borrowed(p)),
                };

                let mut entries = match mode {
                    ReadDirMode::PendingFiltered(raw_entries) => {
                        let mut out = Vec::with_capacity(raw_entries.len());
                        for (name, kind) in raw_entries {
                            let kind_sym = match kind.as_str() {
                                "directory" => self.syms.dir_directory,
                                "regular" => self.syms.dir_regular,
                                "symlink" => self.syms.dir_symlink,
                                _ => self.syms.dir_unknown,
                            };
                            out.push(AttrEntry {
                                key: self.interner.intern(&name),
                                value: Value::string_plain(kind_sym),
                            });
                        }
                        out
                    }
                    ReadDirMode::PendingUnfiltered => {
                        let raw_entries = self.vfs_read_dir(&path).map_err(|e| {
                            EvalError::runtime(
                                RuntimeErrorKind::IoError,
                                format!("reading directory '{}': {e}", path.display()),
                                source_id,
                                span,
                            )
                        })?;
                        let mut out = Vec::with_capacity(raw_entries.len());
                        for (name, kind) in raw_entries {
                            let kind_sym = match kind.as_str() {
                                "directory" => self.syms.dir_directory,
                                "regular" => self.syms.dir_regular,
                                "symlink" => self.syms.dir_symlink,
                                _ => self.syms.dir_unknown,
                            };
                            out.push(AttrEntry {
                                key: self.interner.intern(&name),
                                value: Value::string_plain(kind_sym),
                            });
                        }
                        out
                    }
                    ReadDirMode::Regular(host_path) => {
                        // Bulk-preload all cached L1.5 `readDir` entries for this `/nix/store/<root>`
                        // in ONE B-tree range scan so 2,000+ `pkgs/by-name` queries hit RAM in ~30 ns!
                        if is_store_dir
                            && self.l15_reader.is_some()
                            && !self.readdir_cache.contains_key(&path)
                            && let Some(store_root) = jix_cache::immutable_store_root(&path)
                            && self.l15_preloaded_rd_roots.insert(store_root.clone())
                        {
                            let bulk = self
                                .l15_reader
                                .as_ref()
                                .unwrap()
                                .preload_readdir_prefix(&store_root);
                            for (dir_k, raw_entries) in bulk {
                                let p = PathBuf::from(dir_k);
                                self.l15_known_rd_dirs.insert(p.clone());
                                if !self.readdir_cache.contains_key(&p) {
                                    let mut interned = Vec::with_capacity(raw_entries.len());
                                    for (name, kind_u8) in raw_entries {
                                        let kind_sym = match kind_u8 {
                                            jix_cache::DIR_KIND_DIRECTORY => {
                                                self.syms.dir_directory
                                            }
                                            jix_cache::DIR_KIND_REGULAR => self.syms.dir_regular,
                                            jix_cache::DIR_KIND_SYMLINK => self.syms.dir_symlink,
                                            _ => self.syms.dir_unknown,
                                        };
                                        interned.push((self.interner.intern(&name), kind_sym));
                                    }
                                    self.readdir_cache.insert(p, interned);
                                }
                            }
                        }

                        // Persistent in-memory cache hit (populated by L1.5 bulk preload or parallel shard prefetch).
                        if is_store_dir && let Some(cached) = self.readdir_cache.get(&path) {
                            if let Some(ref mut vfs) = self.vfs_trace {
                                vfs.record_immutable_store_dir(&path);
                            }
                            let from_l15 = self.l15_known_rd_dirs.contains(&path);
                            if from_l15 {
                                self.profile.l15_rd_hits += 1;
                            }
                            let record_l15 = self.l15_reader.is_some() && !from_l15;
                            let mut l15_items = if record_l15 {
                                Vec::with_capacity(cached.len())
                            } else {
                                Vec::new()
                            };
                            let mut out = Vec::with_capacity(cached.len());
                            for &(key, kind_sym) in cached {
                                if record_l15 {
                                    let kind_u8 = if kind_sym == self.syms.dir_directory {
                                        jix_cache::DIR_KIND_DIRECTORY
                                    } else if kind_sym == self.syms.dir_regular {
                                        jix_cache::DIR_KIND_REGULAR
                                    } else if kind_sym == self.syms.dir_symlink {
                                        jix_cache::DIR_KIND_SYMLINK
                                    } else {
                                        jix_cache::DIR_KIND_UNKNOWN
                                    };
                                    l15_items
                                        .push((self.interner.resolve(key).to_owned(), kind_u8));
                                }
                                out.push(AttrEntry {
                                    key,
                                    value: Value::string_plain(kind_sym),
                                });
                            }
                            if record_l15 {
                                self.l15_known_rd_dirs.insert(path.clone());
                                self.l15_pending_rd.push((path_str.into_owned(), l15_items));
                            }
                            out
                        } else if is_store_dir
                            && let Some(ref reader) = self.l15_reader
                            && let Some(cached_entries) = reader.get_readdir(&path_str)
                        {
                            if let Some(ref mut vfs) = self.vfs_trace {
                                vfs.record_immutable_store_dir(&path);
                            }
                            self.profile.l15_rd_hits += 1;
                            let mut out = Vec::with_capacity(cached_entries.len());
                            for (name, kind_u8) in cached_entries {
                                let kind_sym = match kind_u8 {
                                    jix_cache::DIR_KIND_DIRECTORY => self.syms.dir_directory,
                                    jix_cache::DIR_KIND_REGULAR => self.syms.dir_regular,
                                    jix_cache::DIR_KIND_SYMLINK => self.syms.dir_symlink,
                                    _ => self.syms.dir_unknown,
                                };
                                out.push(AttrEntry {
                                    key: self.interner.intern(&name),
                                    value: Value::string_plain(kind_sym),
                                });
                            }
                            out
                        } else if self.vfs_trace.is_some() {
                            let raw_entries = self.vfs_read_dir(&path).map_err(|e| {
                                EvalError::runtime(
                                    RuntimeErrorKind::IoError,
                                    format!("reading directory '{}': {e}", path.display()),
                                    source_id,
                                    span,
                                )
                            })?;
                            let mut out = Vec::with_capacity(raw_entries.len());
                            let record_l15 = is_store_dir && self.l15_reader.is_some();
                            let mut l15_items = if record_l15 {
                                Vec::with_capacity(raw_entries.len())
                            } else {
                                Vec::new()
                            };
                            let mut subdirs: Vec<(PathBuf, PathBuf)> = Vec::new();
                            for (name, kind) in raw_entries {
                                let (kind_sym, kind_u8) = match kind.as_str() {
                                    "directory" => {
                                        if is_store_dir {
                                            subdirs.push((path.join(&name), host_path.join(&name)));
                                        }
                                        (self.syms.dir_directory, jix_cache::DIR_KIND_DIRECTORY)
                                    }
                                    "regular" => {
                                        (self.syms.dir_regular, jix_cache::DIR_KIND_REGULAR)
                                    }
                                    "symlink" => {
                                        (self.syms.dir_symlink, jix_cache::DIR_KIND_SYMLINK)
                                    }
                                    _ => (self.syms.dir_unknown, jix_cache::DIR_KIND_UNKNOWN),
                                };
                                out.push(AttrEntry {
                                    key: self.interner.intern(&name),
                                    value: Value::string_plain(kind_sym),
                                });
                                if record_l15 {
                                    l15_items.push((name, kind_u8));
                                }
                            }
                            if record_l15 {
                                self.l15_pending_rd.push((path_str.into_owned(), l15_items));
                            }
                            if is_store_dir && subdirs.len() >= 64 {
                                self.prefetch_store_subdirs_parallel(subdirs);
                            }
                            out
                        } else {
                            // Direct zero-String-alloc read_dir fast path for cold evaluation!
                            let rd = std::fs::read_dir(&*host_path).map_err(|e| {
                                EvalError::runtime(
                                    RuntimeErrorKind::IoError,
                                    format!("reading directory '{}': {e}", path.display()),
                                    source_id,
                                    span,
                                )
                            })?;
                            let mut out = Vec::with_capacity(32);
                            let record_l15 = is_store_dir && self.l15_reader.is_some();
                            let mut l15_items = Vec::new();
                            let mut subdirs: Vec<(PathBuf, PathBuf)> = Vec::new();
                            for entry in rd {
                                let entry = entry.map_err(|e| {
                                    EvalError::runtime(
                                        RuntimeErrorKind::IoError,
                                        format!("reading directory '{}': {e}", path.display()),
                                        source_id,
                                        span,
                                    )
                                })?;
                                let fname = entry.file_name();
                                let key = if let Some(s) = fname.to_str() {
                                    if record_l15 {
                                        l15_items.push((s.to_owned(), 0u8));
                                    }
                                    self.interner.intern(s)
                                } else {
                                    let lossy = fname.to_string_lossy();
                                    if record_l15 {
                                        l15_items.push((lossy.to_string(), 0u8));
                                    }
                                    self.interner.intern(&lossy)
                                };
                                let ft = entry.file_type().map_err(|e| {
                                    EvalError::runtime(
                                        RuntimeErrorKind::IoError,
                                        format!("reading directory '{}': {e}", path.display()),
                                        source_id,
                                        span,
                                    )
                                })?;
                                let (kind_sym, kind_u8) = if ft.is_dir() {
                                    if is_store_dir {
                                        subdirs.push((path.join(&fname), host_path.join(&fname)));
                                    }
                                    (self.syms.dir_directory, jix_cache::DIR_KIND_DIRECTORY)
                                } else if ft.is_symlink() {
                                    (self.syms.dir_symlink, jix_cache::DIR_KIND_SYMLINK)
                                } else if ft.is_file() {
                                    (self.syms.dir_regular, jix_cache::DIR_KIND_REGULAR)
                                } else {
                                    (self.syms.dir_unknown, jix_cache::DIR_KIND_UNKNOWN)
                                };
                                if let Some(last) = l15_items.last_mut() {
                                    last.1 = kind_u8;
                                }
                                out.push(AttrEntry {
                                    key,
                                    value: Value::string_plain(kind_sym),
                                });
                            }
                            if record_l15 {
                                self.l15_pending_rd.push((path_str.into_owned(), l15_items));
                            }
                            if is_store_dir && subdirs.len() >= 64 {
                                self.prefetch_store_subdirs_parallel(subdirs);
                            }
                            out
                        }
                    }
                };
                entries.sort_unstable_by_key(|e| e.key);
                let res = Ok(Value::attrset(self.heap.alloc_attrset_sorted(&entries)));
                self.profile.readdir_ns += t_rd.elapsed().as_nanos() as u64;
                self.profile.readdir_calls += 1;
                res
            }
            BuiltinId::ReadFileType => {
                let path = self.extract_fs_path(args[0], span, source_id)?;
                let host_path = match self.resolve_store_path(&path) {
                    ResolvedStorePath::FilteredOut => {
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::IoError,
                            format!("stat '{}': No such file or directory", path.display()),
                            source_id,
                            span,
                        ));
                    }
                    ResolvedStorePath::Direct(p) => Cow::Borrowed(p),
                    ResolvedStorePath::VirtualMount(h)
                    | ResolvedStorePath::Pending { host_path: h, .. } => Cow::Owned(h),
                };
                let meta = std::fs::symlink_metadata(&*host_path).map_err(|e| {
                    EvalError::runtime(
                        RuntimeErrorKind::IoError,
                        format!("stat '{}': {e}", path.display()),
                        source_id,
                        span,
                    )
                })?;
                let ft = meta.file_type();
                let kind = if ft.is_dir() {
                    "directory"
                } else if ft.is_symlink() {
                    "symlink"
                } else if ft.is_file() {
                    "regular"
                } else {
                    "unknown"
                };
                Ok(Value::string_plain(self.interner.intern(kind)))
            }
            BuiltinId::ToPath => {
                let (s, _) = self.coerce_to_string(args[0], false, span, source_id)?;
                if !s.starts_with('/') {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("string '{s}' doesn't represent an absolute path"),
                        source_id,
                        span,
                    ));
                }
                let norm = normalize_path_str(&s);
                Ok(Value::string_plain(self.interner.intern(&norm)))
            }
            BuiltinId::FindFile => {
                let lid = self.expect_list(args[0], span, source_id)?;
                let (target, _) = self.expect_string_owned(args[1], span, source_id)?;
                let prefix_sym = self.interner.intern("prefix");
                let path_sym = self.interner.intern("path");
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                for item in items {
                    let aid = self.expect_attrset(item, span, source_id)?;
                    let prefix_v = self.heap.attrset_get(aid, prefix_sym);
                    let path_v = self.heap.attrset_get(aid, path_sym);
                    if let (Some(pv), Some(pathv)) = (prefix_v, path_v) {
                        let (prefix, _) = self.expect_string_owned(pv, span, source_id)?;
                        let (base_p, _) = self.coerce_to_string(pathv, false, span, source_id)?;
                        if let Some(found) = resolve_search_entry(&prefix, &base_p, &target) {
                            let pid = self.heap.alloc_path(&found);
                            return Ok(Value::path(pid));
                        }
                    }
                }
                Err(EvalError::runtime(
                    RuntimeErrorKind::Thrown,
                    format!("file '{target}' was not found in the Nix search path"),
                    source_id,
                    span,
                ))
            }
            BuiltinId::GetEnv => {
                let (var, _) = self.expect_string_owned(args[0], span, source_id)?;
                let val = std::env::var(&var).unwrap_or_default();
                Ok(Value::string_plain(self.interner.intern(&val)))
            }
            BuiltinId::ToFile => {
                let (name, _) = self.expect_string_owned(args[0], span, source_id)?;
                let (content, ctx) = self.expect_string_owned(args[1], span, source_id)?;
                let mut refs: Vec<String> = self
                    .heap
                    .contexts
                    .get(ctx)
                    .iter()
                    .filter_map(|el| match *el {
                        ContextElement::Plain(s) => Some(self.interner.resolve(s).to_owned()),
                        _ => None,
                    })
                    .collect();
                refs.sort();
                refs.dedup();
                let kind_prefix = if refs.is_empty() {
                    "text".to_owned()
                } else {
                    format!("text:{}", refs.join(":"))
                };
                let digest = sha256_hex(content.as_bytes());
                let store_path = make_store_path("/nix/store", &kind_prefix, &digest, &name);
                self.pending_text_files.insert(
                    store_path.clone(),
                    crate::daemon::PendingTextFile {
                        store_path: store_path.clone(),
                        name,
                        content,
                        refs,
                    },
                );
                let sid = self.interner.intern(&store_path);
                let mut elems: BTreeSet<ContextElement> =
                    self.heap.contexts.get(ctx).iter().copied().collect();
                elems.insert(ContextElement::Plain(sid));
                let new_ctx = self.heap.contexts.intern(elems);
                Ok(self.heap.make_string(sid, new_ctx))
            }
            BuiltinId::Path => {
                let aid = self.expect_attrset(args[0], span, source_id)?;
                let path_sym = self.interner.intern("path");
                let pv = self.heap.attrset_get(aid, path_sym).ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::MissingAttribute,
                        "attribute 'path' missing in builtins.path",
                        source_id,
                        span,
                    )
                })?;
                let custom_name = if let Some(nv) = self.heap.attrset_get(aid, self.syms.name) {
                    let (n, _) = self.expect_string_owned(nv, span, source_id)?;
                    Some(n)
                } else {
                    None
                };
                let filter_sym = self.interner.intern("filter");
                let filter_fn = self.heap.attrset_get(aid, filter_sym);
                let rec_sym = self.interner.intern("recursive");
                let recursive = if let Some(rv) = self.heap.attrset_get(aid, rec_sym) {
                    self.expect_bool(rv, span, source_id)?
                } else {
                    true
                };
                let p = self.extract_fs_path(pv, span, source_id)?;
                let (host_p, parent_allowed) = match self.resolve_store_path(&p) {
                    ResolvedStorePath::FilteredOut => {
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::IoError,
                            format!("path '{}' does not exist", p.display()),
                            source_id,
                            span,
                        ));
                    }
                    ResolvedStorePath::Direct(dp) => (dp.to_path_buf(), None),
                    ResolvedStorePath::VirtualMount(hp) => (hp, None),
                    ResolvedStorePath::Pending { host_path, allowed } => {
                        (host_path, allowed.cloned())
                    }
                };
                if std::fs::symlink_metadata(&host_p).is_err() {
                    let s = p.to_string_lossy().into_owned();
                    let sid = self.interner.intern(&s);
                    let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
                    return Ok(self.heap.make_string(sid, ctx));
                }
                if !recursive {
                    let bytes = if let Some(ref mut vfs) = self.vfs_trace
                        && !is_immutable_store_path(&host_p)
                    {
                        vfs.read_bytes(&host_p)
                    } else {
                        std::fs::read(&host_p)
                    }
                    .map_err(|e| {
                        EvalError::runtime(
                            RuntimeErrorKind::IoError,
                            format!("cannot read '{}': {e}", p.display()),
                            source_id,
                            span,
                        )
                    })?;
                    let hex = sha256_hex(&bytes);
                    let name = crate::nar::store_name_for_path(&p, custom_name.as_deref());
                    let inner = sha256_hex(format!("fixed:out:sha256:{hex}:").as_bytes());
                    let store_path = make_store_path("/nix/store", "output:out", &inner, &name);
                    self.pending_store_paths.insert(
                        store_path.clone(),
                        crate::daemon::PendingStorePath {
                            fs_path: host_p,
                            name,
                            allowed_files: None,
                            recursive: false,
                        },
                    );
                    let sid = self.interner.intern(&store_path);
                    let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
                    return Ok(self.heap.make_string(sid, ctx));
                }
                let (store_path, ctx) = if let Some(pred) = filter_fn {
                    let pred = self.force(pred)?;
                    let allowed = self.collect_filtered_paths_with_parent(
                        &p,
                        &host_p,
                        parent_allowed.as_ref(),
                        pred,
                        span,
                        source_id,
                    )?;
                    self.path_to_store_string_filtered(
                        &p,
                        custom_name.as_deref(),
                        allowed,
                        span,
                        source_id,
                    )?
                } else if let Some(parent_set) = parent_allowed {
                    self.path_to_store_string_filtered(
                        &p,
                        custom_name.as_deref(),
                        parent_set,
                        span,
                        source_id,
                    )?
                } else {
                    self.path_to_store_string(&p, custom_name.as_deref(), span, source_id)?
                };
                let sid = self.interner.intern(&store_path);
                Ok(self.heap.make_string(sid, ctx))
            }
            BuiltinId::FilterSource => {
                let pred = self.force(args[0])?;
                let p = self.extract_fs_path(args[1], span, source_id)?;
                let (host_p, parent_allowed) = match self.resolve_store_path(&p) {
                    ResolvedStorePath::FilteredOut => {
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::IoError,
                            format!("path '{}' does not exist", p.display()),
                            source_id,
                            span,
                        ));
                    }
                    ResolvedStorePath::Direct(dp) => (dp.to_path_buf(), None),
                    ResolvedStorePath::VirtualMount(hp) => (hp, None),
                    ResolvedStorePath::Pending { host_path, allowed } => {
                        (host_path, allowed.cloned())
                    }
                };
                if std::fs::symlink_metadata(&host_p).is_ok() {
                    let allowed = self.collect_filtered_paths_with_parent(
                        &p,
                        &host_p,
                        parent_allowed.as_ref(),
                        pred,
                        span,
                        source_id,
                    )?;
                    let (store_path, ctx) =
                        self.path_to_store_string_filtered(&p, None, allowed, span, source_id)?;
                    let sid = self.interner.intern(&store_path);
                    Ok(self.heap.make_string(sid, ctx))
                } else {
                    let s = p.to_string_lossy().into_owned();
                    let pid = self.heap.alloc_path(&s);
                    Ok(Value::path(pid))
                }
            }
            BuiltinId::StorePath => {
                let (s, _) = self.coerce_to_string(args[0], false, span, source_id)?;
                let sid = self.interner.intern(&s);
                let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
                Ok(self.heap.make_string(sid, ctx))
            }

            // --- DerivationStrict & Flakes ---
            BuiltinId::DerivationStrict => {
                let t_drv = std::time::Instant::now();
                let is_top = self.drv_depth == 0;
                self.drv_depth += 1;
                let res = self.exec_derivation_strict(args[0], span, source_id);
                self.drv_depth -= 1;
                let elapsed_ns = t_drv.elapsed().as_nanos() as u64;
                if is_top {
                    self.profile.drv_ns += elapsed_ns;
                }
                self.profile.drv_calls += 1;
                if let Ok(val) = res
                    && self.profiler.is_some()
                    && let Some(aid) = val.as_attrset()
                {
                    let drv_sym = self.interner.intern("drvPath");
                    let out_sym = self.interner.intern("out");
                    let drv_s = self
                        .heap
                        .attrset_get(aid, drv_sym)
                        .and_then(|v| self.heap.get_str(v, &self.interner))
                        .map(|(s, _)| s.to_owned())
                        .unwrap_or_default();
                    let out_s = self
                        .heap
                        .attrset_get(aid, out_sym)
                        .and_then(|v| self.heap.get_str(v, &self.interner))
                        .map(|(s, _)| s.to_owned())
                        .unwrap_or_default();
                    let name = drv_s
                        .rsplit('/')
                        .next()
                        .and_then(|b| b.get(33..))
                        .unwrap_or(&drv_s)
                        .strip_suffix(".drv")
                        .unwrap_or(&drv_s)
                        .to_owned();
                    if let Some(ref mut prof) = self.profiler {
                        prof.record_drv(name, out_s, elapsed_ns);
                    }
                }
                res
            }
            BuiltinId::Derivation => self.exec_derivation_native(args[0], span, source_id),
            BuiltinId::GetFlake => {
                let (spec, _) = self.expect_string_owned(args[0], span, source_id)?;
                crate::flake::eval_flake(self, &spec, span, source_id)
            }
            BuiltinId::FetchTarball => self.exec_fetch_tarball(args[0], span, source_id),
            BuiltinId::FetchGit => self.exec_fetch_git(args[0], span, source_id),
            BuiltinId::FetchTree => self.exec_fetch_tree(args[0], span, source_id),
            BuiltinId::FetchUrl => self.exec_fetch_url(args[0], span, source_id),
            BuiltinId::ParseFlakeRef => self.exec_parse_flake_ref(args[0], span, source_id),
            BuiltinId::FlakeRefToString => self.exec_flake_ref_to_string(args[0], span, source_id),
            BuiltinId::FetchClosure => self.exec_fetch_closure(args[0], span, source_id),
            BuiltinId::LazyFlakeInput => {
                let encoded = self.expect_int(args[0], span, source_id)?;
                let lock_id = ((encoded as u64) >> 24) as usize;
                let node_idx = ((encoded as u64) & 0x00ff_ffff) as usize;
                crate::flake::eval_locked_node_by_id(self, lock_id, node_idx, span, source_id)
            }
            _ => unreachable!(),
        }
    }

    #[inline(never)]
    fn exec_builtin_substring(
        &mut self,
        start_arg: Value,
        len_arg: Value,
        str_arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let start = self.expect_int(start_arg, span, source_id)?;
        let len = self.expect_int(len_arg, span, source_id)?;
        let v = self.force(str_arg)?;
        if let Some((s, ctx)) = self.heap.get_str(v, &self.interner) {
            if start < 0 {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::Other,
                    format!("negative start position {start} in 'substring'"),
                    source_id,
                    span,
                ));
            }
            let start_u = start as usize;
            let bytes = s.as_bytes();
            if start_u >= bytes.len() {
                return Ok(self.heap.make_str("", ctx, &self.interner));
            }
            let end = if len < 0 {
                bytes.len()
            } else {
                start_u.saturating_add(len as usize).min(bytes.len())
            };
            if start_u == 0 && end == bytes.len() {
                return Ok(v);
            }
            let slice_bytes = &bytes[start_u..end];
            let mut stack_buf = [0u8; 128];
            if slice_bytes.len() <= stack_buf.len() {
                stack_buf[..slice_bytes.len()].copy_from_slice(slice_bytes);
                let slice = std::str::from_utf8(&stack_buf[..slice_bytes.len()]).unwrap_or("");
                return Ok(self.heap.make_str(slice, ctx, &self.interner));
            }
            let owned = std::str::from_utf8(slice_bytes).unwrap_or("").to_owned();
            return Ok(self.heap.make_str(&owned, ctx, &self.interner));
        }
        let (s, ctx) = self.coerce_to_string(v, false, span, source_id)?;
        if start < 0 {
            return Err(EvalError::runtime(
                RuntimeErrorKind::Other,
                format!("negative start position {start} in 'substring'"),
                source_id,
                span,
            ));
        }
        let start_u = start as usize;
        let bytes = s.as_bytes();
        let slice = if start_u >= bytes.len() {
            ""
        } else if len < 0 {
            std::str::from_utf8(&bytes[start_u..]).unwrap_or("")
        } else {
            let end = start_u.saturating_add(len as usize).min(bytes.len());
            std::str::from_utf8(&bytes[start_u..end]).unwrap_or("")
        };
        Ok(self.heap.make_str(slice, ctx, &self.interner))
    }

    #[inline(never)]
    fn exec_builtin_filter(
        &mut self,
        pred_arg: Value,
        list_arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let pred = self.force(pred_arg)?;
        let lid = self.expect_list(list_arg, span, source_id)?;
        let len = self.heap.list(lid).len();
        if len == 0 {
            return Ok(self.empty_list_val());
        }
        let mut out = self.take_scratch_vals(len);
        #[allow(unused_mut)]
        let mut start_idx = 0usize;
        #[cfg(feature = "jit")]
        if len >= 32
            && {
                let first = self.heap.list(lid)[0];
                first.as_inline_int().is_some() || first.as_thunk().is_some()
            }
            && let Some((c1, int_upvals)) = self.try_get_int1_jit(pred)
            && c1.returns_bool
        {
            while start_idx < len {
                let item = self.heap.list(lid)[start_idx];
                let forced = match self.force(item) {
                    Ok(v) => v,
                    Err(e) => {
                        self.return_scratch_vals(out);
                        return Err(e);
                    }
                };
                let Some(x) = forced.as_inline_int() else {
                    break;
                };
                let Some(keep) = jix_jit::JitEngine::call_int_with_upvals(
                    c1,
                    x,
                    &int_upvals[..c1.num_int_upvalues as usize],
                ) else {
                    break;
                };
                if keep != 0 {
                    out.push(item);
                }
                start_idx += 1;
            }
        }
        let mut pred_thunks: Option<Vec<Value>> = None;
        for i in start_idx..len {
            let t0 = (pred_thunks.is_none() && i < start_idx + 4 && len.saturating_sub(i) >= 16)
                .then(std::time::Instant::now);
            let item = self.heap.list(lid)[i];
            let res = if let Some(ref thunks) = pred_thunks {
                let idx = i - (len - thunks.len());
                match self.force(thunks[idx]) {
                    Ok(r) => r,
                    Err(e) => {
                        self.return_scratch_vals(out);
                        return Err(e);
                    }
                }
            } else {
                match self.call_value(pred, item, span, source_id) {
                    Ok(r) => r,
                    Err(e) => {
                        self.return_scratch_vals(out);
                        return Err(e);
                    }
                }
            };
            match self.expect_bool(res, span, source_id) {
                Ok(true) => out.push(item),
                Ok(false) => {}
                Err(e) => {
                    self.return_scratch_vals(out);
                    return Err(e);
                }
            }
            if let Some(start) = t0
                && Vm::should_parallel_force(len - i, start.elapsed().as_nanos() as u64)
            {
                let rem = len - (i + 1);
                let mut thunks = Vec::with_capacity(rem);
                for j in (i + 1)..len {
                    let it = self.heap.list(lid)[j];
                    thunks.push(self.make_call_thunk(pred, it, span, source_id));
                }
                self.speculative_parallel_force_values(&thunks, 8);
                pred_thunks = Some(thunks);
            }
        }
        let res = Value::list(self.heap.alloc_list(&out));
        self.return_scratch_vals(out);
        Ok(res)
    }

    #[inline(never)]
    fn exec_builtin_concat_map(
        &mut self,
        func_arg: Value,
        list_arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let func = self.force(func_arg)?;
        let lid = self.expect_list(list_arg, span, source_id)?;
        let len = self.heap.list(lid).len();
        let mut out = Vec::new();
        let mut map_thunks: Option<Vec<Value>> = None;
        for i in 0..len {
            let t0 = (map_thunks.is_none() && i < 4 && len.saturating_sub(i) >= 12)
                .then(std::time::Instant::now);
            let mapped = if let Some(ref thunks) = map_thunks {
                let idx = i - (len - thunks.len());
                self.force(thunks[idx])?
            } else {
                let item = self.heap.list(lid)[i];
                self.call_value(func, item, span, source_id)?
            };
            let sub_lid = self.expect_list(mapped, span, source_id)?;
            out.extend_from_slice(self.heap.list(sub_lid));
            if let Some(start) = t0
                && Vm::should_parallel_force(len - i, start.elapsed().as_nanos() as u64)
            {
                let rem = len - (i + 1);
                let mut thunks = Vec::with_capacity(rem);
                for j in (i + 1)..len {
                    let it = self.heap.list(lid)[j];
                    thunks.push(self.make_call_thunk(func, it, span, source_id));
                }
                self.speculative_parallel_force_values(&thunks, 8);
                map_thunks = Some(thunks);
            }
        }
        Ok(Value::list(self.heap.alloc_list(&out)))
    }

    #[inline(never)]
    fn exec_builtin_partition(
        &mut self,
        pred_arg: Value,
        list_arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let pred = self.force(pred_arg)?;
        let lid = self.expect_list(list_arg, span, source_id)?;
        let items: Vec<Value> = self.heap.list(lid).to_vec();
        let len = items.len();
        let mut right = Vec::new();
        let mut wrong = Vec::new();
        let mut pred_thunks: Option<Vec<Value>> = None;
        for (i, &item) in items.iter().enumerate() {
            let t0 = (pred_thunks.is_none() && i < 4 && len.saturating_sub(i) >= 16)
                .then(std::time::Instant::now);
            let res = if let Some(ref thunks) = pred_thunks {
                let idx = i - (len - thunks.len());
                self.force(thunks[idx])?
            } else {
                self.call_value(pred, item, span, source_id)?
            };
            if self.expect_bool(res, span, source_id)? {
                right.push(item);
            } else {
                wrong.push(item);
            }
            if let Some(start) = t0
                && Vm::should_parallel_force(len - i, start.elapsed().as_nanos() as u64)
            {
                let thunks: Vec<Value> = items[i + 1..]
                    .iter()
                    .map(|&it| self.make_call_thunk(pred, it, span, source_id))
                    .collect();
                self.speculative_parallel_force_values(&thunks, 8);
                pred_thunks = Some(thunks);
            }
        }
        let right_v = Value::list(self.heap.alloc_list(&right));
        let wrong_v = Value::list(self.heap.alloc_list(&wrong));
        let mut entries = [
            AttrEntry {
                key: self.syms.right,
                value: right_v,
            },
            AttrEntry {
                key: self.syms.wrong,
                value: wrong_v,
            },
        ];
        if entries[0].key > entries[1].key {
            entries.swap(0, 1);
        }
        let set = self.heap.alloc_attrset_sorted(&entries);
        Ok(Value::attrset(set))
    }

    #[inline(never)]
    fn exec_builtin_group_by(
        &mut self,
        fn_arg: Value,
        list_arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let f = self.force(fn_arg)?;
        let lid = self.expect_list(list_arg, span, source_id)?;
        let len = self.heap.list(lid).len();
        enum GroupBucket {
            One(Value),
            Two(Value, Value),
            Many(Vec<Value>),
        }
        let mut groups: FxHashMap<StringId, GroupBucket> =
            FxHashMap::with_capacity_and_hasher(len, FxBuildHasher);
        let mut key_thunks: Option<Vec<Value>> = None;
        for i in 0..len {
            let t0 = (key_thunks.is_none() && i < 4 && len.saturating_sub(i) >= 16)
                .then(std::time::Instant::now);
            let item = self.heap.list(lid)[i];
            let key_val = if let Some(ref thunks) = key_thunks {
                let idx = i - (len - thunks.len());
                self.force(thunks[idx])?
            } else {
                self.call_value(f, item, span, source_id)?
            };
            let (key_sid, _) = self.expect_string(key_val, span, source_id)?;
            match groups.entry(key_sid) {
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(GroupBucket::One(item));
                }
                std::collections::hash_map::Entry::Occupied(mut e) => match e.get_mut() {
                    GroupBucket::One(v0) => {
                        let v0 = *v0;
                        *e.get_mut() = GroupBucket::Two(v0, item);
                    }
                    GroupBucket::Two(v0, v1) => {
                        let (v0, v1) = (*v0, *v1);
                        *e.get_mut() = GroupBucket::Many(vec![v0, v1, item]);
                    }
                    GroupBucket::Many(v) => v.push(item),
                },
            }
            if let Some(start) = t0
                && Vm::should_parallel_force(len - i, start.elapsed().as_nanos() as u64)
            {
                let rem = len - (i + 1);
                let mut thunks = Vec::with_capacity(rem);
                for j in (i + 1)..len {
                    let it = self.heap.list(lid)[j];
                    thunks.push(self.make_call_thunk(f, it, span, source_id));
                }
                self.speculative_parallel_force_values(&thunks, 8);
                key_thunks = Some(thunks);
            }
        }
        let mut entries = Vec::with_capacity(groups.len());
        for (key, bucket) in groups {
            let list_id = match bucket {
                GroupBucket::One(v0) => self.heap.alloc_list(&[v0]),
                GroupBucket::Two(v0, v1) => self.heap.alloc_list(&[v0, v1]),
                GroupBucket::Many(vals) => self.heap.alloc_list(&vals),
            };
            entries.push(AttrEntry {
                key,
                value: Value::list(list_id),
            });
        }
        Ok(Value::attrset(self.heap.alloc_attrset(entries)))
    }

    #[inline(never)]
    fn exec_builtin_concat_strings_sep(
        &mut self,
        sep_arg: Value,
        list_arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let sep_val = self.expect_string_val(sep_arg, span, source_id)?;
        let (sep_owned, mut ctx) = {
            let (s, c) = self.heap.get_str(sep_val, &self.interner).unwrap();
            (s.to_owned(), c)
        };
        let lid = self.expect_list(list_arg, span, source_id)?;
        let len = self.heap.list(lid).len();
        let mut out = std::mem::take(&mut self.str_scratch);
        out.clear();
        let mut err = None;
        let mut par_triggered = false;
        for i in 0..len {
            if i > 0 {
                out.push_str(&sep_owned);
            }
            let item = self.heap.list(lid)[i];
            if let Some(sid) = item.as_plain_string() {
                out.push_str(self.interner.resolve(sid));
            } else if let Some((s, pctx)) = self.heap.get_str(item, &self.interner) {
                out.push_str(s);
                ctx = self.heap.contexts.merge(ctx, pctx);
            } else {
                let t0 = (!par_triggered && i < 4 && len.saturating_sub(i) >= 8)
                    .then(std::time::Instant::now);
                match self.coerce_to_string(item, false, span, source_id) {
                    Ok((part, pctx)) => {
                        out.push_str(&part);
                        ctx = self.heap.contexts.merge(ctx, pctx);
                    }
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
                if let Some(start) = t0
                    && Vm::should_parallel_force(len - i, start.elapsed().as_nanos() as u64)
                {
                    par_triggered = true;
                    let rest = self.heap.list(lid)[i + 1..].to_vec();
                    self.speculative_parallel_force_coerce(&rest, 4, false, true);
                }
            }
        }
        if let Some(e) = err {
            if out.capacity() <= 4096 {
                self.str_scratch = out;
            }
            return Err(e);
        }
        let res = self.heap.make_str(&out, ctx, &self.interner);
        if out.capacity() <= 4096 {
            self.str_scratch = out;
        }
        Ok(res)
    }
}

#[derive(Clone, Copy)]
enum SimpleBinArith {
    Add,
    Sub,
    Mul,
}

#[derive(Clone, Copy)]
enum SimpleBinCmp {
    Lt,
    Gt,
}

impl Vm {
    fn detect_curried2_inner_code(&self, func: Value) -> Option<&[jix_ir::Op]> {
        let cid = func.as_closure()?;
        if !self.heap.closure_with_stack(cid).is_empty()
            || !self.heap.closure_upvalues(cid).is_empty()
        {
            return None;
        }
        let outer_id = self.heap.closure_chunk(cid);
        let outer = self.chunks.get(outer_id as usize)?;
        if !matches!(outer.param, Some(jix_ir::ParamSpec::Simple(_))) {
            return None;
        }
        let inner_id = match self.chunk_code(outer_id) {
            [
                jix_ir::Op::MakeClosure12 {
                    dst,
                    chunk,
                    cap0: 0,
                    cap1: 0xFFFF,
                },
                jix_ir::Op::Return { src },
            ] if dst == src => *chunk,
            [
                jix_ir::Op::MakeClosure {
                    dst,
                    chunk,
                    upvalues_start: 0,
                    upvalues_len: 1,
                },
                jix_ir::Op::Return { src },
            ] if dst == src => *chunk,
            [
                jix_ir::Op::Move { dst: u, src: 0 },
                jix_ir::Op::MakeClosure {
                    dst,
                    chunk,
                    upvalues_start,
                    upvalues_len: 1,
                },
                jix_ir::Op::Return { src },
            ] if dst == src && u == upvalues_start => *chunk,
            _ => return None,
        };
        let inner = self.chunks.get(inner_id as usize)?;
        if !matches!(inner.param, Some(jix_ir::ParamSpec::Simple(_))) {
            return None;
        }
        Some(self.chunk_code(inner_id))
    }

    fn detect_simple_curried2_arith(&self, func: Value) -> Option<SimpleBinArith> {
        let code = self.detect_curried2_inner_code(func)?;
        match code {
            [
                jix_ir::Op::LoadUpvalue { dst: a, idx: 0 },
                jix_ir::Op::Move { dst: b, src: 0 },
                op,
                jix_ir::Op::Return { src: r },
            ] => match *op {
                jix_ir::Op::Add { dst, lhs, rhs } if dst == *r && lhs == *a && rhs == *b => {
                    Some(SimpleBinArith::Add)
                }
                jix_ir::Op::Sub { dst, lhs, rhs } if dst == *r && lhs == *a && rhs == *b => {
                    Some(SimpleBinArith::Sub)
                }
                jix_ir::Op::Mul { dst, lhs, rhs } if dst == *r && lhs == *a && rhs == *b => {
                    Some(SimpleBinArith::Mul)
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn detect_simple_curried2_cmp(&self, func: Value) -> Option<SimpleBinCmp> {
        let code = self.detect_curried2_inner_code(func)?;
        match code {
            [
                jix_ir::Op::LoadUpvalue { dst: a, idx: 0 },
                jix_ir::Op::Move { dst: b, src: 0 },
                op,
                jix_ir::Op::Return { src: r },
            ] => match *op {
                jix_ir::Op::Lt { dst, lhs, rhs } if dst == *r && lhs == *a && rhs == *b => {
                    Some(SimpleBinCmp::Lt)
                }
                jix_ir::Op::Gt { dst, lhs, rhs } if dst == *r && lhs == *a && rhs == *b => {
                    Some(SimpleBinCmp::Gt)
                }
                _ => None,
            },
            _ => None,
        }
    }

    /// Check whether `val` resolves (without side effects) to `builtins.elem`.
    fn is_elem_builtin_val(&self, mut val: Value) -> bool {
        for _ in 0..4 {
            if let Some((bid, None)) = self.heap.resolve_builtin(val) {
                return bid == BuiltinId::Elem as u16;
            }
            let Some(tid) = val.as_thunk() else {
                return false;
            };
            if let Some(ev) = self.heap.thunk_evaluated_value(tid) {
                val = ev;
                continue;
            }
            if let Some((set_v, key_sid)) = self.heap.thunk_select_attr(tid) {
                let Some(aid) = set_v.as_attrset() else {
                    return false;
                };
                let Some(attr_v) = self.heap.attrset_get(aid, key_sid) else {
                    return false;
                };
                val = attr_v;
                continue;
            }
            return false;
        }
        false
    }

    /// Detect the exact bytecode shape of `lib.lists.unique`'s folder:
    /// - `acc: e: if builtins.elem e acc then acc else acc ++ [ e ]` (direct `CallBuiltin2`), OR
    /// - `acc: e: if elem e acc then acc else acc ++ [ e ]` (nixpkgs `lib/lists.nix:1981`, where
    ///   `elem` is captured as a single upvalue from `rec { inherit (builtins) elem; }`).
    pub(crate) fn detect_unique_fold_op(&self, func: Value) -> bool {
        let Some(cid) = func.as_closure() else {
            return false;
        };
        if !self.heap.closure_with_stack(cid).is_empty() {
            return false;
        }
        let outer_uvs = self.heap.closure_upvalues(cid);
        let outer_id = self.heap.closure_chunk(cid);
        let outer = &self.chunks[outer_id as usize];
        if !matches!(outer.param, Some(jix_ir::ParamSpec::Simple(_))) {
            return false;
        }
        let outer_code = self.chunk_code(outer_id);
        let (inner_id, acc_uv, elem_uv): (jix_ir::ChunkId, u16, Option<u16>) =
            if outer_uvs.is_empty() {
                let id = match outer_code {
                    [
                        jix_ir::Op::MakeClosure12 {
                            dst,
                            chunk,
                            cap0: 0,
                            cap1: 0xFFFF,
                        },
                        jix_ir::Op::Return { src },
                    ] if dst == src => *chunk,
                    [
                        jix_ir::Op::MakeClosure {
                            dst,
                            chunk,
                            upvalues_start: 0,
                            upvalues_len: 1,
                        },
                        jix_ir::Op::Return { src },
                    ] if dst == src => *chunk,
                    [
                        jix_ir::Op::Move { dst: u, src: 0 },
                        jix_ir::Op::MakeClosure {
                            dst,
                            chunk,
                            upvalues_start,
                            upvalues_len: 1,
                        },
                        jix_ir::Op::Return { src },
                    ] if dst == src && u == upvalues_start => *chunk,
                    _ => return false,
                };
                (id, 0, None)
            } else if outer_uvs.len() == 1 && self.is_elem_builtin_val(outer_uvs[0]) {
                match outer_code {
                    [
                        jix_ir::Op::MakeClosure12 {
                            dst,
                            chunk,
                            cap0,
                            cap1,
                        },
                        jix_ir::Op::Return { src },
                    ] if dst == src => {
                        if *cap0 == 0 && *cap1 == 0x8000 {
                            (*chunk, 0, Some(1))
                        } else if *cap0 == 0x8000 && *cap1 == 0 {
                            (*chunk, 1, Some(0))
                        } else {
                            return false;
                        }
                    }
                    _ => return false,
                }
            } else {
                return false;
            };

        let Some(inner) = self.chunks.get(inner_id as usize) else {
            return false;
        };
        if !matches!(inner.param, Some(jix_ir::ParamSpec::Simple(_))) {
            return false;
        }
        let code = self.chunk_code(inner_id);
        let elem_id = BuiltinId::Elem as u16;

        // Parse condition prefix (`builtins.elem e acc` or `elem e acc`) -> `(r_cond, rest)`.
        let (r_cond, rest): (u16, &[jix_ir::Op]) = match elem_uv {
            None => match code {
                [
                    jix_ir::Op::LoadUpvalue { dst: r_acc, idx },
                    jix_ir::Op::CallBuiltin2 {
                        dst: r_cond,
                        builtin,
                        arg1: 0,
                        arg2,
                    },
                    rest @ ..,
                ] if *idx == acc_uv && *builtin == elem_id && *arg2 == *r_acc => (*r_cond, rest),
                _ => return false,
            },
            Some(e_uv) => match code {
                [
                    jix_ir::Op::LoadUpvalue { dst: r1, idx: i1 },
                    jix_ir::Op::LoadUpvalue { dst: r2, idx: i2 },
                    jix_ir::Op::Call2 {
                        dst: r_cond,
                        callee,
                        arg1: 0,
                        arg2,
                    },
                    rest @ ..,
                ] if (*i1 == e_uv && *i2 == acc_uv && *callee == *r1 && *arg2 == *r2)
                    || (*i1 == acc_uv && *i2 == e_uv && *callee == *r2 && *arg2 == *r1) =>
                {
                    (*r_cond, rest)
                }
                [
                    jix_ir::Op::LoadUpvalue {
                        dst: r_elem,
                        idx: i1,
                    },
                    jix_ir::Op::Call {
                        dst: r_tmp,
                        callee: c1,
                        arg: 0,
                    },
                    jix_ir::Op::LoadUpvalue {
                        dst: r_acc,
                        idx: i2,
                    },
                    jix_ir::Op::Call {
                        dst: r_cond,
                        callee: c2,
                        arg: a2,
                    },
                    rest @ ..,
                ] if *i1 == e_uv
                    && *i2 == acc_uv
                    && *c1 == *r_elem
                    && *c2 == *r_tmp
                    && *a2 == *r_acc =>
                {
                    (*r_cond, rest)
                }
                _ => return false,
            },
        };

        // Match branch + `then acc else acc ++ [ e ]` suffix.
        // Tail-position `if` compiles `then` with `Return { src: r_res1 }`, while non-tail `if`
        // uses `Jump { offset: 3 | 4 }`; accept both!
        match rest {
            [
                jix_ir::Op::JumpIfFalse { cond, offset: 2 },
                jix_ir::Op::LoadUpvalue {
                    dst: r_res1,
                    idx: i_then,
                },
                jix_ir::Op::Return { src: r_ret1 },
                jix_ir::Op::LoadUpvalue {
                    dst: r_lhs,
                    idx: i_else,
                },
                jix_ir::Op::MakeList {
                    dst: r_rhs,
                    start: 0,
                    len: 1,
                },
                jix_ir::Op::ListConcat {
                    dst: r_res2,
                    lhs,
                    rhs,
                },
                jix_ir::Op::Return { src: r_ret2 },
            ] => {
                *cond == r_cond
                    && *i_then == acc_uv
                    && *i_else == acc_uv
                    && *r_ret1 == *r_res1
                    && *lhs == *r_lhs
                    && *rhs == *r_rhs
                    && *r_ret2 == *r_res2
            }
            [
                jix_ir::Op::JumpIfFalse { cond, offset: 2 },
                jix_ir::Op::LoadUpvalue {
                    dst: r_res1,
                    idx: i_then,
                },
                jix_ir::Op::Return { src: r_ret1 },
                jix_ir::Op::LoadUpvalue {
                    dst: r_lhs,
                    idx: i_else,
                },
                jix_ir::Op::Move { dst: r_el, src: 0 },
                jix_ir::Op::MakeList {
                    dst: r_rhs,
                    start,
                    len: 1,
                },
                jix_ir::Op::ListConcat {
                    dst: r_res2,
                    lhs,
                    rhs,
                },
                jix_ir::Op::Return { src: r_ret2 },
            ] => {
                *cond == r_cond
                    && *i_then == acc_uv
                    && *i_else == acc_uv
                    && *r_ret1 == *r_res1
                    && *start == *r_el
                    && *lhs == *r_lhs
                    && *rhs == *r_rhs
                    && *r_ret2 == *r_res2
            }
            [
                jix_ir::Op::JumpIfFalse { cond, offset: 2 },
                jix_ir::Op::LoadUpvalue {
                    dst: r_res1,
                    idx: i_then,
                },
                jix_ir::Op::Jump { offset: 3 },
                jix_ir::Op::LoadUpvalue {
                    dst: r_lhs,
                    idx: i_else,
                },
                jix_ir::Op::MakeList {
                    dst: r_rhs,
                    start: 0,
                    len: 1,
                },
                jix_ir::Op::ListConcat {
                    dst: r_res2,
                    lhs,
                    rhs,
                },
                jix_ir::Op::Return { src },
            ] => {
                *cond == r_cond
                    && *i_then == acc_uv
                    && *i_else == acc_uv
                    && *lhs == *r_lhs
                    && *rhs == *r_rhs
                    && *r_res1 == *r_res2
                    && *src == *r_res1
            }
            [
                jix_ir::Op::JumpIfFalse { cond, offset: 2 },
                jix_ir::Op::LoadUpvalue {
                    dst: r_res1,
                    idx: i_then,
                },
                jix_ir::Op::Jump { offset: 4 },
                jix_ir::Op::LoadUpvalue {
                    dst: r_lhs,
                    idx: i_else,
                },
                jix_ir::Op::Move { dst: r_el, src: 0 },
                jix_ir::Op::MakeList {
                    dst: r_rhs,
                    start,
                    len: 1,
                },
                jix_ir::Op::ListConcat {
                    dst: r_res2,
                    lhs,
                    rhs,
                },
                jix_ir::Op::Return { src },
            ] => {
                *cond == r_cond
                    && *i_then == acc_uv
                    && *i_else == acc_uv
                    && *start == *r_el
                    && *lhs == *r_lhs
                    && *rhs == *r_rhs
                    && *r_res1 == *r_res2
                    && *src == *r_res1
            }
            _ => false,
        }
    }

    /// O(N) hash-indexed implementation of `lib.lists.unique` preserving 100% exact Nix semantics
    /// (first-occurrence order, lazy single-element bypass, derivation `outPath` equality,
    /// `int == float` equality, and exact lazy error ordering).
    fn exec_unique_list(
        &mut self,
        lid: jix_value::ListId,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let len = self.heap.list(lid).len();
        let mut out: Vec<Value> = Vec::with_capacity(len.min(256));
        if len == 0 {
            return Ok(self.empty_list_val());
        }
        // First element is NEVER forced by `elem e []`!
        let first = self.heap.list(lid)[0];
        out.push(first);
        if len == 1 {
            return Ok(Value::list(self.heap.alloc_list(&out)));
        }

        let mut first_indexed = false;
        let mut seen_strings: FxHashSet<StringId> = FxHashSet::default();
        let mut seen_long_strings: FxHashSet<String> = FxHashSet::default();
        let mut seen_ints: FxHashSet<i64> = FxHashSet::default();
        let mut seen_bools: u8 = 0;
        let mut seen_null = false;
        let mut seen_float = false;
        let mut seen_paths: FxHashSet<String> = FxHashSet::default();
        // AttrSets whose `type`/`outPath` haven't been inspected yet (only inspected when another
        // AttrSet is compared against `out`, preserving exact Nix laziness on mixed lists!).
        let mut pending_attrsets: Vec<AttrSetId> = Vec::new();
        let mut seen_drv_out_paths: FxHashSet<StringId> = FxHashSet::default();
        let mut seen_other_attrsets: Vec<Value> = Vec::new();
        let mut seen_lists: Vec<Value> = Vec::new();
        let mut seen_floats: Vec<Value> = Vec::new();

        for i in 1..len {
            let item = self.heap.list(lid)[i];
            // Nix `elem e acc` calls `values_equal(e, acc[0])`, which forces `e` FIRST!
            let ef = self.force(item)?;

            if !first_indexed {
                first_indexed = true;
                let f0 = self.force(out[0])?;
                out[0] = f0;
                match f0.tag() {
                    ValueTag::String => {
                        if let Some(sid) = f0.as_plain_string() {
                            seen_strings.insert(sid);
                        } else if f0.as_ctx_string().is_some() {
                            let (sid, _) = self.heap.get_string(f0, &self.interner).unwrap();
                            seen_strings.insert(sid);
                        } else {
                            let (s, _) = self.heap.get_str(f0, &self.interner).unwrap();
                            seen_long_strings.insert(s.to_owned());
                        }
                    }
                    ValueTag::Int => {
                        seen_ints.insert(self.heap.get_int(f0).unwrap());
                    }
                    ValueTag::Bool => {
                        seen_bools |= if f0.as_bool().unwrap() { 2 } else { 1 };
                    }
                    ValueTag::Null => {
                        seen_null = true;
                    }
                    ValueTag::Path => {
                        seen_paths.insert(self.heap.path(f0.as_path().unwrap()).to_owned());
                    }
                    ValueTag::AttrSet => {
                        pending_attrsets.push(f0.as_attrset().unwrap());
                    }
                    ValueTag::List => {
                        seen_lists.push(f0);
                    }
                    ValueTag::Float => {
                        seen_float = true;
                        seen_floats.push(f0);
                    }
                    ValueTag::Closure | ValueTag::Builtin | ValueTag::Thunk => {}
                }
            }

            let dup = match ef.tag() {
                ValueTag::String => {
                    if let Some(sid) = ef.as_plain_string() {
                        if seen_strings.contains(&sid)
                            || (!seen_long_strings.is_empty()
                                && seen_long_strings.contains(self.interner.resolve(sid)))
                        {
                            true
                        } else {
                            seen_strings.insert(sid);
                            false
                        }
                    } else if ef.as_ctx_string().is_some() {
                        let (sid, _) = self.heap.get_string(ef, &self.interner).unwrap();
                        if seen_strings.contains(&sid)
                            || (!seen_long_strings.is_empty()
                                && seen_long_strings.contains(self.interner.resolve(sid)))
                        {
                            true
                        } else {
                            seen_strings.insert(sid);
                            false
                        }
                    } else {
                        let s = self.heap.get_str(ef, &self.interner).unwrap().0.to_owned();
                        if seen_long_strings.contains(&s) {
                            true
                        } else if let Some(sid) = self.interner.get(&s)
                            && seen_strings.contains(&sid)
                        {
                            true
                        } else {
                            seen_long_strings.insert(s);
                            false
                        }
                    }
                }
                ValueTag::Int => {
                    let n = self.heap.get_int(ef).unwrap();
                    if seen_ints.contains(&n) {
                        true
                    } else if seen_float {
                        let mut found = false;
                        for &fv in &seen_floats {
                            if self.values_equal(ef, fv, span, source_id)? {
                                found = true;
                                break;
                            }
                        }
                        if !found {
                            seen_ints.insert(n);
                        }
                        found
                    } else {
                        seen_ints.insert(n);
                        false
                    }
                }
                ValueTag::Bool => {
                    let bit = if ef.as_bool().unwrap() { 2 } else { 1 };
                    if (seen_bools & bit) != 0 {
                        true
                    } else {
                        seen_bools |= bit;
                        false
                    }
                }
                ValueTag::Null => {
                    if seen_null {
                        true
                    } else {
                        seen_null = true;
                        false
                    }
                }
                ValueTag::Path => {
                    let p = self.heap.path(ef.as_path().unwrap()).to_owned();
                    !seen_paths.insert(p)
                }
                ValueTag::AttrSet => {
                    let aid = ef.as_attrset().unwrap();
                    if pending_attrsets.is_empty()
                        && seen_drv_out_paths.is_empty()
                        && seen_other_attrsets.is_empty()
                    {
                        pending_attrsets.push(aid);
                        false
                    } else {
                        if !pending_attrsets.is_empty() {
                            let to_promote = std::mem::take(&mut pending_attrsets);
                            for paid in to_promote {
                                if let Some(out_sid) = self.try_extract_drv_out_path_sid(paid)? {
                                    seen_drv_out_paths.insert(out_sid);
                                } else {
                                    seen_other_attrsets.push(Value::attrset(paid));
                                }
                            }
                        }
                        if let Some(out_sid) = self.try_extract_drv_out_path_sid(aid)? {
                            !seen_drv_out_paths.insert(out_sid)
                        } else {
                            let mut found = false;
                            for &existing in &seen_other_attrsets {
                                if self.values_equal(ef, existing, span, source_id)? {
                                    found = true;
                                    break;
                                }
                            }
                            if !found {
                                seen_other_attrsets.push(ef);
                            }
                            found
                        }
                    }
                }
                ValueTag::List => {
                    let mut found = false;
                    for &existing in &seen_lists {
                        if self.values_equal(ef, existing, span, source_id)? {
                            found = true;
                            break;
                        }
                    }
                    if !found {
                        seen_lists.push(ef);
                    }
                    found
                }
                ValueTag::Float => {
                    seen_float = true;
                    let mut found = false;
                    let f = ef.as_float().unwrap();
                    if f.fract() == 0.0 && f >= (i64::MIN as f64) && f < (i64::MAX as f64) {
                        let as_i = f as i64;
                        if (as_i as f64) == f && seen_ints.contains(&as_i) {
                            found = true;
                        }
                    }
                    if !found {
                        for &existing in &seen_floats {
                            if self.values_equal(ef, existing, span, source_id)? {
                                found = true;
                                break;
                            }
                        }
                    }
                    if !found {
                        seen_floats.push(ef);
                    }
                    found
                }
                ValueTag::Closure | ValueTag::Builtin => false,
                ValueTag::Thunk => unreachable!("forced above"),
            };

            if !dup {
                out.push(ef);
            }
        }
        Ok(Value::list(self.heap.alloc_list(&out)))
    }

    fn try_extract_drv_out_path_sid(
        &mut self,
        aid: AttrSetId,
    ) -> Result<Option<StringId>, EvalError> {
        let Some(tv) = self.heap.attrset_get(aid, self.syms.r#type) else {
            return Ok(None);
        };
        let Some(ov) = self.heap.attrset_get(aid, self.syms.out_path) else {
            return Ok(None);
        };
        let tf = self.force(tv)?;
        if self.heap.get_str(tf, &self.interner).map(|(s, _)| s) != Some("derivation") {
            return Ok(None);
        }
        let of = self.force(ov)?;
        Ok(self.heap.get_string(of, &self.interner).map(|(sid, _)| sid))
    }
}

impl Vm {
    fn merge_sort(
        &mut self,
        items: &mut [Value],
        cmp: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<(), EvalError> {
        let len = items.len();
        if len <= 1 {
            return Ok(());
        }
        let mid = len / 2;
        self.merge_sort(&mut items[..mid], cmp, span, source_id)?;
        self.merge_sort(&mut items[mid..], cmp, span, source_id)?;

        let left = items[..mid].to_vec();
        let right = items[mid..].to_vec();
        let (mut i, mut j, mut k) = (0, 0, 0);
        while i < left.len() && j < right.len() {
            let res = self.call_value2(cmp, right[j], left[i], span, source_id)?;
            if self.expect_bool(res, span, source_id)? {
                // right[j] < left[i] -> take right[j] (preserves stability for equal elements)
                items[k] = right[j];
                j += 1;
            } else {
                items[k] = left[i];
                i += 1;
            }
            k += 1;
        }
        while i < left.len() {
            items[k] = left[i];
            i += 1;
            k += 1;
        }
        while j < right.len() {
            items[k] = right[j];
            j += 1;
            k += 1;
        }
        Ok(())
    }

    fn collect_filtered_paths_with_parent(
        &mut self,
        root: &Path,
        host_root: &Path,
        parent_allowed: Option<&BTreeSet<PathBuf>>,
        pred: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<BTreeSet<PathBuf>, EvalError> {
        let mut allowed = BTreeSet::new();
        self.walk_filter_dir(
            root,
            host_root,
            parent_allowed,
            pred,
            &mut allowed,
            span,
            source_id,
        )?;
        Ok(allowed)
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_filter_dir(
        &mut self,
        logical_dir: &Path,
        host_dir: &Path,
        parent_allowed: Option<&BTreeSet<PathBuf>>,
        pred: Value,
        allowed: &mut BTreeSet<PathBuf>,
        span: Span,
        source_id: SourceId,
    ) -> Result<(), EvalError> {
        let Ok(meta) = std::fs::symlink_metadata(host_dir) else {
            return Ok(());
        };
        if !meta.file_type().is_dir() {
            return Ok(());
        }
        let rd = std::fs::read_dir(host_dir).map_err(|e| {
            EvalError::runtime(
                RuntimeErrorKind::IoError,
                format!("reading directory '{}': {e}", logical_dir.display()),
                source_id,
                span,
            )
        })?;
        let mut entries: Vec<(PathBuf, PathBuf, std::fs::FileType)> = Vec::new();
        for entry in rd {
            let entry = entry.map_err(|e| {
                EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("reading directory '{}': {e}", logical_dir.display()),
                    source_id,
                    span,
                )
            })?;
            let child_host = entry.path();
            if let Some(parent_set) = parent_allowed
                && !parent_set.contains(&child_host)
            {
                continue;
            }
            let ft = entry.file_type().map_err(|e| {
                EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("stat '{}': {e}", child_host.display()),
                    source_id,
                    span,
                )
            })?;
            let child_logical = logical_dir.join(entry.file_name());
            entries.push((child_logical, child_host, ft));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));

        for (child_logical, child_host, ft) in entries {
            let kind_sym = if ft.is_dir() {
                self.syms.dir_directory
            } else if ft.is_symlink() {
                self.syms.dir_symlink
            } else if ft.is_file() {
                self.syms.dir_regular
            } else {
                self.syms.dir_unknown
            };
            let path_str = child_logical.to_string_lossy();
            let path_val = Value::string_plain(self.interner.intern(&path_str));
            let type_val = Value::string_plain(kind_sym);
            let partial = self.call_value(pred, path_val, span, source_id)?;
            let keep_val = self.call_value(partial, type_val, span, source_id)?;
            if self.expect_bool(keep_val, span, source_id)? {
                allowed.insert(child_host.clone());
                if ft.is_dir() {
                    self.walk_filter_dir(
                        &child_logical,
                        &child_host,
                        parent_allowed,
                        pred,
                        allowed,
                        span,
                        source_id,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn exec_fetch_tarball(
        &mut self,
        arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let v = self.force(arg)?;
        let (url, name_opt, sha_opt) = if let Some(aid) = v.as_attrset() {
            let url_sym = self.interner.intern("url");
            let uv = self.heap.attrset_get(aid, url_sym).ok_or_else(|| {
                EvalError::runtime(
                    RuntimeErrorKind::MissingAttribute,
                    "attribute 'url' missing in fetchTarball",
                    source_id,
                    span,
                )
            })?;
            let (u, _) = self.expect_string_owned(uv, span, source_id)?;
            let n = if let Some(nv) = self.heap.attrset_get(aid, self.syms.name) {
                Some(self.expect_string_owned(nv, span, source_id)?.0)
            } else {
                None
            };
            let sha_sym = self.interner.intern("sha256");
            let s = if let Some(sv) = self.heap.attrset_get(aid, sha_sym) {
                Some(self.expect_string_owned(sv, span, source_id)?.0)
            } else {
                None
            };
            (u, n, s)
        } else {
            let (u, _) = self.expect_string_owned(v, span, source_id)?;
            (u, None, None)
        };
        // Zero-subprocess fast path: when `sha256` is pinned, check `/nix/store/<hash>-<name>`
        // (and `<cache_dir>/flake-sources/<hash>-<name>`) directly!
        let name = name_opt.as_deref().unwrap_or("source");
        let pinned_hex = sha_opt
            .as_deref()
            .and_then(|s| crate::nar::normalize_fod_hash(s, Some("sha256")).ok())
            .filter(|(algo, _)| algo == "sha256")
            .map(|(_, hex)| hex);
        if let Some(ref hex) = pinned_hex {
            let candidate = crate::builtins::make_store_path("/nix/store", "source", hex, name);
            if !crate::flake::no_nix_mode() && Path::new(&candidate).exists() {
                if let Some(ref mut vfs) = self.vfs_trace {
                    vfs.record_immutable_store_file(Path::new(&candidate));
                }
                let sid = self.interner.intern(&candidate);
                let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
                return Ok(self.heap.make_string(sid, ctx));
            }
            if let Some(base) = candidate.strip_prefix("/nix/store/") {
                let cached = self.config.flake_sources_dir().join(base);
                if cached.exists() {
                    self.mount_virtual_store_path(
                        candidate.clone(),
                        cached.clone(),
                        Some(hex.clone()),
                    );
                    self.pending_store_paths.insert(
                        candidate.clone(),
                        crate::daemon::PendingStorePath {
                            fs_path: cached,
                            name: name.to_owned(),
                            allowed_files: None,
                            recursive: true,
                        },
                    );
                    if let Some(ref mut vfs) = self.vfs_trace {
                        vfs.record_immutable_store_file(Path::new(&candidate));
                    }
                    let sid = self.interner.intern(&candidate);
                    let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
                    return Ok(self.heap.make_string(sid, ctx));
                }
            }
        }
        // Prefer fast direct curl+tar+NAR-verify fetch into `<cache_dir>/flake-sources/`
        // (avoids slow `nix-prefetch-url` startup on cold Linux/macOS CI runners and caches
        // across runs in `~/.cache/jix/flake-sources/`), falling back to `nix-prefetch-url`
        // only when direct fetch fails and Nix is available.
        let store_path = match crate::flake::fetch_tarball_nixless(
            self,
            &url,
            name,
            pinned_hex.as_deref(),
            span,
            source_id,
        ) {
            Ok(sp) => sp,
            Err(direct_err) => {
                if !crate::flake::nix_store_usable() {
                    return Err(direct_err);
                }
                let t0 = std::time::Instant::now();
                let mut cmd = std::process::Command::new("nix-prefetch-url");
                cmd.arg("--unpack").arg("--print-path");
                if let Some(ref n) = name_opt {
                    cmd.arg("--name").arg(n);
                }
                cmd.arg(&url);
                if let Some(ref s) = sha_opt {
                    cmd.arg(s);
                }
                let out = cmd.output().map_err(|_| direct_err.clone())?;
                self.profile.fetch_ns += t0.elapsed().as_nanos() as u64;
                self.profile.fetch_calls += 1;
                if !out.status.success() {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::IoError,
                        format!(
                            "fetchTarball failed for '{url}': {}",
                            String::from_utf8_lossy(&out.stderr).trim()
                        ),
                        source_id,
                        span,
                    ));
                }
                let stdout = String::from_utf8_lossy(&out.stdout);
                stdout.lines().last().unwrap_or("").trim().to_owned()
            }
        };
        if let Some(ref mut vfs) = self.vfs_trace {
            vfs.record_immutable_store_file(Path::new(&store_path));
        }
        let sid = self.interner.intern(&store_path);
        let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
        Ok(self.heap.make_string(sid, ctx))
    }

    fn exec_fetch_url(
        &mut self,
        arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let v = self.force(arg)?;
        let (url, name_opt, sha_opt) = if let Some(aid) = v.as_attrset() {
            let url_sym = self.interner.intern("url");
            let uv = self.heap.attrset_get(aid, url_sym).ok_or_else(|| {
                EvalError::runtime(
                    RuntimeErrorKind::MissingAttribute,
                    "attribute 'url' missing in builtins.fetchurl",
                    source_id,
                    span,
                )
            })?;
            let (u, _) = self.expect_string_owned(uv, span, source_id)?;
            let n = if let Some(nv) = self.heap.attrset_get(aid, self.syms.name) {
                Some(self.expect_string_owned(nv, span, source_id)?.0)
            } else {
                None
            };
            let sha_sym = self.interner.intern("sha256");
            let s = if let Some(sv) = self.heap.attrset_get(aid, sha_sym) {
                Some(self.expect_string_owned(sv, span, source_id)?.0)
            } else {
                None
            };
            (u, n, s)
        } else {
            let (u, _) = self.expect_string_owned(v, span, source_id)?;
            (u, None, None)
        };

        // Match Nix's default `builtins.fetchurl` store name: URL path basename (stripped of query).
        let derived_name = name_opt.clone().unwrap_or_else(|| {
            let without_query = url.split(['?', '#']).next().unwrap_or(&url);
            let raw = without_query
                .rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or("source");
            crate::nar::store_name_for_path(Path::new(raw), None)
        });
        let pinned_hash = sha_opt
            .as_deref()
            .and_then(|s| crate::nar::normalize_fod_hash(s, Some("sha256")).ok());

        // Tier 0 & Tier 1: zero-subprocess fast path when `sha256` is pinned and already in
        // `/nix/store/<hash>-<name>` or `<cache_dir>/flake-sources/<hash>-<name>`!
        if let Some((ref algo, ref hex)) = pinned_hash {
            let inner = sha256_hex(format!("fixed:out:{algo}:{hex}:").as_bytes());
            let candidate = make_store_path("/nix/store", "output:out", &inner, &derived_name);
            if !crate::flake::no_nix_mode() && Path::new(&candidate).exists() {
                if let Some(ref mut vfs) = self.vfs_trace {
                    vfs.record_immutable_store_file(Path::new(&candidate));
                }
                let sid = self.interner.intern(&candidate);
                let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
                return Ok(self.heap.make_string(sid, ctx));
            }
            if algo == "sha256"
                && let Some(base) = candidate.strip_prefix("/nix/store/")
            {
                let cached = self.config.flake_sources_dir().join(base);
                if cached.is_file() {
                    self.mount_virtual_store_file(candidate.clone(), cached.clone());
                    self.pending_store_paths.insert(
                        candidate.clone(),
                        crate::daemon::PendingStorePath {
                            fs_path: cached,
                            name: derived_name.clone(),
                            allowed_files: None,
                            recursive: false,
                        },
                    );
                    if let Some(ref mut vfs) = self.vfs_trace {
                        vfs.record_immutable_store_file(Path::new(&candidate));
                    }
                    let sid = self.interner.intern(&candidate);
                    let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
                    return Ok(self.heap.make_string(sid, ctx));
                }
            }
        }

        // Tier 2: fast direct curl + SHA-256 verify into `<cache_dir>/flake-sources/`,
        // falling back to `nix-prefetch-url` for non-sha256 algorithms or if `curl` fails.
        let can_direct_sha256 = pinned_hash
            .as_ref()
            .is_none_or(|(algo, _)| algo == "sha256");
        let store_path = if can_direct_sha256 {
            let exp_hex = pinned_hash.as_ref().map(|(_, h)| h.as_str());
            match crate::flake::fetch_url_nixless(
                self,
                &url,
                &derived_name,
                exp_hex,
                span,
                source_id,
            ) {
                Ok(sp) => sp,
                Err(direct_err) => {
                    if !crate::flake::nix_store_usable() {
                        return Err(direct_err);
                    }
                    let t0 = std::time::Instant::now();
                    let mut cmd = std::process::Command::new("nix-prefetch-url");
                    cmd.arg("--print-path");
                    if let Some(ref n) = name_opt {
                        cmd.arg("--name").arg(n);
                    }
                    cmd.arg(&url);
                    if let Some(ref s) = sha_opt {
                        cmd.arg(s);
                    }
                    let out = cmd.output().map_err(|_| direct_err.clone())?;
                    self.profile.fetch_ns += t0.elapsed().as_nanos() as u64;
                    self.profile.fetch_calls += 1;
                    if !out.status.success() {
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::IoError,
                            format!(
                                "builtins.fetchurl failed for '{url}': {}",
                                String::from_utf8_lossy(&out.stderr).trim()
                            ),
                            source_id,
                            span,
                        ));
                    }
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    stdout.lines().last().unwrap_or("").trim().to_owned()
                }
            }
        } else {
            let t0 = std::time::Instant::now();
            let mut cmd = std::process::Command::new("nix-prefetch-url");
            cmd.arg("--print-path");
            if let Some(ref n) = name_opt {
                cmd.arg("--name").arg(n);
            }
            cmd.arg(&url);
            if let Some(ref s) = sha_opt {
                cmd.arg(s);
            }
            let out = cmd.output().map_err(|e| {
                EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("builtins.fetchurl failed for '{url}': {e}"),
                    source_id,
                    span,
                )
            })?;
            self.profile.fetch_ns += t0.elapsed().as_nanos() as u64;
            self.profile.fetch_calls += 1;
            if !out.status.success() {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!(
                        "builtins.fetchurl failed for '{url}': {}",
                        String::from_utf8_lossy(&out.stderr).trim()
                    ),
                    source_id,
                    span,
                ));
            }
            let stdout = String::from_utf8_lossy(&out.stdout);
            stdout.lines().last().unwrap_or("").trim().to_owned()
        };
        if let Some(ref mut vfs) = self.vfs_trace {
            vfs.record_immutable_store_file(Path::new(&store_path));
        }
        let sid = self.interner.intern(&store_path);
        let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
        Ok(self.heap.make_string(sid, ctx))
    }

    fn exec_fetch_closure(
        &mut self,
        arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let aid = self.expect_attrset(arg, span, source_id)?;

        let from_store_sym = self.interner.intern("fromStore");
        let from_store_v = self.heap.attrset_get(aid, from_store_sym).ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::MissingAttribute,
                "attribute 'fromStore' missing in builtins.fetchClosure",
                source_id,
                span,
            )
        })?;
        let (from_store, _) = self.expect_string_owned(from_store_v, span, source_id)?;
        let from_store = from_store.trim().trim_end_matches('/').to_owned();
        if !(from_store.starts_with("https://")
            || from_store.starts_with("http://")
            || from_store.starts_with("file://"))
        {
            return Err(EvalError::runtime(
                RuntimeErrorKind::Other,
                format!(
                    "builtins.fetchClosure: unsupported fromStore URI '{from_store}' (expected https://, http://, or file://)"
                ),
                source_id,
                span,
            ));
        }

        let from_path_sym = self.interner.intern("fromPath");
        let from_path_v = self.heap.attrset_get(aid, from_path_sym).ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::MissingAttribute,
                "attribute 'fromPath' missing in builtins.fetchClosure",
                source_id,
                span,
            )
        })?;
        let (from_path, _) = self.expect_string_owned(from_path_v, span, source_id)?;
        if crate::nar::extract_store_hash(&from_path).is_none() {
            return Err(EvalError::runtime(
                RuntimeErrorKind::Other,
                format!("builtins.fetchClosure: invalid store path '{from_path}'"),
                source_id,
                span,
            ));
        }

        let to_path_sym = self.interner.intern("toPath");
        let to_path_opt = if let Some(tp_v) = self.heap.attrset_get(aid, to_path_sym) {
            let (tp, _) = self.expect_string_owned(tp_v, span, source_id)?;
            if tp.is_empty() {
                None
            } else {
                if crate::nar::extract_store_hash(&tp).is_none() {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("builtins.fetchClosure: invalid toPath '{tp}'"),
                        source_id,
                        span,
                    ));
                }
                Some(tp)
            }
        } else {
            None
        };

        let input_addressed_sym = self.interner.intern("inputAddressed");
        let input_addressed = if let Some(ia_v) = self.heap.attrset_get(aid, input_addressed_sym) {
            self.expect_bool(ia_v, span, source_id)?
        } else {
            false
        };

        let target_path = to_path_opt.as_deref().unwrap_or(&from_path).to_owned();

        // Fast path 1: already present in local `/nix/store` (zero network!).
        if !crate::flake::no_nix_mode() && Path::new(&target_path).exists() {
            if let Some(ref mut vfs) = self.vfs_trace {
                vfs.record_immutable_store_file(Path::new(&target_path));
            }
            let sid = self.interner.intern(&target_path);
            let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
            return Ok(self.heap.make_string(sid, ctx));
        }

        // Fast path 2: already cached in virtual store `<cache_dir>/flake-sources/<base>`.
        let sources_dir = self.config.flake_sources_dir();
        let target_base = target_path
            .strip_prefix("/nix/store/")
            .unwrap_or(&target_path);
        let cached_target = sources_dir.join(target_base);
        if cached_target.exists() {
            self.mount_virtual_store_path(target_path.clone(), cached_target, None);
            if let Some(ref mut vfs) = self.vfs_trace {
                vfs.record_immutable_store_file(Path::new(&target_path));
            }
            let sid = self.interner.intern(&target_path);
            let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
            return Ok(self.heap.make_string(sid, ctx));
        }

        let is_file_store = from_store.starts_with("file://");
        if !is_file_store && self.config.offline {
            return Err(EvalError::runtime(
                RuntimeErrorKind::IoError,
                format!(
                    "builtins.fetchClosure: cannot fetch '{from_path}' from '{from_store}' in --offline mode"
                ),
                source_id,
                span,
            ));
        }

        let fetch_rel_bytes = |rel: &str| -> Result<Vec<u8>, EvalError> {
            let rel = rel.trim_start_matches('/');
            if rel.split('/').any(|seg| seg == "..") {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("builtins.fetchClosure: invalid relative cache path '{rel}'"),
                    source_id,
                    span,
                ));
            }
            if let Some(rest) = from_store.strip_prefix("file://") {
                let root = rest.strip_prefix("localhost").unwrap_or(rest);
                let full = Path::new(root).join(rel);
                std::fs::read(&full).map_err(|e| {
                    EvalError::runtime(
                        RuntimeErrorKind::IoError,
                        format!(
                            "builtins.fetchClosure: failed reading '{}': {e}",
                            full.display()
                        ),
                        source_id,
                        span,
                    )
                })
            } else {
                let url = format!("{from_store}/{rel}");
                let resp =
                    crate::http::get_bytes(&url, &[], Some(std::time::Duration::from_secs(60)))
                        .map_err(|e| {
                            EvalError::runtime(
                                RuntimeErrorKind::IoError,
                                format!(
                                    "builtins.fetchClosure: HTTP request failed for '{url}': {e}"
                                ),
                                source_id,
                                span,
                            )
                        })?;
                if !(200..300).contains(&resp.status) {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::IoError,
                        format!(
                            "builtins.fetchClosure: HTTP {} fetching '{url}'",
                            resp.status
                        ),
                        source_id,
                        span,
                    ));
                }
                Ok(resp.body)
            }
        };

        let t0 = std::time::Instant::now();
        let mut queue: std::collections::VecDeque<String> = std::collections::VecDeque::new();
        let mut visited: FxHashSet<String> = FxHashSet::default();
        let mut fetched: Vec<(crate::nar::ParsedNarInfo, Vec<u8>)> = Vec::new();
        queue.push_back(from_path.clone());
        visited.insert(from_path.clone());

        while let Some(cur_path) = queue.pop_front() {
            if cur_path != from_path
                && !crate::flake::no_nix_mode()
                && Path::new(&cur_path).exists()
            {
                continue;
            }
            let Some(hash) = crate::nar::extract_store_hash(&cur_path) else {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::Other,
                    format!("builtins.fetchClosure: invalid referenced store path '{cur_path}'"),
                    source_id,
                    span,
                ));
            };
            let narinfo_bytes = fetch_rel_bytes(&format!("{hash}.narinfo"))?;
            let narinfo_text = String::from_utf8(narinfo_bytes).map_err(|e| {
                EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("builtins.fetchClosure: invalid UTF-8 in {hash}.narinfo: {e}"),
                    source_id,
                    span,
                )
            })?;
            let narinfo = crate::nar::parse_narinfo(&narinfo_text).map_err(|msg| {
                EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!("builtins.fetchClosure: malformed {hash}.narinfo: {msg}"),
                    source_id,
                    span,
                )
            })?;
            if narinfo.store_path != cur_path {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!(
                        "builtins.fetchClosure: .narinfo StorePath mismatch (expected '{cur_path}', got '{}')",
                        narinfo.store_path
                    ),
                    source_id,
                    span,
                ));
            }
            let compressed = fetch_rel_bytes(&narinfo.url)?;
            if let Some(ref exp_file_hex) = narinfo.file_hash_hex {
                let actual_file_hex = sha256_hex(&compressed);
                if !actual_file_hex.eq_ignore_ascii_case(exp_file_hex) {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::IoError,
                        format!(
                            "builtins.fetchClosure: FileHash mismatch for '{cur_path}' (expected {exp_file_hex}, got {actual_file_hex})"
                        ),
                        source_id,
                        span,
                    ));
                }
            }
            let nar =
                crate::nar::decompress_nar(&narinfo.compression, &compressed).map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::IoError,
                        format!("builtins.fetchClosure: failed decompressing '{cur_path}': {msg}"),
                        source_id,
                        span,
                    )
                })?;
            crate::nar::verify_nar_sha256(&nar, &narinfo.nar_hash_hex, Some(narinfo.nar_size))
                .map_err(|msg| {
                    EvalError::runtime(
                        RuntimeErrorKind::IoError,
                        format!(
                            "builtins.fetchClosure: NAR integrity check failed for '{cur_path}': {msg}"
                        ),
                        source_id,
                        span,
                    )
                })?;

            for r in &narinfo.references {
                if r != &cur_path && visited.insert(r.clone()) {
                    queue.push_back(r.clone());
                }
            }
            fetched.push((narinfo, nar));
        }

        self.profile.fetch_ns += t0.elapsed().as_nanos() as u64;
        self.profile.fetch_calls += 1;

        let (root_info, root_nar) = fetched.first().ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::IoError,
                format!("builtins.fetchClosure: failed to fetch '{from_path}'"),
                source_id,
                span,
            )
        })?;

        // When rewriting a reference-free path to a content-addressed `toPath`, verify that
        // `toPath` matches the verified NAR's exact content-addressed Nix store path.
        if !input_addressed
            && let Some(ref tp) = to_path_opt
            && tp != &from_path
            && root_info.references.is_empty()
            && let Some(tp_rest) = tp.strip_prefix("/nix/store/")
            && tp_rest.len() > 33
        {
            let tp_name = &tp_rest[33..];
            let expected_ca =
                make_store_path("/nix/store", "source", &root_info.nar_hash_hex, tp_name);
            if expected_ca != *tp {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::IoError,
                    format!(
                        "builtins.fetchClosure: rewritten toPath '{tp}' does not match content-addressed path '{expected_ca}'"
                    ),
                    source_id,
                    span,
                ));
            }
        }

        // Unpack the verified root NAR into `<cache_dir>/flake-sources/<target_base>` and mount
        // virtually so `builtins.readFile` / `import` / `readDir` work seamlessly even without
        // a running `nix-daemon` or root privileges.
        std::fs::create_dir_all(&sources_dir).map_err(|e| {
            EvalError::runtime(
                RuntimeErrorKind::IoError,
                format!(
                    "builtins.fetchClosure: cannot create cache dir '{}': {e}",
                    sources_dir.display()
                ),
                source_id,
                span,
            )
        })?;
        let tmp_unpack = sources_dir.join(format!(
            ".fetch-closure-{}-{}.tmp",
            std::process::id(),
            target_base
        ));
        let _ = std::fs::remove_dir_all(&tmp_unpack);
        let _ = std::fs::remove_file(&tmp_unpack);
        crate::nar::unpack_nar_to_path(root_nar, &tmp_unpack).map_err(|msg| {
            let _ = std::fs::remove_dir_all(&tmp_unpack);
            let _ = std::fs::remove_file(&tmp_unpack);
            EvalError::runtime(
                RuntimeErrorKind::IoError,
                format!("builtins.fetchClosure: failed unpacking NAR for '{from_path}': {msg}"),
                source_id,
                span,
            )
        })?;
        if !cached_target.exists()
            && let Err(e) = std::fs::rename(&tmp_unpack, &cached_target)
            && !cached_target.exists()
        {
            let _ = std::fs::remove_dir_all(&tmp_unpack);
            let _ = std::fs::remove_file(&tmp_unpack);
            return Err(EvalError::runtime(
                RuntimeErrorKind::IoError,
                format!(
                    "builtins.fetchClosure: failed committing unpacked closure to '{}': {e}",
                    cached_target.display()
                ),
                source_id,
                span,
            ));
        }
        let _ = std::fs::remove_dir_all(&tmp_unpack);
        let _ = std::fs::remove_file(&tmp_unpack);

        let root_nar_hex = root_info.nar_hash_hex.clone();

        // Best-effort registration in `nix-daemon` when all fetched paths are signed or CA and
        // `target_path == from_path`.
        if !crate::flake::no_nix_mode()
            && target_path == from_path
            && fetched
                .iter()
                .all(|(info, _)| !info.sigs.is_empty() || info.ca.is_some())
            && let Ok(mut daemon) =
                crate::daemon::NixDaemonClient::connect_configured(None, &self.config)
        {
            let items: Vec<crate::daemon::BatchStoreUploadItem> = fetched
                .into_iter()
                .rev()
                .map(|(info, nar)| crate::daemon::BatchStoreUploadItem {
                    store_path: info.store_path,
                    deriver: info.deriver.unwrap_or_default(),
                    references: info.references,
                    registration_time: 0,
                    ultimate: false,
                    sigs: info.sigs,
                    nar,
                    nar_hash_hex: info.nar_hash_hex,
                    ca: info.ca.unwrap_or_default(),
                })
                .collect();
            let _ = daemon.add_multiple_to_store(&items);
        }

        self.mount_virtual_store_path(target_path.clone(), cached_target, Some(root_nar_hex));
        if let Some(ref mut vfs) = self.vfs_trace {
            vfs.record_immutable_store_file(Path::new(&target_path));
        }
        let sid = self.interner.intern(&target_path);
        let ctx = self.heap.contexts.single(ContextElement::Plain(sid));
        Ok(self.heap.make_string(sid, ctx))
    }

    fn exec_fetch_git(
        &mut self,
        arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let v = self.force(arg)?;
        let url = if let Some(aid) = v.as_attrset() {
            let url_sym = self.interner.intern("url");
            let uv = self.heap.attrset_get(aid, url_sym).ok_or_else(|| {
                EvalError::runtime(
                    RuntimeErrorKind::MissingAttribute,
                    "attribute 'url' missing in fetchGit",
                    source_id,
                    span,
                )
            })?;
            let (u, _) = self.coerce_to_string_opts(uv, false, false, span, source_id)?;
            let rev_sym = self.interner.intern("rev");
            if let Some(rv) = self.heap.attrset_get(aid, rev_sym) {
                let (r, _) = self.expect_string_owned(rv, span, source_id)?;
                format!("git+{u}?rev={r}")
            } else {
                format!("git+{u}")
            }
        } else {
            let (u, _) = self.coerce_to_string_opts(v, false, false, span, source_id)?;
            format!("git+{u}")
        };
        let info = crate::flake::resolve_flake_source(self, &url, span, source_id)?;
        let out_str = info.path.to_string_lossy().into_owned();
        let out_sid = self.interner.intern(&out_str);
        let out_val = if out_str.starts_with("/nix/store/") {
            let ctx = self.heap.contexts.single(ContextElement::Plain(out_sid));
            self.heap.make_string(out_sid, ctx)
        } else {
            Value::string_plain(out_sid)
        };
        let mut entries = vec![AttrEntry {
            key: self.syms.out_path,
            value: out_val,
        }];
        if let Some(ref rev) = info.rev {
            entries.push(AttrEntry {
                key: self.interner.intern("rev"),
                value: Value::string_plain(self.interner.intern(rev)),
            });
            let short = &rev[..rev.len().min(7)];
            entries.push(AttrEntry {
                key: self.interner.intern("shortRev"),
                value: Value::string_plain(self.interner.intern(short)),
            });
        }
        if let Some(ref nh) = info.nar_hash {
            entries.push(AttrEntry {
                key: self.interner.intern("narHash"),
                value: Value::string_plain(self.interner.intern(nh)),
            });
        }
        Ok(Value::attrset(self.heap.alloc_attrset(entries)))
    }

    fn exec_fetch_tree(
        &mut self,
        arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let v = self.force(arg)?;
        let url = if let Some(aid) = v.as_attrset() {
            let type_sym = self.interner.intern("type");
            let tv = self.heap.attrset_get(aid, type_sym).ok_or_else(|| {
                EvalError::runtime(
                    RuntimeErrorKind::MissingAttribute,
                    "attribute 'type' missing in fetchTree",
                    source_id,
                    span,
                )
            })?;
            let (kind, _) = self.expect_string_owned(tv, span, source_id)?;
            match kind.as_str() {
                "path" => {
                    let ps = self.interner.intern("path");
                    let pv = self.heap.attrset_get(aid, ps).unwrap();
                    let (p, _) = self.expect_string_owned(pv, span, source_id)?;
                    format!("path:{p}")
                }
                "github" | "gitlab" | "sourcehut" => {
                    let os = self.interner.intern("owner");
                    let rs = self.interner.intern("repo");
                    let (o, _) = self.expect_string_owned(
                        self.heap.attrset_get(aid, os).ok_or_else(|| {
                            EvalError::runtime(
                                RuntimeErrorKind::MissingAttribute,
                                "attribute 'owner' missing in fetchTree",
                                source_id,
                                span,
                            )
                        })?,
                        span,
                        source_id,
                    )?;
                    let (r, _) = self.expect_string_owned(
                        self.heap.attrset_get(aid, rs).ok_or_else(|| {
                            EvalError::runtime(
                                RuntimeErrorKind::MissingAttribute,
                                "attribute 'repo' missing in fetchTree",
                                source_id,
                                span,
                            )
                        })?,
                        span,
                        source_id,
                    )?;
                    let revs = self.interner.intern("rev");
                    let refs = self.interner.intern("ref");
                    let rev_opt = self.heap.attrset_get(aid, revs);
                    let ref_opt = self.heap.attrset_get(aid, refs);
                    if rev_opt.is_some() && ref_opt.is_some() {
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::Other,
                            format!(
                                "flake reference of type '{kind}' cannot specify both 'ref' and 'rev'"
                            ),
                            source_id,
                            span,
                        ));
                    }
                    if let Some(rv) = rev_opt {
                        let (rev, _) = self.expect_string_owned(rv, span, source_id)?;
                        format!("{kind}:{o}/{r}/{rev}")
                    } else if let Some(rf) = ref_opt {
                        let (git_ref, _) = self.expect_string_owned(rf, span, source_id)?;
                        format!("{kind}:{o}/{r}/{git_ref}")
                    } else {
                        format!("{kind}:{o}/{r}")
                    }
                }
                _ => {
                    let us = self.interner.intern("url");
                    let uv = self.heap.attrset_get(aid, us).ok_or_else(|| {
                        EvalError::runtime(
                            RuntimeErrorKind::MissingAttribute,
                            "attribute 'url' missing in fetchTree",
                            source_id,
                            span,
                        )
                    })?;
                    self.expect_string_owned(uv, span, source_id)?.0
                }
            }
        } else {
            self.expect_string_owned(v, span, source_id)?.0
        };
        let info = crate::flake::resolve_flake_source(self, &url, span, source_id)?;
        let out_str = info.path.to_string_lossy().into_owned();
        let out_sid = self.interner.intern(&out_str);
        let out_val = if out_str.starts_with("/nix/store/") {
            let ctx = self.heap.contexts.single(ContextElement::Plain(out_sid));
            self.heap.make_string(out_sid, ctx)
        } else {
            Value::string_plain(out_sid)
        };
        let mut entries = vec![AttrEntry {
            key: self.syms.out_path,
            value: out_val,
        }];
        if let Some(ref nh) = info.nar_hash {
            entries.push(AttrEntry {
                key: self.interner.intern("narHash"),
                value: Value::string_plain(self.interner.intern(nh)),
            });
        }
        if let Some(ref rev) = info.rev {
            entries.push(AttrEntry {
                key: self.interner.intern("rev"),
                value: Value::string_plain(self.interner.intern(rev)),
            });
        }
        Ok(Value::attrset(self.heap.alloc_attrset(entries)))
    }

    fn exec_parse_flake_ref(
        &mut self,
        arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let (raw, _) = self.expect_string_owned(arg, span, source_id)?;
        let (base, query_opt) = raw.split_once('?').unwrap_or((raw.as_str(), ""));
        let mut attrs: BTreeMap<String, Value> = BTreeMap::new();

        // Parse optional `?k=v&k2=v2` query parameters first
        if !query_opt.is_empty() {
            for pair in query_opt.split('&') {
                if pair.is_empty() {
                    continue;
                }
                let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
                let val = match k {
                    "shallow" | "submodules" | "allRefs" => {
                        Value::bool(v == "1" || v.eq_ignore_ascii_case("true"))
                    }
                    "lastModified" | "revCount" => {
                        let n = v.parse::<i64>().map_err(|_| {
                            EvalError::runtime(
                                RuntimeErrorKind::Other,
                                format!("invalid integer query param '{k}={v}' in flake ref"),
                                source_id,
                                span,
                            )
                        })?;
                        self.heap.make_int(n)
                    }
                    _ => Value::string_plain(self.interner.intern(v)),
                };
                attrs.insert(k.to_owned(), val);
            }
        }

        if let Some(rest) = base.strip_prefix("path:") {
            attrs.insert(
                "type".to_owned(),
                Value::string_plain(self.interner.intern("path")),
            );
            attrs.insert(
                "path".to_owned(),
                Value::string_plain(self.interner.intern(rest)),
            );
        } else if base.starts_with('/')
            || base.starts_with("./")
            || base.starts_with("../")
            || base == "."
        {
            attrs.insert(
                "type".to_owned(),
                Value::string_plain(self.interner.intern("path")),
            );
            attrs.insert(
                "path".to_owned(),
                Value::string_plain(self.interner.intern(base)),
            );
        } else if let Some((scheme, rest)) = base.split_once(':')
            && matches!(scheme, "github" | "gitlab" | "sourcehut")
        {
            let parts: Vec<&str> = rest.splitn(3, '/').collect();
            if parts.len() < 2 || parts[0].is_empty() || parts[1].is_empty() {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::Other,
                    format!("invalid {scheme} flake reference '{raw}'"),
                    source_id,
                    span,
                ));
            }
            attrs.insert(
                "type".to_owned(),
                Value::string_plain(self.interner.intern(scheme)),
            );
            attrs.insert(
                "owner".to_owned(),
                Value::string_plain(self.interner.intern(parts[0])),
            );
            attrs.insert(
                "repo".to_owned(),
                Value::string_plain(self.interner.intern(parts[1])),
            );
            if let Some(ref_or_rev) = parts.get(2)
                && !ref_or_rev.is_empty()
            {
                let is_rev =
                    ref_or_rev.len() == 40 && ref_or_rev.bytes().all(|b| b.is_ascii_hexdigit());
                let key = if is_rev { "rev" } else { "ref" };
                if attrs.contains_key("rev") && key == "ref"
                    || attrs.contains_key("ref") && key == "rev"
                {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!("flake reference '{raw}' cannot specify both 'ref' and 'rev'"),
                        source_id,
                        span,
                    ));
                }
                attrs.insert(
                    key.to_owned(),
                    Value::string_plain(self.interner.intern(ref_or_rev)),
                );
            }
        } else if let Some(rest) = base.strip_prefix("git+") {
            attrs.insert(
                "type".to_owned(),
                Value::string_plain(self.interner.intern("git")),
            );
            attrs.insert(
                "url".to_owned(),
                Value::string_plain(self.interner.intern(rest)),
            );
        } else if base.starts_with("https://") || base.starts_with("http://") {
            attrs.insert(
                "type".to_owned(),
                Value::string_plain(self.interner.intern("tarball")),
            );
            attrs.insert(
                "url".to_owned(),
                Value::string_plain(self.interner.intern(base)),
            );
        } else if let Some(rest) = base.strip_prefix("flake:") {
            let (id, sub) = rest.split_once('/').unwrap_or((rest, ""));
            attrs.insert(
                "type".to_owned(),
                Value::string_plain(self.interner.intern("indirect")),
            );
            attrs.insert(
                "id".to_owned(),
                Value::string_plain(self.interner.intern(id)),
            );
            if !sub.is_empty() {
                let is_rev = sub.len() == 40 && sub.bytes().all(|b| b.is_ascii_hexdigit());
                let key = if is_rev { "rev" } else { "ref" };
                attrs.insert(
                    key.to_owned(),
                    Value::string_plain(self.interner.intern(sub)),
                );
            }
        } else if !base.is_empty() && !base.contains(':') {
            let (id, sub) = base.split_once('/').unwrap_or((base, ""));
            attrs.insert(
                "type".to_owned(),
                Value::string_plain(self.interner.intern("indirect")),
            );
            attrs.insert(
                "id".to_owned(),
                Value::string_plain(self.interner.intern(id)),
            );
            if !sub.is_empty() {
                let is_rev = sub.len() == 40 && sub.bytes().all(|b| b.is_ascii_hexdigit());
                let key = if is_rev { "rev" } else { "ref" };
                attrs.insert(
                    key.to_owned(),
                    Value::string_plain(self.interner.intern(sub)),
                );
            }
        } else {
            return Err(EvalError::runtime(
                RuntimeErrorKind::Other,
                format!("unsupported flake reference '{raw}'"),
                source_id,
                span,
            ));
        }

        let entries: Vec<AttrEntry> = attrs
            .into_iter()
            .map(|(k, v)| AttrEntry {
                key: self.interner.intern(&k),
                value: v,
            })
            .collect();
        Ok(Value::attrset(self.heap.alloc_attrset(entries)))
    }

    fn exec_flake_ref_to_string(
        &mut self,
        arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let aid = self.expect_attrset(arg, span, source_id)?;
        let entries = self.heap.attrset_entries_vec(aid);
        let mut map: BTreeMap<String, String> = BTreeMap::new();
        for e in entries {
            let k = self.interner.resolve(e.key).to_owned();
            let v = self.force(e.value)?;
            let s = match v.tag() {
                ValueTag::String => {
                    let (s, _) = self.heap.get_str(v, &self.interner).unwrap();
                    s.to_owned()
                }
                ValueTag::Int => {
                    let n = self.heap.get_int(v).unwrap();
                    if n < 0 {
                        return Err(EvalError::runtime(
                            RuntimeErrorKind::Other,
                            format!("flake ref attribute '{k}' cannot be negative integer {n}"),
                            source_id,
                            span,
                        ));
                    }
                    n.to_string()
                }
                ValueTag::Bool => if v.as_bool().unwrap() { "1" } else { "0" }.to_owned(),
                _ => {
                    return Err(self.type_err("a string, int, or bool", v, span, source_id));
                }
            };
            map.insert(k, s);
        }

        let kind = map.remove("type").ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::MissingAttribute,
                "attribute 'type' missing in builtins.flakeRefToString",
                source_id,
                span,
            )
        })?;

        let mut out = match kind.as_str() {
            "github" | "gitlab" | "sourcehut" => {
                let owner = map.remove("owner").ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::MissingAttribute,
                        "attribute 'owner' missing in builtins.flakeRefToString",
                        source_id,
                        span,
                    )
                })?;
                let repo = map.remove("repo").ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::MissingAttribute,
                        "attribute 'repo' missing in builtins.flakeRefToString",
                        source_id,
                        span,
                    )
                })?;
                if map.contains_key("ref") && map.contains_key("rev") {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!(
                            "flake reference of type '{kind}' cannot specify both 'ref' and 'rev'"
                        ),
                        source_id,
                        span,
                    ));
                }
                let mut s = format!("{kind}:{owner}/{repo}");
                if let Some(rf) = map.remove("ref") {
                    s.push('/');
                    s.push_str(&rf);
                } else if let Some(rv) = map.remove("rev") {
                    s.push('/');
                    s.push_str(&rv);
                }
                s
            }
            "path" => {
                let p = map.remove("path").ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::MissingAttribute,
                        "attribute 'path' missing in builtins.flakeRefToString",
                        source_id,
                        span,
                    )
                })?;
                format!("path:{p}")
            }
            "git" => {
                let u = map.remove("url").ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::MissingAttribute,
                        "attribute 'url' missing in builtins.flakeRefToString",
                        source_id,
                        span,
                    )
                })?;
                format!("git+{u}")
            }
            "tarball" => map.remove("url").ok_or_else(|| {
                EvalError::runtime(
                    RuntimeErrorKind::MissingAttribute,
                    "attribute 'url' missing in builtins.flakeRefToString",
                    source_id,
                    span,
                )
            })?,
            "indirect" => {
                let id = map.remove("id").ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::MissingAttribute,
                        "attribute 'id' missing in builtins.flakeRefToString",
                        source_id,
                        span,
                    )
                })?;
                let mut s = format!("flake:{id}");
                if let Some(rf) = map.remove("ref") {
                    s.push('/');
                    s.push_str(&rf);
                } else if let Some(rv) = map.remove("rev") {
                    s.push('/');
                    s.push_str(&rv);
                }
                s
            }
            other => {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::Other,
                    format!("unsupported flake ref type '{other}'"),
                    source_id,
                    span,
                ));
            }
        };

        if !map.is_empty() {
            out.push('?');
            for (i, (k, v)) in map.into_iter().enumerate() {
                if i > 0 {
                    out.push('&');
                }
                out.push_str(&k);
                out.push('=');
                out.push_str(&v);
            }
        }
        Ok(Value::string_plain(self.interner.intern(&out)))
    }

    fn extract_fs_path(
        &mut self,
        val: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<PathBuf, EvalError> {
        let v = self.force(val)?;
        match v.tag() {
            ValueTag::Path => {
                let pid = v.as_path().unwrap();
                Ok(PathBuf::from(self.heap.path(pid)))
            }
            ValueTag::String => {
                let (s, ctx) = self.heap.get_str(v, &self.interner).unwrap();
                let p = PathBuf::from(normalize_path_str(s));
                self.ensure_ifd_realized(ctx, &p, span, source_id)?;
                Ok(p)
            }
            ValueTag::AttrSet => {
                // Support passing derivations (`outPath` / `__toString`) directly to `import`/`readFile` (IFD)!
                let (s, ctx) = self.coerce_to_string_opts(v, false, false, span, source_id)?;
                let p = PathBuf::from(normalize_path_str(&s));
                self.ensure_ifd_realized(ctx, &p, span, source_id)?;
                Ok(p)
            }
            _ => Err(self.type_err("a path", v, span, source_id)),
        }
    }

    #[inline]
    fn coerce_drv_val(
        &mut self,
        val: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<(DrvStr, u32), EvalError> {
        let v = if val.is_thunk() {
            self.force(val)?
        } else {
            val
        };
        if let Some(sid) = v.as_plain_string() {
            return Ok((DrvStr::Interned(sid), 0));
        }
        if v.as_ctx_string().is_some() {
            let (sid, ctx) = self.heap.get_string(v, &self.interner).unwrap();
            return Ok((DrvStr::Interned(sid), ctx));
        }
        if let Some((s, ctx)) = self.heap.get_str(v, &self.interner) {
            return Ok((DrvStr::Owned(s.to_owned()), ctx));
        }
        if v.is_null() {
            return Ok((DrvStr::Static(""), 0));
        }
        if let Some(b) = v.as_bool() {
            return Ok((DrvStr::Static(if b { "1" } else { "" }), 0));
        }
        if let Some(lid) = v.as_list()
            && self.heap.list(lid).is_empty()
        {
            return Ok((DrvStr::Static(""), 0));
        }
        let (s, ctx) = self.coerce_to_string_opts(v, true, true, span, source_id)?;
        Ok((DrvStr::Owned(s), ctx))
    }

    fn exec_derivation_strict(
        &mut self,
        arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let aid = self.expect_attrset(arg, span, source_id)?;

        let ignore_nulls = if let Some(v) = self.heap.attrset_get(aid, self.syms.ignore_nulls) {
            self.expect_bool(v, span, source_id)?
        } else if let Some(v) = self.heap.attrset_get(aid, self.syms.dunder_ignore_nulls) {
            self.expect_bool(v, span, source_id)?
        } else {
            false
        };

        let structured_attrs =
            if let Some(v) = self.heap.attrset_get(aid, self.syms.structured_attrs) {
                self.expect_bool(v, span, source_id)?
            } else {
                false
            };

        let content_addressed =
            if let Some(v) = self.heap.attrset_get(aid, self.syms.content_addressed) {
                self.expect_bool(v, span, source_id)?
            } else {
                false
            };

        let n_attrs = self.heap.attrset_len(aid);
        // Speculatively evaluate independent top-level derivation attrs in parallel for the
        // outermost 1–2 plain-env derivations (e.g. `nixos-system-voyager`'s `activationScript`,
        // `etc`, `systemd`, `graphics-drivers`, `systemBuilderCommands`) so heavy independent
        // subsystems overlap across cores. Skip `__structuredAttrs` (used by `hello`/`python3`
        // where 1 `stdenv` thunk dominates; `buildEnv`/`home-manager-path` already parallelize
        // their `pkgs = builtins.toJSON ...` inside `BuiltinId::ToJSON`).
        if !structured_attrs && self.drv_depth <= 2 && n_attrs >= 8 {
            let vals: Vec<Value> = self.heap.attrset_values(aid).to_vec();
            self.speculative_parallel_force_coerce(&vals, 2, true, true);
        }
        let mut env_entries: Vec<(DrvStr, DrvStr)> = Vec::with_capacity(n_attrs + 4);
        let mut json_map: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
        let mut drv_name: Option<DrvStr> = None;
        let mut system: Option<DrvStr> = None;
        let mut builder: Option<DrvStr> = None;
        let mut drv_args: Vec<DrvStr> = Vec::new();
        let mut outputs: Vec<StringId> = vec![self.syms.out];
        let mut output_hash: Option<DrvStr> = None;
        let mut output_hash_algo: Option<DrvStr> = None;
        let mut output_hash_mode: DrvStr = DrvStr::Static("flat");
        let mut input_srcs_raw: Vec<StringId> = Vec::new();
        let mut input_drvs_raw: FxHashMap<StringId, Vec<StringId>> = FxHashMap::default();

        for idx in 0..n_attrs {
            let entry_key = self.heap.attrset_keys(aid)[idx];
            if entry_key == self.syms.ignore_nulls
                || entry_key == self.syms.dunder_ignore_nulls
                || entry_key == self.syms.content_addressed
            {
                continue;
            }
            let entry_val = self.heap.attrset_values(aid)[idx];
            let val = if entry_val.is_thunk() {
                self.force(entry_val)?
            } else {
                entry_val
            };
            if ignore_nulls && val.is_null() {
                continue;
            }
            if structured_attrs && entry_key == self.syms.structured_attrs {
                continue;
            }
            let k_str = self.interner.resolve(entry_key);
            match k_str {
                "args" => {
                    let lid = self.expect_list(val, span, source_id)?;
                    let alen = self.heap.list(lid).len();
                    drv_args.reserve(alen);
                    if alen >= 2 {
                        let mut par_triggered = false;
                        for ai in 0..alen {
                            let item = self.heap.list(lid)[ai];
                            let t0 = (!par_triggered && ai < 4 && alen - ai >= 2)
                                .then(std::time::Instant::now);
                            let (s, ctx) = self.coerce_drv_val(item, span, source_id)?;
                            if ctx != 0 {
                                self.collect_drv_context_ids(
                                    ctx,
                                    &mut input_srcs_raw,
                                    &mut input_drvs_raw,
                                );
                            }
                            drv_args.push(s);
                            if let Some(start_t) = t0
                                && start_t.elapsed().as_nanos() >= 2_000_000
                            {
                                par_triggered = true;
                                let rest: Vec<Value> = self.heap.list(lid)[ai + 1..].to_vec();
                                self.speculative_parallel_force_coerce(&rest, 2, true, true);
                            }
                        }
                    } else {
                        for ai in 0..alen {
                            let item = self.heap.list(lid)[ai];
                            let (s, ctx) = self.coerce_drv_val(item, span, source_id)?;
                            if ctx != 0 {
                                self.collect_drv_context_ids(
                                    ctx,
                                    &mut input_srcs_raw,
                                    &mut input_drvs_raw,
                                );
                            }
                            drv_args.push(s);
                        }
                    }
                }
                "outputs" => {
                    let lid = self.expect_list(val, span, source_id)?;
                    let olen = self.heap.list(lid).len();
                    outputs.clear();
                    outputs.reserve(olen);
                    for oi in 0..olen {
                        let item = self.heap.list(lid)[oi];
                        let (sid, _) = self.expect_string(item, span, source_id)?;
                        outputs.push(sid);
                    }
                    if structured_attrs {
                        let (jv, ctx) = value_to_json(self, val, span, source_id)?;
                        if ctx != 0 {
                            self.collect_drv_context_ids(
                                ctx,
                                &mut input_srcs_raw,
                                &mut input_drvs_raw,
                            );
                        }
                        json_map.insert("outputs".to_owned(), jv);
                    } else if outputs.len() == 1 {
                        env_entries
                            .push((DrvStr::Interned(entry_key), DrvStr::Interned(outputs[0])));
                    } else {
                        let joined = outputs
                            .iter()
                            .map(|&sid| self.interner.resolve(sid))
                            .collect::<Vec<_>>()
                            .join(" ");
                        env_entries.push((DrvStr::Interned(entry_key), DrvStr::Owned(joined)));
                    }
                }
                "name" | "system" | "builder" | "outputHash" | "outputHashAlgo"
                | "outputHashMode" => {
                    let which = match k_str {
                        "name" => 0u8,
                        "system" => 1,
                        "builder" => 2,
                        "outputHash" => 3,
                        "outputHashAlgo" => 4,
                        _ => 5,
                    };
                    let (s, ctx) = self.coerce_drv_val(val, span, source_id)?;
                    if ctx != 0 {
                        self.collect_drv_context_ids(ctx, &mut input_srcs_raw, &mut input_drvs_raw);
                    }
                    match which {
                        0 => drv_name = Some(s.clone()),
                        1 => system = Some(s.clone()),
                        2 => builder = Some(s.clone()),
                        3 => output_hash = Some(s.clone()),
                        4 => output_hash_algo = Some(s.clone()),
                        _ => output_hash_mode = s.clone(),
                    }
                    if structured_attrs {
                        let k_owned = self.interner.resolve(entry_key).to_owned();
                        json_map.insert(
                            k_owned,
                            serde_json::Value::String(s.into_string(&self.interner)),
                        );
                    } else {
                        env_entries.push((DrvStr::Interned(entry_key), s));
                    }
                }
                _ => {
                    if structured_attrs {
                        let k_owned = k_str.to_owned();
                        let (jv, ctx) = value_to_json(self, val, span, source_id)?;
                        if ctx != 0 {
                            self.collect_drv_context_ids(
                                ctx,
                                &mut input_srcs_raw,
                                &mut input_drvs_raw,
                            );
                        }
                        json_map.insert(k_owned, jv);
                    } else {
                        let (s, ctx) = self.coerce_drv_val(val, span, source_id)?;
                        if ctx != 0 {
                            self.collect_drv_context_ids(
                                ctx,
                                &mut input_srcs_raw,
                                &mut input_drvs_raw,
                            );
                        }
                        env_entries.push((DrvStr::Interned(entry_key), s));
                    }
                }
            }
        }

        if structured_attrs {
            let json_str = serde_json::to_string(&serde_json::Value::Object(json_map))
                .unwrap_or_else(|_| "{}".to_owned());
            env_entries.push((DrvStr::Static("__json"), DrvStr::Owned(json_str)));
        }

        let name_val = drv_name.ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::MissingAttribute,
                "required attribute 'name' missing in derivation",
                source_id,
                span,
            )
        })?;
        let system_val = system.ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::MissingAttribute,
                "required attribute 'system' missing in derivation",
                source_id,
                span,
            )
        })?;
        let builder_val = builder.ok_or_else(|| {
            EvalError::runtime(
                RuntimeErrorKind::MissingAttribute,
                "required attribute 'builder' missing in derivation",
                source_id,
                span,
            )
        })?;

        let interner = &self.interner;
        let name = name_val.as_str(interner);
        let system = system_val.as_str(interner);
        let builder = builder_val.as_str(interner);

        // Sort & deduplicate `input_srcs` and `input_drvs` by `&str` (zero String clones!).
        let mut input_srcs: Vec<&str> = input_srcs_raw
            .iter()
            .map(|&sid| interner.resolve(sid))
            .collect();
        input_srcs.sort_unstable();
        input_srcs.dedup();

        let mut input_drvs: Vec<(&str, Vec<&str>)> = Vec::with_capacity(input_drvs_raw.len());
        for (drv_sid, outs_raw) in &input_drvs_raw {
            let mut outs: Vec<&str> = outs_raw.iter().map(|&o| interner.resolve(o)).collect();
            outs.sort_unstable();
            outs.dedup();
            input_drvs.push((interner.resolve(*drv_sid), outs));
        }
        input_drvs.sort_unstable_by(|a, b| a.0.cmp(b.0));

        // Sort `env_entries` lexicographically by key `&str` once!
        env_entries.sort_unstable_by(|a, b| a.0.as_str(interner).cmp(b.0.as_str(interner)));
        let env_set = |entries: &mut Vec<(DrvStr, DrvStr)>, key_sid: StringId, val: DrvStr| {
            let kstr = interner.resolve(key_sid);
            match entries.binary_search_by(|(k, _)| k.as_str(interner).cmp(kstr)) {
                Ok(idx) => entries[idx].1 = val,
                Err(idx) => entries.insert(idx, (DrvStr::Interned(key_sid), val)),
            }
        };

        // ATerm `outputs` list is always sorted alphabetically by output name (`std::map` in Nix).
        let mut sorted_outputs: Vec<StringId> = outputs.clone();
        sorted_outputs.sort_unstable_by(|&a, &b| interner.resolve(a).cmp(interner.resolve(b)));

        let store_dir = "/nix/store";
        let mut out_paths: Vec<(StringId, String)> = Vec::with_capacity(sorted_outputs.len());
        let mut modulo_input_drvs: Vec<(&str, Vec<&str>)> = Vec::new();
        let mut fods_modulo: Option<String> = None;
        let mut fod_aterm_algo: Option<String> = None;
        let mut fod_aterm_hex: Option<String> = None;
        let mut ca_aterm_algo: Option<String> = None;
        let mut is_ca_or_deferred = false;

        let non_empty_output_hash = output_hash
            .as_ref()
            .filter(|oh| !oh.as_str(interner).is_empty());
        let has_ca_input = input_drvs
            .iter()
            .any(|(child_drv, _)| self.ca_drvs.contains(*child_drv));

        if let Some(oh) = non_empty_output_hash {
            // Fixed-output derivation: normalize SRI / Nix-base32 / hex into lowercase hex!
            let oh_str = oh.as_str(interner);
            let algo_opt = output_hash_algo.as_ref().map(|a| a.as_str(interner));
            let (algo, hex_hash) = crate::nar::normalize_fod_hash(oh_str, algo_opt)
                .map_err(|msg| EvalError::runtime(RuntimeErrorKind::Other, msg, source_id, span))?;
            let is_recursive = output_hash_mode.as_str(interner) == "recursive";
            let mode_prefix = if is_recursive { "r:" } else { "" };
            let out_path = if is_recursive && algo == "sha256" {
                // Nix special case: recursive sha256 FODs use `"source"` hash type directly!
                make_store_path(store_dir, "source", &hex_hash, name)
            } else {
                let prefix = format!("fixed:out:{mode_prefix}{algo}:{hex_hash}:");
                let inner = sha256_hex(prefix.as_bytes());
                make_store_path(store_dir, "output:out", &inner, name)
            };
            let mod_preimage = format!("fixed:out:{mode_prefix}{algo}:{hex_hash}:{out_path}");
            fods_modulo = Some(sha256_hex(mod_preimage.as_bytes()));
            fod_aterm_algo = Some(format!("{mode_prefix}{algo}"));
            fod_aterm_hex = Some(hex_hash);
            let out_sym = self.syms.out;
            out_paths.push((out_sym, out_path.clone()));
            env_set(&mut env_entries, out_sym, DrvStr::Owned(out_path));
        } else if content_addressed {
            // Floating content-addressed derivation (`__contentAddressed = true` with empty/absent
            // `outputHash`): ATerm outputs carry `("<out>", "", "<mode><algo>", "")`, ATerm `env`
            // holds `builtins.placeholder <out>`, and returned output paths are downstream
            // placeholders (`/<nixbase32(sha256("nix-upstream-output:<drv_hash>:<out_name>"))>`).
            let algo = output_hash_algo
                .as_ref()
                .map(|a| a.as_str(interner))
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    EvalError::runtime(
                        RuntimeErrorKind::MissingAttribute,
                        "required attribute 'outputHashAlgo' missing in content-addressed derivation",
                        source_id,
                        span,
                    )
                })?;
            if !matches!(algo, "md5" | "sha1" | "sha256" | "sha512") {
                return Err(EvalError::runtime(
                    RuntimeErrorKind::Other,
                    format!("unsupported outputHashAlgo '{algo}' in content-addressed derivation"),
                    source_id,
                    span,
                ));
            }
            let mode_str = output_hash_mode.as_str(interner);
            let mode_prefix = match mode_str {
                "recursive" => "r:",
                "flat" | "" => "",
                other => {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        format!(
                            "unsupported outputHashMode '{other}' in content-addressed derivation (expected 'flat' or 'recursive')"
                        ),
                        source_id,
                        span,
                    ));
                }
            };
            ca_aterm_algo = Some(format!("{mode_prefix}{algo}"));
            is_ca_or_deferred = true;
            for &o_sid in &sorted_outputs {
                let o = interner.resolve(o_sid);
                env_set(
                    &mut env_entries,
                    o_sid,
                    DrvStr::Owned(compute_placeholder(o)),
                );
            }
            if !input_drvs.is_empty() {
                let mut mod_map: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
                for (child_drv, outs) in &input_drvs {
                    let key: &str = self
                        .drv_modulo_cache
                        .get(*child_drv)
                        .map(String::as_str)
                        .or_else(|| {
                            self.pending_drvs
                                .get(*child_drv)
                                .map(|d| d.modulo_hash.as_str())
                        })
                        .unwrap_or(*child_drv);
                    mod_map.entry(key).or_default().extend(outs.iter().copied());
                }
                modulo_input_drvs = mod_map
                    .into_iter()
                    .map(|(k, s)| (k, s.into_iter().collect()))
                    .collect();
            }
        } else if has_ca_input {
            // Deferred derivation: depends on a floating CA / deferred `inputDrv`, so its ATerm
            // outputs and env output variables remain empty (`""`) and its returned output paths
            // are downstream placeholders derived from its `.drv` hash.
            is_ca_or_deferred = true;
            for &o_sid in &sorted_outputs {
                env_set(&mut env_entries, o_sid, DrvStr::Static(""));
            }
            let mut mod_map: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
            for (child_drv, outs) in &input_drvs {
                let key: &str = self
                    .drv_modulo_cache
                    .get(*child_drv)
                    .map(String::as_str)
                    .or_else(|| {
                        self.pending_drvs
                            .get(*child_drv)
                            .map(|d| d.modulo_hash.as_str())
                    })
                    .unwrap_or(*child_drv);
                mod_map.entry(key).or_default().extend(outs.iter().copied());
            }
            modulo_input_drvs = mod_map
                .into_iter()
                .map(|(k, s)| (k, s.into_iter().collect()))
                .collect();
        } else {
            // Input-addressed derivation: Nix `hashDerivationModulo` replaces every child
            // `input_drv` path key with its `modulo_hash` before hashing the empty-output ATerm!
            for &o_sid in &sorted_outputs {
                env_set(&mut env_entries, o_sid, DrvStr::Static(""));
            }
            if !input_drvs.is_empty() {
                let mut mod_map: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
                for (child_drv, outs) in &input_drvs {
                    let key: &str = self
                        .drv_modulo_cache
                        .get(*child_drv)
                        .map(String::as_str)
                        .or_else(|| {
                            self.pending_drvs
                                .get(*child_drv)
                                .map(|d| d.modulo_hash.as_str())
                        })
                        .unwrap_or(*child_drv);
                    mod_map.entry(key).or_default().extend(outs.iter().copied());
                }
                modulo_input_drvs = mod_map
                    .into_iter()
                    .map(|(k, s)| (k, s.into_iter().collect()))
                    .collect();
            }
            let empty_outs: Vec<(&str, &str, &str, &str)> = sorted_outputs
                .iter()
                .map(|&o| (interner.resolve(o), "", "", ""))
                .collect();
            let out_hash_modulo = hash_aterm_sha256(
                &empty_outs,
                &modulo_input_drvs,
                &input_srcs,
                system,
                builder,
                &drv_args,
                &env_entries,
                interner,
            );
            for &o_sid in &sorted_outputs {
                let o = interner.resolve(o_sid);
                let out_name = if o == "out" {
                    Cow::Borrowed(name)
                } else {
                    Cow::Owned(format!("{name}-{o}"))
                };
                let kind = format!("output:{o}");
                let p = make_store_path(store_dir, &kind, &out_hash_modulo, &out_name);
                out_paths.push((o_sid, p.clone()));
                env_set(&mut env_entries, o_sid, DrvStr::Owned(p));
            }
        }

        // Build final ATerm with real output paths to compute the `.drv` store path,
        // AND compute this derivation's `modulo_hash` (with populated outputs + modulo inputDrvs)
        // for any parent derivations that depend on it!
        let out_tuples: Vec<(&str, &str, &str, &str)> = sorted_outputs
            .iter()
            .map(|&o_sid| {
                let o = interner.resolve(o_sid);
                if let Some(ref ca_algo) = ca_aterm_algo {
                    (o, "", ca_algo.as_str(), "")
                } else if is_ca_or_deferred {
                    (o, "", "", "")
                } else {
                    let p = out_paths
                        .iter()
                        .find(|(k, _)| *k == o_sid)
                        .map(|(_, v)| v.as_str())
                        .unwrap_or("");
                    if let (Some(algo), Some(hex)) = (&fod_aterm_algo, &fod_aterm_hex) {
                        (o, p, algo.as_str(), hex.as_str())
                    } else {
                        (o, p, "", "")
                    }
                }
            })
            .collect();

        let (drv_text_hash, modulo_hash, final_aterm_opt) = if self.record_drvs {
            let (final_aterm, tail_offset) = build_aterm_with_tail_offset(
                &out_tuples,
                &input_drvs,
                &input_srcs,
                system,
                builder,
                &drv_args,
                &env_entries,
                interner,
            );
            let drv_text_hash = sha256_hex(final_aterm.as_bytes());
            let modulo_hash = if let Some(fm) = fods_modulo {
                fm
            } else if input_drvs.is_empty() {
                drv_text_hash.clone()
            } else {
                hash_aterm_prefix_and_tail_sha256(
                    &out_tuples,
                    &modulo_input_drvs,
                    &final_aterm.as_bytes()[tail_offset..],
                )
            };
            (drv_text_hash, modulo_hash, Some(final_aterm))
        } else if fods_modulo.is_some() || input_drvs.is_empty() {
            // Pure eval fast path: hash directly without allocating an ATerm `String`!
            let drv_text_hash = hash_aterm_sha256(
                &out_tuples,
                &input_drvs,
                &input_srcs,
                system,
                builder,
                &drv_args,
                &env_entries,
                interner,
            );
            let modulo_hash = fods_modulo.unwrap_or_else(|| drv_text_hash.clone());
            (drv_text_hash, modulo_hash, None)
        } else {
            // Pure eval fast path with `input_drvs`: format the shared tail ONCE into our
            // reusable `aterm_tail_scratch` buffer (zero per-drv String allocation!) and
            // hash both `final_aterm` and `modulo_hash` against it!
            let mut tail = std::mem::take(&mut self.aterm_tail_scratch);
            tail.clear();
            write_aterm_tail(
                &mut tail,
                &input_srcs,
                system,
                builder,
                &drv_args,
                &env_entries,
                interner,
            );
            let drv_text_hash =
                hash_aterm_prefix_and_tail_sha256(&out_tuples, &input_drvs, tail.as_bytes());
            let modulo_hash =
                hash_aterm_prefix_and_tail_sha256(&out_tuples, &modulo_input_drvs, tail.as_bytes());
            self.aterm_tail_scratch = tail;
            (drv_text_hash, modulo_hash, None)
        };
        // Nix `makeTextPath` includes all sorted references (`input_srcs ∪ input_drvs.keys()`):
        // `"text"` if empty, otherwise `"text:ref1:ref2:..."`.
        let mut drv_ref_strs: Vec<&str> = Vec::with_capacity(input_srcs.len() + input_drvs.len());
        drv_ref_strs.extend(input_srcs.iter().copied());
        drv_ref_strs.extend(input_drvs.iter().map(|(k, _)| *k));
        drv_ref_strs.sort_unstable();
        drv_ref_strs.dedup();
        let text_kind = if drv_ref_strs.is_empty() {
            Cow::Borrowed("text")
        } else {
            let mut tk = String::with_capacity(5 + drv_ref_strs.len() * 54);
            tk.push_str("text:");
            for (i, r) in drv_ref_strs.iter().enumerate() {
                if i > 0 {
                    tk.push(':');
                }
                tk.push_str(r);
            }
            Cow::Owned(tk)
        };
        let suffix = format!("{name}.drv");
        let drv_path = make_store_path(store_dir, &text_kind, &drv_text_hash, &suffix);
        if is_ca_or_deferred {
            let drv_hash_part = drv_path
                .strip_prefix("/nix/store/")
                .and_then(|rest| rest.get(..32))
                .unwrap_or("");
            for &o_sid in &sorted_outputs {
                let o = interner.resolve(o_sid);
                let out_name = if o == "out" {
                    Cow::Borrowed(name)
                } else {
                    Cow::Owned(format!("{name}-{o}"))
                };
                out_paths.push((o_sid, compute_ca_placeholder(drv_hash_part, &out_name)));
            }
            self.ca_drvs.insert(drv_path.clone());
        }
        self.drv_modulo_cache
            .insert(drv_path.clone(), modulo_hash.clone());
        if let Some(final_aterm) = final_aterm_opt {
            let refs = drv_ref_strs.iter().map(|s| (*s).to_owned()).collect();
            let input_drv_keys = input_drvs.iter().map(|(k, _)| (*k).to_owned()).collect();
            let out_map: BTreeMap<String, String> = out_paths
                .iter()
                .map(|(k, v)| (self.interner.resolve(*k).to_owned(), v.clone()))
                .collect();
            self.pending_drvs.insert(
                drv_path.clone(),
                crate::daemon::PendingDrv {
                    drv_path: drv_path.clone(),
                    suffix,
                    aterm: final_aterm,
                    modulo_hash,
                    refs,
                    input_drvs: input_drv_keys,
                    outputs: out_map,
                },
            );
        }
        let drv_path_sid = self.interner.intern(&drv_path);

        let mut res_entries = Vec::with_capacity(outputs.len() + 1);
        let drv_ctx = self
            .heap
            .contexts
            .single(ContextElement::AllDrvOutputs(drv_path_sid));
        let drv_val = self.heap.make_string(drv_path_sid, drv_ctx);
        res_entries.push(AttrEntry {
            key: self.syms.drv_path,
            value: drv_val,
        });

        for &out_sym in &outputs {
            let out_path = out_paths
                .iter()
                .find(|(k, _)| *k == out_sym)
                .map(|(_, v)| v.as_str())
                .unwrap_or("");
            let out_path_sid = self.interner.intern(out_path);
            let ctx = self.heap.contexts.single(ContextElement::DrvOutput {
                drv_path: drv_path_sid,
                output: out_sym,
            });
            let out_val = self.heap.make_string(out_path_sid, ctx);
            res_entries.push(AttrEntry {
                key: out_sym,
                value: out_val,
            });
        }

        Ok(Value::attrset(self.heap.alloc_attrset(res_entries)))
    }

    /// Native Rust `builtins.derivation` wrapper — 100% semantically identical to `<nix/derivation.nix>`
    /// (lazy `strict`, circular per-output attrsets, `all`, `drvAttrs`, `type = "derivation"`,
    /// `outputName`), with zero interpreted wrapper frames and zero intermediate `//` attrset clones!
    fn exec_derivation_native(
        &mut self,
        drv_attrs_arg: Value,
        span: Span,
        source_id: SourceId,
    ) -> Result<Value, EvalError> {
        let drv_attrs_val = self.force(drv_attrs_arg)?;
        let Some(drv_aid) = drv_attrs_val.as_attrset() else {
            return Err(self.type_err("a set", drv_attrs_val, span, source_id));
        };

        let outputs_sym = self.syms.outputs;
        let output_syms: Vec<StringId> =
            if let Some(ov) = self.heap.attrset_get(drv_aid, outputs_sym) {
                let ov_forced = self.force(ov)?;
                let Some(lid) = ov_forced.as_list() else {
                    return Err(self.type_err("a list", ov_forced, span, source_id));
                };
                let items: Vec<Value> = self.heap.list(lid).to_vec();
                if items.is_empty() {
                    return Err(EvalError::runtime(
                        RuntimeErrorKind::Other,
                        "'head' called on an empty list",
                        source_id,
                        span,
                    ));
                }
                let mut syms = Vec::with_capacity(items.len());
                for item in items {
                    let (sid, _) = self.expect_string(item, span, source_id)?;
                    syms.push(sid);
                }
                syms
            } else {
                vec![self.syms.out]
            };

        let strict_thunk = self.make_call_thunk(
            Value::builtin(BuiltinId::DerivationStrict as u16),
            drv_attrs_val,
            span,
            source_id,
        );
        let drv_path_sym = self.syms.drv_path;
        let out_path_sym = self.syms.out_path;
        let type_sym = self.syms.r#type;
        let output_name_sym = self.syms.output_name;
        let all_sym = self.syms.all;
        let drv_attrs_sym = self.syms.drv_attrs;
        let drv_type_val = Value::string_plain(self.syms.derivation);

        let drv_path_thunk = self.make_call2_thunk(
            Value::builtin(BuiltinId::GetAttr as u16),
            Value::string_plain(drv_path_sym),
            strict_thunk,
            span,
            source_id,
        );

        // Pre-allocate circular placeholder thunks for each output so `pkg.out`, `pkg.dev`, and `pkg.all`
        // all share the exact same output attrsets without redundant cloning!
        let mut placeholders = Vec::with_capacity(output_syms.len());
        let mut all_vals = Vec::with_capacity(output_syms.len());
        for _ in &output_syms {
            let pt = self.heap.alloc_placeholder_thunk();
            placeholders.push(pt);
            all_vals.push(Value::thunk(pt));
        }
        let all_list = Value::list(self.heap.alloc_list(&all_vals));

        // Snapshot original `drvAttrs` entries once
        let orig_keys: Vec<StringId> = self.heap.attrset_keys(drv_aid).to_vec();
        let orig_vals: Vec<Value> = self.heap.attrset_values(drv_aid).to_vec();

        let mut first_out_val = Value::null();
        for (idx, &out_sym) in output_syms.iter().enumerate() {
            let out_path_thunk = self.make_call2_thunk(
                Value::builtin(BuiltinId::GetAttr as u16),
                Value::string_plain(out_sym),
                strict_thunk,
                span,
                source_id,
            );

            let mut entries = Vec::with_capacity(orig_keys.len() + output_syms.len() + 6);
            for (&k, &v) in orig_keys.iter().zip(orig_vals.iter()) {
                if k == all_sym
                    || k == drv_attrs_sym
                    || k == out_path_sym
                    || k == drv_path_sym
                    || k == type_sym
                    || k == output_name_sym
                    || output_syms.contains(&k)
                {
                    continue;
                }
                entries.push(AttrEntry { key: k, value: v });
            }
            for (&osym, &pval) in output_syms.iter().zip(all_vals.iter()) {
                if osym == all_sym
                    || osym == drv_attrs_sym
                    || osym == out_path_sym
                    || osym == drv_path_sym
                    || osym == type_sym
                    || osym == output_name_sym
                {
                    continue;
                }
                entries.push(AttrEntry {
                    key: osym,
                    value: pval,
                });
            }
            entries.push(AttrEntry {
                key: all_sym,
                value: all_list,
            });
            entries.push(AttrEntry {
                key: drv_attrs_sym,
                value: drv_attrs_val,
            });
            entries.push(AttrEntry {
                key: out_path_sym,
                value: out_path_thunk,
            });
            entries.push(AttrEntry {
                key: drv_path_sym,
                value: drv_path_thunk,
            });
            entries.push(AttrEntry {
                key: type_sym,
                value: drv_type_val,
            });
            entries.push(AttrEntry {
                key: output_name_sym,
                value: Value::string_plain(out_sym),
            });

            let out_val = Value::attrset(self.heap.alloc_attrset(entries));
            self.heap.finish_thunk(placeholders[idx], out_val);
            if idx == 0 {
                first_out_val = out_val;
            }
        }

        Ok(first_out_val)
    }

    /// Parallelize `read_dir` + string interning across all child subdirectories of large
    /// immutable `/nix/store/` shard trees (e.g. `pkgs/by-name`'s 767 shard directories).
    #[inline(never)]
    fn prefetch_store_subdirs_parallel(&mut self, subdirs: Vec<(PathBuf, PathBuf)>) {
        // Skip if L1.5 cache is already warm for the first child directory.
        if let Some(ref reader) = self.l15_reader
            && let Some((first_logical, _)) = subdirs.first()
            && let Some(first_str) = first_logical.to_str()
            && reader.get_readdir(first_str).is_some()
        {
            return;
        }
        let interner = &self.interner;
        let dir_directory = self.syms.dir_directory;
        let dir_regular = self.syms.dir_regular;
        let dir_symlink = self.syms.dir_symlink;
        let dir_unknown = self.syms.dir_unknown;
        let results: Vec<(PathBuf, Vec<(StringId, StringId)>)> = crate::parallel::eval_pool()
            .install(|| {
                subdirs
                    .into_par_iter()
                    .filter_map(|(logical, host)| {
                        let rd = std::fs::read_dir(&host).ok()?;
                        let mut entries = Vec::with_capacity(32);
                        for ent in rd {
                            let ent = ent.ok()?;
                            let fname = ent.file_name();
                            let key = if let Some(s) = fname.to_str() {
                                interner.intern(s)
                            } else {
                                interner.intern(&fname.to_string_lossy())
                            };
                            let ft = ent.file_type().ok()?;
                            let kind_sym = if ft.is_dir() {
                                dir_directory
                            } else if ft.is_symlink() {
                                dir_symlink
                            } else if ft.is_file() {
                                dir_regular
                            } else {
                                dir_unknown
                            };
                            entries.push((key, kind_sym));
                        }
                        Some((logical, entries))
                    })
                    .collect()
            });
        self.readdir_cache.reserve(results.len());
        for (logical, entries) in results {
            self.readdir_cache.insert(logical, entries);
        }
    }

    #[inline]
    fn collect_drv_context_ids(
        &self,
        ctx_id: u32,
        input_srcs: &mut Vec<StringId>,
        input_drvs: &mut FxHashMap<StringId, Vec<StringId>>,
    ) {
        let out_sym = self.syms.out;
        for &elem in self.heap.contexts.get(ctx_id) {
            match elem {
                ContextElement::Plain(p) => {
                    input_srcs.push(p);
                }
                ContextElement::DrvOutput { drv_path, output } => {
                    input_drvs.entry(drv_path).or_default().push(output);
                }
                ContextElement::AllDrvOutputs(drv_path) => {
                    input_drvs.entry(drv_path).or_default().push(out_sym);
                }
            }
        }
    }
}

/// Zero-copy string representation for `derivationStrict` env/args/name (avoids cloning
/// interned strings, bools, nulls, and empty lists across 17k+ derivations).
#[derive(Clone)]
pub(crate) enum DrvStr {
    Interned(StringId),
    Static(&'static str),
    Owned(String),
}

impl DrvStr {
    #[inline]
    pub(crate) fn as_str<'a>(&'a self, interner: &'a jix_arena::Interner) -> &'a str {
        match self {
            DrvStr::Interned(sid) => interner.resolve(*sid),
            DrvStr::Static(s) => s,
            DrvStr::Owned(s) => s.as_str(),
        }
    }

    #[inline]
    pub(crate) fn into_string(self, interner: &jix_arena::Interner) -> String {
        match self {
            DrvStr::Interned(sid) => interner.resolve(sid).to_owned(),
            DrvStr::Static(s) => s.to_owned(),
            DrvStr::Owned(s) => s,
        }
    }
}

pub(crate) trait AtermSink {
    fn write_bytes(&mut self, b: &[u8]);
    #[inline]
    fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }
    #[inline]
    fn write_byte(&mut self, b: u8) {
        self.write_bytes(&[b]);
    }
}

impl AtermSink for String {
    #[inline]
    fn write_bytes(&mut self, b: &[u8]) {
        // All bytes written by `write_aterm` come from valid UTF-8 `&str` slices or ASCII literals.
        if let Ok(s) = std::str::from_utf8(b) {
            self.push_str(s);
        }
    }
    #[inline]
    fn write_str(&mut self, s: &str) {
        self.push_str(s);
    }
    #[inline]
    fn write_byte(&mut self, b: u8) {
        self.push(b as char);
    }
}

struct Sha256AtermSink {
    hasher: Sha256,
    buf: [u8; 2048],
    len: usize,
}

impl Sha256AtermSink {
    #[inline]
    fn new() -> Self {
        Self {
            hasher: Sha256::new(),
            buf: [0u8; 2048],
            len: 0,
        }
    }

    #[inline]
    fn flush(&mut self) {
        if self.len > 0 {
            self.hasher.update(&self.buf[..self.len]);
            self.len = 0;
        }
    }

    fn finalize_hex(mut self) -> String {
        self.flush();
        let digest = self.hasher.finalize();
        let mut out = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(out, "{b:02x}");
        }
        out
    }
}

impl AtermSink for Sha256AtermSink {
    #[inline]
    fn write_bytes(&mut self, b: &[u8]) {
        if b.len() <= self.buf.len() - self.len {
            self.buf[self.len..self.len + b.len()].copy_from_slice(b);
            self.len += b.len();
        } else {
            self.flush();
            if b.len() < self.buf.len() {
                self.buf[..b.len()].copy_from_slice(b);
                self.len = b.len();
            } else {
                self.hasher.update(b);
            }
        }
    }

    #[inline]
    fn write_byte(&mut self, b: u8) {
        if self.len == self.buf.len() {
            self.flush();
        }
        self.buf[self.len] = b;
        self.len += 1;
    }
}

#[inline]
fn write_aterm_escaped<S: AtermSink>(sink: &mut S, s: &str) {
    sink.write_byte(b'"');
    let bytes = s.as_bytes();
    let mut last = 0usize;
    for (i, &b) in bytes.iter().enumerate() {
        let esc: &str = match b {
            b'\\' => "\\\\",
            b'"' => "\\\"",
            b'\n' => "\\n",
            b'\r' => "\\r",
            b'\t' => "\\t",
            _ => continue,
        };
        if i > last {
            sink.write_str(&s[last..i]);
        }
        sink.write_str(esc);
        last = i + 1;
    }
    if last < bytes.len() {
        sink.write_str(&s[last..]);
    }
    sink.write_byte(b'"');
}

fn write_aterm_prefix<S: AtermSink>(
    sink: &mut S,
    outputs: &[(&str, &str, &str, &str)],
    input_drvs: &[(&str, Vec<&str>)],
) {
    sink.write_str("Derive([");
    for (i, &(name, path, hash_algo, hash)) in outputs.iter().enumerate() {
        if i > 0 {
            sink.write_byte(b',');
        }
        sink.write_byte(b'(');
        write_aterm_escaped(sink, name);
        sink.write_byte(b',');
        write_aterm_escaped(sink, path);
        sink.write_byte(b',');
        write_aterm_escaped(sink, hash_algo);
        sink.write_byte(b',');
        write_aterm_escaped(sink, hash);
        sink.write_byte(b')');
    }
    sink.write_str("],[");
    for (i, (drv, outs)) in input_drvs.iter().enumerate() {
        if i > 0 {
            sink.write_byte(b',');
        }
        sink.write_byte(b'(');
        write_aterm_escaped(sink, drv);
        sink.write_str(",[");
        for (j, o) in outs.iter().enumerate() {
            if j > 0 {
                sink.write_byte(b',');
            }
            write_aterm_escaped(sink, o);
        }
        sink.write_str("])");
    }
}

pub(crate) fn write_aterm_tail<S: AtermSink>(
    sink: &mut S,
    input_srcs: &[&str],
    system: &str,
    builder: &str,
    args: &[DrvStr],
    env: &[(DrvStr, DrvStr)],
    interner: &jix_arena::Interner,
) {
    sink.write_str("],[");
    for (i, src) in input_srcs.iter().enumerate() {
        if i > 0 {
            sink.write_byte(b',');
        }
        write_aterm_escaped(sink, src);
    }
    sink.write_str("],");
    write_aterm_escaped(sink, system);
    sink.write_byte(b',');
    write_aterm_escaped(sink, builder);
    sink.write_str(",[");
    for (i, a) in args.iter().enumerate() {
        if i > 0 {
            sink.write_byte(b',');
        }
        write_aterm_escaped(sink, a.as_str(interner));
    }
    sink.write_str("],[");
    for (i, (k, v)) in env.iter().enumerate() {
        if i > 0 {
            sink.write_byte(b',');
        }
        sink.write_byte(b'(');
        write_aterm_escaped(sink, k.as_str(interner));
        sink.write_byte(b',');
        write_aterm_escaped(sink, v.as_str(interner));
        sink.write_byte(b')');
    }
    sink.write_str("])");
}

#[allow(clippy::too_many_arguments)]
fn write_aterm<S: AtermSink>(
    sink: &mut S,
    outputs: &[(&str, &str, &str, &str)],
    input_drvs: &[(&str, Vec<&str>)],
    input_srcs: &[&str],
    system: &str,
    builder: &str,
    args: &[DrvStr],
    env: &[(DrvStr, DrvStr)],
    interner: &jix_arena::Interner,
) {
    write_aterm_prefix(sink, outputs, input_drvs);
    write_aterm_tail(sink, input_srcs, system, builder, args, env, interner);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_aterm_with_tail_offset(
    outputs: &[(&str, &str, &str, &str)],
    input_drvs: &[(&str, Vec<&str>)],
    input_srcs: &[&str],
    system: &str,
    builder: &str,
    args: &[DrvStr],
    env: &[(DrvStr, DrvStr)],
    interner: &jix_arena::Interner,
) -> (String, usize) {
    let est = 256
        + input_drvs.len() * 64
        + input_srcs.len() * 56
        + env
            .iter()
            .map(|(_, v)| v.as_str(interner).len() + 24)
            .sum::<usize>();
    let mut s = String::with_capacity(est);
    write_aterm_prefix(&mut s, outputs, input_drvs);
    let tail_offset = s.len();
    write_aterm_tail(&mut s, input_srcs, system, builder, args, env, interner);
    (s, tail_offset)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hash_aterm_sha256(
    outputs: &[(&str, &str, &str, &str)],
    input_drvs: &[(&str, Vec<&str>)],
    input_srcs: &[&str],
    system: &str,
    builder: &str,
    args: &[DrvStr],
    env: &[(DrvStr, DrvStr)],
    interner: &jix_arena::Interner,
) -> String {
    let mut sink = Sha256AtermSink::new();
    write_aterm(
        &mut sink, outputs, input_drvs, input_srcs, system, builder, args, env, interner,
    );
    sink.finalize_hex()
}

pub(crate) fn hash_aterm_prefix_and_tail_sha256(
    outputs: &[(&str, &str, &str, &str)],
    input_drvs: &[(&str, Vec<&str>)],
    tail_bytes: &[u8],
) -> String {
    let mut sink = Sha256AtermSink::new();
    write_aterm_prefix(&mut sink, outputs, input_drvs);
    sink.write_bytes(tail_bytes);
    sink.finalize_hex()
}

fn dir_of_str(s: &str) -> String {
    match s.rfind('/') {
        Some(0) => "/".to_owned(),
        Some(idx) => s[..idx].to_owned(),
        None => ".".to_owned(),
    }
}

pub(crate) fn resolve_search_entry(prefix: &str, base: &str, target: &str) -> Option<String> {
    if prefix.is_empty() {
        let candidate = Path::new(base).join(target);
        if candidate.exists() {
            return Some(normalize_path_str(&candidate.to_string_lossy()));
        }
    } else if target == prefix {
        let candidate = Path::new(base);
        if candidate.exists() {
            return Some(normalize_path_str(&candidate.to_string_lossy()));
        }
    } else if let Some(rest) = target
        .strip_prefix(prefix)
        .and_then(|r| r.strip_prefix('/'))
    {
        let candidate = Path::new(base).join(rest);
        if candidate.exists() {
            return Some(normalize_path_str(&candidate.to_string_lossy()));
        }
    }
    None
}
