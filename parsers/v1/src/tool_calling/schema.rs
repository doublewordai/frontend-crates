// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded, cycle-safe JSON Schema property lookup and type resolution for
//! XML-based tool-call parsers.
//!
//! Resolves root-level parameter schemas through direct `properties`,
//! `patternProperties`, object `const`/`enum`, local `#`/`#/json/pointer`
//! `$ref` (Draft 2020-12 sibling semantics), `allOf`, `anyOf`/`oneOf`,
//! `if`/`then`/`else`, `dependentSchemas`, `additionalProperties`, and
//! `unevaluatedProperties`.
//!
//! Note on union semantics: in object-level `anyOf`/`oneOf`, a structured
//! variant that omits `param_name` (and is not boolean `true`) does not widen
//! the types declared by the variants that do mention `param_name`, so
//! discriminated unions like `oneOf: [{properties: {kind, count: integer}},
//! {properties: {kind, name: string}}]` still coerce `count` as an integer.
//! Boolean `true` variants explicitly return `Unconstrained`, preventing
//! `anyOf`/`oneOf` with a catch-all `true` branch from narrowing.

use regex::RegexBuilder;
use serde_json::Value;

pub(crate) const MAX_SCHEMA_REF_DEPTH: usize = 16;
pub(crate) const MAX_SCHEMA_DEPTH: usize = 32;
pub(crate) const MAX_SCHEMA_NODES: usize = 1024;
const MAX_PATTERN_LEN: usize = 256;
const MAX_PATTERN_REGEX_SIZE: usize = 1 << 12;
const MAX_PATTERN_COMPILES: usize = 32;
const PATTERN_COMPILE_COST: usize = 4;

/// Shared work budget across a single schema lookup.
struct LookupBudget {
    nodes: usize,
    pattern_compiles: usize,
}

impl LookupBudget {
    fn new() -> Self {
        Self {
            nodes: MAX_SCHEMA_NODES,
            pattern_compiles: MAX_PATTERN_COMPILES,
        }
    }

    fn spend(&mut self, cost: usize) -> Result<(), ()> {
        self.nodes = self.nodes.checked_sub(cost).ok_or(())?;
        Ok(())
    }

    fn try_spend_pattern(&mut self) -> Result<bool, ()> {
        self.spend(PATTERN_COMPILE_COST)?;
        if self.pattern_compiles == 0 {
            return Ok(false);
        }
        self.pattern_compiles -= 1;
        Ok(true)
    }
}

/// The JSON Schema types a parameter admits, as a bit set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SchemaTypes(pub(crate) u8);

impl SchemaTypes {
    pub(crate) const NULL: u8 = 1;
    pub(crate) const BOOLEAN: u8 = 1 << 1;
    pub(crate) const INTEGER: u8 = 1 << 2;
    pub(crate) const NUMBER: u8 = 1 << 3;
    pub(crate) const STRING: u8 = 1 << 4;
    pub(crate) const ARRAY: u8 = 1 << 5;
    pub(crate) const OBJECT: u8 = 1 << 6;

    /// The types a `type` name admits (case-insensitive, with the aliases XML
    /// parsers accept). A number admits integers.
    pub(crate) fn named(name: &str) -> Option<u8> {
        if name.eq_ignore_ascii_case("null") {
            Some(Self::NULL)
        } else if name.eq_ignore_ascii_case("boolean") || name.eq_ignore_ascii_case("bool") {
            Some(Self::BOOLEAN)
        } else if name.eq_ignore_ascii_case("integer") || name.eq_ignore_ascii_case("int") {
            Some(Self::INTEGER)
        } else if name.eq_ignore_ascii_case("number")
            || name.eq_ignore_ascii_case("float")
            || name.eq_ignore_ascii_case("double")
        {
            Some(Self::NUMBER | Self::INTEGER)
        } else if name.eq_ignore_ascii_case("string") {
            Some(Self::STRING)
        } else if name.eq_ignore_ascii_case("array") {
            Some(Self::ARRAY)
        } else if name.eq_ignore_ascii_case("object") {
            Some(Self::OBJECT)
        } else {
            None
        }
    }

    /// The types of an `enum` or `const` value. An integral number is also an
    /// integer.
    pub(crate) fn of_value(value: &Value) -> u8 {
        match value {
            Value::Null => Self::NULL,
            Value::Bool(_) => Self::BOOLEAN,
            Value::Number(n) if n.as_f64().is_some_and(|f| f.fract() != 0.0) => Self::NUMBER,
            Value::Number(_) => Self::NUMBER | Self::INTEGER,
            Value::String(_) => Self::STRING,
            Value::Array(_) => Self::ARRAY,
            Value::Object(_) => Self::OBJECT,
        }
    }

    pub(crate) fn admits(self, types: u8) -> bool {
        self.0 & types != 0
    }

    /// The canonical type name when the set holds a single type.
    pub(crate) fn single(self) -> Option<&'static str> {
        Some(match self.0 {
            Self::NULL => "null",
            Self::BOOLEAN => "boolean",
            Self::INTEGER => "integer",
            Self::NUMBER => "number",
            t if t == Self::NUMBER | Self::INTEGER => "number",
            Self::STRING => "string",
            Self::ARRAY => "array",
            Self::OBJECT => "object",
            _ => return None,
        })
    }
}

/// Property-value type constraint produced by evaluating a single value schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SchemaConstraint {
    /// No usable type restriction (e.g. `true`, `{}`, unknown type name,
    /// unresolvable or remote `$ref`, cycle).
    Unconstrained,
    /// Restricted to this bitmask (`0` = unsatisfiable, e.g. `false` or
    /// contradictory `allOf`).
    Types(u8),
}

impl SchemaConstraint {
    fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unconstrained, x) | (x, Self::Unconstrained) => x,
            (Self::Types(a), Self::Types(b)) => Self::Types(a & b),
        }
    }

    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unconstrained, _) | (_, Self::Unconstrained) => Self::Unconstrained,
            (Self::Types(a), Self::Types(b)) => Self::Types(a | b),
        }
    }
}

/// Result of looking up `param_name` on an object schema.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PropLookup {
    /// This object schema does not mention or constrain `param_name`.
    Absent,
    /// This object schema explicitly leaves `param_name` unconstrained
    /// (e.g. `properties: { k: {} }`, boolean `true` schema, ref-depth cutoff).
    Unconstrained,
    /// This object schema constrains `param_name` to this bitmask (`0` =
    /// unsatisfiable branch, e.g. boolean `false` schema).
    Types(u8),
}

impl PropLookup {
    fn from_constraint(c: SchemaConstraint) -> Self {
        match c {
            SchemaConstraint::Unconstrained => Self::Unconstrained,
            SchemaConstraint::Types(t) => Self::Types(t),
        }
    }

    fn intersect(self, other: Self) -> Self {
        match (self, other) {
            (Self::Absent, x) | (x, Self::Absent) => x,
            (Self::Unconstrained, x) | (x, Self::Unconstrained) => x,
            (Self::Types(a), Self::Types(b)) => Self::Types(a & b),
        }
    }

    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::Absent, x) | (x, Self::Absent) => x,
            (Self::Unconstrained, _) | (_, Self::Unconstrained) => Self::Unconstrained,
            (Self::Types(a), Self::Types(b)) => Self::Types(a | b),
        }
    }

    fn into_schema_types(self) -> Option<SchemaTypes> {
        match self {
            Self::Types(t) if t != 0 => Some(SchemaTypes(t)),
            _ => None,
        }
    }
}

/// Incremental folder for alternative object branches (`anyOf`, `oneOf`, or
/// exhaustive `then`+`else`). Unsatisfiable branches (`Types(0)`) drop out when
/// at least one satisfiable branch exists, so `anyOf: [{required: ["a"]}, false]`
/// stays `Absent` instead of wiping out sibling `properties`.
#[derive(Default)]
struct BranchUnion {
    saw_any: bool,
    saw_satisfiable: bool,
    acc: Option<PropLookup>,
}

impl BranchUnion {
    fn push(&mut self, branch: PropLookup) {
        self.saw_any = true;
        if branch == PropLookup::Types(0) {
            return;
        }
        self.saw_satisfiable = true;
        self.acc = Some(match self.acc {
            Some(acc) => acc.union(branch),
            None => branch,
        });
    }

    fn finish(self) -> PropLookup {
        if self.saw_any && !self.saw_satisfiable {
            PropLookup::Types(0)
        } else {
            self.acc.unwrap_or(PropLookup::Absent)
        }
    }
}

/// Separates unconditional constraints (`properties`, `patternProperties`, `$ref`,
/// `allOf`, `anyOf`/`oneOf`, exhaustive `if`/`then`/`else`, `additionalProperties`)
/// from conditional ones (`then` without `else`, `else` without `then`,
/// `dependentSchemas`). Conditional constraints never narrow an unconditional
/// constraint, and multiple conditional blocks union rather than intersect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ObjectPropResult {
    unconditional: PropLookup,
    conditional: PropLookup,
}

impl ObjectPropResult {
    const ABSENT: Self = Self {
        unconditional: PropLookup::Absent,
        conditional: PropLookup::Absent,
    };

    fn effective(self) -> PropLookup {
        match self.unconditional {
            PropLookup::Absent => self.conditional,
            other => other,
        }
    }

    fn combine_conjunctive(self, other: Self) -> Self {
        Self {
            unconditional: self.unconditional.intersect(other.unconditional),
            conditional: self.conditional.union(other.conditional),
        }
    }
}

/// Percent-decode a URI fragment into a UTF-8 JSON Pointer (RFC 3986 + RFC 6901).
fn percent_decode_utf8(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = (bytes[i + 1] as char).to_digit(16)?;
            let lo = (bytes[i + 2] as char).to_digit(16)?;
            out.push(((hi << 4) | lo) as u8);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// A `#` or `#/json/pointer` reference into the tool's parameter schema.
pub(crate) fn resolve_local_ref<'a>(reference: &str, root: &'a Value) -> Option<&'a Value> {
    let fragment = reference.strip_prefix('#')?;
    if fragment.is_empty() {
        return Some(root);
    }
    if !fragment.as_bytes().contains(&b'%') {
        return root.pointer(fragment);
    }
    let decoded = percent_decode_utf8(fragment)?;
    root.pointer(&decoded)
}

/// Evaluate the JSON Schema types admitted by a single property-value schema.
fn schema_types_constraint(
    schema: &Value,
    root: &Value,
    depth: usize,
    ref_depth: usize,
    budget: &mut LookupBudget,
    active: &mut Vec<*const Value>,
) -> Result<SchemaConstraint, ()> {
    if depth >= MAX_SCHEMA_DEPTH {
        return Ok(SchemaConstraint::Unconstrained);
    }
    budget.spend(1)?;
    match schema {
        Value::Bool(true) => return Ok(SchemaConstraint::Unconstrained),
        Value::Bool(false) => return Ok(SchemaConstraint::Types(0)),
        Value::Object(_) => {}
        _ => return Ok(SchemaConstraint::Unconstrained),
    }

    let ptr = schema as *const Value;
    if active.contains(&ptr) {
        return Ok(SchemaConstraint::Unconstrained);
    }
    active.push(ptr);
    let result = schema_types_constraint_obj(schema, root, depth + 1, ref_depth, budget, active);
    active.pop();
    result
}

fn schema_types_constraint_obj(
    schema: &Value,
    root: &Value,
    depth: usize,
    ref_depth: usize,
    budget: &mut LookupBudget,
    active: &mut Vec<*const Value>,
) -> Result<SchemaConstraint, ()> {
    let Some(obj) = schema.as_object() else {
        return Ok(SchemaConstraint::Unconstrained);
    };
    let mut types = SchemaConstraint::Unconstrained;
    let nullable = obj.get("nullable").and_then(Value::as_bool) == Some(true);

    let type_mask = match obj.get("type") {
        Some(Value::String(name)) => SchemaTypes::named(name),
        Some(Value::Array(names)) => names.iter().try_fold(0u8, |acc, name| {
            name.as_str().and_then(SchemaTypes::named).map(|t| acc | t)
        }),
        _ => None,
    };
    if let Some(mask) = type_mask {
        types = types.intersect(SchemaConstraint::Types(mask));
    }

    if let Some(values) = obj.get("enum").and_then(Value::as_array) {
        let mut mask = 0u8;
        for v in values {
            budget.spend(1)?;
            mask |= SchemaTypes::of_value(v);
        }
        types = types.intersect(SchemaConstraint::Types(mask));
    }
    if let Some(value) = obj.get("const") {
        types = types.intersect(SchemaConstraint::Types(SchemaTypes::of_value(value)));
    }
    if let Some(reference) = obj.get("$ref").and_then(Value::as_str)
        && ref_depth < MAX_SCHEMA_REF_DEPTH
        && let Some(target) = resolve_local_ref(reference, root)
    {
        let target_c = schema_types_constraint(target, root, depth, ref_depth + 1, budget, active)?;
        types = types.intersect(target_c);
    }
    for keyword in ["anyOf", "oneOf"] {
        if let Some(branches) = obj.get(keyword).and_then(Value::as_array)
            && !branches.is_empty()
        {
            let mut union = SchemaConstraint::Types(0);
            for branch in branches {
                let branch_c =
                    schema_types_constraint(branch, root, depth, ref_depth, budget, active)?;
                union = union.union(branch_c);
            }
            types = types.intersect(union);
        }
    }
    if let Some(branches) = obj.get("allOf").and_then(Value::as_array) {
        for branch in branches {
            let branch_c = schema_types_constraint(branch, root, depth, ref_depth, budget, active)?;
            types = types.intersect(branch_c);
        }
    }
    if let Some(if_schema) = obj.get("if") {
        match if_schema {
            Value::Bool(true) => {
                if let Some(then_s) = obj.get("then") {
                    let c =
                        schema_types_constraint(then_s, root, depth, ref_depth, budget, active)?;
                    types = types.intersect(c);
                }
            }
            Value::Bool(false) => {
                if let Some(else_s) = obj.get("else") {
                    let c =
                        schema_types_constraint(else_s, root, depth, ref_depth, budget, active)?;
                    types = types.intersect(c);
                }
            }
            _ => {
                if let (Some(then_s), Some(else_s)) = (obj.get("then"), obj.get("else")) {
                    let then_c =
                        schema_types_constraint(then_s, root, depth, ref_depth, budget, active)?;
                    let else_c =
                        schema_types_constraint(else_s, root, depth, ref_depth, budget, active)?;
                    types = types.intersect(then_c.union(else_c));
                }
            }
        }
    }
    if nullable
        && let SchemaConstraint::Types(mask) = types
        && mask != 0
    {
        types = SchemaConstraint::Types(mask | SchemaTypes::NULL);
    }
    Ok(types)
}

/// Resolve the admitted types for `param_name` from an object schema node.
fn object_param_lookup(
    schema: &Value,
    param_name: &str,
    root: &Value,
    depth: usize,
    ref_depth: usize,
    budget: &mut LookupBudget,
    active: &mut Vec<*const Value>,
) -> Result<ObjectPropResult, ()> {
    if depth >= MAX_SCHEMA_DEPTH {
        return Ok(ObjectPropResult {
            unconditional: PropLookup::Unconstrained,
            conditional: PropLookup::Absent,
        });
    }
    budget.spend(1)?;
    match schema {
        Value::Bool(true) => {
            return Ok(ObjectPropResult {
                unconditional: PropLookup::Unconstrained,
                conditional: PropLookup::Absent,
            });
        }
        Value::Bool(false) => {
            return Ok(ObjectPropResult {
                unconditional: PropLookup::Types(0),
                conditional: PropLookup::Absent,
            });
        }
        Value::Object(_) => {}
        _ => return Ok(ObjectPropResult::ABSENT),
    }

    let ptr = schema as *const Value;
    if active.contains(&ptr) {
        return Ok(ObjectPropResult::ABSENT);
    }
    active.push(ptr);
    let result = object_param_lookup_obj(
        schema,
        param_name,
        root,
        depth + 1,
        ref_depth,
        budget,
        active,
    );
    active.pop();
    result
}

fn object_param_lookup_obj(
    schema: &Value,
    param_name: &str,
    root: &Value,
    depth: usize,
    ref_depth: usize,
    budget: &mut LookupBudget,
    active: &mut Vec<*const Value>,
) -> Result<ObjectPropResult, ()> {
    let Some(obj) = schema.as_object() else {
        return Ok(ObjectPropResult::ABSENT);
    };

    let mut res = ObjectPropResult::ABSENT;
    let mut matched_local = false;
    let mut pattern_uncompiled = false;

    if let Some(prop_schema) = obj
        .get("properties")
        .and_then(Value::as_object)
        .and_then(|props| props.get(param_name))
    {
        matched_local = true;
        let c =
            schema_types_constraint(prop_schema, root, depth, ref_depth, budget, &mut Vec::new())?;
        res.unconditional = res.unconditional.intersect(PropLookup::from_constraint(c));
    }

    if let Some(patterns) = obj.get("patternProperties").and_then(Value::as_object) {
        for (pattern, pat_schema) in patterns {
            if pattern.len() > MAX_PATTERN_LEN {
                budget.spend(1)?;
                pattern_uncompiled = true;
                continue;
            }
            if !budget.try_spend_pattern()? {
                pattern_uncompiled = true;
                break;
            }
            match RegexBuilder::new(pattern)
                .size_limit(MAX_PATTERN_REGEX_SIZE)
                .build()
            {
                Ok(re) => {
                    if re.is_match(param_name) {
                        matched_local = true;
                        let c = schema_types_constraint(
                            pat_schema,
                            root,
                            depth,
                            ref_depth,
                            budget,
                            &mut Vec::new(),
                        )?;
                        res.unconditional =
                            res.unconditional.intersect(PropLookup::from_constraint(c));
                    }
                }
                Err(_) => {
                    pattern_uncompiled = true;
                }
            }
        }
    }

    if let Some(const_obj) = obj.get("const").and_then(Value::as_object)
        && let Some(val) = const_obj.get(param_name)
    {
        res.unconditional = res
            .unconditional
            .intersect(PropLookup::Types(SchemaTypes::of_value(val)));
    }
    if let Some(enum_vals) = obj.get("enum").and_then(Value::as_array) {
        let mut mask = 0u8;
        let mut found = false;
        for item in enum_vals {
            budget.spend(1)?;
            if let Some(val) = item.as_object().and_then(|o| o.get(param_name)) {
                mask |= SchemaTypes::of_value(val);
                found = true;
            }
        }
        if found {
            res.unconditional = res.unconditional.intersect(PropLookup::Types(mask));
        }
    }

    if let Some(reference) = obj.get("$ref").and_then(Value::as_str) {
        if ref_depth >= MAX_SCHEMA_REF_DEPTH {
            res.unconditional = res.unconditional.intersect(PropLookup::Unconstrained);
        } else if let Some(target) = resolve_local_ref(reference, root) {
            let sub = object_param_lookup(
                target,
                param_name,
                root,
                depth,
                ref_depth + 1,
                budget,
                active,
            )?;
            res = res.combine_conjunctive(sub);
        }
    }

    if let Some(branches) = obj.get("allOf").and_then(Value::as_array) {
        for branch in branches {
            let sub =
                object_param_lookup(branch, param_name, root, depth, ref_depth, budget, active)?;
            res = res.combine_conjunctive(sub);
        }
    }

    for keyword in ["anyOf", "oneOf"] {
        if let Some(branches) = obj.get(keyword).and_then(Value::as_array)
            && !branches.is_empty()
        {
            let mut union = BranchUnion::default();
            for branch in branches {
                let sub = object_param_lookup(
                    branch, param_name, root, depth, ref_depth, budget, active,
                )?;
                union.push(sub.effective());
            }
            res.unconditional = res.unconditional.intersect(union.finish());
        }
    }

    if let Some(if_schema) = obj.get("if") {
        match if_schema {
            Value::Bool(true) => {
                if let Some(then_s) = obj.get("then") {
                    let sub = object_param_lookup(
                        then_s, param_name, root, depth, ref_depth, budget, active,
                    )?;
                    res = res.combine_conjunctive(sub);
                }
            }
            Value::Bool(false) => {
                if let Some(else_s) = obj.get("else") {
                    let sub = object_param_lookup(
                        else_s, param_name, root, depth, ref_depth, budget, active,
                    )?;
                    res = res.combine_conjunctive(sub);
                }
            }
            _ => {
                let then_eff = match obj.get("then") {
                    Some(then_s) => Some(
                        object_param_lookup(
                            then_s, param_name, root, depth, ref_depth, budget, active,
                        )?
                        .effective(),
                    ),
                    None => None,
                };
                let else_eff = match obj.get("else") {
                    Some(else_s) => Some(
                        object_param_lookup(
                            else_s, param_name, root, depth, ref_depth, budget, active,
                        )?
                        .effective(),
                    ),
                    None => None,
                };
                match (then_eff, else_eff) {
                    (Some(t), Some(e)) if t != PropLookup::Absent && e != PropLookup::Absent => {
                        let mut union = BranchUnion::default();
                        union.push(t);
                        union.push(e);
                        res.unconditional = res.unconditional.intersect(union.finish());
                    }
                    (Some(t), Some(e)) => {
                        for b in [t, e] {
                            if b != PropLookup::Types(0) {
                                res.conditional = res.conditional.union(b);
                            }
                        }
                    }
                    (Some(b), None) | (None, Some(b)) => {
                        if b != PropLookup::Types(0) {
                            res.conditional = res.conditional.union(b);
                        }
                    }
                    (None, None) => {}
                }
            }
        }
    }

    if let Some(deps) = obj.get("dependentSchemas").and_then(Value::as_object) {
        for dep_schema in deps.values() {
            let sub = object_param_lookup(
                dep_schema, param_name, root, depth, ref_depth, budget, active,
            )?;
            let eff = sub.effective();
            if eff != PropLookup::Types(0) {
                res.conditional = res.conditional.union(eff);
            }
        }
    }

    // Per JSON Schema 2020-12 §10.3.2.3, `additionalProperties` applies to keys
    // not matched by adjacent `properties` or `patternProperties`, regardless of
    // sibling `$ref`/`allOf`. `unevaluatedProperties` (§11.3) only applies when
    // no adjacent `properties`, `patternProperties`, `additionalProperties`, or
    // applicator evaluated the key.
    if !matched_local && !pattern_uncompiled {
        if let Some(additional) = obj.get("additionalProperties") {
            if additional.is_object() {
                let c = schema_types_constraint(
                    additional,
                    root,
                    depth,
                    ref_depth,
                    budget,
                    &mut Vec::new(),
                )?;
                res.unconditional = res.unconditional.intersect(PropLookup::from_constraint(c));
            }
        } else if res.effective() == PropLookup::Absent
            && let Some(unevaluated) = obj.get("unevaluatedProperties").filter(|v| v.is_object())
        {
            let c = schema_types_constraint(
                unevaluated,
                root,
                depth,
                ref_depth,
                budget,
                &mut Vec::new(),
            )?;
            res.unconditional = PropLookup::from_constraint(c);
        }
    }

    Ok(res)
}

/// The types a root tool parameter schema admits for `param_name`.
///
/// Falls back to direct `root["properties"][param_name]` if a large sibling
/// combinator exhausts the traversal budget. Returns `None` when `param_name`
/// is unconstrained, not declared, or has contradictory constraints.
pub(crate) fn param_types_for_root(root: &Value, param_name: &str) -> Option<SchemaTypes> {
    let mut budget = LookupBudget::new();
    let mut active = Vec::new();
    match object_param_lookup(root, param_name, root, 0, 0, &mut budget, &mut active) {
        Ok(res) => res.effective().into_schema_types(),
        Err(()) => {
            let prop_schema = root.get("properties")?.as_object()?.get(param_name)?;
            let mut fallback_budget = LookupBudget::new();
            let c = schema_types_constraint(
                prop_schema,
                root,
                0,
                0,
                &mut fallback_budget,
                &mut Vec::new(),
            )
            .ok()?;
            PropLookup::from_constraint(c).into_schema_types()
        }
    }
}

/// Returns whether a root tool parameter schema explicitly declares `param_name`
/// (in `properties`, `required`, or object `const`/`enum`, directly or through
/// `$ref`, `allOf`, `anyOf`, `oneOf`, reachable `if`/`then`/`else`, or
/// `dependentSchemas`).
pub(crate) fn schema_declares_property(root: &Value, param_name: &str) -> bool {
    let direct = root
        .get("properties")
        .and_then(Value::as_object)
        .is_some_and(|props| props.contains_key(param_name));
    if direct {
        return true;
    }
    let mut budget = LookupBudget::new();
    let mut active = Vec::new();
    schema_declares_property_walk(root, param_name, root, 0, 0, &mut budget, &mut active)
        .unwrap_or(false)
}

fn schema_declares_property_walk(
    schema: &Value,
    param_name: &str,
    root: &Value,
    depth: usize,
    ref_depth: usize,
    budget: &mut LookupBudget,
    active: &mut Vec<*const Value>,
) -> Result<bool, ()> {
    if depth >= MAX_SCHEMA_DEPTH {
        return Ok(false);
    }
    budget.spend(1)?;
    let Some(obj) = schema.as_object() else {
        return Ok(false);
    };
    let ptr = schema as *const Value;
    if active.contains(&ptr) {
        return Ok(false);
    }
    active.push(ptr);
    let result =
        schema_declares_property_obj(obj, param_name, root, depth + 1, ref_depth, budget, active);
    active.pop();
    result
}

fn schema_declares_property_obj(
    obj: &serde_json::Map<String, Value>,
    param_name: &str,
    root: &Value,
    depth: usize,
    ref_depth: usize,
    budget: &mut LookupBudget,
    active: &mut Vec<*const Value>,
) -> Result<bool, ()> {
    if obj
        .get("properties")
        .and_then(Value::as_object)
        .is_some_and(|props| props.contains_key(param_name))
        || obj
            .get("const")
            .and_then(Value::as_object)
            .is_some_and(|c| c.contains_key(param_name))
    {
        return Ok(true);
    }
    if let Some(req) = obj.get("required").and_then(Value::as_array) {
        for v in req {
            budget.spend(1)?;
            if v.as_str() == Some(param_name) {
                return Ok(true);
            }
        }
    }
    if let Some(arr) = obj.get("enum").and_then(Value::as_array) {
        for v in arr {
            budget.spend(1)?;
            if v.as_object().is_some_and(|o| o.contains_key(param_name)) {
                return Ok(true);
            }
        }
    }

    if let Some(reference) = obj.get("$ref").and_then(Value::as_str)
        && ref_depth < MAX_SCHEMA_REF_DEPTH
        && let Some(target) = resolve_local_ref(reference, root)
        && schema_declares_property_walk(
            target,
            param_name,
            root,
            depth,
            ref_depth + 1,
            budget,
            active,
        )?
    {
        return Ok(true);
    }

    for keyword in ["allOf", "anyOf", "oneOf"] {
        if let Some(branches) = obj.get(keyword).and_then(Value::as_array) {
            for branch in branches {
                if schema_declares_property_walk(
                    branch, param_name, root, depth, ref_depth, budget, active,
                )? {
                    return Ok(true);
                }
            }
        }
    }

    if let Some(if_schema) = obj.get("if") {
        let keywords: &[&str] = match if_schema {
            Value::Bool(true) => &["then"],
            Value::Bool(false) => &["else"],
            _ => &["then", "else"],
        };
        for keyword in keywords {
            if let Some(branch) = obj.get(*keyword)
                && schema_declares_property_walk(
                    branch, param_name, root, depth, ref_depth, budget, active,
                )?
            {
                return Ok(true);
            }
        }
    }

    if let Some(deps) = obj.get("dependentSchemas").and_then(Value::as_object) {
        for dep_schema in deps.values() {
            if schema_declares_property_walk(
                dep_schema, param_name, root, depth, ref_depth, budget, active,
            )? {
                return Ok(true);
            }
        }
    }

    Ok(false)
}

/// Returns whether a root tool parameter schema explicitly declares at least one
/// property name anywhere across `$ref`, `allOf`, `anyOf`, `oneOf`, reachable
/// `if`/`then`/`else`, or `dependentSchemas`.
pub(crate) fn schema_has_declared_properties(root: &Value) -> bool {
    let direct = root
        .get("properties")
        .and_then(Value::as_object)
        .is_some_and(|props| !props.is_empty());
    if direct {
        return true;
    }
    let mut budget = LookupBudget::new();
    let mut active = Vec::new();
    schema_has_declared_properties_walk(root, root, 0, 0, &mut budget, &mut active).unwrap_or(false)
}

fn schema_has_declared_properties_walk(
    schema: &Value,
    root: &Value,
    depth: usize,
    ref_depth: usize,
    budget: &mut LookupBudget,
    active: &mut Vec<*const Value>,
) -> Result<bool, ()> {
    if depth >= MAX_SCHEMA_DEPTH {
        return Ok(false);
    }
    budget.spend(1)?;
    let Some(obj) = schema.as_object() else {
        return Ok(false);
    };
    let ptr = schema as *const Value;
    if active.contains(&ptr) {
        return Ok(false);
    }
    active.push(ptr);
    let result =
        schema_has_declared_properties_obj(obj, root, depth + 1, ref_depth, budget, active);
    active.pop();
    result
}

fn schema_has_declared_properties_obj(
    obj: &serde_json::Map<String, Value>,
    root: &Value,
    depth: usize,
    ref_depth: usize,
    budget: &mut LookupBudget,
    active: &mut Vec<*const Value>,
) -> Result<bool, ()> {
    if obj
        .get("properties")
        .and_then(Value::as_object)
        .is_some_and(|props| !props.is_empty())
        || obj
            .get("const")
            .and_then(Value::as_object)
            .is_some_and(|c| !c.is_empty())
    {
        return Ok(true);
    }
    if let Some(req) = obj.get("required").and_then(Value::as_array) {
        for v in req {
            budget.spend(1)?;
            if v.as_str().is_some() {
                return Ok(true);
            }
        }
    }
    if let Some(arr) = obj.get("enum").and_then(Value::as_array) {
        for v in arr {
            budget.spend(1)?;
            if v.as_object().is_some_and(|o| !o.is_empty()) {
                return Ok(true);
            }
        }
    }

    if let Some(reference) = obj.get("$ref").and_then(Value::as_str)
        && ref_depth < MAX_SCHEMA_REF_DEPTH
        && let Some(target) = resolve_local_ref(reference, root)
        && schema_has_declared_properties_walk(target, root, depth, ref_depth + 1, budget, active)?
    {
        return Ok(true);
    }

    for keyword in ["allOf", "anyOf", "oneOf"] {
        if let Some(branches) = obj.get(keyword).and_then(Value::as_array) {
            for branch in branches {
                if schema_has_declared_properties_walk(
                    branch, root, depth, ref_depth, budget, active,
                )? {
                    return Ok(true);
                }
            }
        }
    }

    if let Some(if_schema) = obj.get("if") {
        let keywords: &[&str] = match if_schema {
            Value::Bool(true) => &["then"],
            Value::Bool(false) => &["else"],
            _ => &["then", "else"],
        };
        for keyword in keywords {
            if let Some(branch) = obj.get(*keyword)
                && schema_has_declared_properties_walk(
                    branch, root, depth, ref_depth, budget, active,
                )?
            {
                return Ok(true);
            }
        }
    }

    if let Some(deps) = obj.get("dependentSchemas").and_then(Value::as_object) {
        for dep_schema in deps.values() {
            if schema_has_declared_properties_walk(
                dep_schema, root, depth, ref_depth, budget, active,
            )? {
                return Ok(true);
            }
        }
    }

    Ok(false)
}

/// Returns whether a JSON object looks like a JSON Schema object rather than a
/// legacy flat `{ param_name: { type: ... } }` map.
///
/// Inspects keyword value shapes so a flat map containing a parameter named
/// `"type"` (e.g. `{"type": {"type": "string"}, "count": {"type": "integer"}}`)
/// or `"properties"` (`{"properties": {"type": "object"}}`) is still recognized
/// as a flat parameter map.
pub(crate) fn looks_like_json_schema(obj: &serde_json::Map<String, Value>) -> bool {
    let is_schema_map = |val: &Value| {
        val.as_object()
            .is_some_and(|m| m.values().all(|v| v.is_object() || v.is_boolean()))
    };

    if obj.get("$schema").is_some_and(Value::is_string)
        || obj.get("$id").is_some_and(Value::is_string)
        || obj.get("$ref").is_some_and(Value::is_string)
    {
        return true;
    }
    if let Some(ty) = obj.get("type")
        && (ty.is_string()
            || ty
                .as_array()
                .is_some_and(|a| !a.is_empty() && a.iter().all(Value::is_string)))
    {
        return true;
    }
    if obj
        .get("required")
        .and_then(Value::as_array)
        .is_some_and(|a| a.iter().all(Value::is_string))
    {
        return true;
    }
    for key in ["allOf", "anyOf", "oneOf", "enum"] {
        if obj.get(key).is_some_and(Value::is_array) {
            return true;
        }
    }
    for key in [
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        "dependentSchemas",
    ] {
        if obj.get(key).is_some_and(is_schema_map) {
            return true;
        }
    }
    for key in ["additionalProperties", "unevaluatedProperties"] {
        if obj
            .get(key)
            .is_some_and(|v| v.is_boolean() || v.is_object())
        {
            return true;
        }
    }
    if obj
        .get("dependentRequired")
        .and_then(Value::as_object)
        .is_some_and(|m| m.values().all(Value::is_array))
    {
        return true;
    }
    if obj
        .get("if")
        .is_some_and(|v| v.is_boolean() || v.is_object())
        && (obj.contains_key("then") || obj.contains_key("else"))
    {
        return true;
    }
    false
}
