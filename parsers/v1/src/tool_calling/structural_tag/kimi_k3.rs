// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kimi K3 XTML structural-tag generation.
//!
//! K3 does not emit the generic JSON shape used by legacy forced-tool guided
//! decoding. Tool calls live in a native XTML `tools` channel with one or more
//! nested `call` and typed `argument` elements. This builder mirrors that wire
//! format so named and required tool choices can be constrained without
//! changing what the K3 parser expects.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use serde_json::{Map, Value};

use super::builder::{ToolCallFormatBuildContext, resolve_tools_to_include};
use super::format::{
    AnyTextFormat, ConstStringFormat, Format, JsonSchemaFormat, JsonSchemaStyle, OptionalFormat,
    OrFormat, PlusFormat, RegexFormat, SequenceFormat, StarFormat, StructuralTag, TagFormat,
    TagsWithSeparatorFormat,
};
use crate::tool_calling::ToolDefinition;

const OPEN: &str = "<|open|>";
const CLOSE: &str = "<|close|>";
const SEP: &str = "<|sep|>";
const RESPONSE_OPEN: &str = "<|open|>response<|sep|>";
const RESPONSE_CLOSE: &str = "<|close|>response<|sep|>";
const TOOLS_OPEN: &str = "<|open|>tools<|sep|>";
const TOOLS_CLOSE: &str = "<|close|>tools<|sep|>";
const CALL_CLOSE: &str = "<|close|>call<|sep|>";
const ARGUMENT_CLOSE: &str = "<|close|>argument<|sep|>";
const MESSAGE_CLOSE: &str = "<|close|>message<|sep|>";
const END_OF_MSG: &str = "<|end_of_msg|>";

const STRING_ATOM: &str = r"(?:[^<]|<[^|])";
const MAX_UNION_BRANCHES: usize = 16;
const MAX_PERMUTED_REQUIRED_KEYS: usize = 3;

fn escape_attr(value: &str) -> String {
    value.replace('&', "&amp;").replace('"', "&quot;")
}

fn optional(content: Format) -> Format {
    Format::Optional(OptionalFormat {
        content: Box::new(content),
    })
}

fn star(content: Format) -> Format {
    Format::Star(StarFormat {
        content: Box::new(content),
    })
}

fn plus(content: Format) -> Format {
    Format::Plus(PlusFormat {
        content: Box::new(content),
    })
}

fn one_of(elements: Vec<Format>) -> Format {
    if elements.len() == 1 {
        elements.into_iter().next().expect("one element")
    } else {
        Format::Or(OrFormat { elements })
    }
}

fn json_type_to_xtml(json_type: &str) -> Option<&'static str> {
    match json_type {
        "string" => Some("string"),
        "integer" | "number" => Some("number"),
        "boolean" => Some("boolean"),
        "null" => Some("null"),
        "object" => Some("object"),
        "array" => Some("array"),
        _ => None,
    }
}

fn value_to_xtml_type(value: &Value) -> &'static str {
    match value {
        Value::String(_) => "string",
        Value::Number(_) => "number",
        Value::Bool(_) => "boolean",
        Value::Null => "null",
        Value::Object(_) => "object",
        Value::Array(_) => "array",
    }
}

fn xtml_type_to_json_type(xtml_type: &str) -> &'static str {
    match xtml_type {
        "string" => "string",
        "number" => "number",
        "boolean" => "boolean",
        "null" => "null",
        "object" => "object",
        "array" => "array",
        _ => "string",
    }
}

fn decode_json_pointer_segment(segment: &str) -> String {
    segment.replace("~1", "/").replace("~0", "~")
}

fn resolve_local_ref<'a>(ref_str: &str, root_defs: &'a Map<String, Value>) -> Option<&'a Value> {
    let pointer = ref_str.strip_prefix("#/")?;
    let mut segments = pointer.split('/').map(decode_json_pointer_segment);
    let root_key = segments.next()?;
    let mut current = root_defs.get(&root_key)?;
    for segment in segments {
        current = current.as_object()?.get(&segment)?;
    }
    Some(current)
}

fn merge_ref_with_siblings(
    target: &Map<String, Value>,
    siblings: &Map<String, Value>,
) -> Map<String, Value> {
    let mut merged = target.clone();
    for (k, v) in siblings {
        if k != "$ref" {
            merged.insert(k.clone(), v.clone());
        }
    }
    merged
}

fn bounded_string_regex(schema: &Map<String, Value>) -> Option<String> {
    let max_len = schema.get("maxLength")?.as_u64()?;
    if max_len > 4096 {
        return None;
    }
    let min_len = schema
        .get("minLength")
        .and_then(Value::as_u64)
        .filter(|min| *min <= max_len)
        .unwrap_or(0);
    Some(format!("{STRING_ATOM}{{{min_len},{max_len}}}"))
}

fn extract_string_enum_values(schema: &Map<String, Value>) -> Option<Vec<String>> {
    let values = schema
        .get("enum")
        .and_then(Value::as_array)
        .cloned()
        .or_else(|| {
            schema
                .get("const")
                .and_then(Value::as_str)
                .map(|value| vec![Value::String(value.to_string())])
        })?;
    if values.is_empty() || values.len() > 256 {
        return None;
    }
    let mut out = Vec::with_capacity(values.len());
    for value in values {
        let s = value.as_str()?;
        if s.contains("<|") {
            return None;
        }
        out.push(s.to_string());
    }
    Some(out)
}

fn null_branch_schema() -> Map<String, Value> {
    let mut map = Map::new();
    map.insert("type".to_string(), Value::String("null".to_string()));
    map
}

/// Resolve a property's JSON Schema into concrete `(xtml_type, branch_schema)` pairs.
///
/// Returns `None` when the schema is genuinely untyped/unconstrained (e.g. `{}`
/// or an unresolved `$ref`), in which case the caller falls back to a
/// key-scoped permissive tag rather than a tool-wide wildcard.
fn collect_typed_branches(
    schema: &Value,
    root_defs: &Map<String, Value>,
    visited_refs: &mut HashSet<String>,
) -> Option<Vec<(&'static str, Map<String, Value>)>> {
    let schema_object = schema.as_object()?;

    if let Some(ref_str) = schema_object.get("$ref").and_then(Value::as_str) {
        if !visited_refs.insert(ref_str.to_string()) {
            return None;
        }
        let result = resolve_local_ref(ref_str, root_defs)
            .and_then(Value::as_object)
            .and_then(|target| {
                let merged = Value::Object(merge_ref_with_siblings(target, schema_object));
                collect_typed_branches(&merged, root_defs, visited_refs)
            });
        visited_refs.remove(ref_str);
        return result;
    }

    let nullable = schema_object
        .get("nullable")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    if let Some(type_value) = schema_object.get("type") {
        let mut branches = Vec::new();
        match type_value {
            Value::String(json_type) => {
                let xtml_type = json_type_to_xtml(json_type)?;
                let mut branch = schema_object.clone();
                branch.remove("nullable");
                branches.push((xtml_type, branch));
            }
            Value::Array(type_list) if !type_list.is_empty() => {
                for item in type_list {
                    let json_type = item.as_str()?;
                    let xtml_type = json_type_to_xtml(json_type)?;
                    let mut branch = schema_object.clone();
                    branch.insert("type".to_string(), Value::String(json_type.to_string()));
                    branch.remove("nullable");
                    branches.push((xtml_type, branch));
                }
            }
            _ => return None,
        }
        if nullable && !branches.iter().any(|(t, _)| *t == "null") {
            branches.push(("null", null_branch_schema()));
        }
        return Some(branches);
    }

    for union_key in ["anyOf", "oneOf"] {
        if let Some(options) = schema_object.get(union_key).and_then(Value::as_array) {
            if options.is_empty() {
                return None;
            }
            let mut branches = Vec::new();
            for option in options {
                let sub = collect_typed_branches(option, root_defs, visited_refs)?;
                branches.extend(sub);
                if branches.len() > MAX_UNION_BRANCHES {
                    return None;
                }
            }
            if nullable && !branches.iter().any(|(t, _)| *t == "null") {
                branches.push(("null", null_branch_schema()));
            }
            return Some(branches);
        }
    }

    if let Some(all_of) = schema_object.get("allOf").and_then(Value::as_array) {
        if all_of.is_empty() {
            return None;
        }
        if all_of.len() == 1 {
            if let Some(single) = all_of[0].as_object() {
                let mut merged = schema_object.clone();
                merged.remove("allOf");
                let combined = merge_ref_with_siblings(single, &merged);
                return collect_typed_branches(&Value::Object(combined), root_defs, visited_refs);
            }
            return None;
        }
        let mut typed_sub: Vec<(&'static str, Map<String, Value>)> = Vec::new();
        for member in all_of {
            if let Some(sub) = collect_typed_branches(member, root_defs, visited_refs) {
                typed_sub.extend(sub);
            }
        }
        let unique_types: BTreeSet<&'static str> = typed_sub.iter().map(|(t, _)| *t).collect();
        if unique_types.len() == 1 {
            let xtml_type = *unique_types.iter().next().expect("unique type");
            let mut branch = if xtml_type == "string" {
                // Merge string constraints (enum/const/minLength/maxLength) onto one map.
                let mut merged = schema_object.clone();
                merged.remove("allOf");
                merged.remove("nullable");
                for (_, sub_map) in typed_sub {
                    for (k, v) in sub_map {
                        merged.entry(k).or_insert(v);
                    }
                }
                merged
            } else {
                let mut full = schema_object.clone();
                full.remove("nullable");
                full
            };
            branch
                .entry("type".to_string())
                .or_insert_with(|| Value::String(xtml_type_to_json_type(xtml_type).to_string()));
            let mut branches = vec![(xtml_type, branch)];
            if nullable && xtml_type != "null" {
                branches.push(("null", null_branch_schema()));
            }
            return Some(branches);
        }
        return None;
    }

    if let Some(enum_values) = schema_object.get("enum").and_then(Value::as_array) {
        if enum_values.is_empty() {
            return None;
        }
        let mut grouped: BTreeMap<&'static str, Vec<Value>> = BTreeMap::new();
        for value in enum_values {
            grouped
                .entry(value_to_xtml_type(value))
                .or_default()
                .push(value.clone());
        }
        let mut branches: Vec<(&'static str, Map<String, Value>)> = grouped
            .into_iter()
            .map(|(xtml_type, values)| {
                let mut branch = Map::new();
                branch.insert(
                    "type".to_string(),
                    Value::String(xtml_type_to_json_type(xtml_type).to_string()),
                );
                branch.insert("enum".to_string(), Value::Array(values));
                (xtml_type, branch)
            })
            .collect();
        if nullable && !branches.iter().any(|(t, _)| *t == "null") {
            branches.push(("null", null_branch_schema()));
        }
        return Some(branches);
    }

    if let Some(const_value) = schema_object.get("const") {
        let xtml_type = value_to_xtml_type(const_value);
        let mut branch = Map::new();
        branch.insert(
            "type".to_string(),
            Value::String(xtml_type_to_json_type(xtml_type).to_string()),
        );
        branch.insert("const".to_string(), const_value.clone());
        let mut branches = vec![(xtml_type, branch)];
        if nullable && xtml_type != "null" {
            branches.push(("null", null_branch_schema()));
        }
        return Some(branches);
    }

    if schema_object.contains_key("properties")
        || schema_object.contains_key("additionalProperties")
        || schema_object.contains_key("required")
    {
        let mut branch = schema_object.clone();
        branch.insert("type".to_string(), Value::String("object".to_string()));
        branch.remove("nullable");
        let mut branches = vec![("object", branch)];
        if nullable {
            branches.push(("null", null_branch_schema()));
        }
        return Some(branches);
    }

    if schema_object.contains_key("items") || schema_object.contains_key("prefixItems") {
        let mut branch = schema_object.clone();
        branch.insert("type".to_string(), Value::String("array".to_string()));
        branch.remove("nullable");
        let mut branches = vec![("array", branch)];
        if nullable {
            branches.push(("null", null_branch_schema()));
        }
        return Some(branches);
    }

    None
}

fn build_tag_for_xtml_group(
    key: &str,
    xtml_type: &str,
    schemas: Vec<Map<String, Value>>,
    root_defs: &Map<String, Value>,
) -> TagFormat {
    let begin = format!(
        "{OPEN}argument key=\"{}\" type=\"{xtml_type}\"{SEP}",
        escape_attr(key)
    );

    let content = match xtml_type {
        "null" => Format::ConstString(ConstStringFormat {
            value: "null".to_string(),
        }),
        "string" => {
            let mut all_enums = Vec::new();
            let mut enum_ok = true;
            for schema in &schemas {
                match extract_string_enum_values(schema) {
                    Some(values) => {
                        for value in values {
                            if !all_enums.contains(&value) {
                                all_enums.push(value);
                            }
                        }
                    }
                    None => {
                        enum_ok = false;
                        break;
                    }
                }
            }
            if enum_ok && !all_enums.is_empty() && all_enums.len() <= 256 {
                one_of(
                    all_enums
                        .into_iter()
                        .map(|value| Format::ConstString(ConstStringFormat { value }))
                        .collect(),
                )
            } else if schemas.len() == 1
                && let Some(pattern) = bounded_string_regex(&schemas[0])
            {
                Format::Regex(RegexFormat { pattern })
            } else {
                Format::AnyText(AnyTextFormat {
                    excludes: vec![CLOSE.to_string()],
                })
            }
        }
        _ => {
            let mut embedded = if schemas.len() == 1 {
                schemas.into_iter().next().expect("one schema")
            } else {
                let mut union_map = Map::new();
                union_map.insert(
                    "anyOf".to_string(),
                    Value::Array(schemas.into_iter().map(Value::Object).collect()),
                );
                union_map
            };
            for (def_key, def_value) in root_defs {
                embedded
                    .entry(def_key.clone())
                    .or_insert_with(|| def_value.clone());
            }
            Format::JsonSchema(JsonSchemaFormat {
                json_schema: Value::Object(embedded),
                style: JsonSchemaStyle::Json,
                max_whitespace_cnt: Some(1),
            })
        }
    };

    TagFormat {
        begin,
        content: Box::new(content),
        end: ARGUMENT_CLOSE.to_string(),
    }
}

fn argument_format_for_property(
    key: &str,
    schema: &Value,
    root_defs: &Map<String, Value>,
) -> Format {
    let mut visited = HashSet::new();
    let Some(branches) = collect_typed_branches(schema, root_defs, &mut visited) else {
        return Format::Tag(permissive_argument_tag_for_key(key));
    };

    let mut grouped: BTreeMap<&'static str, Vec<Map<String, Value>>> = BTreeMap::new();
    for (xtml_type, branch_schema) in branches {
        grouped.entry(xtml_type).or_default().push(branch_schema);
    }

    let tags: Vec<Format> = grouped
        .into_iter()
        .map(|(xtml_type, schemas)| {
            Format::Tag(build_tag_for_xtml_group(key, xtml_type, schemas, root_defs))
        })
        .collect();
    if tags.is_empty() {
        Format::Tag(permissive_argument_tag_for_key(key))
    } else {
        one_of(tags)
    }
}

fn permissive_argument_tag_for_key(key: &str) -> TagFormat {
    TagFormat {
        begin: format!("{OPEN}argument key=\"{}\" type=\"", escape_attr(key)),
        content: Box::new(Format::Sequence(SequenceFormat {
            elements: vec![
                Format::Regex(RegexFormat {
                    pattern: format!(
                        r#"(?:string|number|boolean|null|object|array)"{}"#,
                        SEP.replace('|', r"\|")
                    ),
                }),
                Format::AnyText(AnyTextFormat {
                    excludes: vec![CLOSE.to_string()],
                }),
            ],
        })),
        end: ARGUMENT_CLOSE.to_string(),
    }
}

fn permissive_argument_tag() -> TagFormat {
    TagFormat {
        begin: format!("{OPEN}argument "),
        content: Box::new(Format::Sequence(SequenceFormat {
            elements: vec![
                Format::Regex(RegexFormat {
                    pattern: format!(r"[^<]*{}", SEP.replace('|', r"\|")),
                }),
                Format::AnyText(AnyTextFormat {
                    excludes: vec![CLOSE.to_string()],
                }),
            ],
        })),
        end: ARGUMENT_CLOSE.to_string(),
    }
}

fn permutations_indices(n: usize) -> Vec<Vec<usize>> {
    match n {
        0 => vec![vec![]],
        1 => vec![vec![0]],
        2 => vec![vec![0, 1], vec![1, 0]],
        3 => vec![
            vec![0, 1, 2],
            vec![0, 2, 1],
            vec![1, 0, 2],
            vec![1, 2, 0],
            vec![2, 0, 1],
            vec![2, 1, 0],
        ],
        _ => vec![(0..n).collect()],
    }
}

fn build_required_sequence(
    ordered_required: &[&Format],
    optional_filler: Option<&Format>,
    trailing_any: &Format,
) -> Format {
    let mut elements = Vec::new();
    for req in ordered_required {
        if let Some(opt) = optional_filler {
            elements.push(opt.clone());
        }
        elements.push((*req).clone());
    }
    elements.push(trailing_any.clone());
    Format::Sequence(SequenceFormat { elements })
}

fn merge_root_defs(
    parameters: &Map<String, Value>,
    inherited: &Map<String, Value>,
) -> Map<String, Value> {
    let mut defs = inherited.clone();
    for key in ["$defs", "definitions"] {
        if let Some(table) = parameters.get(key).and_then(Value::as_object) {
            let entry = defs
                .entry(key.to_string())
                .or_insert_with(|| Value::Object(Map::new()));
            if let Some(existing) = entry.as_object_mut() {
                for (k, v) in table {
                    existing.insert(k.clone(), v.clone());
                }
            }
        }
    }
    defs
}

fn merge_object_ref_with_siblings(
    target: &Map<String, Value>,
    siblings: &Map<String, Value>,
) -> Map<String, Value> {
    let mut merged = target.clone();
    for (k, v) in siblings {
        if k == "$ref" {
            continue;
        }
        match (k.as_str(), merged.get_mut(k), v) {
            ("required", Some(Value::Array(base_req)), Value::Array(sib_req)) => {
                for item in sib_req {
                    if !base_req.contains(item) {
                        base_req.push(item.clone());
                    }
                }
            }
            ("properties", Some(Value::Object(base_props)), Value::Object(sib_props)) => {
                for (pk, pv) in sib_props {
                    base_props.insert(pk.clone(), pv.clone());
                }
            }
            _ => {
                merged.insert(k.clone(), v.clone());
            }
        }
    }
    merged
}

fn arguments_block(parameters: Option<&Value>) -> Format {
    let Some(parameters) = parameters.and_then(Value::as_object) else {
        return star(Format::Tag(permissive_argument_tag()));
    };
    let empty_defs = Map::new();
    let mut visited_refs = HashSet::new();
    arguments_block_with_defs(parameters, &empty_defs, &mut visited_refs)
}

fn arguments_block_with_defs(
    parameters: &Map<String, Value>,
    inherited_defs: &Map<String, Value>,
    visited_refs: &mut HashSet<String>,
) -> Format {
    let root_defs = merge_root_defs(parameters, inherited_defs);

    if let Some(ref_str) = parameters.get("$ref").and_then(Value::as_str) {
        if !visited_refs.insert(ref_str.to_string()) {
            return star(Format::Tag(permissive_argument_tag()));
        }
        let format = resolve_local_ref(ref_str, &root_defs)
            .and_then(Value::as_object)
            .map(|target| {
                let merged = merge_object_ref_with_siblings(target, parameters);
                arguments_block_with_defs(&merged, &root_defs, visited_refs)
            })
            .unwrap_or_else(|| star(Format::Tag(permissive_argument_tag())));
        visited_refs.remove(ref_str);
        return format;
    }

    // Top-level union (`anyOf` / `oneOf`) of object schemas without top-level
    // `properties` (for example, schemas lowered from `dependentRequired`,
    // `if`/`then`/`else`, or `properties` + `anyOf`/`oneOf`).
    if parameters.get("properties").is_none() {
        for union_key in ["anyOf", "oneOf"] {
            if let Some(options) = parameters.get(union_key).and_then(Value::as_array) {
                let non_false: Vec<&Value> = options
                    .iter()
                    .filter(|opt| *opt != &Value::Bool(false))
                    .collect();
                if !non_false.is_empty()
                    && non_false.len() <= MAX_UNION_BRANCHES
                    && non_false.iter().all(|opt| opt.is_object())
                {
                    let branch_formats: Vec<Format> = non_false
                        .into_iter()
                        .map(|opt| {
                            arguments_block_with_defs(
                                opt.as_object().expect("checked object"),
                                &root_defs,
                                visited_refs,
                            )
                        })
                        .collect();
                    return one_of(branch_formats);
                }
            }
        }
    }

    let properties = parameters.get("properties").and_then(Value::as_object);
    let required_set: BTreeSet<String> = parameters
        .get("required")
        .and_then(Value::as_array)
        .map(|required| {
            required
                .iter()
                .filter_map(Value::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default();

    let closed_object = parameters.get("additionalProperties") == Some(&Value::Bool(false));
    let has_properties = properties.is_some_and(|p| !p.is_empty());

    if !has_properties && required_set.is_empty() {
        if closed_object {
            return Format::ConstString(ConstStringFormat {
                value: String::new(),
            });
        }
        return star(Format::Tag(permissive_argument_tag()));
    }

    let mut required_formats = Vec::new();
    let mut optional_formats = Vec::new();
    let mut all_formats = Vec::new();

    if let Some(properties) = properties {
        let mut prop_keys: Vec<&String> = properties.keys().collect();
        prop_keys.sort();

        for key in prop_keys {
            let schema = &properties[key];
            let fmt = argument_format_for_property(key, schema, &root_defs);
            all_formats.push(fmt.clone());
            if required_set.contains(key) {
                required_formats.push(fmt);
            } else {
                optional_formats.push(fmt);
            }
        }
    }

    // Required keys missing from `properties` still need to be emitted.
    for key in &required_set {
        if properties.is_none_or(|p| !p.contains_key(key)) {
            let fmt = Format::Tag(permissive_argument_tag_for_key(key));
            all_formats.push(fmt.clone());
            required_formats.push(fmt);
        }
    }

    // When `properties` is absent/empty on an open object with `required` keys,
    // allow additional arbitrary keys alongside the required ones instead of
    // rejecting valid extra fields.
    if !has_properties && !closed_object && !required_formats.is_empty() {
        let wild = Format::Tag(permissive_argument_tag());
        optional_formats.push(wild.clone());
        all_formats.push(wild);
    }

    if required_formats.is_empty() {
        return star(one_of(all_formats));
    }

    if required_formats.len() == 1 && optional_formats.is_empty() {
        return plus(required_formats.into_iter().next().expect("one required"));
    }

    let optional_filler = (!optional_formats.is_empty()).then(|| star(one_of(optional_formats)));
    let trailing_any = star(one_of(all_formats));

    if required_formats.len() <= MAX_PERMUTED_REQUIRED_KEYS {
        let branches: Vec<Format> = permutations_indices(required_formats.len())
            .into_iter()
            .map(|perm| {
                let ordered: Vec<&Format> =
                    perm.iter().map(|&idx| &required_formats[idx]).collect();
                build_required_sequence(&ordered, optional_filler.as_ref(), &trailing_any)
            })
            .collect();
        one_of(branches)
    } else {
        let ordered: Vec<&Format> = required_formats.iter().collect();
        build_required_sequence(&ordered, optional_filler.as_ref(), &trailing_any)
    }
}

fn call_tag(tool: &ToolDefinition, strict_schema: bool) -> TagFormat {
    // Match vLLM's K3 behavior: use the declared schema unless the caller
    // explicitly sets strict=false. Global strict mode overrides that opt-out.
    let parameters = if super::builder::kimi_uses_declared_tool_schema(tool, strict_schema) {
        tool.parameters.as_ref()
    } else {
        None
    };
    let begin = format!("{OPEN}call tool=\"{}\" index=\"", escape_attr(&tool.name));
    TagFormat {
        begin,
        content: Box::new(Format::Sequence(SequenceFormat {
            elements: vec![
                Format::Regex(RegexFormat {
                    pattern: "[1-9][0-9]*".to_string(),
                }),
                Format::ConstString(ConstStringFormat {
                    value: format!("\"{SEP}"),
                }),
                arguments_block(parameters),
            ],
        })),
        end: CALL_CLOSE.to_string(),
    }
}

/// Build the format-style xgrammar tag for K3's response + tools channels.
pub(crate) fn build_kimi_k3(
    ctx: &ToolCallFormatBuildContext<'_>,
) -> anyhow::Result<Option<StructuralTag>> {
    let (tools, at_least_one) = resolve_tools_to_include(ctx)?;
    if tools.is_empty() {
        return Ok(None);
    }

    // Moonshot's named-tool contract returns the selected call with no
    // assistant content. Keeping the response channel itself is required by
    // K3's XTML wire format, but leaving its body as `any_text` lets the model
    // put a second, generic `<tool_call>...</tool_call>` representation there
    // before emitting the structurally constrained XTML call. Restrict only
    // named choice; auto/required may legitimately include response text, while
    // excluding K3 control-token heads (matching vLLM's kimi_k3 structural tag)
    // so the model cannot leak nested XTML markup inside the response channel.
    let response_content = if matches!(ctx.tool_choice, crate::tool_calling::ToolChoice::Named(_)) {
        Format::ConstString(ConstStringFormat {
            value: String::new(),
        })
    } else {
        Format::AnyText(AnyTextFormat {
            excludes: vec![OPEN.to_string(), CLOSE.to_string(), END_OF_MSG.to_string()],
        })
    };
    let response = vec![
        optional(Format::ConstString(ConstStringFormat {
            value: RESPONSE_OPEN.to_string(),
        })),
        Format::Tag(TagFormat {
            begin: String::new(),
            content: Box::new(response_content),
            end: RESPONSE_CLOSE.to_string(),
        }),
    ];
    let calls = Format::TagsWithSeparator(TagsWithSeparatorFormat {
        tags: tools
            .into_iter()
            .map(|tool| call_tag(tool, ctx.strict_schema()))
            .collect(),
        separator: String::new(),
        at_least_one: true,
        stop_after_first: ctx.stop_after_first(),
    });
    let tools_channel = Format::Tag(TagFormat {
        begin: TOOLS_OPEN.to_string(),
        content: Box::new(calls),
        end: TOOLS_CLOSE.to_string(),
    });

    let tools_part = if at_least_one {
        tools_channel
    } else {
        optional(tools_channel)
    };
    let mut elements = response;
    elements.push(tools_part);
    elements.push(optional(Format::ConstString(ConstStringFormat {
        value: MESSAGE_CLOSE.to_string(),
    })));

    Ok(Some(StructuralTag {
        format: Format::Sequence(SequenceFormat { elements }),
    }))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::tool_calling::structural_tag::builder::StructuralTagSchemaMode;
    use crate::tool_calling::{ToolChoice, ToolDefinition};

    fn tools() -> Vec<ToolDefinition> {
        vec![
            ToolDefinition {
                name: "get_weather".to_string(),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"}
                    },
                    "required": ["city"]
                })),
                strict: None,
            },
            ToolDefinition {
                name: "run_command".to_string(),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {"command": {"type": "string"}}
                })),
                strict: None,
            },
        ]
    }

    fn context<'a>(
        choice: &'a ToolChoice,
        tools: &'a [ToolDefinition],
    ) -> ToolCallFormatBuildContext<'a> {
        ToolCallFormatBuildContext {
            tool_choice: choice,
            tools,
            parallel_tool_calls: None,
            schema_mode: StructuralTagSchemaMode::Auto,
            starts_in_reasoning: false,
        }
    }

    #[test]
    fn named_choice_requires_only_selected_xtml_call() {
        let tools = tools();
        let choice = ToolChoice::Named("get_weather".to_string());
        let value =
            serde_json::to_value(build_kimi_k3(&context(&choice, &tools)).unwrap().unwrap())
                .unwrap();

        assert_eq!(value["type"], "structural_tag");
        assert_eq!(value["format"]["type"], "sequence");
        let tools_tag = &value["format"]["elements"][2];
        assert_eq!(tools_tag["begin"], TOOLS_OPEN);
        let calls = tools_tag["content"]["tags"].as_array().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(
            calls[0]["begin"]
                .as_str()
                .unwrap()
                .contains("tool=\"get_weather\"")
        );
        assert!(
            !value.to_string().contains("tool=\\\"run_command\\\""),
            "a named choice must exclude every other tool"
        );
    }

    #[test]
    fn named_choice_requires_an_empty_response_body() {
        let tools = tools();
        let choice = ToolChoice::Named("get_weather".to_string());
        let value =
            serde_json::to_value(build_kimi_k3(&context(&choice, &tools)).unwrap().unwrap())
                .unwrap();

        let response_body = &value["format"]["elements"][1]["content"];
        assert_eq!(response_body["type"], "const_string");
        assert_eq!(response_body["value"], "");
    }

    #[test]
    fn non_named_choices_exclude_k3_control_markers_in_response_body() {
        let tools = tools();

        for choice in [ToolChoice::Auto, ToolChoice::Required] {
            let value =
                serde_json::to_value(build_kimi_k3(&context(&choice, &tools)).unwrap().unwrap())
                    .unwrap();
            let response_body = &value["format"]["elements"][1]["content"];

            assert_eq!(
                response_body["type"], "any_text",
                "{choice:?} must retain response text"
            );
            assert_eq!(
                response_body["excludes"],
                json!([OPEN, CLOSE, END_OF_MSG]),
                "{choice:?} must exclude K3 control-token heads inside response text"
            );
        }
    }

    #[test]
    fn named_choice_is_mandatory_and_auto_is_optional() {
        let tools = tools();
        let named = ToolChoice::Named("get_weather".to_string());
        let named_value =
            serde_json::to_value(build_kimi_k3(&context(&named, &tools)).unwrap().unwrap())
                .unwrap();
        assert_eq!(named_value["format"]["elements"][2]["type"], "tag");

        let auto = ToolChoice::Auto;
        let auto_value =
            serde_json::to_value(build_kimi_k3(&context(&auto, &tools)).unwrap().unwrap()).unwrap();
        assert_eq!(auto_value["format"]["elements"][2]["type"], "optional");
    }

    #[test]
    fn named_choice_keeps_declared_argument_schema() {
        let tools = tools();
        let choice = ToolChoice::Named("get_weather".to_string());
        let value =
            serde_json::to_value(build_kimi_k3(&context(&choice, &tools)).unwrap().unwrap())
                .unwrap();
        let call = &value["format"]["elements"][2]["content"]["tags"][0];
        let arguments = &call["content"]["elements"][2];
        assert!(arguments.to_string().contains("key=\\\"city\\\""));
        assert!(arguments.to_string().contains("key=\\\"days\\\""));
    }

    #[test]
    fn explicit_non_strict_tool_uses_vllm_permissive_argument_shape() {
        let tools = vec![ToolDefinition {
            name: "get_weather".to_string(),
            parameters: Some(json!({
                "type": "object",
                "properties": {"city": {"type": "string"}}
            })),
            strict: Some(false),
        }];
        let choice = ToolChoice::Named("get_weather".to_string());
        let value =
            serde_json::to_value(build_kimi_k3(&context(&choice, &tools)).unwrap().unwrap())
                .unwrap();
        let call = &value["format"]["elements"][2]["content"]["tags"][0];
        let arguments = &call["content"]["elements"][2];

        assert_eq!(arguments["type"], "star");
        assert_eq!(arguments["content"]["begin"], "<|open|>argument ");
        assert!(
            !arguments.to_string().contains("key=\\\"city\\\""),
            "vLLM treats strict=false as a permissive argument schema"
        );
    }

    #[test]
    fn parallel_false_stops_after_the_first_k3_call() {
        let tools = tools();
        let choice = ToolChoice::Required;
        let ctx = ToolCallFormatBuildContext {
            tool_choice: &choice,
            tools: &tools,
            parallel_tool_calls: Some(false),
            schema_mode: StructuralTagSchemaMode::Auto,
            starts_in_reasoning: false,
        };
        let value = serde_json::to_value(build_kimi_k3(&ctx).unwrap().unwrap()).unwrap();

        assert_eq!(
            value["format"]["elements"][2]["content"]["stop_after_first"],
            true
        );
    }

    #[test]
    fn required_properties_enforce_required_keys_and_bounded_whitespace() {
        let tools = tools();
        let choice = ToolChoice::Auto;
        let value =
            serde_json::to_value(build_kimi_k3(&context(&choice, &tools)).unwrap().unwrap())
                .unwrap();
        let calls = value["format"]["elements"][2]["content"]["content"]["tags"]
            .as_array()
            .unwrap();

        // get_weather has required=["city"] + optional "days":
        // Sequence([Star(days), Tag(city), Star(Or([city, days]))])
        let weather_elems = calls[0]["content"]["elements"].as_array().unwrap();
        assert_eq!(weather_elems[0]["pattern"], "[1-9][0-9]*");
        assert_eq!(weather_elems[2]["type"], "sequence");
        let seq = weather_elems[2]["elements"].as_array().unwrap();
        assert_eq!(seq.len(), 3);
        assert_eq!(seq[0]["type"], "star");
        assert!(
            seq[0]["content"]["begin"]
                .as_str()
                .unwrap()
                .contains("key=\"days\"")
        );
        assert_eq!(seq[1]["type"], "tag");
        assert!(seq[1]["begin"].as_str().unwrap().contains("key=\"city\""));
        assert_eq!(seq[2]["type"], "star");
        assert_eq!(
            seq[0]["content"]["content"]["max_whitespace_cnt"], 1,
            "Kimi K3 json_schema arguments must cap whitespace"
        );

        // run_command has no required fields -> star
        let cmd_elems = calls[1]["content"]["elements"].as_array().unwrap();
        assert_eq!(cmd_elems[2]["type"], "star");
    }

    #[test]
    fn union_and_untyped_properties_never_emit_tool_wide_wildcard_tag() {
        let tools = vec![ToolDefinition {
            name: "search".to_string(),
            parameters: Some(json!({
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["fast", "deep"]},
                    "limit": {"anyOf": [{"type": "integer", "minimum": 1}, {"type": "null"}]},
                    "cursor": {"type": ["string", "null"]},
                    "extra": {}
                },
                "required": ["mode"]
            })),
            strict: None,
        }];
        let choice = ToolChoice::Auto;
        let value =
            serde_json::to_value(build_kimi_k3(&context(&choice, &tools)).unwrap().unwrap())
                .unwrap();
        let rendered = value.to_string();

        // Tool-wide wildcard `"begin":"<|open|>argument "` must never appear when properties exist.
        assert!(
            !rendered.contains("\"<|open|>argument \""),
            "must not emit an unscoped wildcard argument tag: {rendered}"
        );
        // `limit` expands into typed `number` + `null` (const_string "null") branches.
        assert!(rendered.contains("key=\\\"limit\\\" type=\\\"number\\\""));
        assert!(rendered.contains("key=\\\"limit\\\" type=\\\"null\\\""));
        assert!(rendered.contains("\"value\":\"null\""));
        // `cursor` expands into typed `string` + `null` branches.
        assert!(rendered.contains("key=\\\"cursor\\\" type=\\\"string\\\""));
        assert!(rendered.contains("key=\\\"cursor\\\" type=\\\"null\\\""));
        // Untyped `extra` stays strictly pinned to key="extra".
        assert!(rendered.contains("key=\\\"extra\\\" type=\\\""));
        // Strict `mode` enum stays intact.
        assert!(rendered.contains("\"value\":\"fast\""));
        assert!(rendered.contains("\"value\":\"deep\""));
    }

    #[test]
    fn local_ref_allof_and_untyped_enum_resolve_to_typed_tags() {
        let tools = vec![ToolDefinition {
            name: "query".to_string(),
            parameters: Some(json!({
                "$defs": {
                    "Order": {"type": "string", "enum": ["asc", "desc"]},
                    "Filter": {
                        "type": "object",
                        "properties": {"field": {"type": "string"}},
                        "required": ["field"]
                    }
                },
                "type": "object",
                "properties": {
                    "order": {"$ref": "#/$defs/Order"},
                    "order_wrapped": {"allOf": [{"$ref": "#/$defs/Order"}]},
                    "filter": {"$ref": "#/$defs/Filter", "nullable": true},
                    "kind": {"enum": ["a", "b", 1, null]}
                },
                "required": ["order"]
            })),
            strict: None,
        }];
        let choice = ToolChoice::Auto;
        let value =
            serde_json::to_value(build_kimi_k3(&context(&choice, &tools)).unwrap().unwrap())
                .unwrap();
        let rendered = value.to_string();

        assert!(!rendered.contains("\"<|open|>argument \""));
        assert!(rendered.contains("key=\\\"order\\\" type=\\\"string\\\""));
        assert!(rendered.contains("key=\\\"order_wrapped\\\" type=\\\"string\\\""));
        assert!(rendered.contains("key=\\\"filter\\\" type=\\\"object\\\""));
        assert!(rendered.contains("key=\\\"filter\\\" type=\\\"null\\\""));
        assert!(rendered.contains("key=\\\"kind\\\" type=\\\"string\\\""));
        assert!(rendered.contains("key=\\\"kind\\\" type=\\\"number\\\""));
        assert!(rendered.contains("key=\\\"kind\\\" type=\\\"null\\\""));
    }

    #[test]
    fn required_keys_permute_up_to_three_and_sequence_at_four() {
        let make_tool = |req: &[&str]| {
            let mut props = serde_json::Map::new();
            for key in ["a", "b", "c", "d", "opt"] {
                props.insert(key.to_string(), json!({"type": "string"}));
            }
            vec![ToolDefinition {
                name: "op".to_string(),
                parameters: Some(json!({
                    "type": "object",
                    "properties": props,
                    "required": req
                })),
                strict: None,
            }]
        };
        let choice = ToolChoice::Named("op".to_string());

        let v2 = serde_json::to_value(
            build_kimi_k3(&context(&choice, &make_tool(&["a", "b"])))
                .unwrap()
                .unwrap(),
        )
        .unwrap();
        let args2 = &v2["format"]["elements"][2]["content"]["tags"][0]["content"]["elements"][2];
        assert_eq!(args2["type"], "or");
        assert_eq!(args2["elements"].as_array().unwrap().len(), 2);

        let v3 = serde_json::to_value(
            build_kimi_k3(&context(&choice, &make_tool(&["a", "b", "c"])))
                .unwrap()
                .unwrap(),
        )
        .unwrap();
        let args3 = &v3["format"]["elements"][2]["content"]["tags"][0]["content"]["elements"][2];
        assert_eq!(args3["type"], "or");
        assert_eq!(args3["elements"].as_array().unwrap().len(), 6);

        let v4 = serde_json::to_value(
            build_kimi_k3(&context(&choice, &make_tool(&["d", "b", "a", "c"])))
                .unwrap()
                .unwrap(),
        )
        .unwrap();
        let args4 = &v4["format"]["elements"][2]["content"]["tags"][0]["content"]["elements"][2];
        assert_eq!(args4["type"], "sequence");
        // Sorted order: opt*, a, opt*, b, opt*, c, opt*, d, all*
        let elems = args4["elements"].as_array().unwrap();
        assert_eq!(elems.len(), 9);
        assert!(elems[1]["begin"].as_str().unwrap().contains("key=\"a\""));
        assert!(elems[3]["begin"].as_str().unwrap().contains("key=\"b\""));
        assert!(elems[5]["begin"].as_str().unwrap().contains("key=\"c\""));
        assert!(elems[7]["begin"].as_str().unwrap().contains("key=\"d\""));
    }

    #[test]
    fn cyclic_ref_falls_back_safely_to_key_scoped_tag() {
        let tools = vec![ToolDefinition {
            name: "tree".to_string(),
            parameters: Some(json!({
                "$defs": {
                    "Loop": {"$ref": "#/$defs/Loop"}
                },
                "type": "object",
                "properties": {
                    "node": {"$ref": "#/$defs/Loop"}
                },
                "required": ["node"]
            })),
            strict: None,
        }];
        let choice = ToolChoice::Auto;
        let value =
            serde_json::to_value(build_kimi_k3(&context(&choice, &tools)).unwrap().unwrap())
                .unwrap();
        let rendered = value.to_string();
        assert!(!rendered.contains("\"<|open|>argument \""));
        assert!(rendered.contains("key=\\\"node\\\" type=\\\""));
    }

    #[test]
    fn top_level_anyof_and_oneof_enforce_branch_arguments_and_defs() {
        let tools = vec![ToolDefinition {
            name: "send".to_string(),
            parameters: Some(json!({
                "$defs": {
                    "Recipient": {"type": "string", "enum": ["alice", "bob"]}
                },
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "mode": {"const": "direct"},
                            "to": {"$ref": "#/$defs/Recipient"}
                        },
                        "required": ["mode", "to"],
                        "additionalProperties": false
                    },
                    {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": false
                    }
                ]
            })),
            strict: None,
        }];
        let choice = ToolChoice::Named("send".to_string());
        let value =
            serde_json::to_value(build_kimi_k3(&context(&choice, &tools)).unwrap().unwrap())
                .unwrap();
        let args = &value["format"]["elements"][2]["content"]["tags"][0]["content"]["elements"][2];
        assert_eq!(args["type"], "or");
        let branches = args["elements"].as_array().unwrap();
        assert_eq!(branches.len(), 2);
        let branch0 = branches[0].to_string();
        assert!(branch0.contains("key=\\\"mode\\\""));
        assert!(branch0.contains("key=\\\"to\\\""));
        assert!(branch0.contains("\"value\":\"alice\""));
        assert_eq!(branches[1]["type"], "const_string");
        assert_eq!(branches[1]["value"], "");
    }

    #[test]
    fn top_level_ref_with_siblings_and_required_without_properties_are_enforced() {
        let tools = vec![
            ToolDefinition {
                name: "with_ref".to_string(),
                parameters: Some(json!({
                    "$defs": {
                        "Base": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "string"},
                                "b": {"type": "integer"}
                            }
                        }
                    },
                    "$ref": "#/$defs/Base",
                    "required": ["a"]
                })),
                strict: None,
            },
            ToolDefinition {
                name: "req_no_props".to_string(),
                parameters: Some(json!({
                    "type": "object",
                    "required": ["token"]
                })),
                strict: None,
            },
        ];
        let choice = ToolChoice::Auto;
        let value =
            serde_json::to_value(build_kimi_k3(&context(&choice, &tools)).unwrap().unwrap())
                .unwrap();
        let calls = value["format"]["elements"][2]["content"]["content"]["tags"]
            .as_array()
            .unwrap();

        let ref_args = &calls[0]["content"]["elements"][2];
        assert_eq!(ref_args["type"], "sequence");
        let ref_rendered = ref_args.to_string();
        assert!(ref_rendered.contains("key=\\\"a\\\" type=\\\"string\\\""));
        assert!(ref_rendered.contains("key=\\\"b\\\" type=\\\"number\\\""));

        let req_args = &calls[1]["content"]["elements"][2];
        assert_eq!(req_args["type"], "sequence");
        assert!(req_args.to_string().contains("key=\\\"token\\\" type=\\\""));
    }
}
