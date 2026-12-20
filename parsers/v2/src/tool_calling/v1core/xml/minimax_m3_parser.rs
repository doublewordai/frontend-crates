// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Map, Number, Value};
use std::borrow::Cow;
use uuid::Uuid;

use crate::tool_calling::resolve_parameter_key;

use super::super::ToolDefinition;
use super::super::config::MiniMaxM3ParserConfig;
use super::parsed_value::{coerce_integer_literal, raw_number_literal};
use super::response::{CalledFunction, ToolCallResponse, ToolCallType};

// Main entry point: strips normal prefix text and turns M3 tool markup into tool-call responses.
pub fn try_tool_call_parse_minimax_m3(
    message: &str,
    config: &MiniMaxM3ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<(Vec<ToolCallResponse>, Option<String>)> {
    // `normal_text` is the model text with each complete tool-call block removed
    // (from `]<]minimax[>[<tool_call>` through `]<]minimax[>[</tool_call>`),
    // keeping the surrounding text verbatim: the prefix before the first block,
    // text BETWEEN blocks, and text AFTER the last block. Text INSIDE a block
    // that is not a complete invoke (narration between invokes, junk like batch
    // case 4.a) is part of the markup block and stays dropped, like the other
    // families. Malformed / unterminated blocks keep drop-without-leak: their
    // markup never reaches normal_text.
    let tool_call_start = tool_call_start(config);
    let tool_call_end = tool_call_end(config);
    let mut calls: Vec<ToolCallResponse> = Vec::new();
    let mut normal_parts: Vec<String> = Vec::new();
    let mut cursor = 0;

    while cursor <= message.len() {
        let Some(start_rel) = message[cursor..].find(tool_call_start.as_str()) else {
            // No more blocks: this gap is the prefix (no block at all), the text
            // after the last `</tool_call>`, or both. A bare invoke run in the
            // gap (missing `<tool_call>` opener — cases 5.b/5.g) is recovered;
            // otherwise a stray orphan marker is dropped without leaking, keeping
            // the text before it.
            push_gap(
                &message[cursor..],
                config,
                tools,
                &mut normal_parts,
                &mut calls,
            )?;
            break;
        };
        let abs_start = cursor + start_rel;
        push_gap(
            &message[cursor..abs_start],
            config,
            tools,
            &mut normal_parts,
            &mut calls,
        )?;

        let block_start = abs_start + tool_call_start.len();
        match message[block_start..].find(tool_call_end.as_str()) {
            Some(end_rel) => {
                calls.extend(parse_invokes(
                    &message[block_start..block_start + end_rel],
                    config,
                    tools,
                )?);
                cursor = block_start + end_rel + tool_call_end.len();
            }
            None => {
                // Unterminated block: parse it only under EOF recovery; either
                // way its markup tail never leaks into normal_text.
                if config.allow_eof_recovery {
                    calls.extend(parse_invokes(&message[block_start..], config, tools)?);
                }
                break;
            }
        }
    }

    let normal_text = normal_parts.join("");
    let normal_text = if calls.is_empty() {
        normal_text.trim().to_string()
    } else {
        normal_text
    };
    Ok((calls, Some(normal_text)))
}

/// Fold one between-block gap into `normal_parts` / `calls`: recover a bare
/// invoke run (keeping its prose prefix), else drop from a stray orphan marker
/// onward (drop-without-leak), else keep the gap text verbatim.
fn push_gap(
    gap: &str,
    config: &MiniMaxM3ParserConfig,
    tools: Option<&[ToolDefinition]>,
    normal_parts: &mut Vec<String>,
    calls: &mut Vec<ToolCallResponse>,
) -> anyhow::Result<()> {
    if gap.is_empty() {
        return Ok(());
    }
    if let Some((prefix, recovered)) = recover_orphan_invokes_in_span(gap, config, tools)? {
        normal_parts.push(prefix);
        calls.extend(recovered);
    } else if let Some(marker_idx) = first_orphan_minimax_m3_marker_index(gap, config) {
        normal_parts.push(gap[..marker_idx].trim_end().to_string());
    } else {
        normal_parts.push(gap.to_string());
    }
    Ok(())
}

// Builds the configured outer tool-call start marker.
fn tool_call_start(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}<{}>", config.namespace_token, config.tool_call_tag)
}

// Builds the configured outer tool-call end marker.
fn tool_call_end(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}</{}>", config.namespace_token, config.tool_call_tag)
}

// Builds the marker that introduces an individual function invocation before attributes.
fn invoke_start(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}<invoke", config.namespace_token)
}

// Builds the marker that closes an individual function invocation.
fn invoke_end(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}</invoke>", config.namespace_token)
}

// Builds the shared namespace prefix that starts any M3 XML-ish tag.
fn parameter_start(config: &MiniMaxM3ParserConfig) -> String {
    format!("{}<", config.namespace_token)
}

fn first_orphan_minimax_m3_marker_index(
    text: &str,
    config: &MiniMaxM3ParserConfig,
) -> Option<usize> {
    [
        tool_call_end(config),
        invoke_start(config),
        invoke_end(config),
        parameter_start(config),
    ]
    .iter()
    .filter_map(|marker| text.find(marker.as_str()))
    .min()
}

fn recover_orphan_invokes_in_span(
    span: &str,
    config: &MiniMaxM3ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<Option<(String, Vec<ToolCallResponse>)>> {
    let Some(marker_idx) = first_orphan_minimax_m3_marker_index(span, config) else {
        return Ok(None);
    };

    let marker_tail = &span[marker_idx..];
    if !marker_tail.starts_with(invoke_start(config).as_str()) {
        return Ok(None);
    }
    if !marker_tail.contains(tool_call_end(config).as_str()) && !config.allow_eof_recovery {
        return Ok(None);
    }

    let calls = parse_invokes(marker_tail, config, tools)?;
    if calls.is_empty() {
        return Ok(None);
    }

    Ok(Some((span[..marker_idx].trim_end().to_string(), calls)))
}

// Extracts one or more `<invoke name="...">` blocks from the outer tool-call block.
fn parse_invokes(
    block: &str,
    config: &MiniMaxM3ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<Vec<ToolCallResponse>> {
    let invoke_start = invoke_start(config);
    let invoke_end = invoke_end(config);
    let mut calls = Vec::new();
    let mut cursor = 0;

    while let Some(start_rel) = block[cursor..].find(invoke_start.as_str()) {
        let tag_attrs_start = cursor + start_rel + invoke_start.len();
        let Some(tag_end_rel) = block[tag_attrs_start..].find('>') else {
            break;
        };
        let tag_attrs = &block[tag_attrs_start..tag_attrs_start + tag_end_rel];
        let function_name = parse_invoke_name(tag_attrs);
        let body_start = tag_attrs_start + tag_end_rel + 1;
        let Some(body_end_rel) = block[body_start..].find(invoke_end.as_str()) else {
            break;
        };
        let body_end = body_start + body_end_rel;
        let function_body = &block[body_start..body_end];

        if let Some(function_name) = function_name
            && !function_name.is_empty()
        {
            let arguments = parse_parameters(&function_name, function_body, config, tools)?;
            calls.push(ToolCallResponse {
                id: format!("call-{}", Uuid::new_v4()),
                tp: ToolCallType::Function,
                function: CalledFunction {
                    name: function_name,
                    arguments: serde_json::to_string(&Value::Object(arguments))?,
                },
            });
        }

        cursor = body_end + invoke_end.len();
    }

    Ok(calls)
}

// Reads the `name` attribute from `<invoke ...>` using vLLM-compatible quoting variants.
fn parse_invoke_name(tag_attrs: &str) -> Option<String> {
    let attrs = tag_attrs.trim_start();
    let after_name = attrs.strip_prefix("name")?.trim_start();
    let value = after_name.strip_prefix('=')?.trim_start();

    if let Some(value) = value.strip_prefix('"') {
        return value.find('"').map(|end| value[..end].trim().to_string());
    }
    if let Some(value) = value.strip_prefix('\'') {
        return value.find('\'').map(|end| value[..end].trim().to_string());
    }

    let end = value.find(char::is_whitespace).unwrap_or(value.len());
    if end == 0 || value[..end].contains(['\'', '"']) {
        None
    } else {
        Some(value[..end].trim().to_string())
    }
}

/// Reports whether `function_name` declares parameter `key` anywhere in its schema
/// (including `$ref`, `allOf`, `anyOf`, `oneOf`, or plain parameter maps).
pub fn minimax_m3_tool_declares_parameter(
    tools: Option<&[ToolDefinition]>,
    function_name: &str,
    key: &str,
) -> bool {
    let Some(root_schema) = tools
        .and_then(|tools| tools.iter().find(|tool| tool.name == function_name))
        .and_then(|tool| tool.parameters.as_ref())
    else {
        return false;
    };
    let param_config = root_schema
        .get("properties")
        .filter(|value| value.is_object())
        .unwrap_or(root_schema);
    let (required, alternatives) = SchemaWalker::new(root_schema).parameter_schemas(key);
    !required.is_empty() || !alternatives.is_empty() || param_config.get(key).is_some()
}

// Extracts MiniMax M3 parameter tags, where each parameter name is the tag name itself.
fn parse_parameters(
    function_name: &str,
    body: &str,
    config: &MiniMaxM3ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<Map<String, Value>> {
    let parameter_start = parameter_start(config);
    let root_schema = get_arguments_config(function_name, tools).unwrap_or(&Value::Null);
    let param_config = root_schema
        .get("properties")
        .filter(|value| value.is_object())
        .unwrap_or(root_schema);
    let mut parameters = Map::new();
    let mut cursor = 0;

    while let Some(start_rel) = body[cursor..].find(parameter_start.as_str()) {
        let start = cursor + start_rel + parameter_start.len();
        if body[start..].starts_with('/') {
            cursor = start + 1;
            continue;
        }

        let Some(name_end_rel) = body[start..].find('>') else {
            break;
        };
        let raw_parameter_name = &body[start..start + name_end_rel];
        if raw_parameter_name.is_empty() {
            cursor = start + name_end_rel + 1;
            continue;
        }

        let value_start = start + name_end_rel + 1;
        let end_match = find_matching_parameter_end(
            &body[value_start..],
            &config.namespace_token,
            raw_parameter_name,
            None,
        )
        .or_else(|| {
            let trimmed = raw_parameter_name.trim();
            if !trimmed.is_empty() && trimmed != raw_parameter_name {
                find_matching_parameter_end(
                    &body[value_start..],
                    &config.namespace_token,
                    trimmed,
                    Some(raw_parameter_name),
                )
            } else {
                None
            }
        });
        let Some((value_end_rel, close_len)) = end_match else {
            if raw_parameter_name.contains(char::is_whitespace) {
                cursor = start + name_end_rel + 1;
                continue;
            }
            break;
        };
        let value_end = value_start + value_end_rel;
        let parameter_name = resolve_parameter_key(raw_parameter_name, |key| {
            let (required, alternatives) = SchemaWalker::new(root_schema).parameter_schemas(key);
            !required.is_empty() || !alternatives.is_empty() || param_config.get(key).is_some()
        });
        if parameter_name.is_empty() {
            cursor = value_end + close_len;
            continue;
        }
        let raw_value = &body[value_start..value_end];
        let (required, alternatives) =
            SchemaWalker::new(root_schema).parameter_schemas(parameter_name);
        let combined;
        let schema = match (required.as_slice(), alternatives.as_slice()) {
            ([schema], _) => Some(schema.as_ref()),
            (schemas @ [_, _, ..], _) => {
                combined = serde_json::json!({ "allOf": schemas });
                Some(&combined)
            }
            ([], []) => param_config.get(parameter_name),
            ([], [schema]) => Some(schema.as_ref()),
            ([], _) => {
                combined = serde_json::json!({ "anyOf": alternatives });
                Some(&combined)
            }
        };
        let value = parse_parameter_value(raw_value, schema, root_schema, config);
        insert_parameter(&mut parameters, parameter_name.to_string(), value);

        cursor = value_end + close_len;
    }

    Ok(parameters)
}

// Finds the closing tag matching `tag_name` at nesting depth 0, ignoring nested
// same-name `<tag_name>...</tag_name>` pairs and tags whose name only shares a prefix.
fn find_matching_parameter_end(
    haystack: &str,
    namespace_token: &str,
    tag_name: &str,
    alt_open_name: Option<&str>,
) -> Option<(usize, usize)> {
    let open_marker = format!("{namespace_token}<{tag_name}>");
    let alt_open_marker = alt_open_name.map(|name| format!("{namespace_token}<{name}>"));
    let close_marker = format!("{namespace_token}</{tag_name}>");
    let tag_prefix = format!("{namespace_token}<");
    let mut depth: usize = 0;
    let mut cursor = 0;

    while let Some(rel) = haystack[cursor..].find(tag_prefix.as_str()) {
        let pos = cursor + rel;
        let rest = &haystack[pos..];
        if rest.starts_with(open_marker.as_str()) {
            depth += 1;
            cursor = pos + open_marker.len();
        } else if let Some(alt_open) = alt_open_marker.as_deref()
            && rest.starts_with(alt_open)
        {
            depth += 1;
            cursor = pos + alt_open.len();
        } else if rest.starts_with(close_marker.as_str()) {
            if depth == 0 {
                return Some((pos, close_marker.len()));
            }
            depth -= 1;
            cursor = pos + close_marker.len();
        } else {
            cursor = pos + tag_prefix.len();
        }
    }

    None
}

// Preserves duplicate XML tags by collecting repeated values into arrays.
fn insert_parameter(parameters: &mut Map<String, Value>, key: String, value: Value) {
    if let Some(existing) = parameters.remove(&key) {
        let merged = match existing {
            Value::Array(mut values) => {
                values.push(value);
                Value::Array(values)
            }
            existing => Value::Array(vec![existing, value]),
        };
        parameters.insert(key, merged);
    } else {
        parameters.insert(key, value);
    }
}

// Chooses scalar conversion or nested XML parsing based on whether the value contains M3 tags.
fn parse_parameter_value(
    raw: &str,
    schema: Option<&Value>,
    root_schema: &Value,
    config: &MiniMaxM3ParserConfig,
) -> Value {
    if raw.contains(parameter_start(config).as_str()) {
        parse_nested_minimax_xml(raw, schema, root_schema, config)
    } else {
        convert_scalar_value(raw, schema, root_schema)
    }
}

// Parses nested parameter bodies such as arrays of `<item>` objects into JSON values.
fn parse_nested_minimax_xml(
    raw: &str,
    schema: Option<&Value>,
    root_schema: &Value,
    config: &MiniMaxM3ParserConfig,
) -> Value {
    let chunks: Vec<&str> = raw.split(config.namespace_token.as_str()).collect();
    let leading_text = chunks.first().copied().unwrap_or_default();
    let root_value = if SchemaWalker::new(root_schema).expects_array(schema)
        && chunks
            .get(1)
            .is_some_and(|chunk| chunk.starts_with("<item>"))
    {
        Some(StackValue::Array(Vec::new()))
    } else {
        Some(StackValue::Object(Map::new()))
    };
    let mut stack = vec![StackItem {
        tag: None,
        value: root_value,
        // Whitespace-only text before the first tag is formatting, not data.
        texts: if leading_text.trim().is_empty() {
            Vec::new()
        } else {
            vec![leading_text.to_string()]
        },
        schema: schema.map(Cow::Borrowed),
        root_schema,
    }];

    for (chunk_index, chunk) in chunks.iter().enumerate().skip(1) {
        if chunk.starts_with("</") {
            let (tag, trailing_text) = split_end_tag_chunk(chunk);
            while stack.len() > 1 {
                let item = stack.pop().expect("stack has child item");
                let matched = item.tag.as_deref() == Some(tag.as_str());
                stack
                    .last_mut()
                    .expect("stack has parent item")
                    .append(item);
                if matched {
                    break;
                }
            }
            // Skip whitespace-only formatting between tags; otherwise it would
            // append a spurious array element (or `$text`) to the parent node.
            if !trailing_text.trim().is_empty() {
                stack
                    .last_mut()
                    .expect("stack has current item")
                    .append_text(trailing_text);
            }
        } else if chunk.starts_with('<') {
            let (tag, trailing_text) = split_start_tag_chunk(chunk);
            if tag.is_empty() {
                continue;
            }
            let child_schema = stack
                .last()
                .expect("stack has current item")
                .schema_for_child(tag.as_str());
            let child_value = if SchemaWalker::new(root_schema)
                .expects_array(child_schema.as_deref())
                && chunks
                    .get(chunk_index + 1)
                    .is_some_and(|next| next.starts_with("<item>"))
            {
                Some(StackValue::Array(Vec::new()))
            } else {
                None
            };
            // Whitespace before a child tag is formatting; before `</tag>` (or at the end of a
            // truncated value) it is the leaf value.
            let closes_leaf = chunks
                .get(chunk_index + 1)
                .is_none_or(|next| next.starts_with("</"));
            stack.push(StackItem {
                tag: Some(tag),
                value: child_value,
                texts: if trailing_text.is_empty()
                    || (trailing_text.trim().is_empty() && !closes_leaf)
                {
                    Vec::new()
                } else {
                    vec![trailing_text.to_string()]
                },
                schema: child_schema,
                root_schema,
            });
        } else if !chunk.trim().is_empty() {
            stack
                .last_mut()
                .expect("stack has current item")
                .append_text(chunk);
        }
    }

    while stack.len() > 1 {
        let item = stack.pop().expect("stack has child item");
        stack
            .last_mut()
            .expect("stack has parent item")
            .append(item);
    }

    stack.pop().expect("root item exists").into_value()
}

// Splits a start-tag chunk into its tag name and any text after `>`.
fn split_start_tag_chunk(chunk: &str) -> (String, &str) {
    let Some(gt) = chunk.find('>') else {
        return (chunk.trim_start_matches('<').to_string(), "");
    };
    (chunk[1..gt].to_string(), &chunk[gt + 1..])
}

// Splits an end-tag chunk into its tag name and any text after `>`.
fn split_end_tag_chunk(chunk: &str) -> (String, &str) {
    let Some(gt) = chunk.find('>') else {
        return (chunk.trim_start_matches("</").to_string(), "");
    };
    (chunk[2..gt].to_string(), &chunk[gt + 1..])
}

#[derive(Debug)]
enum StackValue {
    Object(Map<String, Value>),
    Array(Vec<Value>),
}

#[derive(Debug)]
struct StackItem<'a> {
    tag: Option<String>,
    value: Option<StackValue>,
    texts: Vec<String>,
    schema: Option<Cow<'a, Value>>,
    root_schema: &'a Value,
}

impl<'a> StackItem<'a> {
    // Converts a stack node into the JSON value it represents.
    fn into_value(self) -> Value {
        match self.value {
            None => convert_scalar_value(
                self.texts.join("").as_str(),
                self.schema.as_deref(),
                self.root_schema,
            ),
            Some(StackValue::Object(mut map)) => {
                if !self.texts.is_empty() {
                    let mut text_key = "$text".to_string();
                    while map.contains_key(&text_key) {
                        text_key = format!("${text_key}");
                    }
                    map.insert(text_key, Value::String(self.texts.join("")));
                }
                Value::Object(map)
            }
            Some(StackValue::Array(values)) => Value::Array(values),
        }
    }

    // Attaches a completed child node to the current object, array, or implicit object.
    fn append(&mut self, item: StackItem) {
        let key = item.tag.clone().unwrap_or_default();
        let value = item.into_value();
        match self.value.as_mut() {
            None => {
                let mut map = Map::new();
                map.insert(key, value);
                self.value = Some(StackValue::Object(map));
            }
            Some(StackValue::Object(map)) => insert_parameter(map, key, value),
            Some(StackValue::Array(values)) => values.push(value),
        }
    }

    fn next_array_index(&self) -> usize {
        match &self.value {
            Some(StackValue::Array(values)) => values.len(),
            _ => 0,
        }
    }

    // Adds text to the current node, coercing array items through item schema when available.
    fn append_text(&mut self, text: &str) {
        if let Some(StackValue::Array(values)) = self.value.as_mut() {
            let index = values.len();
            let item_schema = self.schema.as_deref().and_then(|schema| {
                SchemaWalker::new(self.root_schema).array_item_merged_at(schema, index)
            });
            values.push(convert_scalar_value(
                text,
                item_schema.as_deref(),
                self.root_schema,
            ));
        } else {
            self.texts.push(text.to_string());
        }
    }

    // Finds the schema that should be used for a nested child tag.
    fn schema_for_child(&self, tag: &str) -> Option<Cow<'a, Value>> {
        let index = self.next_array_index();
        match self.schema.as_ref()? {
            Cow::Borrowed(schema) => {
                let mut schemas = SchemaWalker::new(self.root_schema);
                if tag == "item"
                    && let Some(item_schema) = schemas.array_item_merged_at(schema, index)
                {
                    return Some(item_schema);
                }
                schemas.object_child_merged(schema, tag)
            }
            Cow::Owned(schema) => {
                let mut schemas = SchemaWalker::new(self.root_schema);
                if tag == "item"
                    && let Some(item_schema) = schemas.array_item_merged_at(schema, index)
                {
                    return Some(Cow::Owned(item_schema.into_owned()));
                }
                schemas
                    .object_child_merged(schema, tag)
                    .map(|child| Cow::Owned(child.into_owned()))
            }
        }
    }
}

// Looks up the selected tool's parameter schema so parsed strings can be type-coerced.
fn get_arguments_config<'a>(
    func_name: &str,
    tools: Option<&'a [ToolDefinition]>,
) -> Option<&'a Value> {
    let tools = tools?;
    if let Some(tool) = tools.iter().find(|tool| tool.name == func_name) {
        return tool.parameters.as_ref();
    }
    tracing::warn!(
        tool_name_len = func_name.len(),
        "Tool is not defined in the tools list."
    );
    None
}

// Converts a scalar XML text value into the schema-expected JSON type when possible.
fn convert_scalar_value(raw: &str, schema: Option<&Value>, root_schema: &Value) -> Value {
    let mut schemas = SchemaWalker::new(root_schema);
    let value = html_unescape(raw);
    let trimmed = value.trim();

    // Without a schema, preserve the literal text instead of inventing a type.
    let Some(schema) = schema else {
        return Value::String(value);
    };

    if trimmed.eq_ignore_ascii_case("null") {
        return if schemas.permits_null(schema) {
            Value::Null
        } else {
            Value::String(value)
        };
    }

    if schemas.has_type(Some(schema), "string") || schemas.has_type(Some(schema), "enum") {
        return Value::String(value);
    }
    if schemas.has_type(Some(schema), "integer") {
        if let Some(json) =
            coerce_integer_literal(trimmed).and_then(|parsed| serde_json::to_value(parsed).ok())
        {
            return json;
        }
        if !schemas.has_type(Some(schema), "number") {
            return Value::String(value);
        }
    }
    if schemas.has_type(Some(schema), "number") {
        if let Some(parsed) = coerce_integer_literal(trimmed)
            && let Ok(json) = serde_json::to_value(parsed)
        {
            return json;
        }
        if let Ok(number) = trimmed.parse::<f64>()
            && let Some(number) = Number::from_f64(number)
        {
            return Value::Number(number);
        }
        if let Some(parsed) = raw_number_literal(trimmed)
            && let Ok(json) = serde_json::to_value(parsed)
        {
            return json;
        }
        return Value::String(value);
    }
    if schemas.has_type(Some(schema), "boolean") {
        return match trimmed.to_ascii_lowercase().as_str() {
            "true" => Value::Bool(true),
            "1" => Value::Bool(true),
            "false" => Value::Bool(false),
            "0" => Value::Bool(false),
            _ => Value::String(value),
        };
    }
    if schemas.has_type(Some(schema), "object") {
        if trimmed.is_empty() {
            return Value::Object(Map::new());
        }
        if let Ok(json) = serde_json::from_str::<Value>(trimmed) {
            return json;
        }
    }
    if schemas.has_type(Some(schema), "array") {
        if trimmed.is_empty() {
            return Value::Array(Vec::new());
        }
        if let Ok(json) = serde_json::from_str::<Value>(trimmed) {
            return json;
        }
    }

    Value::String(value)
}

// Bound graph traversal as well as recursion: shared references can expand
// exponentially even when there are no cycles. Exhaustion preserves untyped output.
const MAX_SCHEMA_WORK: usize = 1024;
const MAX_SCHEMA_DEPTH: usize = 64;

// Each lookup tracks its own schema path: recursive schemas may be revisited
// after consuming another XML child, but reference/composition cycles cannot loop.
struct SchemaWalker<'a> {
    root: &'a Value,
    path: Vec<&'a Value>,
    remaining_work: usize,
    exhausted: bool,
}

impl<'a> SchemaWalker<'a> {
    fn new(root: &'a Value) -> Self {
        Self {
            root,
            path: Vec::new(),
            remaining_work: MAX_SCHEMA_WORK,
            exhausted: false,
        }
    }

    fn spend_work(&mut self) -> bool {
        if self.exhausted || self.remaining_work == 0 {
            self.exhausted = true;
            return false;
        }
        self.remaining_work -= 1;
        true
    }

    // Leave unknown references and cycles untouched; do not discard sibling constraints.
    fn resolve_ref(&mut self, schema: &'a Value) -> Option<&'a Value> {
        let mut current = schema;
        let mut visited = Vec::new();
        while let Some(reference) = current.get("$ref").and_then(Value::as_str) {
            if !self.spend_work() {
                return None;
            }
            if current.as_object().is_some_and(|object| {
                object.keys().any(|key| {
                    !matches!(
                        key.as_str(),
                        "$ref" | "title" | "description" | "default" | "examples" | "$comment"
                    )
                })
            }) || visited.contains(&reference)
            {
                return Some(schema);
            }
            let Some(fragment) = reference.strip_prefix('#') else {
                return Some(schema);
            };
            let Some(pointer) = percent_decode_utf8(fragment) else {
                return Some(schema);
            };
            let Some(target) = self.root.pointer(&pointer) else {
                return Some(schema);
            };
            visited.push(reference);
            current = target;
        }
        Some(current)
    }

    fn with_schema<T: Copy>(
        &mut self,
        schema: &'a Value,
        fallback: T,
        query: impl FnOnce(&mut Self, &'a Value) -> T,
    ) -> T {
        if !self.spend_work() || self.path.len() >= MAX_SCHEMA_DEPTH {
            self.exhausted = true;
            return fallback;
        }
        let Some(schema) = self.resolve_ref(schema) else {
            return fallback;
        };
        if self.path.iter().any(|seen| std::ptr::eq(*seen, schema)) {
            return fallback;
        }
        self.path.push(schema);
        let result = query(self, schema);
        self.path.pop();
        if self.exhausted { fallback } else { result }
    }

    // Unknown constraints remain possible, preserving object-union ambiguity.
    fn may_describe_object(&mut self, schema: &'a Value) -> bool {
        self.with_schema(schema, true, |walker, schema| {
            if schema == &Value::Bool(false) {
                return false;
            }
            if let Some(ty) = schema.get("type") {
                let object = ty.as_str() == Some("object")
                    || ty
                        .as_array()
                        .is_some_and(|types| types.iter().any(|ty| ty == "object"));
                if !object {
                    return false;
                }
            }
            if schema.get("const").is_some_and(|value| !value.is_object())
                || schema
                    .get("enum")
                    .and_then(Value::as_array)
                    .is_some_and(|values| !values.iter().any(Value::is_object))
            {
                return false;
            }
            if let Some(target) = walker.local_ref_target(schema)
                && !walker.may_describe_object(target)
            {
                return false;
            }
            for keyword in ["allOf", "anyOf", "oneOf"] {
                if let Some(branches) = schema.get(keyword).and_then(Value::as_array) {
                    let possible = if keyword == "allOf" {
                        branches
                            .iter()
                            .all(|branch| walker.may_describe_object(branch))
                    } else {
                        branches
                            .iter()
                            .any(|branch| walker.may_describe_object(branch))
                    };
                    if !possible {
                        return false;
                    }
                }
            }
            true
        })
    }

    // Tool parameters may be declared at the root, under allOf, or under anyOf/oneOf
    // variants. Root and allOf declarations always apply, so they win over variant
    // declarations; a parameter declared only by several variants is typed by their union.
    // Variants that omit the parameter add nothing: a value typed by the declaring variants
    // stays valid in a variant whose additional properties are unconstrained. A variant whose
    // declarations must hold together (several through allOf, or one beside a nested
    // anyOf/oneOf that also declares it) would need their conjunction, so the variants are not
    // used and the parameter keeps its untyped fallback.
    fn parameter_schemas(&mut self, tag: &str) -> (Vec<Cow<'a, Value>>, Vec<Cow<'a, Value>>) {
        let mut required = Vec::new();
        let mut alternatives = Vec::new();
        let mut conjunctive_variant = false;
        self.collect_parameter_schemas(
            self.root,
            tag,
            &mut required,
            &mut alternatives,
            &mut conjunctive_variant,
            &mut false,
        );
        if self.exhausted {
            (Vec::new(), Vec::new())
        } else if conjunctive_variant {
            (required, Vec::new())
        } else {
            (required, alternatives)
        }
    }

    // `declared` collects the declarations that apply together: the root and allOf members
    // extend it, while each anyOf/oneOf branch starts its own variant. `nested` records that a
    // variant below this group declared the parameter.
    fn collect_parameter_schemas(
        &mut self,
        schema: &'a Value,
        tag: &str,
        declared: &mut Vec<Cow<'a, Value>>,
        alternatives: &mut Vec<Cow<'a, Value>>,
        conjunctive_variant: &mut bool,
        nested: &mut bool,
    ) {
        self.with_schema(schema, (), |walker, schema| {
            if let Some(child) = schema.get("properties").and_then(|props| props.get(tag)) {
                push_unique_cow(declared, Cow::Borrowed(child));
            } else if let Some(synthesized) = synthesized_literal_object_child(schema, tag) {
                push_unique_cow(declared, Cow::Owned(synthesized));
            }
            if let Some(target) = walker.local_ref_target(schema) {
                walker.collect_parameter_schemas(
                    target,
                    tag,
                    declared,
                    alternatives,
                    conjunctive_variant,
                    nested,
                );
            }
            for keyword in ["allOf", "anyOf", "oneOf"] {
                let Some(branches) = schema.get(keyword).and_then(Value::as_array) else {
                    continue;
                };
                for branch in branches {
                    if keyword == "allOf" {
                        walker.collect_parameter_schemas(
                            branch,
                            tag,
                            declared,
                            alternatives,
                            conjunctive_variant,
                            nested,
                        );
                        continue;
                    }
                    let mut variant = Vec::new();
                    let mut variant_nested = false;
                    walker.collect_parameter_schemas(
                        branch,
                        tag,
                        &mut variant,
                        alternatives,
                        conjunctive_variant,
                        &mut variant_nested,
                    );
                    *nested |= variant_nested || !variant.is_empty();
                    if variant.len() == 1 && !variant_nested {
                        let child = variant.pop().expect("single variant");
                        push_unique_cow(alternatives, child);
                    } else if !variant.is_empty() {
                        *conjunctive_variant = true;
                    }
                }
            }
        })
    }

    fn local_ref_target(&self, schema: &'a Value) -> Option<&'a Value> {
        let reference = schema.get("$ref")?.as_str()?;
        let fragment = reference.strip_prefix('#')?;
        let pointer = percent_decode_utf8(fragment)?;
        self.root.pointer(&pointer)
    }

    // Collects all conjunctive child schemas for `tag` across properties, object-valued
    // `const`/`enum`, `allOf`, and `$ref` siblings, falling back to `additionalProperties`
    // or an unambiguous single-object `anyOf`/`oneOf` branch.
    fn object_child_merged(&mut self, schema: &'a Value, tag: &str) -> Option<Cow<'a, Value>> {
        let mut matches = Vec::new();
        self.collect_object_children(schema, tag, &mut matches);
        if self.exhausted {
            return None;
        }
        merge_cow_all_of(matches)
    }

    fn collect_object_children(
        &mut self,
        schema: &'a Value,
        tag: &str,
        out: &mut Vec<Cow<'a, Value>>,
    ) -> bool {
        self.with_schema(schema, false, |walker, schema| {
            let mut found = false;
            if let Some(child) = schema.get("properties").and_then(|props| props.get(tag)) {
                found = true;
                push_unique_cow(out, Cow::Borrowed(child));
            }
            if push_synthesized_literal_object_children(schema, tag, out) {
                found = true;
            }
            if let Some(branches) = schema.get("allOf").and_then(Value::as_array) {
                for branch in branches {
                    found |= walker.collect_object_children(branch, tag, out);
                }
            }
            if let Some(target) = walker.local_ref_target(schema) {
                found |= walker.collect_object_children(target, tag, out);
            }
            if found {
                return true;
            }
            if let Some(additional) = schema
                .get("additionalProperties")
                .filter(|value| value.is_object())
            {
                push_unique_cow(out, Cow::Borrowed(additional));
                return true;
            }
            let branches = match (schema.get("anyOf"), schema.get("oneOf")) {
                (Some(branches), None) | (None, Some(branches)) => branches.as_array(),
                _ => None,
            };
            let Some(branches) = branches else {
                return false;
            };
            let mut objects = branches
                .iter()
                .filter(|branch| walker.may_describe_object(branch));
            let Some(object) = objects.next() else {
                return false;
            };
            if objects.next().is_some() {
                return false;
            }
            walker.collect_object_children(object, tag, out)
        })
    }

    fn permits_null(&mut self, schema: &'a Value) -> bool {
        let permitted = self.with_schema(schema, true, |walker, schema| {
            if let Some(allowed) = schema.as_bool() {
                return allowed;
            }
            let nullable = schema.get("nullable").and_then(Value::as_bool) == Some(true);
            if let Some(ty) = schema.get("type")
                && !nullable
                && ty.as_str().map(normalize_type_name) != Some("null")
                && !ty.as_array().is_some_and(|types| {
                    types
                        .iter()
                        .filter_map(Value::as_str)
                        .any(|ty| normalize_type_name(ty) == "null")
                })
            {
                return false;
            }
            if !nullable
                && let Some(target) = walker.local_ref_target(schema)
                && !walker.permits_null(target)
            {
                return false;
            }
            if schema.get("const").is_some_and(|value| !value.is_null())
                || schema
                    .get("enum")
                    .and_then(Value::as_array)
                    .is_some_and(|values| !values.iter().any(Value::is_null))
            {
                return false;
            }
            for keyword in ["allOf", "anyOf", "oneOf"] {
                if let Some(branches) = schema.get(keyword).and_then(Value::as_array) {
                    let matches = branches
                        .iter()
                        .filter(|branch| walker.permits_null(branch))
                        .count();
                    if !match keyword {
                        "allOf" => matches == branches.len(),
                        "anyOf" => matches > 0,
                        _ => matches == 1,
                    } {
                        return false;
                    }
                }
            }
            !schema
                .get("not")
                .is_some_and(|schema| walker.permits_null(schema))
        });
        permitted && !self.exhausted
    }

    fn permits_type(&mut self, schema: &'a Value, expected: &str) -> bool {
        self.with_schema(schema, true, |walker, schema| {
            if schema == &Value::Bool(false) {
                return false;
            }
            if let Some(ty) = schema.get("type") {
                let allowed = ty
                    .as_str()
                    .is_some_and(|declared| declared_type_permits(declared, expected))
                    || ty.as_array().is_some_and(|types| {
                        types
                            .iter()
                            .filter_map(Value::as_str)
                            .any(|declared| declared_type_permits(declared, expected))
                    });
                if !allowed {
                    return false;
                }
            } else {
                if let Some(value) = schema.get("const")
                    && !value_matches_type(value, expected)
                {
                    return false;
                }
                if let Some(values) = schema.get("enum").and_then(Value::as_array)
                    && !values
                        .iter()
                        .any(|value| value_matches_type(value, expected))
                {
                    return false;
                }
                if let Some(target) = walker.local_ref_target(schema)
                    && !walker.permits_type(target, expected)
                {
                    return false;
                }
            }
            for keyword in ["allOf", "anyOf", "oneOf"] {
                if let Some(branches) = schema.get(keyword).and_then(Value::as_array) {
                    let possible = if keyword == "allOf" {
                        branches
                            .iter()
                            .all(|branch| walker.permits_type(branch, expected))
                    } else {
                        branches
                            .iter()
                            .any(|branch| walker.permits_type(branch, expected))
                    };
                    if !possible {
                        return false;
                    }
                }
            }
            true
        })
    }

    fn has_type(&mut self, schema: Option<&'a Value>, expected: &str) -> bool {
        let Some(schema) = schema else {
            return false;
        };
        self.with_schema(schema, false, |walker, schema| {
            if let Some(ty) = schema.get("type") {
                let declared_matches = |target: &str| {
                    ty.as_str()
                        .is_some_and(|declared| normalize_type_name(declared) == target)
                        || ty.as_array().is_some_and(|types| {
                            types
                                .iter()
                                .filter_map(Value::as_str)
                                .any(|declared| normalize_type_name(declared) == target)
                        })
                };
                if declared_matches(expected) {
                    // If `const` or `enum` is also present and overlaps with the declared
                    // `type` (e.g. `type: ["string", "integer"], enum: [1, 2]`), narrow to
                    // the compatible literal types while ignoring misplaced enums whose
                    // values contradict the declared `type` (e.g. `type: "array", enum: ["a"]`).
                    let narrowed_out = schema.get("const").is_some_and(|value| {
                        let overlaps = [
                            "null", "boolean", "integer", "number", "string", "array", "object",
                        ]
                        .into_iter()
                        .any(|t| declared_matches(t) && value_matches_type(value, t));
                        overlaps && !value_matches_type(value, expected)
                    }) || schema
                        .get("enum")
                        .and_then(Value::as_array)
                        .is_some_and(|values| {
                            let overlaps = values.iter().any(|value| {
                                [
                                    "null", "boolean", "integer", "number", "string", "array",
                                    "object",
                                ]
                                .into_iter()
                                .any(|t| declared_matches(t) && value_matches_type(value, t))
                            });
                            overlaps
                                && !values
                                    .iter()
                                    .any(|value| value_matches_type(value, expected))
                        });
                    if !narrowed_out {
                        return true;
                    }
                }
            } else {
                if let Some(value) = schema.get("const")
                    && value_matches_type(value, expected)
                {
                    return true;
                }
                if let Some(values) = schema.get("enum").and_then(Value::as_array)
                    && values
                        .iter()
                        .any(|value| value_matches_type(value, expected))
                {
                    return true;
                }
                if let Some(target) = walker.local_ref_target(schema)
                    && walker.has_type(Some(target), expected)
                {
                    return true;
                }
            }
            if let Some(branches) = schema.get("allOf").and_then(Value::as_array)
                && branches
                    .iter()
                    .any(|branch| walker.has_type(Some(branch), expected))
                && branches
                    .iter()
                    .all(|branch| walker.permits_type(branch, expected))
            {
                return true;
            }
            for key in ["anyOf", "oneOf"] {
                if let Some(options) = schema.get(key).and_then(Value::as_array)
                    && options
                        .iter()
                        .any(|option| walker.has_type(Some(option), expected))
                {
                    return true;
                }
            }
            false
        })
    }

    fn expects_array(&mut self, schema: Option<&'a Value>) -> bool {
        let Some(schema) = schema else {
            return false;
        };
        if self.has_type(Some(schema), "array") {
            return true;
        }
        self.permits_type(schema, "array")
            && self.array_item_merged_at(schema, 0).is_some()
            && self.object_child_merged(schema, "item").is_none()
    }

    fn array_item_merged_at(&mut self, schema: &'a Value, index: usize) -> Option<Cow<'a, Value>> {
        let mut matches = Vec::new();
        self.collect_array_items_at(schema, index, &mut matches);
        if self.exhausted {
            return None;
        }
        merge_cow_all_of(matches)
    }

    fn collect_array_items_at(
        &mut self,
        schema: &'a Value,
        index: usize,
        out: &mut Vec<Cow<'a, Value>>,
    ) -> bool {
        self.with_schema(schema, false, |walker, schema| {
            let mut found = false;
            if let Some(prefix_items) = schema.get("prefixItems").and_then(Value::as_array) {
                if let Some(item) = prefix_items.get(index) {
                    found = true;
                    push_unique_cow(out, Cow::Borrowed(item));
                } else if let Some(items) = schema.get("items").filter(|value| value.is_object()) {
                    found = true;
                    push_unique_cow(out, Cow::Borrowed(items));
                }
            } else if let Some(items) = schema.get("items") {
                if let Some(tuple_items) = items.as_array() {
                    if let Some(item) = tuple_items.get(index) {
                        found = true;
                        push_unique_cow(out, Cow::Borrowed(item));
                    } else if let Some(additional) = schema
                        .get("additionalItems")
                        .filter(|value| value.is_object())
                    {
                        found = true;
                        push_unique_cow(out, Cow::Borrowed(additional));
                    }
                } else if items.is_object() {
                    found = true;
                    push_unique_cow(out, Cow::Borrowed(items));
                }
            }
            if push_synthesized_literal_array_items(schema, index, out) {
                found = true;
            }
            if let Some(branches) = schema.get("allOf").and_then(Value::as_array) {
                for branch in branches {
                    found |= walker.collect_array_items_at(branch, index, out);
                }
            }
            if let Some(target) = walker.local_ref_target(schema) {
                found |= walker.collect_array_items_at(target, index, out);
            }
            if found {
                return true;
            }
            for key in ["anyOf", "oneOf"] {
                if let Some(options) = schema.get(key).and_then(Value::as_array) {
                    for option in options {
                        if walker.collect_array_items_at(option, index, out) {
                            return true;
                        }
                    }
                }
            }
            false
        })
    }
}

fn push_unique_cow<'a>(out: &mut Vec<Cow<'a, Value>>, item: Cow<'a, Value>) {
    if !out
        .iter()
        .any(|existing| existing.as_ref() == item.as_ref())
    {
        out.push(item);
    }
}

fn merge_cow_all_of<'a>(mut matches: Vec<Cow<'a, Value>>) -> Option<Cow<'a, Value>> {
    match matches.len() {
        0 => None,
        1 => matches.pop(),
        _ => Some(Cow::Owned(serde_json::json!({ "allOf": matches }))),
    }
}

fn synthesized_literal_object_child(schema: &Value, tag: &str) -> Option<Value> {
    if let Some(val) = schema
        .get("const")
        .and_then(Value::as_object)
        .and_then(|obj| obj.get(tag))
    {
        return Some(serde_json::json!({ "const": val }));
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        let mut child_values = Vec::new();
        for value in values {
            if let Some(child) = value.as_object().and_then(|obj| obj.get(tag))
                && !child_values.contains(child)
            {
                child_values.push(child.clone());
            }
        }
        if !child_values.is_empty() {
            return Some(serde_json::json!({ "enum": child_values }));
        }
    }
    None
}

fn push_synthesized_literal_object_children(
    schema: &Value,
    tag: &str,
    out: &mut Vec<Cow<'_, Value>>,
) -> bool {
    let mut found = false;
    if let Some(val) = schema
        .get("const")
        .and_then(Value::as_object)
        .and_then(|obj| obj.get(tag))
    {
        push_unique_cow(out, Cow::Owned(serde_json::json!({ "const": val })));
        found = true;
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        let mut child_values = Vec::new();
        for value in values {
            if let Some(child) = value.as_object().and_then(|obj| obj.get(tag))
                && !child_values.contains(child)
            {
                child_values.push(child.clone());
            }
        }
        if !child_values.is_empty() {
            push_unique_cow(out, Cow::Owned(serde_json::json!({ "enum": child_values })));
            found = true;
        }
    }
    found
}

fn push_synthesized_literal_array_items(
    schema: &Value,
    index: usize,
    out: &mut Vec<Cow<'_, Value>>,
) -> bool {
    let mut found = false;
    if let Some(val) = schema
        .get("const")
        .and_then(Value::as_array)
        .and_then(|arr| arr.get(index))
    {
        push_unique_cow(out, Cow::Owned(serde_json::json!({ "const": val })));
        found = true;
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        let mut item_values = Vec::new();
        for value in values {
            if let Some(item) = value.as_array().and_then(|arr| arr.get(index))
                && !item_values.contains(item)
            {
                item_values.push(item.clone());
            }
        }
        if !item_values.is_empty() {
            push_unique_cow(out, Cow::Owned(serde_json::json!({ "enum": item_values })));
            found = true;
        }
    }
    found
}

fn normalize_type_name(name: &str) -> &str {
    match name {
        "int" => "integer",
        "bool" => "boolean",
        "float" | "double" => "number",
        other => other,
    }
}

fn declared_type_permits(declared: &str, expected: &str) -> bool {
    let declared = normalize_type_name(declared);
    declared == expected || (declared == "number" && expected == "integer")
}

fn value_matches_type(value: &Value, expected: &str) -> bool {
    match expected {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "string" => value.is_string(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => false,
    }
}

// Decodes RFC 3986 percent-encoding in a JSON Pointer fragment, rejecting invalid
// escapes and non-UTF-8 byte sequences.
fn percent_decode_utf8(input: &str) -> Option<String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hi = (*bytes.get(i + 1)? as char).to_digit(16)? as u8;
            let lo = (*bytes.get(i + 2)? as char).to_digit(16)? as u8;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

// Decodes common XML/HTML entities so tool arguments receive the intended literal text.
fn html_unescape(s: &str) -> String {
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    // Namespace token emitted before every M3 tag; keeps the test inputs readable.
    const TOK: &str = "]<]minimax[>[";

    // Finding 1: pretty-printed nested arguments must not turn inter-tag
    // formatting whitespace into a spurious `$text` property or array element.
    #[test]
    fn pretty_printed_nested_object_has_no_spurious_whitespace_text() {
        let config = MiniMaxM3ParserConfig::default();
        // Leading whitespace before the first tag and newlines/indent between the
        // sibling tags, exactly as a model would emit when pretty-printing.
        let raw = format!("\n  {TOK}<a>1{TOK}</a>\n  {TOK}<b>2{TOK}</b>\n");
        let parsed = parse_nested_minimax_xml(&raw, None, &Value::Null, &config);
        assert_eq!(parsed, json!({ "a": "1", "b": "2" }));
        // No `$text` (or `$$text`) key should have been synthesized from whitespace.
        let obj = parsed.as_object().expect("object value");
        assert!(
            obj.keys().all(|k| !k.contains("$text")),
            "unexpected whitespace $text key in {parsed}"
        );
    }

    #[test]
    fn pretty_printed_nested_array_has_no_spurious_whitespace_item() {
        let config = MiniMaxM3ParserConfig::default();
        let schema = json!({ "type": "array", "items": { "type": "string" } });
        // Whitespace between `</item>` and the next `<item>` previously became an
        // extra array element via the end-tag trailing-text append.
        let raw = format!("\n  {TOK}<item>a{TOK}</item>\n  {TOK}<item>b{TOK}</item>\n");
        let parsed = parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config);
        assert_eq!(parsed, json!(["a", "b"]));
    }

    // Finding 2: honor the schema before coercing the literal string "null".
    #[test]
    fn string_typed_null_stays_a_string() {
        let schema = json!({ "type": "string" });
        assert_eq!(
            convert_scalar_value("null", Some(&schema), &schema),
            json!("null"),
            "a string-typed parameter must keep the literal value \"null\""
        );
    }

    #[test]
    fn nullable_typed_null_becomes_json_null() {
        // Explicit null type, a `["string", "null"]` union, and `nullable: true`
        // all permit null and should coerce.
        for schema in [
            json!({ "type": "null" }),
            json!({ "type": ["string", "null"] }),
            json!({ "type": "string", "nullable": true }),
        ] {
            assert_eq!(
                convert_scalar_value("null", Some(&schema), &schema),
                Value::Null,
                "nullable schema {schema} should coerce \"null\" to JSON null"
            );
        }
    }

    #[test]
    fn schemaless_null_stays_a_string() {
        // With no schema the intended type is unknown, so the literal is preserved.
        assert_eq!(
            convert_scalar_value("null", None, &Value::Null),
            json!("null")
        );
    }

    fn parse_with_parameters(parameters: Value, raw: &str) -> Value {
        let tools = vec![ToolDefinition {
            name: "f".into(),
            parameters: Some(parameters),
        }];
        let parsed =
            parse_parameters("f", raw, &MiniMaxM3ParserConfig::default(), Some(&tools)).unwrap();
        Value::Object(parsed)
    }

    #[test]
    fn depth_tracks_same_name_nested_fields_without_hoisting_siblings() {
        let parameters = json!({
            "type": "object",
            "properties": {
                "data": {
                    "type": "object",
                    "properties": {
                        "data": {"type": "string"},
                        "data_extra": {"type": "integer"},
                        "status": {"type": "integer"}
                    },
                    "required": ["data", "status"]
                }
            },
            "required": ["data"],
            "additionalProperties": false
        });
        let raw = format!(
            "{TOK}<data>\
             {TOK}<data>inner{TOK}</data>\
             {TOK}<data_extra>7{TOK}</data_extra>\
             {TOK}<status>200{TOK}</status>\
             {TOK}</data>"
        );
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            json!({
                "data": {
                    "data": "inner",
                    "data_extra": 7,
                    "status": 200
                }
            })
        );
    }

    #[test]
    fn depth_tracks_array_parameter_named_item_with_multiple_item_elements() {
        let scalar_params = json!({
            "type": "object",
            "properties": {
                "item": {
                    "type": "array",
                    "items": {"type": "integer"}
                }
            }
        });
        let scalar_raw = format!(
            "{TOK}<item>\
             {TOK}<item>10{TOK}</item>\
             {TOK}<item>20{TOK}</item>\
             {TOK}<item>30{TOK}</item>\
             {TOK}</item>"
        );
        assert_eq!(
            parse_with_parameters(scalar_params, &scalar_raw),
            json!({"item": [10, 20, 30]})
        );

        let object_params = json!({
            "type": "object",
            "properties": {
                "item": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "integer"},
                            "label": {"type": "string"}
                        }
                    }
                }
            }
        });
        let object_raw = format!(
            "{TOK}<item>\
             {TOK}<item>{TOK}<id>1{TOK}</id>{TOK}<label>a{TOK}</label>{TOK}</item>\
             {TOK}<item>{TOK}<id>2{TOK}</id>{TOK}<label>b{TOK}</label>{TOK}</item>\
             {TOK}<item>{TOK}<id>3{TOK}</id>{TOK}<label>c{TOK}</label>{TOK}</item>\
             {TOK}</item>"
        );
        assert_eq!(
            parse_with_parameters(object_params, &object_raw),
            json!({
                "item": [
                    {"id": 1, "label": "a"},
                    {"id": 2, "label": "b"},
                    {"id": 3, "label": "c"}
                ]
            })
        );
    }

    #[test]
    fn schema_walker_resolves_refs_defs_definitions_and_compositions() {
        let defs_params = json!({
            "$defs": {
                "Count": {"type": "integer"},
                "Filter": {
                    "type": "object",
                    "properties": {
                        "limit": {"$ref": "#/$defs/Count"},
                        "enabled": {"allOf": [{"type": "boolean"}]}
                    }
                }
            },
            "type": "object",
            "allOf": [
                {"properties": {"filter": {"anyOf": [{"$ref": "#/$defs/Filter"}, {"type": "null"}]}}},
                {"oneOf": [
                    {"properties": {"page": {"$ref": "#/$defs/Count"}}},
                    {"properties": {"cursor": {"type": "string"}}}
                ]}
            ]
        });
        let defs_raw = format!(
            "{TOK}<filter>{TOK}<limit>25{TOK}</limit>{TOK}<enabled>true{TOK}</enabled>{TOK}</filter>\
             {TOK}<page>3{TOK}</page>"
        );
        assert_eq!(
            parse_with_parameters(defs_params, &defs_raw),
            json!({
                "filter": {"limit": 25, "enabled": true},
                "page": 3
            })
        );

        let draft07_defs_params = json!({
            "definitions": {
                "Port": {"type": "integer"}
            },
            "type": "object",
            "properties": {
                "port": {"$ref": "#/definitions/Port"}
            }
        });
        assert_eq!(
            parse_with_parameters(draft07_defs_params, &format!("{TOK}<port>8080{TOK}</port>")),
            json!({"port": 8080})
        );
    }

    #[test]
    fn positional_tuple_typing_for_prefix_items_and_draft07_items() {
        let parameters = json!({
            "type": "object",
            "properties": {
                "prefix_capped": {
                    "type": "array",
                    "prefixItems": [
                        {"type": "string"},
                        {"type": "integer"},
                        {"type": "boolean"}
                    ],
                    "maxItems": 2
                },
                "prefix_with_tail": {
                    "type": "array",
                    "prefixItems": [
                        {"type": "string"},
                        {"type": "integer"}
                    ],
                    "items": {"type": "boolean"}
                },
                "draft07_tuple": {
                    "type": "array",
                    "items": [
                        {"type": "string"},
                        {"type": "integer"}
                    ],
                    "additionalItems": {"type": "boolean"}
                }
            }
        });
        let raw = format!(
            "{TOK}<prefix_capped>{TOK}<item>ok{TOK}</item>{TOK}<item>42{TOK}</item>{TOK}</prefix_capped>\
             {TOK}<prefix_with_tail>{TOK}<item>ok{TOK}</item>{TOK}<item>42{TOK}</item>{TOK}<item>true{TOK}</item>{TOK}<item>false{TOK}</item>{TOK}</prefix_with_tail>\
             {TOK}<draft07_tuple>{TOK}<item>london{TOK}</item>{TOK}<item>2026{TOK}</item>{TOK}<item>true{TOK}</item>{TOK}</draft07_tuple>"
        );
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            json!({
                "prefix_capped": ["ok", 42],
                "prefix_with_tail": ["ok", 42, true, false],
                "draft07_tuple": ["london", 2026, true]
            })
        );
    }

    #[test]
    fn object_valued_enum_and_const_coerce_nested_scalars() {
        let parameters = json!({
            "type": "object",
            "properties": {
                "from_enum": {
                    "enum": [
                        {"code": 1, "version": 2, "tag": "alpha"},
                        {"code": 3, "version": 4, "tag": "beta"}
                    ]
                },
                "from_const": {
                    "const": {
                        "code": 1,
                        "meta": {"version": 2, "enabled": true}
                    }
                },
                "nullable_enum": {
                    "enum": [
                        null,
                        {"code": 9, "ratio": 0.5}
                    ]
                }
            }
        });
        let raw = format!(
            "{TOK}<from_enum>{TOK}<code>1{TOK}</code>{TOK}<version>2{TOK}</version>{TOK}<tag>alpha{TOK}</tag>{TOK}</from_enum>\
             {TOK}<from_const>{TOK}<code>1{TOK}</code>{TOK}<meta>{TOK}<version>2{TOK}</version>{TOK}<enabled>true{TOK}</enabled>{TOK}</meta>{TOK}</from_const>\
             {TOK}<nullable_enum>{TOK}<code>9{TOK}</code>{TOK}<ratio>0.5{TOK}</ratio>{TOK}</nullable_enum>"
        );
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            json!({
                "from_enum": {"code": 1, "version": 2, "tag": "alpha"},
                "from_const": {"code": 1, "meta": {"version": 2, "enabled": true}},
                "nullable_enum": {"code": 9, "ratio": 0.5}
            })
        );
    }

    #[test]
    fn asymmetric_whitespace_close_tag_fallback_with_depth_tracking() {
        let padded_schema = json!({
            "type": "object",
            "properties": {
                " pad ": {"type": "string"},
                "count": {"type": "integer"}
            },
            "additionalProperties": false
        });
        let raw = format!(
            "{TOK}< pad >val{TOK}</pad>\
             {TOK}<count>5{TOK}</count>"
        );
        assert_eq!(
            parse_with_parameters(padded_schema, &raw),
            json!({" pad ": "val", "count": 5})
        );

        let trimmed_schema = json!({
            "type": "object",
            "properties": {
                "pad": {
                    "type": "object",
                    "properties": {
                        "pad": {"type": "integer"},
                        "sibling": {"type": "string"}
                    }
                }
            }
        });
        let nested_raw = format!(
            "{TOK}< pad >{TOK}<pad>42{TOK}</pad>{TOK}<sibling>ok{TOK}</sibling>{TOK}</pad>"
        );
        assert_eq!(
            parse_with_parameters(trimmed_schema, &nested_raw),
            json!({"pad": {"pad": 42, "sibling": "ok"}})
        );
    }
}
