// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Map, Number, Value};
use std::borrow::Cow;
use uuid::Uuid;

use super::super::config::MiniMaxM3ParserConfig;
use super::super::{ToolDefinition, resolve_parameter_key};
use super::parsed_value::{coerce_integer_literal, raw_number_literal};
use super::response::{CalledFunction, ToolCallResponse, ToolCallType};

const MIN_PARTIAL_TOOL_CALL_START_LEN: usize = 3;

// Used by the streaming jail to detect a complete or split MiniMax M3 tool-call opener.
pub fn detect_tool_call_start_minimax_m3(chunk: &str, config: &MiniMaxM3ParserConfig) -> bool {
    let tool_call_start = tool_call_start(config);
    let invoke_start = invoke_start(config);

    for token in [tool_call_start.as_str(), invoke_start.as_str()] {
        if chunk.contains(token) || chunk_ends_with_partial_m3_marker(chunk, token) {
            return true;
        }
    }

    false
}

fn chunk_ends_with_partial_m3_marker(chunk: &str, marker: &str) -> bool {
    for (i, _) in marker.char_indices().skip(1) {
        if i < MIN_PARTIAL_TOOL_CALL_START_LEN {
            continue;
        }
        if chunk.ends_with(&marker[..i]) {
            return true;
        }
    }

    false
}

// Used by streaming jail to split the completed tool-call block from trailing content.
pub fn find_tool_call_end_position_minimax_m3(
    chunk: &str,
    config: &MiniMaxM3ParserConfig,
) -> usize {
    let tool_call_end = tool_call_end(config);
    chunk
        .find(tool_call_end.as_str())
        .map(|pos| pos + tool_call_end.len())
        .unwrap_or(chunk.len())
}

// Main entry point: strips normal prefix text and turns M3 tool markup into tool-call responses.
pub fn try_tool_call_parse_minimax_m3(
    message: &str,
    config: &MiniMaxM3ParserConfig,
    tools: Option<&[ToolDefinition]>,
) -> anyhow::Result<(Vec<ToolCallResponse>, Option<String>)> {
    let Some(start_pos) = message.find(tool_call_start(config).as_str()) else {
        if let Some(marker_idx) = first_orphan_minimax_m3_marker_index(message, config) {
            if let Some((prefix, calls)) = recover_orphan_invokes_in_span(message, config, tools)? {
                return Ok((calls, Some(prefix)));
            }
            return Ok((vec![], Some(message[..marker_idx].trim_end().to_string())));
        }
        return Ok((vec![], Some(message.to_string())));
    };

    let pre_block_span = &message[..start_pos];
    let (prefix, mut calls) = if let Some((prefix, recovered)) =
        recover_orphan_invokes_in_span(pre_block_span, config, tools)?
    {
        (prefix, recovered)
    } else if let Some(marker_idx) = first_orphan_minimax_m3_marker_index(pre_block_span, config) {
        (
            pre_block_span[..marker_idx].trim_end().to_string(),
            Vec::new(),
        )
    } else {
        (pre_block_span.to_string(), Vec::new())
    };

    let block_start = start_pos + tool_call_start(config).len();
    let tool_call_end = tool_call_end(config);
    let (block, complete) =
        if let Some(end_rel) = message[block_start..].find(tool_call_end.as_str()) {
            let block_end = block_start + end_rel;
            (&message[block_start..block_end], true)
        } else {
            (&message[block_start..], false)
        };

    if !complete && !config.allow_eof_recovery {
        return Ok((vec![], Some(prefix)));
    }

    calls.extend(parse_invokes(block, config, tools)?);
    Ok((calls, Some(prefix)))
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

    // Nested XML identifies an object, but does not choose among object variants.
    #[cfg(test)]
    fn object_child(&mut self, schema: &'a Value, tag: &str) -> Option<Cow<'a, Value>> {
        let mut matches = Vec::new();
        self.collect_object_children(schema, tag, &mut matches);
        if self.exhausted {
            None
        } else {
            matches.into_iter().next()
        }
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

    #[test]
    fn unquoted_invoke_names_reject_escaped_quotation() {
        for attrs in [
            r#"name=\"lookup\""#,
            r#"name=\'lookup\'"#,
            r#"name=lookup"bad"#,
            "name=lookup'bad",
        ] {
            assert_eq!(parse_invoke_name(attrs), None, "{attrs}");
        }
        for attrs in [
            r#"name="外部.lookup-v2""#,
            r#"name='外部.lookup-v2'"#,
            "name=外部.lookup-v2",
        ] {
            assert_eq!(
                parse_invoke_name(attrs).as_deref(),
                Some("外部.lookup-v2"),
                "{attrs}"
            );
        }
        assert_eq!(
            parse_invoke_name(r#"name="it's.valid""#).as_deref(),
            Some("it's.valid")
        );
    }

    fn recovery_config() -> MiniMaxM3ParserConfig {
        MiniMaxM3ParserConfig {
            allow_eof_recovery: true,
            ..Default::default()
        }
    }

    fn call_name_and_args(call: &ToolCallResponse) -> (String, Value) {
        (
            call.function.name.clone(),
            serde_json::from_str(&call.function.arguments).expect("valid JSON arguments"),
        )
    }

    #[test]
    fn literal_grep_pattern_null_stays_string_while_nullable_fields_become_null() {
        let tools = vec![ToolDefinition {
            name: "grep".into(),
            parameters: Some(serde_json::json!({
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"anyOf": [{"type": "string"}, {"type": "null"}]}
                }
            })),
            strict: Some(true),
        }];
        let input = concat!(
            "]<]minimax[>[<tool_call>",
            "]<]minimax[>[<invoke name=\"grep\">",
            "]<]minimax[>[<pattern>null]<]minimax[>[</pattern>",
            "]<]minimax[>[<path>null]<]minimax[>[</path>",
            "]<]minimax[>[</invoke>",
            "]<]minimax[>[</tool_call>"
        );
        let (calls, _) =
            try_tool_call_parse_minimax_m3(input, &MiniMaxM3ParserConfig::default(), Some(&tools))
                .unwrap();
        assert_eq!(calls.len(), 1);
        let (_, args) = call_name_and_args(&calls[0]);
        assert_eq!(args, serde_json::json!({"pattern": "null", "path": null}));
    }

    #[test]
    fn detect_tool_call_start_minimax_m3_rejects_short_suffix_false_positives() {
        let config = MiniMaxM3ParserConfig::default();

        assert!(!detect_tool_call_start_minimax_m3(
            "See reference [1]",
            &config
        ));
        assert!(!detect_tool_call_start_minimax_m3(
            "ordinary text ending in ]",
            &config
        ));
        assert!(!detect_tool_call_start_minimax_m3(
            "ordinary text ending in ]<",
            &config
        ));
        assert!(detect_tool_call_start_minimax_m3(
            "split opener ]<]",
            &config
        ));
        assert!(detect_tool_call_start_minimax_m3(
            "full opener ]<]minimax[>[<tool_call>",
            &config
        ));
        assert!(detect_tool_call_start_minimax_m3(
            "bare invoke ]<]minimax[>[<invoke",
            &config
        ));
        assert!(detect_tool_call_start_minimax_m3(
            "split bare invoke ]<]minimax[>[<inv",
            &config
        ));
    }

    #[test]
    fn recovers_complete_bare_invoke_without_outer_tool_call() {
        let config = recovery_config();
        let input = r#"prefix ]<]minimax[>[<invoke name="get_weather">
]<]minimax[>[<location>NYC]<]minimax[>[</location>
]<]minimax[>[</invoke>
]<]minimax[>[</invoke>"#;

        let (calls, normal_text) = try_tool_call_parse_minimax_m3(input, &config, None).unwrap();

        assert_eq!(normal_text.as_deref(), Some("prefix"));
        assert_eq!(calls.len(), 1);
        let (name, args) = call_name_and_args(&calls[0]);
        assert_eq!(name, "get_weather");
        assert_eq!(args["location"], "NYC");
    }

    #[test]
    fn non_recovery_path_strips_bare_invoke_without_claiming_call() {
        let config = MiniMaxM3ParserConfig::default();
        let input = r#"prefix ]<]minimax[>[<invoke name="get_weather">
]<]minimax[>[<location>NYC]<]minimax[>[</location>
]<]minimax[>[</invoke>"#;

        let (calls, normal_text) = try_tool_call_parse_minimax_m3(input, &config, None).unwrap();

        assert!(calls.is_empty());
        assert_eq!(normal_text.as_deref(), Some("prefix"));
    }

    #[test]
    fn strips_incomplete_bare_invoke_marker_tail() {
        let config = recovery_config();
        let input = r#"prefix ]<]minimax[>[<invoke name="get_weather">
]<]minimax[>[<location>NY"#;

        let (calls, normal_text) = try_tool_call_parse_minimax_m3(input, &config, None).unwrap();

        assert!(calls.is_empty());
        assert_eq!(normal_text.as_deref(), Some("prefix"));
    }

    #[test]
    fn parses_nested_arguments_with_custom_namespace_token() {
        let config = MiniMaxM3ParserConfig {
            namespace_token: "NS|".to_string(),
            ..recovery_config()
        };
        let input = r#"NS|<tool_call>
NS|<invoke name="create_order">
NS|<shipping>NS|<city>SingaporeNS|</city>NS|<zip>18956NS|</zip>NS|</shipping>
NS|</invoke>
NS|</tool_call>"#;
        let tools = vec![ToolDefinition {
            name: "create_order".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "shipping": {
                        "type": "object",
                        "properties": {
                            "city": { "type": "string" },
                            "zip": { "type": "integer" }
                        }
                    }
                }
            })),
            strict: None,
        }];

        let (calls, normal_text) =
            try_tool_call_parse_minimax_m3(input, &config, Some(&tools)).unwrap();

        assert_eq!(normal_text.as_deref(), Some(""));
        assert_eq!(calls.len(), 1);
        let (name, args) = call_name_and_args(&calls[0]);
        assert_eq!(name, "create_order");
        assert_eq!(args["shipping"]["city"], "Singapore");
        assert_eq!(args["shipping"]["zip"], 18956);
    }

    #[test]
    fn declared_array_type_wins_over_a_misplaced_enum() {
        // v1 already ignores the enum here; this guards it against drifting to v2's old intersection.
        let tok = "]<]minimax[>[";
        let tools = vec![ToolDefinition {
            name: "read".into(),
            parameters: Some(serde_json::json!({"type": "object", "properties": {
                "metrics": {
                    "type": "array", "items": {"type": "string"},
                    "enum": ["temperature", "humidity", "co2"]
                }
            }})),
            strict: None,
        }];
        let input = format!(
            "{tok}<tool_call>{tok}<invoke name=\"read\">{tok}<metrics>\
             {tok}<item>temperature{tok}</item>{tok}<item>humidity{tok}</item>{tok}</metrics>\
             {tok}</invoke>{tok}</tool_call>"
        );
        let (calls, _) =
            try_tool_call_parse_minimax_m3(&input, &MiniMaxM3ParserConfig::default(), Some(&tools))
                .unwrap();
        assert_eq!(calls.len(), 1);
        let (_, args) = call_name_and_args(&calls[0]);
        assert_eq!(
            args,
            serde_json::json!({"metrics": ["temperature", "humidity"]})
        );
    }

    #[test]
    fn pretty_printed_nested_array_has_no_spurious_whitespace_item() {
        let tok = "]<]minimax[>[";
        let tools = vec![ToolDefinition {
            name: "view".into(),
            parameters: Some(serde_json::json!({"type": "object", "properties": {
                "view_range": {"type": "array", "items": {"type": "integer"}}
            }})),
            strict: None,
        }];
        let input = format!(
            "{tok}<tool_call>\n{tok}<invoke name=\"view\">{tok}<view_range>\n\
             {tok}<item>1{tok}</item>\n{tok}<item>50{tok}</item>\n{tok}</view_range>\
             {tok}</invoke>\n{tok}</tool_call>"
        );
        let (calls, _) =
            try_tool_call_parse_minimax_m3(&input, &MiniMaxM3ParserConfig::default(), Some(&tools))
                .unwrap();
        assert_eq!(calls.len(), 1);
        let (_, args) = call_name_and_args(&calls[0]);
        assert_eq!(args, serde_json::json!({"view_range": [1, 50]}));
    }

    #[test]
    fn pretty_printed_nested_object_has_no_spurious_whitespace_text() {
        let tok = "]<]minimax[>[";
        let schema = serde_json::json!({"type": "object", "properties": {
            "depth": {"type": "integer"},
            "filter": {"type": "object", "properties": {"name": {"type": "string"}}}
        }});
        let raw = format!(
            "\n  {tok}<depth>2{tok}</depth>\n  {tok}<filter>\n    \
             {tok}<name>src{tok}</name>\n  {tok}</filter>\n"
        );
        assert_eq!(
            parse_nested_minimax_xml(
                &raw,
                Some(&schema),
                &schema,
                &MiniMaxM3ParserConfig::default()
            ),
            serde_json::json!({"depth": 2, "filter": {"name": "src"}})
        );
    }

    #[test]
    fn pretty_printed_nested_string_leaves_keep_whitespace() {
        let tok = "]<]minimax[>[";
        let schema = serde_json::json!({"type": "object", "properties": {
            "name": {"type": "string"},
            "sep": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}}
        }});
        // Whitespace-only leaves are values: the template emits `<sep>  </sep>` verbatim.
        let raw = format!(
            "\n{tok}<name>  src  {tok}</name>\n{tok}<sep>  {tok}</sep>\n{tok}<tags>\n\
             {tok}<item> a b {tok}</item>\n{tok}<item>\tc\n{tok}</item>\n\
             {tok}<item>\n{tok}</item>\n{tok}</tags>\n"
        );
        assert_eq!(
            parse_nested_minimax_xml(
                &raw,
                Some(&schema),
                &schema,
                &MiniMaxM3ParserConfig::default()
            ),
            serde_json::json!({"name": "  src  ", "sep": "  ", "tags": [" a b ", "\tc\n", "\n"]})
        );
        // A truncated value that ends after a start tag keeps that whitespace as the leaf.
        let config = MiniMaxM3ParserConfig::default();
        let raw = format!("{tok}<sep>  ");
        assert_eq!(
            parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
            serde_json::json!({"sep": "  "})
        );
    }

    #[test]
    fn null_coercion_respects_full_schema_constraints() {
        for (label, schema, expected) in [
            (
                "7-4",
                serde_json::json!({"type": ["string", "null"]}),
                serde_json::json!(null),
            ),
            (
                "7-4.anyof",
                serde_json::json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
                serde_json::json!(null),
            ),
            (
                "7-4.oneof",
                serde_json::json!({"oneOf": [{"type": "string"}, {"type": "null"}]}),
                serde_json::json!(null),
            ),
            (
                "7-4.nullable",
                serde_json::json!({"type": "string", "nullable": true}),
                serde_json::json!(null),
            ),
            (
                "7-4.const",
                serde_json::json!({"anyOf": [{"const": null}, {"type": "string"}]}),
                serde_json::json!(null),
            ),
            (
                "7-5",
                serde_json::json!({"type": "string"}),
                serde_json::json!("null"),
            ),
            (
                "7-5.union",
                serde_json::json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
                serde_json::json!("null"),
            ),
            (
                "7-5.sibling_anyof",
                serde_json::json!({"type": "string", "anyOf": [{"type": "string"}, {"type": "null"}]}),
                serde_json::json!("null"),
            ),
            (
                "7-5.sibling_oneof",
                serde_json::json!({"type": ["string", "null"], "oneOf": [{"type": "string"}, {"type": "integer"}]}),
                serde_json::json!("null"),
            ),
            (
                "7-5.untyped_branch",
                serde_json::json!({"type": "string", "anyOf": [{"minLength": 1}, {"type": "null"}]}),
                serde_json::json!("null"),
            ),
            (
                "7-5.const",
                serde_json::json!({"anyOf": [{"const": "null"}, {"type": "integer"}]}),
                serde_json::json!("null"),
            ),
            (
                "7-5.enum",
                serde_json::json!({"type": "string", "enum": ["null", null]}),
                serde_json::json!("null"),
            ),
            (
                "allof_string",
                serde_json::json!({"allOf": [{"type": ["string", "null"]}, {"type": "string"}]}),
                serde_json::json!("null"),
            ),
            (
                "const_string",
                serde_json::json!({"const": "null"}),
                serde_json::json!("null"),
            ),
            (
                "enum_string",
                serde_json::json!({"enum": ["null"]}),
                serde_json::json!("null"),
            ),
            (
                "const_null",
                serde_json::json!({"const": null}),
                serde_json::json!(null),
            ),
            (
                "enum_null",
                serde_json::json!({"enum": [null]}),
                serde_json::json!(null),
            ),
            (
                "const_intersection",
                serde_json::json!({"type": ["string", "null"], "const": "null"}),
                serde_json::json!("null"),
            ),
            (
                "oneof_overlap",
                serde_json::json!({"oneOf": [{"type": "null"}, {}]}),
                serde_json::json!("null"),
            ),
            (
                "not_null",
                serde_json::json!({"type": ["string", "null"], "not": {"type": "null"}}),
                serde_json::json!("null"),
            ),
        ] {
            let tools = vec![ToolDefinition {
                name: "get_weather".into(),
                parameters: Some(serde_json::json!({"type":"object","properties":{"city":schema}})),
                strict: None,
            }];
            let wire = "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[<city>null]<]minimax[>[</city>]<]minimax[>[</invoke>]<]minimax[>[</tool_call>";
            let (calls, _) = try_tool_call_parse_minimax_m3(
                wire,
                &MiniMaxM3ParserConfig::default(),
                Some(&tools),
            )
            .unwrap();
            assert_eq!(calls.len(), 1, "{label}");
            let args: serde_json::Value =
                serde_json::from_str(&calls[0].function.arguments).unwrap();
            assert_eq!(args["city"], expected, "{label}");
        }
    }

    #[test]
    fn nested_union_child_values_preserve_scalar_and_object_shapes() {
        let tok = "]<]minimax[>[";
        let config = MiniMaxM3ParserConfig::default();
        for union in ["anyOf", "oneOf"] {
            let schema = serde_json::json!({union: [
                {"type": "object", "properties": {
                    "mode": {"anyOf": [{"type": "string"}, {"type": "object"}]},
                    "after": {"type": ["object", "null"]},
                    "config": {"type": "object", "properties": {"enabled": {"type": "boolean"}}}
                }},
                {"type": "null"}
            ]});
            let raw = format!(
                "{tok}<mode>one{tok}</mode>{tok}<after>null{tok}</after>\
                 {tok}<config>{tok}<enabled>true{tok}</enabled>{tok}</config>"
            );
            assert_eq!(
                parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                serde_json::json!({"mode": "one", "after": null, "config": {"enabled": true}}),
                "{union}"
            );
        }
    }

    #[test]
    fn nested_union_object_types_and_ambiguity() {
        let tok = "]<]minimax[>[";
        let config = MiniMaxM3ParserConfig::default();
        // MOD2-167: nullable pagination and the object branch of the stress schema.
        for union in ["anyOf", "oneOf"] {
            let schema = serde_json::json!({union: [
                {"type":"object","properties":{"page":{"type":"integer","minimum":1},"per_page":{"type":"integer","minimum":1,"maximum":100}}},
                {"type":"null"}
            ]});
            let raw = format!("{tok}<page>2{tok}</page>{tok}<per_page>25{tok}</per_page>");
            assert_eq!(
                parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                serde_json::json!({"page":2,"per_page":25})
            );
            let object = serde_json::json!({"type":"object","properties":{"enabled":{"type":"boolean"},"mode":{"type":"string","enum":["one","two","three","four"]}},"required":["enabled"]});
            let schema = serde_json::json!({union:[{"type":"string"},{"type":"array","items":{"type":"string"},"maxItems":20},object]});
            let raw = format!("{tok}<enabled>true{tok}</enabled>{tok}<mode>one{tok}</mode>");
            assert_eq!(
                parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                serde_json::json!({"enabled":true,"mode":"one"})
            );
            // Literal-only and composed non-object branches cannot make the object ambiguous.
            for alternative in [
                serde_json::json!({"enum": [null]}),
                serde_json::json!({"const": null}),
                serde_json::json!({"enum": [null, "text", 2, []]}),
                serde_json::json!({"type": ["object", "null"], "const": null}),
                serde_json::json!({"allOf": [{"enum": [null]}, {}]}),
                serde_json::json!({"anyOf": [{"const": null}, {"type": "string"}]}),
                serde_json::json!(false),
            ] {
                let schema = serde_json::json!({union: [
                    {"type":"object","properties":{"page":{"type":"integer"}}}, alternative
                ]});
                let raw = format!("{tok}<page>2{tok}</page>");
                assert_eq!(
                    parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                    serde_json::json!({"page":2}),
                    "{union}: {alternative}"
                );
            }
            for alternative in [
                serde_json::json!({"type":"object"}),
                serde_json::json!({"enum":[null, {"value":"2"}]}),
                serde_json::json!({"const":{"value":"2"}}),
                serde_json::json!(true),
                serde_json::json!({}),
                serde_json::json!({"type":"object","properties":{"value":{"type":"string"}}}),
            ] {
                let schema = serde_json::json!({union:[{"type":"object","properties":{"value":{"type":"integer"}}}, alternative]});
                let raw = format!("{tok}<value>2{tok}</value>");
                assert_eq!(
                    parse_nested_minimax_xml(&raw, Some(&schema), &schema, &config),
                    serde_json::json!({"value":"2"})
                );
            }
        }
    }

    fn parse_with_parameters(parameters: Value, raw: &str) -> Value {
        let tools = vec![ToolDefinition {
            name: "f".into(),
            parameters: Some(parameters),
            strict: None,
        }];
        let parsed =
            parse_parameters("f", raw, &MiniMaxM3ParserConfig::default(), Some(&tools)).unwrap();
        Value::Object(parsed)
    }

    #[test]
    fn top_level_composed_parameters_keep_declared_types() {
        let tok = "]<]minimax[>[";
        let raw = format!(
            "{tok}<number>42{tok}</number>{tok}<ratio>0.5{tok}</ratio>\
             {tok}<flag>true{tok}</flag>{tok}<ids>[1, 2]{tok}</ids>\
             {tok}<name>42{tok}</name>{tok}<extra>7{tok}</extra>"
        );
        for union in ["oneOf", "anyOf", "allOf"] {
            let parameters = serde_json::json!({"type": "object", union: [
                {"properties": {
                    "number": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "flag": {"type": "boolean"},
                    "ids": {"type": "array", "items": {"type": "integer"}}
                }, "required": ["number"]},
                {"properties": {"name": {"type": "string"}}, "required": ["name"]}
            ]});
            assert_eq!(
                parse_with_parameters(parameters, &raw),
                serde_json::json!({
                    "number": 42, "ratio": 0.5, "flag": true, "ids": [1, 2],
                    "name": "42", "extra": "7"
                }),
                "{union}"
            );
        }
    }

    #[test]
    fn top_level_one_of_branches_type_scalars_and_item_arrays() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({"type": "object", "oneOf": [
            {"properties": {"number": {"type": "number"}}, "additionalProperties": false},
            {"properties": {"stringList": {"type": "array", "items": {"type": "string"}}},
             "additionalProperties": false},
            {"properties": {"numberList": {"type": "array", "items": {"type": "number"}}},
             "additionalProperties": false}
        ]});
        for (raw, expected) in [
            (
                format!("{tok}<number>42{tok}</number>"),
                serde_json::json!({"number": 42}),
            ),
            (
                format!(
                    "{tok}<stringList>{tok}<item>12{tok}</item>{tok}<item>34{tok}</item>{tok}</stringList>"
                ),
                serde_json::json!({"stringList": ["12", "34"]}),
            ),
            (
                format!(
                    "{tok}<numberList>{tok}<item>12{tok}</item>{tok}<item>34{tok}</item>{tok}</numberList>"
                ),
                serde_json::json!({"numberList": [12, 34]}),
            ),
        ] {
            assert_eq!(
                parse_with_parameters(parameters.clone(), &raw),
                expected,
                "{raw}"
            );
        }
    }

    #[test]
    fn top_level_composed_parameters_follow_nesting_and_refs() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({
            "$defs": {"Count": {"properties": {"count": {"type": "integer"}}}},
            "properties": {"label": {"type": "string"}},
            "allOf": [{"anyOf": [
                {"$ref": "#/$defs/Count"},
                {"properties": {"limits": {"type": "object", "properties": {
                    "max": {"type": "integer"}
                }}}}
            ]}]
        });
        let raw = format!(
            "{tok}<label>7{tok}</label>{tok}<count>3{tok}</count>\
             {tok}<limits>{tok}<max>10{tok}</max>{tok}</limits>"
        );
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            serde_json::json!({"label": "7", "count": 3, "limits": {"max": 10}})
        );
    }

    #[test]
    fn top_level_parameters_declared_by_several_variants_use_their_union() {
        let tok = "]<]minimax[>[";
        for (declarations, raw, expected) in [
            (
                [
                    serde_json::json!({"type": "integer"}),
                    serde_json::json!({"type": "boolean"}),
                ],
                "2",
                serde_json::json!(2),
            ),
            (
                [
                    serde_json::json!({"type": "integer"}),
                    serde_json::json!({"type": "string"}),
                ],
                "2",
                serde_json::json!("2"),
            ),
            (
                [
                    serde_json::json!({"type": "integer"}),
                    serde_json::json!({"type": "null"}),
                ],
                "null",
                serde_json::json!(null),
            ),
            (
                [
                    serde_json::json!({"type": "integer"}),
                    serde_json::json!({"type": "string"}),
                ],
                "null",
                serde_json::json!("null"),
            ),
        ] {
            let [first, second] = declarations;
            let parameters = serde_json::json!({"oneOf": [
                {"properties": {"value": first}},
                {"properties": {"value": second}}
            ]});
            let raw_value = format!("{tok}<value>{raw}{tok}</value>");
            assert_eq!(
                parse_with_parameters(parameters.clone(), &raw_value),
                serde_json::json!({"value": expected}),
                "{parameters}: {raw}"
            );
        }
    }

    #[test]
    fn root_and_all_of_parameters_take_precedence_over_variants() {
        let tok = "]<]minimax[>[";
        let variants = serde_json::json!([
            {"properties": {"value": {"type": "string"}}},
            {"properties": {"other": {"type": "string"}}}
        ]);
        let declaration = serde_json::json!({"properties": {"value": {"type": "integer"}}});
        let raw = format!("{tok}<value>2{tok}</value>");
        for parameters in [
            serde_json::json!({
                "properties": {"value": {"type": "integer"}},
                "oneOf": variants
            }),
            serde_json::json!({"allOf": [declaration], "anyOf": variants}),
        ] {
            assert_eq!(
                parse_with_parameters(parameters.clone(), &raw),
                serde_json::json!({"value": 2}),
                "{parameters}"
            );
        }
    }

    #[test]
    fn variants_omitting_a_parameter_keep_the_declared_type() {
        let tok = "]<]minimax[>[";
        let raw = format!("{tok}<kind>b{tok}</kind>{tok}<value>2{tok}</value>");
        for omitting in [
            serde_json::json!({"properties": {"kind": {"const": "b"}}}),
            serde_json::json!({
                "properties": {"kind": {"const": "b"}},
                "additionalProperties": true
            }),
            serde_json::json!({
                "properties": {"kind": {"const": "b"}},
                "additionalProperties": false
            }),
        ] {
            let parameters = serde_json::json!({"type": "object", "oneOf": [
                {"properties": {"kind": {"const": "a"}, "value": {"type": "integer"}}},
                omitting
            ]});
            assert_eq!(
                parse_with_parameters(parameters.clone(), &raw),
                serde_json::json!({"kind": "b", "value": 2}),
                "{parameters}"
            );
        }
    }

    #[test]
    fn variants_declaring_a_parameter_twice_keep_the_untyped_fallback() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({"oneOf": [
            {"allOf": [
                {"properties": {"value": {"type": ["integer", "null"]}}},
                {"properties": {"value": {"type": "integer"}}}
            ]},
            {"properties": {"value": {"type": "string"}}}
        ]});
        let nested_conjunction = serde_json::json!({"oneOf": [
            {"allOf": [
                {"anyOf": [{"properties": {"value": {"type": ["integer", "null"]}}}]},
                {"properties": {"value": {"type": "integer"}}}
            ]},
            {"properties": {"value": {"type": "string"}}}
        ]});
        for (parameters, raw, expected) in [
            (&parameters, "null", "null"),
            (&parameters, "2", "2"),
            (&nested_conjunction, "null", "null"),
        ] {
            assert_eq!(
                parse_with_parameters(
                    parameters.clone(),
                    &format!("{tok}<value>{raw}{tok}</value>")
                ),
                serde_json::json!({"value": expected}),
                "{raw}"
            );
        }

        let nested = serde_json::json!({"oneOf": [
            {"anyOf": [
                {"properties": {"value": {"type": "integer"}}},
                {"properties": {"value": {"type": "boolean"}}}
            ]},
            {"properties": {"other": {"type": "string"}}}
        ]});
        assert_eq!(
            parse_with_parameters(nested, &format!("{tok}<value>2{tok}</value>")),
            serde_json::json!({"value": 2})
        );
    }

    #[test]
    fn plain_parameter_maps_without_properties_stay_supported() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({"count": {"type": "integer"}});
        let raw = format!("{tok}<count>3{tok}</count>{tok}<other>4{tok}</other>");
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            serde_json::json!({"count": 3, "other": "4"})
        );
    }

    #[test]
    fn local_ref_object_argument_accepts_json_text() {
        let parameters = serde_json::json!({
            "$defs": {"Payload": {"type": "object"}},
            "properties": {"data": {"$ref": "#/$defs/Payload"}}
        });
        let tools = vec![ToolDefinition {
            name: "capture".into(),
            parameters: Some(parameters),
            strict: Some(true),
        }];
        let raw = "]<]minimax[>[<data>{\"input\":\"Alex\"}]<]minimax[>[</data>";
        let actual = parse_parameters(
            "capture",
            raw,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap();
        assert_eq!(
            Value::Object(actual),
            serde_json::json!({"data":{"input":"Alex"}})
        );
    }

    #[test]
    fn parameter_refs_handle_chains_escaped_names_and_unknown_targets() {
        let root = serde_json::json!({"$defs":{
            "alias":{"$ref":"#/$defs/a~1b~0c"},
            "a/b~c":{"type":"object"},
            "cycle":{"$ref":"#/$defs/cycle"},
            "cycle_a":{"$ref":"#/$defs/cycle_b"},
            "cycle_b":{"$ref":"#/$defs/cycle_a"},
            "broken":{"$ref":"#/$defs/missing"},
            "bad%":{"type":"integer"},
            "bad%0":{"type":"integer"},
            "bad%GG":{"type":"integer"}
        }});
        let chain = serde_json::json!({"$ref":"#/$defs/alias","description":"value"});
        assert_eq!(
            SchemaWalker::new(&root).resolve_ref(&chain).unwrap(),
            &serde_json::json!({"type":"object"})
        );
        for schema in [
            serde_json::json!({"$ref":"#/$defs/missing"}),
            serde_json::json!({"$ref":"https://example.test/schema"}),
            serde_json::json!({"$ref":"#/$defs/cycle"}),
            serde_json::json!({"$ref":"#/$defs/cycle_a"}),
            serde_json::json!({"$ref":"#/$defs/broken"}),
            serde_json::json!({"$ref":"#/$defs/bad%"}),
            serde_json::json!({"$ref":"#/$defs/bad%0"}),
            serde_json::json!({"$ref":"#/$defs/bad%GG"}),
            serde_json::json!({"$ref":"#/$defs/%FF"}),
            serde_json::json!({"$ref":"#/$defs/alias","type":"string"}),
        ] {
            assert_eq!(
                SchemaWalker::new(&root).resolve_ref(&schema).unwrap(),
                &schema
            );
        }
    }
    #[test]
    fn nested_parameter_refs_preserve_types() {
        let parameters = serde_json::json!({
            "$defs": {
                "Count": {"type": "integer"},
                "Enabled": {"type": "boolean"},
                "Counts": {"type": "array", "items": {"$ref": "#/$defs/Count"}},
                "Options": {"type": "object", "properties": {
                    "count": {"$ref": "#/$defs/Count"},
                    "enabled": {"$ref": "#/$defs/Enabled"},
                    "counts": {"$ref": "#/$defs/Counts"}
                }}
            },
            "properties": {"options": {"$ref": "#/$defs/Options"}}
        });
        let tools = vec![ToolDefinition {
            name: "capture".into(),
            parameters: Some(parameters),
            strict: None,
        }];
        let tok = "]<]minimax[>[";
        let raw = format!(
            "{tok}<options>{tok}<count>2{tok}</count>{tok}<enabled>true{tok}</enabled>\
             {tok}<counts>{tok}<item>3{tok}</item>{tok}</counts>{tok}</options>"
        );
        let actual = parse_parameters(
            "capture",
            &raw,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap();
        assert_eq!(
            Value::Object(actual),
            serde_json::json!({
                "options": {"count": 2, "enabled": true, "counts": [3]}
            })
        );
    }

    #[test]
    fn parameter_refs_decode_uri_fragments_once() {
        let root = serde_json::json!({"$defs": {
            "postal code": {"type": "integer"},
            "a/b~c": {"type": "boolean"},
            "café": {"type": "string"},
            "percent%20name": {"type": "array"}
        }});
        for (reference, expected) in [
            ("#/$defs/postal%20code", "integer"),
            ("#/$defs/a%7E1b%7e0c", "boolean"),
            ("#/$defs/caf%C3%A9", "string"),
            ("#/$defs/percent%2520name", "array"),
        ] {
            let schema = serde_json::json!({"$ref": reference});
            assert_eq!(
                SchemaWalker::new(&root).resolve_ref(&schema).unwrap(),
                &serde_json::json!({"type": expected}),
                "{reference}"
            );
        }
    }
    #[test]
    fn parameter_refs_follow_array_additional_property_and_union_schemas() {
        let definitions = serde_json::json!({
            "Count": {"type": "integer"},
            "Numbers": {"type": "array", "items": {"$ref": "#/$defs/Count"}},
            "Page": {"type": "object", "properties": {"count": {"$ref": "#/$defs/Count"}}},
            "Nothing": {"const": null}
        });
        let tok = "]<]minimax[>[";
        let count = format!("{tok}<count>2{tok}</count>");
        for (schema, body, expected) in [
            (
                serde_json::json!({"type": "object", "additionalProperties": {"$ref": "#/$defs/Count"}}),
                count.clone(),
                serde_json::json!({"count": 2}),
            ),
            (
                serde_json::json!({"type": "array", "items": {"$ref": "#/$defs/Page"}}),
                format!("{tok}<item>{count}{tok}</item>"),
                serde_json::json!([{"count": 2}]),
            ),
            (
                serde_json::json!({"anyOf": [{"$ref": "#/$defs/Page"}, {"$ref": "#/$defs/Nothing"}]}),
                count.clone(),
                serde_json::json!({"count": 2}),
            ),
            (
                serde_json::json!({"oneOf": [{"$ref": "#/$defs/Page"}, {"$ref": "#/$defs/Nothing"}]}),
                count.clone(),
                serde_json::json!({"count": 2}),
            ),
            (
                serde_json::json!({"anyOf": [{"$ref": "#/$defs/Page"}, {"type": "object"}]}),
                count,
                serde_json::json!({"count": "2"}),
            ),
            (
                serde_json::json!({"anyOf": [{"$ref": "#/$defs/Numbers"}, {"type": "null"}]}),
                format!("{tok}<item>2{tok}</item>"),
                serde_json::json!([2]),
            ),
            (
                serde_json::json!({"oneOf": [{"$ref": "#/$defs/Count"}, {"type": "null"}]}),
                "2".into(),
                serde_json::json!(2),
            ),
            (
                serde_json::json!({"$ref": "#/$defs/Count", "type": "string"}),
                "2".into(),
                serde_json::json!("2"),
            ),
        ] {
            let tools = vec![ToolDefinition {
                name: "capture".into(),
                parameters: Some(
                    serde_json::json!({"$defs": definitions, "properties": {"value": schema}}),
                ),
                strict: None,
            }];
            let raw = format!("{tok}<value>{body}{tok}</value>");
            let actual = parse_parameters(
                "capture",
                &raw,
                &MiniMaxM3ParserConfig::default(),
                Some(&tools),
            )
            .unwrap();
            assert_eq!(actual["value"], expected, "{schema}");
        }
    }

    #[test]
    fn parameter_refs_allow_finite_recursive_values_and_stop_composition_cycles() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({
            "$defs": {
                "Node": {"type": "object", "properties": {
                    "count": {"type": "integer"},
                    "child": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
                }},
                "Loop": {"anyOf": [{"$ref": "#/$defs/Loop"}]}
            },
            "properties": {"tree": {"$ref": "#/$defs/Node"}, "loop": {"$ref": "#/$defs/Loop"}}
        });
        let tools = vec![ToolDefinition {
            name: "capture".into(),
            parameters: Some(parameters),
            strict: None,
        }];
        let raw = format!(
            "{tok}<tree>{tok}<count>1{tok}</count>{tok}<child>{tok}<count>2{tok}</count>\
             {tok}<child>{tok}<count>3{tok}</count>{tok}</child>{tok}</child>{tok}</tree>\
             {tok}<loop>{tok}<count>4{tok}</count>{tok}</loop>"
        );
        let actual = parse_parameters(
            "capture",
            &raw,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap();
        assert_eq!(
            Value::Object(actual),
            serde_json::json!({
                "tree": {"count": 1, "child": {"count": 2, "child": {"count": 3}}},
                "loop": {"count": "4"}
            })
        );
        // A composed cycle may also occur while coercing a scalar, without any XML descent.
        for keyword in ["allOf", "anyOf", "oneOf", "not"] {
            let recursive = serde_json::json!({"$ref": "#/$defs/Loop"});
            let cycle = if keyword == "not" {
                recursive
            } else {
                serde_json::json!([recursive])
            };
            let root = serde_json::json!({"$defs": {"Loop": {keyword: cycle}}});
            let schema = serde_json::json!({"$ref": "#/$defs/Loop"});
            assert_eq!(
                convert_scalar_value("2", Some(&schema), &root),
                serde_json::json!("2")
            );
            let _ = convert_scalar_value("null", Some(&schema), &root);
        }
    }
    #[test]
    fn parameter_ref_expansion_is_bounded_and_preserves_uncertain_types() {
        let mut definitions = Map::new();
        definitions.insert("n0".into(), serde_json::json!({"type": "integer"}));
        for index in 1..=20 {
            let reference = serde_json::json!({"$ref": format!("#/$defs/n{}", index - 1)});
            definitions.insert(
                format!("n{index}"),
                serde_json::json!({"anyOf": [reference, reference]}),
            );
        }
        let root = serde_json::json!({"$defs": definitions});
        let schema = serde_json::json!({"$ref": "#/$defs/n20"});
        let mut walker = SchemaWalker::new(&root);
        assert!(!walker.has_type(Some(&schema), "string"));
        assert!(walker.exhausted);
        assert_eq!(walker.remaining_work, 0);
        // An inconclusive string lookup must not permit a later integer coercion.
        assert!(!walker.has_type(Some(&schema), "integer"));
        assert!(walker.may_describe_object(&schema));
        assert!(walker.object_child(&schema, "count").is_none());
        assert_eq!(
            convert_scalar_value("2", Some(&schema), &root),
            serde_json::json!("2")
        );
        assert_eq!(
            convert_scalar_value("null", Some(&schema), &root),
            serde_json::json!("null")
        );
    }

    #[test]
    fn parameter_ref_depth_and_chain_work_are_bounded() {
        for (composed, length) in [(true, MAX_SCHEMA_DEPTH + 1), (false, MAX_SCHEMA_WORK + 1)] {
            let mut definitions = Map::new();
            definitions.insert("n0".into(), serde_json::json!({"type": "integer"}));
            for index in 1..=length {
                let reference = serde_json::json!({"$ref": format!("#/$defs/n{}", index - 1)});
                let next = if composed {
                    serde_json::json!({"anyOf": [reference]})
                } else {
                    reference
                };
                definitions.insert(format!("n{index}"), next);
            }
            let root = serde_json::json!({"$defs": definitions});
            let schema = serde_json::json!({"$ref": format!("#/$defs/n{length}")});
            let mut walker = SchemaWalker::new(&root);
            assert!(!walker.has_type(Some(&schema), "integer"));
            assert!(walker.exhausted, "composed: {composed}");
            assert!(walker.path.is_empty());
            assert_eq!(
                convert_scalar_value("2", Some(&schema), &root),
                serde_json::json!("2")
            );
        }
    }

    #[test]
    fn property_level_all_of_enum_const_and_ref_siblings_preserve_types() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({
            "$defs": {
                "Count": {"type": "integer"},
                "Filter": {
                    "type": "object",
                    "properties": {"limit": {"type": "integer"}}
                }
            },
            "type": "object",
            "properties": {
                "days": {"allOf": [{"type": "integer"}, {"minimum": 1, "maximum": 7}]},
                "narrowed": {"allOf": [{"type": ["string", "integer"]}, {"type": "integer"}]},
                "enabled": {"allOf": [{"type": "boolean"}]},
                "scores": {"allOf": [{"type": "array"}, {"items": {"type": "integer"}}]},
                "nested": {
                    "allOf": [
                        {"type": "object", "properties": {"count": {"type": "integer"}}},
                        {"required": ["count"]}
                    ]
                },
                "level": {"enum": [1, 2, 3]},
                "always": {"const": true},
                "ref_min": {"$ref": "#/$defs/Count", "minimum": 1},
                "ref_obj": {"$ref": "#/$defs/Filter", "required": ["limit"]},
                "short_int": {"type": "int"}
            }
        });
        let raw = format!(
            "{tok}<days>3{tok}</days>\
             {tok}<narrowed>42{tok}</narrowed>\
             {tok}<enabled>true{tok}</enabled>\
             {tok}<scores>{tok}<item>10{tok}</item>{tok}<item>20{tok}</item>{tok}</scores>\
             {tok}<nested>{tok}<count>5{tok}</count>{tok}</nested>\
             {tok}<level>2{tok}</level>\
             {tok}<always>true{tok}</always>\
             {tok}<ref_min>9{tok}</ref_min>\
             {tok}<ref_obj>{tok}<limit>15{tok}</limit>{tok}</ref_obj>\
             {tok}<short_int>7{tok}</short_int>"
        );
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            serde_json::json!({
                "days": 3,
                "narrowed": 42,
                "enabled": true,
                "scores": [10, 20],
                "nested": {"count": 5},
                "level": 2,
                "always": true,
                "ref_min": 9,
                "ref_obj": {"limit": 15},
                "short_int": 7
            })
        );
    }

    #[test]
    fn top_level_all_of_merges_multiple_declarations_for_same_parameter() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({
            "type": "object",
            "allOf": [
                {"properties": {"days": {"minimum": 1, "maximum": 7}}},
                {"properties": {"days": {"type": "integer"}}}
            ]
        });
        let raw = format!("{tok}<days>3{tok}</days>");
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            serde_json::json!({"days": 3})
        );
    }

    #[test]
    fn mixed_numeric_enum_root_ref_nested_allof_and_ref_null_constraints() {
        let tok = "]<]minimax[>[";

        // 1. Mixed integer/float enum falls through to number for decimals.
        let params = serde_json::json!({
            "type": "object",
            "properties": {
                "step": {"enum": [0.5, 1, 2]},
                "narrow": {"type": ["string", "integer"], "enum": [1, 2]}
            }
        });
        assert_eq!(
            parse_with_parameters(
                params.clone(),
                &format!("{tok}<step>0.5{tok}</step>{tok}<narrow>2{tok}</narrow>")
            ),
            serde_json::json!({"step": 0.5, "narrow": 2})
        );
        assert_eq!(
            parse_with_parameters(params, &format!("{tok}<step>2{tok}</step>")),
            serde_json::json!({"step": 2})
        );

        // 2. Root-level `$ref` alongside `$defs` (Pydantic recursive model shape).
        let root_ref_params = serde_json::json!({
            "$ref": "#/$defs/Args",
            "$defs": {
                "Args": {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}}
                }
            }
        });
        assert_eq!(
            parse_with_parameters(root_ref_params, &format!("{tok}<count>4{tok}</count>")),
            serde_json::json!({"count": 4})
        );

        // 3. `$ref` with non-nullable sibling keeps literal `"null"` as string;
        //    `nullable: true` sibling allows JSON null.
        let ref_null_params = serde_json::json!({
            "$defs": {"Count": {"type": "integer"}},
            "type": "object",
            "properties": {
                "strict_ref": {"$ref": "#/$defs/Count", "minimum": 1},
                "nullable_ref": {"$ref": "#/$defs/Count", "nullable": true}
            }
        });
        assert_eq!(
            parse_with_parameters(
                ref_null_params,
                &format!(
                    "{tok}<strict_ref>null{tok}</strict_ref>{tok}<nullable_ref>null{tok}</nullable_ref>"
                )
            ),
            serde_json::json!({"strict_ref": "null", "nullable_ref": null})
        );

        // 4. Nested `allOf` and `$ref` + local annotation property merge declarations.
        let nested_params = serde_json::json!({
            "$defs": {
                "Filter": {
                    "type": "object",
                    "properties": {"limit": {"type": "integer"}}
                }
            },
            "type": "object",
            "properties": {
                "nested": {
                    "allOf": [
                        {"properties": {"n": {"minimum": 1}}},
                        {"properties": {"n": {"type": "integer"}}}
                    ]
                },
                "annotated_ref": {
                    "$ref": "#/$defs/Filter",
                    "properties": {"limit": {"description": "max items"}}
                }
            }
        });
        assert_eq!(
            parse_with_parameters(
                nested_params,
                &format!(
                    "{tok}<nested>{tok}<n>5{tok}</n>{tok}</nested>\
                     {tok}<annotated_ref>{tok}<limit>15{tok}</limit>{tok}</annotated_ref>"
                )
            ),
            serde_json::json!({"nested": {"n": 5}, "annotated_ref": {"limit": 15}})
        );

        // 5. Duplicate `allOf` property must not fall through into `additionalProperties`,
        //    and `allOf`/`$ref` array `items` merge rather than returning only the first.
        let dedup_and_array_params = serde_json::json!({
            "$defs": {"Ids": {"type": "array", "items": {"type": "integer"}}},
            "type": "object",
            "properties": {
                "dup": {
                    "allOf": [
                        {"properties": {"a": {"type": "integer"}}},
                        {"properties": {"a": {"type": "integer"}}, "additionalProperties": {"type": "string"}}
                    ]
                },
                "nums": {
                    "allOf": [
                        {"type": "array", "items": {"minimum": 1}},
                        {"items": {"type": "integer"}}
                    ]
                },
                "ref_ids": {
                    "$ref": "#/$defs/Ids",
                    "items": {"description": "id"}
                }
            }
        });
        assert_eq!(
            parse_with_parameters(
                dedup_and_array_params,
                &format!(
                    "{tok}<dup>{tok}<a>5{tok}</a>{tok}</dup>\
                     {tok}<nums>{tok}<item>7{tok}</item>{tok}</nums>\
                     {tok}<ref_ids>{tok}<item>9{tok}</item>{tok}</ref_ids>"
                )
            ),
            serde_json::json!({"dup": {"a": 5}, "nums": [7], "ref_ids": [9]})
        );
    }

    #[test]
    fn preserves_whitespace_and_newline_parameter_keys() {
        let tok = MiniMaxM3ParserConfig::default().namespace_token;
        let tools = vec![ToolDefinition {
            name: "emit".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    " pad ": {"type": "string"},
                    "a\nb": {"type": "string"}
                },
                "additionalProperties": false
            })),
            strict: None,
        }];
        let input = format!(
            "{tok}<tool_call>{tok}<invoke name=\"emit\">\
             {tok}< pad >spaced{tok}</ pad >\
             {tok}<a\nb>multiline{tok}</a\nb>\
             {tok}</invoke>{tok}</tool_call>"
        );
        for tool_opt in [Some(tools.as_slice()), None] {
            let (calls, _) =
                try_tool_call_parse_minimax_m3(&input, &MiniMaxM3ParserConfig::default(), tool_opt)
                    .unwrap();
            assert_eq!(calls.len(), 1);
            let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
            assert_eq!(
                args,
                serde_json::json!({" pad ": "spaced", "a\nb": "multiline"})
            );
        }

        // Sloppy `< query >...</ query >` falls back to `"query"` when `"query"` is declared.
        let sloppy_tools = vec![ToolDefinition {
            name: "search".to_string(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"query": {"type": "string"}}
            })),
            strict: None,
        }];
        let sloppy_input = format!(
            "{tok}<tool_call>{tok}<invoke name=\"search\">\
             {tok}< query >rust{tok}</ query >\
             {tok}</invoke>{tok}</tool_call>"
        );
        let (calls, _) = try_tool_call_parse_minimax_m3(
            &sloppy_input,
            &MiniMaxM3ParserConfig::default(),
            Some(&sloppy_tools),
        )
        .unwrap();
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args, serde_json::json!({"query": "rust"}));

        // Malformed attribute-bearing tag without matching close is still skipped.
        let malformed_input = format!(
            "{tok}<tool_call>{tok}<invoke name=\"emit\">\
             {tok}<foo bar=\"baz\">ignored{tok}</foo>\
             {tok}< pad >kept{tok}</ pad >\
             {tok}</invoke>{tok}</tool_call>"
        );
        let (calls, _) = try_tool_call_parse_minimax_m3(
            &malformed_input,
            &MiniMaxM3ParserConfig::default(),
            Some(&tools),
        )
        .unwrap();
        assert_eq!(calls.len(), 1);
        let args: Value = serde_json::from_str(&calls[0].function.arguments).unwrap();
        assert_eq!(args, serde_json::json!({" pad ": "kept"}));
    }

    #[test]
    fn depth_tracks_same_name_nested_fields_without_hoisting_siblings() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({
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
            "{tok}<data>\
             {tok}<data>inner{tok}</data>\
             {tok}<data_extra>7{tok}</data_extra>\
             {tok}<status>200{tok}</status>\
             {tok}</data>"
        );
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            serde_json::json!({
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
        let tok = "]<]minimax[>[";
        let scalar_params = serde_json::json!({
            "type": "object",
            "properties": {
                "item": {
                    "type": "array",
                    "items": {"type": "integer"}
                }
            }
        });
        let scalar_raw = format!(
            "{tok}<item>\
             {tok}<item>10{tok}</item>\
             {tok}<item>20{tok}</item>\
             {tok}<item>30{tok}</item>\
             {tok}</item>"
        );
        assert_eq!(
            parse_with_parameters(scalar_params, &scalar_raw),
            serde_json::json!({"item": [10, 20, 30]})
        );

        let object_params = serde_json::json!({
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
            "{tok}<item>\
             {tok}<item>{tok}<id>1{tok}</id>{tok}<label>a{tok}</label>{tok}</item>\
             {tok}<item>{tok}<id>2{tok}</id>{tok}<label>b{tok}</label>{tok}</item>\
             {tok}<item>{tok}<id>3{tok}</id>{tok}<label>c{tok}</label>{tok}</item>\
             {tok}</item>"
        );
        assert_eq!(
            parse_with_parameters(object_params, &object_raw),
            serde_json::json!({
                "item": [
                    {"id": 1, "label": "a"},
                    {"id": 2, "label": "b"},
                    {"id": 3, "label": "c"}
                ]
            })
        );
    }

    #[test]
    fn positional_tuple_typing_for_prefix_items_and_draft07_items() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({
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
            "{tok}<prefix_capped>{tok}<item>ok{tok}</item>{tok}<item>42{tok}</item>{tok}</prefix_capped>\
             {tok}<prefix_with_tail>{tok}<item>ok{tok}</item>{tok}<item>42{tok}</item>{tok}<item>true{tok}</item>{tok}<item>false{tok}</item>{tok}</prefix_with_tail>\
             {tok}<draft07_tuple>{tok}<item>london{tok}</item>{tok}<item>2026{tok}</item>{tok}<item>true{tok}</item>{tok}</draft07_tuple>"
        );
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            serde_json::json!({
                "prefix_capped": ["ok", 42],
                "prefix_with_tail": ["ok", 42, true, false],
                "draft07_tuple": ["london", 2026, true]
            })
        );
    }

    #[test]
    fn object_valued_enum_and_const_coerce_nested_scalars() {
        let tok = "]<]minimax[>[";
        let parameters = serde_json::json!({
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
            "{tok}<from_enum>{tok}<code>1{tok}</code>{tok}<version>2{tok}</version>{tok}<tag>alpha{tok}</tag>{tok}</from_enum>\
             {tok}<from_const>{tok}<code>1{tok}</code>{tok}<meta>{tok}<version>2{tok}</version>{tok}<enabled>true{tok}</enabled>{tok}</meta>{tok}</from_const>\
             {tok}<nullable_enum>{tok}<code>9{tok}</code>{tok}<ratio>0.5{tok}</ratio>{tok}</nullable_enum>"
        );
        assert_eq!(
            parse_with_parameters(parameters, &raw),
            serde_json::json!({
                "from_enum": {"code": 1, "version": 2, "tag": "alpha"},
                "from_const": {"code": 1, "meta": {"version": 2, "enabled": true}},
                "nullable_enum": {"code": 9, "ratio": 0.5}
            })
        );
    }

    #[test]
    fn asymmetric_whitespace_close_tag_fallback_with_depth_tracking() {
        let tok = "]<]minimax[>[";
        let padded_schema = serde_json::json!({
            "type": "object",
            "properties": {
                " pad ": {"type": "string"},
                "count": {"type": "integer"}
            },
            "additionalProperties": false
        });
        let raw = format!(
            "{tok}< pad >val{tok}</pad>\
             {tok}<count>5{tok}</count>"
        );
        assert_eq!(
            parse_with_parameters(padded_schema, &raw),
            serde_json::json!({" pad ": "val", "count": 5})
        );

        // Trimmed schema key also works with asymmetric `< pad >val</pad>`.
        let trimmed_schema = serde_json::json!({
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
            "{tok}< pad >{tok}<pad>42{tok}</pad>{tok}<sibling>ok{tok}</sibling>{tok}</pad>"
        );
        assert_eq!(
            parse_with_parameters(trimmed_schema, &nested_raw),
            serde_json::json!({"pad": {"pad": 42, "sibling": "ok"}})
        );
    }
}
