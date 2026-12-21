// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::Value;

pub mod config;
pub mod dsml;
pub mod gemma4;
pub mod harmony;
pub mod inkling;
pub mod jail;
pub mod json;
pub mod parsers;
pub mod pythonic;
pub mod response;
pub(crate) mod schema;
pub mod structural_tag;
#[cfg(test)]
pub mod tests;
pub mod tools;
pub mod xml;
pub mod xtml;

/// Represents a tool definition with function schema.
#[derive(Debug, Clone)]
pub struct ToolDefinition {
    pub name: String,
    pub parameters: Option<Value>,
    pub strict: Option<bool>,
}

/// Tool choice policy used by parser-side tool-call helpers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    None,
    Auto,
    Required,
    Named(String),
}

/// Returns whether `function_name` declares `key` in its parameter schema
/// (directly in `properties` or via `$ref`, `allOf`, `anyOf`, `oneOf`,
/// `if`/`then`/`else`, `dependentSchemas`, `required`, or object `const`/`enum`).
pub(crate) fn tool_declares_parameter(
    tools: Option<&[ToolDefinition]>,
    function_name: &str,
    key: &str,
) -> bool {
    tools
        .and_then(|tools| tools.iter().find(|t| t.name == function_name))
        .and_then(|tool| tool.parameters.as_ref())
        .is_some_and(|params| schema::schema_declares_property(params, key))
}

/// Resolve a raw parameter key against declared schema properties.
///
/// Preserves exact untrimmed keys (including leading/trailing whitespace or newlines)
/// whenever they match a declared property or when no schema declares a trimmed
/// alternative. Falls back to `.trim()` only when the untrimmed key is not declared
/// and the trimmed key is declared, so sloppy unguided outputs like
/// `<arg_key> query </arg_key>` for `"query"` still resolve cleanly.
pub(crate) fn resolve_parameter_key(raw: &str, is_declared: impl Fn(&str) -> bool) -> &str {
    if raw.is_empty() {
        return "";
    }
    if is_declared(raw) {
        return raw;
    }
    let trimmed = raw.trim();
    if !trimmed.is_empty() && is_declared(trimmed) {
        return trimmed;
    }
    if trimmed.is_empty() { "" } else { raw }
}

/// Resolve a raw XML parameter name header (either quoted like `" pad "` or
/// unquoted like ` pad `) against declared schema properties.
pub(crate) fn resolve_xml_parameter_key(raw: &str, is_declared: impl Fn(&str) -> bool) -> &str {
    if raw.is_empty() {
        return "";
    }
    if is_declared(raw) {
        return raw;
    }
    let trimmed = raw.trim();
    if trimmed.len() >= 2
        && ((trimmed.starts_with('"') && trimmed.ends_with('"'))
            || (trimmed.starts_with('\'') && trimmed.ends_with('\'')))
    {
        let unquoted = &trimmed[1..trimmed.len() - 1];
        return resolve_parameter_key(unquoted, is_declared);
    }
    resolve_parameter_key(raw, is_declared)
}

// Re-export main types and functions for convenience
pub use config::{
    JsonParserConfig, KimiK2ParserConfig, KimiK3ParserConfig, MiniMaxM3ParserConfig, ParserConfig,
    ToolCallConfig, XmlParserConfig,
};
pub use dsml::try_tool_call_parse_dsml;
pub use gemma4::try_tool_call_parse_gemma4;
pub use harmony::parse_tool_calls_harmony_complete;
pub use json::try_tool_call_parse_json;
pub use parsers::{
    detect_and_parse_tool_call, detect_tool_call_start, find_tool_call_end_position,
    try_tool_call_parse,
};
pub use pythonic::try_tool_call_parse_pythonic;
pub use response::{
    CalledFunction, CalledFunctionStream, ToolCallResponse, ToolCallResponseChunk, ToolCallType,
};
pub use structural_tag::{
    DsmlToolCallsConfig, StructuralTagBuilder, StructuralTagSchemaMode, TOOL_NAME_PLACEHOLDER,
    ToolCallFormatBuildContext, TriggeredTagsConfig,
};
#[allow(deprecated)]
pub use tools::try_tool_call_parse_aggregate_stream_finalize;
pub use tools::{
    try_tool_call_parse_aggregate, try_tool_call_parse_aggregate_finalize,
    try_tool_call_parse_stream,
};
pub use xml::try_tool_call_parse_kimi_k2;
pub use xml::try_tool_call_parse_xml;
pub use xtml::try_tool_call_parse_kimi_k3;
