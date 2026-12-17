// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub mod debug;
pub mod dsml;
pub mod gemma4;
pub mod glm47;
pub mod harmony;
mod harmony_grammar;
mod harmony_recovery;
pub mod kimi_k2;
pub mod kimi_k3;
pub mod minimax_m2;
pub mod minimax_m3;
pub mod muse_glimmer;
pub mod qwen3_coder;
mod registry;
/// Shared marker-scan core. Crate-visible because `crate::unified` builds on the
/// same scanner rather than reimplementing marker handling.
pub(crate) mod scan;
pub mod traits;
/// Vendored batch extraction copied from v1 so v2 is standalone (see module docs).
mod v1core;
#[cfg(test)]
mod zdr_log_tests;

// Vendored types that surface in the public streaming API.
pub use v1core::{CalledFunctionStream, ToolCallResponseChunk, ToolCallType};

pub use registry::{
    REGISTERED_FAMILIES, create_tool_parser_for_family, structural_tag_builder_for_family,
};

/// Returns whether `function_name` declares `key` in its schema `properties`.
pub(crate) fn tool_declares_parameter(
    tools: &[traits::Tool],
    function_name: &str,
    key: &str,
) -> bool {
    tools
        .iter()
        .find(|tool| tool.name == function_name)
        .and_then(|tool| tool.parameters.get("properties"))
        .and_then(serde_json::Value::as_object)
        .is_some_and(|props| props.contains_key(key))
}

/// Returns whether `function_name` declares `key` in its v1core `ToolDefinition` schema.
pub(crate) fn v1_tool_declares_parameter(
    tools: Option<&[v1core::ToolDefinition]>,
    function_name: &str,
    key: &str,
) -> bool {
    tools
        .and_then(|tools| tools.iter().find(|tool| tool.name == function_name))
        .and_then(|tool| tool.parameters.as_ref())
        .and_then(|params| {
            params
                .get("properties")
                .and_then(serde_json::Value::as_object)
                .or_else(|| params.as_object())
        })
        .is_some_and(|props| props.contains_key(key))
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
