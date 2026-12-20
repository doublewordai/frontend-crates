// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming XML-ish tool-call parser for MiniMax-M3.
//!
//! MiniMax-M3 prefixes every tag with the namespace token `]<]minimax[>[` and
//! names parameters by their TAG (not a `name=` attribute):
//!   `]<]minimax[>[<tool_call>
//!    ]<]minimax[>[<invoke name="NAME">
//!    ]<]minimax[>[<KEY>value]<]minimax[>[</KEY>
//!    ]<]minimax[>[</invoke>
//!    ]<]minimax[>[</tool_call>`
//! plus a bare `]<]minimax[>[<invoke ...>...</invoke>` back-off form when the
//! outer wrapper is absent.
//!
//! The streaming concern (buffering, chunk-split marker safety, normal_text
//! suppression) is owned by the shared [`scan::WrappedBlockScanner`]; all
//! three markers begin with the namespace token, so the shared holdback also
//! retains a split `]<]minimax[>[` run. The per-invoke value typing is
//! delegated to the v1 batch parser `try_tool_call_parse_minimax_m3` driven by
//! the same config `dynamo_parsers` uses for batch parsing, so a streamed call
//! matches exactly what the batch parser produces. Arguments are re-serialized
//! in source parameter-tag order because the v1 parser builds them from a
//! `HashMap` whose key order is non-deterministic.

use crate::tool_calling::scan::{
    BareRecoveryLatch, InvokeEmitter, InvokeLatch, WrappedBlockScanner, WrappedBlockSpec,
    reorder_arguments,
};
use crate::tool_calling::v1core::{
    MiniMaxM3ParserConfig, ToolDefinition, minimax_m3_tool_declares_parameter,
    try_tool_call_parse_minimax_m3,
};

use crate::tool_calling::resolve_parameter_key;
use crate::tool_calling::traits::{Tool, ToolCallDelta, ToolParseResult, ToolParser};

/// The namespace token emitted before every M3 tag.
const NS: &str = "]<]minimax[>[";
const BLOCK_START: &str = "]<]minimax[>[<tool_call>";
const BLOCK_END: &str = "]<]minimax[>[</tool_call>";
/// Bare `<invoke` (no trailing `>`): matches both `<invoke name="...">` and the
/// malformed nameless `<invoke>` (whose parse yields no call and is dropped).
const FUNCTION_START: &str = "]<]minimax[>[<invoke";
const FUNCTION_END: &str = "]<]minimax[>[</invoke>";

fn spec() -> WrappedBlockSpec {
    WrappedBlockSpec {
        family: "minimax_m3",
        block_starts: vec![BLOCK_START.to_string()],
        block_ends: vec![BLOCK_END.to_string()],
        invoke_start: FUNCTION_START.to_string(),
        invoke_end: FUNCTION_END.to_string(),
        orphan_markers: vec![BLOCK_END.to_string()],
        // BLOCK_END is held back too: after a bare-invoke recovery latches
        // suppression, a split closing marker must be retained whole so the
        // orphan-close path (which clears the latch) can match it.
        holdback_markers: vec![
            BLOCK_START.to_string(),
            FUNCTION_START.to_string(),
            BLOCK_END.to_string(),
        ],
        bare_recovery_latch: BareRecoveryLatch::Set,
        invoke_latch: InvokeLatch::IfEmitted,
        drop_invoke_crossing_block_end: false,
        // Every wrapped family's markers are special tokens today.
        preserve_special_tokens: true,
        ..Default::default()
    }
}

/// Value-typing hook: wraps one complete invoke run in the M3 `<tool_call>`
/// block so the v1 parser takes its normal wrapped path, then re-orders the
/// arguments to source parameter-tag order.
struct M3Emitter {
    config: MiniMaxM3ParserConfig,
    tools: Vec<ToolDefinition>,
}

impl InvokeEmitter for M3Emitter {
    fn parse_invoke(
        &mut self,
        invoke: &str,
        tool_index: usize,
    ) -> anyhow::Result<Option<ToolCallDelta>> {
        let wrapped = format!("{BLOCK_START}{invoke}{BLOCK_END}");
        let tools_opt = (!self.tools.is_empty()).then_some(self.tools.as_slice());
        let (calls, _content) = try_tool_call_parse_minimax_m3(&wrapped, &self.config, tools_opt)?;
        let Some(call) = calls.into_iter().next() else {
            return Ok(None);
        };
        let arguments = reorder_arguments(
            &call.function.arguments,
            &source_parameter_order(invoke, &call.function.name, &self.tools),
        );
        Ok(Some(ToolCallDelta {
            tool_index,
            name: Some(call.function.name),
            arguments,
            complete: true,
        }))
    }
}

/// Stream parser for MiniMax-M3 tool calls.
pub struct MiniMaxM3ToolStreamParser {
    scanner: WrappedBlockScanner<M3Emitter>,
}

impl MiniMaxM3ToolStreamParser {
    pub fn new(tools: &[Tool]) -> Self {
        Self {
            scanner: WrappedBlockScanner::new(
                spec(),
                M3Emitter {
                    // Identical to `dynamo_parsers`' batch config so the streamed
                    // value typing matches the v1 batch parser exactly.
                    config: MiniMaxM3ParserConfig::default(),
                    tools: tools.iter().map(ToolDefinition::from).collect(),
                },
            ),
        }
    }
}

impl ToolParser for MiniMaxM3ToolStreamParser {
    fn create(tools: &[Tool]) -> anyhow::Result<Box<dyn ToolParser>>
    where
        Self: Sized + 'static,
    {
        Ok(Box::new(Self::new(tools)))
    }

    fn preserve_special_tokens(&self) -> bool {
        self.scanner.preserve_special_tokens()
    }

    fn push(&mut self, chunk: &str) -> anyhow::Result<ToolParseResult> {
        self.scanner.push(chunk)
    }

    fn finish(&mut self) -> anyhow::Result<ToolParseResult> {
        self.scanner.finish()
    }
}

fn is_invoke_open_tag(after_lt: &str) -> bool {
    after_lt
        .strip_prefix("invoke")
        .is_some_and(|tail| tail.starts_with('>') || tail.starts_with(char::is_whitespace))
}

fn is_invoke_close_tag(closer: &str) -> bool {
    closer
        .strip_prefix("invoke")
        .is_some_and(|tail| tail.trim_start().starts_with('>'))
}

/// TOP-LEVEL parameter tag names in the order they appear in an invoke run.
///
/// M3 names parameters by their tag (`]<]minimax[>[<location>value...`), and
/// values may nest further namespaced tags (arrays/objects — batch cases
/// 7.d/7.e), so the scan tracks tag depth and records only the depth-0 openers
/// inside the invoke body; nested tag names never shadow a top-level key.
fn source_parameter_order(
    function: &str,
    function_name: &str,
    tools: &[ToolDefinition],
) -> Vec<String> {
    let mut names = Vec::new();
    let mut depth: usize = 0;
    let mut cursor = 0;
    while let Some(rel) = function[cursor..].find(NS) {
        let tag_start = cursor + rel + NS.len();
        let rest = &function[tag_start..];
        let Some(after_lt) = rest.strip_prefix('<') else {
            cursor = tag_start;
            continue;
        };
        if let Some(closer) = after_lt.strip_prefix('/') {
            // `</invoke>` closes the run; any other closer pops one level (clamped at 0).
            if !is_invoke_close_tag(closer) {
                depth = depth.saturating_sub(1);
            }
            cursor = tag_start + 1;
            continue;
        }
        if is_invoke_open_tag(after_lt) {
            cursor = tag_start + 1;
            continue;
        }
        let Some(name_end) = after_lt.find('>') else {
            break;
        };
        let name = resolve_parameter_key(&after_lt[..name_end], |key| {
            minimax_m3_tool_declares_parameter(Some(tools), function_name, key)
        });
        if !name.is_empty() {
            if depth == 0 {
                names.push(name.to_string());
            }
            depth += 1;
        }
        cursor = tag_start + 1 + name_end + 1;
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weather_tools() -> Vec<Tool> {
        vec![Tool {
            name: "get_weather".to_string(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": { "location": { "type": "string" } }
            }),
            strict: None,
        }]
    }

    fn parse_chunks(tools: &[Tool], chunks: &[&str]) -> ToolParseResult {
        let mut parser = MiniMaxM3ToolStreamParser::new(tools);
        let mut out = ToolParseResult::default();
        for chunk in chunks {
            out.append(parser.push(chunk).expect("push"));
        }
        out.append(parser.finish().expect("finish"));
        out
    }

    #[test]
    fn emits_complete_call_on_close() {
        let out = parse_chunks(
            &weather_tools(),
            &[
                "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">",
                "\n]<]minimax[>[<location>",
                "NYC]<]minimax[>[</location>\n]<]minimax[>[</invoke>",
                "\n]<]minimax[>[</tool_call>",
            ],
        );
        assert_eq!(out.normal_text, "");
        let merged = out.coalesce_calls();
        assert_eq!(merged.calls.len(), 1);
        assert_eq!(merged.calls[0].tool_index, 0);
        assert_eq!(merged.calls[0].name.as_deref(), Some("get_weather"));
        assert_eq!(merged.calls[0].arguments, r#"{"location":"NYC"}"#);
    }

    #[test]
    fn preserves_prefix_and_trailing_text() {
        // 8.c: prefix before the block AND narration after the close both flow
        // into normal_text verbatim; the block markup is suppressed.
        let out = parse_chunks(
            &weather_tools(),
            &[
                "I will check the weather. ]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">",
                "\n]<]minimax[>[<location>NYC]<]minimax[>[</location>\n]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
                " Let me know if you need more.",
            ],
        );
        assert_eq!(
            out.normal_text,
            "I will check the weather.  Let me know if you need more."
        );
        assert_eq!(out.coalesce_calls().calls.len(), 1);
    }

    #[test]
    fn suppresses_in_block_narration_between_invokes() {
        // 8.d: prose INSIDE the block between two invokes is part of the markup
        // block and is dropped, matching the v1 batch parser.
        let out = parse_chunks(
            &weather_tools(),
            &[
                "I will check both cities. ]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">\n]<]minimax[>[<location>NYC]<]minimax[>[</location>\n]<]minimax[>[</invoke>",
                "\nThen check LA.\n]<]minimax[>[<invoke name=\"get_weather\">\n]<]minimax[>[<location>LA]<]minimax[>[</location>\n]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            ],
        );
        assert_eq!(out.normal_text, "I will check both cities. ");
        let merged = out.coalesce_calls();
        assert_eq!(merged.calls.len(), 2);
        assert_eq!(merged.calls[0].arguments, r#"{"location":"NYC"}"#);
        assert_eq!(merged.calls[1].arguments, r#"{"location":"LA"}"#);
    }

    #[test]
    fn recovers_bare_invoke_without_wrapper() {
        // 5.g-shaped: prose + bare invoke (no `<tool_call>` opener) + orphan close.
        let out = parse_chunks(
            &weather_tools(),
            &[
                "I will check that. ]<]minimax[>[<invoke name=\"get_weather\">\n]<]minimax[>[<location>NYC]<]minimax[>[</location>\n]<]minimax[>[</invoke>",
                "\n]<]minimax[>[</tool_call>",
            ],
        );
        assert_eq!(out.normal_text, "I will check that. ");
        let merged = out.coalesce_calls();
        assert_eq!(merged.calls.len(), 1);
        assert_eq!(merged.calls[0].arguments, r#"{"location":"NYC"}"#);
    }

    #[test]
    fn holds_back_split_orphan_close_after_bare_invoke() {
        // 5.g-shaped, but the orphan `BLOCK_END` close is split across two chunk
        // boundaries while `suppress_normal_text` is latched by the bare-invoke
        // recovery. The split close must be held back whole so the orphan-close
        // path can consume it and clear the latch; otherwise its remainder is
        // unrecognizable, suppression stays on, and the trailing prose is dropped.
        let out = parse_chunks(
            &weather_tools(),
            &[
                "I will check that. ]<]minimax[>[<invoke name=\"get_weather\">\n]<]minimax[>[<location>NYC]<]minimax[>[</location>\n]<]minimax[>[</invoke>\n]<]minimax",
                "[>[</tool",
                "_call>Here is the weather.",
            ],
        );
        // The close marker never leaks, and the trailing prose survives.
        assert_eq!(out.normal_text, "I will check that. Here is the weather.");
        assert!(!out.normal_text.contains("tool_call"));
        assert!(!out.normal_text.contains("minimax"));
        let merged = out.coalesce_calls();
        assert_eq!(merged.calls.len(), 1);
        assert_eq!(merged.calls[0].arguments, r#"{"location":"NYC"}"#);
    }

    #[test]
    fn suppresses_incomplete_invoke_at_eof() {
        // 5.c: block start + invoke truncated mid-value never leaks.
        let out = parse_chunks(
            &weather_tools(),
            &[
                "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">",
                "\n]<]minimax[>[<location>NY",
            ],
        );
        assert_eq!(out.normal_text, "");
        assert!(out.calls.is_empty());
    }

    #[test]
    fn holds_back_split_namespace_token() {
        // A chunk boundary inside the namespace token must not leak its prefix.
        let out = parse_chunks(
            &weather_tools(),
            &[
                "text before ]<]mini",
                "max[>[<tool_call>\n]<]minimax[>[<invoke name=\"get_weather\">\n]<]minimax[>[<location>NYC]<]minimax[>[</location>\n]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            ],
        );
        assert_eq!(out.normal_text, "text before ");
        assert_eq!(out.coalesce_calls().calls.len(), 1);
    }

    #[test]
    fn preserves_source_parameter_order_and_types() {
        // 7.a-shaped: multiple typed parameters keep model-emitted order.
        let tools = vec![Tool {
            name: "book_flight".to_string(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "destination": { "type": "string" },
                    "passengers": { "type": "integer" },
                    "first_class": { "type": "boolean" }
                }
            }),
            strict: None,
        }];
        let out = parse_chunks(
            &tools,
            &[
                "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"book_flight\">",
                "\n]<]minimax[>[<destination>Paris]<]minimax[>[</destination>",
                "\n]<]minimax[>[<passengers>2]<]minimax[>[</passengers>",
                "\n]<]minimax[>[<first_class>true]<]minimax[>[</first_class>",
                "\n]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            ],
        );
        let merged = out.coalesce_calls();
        assert_eq!(merged.calls.len(), 1);
        assert_eq!(
            merged.calls[0].arguments,
            r#"{"destination":"Paris","passengers":2,"first_class":true}"#
        );
    }

    #[test]
    fn nested_value_tags_do_not_shadow_top_level_order() {
        // 7.d-shaped: nested array/object tags inside a value must not be taken
        // for top-level parameter names when re-ordering.
        let tools = vec![Tool {
            name: "process_data".to_string(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "items": { "type": "array", "items": { "type": "integer" } },
                    "config": { "type": "object" }
                }
            }),
            strict: None,
        }];
        let out = parse_chunks(
            &tools,
            &[
                "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"process_data\">",
                "\n]<]minimax[>[<items>]<]minimax[>[<item>1]<]minimax[>[</item>]<]minimax[>[<item>2]<]minimax[>[</item>]<]minimax[>[</items>",
                "\n]<]minimax[>[<config>]<]minimax[>[<mode>fast]<]minimax[>[</mode>]<]minimax[>[</config>",
                "\n]<]minimax[>[</invoke>\n]<]minimax[>[</tool_call>",
            ],
        );
        let merged = out.coalesce_calls();
        assert_eq!(merged.calls.len(), 1);
        let args: serde_json::Value = serde_json::from_str(&merged.calls[0].arguments).unwrap();
        assert_eq!(args["items"], serde_json::json!([1, 2]));
        assert_eq!(args["config"]["mode"], "fast");
        // Top-level order: items before config.
        assert!(
            merged.calls[0].arguments.find("\"items\"").unwrap()
                < merged.calls[0].arguments.find("\"config\"").unwrap()
        );
    }

    #[test]
    fn preserves_whitespace_and_newline_parameter_keys_streaming() {
        let tools = vec![Tool {
            name: "emit".into(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    " pad ": {"type": "string"},
                    "a\nb": {"type": "string"}
                },
                "additionalProperties": false
            }),
            strict: None,
        }];
        let chunks = [
            "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"emit\">",
            "]<]minimax[>[< pad >spaced]<]minimax[>[</ pad >",
            "]<]minimax[>[<a\nb>multiline]<]minimax[>[</a\nb>",
            "]<]minimax[>[</invoke>]<]minimax[>[</tool_call>",
        ];
        for tool_slice in [tools.as_slice(), &[]] {
            let out = parse_chunks(tool_slice, &chunks).coalesce_calls();
            assert_eq!(out.calls.len(), 1);
            assert_eq!(
                out.calls[0].arguments,
                r#"{" pad ":"spaced","a\nb":"multiline"}"#
            );
        }

        // Sloppy `< query >` still resolves to `"query"` when `"query"` is declared.
        let sloppy_tools = vec![Tool {
            name: "search".into(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"query": {"type": "string"}}
            }),
            strict: None,
        }];
        let out = parse_chunks(
            &sloppy_tools,
            &[
                "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"search\">\
                 ]<]minimax[>[< query >rust]<]minimax[>[</ query >\
                 ]<]minimax[>[</invoke>]<]minimax[>[</tool_call>",
            ],
        )
        .coalesce_calls();
        assert_eq!(out.calls.len(), 1);
        assert_eq!(out.calls[0].arguments, r#"{"query":"rust"}"#);
    }

    #[test]
    fn source_parameter_order_handles_invoke_prefix_keys_and_unbalanced_tags() {
        let tools = vec![ToolDefinition {
            name: "dispatch".into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "invoke_id": {"type": "string"},
                    "status": {"type": "string"},
                    "data": {"type": "object"}
                }
            })),
        }];
        let invoke = concat!(
            "]<]minimax[>[<invoke name=\"dispatch\">",
            "]<]minimax[>[</stray>",
            "]<]minimax[>[<invoke_id>req-1]<]minimax[>[</invoke_id>",
            "]<]minimax[>[</extra>",
            "]<]minimax[>[<data>]<]minimax[>[<data>nested]<]minimax[>[</data>]<]minimax[>[<status>inner]<]minimax[>[</status>]<]minimax[>[</data>",
            "]<]minimax[>[<status>ok]<]minimax[>[</status>",
            "]<]minimax[>[</invoke>"
        );
        assert_eq!(
            source_parameter_order(invoke, "dispatch", &tools),
            vec!["invoke_id", "data", "status"]
        );

        // End-to-end streaming preserves `invoke_id` order and nested same-name fields.
        let stream_tools = vec![Tool {
            name: "dispatch".into(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "invoke_id": {"type": "string"},
                    "data": {
                        "type": "object",
                        "properties": {
                            "data": {"type": "string"},
                            "status": {"type": "integer"}
                        },
                        "required": ["data", "status"]
                    },
                    "status": {"type": "string"}
                },
                "required": ["invoke_id", "data", "status"],
                "additionalProperties": false
            }),
            strict: None,
        }];
        let out = parse_chunks(
            &stream_tools,
            &[
                "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"dispatch\">",
                "]<]minimax[>[<invoke_id>req-1]<]minimax[>[</invoke_id>",
                "]<]minimax[>[<data>]<]minimax[>[<data>inner]<]minimax[>[</data>]<]minimax[>[<status>200]<]minimax[>[</status>]<]minimax[>[</data>",
                "]<]minimax[>[<status>ok]<]minimax[>[</status>",
                "]<]minimax[>[</invoke>]<]minimax[>[</tool_call>",
            ],
        )
        .coalesce_calls();
        assert_eq!(out.calls.len(), 1);
        assert_eq!(
            out.calls[0].arguments,
            r#"{"invoke_id":"req-1","data":{"data":"inner","status":200},"status":"ok"}"#
        );
    }

    #[test]
    fn streaming_schema_walker_handles_refs_unions_tuples_enum_const_and_whitespace_close() {
        let tools = vec![Tool {
            name: "complex".into(),
            description: None,
            parameters: serde_json::json!({
                "$defs": {
                    "Limit": {"type": "integer"},
                    "Filter": {
                        "type": "object",
                        "properties": {
                            "limit": {"$ref": "#/$defs/Limit"}
                        }
                    }
                },
                "definitions": {
                    "Port": {"type": "integer"}
                },
                "type": "object",
                "allOf": [
                    {
                        "properties": {
                            "filter": {"anyOf": [{"$ref": "#/$defs/Filter"}, {"type": "null"}]},
                            "port": {"$ref": "#/definitions/Port"},
                            "item": {"type": "array", "items": {"type": "integer"}},
                            "pair": {
                                "type": "array",
                                "prefixItems": [{"type": "string"}, {"type": "integer"}],
                                "maxItems": 2
                            },
                            "legacy_pair": {
                                "type": "array",
                                "items": [{"type": "string"}, {"type": "integer"}],
                                "additionalItems": {"type": "boolean"}
                            },
                            "const_obj": {"const": {"code": 1, "version": 2}},
                            "enum_obj": {"enum": [{"code": 1}, {"code": 2}]},
                            " pad ": {"type": "string"}
                        }
                    },
                    {
                        "oneOf": [
                            {"properties": {"retries": {"type": "integer"}}},
                            {"properties": {"token": {"type": "string"}}}
                        ]
                    }
                ]
            }),
            strict: None,
        }];
        let out = parse_chunks(
            &tools,
            &[
                "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"complex\">",
                "]<]minimax[>[<filter>]<]minimax[>[<limit>10]<]minimax[>[</limit>]<]minimax[>[</filter>",
                "]<]minimax[>[<port>443]<]minimax[>[</port>",
                "]<]minimax[>[<item>]<]minimax[>[<item>1]<]minimax[>[</item>]<]minimax[>[<item>2]<]minimax[>[</item>]<]minimax[>[<item>3]<]minimax[>[</item>]<]minimax[>[</item>",
                "]<]minimax[>[<pair>]<]minimax[>[<item>ok]<]minimax[>[</item>]<]minimax[>[<item>42]<]minimax[>[</item>]<]minimax[>[</pair>",
                "]<]minimax[>[<legacy_pair>]<]minimax[>[<item>london]<]minimax[>[</item>]<]minimax[>[<item>2026]<]minimax[>[</item>]<]minimax[>[<item>true]<]minimax[>[</item>]<]minimax[>[</legacy_pair>",
                "]<]minimax[>[<const_obj>]<]minimax[>[<code>1]<]minimax[>[</code>]<]minimax[>[<version>2]<]minimax[>[</version>]<]minimax[>[</const_obj>",
                "]<]minimax[>[<enum_obj>]<]minimax[>[<code>2]<]minimax[>[</code>]<]minimax[>[</enum_obj>",
                "]<]minimax[>[< pad >val]<]minimax[>[</pad>",
                "]<]minimax[>[<retries>3]<]minimax[>[</retries>",
                "]<]minimax[>[</invoke>]<]minimax[>[</tool_call>",
            ],
        )
        .coalesce_calls();
        assert_eq!(out.calls.len(), 1);
        let args: serde_json::Value = serde_json::from_str(&out.calls[0].arguments).unwrap();
        assert_eq!(
            args,
            serde_json::json!({
                "filter": {"limit": 10},
                "port": 443,
                "item": [1, 2, 3],
                "pair": ["ok", 42],
                "legacy_pair": ["london", 2026, true],
                "const_obj": {"code": 1, "version": 2},
                "enum_obj": {"code": 2},
                " pad ": "val",
                "retries": 3
            })
        );
    }
}
