// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Amazon Ergo (`Amazon-FMR/Ergo`) token-ID structural-tag generation.
//!
//! Ergo frames reasoning (`<ctrl1>` / `<ctrl2>`) and tool calls (`<ctrl3>` / `<ctrl4>`)
//! with SentencePiece CONTROL tokens whose `decode()` text in SGLang's `ErgoTokenizer`
//! is empty `""` (and whose string `encode()` produces BPE ASCII subwords instead of
//! the control IDs). String-based `triggered_tags` therefore never trigger on sampled
//! `<ctrl3>` in `tool_choice="auto"` and force literal ASCII characters in
//! `tool_choice="required"` / named tool choice.
//!
//! This builder mirrors SGLang's `ErgoDetector` (`token_triggered_tags` anchored on
//! token IDs `10` and `11`, excluding stray control IDs between calls).

use super::builder::{ToolCallFormatBuildContext, resolve_tool_schema, resolve_tools_to_include};
use super::format::{
    AnyTextFormat, ConstStringFormat, Format, JsonSchemaFormat, JsonSchemaStyle, SequenceFormat,
    StructuralTag, TagDelimiter, TokenFormat, TokenTagFormat, TokenTriggeredTagsFormat,
};

/// SentencePiece CONTROL token ID for `<ctrl2>` (reasoning close).
pub(crate) const REASONING_CLOSE_TOKEN_ID: u32 = 9;
/// SentencePiece CONTROL token ID for `<ctrl3>` (tool-call open).
pub(crate) const FUNCTION_OPEN_TOKEN_ID: u32 = 10;
/// SentencePiece CONTROL token ID for `<ctrl4>` (tool-call close).
pub(crate) const FUNCTION_CLOSE_TOKEN_ID: u32 = 11;

/// SentencePiece special/CONTROL IDs excluded from free text outside tool calls.
///
/// Mirrors `ErgoDetector._text_excluded_ids` in SGLang: excludes `<unk>` (0),
/// `<bos>` (2), `<pad>` (3), `<ctrl0>`..`<ctrl2>` (7..=9), `<ctrl4>`..`<ctrl98>`
/// (11..=105), and `<ctrl99>` (247), while keeping `<eos>` (1), `<ctrl3>` (10),
/// and `<ctrl100>` (248) allowed so the turn can cleanly open tool calls or end.
fn text_excluded_token_ids() -> Vec<u32> {
    let mut ids = Vec::with_capacity(102);
    ids.extend([0, 2, 3, 7, 8, 9]);
    ids.extend(11..=105);
    ids.push(247);
    ids
}

/// Build an xgrammar `token_triggered_tags` structural tag for Amazon Ergo.
pub(crate) fn build_ergo(
    ctx: &ToolCallFormatBuildContext<'_>,
) -> anyhow::Result<Option<StructuralTag>> {
    let (tools_to_include, at_least_one) = resolve_tools_to_include(ctx)?;

    if tools_to_include.is_empty() {
        return Ok(None);
    }

    let strict_schema = ctx.strict_schema();

    let tags: Vec<TokenTagFormat> = tools_to_include
        .iter()
        .map(|tool| {
            let encoded_name = serde_json::to_string(&tool.name)?;
            Ok(TokenTagFormat {
                begin: TagDelimiter::Token(TokenFormat {
                    token: FUNCTION_OPEN_TOKEN_ID,
                }),
                content: Box::new(Format::Sequence(SequenceFormat {
                    elements: vec![
                        Format::ConstString(ConstStringFormat {
                            value: format!("{{\"name\":{encoded_name},\"arguments\":"),
                        }),
                        Format::JsonSchema(JsonSchemaFormat {
                            json_schema: resolve_tool_schema(tool, strict_schema),
                            style: JsonSchemaStyle::Json,
                            max_whitespace_cnt: Some(2),
                        }),
                        Format::ConstString(ConstStringFormat {
                            value: "}".to_string(),
                        }),
                    ],
                })),
                end: TagDelimiter::Token(TokenFormat {
                    token: FUNCTION_CLOSE_TOKEN_ID,
                }),
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;

    Ok(Some(StructuralTag {
        format: Format::TokenTriggeredTags(TokenTriggeredTagsFormat {
            trigger_tokens: vec![FUNCTION_OPEN_TOKEN_ID],
            tags,
            exclude_tokens: text_excluded_token_ids(),
            at_least_one,
            stop_after_first: ctx.stop_after_first(),
        }),
    }))
}

/// Build the token-anchored `<ctrl2>` reasoning prefix used when a backend does
/// not strip reasoning via its own reasoner grammar wrapper.
pub(crate) fn build_ergo_reasoning_prefix() -> Format {
    Format::TokenTag(TokenTagFormat {
        begin: TagDelimiter::Text(String::new()),
        content: Box::new(Format::AnyText(AnyTextFormat { excludes: vec![] })),
        end: TagDelimiter::Token(TokenFormat {
            token: REASONING_CLOSE_TOKEN_ID,
        }),
    })
}
