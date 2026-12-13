// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::{StructuralTagBuilder, ToolCallGrammar, triggered_calls_format};
use crate::structural_tag::policy::{
    ResolvedToolCallingPolicy, ToolCallingMode, resolve_tool_schema,
};
use crate::structural_tag::wire::{
    Format, JsonSchemaFormat, JsonSchemaStyle, TagFormat, TagsWithSeparatorFormat,
};

pub(crate) static MINIMAX_M3: StructuralTagBuilder = StructuralTagBuilder::new(&MINIMAX_M3_FORMAT);

static MINIMAX_M3_FORMAT: MiniMaxM3Format = MiniMaxM3Format;

struct MiniMaxM3Format;

const TRIGGER: &str = "]<]minimax[>[<tool_call>";
const TOOL_CALLS_BEGIN: &str = "]<]minimax[>[<tool_call>\n";
const TOOL_CALLS_END: &str = "]<]minimax[>[</tool_call>";
const BARE_INVOKE_BEGIN: &str = "]<]minimax[>[<invoke name=";
const INVOKE_BEGIN_PREFIX: &str = "]<]minimax[>[<invoke name=\"";
const INVOKE_BEGIN_SUFFIX: &str = "\">";
const INVOKE_END: &str = "]<]minimax[>[</invoke>\n";
const INVOKE_SEPARATOR: &str = "";
const REASONING_BEGIN: &str = "<mm:think>";
const REASONING_END: &str = "</mm:think>";

impl MiniMaxM3Format {
    fn tool_call_block(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        tool_arguments_any_order: bool,
    ) -> TagFormat {
        let invoke_tags = policy
            .tools
            .iter()
            .map(|tool| TagFormat {
                begin: [INVOKE_BEGIN_PREFIX, &tool.name, INVOKE_BEGIN_SUFFIX].concat(),
                content: Box::new(Format::JsonSchema(JsonSchemaFormat {
                    json_schema: resolve_tool_schema(tool, policy.schema_mode),
                    style: JsonSchemaStyle::MinimaxM3Xml,
                    any_order: tool_arguments_any_order,
                    max_whitespace_cnt: Some(2),
                    excludes: Vec::new(),
                })),
                end: INVOKE_END.to_string(),
            })
            .collect();

        TagFormat {
            begin: TOOL_CALLS_BEGIN.to_string(),
            content: Box::new(Format::TagsWithSeparator(TagsWithSeparatorFormat {
                tags: invoke_tags,
                separator: INVOKE_SEPARATOR.to_string(),
                at_least_one: true,
                stop_after_first: policy.stop_after_first(),
            })),
            end: TOOL_CALLS_END.to_string(),
        }
    }
}

impl ToolCallGrammar for MiniMaxM3Format {
    fn reasoning_begin(&self) -> Option<&'static str> {
        Some(REASONING_BEGIN)
    }

    fn reasoning_end(&self) -> Option<&'static str> {
        Some(REASONING_END)
    }

    fn tool_call_excludes(&self) -> &'static [&'static str] {
        &[TRIGGER, BARE_INVOKE_BEGIN]
    }

    fn build_triggered_calls(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        exclude_special_tokens: bool,
        tool_arguments_any_order: bool,
    ) -> anyhow::Result<Format> {
        anyhow::ensure!(
            matches!(
                policy.mode,
                ToolCallingMode::Auto | ToolCallingMode::Required
            ),
            "auto or required policy expected"
        );

        Ok(triggered_calls_format(
            TRIGGER,
            vec![self.tool_call_block(policy, tool_arguments_any_order)],
            self.reasoning_begin(),
            self.reasoning_end(),
            &[BARE_INVOKE_BEGIN],
            exclude_special_tokens,
            policy,
        ))
    }

    fn build_tool_calls_only(
        &self,
        policy: &ResolvedToolCallingPolicy<'_>,
        tool_arguments_any_order: bool,
    ) -> anyhow::Result<Format> {
        Ok(Format::Tag(
            self.tool_call_block(policy, tool_arguments_any_order),
        ))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::MINIMAX_M3;
    use crate::structural_tag::test_support::{build, tools};
    use crate::structural_tag::{StructuralTagSchemaMode, StructuralTagToolChoice};

    #[test]
    fn named_builds_one_minimax_m3_invoke() {
        let tools = tools();
        let actual = build(
            &MINIMAX_M3,
            StructuralTagToolChoice::Named("get_weather"),
            &tools,
            Some(true),
            StructuralTagSchemaMode::Auto,
            false,
        );

        assert_eq!(
            actual,
            json!({
                "type": "structural_tag",
                "format": {
                    "type": "tag",
                    "begin": "]<]minimax[>[<tool_call>\n",
                    "content": {
                        "type": "tags_with_separator",
                        "tags": [
                            {
                                "type": "tag",
                                "begin": "]<]minimax[>[<invoke name=\"get_weather\">",
                                "content": {
                                    "type": "json_schema",
                                    "json_schema": tools[1].parameters,
                                    "style": "minimax_m3_xml",
                                    "max_whitespace_cnt": 2
                                },
                                "end": "]<]minimax[>[</invoke>\n"
                            }
                        ],
                        "separator": "",
                        "at_least_one": true,
                        "stop_after_first": true
                    },
                    "end": "]<]minimax[>[</tool_call>"
                }
            })
        );
    }

    #[test]
    fn required_builds_triggered_minimax_m3_block() {
        let tools = tools();
        let actual = build(
            &MINIMAX_M3,
            StructuralTagToolChoice::Required,
            &tools,
            Some(false),
            StructuralTagSchemaMode::Auto,
            false,
        );

        assert_eq!(actual["format"]["type"], "triggered_tags");
        assert_eq!(
            actual["format"]["triggers"],
            json!(["]<]minimax[>[<tool_call>"])
        );
        assert_eq!(actual["format"]["at_least_one"], true);
        assert_eq!(actual["format"]["stop_after_first"], true);
        assert_eq!(
            actual["format"]["excludes"],
            json!(["<mm:think>", "</mm:think>", "]<]minimax[>[<invoke name="])
        );
        let block = &actual["format"]["tags"][0];
        assert_eq!(block["begin"], "]<]minimax[>[<tool_call>\n");
        assert_eq!(block["end"], "]<]minimax[>[</tool_call>");
        assert_eq!(block["content"]["stop_after_first"], true);
        assert_eq!(
            block["content"]["tags"][1]["content"]["style"],
            "minimax_m3_xml"
        );
    }

    #[test]
    fn auto_allows_optional_tool_call_block_and_excludes_reasoning_and_bare_invoke() {
        let tools = tools();
        let actual = build(
            &MINIMAX_M3,
            StructuralTagToolChoice::Auto,
            &tools,
            None,
            StructuralTagSchemaMode::Auto,
            false,
        );

        assert_eq!(actual["format"]["type"], "triggered_tags");
        assert_eq!(actual["format"]["at_least_one"], false);
        assert_eq!(actual["format"]["stop_after_first"], false);
        assert_eq!(
            actual["format"]["excludes"],
            json!(["<mm:think>", "</mm:think>", "]<]minimax[>[<invoke name="])
        );
    }

    #[test]
    fn none_bans_minimax_m3_tool_markers() {
        let actual = build(
            &MINIMAX_M3,
            StructuralTagToolChoice::None,
            &[],
            None,
            StructuralTagSchemaMode::Auto,
            false,
        );

        assert_eq!(
            actual,
            json!({
                "type": "structural_tag",
                "format": {
                    "type": "tag",
                    "begin": "",
                    "content": {
                        "type": "any_text",
                        "excludes": [
                            "]<]minimax[>[<tool_call>",
                            "]<]minimax[>[<invoke name="
                        ]
                    },
                    "end": ""
                }
            })
        );
    }

    #[test]
    fn prompt_opened_reasoning_closes_mm_think_before_named_call() {
        let tools = tools();
        let actual = build(
            &MINIMAX_M3,
            StructuralTagToolChoice::Named("get_weather"),
            &tools,
            None,
            StructuralTagSchemaMode::Auto,
            true,
        );

        assert_eq!(actual["format"]["type"], "sequence");
        assert_eq!(actual["format"]["elements"][0]["end"], "</mm:think>");
        assert_eq!(
            actual["format"]["elements"][1]["begin"],
            "]<]minimax[>[<tool_call>\n"
        );
    }
}
