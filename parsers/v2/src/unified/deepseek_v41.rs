// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Map, Value};

use crate::tool_calling::scan::{
    BareRecoveryLatch, InvokeBoundary, InvokeBoundaryFactory, InvokeEmitter, InvokeLatch,
    ReasoningSpec, WrappedBlockScanner, WrappedBlockSpec,
};
use crate::tool_calling::traits::{Tool, ToolCallDelta};
use crate::tool_calling::{resolve_parameter_key, tool_declares_parameter};
use crate::unified::{
    GuidedInvokePrefix, GuidedInvokePrefixContext, GuidedRouted, ScannerUnified, UnifiedParser,
};

pub(crate) const BLOCK_START: &str = "<｜DSML｜ calls>";
pub(crate) const BLOCK_END: &str = "</｜DSML｜ calls>";
pub(crate) const INVOKE_START: &str = "<｜DSML｜ invoke name=\"";
pub(crate) const INVOKE_END: &str = "</｜DSML｜ invoke>";
const PARAMETER_START: &str = "<｜DSML｜ parameter name=\"";
const PARAMETER_END: &str = "</｜DSML｜ parameter>";

pub(crate) fn deepseek_v41_unified(tools: &[Tool]) -> Box<dyn UnifiedParser> {
    let spec = WrappedBlockSpec {
        family: "deepseek_v41",
        block_starts: vec![BLOCK_START.into()],
        block_ends: vec![BLOCK_END.into()],
        invoke_start: INVOKE_START.into(),
        invoke_end: INVOKE_END.into(),
        orphan_markers: vec![BLOCK_END.into(), INVOKE_END.into()],
        holdback_markers: vec![
            BLOCK_START.into(),
            BLOCK_END.into(),
            INVOKE_START.into(),
            INVOKE_END.into(),
            PARAMETER_START.into(),
            PARAMETER_END.into(),
        ],
        bare_recovery_latch: BareRecoveryLatch::Set,
        invoke_latch: InvokeLatch::IfEmitted,
        // A DSML block may omit its outer close after a complete invoke, and
        // string parameters may legitimately contain `</｜DSML｜ calls>` as data.
        drop_invoke_crossing_block_end: false,
        invoke_boundary_factory: Some(InvokeBoundaryFactory::custom(invocation_boundary)),
        preserve_special_tokens: true,
        block_separator: Some("\n\n"),
    };
    let scanner = WrappedBlockScanner::new(
        spec,
        DeepSeekV41 {
            tools: tools.to_vec(),
        },
    )
    .with_reasoning(ReasoningSpec {
        start: "<think>",
        end: "</think>",
        preserve_special_tokens: true,
        ..Default::default()
    });
    Box::new(GuidedRouted::new(ScannerUnified::new(scanner)))
}

fn find_header_close(text: &str, start: usize, in_quote: &mut bool) -> Option<usize> {
    let suffix = &text[start..];
    for (offset, ch) in suffix.char_indices() {
        count_boundary_bytes(ch.len_utf8());
        if ch == '"' {
            *in_quote = !*in_quote;
        } else if ch == '>' && !*in_quote {
            return Some(start + offset);
        }
    }
    None
}

fn parameter_header(text: &str) -> Option<(&str, bool, &str)> {
    let after_prefix = text.strip_prefix(PARAMETER_START)?;
    let (raw_name, rest) = after_prefix.split_once('"')?;
    if raw_name.is_empty() {
        return None;
    }
    let mut in_quote = false;
    let close_at = find_header_close(rest, 0, &mut in_quote)?;
    let attrs = &rest[..close_at];
    let value = &rest[close_at + 1..];
    let is_string = attrs.contains(r#"string="true""#)
        || attrs.contains("string='true'")
        || attrs.contains("string=true");
    Some((raw_name, is_string, value))
}

fn parse_invoke_header(invoke: &str) -> Option<(&str, &str)> {
    let after_prefix = invoke.strip_prefix(INVOKE_START)?;
    let (raw_name, rest) = after_prefix.split_once('"')?;
    let name = raw_name.trim();
    if name.is_empty() {
        return None;
    }
    let (_, body) = rest.split_once('>')?;
    Some((name, body))
}

fn parse_non_string_value(raw: &str) -> Value {
    let trimmed = raw.trim();
    if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
        return value;
    }
    match trimmed {
        "True" => Value::Bool(true),
        "False" => Value::Bool(false),
        "None" => Value::Null,
        _ => Value::String(trimmed.to_string()),
    }
}

#[cfg(test)]
std::thread_local! {
    static BOUNDARY_EXAMINED_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn count_boundary_bytes(bytes: usize) {
    #[cfg(test)]
    BOUNDARY_EXAMINED_BYTES.with(|examined| examined.set(examined.get() + bytes));
    #[cfg(not(test))]
    let _ = bytes;
}

fn find_from(text: &str, start: usize, marker: &str) -> Option<usize> {
    let suffix = &text[start..];
    count_boundary_bytes(suffix.len());
    suffix.find(marker).map(|at| start + at)
}

fn find_payload_from(text: &str, start: usize) -> Option<usize> {
    let suffix = &text[start..];
    count_boundary_bytes(suffix.len());
    suffix.find(['{', '[']).map(|at| start + at)
}

fn next_scan_start(text: &str, marker_len: usize) -> usize {
    let mut start = text.len().saturating_sub(marker_len.saturating_sub(1));
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    start
}

#[derive(Default)]
enum InvocationPosition {
    #[default]
    BetweenParameters,
    ParameterHeader {
        start: usize,
        scan_from: usize,
        in_quote: bool,
    },
    ParameterValue {
        start: usize,
        scan_from: usize,
    },
    InvalidParameter {
        start: usize,
    },
}

#[derive(Default)]
struct DeepSeekV41InvocationBoundary {
    position: InvocationPosition,
    scan_from: usize,
    guided_prefix_scan_from: usize,
    guided_prefix_payload_at: Option<usize>,
    guided_prefix_header_end: Option<usize>,
}

impl DeepSeekV41InvocationBoundary {
    fn malformed_end(text: &str, start: usize, flush: bool) -> Option<usize> {
        if !flush {
            return None;
        }
        find_from(text, start, INVOKE_END)
            .map(|at| at + INVOKE_END.len())
            .or_else(|| find_from(text, start, BLOCK_END))
    }
}

impl InvokeBoundary for DeepSeekV41InvocationBoundary {
    fn owns_guided_prefix(&self) -> bool {
        true
    }

    fn guided_prefix_append(
        &mut self,
        candidate: &str,
        append: &str,
        context: GuidedInvokePrefixContext,
    ) -> Option<GuidedInvokePrefix> {
        let header = candidate.strip_prefix(INVOKE_START)?;
        if !context.outside_reasoning || context.followed_by_competing_marker {
            return Some(GuidedInvokePrefix::Strip(INVOKE_START.len()));
        }

        let append_start = candidate.len() - append.len();
        let scan_from = self
            .guided_prefix_scan_from
            .max(append_start.saturating_sub(INVOKE_START.len()));
        if self.guided_prefix_payload_at.is_none() {
            self.guided_prefix_payload_at = find_payload_from(header, scan_from);
        }
        if self.guided_prefix_header_end.is_none() {
            self.guided_prefix_header_end = find_from(header, scan_from, ">");
        }
        self.guided_prefix_scan_from = header.len();

        if self.guided_prefix_header_end.is_some_and(|header_end| {
            self.guided_prefix_payload_at
                .is_none_or(|payload| header_end < payload)
        }) {
            return Some(GuidedInvokePrefix::NoMatch);
        }
        if let Some(payload_at) = self.guided_prefix_payload_at {
            // A bare DSML header has no closing quote or `>` before guided JSON.
            // Stop at the payload opener: the first quote in a JSON key is payload
            // data, not the header terminator.
            return Some(if context.payload_is_empty {
                GuidedInvokePrefix::Match(INVOKE_START.len() + payload_at)
            } else {
                GuidedInvokePrefix::Strip(INVOKE_START.len() + payload_at)
            });
        }
        Some(GuidedInvokePrefix::Pending)
    }

    fn end_append(
        &mut self,
        candidate: &str,
        _append: &str,
        flush: bool,
        _tool_index: usize,
    ) -> Option<usize> {
        loop {
            match self.position {
                InvocationPosition::BetweenParameters => {
                    let close = find_from(candidate, self.scan_from, INVOKE_END);
                    let parameter = find_from(candidate, self.scan_from, PARAMETER_START);
                    let block_end = find_from(candidate, self.scan_from, BLOCK_END);
                    let earliest = [
                        parameter.map(|at| (at, 0u8)),
                        close.map(|at| (at, 1u8)),
                        block_end.map(|at| (at, 2u8)),
                    ]
                    .into_iter()
                    .flatten()
                    .min();
                    match earliest {
                        Some((parameter, 0)) => {
                            self.position = InvocationPosition::ParameterHeader {
                                start: parameter,
                                scan_from: parameter + PARAMETER_START.len(),
                                in_quote: true,
                            };
                        }
                        Some((close, 1)) => return Some(close + INVOKE_END.len()),
                        Some((block_end, 2)) => return Some(block_end),
                        _ => {
                            self.scan_from = next_scan_start(
                                candidate,
                                INVOKE_END
                                    .len()
                                    .max(PARAMETER_START.len())
                                    .max(BLOCK_END.len()),
                            );
                            return None;
                        }
                    }
                }
                InvocationPosition::ParameterHeader {
                    start,
                    scan_from,
                    mut in_quote,
                } => {
                    let Some(header_end) = find_header_close(candidate, scan_from, &mut in_quote)
                    else {
                        if flush {
                            return Self::malformed_end(candidate, start, true);
                        }
                        self.position = InvocationPosition::ParameterHeader {
                            start,
                            scan_from: candidate.len(),
                            in_quote,
                        };
                        return None;
                    };
                    let Some((_, _, value)) = parameter_header(&candidate[start..]) else {
                        self.position = InvocationPosition::InvalidParameter { start };
                        continue;
                    };
                    let value_start = candidate.len() - value.len();
                    debug_assert!(value_start > header_end);
                    self.position = InvocationPosition::ParameterValue {
                        start,
                        scan_from: value_start,
                    };
                }
                InvocationPosition::ParameterValue { start, scan_from } => {
                    let Some(value_end) = find_from(candidate, scan_from, PARAMETER_END) else {
                        if flush {
                            return Self::malformed_end(candidate, start, true);
                        }
                        self.position = InvocationPosition::ParameterValue {
                            start,
                            scan_from: next_scan_start(candidate, PARAMETER_END.len()),
                        };
                        return None;
                    };
                    self.scan_from = value_end + PARAMETER_END.len();
                    self.position = InvocationPosition::BetweenParameters;
                }
                InvocationPosition::InvalidParameter { start } => {
                    return Self::malformed_end(candidate, start, flush);
                }
            }
        }
    }

    fn opens(&self, _text: &str, _at: usize) -> bool {
        true
    }

    fn holdback(&self, _text: &str) -> usize {
        0
    }

    fn resync(&mut self, _text: &str, _flush: bool, _tool_index: usize) -> Option<usize> {
        None
    }

    fn reset(&mut self) {
        *self = Self::default();
    }
}

fn invocation_boundary() -> Box<dyn InvokeBoundary> {
    Box::new(DeepSeekV41InvocationBoundary::default())
}

struct DeepSeekV41 {
    tools: Vec<Tool>,
}

impl InvokeEmitter for DeepSeekV41 {
    fn parse_invoke(
        &mut self,
        invoke: &str,
        tool_index: usize,
    ) -> anyhow::Result<Option<ToolCallDelta>> {
        let Some((name, body)) = parse_invoke_header(invoke) else {
            tracing::warn!(
                family = "deepseek_v41",
                "dropping DeepSeek V4.1 invocation with invalid or empty header"
            );
            return Ok(None);
        };
        let body = body.strip_suffix(INVOKE_END).unwrap_or(body);
        let mut arguments = Map::new();
        let mut cursor = 0;
        while let Some(rel_start) = body[cursor..].find(PARAMETER_START) {
            let start = cursor + rel_start;
            let Some((raw_param_name, is_string, value_slice)) = parameter_header(&body[start..])
            else {
                cursor = start + PARAMETER_START.len();
                continue;
            };
            let param_name = resolve_parameter_key(raw_param_name, |key| {
                tool_declares_parameter(&self.tools, name, key)
            });
            let value_start = body.len() - value_slice.len();
            let (raw, next_cursor) = match value_slice.find(PARAMETER_END) {
                Some(rel_end) => (
                    &value_slice[..rel_end],
                    value_start + rel_end + PARAMETER_END.len(),
                ),
                None => match value_slice.find(PARAMETER_START) {
                    Some(next_param) => (
                        value_slice[..next_param].trim_end(),
                        value_start + next_param,
                    ),
                    None => (value_slice.trim_end(), body.len()),
                },
            };
            let value = if is_string {
                Value::String(raw.to_string())
            } else {
                parse_non_string_value(raw)
            };
            // Last-write-wins on duplicate parameter names (matches JSON and DeepSeek V4 DSML).
            if !param_name.is_empty() {
                arguments.insert(param_name.to_string(), value);
            }
            cursor = next_cursor;
        }
        if arguments.is_empty()
            && let Ok(Value::Object(object)) = serde_json::from_str::<Value>(body.trim())
        {
            arguments = object;
        }
        Ok(Some(ToolCallDelta {
            tool_index,
            name: Some(name.to_string()),
            arguments: serde_json::to_string(&arguments)?,
            complete: true,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unified::{
        InvalidGuidedPayloadPolicy, UnifiedEvent, UnifiedParserExt, UnifiedParserInit,
        UnifiedParserOutput, UnifiedParserStartingState, UnifiedToolOutputMode,
        create_unified_parser_for_family,
    };

    fn parse_chunks(input: &str, split: usize, init: UnifiedParserInit) -> UnifiedParserOutput {
        let mut parser = create_unified_parser_for_family("deepseek_v41", &[]).unwrap();
        assert!(parser.preserve_special_tokens());
        parser.initialize_request(init).unwrap();
        let mut output = UnifiedParserOutput::default();
        parser.parse_into(&input[..split], &mut output).unwrap();
        parser.parse_into(&input[split..], &mut output).unwrap();
        output.append(&mut parser.finish().unwrap());
        output
    }

    fn assert_every_split_with_init(
        input: &str,
        init: UnifiedParserInit,
        expected: Vec<UnifiedEvent>,
    ) {
        for split in (0..=input.len()).filter(|&i| input.is_char_boundary(i)) {
            assert_eq!(
                parse_chunks(input, split, init.clone()).assembled(),
                expected,
                "split {split}"
            );
        }
        let mut parser = deepseek_v41_unified(&[]);
        parser.initialize_request(init).unwrap();
        let mut output = UnifiedParserOutput::default();
        for ch in input.chars() {
            parser
                .parse_into(ch.encode_utf8(&mut [0; 4]), &mut output)
                .unwrap();
        }
        output.append(&mut parser.finish().unwrap());
        assert_eq!(output.assembled(), expected, "one character at a time");
    }

    fn assert_every_split(
        input: &str,
        state: UnifiedParserStartingState,
        expected: Vec<UnifiedEvent>,
    ) {
        assert_every_split_with_init(
            input,
            UnifiedParserInit {
                starting_state: state,
                ..Default::default()
            },
            expected,
        );
    }

    #[test]
    fn deepseek_v41_registration() {
        assert_every_split(
            "hello 世界",
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::Text {
                text: "hello 世界".into(),
            }],
        );
    }

    const ECHO_CALL: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"Bash\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">echo hi</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";

    fn echo_call() -> UnifiedEvent {
        UnifiedEvent::ToolCall {
            name: "Bash".into(),
            arguments: serde_json::json!({"command": "echo hi"}),
        }
    }

    #[test]
    fn separator_before_a_call_with_no_text_is_not_content() {
        // The template renders `{content}\n\n<｜DSML｜ calls>`; with empty content
        // the separator alone must not surface as a "\n\n" text item.
        assert_every_split(
            &format!("\n\n{ECHO_CALL}"),
            UnifiedParserStartingState::None,
            vec![echo_call()],
        );
        assert_every_split(
            &format!("Thinking.</think>\n\n{ECHO_CALL}"),
            UnifiedParserStartingState::Reasoning,
            vec![
                UnifiedEvent::Reasoning {
                    text: "Thinking.".into(),
                },
                echo_call(),
            ],
        );
    }

    #[test]
    fn reasoning_ending_in_a_separator_streams_without_holdback() {
        // Only top-level text drops a separator, so reasoning must not wait a
        // chunk for one.
        let mut parser = deepseek_v41_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Reasoning,
                ..Default::default()
            })
            .unwrap();
        let mut output = UnifiedParserOutput::default();
        parser.parse_into("Thinking.\n\n", &mut output).unwrap();
        assert_eq!(
            output.assembled(),
            vec![UnifiedEvent::Reasoning {
                text: "Thinking.\n\n".into(),
            }]
        );
    }

    #[test]
    fn separator_is_dropped_once_and_other_text_is_kept() {
        assert_every_split(
            &format!("Let me run that.\n\n{ECHO_CALL}"),
            UnifiedParserStartingState::None,
            vec![
                UnifiedEvent::Text {
                    text: "Let me run that.".into(),
                },
                echo_call(),
            ],
        );
        // Only one separator belongs to the block; extra newlines are content.
        assert_every_split(
            &format!("Let me run that.\n\n\n\n{ECHO_CALL}"),
            UnifiedParserStartingState::None,
            vec![
                UnifiedEvent::Text {
                    text: "Let me run that.\n\n".into(),
                },
                echo_call(),
            ],
        );
        // With no block following, a trailing separator is ordinary text.
        assert_every_split(
            "Done.\n\n",
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::Text {
                text: "Done.\n\n".into(),
            }],
        );
    }

    #[test]
    fn reasoning_transition_and_multiple_calls() {
        let input = concat!(
            "Check the tools.\n</think>\n\n<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"weather\">\n",
            "<｜DSML｜ parameter name=\"city\" string=\"true\">東京 &amp; \"Paris\"\\\n</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"options\" string=\"false\">{\"x\":[true,null]}</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"done\">\n</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>",
        );
        assert_every_split(
            input,
            UnifiedParserStartingState::Reasoning,
            vec![
                UnifiedEvent::Reasoning {
                    text: "Check the tools.\n".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "weather".into(),
                    arguments: serde_json::json!({
                        "city": "東京 &amp; \"Paris\"\\\n", "days": 3, "options": {"x": [true, null]}
                    }),
                },
                UnifiedEvent::ToolCall {
                    name: "done".into(),
                    arguments: serde_json::json!({}),
                },
            ],
        );
    }

    #[test]
    fn tool_markup_inside_string_is_data() {
        let input = "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"text\" string=\"true\"><think>quoted</think> <｜DSML｜ calls></｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>";
        assert_every_split(
            input,
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"text": "<think>quoted</think> <｜DSML｜ calls>"}),
            }],
        );
    }

    #[test]
    fn closing_markers_and_whitespace_inside_strings_are_data() {
        let value = " X</｜DSML｜ calls>Y</｜DSML｜ invoke>Z\n ";
        let input = format!(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"user name\" string=\"true\">{value}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>"
        );
        assert_every_split(
            &input,
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"user name":value}),
            }],
        );
    }

    #[test]
    fn incomplete_arguments_do_not_emit_calls() {
        let input = "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"text\" string=\"true\">unfinished";
        assert_every_split(input, UnifiedParserStartingState::None, vec![]);
    }

    #[test]
    fn partial_plain_markers_and_open_reasoning_survive_eof() {
        for input in ["hello <", "hello <｜DS", "ordinary text\n", "你好"] {
            assert_every_split(
                input,
                UnifiedParserStartingState::None,
                vec![UnifiedEvent::Text { text: input.into() }],
            );
            assert_every_split(
                input,
                UnifiedParserStartingState::Reasoning,
                vec![UnifiedEvent::Reasoning { text: input.into() }],
            );
        }
    }

    #[test]
    fn calls_stream_at_each_invocation_close() {
        let mut parser = deepseek_v41_unified(&[]);
        assert!(parser.push("<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"text\" string=\"true\">hello").unwrap().is_empty());
        let events = parser
            .push("</｜DSML｜ parameter></｜DSML｜ invoke>")
            .unwrap();
        let output: UnifiedParserOutput = events.into_iter().collect();
        assert_eq!(
            output.assembled(),
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"text":"hello"}),
            }]
        );
        assert!(parser.push("</｜DSML｜ calls>").unwrap().is_empty());
    }

    #[test]
    fn invocation_requires_its_complete_closing_tag() {
        for suffix in ["", " invoke", " banana>"] {
            let input = format!("<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"></｜DSML｜{suffix}");
            let mut parser = deepseek_v41_unified(&[]);
            assert!(parser.push(&input).unwrap().is_empty());
            assert!(parser.finish().unwrap().events.is_empty());
        }
    }

    #[test]
    fn invocation_boundary_scans_large_streamed_parameters_linearly() {
        let mut parser = deepseek_v41_unified(&[]);
        parser
            .push("<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"text\" string=\"true\">")
            .unwrap();
        BOUNDARY_EXAMINED_BYTES.with(|examined| examined.set(0));

        let value = "x".repeat(16 * 1024);
        for byte in value.as_bytes() {
            parser
                .push(std::str::from_utf8(std::slice::from_ref(byte)).unwrap())
                .unwrap();
        }
        let events = parser
            .push("</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>")
            .unwrap();
        let examined = BOUNDARY_EXAMINED_BYTES.with(std::cell::Cell::get);

        let output: UnifiedParserOutput = events.into_iter().collect();
        assert_eq!(
            output.assembled(),
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"text": value}),
            }]
        );
        assert!(
            examined < value.len() * PARAMETER_END.len() * 2,
            "boundary examined {examined} bytes for a {}-byte value",
            value.len()
        );
    }

    #[test]
    fn guided_bare_header_scans_streamed_name_linearly() {
        let mut boundary = DeepSeekV41InvocationBoundary::default();
        let context = GuidedInvokePrefixContext {
            outside_reasoning: true,
            payload_is_empty: true,
            followed_by_competing_marker: false,
        };
        let mut candidate = INVOKE_START.to_string();
        assert_eq!(
            boundary.guided_prefix_append(&candidate, INVOKE_START, context),
            Some(GuidedInvokePrefix::Pending)
        );
        BOUNDARY_EXAMINED_BYTES.with(|examined| examined.set(0));

        let name = "x".repeat(16 * 1024);
        for byte in name.bytes() {
            let append = std::str::from_utf8(std::slice::from_ref(&byte)).unwrap();
            candidate.push_str(append);
            assert_eq!(
                boundary.guided_prefix_append(&candidate, append, context),
                Some(GuidedInvokePrefix::Pending)
            );
        }
        let examined = BOUNDARY_EXAMINED_BYTES.with(std::cell::Cell::get);
        assert!(
            examined < name.len() * 4,
            "guided prefix examined {examined} bytes for a {}-byte name",
            name.len()
        );
    }

    #[test]
    fn duplicate_parameters_and_non_json_typed_values_recover_cleanly() {
        assert_every_split(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"x\" string=\"true\">first</｜DSML｜ parameter><｜DSML｜ parameter name=\"x\" string=\"true\">second</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"x": "second"}),
            }],
        );
        assert_every_split(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"value\" string=\"false\">invalid</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"value": "invalid"}),
            }],
        );
        assert_every_split(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"ok\" string=\"false\">True</｜DSML｜ parameter><｜DSML｜ parameter name=\"bad\" string=\"false\">False</｜DSML｜ parameter><｜DSML｜ parameter name=\"empty\" string=\"false\">None</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"ok": true, "bad": false, "empty": null}),
            }],
        );
    }

    #[test]
    fn flexible_parameter_headers_and_missing_closers_recover() {
        // Non-canonical `string` attribute or omitted `string` attribute
        assert_every_split(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"value\" string=\"maybe\">1</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"value": 1}),
            }],
        );
        assert_every_split(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"limit\"> 42 </｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"limit": 42}),
            }],
        );
        // Unclosed final parameter before `</｜DSML｜ invoke>`
        assert_every_split(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"value\" string=\"false\">1</｜DSML｜ invoke></｜DSML｜ calls>",
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"value": 1}),
            }],
        );
        // Missing `</｜DSML｜ invoke>` before `</｜DSML｜ calls>` with trailing narration
        assert_every_split(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\"><｜DSML｜ parameter name=\"cmd\" string=\"true\">ls</｜DSML｜ parameter></｜DSML｜ calls>Done.",
            UnifiedParserStartingState::None,
            vec![
                UnifiedEvent::ToolCall {
                    name: "run".into(),
                    arguments: serde_json::json!({"cmd": "ls"}),
                },
                UnifiedEvent::Text {
                    text: "Done.".into(),
                },
            ],
        );
        // Raw JSON object body inside invoke
        assert_every_split(
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"run\">{\"cmd\":\"ls\"}</｜DSML｜ invoke></｜DSML｜ calls>",
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "run".into(),
                arguments: serde_json::json!({"cmd": "ls"}),
            }],
        );
    }

    #[test]
    fn empty_tool_name_drops_only_invalid_invoke_without_breaking_siblings() {
        let input = concat!(
            "<｜DSML｜ calls>",
            "<｜DSML｜ invoke name=\"\"></｜DSML｜ invoke>",
            "<｜DSML｜ invoke name=\"Bash\"><｜DSML｜ parameter name=\"command\" string=\"true\">echo ok</｜DSML｜ parameter></｜DSML｜ invoke>",
            "</｜DSML｜ calls>",
        );
        assert_every_split(
            input,
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "Bash".into(),
                arguments: serde_json::json!({"command": "echo ok"}),
            }],
        );
    }

    #[test]
    fn guided_output_uses_shared_decoder() {
        let mut parser = deepseek_v41_unified(&[]);
        parser
            .initialize_request(UnifiedParserInit {
                starting_state: UnifiedParserStartingState::Reasoning,
                tool_output_mode: UnifiedToolOutputMode::GuidedJson {
                    named_tool: Some("weather".into()),
                },
                ..Default::default()
            })
            .unwrap();
        assert_eq!(
            parser
                .parse_complete("checking weather</think>{\"city\":\"Paris\"}")
                .unwrap(),
            vec![
                UnifiedEvent::Reasoning {
                    text: "checking weather".into()
                },
                UnifiedEvent::ToolCall {
                    name: "weather".into(),
                    arguments: serde_json::json!({"city":"Paris"})
                },
            ]
        );
    }

    #[test]
    fn guided_bare_headers_do_not_consume_json_or_reasoning() {
        let payload = r#"[{"name":"get_weather","arguments":{"city":"Paris"}}]"#;
        let invalid_payloads = [
            (
                r#"[{"name":"get_weather","arguments":{"city": "#,
                r#"[{"name":"get_weather","arguments":{"city": "#,
            ),
            (r#"{"unexpected":"shape"}"#, r#"{"unexpected":"shape"}"#),
            (
                r#"[{"name":"get_weather","arguments":{"city":"Paris"}},{"arguments":{}}]"#,
                r#"[{"name":"get_weather","arguments":{"city":"Paris"}},{"arguments":{}}]"#,
            ),
        ];
        let init = UnifiedParserInit {
            tool_output_mode: UnifiedToolOutputMode::GuidedJson { named_tool: None },
            invalid_guided_payload: InvalidGuidedPayloadPolicy::RecoverAsText,
            ..Default::default()
        };
        for (input, expected) in invalid_payloads {
            assert_every_split_with_init(
                &format!("{INVOKE_START}{input}"),
                init.clone(),
                vec![UnifiedEvent::Text {
                    text: expected.into(),
                }],
            );
        }
        assert_every_split_with_init(&format!("{INVOKE_START}>{payload}"), init.clone(), vec![]);
        assert_every_split_with_init(
            &format!("{INVOKE_START}<think>secret</think>{payload}"),
            init.clone(),
            vec![
                UnifiedEvent::Reasoning {
                    text: "secret".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city":"Paris"}),
                },
            ],
        );
        assert_every_split_with_init(
            &format!("<think>I'll use {INVOKE_START} next</think>{payload}"),
            init.clone(),
            vec![
                UnifiedEvent::Reasoning {
                    text: "I'll use  next".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city":"Paris"}),
                },
            ],
        );
        assert_every_split_with_init(
            &format!("<think>I'll call {INVOKE_START}get_weather</think>{payload}"),
            init,
            vec![
                UnifiedEvent::Reasoning {
                    text: "I'll call get_weather".into(),
                },
                UnifiedEvent::ToolCall {
                    name: "get_weather".into(),
                    arguments: serde_json::json!({"city":"Paris"}),
                },
            ],
        );
    }

    #[test]
    fn reset_restarts_tool_indices() {
        let input =
            "<｜DSML｜ calls><｜DSML｜ invoke name=\"done\"></｜DSML｜ invoke></｜DSML｜ calls>";
        let mut parser = deepseek_v41_unified(&[]);
        let first = parser.push(input).unwrap();
        parser.finish().unwrap();
        assert!(parser.reset().is_empty());
        assert_eq!(parser.push(input).unwrap(), first);
    }

    #[test]
    fn preserves_whitespace_and_newline_parameter_keys() {
        let input = concat!(
            "<｜DSML｜ calls>",
            "<｜DSML｜ invoke name=\"emit\">",
            "<｜DSML｜ parameter name=\" pad \" string=\"true\">spaced</｜DSML｜ parameter>",
            "<｜DSML｜ parameter name=\"a\nb\" string=\"true\">multiline</｜DSML｜ parameter>",
            "</｜DSML｜ invoke>",
            "</｜DSML｜ calls>",
        );
        assert_every_split(
            input,
            UnifiedParserStartingState::None,
            vec![UnifiedEvent::ToolCall {
                name: "emit".into(),
                arguments: serde_json::json!({" pad ": "spaced", "a\nb": "multiline"}),
            }],
        );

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
        let mut parser = deepseek_v41_unified(&tools);
        assert_eq!(
            parser.parse_complete(input).unwrap(),
            vec![UnifiedEvent::ToolCall {
                name: "emit".into(),
                arguments: serde_json::json!({" pad ": "spaced", "a\nb": "multiline"}),
            }]
        );

        // Sloppy whitespace around a declared key resolves to trimmed when untrimmed is undeclared.
        let sloppy_tools = vec![Tool {
            name: "search".into(),
            description: None,
            parameters: serde_json::json!({
                "type": "object",
                "properties": {"query": {"type": "string"}}
            }),
            strict: None,
        }];
        let sloppy_input = concat!(
            "<｜DSML｜ calls>",
            "<｜DSML｜ invoke name=\"search\">",
            "<｜DSML｜ parameter name=\" query \" string=\"true\">rust</｜DSML｜ parameter>",
            "</｜DSML｜ invoke>",
            "</｜DSML｜ calls>",
        );
        let mut parser = deepseek_v41_unified(&sloppy_tools);
        assert_eq!(
            parser.parse_complete(sloppy_input).unwrap(),
            vec![UnifiedEvent::ToolCall {
                name: "search".into(),
                arguments: serde_json::json!({"query": "rust"}),
            }]
        );
    }
}
