// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Forward-only incremental streaming cursor for Kimi K3 XTML tool calls.
//!
//! While `JailedStream` holds a Kimi K3 `<|open|>tools<|sep|>...<|close|>tools<|sep|>` span
//! until its outer close marker arrives, large tool calls (e.g. writing long files or large
//! structured edits) can run for >120 seconds. Holding back all SSE `data:` chunks until
//! `<|close|>tools<|sep|>` causes upstream clients (such as OpenRouter) to hit idle stream
//! timeouts and drop healthy generations mid-flight.
//!
//! [`KimiK3StreamCursor`] advances strictly forward over the jailed buffer and emits
//! byte-for-byte prefixes of the exact JSON arguments that
//! [`crate::tool_calling::xtml::try_tool_call_parse_kimi_k3`] will rebuild at completion, so
//! `reconcile_streamed_calls` strips already-emitted prefixes cleanly without duplicating
//! bytes or tool indices.

use std::collections::{BTreeMap, HashSet};

use super::guided_stream::{GuidedDelta, StreamedCall};
use crate::tool_calling::ToolDefinition;
use crate::tool_calling::xtml::kimi_k3_parser::{
    ARGUMENT_CLOSE, ARGUMENT_OPEN_PREFIX, CALL_CLOSE, CALL_OPEN_PREFIX, END_OF_MSG, JSON_CLOSE,
    JSON_OPEN_PREFIX, MESSAGE_CLOSE, MESSAGE_OPEN_PREFIX, RESPONSE_CLOSE, RESPONSE_OPEN, SEP,
    SPACED_ARGUMENT_CLOSE, SPACED_ARGUMENT_OPEN_PREFIX, SPACED_CALL_CLOSE, SPACED_CALL_OPEN_PREFIX,
    SPACED_JSON_CLOSE, SPACED_JSON_OPEN_PREFIX, SPACED_MESSAGE_CLOSE, SPACED_MESSAGE_OPEN_PREFIX,
    SPACED_RESPONSE_CLOSE, SPACED_RESPONSE_OPEN, SPACED_TOOLS_CLOSE, SPACED_TOOLS_OPEN,
    TOOLS_CLOSE, TOOLS_OPEN, attr_value, encode_argument_value, parse_attrs,
};

/// Holdback bytes so a split close or outer/restart marker at the end of a chunk
/// is never partially emitted into an argument payload.
/// `SPACED_RESPONSE_CLOSE` (26 bytes) is the longest aborting or closing marker.
const ARG_BODY_HOLDBACK: usize = SPACED_RESPONSE_CLOSE.len() - 1;
/// Largest tag prefix inspected in `SeekingCall` / `InCall` before concluding non-call text.
const MAX_TAG_PREFIX_LEN: usize = SPACED_ARGUMENT_OPEN_PREFIX.len();

#[derive(Debug, Clone)]
struct ActiveCall {
    tool_name: String,
    in_tools: bool,
    committed: bool,
    has_args: bool,
    is_json_mode: bool,
    seen_keys: HashSet<String>,
}

#[derive(Debug, Clone)]
enum CursorState {
    /// Before `<|open|>tools<|sep|>` or between `<|close|>call<|sep|>` and the next call.
    SeekingCall { entered_tools: bool },
    /// Inside `<|open|>call ...<|sep|>`, expecting `<|open|>argument`, `<|open|>json`, or `<|close|>call<|sep|>`.
    InCall(ActiveCall),
    /// Inside `<|open|>argument key="K" type="string"<|sep|>`: streaming JSON-escaped string chunks.
    InStringArg(ActiveCall),
    /// Inside `<|open|>argument key="K" type="object"|"array"<|sep|>`: streaming lexically compacted JSON once `{`/`[` opens.
    InStructuredArg {
        call: ActiveCall,
        prefix: String,
        arg_type: String,
        value_start: usize,
        streaming: bool,
        in_json_string: bool,
        json_escaped: bool,
    },
    /// Inside `<|open|>argument key="K" type="number"|"boolean"|"null"|...<|sep|>`: buffered until `ARGUMENT_CLOSE`.
    InScalarArg {
        call: ActiveCall,
        prefix: String,
        arg_type: String,
        value_start: usize,
    },
    /// Inside `<|open|>json ...<|sep|>`: streaming verbatim bytes until `JSON_CLOSE`.
    InJsonArg(ActiveCall),
}

#[derive(Debug, Clone)]
pub(crate) struct KimiK3StreamCursor {
    allowed_tools: Option<HashSet<String>>,
    named_tool: Option<String>,
    scanned: usize,
    disabled: bool,
    tool_index: usize,
    state: CursorState,
    streamed: BTreeMap<usize, StreamedCall>,
}

impl KimiK3StreamCursor {
    pub(crate) fn new(
        tool_definitions: Option<&[ToolDefinition]>,
        named_tool: Option<&str>,
    ) -> Self {
        let allowed_tools = tool_definitions
            .filter(|defs| !defs.is_empty())
            .map(|defs| defs.iter().map(|d| d.name.clone()).collect());
        Self::with_filters(allowed_tools, named_tool.map(ToOwned::to_owned))
    }

    fn with_filters(allowed_tools: Option<HashSet<String>>, named_tool: Option<String>) -> Self {
        Self {
            allowed_tools,
            named_tool,
            scanned: 0,
            disabled: false,
            tool_index: 0,
            state: CursorState::SeekingCall {
                entered_tools: false,
            },
            streamed: BTreeMap::new(),
        }
    }

    pub(crate) fn reset(&mut self) {
        let allowed_tools = self.allowed_tools.clone();
        let named_tool = self.named_tool.clone();
        *self = Self::with_filters(allowed_tools, named_tool);
    }

    pub(crate) fn streamed(&self) -> &BTreeMap<usize, StreamedCall> {
        &self.streamed
    }

    fn is_allowed_tool(&self, name: &str) -> bool {
        if name.is_empty() {
            return false;
        }
        if let Some(required) = self.named_tool.as_deref()
            && name != required
        {
            return false;
        }
        self.allowed_tools
            .as_ref()
            .is_none_or(|allowed| allowed.contains(name))
    }

    fn emit_delta(&mut self, call: &mut ActiveCall, arguments: String, out: &mut Vec<GuidedDelta>) {
        if arguments.is_empty() && call.committed {
            return;
        }
        let name = if !call.committed {
            call.committed = true;
            Some(call.tool_name.clone())
        } else {
            None
        };
        self.streamed
            .entry(self.tool_index)
            .or_insert_with(|| StreamedCall {
                arguments: String::new(),
            })
            .arguments
            .push_str(&arguments);
        if let Some(last) = out.last_mut()
            && last.tool_index == self.tool_index
        {
            if last.name.is_none() {
                last.name = name;
            }
            last.arguments.push_str(&arguments);
        } else {
            out.push(GuidedDelta {
                tool_index: self.tool_index,
                name,
                arguments,
            });
        }
    }

    /// Advance forward over `payload` and append any newly streamable tool-call deltas to `out`.
    pub(crate) fn advance(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) {
        if self.disabled || payload.len() <= self.scanned {
            return;
        }

        loop {
            if self.disabled || self.scanned >= payload.len() {
                break;
            }
            let progressed = match &self.state {
                CursorState::SeekingCall { .. } => self.step_seeking_call(payload, out),
                CursorState::InCall(_) => self.step_in_call(payload, out),
                CursorState::InStringArg(_) => self.step_in_string_arg(payload, out),
                CursorState::InStructuredArg { .. } => self.step_in_structured_arg(payload, out),
                CursorState::InScalarArg { .. } => self.step_in_scalar_arg(payload, out),
                CursorState::InJsonArg(_) => self.step_in_json_arg(payload, out),
            };
            if !progressed {
                break;
            }
        }
    }

    fn step_seeking_call(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) -> bool {
        let entered_tools = match self.state {
            CursorState::SeekingCall { entered_tools } => entered_tools,
            _ => unreachable!(),
        };

        let rest = &payload[self.scanned..];
        let ws = rest.len() - rest.trim_start().len();
        if ws > 0 {
            self.scanned += ws;
            return true;
        }

        let rest = &payload[self.scanned..];
        if rest.is_empty() {
            return false;
        }

        // Consume outer `<|open|>tools<|sep|>` once.
        if !entered_tools {
            if let Some(len) = match_exact_marker(rest, TOOLS_OPEN, SPACED_TOOLS_OPEN) {
                self.scanned += len;
                self.state = CursorState::SeekingCall {
                    entered_tools: true,
                };
                return true;
            }
            // Non-tool framing spans (response / message / close) should never be streamed.
            if starts_with_any(
                rest,
                &[
                    RESPONSE_OPEN,
                    SPACED_RESPONSE_OPEN,
                    RESPONSE_CLOSE,
                    SPACED_RESPONSE_CLOSE,
                    MESSAGE_OPEN_PREFIX,
                    SPACED_MESSAGE_OPEN_PREFIX,
                    MESSAGE_CLOSE,
                    SPACED_MESSAGE_CLOSE,
                    END_OF_MSG,
                ],
            ) {
                self.disabled = true;
                return false;
            }
        }

        // Outer tools section closed — stop streaming cleanly and let completion reconcile.
        if starts_with_any(
            rest,
            &[
                TOOLS_CLOSE,
                SPACED_TOOLS_CLOSE,
                MESSAGE_CLOSE,
                SPACED_MESSAGE_CLOSE,
                END_OF_MSG,
            ],
        ) {
            self.disabled = true;
            return false;
        }

        // Check for `<|open|>call ...<|sep|>`.
        if let Some(prefix_len) =
            match_exact_marker(rest, CALL_OPEN_PREFIX, SPACED_CALL_OPEN_PREFIX)
        {
            let after_prefix = &rest[prefix_len..];
            let Some(sep_pos) = after_prefix.find(SEP) else {
                // Header not closed yet; wait for `<|sep|>`.
                return false;
            };
            let Some(attrs) = parse_attrs(&after_prefix[..sep_pos]) else {
                self.disabled = true;
                return false;
            };
            let tool_name = attr_value(&attrs, "tool").unwrap_or_default();
            if !self.is_allowed_tool(tool_name) {
                self.disabled = true;
                return false;
            }
            self.scanned += prefix_len + sep_pos + SEP.len();
            let mut call = ActiveCall {
                tool_name: tool_name.to_string(),
                in_tools: entered_tools,
                committed: false,
                has_args: false,
                is_json_mode: false,
                seen_keys: HashSet::new(),
            };
            // Commit the tool-call opener (`{id, type: "function", function: {name, arguments: ""}}`)
            // as soon as `<|open|>call tool="..." ...<|sep|>` closes, rather than waiting through
            // the first `<|open|>argument` header, scalar close, or structured/json holdback.
            // Same-chunk argument deltas coalesce into this `GuidedDelta` in `emit_delta`.
            self.emit_delta(&mut call, String::new(), out);
            self.state = CursorState::InCall(call);
            return true;
        }

        // Wait if `rest` could still become `TOOLS_OPEN`, `TOOLS_CLOSE`, or `CALL_OPEN_PREFIX`.
        let candidates: &[&str] = if entered_tools {
            &[
                CALL_OPEN_PREFIX,
                SPACED_CALL_OPEN_PREFIX,
                TOOLS_CLOSE,
                SPACED_TOOLS_CLOSE,
                MESSAGE_CLOSE,
                SPACED_MESSAGE_CLOSE,
                END_OF_MSG,
            ]
        } else {
            &[
                TOOLS_OPEN,
                SPACED_TOOLS_OPEN,
                CALL_OPEN_PREFIX,
                SPACED_CALL_OPEN_PREFIX,
            ]
        };
        if could_be_prefix_of_any(rest, candidates) {
            return false;
        }

        self.disabled = true;
        false
    }

    fn step_in_call(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) -> bool {
        let rest = &payload[self.scanned..];
        let ws = rest.len() - rest.trim_start().len();
        if ws > 0 {
            self.scanned += ws;
            return true;
        }
        let rest = &payload[self.scanned..];
        if rest.is_empty() {
            return false;
        }

        // 1. `<|close|>call<|sep|>`
        if let Some(close_len) = match_exact_marker(rest, CALL_CLOSE, SPACED_CALL_CLOSE) {
            let CursorState::InCall(mut call) = std::mem::replace(
                &mut self.state,
                CursorState::SeekingCall {
                    entered_tools: true,
                },
            ) else {
                unreachable!();
            };
            let in_tools = call.in_tools;
            if !call.is_json_mode {
                if !call.has_args {
                    // Empty argument object `{}`.
                    self.emit_delta(&mut call, "{}".to_string(), out);
                } else {
                    self.emit_delta(&mut call, "}".to_string(), out);
                }
            }
            self.scanned += close_len;
            self.tool_index += 1;
            if !in_tools {
                // Bare call ends the jailed span at this `CALL_CLOSE`; do not advance
                // into any trailing call that `handle_trailing_content` will re-jail.
                self.disabled = true;
                return false;
            }
            return true;
        }

        // 2. `<|open|>argument key="..." type="..."<|sep|>`
        if let Some(prefix_len) =
            match_exact_marker(rest, ARGUMENT_OPEN_PREFIX, SPACED_ARGUMENT_OPEN_PREFIX)
        {
            let after_prefix = &rest[prefix_len..];
            let Some(sep_pos) = after_prefix.find(SEP) else {
                return false;
            };
            let Some(attrs) = parse_attrs(&after_prefix[..sep_pos]) else {
                self.disabled = true;
                return false;
            };
            let key = attr_value(&attrs, "key").unwrap_or_default().to_string();
            let arg_type = attr_value(&attrs, "type").unwrap_or("string").to_string();

            let CursorState::InCall(mut call) = std::mem::replace(
                &mut self.state,
                CursorState::SeekingCall {
                    entered_tools: true,
                },
            ) else {
                unreachable!();
            };

            if call.is_json_mode || !call.seen_keys.insert(key.clone()) {
                // Duplicate key or mixed json+argument form: stop streaming so buffered parse owns it.
                self.disabled = true;
                return false;
            }

            let Ok(encoded_key) = serde_json::to_string(&key) else {
                self.disabled = true;
                return false;
            };
            let prefix = if !call.has_args {
                format!("{{{encoded_key}:")
            } else {
                format!(",{encoded_key}:")
            };

            self.scanned += prefix_len + sep_pos + SEP.len();
            if arg_type == "string" {
                call.has_args = true;
                self.emit_delta(&mut call, format!("{prefix}\""), out);
                self.state = CursorState::InStringArg(call);
            } else if matches!(arg_type.as_str(), "object" | "array") {
                self.state = CursorState::InStructuredArg {
                    call,
                    prefix,
                    arg_type,
                    value_start: self.scanned,
                    streaming: false,
                    in_json_string: false,
                    json_escaped: false,
                };
            } else {
                self.state = CursorState::InScalarArg {
                    call,
                    prefix,
                    arg_type,
                    value_start: self.scanned,
                };
            }
            return true;
        }

        // 3. `<|open|>json ...<|sep|>` (only valid as sole body before any argument)
        if let Some(prefix_len) =
            match_exact_marker(rest, JSON_OPEN_PREFIX, SPACED_JSON_OPEN_PREFIX)
        {
            let after_prefix = &rest[prefix_len..];
            let Some(sep_pos) = after_prefix.find(SEP) else {
                return false;
            };
            let CursorState::InCall(mut call) = std::mem::replace(
                &mut self.state,
                CursorState::SeekingCall {
                    entered_tools: true,
                },
            ) else {
                unreachable!();
            };
            if call.has_args || call.is_json_mode {
                self.disabled = true;
                return false;
            }
            call.is_json_mode = true;
            self.scanned += prefix_len + sep_pos + SEP.len();
            self.state = CursorState::InJsonArg(call);
            return true;
        }

        let candidates = [
            CALL_CLOSE,
            SPACED_CALL_CLOSE,
            ARGUMENT_OPEN_PREFIX,
            SPACED_ARGUMENT_OPEN_PREFIX,
            JSON_OPEN_PREFIX,
            SPACED_JSON_OPEN_PREFIX,
        ];
        if could_be_prefix_of_any(rest, &candidates) {
            return false;
        }

        if rest.len() > MAX_TAG_PREFIX_LEN {
            self.disabled = true;
        }
        false
    }

    fn step_in_string_arg(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) -> bool {
        let rest = &payload[self.scanned..];
        if rest.is_empty() {
            return false;
        }

        // Bail out if an outer close or response-tools restart appears before ARGUMENT_CLOSE.
        if let Some((close_rel, close_len)) =
            find_first_marker(rest, ARGUMENT_CLOSE, SPACED_ARGUMENT_CLOSE)
        {
            let slice = &rest[..close_rel];
            if contains_aborting_marker(slice) {
                self.disabled = true;
                return false;
            }
            let CursorState::InStringArg(mut call) = std::mem::replace(
                &mut self.state,
                CursorState::SeekingCall {
                    entered_tools: true,
                },
            ) else {
                unreachable!();
            };
            let mut frag = escape_json_string_fragment(slice);
            frag.push('"');
            self.emit_delta(&mut call, frag, out);
            self.scanned += close_rel + close_len;
            self.state = CursorState::InCall(call);
            return true;
        }

        // Scan full `rest` for outer/restart markers before releasing any bytes so a marker
        // straddling `safe_rel` cannot be partially emitted into the argument payload.
        if contains_aborting_marker(rest) {
            self.disabled = true;
            return false;
        }
        if rest.len() <= ARG_BODY_HOLDBACK {
            return false;
        }
        let safe_rel = floor_char_boundary(rest, rest.len() - ARG_BODY_HOLDBACK);
        if safe_rel == 0 {
            return false;
        }
        let slice = &rest[..safe_rel];
        let CursorState::InStringArg(mut call) = std::mem::replace(
            &mut self.state,
            CursorState::SeekingCall {
                entered_tools: true,
            },
        ) else {
            unreachable!();
        };
        let frag = escape_json_string_fragment(slice);
        self.emit_delta(&mut call, frag, out);
        self.scanned += safe_rel;
        self.state = CursorState::InStringArg(call);
        false
    }

    fn step_in_structured_arg(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) -> bool {
        let (value_start, streaming) = match &self.state {
            CursorState::InStructuredArg {
                value_start,
                streaming,
                ..
            } => (*value_start, *streaming),
            _ => unreachable!(),
        };

        let rest = &payload[self.scanned..];
        if rest.is_empty() {
            return false;
        }

        if let Some((close_rel, close_len)) =
            find_first_marker(rest, ARGUMENT_CLOSE, SPACED_ARGUMENT_CLOSE)
        {
            let close_abs = self.scanned + close_rel;
            let check_slice = if streaming {
                &payload[self.scanned..close_abs]
            } else {
                &payload[value_start..close_abs]
            };
            if contains_aborting_marker(check_slice) {
                self.disabled = true;
                return false;
            }
            let CursorState::InStructuredArg {
                mut call,
                prefix,
                arg_type,
                value_start,
                streaming,
                mut in_json_string,
                mut json_escaped,
            } = std::mem::replace(
                &mut self.state,
                CursorState::SeekingCall {
                    entered_tools: true,
                },
            )
            else {
                unreachable!();
            };

            if streaming {
                let tail = &payload[self.scanned..close_abs];
                let compacted = compact_json_chunk(tail, &mut in_json_string, &mut json_escaped);
                if !compacted.is_empty() {
                    self.emit_delta(&mut call, compacted, out);
                }
            } else {
                let raw = &payload[value_start..close_abs];
                let encoded = encode_argument_value(&arg_type, raw);
                call.has_args = true;
                self.emit_delta(&mut call, format!("{prefix}{encoded}"), out);
            }
            self.scanned = close_abs + close_len;
            self.state = CursorState::InCall(call);
            return true;
        }

        // Not closed yet: check whether we can start/continue incremental compacted JSON streaming.
        if contains_aborting_marker(rest) {
            self.disabled = true;
            return false;
        }
        if rest.len() <= ARG_BODY_HOLDBACK {
            return false;
        }
        let safe_rel = floor_char_boundary(rest, rest.len() - ARG_BODY_HOLDBACK);
        if safe_rel == 0 {
            return false;
        }
        let slice = &rest[..safe_rel];

        if !streaming {
            // Only stream incrementally if the first non-whitespace byte is `{` or `[`.
            let full_so_far = &payload[value_start..self.scanned + safe_rel];
            let trimmed = full_so_far.trim_start();
            let Some(first) = trimmed.chars().next() else {
                return false;
            };
            if first != '{' && first != '[' {
                // Non-JSON literal; wait for `ARGUMENT_CLOSE` so `encode_argument_value` handles fallback.
                return false;
            }
        }

        let CursorState::InStructuredArg {
            mut call,
            prefix,
            arg_type,
            value_start,
            mut streaming,
            mut in_json_string,
            mut json_escaped,
        } = std::mem::replace(
            &mut self.state,
            CursorState::SeekingCall {
                entered_tools: true,
            },
        )
        else {
            unreachable!();
        };

        let compacted = compact_json_chunk(slice, &mut in_json_string, &mut json_escaped);
        let to_emit = if !streaming {
            streaming = true;
            call.has_args = true;
            format!("{prefix}{compacted}")
        } else {
            compacted
        };
        if !to_emit.is_empty() {
            self.emit_delta(&mut call, to_emit, out);
        }
        self.scanned += safe_rel;
        self.state = CursorState::InStructuredArg {
            call,
            prefix,
            arg_type,
            value_start,
            streaming,
            in_json_string,
            json_escaped,
        };
        false
    }

    fn step_in_scalar_arg(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) -> bool {
        let rest = &payload[self.scanned..];
        let Some((close_rel, close_len)) =
            find_first_marker(rest, ARGUMENT_CLOSE, SPACED_ARGUMENT_CLOSE)
        else {
            if contains_aborting_marker(rest) {
                self.disabled = true;
            }
            return false;
        };
        let close_abs = self.scanned + close_rel;
        let value_start = match &self.state {
            CursorState::InScalarArg { value_start, .. } => *value_start,
            _ => unreachable!(),
        };
        if contains_aborting_marker(&payload[value_start..close_abs]) {
            self.disabled = true;
            return false;
        }
        let CursorState::InScalarArg {
            mut call,
            prefix,
            arg_type,
            value_start,
        } = std::mem::replace(
            &mut self.state,
            CursorState::SeekingCall {
                entered_tools: true,
            },
        )
        else {
            unreachable!();
        };
        let raw = &payload[value_start..close_abs];
        let encoded = encode_argument_value(&arg_type, raw);
        call.has_args = true;
        self.emit_delta(&mut call, format!("{prefix}{encoded}"), out);
        self.scanned = close_abs + close_len;
        self.state = CursorState::InCall(call);
        true
    }

    fn step_in_json_arg(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) -> bool {
        let rest = &payload[self.scanned..];
        if rest.is_empty() {
            return false;
        }
        if let Some((close_rel, close_len)) = find_first_marker(rest, JSON_CLOSE, SPACED_JSON_CLOSE)
        {
            let slice = &rest[..close_rel];
            if contains_aborting_marker(slice) {
                self.disabled = true;
                return false;
            }
            let CursorState::InJsonArg(mut call) = std::mem::replace(
                &mut self.state,
                CursorState::SeekingCall {
                    entered_tools: true,
                },
            ) else {
                unreachable!();
            };
            call.has_args = true;
            if !slice.is_empty() || !call.committed {
                self.emit_delta(&mut call, slice.to_string(), out);
            }
            self.scanned += close_rel + close_len;
            self.state = CursorState::InCall(call);
            return true;
        }

        if contains_aborting_marker(rest) {
            self.disabled = true;
            return false;
        }
        if rest.len() <= ARG_BODY_HOLDBACK {
            return false;
        }
        let safe_rel = floor_char_boundary(rest, rest.len() - ARG_BODY_HOLDBACK);
        if safe_rel == 0 {
            return false;
        }
        let slice = &rest[..safe_rel];
        let CursorState::InJsonArg(mut call) = std::mem::replace(
            &mut self.state,
            CursorState::SeekingCall {
                entered_tools: true,
            },
        ) else {
            unreachable!();
        };
        self.emit_delta(&mut call, slice.to_string(), out);
        self.scanned += safe_rel;
        self.state = CursorState::InJsonArg(call);
        false
    }
}

/// JSON-escape a string fragment identically to `serde_json::to_string`, without outer quotes.
fn escape_json_string_fragment(raw: &str) -> String {
    let serialized = serde_json::to_string(raw).expect("serializing a Rust string cannot fail");
    serialized[1..serialized.len() - 1].to_string()
}

/// Stateful incremental lexical JSON compactor matching `kimi_k3_parser::compact_json_lexically`.
fn compact_json_chunk(raw: &str, in_string: &mut bool, escaped: &mut bool) -> String {
    let mut output = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if *in_string {
            output.push(ch);
            if *escaped {
                *escaped = false;
            } else if ch == '\\' {
                *escaped = true;
            } else if ch == '"' {
                *in_string = false;
            }
        } else if ch == '"' {
            *in_string = true;
            output.push(ch);
        } else if !ch.is_whitespace() {
            output.push(ch);
        }
    }
    output
}

fn match_exact_marker(rest: &str, canonical: &str, spaced: &str) -> Option<usize> {
    if rest.starts_with(canonical) {
        Some(canonical.len())
    } else if rest.starts_with(spaced) {
        Some(spaced.len())
    } else {
        None
    }
}

fn find_first_marker(rest: &str, canonical: &str, spaced: &str) -> Option<(usize, usize)> {
    match (rest.find(canonical), rest.find(spaced)) {
        (Some(a), Some(b)) => {
            if a <= b {
                Some((a, canonical.len()))
            } else {
                Some((b, spaced.len()))
            }
        }
        (Some(a), None) => Some((a, canonical.len())),
        (None, Some(b)) => Some((b, spaced.len())),
        (None, None) => None,
    }
}

fn starts_with_any(rest: &str, markers: &[&str]) -> bool {
    markers.iter().any(|m| rest.starts_with(m))
}

fn could_be_prefix_of_any(rest: &str, markers: &[&str]) -> bool {
    markers.iter().any(|m| m.starts_with(rest))
}

fn contains_aborting_marker(slice: &str) -> bool {
    [
        RESPONSE_CLOSE,
        SPACED_RESPONSE_CLOSE,
        CALL_CLOSE,
        SPACED_CALL_CLOSE,
        TOOLS_CLOSE,
        SPACED_TOOLS_CLOSE,
        MESSAGE_CLOSE,
        SPACED_MESSAGE_CLOSE,
        END_OF_MSG,
    ]
    .iter()
    .any(|marker| slice.contains(marker))
}

fn floor_char_boundary(s: &str, mut index: usize) -> usize {
    if index >= s.len() {
        return s.len();
    }
    while index > 0 && !s.is_char_boundary(index) {
        index -= 1;
    }
    index
}
