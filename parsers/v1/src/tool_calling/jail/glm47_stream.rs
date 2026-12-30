// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Forward-only incremental streaming cursor for GLM-4.7 / GLM-5.x XML tool calls.
//!
//! While `JailedStream` holds a GLM-4.7 `<tool_call>NAME<arg_key>...</arg_key><arg_value>...</arg_value></tool_call>`
//! span until either a following `<tool_call>` or EOF confirms the closing boundary
//! (because GLM writes string arguments raw and a heredoc can embed literal markup),
//! holding back ALL SSE deltas until EOF inflates TTFT / `fe_first_token_postprocess_ms`
//! to ~80%+ of total generation time on direct tool-call turns (up to 17+ seconds) and
//! prevents incremental argument streaming on large file edits.
//!
//! [`Glm47StreamCursor`] advances strictly forward over **Call 0** of the jailed buffer
//! and emits exact byte-for-byte prefixes of the JSON arguments that
//! [`crate::tool_calling::xml::try_tool_call_parse_glm47`] will rebuild at completion:
//!
//! 1. **Immediate opener (~3–4 tokens):** Once `<tool_call>NAME` is delimited by
//!    `<arg_key>` or `</tool_call>` and `NAME` is a declared tool (matching any
//!    `named_tool` filter), the cursor immediately commits `{id, type: "function",
//!    function: {name, arguments: ""}}` (or `"{}"` for zero-arg calls).
//! 2. **Live `string` parameter streaming:** For any declared, unseen parameter whose
//!    JSON Schema admits strictly `string` (`types.single() == Some("string")`),
//!    `coerce_param_value` delivers raw UTF-8 text verbatim with no trimming, no XML
//!    entity decoding, and no JSON coercion. Because `serde_json` string escaping is a
//!    strict character-wise homomorphism over UTF-8, the cursor emits `{"key":"` (or
//!    `,"key":"`) immediately and streams every chunk live, holding back at most
//!    `max_tag_len - 1` bytes (11 bytes) so split tags never leak and `LiteralBalance`
//!    remains chunk-split-invariant.
//! 3. **Safe markup-in-values boundary handling:** At any `</arg_value>`, the cursor
//!    pauses and reuses [`Glm47Scanner::continuation`] + [`Glm47LiteralBalance`]. It only
//!    closes the JSON string (`"` or `"}`) when `class == 0` (`balance.closed()` and
//!    `Continuation::Structural(Strength::Strong)` — i.e. followed by an unseen declared
//!    `<arg_key>...</arg_key><arg_value>` or `</tool_call>` + next declared `<tool_call>`).
//!    On any ambiguous, weak, unbalanced, or literal `</arg_value>`, it stops advancing
//!    without emitting `"` or `</arg_value>`, letting `reconcile_streamed_calls` deliver
//!    the exact verified remainder at completion/EOF.
//! 4. **Non-string / untyped / union parameters:** Buffered until `Glm47Scanner::value_end`
//!    decides `class == 0`, then serialized identically via `serialize_coerced_param_value`,
//!    with O(chunk) tag-presence gating so large array/object payloads do not rescan.
//! 5. **Single-call span boundary:** The cursor stops once Call 0 closes so it never
//!    crosses into a trailing Call 1 that `emit_completed_jail` will split off and re-jail.

use std::collections::{BTreeMap, HashSet};

use super::guided_stream::{GuidedDelta, StreamedCall};
use crate::tool_calling::ToolDefinition;
use crate::tool_calling::config::Glm47ParserConfig;
use crate::tool_calling::schema::SchemaTypes;
use crate::tool_calling::xml::{
    Glm47Continuation, Glm47LiteralBalance, Glm47Scanner, Glm47Strength, Glm47Tag,
    contains_glm47_tag, glm47_param_types, glm47_serialize_coerced_param_value,
};

#[derive(Debug, Clone)]
struct ActiveCall {
    tool_name: String,
    committed: bool,
    has_args: bool,
    given_keys: Vec<String>,
    seen_keys: HashSet<String>,
}

#[derive(Debug, Clone)]
enum CursorState {
    /// Before `<tool_call>NAME(<arg_key>|</tool_call>)`.
    SeekingCall,
    /// Inside Call 0 after `NAME` (or a decided `</arg_value>`), expecting `<arg_key>` or `</tool_call>`.
    InCall(ActiveCall),
    /// Inside a strictly-`string` `<arg_value>...</arg_value>`: streaming JSON-escaped fragments.
    InStringArg {
        call: ActiveCall,
        balance: Glm47LiteralBalance,
    },
    /// Paused at a `</arg_value>` at `self.scanned` inside a strictly-`string` parameter.
    AtStringValueEnd {
        call: ActiveCall,
        balance: Glm47LiteralBalance,
    },
    /// Inside a non-string / union / untyped `<arg_value>...</arg_value>`: buffered until decided.
    InBufferedArg {
        call: ActiveCall,
        prefix: String,
        types: Option<SchemaTypes>,
        value_start: usize,
        checked_len: usize,
    },
}

/// Forward-only incremental streaming cursor for GLM-4.7 tool calls.
#[derive(Debug, Clone)]
pub(crate) struct Glm47StreamCursor {
    config: Glm47ParserConfig,
    max_tag_len: usize,
    tools: Vec<ToolDefinition>,
    named_tool: Option<String>,
    scanned: usize,
    disabled: bool,
    state: CursorState,
    streamed: BTreeMap<usize, StreamedCall>,
}

impl Glm47StreamCursor {
    pub(crate) fn new(
        config: Glm47ParserConfig,
        tools: &[ToolDefinition],
        named_tool: Option<&str>,
    ) -> Self {
        let max_tag_len = [
            config.tool_call_start.len(),
            config.tool_call_end.len(),
            config.arg_key_start.len(),
            config.arg_key_end.len(),
            config.arg_value_start.len(),
            config.arg_value_end.len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(12);
        Self {
            config,
            max_tag_len,
            tools: tools.to_vec(),
            named_tool: named_tool.map(ToOwned::to_owned),
            scanned: 0,
            disabled: false,
            state: CursorState::SeekingCall,
            streamed: BTreeMap::new(),
        }
    }

    pub(crate) fn reset(&mut self) {
        self.scanned = 0;
        self.disabled = false;
        self.state = CursorState::SeekingCall;
        self.streamed.clear();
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
        // Only stream calls declared in the request's tool list. Undeclared calls
        // may be demoted to prose by `Glm47Scanner::stands_as_call` if followed by text.
        self.tools.iter().any(|t| t.name == name)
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
            .entry(0)
            .or_insert_with(|| StreamedCall {
                arguments: String::new(),
            })
            .arguments
            .push_str(&arguments);
        if let Some(last) = out.last_mut()
            && last.tool_index == 0
        {
            if last.name.is_none() {
                last.name = name;
            }
            last.arguments.push_str(&arguments);
        } else {
            out.push(GuidedDelta {
                tool_index: 0,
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
                CursorState::SeekingCall => self.step_seeking_call(payload, out),
                CursorState::InCall(_) => self.step_in_call(payload, out),
                CursorState::InStringArg { .. } => self.step_in_string_arg(payload, out),
                CursorState::AtStringValueEnd { .. } => self.step_at_string_value_end(payload, out),
                CursorState::InBufferedArg { .. } => self.step_in_buffered_arg(payload, out),
            };
            if !progressed {
                break;
            }
        }
    }

    fn step_seeking_call(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) -> bool {
        let scanner = Glm47Scanner::new(payload, &self.config, Some(&self.tools), false);
        let pos = scanner.skip_ws(self.scanned);
        self.scanned = pos;
        if pos >= payload.len() {
            return false;
        }

        match scanner.tag_at(pos, Glm47Tag::CallStart) {
            Some(true) => {}
            None => return false,
            Some(false) => {
                // Bare call body or unexpected prefix: let buffered parser handle it.
                self.disabled = true;
                return false;
            }
        }

        let after_start = pos + self.config.tool_call_start.len();
        let (name, next_pos) = match scanner.call_name(after_start) {
            Ok(found) => found,
            Err(true) => return false,
            Err(false) => {
                self.disabled = true;
                return false;
            }
        };

        if !self.is_allowed_tool(name) {
            self.disabled = true;
            return false;
        }

        let mut call = ActiveCall {
            tool_name: name.to_string(),
            committed: false,
            has_args: false,
            given_keys: Vec::new(),
            seen_keys: HashSet::new(),
        };

        // Zero-arg call (`<tool_call>NAME</tool_call>`): emit `{}` immediately and
        // finish Call 0 before any trailing call.
        if scanner.tag_at(next_pos, Glm47Tag::CallEnd) == Some(true) {
            self.emit_delta(&mut call, "{}".to_string(), out);
            self.scanned = next_pos + self.config.tool_call_end.len();
            self.disabled = true;
            return false;
        }

        // Delimited by `<arg_key>`: commit `{id, type, name, arguments: ""}` immediately
        // so clients and TTFT trackers observe the tool call as soon as the name closes.
        // If `<arg_key>k</arg_key><arg_value>...` is already in this chunk, the loop
        // immediately coalesces the argument prefix into this same delta.
        self.emit_delta(&mut call, String::new(), out);
        self.scanned = next_pos;
        self.state = CursorState::InCall(call);
        true
    }

    fn step_in_call(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) -> bool {
        let scanner = Glm47Scanner::new(payload, &self.config, Some(&self.tools), false);
        let pos = scanner.skip_ws(self.scanned);
        self.scanned = pos;
        if pos >= payload.len() {
            return false;
        }

        match (
            scanner.tag_at(pos, Glm47Tag::CallEnd),
            scanner.tag_at(pos, Glm47Tag::KeyStart),
        ) {
            (Some(true), _) => {
                let CursorState::InCall(mut call) =
                    std::mem::replace(&mut self.state, CursorState::SeekingCall)
                else {
                    unreachable!();
                };
                let closing = if call.has_args { "}" } else { "{}" };
                self.emit_delta(&mut call, closing.to_string(), out);
                self.scanned = pos + self.config.tool_call_end.len();
                // Stop at the end of Call 0 so we never cross into a trailing Call 1.
                self.disabled = true;
                return false;
            }
            (_, Some(true)) => {}
            (None, _) | (_, None) => return false,
            _ => {
                self.disabled = true;
                return false;
            }
        }

        let tool_name = match &self.state {
            CursorState::InCall(call) => call.tool_name.clone(),
            _ => unreachable!(),
        };

        let (key, value_start) = match scanner.key_then_value(&tool_name, pos) {
            Ok((k, vs)) => (k.to_string(), vs),
            Err(true) => return false,
            Err(false) => {
                self.disabled = true;
                return false;
            }
        };

        let CursorState::InCall(mut call) =
            std::mem::replace(&mut self.state, CursorState::SeekingCall)
        else {
            unreachable!();
        };

        if !call.seen_keys.insert(key.clone()) {
            // Duplicate key: `build_tool_call` overwrites the earlier entry in place,
            // so stop streaming and let completion handle the remaining bytes.
            self.disabled = true;
            return false;
        }
        call.given_keys.push(key.clone());

        let Ok(encoded_key) = serde_json::to_string(&key) else {
            self.disabled = true;
            return false;
        };
        let prefix = if !call.has_args {
            format!("{{{encoded_key}:")
        } else {
            format!(",{encoded_key}:")
        };

        let types = glm47_param_types(Some(&self.tools), &call.tool_name, &key);
        let strictly_string = types.and_then(SchemaTypes::single) == Some("string");

        self.scanned = value_start;
        if strictly_string {
            call.has_args = true;
            self.emit_delta(&mut call, format!("{prefix}\""), out);
            self.state = CursorState::InStringArg {
                call,
                balance: Glm47LiteralBalance::default(),
            };
        } else {
            self.state = CursorState::InBufferedArg {
                call,
                prefix,
                types,
                value_start,
                checked_len: value_start,
            };
        }
        true
    }

    fn step_in_string_arg(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) -> bool {
        let rest = &payload[self.scanned..];
        if rest.is_empty() {
            return false;
        }

        let scanner = Glm47Scanner::new(payload, &self.config, Some(&self.tools), false);

        // Find any complete `</arg_value>` in the unconsumed tail.
        if let Some(close_rel) = rest.find(self.config.arg_value_end.as_str()) {
            let close_abs = self.scanned + close_rel;
            let CursorState::InStringArg {
                mut call,
                mut balance,
            } = std::mem::replace(&mut self.state, CursorState::SeekingCall)
            else {
                unreachable!();
            };

            // Update literal tag balance for every complete tag strictly before `close_abs`.
            let mut tag_pos = self.scanned;
            while let Some((at, tag)) = scanner.next_tag(tag_pos) {
                if at >= close_abs {
                    break;
                }
                balance.add(tag);
                tag_pos = at + tag.text(&self.config).len();
            }

            if close_rel > 0 {
                let frag = escape_json_string_fragment(&payload[self.scanned..close_abs]);
                self.emit_delta(&mut call, frag, out);
            }
            self.scanned = close_abs;
            self.state = CursorState::AtStringValueEnd { call, balance };
            return true;
        }

        // No `</arg_value>` yet: hold back `max_tag_len - 1` bytes so neither a split
        // `</arg_value>` nor a split literal balance tag (`<tool_call>`, `</tool_call>`,
        // `<arg_value>`) is ever emitted or skipped across a chunk boundary.
        let holdback = self.max_tag_len.saturating_sub(1);
        if rest.len() <= holdback {
            return false;
        }
        let mut limit_rel = floor_char_boundary(rest, rest.len() - holdback);
        if limit_rel == 0 {
            return false;
        }

        let CursorState::InStringArg {
            mut call,
            mut balance,
        } = std::mem::replace(&mut self.state, CursorState::SeekingCall)
        else {
            unreachable!();
        };

        let mut tag_pos = self.scanned;
        let limit_abs = self.scanned + limit_rel;
        while let Some((at, tag)) = scanner.next_tag(tag_pos) {
            if at >= limit_abs {
                break;
            }
            let tag_end = at + tag.text(&self.config).len();
            if tag_end > limit_abs {
                // Clamp before any complete tag straddling `limit_abs` so it is seen whole
                // on the next chunk and `balance` stays chunk-split invariant.
                limit_rel = at - self.scanned;
                break;
            }
            balance.add(tag);
            tag_pos = tag_end;
        }

        if limit_rel > 0 {
            let frag = escape_json_string_fragment(&rest[..limit_rel]);
            self.emit_delta(&mut call, frag, out);
            self.scanned += limit_rel;
        }
        self.state = CursorState::InStringArg { call, balance };
        false
    }

    fn step_at_string_value_end(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) -> bool {
        let (tool_name, given_keys, balance_closed) = match &self.state {
            CursorState::AtStringValueEnd { call, balance } => (
                call.tool_name.clone(),
                call.given_keys.clone(),
                balance.closed(),
            ),
            _ => unreachable!(),
        };

        // Only a balanced `class == 0` candidate can be decided mid-stream. If literal
        // tags inside the value left `balance` unbalanced, stop advancing so `Glm47Scanner`
        // at completion/EOF owns the exact boundary and closing remainder.
        if !balance_closed {
            self.disabled = true;
            return false;
        }

        let scanner = Glm47Scanner::new(payload, &self.config, Some(&self.tools), false);
        let given_refs: Vec<&str> = given_keys.iter().map(String::as_str).collect();
        match scanner.continuation(&tool_name, &given_refs, self.scanned) {
            Glm47Continuation::Undecided => false,
            Glm47Continuation::Structural(Glm47Strength::Strong) => {
                let CursorState::AtStringValueEnd { mut call, .. } =
                    std::mem::replace(&mut self.state, CursorState::SeekingCall)
                else {
                    unreachable!();
                };
                let after_value_end = self.scanned + self.config.arg_value_end.len();
                let next_pos = scanner.skip_ws(after_value_end);
                if scanner.tag_at(next_pos, Glm47Tag::CallEnd) == Some(true) {
                    // Followed by `</tool_call>` + next declared `<tool_call>`: Call 0 is done.
                    self.emit_delta(&mut call, "\"}".to_string(), out);
                    self.scanned = next_pos + self.config.tool_call_end.len();
                    self.disabled = true;
                    return false;
                }
                // Followed by an unseen declared `<arg_key>...<arg_value>`: close string and continue.
                self.emit_delta(&mut call, "\"".to_string(), out);
                self.scanned = after_value_end;
                self.state = CursorState::InCall(call);
                true
            }
            // Weak or Literal `</arg_value>`: stop streaming and let `Glm47Scanner` /
            // `parse_tool_call_block` resolve the remainder at completion/EOF.
            Glm47Continuation::Structural(Glm47Strength::Weak) | Glm47Continuation::Literal => {
                self.disabled = true;
                false
            }
        }
    }

    fn step_in_buffered_arg(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) -> bool {
        let (tool_name, given_keys, value_start, checked_len) = match &self.state {
            CursorState::InBufferedArg {
                call,
                value_start,
                checked_len,
                ..
            } => (
                call.tool_name.clone(),
                call.given_keys.clone(),
                *value_start,
                *checked_len,
            ),
            _ => unreachable!(),
        };

        // O(chunk) gate: only run `value_end` when a GLM tag appears in the newly appended tail.
        let overlap = self.max_tag_len.saturating_sub(1);
        let tail_start = floor_char_boundary(
            payload,
            checked_len.min(payload.len()).saturating_sub(overlap),
        );
        let has_tag = contains_glm47_tag(&payload[tail_start..], &self.config);
        if let CursorState::InBufferedArg { checked_len, .. } = &mut self.state {
            *checked_len = payload.len();
        }
        if !has_tag {
            return false;
        }

        let scanner = Glm47Scanner::new(payload, &self.config, Some(&self.tools), false);
        let given_refs: Vec<&str> = given_keys.iter().map(String::as_str).collect();
        let value_end = match scanner.value_end(&tool_name, &given_refs, value_start) {
            Ok(end) => end,
            Err(true) => return false,
            Err(false) => {
                self.disabled = true;
                return false;
            }
        };

        let CursorState::InBufferedArg {
            mut call,
            prefix,
            types,
            value_start,
            ..
        } = std::mem::replace(&mut self.state, CursorState::SeekingCall)
        else {
            unreachable!();
        };

        let raw = &payload[value_start..value_end];
        let Ok(encoded_value) = glm47_serialize_coerced_param_value(raw, types) else {
            self.disabled = true;
            return false;
        };
        call.has_args = true;
        self.emit_delta(&mut call, format!("{prefix}{encoded_value}"), out);
        self.scanned = value_end + self.config.arg_value_end.len();
        self.state = CursorState::InCall(call);
        true
    }
}

/// JSON-escape a string fragment identically to `serde_json::to_string`, without outer quotes.
fn escape_json_string_fragment(raw: &str) -> String {
    let serialized = serde_json::to_string(raw).expect("serializing a Rust string cannot fail");
    serialized[1..serialized.len() - 1].to_string()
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool_calling::xml::try_tool_call_parse_glm47;
    use serde_json::json;

    fn sample_tools() -> Vec<ToolDefinition> {
        vec![
            ToolDefinition {
                name: "edit_file".to_string(),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "line": {"type": "integer"},
                        "dry_run": {"type": "boolean"},
                        "edits": {"type": "array"}
                    }
                })),
                strict: None,
            },
            ToolDefinition {
                name: "get_time".to_string(),
                parameters: Some(json!({"type": "object", "properties": {}})),
                strict: None,
            },
            ToolDefinition {
                name: "bash".to_string(),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "timeout": {"type": "integer"}
                    }
                })),
                strict: None,
            },
        ]
    }

    fn reassemble(deltas: &[GuidedDelta]) -> BTreeMap<usize, (Option<String>, String)> {
        let mut by_idx: BTreeMap<usize, (Option<String>, String)> = BTreeMap::new();
        for d in deltas {
            let entry = by_idx.entry(d.tool_index).or_default();
            if let Some(name) = &d.name {
                assert!(
                    entry.0.is_none(),
                    "duplicate name delta for {}",
                    d.tool_index
                );
                entry.0 = Some(name.clone());
            }
            entry.1.push_str(&d.arguments);
        }
        by_idx
    }

    #[test]
    fn emits_name_immediately_when_arg_key_opens() {
        let tools = sample_tools();
        let mut cursor = Glm47StreamCursor::new(Glm47ParserConfig::default(), &tools, None);
        let mut out = Vec::new();

        cursor.advance("<tool_call>", &mut out);
        assert!(out.is_empty());

        cursor.advance("<tool_call>edit_file", &mut out);
        assert!(out.is_empty(), "name could still be extended");

        cursor.advance("<tool_call>edit_file<arg_key>", &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].tool_index, 0);
        assert_eq!(out[0].name.as_deref(), Some("edit_file"));
        assert_eq!(out[0].arguments, "");
    }

    #[test]
    fn streams_string_arguments_incrementally_and_matches_batch_prefix() {
        let tools = sample_tools();
        let payload = "<tool_call>edit_file<arg_key>path</arg_key><arg_value>src/main.rs</arg_value><arg_key>content</arg_key><arg_value>fn main() {\n    println!(\"héllo &amp; 🚀\");\n}\n</arg_value></tool_call>";
        let (batch_calls, _) =
            try_tool_call_parse_glm47(payload, &Glm47ParserConfig::default(), Some(&tools))
                .unwrap();
        let expected_args = &batch_calls[0].function.arguments;

        for step in [1, 2, 3, 5, 7, 13, 32] {
            let mut cursor = Glm47StreamCursor::new(Glm47ParserConfig::default(), &tools, None);
            let mut all_deltas = Vec::new();
            let mut emission_points = Vec::new();
            let mut pos = 0;
            while pos < payload.len() {
                let mut next = (pos + step).min(payload.len());
                while next < payload.len() && !payload.is_char_boundary(next) {
                    next += 1;
                }
                let mut chunk_deltas = Vec::new();
                cursor.advance(&payload[..next], &mut chunk_deltas);
                if !chunk_deltas.is_empty() {
                    emission_points.push(next);
                    all_deltas.extend(chunk_deltas);
                }
                pos = next;
            }

            let merged = reassemble(&all_deltas);
            assert_eq!(merged[&0].0.as_deref(), Some("edit_file"));
            assert!(
                expected_args.starts_with(&merged[&0].1),
                "step={step}: streamed {:?} is not a prefix of batch {:?}",
                merged[&0].1,
                expected_args
            );
            assert!(
                emission_points[0] <= "<tool_call>edit_file<arg_key>".len() + step,
                "step={step}: first emission arrived too late at byte {}",
                emission_points[0]
            );
            assert!(
                emission_points.len() >= 4,
                "step={step}: expected incremental streaming across chunks, got {} emissions",
                emission_points.len()
            );
        }
    }

    #[test]
    fn mixed_non_string_then_string_parameters_prefix_exact() {
        let tools = sample_tools();
        let payload = "<tool_call>edit_file<arg_key>line</arg_key><arg_value>42</arg_value><arg_key>dry_run</arg_key><arg_value>true</arg_value><arg_key>content</arg_key><arg_value>hello world from glm54</arg_value></tool_call>";
        let (batch_calls, _) =
            try_tool_call_parse_glm47(payload, &Glm47ParserConfig::default(), Some(&tools))
                .unwrap();
        let expected_args = &batch_calls[0].function.arguments;

        let mut cursor = Glm47StreamCursor::new(Glm47ParserConfig::default(), &tools, None);
        let mut all_deltas = Vec::new();
        for (idx, ch) in payload.char_indices() {
            cursor.advance(&payload[..idx + ch.len_utf8()], &mut all_deltas);
        }

        let merged = reassemble(&all_deltas);
        assert_eq!(merged[&0].0.as_deref(), Some("edit_file"));
        assert!(expected_args.starts_with(&merged[&0].1));
        assert_eq!(
            merged[&0].1,
            r#"{"line":42,"dry_run":true,"content":"hello world from glm54"#
        );
    }

    #[test]
    fn zero_arg_tool_call_emits_empty_object() {
        let tools = sample_tools();
        let mut cursor = Glm47StreamCursor::new(Glm47ParserConfig::default(), &tools, None);
        let mut out = Vec::new();

        cursor.advance("<tool_call>get_time</tool_call>", &mut out);
        let merged = reassemble(&out);
        assert_eq!(merged[&0], (Some("get_time".to_string()), "{}".to_string()));
    }

    #[test]
    fn stops_before_second_call_in_same_chunk() {
        let tools = sample_tools();
        let payload = "<tool_call>bash<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call><tool_call>bash<arg_key>command</arg_key><arg_value>pwd</arg_value></tool_call>";
        let mut cursor = Glm47StreamCursor::new(Glm47ParserConfig::default(), &tools, None);
        let mut out = Vec::new();

        cursor.advance(payload, &mut out);
        let merged = reassemble(&out);
        assert_eq!(merged.len(), 1);
        assert_eq!(
            merged[&0],
            (Some("bash".to_string()), r#"{"command":"ls"}"#.to_string())
        );
    }

    #[test]
    fn markup_in_heredoc_stays_exact_prefix_at_every_chunk_size() {
        let tools = sample_tools();
        let payloads = [
            "<tool_call>bash<arg_key>command</arg_key><arg_value>cat <<'EOF'\n</arg_value></tool_call>\nEOF</arg_value></tool_call>",
            "<tool_call>bash<arg_key>command</arg_key><arg_value>cat <<'EOF'\n<tool_call>bash<arg_key>command</arg_key><arg_value>inner</arg_value></tool_call>\nEOF</arg_value></tool_call>",
            "<tool_call>edit_file<arg_key>path</arg_key><arg_value>a.rs</arg_value><arg_key>bad</tool_call>",
        ];

        for payload in payloads {
            let (batch_calls, _) =
                try_tool_call_parse_glm47(payload, &Glm47ParserConfig::default(), Some(&tools))
                    .unwrap();
            let expected_args = &batch_calls[0].function.arguments;

            for step in [1, 2, 3, 5, 11, payload.len()] {
                let mut cursor = Glm47StreamCursor::new(Glm47ParserConfig::default(), &tools, None);
                let mut deltas = Vec::new();
                let mut pos = 0;
                while pos < payload.len() {
                    let mut next = (pos + step).min(payload.len());
                    while next < payload.len() && !payload.is_char_boundary(next) {
                        next += 1;
                    }
                    cursor.advance(&payload[..next], &mut deltas);
                    pos = next;
                }
                let merged = reassemble(&deltas);
                assert!(
                    expected_args.starts_with(&merged[&0].1),
                    "payload={payload:?} step={step}: streamed {:?} is not a prefix of {:?}",
                    merged[&0].1,
                    expected_args
                );
            }
        }
    }

    #[test]
    fn undeclared_and_mismatched_named_tools_are_not_streamed() {
        let tools = sample_tools();
        let mut cursor = Glm47StreamCursor::new(Glm47ParserConfig::default(), &tools, None);
        let mut out = Vec::new();
        cursor.advance(
            "<tool_call>undeclared_fn<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>",
            &mut out,
        );
        assert!(out.is_empty());

        let mut named =
            Glm47StreamCursor::new(Glm47ParserConfig::default(), &tools, Some("edit_file"));
        named.advance(
            "<tool_call>bash<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call>",
            &mut out,
        );
        assert!(out.is_empty());
    }
}
