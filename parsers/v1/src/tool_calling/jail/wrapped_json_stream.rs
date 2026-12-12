// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Forward-only incremental streaming cursor for marker-wrapped JSON tool calls
//! (e.g. Amazon Ergo's `<ctrl3>{"name":"...","arguments":{...}}<ctrl4>`).
//!
//! While `JailedStream` holds a marker-delimited JSON call until its closing
//! wrapper marker arrives, large tool calls (such as long file writes) can run
//! for >120 seconds. Holding back all SSE chunks until `<ctrl4>` arrives causes
//! upstream clients (such as OpenRouter) to hit idle stream timeouts and drop
//! healthy generations mid-flight.
//!
//! [`WrappedJsonStreamCursor`] strips the leading start marker, clamps before
//! the closing wrapper marker (holding back `end_token.len() - 1` bytes while
//! unclosed so a split end marker is never released as argument bytes), and
//! delegates JSON lexing to [`GuidedStreamCursor`]. Because `base_json_parser`
//! extracts `arguments` verbatim via `serde_json::value::RawValue`, streamed
//! argument prefixes are byte-for-byte identical to the rebuilt call and
//! `reconcile_streamed_calls` strips them cleanly at completion or EOF.

use std::collections::BTreeMap;

use super::ToolChoiceFormat;
use super::guided_stream::{GuidedDelta, GuidedStreamCursor, StreamedCall};

/// Forward-only cursor over a marker-delimited JSON tool-call payload.
#[derive(Debug, Clone)]
pub(crate) struct WrappedJsonStreamCursor {
    start_token: &'static str,
    end_token: &'static str,
    inner: GuidedStreamCursor,
    disabled: bool,
}

impl WrappedJsonStreamCursor {
    pub(crate) fn new(
        start_token: &'static str,
        end_token: &'static str,
        named_tool: Option<&str>,
    ) -> Self {
        Self {
            start_token,
            end_token,
            inner: GuidedStreamCursor::new_with_named_filter(
                &ToolChoiceFormat::ArrayOfTools,
                named_tool,
            ),
            disabled: false,
        }
    }

    /// Cursor for Amazon Ergo (`<ctrl3>{"name":...,"arguments":{...}}<ctrl4>`).
    pub(crate) fn ergo(named_tool: Option<&str>) -> Self {
        Self::new("<ctrl3>", "<ctrl4>", named_tool)
    }

    pub(crate) fn reset(&mut self) {
        self.inner.reset();
        self.disabled = false;
    }

    pub(crate) fn streamed(&self) -> &BTreeMap<usize, StreamedCall> {
        self.inner.streamed()
    }

    pub(crate) fn advance(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) {
        if self.disabled {
            return;
        }
        if payload.len() < self.start_token.len() {
            if !self.start_token.starts_with(payload) {
                self.disabled = true;
            }
            return;
        }
        if !payload.starts_with(self.start_token) {
            self.disabled = true;
            return;
        }

        let body = &payload[self.start_token.len()..];
        let visible = if let Some(end_idx) = body.find(self.end_token) {
            &body[..end_idx]
        } else {
            // Hold back up to `end_token.len() - 1` bytes so a split end marker
            // can never be emitted as argument text. Because `end_token` did not
            // match in `body`, any future match starts at `>= end`, preserving
            // monotonic growth of `visible` across chunks.
            let holdback = self.end_token.len().saturating_sub(1);
            let mut end = body.len().saturating_sub(holdback);
            while end > 0 && !body.is_char_boundary(end) {
                end -= 1;
            }
            &body[..end]
        };

        self.inner.advance(visible, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn streams_ergo_payload_before_end_marker() {
        let mut cursor = WrappedJsonStreamCursor::ergo(None);
        let mut out = Vec::new();

        cursor.advance(
            r#"<ctrl3>{"name":"write_file","arguments":{"path":"a.rs","content":"hello world"#,
            &mut out,
        );
        assert!(
            !out.is_empty(),
            "cursor must emit name + argument chunks before <ctrl4> arrives"
        );
        let partial = reassemble(&out);
        assert_eq!(partial[&0].0.as_deref(), Some("write_file"));
        assert!(
            partial[&0]
                .1
                .starts_with(r#"{"path":"a.rs","content":"hello"#),
            "unexpected partial args: {}",
            partial[&0].1
        );

        cursor.advance(
            r#"<ctrl3>{"name":"write_file","arguments":{"path":"a.rs","content":"hello world"}}<ctrl4>"#,
            &mut out,
        );
        let full = reassemble(&out);
        assert_eq!(
            full[&0],
            (
                Some("write_file".to_string()),
                r#"{"path":"a.rs","content":"hello world"}"#.to_string()
            )
        );
    }

    #[test]
    fn stops_before_second_call_in_same_chunk() {
        let mut cursor = WrappedJsonStreamCursor::ergo(None);
        let mut out = Vec::new();
        cursor.advance(
            r#"<ctrl3>{"name":"a","arguments":{"x":1}}<ctrl4><ctrl3>{"name":"b","arguments":{"y":2}}<ctrl4>"#,
            &mut out,
        );
        let full = reassemble(&out);
        assert_eq!(full.len(), 1);
        assert_eq!(full[&0], (Some("a".to_string()), r#"{"x":1}"#.to_string()));
    }

    #[test]
    fn split_end_marker_never_leaks_into_arguments() {
        let mut cursor = WrappedJsonStreamCursor::ergo(None);
        let mut out = Vec::new();
        cursor.advance(
            r#"<ctrl3>{"name":"write_file","arguments":{"s":"abc<ct"#,
            &mut out,
        );
        cursor.advance(
            r#"<ctrl3>{"name":"write_file","arguments":{"s":"abc<ctrl4>"#,
            &mut out,
        );
        let full = reassemble(&out);
        assert!(
            !full[&0].1.contains("<ctrl4>") && !full[&0].1.contains("<ct"),
            "end marker leaked into arguments: {}",
            full[&0].1
        );
    }

    #[test]
    fn utf8_char_by_char_matches_whole_payload() {
        let payload =
            "<ctrl3>{\"name\":\"edit\",\"arguments\":{\"text\":\"héllo 🚀 世界!\"}}<ctrl4>";
        let mut cursor = WrappedJsonStreamCursor::ergo(None);
        let mut out = Vec::new();
        for (idx, ch) in payload.char_indices() {
            let end = idx + ch.len_utf8();
            cursor.advance(&payload[..end], &mut out);
        }
        let full = reassemble(&out);
        assert_eq!(
            full[&0],
            (
                Some("edit".to_string()),
                "{\"text\":\"héllo 🚀 世界!\"}".to_string()
            )
        );
    }

    #[test]
    fn named_tool_filter_blocks_mismatch_and_allows_match() {
        let mut mismatched = WrappedJsonStreamCursor::ergo(Some("expected_tool"));
        let mut out = Vec::new();
        mismatched.advance(
            r#"<ctrl3>{"name":"other_tool","arguments":{"a":1}}<ctrl4>"#,
            &mut out,
        );
        assert!(out.is_empty());
        assert!(mismatched.streamed().is_empty());

        let mut matched = WrappedJsonStreamCursor::ergo(Some("expected_tool"));
        matched.advance(
            r#"<ctrl3>{"name":"expected_tool","arguments":{"a":1}}<ctrl4>"#,
            &mut out,
        );
        let full = reassemble(&out);
        assert_eq!(
            full[&0],
            (Some("expected_tool".to_string()), r#"{"a":1}"#.to_string())
        );
    }
}
