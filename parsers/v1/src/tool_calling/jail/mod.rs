// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamo **v1** tool-call handling: the *jail-and-batch* mechanism.
//!
//! The jail buffers ("jails") the model's streamed output until it can decide
//! whether a span is a tool call, then **batch-parses** the accumulated text
//! and emits the result — it accumulates, then parses, rather than parsing
//! token-by-token. This is the v1 path and is **being deprecated**: the
//! pure-streaming v2 parser under `parsers/v2/` is under development and will
//! fully replace it, at which point this v1 crate is removed outright.
//!
//! This module is a relocation, not a rewrite: it was moved from dynamo
//! `lib/llm/src/protocols/openai/chat_completions/jail.rs` so all of v1 lives
//! in one repo during the transition. v1 behavior is unchanged.

// TODO: Deprecate this when v2 streaming (parsers/v2/) fully replaces v1 —
// at that point the jail-and-batch mechanism and this whole v1 crate are removed.

pub mod annotated;
mod glm47_stream;
use glm47_stream::Glm47StreamCursor;
mod guided_stream;
use guided_stream::{GuidedDelta, GuidedStreamCursor, StreamedCall};
mod kimi_k3_stream;
use kimi_k3_stream::KimiK3StreamCursor;
mod prefix_matcher;
mod wrapped_json_stream;
use wrapped_json_stream::WrappedJsonStreamCursor;

use async_stream::stream;
// These are all shared `dynamo-*` types, which is why moving the jail here is
// safe. The jail's inputs and outputs are defined once in `dynamo-protocols`
// (and `ToolDefinition` etc. in `dynamo-parsers`), and dynamo consumes the exact
// same published crates — there is no duplicated definition and nothing to
// drift, so a change lands in one place and both the jail (here) and dynamo pick
// it up on the next version bump. The only dynamo-local layers are the
// `Nv{inner, nvext}` newtype and dynamo-runtime's `Annotated`, which dynamo
// re-wraps at its own boundary after the move.
use dynamo_protocols::types::{
    ChatChoiceLogprobs, ChatChoiceStream, ChatCompletionMessageToolCallChunk,
    ChatCompletionStreamResponseDelta, CreateChatCompletionStreamResponse, FinishReason,
    FunctionCallStream, FunctionType, Role,
};
use futures::{Stream, StreamExt};
use serde_json::value::RawValue;
use std::collections::{HashMap, HashSet};
use uuid::Uuid;

use crate::tool_calling::config::{JsonParserConfig, ParserConfig};
use crate::tool_calling::gemma4::split_partial_call_prefix_gemma4;
use crate::tool_calling::json::base_json_parser::parse_indexed_calls;
use crate::tool_calling::json::{JsonParserType, try_tool_call_parse_basic_json};
use crate::tool_calling::parsers::get_tool_parser_map;
use crate::tool_calling::xml::{
    Glm47StreamBoundary, contains_glm47_tag, find_complete_tool_call_end_position_glm47,
    find_tool_call_group_end_glm47_at_eof,
};
use crate::tool_calling::xtml::find_tool_call_end_position_kimi_k3;
use crate::tool_calling::xtml::kimi_k3_parser::{
    END_OF_MSG, MESSAGE_CLOSE, SEP, SPACED_MESSAGE_CLOSE, SPACED_TOOLS_CLOSE, SPACED_TOOLS_OPEN,
    TOOLS_CLOSE, TOOLS_OPEN,
};
use crate::tool_calling::{
    ToolCallResponse, ToolDefinition, detect_tool_call_start, find_tool_call_end_position,
    try_tool_call_parse_aggregate, try_tool_call_parse_aggregate_finalize,
};

/// Bytes in the longest GLM-4.7 tag (`</tool_call>`, `</arg_value>`), so a tag split
/// across chunks is still seen whole.
const GLM47_LONGEST_TAG: usize = 12;

/// Bytes in the longest Kimi K3 close marker (`<|close|> message <|sep|>`), so a
/// boundary marker split across chunks is still seen whole.
const KIMI_K3_LONGEST_MARKER: usize = SPACED_MESSAGE_CLOSE.len();

/// Incremental streaming cursor attached to a choice jail when the payload grammar
/// allows safe forward-only emission before the outer jail closes.
#[derive(Debug, Clone)]
enum StreamCursor {
    Guided(GuidedStreamCursor),
    Glm47(Glm47StreamCursor),
    KimiK3(KimiK3StreamCursor),
    WrappedJson(WrappedJsonStreamCursor),
}

impl StreamCursor {
    fn advance(&mut self, payload: &str, out: &mut Vec<GuidedDelta>) {
        match self {
            Self::Guided(cursor) => cursor.advance(payload, out),
            Self::Glm47(cursor) => cursor.advance(payload, out),
            Self::KimiK3(cursor) => cursor.advance(payload, out),
            Self::WrappedJson(cursor) => cursor.advance(payload, out),
        }
    }

    fn streamed(&self) -> &std::collections::BTreeMap<usize, StreamedCall> {
        match self {
            Self::Guided(cursor) => cursor.streamed(),
            Self::Glm47(cursor) => cursor.streamed(),
            Self::KimiK3(cursor) => cursor.streamed(),
            Self::WrappedJson(cursor) => cursor.streamed(),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Guided(cursor) => cursor.reset(),
            Self::Glm47(cursor) => cursor.reset(),
            Self::KimiK3(cursor) => cursor.reset(),
            Self::WrappedJson(cursor) => cursor.reset(),
        }
    }
}

pub use self::annotated::Annotated;
use self::prefix_matcher::{MarkerMatcher, MatchResult};

fn is_harmony_parser(parser: Option<&str>) -> bool {
    parser == Some("harmony")
}

fn is_kimi_k3_parser(parser: Option<&str>) -> bool {
    matches!(parser, Some("kimi_k3" | "kimi-k3"))
}

fn is_ergo_parser(parser: Option<&str>) -> bool {
    parser == Some("ergo")
}

fn glm47_parser_config(
    parser: Option<&str>,
) -> Option<&'static crate::tool_calling::config::Glm47ParserConfig> {
    match parser
        .and_then(|name| get_tool_parser_map().get(name))
        .map(|config| &config.parser_config)
    {
        Some(ParserConfig::Glm47(config)) => Some(config),
        _ => None,
    }
}

fn contains_harmony_protocol(text: &str) -> bool {
    text.contains("<|channel|>")
}

/// Fix a K3 response or tool call that was incorrectly placed in
/// `reasoning_content`.
///
/// Keep the text before the K3 marker as reasoning and move the marker and
/// everything after it to content, where the K3 jail can parse it normally.
/// If there is no K3 marker, return `None` without allocating.
fn recover_kimi_k3_reasoning_handoff(choice: &ChatChoiceStream) -> Option<ChatChoiceStream> {
    let reasoning = choice.delta.reasoning_content.as_deref()?;
    let (reasoning_prefix, protocol_suffix) =
        crate::tool_calling::xtml::split_reasoning_handoff(reasoning)?;

    let content_suffix = match choice.delta.content.as_ref() {
        Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(content)) => {
            content.as_str()
        }
        Some(dynamo_protocols::types::ChatCompletionMessageContent::Parts(_)) => return None,
        None => "",
    };

    let mut recovered = choice.clone();
    recovered.delta.reasoning_content =
        (!reasoning_prefix.is_empty()).then(|| reasoning_prefix.to_string());

    let mut content = String::with_capacity(protocol_suffix.len() + content_suffix.len());
    content.push_str(protocol_suffix);
    content.push_str(content_suffix);
    recovered.delta.content = Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
        content,
    ));
    Some(recovered)
}

/// Represents what a choice wants to emit after processing content
#[derive(Debug, Clone)]
pub enum ChoiceEmission {
    /// Pass through content unchanged (choice is not jailed)
    PassThrough(ChatChoiceStream),
    /// Emit parsed tool calls (choice finished jailing with tool calls)
    ToolCall(ChatChoiceStream),
    /// Emit accumulated content (choice finished jailing without tool calls)
    Content(ChatChoiceStream),
    /// Emit trailing content after tool call end (choice has trailing after unjail)
    Trailing(ChatChoiceStream),
}

impl ChoiceEmission {
    /// Extract the ChatChoiceStream from any emission type
    pub fn into_choice(self) -> ChatChoiceStream {
        match self {
            ChoiceEmission::PassThrough(choice) => choice,
            ChoiceEmission::ToolCall(choice) => choice,
            ChoiceEmission::Content(choice) => choice,
            ChoiceEmission::Trailing(choice) => choice,
        }
    }

    /// Get the choice index
    pub fn index(&self) -> u32 {
        match self {
            ChoiceEmission::PassThrough(choice) => choice.index,
            ChoiceEmission::ToolCall(choice) => choice.index,
            ChoiceEmission::Content(choice) => choice.index,
            ChoiceEmission::Trailing(choice) => choice.index,
        }
    }

    /// Get immutable access to the underlying choice.
    fn choice(&self) -> &ChatChoiceStream {
        match self {
            ChoiceEmission::PassThrough(choice) => choice,
            ChoiceEmission::ToolCall(choice) => choice,
            ChoiceEmission::Content(choice) => choice,
            ChoiceEmission::Trailing(choice) => choice,
        }
    }

    /// Get mutable access to the underlying choice.
    fn choice_mut(&mut self) -> &mut ChatChoiceStream {
        match self {
            ChoiceEmission::PassThrough(choice) => choice,
            ChoiceEmission::ToolCall(choice) => choice,
            ChoiceEmission::Content(choice) => choice,
            ChoiceEmission::Trailing(choice) => choice,
        }
    }

    fn is_whitespace_only_content(&self) -> bool {
        let choice = self.choice();
        choice.delta.tool_calls.as_ref().is_none_or(Vec::is_empty)
            && choice.delta.function_call.is_none()
            && choice.delta.refusal.is_none()
            && choice.delta.reasoning_content.is_none()
            && matches!(
                &choice.delta.content,
                Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(content))
                    if content.trim().is_empty()
            )
    }
}

/// Configuration for jail detection and parsing
#[derive(Debug, Clone)]
pub struct JailConfig<'a> {
    pub jail_start_sequences: &'a [String],
    pub jail_end_sequences: &'a [String],
    pub tool_call_parser: Option<&'a str>,
}

/// Jail activation mode
#[derive(Debug, Clone, PartialEq)]
pub enum JailMode {
    /// Traditional: wait for start marker, then jail
    MarkerBased,
    /// Immediate: start jailed from first token (for tool_choice)
    Immediate { format: ToolChoiceFormat },
}

/// Format for tool_choice immediate jail mode
#[derive(Debug, Clone, PartialEq)]
pub enum ToolChoiceFormat {
    /// tool_choice=named: expect single object {"location": "Paris", ...}
    SingleObject { tool_name: String },
    /// tool_choice=required: expect array [{name:"search", parameters:{...}}, ...]
    ArrayOfTools,
}

/// State tracking for an individual choice during jail processing
#[derive(Debug, Clone)]
struct ChoiceJailState {
    /// The choice index (0, 1, 2, ...)
    index: u32,
    /// Whether this choice is currently jailed
    is_jailed: bool,
    /// Accumulated content for this choice while jailed
    accumulated_content: String,
    /// Accumulated logprobs for this choice while jailed.
    /// Logprobs from each jailed chunk are appended so the full token-level
    /// log-probability information is preserved when the jail emits.
    accumulated_logprobs: Option<ChatChoiceLogprobs>,
    /// Buffer for partial marker matches across chunks
    partial_match_buffer: String,
    /// Stream finish reason
    stream_finish_reason: Option<FinishReason>,
    /// Number of tool calls already emitted for this choice
    emitted_tool_calls_count: usize,
    /// Reasoning content collected while waiting for a suitable emission.
    pending_reasoning_content: Option<String>,
    /// Incremental lexical progress used to decide when parser validation is
    /// worthwhile. Parser acceptance is never cached here.
    completion_progress: JailCompletionProgress,
    /// Incremental streaming cursor, present in `Immediate` guided mode or for
    /// Kimi K3 XTML tool sections so large tool calls stream live instead of
    /// buffering until the closing marker.
    guided_cursor: Option<StreamCursor>,
}

#[derive(Debug, Clone, Default)]
struct JailCompletionProgress {
    next_end_search_start: usize,
    pending_end_marker: Option<usize>,
    pending_parse: Option<ParsedToolCalls>,
    json: JsonCompletionProgress,
    /// GLM-4.7: buffer length at the last schema-aware scan. Only a new tag can
    /// decide a call, so the buffer is scanned again only when one arrives.
    glm47_scanned_len: usize,
    /// Kimi K3: buffer length at the last boundary scan so streaming inside a
    /// tools section stays O(chunk) instead of rescanning the whole buffer.
    kimi_k3_scanned_len: usize,
}

impl JailCompletionProgress {
    fn reset(&mut self) {
        self.next_end_search_start = 0;
        self.pending_end_marker = None;
        self.pending_parse = None;
        self.json.reset();
        self.glm47_scanned_len = 0;
        self.kimi_k3_scanned_len = 0;
    }
}

#[derive(Debug, Clone, Default)]
struct JsonCompletionProgress {
    scanned_len: usize,
    next_start_search_start: usize,
    last_start_end: Option<usize>,
    started: bool,
    depth: usize,
    in_string: bool,
    escape: bool,
    last_complete_end: Option<usize>,
    last_reported_end: Option<usize>,
}

impl JsonCompletionProgress {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn reset_lexer_at(&mut self, offset: usize) {
        self.scanned_len = offset;
        self.started = false;
        self.depth = 0;
        self.in_string = false;
        self.escape = false;
        self.last_complete_end = None;
        self.last_reported_end = None;
    }

    fn find_new_start(&mut self, content: &str, start_tokens: &[String]) -> Option<usize> {
        let max_token_len = start_tokens
            .iter()
            .filter(|token| !token.is_empty())
            .map(String::len)
            .max()?;
        let mut search_start = self
            .next_start_search_start
            .min(content.len())
            .saturating_sub(max_token_len.saturating_sub(1));
        while search_start > 0 && !content.is_char_boundary(search_start) {
            search_start -= 1;
        }

        let newest = start_tokens
            .iter()
            .filter(|token| !token.is_empty())
            .filter_map(|token| {
                content[search_start..]
                    .match_indices(token)
                    .map(|(offset, _)| search_start + offset + token.len())
                    .filter(|end| self.last_start_end.is_none_or(|previous| *end > previous))
                    .last()
            })
            .max();

        self.next_start_search_start = content.len();
        if let Some(end) = newest {
            self.last_start_end = Some(end);
        }
        newest
    }

    /// Scan only newly appended bytes and report each completed top-level JSON
    /// boundary once. A new configured start marker resets lexical state to
    /// mirror parsers that resynchronize with `split(start_token)`.
    fn new_complete_end(&mut self, content: &str, start_tokens: &[String]) -> Option<usize> {
        if self.scanned_len > content.len() || self.next_start_search_start > content.len() {
            self.reset();
        }

        if let Some(start_end) = self.find_new_start(content, start_tokens) {
            self.reset_lexer_at(start_end);
        }

        for (offset, ch) in content[self.scanned_len..].char_indices() {
            let pos = self.scanned_len + offset;

            if !self.started {
                if ch == '{' || ch == '[' {
                    self.started = true;
                    self.depth = 1;
                }
                continue;
            }

            if self.escape {
                self.escape = false;
                continue;
            }

            if self.in_string {
                match ch {
                    '\\' => self.escape = true,
                    '"' => self.in_string = false,
                    _ => {}
                }
                continue;
            }

            match ch {
                '"' => self.in_string = true,
                '{' | '[' => self.depth += 1,
                '}' | ']' => {
                    self.depth = self.depth.saturating_sub(1);
                    if self.depth == 0 {
                        self.last_complete_end = Some(pos + ch.len_utf8());
                        self.started = false;
                    }
                }
                _ => {}
            }
        }

        self.scanned_len = content.len();
        if self.last_complete_end != self.last_reported_end {
            self.last_reported_end = self.last_complete_end;
            return self.last_complete_end;
        }
        None
    }
}

type ParsedToolCalls = (Vec<ToolCallResponse>, Option<String>);
type MarkerParseResult = anyhow::Result<ParsedToolCalls>;

#[derive(Debug, Clone)]
enum CompletionStrategy {
    EndMarker,
    JsonBoundary { start_tokens: Vec<String> },
    ParserDriven,
}

enum ParsedCompletion {
    Complete(CompletedJail),
    Pending(ParsedToolCalls),
    Invalid,
}

struct CompletedJail {
    split_pos: usize,
    marker_parse_result: Option<MarkerParseResult>,
}

enum JailCompletion {
    Incomplete,
    Complete(CompletedJail),
}

fn create_choice_stream(
    index: u32,
    role: Option<Role>,
    content: &str,
    tool_calls: Option<Vec<ChatCompletionMessageToolCallChunk>>,
    finish_reason: Option<FinishReason>,
    logprobs: Option<ChatChoiceLogprobs>,
) -> ChatChoiceStream {
    #[allow(deprecated)]
    ChatChoiceStream {
        index,
        delta: ChatCompletionStreamResponseDelta {
            role,
            content: Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
                content.to_string(),
            )),
            tool_calls,
            function_call: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason,
        logprobs,
    }
}

/// Build a single-choice terminal chunk from a prior response used as a template.
///
/// Ported with the jail from dynamo `chat_completions.rs`; adapted to the shared
/// `CreateChatCompletionStreamResponse` (no `Nv` newtype / `llm_metrics`). Used by
/// `fix_finish_reason` to synthesize a `tool_calls` finish_reason chunk when the
/// upstream stream ended without one.
fn stream_choice_chunk_from_template(
    template: &CreateChatCompletionStreamResponse,
    index: u32,
    content: Option<dynamo_protocols::types::ChatCompletionMessageContent>,
    tool_calls: Option<Vec<ChatCompletionMessageToolCallChunk>>,
    finish_reason: Option<FinishReason>,
) -> Annotated<CreateChatCompletionStreamResponse> {
    let mut response = template.clone();
    response.usage = None;
    #[allow(deprecated)]
    let choice = ChatChoiceStream {
        index,
        delta: ChatCompletionStreamResponseDelta {
            role: None,
            content,
            tool_calls,
            function_call: None,
            refusal: None,
            reasoning_content: None,
        },
        finish_reason,
        logprobs: None,
    };
    response.choices = vec![choice];
    Annotated {
        data: Some(response),
        id: None,
        event: None,
        comment: None,
        error: None,
    }
}

impl ChoiceJailState {
    /// Create a new jail state for a choice
    fn new(
        index: u32,
        starts_jailed: bool,
        guided: Option<&ToolChoiceFormat>,
        tool_call_parser: Option<&str>,
        tool_definitions: Option<&[ToolDefinition]>,
        named_tool: Option<&str>,
    ) -> Self {
        let guided_cursor = if let Some(format) = guided {
            Some(StreamCursor::Guided(GuidedStreamCursor::new(format)))
        } else if is_kimi_k3_parser(tool_call_parser) {
            Some(StreamCursor::KimiK3(KimiK3StreamCursor::new(
                tool_definitions,
                named_tool,
            )))
        } else if is_ergo_parser(tool_call_parser) {
            Some(StreamCursor::WrappedJson(WrappedJsonStreamCursor::ergo(
                named_tool,
            )))
        } else if let Some(glm47_config) = glm47_parser_config(tool_call_parser) {
            tool_definitions
                .filter(|defs| !defs.is_empty())
                .map(|defs| {
                    StreamCursor::Glm47(Glm47StreamCursor::new(
                        glm47_config.clone(),
                        defs,
                        named_tool,
                    ))
                })
        } else {
            None
        };
        Self {
            index,
            is_jailed: starts_jailed,
            accumulated_content: String::new(),
            accumulated_logprobs: None,
            partial_match_buffer: String::new(),
            stream_finish_reason: None,
            emitted_tool_calls_count: 0,
            pending_reasoning_content: None,
            completion_progress: JailCompletionProgress::default(),
            guided_cursor,
        }
    }

    fn begin_jail(&mut self, content: String, logprobs: Option<ChatChoiceLogprobs>) {
        self.is_jailed = true;
        self.accumulated_content = content;
        self.accumulated_logprobs = logprobs;
        self.completion_progress.reset();
        if let Some(cursor) = self.guided_cursor.as_mut() {
            cursor.reset();
        }
    }

    /// Add content and logprobs to this choice's accumulation
    fn accumulate(&mut self, content: &str, logprobs: Option<&ChatChoiceLogprobs>) {
        if self.is_jailed {
            self.accumulated_content.push_str(content);
            // Accumulate logprobs so they are preserved across jailed chunks.
            if let Some(lp) = logprobs {
                let state_lps = self.accumulated_logprobs.get_or_insert(ChatChoiceLogprobs {
                    content: None,
                    refusal: None,
                });
                if let Some(content_lps) = &lp.content {
                    state_lps
                        .content
                        .get_or_insert_with(Vec::new)
                        .extend(content_lps.clone());
                }
                if let Some(refusal_lps) = &lp.refusal {
                    state_lps
                        .refusal
                        .get_or_insert_with(Vec::new)
                        .extend(refusal_lps.clone());
                }
            }
        }
    }

    /// Consume the accumulated logprobs, replacing them with `None`.
    fn take_accumulated_logprobs(&mut self) -> Option<ChatChoiceLogprobs> {
        self.accumulated_logprobs.take()
    }

    /// Send buffered K3 reasoning before the response or tool call.
    ///
    /// A backend chunk can contain both pieces. Emit them separately so clients
    /// always receive the reasoning first.
    fn take_pending_reasoning_emission(&mut self) -> Option<ChoiceEmission> {
        let reasoning_content = self.pending_reasoning_content.take()?;
        #[allow(deprecated)]
        let choice = ChatChoiceStream {
            index: self.index,
            delta: ChatCompletionStreamResponseDelta {
                role: None,
                content: None,
                tool_calls: None,
                function_call: None,
                refusal: None,
                reasoning_content: Some(reasoning_content),
            },
            finish_reason: None,
            logprobs: None,
        };
        Some(ChoiceEmission::PassThrough(choice))
    }

    /// End jailing and return the accumulated content
    fn end_jail(&mut self) -> String {
        self.is_jailed = false;
        self.accumulated_logprobs = None;
        self.completion_progress.reset();
        // The cursor's byte offsets describe THIS payload. Carrying them into a
        // second jailed value would suppress its arguments as already streamed.
        if let Some(cursor) = self.guided_cursor.as_mut() {
            cursor.reset();
        }
        std::mem::take(&mut self.accumulated_content)
    }

    /// Transfer an upstream terminal reason to exactly one emitted choice.
    ///
    /// One terminal engine delta can split into a parsed tool call and trailing
    /// content. Both emissions are derived from the same base choice, so without
    /// normalization both inherit its finish reason. Terminal formatting
    /// whitespace after a tool call is also parser framing rather than assistant
    /// content and should not become a second content delta.
    fn normalize_terminal_emissions(
        &self,
        choice: &ChatChoiceStream,
        had_tool_calls_before: bool,
        emissions: &mut Vec<ChoiceEmission>,
    ) {
        let Some(finish_reason) = choice.finish_reason else {
            return;
        };

        let mut saw_tool_call = had_tool_calls_before;
        emissions.retain(|emission| {
            if emission
                .choice()
                .delta
                .tool_calls
                .as_ref()
                .is_some_and(|tool_calls| !tool_calls.is_empty())
            {
                saw_tool_call = true;
                return true;
            }

            !(saw_tool_call && emission.is_whitespace_only_content())
        });

        // Every split emission was built from `choice`, so remove copied finish
        // reasons before assigning ownership to the actual final output.
        for emission in emissions.iter_mut() {
            emission.choice_mut().finish_reason = None;
        }

        // A terminal marker may still be buffered. `finalize` owns the finish
        // reason in that case and reads it from `stream_finish_reason`.
        if self.is_jailed || !self.partial_match_buffer.is_empty() {
            return;
        }

        if emissions.is_empty() {
            #[allow(deprecated)]
            let terminal_choice = ChatChoiceStream {
                index: choice.index,
                delta: ChatCompletionStreamResponseDelta {
                    role: None,
                    content: None,
                    tool_calls: None,
                    function_call: None,
                    refusal: None,
                    reasoning_content: None,
                },
                finish_reason: Some(finish_reason),
                logprobs: None,
            };
            emissions.push(ChoiceEmission::PassThrough(terminal_choice));
            return;
        }

        if let Some(terminal_emission) = emissions.last_mut() {
            terminal_emission.choice_mut().finish_reason = Some(finish_reason);
        }
    }

    fn handle_trailing_content(
        &mut self,
        content: &str,
        choice: &ChatChoiceStream,
        jail_stream: &JailedStream,
        emissions: &mut Vec<ChoiceEmission>,
    ) {
        if content.is_empty() {
            return;
        }

        let matched = jail_stream.marker_matcher.process_chunk(content, "");
        // GLM-4.7 releases a call when the next one shows, so the trailing text can be
        // prose followed by that call. Release the prose and jail from the call, as for
        // a fresh chunk; jailing both would return the prose with the next call's markup
        // when that call never closes.
        if jail_stream.is_glm47()
            && let MatchResult::Complete {
                prefix,
                marker,
                suffix,
                ..
            } = &matched
        {
            if !prefix.is_empty() {
                #[allow(deprecated)]
                let trailing_choice = create_choice_stream(
                    choice.index,
                    choice.delta.role,
                    prefix,
                    None,
                    None,
                    choice.logprobs.clone(),
                );
                emissions.push(ChoiceEmission::Trailing(trailing_choice));
            }
            self.begin_jail(format!("{marker}{suffix}"), None);
            if choice.finish_reason.is_none() {
                self.emit_guided_progress(choice, emissions);
            }
            return;
        }

        if let MatchResult::Partial {
            prefix, partial, ..
        } = matched
        {
            if !prefix.is_empty() {
                #[allow(deprecated)]
                let trailing_choice = create_choice_stream(
                    choice.index,
                    choice.delta.role,
                    &prefix,
                    None,
                    None,
                    choice.logprobs.clone(),
                );
                emissions.push(ChoiceEmission::Trailing(trailing_choice));
            }
            self.partial_match_buffer = partial;
            return;
        }

        if let Some((prefix, partial)) = jail_stream.split_partial_tool_call_start(content) {
            if !prefix.is_empty() {
                #[allow(deprecated)]
                let trailing_choice = create_choice_stream(
                    choice.index,
                    choice.delta.role,
                    prefix,
                    None,
                    None,
                    choice.logprobs.clone(),
                );
                emissions.push(ChoiceEmission::Trailing(trailing_choice));
            }
            self.partial_match_buffer = partial.to_string();
        } else if jail_stream.should_start_jail(content) {
            self.begin_jail(content.to_string(), None);
        } else {
            #[allow(deprecated)]
            let trailing_choice = create_choice_stream(
                choice.index,
                choice.delta.role,
                content,
                None,
                choice.finish_reason,
                choice.logprobs.clone(),
            );
            emissions.push(ChoiceEmission::Trailing(trailing_choice));
        }
    }

    /// Release any guided calls the cursor can now commit to.
    ///
    /// No-op outside `Immediate` mode: a marker-based stream has no grammar
    /// guaranteeing the payload's shape, so nothing can be committed early.
    ///
    /// The cursor records every byte it releases, so the completion path can emit
    /// only the remainder. A fragment cannot be unsaid, so the cursor is the single
    /// owner of what the client has already seen.
    fn emit_guided_progress(
        &mut self,
        choice: &ChatChoiceStream,
        emissions: &mut Vec<ChoiceEmission>,
    ) {
        let Some(cursor) = self.guided_cursor.as_mut() else {
            return;
        };
        let mut deltas: Vec<GuidedDelta> = Vec::new();
        cursor.advance(&self.accumulated_content, &mut deltas);
        if deltas.is_empty() {
            return;
        }

        let mut chunks: Vec<ChatCompletionMessageToolCallChunk> = Vec::new();
        for delta in deltas {
            let first = delta.name.is_some();
            chunks.push(ChatCompletionMessageToolCallChunk {
                index: (self.emitted_tool_calls_count + delta.tool_index) as u32,
                id: first.then(|| format!("call-{}", uuid::Uuid::new_v4())),
                r#type: first.then_some(FunctionType::Function),
                function: Some(FunctionCallStream {
                    name: delta.name,
                    arguments: Some(delta.arguments),
                }),
            });
        }

        emissions.push(ChoiceEmission::ToolCall(create_choice_stream(
            choice.index,
            None,
            "",
            Some(chunks),
            None,
            None,
        )));
    }

    /// Reconcile a rebuilt choice against what the cursor already streamed.
    ///
    /// Both completion paths - normal completion and EOF finalization - rebuild every
    /// call in full, so both must subtract the streamed bytes and both must advance the
    /// tool-index offset by the same rule. Keeping that in one place is why this is a
    /// method: when the two paths each carried their own copy, they disagreed.
    ///
    /// The offset advances by the highest LOCAL index reached, not by how many calls
    /// exist. The cursor advances its element index even for elements it refuses to
    /// commit - one with no name, or with a non-object argument value - so the indices
    /// on the wire can be sparse, and counting would leave the offset short enough for
    /// the next payload to reuse an index this one already used.
    fn reconcile_streamed_calls(&mut self, choice: &mut ChatChoiceStream) {
        let rebuilt = choice.delta.tool_calls.as_ref().map_or(0, |calls| {
            calls
                .iter()
                .map(|chunk| {
                    (chunk.index as usize).saturating_sub(self.emitted_tool_calls_count) + 1
                })
                .max()
                .unwrap_or(0)
        });
        let streamed = self
            .guided_cursor
            .as_ref()
            .and_then(|cursor| cursor.streamed().keys().next_back())
            .map_or(0, |index| index + 1);
        self.subtract_streamed_calls(choice);
        self.emitted_tool_calls_count += rebuilt.max(streamed);
    }

    /// Strip from a completed choice everything the cursor already put on the wire.
    ///
    /// The completion path rebuilds every call in full. For a call that was streamed,
    /// the client already has its id, name and the streamed argument prefix, so
    /// re-sending them would duplicate the arguments. Emit only the tail.
    fn subtract_streamed_calls(&self, unjailed: &mut ChatChoiceStream) {
        let Some(cursor) = self.guided_cursor.as_ref() else {
            return;
        };
        if cursor.streamed().is_empty() {
            return;
        }

        let had_rebuilt_calls = unjailed.delta.tool_calls.is_some();
        if let Some(tool_calls) = unjailed.delta.tool_calls.as_mut() {
            tool_calls.retain_mut(|chunk| {
                let Some(local) = (chunk.index as usize).checked_sub(self.emitted_tool_calls_count)
                else {
                    return true;
                };
                let Some(streamed) = cursor.streamed().get(&local) else {
                    return true;
                };
                let full = chunk
                    .function
                    .as_ref()
                    .and_then(|f| f.arguments.as_deref())
                    .unwrap_or("");
                let Some(remainder) = full.strip_prefix(&streamed.arguments) else {
                    tracing::warn!(
                        streamed_len = streamed.arguments.len(),
                        rebuilt_len = full.len(),
                        tool_index = local,
                        "guided streaming cursor disagrees with the rebuilt call; \
                         suppressing the rebuild because emitted bytes cannot be retracted"
                    );
                    return false;
                };
                if remainder.is_empty() {
                    return false;
                }
                chunk.id = None;
                chunk.r#type = None;
                chunk.function = Some(FunctionCallStream {
                    name: None,
                    arguments: Some(remainder.to_string()),
                });
                true
            });
            if tool_calls.is_empty() {
                unjailed.delta.tool_calls = None;
            }
        }

        if !had_rebuilt_calls {
            // The cursor streamed, so the buffer is guided JSON by construction. What
            // is left after the last released byte is call envelope - `},{"name":` on a
            // truncated array, a bare `}` on a truncated single call - and the rebuild
            // already failed to make calls of it. Emitting it as content leaks JSON
            // punctuation into the assistant message, so emit nothing.
            unjailed.delta.content = None;
        }
    }

    async fn emit_completed_jail(
        &mut self,
        completed: CompletedJail,
        choice: &ChatChoiceStream,
        jail_stream: &JailedStream,
        emissions: &mut Vec<ChoiceEmission>,
    ) {
        let split_pos = completed.split_pos.min(self.accumulated_content.len());
        let (jailed_part, trailing_part) = self.accumulated_content.split_at(split_pos);
        let jailed_owned = jailed_part.to_string();
        let trailing_owned = trailing_part.to_string();
        let jail_logprobs = self.take_accumulated_logprobs();

        let mut unjailed_choice = jail_stream
            .create_tool_call_choice(
                choice.index,
                &jailed_owned,
                choice,
                self.emitted_tool_calls_count,
                false,
                completed.marker_parse_result,
            )
            .await;
        unjailed_choice.logprobs = jail_logprobs;
        let had_streamed_calls = self
            .guided_cursor
            .as_ref()
            .is_some_and(|cursor| !cursor.streamed().is_empty());
        // Count what this payload REBUILT, not what survives subtraction. A fully
        // streamed call leaves no chunk behind, so counting survivors would leave the
        // offset at zero and the next payload would reuse this payload's tool indices.
        self.reconcile_streamed_calls(&mut unjailed_choice);

        if unjailed_choice.delta.tool_calls.is_some() {
            emissions.push(ChoiceEmission::ToolCall(unjailed_choice));
        } else if !(had_streamed_calls && is_empty_post_stream_choice(&unjailed_choice)) {
            emissions.push(ChoiceEmission::Content(unjailed_choice));
        }

        self.end_jail();
        self.handle_trailing_content(&trailing_owned, choice, jail_stream, emissions);
    }

    /// Process incoming content and return what should be emitted (if anything)
    async fn process_content(
        &mut self,
        choice: &ChatChoiceStream,
        content: &str,
        jail_stream: &JailedStream,
    ) -> Vec<ChoiceEmission> {
        let mut emissions = Vec::new();
        if !self.is_jailed {
            // Use the marker matcher to detect complete/partial markers
            let match_result = jail_stream
                .marker_matcher
                .process_chunk(content, &self.partial_match_buffer);

            match match_result {
                MatchResult::Complete {
                    prefix,
                    marker,
                    suffix,
                    ..
                } => {
                    let prefix_has_harmony_protocol =
                        is_harmony_parser(jail_stream.tool_call_parser.as_deref())
                            && contains_harmony_protocol(&prefix);

                    // Emit prefix if any
                    if !prefix.is_empty() && !prefix_has_harmony_protocol {
                        #[allow(deprecated)]
                        let prefix_choice = create_choice_stream(
                            choice.index,
                            choice.delta.role,
                            &prefix,
                            None,
                            choice.finish_reason,
                            choice.logprobs.clone(),
                        );
                        emissions.push(ChoiceEmission::PassThrough(prefix_choice));
                    }

                    // Build the potential full content
                    let full_content = if prefix_has_harmony_protocol {
                        format!("{}{}{}", prefix, marker, suffix)
                    } else {
                        format!("{}{}", marker, suffix)
                    };

                    self.begin_jail(full_content, choice.logprobs.clone());
                    let completion = jail_stream
                        .check_jail_completion(
                            &self.accumulated_content,
                            &mut self.completion_progress,
                        )
                        .await;
                    self.partial_match_buffer.clear();

                    if let JailCompletion::Complete(completed) = completion {
                        self.emit_completed_jail(completed, choice, jail_stream, &mut emissions)
                            .await;
                    } else {
                        self.emit_guided_progress(choice, &mut emissions);
                    }
                }

                MatchResult::Partial {
                    prefix,
                    partial,
                    possible_patterns,
                } => {
                    if is_harmony_parser(jail_stream.tool_call_parser.as_deref())
                        && contains_harmony_protocol(&prefix)
                    {
                        self.begin_jail(format!("{}{}", prefix, partial), choice.logprobs.clone());
                        self.partial_match_buffer.clear();
                        return emissions;
                    }

                    // Emit the safe prefix
                    if !prefix.is_empty() {
                        #[allow(deprecated)]
                        let prefix_choice = create_choice_stream(
                            choice.index,
                            choice.delta.role,
                            &prefix,
                            None,
                            choice.finish_reason,
                            choice.logprobs.clone(),
                        );
                        emissions.push(ChoiceEmission::PassThrough(prefix_choice));
                    }

                    // Hold the partial for next chunk
                    self.partial_match_buffer = partial;

                    tracing::trace!(
                        choice_index = choice.index,
                        partial_len = self.partial_match_buffer.len(),
                        candidate_patterns = possible_patterns.len(),
                        "holding a partial jail marker"
                    );
                }

                MatchResult::None { content } => {
                    if let Some((prefix, partial)) =
                        jail_stream.split_partial_tool_call_start(&content)
                    {
                        if !prefix.is_empty() {
                            #[allow(deprecated)]
                            let prefix_choice = create_choice_stream(
                                choice.index,
                                choice.delta.role,
                                prefix,
                                None,
                                None,
                                choice.logprobs.clone(),
                            );
                            emissions.push(ChoiceEmission::PassThrough(prefix_choice));
                        }
                        self.partial_match_buffer = partial.to_string();
                    } else if jail_stream.should_start_jail(&content) {
                        self.begin_jail(content, choice.logprobs.clone());
                        self.partial_match_buffer.clear();
                    } else {
                        // No markers - emit everything
                        if !content.is_empty() {
                            #[allow(deprecated)]
                            let pass_through_choice = create_choice_stream(
                                choice.index,
                                choice.delta.role,
                                &content,
                                None,
                                choice.finish_reason,
                                choice.logprobs.clone(),
                            );
                            emissions.push(ChoiceEmission::PassThrough(pass_through_choice));
                        }
                        self.partial_match_buffer.clear();
                    }
                }
            }
        } else {
            // Already jailed - accumulate content AND logprobs, then check for unjail
            self.accumulate(content, choice.logprobs.as_ref());

            // Under a guided grammar the payload's shape is already fixed, so release
            // whatever the cursor can commit to BEFORE the completion check. Holding a
            // call until the closing brace is the latency defect this exists to fix.
            self.emit_guided_progress(choice, &mut emissions);

            let completion = jail_stream
                .check_jail_completion(&self.accumulated_content, &mut self.completion_progress)
                .await;

            if let JailCompletion::Complete(completed) = completion {
                self.emit_completed_jail(completed, choice, jail_stream, &mut emissions)
                    .await;
            }
            // If not unjailing, only the guided deltas above (if any) are emitted.
        }
        emissions
    }

    /// Finalize any remaining content when stream ends
    async fn finalize(&mut self, jail_stream: &JailedStream) -> Option<ChoiceEmission> {
        if self.is_jailed && !self.accumulated_content.is_empty() {
            // Create a dummy choice for the method call
            #[allow(deprecated)]
            let dummy_choice = create_choice_stream(
                self.index,
                Some(Role::Assistant),
                &self.accumulated_content,
                None,
                self.stream_finish_reason, // For the accumulated content, assign the original stream finish reason, otherwise it will get lost
                self.accumulated_logprobs.clone(),
            );

            // GLM-4.7 holds a call until the text after it shows where it ends, so text
            // after the last call can still be in the buffer here. Prose there streams as
            // content, as it did when the call was released at its end marker.
            let (calls_text, after_calls) =
                jail_stream.glm47_split_at_end(&self.accumulated_content);
            let mut final_choice = jail_stream
                .create_tool_call_choice(
                    self.index,
                    calls_text,
                    &dummy_choice,
                    self.emitted_tool_calls_count,
                    true, // finalize: enable EOF recovery for missing-end-token / truncated-JSON
                    None,
                )
                .await;
            if let Some(after_calls) = after_calls {
                match final_choice.delta.content.as_mut() {
                    Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(text)) => {
                        text.push_str(after_calls)
                    }
                    _ => {
                        final_choice.delta.content =
                            Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
                                after_calls.to_string(),
                            ))
                    }
                }
            }
            // Attach the full accumulated logprobs to the final choice
            final_choice.logprobs = self.take_accumulated_logprobs();
            let had_streamed_calls = self
                .guided_cursor
                .as_ref()
                .is_some_and(|cursor| !cursor.streamed().is_empty());
            // Same rule as normal completion: a truncated payload still rebuilds every
            // call in full here, so anything the cursor already streamed must be
            // subtracted or its arguments are delivered twice.
            self.reconcile_streamed_calls(&mut final_choice);

            // Preserve any pending reasoning content collected while jailed.
            if let Some(pending_reasoning) = self.pending_reasoning_content.take() {
                if let Some(existing_reasoning) = final_choice.delta.reasoning_content.as_mut() {
                    existing_reasoning.push_str(&pending_reasoning);
                } else {
                    final_choice.delta.reasoning_content = Some(pending_reasoning);
                }
            }

            // End jailing
            self.end_jail();

            // Determine emission type
            if final_choice.delta.tool_calls.is_some() {
                Some(ChoiceEmission::ToolCall(final_choice))
            } else if had_streamed_calls && is_empty_post_stream_choice(&final_choice) {
                None
            } else {
                Some(ChoiceEmission::Content(final_choice))
            }
        } else if !self.partial_match_buffer.is_empty() {
            let content = std::mem::take(&mut self.partial_match_buffer);
            let choice = create_choice_stream(
                self.index,
                Some(Role::Assistant),
                &content,
                None,
                self.stream_finish_reason,
                None,
            );
            Some(ChoiceEmission::Content(choice))
        } else {
            None
        }
    }
}

fn is_empty_post_stream_choice(choice: &ChatChoiceStream) -> bool {
    let empty_content = match &choice.delta.content {
        None => true,
        Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(t)) => t.is_empty(),
        Some(dynamo_protocols::types::ChatCompletionMessageContent::Parts(p)) => p.is_empty(),
    };
    empty_content
        && choice.delta.tool_calls.is_none()
        && choice.delta.reasoning_content.is_none()
        && choice.delta.refusal.is_none()
        && choice.finish_reason.is_none()
        && choice.logprobs.is_none()
}

/// Collection of choice jail states with deterministic ordering
#[derive(Debug, Clone)]
struct ChoiceJailStateCollection {
    /// Vec of states, always kept sorted by choice index for deterministic iteration
    states: Vec<ChoiceJailState>,
}

impl ChoiceJailStateCollection {
    /// Create a new empty collection
    fn new() -> Self {
        Self { states: Vec::new() }
    }

    /// Get or create state for a choice index
    fn get_or_create_state(
        &mut self,
        index: u32,
        starts_jailed: bool,
        guided: Option<&ToolChoiceFormat>,
        tool_call_parser: Option<&str>,
        tool_definitions: Option<&[ToolDefinition]>,
        named_tool: Option<&str>,
    ) -> &mut ChoiceJailState {
        // Find the position where this index should be
        match self.states.binary_search_by_key(&index, |s| s.index) {
            Ok(pos) => {
                // Found existing state
                &mut self.states[pos]
            }
            Err(insert_pos) => {
                // Need to create new state
                let new_state = ChoiceJailState::new(
                    index,
                    starts_jailed,
                    guided,
                    tool_call_parser,
                    tool_definitions,
                    named_tool,
                );
                self.states.insert(insert_pos, new_state);
                &mut self.states[insert_pos]
            }
        }
    }
}

/// Emission mode for handling multiple choices
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmissionMode {
    /// Pack multiple choices in the same chunk (default, matches original behavior)
    #[default]
    Packed,
    /// Emit one choice per chunk for OpenAI compatibility
    SingleChoicePerChunk,
}

/// A stream transformer that can "jail" tokens based on configurable start/end sequences
/// When jailed, tokens are accumulated rather than yielded immediately
/// When the jail ends (via end sequence or stream completion), accumulated content is processed and released
pub struct JailedStream {
    jail_start_sequences: Vec<String>,
    jail_end_sequences: Vec<String>,
    completion_strategy: CompletionStrategy,
    tool_call_parser: Option<String>,
    /// When set, only tool calls with this name are emitted (enforces tool_choice=named
    /// when a tool_call_parser is active and the parser-aware MarkerBased path is used).
    named_tool_name: Option<String>,
    tool_definitions: Option<Vec<crate::tool_calling::ToolDefinition>>,
    emission_mode: EmissionMode,
    marker_matcher: MarkerMatcher,
    jail_mode: JailMode,
    /// Release guided calls as they arrive instead of at the closing brace.
    ///
    /// Off by default: turning it on changes the emission SHAPE for every consumer
    /// of this jail (one terminal delta becomes many), so the serving layer opts in
    /// per request rather than inheriting it. Mirrors `StreamBestEffort` in v2.
    guided_streaming: bool,
}

/// A content-free label for a tool-call parser error. Parser error messages
/// can quote model output (a function name, a JSON value), so logs carry this
/// label instead of the message.
fn parse_error_kind(e: &anyhow::Error) -> &'static str {
    if let Some(e) = e.downcast_ref::<crate::tool_calling::xml::Glm47BlockError>() {
        return e.kind();
    }
    if let Some(e) = e.downcast_ref::<serde_json::Error>() {
        return match e.classify() {
            serde_json::error::Category::Io => "json_io",
            serde_json::error::Category::Syntax => "json_syntax",
            serde_json::error::Category::Data => "json_data",
            serde_json::error::Category::Eof => "json_eof",
        };
    }
    if e.is::<regex::Error>() {
        return "regex";
    }
    "other"
}

impl JailedStream {
    /// Create a new builder for configuring a JailedStream
    pub fn builder() -> JailedStreamBuilder {
        JailedStreamBuilder::new()
    }

    /// Whether the jail starts already-jailed (tool_choice=required/named path).
    fn is_immediate(&self) -> bool {
        matches!(self.jail_mode, JailMode::Immediate { .. })
    }

    /// The guided payload shape, when generation was constrained to JSON.
    ///
    /// `Some` means the grammar already fixed the payload's shape, so a cursor can
    /// release calls as they arrive instead of waiting for the closing brace.
    fn guided_format(&self) -> Option<&ToolChoiceFormat> {
        if !self.guided_streaming {
            return None;
        }
        match &self.jail_mode {
            JailMode::Immediate { format } => Some(format),
            JailMode::MarkerBased => None,
        }
    }

    /// Apply jail stream transformation with finish_reason fix
    /// This is a convenience method that applies both apply() and fix_finish_reason()
    pub fn apply_with_finish_reason<S>(
        self,
        stream: S,
    ) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
    where
        S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
    {
        let jail_mode = self.jail_mode.clone();
        let named_tool_active = self.named_tool_name.is_some();
        let jailed_stream = self.apply(stream);
        JailedStream::fix_finish_reason(jailed_stream, jail_mode, named_tool_active)
    }

    /// Apply the jail transformation to a stream of chat completion responses
    /// Consumes self and returns the transformed stream
    pub fn apply<S>(
        self,
        stream: S,
    ) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
    where
        S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
    {
        let separates_k3_reasoning = is_kimi_k3_parser(self.tool_call_parser.as_deref());
        // Use the stream! macro for cleaner async stream processing
        stream! {
            // State variables - clean architecture with choice state collection
            let mut choice_states = ChoiceJailStateCollection::new();
            // Track Annotated metadata for preservation
            let mut last_annotated_id: Option<String> = None;
            let mut last_annotated_event: Option<String> = None;
            let mut last_annotated_comment: Option<Vec<String>> = None;
            // Track stream response metadata so finalization chunks carry real values
            let mut last_stream_id = String::new();
            let mut last_stream_model = String::new();
            let mut last_stream_created: u32 = 0;

            // Pin the stream for iteration (stack pinning is more efficient)
            tokio::pin!(stream);


            // Process each item in the stream
            while let Some(response) = stream.next().await {
                if let Some(chat_response) = response.data.as_ref() {
                    last_stream_id.clone_from(&chat_response.id);
                    last_stream_model.clone_from(&chat_response.model);
                    last_stream_created = chat_response.created;

                    let mut all_emissions = Vec::new();

                    if chat_response.choices.is_empty() {
                        // No choices processed (e.g., usage-only chunk)
                        // Pass through as-is to preserve usage and other metadata
                        yield response;
                        continue;
                    }

                    // Process each choice independently using the new architecture
                    for choice in &chat_response.choices {
                        let recovered_choice = separates_k3_reasoning
                            .then(|| recover_kimi_k3_reasoning_handoff(choice))
                            .flatten();
                        let choice = recovered_choice.as_ref().unwrap_or(choice);

                        if let Some(ref content) = choice.delta.content {
                            // Jailing only applies to text content
                            let text_content = match content {
                                dynamo_protocols::types::ChatCompletionMessageContent::Text(text) => Some(text.as_str()),
                                dynamo_protocols::types::ChatCompletionMessageContent::Parts(_) => None,
                            };

                            if let Some(text) = text_content {
                                let choice_state = choice_states.get_or_create_state(
                                    choice.index,
                                    self.is_immediate(),
                                    self.guided_format(),
                                    self.tool_call_parser.as_deref(),
                                    self.tool_definitions.as_deref(),
                                    self.named_tool_name.as_deref(),
                                );

                                if let Some(reasoning_content) = &choice.delta.reasoning_content {
                                    let pending = choice_state
                                        .pending_reasoning_content
                                        .get_or_insert_with(String::new);
                                    pending.push_str(reasoning_content);
                                }

                                // Store metadata when any choice becomes jailed (first time only)
                                if !choice_state.is_jailed && self.should_start_jail(text)
                                    && last_annotated_id.is_none() {
                                        last_annotated_id = response.id.clone();
                                        last_annotated_event = response.event.clone();
                                        last_annotated_comment = response.comment.clone();
                                    }

                                // Track actual stream finish reason in the choice state
                                choice_state.stream_finish_reason = choice.finish_reason;

                                // Process this choice and get emissions
                                let had_tool_calls_before = choice_state.emitted_tool_calls_count > 0;
                                let mut emissions = choice_state.process_content(choice, text, &self).await;
                                choice_state.normalize_terminal_emissions(
                                    choice,
                                    had_tool_calls_before,
                                    &mut emissions,
                                );
                                if !emissions.is_empty() {
                                    if separates_k3_reasoning {
                                        if let Some(reasoning_emission) =
                                            choice_state.take_pending_reasoning_emission()
                                        {
                                            all_emissions.push(reasoning_emission);
                                        }
                                    } else if let Some(reasoning) =
                                        choice_state.pending_reasoning_content.take()
                                        && let Some(first) = emissions.first_mut()
                                    {
                                        first.choice_mut().delta.reasoning_content =
                                            Some(reasoning);
                                    }
                                }
                                all_emissions.extend(emissions);
                            }
                            // For multimodal content, pass through unchanged (no jailing)
                        } else {
                            // Handle choices without content (final chunks with finish_reason,
                            // role-only chunks, or chunks where the upstream reasoning parser
                            // stripped all content into `reasoning_content`).
                            //
                            // `starts_jailed` must reflect the configured jail_mode: if Immediate
                            // mode is initialized via this branch (e.g., a reasoning-only first
                            // chunk), hardcoding `false` here silently disables it for the rest
                            // of the stream — `get_or_create_state` ignores the argument on
                            // subsequent calls.
                            let choice_state = choice_states.get_or_create_state(
                                choice.index,
                                self.is_immediate(),
                                self.guided_format(),
                                self.tool_call_parser.as_deref(),
                                self.tool_definitions.as_deref(),
                                self.named_tool_name.as_deref(),
                            );
                            // Also track stream finish reason from content-less final chunks
                            // (e.g. finish_reason=Stop arriving in a chunk with content=None) so
                            // the Immediate-mode finalize path can emit the correct finish_reason.
                            if choice.finish_reason.is_some() {
                                choice_state.stream_finish_reason = choice.finish_reason;
                            }
                            let has_pending_buffered_output =
                                !choice_state.partial_match_buffer.is_empty();
                            let was_ever_jailed = !choice_state.accumulated_content.is_empty()
                                || choice_state.is_jailed
                                || has_pending_buffered_output;

                            // Reasoning-only chunks must pass through even when jailed; only
                            // `content` is subject to accumulation.
                            let should_emit = choice.delta.role.is_some()
                                || choice.delta.tool_calls.is_some()
                                || choice.delta.reasoning_content.is_some()
                                || !was_ever_jailed;

                            if should_emit {
                                let pass_through_choice = ChatChoiceStream {
                                    index: choice.index,
                                    delta: choice.delta.clone(),
                                    finish_reason: choice.finish_reason,
                                    logprobs: choice.logprobs.clone(),
                                };
                                all_emissions.push(ChoiceEmission::PassThrough(pass_through_choice));
                            }
                        }
                    }

                    // Emit all results based on emission mode
                    if !all_emissions.is_empty() {
                        // Group emissions by type for proper ordering and separation
                        let mut tool_content_emissions = Vec::new();
                        let mut trailing_emissions = Vec::new();
                        let mut passthrough_emissions = Vec::new();

                        for emission in all_emissions {
                            match emission {
                                ChoiceEmission::PassThrough(_) => passthrough_emissions.push(emission),
                                ChoiceEmission::ToolCall(_) | ChoiceEmission::Content(_) => {
                                    tool_content_emissions.push(emission);
                                }
                                ChoiceEmission::Trailing(_) => {
                                    trailing_emissions.push(emission);
                                }
                            }
                        }

                        // Ordering invariant: per choice, `process_content` emits only
                        // PassThrough prefix -> ToolCall/Content -> Trailing suffix. The terminal
                        // normalizer assigns `finish_reason` to the last emission, so this bucket
                        // order must stay aligned or terminal ownership must move after bucketing.
                        // Emit pass-through prefixes before parsed tool calls.
                        if !passthrough_emissions.is_empty() {
                            let current_metadata = (response.id.clone(), response.event.clone(), response.comment.clone());
                            let responses = self.emit_choice_emissions(passthrough_emissions, chat_response, current_metadata);
                            for emitted_response in responses {
                                yield emitted_response;
                            }
                        }

                        // Emit tool calls and content with preserved metadata.
                        if !tool_content_emissions.is_empty() {
                            let preserved_metadata = (
                                last_annotated_id.clone(),
                                last_annotated_event.clone(),
                                last_annotated_comment.clone(),
                            );
                            let responses = self.emit_choice_emissions(tool_content_emissions, chat_response, preserved_metadata);
                            for emitted_response in responses {
                                yield emitted_response;
                            }
                        }

                        // Emit trailing content after its parsed tool call.
                        if !trailing_emissions.is_empty() {
                            let preserved_metadata = (
                                last_annotated_id.clone(),
                                last_annotated_event.clone(),
                                last_annotated_comment.clone(),
                            );
                            let responses = self.emit_choice_emissions(trailing_emissions, chat_response, preserved_metadata);
                            for emitted_response in responses {
                                yield emitted_response;
                            }
                        }
                    }
                } else {
                    // No response data, pass through as-is
                    yield response;
                }
            }

            // Stream ended - finalize any remaining jailed choices
            let mut final_emissions = Vec::new();
            for state in choice_states.states.iter_mut() {
                if separates_k3_reasoning
                    && let Some(reasoning_emission) = state.take_pending_reasoning_emission()
                {
                    final_emissions.push(reasoning_emission);
                }
                if let Some(emission) = state.finalize(&self).await {
                    final_emissions.push(emission);
                }
            }

            if !final_emissions.is_empty() {
                tracing::debug!("Stream ended while jailed, releasing accumulated content");
                // Create a finalization response carrying forward real stream metadata
                let dummy_response = CreateChatCompletionStreamResponse {
                    id: last_stream_id,
                    object: "chat.completion.chunk".to_string(),
                    created: last_stream_created,
                    model: last_stream_model,
                    choices: Vec::new(),
                    usage: None,
                    service_tier: None,
                    system_fingerprint: None,
                };

                let final_metadata = (last_annotated_id, last_annotated_event, last_annotated_comment);
                let responses = self.emit_choice_emissions(final_emissions, &dummy_response, final_metadata);
                for emitted_response in responses {
                    yield emitted_response;
                }
            }
        }
    }

    /// Emit choice emissions based on the configured emission mode
    fn emit_choice_emissions(
        &self,
        emissions: Vec<ChoiceEmission>,
        base_response: &CreateChatCompletionStreamResponse,
        annotated_metadata: (Option<String>, Option<String>, Option<Vec<String>>),
    ) -> Vec<Annotated<CreateChatCompletionStreamResponse>> {
        if emissions.is_empty() {
            return Vec::new();
        }

        let (id, event, comment) = annotated_metadata;

        match self.emission_mode {
            EmissionMode::Packed => {
                // Pack distinct choice indices into a single response, splitting into a
                // fresh response whenever a choice index repeats so no SSE chunk ever
                // carries duplicate `index` entries (OpenAI streaming spec requires unique
                // choice indices per chunk; clients mapping choices by index otherwise
                // overwrite earlier deltas such as the closing `}` of a guided tool call).
                let mut responses = Vec::new();
                let mut current_choices: Vec<ChatChoiceStream> = Vec::new();
                let mut seen_indices: HashSet<u32> = HashSet::new();

                for emission in emissions {
                    let choice = emission.into_choice();
                    if !seen_indices.insert(choice.index) {
                        let mut response = base_response.clone();
                        response.choices = std::mem::take(&mut current_choices);
                        responses.push(Annotated {
                            data: Some(response),
                            id: id.clone(),
                            event: event.clone(),
                            comment: comment.clone(),
                            error: None,
                        });
                        seen_indices.clear();
                        seen_indices.insert(choice.index);
                    }
                    current_choices.push(choice);
                }

                if !current_choices.is_empty() {
                    let mut response = base_response.clone();
                    response.choices = current_choices;
                    responses.push(Annotated {
                        data: Some(response),
                        id,
                        event,
                        comment,
                        error: None,
                    });
                }

                responses
            }
            EmissionMode::SingleChoicePerChunk => {
                // Emit each choice in a separate response
                emissions
                    .into_iter()
                    .map(|emission| {
                        let mut response = base_response.clone();
                        response.choices = vec![emission.into_choice()];

                        Annotated {
                            data: Some(response),
                            id: id.clone(),
                            event: event.clone(),
                            comment: comment.clone(),
                            error: None,
                        }
                    })
                    .collect()
            }
        }
    }

    /// Check if content matches any jail start patterns
    fn split_partial_tool_call_start<'a>(&self, content: &'a str) -> Option<(&'a str, &'a str)> {
        if self.tool_call_parser.as_deref() == Some("gemma4") {
            return split_partial_call_prefix_gemma4(content);
        }
        None
    }

    /// Whether this parser must never surface tool-call markup to the user, so
    /// finalize strips residual markers rather than releasing the raw buffer.
    ///
    /// The real source of truth is `dynamo-parsers`'
    /// `JsonParserConfig::discard_unparseable_wrapper`, set by that crate's
    /// `hermes()` / `qwen25()` / `jamba()` configs (ai-dynamo/frontend-crates,
    /// `parsers/src/tool_calling/config.rs`) and already honored by the batch
    /// parser. We allowlist by name here only because the pinned `dynamo-parsers`
    /// version predates that exported field, so it can't be read yet; extend the
    /// list when a new family opts into the never-leak contract.
    // TODO: read `discard_unparseable_wrapper` from the parser config and drop
    // this name allowlist (hermes/qwen25/jamba/inkling) once the `dynamo-parsers`
    // dependency is bumped to a version that exports the field.
    fn suppresses_tool_call_markup(&self) -> bool {
        matches!(
            self.tool_call_parser.as_deref(),
            Some("hermes") | Some("qwen25") | Some("jamba") | Some("inkling") | Some("ergo")
        )
    }

    /// At the end of the stream, split a GLM-4.7 buffer that starts with calls into the
    /// calls and the text after them, when that text holds no GLM tag. Otherwise the whole
    /// buffer goes to the parser.
    fn glm47_split_at_end<'b>(&self, buffer: &'b str) -> (&'b str, Option<&'b str>) {
        let Some(ParserConfig::Glm47(config)) = self
            .tool_call_parser
            .as_deref()
            .and_then(|parser| get_tool_parser_map().get(parser))
            .map(|config| &config.parser_config)
        else {
            return (buffer, None);
        };
        match find_tool_call_group_end_glm47_at_eof(
            buffer,
            config,
            self.tool_definitions.as_deref(),
        ) {
            Some(end) if end < buffer.len() && !contains_glm47_tag(&buffer[end..], config) => {
                (&buffer[..end], Some(&buffer[end..]))
            }
            _ => (buffer, None),
        }
    }

    fn is_glm47(&self) -> bool {
        matches!(
            self.tool_call_parser
                .as_deref()
                .and_then(|parser| get_tool_parser_map().get(parser))
                .map(|config| &config.parser_config),
            Some(ParserConfig::Glm47(_))
        )
    }

    fn should_start_jail(&self, content: &str) -> bool {
        // Path 1: Check configured start sequences
        let sequence_match = !self.jail_start_sequences.is_empty()
            && self
                .jail_start_sequences
                .iter()
                .any(|seq| content.contains(seq));

        // Path 2: Check for tool call start pattern
        let tool_call_match = self.tool_call_parser.is_some()
            && detect_tool_call_start(content, self.tool_call_parser.as_deref()).unwrap_or(false);

        sequence_match || tool_call_match
    }

    fn prefix_before_first_tool_call_marker<'a>(&self, content: &'a str) -> Option<&'a str> {
        let mut first_marker: Option<usize> = None;

        for marker in &self.jail_start_sequences {
            if marker.is_empty() {
                continue;
            }
            if let Some(pos) = content.find(marker) {
                first_marker = Some(first_marker.map_or(pos, |current| current.min(pos)));
            }
        }

        first_marker.map(|pos| &content[..pos])
    }

    fn find_incremental_end_marker(
        &self,
        accumulated_content: &str,
        progress: &mut JailCompletionProgress,
    ) -> Option<usize> {
        if let Some(end_pos) = progress.pending_end_marker {
            return Some(end_pos);
        }

        let max_marker_len = self
            .jail_end_sequences
            .iter()
            .filter(|seq| !seq.is_empty())
            .map(String::len)
            .max()?;
        let overlap = max_marker_len.saturating_sub(1);
        let mut search_start = progress
            .next_end_search_start
            .min(accumulated_content.len())
            .saturating_sub(overlap);

        while search_start > 0 && !accumulated_content.is_char_boundary(search_start) {
            search_start -= 1;
        }

        // Preserve the pre-incremental contract: configured sequence order has
        // priority over text position when more than one marker is present.
        let found = self
            .jail_end_sequences
            .iter()
            .filter(|seq| !seq.is_empty())
            .find_map(|seq| {
                accumulated_content[search_start..]
                    .find(seq)
                    .map(|pos| search_start + pos + seq.len())
            })
            .inspect(|end_pos| progress.pending_end_marker = Some(*end_pos));

        if found.is_none() {
            progress.next_end_search_start = accumulated_content.len();
        }
        found
    }

    async fn parse_marker_tool_calls(&self, accumulated_content: &str) -> MarkerParseResult {
        try_tool_call_parse_aggregate(
            accumulated_content,
            self.tool_call_parser.as_deref(),
            self.tool_definitions.as_deref(),
        )
        .await
    }

    /// Parse the calls a new end marker closed, without the call still open after them.
    ///
    /// One multi-token chunk can carry a call's end marker and the next call's start
    /// marker (`</tool_call><tool_call>` under speculative decoding). Parsing the whole
    /// buffer at that point hands the parser a call that has not finished yet, and
    /// parsers that drop an unterminated call log it as truncated although generation
    /// goes on and the call is released once it closes. Only the closed region (as the
    /// parser's own end position finds it) is parsed here; if it yields nothing, the
    /// whole buffer is parsed as before.
    async fn parse_closed_marker_tool_calls(&self, accumulated_content: &str) -> MarkerParseResult {
        let closed_end =
            find_tool_call_end_position(accumulated_content, self.tool_call_parser.as_deref())
                .filter(|&pos| pos < accumulated_content.len());
        if let Some(pos) = closed_end
            && let Ok(parsed) = self
                .parse_marker_tool_calls(&accumulated_content[..pos])
                .await
            && !parsed.0.is_empty()
        {
            return Ok(parsed);
        }
        self.parse_marker_tool_calls(accumulated_content).await
    }

    async fn completion_from_parsed_tool_calls(
        &self,
        accumulated_content: &str,
        parsed: ParsedToolCalls,
    ) -> ParsedCompletion {
        let Some(parser) = self.tool_call_parser.as_deref() else {
            return ParsedCompletion::Invalid;
        };
        let Some(split_pos) = find_tool_call_end_position(accumulated_content, Some(parser)) else {
            return ParsedCompletion::Pending(parsed);
        };
        let marker_parse_result = if split_pos < accumulated_content.len() {
            match self
                .parse_marker_tool_calls(&accumulated_content[..split_pos])
                .await
            {
                Ok(reparsed) if !reparsed.0.is_empty() => Some(Ok(reparsed)),
                _ => return ParsedCompletion::Invalid,
            }
        } else {
            Some(Ok(parsed))
        };
        ParsedCompletion::Complete(CompletedJail {
            split_pos,
            marker_parse_result,
        })
    }

    /// Check completion only when incremental lexical state discovers a new
    /// marker or balanced JSON boundary. Parser results are cached only after
    /// successful validation and reused by the emission path.
    async fn check_jail_completion(
        &self,
        accumulated_content: &str,
        progress: &mut JailCompletionProgress,
    ) -> JailCompletion {
        match &self.jail_mode {
            JailMode::MarkerBased => {
                // Inkling's end token may legally appear inside a JSON string
                // argument, so the generic lexical marker scan cannot decide
                // completion for this family. Delegate the boundary to the
                // Inkling parser, which requires a complete JSON value followed
                // by the real outer fence. This also keeps a complete JSON body
                // without its fence jailed until finalize/EOF recovery.
                if self.tool_call_parser.as_deref() == Some("inkling") {
                    let Some(split_pos) =
                        find_tool_call_end_position(accumulated_content, Some("inkling"))
                    else {
                        return JailCompletion::Incomplete;
                    };
                    let marker_parse_result = match self
                        .parse_marker_tool_calls(&accumulated_content[..split_pos])
                        .await
                    {
                        Ok(parsed) if !parsed.0.is_empty() => Some(Ok(parsed)),
                        _ => None,
                    };
                    return JailCompletion::Complete(CompletedJail {
                        split_pos,
                        marker_parse_result,
                    });
                }

                // GLM-4.7 writes string arguments raw, so `</tool_call>` and
                // `</arg_value>` can be text inside a value (a heredoc that writes
                // a tool-call fixture). The schema-aware scan decides where the
                // calls end; the lexical end-marker scan below would cut them at
                // the first end marker. Buffers that do not start with a call
                // (bare bodies, stray markup) keep the end-marker handling.
                if let Some(ParserConfig::Glm47(glm47_config)) = self
                    .tool_call_parser
                    .as_deref()
                    .and_then(|parser| get_tool_parser_map().get(parser))
                    .map(|config| &config.parser_config)
                {
                    let tail_start = progress
                        .glm47_scanned_len
                        .min(accumulated_content.len())
                        .saturating_sub(GLM47_LONGEST_TAG - 1);
                    let tail_start = (0..=tail_start)
                        .rev()
                        .find(|&i| accumulated_content.is_char_boundary(i))
                        .unwrap_or(0);
                    let first_scan = progress.glm47_scanned_len == 0;
                    progress.glm47_scanned_len = accumulated_content.len();
                    if !first_scan
                        && !contains_glm47_tag(&accumulated_content[tail_start..], glm47_config)
                    {
                        return JailCompletion::Incomplete;
                    }
                    match find_complete_tool_call_end_position_glm47(
                        accumulated_content,
                        glm47_config,
                        self.tool_definitions.as_deref(),
                    ) {
                        Glm47StreamBoundary::Complete(split_pos) => {
                            let marker_parse_result = match self
                                .parse_marker_tool_calls(&accumulated_content[..split_pos])
                                .await
                            {
                                Ok(parsed) if !parsed.0.is_empty() => Some(Ok(parsed)),
                                _ => None,
                            };
                            return JailCompletion::Complete(CompletedJail {
                                split_pos,
                                marker_parse_result,
                            });
                        }
                        Glm47StreamBoundary::Undecided => return JailCompletion::Incomplete,
                        Glm47StreamBoundary::NotACall => {}
                    }
                }

                // Kimi K3 XTML spans are structurally delimited: scan only the
                // newly appended tail for a close/terminator marker, then let
                // `find_tool_call_end_position_kimi_k3` decide completion without
                // invoking `try_tool_call_parse_kimi_k3` on every chunk.
                if let Some(ParserConfig::KimiK3(kimi_k3_config)) = self
                    .tool_call_parser
                    .as_deref()
                    .and_then(|parser| get_tool_parser_map().get(parser))
                    .map(|config| &config.parser_config)
                {
                    let tail_start = progress
                        .kimi_k3_scanned_len
                        .min(accumulated_content.len())
                        .saturating_sub(KIMI_K3_LONGEST_MARKER - 1);
                    let tail_start = (0..=tail_start)
                        .rev()
                        .find(|&i| accumulated_content.is_char_boundary(i))
                        .unwrap_or(0);
                    let first_scan = progress.kimi_k3_scanned_len == 0;
                    progress.kimi_k3_scanned_len = accumulated_content.len();

                    if !first_scan {
                        let tail = &accumulated_content[tail_start..];
                        let in_tools_section = accumulated_content.starts_with(TOOLS_OPEN)
                            || accumulated_content.starts_with(SPACED_TOOLS_OPEN);
                        let has_boundary = if in_tools_section {
                            tail.contains(TOOLS_CLOSE)
                                || tail.contains(SPACED_TOOLS_CLOSE)
                                || tail.contains(MESSAGE_CLOSE)
                                || tail.contains(SPACED_MESSAGE_CLOSE)
                                || tail.contains(END_OF_MSG)
                        } else {
                            tail.contains(SEP) || tail.contains(END_OF_MSG)
                        };
                        if !has_boundary {
                            return JailCompletion::Incomplete;
                        }
                    }

                    return match find_tool_call_end_position_kimi_k3(
                        accumulated_content,
                        kimi_k3_config,
                    ) {
                        Some(split_pos) => {
                            let marker_parse_result = match self
                                .parse_marker_tool_calls(&accumulated_content[..split_pos])
                                .await
                            {
                                Ok(parsed) if !parsed.0.is_empty() => Some(Ok(parsed)),
                                _ => None,
                            };
                            JailCompletion::Complete(CompletedJail {
                                split_pos,
                                marker_parse_result,
                            })
                        }
                        None => JailCompletion::Incomplete,
                    };
                }

                if let Some(parsed) = progress.pending_parse.take() {
                    match self
                        .completion_from_parsed_tool_calls(accumulated_content, parsed)
                        .await
                    {
                        ParsedCompletion::Complete(completed) => {
                            return JailCompletion::Complete(completed);
                        }
                        ParsedCompletion::Pending(parsed) => {
                            progress.pending_parse = Some(parsed);
                        }
                        ParsedCompletion::Invalid => {}
                    }
                }

                if let Some(end_pos) =
                    self.find_incremental_end_marker(accumulated_content, progress)
                {
                    if self.tool_call_parser.is_none() {
                        return JailCompletion::Complete(CompletedJail {
                            split_pos: end_pos,
                            marker_parse_result: None,
                        });
                    }

                    match self
                        .parse_closed_marker_tool_calls(accumulated_content)
                        .await
                    {
                        Ok(parsed) if !parsed.0.is_empty() => {
                            match self
                                .completion_from_parsed_tool_calls(accumulated_content, parsed)
                                .await
                            {
                                ParsedCompletion::Complete(completed) => {
                                    return JailCompletion::Complete(completed);
                                }
                                ParsedCompletion::Pending(parsed) => {
                                    progress.pending_parse = Some(parsed);
                                    progress.pending_end_marker = None;
                                    progress.next_end_search_start = accumulated_content.len();
                                }
                                ParsedCompletion::Invalid => {}
                            }
                            return JailCompletion::Incomplete;
                        }
                        _ => {
                            return JailCompletion::Complete(CompletedJail {
                                split_pos: end_pos,
                                marker_parse_result: None,
                            });
                        }
                    }
                }

                let should_parse = match &self.completion_strategy {
                    CompletionStrategy::EndMarker => false,
                    CompletionStrategy::JsonBoundary { start_tokens } => progress
                        .json
                        .new_complete_end(accumulated_content, start_tokens)
                        .is_some(),
                    CompletionStrategy::ParserDriven => progress.pending_parse.is_none(),
                };

                if should_parse
                    && let Ok(parsed) = self.parse_marker_tool_calls(accumulated_content).await
                    && !parsed.0.is_empty()
                {
                    match self
                        .completion_from_parsed_tool_calls(accumulated_content, parsed)
                        .await
                    {
                        ParsedCompletion::Complete(completed) => {
                            return JailCompletion::Complete(completed);
                        }
                        ParsedCompletion::Pending(parsed) => {
                            progress.pending_parse = Some(parsed);
                        }
                        ParsedCompletion::Invalid => {}
                    }
                }

                JailCompletion::Incomplete
            }
            JailMode::Immediate { format } => {
                let Some(split_pos) = progress.json.new_complete_end(accumulated_content, &[])
                else {
                    return JailCompletion::Incomplete;
                };
                let Ok(value) =
                    serde_json::from_str::<serde_json::Value>(&accumulated_content[..split_pos])
                else {
                    return JailCompletion::Incomplete;
                };

                let is_complete = match format {
                    ToolChoiceFormat::SingleObject { .. } => value.is_object(),
                    ToolChoiceFormat::ArrayOfTools => {
                        value.as_array().is_some_and(|array| !array.is_empty())
                    }
                };

                if is_complete {
                    JailCompletion::Complete(CompletedJail {
                        split_pos,
                        marker_parse_result: None,
                    })
                } else {
                    JailCompletion::Incomplete
                }
            }
        }
    }

    /// Parse tool calls from accumulated content and create choice.
    ///
    /// `is_finalize` selects the recovery-enabled aggregator (missing
    /// outer end-token / truncated JSON). Streaming early-exit callers pass
    /// `false`; the stream-end finalize path passes `true`.
    async fn create_tool_call_choice(
        &self,
        choice_index: u32,
        accumulated_content: &str,
        base_choice: &ChatChoiceStream,
        tool_call_offset: usize,
        is_finalize: bool,
        marker_parse_result: Option<MarkerParseResult>,
    ) -> ChatChoiceStream {
        match &self.jail_mode {
            JailMode::MarkerBased => {
                // Traditional marker-based tool call parsing
                let parse_result = if let Some(parse_result) = marker_parse_result {
                    parse_result
                } else if is_finalize {
                    try_tool_call_parse_aggregate_finalize(
                        accumulated_content,
                        self.tool_call_parser.as_deref(),
                        self.tool_definitions.as_deref(),
                    )
                    .await
                } else {
                    self.parse_marker_tool_calls(accumulated_content).await
                };
                match parse_result {
                    Ok((tool_calls, normal_text)) if !tool_calls.is_empty() => {
                        // If a named tool filter is set (tool_choice=named + parser path), reject
                        // tool calls that don't match the required tool name.
                        let tool_calls = if let Some(ref required_name) = self.named_tool_name {
                            let tool_call_count = tool_calls.len();
                            let filtered: Vec<_> = tool_calls
                                .into_iter()
                                .filter(|tc| tc.function.name == *required_name)
                                .collect();
                            if filtered.is_empty() {
                                tracing::warn!(
                                    parsed_calls = tool_call_count,
                                    "tool_choice=named: parser emitted no matching tool calls; dropping jail output"
                                );
                            }
                            filtered
                        } else {
                            tool_calls
                        };

                        if tool_calls.is_empty() {
                            // All parsed calls were filtered out — emit the parser's stripped
                            // normal_text, not accumulated_content (which still contains the
                            // raw tool-call markers).
                            return create_choice_stream(
                                choice_index,
                                Some(Role::Assistant),
                                normal_text.as_deref().unwrap_or(""),
                                None,
                                base_choice.finish_reason,
                                base_choice.logprobs.clone(),
                            );
                        }

                        // Convert to streaming format
                        let tool_call_chunks: Vec<ChatCompletionMessageToolCallChunk> = tool_calls
                            .into_iter()
                            .enumerate()
                            .map(|(idx, tool_call)| ChatCompletionMessageToolCallChunk {
                                index: (tool_call_offset + idx) as u32,
                                id: Some(tool_call.id),
                                r#type: Some(FunctionType::Function),
                                function: Some(FunctionCallStream {
                                    name: Some(tool_call.function.name),
                                    arguments: Some(tool_call.function.arguments),
                                }),
                            })
                            .collect();
                        create_choice_stream(
                            choice_index,
                            Some(Role::Assistant),
                            normal_text.as_deref().unwrap_or(""),
                            Some(tool_call_chunks),
                            base_choice.finish_reason,
                            base_choice.logprobs.clone(),
                        )
                    }
                    Ok((_, normal_text)) => {
                        // Parser succeeded but extracted no structured tool calls. Most parsers
                        // signal which sub-case via normal_text:
                        //   - Some(""):  parser detected markers but couldn't form a complete
                        //                call (e.g. kimi truncated mid-arg, or start token with
                        //                no valid JSON). Drop the buffer — accumulated_content
                        //                still has the raw markers and would leak.
                        //   - otherwise: parser saw no markers (false positive entry, e.g.
                        //                mistral on a stray `{` in prose, or default `<tool_call>`
                        //                token when manual sequences are configured). Pass
                        //                accumulated_content through verbatim — it's regular text
                        //                and may carry leading/trailing whitespace the parser
                        //                would have trimmed.
                        //
                        // Harmony is different because its tool parser is also responsible for
                        // stripping Harmony envelopes when no reasoning parser is configured.
                        // In zero-call Harmony marker cases, emit the stripped normal_text rather
                        // than accumulated_content, which still contains raw protocol markers.
                        let content: String = if is_finalize
                            && self.tool_call_parser.as_deref() == Some("minimax_m2")
                            && self
                                .prefix_before_first_tool_call_marker(accumulated_content)
                                .is_some()
                        {
                            // MiniMax's reference parser is strict: missing paired fences means
                            // zero recovered calls. The raw `<minimax:tool_call>` envelope is
                            // still protocol markup, so keep only pre-call prose at stream end.
                            self.prefix_before_first_tool_call_marker(accumulated_content)
                                .unwrap_or("")
                                .to_string()
                        } else if normal_text.as_deref() == Some("") {
                            String::new()
                        } else if is_kimi_k3_parser(self.tool_call_parser.as_deref()) {
                            // K3's parser owns both response and tools
                            // channels. Its stripped response text is therefore
                            // authoritative even when no structured call is
                            // present in the jailed XTML span.
                            normal_text.unwrap_or_default()
                        } else if is_harmony_parser(self.tool_call_parser.as_deref())
                            && contains_harmony_protocol(accumulated_content)
                        {
                            normal_text.as_deref().unwrap_or("").to_string()
                        } else if self.suppresses_tool_call_markup() {
                            // No call parsed out of a jailed buffer: strip the markers rather
                            // than leak the raw text. Handled in the jail so it holds regardless
                            // of the installed parser version.
                            if let Some(prefix) =
                                self.prefix_before_first_tool_call_marker(accumulated_content)
                            {
                                // Truncated / unparseable wrapper: keep the prose before the
                                // opening marker, drop the rest.
                                prefix.trim_end().to_string()
                            } else if self.jail_end_sequences.iter().any(|seq| {
                                !seq.is_empty() && accumulated_content.contains(seq.as_str())
                            }) {
                                // Orphan close marker(s) with no opener: remove every occurrence
                                // (not just trailing) so a mid-buffer marker can't leak.
                                let mut cleaned = accumulated_content.to_string();
                                for seq in self.jail_end_sequences.iter().filter(|s| !s.is_empty())
                                {
                                    cleaned = cleaned.replace(seq.as_str(), "");
                                }
                                cleaned.trim().to_string()
                            } else {
                                // No markers: false-positive jail entry on prose, pass through.
                                accumulated_content.to_string()
                            }
                        } else {
                            // Other parsers / generic jails: release the buffer verbatim.
                            accumulated_content.to_string()
                        };
                        create_choice_stream(
                            choice_index,
                            Some(Role::Assistant),
                            &content,
                            None,
                            base_choice.finish_reason,
                            base_choice.logprobs.clone(),
                        )
                    }
                    Err(e) => {
                        // Parser errored — emit empty content rather than the raw buffer.
                        // accumulated_content may still contain tool-call markers, and
                        // surfacing those to the user is the leak we're guarding against.
                        // The warn! gives operators visibility into the failure.
                        tracing::warn!(
                            error_kind = parse_error_kind(&e),
                            parser = self.tool_call_parser.as_deref().unwrap_or("default"),
                            buffered_len = accumulated_content.len(),
                            "tool-call parser errored; dropping buffered content to avoid marker leak"
                        );
                        create_choice_stream(
                            choice_index,
                            Some(Role::Assistant),
                            "",
                            None,
                            base_choice.finish_reason,
                            base_choice.logprobs.clone(),
                        )
                    }
                }
            }
            JailMode::Immediate { format } => {
                // tool_choice=required/named path (SGLang/vLLM-style).
                //
                // Primary parser is try_tool_call_parse_basic_json (the
                // base_json_parser) since guided decoding constrains output
                // to a bare JSON shape. Fallbacks cover two edge cases:
                //
                //   * Named tool_choice when the schema produces just the
                //     parameters object (no {name, parameters} wrapper) —
                //     handled by parse_tool_choice_json, which knows the
                //     target tool_name from ToolChoiceFormat::SingleObject.
                //
                //   * Backends that do not honor guided decoding and emit
                //     the model's native format instead (e.g. qwen3_coder
                //     XML). In that case try_tool_call_parse_aggregate with
                //     the configured tool_call_parser recovers the call.
                let mut tool_call_chunks: Vec<ChatCompletionMessageToolCallChunk> = Vec::new();
                let mut preserve_source_indices = false;

                // 1. Required-choice extraction preserves each array element's
                //    SOURCE index so it stays in the cursor's sparse index space.
                if self.guided_streaming
                    && matches!(format, ToolChoiceFormat::ArrayOfTools)
                    && let Ok(chunks) = self.parse_tool_choice_json(accumulated_content, format)
                    && !chunks.is_empty()
                {
                    tool_call_chunks = chunks;
                    preserve_source_indices = true;
                }

                // 2. Primary: bare-JSON extraction — handles
                //    `[{name,parameters}, ...]`, `{name,parameters}`,
                //    `{name,arguments}`, and arrays of either.
                let basic_json_cfg = JsonParserConfig {
                    bare_json_mode: true,
                    ..Default::default()
                };
                // This fallback has no malformed-entry gaps, so enumeration is its
                // local index space. The required streaming path above retains source
                // positions; both receive the cumulative payload offset below.
                if tool_call_chunks.is_empty()
                    && let Ok((parsed, _)) = try_tool_call_parse_basic_json(
                        accumulated_content,
                        &basic_json_cfg,
                        self.tool_definitions.as_deref(),
                    )
                    && !parsed.is_empty()
                {
                    tool_call_chunks.extend(parsed.into_iter().enumerate().map(|(idx, tc)| {
                        ChatCompletionMessageToolCallChunk {
                            index: idx as u32,
                            id: Some(tc.id),
                            r#type: Some(FunctionType::Function),
                            function: Some(FunctionCallStream {
                                name: Some(tc.function.name),
                                arguments: Some(tc.function.arguments),
                            }),
                        }
                    }));
                }

                // 3. Named-only fallback: output is just the parameters object
                //    (tool_name is supplied by SingleObject format).
                if tool_call_chunks.is_empty()
                    && let Ok(chunks) = self.parse_tool_choice_json(accumulated_content, format)
                {
                    tool_call_chunks = chunks;
                }

                // 4. Marker-based fallback for backends that did not enforce
                //    guided decoding and emitted the model's native format.
                if tool_call_chunks.is_empty()
                    && self.tool_call_parser.is_some()
                    && let Ok((tool_calls, _)) = try_tool_call_parse_aggregate(
                        accumulated_content,
                        self.tool_call_parser.as_deref(),
                        self.tool_definitions.as_deref(),
                    )
                    .await
                {
                    tool_call_chunks.extend(tool_calls.into_iter().enumerate().map(|(idx, tc)| {
                        ChatCompletionMessageToolCallChunk {
                            index: idx as u32,
                            id: Some(tc.id),
                            r#type: Some(FunctionType::Function),
                            function: Some(FunctionCallStream {
                                name: Some(tc.function.name),
                                arguments: Some(tc.function.arguments),
                            }),
                        }
                    }));
                }

                // Named filter: drop any parsed calls whose name doesn't match.
                // Track whether the filter drained a non-empty list so we can
                // suppress the content fallback below — otherwise the raw
                // wrong-tool JSON would leak to the client as assistant text.
                let mut filter_dropped_all = false;
                if let Some(ref required_name) = self.named_tool_name {
                    let pre_filter_len = tool_call_chunks.len();
                    tool_call_chunks.retain(|tc| {
                        tc.function.as_ref().and_then(|f| f.name.as_deref())
                            == Some(required_name.as_str())
                    });
                    if pre_filter_len > 0 && tool_call_chunks.is_empty() {
                        filter_dropped_all = true;
                        tracing::warn!(
                            parsed_calls = pre_filter_len,
                            "tool_choice=named: parsers emitted no matching tool calls; dropping jail output"
                        );
                    }
                }

                if preserve_source_indices {
                    // The guided required cursor uses source array positions, including
                    // gaps for malformed elements, so completion must keep that space.
                    for chunk in &mut tool_call_chunks {
                        chunk.index += tool_call_offset as u32;
                    }
                } else {
                    // Fallback parsers have no streamed source indices to reconcile.
                    // Compact after named filtering to keep the public index contract.
                    for (index, chunk) in tool_call_chunks.iter_mut().enumerate() {
                        chunk.index = (tool_call_offset + index) as u32;
                    }
                }

                if !tool_call_chunks.is_empty() {
                    create_choice_stream(
                        choice_index,
                        Some(Role::Assistant),
                        "",
                        Some(tool_call_chunks),
                        base_choice.finish_reason,
                        base_choice.logprobs.clone(),
                    )
                } else if filter_dropped_all {
                    // Named filter rejected every parsed call — do not leak
                    // the wrong-tool JSON back as content.
                    create_choice_stream(
                        choice_index,
                        Some(Role::Assistant),
                        "",
                        None,
                        base_choice.finish_reason,
                        base_choice.logprobs.clone(),
                    )
                } else {
                    // All parsing paths failed — return accumulated content as text.
                    create_choice_stream(
                        choice_index,
                        Some(Role::Assistant),
                        accumulated_content,
                        None,
                        base_choice.finish_reason,
                        base_choice.logprobs.clone(),
                    )
                }
            }
        }
    }

    /// Helper to create a ChatCompletionMessageToolCallChunk
    fn create_tool_call_chunk(
        index: u32,
        name: String,
        arguments: String,
    ) -> ChatCompletionMessageToolCallChunk {
        ChatCompletionMessageToolCallChunk {
            index,
            id: Some(format!("call-{}", Uuid::new_v4())),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: Some(name),
                arguments: Some(arguments),
            }),
        }
    }

    /// Parse tool_choice JSON output into tool call chunks
    fn parse_tool_choice_json(
        &self,
        json_content: &str,
        format: &ToolChoiceFormat,
    ) -> anyhow::Result<Vec<ChatCompletionMessageToolCallChunk>> {
        let parsed = serde_json::from_str::<serde_json::Value>(json_content)?;

        match format {
            ToolChoiceFormat::SingleObject { tool_name } => {
                // For named tool choice: JSON is the parameters object
                if parsed.is_object()
                    && let Ok(raw) = serde_json::from_str::<Box<RawValue>>(json_content)
                {
                    Ok(vec![Self::create_tool_call_chunk(
                        0,
                        tool_name.clone(),
                        raw.get().to_string(),
                    )])
                } else {
                    Ok(vec![])
                }
            }
            ToolChoiceFormat::ArrayOfTools => {
                // Keep source array positions and raw argument bytes. The cursor
                // uses those same positions, including gaps for malformed entries.
                if parsed.is_array()
                    && let Some(calls) = parse_indexed_calls(json_content, false)?
                {
                    let chunks = calls
                        .into_iter()
                        .map(|(idx, call)| {
                            Self::create_tool_call_chunk(
                                idx as u32,
                                call.function.name,
                                call.function.arguments,
                            )
                        })
                        .collect();
                    Ok(chunks)
                } else {
                    Ok(vec![])
                }
            }
        }
    }

    /// Post-processor that sets finish_reason to ToolCalls when tool calls were emitted
    /// This should be called after apply() to fix the finish_reason for tool call chunks
    fn fix_finish_reason<S>(
        input_stream: S,
        jail_mode: JailMode,
        named_tool_active: bool,
    ) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
    where
        S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
    {
        let _ = named_tool_active;
        let _ = &jail_mode;
        stream! {
            tokio::pin!(input_stream);
            let mut has_tool_calls_per_choice: HashMap<u32, bool> = HashMap::new();
            // Choices that already received a finish_reason during the stream — used by
            // the backstop below to avoid synthesizing a duplicate.
            let mut terminated: HashSet<u32> = HashSet::new();
            // Last response, kept (with choices cleared) as a template for a synthesized
            // finish_reason chunk when the stream ended without one.
            let mut template: Option<CreateChatCompletionStreamResponse> = None;
            // Choices for which this post-processor has already emitted a synthetic
            // terminal chunk. Tracking this per choice allows a later tool-call choice
            // to terminate even if an earlier empty-choices chunk emitted nothing.
            let mut synthesized: HashSet<u32> = HashSet::new();

            while let Some(mut response) = input_stream.next().await {
                // Track if any choice emitted tool calls, and which already terminated.
                if let Some(ref data) = response.data {
                    for choice in &data.choices {
                        if choice.delta.tool_calls.is_some() {
                            has_tool_calls_per_choice.insert(choice.index, true);
                        }
                        if choice.finish_reason.is_some() {
                            terminated.insert(choice.index);
                        }
                    }
                    {
                        let mut t = data.clone();
                        t.choices.clear();
                        template = Some(t);
                    }
                }

                // Fix finish_reason based on jail mode and whether tool calls were emitted
                if let Some(ref mut data) = response.data {
                    for choice in &mut data.choices {
                        if let Some(finish) = choice.finish_reason {
                            // Only modify Stop finish reason, preserve Length/ContentFilter
                            if finish == FinishReason::Stop {
                                let has_tool_calls = has_tool_calls_per_choice.get(&choice.index).copied().unwrap_or(false);

                                // OpenAI spec: whenever tool_calls were emitted on this
                                // choice, finish_reason MUST be "tool_calls" — regardless of
                                // whether tool_choice was "auto", "required", or a named
                                // function.
                                match &jail_mode {
                                    JailMode::MarkerBased => {
                                        if has_tool_calls {
                                            choice.finish_reason = Some(FinishReason::ToolCalls);
                                        }
                                    }
                                    JailMode::Immediate { format: _ } => {
                                        if has_tool_calls {
                                            choice.finish_reason = Some(FinishReason::ToolCalls);
                                        }
                                    }
                                }
                            }
                            // Length and ContentFilter are preserved as-is
                        }
                    }
                }

                // OpenAI stream ordering: the terminal finish_reason chunk must precede
                // the usage-only chunk. When a chunk with no choices arrives (the
                // frontend's compliance usage chunk, or any other empty-choices chunk)
                // and tool-call choices are still missing a finish_reason, synthesize
                // their terminal `ToolCalls` chunks *before* yielding this one.
                let is_empty_choices = response
                    .data
                    .as_ref()
                    .is_some_and(|d| d.choices.is_empty());
                if is_empty_choices && let Some(template) = &template {
                    let mut indices: Vec<_> = has_tool_calls_per_choice
                        .iter()
                        .filter_map(|(index, has)| {
                            (*has && !terminated.contains(index) && !synthesized.contains(index))
                                .then_some(*index)
                        })
                        .collect();
                    indices.sort_unstable();
                    for index in indices {
                        yield stream_choice_chunk_from_template(
                            template,
                            index,
                            None,
                            None,
                            Some(FinishReason::ToolCalls),
                        );
                        synthesized.insert(index);
                    }
                }

                yield response;
            }

            // Backstop: the stream ended without a finish_reason AND without an
            // empty-choices/usage chunk to anchor the synthesized terminal chunks
            // before (e.g. the engine dropped the terminal signal and the frontend
            // never emitted a usage chunk). Emit one trailing `ToolCalls` chunk per
            // tool-call choice that never received a finish_reason. Strict OpenAI
            // clients wait for a non-null finish_reason before considering a tool call
            // complete; without this they hang until their client-side timeout.
            if let Some(template) = template {
                let mut indices: Vec<_> = has_tool_calls_per_choice
                    .iter()
                    .filter_map(|(index, has)| {
                        (*has && !terminated.contains(index) && !synthesized.contains(index))
                            .then_some(*index)
                    })
                    .collect();
                indices.sort_unstable();
                for index in indices {
                    yield stream_choice_chunk_from_template(
                        &template,
                        index,
                        None,
                        None,
                        Some(FinishReason::ToolCalls),
                    );
                    synthesized.insert(index);
                }
            }
        }
    }
}

/// Builder for configuring a JailedStream
pub struct JailedStreamBuilder {
    jail_start_sequences: Vec<String>,
    jail_end_sequences: Vec<String>,
    has_custom_end_sequences: bool,
    tool_call_parser: Option<String>,
    /// When set, only tool calls with this name are emitted (enforces tool_choice=named
    /// when a tool_call_parser is active and the parser-aware MarkerBased path is used).
    named_tool_name: Option<String>,
    tool_definitions: Option<Vec<crate::tool_calling::ToolDefinition>>,
    emission_mode: EmissionMode,
    jail_mode: JailMode,
    guided_streaming: bool,
}

impl JailedStreamBuilder {
    /// Create a new builder with default settings
    pub fn new() -> Self {
        Self {
            jail_start_sequences: Vec::new(),
            jail_end_sequences: Vec::new(),
            has_custom_end_sequences: false,
            guided_streaming: false,
            tool_call_parser: None,
            named_tool_name: None,
            tool_definitions: None,
            emission_mode: EmissionMode::default(),
            jail_mode: JailMode::MarkerBased,
        }
    }

    /// Add a sequence that triggers jailing when detected
    pub fn jail_start_sequence(mut self, sequence: impl Into<String>) -> Self {
        self.jail_start_sequences.push(sequence.into());
        self
    }

    /// Add multiple sequences that trigger jailing when detected
    pub fn jail_start_sequences(
        mut self,
        sequences: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.jail_start_sequences
            .extend(sequences.into_iter().map(Into::into));
        self
    }

    /// Add a sequence that ends jailing when detected
    pub fn jail_end_sequence(mut self, sequence: impl Into<String>) -> Self {
        self.has_custom_end_sequences = true;
        self.jail_end_sequences.push(sequence.into());
        self
    }

    /// Add multiple sequences that end jailing when detected
    pub fn jail_end_sequences(
        mut self,
        sequences: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.has_custom_end_sequences = true;
        self.jail_end_sequences
            .extend(sequences.into_iter().map(Into::into));
        self
    }

    /// Set the tool call parser to use for detection and parsing
    pub fn tool_call_parser(mut self, parser: impl Into<String>) -> Self {
        self.tool_call_parser = Some(parser.into());
        self
    }

    /// Constrain parsed output to a single named tool (for tool_choice=named + parser path).
    /// When set, tool calls emitted by the parser that don't match `tool_name` are silently
    /// filtered out, enforcing the named-tool contract even when the model emits the wrong tool.
    pub fn named_tool_filter(mut self, tool_name: impl Into<String>) -> Self {
        self.named_tool_name = Some(tool_name.into());
        self
    }

    /// Set the tool definitions for runtime validation and parsing
    pub fn tool_definitions(mut self, tools: Vec<crate::tool_calling::ToolDefinition>) -> Self {
        self.tool_definitions = Some(tools);
        self
    }

    /// Set the emission mode for handling multiple choices
    pub fn emission_mode(mut self, mode: EmissionMode) -> Self {
        self.emission_mode = mode;
        self
    }

    /// Enable single choice per chunk emission for OpenAI compatibility
    pub fn single_choice_per_chunk(mut self) -> Self {
        self.emission_mode = EmissionMode::SingleChoicePerChunk;
        self
    }

    /// Enable packed emission mode (multiple choices per chunk)
    pub fn packed_emission(mut self) -> Self {
        self.emission_mode = EmissionMode::Packed;
        self
    }

    /// Enable immediate jail mode for tool_choice=named
    pub fn tool_choice_named(mut self, tool_name: String) -> Self {
        self.jail_mode = JailMode::Immediate {
            format: ToolChoiceFormat::SingleObject { tool_name },
        };
        self
    }

    /// Release guided tool calls incrementally instead of buffering to the closing brace.
    ///
    /// Only meaningful with `tool_choice_required` / `tool_choice_named`, where guided
    /// decoding already fixed the payload's shape. Off by default because it changes
    /// the emission shape: a single terminal tool-call delta becomes a name delta
    /// followed by argument fragments.
    pub fn guided_streaming(mut self, enabled: bool) -> Self {
        self.guided_streaming = enabled;
        self
    }

    /// Enable immediate jail mode for tool_choice=required.
    pub fn tool_choice_required(mut self) -> Self {
        self.jail_mode = JailMode::Immediate {
            format: ToolChoiceFormat::ArrayOfTools,
        };
        self
    }

    /// Build the configured JailedStream
    pub fn build(mut self) -> JailedStream {
        let mut parser_config = None;

        // Auto-populate jail sequences from parser config if not manually configured
        if let Some(ref parser_name) = self.tool_call_parser {
            let parser_map = get_tool_parser_map();
            if let Some(config) = parser_map.get(parser_name.as_str()) {
                parser_config = Some(&config.parser_config);
                // Auto-populate start sequences if none configured
                if self.jail_start_sequences.is_empty() {
                    self.jail_start_sequences = config.parser_config.tool_call_start_tokens();
                }

                // Auto-populate end sequences if none configured
                if self.jail_end_sequences.is_empty() {
                    self.jail_end_sequences = config
                        .parser_config
                        .tool_call_end_tokens()
                        .iter()
                        .filter(|&s| !s.is_empty())
                        .cloned()
                        .collect();
                }
            }
        }

        let completion_strategy = if self.has_custom_end_sequences {
            CompletionStrategy::EndMarker
        } else {
            match parser_config {
                Some(ParserConfig::Json(config)) => match &config.parser_type {
                    JsonParserType::Basic => CompletionStrategy::JsonBoundary {
                        start_tokens: config.tool_call_start_tokens.clone(),
                    },
                    JsonParserType::DeepseekV3 | JsonParserType::DeepseekV31 => {
                        CompletionStrategy::ParserDriven
                    }
                },
                Some(ParserConfig::Pythonic | ParserConfig::Typescript) => {
                    CompletionStrategy::ParserDriven
                }
                Some(ParserConfig::Xml(config)) if config.backoff_when_no_wrapper => {
                    CompletionStrategy::ParserDriven
                }
                // A K3 call-close can occur inside an outer tools section. Let
                // the parser decide whether that closes a bare call or whether
                // the jail must remain held until the tools-close marker.
                Some(ParserConfig::KimiK3(_)) => CompletionStrategy::ParserDriven,
                _ => CompletionStrategy::EndMarker,
            }
        };

        // Collect all possible marker patterns for the MarkerMatcher
        let mut all_patterns = Vec::new();

        // Add configured start sequences (now auto-populated if needed)
        all_patterns.extend(self.jail_start_sequences.clone());

        // Add patterns from tool call parser if configured (for redundancy)
        if let Some(ref parser_name) = self.tool_call_parser {
            let parser_map = get_tool_parser_map();
            if let Some(config) = parser_map.get(parser_name.as_str()) {
                // Add start tokens from the parser config
                all_patterns.extend(config.parser_config.tool_call_start_tokens());
                if parser_name == "inkling" {
                    // Catch an orphan `<|end_message|>` even though it is not a
                    // tool-call opener. Otherwise a split close token bypasses
                    // the jail and leaks as normal content. The Inkling parser
                    // strips the parser-owned token when the stream finalizes.
                    all_patterns.extend(config.parser_config.tool_call_end_tokens());
                }
                if let ParserConfig::Glm47(glm_config) = &config.parser_config
                    && let Some(tools) = self.tool_definitions.as_ref()
                {
                    for tool in tools {
                        if !tool.name.is_empty() {
                            all_patterns.push(format!("{}{}", tool.name, glm_config.arg_key_start));
                        }
                    }
                }
            }
        }

        // Add common tool call markers to ensure we detect all formats
        // Only include these when a specific parser is NOT configured,
        // to avoid unexpected false positives for explicit formats
        if self.tool_call_parser.is_none() {
            let common_markers = vec![
                "<TOOLCALL>".to_string(),     // nemotron_deci format
                "<tool_call>".to_string(),    // hermes format
                "[TOOL_CALLS]".to_string(),   // mistral format
                "<|python_tag|>".to_string(), // llama3_json format
                "functools[".to_string(),     // phi4 format
                // Add JSON start patterns for Mistral-style tool calls
                "[{".to_string(),
                "{".to_string(),
                // Note: Harmony parser uses JSON patterns, covered by "{" above
            ];
            for marker in common_markers {
                if !all_patterns.contains(&marker) {
                    all_patterns.push(marker);
                }
            }
        }

        // Create the marker matcher (fallback to empty patterns if none configured)
        let marker_matcher = if all_patterns.is_empty() {
            // If no patterns, create a dummy matcher that never matches
            MarkerMatcher::new(vec!["__NEVER_MATCH__".to_string()])
                .expect("Failed to create dummy MarkerMatcher")
        } else {
            tracing::debug!(pattern_count = all_patterns.len(), "Creating MarkerMatcher");
            MarkerMatcher::new(all_patterns)
                .expect("Failed to create MarkerMatcher with configured patterns")
        };

        JailedStream {
            jail_start_sequences: self.jail_start_sequences,
            jail_end_sequences: self.jail_end_sequences,
            completion_strategy,
            tool_call_parser: self.tool_call_parser,
            named_tool_name: self.named_tool_name,
            tool_definitions: self.tool_definitions,
            emission_mode: self.emission_mode,
            marker_matcher,
            jail_mode: self.jail_mode,
            guided_streaming: self.guided_streaming,
        }
    }
}

impl Default for JailedStreamBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Build and apply a [`JailedStream`] from an OpenAI `tool_choice` option.
///
/// This is the single mapping from `(parser, tool_choice, tools)` to a
/// configured jail, shared by the frontend preprocessor and the conformance
/// harness so both drive the jail identically. It moved here with the jail
/// (previously `OpenAIPreprocessor::apply_tool_calling_jail` in dynamo
/// `lib/llm`) so there is one definition, not a copy per caller.
pub fn apply_tool_calling_jail<S>(
    tool_call_parser: Option<String>,
    tool_choice: Option<dynamo_protocols::types::ChatCompletionToolChoiceOption>,
    tool_definitions: Option<Vec<crate::tool_calling::ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    stream: S,
) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    apply_tool_calling_jail_configured(
        tool_call_parser,
        tool_choice,
        tool_definitions,
        uses_tool_call_structural_tag,
        false,
        stream,
    )
}

/// Like [`apply_tool_calling_jail`], but able to release guided tool calls as they
/// arrive instead of buffering to the payload's closing brace.
///
/// Separate entry point so the existing signature keeps working for published
/// consumers: incremental release changes the emission SHAPE (one terminal tool-call
/// delta becomes a name delta followed by argument fragments), so a caller opts in.
pub fn apply_tool_calling_jail_with_guided_streaming<S>(
    tool_call_parser: Option<String>,
    tool_choice: Option<dynamo_protocols::types::ChatCompletionToolChoiceOption>,
    tool_definitions: Option<Vec<crate::tool_calling::ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    stream: S,
) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    apply_tool_calling_jail_configured(
        tool_call_parser,
        tool_choice,
        tool_definitions,
        uses_tool_call_structural_tag,
        true,
        stream,
    )
}

fn apply_tool_calling_jail_configured<S>(
    tool_call_parser: Option<String>,
    tool_choice: Option<dynamo_protocols::types::ChatCompletionToolChoiceOption>,
    tool_definitions: Option<Vec<crate::tool_calling::ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    guided_streaming: bool,
    stream: S,
) -> impl Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    use dynamo_protocols::types::ChatCompletionToolChoiceOption;

    let mut builder = JailedStream::builder().guided_streaming(guided_streaming);

    let uses_native_forced_format = tool_call_parser
        .as_deref()
        .is_some_and(|parser| matches!(parser, "kimi_k3" | "kimi-k3"));

    // Set tool definitions if provided
    if let Some(tool_definitions) = tool_definitions
        && !tool_definitions.is_empty()
    {
        builder = builder.tool_definitions(tool_definitions);
    }

    // A named tool choice is an API constraint, regardless of which parsing
    // path handles the model output. Drop calls to any other tool.
    if let Some(ChatCompletionToolChoiceOption::Named(named)) = tool_choice.as_ref() {
        builder = builder.named_tool_filter(named.function.name.clone());
    }

    // When structural_tag is active, the model output is already constrained by
    // guided decoding into a model-specific format. Always use the marker-based
    // parser to extract tool calls from that format.
    if uses_tool_call_structural_tag {
        if let Some(parser) = tool_call_parser {
            builder = builder.tool_call_parser(parser);
        }
    } else if uses_native_forced_format {
        // K3's `tool_choice=required` is enforced by an XTML instruction in
        // the prompt, not by generic JSON guided decoding. Keep all choices on
        // the native marker-based parser so `<|open|>tools<|sep|>` remains the
        // expected wire format.
        if let Some(parser) = tool_call_parser {
            builder = builder.tool_call_parser(parser);
        }
    } else {
        // Configure jail based on tool_choice
        //
        // For tool_choice=required or named we mirror SGLang / vLLM: assume the
        // backend applied guided decoding and emit a bare JSON shape, so parse
        // via the JSON array parser (base_json_parser) rather than the model's
        // native-format parser. If a parser is also configured we still carry
        // it so the Immediate branch can fall back to marker-based parsing for
        // backends that do not honor guided decoding (e.g. XML-native models
        // like qwen3_coder).
        match tool_choice {
            Some(ChatCompletionToolChoiceOption::Named(named)) => {
                builder = builder.tool_choice_named(named.function.name.clone());
                if let Some(parser) = tool_call_parser {
                    builder = builder.tool_call_parser(parser);
                }
            }
            Some(ChatCompletionToolChoiceOption::Required) => {
                builder = builder.tool_choice_required();
                if let Some(parser) = tool_call_parser {
                    builder = builder.tool_call_parser(parser);
                }
            }
            Some(ChatCompletionToolChoiceOption::Auto)
            | Some(ChatCompletionToolChoiceOption::None)
            | None => {
                // Traditional marker-based jail for auto/none/unspecified
                if let Some(parser) = tool_call_parser {
                    builder = builder.tool_call_parser(parser);
                }
            }
        }
    }

    let jail = builder.build();
    jail.apply_with_finish_reason(stream)
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::stream;

    /// Helper: build a single-choice stream chunk with text content
    #[allow(deprecated)]
    fn text_chunk(text: &str) -> Annotated<CreateChatCompletionStreamResponse> {
        let choice = ChatChoiceStream {
            index: 0,
            delta: ChatCompletionStreamResponseDelta {
                role: Some(Role::Assistant),
                content: Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
                    text.to_string(),
                )),
                tool_calls: None,
                function_call: None,
                refusal: None,
                reasoning_content: None,
            },
            finish_reason: None,
            logprobs: None,
        };

        Annotated {
            data: Some(CreateChatCompletionStreamResponse {
                id: "id-42".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 0,
                model: "test-model".to_string(),
                choices: vec![choice],
                usage: None,
                service_tier: None,
                system_fingerprint: None,
            }),
            id: None,
            event: None,
            comment: None,
            error: None,
        }
    }

    /// Helper: build the post-reasoning-parser shape observed in the live
    /// stream-interval regression: K3 XTML was classified as reasoning and
    /// `content` was cleared before the jail saw the choice.
    #[allow(deprecated)]
    fn reasoning_chunk(reasoning: &str) -> Annotated<CreateChatCompletionStreamResponse> {
        let mut chunk = text_chunk("");
        let choice = &mut chunk.data.as_mut().expect("reasoning response").choices[0];
        choice.delta.content = None;
        choice.delta.reasoning_content = Some(reasoning.to_string());
        choice.delta.role.get_or_insert(Role::Assistant);
        chunk
    }

    /// Collect all emitted tool calls from the jailed stream output
    fn collect_tool_calls(
        responses: &[Annotated<CreateChatCompletionStreamResponse>],
    ) -> Vec<(String, String)> {
        let mut tool_calls = Vec::new();
        for resp in responses {
            if let Some(ref data) = resp.data {
                for choice in &data.choices {
                    if let Some(ref tcs) = choice.delta.tool_calls {
                        for tc in tcs {
                            if let Some(ref func) = tc.function {
                                let name = func.name.clone().unwrap_or_default();
                                let args = func.arguments.clone().unwrap_or_default();
                                tool_calls.push((name, args));
                            }
                        }
                    }
                }
            }
        }
        tool_calls
    }

    /// Reassemble streamed tool-call deltas by `tc.index`, returning `(name, full_arguments)`
    /// in index order.
    fn reassemble_tool_calls(
        responses: &[Annotated<CreateChatCompletionStreamResponse>],
    ) -> Vec<(String, String)> {
        let mut by_index: std::collections::BTreeMap<u32, (String, String)> =
            std::collections::BTreeMap::new();
        for resp in responses {
            if let Some(ref data) = resp.data {
                for choice in &data.choices {
                    if let Some(ref tcs) = choice.delta.tool_calls {
                        for tc in tcs {
                            let entry = by_index
                                .entry(tc.index)
                                .or_insert_with(|| (String::new(), String::new()));
                            if let Some(ref func) = tc.function {
                                if let Some(ref name) = func.name
                                    && !name.is_empty()
                                {
                                    entry.0 = name.clone();
                                }
                                if let Some(ref args) = func.arguments {
                                    entry.1.push_str(args);
                                }
                            }
                        }
                    }
                }
            }
        }
        by_index.into_values().collect()
    }

    fn named_choice(name: &str) -> dynamo_protocols::types::ChatCompletionToolChoiceOption {
        dynamo_protocols::types::ChatCompletionToolChoiceOption::Named(
            dynamo_protocols::types::ChatCompletionNamedToolChoice {
                r#type: dynamo_protocols::types::ChatCompletionToolType::Function,
                function: dynamo_protocols::types::FunctionName {
                    name: name.to_string(),
                },
            },
        )
    }

    fn kimi_k3_tool_call(name: &str) -> String {
        format!(
            "<|open|>tools<|sep|>\
             <|open|>call tool=\"{name}\" index=\"1\"<|sep|>\
             <|open|>argument key=\"city\" type=\"string\"<|sep|>Berlin\
             <|close|>argument<|sep|>\
             <|close|>call<|sep|>\
             <|close|>tools<|sep|>"
        )
    }

    async fn apply_named_kimi_k3(
        tool_name: &str,
        uses_tool_call_structural_tag: bool,
    ) -> Vec<(String, String)> {
        let payload = kimi_k3_tool_call(tool_name);
        let split = payload.len() / 2;
        let chunks = vec![text_chunk(&payload[..split]), text_chunk(&payload[split..])];
        let responses: Vec<_> = apply_tool_calling_jail(
            Some("kimi_k3".to_string()),
            Some(named_choice("get_weather")),
            None,
            uses_tool_call_structural_tag,
            stream::iter(chunks),
        )
        .collect()
        .await;
        reassemble_tool_calls(&responses)
    }

    #[tokio::test]
    async fn kimi_k3_streamed_turns_do_not_reuse_tool_ids() {
        let payload = kimi_k3_tool_call("Bash");
        let mut turn_ids = Vec::new();
        for _ in 0..2 {
            let chunks: Vec<_> = payload
                .chars()
                .map(|ch| text_chunk(&ch.to_string()))
                .collect();
            let responses: Vec<_> = apply_tool_calling_jail(
                Some("kimi_k3".to_string()),
                None,
                None,
                false,
                stream::iter(chunks),
            )
            .collect()
            .await;
            let calls = reassemble_tool_calls(&responses);
            assert_eq!(
                calls,
                vec![("Bash".to_string(), r#"{"city":"Berlin"}"#.to_string())]
            );
            let ids: Vec<_> = responses
                .iter()
                .filter_map(|response| response.data.as_ref())
                .flat_map(|response| &response.choices)
                .filter_map(|choice| choice.delta.tool_calls.as_ref())
                .flatten()
                .filter_map(|call| call.id.clone())
                .collect();
            assert_eq!(ids.len(), 1, "a streamed call emits its ID once");
            turn_ids.push(ids[0].clone());
        }
        assert_ne!(turn_ids[0], turn_ids[1]);
    }

    #[tokio::test]
    async fn named_kimi_k3_structural_tag_path_keeps_matching_tool() {
        let calls = apply_named_kimi_k3("get_weather", true).await;

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(calls[0].1, r#"{"city":"Berlin"}"#);
    }

    #[tokio::test]
    async fn named_kimi_k3_structural_tag_path_filters_wrong_tool() {
        let calls = apply_named_kimi_k3("search", true).await;

        assert!(
            calls.is_empty(),
            "a backend-emitted tool that violates named tool_choice must be dropped"
        );
    }

    #[tokio::test]
    async fn named_kimi_k3_native_path_keeps_matching_tool() {
        let calls = apply_named_kimi_k3("get_weather", false).await;

        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(calls[0].1, r#"{"city":"Berlin"}"#);
    }

    #[tokio::test]
    async fn named_kimi_k3_native_path_filters_wrong_tool() {
        let calls = apply_named_kimi_k3("search", false).await;

        assert!(
            calls.is_empty(),
            "a native K3 call that violates named tool_choice must be dropped"
        );
    }

    /// Collect all emitted text content from the jailed stream output
    fn collect_text_content(responses: &[Annotated<CreateChatCompletionStreamResponse>]) -> String {
        responses
            .iter()
            .flat_map(|r| r.data.iter())
            .flat_map(|d| d.choices.iter())
            .filter_map(|c| {
                if let Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(t)) =
                    &c.delta.content
                {
                    Some(t.as_str())
                } else {
                    None
                }
            })
            .collect()
    }

    /// Simulate the backend's final stream chunk.
    ///
    /// It has no text. It tells the jail to flush any buffered K3 data and
    /// preserve the final stop reason.
    fn terminal_chunk() -> Annotated<CreateChatCompletionStreamResponse> {
        let mut chunk = text_chunk("");
        let choice = &mut chunk.data.as_mut().expect("terminal response").choices[0];
        choice.delta.role = None;
        choice.delta.content = None;
        choice.finish_reason = Some(FinishReason::Stop);
        chunk
    }

    async fn apply_kimi_k3(
        mut chunks: Vec<Annotated<CreateChatCompletionStreamResponse>>,
    ) -> Vec<Annotated<CreateChatCompletionStreamResponse>> {
        chunks.push(terminal_chunk());
        apply_tool_calling_jail(
            Some("kimi_k3".to_string()),
            None,
            None,
            false,
            stream::iter(chunks),
        )
        .collect()
        .await
    }

    #[tokio::test]
    async fn kimi_k3_recovers_response_channel_misclassified_as_reasoning() {
        let leaked = concat!(
            "The user requested an exact integer.",
            "<|open|>response<|sep|>",
            "323",
            "<|close|>response<|sep|>",
            "<|close|>message<|sep|>",
            "<|end_of_msg|>"
        );

        let responses = apply_kimi_k3(vec![reasoning_chunk(leaked)]).await;
        let choices: Vec<_> = responses
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|response| response.choices.iter())
            .collect();

        assert_eq!(collect_text_content(&responses), "323");
        assert_eq!(
            choices
                .iter()
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect::<Vec<_>>(),
            vec!["The user requested an exact integer."]
        );
        assert!(choices.iter().all(|choice| {
            choice
                .delta
                .reasoning_content
                .as_deref()
                .is_none_or(|reasoning| !reasoning.contains("<|"))
        }));
    }

    #[tokio::test]
    async fn kimi_k3_recovers_tool_channel_misclassified_as_reasoning() {
        let leaked = concat!(
            "Use the calculator.",
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"calc\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"x\" type=\"number\"<|sep|>323",
            "<|close|>argument<|sep|>",
            "<|close|>call<|sep|>",
            "<|close|>tools<|sep|>",
            "<|close|>message<|sep|>",
            "<|end_of_msg|>"
        );

        let responses = apply_kimi_k3(vec![reasoning_chunk(leaked)]).await;
        let choices: Vec<_> = responses
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|response| response.choices.iter())
            .collect();

        assert_eq!(
            collect_tool_calls(&responses),
            vec![("calc".to_string(), r#"{"x":323}"#.to_string())]
        );
        assert_eq!(collect_text_content(&responses), "");
        assert_eq!(
            choices
                .iter()
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect::<Vec<_>>(),
            vec!["Use the calculator."]
        );
    }

    #[tokio::test]
    async fn kimi_k3_recovers_marker_from_reasoning_and_body_from_content() {
        let mut chunk = text_chunk(concat!(
            "323",
            "<|close|>response<|sep|>",
            "<|close|>message<|sep|>",
            "<|end_of_msg|>"
        ));
        chunk.data.as_mut().expect("response").choices[0]
            .delta
            .reasoning_content =
            Some("The user requested an exact integer.<|open|>response<|sep|>".to_string());

        let responses = apply_kimi_k3(vec![chunk]).await;

        assert_eq!(collect_text_content(&responses), "323");
        assert!(collect_tool_calls(&responses).is_empty());
    }

    #[tokio::test]
    async fn kimi_k3_does_not_reclassify_non_reserved_angle_pipe_reasoning() {
        let expected = "literal <|example|> value";
        let responses = apply_kimi_k3(vec![reasoning_chunk(expected)]).await;

        assert_eq!(collect_text_content(&responses), "");
        assert_eq!(
            responses
                .iter()
                .flat_map(|response| response.data.iter())
                .flat_map(|response| response.choices.iter())
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect::<String>(),
            expected
        );
    }

    #[tokio::test]
    async fn non_k3_jail_does_not_reclassify_k3_reasoning_handoff() {
        let expected = "reasoning<|open|>response<|sep|>323<|close|>response<|sep|>";
        let responses: Vec<_> = apply_tool_calling_jail(
            Some("hermes".to_string()),
            None,
            None,
            false,
            stream::iter(vec![reasoning_chunk(expected), terminal_chunk()]),
        )
        .collect()
        .await;

        assert_eq!(collect_text_content(&responses), "");
        assert_eq!(
            responses
                .iter()
                .flat_map(|response| response.data.iter())
                .flat_map(|response| response.choices.iter())
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect::<String>(),
            expected
        );
    }

    #[tokio::test]
    async fn kimi_k3_live_coalesced_reasoning_and_response_are_separate_events() {
        let coalesced = concat!(
            "<|open|>response<|sep|>",
            "42",
            "<|close|>response<|sep|>",
            "<|close|>message<|sep|>",
            "<|end_of_msg|>"
        );
        let mut chunk = text_chunk(coalesced);
        chunk.data.as_mut().expect("response").choices[0]
            .delta
            .reasoning_content = Some("Final exactly 42.".to_string());

        let responses = apply_kimi_k3(vec![chunk]).await;
        let choices: Vec<_> = responses
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|response| response.choices.iter())
            .collect();

        assert_eq!(collect_text_content(&responses), "42");
        assert!(collect_tool_calls(&responses).is_empty());
        assert_eq!(
            choices
                .iter()
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect::<Vec<_>>(),
            vec!["Final exactly 42."]
        );
        assert!(choices.iter().all(|choice| {
            choice.delta.reasoning_content.is_none()
                || choice.delta.content.is_none()
                    && choice.delta.tool_calls.as_ref().is_none_or(Vec::is_empty)
        }));
    }

    #[tokio::test]
    async fn kimi_k3_live_coalesced_reasoning_and_parallel_calls_are_separate_events() {
        let coalesced = concat!(
            "<|open|>tools<|sep|>",
            "<|open|>call tool=\"fetch_url\" index=\"1\"<|sep|>",
            "<|open|>argument key=\"url\" type=\"string\"<|sep|>https://a.example/x",
            "<|close|>argument<|sep|><|close|>call<|sep|>",
            "<|open|>call tool=\"fetch_url\" index=\"2\"<|sep|>",
            "<|open|>argument key=\"url\" type=\"string\"<|sep|>https://b.example/y",
            "<|close|>argument<|sep|><|close|>call<|sep|>",
            "<|close|>tools<|sep|>",
            "<|close|>message<|sep|><|end_of_msg|>"
        );
        let mut chunk = text_chunk(coalesced);
        chunk.data.as_mut().expect("response").choices[0]
            .delta
            .reasoning_content = Some("Fetch both URLs.".to_string());

        let responses = apply_kimi_k3(vec![chunk]).await;
        let choices: Vec<_> = responses
            .iter()
            .flat_map(|response| response.data.iter())
            .flat_map(|response| response.choices.iter())
            .collect();

        assert_eq!(
            collect_tool_calls(&responses),
            vec![
                (
                    "fetch_url".to_string(),
                    r#"{"url":"https://a.example/x"}"#.to_string()
                ),
                (
                    "fetch_url".to_string(),
                    r#"{"url":"https://b.example/y"}"#.to_string()
                )
            ]
        );
        assert_eq!(collect_text_content(&responses), "");
        assert_eq!(
            choices
                .iter()
                .filter_map(|choice| choice.delta.reasoning_content.as_deref())
                .collect::<Vec<_>>(),
            vec!["Fetch both URLs."]
        );
        assert!(choices.iter().all(|choice| {
            choice.delta.reasoning_content.is_none()
                || choice.delta.tool_calls.as_ref().is_none_or(Vec::is_empty)
        }));
    }

    #[tokio::test]
    async fn kimi_k3_response_jail_is_independent_of_backend_chunk_boundaries() {
        let completion = concat!(
            "<|open|>response<|sep|>",
            "42",
            "<|close|>response<|sep|>",
            "<|close|>message<|sep|>",
            "<|end_of_msg|>"
        );

        for (split, _) in completion
            .char_indices()
            .skip(1)
            .chain(std::iter::once((completion.len(), '\0')))
        {
            let responses = apply_kimi_k3(vec![
                text_chunk(&completion[..split]),
                text_chunk(&completion[split..]),
            ])
            .await;
            assert_eq!(
                collect_text_content(&responses),
                "42",
                "split at byte {split} leaked XTML"
            );
            assert!(collect_tool_calls(&responses).is_empty());
        }
    }

    #[tokio::test]
    async fn kimi_k3_spaced_tool_jail_is_independent_of_backend_chunk_boundaries() {
        let completion = concat!(
            "<|open|> tools <|sep|>",
            "<|open|> call tool=\"calc\" index=\"1\" <|sep|>",
            "<|open|> argument key=\"x\" type=\"number\" <|sep|>5",
            "<|close|> argument <|sep|><|close|> call <|sep|>",
            "<|close|> tools <|sep|>",
            "<|close|> message <|sep|><|end_of_msg|>"
        );

        for (split, _) in completion
            .char_indices()
            .skip(1)
            .chain(std::iter::once((completion.len(), '\0')))
        {
            let responses = apply_kimi_k3(vec![
                text_chunk(&completion[..split]),
                text_chunk(&completion[split..]),
            ])
            .await;
            assert_eq!(
                collect_text_content(&responses),
                "",
                "split at byte {split}"
            );
            assert_eq!(
                reassemble_tool_calls(&responses),
                vec![("calc".to_string(), r#"{"x":5}"#.to_string())],
                "split at byte {split}"
            );
        }
    }

    #[tokio::test]
    async fn kimi_k3_preserves_non_reserved_angle_pipe_literal() {
        let expected = "literal <|example|> value";
        let responses = apply_kimi_k3(vec![text_chunk(expected)]).await;

        assert_eq!(collect_text_content(&responses), expected);
        assert!(collect_tool_calls(&responses).is_empty());
    }

    #[tokio::test]
    async fn kimi_k3_abrupt_eof_preserves_incomplete_boundary_prefix() {
        let expected = "answer<|clo";
        let responses: Vec<_> = apply_tool_calling_jail(
            Some("kimi_k3".to_string()),
            None,
            None,
            false,
            stream::iter(vec![text_chunk(expected)]),
        )
        .collect()
        .await;

        assert_eq!(collect_text_content(&responses), expected);
        assert!(collect_tool_calls(&responses).is_empty());
    }

    #[tokio::test]
    async fn kimi_k3_jail_strips_orphan_exact_think_close_split_across_chunks() {
        let responses = apply_kimi_k3(vec![
            text_chunk("<|close|>think"),
            text_chunk("<|sep|>"),
            text_chunk("answer"),
        ])
        .await;

        assert_eq!(collect_text_content(&responses), "answer");
        assert!(collect_tool_calls(&responses).is_empty());
    }

    #[tokio::test]
    async fn kimi_k3_streams_arguments_incrementally_before_tools_close() {
        let large_body = "line one \"quoted\"\\n".repeat(40);
        let prefix_chunks = vec![
            text_chunk("<|open|>tools<|sep|>"),
            text_chunk("<|open|>call tool=\"write_file\" index=\"1\"<|sep|>"),
            text_chunk("<|open|>argument key=\"path\" type=\"string\"<|sep|>src/main.rs"),
            text_chunk("<|close|>argument<|sep|>"),
            text_chunk("<|open|>argument key=\"content\" type=\"string\"<|sep|>"),
            text_chunk(&large_body[..200]),
            text_chunk(&large_body[200..400]),
        ];
        let suffix_chunks = vec![
            text_chunk(&large_body[400..]),
            text_chunk("<|close|>argument<|sep|>"),
            text_chunk("<|open|>argument key=\"meta\" type=\"object\"<|sep|>"),
            text_chunk("{ \"mode\" : 644, \"tags\" : [\"a\", \"b\"], \"nested\" : "),
            text_chunk("{ \"ok\" : true, \"note\" : \"keep spaces\" } }"),
            text_chunk("<|close|>argument<|sep|>"),
            text_chunk("<|open|>argument key=\"count\" type=\"number\"<|sep|>42"),
            text_chunk("<|close|>argument<|sep|><|close|>call<|sep|>"),
            text_chunk("<|open|>call tool=\"raw_tool\" index=\"2\"<|sep|>"),
            text_chunk(
                "<|open|>json<|sep|>{\"raw\": \"payload with enough bytes to stream early\"}",
            ),
            text_chunk("<|close|>json<|sep|><|close|>call<|sep|>"),
            text_chunk("<|open|>call tool=\"ping\" index=\"3\"<|sep|><|close|>call<|sep|>"),
            text_chunk("<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>"),
            terminal_chunk(),
        ];

        // Prove deltas are emitted while still inside `<|open|>tools<|sep|>` (before close arrives).
        let (tx, rx) = futures::channel::mpsc::unbounded();
        let mut output = Box::pin(apply_tool_calling_jail(
            Some("kimi_k3".to_string()),
            None,
            None,
            false,
            rx,
        ));

        for chunk in prefix_chunks {
            tx.unbounded_send(chunk).unwrap();
        }
        let mut emitted_before_close = Vec::new();
        while let Ok(Some(resp)) =
            tokio::time::timeout(std::time::Duration::from_millis(50), output.next()).await
        {
            emitted_before_close.push(resp);
        }
        let partial_calls = reassemble_tool_calls(&emitted_before_close);
        assert_eq!(
            partial_calls.len(),
            1,
            "expected incremental deltas before <|close|>tools<|sep|>, got {emitted_before_close:?}"
        );
        assert_eq!(partial_calls[0].0, "write_file");
        assert!(
            partial_calls[0]
                .1
                .starts_with(r#"{"path":"src/main.rs","content":""#),
            "unexpected partial arguments: {}",
            partial_calls[0].1
        );
        assert!(
            partial_calls[0].1.len() > 200,
            "expected streamed content bytes before close, got len {}",
            partial_calls[0].1.len()
        );

        // Now send the remainder of the stream and verify exact reassembled JSON and single ID per call.
        for chunk in suffix_chunks {
            tx.unbounded_send(chunk).unwrap();
        }
        drop(tx);

        let mut all_responses = emitted_before_close;
        while let Some(resp) = output.next().await {
            all_responses.push(resp);
        }

        let expected_first_args = format!(
            r#"{{"path":"src/main.rs","content":{},"meta":{{"mode":644,"tags":["a","b"],"nested":{{"ok":true,"note":"keep spaces"}}}},"count":42}}"#,
            serde_json::to_string(&large_body).unwrap()
        );
        let reassembled = reassemble_tool_calls(&all_responses);
        assert_eq!(
            reassembled,
            vec![
                ("write_file".to_string(), expected_first_args),
                (
                    "raw_tool".to_string(),
                    r#"{"raw": "payload with enough bytes to stream early"}"#.to_string()
                ),
                ("ping".to_string(), "{}".to_string()),
            ]
        );

        let mut ids_per_index: std::collections::BTreeMap<u32, usize> =
            std::collections::BTreeMap::new();
        for resp in &all_responses {
            if let Some(ref data) = resp.data {
                for choice in &data.choices {
                    if let Some(ref tcs) = choice.delta.tool_calls {
                        for tc in tcs {
                            if tc.id.is_some() {
                                *ids_per_index.entry(tc.index).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            ids_per_index.into_iter().collect::<Vec<_>>(),
            vec![(0, 1), (1, 1), (2, 1)]
        );
        assert_eq!(collect_text_content(&all_responses), "");
        let finish_reasons: Vec<_> = all_responses
            .iter()
            .filter_map(|r| r.data.as_ref())
            .flat_map(|d| &d.choices)
            .filter_map(|c| c.finish_reason)
            .collect();
        assert_eq!(finish_reasons, vec![FinishReason::ToolCalls]);
    }

    struct KimiIncompleteWarnings(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for KimiIncompleteWarnings {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            struct Fields(String);
            impl tracing::field::Visit for Fields {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    self.0.push_str(field.name());
                    self.0.push('=');
                    self.0.push_str(&format!("{value:?} "));
                }
            }
            let mut fields = Fields(String::new());
            event.record(&mut fields);
            if fields.0.contains("kimi_k3_incomplete_tools") {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }

    #[tokio::test]
    async fn kimi_k3_streaming_emits_zero_incomplete_tools_warnings() {
        use tracing_subscriber::layer::SubscriberExt;
        let warnings = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let subscriber =
            tracing_subscriber::registry().with(KimiIncompleteWarnings(warnings.clone()));
        let _guard = tracing::subscriber::set_default(subscriber);

        let payload = kimi_k3_tool_call("Bash");
        let chunks: Vec<_> = payload
            .chars()
            .map(|ch| text_chunk(&ch.to_string()))
            .collect();
        let responses = apply_kimi_k3(chunks).await;
        assert_eq!(
            reassemble_tool_calls(&responses),
            vec![("Bash".to_string(), r#"{"city":"Berlin"}"#.to_string())]
        );
        assert_eq!(
            warnings.load(std::sync::atomic::Ordering::SeqCst),
            0,
            "Kimi K3 streaming should not invoke buffered parser or log kimi_k3_incomplete_tools before close"
        );
    }

    #[tokio::test]
    async fn kimi_k3_bare_call_followed_by_second_bare_call_does_not_duplicate() {
        let responses = apply_kimi_k3(vec![
            text_chunk(
                "<|open|>call tool=\"a\" index=\"1\"<|sep|>\
                 <|open|>argument key=\"x\" type=\"string\"<|sep|>hello",
            ),
            text_chunk(
                "world<|close|>argument<|sep|><|close|>call<|sep|>\
                 <|open|>call tool=\"b\" index=\"2\"<|sep|>\
                 <|open|>argument key=\"y\" type=\"string\"<|sep|>ok\
                 <|close|>argument<|sep|><|close|>call<|sep|>",
            ),
        ])
        .await;

        assert_eq!(
            reassemble_tool_calls(&responses),
            vec![
                ("a".to_string(), r#"{"x":"helloworld"}"#.to_string()),
                ("b".to_string(), r#"{"y":"ok"}"#.to_string()),
            ]
        );
        let mut ids_per_index: std::collections::BTreeMap<u32, usize> =
            std::collections::BTreeMap::new();
        for resp in &responses {
            if let Some(ref data) = resp.data {
                for choice in &data.choices {
                    if let Some(ref tcs) = choice.delta.tool_calls {
                        for tc in tcs {
                            if tc.id.is_some() {
                                *ids_per_index.entry(tc.index).or_insert(0) += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(
            ids_per_index.into_iter().collect::<Vec<_>>(),
            vec![(0, 1), (1, 1)]
        );
    }

    #[tokio::test]
    async fn kimi_k3_split_response_restart_and_unclosed_arg_never_leak_xtml() {
        // Case A: `<|close|>response<|sep|>` straddling the holdback boundary.
        let restart_chunks = vec![
            text_chunk(
                "<|open|>tools<|sep|><|open|>call tool=\"a\" index=\"1\"<|sep|>\
                 <|open|>argument key=\"s\" type=\"string\"<|sep|>hello<|close|>response<|sep|><|open|>tools<|sep|>",
            ),
            text_chunk(
                "<|open|>call tool=\"b\" index=\"1\"<|sep|>\
                 <|open|>argument key=\"s\" type=\"string\"<|sep|>recovered\
                 <|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>",
            ),
        ];
        let responses = apply_kimi_k3(restart_chunks).await;
        for (_, args) in collect_tool_calls(&responses) {
            assert!(
                !args.contains("<|close|>") && !args.contains("<|open|>"),
                "XTML marker leaked into streamed args: {args}"
            );
        }

        // Case B: unclosed argument before `<|close|>call<|sep|><|close|>tools<|sep|>`.
        let truncated_arg_chunks = vec![
            text_chunk(
                "<|open|>tools<|sep|><|open|>call tool=\"a\" index=\"1\"<|sep|>\
                 <|open|>argument key=\"s\" type=\"string\"<|sep|>partial_payload",
            ),
            text_chunk("<|close|>call<|sep|><|close|>tools<|sep|>"),
        ];
        let responses = apply_kimi_k3(truncated_arg_chunks).await;
        for (_, args) in collect_tool_calls(&responses) {
            assert!(
                !args.contains("<|close|>") && !args.contains("<|open|>"),
                "unclosed arg leaked outer XTML close marker: {args}"
            );
        }

        // Case C: unclosed raw `<|open|>json` before `<|close|>call<|sep|><|close|>tools<|sep|>`.
        let truncated_json_chunks = vec![
            text_chunk(
                "<|open|>tools<|sep|><|open|>call tool=\"a\" index=\"1\"<|sep|>\
                 <|open|>json<|sep|>{\"k\":\"partial",
            ),
            text_chunk("<|close|>call<|sep|><|close|>tools<|sep|>"),
        ];
        let responses = apply_kimi_k3(truncated_json_chunks).await;
        for (_, args) in collect_tool_calls(&responses) {
            assert!(
                !args.contains("<|close|>") && !args.contains("<|open|>"),
                "unclosed json arg leaked outer XTML close marker: {args}"
            );
        }
    }

    #[tokio::test]
    async fn kimi_k3_coalesces_same_index_deltas_per_chunk() {
        let responses = apply_kimi_k3(vec![
            text_chunk(
                "<|open|>tools<|sep|><|open|>call tool=\"multi\" index=\"1\"<|sep|>\
                 <|open|>argument key=\"a\" type=\"string\"<|sep|>v1",
            ),
            text_chunk(
                "<|close|>argument<|sep|>\
                 <|open|>argument key=\"b\" type=\"number\"<|sep|>7<|close|>argument<|sep|>\
                 <|open|>argument key=\"c\" type=\"string\"<|sep|>v3<|close|>argument<|sep|>\
                 <|close|>call<|sep|>",
            ),
            text_chunk("<|close|>tools<|sep|>"),
        ])
        .await;

        for resp in &responses {
            if let Some(ref data) = resp.data {
                for choice in &data.choices {
                    if let Some(ref tcs) = choice.delta.tool_calls {
                        let mut seen = std::collections::HashSet::new();
                        for tc in tcs {
                            assert!(
                                seen.insert(tc.index),
                                "duplicate tool_index {} in single SSE chunk: {tcs:?}",
                                tc.index
                            );
                        }
                    }
                }
            }
        }
        assert_eq!(
            reassemble_tool_calls(&responses),
            vec![(
                "multi".to_string(),
                r#"{"a":"v1","b":7,"c":"v3"}"#.to_string()
            )]
        );
    }

    #[tokio::test]
    async fn kimi_k3_emits_tool_name_opener_immediately_on_call_header() {
        // Verify that `<|open|>call tool="..." index="1"<|sep|>` emits the tool-call
        // opener (`{id, type: "function", function: {name, arguments: ""}}`) immediately
        // before any `<|open|>argument`, `<|open|>json`, or `<|close|>call` arrives, and
        // reconciles cleanly for zero-arg, scalar, structured, raw-json, and string calls.
        let cases: &[(&str, &str, Vec<&str>, &str)] = &[
            ("zero_arg", "ping", vec!["<|close|>call<|sep|>"], "{}"),
            (
                "scalar_first_arg",
                "set_limit",
                vec![
                    "<|open|>argument key=\"limit\" type=\"number\"<|sep|>42",
                    "<|close|>argument<|sep|><|close|>call<|sep|>",
                ],
                r#"{"limit":42}"#,
            ),
            (
                "structured_first_arg",
                "patch_cfg",
                vec![
                    "<|open|>argument key=\"cfg\" type=\"object\"<|sep|>{ \"a\" : 1 }",
                    "<|close|>argument<|sep|><|close|>call<|sep|>",
                ],
                r#"{"cfg":{"a":1}}"#,
            ),
            (
                "raw_json_arg",
                "raw_call",
                vec![
                    "<|open|>json<|sep|>{\"k\":\"v\"}",
                    "<|close|>json<|sep|><|close|>call<|sep|>",
                ],
                r#"{"k":"v"}"#,
            ),
            (
                "string_first_arg",
                "read_file",
                vec![
                    "<|open|>argument key=\"path\" type=\"string\"<|sep|>src/lib.rs",
                    "<|close|>argument<|sep|><|close|>call<|sep|>",
                ],
                r#"{"path":"src/lib.rs"}"#,
            ),
        ];

        for (label, tool_name, tail_chunks, expected_args) in cases {
            let (tx, rx) = futures::channel::mpsc::unbounded();
            let mut output = Box::pin(apply_tool_calling_jail(
                Some("kimi_k3".to_string()),
                None,
                None,
                false,
                rx,
            ));

            tx.unbounded_send(text_chunk("<|open|>tools<|sep|>"))
                .unwrap();
            tx.unbounded_send(text_chunk(&format!(
                "<|open|>call tool=\"{tool_name}\" index=\"1\"<|sep|>"
            )))
            .unwrap();

            let mut early = Vec::new();
            while let Ok(Some(resp)) =
                tokio::time::timeout(std::time::Duration::from_millis(50), output.next()).await
            {
                early.push(resp);
            }
            let early_calls = reassemble_tool_calls(&early);
            assert_eq!(
                early_calls,
                vec![((*tool_name).to_string(), String::new())],
                "{label}: expected immediate empty-args opener after <|open|>call ...<|sep|>, got {early:?}"
            );

            for chunk in tail_chunks {
                tx.unbounded_send(text_chunk(chunk)).unwrap();
            }
            tx.unbounded_send(text_chunk(
                "<|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>",
            ))
            .unwrap();
            tx.unbounded_send(terminal_chunk()).unwrap();
            drop(tx);

            let mut all = early;
            while let Some(resp) = output.next().await {
                all.push(resp);
            }

            assert_eq!(
                reassemble_tool_calls(&all),
                vec![((*tool_name).to_string(), (*expected_args).to_string())],
                "{label}: reassembled tool call mismatch"
            );

            let id_count: usize = all
                .iter()
                .filter_map(|r| r.data.as_ref())
                .flat_map(|d| &d.choices)
                .filter_map(|c| c.delta.tool_calls.as_ref())
                .flatten()
                .filter(|tc| tc.id.is_some())
                .count();
            assert_eq!(id_count, 1, "{label}: expected exactly one call id");
            assert_eq!(collect_text_content(&all), "", "{label}: leaked text");
        }
    }

    /// Helper: build a single-choice stream chunk with text content and logprobs
    #[allow(deprecated)]
    fn text_chunk_with_logprobs(text: &str) -> Annotated<CreateChatCompletionStreamResponse> {
        let logprobs = ChatChoiceLogprobs {
            content: Some(
                text.chars()
                    .enumerate()
                    .map(
                        |(i, c)| dynamo_protocols::types::ChatCompletionTokenLogprob {
                            token: c.to_string(),
                            logprob: -(i as f32 + 1.0) * 0.1,
                            token_id: None,
                            bytes: Some(c.to_string().into_bytes()),
                            top_logprobs: vec![],
                        },
                    )
                    .collect(),
            ),
            refusal: None,
        };

        let choice = ChatChoiceStream {
            index: 0,
            delta: ChatCompletionStreamResponseDelta {
                role: Some(Role::Assistant),
                content: Some(dynamo_protocols::types::ChatCompletionMessageContent::Text(
                    text.to_string(),
                )),
                tool_calls: None,
                function_call: None,
                refusal: None,
                reasoning_content: None,
            },
            finish_reason: None,
            logprobs: Some(logprobs),
        };

        Annotated {
            data: Some(CreateChatCompletionStreamResponse {
                id: "id-42".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 0,
                model: "test-model".to_string(),
                choices: vec![choice],
                usage: None,
                service_tier: None,
                system_fingerprint: None,
            }),
            id: None,
            event: None,
            comment: None,
            error: None,
        }
    }

    /// Collect all logprobs from jailed stream output choices
    fn collect_logprobs(
        responses: &[Annotated<CreateChatCompletionStreamResponse>],
    ) -> Vec<Option<ChatChoiceLogprobs>> {
        responses
            .iter()
            .flat_map(|r| r.data.iter())
            .flat_map(|d| d.choices.iter())
            .map(|c| c.logprobs.clone())
            .collect()
    }

    #[tokio::test]
    async fn test_tool_call_preserves_logprobs_single_chunk() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let chunks = vec![text_chunk_with_logprobs(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}\n</tool_call>",
        )];

        let input_stream = Box::pin(stream::iter(chunks));
        let output_stream = jail.apply_with_finish_reason(input_stream);

        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);
        assert_eq!(
            tool_calls.len(),
            1,
            "Expected 1 tool call, got {:?}",
            tool_calls
        );
        assert_eq!(tool_calls[0].0, "get_weather");

        // Logprobs must be preserved even though the entire output is a tool call
        let all_logprobs = collect_logprobs(&responses);
        let has_some_logprobs = all_logprobs.iter().any(|lp| lp.is_some());
        assert!(
            has_some_logprobs,
            "Logprobs should be preserved for tool call responses, got all None: {:?}",
            all_logprobs
        );
    }

    #[tokio::test]
    async fn test_tool_call_preserves_logprobs_multiple_chunks() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let chunks = vec![
            text_chunk_with_logprobs("<tool_call>\n{\"name\": \"get_weather\", \"arguments\""),
            text_chunk_with_logprobs(": {\"location\": \"SF\"}}\n</tool_call>"),
        ];

        let input_stream = Box::pin(stream::iter(chunks));
        let output_stream = jail.apply_with_finish_reason(input_stream);

        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);
        assert!(!tool_calls.is_empty(), "Expected tool calls, got none");

        let all_logprobs = collect_logprobs(&responses);
        let has_some_logprobs = all_logprobs.iter().any(|lp| lp.is_some());
        assert!(
            has_some_logprobs,
            "Logprobs should be preserved for tool call responses across chunks, got all None",
        );
    }

    #[tokio::test]
    async fn test_tool_call_with_text_preserves_logprobs() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let chunks = vec![text_chunk_with_logprobs(
            "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}\n</tool_call>",
        )];

        let input_stream = Box::pin(stream::iter(chunks));
        let output_stream = jail.apply_with_finish_reason(input_stream);

        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);
        assert_eq!(tool_calls.len(), 1);

        let all_logprobs = collect_logprobs(&responses);
        let has_some_logprobs = all_logprobs.iter().any(|lp| lp.is_some());
        assert!(
            has_some_logprobs,
            "Logprobs should be preserved for mixed text+tool_call responses",
        );

        // Verify the logprobs content is non-empty
        let logprob_entries: Vec<_> = all_logprobs
            .iter()
            .filter_map(|lp| lp.as_ref())
            .filter_map(|lp| lp.content.as_ref())
            .collect();
        assert!(
            logprob_entries.iter().any(|entries| !entries.is_empty()),
            "Logprobs content should have entries",
        );
    }

    #[tokio::test]
    async fn test_multi_tool_call_single_chunk() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let chunks = vec![text_chunk(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"timezone\": \"PST\"}}\n</tool_call>",
        )];

        let input_stream = Box::pin(stream::iter(chunks));
        let output_stream = jail.apply_with_finish_reason(input_stream);

        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);

        assert!(
            tool_calls.len() >= 2,
            "Expected at least 2 tool calls, got {}: {:?}",
            tool_calls.len(),
            tool_calls
        );

        let names: Vec<&str> = tool_calls.iter().map(|(n, _)| n.as_str()).collect();
        assert!(
            names.contains(&"get_weather"),
            "Missing get_weather tool call. Got: {:?}",
            names
        );
        assert!(
            names.contains(&"get_time"),
            "Missing get_time tool call. Got: {:?}",
            names
        );
    }

    #[tokio::test]
    async fn test_multi_tool_call_multiple_chunks() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let chunks = vec![
            text_chunk("<tool_call>\n{\"name\": \"get_weather\", \"arguments\""),
            text_chunk(
                ": {\"location\": \"SF\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_time\"",
            ),
            text_chunk(", \"arguments\": {\"timezone\": \"PST\"}}\n</tool_call>"),
        ];

        let input_stream = Box::pin(stream::iter(chunks));
        let output_stream = jail.apply_with_finish_reason(input_stream);

        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);

        assert!(
            tool_calls.len() >= 2,
            "Expected at least 2 tool calls, got {}: {:?}",
            tool_calls.len(),
            tool_calls
        );

        let names: Vec<&str> = tool_calls.iter().map(|(n, _)| n.as_str()).collect();
        assert!(
            names.contains(&"get_weather"),
            "Missing get_weather tool call. Got: {:?}",
            names
        );
        assert!(
            names.contains(&"get_time"),
            "Missing get_time tool call. Got: {:?}",
            names
        );
    }

    /// Counts the GLM-4.7 parser's "dropping truncated tool_call" warnings on this thread.
    struct TruncationWarnings(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for TruncationWarnings {
        fn on_event(
            &self,
            event: &tracing::Event<'_>,
            _: tracing_subscriber::layer::Context<'_, S>,
        ) {
            struct Message(String);
            impl tracing::field::Visit for Message {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if field.name() == "message" {
                        self.0 = format!("{value:?}");
                    }
                }
            }
            let mut message = Message(String::new());
            event.record(&mut message);
            if message.0.contains("dropping truncated tool_call") {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }

    async fn run_glm47_counting_truncation_warnings(
        chunks: &[&str],
    ) -> (Vec<(String, String)>, usize) {
        use tracing_subscriber::layer::SubscriberExt;
        let warnings = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let subscriber = tracing_subscriber::registry().with(TruncationWarnings(warnings.clone()));
        let _guard = tracing::subscriber::set_default(subscriber);
        let jail = JailedStream::builder().tool_call_parser("glm47").build();
        let input = chunks.iter().map(|c| text_chunk(c)).collect::<Vec<_>>();
        let responses: Vec<_> = jail
            .apply_with_finish_reason(Box::pin(stream::iter(input)))
            .collect()
            .await;
        (
            collect_tool_calls(&responses),
            warnings.load(std::sync::atomic::Ordering::SeqCst),
        )
    }

    #[tokio::test(flavor = "current_thread")]
    async fn glm47_closer_and_next_opener_in_one_chunk_is_not_a_truncation() {
        // Speculative decoding can deliver `</tool_call><tool_call>` in one chunk. The
        // first call is complete there and the second is still being generated.
        let (calls, warnings) = run_glm47_counting_truncation_warnings(&[
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>",
            "</tool_call><tool_call>get_time",
            "<arg_key>tz</arg_key><arg_value>UTC</arg_value>",
            "</tool_call>",
        ])
        .await;
        let names: Vec<_> = calls.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["get_weather", "get_time"]);
        assert_eq!(warnings, 0, "no call was truncated");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn glm47_stream_ending_inside_a_call_still_reports_the_truncation() {
        let (calls, warnings) = run_glm47_counting_truncation_warnings(&[
            "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>",
            "</tool_call><tool_call>get_time<arg_key>tz",
        ])
        .await;
        let names: Vec<_> = calls.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(names, ["get_weather"]);
        assert_eq!(
            warnings, 1,
            "the unterminated call is dropped once, at the end of the stream"
        );
    }

    #[tokio::test]
    async fn test_trailing_text_not_re_jailed() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();

        let chunks = vec![text_chunk(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}\n</tool_call>\nDone!",
        )];

        let input_stream = Box::pin(stream::iter(chunks));
        let output_stream = jail.apply_with_finish_reason(input_stream);

        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);

        assert_eq!(
            tool_calls.len(),
            1,
            "Expected exactly 1 tool call, got {}: {:?}",
            tool_calls.len(),
            tool_calls
        );
        assert_eq!(tool_calls[0].0, "get_weather");

        let all_text = collect_text_content(&responses);
        assert!(
            all_text.contains("Done!"),
            "Trailing text 'Done!' should appear in output. Got text: {:?}",
            all_text
        );
    }

    // --- #11045: synthesize tool_calls finish_reason when the stream lacks one ---
    // (ported from dynamo; adapted to the shared `Create` type — no `llm_metrics`)

    fn usage_only_chunk() -> Annotated<CreateChatCompletionStreamResponse> {
        Annotated {
            data: Some(CreateChatCompletionStreamResponse {
                id: "id-42".to_string(),
                object: "chat.completion.chunk".to_string(),
                created: 0,
                model: "test-model".to_string(),
                choices: vec![],
                usage: Some(dynamo_protocols::types::CompletionUsage {
                    prompt_tokens: 10,
                    completion_tokens: 5,
                    total_tokens: 15,
                    prompt_tokens_details: None,
                    completion_tokens_details: None,
                }),
                service_tier: None,
                system_fingerprint: None,
            }),
            id: None,
            event: None,
            comment: None,
            error: None,
        }
    }

    /// Build one data chunk whose choices have already emitted tool-call deltas.
    fn tool_call_choices_chunk(indices: &[u32]) -> Annotated<CreateChatCompletionStreamResponse> {
        let mut chunk = text_chunk("");
        let data = chunk.data.as_mut().expect("tool-call response data");
        #[allow(deprecated)]
        {
            data.choices = indices
                .iter()
                .map(|index| ChatChoiceStream {
                    index: *index,
                    delta: ChatCompletionStreamResponseDelta {
                        role: Some(Role::Assistant),
                        content: None,
                        tool_calls: Some(vec![ChatCompletionMessageToolCallChunk {
                            index: 0,
                            id: Some(format!("call-{index}")),
                            r#type: Some(FunctionType::Function),
                            function: Some(FunctionCallStream {
                                name: Some(format!("tool_{index}")),
                                arguments: Some("{}".to_string()),
                            }),
                        }]),
                        function_call: None,
                        refusal: None,
                        reasoning_content: None,
                    },
                    finish_reason: None,
                    logprobs: None,
                })
                .collect();
        }
        chunk
    }

    fn heartbeat() -> Annotated<CreateChatCompletionStreamResponse> {
        Annotated {
            data: None,
            id: None,
            event: None,
            comment: Some(vec!["heartbeat".to_string()]),
            error: None,
        }
    }

    fn final_finish_reason(
        responses: &[Annotated<CreateChatCompletionStreamResponse>],
    ) -> Option<FinishReason> {
        responses
            .iter()
            .filter_map(|r| r.data.as_ref())
            .flat_map(|d| d.choices.iter())
            .filter_map(|c| c.finish_reason)
            .next_back()
    }

    #[tokio::test]
    async fn jail_synthesizes_tool_calls_finish_reason_when_stream_lacks_one() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();
        let chunks = vec![text_chunk(
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}\n</tool_call>",
        )];
        let output_stream = jail.apply_with_finish_reason(Box::pin(stream::iter(chunks)));
        let responses: Vec<_> = output_stream.collect().await;
        let tool_calls = collect_tool_calls(&responses);
        assert!(
            !tool_calls.is_empty(),
            "expected the hermes tool call to be parsed: {tool_calls:?}"
        );
        assert_eq!(tool_calls[0].0, "get_weather");
        assert_eq!(
            final_finish_reason(&responses),
            Some(FinishReason::ToolCalls),
            "backstop must synthesize ToolCalls when the stream ended without a finish_reason"
        );
    }

    #[tokio::test]
    async fn jail_does_not_synthesize_finish_reason_for_text_only_stream() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();
        let chunks = vec![text_chunk("hello world"), text_chunk("")];
        let output_stream = jail.apply_with_finish_reason(Box::pin(stream::iter(chunks)));
        let responses: Vec<_> = output_stream.collect().await;
        assert!(
            collect_tool_calls(&responses).is_empty(),
            "no tool calls expected"
        );
        assert_eq!(
            final_finish_reason(&responses),
            None,
            "text-only stream with no upstream finish_reason must not get a synthetic one"
        );
    }

    #[tokio::test]
    async fn jail_synthesizes_tool_calls_before_usage_only_chunk() {
        let jail = JailedStream::builder().tool_call_parser("hermes").build();
        let chunks = vec![
            heartbeat(),
            text_chunk(
                "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"SF\"}}\n</tool_call>",
            ),
            usage_only_chunk(),
        ];
        let output_stream = jail.apply_with_finish_reason(Box::pin(stream::iter(chunks)));
        let responses: Vec<_> = output_stream.collect().await;
        assert_eq!(
            responses
                .first()
                .and_then(|response| response.comment.clone()),
            Some(vec!["heartbeat".to_string()]),
            "leading non-data annotations must pass through unchanged"
        );
        assert!(
            !collect_tool_calls(&responses).is_empty(),
            "expected the hermes tool call"
        );
        assert_eq!(
            final_finish_reason(&responses),
            Some(FinishReason::ToolCalls)
        );
        // The ToolCalls terminal chunk must precede the usage-only chunk.
        let finish_pos = responses.iter().position(|r| {
            r.data.as_ref().is_some_and(|d| {
                d.choices
                    .iter()
                    .any(|c| c.finish_reason == Some(FinishReason::ToolCalls))
            })
        });
        let usage_pos = responses.iter().position(|r| {
            r.data
                .as_ref()
                .is_some_and(|d| d.usage.is_some() && d.choices.is_empty())
        });
        let finish_pos = finish_pos.expect("no ToolCalls chunk emitted");
        let usage_pos = usage_pos.expect("no usage-only chunk in output");
        assert!(
            finish_pos < usage_pos,
            "ToolCalls chunk at {finish_pos} must precede the usage chunk at {usage_pos}"
        );
        let finish_data = responses[finish_pos].data.as_ref().unwrap();
        assert!(
            finish_data.usage.is_none(),
            "synthesized ToolCalls chunk must not repeat usage data"
        );
    }

    #[tokio::test]
    async fn jail_synthesizes_late_tool_choices_in_index_order() {
        let chunks = vec![
            usage_only_chunk(),
            tool_call_choices_chunk(&[2, 0, 1]),
            usage_only_chunk(),
        ];
        let responses: Vec<_> =
            JailedStream::fix_finish_reason(stream::iter(chunks), JailMode::MarkerBased, false)
                .collect()
                .await;
        let usage_positions: Vec<_> = responses
            .iter()
            .enumerate()
            .filter_map(|(position, response)| {
                response
                    .data
                    .as_ref()
                    .is_some_and(|data| data.choices.is_empty() && data.usage.is_some())
                    .then_some(position)
            })
            .collect();
        assert_eq!(
            usage_positions.len(),
            2,
            "both empty-choices chunks must pass through"
        );
        let terminals: Vec<_> = responses
            .iter()
            .enumerate()
            .flat_map(|(position, response)| {
                response.data.iter().flat_map(move |data| {
                    data.choices.iter().filter_map(move |choice| {
                        (choice.finish_reason == Some(FinishReason::ToolCalls))
                            .then_some((position, choice.index))
                    })
                })
            })
            .collect();
        assert_eq!(
            terminals
                .iter()
                .map(|(_, index)| *index)
                .collect::<Vec<_>>(),
            vec![0, 1, 2],
            "synthetic terminal chunks must be deterministic"
        );
        assert!(
            terminals.iter().all(|(position, _)| {
                usage_positions[0] < *position && *position < usage_positions[1]
            }),
            "terminal chunks must follow the early empty response and precede the final usage response"
        );
    }

    #[tokio::test]
    async fn ergo_parallel_tool_calls_split_across_speculative_chunks_do_not_leak() {
        let cases = [
            (
                "call1_end_and_call2_prefix_in_same_chunk",
                vec![
                    text_chunk(
                        "<ctrl3>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.py\"}}<ctrl4><ctrl3>{\"name\":\"list",
                    ),
                    text_chunk("_dir\",\"arguments\":{\"dir\":\"src\"}}<ctrl4>"),
                ],
            ),
            (
                "call1_end_and_partial_ctrl3_marker_in_same_chunk",
                vec![
                    text_chunk(
                        "<ctrl3>{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.py\"}}<ctrl4><ct",
                    ),
                    text_chunk(
                        "rl3>{\"name\":\"list_dir\",\"arguments\":{\"dir\":\"src\"}}<ctrl4>",
                    ),
                ],
            ),
        ];

        for (label, chunks) in cases {
            let jail = JailedStream::builder()
                .tool_call_parser("ergo")
                .jail_start_sequence("<ctrl3>")
                .jail_end_sequence("<ctrl4>")
                .build();
            let responses: Vec<_> = jail
                .apply_with_finish_reason(Box::pin(stream::iter(chunks)))
                .collect()
                .await;
            let tool_calls = reassemble_tool_calls(&responses);
            assert_eq!(
                tool_calls.len(),
                2,
                "{label}: expected both parallel tool calls, got {tool_calls:?}"
            );
            assert_eq!(tool_calls[0].0, "read_file", "{label}");
            assert_eq!(tool_calls[0].1, r#"{"path":"a.py"}"#, "{label}");
            assert_eq!(tool_calls[1].0, "list_dir", "{label}");
            assert_eq!(tool_calls[1].1, r#"{"dir":"src"}"#, "{label}");
            let leaked_content: String = responses
                .iter()
                .filter_map(|r| r.data.as_ref())
                .flat_map(|d| d.choices.iter())
                .filter_map(|c| c.delta.content.as_ref())
                .filter_map(|content| match content {
                    dynamo_protocols::types::ChatCompletionMessageContent::Text(t) => {
                        Some(t.as_str())
                    }
                    _ => None,
                })
                .collect();
            assert!(
                leaked_content.is_empty(),
                "{label}: second tool call leaked into delta.content: {leaked_content:?}"
            );
            assert_eq!(
                final_finish_reason(&responses),
                Some(FinishReason::ToolCalls),
                "{label}"
            );
        }
    }

    #[tokio::test]
    async fn ergo_streams_tool_call_arguments_incrementally_before_end_marker() {
        let jail = JailedStream::builder()
            .tool_call_parser("ergo")
            .jail_start_sequence("<ctrl3>")
            .jail_end_sequence("<ctrl4>")
            .build();
        let (tx, rx) = futures::channel::mpsc::unbounded();
        let mut out_stream = Box::pin(jail.apply_with_finish_reason(rx));

        tx.unbounded_send(text_chunk(
            r#"<ctrl3>{"name":"write_file","arguments":{"path":"src/main.rs","content":"fn main() {"#,
        ))
        .unwrap();

        let first = tokio::time::timeout(std::time::Duration::from_secs(1), out_stream.next())
            .await
            .expect("ergo must stream tool call before <ctrl4> arrives")
            .expect("stream yielded chunk");
        let tcs = first
            .data
            .as_ref()
            .unwrap()
            .choices
            .first()
            .unwrap()
            .delta
            .tool_calls
            .as_ref()
            .expect("expected streamed tool_calls delta before <ctrl4>");
        assert_eq!(
            tcs[0].function.as_ref().unwrap().name.as_deref(),
            Some("write_file")
        );

        tx.unbounded_send(text_chunk(r#" println!(\"hi\"); }"}}<ctrl4>"#))
            .unwrap();
        tx.unbounded_send(terminal_chunk()).unwrap();
        drop(tx);

        let mut responses = vec![first];
        while let Some(item) = out_stream.next().await {
            responses.push(item);
        }
        assert_eq!(
            reassemble_tool_calls(&responses),
            vec![(
                "write_file".to_string(),
                r#"{"path":"src/main.rs","content":"fn main() { println!(\"hi\"); }"}"#.to_string(),
            )]
        );
        assert_eq!(
            final_finish_reason(&responses),
            Some(FinishReason::ToolCalls)
        );
    }

    #[tokio::test]
    async fn ergo_streaming_eof_truncation_reconciles_without_duplication() {
        let jail = JailedStream::builder()
            .tool_call_parser("ergo")
            .jail_start_sequence("<ctrl3>")
            .jail_end_sequence("<ctrl4>")
            .build();
        let chunks = vec![
            text_chunk(r#"<ctrl3>{"name":"write_file","arguments":{"content":"hello "#),
            text_chunk("world from truncated stream"),
            terminal_chunk(),
        ];
        let responses: Vec<_> = jail
            .apply_with_finish_reason(Box::pin(stream::iter(chunks)))
            .collect()
            .await;
        assert_eq!(
            reassemble_tool_calls(&responses),
            vec![(
                "write_file".to_string(),
                r#"{"content":"hello world from truncated stream"}"#.to_string(),
            )]
        );
    }

    #[tokio::test]
    async fn ergo_streaming_utf8_char_by_char_and_named_tool_filter() {
        let payload = "<ctrl3>{\"name\":\"edit\",\"arguments\":{\"body\":\"café 🚀 你好\"}}<ctrl4>";
        let chunks: Vec<_> = payload
            .chars()
            .map(|c| text_chunk(&c.to_string()))
            .collect();
        let jail = JailedStream::builder()
            .tool_call_parser("ergo")
            .jail_start_sequence("<ctrl3>")
            .jail_end_sequence("<ctrl4>")
            .build();
        let responses: Vec<_> = jail
            .apply_with_finish_reason(Box::pin(stream::iter(chunks)))
            .collect()
            .await;
        assert_eq!(
            reassemble_tool_calls(&responses),
            vec![(
                "edit".to_string(),
                "{\"body\":\"café 🚀 你好\"}".to_string()
            )]
        );

        // Named tool mismatch must not stream early or emit the wrong tool.
        let jail_named = JailedStream::builder()
            .tool_call_parser("ergo")
            .jail_start_sequence("<ctrl3>")
            .jail_end_sequence("<ctrl4>")
            .named_tool_filter("allowed_only".to_string())
            .build();
        let mismatched = vec![
            text_chunk(r#"<ctrl3>{"name":"wrong_tool","arguments":{"a":1"#),
            text_chunk(r#"}}<ctrl4>"#),
        ];
        let responses_named: Vec<_> = jail_named
            .apply_with_finish_reason(Box::pin(stream::iter(mismatched)))
            .collect()
            .await;
        assert!(reassemble_tool_calls(&responses_named).is_empty());
    }
}
