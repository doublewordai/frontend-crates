// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Rust prompt formatter for `zai-org/GLM-5.4` (`model_type: glm_loop`)
//! and `zai-org/GLM-5.3` (`model_type: glm_moe_dsa`).
//!
//! GLM-5.4 and GLM-5.3 ship ~10.6–10.9 KB Jinja chat templates
//! (`chat_template.jinja`) with tool-result validation and reordering loops.
//! Running those templates through MiniJinja — plus `NormalizedArgsRequest` and
//! `HfTokenizerConfigJsonFormatter`'s multi-pass `serde_json::Value <->
//! minijinja::Value` conversions — takes 4–48 ms on 100k–736k token
//! conversations.
//!
//! This module implements a byte-for-byte identical native Rust formatter that
//! activates only on an exact match against the verified GLM-5.4
//! `chat_template.jinja` bytes (SHA-256
//! `46b2e2137e2759355b3e0e3e90cf4bd172b568437a75588af5c457cc8c095b2e`) or the
//! verified GLM-5.3 `chat_template.jinja` bytes (SHA-256
//! `0e2b6268ac54f04d2bc1157e8cfb896cb66f25c0b5e319ea12e56014c3914f24`). When
//! [`OAIChatLikeRequest::typed_messages`] is available, it renders directly from
//! the typed message slice into a single pre-sized `String` in O(N) time with
//! zero intermediate JSON/MiniJinja conversation trees.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;

use anyhow::{Context, Result, bail};
use either::Either;
use serde::de::{self, DeserializeSeed, MapAccess, Visitor};
use serde_json::Value as JsonValue;
use serde_json::value::RawValue;

use dynamo_protocols::types::{
    ChatCompletionMessageToolCall, ChatCompletionRequestAssistantMessage,
    ChatCompletionRequestAssistantMessageContent, ChatCompletionRequestAssistantMessageContentPart,
    ChatCompletionRequestMessage, ChatCompletionRequestSystemMessageContent,
    ChatCompletionRequestSystemMessageContentPart, ChatCompletionRequestToolMessage,
    ChatCompletionRequestToolMessageContent, ChatCompletionRequestToolMessageContentPart,
    ChatCompletionRequestUserMessageContent, ChatCompletionRequestUserMessageContentPart,
    ReasoningContent,
};

use crate::template::{ChatTemplate, ChatTemplateValue, write_py_json};
use crate::{
    OAIChatLikeRequest, OAIPromptFormatter, PromptRenderError, reject_unsupported_message_tools,
    reject_unsupported_partial_assistant,
};

/// Exact verified `chat_template.jinja` shipped by `Inferact/GLM-5.4-NVFP4`
/// (10,954 bytes, SHA-256 `46b2e2137e2759355b3e0e3e90cf4bd172b568437a75588af5c457cc8c095b2e`).
pub const GLM54_CHAT_TEMPLATE: &str = include_str!("glm54_chat_template.jinja");

/// Exact verified `chat_template.jinja` shipped by `RedHatAI/GLM-5.3-NVFP4`
/// (10,614 bytes, SHA-256 `0e2b6268ac54f04d2bc1157e8cfb896cb66f25c0b5e319ea12e56014c3914f24`).
pub const GLM53_CHAT_TEMPLATE: &str = include_str!("glm53_chat_template.jinja");

const PREFIX_BOS: &str = "[gMASK]<sop>";
const PREFIX_REASONING_EFFORT: &str = "<|system|>Reasoning Effort: ";
const SYSTEM_TAG: &str = "<|system|>";
const USER_TAG: &str = "<|user|>";
const ASSISTANT_TAG: &str = "<|assistant|>";
const OBSERVATION_TAG: &str = "<|observation|>";
const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";
const EMPTY_THINK: &str = "<think></think>";
const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const ARG_KEY_OPEN: &str = "<arg_key>";
const ARG_KEY_CLOSE_VALUE_OPEN: &str = "</arg_key><arg_value>";
const ARG_VALUE_CLOSE: &str = "</arg_value>";
const TOOL_RESPONSE_OPEN: &str = "<tool_response>";
const TOOL_RESPONSE_CLOSE: &str = "</tool_response>";
const IMAGE_PLACEHOLDER: &str = "<|begin_of_image|><|image|><|end_of_image|>";
const VIDEO_PLACEHOLDER: &str = "<|begin_of_video|><|video|><|end_of_video|>";
const AUDIO_PLACEHOLDER: &str = "<|begin_of_audio|><|end_of_audio|>";

const IMAGE_REMINDER: &str = "<reminder>You are unable to process this image because you don't have multi-modal input ability. Try different methods.</reminder>";
const VIDEO_REMINDER: &str = "<reminder>You are unable to process this video because you don't have multi-modal input ability. Try different methods.</reminder>";
const AUDIO_REMINDER: &str = "<reminder>You are unable to process this audio because you don't have multi-modal input ability. Try different methods.</reminder>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MediaPlaceholderMode {
    /// GLM-5.4 multimodal tokens (`<|begin_of_image|>...`).
    MultimodalTokens,
    /// GLM-5.3 text-only reminder (`<reminder>You are unable to process this ...`).
    TextOnlyReminder,
}

impl MediaPlaceholderMode {
    fn image(self) -> &'static str {
        match self {
            Self::MultimodalTokens => IMAGE_PLACEHOLDER,
            Self::TextOnlyReminder => IMAGE_REMINDER,
        }
    }

    fn video(self) -> &'static str {
        match self {
            Self::MultimodalTokens => VIDEO_PLACEHOLDER,
            Self::TextOnlyReminder => VIDEO_REMINDER,
        }
    }

    fn audio(self) -> &'static str {
        match self {
            Self::MultimodalTokens => AUDIO_PLACEHOLDER,
            Self::TextOnlyReminder => AUDIO_REMINDER,
        }
    }
}

const TOOLS_HEADER: &str = "<|system|>\n\
# Tools\n\
\n\
You may call one or more functions to assist with the user query.\n\
\n\
You are provided with function signatures within <tools></tools> XML tags:\n\
<tools>\n";

const TOOLS_FOOTER: &str = "</tools>\n\
\n\
For each function call, output the function name and arguments within the following XML format:\n\
<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value><arg_key>{arg-key-2}</arg_key><arg_value>{arg-value-2}</arg_value>...</tool_call>";

/// Native Rust formatter for `zai-org/GLM-5.4` and `zai-org/GLM-5.3`.
#[derive(Debug, Clone, Copy)]
pub struct Glm54Formatter {
    exclude_tools_when_tool_choice_none: bool,
    media_mode: MediaPlaceholderMode,
}

impl Default for Glm54Formatter {
    fn default() -> Self {
        Self::new(true)
    }
}

impl Glm54Formatter {
    pub fn new(exclude_tools_when_tool_choice_none: bool) -> Self {
        Self {
            exclude_tools_when_tool_choice_none,
            media_mode: MediaPlaceholderMode::MultimodalTokens,
        }
    }

    pub fn new_glm53(exclude_tools_when_tool_choice_none: bool) -> Self {
        Self {
            exclude_tools_when_tool_choice_none,
            media_mode: MediaPlaceholderMode::TextOnlyReminder,
        }
    }

    pub(crate) fn variant_name(&self) -> &'static str {
        match self.media_mode {
            MediaPlaceholderMode::MultimodalTokens => "GLM-5.4",
            MediaPlaceholderMode::TextOnlyReminder => "GLM-5.3",
        }
    }
}

/// Return [`Glm54Formatter`] when `config.chat_template` matches the exact
/// verified GLM-5.4 or GLM-5.3 `chat_template.jinja` bytes. Any modified or
/// custom `--chat-template` falls back to MiniJinja.
pub(crate) fn try_from_chat_template(
    config: &ChatTemplate,
    exclude_tools_when_tool_choice_none: bool,
) -> Option<Glm54Formatter> {
    match config.chat_template.as_ref() {
        Some(ChatTemplateValue(Either::Left(src))) if src == GLM54_CHAT_TEMPLATE => {
            Some(Glm54Formatter::new(exclude_tools_when_tool_choice_none))
        }
        Some(ChatTemplateValue(Either::Left(src))) if src == GLM53_CHAT_TEMPLATE => Some(
            Glm54Formatter::new_glm53(exclude_tools_when_tool_choice_none),
        ),
        _ => None,
    }
}

impl OAIPromptFormatter for Glm54Formatter {
    fn supports_add_generation_prompt(&self) -> bool {
        true
    }

    fn handles_tool_call_arg_normalization(&self) -> bool {
        true
    }

    fn media_message_order(&self, req: &dyn OAIChatLikeRequest) -> Option<Vec<usize>> {
        let messages = req.typed_messages()?;
        let mut order: Vec<usize> = Vec::with_capacity(messages.len());
        let mut changed = false;
        let mut i = 0;

        while i < messages.len() {
            if !matches!(messages[i], ChatCompletionRequestMessage::Tool(_)) {
                order.push(i);
                i += 1;
                continue;
            }

            let block_start = i;
            let mut block_end = i;
            while block_end + 1 < messages.len()
                && matches!(
                    messages[block_end + 1],
                    ChatCompletionRequestMessage::Tool(_)
                )
            {
                block_end += 1;
            }

            let prev_tool_calls = if block_start > 0 {
                match &messages[block_start - 1] {
                    ChatCompletionRequestMessage::Assistant(a) => {
                        a.tool_calls.as_deref().filter(|tcs| !tcs.is_empty())
                    }
                    _ => None,
                }
            } else {
                None
            };

            if let Some(tcs) = prev_tool_calls
                && let Some(sorted_indices) =
                    compute_sorted_typed_tool_indices(messages, block_start, block_end, tcs)
            {
                for (offset, idx) in sorted_indices.iter().copied().enumerate() {
                    if idx != block_start + offset {
                        changed = true;
                    }
                    order.push(idx);
                }
            } else {
                for idx in block_start..=block_end {
                    order.push(idx);
                }
            }

            i = block_end + 1;
        }

        if changed { Some(order) } else { None }
    }

    fn render(&self, req: &dyn OAIChatLikeRequest) -> Result<String> {
        let args = req.chat_template_args();

        // In MiniJinja's `context! { ..ctx, ..extra }`, earlier contexts (`messages`,
        // `tools`, `add_generation_prompt`) take precedence over `extra`
        // (`chat_template_args`), so `chat_template_args` supplies only template-extra
        // kwargs such as `reasoning_effort` and `clear_thinking`.
        let effective_effort = match args
            .and_then(|a| a.get("reasoning_effort"))
            .and_then(JsonValue::as_str)
        {
            Some("low") => "Low",
            Some("high") => "High",
            _ => "Max",
        };
        let clear_thinking = args
            .and_then(|a| a.get("clear_thinking"))
            .is_some_and(is_jinja_truthy);
        let add_generation_prompt = req.should_add_generation_prompt();

        let exclude_tools = self.exclude_tools_when_tool_choice_none
            && req.tool_choice().as_ref().and_then(|tc| tc.as_str()) == Some("none");
        let tools_json: Option<JsonValue> = if exclude_tools {
            None
        } else {
            match req.tools() {
                Some(v) => Some(
                    serde_json::to_value(&v)
                        .context("failed to serialize tools for GLM-5.4 formatter")?,
                ),
                None => None,
            }
        };

        let tools_slice = tools_json
            .as_ref()
            .and_then(JsonValue::as_array)
            .filter(|arr| !arr.is_empty())
            .map(Vec::as_slice);

        if let Some(typed) = req.typed_messages() {
            return render_typed_messages(
                typed,
                tools_slice,
                effective_effort,
                clear_thinking,
                add_generation_prompt,
                self.media_mode,
            );
        }

        let messages_canonical = req.messages();
        let messages_json = serde_json::to_value(&messages_canonical)
            .context("failed to serialize messages for GLM-5.x formatter")?;

        render_json_messages(
            &messages_json,
            tools_slice,
            effective_effort,
            clear_thinking,
            add_generation_prompt,
            self.media_mode,
        )
    }
}

// ---------------------------------------------------------------------------
// Fast path: directly render &[ChatCompletionRequestMessage] with zero copies
// ---------------------------------------------------------------------------

fn render_typed_messages(
    messages: &[ChatCompletionRequestMessage],
    tools: Option<&[JsonValue]>,
    effective_effort: &str,
    clear_thinking: bool,
    add_generation_prompt: bool,
    media_mode: MediaPlaceholderMode,
) -> Result<String> {
    // Single pre-scan: validate unsupported fields, find last_user_index, and
    // compute an accurate capacity estimate so `out` allocates once.
    let mut last_user_index: isize = -1;
    let mut estimated_cap: usize = 64;
    if let Some(tools) = tools {
        estimated_cap += TOOLS_HEADER.len() + TOOLS_FOOTER.len() + tools.len() * 256;
    }

    for (idx, msg) in messages.iter().enumerate() {
        match msg {
            ChatCompletionRequestMessage::System(s) => {
                if s.tools.as_ref().is_some_and(|t| !t.is_empty()) {
                    return Err(PromptRenderError::invalid_request(
                        "message-level `tools` on role \"system\" are not supported by this model's prompt formatter",
                    )
                    .into());
                }
                estimated_cap += SYSTEM_TAG.len() + estimate_system_content_len(&s.content);
            }
            ChatCompletionRequestMessage::User(u) => {
                last_user_index = idx as isize;
                estimated_cap += USER_TAG.len() + estimate_user_content_len(&u.content, media_mode);
            }
            ChatCompletionRequestMessage::Assistant(a) => {
                if a.partial == Some(true) {
                    return Err(PromptRenderError::invalid_request(
                        "assistant `partial: true` is not supported by this model's prompt formatter",
                    )
                    .into());
                }
                estimated_cap += ASSISTANT_TAG.len() + EMPTY_THINK.len();
                if let Some(ReasoningContent::Text(r)) = &a.reasoning_content {
                    estimated_cap += r.len();
                }
                if let Some(content) = &a.content {
                    estimated_cap += estimate_assistant_content_len(content);
                }
                if let Some(tcs) = &a.tool_calls {
                    for tc in tcs {
                        estimated_cap += TOOL_CALL_OPEN.len()
                            + TOOL_CALL_CLOSE.len()
                            + tc.function.name.len()
                            + tc.function.arguments.len()
                            + 64;
                    }
                }
            }
            ChatCompletionRequestMessage::Tool(t) => {
                estimated_cap += OBSERVATION_TAG.len()
                    + TOOL_RESPONSE_OPEN.len()
                    + TOOL_RESPONSE_CLOSE.len()
                    + estimate_tool_content_len(&t.content, media_mode);
            }
            ChatCompletionRequestMessage::Developer(_)
            | ChatCompletionRequestMessage::Function(_) => {}
        }
    }
    if add_generation_prompt {
        estimated_cap += ASSISTANT_TAG.len() + THINK_OPEN.len();
    }

    let mut out = String::with_capacity(estimated_cap);
    let mut json_buf = Vec::with_capacity(256);

    write_preamble(&mut out, &mut json_buf, effective_effort, tools)?;

    let mut i = 0;
    while i < messages.len() {
        match &messages[i] {
            ChatCompletionRequestMessage::User(u) => {
                out.push_str(USER_TAG);
                write_typed_user_content(&mut out, &u.content, media_mode);
                i += 1;
            }
            ChatCompletionRequestMessage::Assistant(a) => {
                write_typed_assistant(
                    &mut out,
                    &mut json_buf,
                    a,
                    i,
                    last_user_index,
                    clear_thinking,
                )?;
                i += 1;
            }
            ChatCompletionRequestMessage::Tool(_) => {
                out.push_str(OBSERVATION_TAG);
                let block_start = i;
                let mut block_end = i;
                while block_end + 1 < messages.len()
                    && matches!(
                        messages[block_end + 1],
                        ChatCompletionRequestMessage::Tool(_)
                    )
                {
                    block_end += 1;
                }

                let prev_tool_calls = if block_start > 0 {
                    match &messages[block_start - 1] {
                        ChatCompletionRequestMessage::Assistant(a) => {
                            a.tool_calls.as_deref().filter(|tcs| !tcs.is_empty())
                        }
                        _ => None,
                    }
                } else {
                    None
                };

                if let Some(tcs) = prev_tool_calls
                    && let Some(sorted_indices) =
                        compute_sorted_typed_tool_indices(messages, block_start, block_end, tcs)
                {
                    for idx in sorted_indices {
                        if let ChatCompletionRequestMessage::Tool(t) = &messages[idx] {
                            write_typed_tool_response(&mut out, t, media_mode);
                        }
                    }
                } else {
                    for msg in &messages[block_start..=block_end] {
                        if let ChatCompletionRequestMessage::Tool(t) = msg {
                            write_typed_tool_response(&mut out, t, media_mode);
                        }
                    }
                }

                i = block_end + 1;
            }
            ChatCompletionRequestMessage::System(s) => {
                out.push_str(SYSTEM_TAG);
                write_typed_system_content(&mut out, &s.content);
                i += 1;
            }
            ChatCompletionRequestMessage::Developer(_)
            | ChatCompletionRequestMessage::Function(_) => {
                i += 1;
            }
        }
    }

    if add_generation_prompt {
        out.push_str(ASSISTANT_TAG);
        out.push_str(THINK_OPEN);
    }

    Ok(out)
}

fn estimate_system_content_len(content: &ChatCompletionRequestSystemMessageContent) -> usize {
    match content {
        ChatCompletionRequestSystemMessageContent::Text(s) => s.len(),
        ChatCompletionRequestSystemMessageContent::Array(parts) => parts
            .iter()
            .map(|p| match p {
                ChatCompletionRequestSystemMessageContentPart::Text(t) => t.text.len() + 1,
            })
            .sum(),
    }
}

fn estimate_user_content_len(
    content: &ChatCompletionRequestUserMessageContent,
    media_mode: MediaPlaceholderMode,
) -> usize {
    match content {
        ChatCompletionRequestUserMessageContent::Text(s) => s.len(),
        ChatCompletionRequestUserMessageContent::Array(parts) => parts
            .iter()
            .map(|p| match p {
                ChatCompletionRequestUserMessageContentPart::Text(t) => t.text.len() + 1,
                ChatCompletionRequestUserMessageContentPart::ImageUrl(_) => {
                    media_mode.image().len()
                }
                ChatCompletionRequestUserMessageContentPart::VideoUrl(_) => {
                    media_mode.video().len()
                }
                ChatCompletionRequestUserMessageContentPart::AudioUrl(_)
                | ChatCompletionRequestUserMessageContentPart::InputAudio(_) => {
                    media_mode.audio().len()
                }
            })
            .sum(),
    }
}

fn estimate_assistant_content_len(content: &ChatCompletionRequestAssistantMessageContent) -> usize {
    match content {
        ChatCompletionRequestAssistantMessageContent::Text(s) => s.len(),
        ChatCompletionRequestAssistantMessageContent::Array(parts) => parts
            .iter()
            .map(|p| match p {
                ChatCompletionRequestAssistantMessageContentPart::Text(t) => t.text.len() + 1,
                ChatCompletionRequestAssistantMessageContentPart::Refusal(_) => 0,
            })
            .sum(),
    }
}

fn estimate_tool_content_len(
    content: &ChatCompletionRequestToolMessageContent,
    media_mode: MediaPlaceholderMode,
) -> usize {
    match content {
        ChatCompletionRequestToolMessageContent::Text(s) => s.len(),
        ChatCompletionRequestToolMessageContent::Array(parts) => parts
            .iter()
            .map(|p| match p {
                ChatCompletionRequestToolMessageContentPart::Text(t) => t.text.len() + 1,
                ChatCompletionRequestToolMessageContentPart::ImageUrl(_) => {
                    media_mode.image().len()
                }
                ChatCompletionRequestToolMessageContentPart::VideoUrl(_) => {
                    media_mode.video().len()
                }
                ChatCompletionRequestToolMessageContentPart::AudioUrl(_) => {
                    media_mode.audio().len()
                }
            })
            .sum(),
    }
}

fn write_typed_system_content(
    out: &mut String,
    content: &ChatCompletionRequestSystemMessageContent,
) {
    match content {
        ChatCompletionRequestSystemMessageContent::Text(s) => out.push_str(s),
        ChatCompletionRequestSystemMessageContent::Array(parts) => {
            // All system content parts have type == "text"; `may_be_fix_msg_content`
            // flattens non-empty text-only arrays with "\n".
            for (i, part) in parts.iter().enumerate() {
                if i > 0 {
                    out.push('\n');
                }
                match part {
                    ChatCompletionRequestSystemMessageContentPart::Text(t) => {
                        out.push_str(&t.text);
                    }
                }
            }
        }
    }
}

fn write_typed_user_content(
    out: &mut String,
    content: &ChatCompletionRequestUserMessageContent,
    media_mode: MediaPlaceholderMode,
) {
    match content {
        ChatCompletionRequestUserMessageContent::Text(s) => out.push_str(s),
        ChatCompletionRequestUserMessageContent::Array(parts) => {
            let is_text_only = !parts.is_empty()
                && parts
                    .iter()
                    .all(|p| matches!(p, ChatCompletionRequestUserMessageContentPart::Text(_)));
            if is_text_only {
                for (i, part) in parts.iter().enumerate() {
                    if i > 0 {
                        out.push('\n');
                    }
                    if let ChatCompletionRequestUserMessageContentPart::Text(t) = part {
                        out.push_str(&t.text);
                    }
                }
            } else {
                for part in parts {
                    match part {
                        ChatCompletionRequestUserMessageContentPart::Text(t) => {
                            out.push_str(&t.text);
                        }
                        ChatCompletionRequestUserMessageContentPart::ImageUrl(_) => {
                            out.push_str(media_mode.image());
                        }
                        ChatCompletionRequestUserMessageContentPart::VideoUrl(_) => {
                            out.push_str(media_mode.video());
                        }
                        ChatCompletionRequestUserMessageContentPart::AudioUrl(_)
                        | ChatCompletionRequestUserMessageContentPart::InputAudio(_) => {
                            out.push_str(media_mode.audio());
                        }
                    }
                }
            }
        }
    }
}

fn write_typed_tool_response(
    out: &mut String,
    msg: &ChatCompletionRequestToolMessage,
    media_mode: MediaPlaceholderMode,
) {
    out.push_str(TOOL_RESPONSE_OPEN);
    match &msg.content {
        ChatCompletionRequestToolMessageContent::Text(s) => out.push_str(s),
        ChatCompletionRequestToolMessageContent::Array(parts) => {
            let is_text_only = !parts.is_empty()
                && parts
                    .iter()
                    .all(|p| matches!(p, ChatCompletionRequestToolMessageContentPart::Text(_)));
            if is_text_only {
                for (i, part) in parts.iter().enumerate() {
                    if i > 0 {
                        out.push('\n');
                    }
                    if let ChatCompletionRequestToolMessageContentPart::Text(t) = part {
                        out.push_str(&t.text);
                    }
                }
            } else {
                for part in parts {
                    match part {
                        ChatCompletionRequestToolMessageContentPart::Text(t) => {
                            out.push_str(&t.text);
                        }
                        ChatCompletionRequestToolMessageContentPart::ImageUrl(_) => {
                            out.push_str(media_mode.image());
                        }
                        ChatCompletionRequestToolMessageContentPart::VideoUrl(_) => {
                            out.push_str(media_mode.video());
                        }
                        ChatCompletionRequestToolMessageContentPart::AudioUrl(_) => {
                            out.push_str(media_mode.audio());
                        }
                    }
                }
            }
        }
    }
    out.push_str(TOOL_RESPONSE_CLOSE);
}

fn write_typed_assistant(
    out: &mut String,
    json_buf: &mut Vec<u8>,
    msg: &ChatCompletionRequestAssistantMessage,
    idx: usize,
    last_user_index: isize,
    clear_thinking: bool,
) -> Result<()> {
    out.push_str(ASSISTANT_TAG);

    let content_cow: Cow<'_, str> = match &msg.content {
        None => Cow::Borrowed(""),
        Some(ChatCompletionRequestAssistantMessageContent::Text(s)) => Cow::Borrowed(s.as_str()),
        Some(ChatCompletionRequestAssistantMessageContent::Array(parts)) => {
            if parts.is_empty() {
                Cow::Borrowed("")
            } else if parts.len() == 1 {
                match &parts[0] {
                    ChatCompletionRequestAssistantMessageContentPart::Text(t) => {
                        Cow::Borrowed(t.text.as_str())
                    }
                    ChatCompletionRequestAssistantMessageContentPart::Refusal(_) => {
                        Cow::Borrowed("")
                    }
                }
            } else {
                let is_text_only = parts.iter().all(|p| {
                    matches!(p, ChatCompletionRequestAssistantMessageContentPart::Text(_))
                });
                let mut joined = String::with_capacity(estimate_assistant_content_len(
                    msg.content.as_ref().unwrap(),
                ));
                for (i, part) in parts.iter().enumerate() {
                    if let ChatCompletionRequestAssistantMessageContentPart::Text(t) = part {
                        if is_text_only && i > 0 {
                            joined.push('\n');
                        }
                        joined.push_str(&t.text);
                    }
                }
                Cow::Owned(joined)
            }
        }
    };

    let (reasoning, visible_content): (Option<&str>, &str) = match &msg.reasoning_content {
        Some(ReasoningContent::Text(r)) => (Some(r.as_str()), content_cow.as_ref()),
        // `ReasoningContent::Segments` serializes as an array, so `m.reasoning_content is string`
        // is false in Jinja and the template falls through to checking `</think>` in `content`.
        Some(ReasoningContent::Segments(_)) | None => split_embedded_think(content_cow.as_ref()),
    };

    if (!clear_thinking || idx as isize > last_user_index)
        && let Some(r) = reasoning
    {
        out.push_str(THINK_OPEN);
        out.push_str(r);
        out.push_str(THINK_CLOSE);
    } else {
        out.push_str(EMPTY_THINK);
    }

    let trimmed = visible_content.trim();
    if !trimmed.is_empty() {
        out.push_str(trimmed);
    }

    if let Some(tool_calls) = &msg.tool_calls {
        for tc in tool_calls {
            out.push_str(TOOL_CALL_OPEN);
            out.push_str(&tc.function.name);
            write_tool_call_args_from_str(out, json_buf, &tc.function.arguments)?;
            out.push_str(TOOL_CALL_CLOSE);
        }
    }

    Ok(())
}

/// Exact match for `glm54_chat_template.jinja` lines 151-153:
/// ```jinja
/// {%- elif '</think>' in content %}
///     {%- set reasoning_content = content.split('</think>')[0].split('<think>')[-1] %}
///     {%- set content = content.split('</think>')[-1] %}
/// ```
fn split_embedded_think(content: &str) -> (Option<&str>, &str) {
    if let Some(first_close) = content.find(THINK_CLOSE) {
        let before_first_close = &content[..first_close];
        let reasoning = before_first_close
            .rsplit(THINK_OPEN)
            .next()
            .unwrap_or(before_first_close);
        let after_last_close = content.rsplit(THINK_CLOSE).next().unwrap_or("");
        (Some(reasoning), after_last_close)
    } else {
        (None, content)
    }
}

/// Validate `can_sort` and compute the reordered indices of `messages[block_start..=block_end]`
/// matching `tool_calls` order in O(B + T) time. Returns `None` when `can_sort` is false.
fn compute_sorted_typed_tool_indices(
    messages: &[ChatCompletionRequestMessage],
    block_start: usize,
    block_end: usize,
    tool_calls: &[ChatCompletionMessageToolCall],
) -> Option<Vec<usize>> {
    let block_len = block_end - block_start + 1;

    // Fast path for the most common single-tool-call turn (B == 1 && T == 1).
    if block_len == 1 && tool_calls.len() == 1 {
        let tc_id = tool_calls[0].id.as_str();
        if tc_id.is_empty() {
            return None;
        }
        if let ChatCompletionRequestMessage::Tool(t) = &messages[block_start]
            && t.tool_call_id == tc_id
        {
            return Some(vec![block_start]);
        }
        return None;
    }

    // Check every tc.id is non-empty and distinct.
    let mut tc_positions: HashMap<&str, usize> = HashMap::with_capacity(tool_calls.len());
    for (pos, tc) in tool_calls.iter().enumerate() {
        let id = tc.id.as_str();
        if id.is_empty() || tc_positions.insert(id, pos).is_some() {
            return None;
        }
    }

    // Map each tool message id -> message index; reject empty, duplicate, or unknown ids.
    let mut by_tc_pos: Vec<Option<usize>> = vec![None; tool_calls.len()];
    for (offset, msg) in messages[block_start..=block_end].iter().enumerate() {
        let ChatCompletionRequestMessage::Tool(t) = msg else {
            return None;
        };
        let id = t.tool_call_id.as_str();
        if id.is_empty() {
            return None;
        }
        let &pos = tc_positions.get(id)?;
        if by_tc_pos[pos].is_some() {
            return None;
        }
        by_tc_pos[pos] = Some(block_start + offset);
    }

    let mut out = Vec::with_capacity(block_len);
    out.extend(by_tc_pos.into_iter().flatten());
    Some(out)
}

// ---------------------------------------------------------------------------
// Tool-call arguments single-pass JSON parser (typed path)
// ---------------------------------------------------------------------------

/// Parse a JSON-string `function.arguments` directly into
/// `<arg_key>{k}</arg_key><arg_value>{v}</arg_value>` pairs, matching both
/// `glm54_chat_template.jinja` and `dynamo`'s `normalize_tool_call_arguments`:
/// - empty string `""` -> no args (empty object `{}`),
/// - string values emitted unescaped without quotes (`if v is not string else v`),
/// - large integers that would lose precision through `f64` keep their exact raw spelling,
/// - nested arrays/objects formatted via `PyJsonFormatter` (`", "` / `": "`, `ensure_ascii=False`),
/// - duplicate keys overwrite earlier values at the original key position (matching `IndexMap`).
fn write_tool_call_args_from_str(
    out: &mut String,
    json_buf: &mut Vec<u8>,
    args_str: &str,
) -> Result<()> {
    if args_str.is_empty() {
        return Ok(());
    }

    let mut de = serde_json::Deserializer::from_str(args_str);
    let entries = ArgsObjectSeed.deserialize(&mut de).with_context(|| {
        format!(
            "tool_call arguments are not valid JSON object (len={})",
            args_str.len()
        )
    })?;
    de.end().with_context(|| {
        format!(
            "trailing characters in tool_call arguments JSON (len={})",
            args_str.len()
        )
    })?;

    for (k, raw) in entries {
        out.push_str(ARG_KEY_OPEN);
        out.push_str(&k);
        out.push_str(ARG_KEY_CLOSE_VALUE_OPEN);
        write_raw_arg_value(out, json_buf, raw.get())?;
        out.push_str(ARG_VALUE_CLOSE);
    }

    Ok(())
}

struct ArgsObjectSeed;

impl<'de> DeserializeSeed<'de> for ArgsObjectSeed {
    type Value = Vec<(Cow<'de, str>, &'de RawValue)>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(ArgsObjectVisitor)
    }
}

struct ArgsObjectVisitor;

impl<'de> Visitor<'de> for ArgsObjectVisitor {
    type Value = Vec<(Cow<'de, str>, &'de RawValue)>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON object of tool call arguments")
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut entries: Vec<(Cow<'de, str>, &'de RawValue)> =
            Vec::with_capacity(map.size_hint().unwrap_or(4));
        let mut index_map: Option<HashMap<Cow<'de, str>, usize>> = None;

        while let Some((k, v)) = map.next_entry::<Cow<'de, str>, &'de RawValue>()? {
            if let Some(ref mut idx_map) = index_map {
                if let Some(&pos) = idx_map.get(&k) {
                    entries[pos].1 = v;
                } else {
                    let pos = entries.len();
                    idx_map.insert(k.clone(), pos);
                    entries.push((k, v));
                }
            } else if let Some(slot) = entries.iter_mut().find(|(ek, _)| ek == &k) {
                slot.1 = v;
            } else {
                entries.push((k, v));
                if entries.len() == 16 {
                    let mut m = HashMap::with_capacity(32);
                    for (pos, (ek, _)) in entries.iter().enumerate() {
                        m.insert(ek.clone(), pos);
                    }
                    index_map = Some(m);
                }
            }
        }
        Ok(entries)
    }

    // Valid non-object JSON (null, bool, number, string, array): warn and substitute `{}`
    // to preserve production parity with Dynamo's `normalize_tool_call_arguments`, which
    // substitutes an empty object for non-object JSON so legacy/null/array historical tool
    // arguments keep rendering (`<tool_call>NAME</tool_call>`) while malformed JSON still
    // fails validation.
    fn visit_unit<E: de::Error>(self) -> std::result::Result<Self::Value, E> {
        tracing::warn!("tool_call arguments parsed to null; substituting {{}} for template safety");
        Ok(Vec::new())
    }

    fn visit_bool<E: de::Error>(self, _v: bool) -> std::result::Result<Self::Value, E> {
        tracing::warn!("tool_call arguments parsed to bool; substituting {{}} for template safety");
        Ok(Vec::new())
    }

    fn visit_i64<E: de::Error>(self, _v: i64) -> std::result::Result<Self::Value, E> {
        tracing::warn!(
            "tool_call arguments parsed to number; substituting {{}} for template safety"
        );
        Ok(Vec::new())
    }

    fn visit_u64<E: de::Error>(self, _v: u64) -> std::result::Result<Self::Value, E> {
        tracing::warn!(
            "tool_call arguments parsed to number; substituting {{}} for template safety"
        );
        Ok(Vec::new())
    }

    fn visit_f64<E: de::Error>(self, _v: f64) -> std::result::Result<Self::Value, E> {
        tracing::warn!(
            "tool_call arguments parsed to number; substituting {{}} for template safety"
        );
        Ok(Vec::new())
    }

    fn visit_str<E: de::Error>(self, _v: &str) -> std::result::Result<Self::Value, E> {
        tracing::warn!(
            "tool_call arguments parsed to string; substituting {{}} for template safety"
        );
        Ok(Vec::new())
    }

    fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: de::SeqAccess<'de>,
    {
        while seq.next_element::<de::IgnoredAny>()?.is_some() {}
        tracing::warn!(
            "tool_call arguments parsed to array; substituting {{}} for template safety"
        );
        Ok(Vec::new())
    }
}

fn write_raw_arg_value(out: &mut String, json_buf: &mut Vec<u8>, raw: &str) -> Result<()> {
    let s = raw.trim();
    match s.as_bytes().first() {
        Some(b'"') => {
            let inner = &s[1..s.len() - 1];
            if !inner.as_bytes().contains(&b'\\') {
                out.push_str(inner);
            } else {
                let decoded: String = serde_json::from_str(s)?;
                out.push_str(&decoded);
            }
        }
        Some(b't' | b'f' | b'n') => {
            out.push_str(s);
        }
        Some(b'0'..=b'9' | b'-') => {
            write_raw_json_number(out, json_buf, s)?;
        }
        Some(b'{' | b'[') => {
            let parsed: JsonValue = serde_json::from_str(s)?;
            write_py_json_str(out, json_buf, &parsed)?;
        }
        _ => {
            let parsed: JsonValue = serde_json::from_str(s)?;
            write_json_arg_value(out, json_buf, &parsed)?;
        }
    }
    Ok(())
}

/// Write a raw JSON number token matching `tokcfg::tojson` + precision preservation
/// for integers exceeding `i64`/`u64` range (e.g. 30-digit IDs).
fn write_raw_json_number(out: &mut String, json_buf: &mut Vec<u8>, raw: &str) -> Result<()> {
    let is_plain_int = !raw.is_empty()
        && !raw.as_bytes().contains(&b'.')
        && !raw.as_bytes().contains(&b'e')
        && !raw.as_bytes().contains(&b'E');

    if is_plain_int {
        // Canonical integer fast path (also handles arbitrary-precision integers
        // that overflow i64/u64 by preserving their exact digits).
        if raw != "-0" {
            out.push_str(raw);
            return Ok(());
        }
    }

    let parsed: JsonValue = serde_json::from_str(raw)?;
    write_py_json_str(out, json_buf, &parsed)
}

fn write_json_arg_value(out: &mut String, json_buf: &mut Vec<u8>, value: &JsonValue) -> Result<()> {
    match value {
        JsonValue::String(s) => out.push_str(s),
        other => write_py_json_str(out, json_buf, other)?,
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Shared preamble & tools rendering
// ---------------------------------------------------------------------------

fn write_preamble(
    out: &mut String,
    json_buf: &mut Vec<u8>,
    effective_effort: &str,
    tools: Option<&[JsonValue]>,
) -> Result<()> {
    out.push_str(PREFIX_BOS);
    out.push_str(PREFIX_REASONING_EFFORT);
    out.push_str(effective_effort);

    if let Some(tools) = tools {
        out.push_str(TOOLS_HEADER);
        for tool in tools {
            let tool = unwrap_tool_function(tool);
            let defer = tool.get("defer_loading").is_some_and(is_jinja_truthy);
            if !defer {
                write_tool_to_json(out, json_buf, tool)?;
                out.push('\n');
            }
        }
        out.push_str(TOOLS_FOOTER);
    }

    Ok(())
}

fn unwrap_tool_function(tool: &JsonValue) -> &JsonValue {
    if let Some(obj) = tool.as_object()
        && let Some(func) = obj.get("function")
    {
        return func;
    }
    tool
}

/// Exact match for `macro tool_to_json(tool)` in `glm54_chat_template.jinja`.
fn write_tool_to_json(out: &mut String, json_buf: &mut Vec<u8>, tool: &JsonValue) -> Result<()> {
    let Some(map) = tool.as_object() else {
        bail!("tool definition must be a JSON object");
    };
    out.push('{');
    let mut first = true;
    for (k, v) in map {
        if k == "defer_loading" || k == "strict" {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        out.push('"');
        out.push_str(k);
        out.push_str("\": ");
        write_py_json_str(out, json_buf, v)?;
    }
    out.push('}');
    Ok(())
}

fn write_py_json_str(out: &mut String, json_buf: &mut Vec<u8>, value: &JsonValue) -> Result<()> {
    json_buf.clear();
    write_py_json(json_buf, value)?;
    let s = std::str::from_utf8(json_buf).context("serde_json emitted invalid UTF-8")?;
    out.push_str(s);
    Ok(())
}

fn is_jinja_truthy(value: &JsonValue) -> bool {
    match value {
        JsonValue::Null => false,
        JsonValue::Bool(b) => *b,
        JsonValue::Number(n) => {
            if let Some(i) = n.as_i64() {
                i != 0
            } else if let Some(u) = n.as_u64() {
                u != 0
            } else if let Some(f) = n.as_f64() {
                f != 0.0
            } else {
                true
            }
        }
        JsonValue::String(s) => !s.is_empty(),
        JsonValue::Array(a) => !a.is_empty(),
        JsonValue::Object(m) => !m.is_empty(),
    }
}

// ---------------------------------------------------------------------------
// Fallback path: render generic JSON messages (continue_final_message,
// tool_reference, list_of_outputs, or non-typed OAIChatLikeRequest impls)
// ---------------------------------------------------------------------------

fn render_json_messages(
    messages_value: &JsonValue,
    tools: Option<&[JsonValue]>,
    effective_effort: &str,
    clear_thinking: bool,
    add_generation_prompt: bool,
    media_mode: MediaPlaceholderMode,
) -> Result<String> {
    reject_unsupported_partial_assistant(messages_value)?;
    reject_unsupported_message_tools(messages_value, &[])?;

    let messages = messages_value.as_array().map(Vec::as_slice).unwrap_or(&[]);

    let mut last_user_index: isize = -1;
    for (idx, m) in messages.iter().enumerate() {
        if m.get("role").and_then(JsonValue::as_str) == Some("user") {
            last_user_index = idx as isize;
        }
    }

    let mut out = String::with_capacity(256 + messages.len() * 128);
    let mut json_buf = Vec::with_capacity(256);

    write_preamble(&mut out, &mut json_buf, effective_effort, tools)?;

    let mut i = 0;
    while i < messages.len() {
        let m = &messages[i];
        let role = m.get("role").and_then(JsonValue::as_str).unwrap_or("");

        match role {
            "user" => {
                out.push_str(USER_TAG);
                if let Some(content) = m.get("content") {
                    write_json_visible_text(&mut out, content, true, media_mode);
                }
                i += 1;
            }
            "assistant" => {
                write_json_assistant(
                    &mut out,
                    &mut json_buf,
                    m,
                    i,
                    last_user_index,
                    clear_thinking,
                    media_mode,
                )?;
                i += 1;
            }
            "tool" => {
                out.push_str(OBSERVATION_TAG);
                let block_start = i;
                let mut block_end = i;
                while block_end + 1 < messages.len()
                    && messages[block_end + 1]
                        .get("role")
                        .and_then(JsonValue::as_str)
                        == Some("tool")
                {
                    block_end += 1;
                }

                let prev_tool_calls = if block_start > 0
                    && messages[block_start - 1]
                        .get("role")
                        .and_then(JsonValue::as_str)
                        == Some("assistant")
                {
                    messages[block_start - 1]
                        .get("tool_calls")
                        .and_then(JsonValue::as_array)
                        .filter(|tcs| !tcs.is_empty())
                        .map(Vec::as_slice)
                } else {
                    None
                };

                if let Some(tcs) = prev_tool_calls
                    && let Some(order) =
                        compute_sorted_json_tool_entries(messages, block_start, block_end, tcs)
                {
                    for item in order {
                        match item {
                            JsonToolItem::Message(idx) => {
                                write_json_tool_response(
                                    &mut out,
                                    &mut json_buf,
                                    &messages[idx],
                                    tools,
                                    media_mode,
                                )?;
                            }
                            JsonToolItem::OutputEntry(entry) => {
                                write_json_output_entry(
                                    &mut out,
                                    &mut json_buf,
                                    entry,
                                    tools,
                                    media_mode,
                                )?;
                            }
                        }
                    }
                } else {
                    for msg in &messages[block_start..=block_end] {
                        write_json_tool_response(&mut out, &mut json_buf, msg, tools, media_mode)?;
                    }
                }

                i = block_end + 1;
            }
            "system" => {
                out.push_str(SYSTEM_TAG);
                if let Some(content) = m.get("content") {
                    write_json_visible_text(&mut out, content, true, media_mode);
                }
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    if add_generation_prompt {
        out.push_str(ASSISTANT_TAG);
        out.push_str(THINK_OPEN);
    }

    Ok(out)
}

fn is_text_only_content_array(arr: &[JsonValue]) -> bool {
    !arr.is_empty()
        && arr
            .iter()
            .all(|part| part.get("type").and_then(JsonValue::as_str) == Some("text"))
}

/// Write `visible_text(content)` for a JSON value. When `apply_msg_content_fix` is true
/// (top-level `message.content`), replicates `may_be_fix_msg_content` flattening of
/// text-only arrays with `"\n"`.
fn write_json_visible_text(
    out: &mut String,
    content: &JsonValue,
    apply_msg_content_fix: bool,
    media_mode: MediaPlaceholderMode,
) {
    match content {
        JsonValue::String(s) => out.push_str(s),
        JsonValue::Array(arr) => {
            if apply_msg_content_fix && is_text_only_content_array(arr) {
                let mut first = true;
                for item in arr {
                    if let Some(text) = item.get("text").and_then(JsonValue::as_str) {
                        if !first {
                            out.push('\n');
                        }
                        first = false;
                        out.push_str(text);
                    }
                }
            } else {
                for item in arr {
                    match item {
                        JsonValue::String(s) => out.push_str(s),
                        JsonValue::Object(map) => {
                            let ty = map.get("type").and_then(JsonValue::as_str).unwrap_or("");
                            match ty {
                                "text" => {
                                    if let Some(text) = map.get("text") {
                                        write_jinja_value_display(out, text);
                                    }
                                }
                                "image" | "image_url" => out.push_str(media_mode.image()),
                                "video" | "video_url" => out.push_str(media_mode.video()),
                                "audio" | "audio_url" | "input_audio" => {
                                    out.push_str(media_mode.audio());
                                }
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        JsonValue::Null => {}
        other => write_jinja_value_display(out, other),
    }
}

fn write_jinja_value_display(out: &mut String, value: &JsonValue) {
    match value {
        JsonValue::String(s) => out.push_str(s),
        JsonValue::Number(n) => {
            use std::fmt::Write;
            let _ = write!(out, "{n}");
        }
        other => {
            let mv = minijinja::Value::from_serialize(other);
            use std::fmt::Write;
            let _ = write!(out, "{mv}");
        }
    }
}

fn write_json_assistant(
    out: &mut String,
    json_buf: &mut Vec<u8>,
    m: &JsonValue,
    idx: usize,
    last_user_index: isize,
    clear_thinking: bool,
    media_mode: MediaPlaceholderMode,
) -> Result<()> {
    out.push_str(ASSISTANT_TAG);

    let mut content_owned = String::new();
    let content_str: &str = match m.get("content") {
        Some(JsonValue::String(s)) => s.as_str(),
        Some(other) => {
            write_json_visible_text(&mut content_owned, other, true, media_mode);
            content_owned.as_str()
        }
        None => "",
    };

    let (reasoning, visible_content): (Option<&str>, &str) =
        if let Some(r) = m.get("reasoning_content").and_then(JsonValue::as_str) {
            (Some(r), content_str)
        } else {
            split_embedded_think(content_str)
        };

    if (!clear_thinking || idx as isize > last_user_index)
        && let Some(r) = reasoning
    {
        out.push_str(THINK_OPEN);
        out.push_str(r);
        out.push_str(THINK_CLOSE);
    } else {
        out.push_str(EMPTY_THINK);
    }

    let trimmed = visible_content.trim();
    if !trimmed.is_empty() {
        out.push_str(trimmed);
    }

    if let Some(tool_calls) = m.get("tool_calls").and_then(JsonValue::as_array)
        && !tool_calls.is_empty()
    {
        for tc in tool_calls {
            let tc_inner = if let Some(func) = tc.get("function")
                && is_jinja_truthy(func)
            {
                func
            } else {
                tc
            };

            out.push_str(TOOL_CALL_OPEN);
            if let Some(name) = tc_inner.get("name") {
                write_jinja_value_display(out, name);
            }

            match tc_inner.get("arguments") {
                Some(JsonValue::Object(map)) => {
                    for (k, v) in map {
                        out.push_str(ARG_KEY_OPEN);
                        out.push_str(k);
                        out.push_str(ARG_KEY_CLOSE_VALUE_OPEN);
                        write_json_arg_value(out, json_buf, v)?;
                        out.push_str(ARG_VALUE_CLOSE);
                    }
                }
                Some(JsonValue::String(s)) => {
                    write_tool_call_args_from_str(out, json_buf, s)?;
                }
                Some(_) => {
                    tracing::warn!(
                        "tool_call arguments is a non-object JSON value; \
                         substituting {{}} for template safety"
                    );
                }
                None => {
                    bail!("tool_call missing arguments");
                }
            }

            out.push_str(TOOL_CALL_CLOSE);
        }
    }

    Ok(())
}

fn json_id_of(obj: &JsonValue) -> Option<String> {
    if let Some(v) = obj.get("tool_call_id")
        && is_jinja_truthy(v)
    {
        let mut s = String::new();
        write_jinja_value_display(&mut s, v);
        return Some(s);
    }
    if let Some(v) = obj.get("id")
        && is_jinja_truthy(v)
    {
        let mut s = String::new();
        write_jinja_value_display(&mut s, v);
        return Some(s);
    }
    None
}

fn json_is_list_of_outputs(m: &JsonValue) -> bool {
    let Some(arr) = m.get("content").and_then(JsonValue::as_array) else {
        return false;
    };
    if arr.is_empty() || is_text_only_content_array(arr) {
        return false;
    }
    arr[0]
        .as_object()
        .is_some_and(|obj| obj.contains_key("output"))
}

fn is_tool_reference_array(value: &JsonValue) -> bool {
    let Some(arr) = value.as_array() else {
        return false;
    };
    !arr.is_empty() && arr[0].get("type").and_then(JsonValue::as_str) == Some("tool_reference")
}

fn write_tool_references_to_response(
    out: &mut String,
    json_buf: &mut Vec<u8>,
    refs: &[JsonValue],
    tools: Option<&[JsonValue]>,
) -> Result<()> {
    let Some(tools) = tools else {
        bail!("tool_references_to_response is undefined when tools is empty");
    };
    out.push_str("<tool_response><tools>\n");
    for tr in refs {
        let tr_name = tr.get("name");
        for tool in tools {
            let tool = unwrap_tool_function(tool);
            if tool.get("name") == tr_name && tr_name.is_some() {
                write_tool_to_json(out, json_buf, tool)?;
                out.push('\n');
            }
        }
    }
    out.push_str("</tools></tool_response>");
    Ok(())
}

fn write_json_output_entry(
    out: &mut String,
    json_buf: &mut Vec<u8>,
    entry: &JsonValue,
    tools: Option<&[JsonValue]>,
    media_mode: MediaPlaceholderMode,
) -> Result<()> {
    let output = entry.get("output").unwrap_or(&JsonValue::Null);
    if is_tool_reference_array(output) {
        write_tool_references_to_response(out, json_buf, output.as_array().unwrap(), tools)?;
    } else {
        out.push_str(TOOL_RESPONSE_OPEN);
        write_json_visible_text(out, output, false, media_mode);
        out.push_str(TOOL_RESPONSE_CLOSE);
    }
    Ok(())
}

fn write_json_tool_response(
    out: &mut String,
    json_buf: &mut Vec<u8>,
    m: &JsonValue,
    tools: Option<&[JsonValue]>,
    media_mode: MediaPlaceholderMode,
) -> Result<()> {
    let Some(content) = m.get("content") else {
        out.push_str(TOOL_RESPONSE_OPEN);
        out.push_str(TOOL_RESPONSE_CLOSE);
        return Ok(());
    };
    match content {
        JsonValue::String(s) => {
            out.push_str(TOOL_RESPONSE_OPEN);
            out.push_str(s);
            out.push_str(TOOL_RESPONSE_CLOSE);
        }
        JsonValue::Array(arr)
            if !is_text_only_content_array(arr) && is_tool_reference_array(content) =>
        {
            write_tool_references_to_response(out, json_buf, arr, tools)?;
        }
        JsonValue::Array(arr) if json_is_list_of_outputs(m) => {
            for entry in arr {
                write_json_output_entry(out, json_buf, entry, tools, media_mode)?;
            }
        }
        _ => {
            out.push_str(TOOL_RESPONSE_OPEN);
            write_json_visible_text(out, content, true, media_mode);
            out.push_str(TOOL_RESPONSE_CLOSE);
        }
    }
    Ok(())
}

enum JsonToolItem<'a> {
    Message(usize),
    OutputEntry(&'a JsonValue),
}

fn compute_sorted_json_tool_entries<'a>(
    messages: &'a [JsonValue],
    block_start: usize,
    block_end: usize,
    tool_calls: &'a [JsonValue],
) -> Option<Vec<JsonToolItem<'a>>> {
    let mut tc_positions: HashMap<String, usize> = HashMap::with_capacity(tool_calls.len());
    for (pos, tc) in tool_calls.iter().enumerate() {
        let id = json_id_of(tc)?;
        if id.is_empty() || tc_positions.insert(id, pos).is_some() {
            return None;
        }
    }

    let mut seen_result_ids: HashSet<String> = HashSet::new();
    let mut by_tc_pos: Vec<Option<JsonToolItem<'a>>> =
        (0..tool_calls.len()).map(|_| None).collect();

    for (offset, m) in messages[block_start..=block_end].iter().enumerate() {
        if json_is_list_of_outputs(m) {
            let arr = m.get("content")?.as_array()?;
            for entry in arr {
                let eid = json_id_of(entry)?;
                if eid.is_empty() || !seen_result_ids.insert(eid.clone()) {
                    return None;
                }
                let &pos = tc_positions.get(&eid)?;
                by_tc_pos[pos] = Some(JsonToolItem::OutputEntry(entry));
            }
        } else {
            let id = json_id_of(m)?;
            if id.is_empty() || !seen_result_ids.insert(id.clone()) {
                return None;
            }
            let &pos = tc_positions.get(&id)?;
            by_tc_pos[pos] = Some(JsonToolItem::Message(block_start + offset));
        }
    }

    let mut out = Vec::with_capacity(seen_result_ids.len());
    out.extend(by_tc_pos.into_iter().flatten());
    Some(out)
}
