// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use dynamo_protocols::types::{ChatCompletionRequestMessage, CreateChatCompletionRequest};
use dynamo_renderer::glm54::{GLM53_CHAT_TEMPLATE, GLM54_CHAT_TEMPLATE, Glm54Formatter};
use dynamo_renderer::{
    ChatTemplate, ContextMixins, OAIChatLikeRequest, OAIPromptFormatter, PromptFormatter,
    PromptRenderError, may_be_fix_tool_schema,
};
use minijinja::value::Value;
use serde_json::{Value as JsonValue, json};

/// Typed request wrapper exposing `typed_messages()`, `tools()`, `tool_choice()`,
/// `chat_template_args()`, and `add_generation_prompt`.
struct TypedRequest {
    inner: CreateChatCompletionRequest,
    add_generation_prompt: bool,
    chat_template_args: Option<HashMap<String, JsonValue>>,
    /// When `false`, forces `typed_messages()` to return `None` to test the JSON fallback path.
    expose_typed: bool,
}

impl TypedRequest {
    fn from_json(body: JsonValue) -> Self {
        let inner: CreateChatCompletionRequest =
            serde_json::from_value(body).expect("valid CreateChatCompletionRequest");
        Self {
            inner,
            add_generation_prompt: true,
            chat_template_args: None,
            expose_typed: true,
        }
    }

    fn with_add_generation_prompt(mut self, v: bool) -> Self {
        self.add_generation_prompt = v;
        self
    }

    fn with_args(mut self, args: JsonValue) -> Self {
        let map: HashMap<String, JsonValue> = serde_json::from_value(args).unwrap();
        self.chat_template_args = Some(map);
        self
    }

    fn without_typed(mut self) -> Self {
        self.expose_typed = false;
        self
    }
}

impl OAIChatLikeRequest for TypedRequest {
    fn model(&self) -> String {
        self.inner.model.clone()
    }

    fn messages(&self) -> Value {
        let json = serde_json::to_value(&self.inner.messages).unwrap();
        Value::from_serialize(&json)
    }

    fn typed_messages(&self) -> Option<&[ChatCompletionRequestMessage]> {
        if self.expose_typed {
            Some(&self.inner.messages)
        } else {
            None
        }
    }

    fn tools(&self) -> Option<Value> {
        self.inner
            .tools
            .as_ref()
            .and_then(|t| may_be_fix_tool_schema(serde_json::to_value(t).unwrap()))
    }

    fn tool_choice(&self) -> Option<Value> {
        self.inner.tool_choice.as_ref().map(Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, JsonValue>> {
        self.chat_template_args.as_ref()
    }
}

/// Raw JSON request wrapper for testing non-OpenAI/GLM-specific JSON shapes
/// (`tool_reference`, `list_of_outputs`, bare `tool_calls`, `id` fallback, etc.).
struct RawJsonRequest {
    messages: JsonValue,
    tools: Option<JsonValue>,
    tool_choice: Option<JsonValue>,
    add_generation_prompt: bool,
    chat_template_args: Option<HashMap<String, JsonValue>>,
}

impl RawJsonRequest {
    fn new(messages: JsonValue) -> Self {
        Self {
            messages,
            tools: None,
            tool_choice: None,
            add_generation_prompt: true,
            chat_template_args: None,
        }
    }

    fn with_tools(mut self, tools: JsonValue) -> Self {
        self.tools = Some(tools);
        self
    }

    fn with_args(mut self, args: JsonValue) -> Self {
        self.chat_template_args = Some(serde_json::from_value(args).unwrap());
        self
    }
}

impl OAIChatLikeRequest for RawJsonRequest {
    fn model(&self) -> String {
        "zai-org/GLM-5.4".to_string()
    }

    fn messages(&self) -> Value {
        Value::from_serialize(&self.messages)
    }

    fn tools(&self) -> Option<Value> {
        self.tools.as_ref().map(Value::from_serialize)
    }

    fn tool_choice(&self) -> Option<Value> {
        self.tool_choice.as_ref().map(Value::from_serialize)
    }

    fn should_add_generation_prompt(&self) -> bool {
        self.add_generation_prompt
    }

    fn chat_template_args(&self) -> Option<&HashMap<String, JsonValue>> {
        self.chat_template_args.as_ref()
    }
}

fn glm54_chat_template_config() -> ChatTemplate {
    serde_json::from_value(json!({
        "eos_token": "<|endoftext|>",
        "chat_template": GLM54_CHAT_TEMPLATE,
    }))
    .unwrap()
}

fn glm53_chat_template_config() -> ChatTemplate {
    serde_json::from_value(json!({
        "eos_token": "<|endoftext|>",
        "chat_template": GLM53_CHAT_TEMPLATE,
    }))
    .unwrap()
}

fn build_pair_for(
    make_config: impl Fn() -> ChatTemplate,
    exclude_tools_when_tool_choice_none: bool,
) -> (Arc<dyn OAIPromptFormatter>, Arc<dyn OAIPromptFormatter>) {
    let PromptFormatter::OAI(native) = PromptFormatter::from_parts(
        make_config(),
        ContextMixins::default(),
        exclude_tools_when_tool_choice_none,
    )
    .unwrap();
    let PromptFormatter::OAI(jinja) = PromptFormatter::from_parts_jinja(
        make_config(),
        ContextMixins::default(),
        exclude_tools_when_tool_choice_none,
    )
    .unwrap();
    (native, jinja)
}

fn build_pair(
    exclude_tools_when_tool_choice_none: bool,
) -> (Arc<dyn OAIPromptFormatter>, Arc<dyn OAIPromptFormatter>) {
    build_pair_for(
        glm54_chat_template_config,
        exclude_tools_when_tool_choice_none,
    )
}

fn assert_parity_typed_variant(
    variant: &str,
    make_config: impl Fn() -> ChatTemplate,
    name: &str,
    req: &TypedRequest,
    exclude_tools_when_none: bool,
) {
    let (native, jinja) = build_pair_for(make_config, exclude_tools_when_none);
    assert!(
        native.handles_tool_call_arg_normalization(),
        "PromptFormatter::from_parts must auto-dispatch {variant} to Glm54Formatter"
    );
    assert!(!jinja.handles_tool_call_arg_normalization());

    let expected = jinja
        .render(req)
        .unwrap_or_else(|e| panic!("[{variant}:{name}] jinja render failed: {e:#}"));
    let actual_fast = native
        .render(req)
        .unwrap_or_else(|e| panic!("[{variant}:{name}] native fast-path render failed: {e:#}"));
    assert_eq!(
        actual_fast, expected,
        "[{variant}:{name}] native fast-path mismatch vs MiniJinja"
    );

    let req_json_fallback = TypedRequest {
        inner: req.inner.clone(),
        add_generation_prompt: req.add_generation_prompt,
        chat_template_args: req.chat_template_args.clone(),
        expose_typed: false,
    };
    let actual_fallback = native
        .render(&req_json_fallback)
        .unwrap_or_else(|e| panic!("[{variant}:{name}] native JSON-fallback render failed: {e:#}"));
    assert_eq!(
        actual_fallback, expected,
        "[{variant}:{name}] native JSON-fallback mismatch vs MiniJinja"
    );
}

fn assert_parity_typed(name: &str, req: TypedRequest, exclude_tools_when_none: bool) {
    assert_parity_typed_variant(
        "glm54",
        glm54_chat_template_config,
        name,
        &req,
        exclude_tools_when_none,
    );
    assert_parity_typed_variant(
        "glm53",
        glm53_chat_template_config,
        name,
        &req,
        exclude_tools_when_none,
    );
}

fn assert_parity_raw_variant(
    variant: &str,
    make_config: impl Fn() -> ChatTemplate,
    name: &str,
    req: &RawJsonRequest,
    exclude_tools_when_none: bool,
) {
    let (native, jinja) = build_pair_for(make_config, exclude_tools_when_none);
    let expected = jinja
        .render(req)
        .unwrap_or_else(|e| panic!("[{variant}:{name}] jinja render failed: {e:#}"));
    let actual = native
        .render(req)
        .unwrap_or_else(|e| panic!("[{variant}:{name}] native raw render failed: {e:#}"));
    assert_eq!(
        actual, expected,
        "[{variant}:{name}] native raw mismatch vs MiniJinja"
    );
}

fn assert_parity_raw(name: &str, req: RawJsonRequest, exclude_tools_when_none: bool) {
    assert_parity_raw_variant(
        "glm54",
        glm54_chat_template_config,
        name,
        &req,
        exclude_tools_when_none,
    );
    assert_parity_raw_variant(
        "glm53",
        glm53_chat_template_config,
        name,
        &req,
        exclude_tools_when_none,
    );
}

fn sample_tools() -> JsonValue {
    json!([
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from disk with UTF-8 / 中文 & <xml> chars",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"}
                    },
                    "required": ["path"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "run_shell",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cmd": {"type": "string"},
                        "timeout_s": {"type": "number"},
                        "env": {"type": "object"}
                    },
                    "required": ["cmd"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "search_code",
                "description": "Ripgrep search across repository",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "globs": {"type": "array", "items": {"type": "string"}}
                    },
                    "required": ["pattern"]
                }
            }
        }
    ])
}

#[test]
fn auto_dispatch_matches_exact_template_only() {
    for (label, cfg, template_src) in [
        ("glm54", glm54_chat_template_config(), GLM54_CHAT_TEMPLATE),
        ("glm53", glm53_chat_template_config(), GLM53_CHAT_TEMPLATE),
    ] {
        let PromptFormatter::OAI(matched) =
            PromptFormatter::from_parts(cfg, ContextMixins::default(), true).unwrap();
        assert!(
            matched.handles_tool_call_arg_normalization(),
            "{label} must auto-dispatch"
        );
        assert!(matched.supports_add_generation_prompt());

        // Any 1-byte modification must fall back to MiniJinja.
        let modified = format!("{template_src}\n");
        let modified_cfg: ChatTemplate = serde_json::from_value(json!({
            "eos_token": "<|endoftext|>",
            "chat_template": modified,
        }))
        .unwrap();
        let PromptFormatter::OAI(fallback) =
            PromptFormatter::from_parts(modified_cfg, ContextMixins::default(), true).unwrap();
        assert!(
            !fallback.handles_tool_call_arg_normalization(),
            "{label} modified template must fall back to MiniJinja"
        );
    }

    // Verify GLM-5.3 emits text-only multimodal reminders (not GLM-5.4 media tokens).
    let (glm53_native, glm53_jinja) = build_pair_for(glm53_chat_template_config, true);
    let media_req = TypedRequest::from_json(json!({
        "model": "zai-org/GLM-5.3",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "See: "},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                {"type": "video_url", "video_url": {"url": "https://example.com/b.mp4"}},
                {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
            ]
        }]
    }));
    let out = glm53_native.render(&media_req).unwrap();
    let expected = glm53_jinja.render(&media_req).unwrap();
    assert_eq!(out, expected);
    assert!(out.contains("<reminder>You are unable to process this image"));
    assert!(out.contains("<reminder>You are unable to process this video"));
    assert!(out.contains("<reminder>You are unable to process this audio"));
    assert!(!out.contains("<|begin_of_image|>"));

    // Verify case-sensitive tool-call ID reordering (`call_A` vs `call_a`) and partial subset
    // match MiniJinja byte-for-byte on both GLM-5.4 and GLM-5.3.
    assert_parity_typed(
        "glm53_case_sensitive_and_partial_tool_sort",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.3",
            "tools": sample_tools(),
            "messages": [
                {"role": "user", "content": "Run tools"},
                {
                    "role": "assistant",
                    "reasoning_content": "Checking both.",
                    "tool_calls": [
                        {"id": "call_A", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"A.rs\"}"}},
                        {"id": "call_a", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a.rs\"}"}},
                        {"id": "call_B", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"B.rs\"}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "call_B", "content": "res_B"},
                {"role": "tool", "tool_call_id": "call_a", "content": "res_a"}
            ]
        })),
        true,
    );

    // Verify all 7 media part types across user & tool messages match MiniJinja on both GLM-5.4 and GLM-5.3.
    assert_parity_raw(
        "glm53_all_7_media_types_user_and_tool",
        RawJsonRequest::new(json!([
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "prefix "},
                    {"type": "image", "image": "x"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/1.png"}},
                    {"type": "video", "video": "y"},
                    {"type": "video_url", "video_url": {"url": "https://example.com/2.mp4"}},
                    {"type": "audio", "audio": "z"},
                    {"type": "audio_url", "audio_url": {"url": "https://example.com/3.wav"}},
                    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
                    {"type": "text", "text": " suffix"}
                ]
            },
            {
                "role": "tool",
                "tool_call_id": "t1",
                "content": [
                    {"type": "text", "text": "tool "},
                    {"type": "image_url", "image_url": {"url": "https://example.com/t.png"}},
                    {"type": "video_url", "video_url": {"url": "https://example.com/t.mp4"}},
                    {"type": "audio_url", "audio_url": {"url": "https://example.com/t.wav"}}
                ]
            }
        ])),
        true,
    );
}

#[test]
fn differential_55_plus_edge_cases() {
    // 1-2: Minimal user message, add_generation_prompt true / false
    assert_parity_typed(
        "01_basic_user_gen_true",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [{"role": "user", "content": "Hello!"}]
        })),
        true,
    );
    assert_parity_typed(
        "02_basic_user_gen_false",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [{"role": "user", "content": "Hello!"}]
        }))
        .with_add_generation_prompt(false),
        true,
    );

    // 3-12: All reasoning_effort values
    for (idx, effort) in [
        json!("low"),
        json!("high"),
        json!("max"),
        json!("medium"),
        json!("none"),
        json!("minimal"),
        json!("xhigh"),
        json!("LOW"),
        json!(null),
        json!(42),
    ]
    .into_iter()
    .enumerate()
    {
        assert_parity_typed(
            &format!("03_effort_{idx}"),
            TypedRequest::from_json(json!({
                "model": "zai-org/GLM-5.4",
                "messages": [{"role": "user", "content": "Hi"}]
            }))
            .with_args(json!({"reasoning_effort": effort})),
            true,
        );
    }

    // 13-18: clear_thinking truthiness and last_user_index boundary
    let multi_turn_think = json!({
        "model": "zai-org/GLM-5.4",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "Answer 1", "reasoning_content": "Thought 1"},
            {"role": "user", "content": "Turn 2"},
            {"role": "assistant", "content": "Answer 2", "reasoning_content": "Thought 2"},
            {"role": "assistant", "content": "Followup", "reasoning_content": "Thought 3"}
        ]
    });
    for (idx, ct) in [
        json!(false),
        json!(true),
        json!(0),
        json!(1),
        json!(""),
        json!("yes"),
    ]
    .into_iter()
    .enumerate()
    {
        assert_parity_typed(
            &format!("13_clear_thinking_{idx}"),
            TypedRequest::from_json(multi_turn_think.clone())
                .with_args(json!({"clear_thinking": ct})),
            true,
        );
    }

    // 19: clear_thinking=true with NO user message (last_user_index == -1)
    assert_parity_typed(
        "19_clear_thinking_no_user",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "system", "content": "Sys"},
                {"role": "assistant", "content": "A", "reasoning_content": "Keep me!"}
            ]
        }))
        .with_args(json!({"clear_thinking": true})),
        true,
    );

    // 20-26: Embedded <think> / </think> parsing & whitespace stripping edge cases
    for (name, content, reasoning) in [
        (
            "20_embedded_simple",
            json!("<think>plan</think>  result  \n"),
            None,
        ),
        (
            "21_embedded_no_open",
            json!("orphan thought</think>answer"),
            None,
        ),
        (
            "22_embedded_multi_open",
            json!("pre<think>a<think>inner</think>tail"),
            None,
        ),
        (
            "23_embedded_multi_close",
            json!("<think>r1</think>mid</think>final"),
            None,
        ),
        (
            "24_embedded_ws_only_after",
            json!("<think>r</think>   \n\t\r  "),
            None,
        ),
        (
            "25_python_strip_chars",
            json!("\u{001c}\u{001d}\u{001e}\u{001f}\u{00a0}hi\u{2003}\u{000b}\u{000c}"),
            None,
        ),
        (
            "26_explicit_empty_reasoning_suppresses_think_split",
            json!("<think>literal</think>body"),
            Some(json!("")),
        ),
    ] {
        let mut msg = json!({"role": "assistant", "content": content});
        if let Some(r) = reasoning {
            msg["reasoning_content"] = r;
        }
        assert_parity_typed(
            name,
            TypedRequest::from_json(json!({
                "model": "zai-org/GLM-5.4",
                "messages": [
                    {"role": "user", "content": "go"},
                    msg
                ]
            })),
            true,
        );
    }

    // 27: Assistant with None content, ReasoningContent::Segments, and array content
    assert_parity_typed(
        "27_assistant_none_and_segments",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": null},
                {"role": "assistant", "content": "<think>from content</think>ok", "reasoning_content": ["seg1", "seg2"]},
                {"role": "assistant", "content": [{"type": "text", "text": "line1"}, {"type": "text", "text": "line2"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "ok"}, {"type": "refusal", "refusal": "nope"}]}
            ]
        })),
        true,
    );

    // 28: Multiple system messages (leading + mid + trailing + array content)
    assert_parity_typed(
        "28_system_variants",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "system", "content": "S1"},
                {"role": "system", "content": [{"type": "text", "text": "S2a"}, {"type": "text", "text": "S2b"}]},
                {"role": "user", "content": "U1"},
                {"role": "system", "content": "Mid-system"},
                {"role": "assistant", "content": "A1"},
                {"role": "system", "content": ""}
            ]
        })),
        true,
    );

    // 29-31: User multimodal content arrays
    assert_parity_typed(
        "29_user_text_only_array",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Part 1"},
                    {"type": "text", "text": "Part 2"},
                    {"type": "text", "text": "Part 3"}
                ]
            }]
        })),
        true,
    );
    assert_parity_typed(
        "30_user_mixed_multimodal",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Look at "},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    {"type": "text", "text": " and "},
                    {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}},
                    {"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}},
                    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
                    {"type": "text", "text": "!"}
                ]
            }]
        })),
        true,
    );
    assert_parity_typed(
        "31_user_empty_array",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [{"role": "user", "content": []}]
        })),
        true,
    );

    // 32-35: Tools header, tool_choice=none, exclude_tools true/false, empty tools
    assert_parity_typed(
        "32_tools_present",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "tools": sample_tools(),
            "messages": [{"role": "user", "content": "Help"}]
        })),
        true,
    );
    assert_parity_typed(
        "33_tools_choice_none_exclude_true",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "tools": sample_tools(),
            "tool_choice": "none",
            "messages": [{"role": "user", "content": "Help"}]
        })),
        true,
    );
    assert_parity_typed(
        "34_tools_choice_none_exclude_false",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "tools": sample_tools(),
            "tool_choice": "none",
            "messages": [{"role": "user", "content": "Help"}]
        })),
        false,
    );
    assert_parity_typed(
        "35_tools_empty_array",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "tools": [],
            "messages": [{"role": "user", "content": "Help"}]
        })),
        true,
    );

    // 36-38: Tool call argument types (strings, escapes, numbers, floats, bool, null, nested, duplicate keys, empty)
    assert_parity_typed(
        "36_tool_call_arg_types",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "tools": sample_tools(),
            "messages": [
                {"role": "user", "content": "Run"},
                {
                    "role": "assistant",
                    "reasoning_content": "calling tools",
                    "content": "Running now",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "run_shell",
                                "arguments": "{\"cmd\": \"echo 'a' && <tag> & \\\"q\\\"\\nline2 中文\", \"int\": -42, \"zero\": 0, \"f1\": 1.0, \"f2\": 1.5, \"sci\": 1e5, \"b_t\": true, \"b_f\": false, \"nil\": null, \"arr\": [1, \"two\", {\"k\": \"v\"}], \"obj\": {\"x\": [true, null], \"y\": \"z\"}}"
                            }
                        },
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": "{}"
                            }
                        },
                        {
                            "id": "call_3",
                            "type": "function",
                            "function": {
                                "name": "search_code",
                                "arguments": "{\"a\": 1, \"b\": \"first\", \"a\": 2}"
                            }
                        }
                    ]
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "out1"},
                {"role": "tool", "tool_call_id": "call_2", "content": "out2"},
                {"role": "tool", "tool_call_id": "call_3", "content": "out3"}
            ]
        })),
        true,
    );

    // 37-46: Tool response sorting & non-sortable edge cases
    // 37: Reversed order (3 tools)
    assert_parity_typed(
        "37_tool_sort_reversed",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"i\":1}"}},
                        {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{\"i\":2}"}},
                        {"id": "c3", "type": "function", "function": {"name": "f", "arguments": "{\"i\":3}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "c3", "content": "R3"},
                {"role": "tool", "tool_call_id": "c1", "content": "R1"},
                {"role": "tool", "tool_call_id": "c2", "content": "R2"}
            ]
        })),
        true,
    );

    // 38: Partial tool responses (subset of calls answered, out of order)
    assert_parity_typed(
        "38_tool_sort_partial_subset",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                        {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                        {"id": "c3", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "c3", "content": "R3"},
                {"role": "tool", "tool_call_id": "c1", "content": "R1"}
            ]
        })),
        true,
    );

    // 39: Duplicate tool result ID -> cannot sort
    assert_parity_typed(
        "39_tool_nosort_dup_result_id",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                        {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "c2", "content": "R2a"},
                {"role": "tool", "tool_call_id": "c2", "content": "R2b"},
                {"role": "tool", "tool_call_id": "c1", "content": "R1"}
            ]
        })),
        true,
    );

    // 40: Unknown tool result ID -> cannot sort
    assert_parity_typed(
        "40_tool_nosort_unknown_id",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                        {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "c2", "content": "R2"},
                {"role": "tool", "tool_call_id": "c_extra", "content": "RX"},
                {"role": "tool", "tool_call_id": "c1", "content": "R1"}
            ]
        })),
        true,
    );

    // 41: Empty tool result ID -> cannot sort
    assert_parity_typed(
        "41_tool_nosort_empty_result_id",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "", "content": "R_empty"},
                {"role": "tool", "tool_call_id": "c1", "content": "R1"}
            ]
        })),
        true,
    );

    // 42: Duplicate assistant tool_call ID -> cannot sort
    assert_parity_typed(
        "42_tool_nosort_dup_tc_id",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "dup", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                        {"id": "dup", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "dup", "content": "R1"}
            ]
        })),
        true,
    );

    // 43: Empty assistant tool_call ID -> cannot sort
    assert_parity_typed(
        "43_tool_nosort_empty_tc_id",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                        {"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                    ]
                },
                {"role": "tool", "tool_call_id": "c2", "content": "R2"}
            ]
        })),
        true,
    );

    // 44: Leading tool message & tool after user & tool after assistant without tool_calls
    assert_parity_typed(
        "44_tool_without_preceding_tcs",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "tool", "tool_call_id": "c0", "content": "lead"},
                {"role": "user", "content": "u"},
                {"role": "tool", "tool_call_id": "c1", "content": "after_user"},
                {"role": "assistant", "content": "no calls"},
                {"role": "tool", "tool_call_id": "c2", "content": "after_plain_asst"}
            ]
        })),
        true,
    );

    // 45: Tool responses with text-only array & multimodal content
    assert_parity_typed(
        "45_tool_multimodal_and_text_array",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "inspect"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "c1", "type": "function", "function": {"name": "shot", "arguments": "{}"}},
                        {"id": "c2", "type": "function", "function": {"name": "logs", "arguments": "{}"}}
                    ]
                },
                {
                    "role": "tool",
                    "tool_call_id": "c2",
                    "content": [
                        {"type": "text", "text": "line A"},
                        {"type": "text", "text": "line B"}
                    ]
                },
                {
                    "role": "tool",
                    "tool_call_id": "c1",
                    "content": [
                        {"type": "text", "text": "img:"},
                        {"type": "image_url", "image_url": {"url": "https://example.com/1.png"}},
                        {"type": "video_url", "video_url": {"url": "https://example.com/1.mp4"}},
                        {"type": "audio_url", "audio_url": {"url": "https://example.com/1.wav"}}
                    ]
                }
            ]
        })),
        true,
    );

    // 46: 20 parallel tool calls shuffled (exercises HashMap path)
    {
        let tcs: Vec<JsonValue> = (0..20)
            .map(|i| {
                json!({
                    "id": format!("call_{i:02}"),
                    "type": "function",
                    "function": {"name": "read_file", "arguments": format!("{{\"idx\": {i}}}")}
                })
            })
            .collect();
        let mut msgs = vec![
            json!({"role": "user", "content": "batch"}),
            json!({"role": "assistant", "tool_calls": tcs}),
        ];
        // Shuffled deterministic permutation
        for k in 0..20 {
            let idx = (k * 7 + 3) % 20;
            msgs.push(json!({
                "role": "tool",
                "tool_call_id": format!("call_{idx:02}"),
                "content": format!("content_{idx:02}")
            }));
        }
        assert_parity_typed(
            "46_twenty_parallel_tools_shuffled",
            TypedRequest::from_json(json!({
                "model": "zai-org/GLM-5.4",
                "messages": msgs
            })),
            true,
        );
    }

    // 47: Developer & Function roles (silently skipped)
    assert_parity_typed(
        "47_developer_and_function_roles",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "developer", "content": "dev instructions"},
                {"role": "user", "content": "hello"},
                {"role": "function", "name": "old_fn", "content": "legacy"}
            ]
        })),
        true,
    );

    // 48-54: Raw JSON GLM-5.4 extensions (defer_loading, strict, tool_reference, list_of_outputs, bare tool calls, id fallback)
    let deferred_tools = json!([
        {
            "type": "function",
            "function": {
                "name": "eager_tool",
                "description": "Always shown",
                "strict": true,
                "defer_loading": false,
                "parameters": {"type": "object", "properties": {}}
            }
        },
        {
            "type": "function",
            "function": {
                "name": "lazy_tool",
                "description": "Loaded via tool_reference",
                "strict": false,
                "defer_loading": true,
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
            }
        },
        {
            "name": "bare_tool",
            "description": "Bare function object without wrapper",
            "parameters": {"type": "object", "properties": {}}
        }
    ]);

    assert_parity_raw(
        "48_defer_loading_and_strict_and_bare",
        RawJsonRequest::new(json!([{"role": "user", "content": "hi"}]))
            .with_tools(deferred_tools.clone()),
        true,
    );

    assert_parity_raw(
        "49_tool_reference_response",
        RawJsonRequest::new(json!([
            {"role": "user", "content": "search tools"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "function": {"name": "tool_search", "arguments": {"q": "lazy"}}}]
            },
            {
                "role": "tool",
                "tool_call_id": "c1",
                "content": [{"type": "tool_reference", "name": "lazy_tool"}]
            }
        ]))
        .with_tools(deferred_tools.clone()),
        true,
    );

    assert_parity_raw(
        "50_list_of_outputs_sorted",
        RawJsonRequest::new(json!([
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "name": "t1", "arguments": {"x": 1}},
                    {"id": "c2", "name": "t2", "arguments": {"y": 2}}
                ]
            },
            {
                "role": "tool",
                "content": [
                    {"tool_call_id": "c2", "output": [{"type": "tool_reference", "name": "lazy_tool"}]},
                    {"id": "c1", "output": [{"type": "text", "text": "hello"}, {"type": "image"}]}
                ]
            }
        ]))
        .with_tools(deferred_tools.clone()),
        true,
    );

    assert_parity_raw(
        "51_list_of_outputs_unsorted_dup",
        RawJsonRequest::new(json!([
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "t1", "arguments": {}}},
                    {"id": "c2", "function": {"name": "t2", "arguments": {}}}
                ]
            },
            {
                "role": "tool",
                "content": [
                    {"id": "c2", "output": "res2a"},
                    {"id": "c2", "output": "res2b"}
                ]
            }
        ]))
        .with_tools(deferred_tools.clone()),
        true,
    );

    assert_parity_raw(
        "52_id_fallback_and_bare_strings_in_content",
        RawJsonRequest::new(json!([
            {"role": "user", "content": ["raw1", {"type": "text", "text": "raw2"}, {"type": "image"}]},
            {
                "role": "assistant",
                "tool_calls": [{"id": "id_a", "function": {"name": "f", "arguments": "{\"k\": 1}"}}]
            },
            {"role": "tool", "id": "id_a", "content": "via_id_field"}
        ])),
        true,
    );

    assert_parity_raw(
        "53_chat_template_args_overrides",
        RawJsonRequest::new(json!([{"role": "user", "content": "hi"}])).with_args(json!({
            "reasoning_effort": "low",
            "add_generation_prompt": false,
            "tools": deferred_tools
        })),
        true,
    );

    // 54: Numeric / boolean non-string content fallback
    assert_parity_raw(
        "54_non_string_content_display",
        RawJsonRequest::new(json!([
            {"role": "user", "content": 12345},
            {"role": "assistant", "content": true}
        ])),
        true,
    );

    // 55: Tool call with empty string arguments via TypedRequest (direct struct construction)
    {
        let req = TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "call empty"},
                {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "noop", "arguments": "{}"}
                    }]
                }
            ]
        }));
        assert_parity_typed("55_empty_object_args", req, true);
    }

    // 56: >16 tool call arguments + duplicate keys after index 16 (exercises HashMap path)
    {
        let mut pairs = Vec::new();
        for i in 0..22 {
            pairs.push(format!("\"k{i:02}\": {i}"));
        }
        pairs.push("\"k02\": \"overwritten_early\"".to_string());
        pairs.push("\"k19\": \"overwritten_late\"".to_string());
        let args = format!("{{{}}}", pairs.join(", "));
        assert_parity_typed(
            "56_many_args_with_duplicates",
            TypedRequest::from_json(json!({
                "model": "zai-org/GLM-5.4",
                "messages": [
                    {"role": "user", "content": "many"},
                    {
                        "role": "assistant",
                        "tool_calls": [{
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "big_fn", "arguments": args}
                        }]
                    }
                ]
            })),
            true,
        );
    }

    // 57: continue_final_message marker in final assistant message (JSON fallback path)
    assert_parity_raw(
        "57_continue_final_message_marker",
        RawJsonRequest::new(json!([
            {"role": "user", "content": "write haiku"},
            {"role": "assistant", "content": "An old silent pond\u{e000}DYN_CONTINUE\u{e001}"}
        ])),
        true,
    );

    // 58: clear_thinking=true across multi-step agentic tool loop before and after last_user_index
    assert_parity_typed(
        "58_clear_thinking_agentic_loop",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "tools": sample_tools(),
            "messages": [
                {"role": "user", "content": "Step 1"},
                {
                    "role": "assistant",
                    "reasoning_content": "old thought 1a",
                    "tool_calls": [{"id": "a1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"a\"}"}}]
                },
                {"role": "tool", "tool_call_id": "a1", "content": "data a"},
                {"role": "assistant", "reasoning_content": "old thought 1b", "content": "Done 1"},
                {"role": "user", "content": "Step 2"},
                {
                    "role": "assistant",
                    "reasoning_content": "keep thought 2a",
                    "tool_calls": [{"id": "b1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"b\"}"}}]
                },
                {"role": "tool", "tool_call_id": "b1", "content": "data b"},
                {"role": "assistant", "reasoning_content": "keep thought 2b", "content": "Done 2"}
            ]
        }))
        .with_args(json!({"clear_thinking": true, "reasoning_effort": "low"})),
        true,
    );

    // 59: Float & Unicode escape edge cases in tool_call arguments
    assert_parity_typed(
        "59_float_and_unicode_escape_args",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "nums"},
                {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "calc",
                            "arguments": "{\"neg_zero\": -0.0, \"zero_f\": 0.0, \"tiny\": 1e-10, \"huge\": 1e20, \"pi\": 3.141592653589793, \"cn\": \"\\u4e2d\\u6587\", \"emoji\": \"\\ud83d\\ude00\", \"slash\": \"a\\/b\\\\c\"}"
                        }
                    }]
                }
            ]
        })),
        true,
    );

    // 60: Assistant with tool_calls and reasoning_content but NO text content
    assert_parity_typed(
        "60_assistant_reasoning_and_tool_calls_only",
        TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "reasoning_content": "just thinking",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\":\"/etc/hosts\"}"}}]
                }
            ]
        })),
        true,
    );
}

#[test]
fn validation_and_error_parity() {
    let (native, jinja) = build_pair(true);

    // partial: true rejected as InvalidRequest
    let partial_req = TypedRequest::from_json(json!({
        "model": "zai-org/GLM-5.4",
        "messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "pre", "partial": true}
        ]
    }));
    let err_native = native.render(&partial_req).unwrap_err();
    let err_jinja = jinja.render(&partial_req).unwrap_err();
    assert!(matches!(
        err_native.downcast_ref::<PromptRenderError>(),
        Some(PromptRenderError::InvalidRequest(_))
    ));
    assert!(matches!(
        err_jinja.downcast_ref::<PromptRenderError>(),
        Some(PromptRenderError::InvalidRequest(_))
    ));

    // system message with non-empty tools rejected as InvalidRequest
    let sys_tools_req = TypedRequest::from_json(json!({
        "model": "zai-org/GLM-5.4",
        "messages": [
            {"role": "system", "tools": [{"name": "t"}]},
            {"role": "user", "content": "hi"}
        ]
    }));
    let err_native = native.render(&sys_tools_req).unwrap_err();
    let err_jinja = jinja.render(&sys_tools_req).unwrap_err();
    assert!(matches!(
        err_native.downcast_ref::<PromptRenderError>(),
        Some(PromptRenderError::InvalidRequest(_))
    ));
    assert!(matches!(
        err_jinja.downcast_ref::<PromptRenderError>(),
        Some(PromptRenderError::InvalidRequest(_))
    ));

    // Malformed tool_call arguments JSON returns Err on both
    for bad in ["{broken", "{} extra", "[1, 2] trailing"] {
        let bad_args_req = TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "f", "arguments": bad}
                    }]
                }
            ]
        }));
        assert!(
            native.render(&bad_args_req).is_err(),
            "native typed path must reject malformed arguments {bad:?}"
        );
        assert!(
            native.render(&bad_args_req.without_typed()).is_err(),
            "native JSON fallback path must reject malformed arguments {bad:?}"
        );
        assert!(
            jinja
                .render(&TypedRequest::from_json(json!({
                    "model": "zai-org/GLM-5.4",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "f", "arguments": bad}
                            }]
                        }
                    ]
                })))
                .is_err(),
            "jinja must reject malformed arguments {bad:?}"
        );
    }

    // Valid non-object JSON arguments substitute `{}` (matching Dynamo's
    // `normalize_tool_call_arguments` contract) on both typed and JSON fallback paths.
    let expected_empty = jinja
        .render(&TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{}"}
                    }]
                }
            ]
        })))
        .unwrap();
    for non_obj in ["null", "[1, 2, 3]", "42", "true", "\"scalar\""] {
        let req = TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "f", "arguments": non_obj}
                    }]
                }
            ]
        }));
        assert_eq!(
            native.render(&req).unwrap(),
            expected_empty,
            "typed path must substitute {{}} for non-object JSON {non_obj}"
        );
        assert_eq!(
            native.render(&req.without_typed()).unwrap(),
            expected_empty,
            "JSON fallback path must substitute {{}} for non-object JSON {non_obj}"
        );
    }
    // Also cover pre-parsed non-object JSON values on the raw JSON fallback path.
    for non_obj_val in [json!(null), json!([1, 2]), json!(42), json!(true)] {
        let raw = RawJsonRequest::new(json!([
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "f", "arguments": non_obj_val}
                }]
            }
        ]));
        assert_eq!(native.render(&raw).unwrap(), expected_empty);
    }
}

#[test]
fn large_integer_precision_preserved_in_native_typed_path() {
    let formatter = Glm54Formatter::default();
    let big_int = "123456789012345678901234567890";
    let req = TypedRequest::from_json(json!({
        "model": "zai-org/GLM-5.4",
        "messages": [
            {"role": "user", "content": "id"},
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": format!("{{\"id\": {big_int}}}")
                    }
                }]
            }
        ]
    }));
    let rendered = formatter.render(&req).unwrap();
    assert!(
        rendered.contains(&format!(
            "<arg_key>id</arg_key><arg_value>{big_int}</arg_value>"
        )),
        "expected exact 30-digit integer in rendered output, got: {rendered}"
    );
}

#[test]
fn media_message_order_tracks_reordered_tool_blocks() {
    let formatter = Glm54Formatter::default();

    // Already in order -> None
    let ordered = TypedRequest::from_json(json!({
        "model": "zai-org/GLM-5.4",
        "messages": [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "b", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "a", "content": "A"},
            {"role": "tool", "tool_call_id": "b", "content": "B"}
        ]
    }));
    assert_eq!(formatter.media_message_order(&ordered), None);

    // Swapped -> Some([0, 1, 3, 2])
    let swapped = TypedRequest::from_json(json!({
        "model": "zai-org/GLM-5.4",
        "messages": [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "b", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "tool_call_id": "a", "content": "A"}
        ]
    }));
    assert_eq!(
        formatter.media_message_order(&swapped),
        Some(vec![0, 1, 3, 2])
    );
}

/// Build a realistic multi-turn agentic tool-calling conversation targeting
/// approximately `target_tokens` tokens (~4 chars/token).
fn build_agentic_conversation(target_tokens: usize, num_tools: usize) -> TypedRequest {
    let target_bytes = target_tokens * 4;
    let tools: Vec<JsonValue> = (0..num_tools)
        .map(|i| {
            json!({
                "type": "function",
                "function": {
                    "name": format!("tool_{i}"),
                    "description": format!("Execute agent tool #{i} against the workspace repository and return structured diagnostics."),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Workspace-relative file path"},
                            "query": {"type": "string", "description": "Search pattern or command"},
                            "limit": {"type": "integer", "description": "Max returned entries"},
                            "include_hidden": {"type": "boolean"}
                        },
                        "required": ["path"]
                    }
                }
            })
        })
        .collect();

    let mut messages = vec![
        json!({
            "role": "system",
            "content": "You are an autonomous software engineering agent. Inspect files, run tests, and produce minimal verified patches.\n".repeat(40)
        }),
        json!({
            "role": "user",
            "content": "Investigate latency regressions across the inference frontend and propose fixes backed by benchmarks."
        }),
    ];

    let code_chunk = "pub fn process_batch_entry(idx: usize, key: &str, payload: &[u8]) -> Result<usize, Error> {\n    let mut total = 0usize;\n    for chunk in payload.chunks(64) {\n        total = total.wrapping_add(chunk.len() ^ idx);\n    }\n    Ok(total + key.len())\n}\n";
    let mut approx_bytes: usize = 5000;
    let mut turn: usize = 0;

    while approx_bytes < target_bytes {
        let calls_in_turn = (turn % 5) + 2; // 2..=6 parallel tool calls per turn
        let mut tcs = Vec::with_capacity(calls_in_turn);
        for c in 0..calls_in_turn {
            let id = format!("call_{turn}_{c}");
            let tool_name = format!("tool_{}", (turn + c) % num_tools);
            let args = format!(
                "{{\"path\": \"src/module_{turn}/file_{c}.rs\", \"query\": \"fn process_{c}\", \"limit\": {}, \"include_hidden\": false}}",
                (c + 1) * 10
            );
            approx_bytes += args.len() + 40;
            tcs.push(json!({
                "id": id,
                "type": "function",
                "function": {"name": tool_name, "arguments": args}
            }));
        }

        let reasoning = format!(
            "Turn {turn}: analyzing module_{turn} call graph and checking {calls_in_turn} files in parallel to trace hot paths."
        );
        approx_bytes += reasoning.len() + 64;
        messages.push(json!({
            "role": "assistant",
            "reasoning_content": reasoning,
            "content": format!("Inspecting {calls_in_turn} files for step {turn}."),
            "tool_calls": tcs
        }));

        // Emit tool results in reverse order to exercise tool-result sorting every turn!
        for c in (0..calls_in_turn).rev() {
            let repeats = if target_tokens >= 100_000 { 18 } else { 6 };
            let mut body = String::with_capacity(code_chunk.len() * repeats + 64);
            body.push_str(&format!("// file src/module_{turn}/file_{c}.rs\n"));
            for _ in 0..repeats {
                body.push_str(code_chunk);
            }
            approx_bytes += body.len();
            messages.push(json!({
                "role": "tool",
                "tool_call_id": format!("call_{turn}_{c}"),
                "content": body
            }));
        }

        if turn % 6 == 5 {
            messages.push(json!({
                "role": "user",
                "content": format!("Continue with phase {} and check edge cases.", turn / 6 + 1)
            }));
            approx_bytes += 60;
        }
        turn += 1;
    }

    TypedRequest::from_json(json!({
        "model": "zai-org/GLM-5.4",
        "tools": tools,
        "messages": messages
    }))
    .with_args(json!({"reasoning_effort": "high", "clear_thinking": false}))
}

#[test]
fn differential_large_100k_and_500k_conversations() {
    let (native, jinja) = build_pair(true);
    for target_tokens in [10_000usize, 100_000usize, 500_000usize] {
        let req = build_agentic_conversation(target_tokens, 16);
        let expected = jinja.render(&req).unwrap();
        let actual = native.render(&req).unwrap();
        assert_eq!(
            actual.len(),
            expected.len(),
            "length mismatch at {target_tokens} tokens"
        );
        assert_eq!(actual, expected, "byte mismatch at {target_tokens} tokens");
    }
}

/// CPU benchmark comparing MiniJinja (`HfTokenizerConfigJsonFormatter`),
/// `NormalizedArgsRequest`-style pre-serialization + MiniJinja, and native `Glm54Formatter`
/// on 10k, 100k, and 500k token multi-turn tool-calling histories.
///
/// Run with:
/// `cargo test --release -p dynamo-renderer --test glm54_differential bench_glm54 -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_glm54_10k_100k_500k() {
    let (native, jinja) = build_pair(true);

    println!(
        "\n{:<10} {:>8} {:>10} {:>12} {:>14} {:>12} {:>10} {:>10}",
        "Scale",
        "Msgs",
        "OutBytes",
        "Jinja(ms)",
        "Norm+Jinja",
        "Native(ms)",
        "Speedup",
        "NormSpdup"
    );

    for &(label, tokens, iters) in &[
        ("10k tok", 10_000usize, 40usize),
        ("100k tok", 100_000usize, 15usize),
        ("500k tok", 500_000usize, 5usize),
    ] {
        let req = build_agentic_conversation(tokens, 16);
        let n_msgs = req.inner.messages.len();

        // Warmup + verify byte-for-byte equality
        let j_out = jinja.render(&req).unwrap();
        let n_out = native.render(&req).unwrap();
        assert_eq!(j_out, n_out);
        let out_bytes = n_out.len();

        // 1. MiniJinja alone (HfTokenizerConfigJsonFormatter)
        let t0 = Instant::now();
        for _ in 0..iters {
            let s = jinja.render(&req).unwrap();
            std::hint::black_box(s.len());
        }
        let jinja_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // 2. Simulating dynamo's NormalizedArgsRequest + MiniJinja (what prod actually runs!)
        let t1 = Instant::now();
        for _ in 0..iters {
            let mut json_msgs = serde_json::to_value(&req.inner.messages).unwrap();
            // Simulate parse_args_object pass in NormalizedArgsRequest
            if let Some(arr) = json_msgs.as_array_mut() {
                for m in arr {
                    if let Some(tcs) = m.get_mut("tool_calls").and_then(JsonValue::as_array_mut) {
                        for tc in tcs {
                            if let Some(f) =
                                tc.get_mut("function").and_then(JsonValue::as_object_mut)
                                && let Some(s) = f.get("arguments").and_then(JsonValue::as_str)
                                && let Ok(parsed) = serde_json::from_str::<JsonValue>(s)
                            {
                                f.insert("arguments".to_string(), parsed);
                            }
                        }
                    }
                }
            }
            let raw = RawJsonRequest {
                messages: json_msgs,
                tools: req
                    .inner
                    .tools
                    .as_ref()
                    .map(|t| serde_json::to_value(t).unwrap()),
                tool_choice: None,
                add_generation_prompt: req.add_generation_prompt,
                chat_template_args: req.chat_template_args.clone(),
            };
            let s = jinja.render(&raw).unwrap();
            std::hint::black_box(s.len());
        }
        let norm_jinja_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        // 3. Native Glm54Formatter (direct typed_messages)
        let t2 = Instant::now();
        for _ in 0..iters {
            let s = native.render(&req).unwrap();
            std::hint::black_box(s.len());
        }
        let native_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        println!(
            "{:<10} {:>8} {:>10} {:>11.3}ms {:>12.3}ms {:>11.3}ms {:>9.1}x {:>9.1}x",
            label,
            n_msgs,
            out_bytes,
            jinja_ms,
            norm_jinja_ms,
            native_ms,
            jinja_ms / native_ms,
            norm_jinja_ms / native_ms,
        );
    }

    // High-turn / high-fanout agentic trajectory (smaller per-tool outputs, 12 parallel tool calls/turn)
    // to isolate O(B^2 + T^2) Jinja tool-sorting macro overhead vs JSON/MiniJinja serialization overhead.
    println!("\nHigh-turn / high-fanout (12 parallel tool calls/turn, 64 tools):");
    println!(
        "{:<14} {:>8} {:>10} {:>12} {:>14} {:>12} {:>10} {:>10}",
        "Scale",
        "Msgs",
        "OutBytes",
        "Jinja(ms)",
        "Norm+Jinja",
        "Native(ms)",
        "Speedup",
        "NormSpdup"
    );

    for &(label, turns, calls_per_turn, iters) in &[
        ("100k hi-turn", 40usize, 12usize, 10usize),
        ("500k hi-turn", 120usize, 12usize, 3usize),
    ] {
        let tools: Vec<JsonValue> = (0..64)
            .map(|i| {
                json!({
                    "type": "function",
                    "function": {
                        "name": format!("agent_tool_{i}"),
                        "description": format!("Agent tool #{i} for repository inspection and editing."),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "pattern": {"type": "string"},
                                "line": {"type": "integer"}
                            },
                            "required": ["path"]
                        }
                    }
                })
            })
            .collect();
        let mut messages = vec![
            json!({"role": "system", "content": "System prompt instructions.\n".repeat(30)}),
            json!({"role": "user", "content": "Fix the bug across all modules."}),
        ];
        let body_unit = "fn handle(x: usize) -> usize { x.wrapping_mul(31) ^ 0x5a5a }\n".repeat(12);
        for t in 0..turns {
            let tcs: Vec<JsonValue> = (0..calls_per_turn)
                .map(|c| {
                    json!({
                        "id": format!("tc_{t}_{c}"),
                        "type": "function",
                        "function": {
                            "name": format!("agent_tool_{}", (t + c) % 64),
                            "arguments": format!("{{\"path\": \"src/m{t}/f{c}.rs\", \"pattern\": \"handle\", \"line\": {}}}", c * 10)
                        }
                    })
                })
                .collect();
            messages.push(json!({
                "role": "assistant",
                "reasoning_content": format!("Step {t}: inspecting {calls_per_turn} files in parallel."),
                "tool_calls": tcs
            }));
            for c in (0..calls_per_turn).rev() {
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": format!("tc_{t}_{c}"),
                    "content": body_unit
                }));
            }
        }
        let req = TypedRequest::from_json(json!({
            "model": "zai-org/GLM-5.4",
            "tools": tools,
            "messages": messages
        }))
        .with_args(json!({"reasoning_effort": "max", "clear_thinking": false}));

        let j_out = jinja.render(&req).unwrap();
        let n_out = native.render(&req).unwrap();
        assert_eq!(j_out, n_out);

        let t0 = Instant::now();
        for _ in 0..iters {
            let s = jinja.render(&req).unwrap();
            std::hint::black_box(s.len());
        }
        let jinja_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t1 = Instant::now();
        for _ in 0..iters {
            let mut json_msgs = serde_json::to_value(&req.inner.messages).unwrap();
            if let Some(arr) = json_msgs.as_array_mut() {
                for m in arr {
                    if let Some(tcs) = m.get_mut("tool_calls").and_then(JsonValue::as_array_mut) {
                        for tc in tcs {
                            if let Some(f) =
                                tc.get_mut("function").and_then(JsonValue::as_object_mut)
                                && let Some(s) = f.get("arguments").and_then(JsonValue::as_str)
                                && let Ok(parsed) = serde_json::from_str::<JsonValue>(s)
                            {
                                f.insert("arguments".to_string(), parsed);
                            }
                        }
                    }
                }
            }
            let raw = RawJsonRequest {
                messages: json_msgs,
                tools: req
                    .inner
                    .tools
                    .as_ref()
                    .map(|t| serde_json::to_value(t).unwrap()),
                tool_choice: None,
                add_generation_prompt: req.add_generation_prompt,
                chat_template_args: req.chat_template_args.clone(),
            };
            let s = jinja.render(&raw).unwrap();
            std::hint::black_box(s.len());
        }
        let norm_jinja_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        let t2 = Instant::now();
        for _ in 0..iters {
            let s = native.render(&req).unwrap();
            std::hint::black_box(s.len());
        }
        let native_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;

        println!(
            "{:<14} {:>8} {:>10} {:>11.3}ms {:>12.3}ms {:>11.3}ms {:>9.1}x {:>9.1}x",
            label,
            req.inner.messages.len(),
            n_out.len(),
            jinja_ms,
            norm_jinja_ms,
            native_ms,
            jinja_ms / native_ms,
            norm_jinja_ms / native_ms,
        );
    }
}
