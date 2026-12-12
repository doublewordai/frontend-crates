// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Private serialization model for the xgrammar formats used by v2 builders.

use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::Value;

#[derive(Debug, Clone)]
pub(crate) struct StructuralTag {
    pub format: Format,
}

impl Serialize for StructuralTag {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("type", "structural_tag")?;
        map.serialize_entry("format", &self.format)?;
        map.end()
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum Format {
    ConstString(ConstStringFormat),
    Tag(TagFormat),
    TriggeredTags(TriggeredTagsFormat),
    TagsWithSeparator(TagsWithSeparatorFormat),
    Sequence(SequenceFormat),
    JsonSchema(JsonSchemaFormat),
    AnyText(AnyTextFormat),
    Or(OrFormat),
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct ConstStringFormat {
    pub value: String,
}

#[derive(Debug, Clone)]
pub(crate) struct TagFormat {
    pub begin: String,
    pub content: Box<Format>,
    pub end: String,
}

impl Serialize for TagFormat {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(4))?;
        map.serialize_entry("type", "tag")?;
        map.serialize_entry("begin", &self.begin)?;
        map.serialize_entry("content", &self.content)?;
        map.serialize_entry("end", &self.end)?;
        map.end()
    }
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct TriggeredTagsFormat {
    pub triggers: Vec<String>,
    pub tags: Vec<TagFormat>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub excludes: Vec<String>,
    pub at_least_one: bool,
    pub stop_after_first: bool,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct TagsWithSeparatorFormat {
    pub tags: Vec<TagFormat>,
    pub separator: String,
    pub at_least_one: bool,
    pub stop_after_first: bool,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct SequenceFormat {
    pub elements: Vec<Format>,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum JsonSchemaStyle {
    Json,
    QwenXml,
    DeepseekXml,
    #[serde(rename = "deepseek_v4_1_xml")]
    DeepseekV41Xml,
    GlmXml,
    MinimaxM3Xml,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct JsonSchemaFormat {
    pub json_schema: Value,
    pub style: JsonSchemaStyle,
    #[serde(skip_serializing_if = "is_false")]
    pub any_order: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_whitespace_cnt: Option<usize>,
    /// Substrings that must not occur inside string values.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub excludes: Vec<String>,
}

fn is_false(value: &bool) -> bool {
    !value
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct AnyTextFormat {
    pub excludes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub(crate) struct OrFormat {
    pub elements: Vec<Format>,
}

/// Reserve DSML closing-control prefixes (`</｜`) in tool-argument strings for both
/// DeepSeek V4 (`deepseek_xml`) and V4.1 (`deepseek_v4_1_xml`). A final-response
/// JSON schema has `Json` style and must not inherit this restriction. A tool schema
/// that declares `minLength`/`maxLength` stays unguarded: XGrammar drops those bounds
/// while `excludes` is active (mlc-ai/xgrammar#912).
pub(super) fn reserve_v41_closing_prefix(format: &mut Format) {
    match format {
        Format::JsonSchema(schema) => {
            if matches!(
                schema.style,
                JsonSchemaStyle::DeepseekV41Xml | JsonSchemaStyle::DeepseekXml
            ) && !declares_length_bounds(&schema.json_schema)
            {
                schema.excludes.push("</｜".to_string());
            }
        }
        Format::Tag(tag) => reserve_v41_closing_prefix(&mut tag.content),
        Format::TriggeredTags(tags) => {
            for tag in &mut tags.tags {
                reserve_v41_closing_prefix(&mut tag.content);
            }
        }
        Format::TagsWithSeparator(tags) => {
            for tag in &mut tags.tags {
                reserve_v41_closing_prefix(&mut tag.content);
            }
        }
        Format::Sequence(sequence) => {
            for element in &mut sequence.elements {
                reserve_v41_closing_prefix(element);
            }
        }
        Format::Or(alternatives) => {
            for element in &mut alternatives.elements {
                reserve_v41_closing_prefix(element);
            }
        }
        Format::ConstString(_) | Format::AnyText(_) => {}
    }
}

/// Whether any subschema, including `$defs` targets, declares a string length bound.
fn declares_length_bounds(schema: &Value) -> bool {
    match schema {
        Value::Object(fields) => fields.iter().any(|(key, value)| {
            (matches!(key.as_str(), "minLength" | "maxLength") && value.is_number())
                || declares_length_bounds(value)
        }),
        Value::Array(items) => items.iter().any(declares_length_bounds),
        _ => false,
    }
}
