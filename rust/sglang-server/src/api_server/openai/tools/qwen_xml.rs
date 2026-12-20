//! Qwen's XML-like delimiters surround literal text. The shipped template
//! prints string values verbatim, framed by one LF on each side. Dynamo 7.1.1
//! trims, HTML-decodes and coerces null *before* checking the parameter type.
//! Carry those values through its JSON path instead. Keep call detection,
//! recovery, choice filtering, call IDs and stream termination in Dynamo.

use std::collections::HashMap;

use dynamo_parsers::ToolDefinition;
use dynamo_protocols::types::{ChatChoiceStream, ChatCompletionMessageContent};
use serde_json::Value;

pub(super) const OUTER_OPEN: &str = "<tool_call>";
const OPEN: &str = "<function=";
const CLOSE: &str = "</function>";
const OUTER_CLOSE: &str = "</tool_call>";
const PARAMETER: &str = "<parameter=";
const PARAMETER_END: &str = "</parameter>";

/// Only the parser receives these definitions. The model and the constrained
/// decoder always see the original schema. Dynamo's object conversion accepts
/// arbitrary JSON values, including JSON strings and native arrays.
pub(super) fn parser_tools(tools: &[ToolDefinition]) -> Vec<ToolDefinition> {
    let mut parser_tools = tools.to_vec();
    for tool in &mut parser_tools {
        let Some(params) = tool.parameters.as_mut() else {
            continue;
        };
        let props = if params.get("properties").is_some() {
            &mut params["properties"]
        } else {
            params
        };
        if let Some(properties) = props.as_object_mut() {
            for schema in properties.values_mut() {
                if schema.get("type").is_some_and(|t| t == "string") {
                    schema["type"] = "object".into();
                }
            }
        }
    }
    parser_tools
}

#[derive(Default)]
pub(super) struct Input {
    // Forward even a split opener immediately. Hold only the wrapper body
    // that the streaming jail would already be withholding from the client.
    matched: usize,
    guided_json: Option<bool>,
    body: String,
}

impl Input {
    pub(super) fn encode(&mut self, text: &str, done: bool, tools: &[ToolDefinition]) -> String {
        let mut output = String::with_capacity(text.len());
        for ch in text.chars() {
            if self.matched < OUTER_OPEN.len() {
                // Dynamo also recovers bare <function= as a call. The Qwen
                // template requires the wrapper. Double the f in every prose
                // "<f" so even a split prefix bypasses that fallback. This is
                // reversible for arbitrary text, including literal "<ff".
                if self.matched == 1 && ch == 'f' {
                    output.push('f');
                }
                output.push(ch);
                self.matched = if OUTER_OPEN.as_bytes()[self.matched] as char == ch {
                    self.matched + 1
                } else {
                    usize::from(ch == '<')
                };
            } else {
                self.body.push(ch);
                if self.body.ends_with(OUTER_CLOSE) {
                    self.flush(&mut output, tools);
                }
            }
        }
        if done && self.matched == OUTER_OPEN.len() {
            self.flush(&mut output, tools);
        }
        output
    }

    fn flush(&mut self, output: &mut String, tools: &[ToolDefinition]) {
        let mut rest = self.body.as_str();
        while let Some((prefix, function)) = rest.split_once(OPEN) {
            output.push_str(prefix);
            output.push_str(OPEN);
            let end = function
                .find(CLOSE)
                .map_or(function.len(), |i| i + CLOSE.len());
            encode_body(&function[..end], output, tools);
            rest = &function[end..];
        }
        output.push_str(rest);
        self.body.clear();
        self.matched = 0;
    }
}

/// Reverse the outside-wrapper escape only in prose, never in arguments.
pub(super) fn restore_prose(text: &mut String) {
    if text.contains("<ff") {
        *text = text.replace("<ff", "<f");
    }
}

pub(super) fn encode_choice(
    choices: &mut HashMap<u32, Input>,
    choice: &mut ChatChoiceStream,
    tools: &[ToolDefinition],
    forced: bool,
) {
    let done = choice.finish_reason.is_some();
    let input = choices.entry(choice.index).or_default();
    if let Some(ChatCompletionMessageContent::Text(text)) = &mut choice.delta.content {
        // Required/named without a structural tag goes through Dynamo's
        // JSON jail first. XML inside a JSON argument is just data.
        if forced && input.guided_json.is_none() && !text.trim_start().is_empty() {
            input.guided_json = Some(text.trim_start().starts_with(['[', '{']));
        }
        if input.guided_json != Some(true) && (input.matched != 0 || text.contains('<')) {
            *text = input.encode(text, done, tools);
        }
    } else if done && !input.body.is_empty() {
        choice.delta.content = Some(ChatCompletionMessageContent::Text(
            input.encode("", true, tools),
        ));
    }
}

fn name(raw: &str) -> &str {
    let raw = raw.trim();
    for quote in ['"', '\''] {
        if let Some(name) = raw.strip_prefix(quote).and_then(|s| s.strip_suffix(quote)) {
            return name;
        }
    }
    raw
}

fn encode_body(body: &str, output: &mut String, tools: &[ToolDefinition]) {
    let Some((function, mut rest)) = body.split_once('>') else {
        return output.push_str(body);
    };
    let Some(root) = tools
        .iter()
        .find(|tool| tool.name == name(function))
        .and_then(|tool| tool.parameters.as_ref())
    else {
        return output.push_str(body);
    };
    let properties = root.get("properties").unwrap_or(root);
    output.push_str(function);
    output.push('>');
    while let Some((_, after)) = rest.split_once(PARAMETER) {
        let Some((key, value)) = after.split_once('>') else {
            break;
        };
        output.push_str(&rest[..rest.len() - value.len()]);
        let Some(end) = value.find(PARAMETER_END).or_else(|| value.find(CLOSE)) else {
            // No bounded value to convert. Leave the truncation decision
            // and all original delimiters to the jail.
            output.push_str(value);
            return;
        };
        let raw = &value[..end];
        let raw = raw.strip_prefix('\n').unwrap_or(raw);
        let raw = raw.strip_suffix('\n').unwrap_or(raw);
        let schema = &properties[name(key)];
        if schema.get("type").is_some_and(|t| t == "string") {
            push_literal(output, raw);
        } else if schema.get("type").is_none()
            && let Some(branches) = schema
                .get("anyOf")
                .or_else(|| schema.get("oneOf"))
                .and_then(Value::as_array)
                .filter(|branches| {
                    branches
                        .iter()
                        .any(|branch| branch.get("type").is_some_and(|t| t == "string"))
                })
        {
            // Python retains legacy null conversion outside an explicit string.
            if raw.eq_ignore_ascii_case("null") {
                output.push_str("null");
            } else if matches_structure(raw, schema, root, branches) {
                output.push_str(&raw.replace('&', "\\u0026"));
            } else {
                push_literal(output, raw);
            }
        } else if raw.contains('&')
            && (matches!(
                schema.get("type").and_then(Value::as_str),
                Some("object" | "array")
            ) || schema.get("anyOf").is_some()
                || schema.get("oneOf").is_some())
            && serde_json::from_str::<Value>(raw).is_ok()
        {
            output.push_str(&raw.replace('&', "\\u0026"));
        } else {
            output.push_str(&value[..end]);
        }
        rest = &value[end..];
    }
    output.push_str(rest);
}

fn push_literal(output: &mut String, value: &str) {
    let quoted = serde_json::to_string(value).expect("strings serialize as JSON");
    output.push_str(&quoted.replace('&', "\\u0026"));
}

// Only promote a mixed string union to structured JSON when we can prove
// that shape from the supplied schema. Unrecognized constraints, ambiguous
// oneOf, unresolved refs and non-finite values all keep the original text.
fn matches_structure(raw: &str, schema: &Value, root: &Value, branches: &[Value]) -> bool {
    if !raw.trim_start().starts_with(['{', '[']) {
        return false;
    }
    let Some(rules) = schema.as_object() else {
        return false;
    };
    if rules.contains_key("oneOf") && rules.contains_key("anyOf")
        || rules.keys().any(|key| {
            !matches!(
                key.as_str(),
                "anyOf" | "oneOf" | "title" | "description" | "default" | "$defs" | "$id"
            )
        })
    {
        return false;
    }
    let Ok(value) = serde_json::from_str::<Value>(raw) else {
        return false;
    };
    let root = if schema.get("$id").is_some() {
        schema
    } else {
        root
    };
    let mut matches = 0;
    for branch in branches {
        match fits(&value, branch, root, 0) {
            Some(true) => matches += 1,
            None => return false,
            Some(false) => {}
        }
    }
    matches == 1 || (matches > 1 && schema.get("oneOf").is_none())
}

fn fits(value: &Value, schema: &Value, root: &Value, depth: usize) -> Option<bool> {
    if depth > 32 {
        return None;
    }
    let schema = schema.as_object()?;
    if let Some(reference) = schema.get("$ref") {
        let pointer = reference.as_str()?.strip_prefix('#')?;
        if schema.len() != 1 {
            return None;
        }
        return fits(value, root.pointer(pointer)?, root, depth + 1);
    }
    let kind = schema.get("type")?.as_str()?;
    let right_type = match kind {
        "array" => value.is_array(),
        "object" => value.is_object(),
        "string" => value.is_string(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        _ => return None,
    };
    if !right_type {
        return Some(false);
    }
    for (keyword, rule) in schema {
        let valid = match keyword.as_str() {
            "type" | "description" | "title" | "default" => true,
            "enum" => rule.as_array()?.contains(value),
            "const" => value == rule,
            "minItems" => value.as_array()?.len() as u64 >= rule.as_u64()?,
            "maxItems" => (value.as_array()?.len() as u64) <= rule.as_u64()?,
            "items" => {
                rule.as_object()?;
                for item in value.as_array()? {
                    if !fits(item, rule, root, depth + 1)? {
                        return Some(false);
                    }
                }
                true
            }
            "required" => rule
                .as_array()?
                .iter()
                .all(|key| key.as_str().is_some_and(|key| value.get(key).is_some())),
            "properties" => {
                for (key, field) in rule.as_object()? {
                    if let Some(item) = value.get(key)
                        && !fits(item, field, root, depth + 1)?
                    {
                        return Some(false);
                    }
                }
                true
            }
            "additionalProperties" => {
                rule.as_bool()?
                    || value.as_object()?.keys().all(|key| {
                        schema
                            .get("properties")
                            .is_some_and(|p| p.get(key).is_some())
                    })
            }
            _ => return None,
        };
        if !valid {
            return Some(false);
        }
    }
    Some(true)
}
