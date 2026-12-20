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
    // Length of the pending opener prefix. The full length means it was
    // emitted and its body is being held for literal argument conversion.
    matched: usize,
    guided_json: Option<bool>,
    body: String,
    fence: Fence,
    delimiter: String,
}

impl Input {
    pub(super) fn encode(&mut self, text: &str, done: bool, tools: &[ToolDefinition]) -> String {
        self.encode_marked(text, done, tools, &mut None)
    }

    fn encode_marked(
        &mut self,
        text: &str,
        done: bool,
        tools: &[ToolDefinition],
        closed: &mut Option<Vec<usize>>,
    ) -> String {
        let mut output = String::with_capacity(text.len());
        for ch in text.chars() {
            if self.matched < OUTER_OPEN.len() && self.fence.scan(ch) {
                self.delimiter.push(ch);
                continue;
            }
            self.flush_delimiter(&mut output, tools, closed);
            self.push(ch, &mut output, tools, closed);
        }
        if done {
            if !self.delimiter.is_empty() {
                self.fence.scan('\n');
                self.flush_delimiter(&mut output, tools, closed);
            }
            if self.matched == OUTER_OPEN.len() {
                self.flush(&mut output, tools);
            } else {
                output.push_str(&OUTER_OPEN[..self.matched]);
                self.matched = 0;
            }
        }
        output
    }

    fn flush_delimiter(
        &mut self,
        output: &mut String,
        tools: &[ToolDefinition],
        closed: &mut Option<Vec<usize>>,
    ) {
        if !self.delimiter.is_empty() {
            let mut delimiter = std::mem::take(&mut self.delimiter);
            for ch in delimiter.chars() {
                self.push(ch, output, tools, closed);
            }
            delimiter.clear();
            self.delimiter = delimiter;
        }
    }

    fn push(
        &mut self,
        ch: char,
        output: &mut String,
        tools: &[ToolDefinition],
        closed: &mut Option<Vec<usize>>,
    ) {
        if self.matched == OUTER_OPEN.len() {
            // The real wrapper owns its entire body, including any fence
            // characters. Replay of a rejected delimiter must honor it too.
            self.body.push(ch);
            if self.body.ends_with(OUTER_CLOSE) {
                self.flush(output, tools);
                if let Some(closed) = closed {
                    closed.push(output.len());
                }
            }
        } else if OUTER_OPEN.as_bytes()[self.matched] as char == ch {
            self.matched += 1;
            if self.matched == OUTER_OPEN.len() {
                if self.fence.open.is_some() {
                    output.push_str(ESCAPED_OUTER_OPEN);
                    self.matched = 0;
                } else {
                    output.push_str(OUTER_OPEN);
                }
            }
        } else {
            output.push_str(&OUTER_OPEN[..self.matched]);
            // Dynamo also recovers bare function calls. Double the f in
            // prose so these examples stay literal, even across a split.
            if self.matched == 1 && ch == 'f' {
                output.push('f');
            }
            self.matched = usize::from(ch == '<');
            if self.matched == 0 {
                output.push(ch);
            }
        }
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

/// Track CommonMark delimiters in the prose around opaque tool calls.
#[derive(Default)]
struct Fence {
    open: Option<(char, usize)>,
    state: State,
    seen: bool,
}

#[derive(Default, Clone, Copy)]
enum State {
    #[default]
    Start,
    Indent(u8),
    Run {
        marker: char,
        length: usize,
    },
    Tail {
        marker: char,
        length: usize,
    },
    Text,
}

impl Fence {
    /// Return true only while this line could still open or close a fence.
    /// Its bytes must stay together until we can classify any markup in it.
    fn scan(&mut self, ch: char) -> bool {
        use State::*;
        if matches!(ch, '\n' | '\r') {
            if let Run { marker, length } | Tail { marker, length } = self.state
                && self.is_valid_run(marker, length)
            {
                if self.open.is_some() {
                    self.open = None;
                } else {
                    self.open = Some((marker, length));
                    self.seen = true;
                }
            }
            self.state = Start;
            return false;
        }

        self.state = match self.state {
            Start if ch == ' ' => Indent(1),
            Indent(spaces) if ch == ' ' && spaces < 3 => Indent(spaces + 1),
            Start | Indent(_)
                if matches!(ch, '`' | '~') && self.open.is_none_or(|(m, _)| m == ch) =>
            {
                Run {
                    marker: ch,
                    length: 1,
                }
            }
            Run { marker, length } if ch == marker => Run {
                marker,
                length: length + 1,
            },
            Run { marker, length }
                if self.is_valid_run(marker, length) && self.is_valid_tail(marker, ch) =>
            {
                Tail { marker, length }
            }
            Tail { marker, length } if self.is_valid_tail(marker, ch) => Tail { marker, length },
            _ => Text,
        };
        !matches!(self.state, Text)
    }

    fn is_valid_run(&self, marker: char, length: usize) -> bool {
        self.open.map_or(length >= 3, |(opened, minimum)| {
            marker == opened && length >= minimum
        })
    }

    fn is_valid_tail(&self, marker: char, ch: char) -> bool {
        if self.open.is_some() {
            matches!(ch, ' ' | '\t')
        } else {
            marker != '`' || ch != '`'
        }
    }
}

const ESCAPED_OUTER_OPEN: &str = "<ftool_call>";

/// Reverse the outside-wrapper escapes only in prose, never in arguments.
pub(super) fn restore_prose(text: &mut String) {
    if text.contains(ESCAPED_OUTER_OPEN) {
        *text = text.replace(ESCAPED_OUTER_OPEN, OUTER_OPEN);
    }
    if text.contains("<ff") {
        *text = text.replace("<ff", "<f");
    }
}

impl Input {
    pub(super) fn restore_unary_prose(&self, encoded: &str, mut prefix: String) -> String {
        if self.fence.seen {
            // Dynamo returns only the prose preceding its first parsed call.
            // On fence-bearing responses, recover literal gaps in source order
            // without changing the input Dynamo uses to parse the calls.
            let mut prose = String::new();
            let mut before_call = prefix.as_str();
            let mut rest = encoded;
            loop {
                let (gap, wrapper) = rest.split_once(OUTER_OPEN).unwrap_or((rest, ""));
                if let Some(tail) = before_call.strip_prefix(gap) {
                    before_call = tail;
                    let mut gap = gap.to_owned();
                    restore_prose(&mut gap);
                    prose.push_str(&gap);
                } else if before_call.is_empty() && !gap.trim().is_empty() {
                    let mut gap = gap.to_owned();
                    restore_prose(&mut gap);
                    prose.push_str(&gap);
                }
                let Some((_, tail)) = wrapper.split_once(OUTER_CLOSE) else {
                    break;
                };
                rest = tail;
            }
            if before_call.is_empty() {
                return prose;
            }
        }
        restore_prose(&mut prefix);
        prefix
    }
}

pub(super) fn encode_choice(
    choices: &mut HashMap<u32, Input>,
    choice: &mut ChatChoiceStream,
    tools: &[ToolDefinition],
    forced: bool,
) -> Vec<usize> {
    let done = choice.finish_reason.is_some();
    let input = choices.entry(choice.index).or_default();
    if let Some(ChatCompletionMessageContent::Text(text)) = &mut choice.delta.content {
        // Required/named without a structural tag goes through Dynamo's
        // JSON jail first. XML inside a JSON argument is just data.
        if forced && input.guided_json.is_none() && !text.trim_start().is_empty() {
            input.guided_json = Some(text.trim_start().starts_with(['[', '{']));
        }
        if input.guided_json != Some(true) {
            // Encode every prose delta, not only those with a '<', so fence
            // state advances across ordinary chunks and split delimiters.
            let mut closed = (!forced).then(Vec::new);
            *text = input.encode_marked(text, done, tools, &mut closed);
            if input.fence.seen
                && let Some(mut closed) = closed
            {
                // Dynamo processes one group per increment. If its trailing
                // buffer starts with prose and contains several later groups,
                // EOF aggregation would discard the later prose. Give each
                // group its normal streaming turn. The offsets come from the
                // encoder's real wrapper closes, never from argument markup.
                closed.retain(|&end| {
                    let tail = text[end..].trim_start();
                    !tail.starts_with(OUTER_OPEN) && tail.contains(OUTER_OPEN)
                });
                return closed;
            }
        }
    } else if done && choice.delta.content.is_none() {
        let text = input.encode("", true, tools);
        if !text.is_empty() {
            choice.delta.content = Some(ChatCompletionMessageContent::Text(text));
        }
    }
    Vec::new()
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
#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_parsers::{ToolCallResponse, try_tool_call_parse_aggregate_finalize};
    use serde_json::json;

    fn tools() -> Vec<ToolDefinition> {
        vec![ToolDefinition {
            name: "run_commands".into(),
            parameters: Some(json!({
                "type": "object",
                "properties": { "command": { "type": "string" } },
            })),
            strict: None,
        }]
    }

    // A declared call in the shipped wrapper shape.
    fn wrapped(value: &str) -> String {
        format!(
            "{OUTER_OPEN}\n{OPEN}run_commands>{PARAMETER}command>{value}{PARAMETER_END}{CLOSE}\n{OUTER_CLOSE}"
        )
    }

    fn summary(calls: Vec<ToolCallResponse>) -> Vec<(String, serde_json::Value)> {
        calls
            .into_iter()
            .map(|c| {
                (
                    c.function.name,
                    serde_json::from_str(&c.function.arguments).unwrap(),
                )
            })
            .collect()
    }

    // Unary handoff: encode, give the parser the converted tools, restore the
    // leftover prose. Mirrors the private parse_tool_calls flow.
    async fn parse(
        content: &str,
        tools: &[ToolDefinition],
    ) -> (String, Vec<(String, serde_json::Value)>) {
        let encoded = Input::default().encode(content, true, tools);
        let parser_tools = parser_tools(tools);
        let (calls, normal) = try_tool_call_parse_aggregate_finalize(
            &encoded,
            Some("qwen3_coder"),
            Some(&parser_tools),
        )
        .await
        .unwrap();
        let mut normal = normal.unwrap_or_default();
        restore_prose(&mut normal);
        (normal, summary(calls))
    }

    fn unary(text: &str, tools: &[ToolDefinition]) -> String {
        Input::default().encode(text, true, tools)
    }

    // Byte fidelity: the encode -> restore_prose round trip reproduces the
    // exact input, so nothing quoted is lost and every escape is reversible.
    fn restored(text: &str, tools: &[ToolDefinition]) -> String {
        let mut e = unary(text, tools);
        restore_prose(&mut e);
        e
    }

    // Streaming over a single Input must equal the unary encode at any width,
    // proving only a possible delimiter is ever held across a chunk edge.
    fn check_stream_matches_unary(text: &str, widths: &[usize], tools: &[ToolDefinition]) {
        let want = unary(text, tools);
        let bytes = text.as_bytes();
        for &w in widths {
            let mut input = Input::default();
            let mut out = String::new();
            let mut start = 0;
            while start < bytes.len() {
                let end = (start + w).min(bytes.len());
                let piece = std::str::from_utf8(&bytes[start..end]).unwrap();
                out += &input.encode(piece, false, tools);
                start = end;
            }
            out += &input.encode("", true, tools);
            assert_eq!(out, want, "stream != unary at width {w}");
        }
    }

    #[tokio::test]
    async fn complete_fenced_examples_stay_text() {
        let tools = tools();
        for (opening, closing) in [
            ("```xml", "```"),
            ("   ````text", "  `````"),
            ("~~~", "~~~"),
            (" ~~~~ example", "   ~~~~~"),
        ] {
            let source = format!(
                "Example:\n{opening}\n{}\n{closing}\nNot an invocation.\n",
                wrapped("echo hi")
            );
            check_stream_matches_unary(&source, &[1, 2, 7, 10000], &tools);
            assert_eq!(restored(&source, &tools), source, "not byte faithful");
            let (normal, calls) = parse(&source, &tools).await;
            assert_eq!(calls, [], "{opening} / {closing} produced a call");
            assert_eq!(normal, source, "{opening} / {closing} not returned as text");
        }
    }

    #[tokio::test]
    async fn unfinished_fence_stays_text_through_end() {
        let tools = tools();
        let source = format!(
            "Example:\n```xml\n{}\nno closing delimiter",
            wrapped("echo hi")
        );
        check_stream_matches_unary(&source, &[1, 3, 11], &tools);
        assert_eq!(restored(&source, &tools), source);
        let (normal, calls) = parse(&source, &tools).await;
        assert_eq!(calls, []);
        assert_eq!(normal, source);
    }

    #[tokio::test]
    async fn shorter_delimiter_does_not_close_fence() {
        let tools = tools();
        let source = format!(
            "````xml\n{}\n```\n{}\n````\n",
            wrapped("first example"),
            wrapped("second example")
        );
        check_stream_matches_unary(&source, &[1, 2, 9], &tools);
        assert_eq!(restored(&source, &tools), source);
        let (normal, calls) = parse(&source, &tools).await;
        assert_eq!(calls, []);
        assert_eq!(normal, source);
    }

    #[tokio::test]
    async fn real_calls_before_and_after_a_fenced_example_are_parsed() {
        let tools = tools();
        let example = format!(
            "\nExample:\n```xml\n{}\n```\nDone.\n",
            wrapped("not a call")
        );
        let source = format!("{}{}{}", wrapped("before"), example, wrapped("after"));
        check_stream_matches_unary(&source, &[1, 5, 17], &tools);
        // The fenced example, alone, round-trips byte for byte (it holds no
        // real call, so nothing is JSON-encoded).
        assert_eq!(
            restored(&example, &tools),
            example,
            "fenced text lost or mangled"
        );
        // The fenced opener is escaped, so only the two real calls survive as
        // wrapper regions the parser can act on.
        let encoded = unary(&source, &tools);
        assert_eq!(
            encoded.matches(OUTER_OPEN).count(),
            2,
            "fenced opener not escaped"
        );
        // Call arguments are JSON-encoded on the way in and decoded by the
        // parser, so the exact answer text is what the handoff must reproduce.
        let (_normal, calls) = parse(&source, &tools).await;
        assert_eq!(
            calls,
            vec![
                ("run_commands".to_string(), json!({ "command": "before" })),
                ("run_commands".to_string(), json!({ "command": "after" })),
            ]
        );
    }

    #[tokio::test]
    async fn fences_inside_a_real_argument_are_not_boundaries() {
        let tools = tools();
        let command = "Use `printf`:\n```sh\nprintf 'hello'\n```";
        let source = wrapped(command);
        check_stream_matches_unary(&source, &[1, 4, 13], &tools);
        // Exactly one real call: the fence markers inside the argument did not
        // open a fence, so the opener was not escaped and the argument is
        // handed to the parser verbatim (JSON-decoded back to `command`).
        assert_eq!(unary(&source, &tools).matches(OUTER_OPEN).count(), 1);
        let (normal, calls) = parse(&source, &tools).await;
        assert_eq!(normal, "");
        assert_eq!(
            calls,
            vec![("run_commands".to_string(), json!({ "command": command }))]
        );
    }

    #[tokio::test]
    async fn four_space_indent_and_inline_backticks_keep_legacy_semantics() {
        let tools = tools();
        let inline = format!("Inline `example`: {}", wrapped("inline"));
        let (normal, calls) = parse(&inline, &tools).await;
        assert_eq!(normal, "Inline `example`: ");
        assert_eq!(
            calls,
            vec![("run_commands".to_string(), json!({ "command": "inline" }))]
        );

        // Four-space indentation is an indented block, not a fence: the call is
        // parsed and the delimiter lines are ordinary prose.
        let indented = format!("    ```xml\n{}\n    ```\n", wrapped("four spaces"));
        check_stream_matches_unary(&indented, &[1, 3], &tools);
        let (calls_normal, calls) = parse(&indented, &tools).await;
        assert_eq!(
            calls,
            vec![(
                "run_commands".to_string(),
                json!({ "command": "four spaces" })
            )]
        );
        assert_eq!(calls_normal, "    ```xml\n");
    }

    #[tokio::test]
    async fn markers_split_across_increments_are_handled() {
        let tools = tools();
        let source = format!(
            "{}\n{}\n{}",
            wrapped("one"),
            wrapped("two"),
            wrapped("three")
        );
        for width in [1, 2, 3, 5, 7, 11, 13, 17] {
            check_stream_matches_unary(&source, &[width], &tools);
        }
        // A fenced example whose opener straddles a chunk edge stays text.
        let fenced = format!("```xml\n{}\n```\n", wrapped("split"));
        let cut = "```xml\n".len() + OUTER_OPEN.len() / 2; // inside the opener
        let (head, tail) = fenced.split_at(cut);
        let mut input = Input::default();
        let mut out = input.encode(head, false, &tools) + &input.encode(tail, true, &tools);
        restore_prose(&mut out);
        assert_eq!(out, fenced);
        assert_eq!(restored(&fenced, &tools), fenced);
    }

    #[tokio::test]
    async fn streaming_holds_only_an_ambiguous_close_prefix() {
        let tools = tools();
        let mut input = Input::default();
        assert_eq!(input.encode("```xml\n", false, &tools), "```xml\n");
        let long = format!("ordinary fenced body {}", "x".repeat(8192));
        assert_eq!(input.encode(&long, false, &tools), long);
        // A literal example inside the fence: escapes applied, restored here.
        let literal = wrapped("still an example");
        let mut visible = input.encode(&literal, false, &tools);
        restore_prose(&mut visible);
        assert_eq!(visible, literal);
        // Only a trailing possible delimiter is withheld across the edge.
        assert_eq!(input.encode("\n  ``", false, &tools), "\n");
        assert_eq!(
            input.encode("`\nAfter.\n", false, &tools),
            "  ```\nAfter.\n"
        );
        assert_eq!(input.encode("", true, &tools), "");
    }

    #[tokio::test]
    async fn crlf_and_bare_cr_fences_stay_literal() {
        let tools = tools();
        for le in ["\r", "\r\n"] {
            let source = format!(
                "Example:{le}```xml{le}{}{le}```{le}Done",
                wrapped("EXAMPLE_ONLY")
            );
            check_stream_matches_unary(&source, &[1, 3], &tools);
            assert_eq!(restored(&source, &tools), source, "line end {le:?}");
            let (normal, calls) = parse(&source, &tools).await;
            assert_eq!(calls, []);
            assert_eq!(normal, source);
        }
        let cr = format!("Example:\r~~~xml\r{}\rstill code", wrapped("EXAMPLE_ONLY"));
        assert_eq!(restored(&cr, &tools), cr);
        let (normal, calls) = parse(&cr, &tools).await;
        assert_eq!(calls, []);
        assert_eq!(normal, cr);
    }

    #[tokio::test]
    async fn cr_and_crlf_inside_a_real_argument_are_not_normalized() {
        let tools = tools();
        let command = "first\rsecond\r\nthird";
        let (normal, calls) = parse(&wrapped(command), &tools).await;
        assert_eq!(normal, "");
        assert_eq!(
            calls,
            vec![("run_commands".to_string(), json!({ "command": command }))]
        );
    }

    #[tokio::test]
    async fn ordinary_prose_updates_fence_state() {
        let tools = tools();
        // A chunk with no '<' at all flows through untouched, yet the fence it
        // opens is tracked so a later marker is prose, not a call.
        let mut input = Input::default();
        assert_eq!(
            input.encode("just words and, commas!\n", false, &tools),
            "just words and, commas!\n"
        );
        assert_eq!(input.encode("```sh\n", false, &tools), "```sh\n");
        let mut visible = input.encode(&wrapped("x"), false, &tools);
        restore_prose(&mut visible);
        assert_eq!(visible, wrapped("x"));
    }
}
