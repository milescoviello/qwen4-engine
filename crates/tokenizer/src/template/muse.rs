//! Muse Glimmer's chat template (the GGUF's tokenizer.chat_template, function tools): a system block of the model's
//! identity, the dates, the caller's instructions, the tools, the reasoning strength and the valid recipients; then
//! each message as <|start|>role<|message|>text<|eot|>, an assistant's reasoning to=self, its text before tool calls to
//! commentary, each call to its tool as an <atem:function_calls> block, its final text to=user.

use serde_json::Value;

use super::{ordered, py_json, Effort, Message, Out, Role, ToolCall};
use crate::{Error, Tokenizer};

const CUTOFF: &str = "2026-02-28";

// the template's esc: control sequences and media placeholders in caller text broken up
fn esc(t: &str) -> String {
    t.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn esc_header(t: &str) -> String {
    esc(t).replace(['\r', '\n'], " ")
}

fn esc_attr(t: &str) -> String {
    esc_header(t)
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn function(t: &Value) -> &Value {
    t.get("function").unwrap_or(t)
}

// one function line: name, description and the parameters' schema with "additionalProperties": false
fn fn_line(f: &Value) -> String {
    let name = f.get("name").cloned().unwrap_or(Value::String(String::new()));
    let desc = f.get("description").cloned().unwrap_or(Value::String(String::new()));
    let p = match f.get("parameters") {
        Some(Value::Object(m)) if m.is_empty() => {
            r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.to_string()
        }
        Some(Value::Object(m)) if !m.contains_key("additionalProperties") => {
            let j = py_json(&Value::Object(m.clone()));
            format!("{}, \"additionalProperties\": false}}", &j[..j.len() - 1])
        }
        Some(Value::Null) | None => {
            r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.to_string()
        }
        Some(v) => py_json(v),
    };
    format!(
        "\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}",
        esc(&py_json(&name)),
        esc(&py_json(&desc)),
        esc(&p)
    )
}

fn tool_defs(tools: &[Value]) -> String {
    let mut s = String::from(
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n\
         You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n\
         <atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">\
         $PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n\
         String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note \
         that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with \
         regular expressions.\nHere are the functions available in JSONSchema format:\n",
    );
    s.push_str("// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
    for t in tools {
        s.push_str(&fn_line(function(t)));
    }
    s.push_str(
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as \
         its own message (one tool call per message) in consecutive messages, as shown below:\n\
         (If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather \
         than `example_tool_name_1.example_function_name_1`)\n\n\
         to=example_tool_name_1.example_function_name_1\n\n\
         <atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n\
         <atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n\
         </atem:invoke>\n</atem:function_calls>\n\n\
         to=example_tool_name_2.example_function_name_2\n\n\
         <atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n\
         <atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\
         \"multiple\" lines\n</atem:parameter>\n\
         <atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n\
         </atem:invoke>\n</atem:function_calls>\n\n\
         Tool Use Constraints:\n\
         You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across \
         separate messages in the same assistant turn, one per message.",
    );
    s.trim().to_string()
}

fn recipients(tools: &[Value]) -> String {
    let mut r = vec!["\"self\"".to_string(), "\"commentary\"".to_string()];
    let mut s = String::from(
        "Use the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n\
         - \"commentary\": user-visible intermediate updates while the assistant will continue working, including \
         messages sent to the user before or between tool calls.\n",
    );
    if let Some(first) = tools
        .iter()
        .find_map(|t| function(t).get("name").and_then(Value::as_str))
    {
        r.push(format!("\"{}\"", esc_header(&format!("[func_name] (e.g., {first})"))));
        s.push_str("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    r.push("\"user\"".to_string());
    s.push_str(
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that \
         waits for the user's reply; do not use for pre-tool updates or partial responses.\n",
    );
    s.push_str(&format!("\n# Valid recipients: {}.", r.join(", ")));
    s.trim().to_string()
}

fn atem(c: &ToolCall) -> String {
    let mut s = format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", esc_attr(&c.name));
    for (k, v) in &c.arguments {
        s.push_str(&format!("<atem:parameter name=\"{}\">", esc_attr(k)));
        match v {
            Value::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
            Value::Null => s.push_str("null"),
            Value::Object(_) | Value::Array(_) => s.push_str(&esc(&py_json(v))),
            Value::String(t) => s.push_str(&esc(t)),
            v => s.push_str(&esc(&py_json(v))),
        }
        s.push_str("</atem:parameter>\n");
    }
    s.push_str("</atem:invoke>\n</atem:function_calls>");
    s
}

fn strength(e: Effort) -> u32 {
    match e {
        Effort::Off | Effort::Low => 8,
        Effort::High => 256,
        Effort::XHigh => 512,
    }
}

/// The prompt for `messages`, ending with the assistant's turn opened (`<|start|>assistant`) when `generate`.
pub(super) fn render(
    tok: &Tokenizer,
    messages: &[Message],
    tools: &[Value],
    effort: Effort,
    generate: bool,
    date: String,
) -> Result<Vec<u32>, Error> {
    let mut o = Out::new(tok);
    o.sp("<|begin_of_text|>");
    let (instructions, rest) = match messages.first() {
        Some(m) if m.role == Role::System => (
            Some(
                esc(&m.content)
                    .replace("Reasoning effort", "Reasoning strength")
                    .replace("Reasoning Effort", "Reasoning Strength")
                    .replace("reasoning effort", "reasoning strength")
                    .replace("REASONING EFFORT", "REASONING STRENGTH"),
            ),
            &messages[1..],
        ),
        _ => (None, messages),
    };
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        format!("Knowledge cutoff: {CUTOFF}."),
        format!("Current date: {date}."),
    ];
    if let Some(i) = instructions.as_ref().filter(|i| !i.is_empty()) {
        parts.push(i.clone());
    }
    if !tools.is_empty() {
        parts.push(tool_defs(tools));
    }
    if !instructions
        .as_deref()
        .unwrap_or("")
        .to_lowercase()
        .contains("reasoning strength:")
    {
        parts.push(format!("Reasoning strength: {}.", strength(effort)));
    }
    parts.push(recipients(tools));
    o.sp("<|start|>");
    o.tx("system");
    o.sp("<|message|>");
    o.tx(&parts.join("\n\n"));
    o.sp("<|eot|>");
    let msgs = ordered(rest);
    // a tool result's name: its call's, found by id among the assistant turns
    let tool_name = |m: &Message| -> Option<String> {
        let id = m.tool_call_id.as_ref()?;
        rest.iter()
            .flat_map(|a| a.tool_calls.iter())
            .find(|c| c.id.as_ref() == Some(id))
            .map(|c| c.name.clone())
    };
    for (i, m) in msgs.iter().enumerate() {
        let next_same = msgs.get(i + 1).is_some_and(|n| n.role == m.role);
        match m.role {
            Role::System | Role::User => {
                o.sp("<|start|>");
                o.tx(if m.role == Role::System { "system" } else { "user" });
                o.sp("<|message|>");
                o.tx(&esc(&m.content));
                o.sp("<|eot|>");
            }
            Role::Tool => {
                let name = tool_name(m).ok_or_else(|| Error("a tool result with no matching tool call".into()))?;
                o.sp("<|start|>");
                o.tx(&format!("tool {}", esc_header(&name)));
                o.sp("<|message|>");
                o.tx(&format!(
                    "<tool_output name=\"{}\">\n{}\n</tool_output>",
                    esc_attr(&name),
                    esc(&m.content)
                ));
                o.sp("<|eot|>");
            }
            Role::Assistant => {
                // a reply as the model generated it after the turn's opening (its end token last)
                if let Some(raw) = &m.raw {
                    o.sp("<|start|>");
                    o.tx("assistant");
                    o.ids(raw.clone());
                    continue;
                }
                if !m.reasoning.is_empty() {
                    o.sp("<|start|>");
                    o.tx("assistant to=self");
                    o.sp("<|message|>");
                    o.tx(&esc(&m.reasoning));
                    o.sp("<|eom|>");
                }
                let body = esc(&m.content);
                if !m.tool_calls.is_empty() {
                    if !body.is_empty() {
                        o.sp("<|start|>");
                        o.tx("assistant to=commentary");
                        o.sp("<|message|>");
                        o.tx(&body);
                        o.sp("<|eom|>");
                    }
                    for (j, c) in m.tool_calls.iter().enumerate() {
                        o.sp("<|start|>");
                        o.tx(&format!("assistant to={}", esc_header(&c.name)));
                        o.sp("<|message|>");
                        o.tx(&atem(c));
                        o.sp(if j + 1 < m.tool_calls.len() || next_same {
                            "<|eom|>"
                        } else {
                            "<|eot|>"
                        });
                    }
                } else if !body.is_empty() || m.reasoning.is_empty() {
                    o.sp("<|start|>");
                    o.tx("assistant to=user");
                    o.sp("<|message|>");
                    o.tx(&body);
                    o.sp("<|eot|>");
                }
            }
        }
    }
    if generate {
        o.sp("<|start|>");
        o.tx("assistant");
    }
    o.tokens()
}
