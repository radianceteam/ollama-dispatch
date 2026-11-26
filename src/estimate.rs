//! Token estimate and the context guard's inputs.

use crate::config::CharsPerToken;
use serde_json::Value;

/// Estimated tokens of a text: Cyrillic characters (U+0400-U+04FF) count 1/cyrillic, all others 1/other.
pub fn text_tokens(s: &str, cpt: &CharsPerToken) -> f64 {
    let mut cyr = 0usize;
    let mut other = 0usize;
    for ch in s.chars() {
        if ('\u{0400}'..='\u{04FF}').contains(&ch) {
            cyr += 1;
        } else {
            other += 1;
        }
    }
    cyr as f64 / cpt.cyrillic + other as f64 / cpt.other
}

fn content_tokens(v: &Value, cpt: &CharsPerToken) -> f64 {
    match v {
        Value::String(s) => text_tokens(s, cpt),
        // OpenAI-style content parts: [{"type":"text","text":"..."}]
        Value::Array(parts) => parts
            .iter()
            .map(|p| match p.get("text") {
                Some(Value::String(s)) => text_tokens(s, cpt),
                _ => 0.0,
            })
            .sum(),
        _ => 0.0,
    }
}

/// Estimate of all text the model will read: messages' content, `system`, `prompt`, and the JSON
/// of `tools` and `format` when they are objects (or, for tools, arrays).
pub fn estimate_request(body: &Value, cpt: &CharsPerToken) -> u64 {
    let mut t = 0.0;
    if let Some(Value::Array(msgs)) = body.get("messages") {
        for m in msgs {
            if let Some(c) = m.get("content") {
                t += content_tokens(c, cpt);
            }
        }
    }
    for key in ["system", "prompt"] {
        if let Some(v) = body.get(key) {
            t += content_tokens(v, cpt);
        }
    }
    for key in ["tools", "format"] {
        if let Some(v) = body.get(key) {
            if v.is_object() || v.is_array() {
                t += text_tokens(&v.to_string(), cpt);
            }
        }
    }
    t.ceil() as u64
}

/// The requested output budget, and whether it had to be assumed.
pub fn output_budget(body: &Value, v1: bool, default_num_predict: u64) -> (u64, bool) {
    let n = if v1 {
        body.get("max_completion_tokens")
            .and_then(Value::as_i64)
            .filter(|n| *n > 0)
            .or_else(|| {
                body.get("max_tokens")
                    .and_then(Value::as_i64)
                    .filter(|n| *n > 0)
            })
    } else {
        body.get("options")
            .and_then(|o| o.get("num_predict"))
            .and_then(Value::as_i64)
            .filter(|n| *n > 0)
    };
    match n {
        Some(n) => (n as u64, false),
        None => (default_num_predict, true),
    }
}
