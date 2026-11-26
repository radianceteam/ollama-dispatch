//! Token estimate and the context guard's inputs.

use crate::config::CharsPerToken;
use serde_json::Value;

/// Estimated tokens of a text: every decimal digit counts 1 token (tokenizers split digits one per
/// token), Cyrillic characters (U+0400-U+04FF) count 1/cyrillic, all others 1/other.
pub fn text_tokens(s: &str, cpt: &CharsPerToken) -> f64 {
    let mut cyr = 0usize;
    let mut other = 0usize;
    let mut digits = 0usize;
    for ch in s.chars() {
        if ch.is_numeric() {
            digits += 1;
        } else if ('\u{0400}'..='\u{04FF}').contains(&ch) {
            cyr += 1;
        } else {
            other += 1;
        }
    }
    digits as f64 + cyr as f64 / cpt.cyrillic + other as f64 / cpt.other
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

/// The estimate with the safety margin applied, as the context guard compares it.
pub fn with_margin(est: u64, margin: f64) -> u64 {
    // The small epsilon keeps 700 * 1.1 from rounding up to 771 through float noise.
    (est as f64 * (1.0 + margin) - 1e-9).ceil().max(0.0) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cpt() -> CharsPerToken {
        CharsPerToken::default()
    }

    #[test]
    fn digits_count_one_token_each() {
        assert_eq!(text_tokens("1234567890", &cpt()), 10.0);
        // Not 12 chars / 4.
        assert_eq!(text_tokens("abcd1234", &cpt()), 5.0);
        assert_eq!(text_tokens("٣٤", &cpt()), 2.0); // Arabic-Indic digits
    }

    #[test]
    fn cyrillic_and_other_keep_their_ratios() {
        assert!((text_tokens(&"\u{44f}".repeat(29), &cpt()) - 10.0).abs() < 1e-9);
        assert!((text_tokens(&"x".repeat(40), &cpt()) - 10.0).abs() < 1e-9);
    }

    #[test]
    fn margin_rounds_up_without_float_noise() {
        assert_eq!(with_margin(700, 0.10), 770);
        assert_eq!(with_margin(727, 0.10), 800);
        assert_eq!(with_margin(728, 0.10), 801);
        assert_eq!(with_margin(100, 0.0), 100);
    }
}
