//! One JSON line per finished request. Never a body, a prompt, an answer or a key.

use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Log {
    sink: Box<dyn Fn(&str) + Send + Sync>,
}

impl Log {
    pub fn stdout() -> Arc<Log> {
        use std::io::Write;
        Arc::new(Log {
            sink: Box::new(|line| {
                let out = std::io::stdout();
                let mut h = out.lock();
                let _ = writeln!(h, "{line}");
            }),
        })
    }

    pub fn with_sink(f: impl Fn(&str) + Send + Sync + 'static) -> Arc<Log> {
        Arc::new(Log { sink: Box::new(f) })
    }

    pub fn emit(&self, v: &Value) {
        (self.sink)(&v.to_string());
    }

    /// A non-request event (startup, a backend changing health). Callers pass names and numbers only.
    pub fn event(&self, name: &str, mut fields: Value) {
        if let Value::Object(m) = &mut fields {
            m.insert("ts".into(), json!(now_iso()));
            m.insert("event".into(), json!(name));
        }
        self.emit(&fields);
    }
}

/// `2026-11-26T12:34:56.789Z`
pub fn now_iso() -> String {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let secs = d.as_secs() as i64;
    let ms = d.subsec_millis();
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let (y, m, dd) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{dd:02}T{:02}:{:02}:{:02}.{ms:03}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

// Howard Hinnant's days-to-civil algorithm.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// The access record of one request. It is written when the last holder drops it, so a request
/// that is cancelled, expires or is dropped on any path still gets its line.
pub struct Access {
    log: Arc<Log>,
    pub client: Option<String>,
    pub class: Option<&'static str>,
    pub lane: Option<&'static str>,
    pub path: String,
    pub model: Option<String>,
    pub backend: Option<String>,
    pub est: Option<u64>,
    pub prompt_eval_count: Option<u64>,
    pub eval_count: Option<u64>,
    pub done_reason: Option<String>,
    pub wait_ms: Option<u64>,
    pub run_ms: Option<u64>,
    pub status: u16,
    pub cancelled: bool,
}

impl Access {
    pub fn new(log: Arc<Log>, path: &str) -> Access {
        Access {
            log,
            client: None,
            class: None,
            lane: None,
            path: path.to_string(),
            model: None,
            backend: None,
            est: None,
            prompt_eval_count: None,
            eval_count: None,
            done_reason: None,
            wait_ms: None,
            run_ms: None,
            status: 0,
            cancelled: false,
        }
    }
}

impl Drop for Access {
    fn drop(&mut self) {
        let v = json!({
            "ts": now_iso(),
            "client": self.client,
            "class": self.class,
            "lane": self.lane,
            "path": self.path,
            "model": self.model,
            "backend": self.backend,
            "est": self.est,
            "promptEvalCount": self.prompt_eval_count,
            "evalCount": self.eval_count,
            "doneReason": self.done_reason,
            "waitMs": self.wait_ms,
            "runMs": self.run_ms,
            "status": self.status,
            "cancelled": self.cancelled,
        });
        self.log.emit(&v);
    }
}
