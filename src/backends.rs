//! Backend state and the health probes.

use crate::config::normalize_model;
use crate::log::now_iso;
use crate::scheduler::Shared;
use crate::upstream::{self, PROBE_TIMEOUT};
use serde_json::Value;
use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;
use tokio::task::JoinHandle;

pub struct BackendState {
    pub healthy: bool,
    pub last_probe_at: Option<String>,
    /// Models loaded in memory, from `/api/ps`.
    pub loaded: HashSet<String>,
    /// Entries of `/api/tags`, kept to answer `GET /api/tags`.
    pub tags: Vec<Value>,
    pub version: Option<Value>,
    /// Pinned models that the backend's `/api/tags` does not list.
    pub missing: Vec<String>,
    pub in_flight: usize,
    pub embed_in_flight: usize,
    pub interactive_in_flight: usize,
    pub long_in_prefill: bool,
    pub short_in_prefill: usize,
}

impl BackendState {
    pub fn new() -> BackendState {
        BackendState {
            healthy: false,
            last_probe_at: None,
            loaded: HashSet::new(),
            tags: Vec::new(),
            version: None,
            missing: Vec::new(),
            in_flight: 0,
            embed_in_flight: 0,
            interactive_in_flight: 0,
            long_in_prefill: false,
            short_in_prefill: 0,
        }
    }
}

impl Default for BackendState {
    fn default() -> Self {
        Self::new()
    }
}

fn model_names(v: &Value) -> Vec<String> {
    v.get("models")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|m| {
                    m.get("name")
                        .or_else(|| m.get("model"))
                        .and_then(Value::as_str)
                })
                .map(normalize_model)
                .collect()
        })
        .unwrap_or_default()
}

/// One probe of one backend: `/api/version` decides health, `/api/ps` the loaded set,
/// `/api/tags` the `missing` list. A change of health or of the loaded set runs `pump()`.
pub async fn probe_once(shared: &Arc<Shared>, b: usize) {
    let version = upstream::get(shared, b, "/api/version", PROBE_TIMEOUT).await;
    let ok = matches!(&version, Ok((s, _)) if (200..300).contains(s));
    let mut loaded = None;
    let mut tags = None;
    if ok {
        if let Ok((s, body)) = upstream::get(shared, b, "/api/ps", PROBE_TIMEOUT).await {
            if (200..300).contains(&s) {
                loaded = serde_json::from_slice::<Value>(&body).ok();
            }
        }
        if let Ok((s, body)) = upstream::get(shared, b, "/api/tags", PROBE_TIMEOUT).await {
            if (200..300).contains(&s) {
                tags = serde_json::from_slice::<Value>(&body).ok();
            }
        }
    }
    let was_healthy;
    let mut changed = false;
    {
        let mut st = shared.lock();
        let bs = &mut st.backends[b];
        was_healthy = bs.healthy;
        bs.last_probe_at = Some(now_iso());
        if ok {
            bs.version = version
                .ok()
                .and_then(|(_, body)| serde_json::from_slice(&body).ok());
            if let Some(ps) = loaded {
                let set: HashSet<String> = model_names(&ps).into_iter().collect();
                if set != bs.loaded {
                    bs.loaded = set;
                    changed = true;
                }
            }
            if let Some(t) = tags {
                let present: HashSet<String> = model_names(&t).into_iter().collect();
                bs.missing = shared.cfg.backends[b]
                    .models
                    .keys()
                    .filter(|m| !present.contains(*m))
                    .cloned()
                    .collect();
                bs.tags = t
                    .get("models")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default();
            }
        } else if !bs.loaded.is_empty() {
            bs.loaded.clear();
            changed = true;
        }
    }
    if was_healthy != ok {
        shared.set_health(b, ok);
    } else if changed {
        shared.pump();
    }
}

/// Probe every backend once, concurrently (used before the first request is served).
pub async fn probe_all(shared: &Arc<Shared>) {
    let mut set = tokio::task::JoinSet::new();
    for b in 0..shared.cfg.backends.len() {
        let s = shared.clone();
        set.spawn(async move { probe_once(&s, b).await });
    }
    while set.join_next().await.is_some() {}
}

/// One independent loop per backend, so a backend that hangs delays no other probe.
pub fn spawn_probes(shared: &Arc<Shared>) -> Vec<JoinHandle<()>> {
    (0..shared.cfg.backends.len())
        .map(|b| {
            let s = shared.clone();
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_secs_f64(s.cfg.probe_seconds)).await;
                    probe_once(&s, b).await;
                }
            })
        })
        .collect()
}
