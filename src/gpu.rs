//! Unified GPU group preemption: yields a shared GPU from both lower-priority managed backends
//! (Ollama unload or HTTP abort) and external containers (vLLM, Strata, SGLang, PyTorch, or a
//! second Ollama) via Docker's Unix socket API or an HTTP hook.

use crate::config::PreemptCfg;
use crate::log::now_iso;
use crate::scheduler::Shared;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, Uri};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::UnixStream;
use tower_service::Service;

#[derive(Default)]
pub struct GpuGroupState {
    pub active_backend: Option<usize>,
    pub active_count: usize,
    pub last_backend: Option<usize>,
    /// True whenever the GPU has been idle, meaning an external preemptible pod may have started.
    pub external_may_hold: bool,
    pub preemptions: u64,
    pub last_preempt_at: Option<String>,
}

impl GpuGroupState {
    pub fn new() -> Self {
        GpuGroupState {
            active_backend: None,
            active_count: 0,
            last_backend: None,
            external_may_hold: true,
            preemptions: 0,
            last_preempt_at: None,
        }
    }
}

/// Ensure the GPU for `group` is ready for `backend`:
/// 1. If a different managed backend previously held the GPU and has `unloadOnYield: true`,
///    ask it to unload its loaded models (`keep_alive: 0`).
/// 2. If `preempt` is configured and external pods may be holding the GPU, preempt them via
///    Docker Unix socket (`dockerLabel`) and/or `httpHook`.
pub async fn prepare_gpu(shared: &Arc<Shared>, group: &str, backend: usize) -> Result<(), String> {
    let Some(gate) = shared.gpu_gates.get(group) else {
        return Ok(());
    };
    let _guard = gate.lock().await;

    let (prev_to_unload, should_preempt_ext, preempt_cfg) = {
        let st = shared.lock();
        let Some(gs) = st.gpu_groups.get(group) else {
            return Ok(());
        };
        let prev = gs
            .last_backend
            .filter(|&p| p != backend && shared.cfg.backends[p].unload_on_yield)
            .map(|p| {
                let models: Vec<String> = st.backends[p].loaded.iter().cloned().collect();
                (p, models)
            });
        let pcfg = shared
            .cfg
            .gpu_groups
            .get(group)
            .and_then(|g| g.preempt.clone());
        let need_ext = gs.external_may_hold && pcfg.is_some();
        (prev, need_ext, pcfg)
    };

    let mut yielded_anything = false;

    if let Some((prev_idx, models)) = prev_to_unload {
        for model in models {
            let body = Bytes::from(json!({"model": model, "keep_alive": 0}).to_string());
            let dl = Instant::now() + Duration::from_secs(10);
            let res =
                crate::upstream::send(shared, prev_idx, Method::POST, "/api/generate", body, dl)
                    .await;
            if res.is_ok() {
                yielded_anything = true;
            }
        }
        let mut st = shared.lock();
        st.backends[prev_idx].loaded.clear();
    }

    if should_preempt_ext {
        if let Some(pcfg) = &preempt_cfg {
            let timeout = Duration::from_secs_f64(pcfg.timeout_seconds);
            let bname = shared.cfg.backends[backend].name.clone();
            let mut killed_containers = Vec::new();
            let mut hook_called = false;

            if let Some(label) = &pcfg.docker_label {
                match tokio::time::timeout(
                    timeout,
                    docker_preempt(&pcfg.docker_socket, label, &pcfg.docker_signal),
                )
                .await
                {
                    Ok(Ok(ids)) => {
                        if !ids.is_empty() {
                            yielded_anything = true;
                            killed_containers = ids;
                        }
                    }
                    Ok(Err(e)) => {
                        shared.log.event(
                            "gpu_preempt_error",
                            json!({"group": group, "backend": bname, "driver": "docker", "error": e}),
                        );
                        return Err(format!("docker preemption failed for group {group}: {e}"));
                    }
                    Err(_) => {
                        shared.log.event(
                            "gpu_preempt_error",
                            json!({"group": group, "backend": bname, "driver": "docker", "error": "timed out"}),
                        );
                        return Err(format!(
                            "docker preemption timed out after {} s for group {group}",
                            pcfg.timeout_seconds
                        ));
                    }
                }
            }

            if let Some(url) = &pcfg.http_hook {
                match tokio::time::timeout(
                    timeout,
                    http_hook_preempt(shared, url, pcfg.http_hook_token.as_deref(), group, &bname),
                )
                .await
                {
                    Ok(Ok(did_yield)) => {
                        hook_called = true;
                        if did_yield {
                            yielded_anything = true;
                        }
                    }
                    Ok(Err(e)) => {
                        shared.log.event(
                            "gpu_preempt_error",
                            json!({"group": group, "backend": bname, "driver": "http_hook", "error": e}),
                        );
                        return Err(format!("httpHook preemption failed for group {group}: {e}"));
                    }
                    Err(_) => {
                        shared.log.event(
                            "gpu_preempt_error",
                            json!({"group": group, "backend": bname, "driver": "http_hook", "error": "timed out"}),
                        );
                        return Err(format!(
                            "httpHook preemption timed out after {} s for group {group}",
                            pcfg.timeout_seconds
                        ));
                    }
                }
            }

            if yielded_anything && pcfg.settle_millis > 0 {
                tokio::time::sleep(Duration::from_millis(pcfg.settle_millis)).await;
            }

            if yielded_anything || hook_called {
                let mut st = shared.lock();
                if let Some(gs) = st.gpu_groups.get_mut(group) {
                    if yielded_anything {
                        gs.preemptions += 1;
                        gs.last_preempt_at = Some(now_iso());
                    }
                }
                if yielded_anything {
                    shared.log.event(
                        "gpu_preempt",
                        json!({
                            "group": group,
                            "backend": bname,
                            "killedContainers": killed_containers,
                            "hookCalled": hook_called,
                        }),
                    );
                }
            }
        }
    }

    let mut st = shared.lock();
    if let Some(gs) = st.gpu_groups.get_mut(group) {
        gs.last_backend = Some(backend);
        gs.external_may_hold = false;
    }
    Ok(())
}

/// Minimal HTTP/1.1 request over a Unix domain socket (Docker Engine API).
async fn unix_http(socket_path: &str, method: Method, path: &str) -> Result<(u16, Bytes), String> {
    let stream = UnixStream::connect(socket_path)
        .await
        .map_err(|e| format!("connect {socket_path}: {e}"))?;
    let io = TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake::<_, Full<Bytes>>(io)
        .await
        .map_err(|e| format!("unix handshake: {e}"))?;
    let conn_task = tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = Request::builder()
        .method(method)
        .uri(path)
        .header("host", "localhost")
        .body(Full::new(Bytes::new()))
        .map_err(|e| format!("build request: {e}"))?;
    let resp = sender
        .send_request(req)
        .await
        .map_err(|e| format!("send {path}: {e}"))?;
    let status = resp.status().as_u16();
    let body = http_body_util::Limited::new(resp.into_body(), 4 * 1024 * 1024)
        .collect()
        .await
        .map_err(|e| format!("read {path}: {e}"))?
        .to_bytes();
    conn_task.abort();
    Ok((status, body))
}

fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => {
                out.push_str(&format!("%{b:02X}"));
            }
        }
    }
    out
}

/// List running Docker containers matching `label`, send `signal`, and wait for exit.
async fn docker_preempt(
    socket_path: &str,
    label: &str,
    signal: &str,
) -> Result<Vec<String>, String> {
    let filters = json!({"label": [label], "status": ["running"]}).to_string();
    let list_path = format!("/containers/json?filters={}", percent_encode(&filters));
    let (status, body) = unix_http(socket_path, Method::GET, &list_path).await?;
    if !(200..300).contains(&status) {
        return Err(format!("GET /containers/json returned HTTP {status}"));
    }
    let arr: Vec<Value> =
        serde_json::from_slice(&body).map_err(|e| format!("invalid docker JSON: {e}"))?;
    let mut killed = Vec::new();
    for item in arr {
        let Some(id) = item.get("Id").and_then(Value::as_str) else {
            continue;
        };
        let short = id.chars().take(12).collect::<String>();
        let kill_path = format!("/containers/{id}/kill?signal={}", percent_encode(signal));
        let (ks, _) = unix_http(socket_path, Method::POST, &kill_path).await?;
        // 204 = killed, 404/409 = already stopped/gone.
        if ks == 204 || (200..300).contains(&ks) {
            let wait_path = format!("/containers/{id}/wait?condition=not-running");
            let _ = unix_http(socket_path, Method::POST, &wait_path).await;
            killed.push(short);
        } else if ks != 404 && ks != 409 {
            return Err(format!("POST /containers/{short}/kill returned HTTP {ks}"));
        }
    }
    Ok(killed)
}

/// POST a preemption notification to an external HTTP hook.
/// Returns `Ok(true)` if the hook succeeded (2xx); a JSON body `{"preempted": false}` signals
/// nothing was running so the settle delay can be skipped.
async fn http_hook_preempt(
    shared: &Shared,
    url: &str,
    token: Option<&str>,
    group: &str,
    backend: &str,
) -> Result<bool, String> {
    let uri: Uri = url.parse().map_err(|e| format!("invalid url: {e}"))?;
    let scheme = uri.scheme_str().unwrap_or("http");
    let authority = uri
        .authority()
        .ok_or_else(|| "httpHook url has no host".to_string())?
        .clone();
    let conn_uri = Uri::builder()
        .scheme(scheme)
        .authority(authority.clone())
        .path_and_query("/")
        .build()
        .map_err(|e| format!("build uri: {e}"))?;
    let pq = uri.path_and_query().map(|p| p.as_str()).unwrap_or("/");

    let mut connector = shared.connector.clone();
    std::future::poll_fn(|cx| connector.poll_ready(cx))
        .await
        .map_err(|e| format!("connector: {e}"))?;
    let io = connector
        .call(conn_uri)
        .await
        .map_err(|e| format!("connect {url}: {e}"))?;
    let (mut sender, conn) = hyper::client::conn::http1::handshake::<_, Full<Bytes>>(io)
        .await
        .map_err(|e| format!("handshake: {e}"))?;
    let conn_task = tokio::spawn(async move {
        let _ = conn.await;
    });
    let payload =
        Bytes::from(json!({"group": group, "backend": backend, "reason": "preempt"}).to_string());
    let mut rb = Request::builder()
        .method(Method::POST)
        .uri(pq)
        .header("host", authority.as_str())
        .header("content-type", "application/json");
    if let Some(t) = token {
        rb = rb.header("authorization", format!("Bearer {t}"));
    }
    let req = rb
        .body(Full::new(payload))
        .map_err(|e| format!("build request: {e}"))?;
    let resp = sender
        .send_request(req)
        .await
        .map_err(|e| format!("POST {url}: {e}"))?;
    let status = resp.status().as_u16();
    let body = http_body_util::Limited::new(resp.into_body(), 1024 * 1024)
        .collect()
        .await
        .map_err(|e| format!("read hook response: {e}"))?
        .to_bytes();
    conn_task.abort();
    if !(200..300).contains(&status) {
        return Err(format!("httpHook returned HTTP {status}"));
    }
    let preempted = serde_json::from_slice::<Value>(&body)
        .ok()
        .and_then(|v| v.get("preempted").and_then(Value::as_bool))
        .unwrap_or(true);
    Ok(preempted)
}

#[allow(dead_code)]
pub fn _check_cfg(_c: &PreemptCfg) {}
