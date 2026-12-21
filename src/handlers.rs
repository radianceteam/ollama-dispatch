//! The HTTP surface: auth, routing, normalisation, the context guard, and the unqueued endpoints.

use crate::auth::{bearer_token, find_client};
use crate::config::{normalize_model, Class};
use crate::estimate::{estimate_request, output_budget, with_margin};
use crate::http::{error_response, full, json_response, read_limited, ReadError, Resp};
use crate::log::Access;
use crate::scheduler::{model_known, Job, Kind, Lane, Shared};
use bytes::Bytes;
use hyper::body::Incoming;
use hyper::{Method, Request};
use serde_json::{json, Value};
use std::convert::Infallible;
use std::io::Read;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::oneshot;

/// Options that make Ollama reload the model or change how it is placed in memory.
pub const STRIPPED_OPTIONS: [&str; 9] = [
    "num_ctx",
    "num_batch",
    "num_gpu",
    "main_gpu",
    "num_thread",
    "use_mmap",
    "use_mlock",
    "low_vram",
    "numa",
];

fn queued_route(path: &str) -> Option<(Kind, &'static str)> {
    Some(match path {
        "/api/chat" => (Kind::Chat, "/api/chat"),
        "/api/generate" => (Kind::Generate, "/api/generate"),
        "/api/embed" => (Kind::Embed, "/api/embed"),
        "/api/embeddings" => (Kind::Embed, "/api/embeddings"),
        "/v1/chat/completions" => (Kind::V1Chat, "/v1/chat/completions"),
        "/v1/embeddings" => (Kind::V1Embed, "/v1/embeddings"),
        _ => return None,
    })
}

fn is_unqueued_get(path: &str) -> bool {
    matches!(
        path,
        "/api/tags" | "/api/ps" | "/api/version" | "/v1/models" | "/status"
    )
}

fn refuse(
    mut access: Access,
    v1: bool,
    status: u16,
    code: &str,
    msg: &str,
    retry: Option<u32>,
) -> Resp {
    access.status = status;
    error_response(v1, status, code, msg, retry)
}

pub async fn handle(shared: Arc<Shared>, req: Request<Incoming>) -> Result<Resp, Infallible> {
    Ok(route(shared, req).await)
}

async fn route(shared: Arc<Shared>, req: Request<Incoming>) -> Resp {
    let path = req.uri().path().to_string();
    let method = req.method().clone();
    let v1 = path.starts_with("/v1/");
    if path == "/healthz" && method == Method::GET {
        return if shared.lock().draining {
            full(503, "text/plain", "draining\n")
        } else {
            full(200, "text/plain", "ok\n")
        };
    }
    let mut access = Access::new(shared.log.clone(), &path);

    // Every request needs a key.
    let key = bearer_token(
        req.headers()
            .get("authorization")
            .and_then(|v| v.to_str().ok()),
    );
    let Some(client) = key.and_then(|k| find_client(&shared.clients, k)) else {
        return refuse(
            access,
            v1,
            401,
            "invalid_api_key",
            "Missing or unknown key. Send it as the header Authorization: Bearer <key>.",
            None,
        );
    };
    access.client = Some(shared.clients[client].name.clone());

    if let Some((kind, static_path)) = queued_route(&path) {
        if method != Method::POST {
            return refuse(
                access,
                v1,
                405,
                "method_not_allowed",
                "Use POST for this path.",
                None,
            );
        }
        return queued(shared, req, client, kind, static_path, access).await;
    }
    if is_unqueued_get(&path) {
        if method != Method::GET {
            return refuse(
                access,
                v1,
                405,
                "method_not_allowed",
                "Use GET for this path.",
                None,
            );
        }
        let r = unqueued(&shared, &path, v1).await;
        access.status = r.status().as_u16();
        return r;
    }
    refuse(
        access,
        v1,
        403,
        "forbidden",
        "This path is not available through the dispatcher. Model management (pull, push, create, delete, copy, blobs) and every path it does not list are refused.",
        None,
    )
}

async fn unqueued(shared: &Arc<Shared>, path: &str, v1: bool) -> Resp {
    match path {
        "/status" => json_response(200, &shared.status_json()),
        "/api/version" => {
            let v = shared
                .lock()
                .backends
                .iter()
                .find(|b| b.healthy && b.version.is_some())
                .and_then(|b| b.version.clone());
            match v {
                Some(v) => json_response(200, &v),
                None => error_response(
                    v1,
                    503,
                    "backend_down",
                    "No model server is healthy right now.",
                    Some(15),
                ),
            }
        }
        "/v1/models" => {
            let data: Vec<Value> = shared
                .pinned
                .keys()
                .map(|m| json!({"id": m, "object": "model", "created": 0, "owned_by": "ollama"}))
                .collect();
            json_response(200, &json!({"object": "list", "data": data}))
        }
        "/api/tags" => {
            let st = shared.lock();
            let models: Vec<Value> = shared
                .pinned
                .keys()
                .map(|m| {
                    st.backends
                        .iter()
                        .filter(|b| b.healthy)
                        .flat_map(|b| b.tags.iter())
                        .find(|t| {
                            t.get("name")
                                .or_else(|| t.get("model"))
                                .and_then(Value::as_str)
                                .is_some_and(|n| normalize_model(n) == *m)
                        })
                        .cloned()
                        .unwrap_or_else(|| json!({"name": m, "model": m}))
                })
                .collect();
            json_response(200, &json!({"models": models}))
        }
        "/api/ps" => {
            let healthy: Vec<usize> = {
                let st = shared.lock();
                (0..shared.cfg.backends.len())
                    .filter(|i| st.backends[*i].healthy)
                    .collect()
            };
            let mut set = tokio::task::JoinSet::new();
            for b in healthy {
                let s = shared.clone();
                set.spawn(async move {
                    crate::upstream::get(&s, b, "/api/ps", crate::upstream::PROBE_TIMEOUT).await
                });
            }
            let mut models: Vec<Value> = Vec::new();
            while let Some(r) = set.join_next().await {
                if let Ok(Ok((s, body))) = r {
                    if (200..300).contains(&s) {
                        if let Some(Value::Array(a)) = serde_json::from_slice::<Value>(&body)
                            .ok()
                            .and_then(|v| v.get("models").cloned())
                        {
                            models.extend(a);
                        }
                    }
                }
            }
            json_response(200, &json!({"models": models}))
        }
        _ => error_response(v1, 404, "not_found", "Unknown path.", None),
    }
}

async fn queued(
    shared: Arc<Shared>,
    req: Request<Incoming>,
    client: usize,
    kind: Kind,
    path: &'static str,
    mut access: Access,
) -> Resp {
    let v1 = matches!(kind, Kind::V1Chat | Kind::V1Embed);
    let cfg = &shared.cfg;
    let c = &shared.clients[client];

    // Class and wait limit.
    let class = match req.headers().get("x-priority") {
        None => c.default_class,
        Some(h) => match h.to_str().ok().and_then(|s| Class::parse(s.trim())) {
            None => {
                return refuse(
                    access,
                    v1,
                    400,
                    "bad_priority",
                    "X-Priority must be interactive or batch.",
                    None,
                )
            }
            Some(cl) if !c.allows(cl) => {
                let allowed: Vec<&str> = c.classes.iter().map(|c| c.name()).collect();
                return refuse(
                    access,
                    v1,
                    403,
                    "class_not_allowed",
                    &format!(
                        "This key may not use the {} class. Allowed: {}.",
                        cl.name(),
                        allowed.join(", ")
                    ),
                    None,
                );
            }
            Some(cl) => cl,
        },
    };
    access.class = Some(class.name());
    let mut wait_limit = match class {
        Class::Interactive => cfg.deadline_seconds.interactive,
        Class::Batch => cfg.deadline_seconds.batch,
    };
    if let Some(h) = req.headers().get("x-max-wait") {
        match h.to_str().ok().and_then(|s| s.trim().parse::<f64>().ok()) {
            Some(s) if s.is_finite() && s > 0.0 => wait_limit = wait_limit.min(s),
            _ => {
                return refuse(
                    access,
                    v1,
                    400,
                    "bad_max_wait",
                    "X-Max-Wait must be a number of seconds above 0.",
                    None,
                )
            }
        }
    }

    // Content-Encoding (identity or gzip).
    let gzip_body = match req
        .headers()
        .get("content-encoding")
        .and_then(|v| v.to_str().ok())
    {
        None => false,
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            "" | "identity" => false,
            "gzip" => true,
            _ => {
                return refuse(
                    access,
                    v1,
                    415,
                    "unsupported_encoding",
                    "Unsupported Content-Encoding. Supported: identity, gzip.",
                    None,
                )
            }
        },
    };

    // Body.
    let raw = match read_limited(req.into_body(), cfg.max_body_bytes).await {
        Ok(b) => b,
        Err(ReadError::TooLarge) => {
            return refuse(
                access,
                v1,
                413,
                "request_too_large",
                &format!(
                    "The request body is larger than the limit of {} bytes.",
                    cfg.max_body_bytes
                ),
                None,
            )
        }
        Err(ReadError::Io(e)) => {
            return refuse(
                access,
                v1,
                400,
                "bad_body",
                &format!("Cannot read the request body: {e}"),
                None,
            )
        }
    };
    let raw = if gzip_body {
        let mut decompressed = Vec::new();
        let decoder = flate2::read::GzDecoder::new(raw.as_ref());
        if let Err(e) = decoder
            .take((cfg.max_body_bytes as u64) + 1)
            .read_to_end(&mut decompressed)
        {
            return refuse(
                access,
                v1,
                400,
                "bad_body",
                &format!("Cannot decompress gzip request body: {e}"),
                None,
            );
        }
        if decompressed.len() > cfg.max_body_bytes {
            return refuse(
                access,
                v1,
                413,
                "request_too_large",
                &format!(
                    "The decompressed request body is larger than the limit of {} bytes.",
                    cfg.max_body_bytes
                ),
                None,
            );
        }
        Bytes::from(decompressed)
    } else {
        raw
    };
    let mut body: Value = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(e) => {
            return refuse(
                access,
                v1,
                400,
                "bad_json",
                &format!("The body is not valid JSON: {e}"),
                None,
            )
        }
    };
    let Some(model_raw) = body
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string)
    else {
        return refuse(
            access,
            v1,
            400,
            "missing_model",
            "The body needs a \"model\" field.",
            None,
        );
    };
    access.model = Some(model_raw.clone());

    // Only models pinned on a backend are served.
    let Some(model) = model_known(&shared, &model_raw) else {
        shared.count_404();
        let list: Vec<&String> = shared.pinned.keys().collect();
        let list = list
            .iter()
            .map(|s| s.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return refuse(
            access,
            v1,
            404,
            "model_not_found",
            &format!("Model '{model_raw}' is not available here. Available models: {list}."),
            None,
        );
    };
    access.model = Some(model.clone());

    // Context guard.
    let lane = match kind {
        Kind::Chat | Kind::Generate | Kind::V1Chat => Lane::Chat,
        _ => Lane::Embed,
    };
    let mut est = 0;
    if lane == Lane::Chat {
        est = estimate_request(&body, &cfg.chars_per_token);
        let (out, assumed) = output_budget(&body, v1, cfg.default_num_predict);
        let ctx = shared.pinned[&model].context;
        access.est = Some(est);
        let est_m = with_margin(est, cfg.guard_margin);
        if est_m + out > ctx {
            shared.count_413();
            let pct = format!("{:.1}", cfg.guard_margin * 100.0);
            let pct = pct.trim_end_matches('0').trim_end_matches('.');
            let field = if v1 {
                "max_tokens"
            } else {
                "options.num_predict"
            };
            let how = if assumed {
                format!("no {field} was set, so the default of {out} was assumed")
            } else {
                format!("{field} is {out}")
            };
            let msg = format!(
                "The request does not fit the model's context: about {est} tokens of input (estimated, +{pct}% margin = {est_m}) + {out} tokens for the answer ({how}) = {} tokens, but {model} has a context of {ctx} tokens. Ollama would silently drop the start of the prompt. Shorten the input, or set {field} lower.",
                est_m + out
            );
            return refuse(access, v1, 413, "context_length_exceeded", &msg, None);
        }
    }

    // Normalise: strip the options that make Ollama reload the model, pin keep_alive.
    let client_stream = match kind {
        Kind::Chat | Kind::Generate => body.get("stream").and_then(Value::as_bool) != Some(false),
        Kind::V1Chat => body.get("stream").and_then(Value::as_bool) == Some(true),
        _ => false,
    };
    let mut removed = Vec::new();
    if let Some(obj) = body.as_object_mut() {
        if let Some(Value::Object(opts)) = obj.get_mut("options") {
            for k in STRIPPED_OPTIONS {
                if opts.remove(k).is_some() {
                    removed.push(k.to_string());
                }
            }
        }
        obj.insert("keep_alive".into(), Value::String(cfg.keep_alive.clone()));
        if matches!(kind, Kind::Chat | Kind::Generate) {
            obj.insert("stream".into(), Value::Bool(true));
        }
    }
    shared.count_stripped(&removed);
    let upstream_body = Bytes::from(body.to_string());
    drop(body);
    drop(raw);

    let long = lane == Lane::Chat && est >= cfg.long_prompt_tokens;
    let deadline = Instant::now() + Duration::from_secs_f64(wait_limit);
    access.lane = Some(lane.name());
    let (tx, rx) = oneshot::channel();
    let job = Job::new(
        client,
        class,
        kind,
        path,
        model,
        est,
        long,
        deadline,
        client_stream,
        upstream_body,
        access,
        tx,
    );
    match shared.submit(job) {
        Err(boxed) => {
            let (mut job, rej) = *boxed;
            job.access.status = rej.status;
            error_response(v1, rej.status, rej.code, &rej.msg, rej.retry_after)
        }
        Ok(guard) => {
            let r = rx.await;
            drop(guard);
            r.unwrap_or_else(|_| {
                error_response(
                    v1,
                    500,
                    "internal_error",
                    "The request was dropped inside the dispatcher.",
                    None,
                )
            })
        }
    }
}
