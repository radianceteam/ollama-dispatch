//! Integration tests for unified GPU groups and preemption (managed backends, Docker Unix socket,
//! and HTTP hooks).

mod common;

use common::{call, cfg, chat_body, key, start, Kind, Mock};
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use ollama_dispatch::config::Config;
use ollama_dispatch::http::Body;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::net::{TcpListener, UnixListener};

#[tokio::test]
async fn t19_gpu_group_preempts_lower_priority_backend() {
    let prod = Mock::start(&["prod:latest"]).await;
    let bench = Mock::start(&["bench:latest"]).await;
    *bench.st.loaded.lock().unwrap() = vec!["bench:latest".into()];

    let c = cfg(
        vec![
            json!({
                "name": "prod",
                "url": format!("http://{}", prod.addr),
                "gpuGroup": "rtx3090",
                "gpuPriority": 100,
                "maxInFlight": 2,
                "reserveInteractive": 0,
                "models": { "prod:latest": { "context": 8192 } }
            }),
            json!({
                "name": "bench",
                "url": format!("http://{}", bench.addr),
                "gpuGroup": "rtx3090",
                "gpuPriority": 10,
                "unloadOnYield": true,
                "maxInFlight": 2,
                "reserveInteractive": 0,
                "models": { "bench:latest": { "context": 8192 } }
            }),
        ],
        json!({ "gpuGroups": { "rtx3090": {} } }),
    );
    let d = start(c).await;
    let addr = d.addr;

    // Start a slow request on the lower-priority `bench` backend.
    let bench_task = tokio::spawn(async move {
        let auth = format!("Bearer {}", key("alpha"));
        call(
            addr,
            "POST",
            "/api/chat",
            &[
                ("authorization", auth.as_str()),
                ("content-type", "application/json"),
                ("x-priority", "batch"),
            ],
            Some(chat_body("bench:latest", "b1|pf=3000|tok=2", 0, Some(false)).to_string()),
        )
        .await
    });
    bench.wait_for(Kind::Start, "b1").await;

    // Send a higher-priority request to `prod` sharing `rtx3090`.
    let prod_resp = d
        .post(
            "alpha",
            "/api/chat",
            &[("x-priority", "interactive")],
            &chat_body("prod:latest", "p1|pf=10|tok=2", 0, Some(false)),
        )
        .await;
    assert_eq!(
        prod_resp.status,
        200,
        "prod must succeed: {}",
        String::from_utf8_lossy(&prod_resp.body)
    );

    // The in-flight `bench` request must have been preempted with 503.
    let bench_resp = tokio::time::timeout(Duration::from_secs(3), bench_task)
        .await
        .expect("bench request should finish promptly after preemption")
        .unwrap();
    let bench_text = String::from_utf8_lossy(&bench_resp.body);
    assert_eq!(
        bench_resp.status, 503,
        "bench must be preempted: {bench_text}"
    );
    assert!(
        bench_text.contains("preempted"),
        "expected preempted message, got: {bench_text}"
    );

    // `bench` must have received an unload request (keep_alive: 0) before `prod` ran.
    let bench_reqs = bench.received();
    assert!(
        bench_reqs.iter().any(|(path, body)| {
            path == "/api/generate" && body.get("keep_alive").and_then(Value::as_i64) == Some(0)
        }),
        "expected unload request on bench, got: {bench_reqs:?}"
    );

    // Check /status reports gpuGroups and preempted503 counter.
    let v = d.status().await;
    assert_eq!(v["counters"]["preempted503"], 1);
    assert_eq!(v["gpuGroups"]["rtx3090"]["idle"], true);
    assert!(v["gpuGroups"]["rtx3090"]["preemptions"].as_u64().unwrap() >= 1);

    d.stop().await;
}

#[tokio::test]
async fn t20_gpu_group_docker_unix_socket_preempts_external_pod() {
    let prod = Mock::start(&["prod:latest"]).await;

    // Mock Docker Engine API over a temporary Unix domain socket.
    let sock_path = format!(
        "/tmp/ollama-dispatch-docker-test-{}.sock",
        std::process::id()
    );
    let _ = std::fs::remove_file(&sock_path);
    let listener = UnixListener::bind(&sock_path).unwrap();
    let docker_calls: Arc<Mutex<Vec<(String, String)>>> = Arc::new(Mutex::new(Vec::new()));
    let calls_cl = docker_calls.clone();
    let docker_task = tokio::spawn(async move {
        loop {
            let Ok((stream, _)) = listener.accept().await else {
                return;
            };
            let calls = calls_cl.clone();
            tokio::spawn(async move {
                let svc = hyper::service::service_fn(move |req: Request<Incoming>| {
                    let calls = calls.clone();
                    async move {
                        let method = req.method().as_str().to_string();
                        let pq = req
                            .uri()
                            .path_and_query()
                            .map(|x| x.as_str().to_string())
                            .unwrap_or_default();
                        calls.lock().unwrap().push((method.clone(), pq.clone()));
                        let resp = if method == "GET" && pq.starts_with("/containers/json") {
                            Response::builder()
                                .status(200)
                                .header("content-type", "application/json")
                                .body(Body::Full(Some(
                                    json!([{"Id": "deadbeef1234567890"}]).to_string().into(),
                                )))
                                .unwrap()
                        } else if method == "POST" && pq.contains("/kill") {
                            Response::builder()
                                .status(204)
                                .body(Body::Full(Some(bytes::Bytes::new())))
                                .unwrap()
                        } else if method == "POST" && pq.contains("/wait") {
                            Response::builder()
                                .status(200)
                                .header("content-type", "application/json")
                                .body(Body::Full(Some(
                                    json!({"StatusCode": 137}).to_string().into(),
                                )))
                                .unwrap()
                        } else {
                            Response::builder()
                                .status(404)
                                .body(Body::Full(Some(bytes::Bytes::new())))
                                .unwrap()
                        };
                        Ok::<_, std::convert::Infallible>(resp)
                    }
                });
                let _ = hyper::server::conn::http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), svc)
                    .await;
            });
        }
    });

    let c = cfg(
        vec![json!({
            "name": "prod",
            "url": format!("http://{}", prod.addr),
            "gpuGroup": "rtx3090",
            "gpuPriority": 100,
            "maxInFlight": 2,
            "reserveInteractive": 0,
            "models": { "prod:latest": { "context": 8192 } }
        })],
        json!({
            "gpuGroups": {
                "rtx3090": {
                    "preempt": {
                        "dockerLabel": "ollama-dispatch.preemptible=rtx3090",
                        "dockerSocket": sock_path,
                        "dockerSignal": "SIGKILL",
                        "settleMillis": 10
                    }
                }
            }
        }),
    );
    let d = start(c).await;

    let r = d
        .post(
            "alpha",
            "/api/chat",
            &[("x-priority", "interactive")],
            &chat_body("prod:latest", "p1|pf=10|tok=2", 0, Some(false)),
        )
        .await;
    assert_eq!(
        r.status,
        200,
        "prod request failed: {}",
        String::from_utf8_lossy(&r.body)
    );

    let calls = docker_calls.lock().unwrap().clone();
    assert!(
        calls
            .iter()
            .any(|(m, p)| m == "GET" && p.starts_with("/containers/json")),
        "expected docker list call, got: {calls:?}"
    );
    assert!(
        calls
            .iter()
            .any(|(m, p)| m == "POST" && p == "/containers/deadbeef1234567890/kill?signal=SIGKILL"),
        "expected docker kill call, got: {calls:?}"
    );
    assert!(
        calls
            .iter()
            .any(|(m, p)| m == "POST" && p.starts_with("/containers/deadbeef1234567890/wait")),
        "expected docker wait call, got: {calls:?}"
    );

    let v = d.status().await;
    assert_eq!(v["gpuGroups"]["rtx3090"]["preemptions"], 1);
    assert_eq!(v["gpuGroups"]["rtx3090"]["idle"], true);

    d.stop().await;
    docker_task.abort();
    let _ = std::fs::remove_file(&sock_path);
}

#[tokio::test]
async fn t21_gpu_group_http_hook_and_config_validation() {
    // Config validation checks.
    let bad_group = Config::from_json(
        &json!({
            "backends": [{
                "name": "a",
                "url": "http://127.0.0.1:11434",
                "gpuGroup": "missing",
                "models": { "m:latest": { "context": 4096 } }
            }]
        })
        .to_string(),
    );
    assert!(bad_group.is_err());

    let empty_preempt = Config::from_json(
        &json!({
            "gpuGroups": { "g": { "preempt": {} } },
            "backends": [{
                "name": "a",
                "url": "http://127.0.0.1:11434",
                "gpuGroup": "g",
                "models": { "m:latest": { "context": 4096 } }
            }]
        })
        .to_string(),
    );
    assert!(empty_preempt.is_err());

    // Live HTTP hook test.
    let prod = Mock::start(&["prod:latest"]).await;
    let hook_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let hook_addr = hook_listener.local_addr().unwrap();
    let hook_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let hb = hook_bodies.clone();
    let hook_task = tokio::spawn(async move {
        loop {
            let Ok((sock, _)) = hook_listener.accept().await else {
                return;
            };
            let hb = hb.clone();
            tokio::spawn(async move {
                let svc = hyper::service::service_fn(move |req: Request<Incoming>| {
                    let hb = hb.clone();
                    async move {
                        let bytes = req.into_body().collect().await.unwrap().to_bytes();
                        if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                            hb.lock().unwrap().push(v);
                        }
                        Ok::<_, std::convert::Infallible>(
                            Response::builder()
                                .status(200)
                                .header("content-type", "application/json")
                                .body(Full::new(bytes::Bytes::from(r#"{"preempted":true}"#)))
                                .unwrap(),
                        )
                    }
                });
                let _ = hyper::server::conn::http1::Builder::new()
                    .serve_connection(TokioIo::new(sock), svc)
                    .await;
            });
        }
    });

    let c = cfg(
        vec![json!({
            "name": "prod",
            "url": format!("http://{}", prod.addr),
            "gpuGroup": "rtx3090",
            "gpuPriority": 100,
            "maxInFlight": 2,
            "reserveInteractive": 0,
            "models": { "prod:latest": { "context": 8192 } }
        })],
        json!({
            "gpuGroups": {
                "rtx3090": {
                    "preempt": {
                        "httpHook": format!("http://{hook_addr}/preempt"),
                        "settleMillis": 10
                    }
                }
            }
        }),
    );
    let d = start(c).await;

    let r = d
        .post(
            "alpha",
            "/api/chat",
            &[("x-priority", "interactive")],
            &chat_body("prod:latest", "p1|pf=10|tok=2", 0, Some(false)),
        )
        .await;
    assert_eq!(
        r.status,
        200,
        "prod request failed: {}",
        String::from_utf8_lossy(&r.body)
    );

    let seen = hook_bodies.lock().unwrap().clone();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0]["group"], "rtx3090");
    assert_eq!(seen[0]["backend"], "prod");
    assert_eq!(seen[0]["reason"], "preempt");

    d.stop().await;
    hook_task.abort();
}
