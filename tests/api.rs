//! Tests 1-5 and 17: the HTTP surface, normalisation, the guard and the response shapes.

mod common;
use common::*;
use serde_json::{json, Value};
use std::time::Duration;

const M: &str = "qwen:latest";

async fn one_backend(max: usize, reserve: usize, ctx: u64) -> (Mock, Disp) {
    one_backend_with(max, reserve, ctx, json!({})).await
}

async fn one_backend_with(max: usize, reserve: usize, ctx: u64, over: Value) -> (Mock, Disp) {
    let mock = Mock::start(&[M]).await;
    let c = cfg(
        vec![backend(
            "b1",
            mock.addr,
            max,
            reserve,
            &[(M, ctx, false), ("bge:latest", 8192, true)],
        )],
        over,
    );
    let d = start(c).await;
    (mock, d)
}

#[tokio::test]
async fn t01_auth() {
    let (mock, d) = one_backend(4, 1, 8000).await;
    let body = chat_body(M, "a", 0, None).to_string();
    let url = "/api/chat";

    // No key, wrong key, a malformed header.
    let r = call(d.addr, "POST", url, &[], Some(body.clone())).await;
    assert_eq!(r.status, 401);
    assert!(r.json()["error"].as_str().unwrap().contains("Bearer"));
    let r = call(
        d.addr,
        "POST",
        url,
        &[("authorization", "Bearer nope")],
        Some(body.clone()),
    )
    .await;
    assert_eq!(r.status, 401);
    let r = call(
        d.addr,
        "POST",
        url,
        &[("authorization", "Basic abc")],
        Some(body.clone()),
    )
    .await;
    assert_eq!(r.status, 401);
    // OpenAI shape under /v1.
    let r = call(
        d.addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(body.clone()),
    )
    .await;
    assert_eq!(r.status, 401);
    assert!(r.json()["error"]["message"].is_string());
    assert_eq!(r.json()["error"]["type"], "authentication_error");
    // Every path but /healthz needs a key.
    assert_eq!(call(d.addr, "GET", "/status", &[], None).await.status, 401);
    assert_eq!(call(d.addr, "GET", "/healthz", &[], None).await.status, 200);

    // A class the client may not use.
    let r = d
        .post(
            "gamma",
            url,
            &[("x-priority", "interactive")],
            &chat_body(M, "a", 0, None),
        )
        .await;
    assert_eq!(r.status, 403);
    assert!(r.json()["error"].as_str().unwrap().contains("batch"));
    // Not a class at all.
    let r = d
        .post(
            "alpha",
            url,
            &[("x-priority", "urgent")],
            &chat_body(M, "a", 0, None),
        )
        .await;
    assert_eq!(r.status, 400);

    // Forbidden paths, with a valid key.
    for (m, p) in [
        ("POST", "/api/pull"),
        ("POST", "/api/push"),
        ("POST", "/api/create"),
        ("DELETE", "/api/delete"),
        ("POST", "/api/copy"),
        ("POST", "/api/blobs/sha256:abc"),
        ("GET", "/api/blobs/sha256:abc"),
        ("GET", "/anything-else"),
    ] {
        let auth = format!("Bearer {}", key("alpha"));
        let r = call(
            d.addr,
            m,
            p,
            &[("authorization", auth.as_str())],
            Some("{}".into()),
        )
        .await;
        assert_eq!(r.status, 403, "{m} {p}");
    }
    assert!(
        mock.received().is_empty(),
        "the mock must see nothing: {:?}",
        mock.received()
    );
    d.stop().await;
}

#[tokio::test]
async fn t02_unpinned_model_is_404_and_never_reaches_the_backend() {
    let (mock, d) = one_backend(4, 1, 8000).await;
    for model in ["llama3:8b", "qwen:7b", "mistral"] {
        let r = d
            .post("alpha", "/api/chat", &[], &chat_body(model, "a", 0, None))
            .await;
        assert_eq!(r.status, 404, "{model}");
        let msg = r.json()["error"].as_str().unwrap().to_string();
        assert!(
            msg.contains("qwen:latest") && msg.contains("bge:latest"),
            "{msg}"
        );
    }
    // Generate, embed and v1 as well; the v1 error has OpenAI's shape.
    let r = d
        .post(
            "alpha",
            "/api/generate",
            &[],
            &json!({"model": "nope", "prompt": "p"}),
        )
        .await;
    assert_eq!(r.status, 404);
    let r = d
        .post(
            "alpha",
            "/api/embed",
            &[],
            &json!({"model": "nope", "input": "p"}),
        )
        .await;
    assert_eq!(r.status, 404);
    let r = d
        .post(
            "alpha",
            "/v1/chat/completions",
            &[],
            &chat_body("nope", "a", 0, None),
        )
        .await;
    assert_eq!(r.status, 404);
    assert_eq!(r.json()["error"]["code"], "model_not_found");
    assert!(r.json()["error"]["message"]
        .as_str()
        .unwrap()
        .contains("qwen:latest"));
    // A body without a model.
    let r = d
        .post("alpha", "/api/chat", &[], &json!({"messages": []}))
        .await;
    assert_eq!(r.status, 400);
    assert!(
        mock.received().is_empty(),
        "the mock must see nothing: {:?}",
        mock.received()
    );
    assert_eq!(d.status().await["counters"]["notPinned404"], 6);

    // A name without a tag means :latest.
    let r = d
        .post(
            "alpha",
            "/api/chat",
            &[],
            &chat_body("qwen", "ok", 0, Some(false)),
        )
        .await;
    assert_eq!(r.status, 200);
    assert_eq!(mock.received().len(), 1);
    d.stop().await;
}

#[tokio::test]
async fn t03_options_stripped_and_keep_alive_pinned() {
    let (mock, d) = one_backend(4, 1, 8000).await;
    let body = json!({
        "model": M,
        "messages": [{"role": "user", "content": "hi", "images": ["AAAA"]}],
        "stream": false,
        "keep_alive": "5m",
        "format": "json",
        "think": true,
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "options": {
            "num_ctx": 99999, "num_batch": 8, "num_gpu": 1, "main_gpu": 0, "num_thread": 4,
            "use_mmap": true, "use_mlock": true, "low_vram": true, "numa": true,
            "temperature": 0.3, "top_p": 0.9, "top_k": 20, "seed": 7, "num_predict": 50, "stop": ["x"]
        }
    });
    let r = d.post("alpha", "/api/chat", &[], &body).await;
    assert_eq!(r.status, 200, "{}", r.text());
    let got = &mock.received()[0].1;
    assert_eq!(
        got["options"],
        json!({"temperature": 0.3, "top_p": 0.9, "top_k": 20, "seed": 7, "num_predict": 50, "stop": ["x"]})
    );
    assert_eq!(got["keep_alive"], "2h");
    assert_eq!(got["format"], "json");
    assert_eq!(got["think"], true);
    assert_eq!(got["tools"], body["tools"]);
    assert_eq!(got["messages"], body["messages"]);
    // The client asked for no stream; the dispatcher always streams from Ollama.
    assert_eq!(got["stream"], true);

    let c = &d.status().await["counters"]["strippedOptions"];
    for o in [
        "num_ctx",
        "num_batch",
        "num_gpu",
        "main_gpu",
        "num_thread",
        "use_mmap",
        "use_mlock",
        "low_vram",
        "numa",
    ] {
        assert_eq!(c[o], 1, "{o}");
    }
    assert!(c.get("temperature").is_none());

    // keep_alive is set even when the client sent none, and on generate/embed too.
    let r = d
        .post(
            "alpha",
            "/api/generate",
            &[],
            &json!({"model": M, "prompt": "p", "stream": false, "options": {"num_ctx": 1}}),
        )
        .await;
    assert_eq!(r.status, 200);
    let r = d
        .post(
            "alpha",
            "/api/embed",
            &[],
            &json!({"model": "bge", "input": "p", "options": {"num_thread": 2}}),
        )
        .await;
    assert_eq!(r.status, 200);
    let rec = mock.received();
    assert_eq!(rec[1].1["keep_alive"], "2h");
    assert_eq!(rec[1].1["options"], json!({}));
    assert_eq!(rec[2].1["keep_alive"], "2h");
    d.stop().await;
}

#[tokio::test]
async fn t04_context_guard() {
    // Context 1000, assumed output 200, no margin (the margin has its own test below).
    let (mock, d) = one_backend_with(4, 1, 1000, json!({"guardMargin": 0})).await;
    let chat = |n: usize, extra: Value| {
        let mut b = json!({"model": M, "messages": [{"role": "user", "content": "x".repeat(n)}], "stream": false});
        if let Value::Object(o) = extra {
            for (k, v) in o {
                b[k] = v;
            }
        }
        b
    };
    // 3200 chars = 800 tokens + 200 assumed = exactly 1000: passes.
    let r = d
        .post("alpha", "/api/chat", &[], &chat(3200, json!({})))
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    // One more token: refused, and the message says what was assumed and why.
    let r = d
        .post("alpha", "/api/chat", &[], &chat(3204, json!({})))
        .await;
    assert_eq!(r.status, 413);
    let msg = r.json()["error"].as_str().unwrap().to_string();
    assert!(msg.contains("801") && msg.contains("200"), "{msg}");
    assert!(msg.contains("assumed"), "{msg}");
    assert!(msg.contains("1000"), "{msg}");
    assert!(
        msg.contains("silently drop the start of the prompt"),
        "{msg}"
    );
    // An explicit num_predict is used, and not called an assumption.
    let r = d
        .post(
            "alpha",
            "/api/chat",
            &[],
            &chat(3000, json!({"options": {"num_predict": 300}})),
        )
        .await;
    assert_eq!(r.status, 413);
    let msg = r.json()["error"].as_str().unwrap().to_string();
    assert!(
        msg.contains("750") && msg.contains("300") && !msg.contains("assumed"),
        "{msg}"
    );
    let r = d
        .post(
            "alpha",
            "/api/chat",
            &[],
            &chat(3000, json!({"options": {"num_predict": 250}})),
        )
        .await;
    assert_eq!(r.status, 200);
    // Cyrillic text counts more tokens per character: 2000 chars = 690 tokens passes, 2600 = 897 does not.
    let cyr = |n: usize| json!({"model": M, "prompt": "\u{44f}".repeat(n), "stream": false});
    assert_eq!(
        d.post("alpha", "/api/generate", &[], &cyr(2000))
            .await
            .status,
        200
    );
    assert_eq!(
        d.post("alpha", "/api/generate", &[], &cyr(2600))
            .await
            .status,
        413
    );
    // The system field, tools and a format schema count too.
    let r = d
        .post(
            "alpha",
            "/api/generate",
            &[],
            &json!({"model": M, "system": "x".repeat(4000), "prompt": "p"}),
        )
        .await;
    assert_eq!(r.status, 413);
    let r = d.post("alpha", "/api/chat", &[], &chat(100, json!({"tools": [{"type": "function", "function": {"name": "f", "description": "d".repeat(4000)}}]}))).await;
    assert_eq!(r.status, 413);
    // v1: max_tokens is the output budget, the error has OpenAI's shape.
    let r = d.post("alpha", "/v1/chat/completions", &[], &json!({"model": M, "messages": [{"role": "user", "content": "x".repeat(3000)}], "max_tokens": 300})).await;
    assert_eq!(r.status, 413);
    assert_eq!(r.json()["error"]["code"], "context_length_exceeded");
    assert!(r.json()["error"]["message"]
        .as_str()
        .unwrap()
        .contains("max_tokens"));
    // Embeddings are not guarded.
    let r = d
        .post(
            "alpha",
            "/api/embed",
            &[],
            &json!({"model": "bge", "input": "x".repeat(20000)}),
        )
        .await;
    assert_eq!(r.status, 200);

    assert_eq!(d.status().await["counters"]["guard413"], 6);
    // Refused requests never reached the mock: 200s only.
    assert_eq!(mock.received().len(), 4);
    d.stop().await;
}

#[tokio::test]
async fn t04b_context_guard_margin_and_digits() {
    // Default margin 10%: est 727 -> 800 + 200 = 1000 passes, est 728 -> 801 + 200 refused.
    let (mock, d) = one_backend(4, 1, 1000).await;
    let chat = |n: usize| json!({"model": M, "messages": [{"role": "user", "content": "x".repeat(n)}], "stream": false});
    assert_eq!(
        d.post("alpha", "/api/chat", &[], &chat(2908)).await.status,
        200
    );
    let r = d.post("alpha", "/api/chat", &[], &chat(2912)).await;
    assert_eq!(r.status, 413);
    let msg = r.json()["error"].as_str().unwrap().to_string();
    assert!(msg.contains("estimated, +10% margin"), "{msg}");
    assert!(
        msg.contains("728") && msg.contains("801") && msg.contains("1001"),
        "{msg}"
    );
    // Digits are one token each: 780 digits + 200 = 980 passes without margin math, 920 digits do not.
    let digits = |n: usize| json!({"model": M, "messages": [{"role": "user", "content": "7".repeat(n)}], "stream": false});
    assert_eq!(
        d.post("alpha", "/api/chat", &[], &digits(700)).await.status,
        200
    );
    assert_eq!(
        d.post("alpha", "/api/chat", &[], &digits(728)).await.status,
        413
    );
    assert_eq!(mock.received().len(), 2);
    d.stop().await;
    // An invalid margin is refused at start.
    let bad = cfg(
        vec![backend(
            "b",
            "127.0.0.1:1".parse().unwrap(),
            1,
            0,
            &[(M, 1000, false)],
        )],
        json!({"guardMargin": 1.5}),
    );
    assert!(ollama_dispatch::config::Config::from_json(&bad.to_string()).is_err());
}

#[tokio::test]
async fn t05_non_stream_is_joined_and_stream_passes_through() {
    let (mock, d) = one_backend(4, 1, 8000).await;

    // Non-stream chat: one JSON object in Ollama's shape, with the stats of the final line.
    let r = d
        .post(
            "alpha",
            "/api/chat",
            &[],
            &chat_body(M, "n1|tok=3|think=1|tc=1", 0, Some(false)),
        )
        .await;
    assert_eq!(r.status, 200);
    assert!(r
        .header("content-type")
        .unwrap()
        .starts_with("application/json"));
    assert!(r.header("x-backend").as_deref() == Some("b1"));
    assert!(r.header("x-queue-wait-ms").unwrap().parse::<u64>().is_ok());
    let j = r.json();
    assert_eq!(j["done"], true);
    assert_eq!(j["done_reason"], "stop");
    assert_eq!(j["prompt_eval_count"], 42);
    assert_eq!(j["eval_count"], 3);
    assert_eq!(j["message"]["role"], "assistant");
    assert_eq!(j["message"]["content"], "w0 w1 w2 ");
    assert_eq!(j["message"]["thinking"], "hmm");
    assert_eq!(j["message"]["tool_calls"][0]["function"]["name"], "f");
    assert_eq!(j["model"], M);

    // Non-stream generate keeps `context`.
    let r = d
        .post(
            "alpha",
            "/api/generate",
            &[],
            &json!({"model": M, "prompt": "g1|tok=2", "stream": false}),
        )
        .await;
    let j = r.json();
    assert_eq!(j["response"], "w0 w1 ");
    assert_eq!(j["context"], json!([1, 2, 3]));
    assert_eq!(j["eval_count"], 2);
    assert_eq!(j["done"], true);

    // Missing `stream` means true (Ollama's default): NDJSON, lines as they come.
    let mut s = d
        .open_post(
            "alpha",
            "/api/chat",
            &[],
            &chat_body(M, "s1|pf=100|tok=4|tms=200", 0, None),
        )
        .await;
    assert_eq!(s.status, 200);
    assert!(s
        .headers
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .starts_with("application/x-ndjson"));
    assert!(s.headers.get("x-backend").is_some());
    let mut lines = vec![];
    while let Some(l) = s.next_line().await {
        lines.push(l);
    }
    assert_eq!(lines.len(), 5, "4 tokens and the final line");
    let first: Value = serde_json::from_str(&lines[0].1).unwrap();
    assert_eq!(first["message"]["content"], "w0 ");
    let last: Value = serde_json::from_str(&lines[4].1).unwrap();
    assert_eq!(last["done"], true);
    assert_eq!(last["eval_count"], 4);
    // They arrived spread out over time, not in one piece at the end.
    let spread = lines[4].0.duration_since(lines[0].0);
    assert!(
        spread >= Duration::from_millis(500),
        "lines arrived together: {spread:?}"
    );

    // An error status from Ollama is relayed as is.
    let r = d
        .post(
            "alpha",
            "/api/chat",
            &[],
            &chat_body(M, "e1|st=400", 0, Some(false)),
        )
        .await;
    assert_eq!(r.status, 400);
    assert_eq!(r.json()["error"], "mock error");

    // Embeddings pass through, legacy shape too.
    let r = d
        .post(
            "alpha",
            "/api/embed",
            &[],
            &json!({"model": "bge", "input": "text"}),
        )
        .await;
    assert_eq!(r.json()["embeddings"][0][0], 0.1);
    let r = d
        .post(
            "alpha",
            "/api/embeddings",
            &[],
            &json!({"model": "bge", "prompt": "text"}),
        )
        .await;
    assert_eq!(r.json()["embedding"][2], 0.3);

    // Unqueued endpoints.
    let tags = d.get("alpha", "/api/tags").await.json();
    let names: Vec<String> = tags["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["name"].as_str().unwrap().to_string())
        .collect();
    assert!(names.contains(&M.to_string()) && names.contains(&"bge:latest".to_string()));
    assert_eq!(
        d.get("alpha", "/api/version").await.json()["version"],
        "0.0.0-mock"
    );
    assert_eq!(d.get("alpha", "/api/ps").await.status, 200);
    assert_eq!(mock.received().len(), 6);
    d.stop().await;
}

#[tokio::test]
async fn t17_openai_compatible_endpoint() {
    let (mock, d) = one_backend(4, 1, 8000).await;

    // Streamed: SSE passes through chunk by chunk; the first chunk marks the end of prefill.
    let body = json!({"model": M, "messages": [{"role": "user", "content": "v1|pf=100|tok=3|tms=150"}], "stream": true});
    let mut s = d
        .open_post("alpha", "/v1/chat/completions", &[], &body)
        .await;
    assert_eq!(s.status, 200);
    assert!(s
        .headers
        .get("content-type")
        .unwrap()
        .to_str()
        .unwrap()
        .starts_with("text/event-stream"));
    assert!(s.headers.get("x-backend").is_some());
    let mut data = vec![];
    while let Some((at, l)) = s.next_line().await {
        if l.starts_with("data:") {
            data.push((at, l));
        }
    }
    assert!(data.len() >= 5, "{data:?}");
    assert!(data.last().unwrap().1.contains("[DONE]"));
    assert!(data[0].1.contains("\"content\":\"w0 \""));
    assert!(
        data[2].0.duration_since(data[0].0) >= Duration::from_millis(200),
        "chunks arrived together"
    );

    // Not streamed: one OpenAI-style JSON object.
    let body = json!({"model": M, "messages": [{"role": "user", "content": "v2|tok=3"}]});
    let r = d.post("alpha", "/v1/chat/completions", &[], &body).await;
    assert_eq!(r.status, 200);
    let j = r.json();
    assert_eq!(j["choices"][0]["message"]["content"], "w0 w1 w2 ");
    assert_eq!(j["usage"]["prompt_tokens"], 42);
    assert!(r.header("x-queue-wait-ms").is_some());

    // The upstream body is the client's (stream flag included) with keep_alive added.
    let rec = mock.received();
    assert_eq!(rec[0].1["stream"], true);
    assert_eq!(rec[1].1.get("stream"), None);

    // Embeddings and the model list.
    let r = d
        .post(
            "alpha",
            "/v1/embeddings",
            &[],
            &json!({"model": "bge", "input": "text"}),
        )
        .await;
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["data"][0]["embedding"][1], 0.2);
    let r = d.get("alpha", "/v1/models").await.json();
    let ids: Vec<String> = r["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    assert!(ids.contains(&M.to_string()) && ids.contains(&"bge:latest".to_string()));

    // The access log carries the usage numbers of the streamed request.
    let lines = d.lines.lock().unwrap().clone();
    let l = lines
        .iter()
        .map(|l| serde_json::from_str::<Value>(l).unwrap())
        .find(|v| v["path"] == "/v1/chat/completions" && v["promptEvalCount"] == 42)
        .expect("a log line with usage");
    assert_eq!(l["evalCount"], 3);
    d.stop().await;
}

async fn post_raw_bytes(
    addr: std::net::SocketAddr,
    client: &str,
    path: &str,
    content_encoding: Option<&str>,
    body: Vec<u8>,
) -> (u16, Value) {
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper::client::conn::http1;
    use hyper::Request;
    use hyper_util::rt::TokioIo;
    use tokio::net::TcpStream;

    let io = TokioIo::new(TcpStream::connect(addr).await.unwrap());
    let (mut sender, conn) = http1::handshake(io).await.unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let mut builder = Request::builder()
        .method("POST")
        .uri(path)
        .header("host", addr.to_string())
        .header("authorization", format!("Bearer {}", key(client)))
        .header("content-type", "application/json");
    if let Some(enc) = content_encoding {
        builder = builder.header("content-encoding", enc);
    }
    let req = builder.body(Full::new(Bytes::from(body))).unwrap();
    let res = sender.send_request(req).await.unwrap();
    let status = res.status().as_u16();
    let bytes = res.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(Value::Null),
    )
}

#[tokio::test]
async fn t18_gzip_request_body() {
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    let (_mock, d) = one_backend_with(4, 1, 8000, json!({"maxBodyBytes": 1024})).await;

    // 1. Valid gzip request -> 200
    let payload = chat_body(M, "gz|tok=2", 0, Some(false)).to_string();
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(payload.as_bytes()).unwrap();
    let gz = enc.finish().unwrap();
    let (st, j) = post_raw_bytes(d.addr, "alpha", "/api/chat", Some("gzip"), gz).await;
    assert_eq!(st, 200, "body: {j}");
    assert_eq!(j["done"], true);

    // 2. Corrupt gzip body -> 400
    let (st, j) = post_raw_bytes(
        d.addr,
        "alpha",
        "/api/chat",
        Some("gzip"),
        b"not valid gzip".to_vec(),
    )
    .await;
    assert_eq!(st, 400, "body: {j}");

    // 3. Gzip bomb exceeding maxBodyBytes (1024) after decompression -> 413
    let bomb_json = chat_body(M, &"x".repeat(4096), 0, Some(false)).to_string();
    let mut enc = GzEncoder::new(Vec::new(), Compression::best());
    enc.write_all(bomb_json.as_bytes()).unwrap();
    let bomb = enc.finish().unwrap();
    assert!(bomb.len() < 1024, "compressed bomb should fit under limit");
    let (st, j) = post_raw_bytes(d.addr, "alpha", "/api/chat", Some("gzip"), bomb).await;
    assert_eq!(st, 413, "body: {j}");

    // 4. Unsupported Content-Encoding -> 415
    let (st, j) = post_raw_bytes(
        d.addr,
        "alpha",
        "/api/chat",
        Some("br"),
        payload.into_bytes(),
    )
    .await;
    assert_eq!(st, 415, "body: {j}");

    d.stop().await;
}
