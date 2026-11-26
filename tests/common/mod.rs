//! Test support: an in-process mock Ollama with a controllable prefill delay, token delay and
//! failures, a tiny HTTP client, and helpers to start the dispatcher.
//!
//! The mock reads its instructions from the last message / prompt of a request, written as
//! `name|key=value|key=value`. The part before the first `|` is the request's name in the event log.
//!   pf=<ms>   prefill delay before the first line      tok=<n>  number of tokens (default 3)
//!   tms=<ms>  delay between tokens                      st=<code>  answer with that status and an error body
//!   drop=1    close the connection after reading the request, without an answer
//!   think=1   add a `thinking` field to the first line  tc=1  add a tool call to the last token line
//!   ans=<s>   one token with this text instead of w0 w1 ...
#![allow(dead_code)]

use bytes::Bytes;
use http_body_util::BodyExt;
use hyper::body::Incoming;
use hyper::header::HeaderMap;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use ollama_dispatch::auth::sha256_hex;
use ollama_dispatch::config::{load_clients, Config};
use ollama_dispatch::http::Body;
use ollama_dispatch::log::Log;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;

// ---- mock Ollama ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ProbeMode {
    Ok,
    Fail,
    Hang,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Start,
    FirstLine,
    End,
    Abort,
}

#[derive(Clone, Debug)]
pub struct Ev {
    pub kind: Kind,
    pub name: String,
    pub at: Instant,
    pub seq: u64,
}

pub struct MockState {
    pub events: Mutex<Vec<Ev>>,
    pub received: Mutex<Vec<(String, Value)>>,
    pub probe: Mutex<ProbeMode>,
    pub loaded: Mutex<Vec<String>>,
    pub tags: Mutex<Vec<String>>,
    seq: AtomicU64,
}

impl MockState {
    fn event(&self, kind: Kind, name: &str) {
        let seq = self.seq.fetch_add(1, Ordering::SeqCst);
        self.events.lock().unwrap().push(Ev {
            kind,
            name: name.to_string(),
            at: Instant::now(),
            seq,
        });
    }
}

pub struct Mock {
    pub addr: SocketAddr,
    pub st: Arc<MockState>,
    task: JoinHandle<()>,
}

impl Mock {
    pub async fn start(tags: &[&str]) -> Mock {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let st = Arc::new(MockState {
            events: Mutex::new(vec![]),
            received: Mutex::new(vec![]),
            probe: Mutex::new(ProbeMode::Ok),
            loaded: Mutex::new(vec![]),
            tags: Mutex::new(tags.iter().map(|s| s.to_string()).collect()),
            seq: AtomicU64::new(0),
        });
        let s2 = st.clone();
        let task = tokio::spawn(async move {
            loop {
                let Ok((sock, _)) = listener.accept().await else {
                    return;
                };
                let st = s2.clone();
                tokio::spawn(async move {
                    let svc = hyper::service::service_fn(move |req| mock_svc(st.clone(), req));
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(sock), svc)
                        .await;
                });
            }
        });
        Mock { addr, st, task }
    }

    /// Close the listening socket: later connections are refused.
    pub fn kill(&self) {
        self.task.abort();
    }

    pub fn set_probe(&self, m: ProbeMode) {
        *self.st.probe.lock().unwrap() = m;
    }

    pub fn events(&self) -> Vec<Ev> {
        self.st.events.lock().unwrap().clone()
    }

    /// Names in the order their requests started.
    pub fn starts(&self) -> Vec<String> {
        self.events()
            .into_iter()
            .filter(|e| e.kind == Kind::Start)
            .map(|e| e.name)
            .collect()
    }

    pub fn received(&self) -> Vec<(String, Value)> {
        self.st.received.lock().unwrap().clone()
    }

    pub fn find(&self, kind: Kind, name: &str) -> Option<Ev> {
        self.events()
            .into_iter()
            .find(|e| e.kind == kind && e.name == name)
    }

    pub async fn wait_for(&self, kind: Kind, name: &str) -> Ev {
        for _ in 0..1000 {
            if let Some(e) = self.find(kind.clone(), name) {
                return e;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!(
            "mock never saw {kind:?} for {name}; events: {:?}",
            self.events()
        );
    }
}

type MockErr = Box<dyn std::error::Error + Send + Sync>;

fn marker_of(body: &Value) -> String {
    if let Some(m) = body
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|a| a.last())
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
    {
        return m.to_string();
    }
    for k in ["prompt", "input"] {
        match body.get(k) {
            Some(Value::String(s)) => return s.clone(),
            Some(Value::Array(a)) => {
                if let Some(Value::String(s)) = a.first() {
                    return s.clone();
                }
            }
            _ => {}
        }
    }
    String::new()
}

fn params(marker: &str) -> (String, HashMap<String, String>) {
    let mut parts = marker.split('|');
    let name = parts.next().unwrap_or("").to_string();
    let map = parts
        .filter_map(|p| p.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    (name, map)
}

fn num(p: &HashMap<String, String>, k: &str, d: u64) -> u64 {
    p.get(k).and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// Records an Abort when dropped before `finish`: the client closed the connection.
struct AbortGuard {
    st: Arc<MockState>,
    name: String,
    done: bool,
}

impl Drop for AbortGuard {
    fn drop(&mut self) {
        if !self.done {
            self.st.event(Kind::Abort, &self.name);
        }
    }
}

fn json_resp(status: u16, v: &Value) -> Response<Body> {
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .body(Body::Full(Some(Bytes::from(v.to_string()))))
        .unwrap()
}

async fn mock_svc(st: Arc<MockState>, req: Request<Incoming>) -> Result<Response<Body>, MockErr> {
    let path = req.uri().path().to_string();
    if req.method() == hyper::Method::GET {
        let mode = *st.probe.lock().unwrap();
        return Ok(match path.as_str() {
            "/api/version" => match mode {
                ProbeMode::Ok => json_resp(200, &json!({"version": "0.0.0-mock"})),
                ProbeMode::Fail => json_resp(500, &json!({"error": "down"})),
                ProbeMode::Hang => {
                    tokio::time::sleep(Duration::from_secs(60)).await;
                    json_resp(500, &json!({}))
                }
            },
            "/api/ps" => {
                let l = st.loaded.lock().unwrap().clone();
                json_resp(
                    200,
                    &json!({"models": l.iter().map(|m| json!({"name": m, "model": m})).collect::<Vec<_>>()}),
                )
            }
            "/api/tags" => {
                let t = st.tags.lock().unwrap().clone();
                json_resp(
                    200,
                    &json!({"models": t.iter().map(|m| json!({"name": m, "model": m, "size": 1})).collect::<Vec<_>>()}),
                )
            }
            _ => json_resp(404, &json!({"error": "not found"})),
        });
    }
    let bytes = req.into_body().collect().await?.to_bytes();
    let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    let marker = marker_of(&body);
    let (name, p) = params(&marker);
    st.received
        .lock()
        .unwrap()
        .push((path.clone(), body.clone()));
    st.event(Kind::Start, &name);
    let mut guard = AbortGuard {
        st: st.clone(),
        name: name.clone(),
        done: false,
    };
    if p.contains_key("drop") {
        guard.done = true;
        return Err("dropped on purpose".into());
    }
    if let Some(code) = p.get("st").and_then(|c| c.parse::<u16>().ok()) {
        guard.done = true;
        st.event(Kind::End, &name);
        return Ok(json_resp(code, &json!({"error": "mock error"})));
    }
    let pf = num(&p, "pf", 0);
    let tms = num(&p, "tms", 0);
    let ntok = num(&p, "tok", 3) as usize;
    let tokens: Vec<String> = match p.get("ans") {
        Some(a) => vec![a.clone()],
        None => (0..ntok).map(|i| format!("w{i} ")).collect(),
    };

    // Embeddings: one answer after the delay.
    if path.contains("embed") {
        tokio::time::sleep(Duration::from_millis(pf)).await;
        guard.done = true;
        st.event(Kind::FirstLine, &name);
        st.event(Kind::End, &name);
        let v = match path.as_str() {
            "/v1/embeddings" => {
                json!({"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}], "usage": {"prompt_tokens": 3, "total_tokens": 3}})
            }
            "/api/embeddings" => json!({"embedding": [0.1, 0.2, 0.3]}),
            _ => json!({"model": "mock", "embeddings": [[0.1, 0.2, 0.3]], "prompt_eval_count": 3}),
        };
        return Ok(json_resp(200, &v));
    }

    // Like Ollama, nothing (not even the head) is sent until the prefill is over.
    tokio::time::sleep(Duration::from_millis(pf)).await;
    let v1 = path.starts_with("/v1/");
    let stream = body.get("stream").and_then(Value::as_bool) != Some(false)
        && !(v1 && body.get("stream").is_none());
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let (model_a, model_b) = (model.clone(), model.clone());
    let think = p.contains_key("think");
    let tc = p.contains_key("tc");
    let generate = path == "/api/generate";

    let line = move |i: usize, tok: &str, last: bool| -> String {
        let model = &model_a;
        if v1 {
            let fin = if last { json!("stop") } else { Value::Null };
            return format!(
                "data: {}\n\n",
                json!({"id": "x", "object": "chat.completion.chunk", "model": model,
                       "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": fin}]})
            );
        }
        if generate {
            return format!(
                "{}\n",
                json!({"model": model, "created_at": "t", "response": tok, "done": false})
            );
        }
        let mut msg = json!({"role": "assistant", "content": tok});
        if think && i == 0 {
            msg["thinking"] = json!("hmm");
        }
        if tc && last {
            msg["tool_calls"] = json!([{"function": {"name": "f", "arguments": {}}}]);
        }
        format!(
            "{}\n",
            json!({"model": model, "created_at": "t", "message": msg, "done": false})
        )
    };
    let final_line = move |n: usize| -> String {
        let model = &model_b;
        if v1 {
            return format!(
                "data: {}\n\ndata: [DONE]\n\n",
                json!({"id": "x", "object": "chat.completion.chunk", "model": model, "choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": n}})
            );
        }
        if generate {
            return format!(
                "{}\n",
                json!({"model": model, "created_at": "t", "response": "", "done": true, "done_reason": "stop", "context": [1, 2, 3], "total_duration": 5, "prompt_eval_count": 42, "eval_count": n})
            );
        }
        format!(
            "{}\n",
            json!({"model": model, "created_at": "t", "message": {"role": "assistant", "content": ""}, "done": true, "done_reason": "stop", "total_duration": 5, "prompt_eval_count": 42, "eval_count": n})
        )
    };

    if v1 && !stream {
        tokio::time::sleep(Duration::from_millis(tms * tokens.len() as u64)).await;
        guard.done = true;
        st.event(Kind::FirstLine, &name);
        st.event(Kind::End, &name);
        return Ok(json_resp(
            200,
            &json!({"id": "x", "object": "chat.completion", "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": tokens.concat()}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 42, "completion_tokens": tokens.len()}}),
        ));
    }

    let (tx, rx) = mpsc::channel::<Bytes>(8);
    let st2 = st.clone();
    tokio::spawn(async move {
        let mut guard = guard;
        let n = tokens.len();
        for (i, t) in tokens.iter().enumerate() {
            if i > 0 && tms > 0 {
                tokio::select! {
                    _ = tokio::time::sleep(Duration::from_millis(tms)) => {}
                    _ = tx.closed() => return,
                }
            }
            if i == 0 {
                st2.event(Kind::FirstLine, &guard.name);
            }
            if tx.send(Bytes::from(line(i, t, i + 1 == n))).await.is_err() {
                return;
            }
        }
        if tx.send(Bytes::from(final_line(n))).await.is_err() {
            return;
        }
        guard.done = true;
        st2.event(Kind::End, &guard.name);
    });
    let ct = if v1 {
        "text/event-stream"
    } else {
        "application/x-ndjson"
    };
    Ok(Response::builder()
        .status(200)
        .header("content-type", ct)
        .body(Body::Chan(rx))
        .unwrap())
}

// ---- HTTP client ---------------------------------------------------------------------------

struct ConnGuard(JoinHandle<()>);
impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.abort();
    }
}

pub struct Stream {
    pub status: u16,
    pub headers: HeaderMap,
    body: Incoming,
    buf: Vec<u8>,
    _conn: ConnGuard,
}

pub struct Reply {
    pub status: u16,
    pub headers: HeaderMap,
    pub body: Bytes,
}

impl Reply {
    pub fn json(&self) -> Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("not JSON ({e}): {}", self.text()))
    }
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).to_string()
    }
    pub fn header(&self, k: &str) -> Option<String> {
        self.headers
            .get(k)
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
    }
}

/// Send a request and return as soon as the response head is here.
pub async fn open(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<String>,
) -> Stream {
    let sock = TcpStream::connect(addr).await.unwrap();
    let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(sock))
        .await
        .unwrap();
    let guard = ConnGuard(tokio::spawn(async move {
        let _ = conn.await;
    }));
    let mut rb = Request::builder()
        .method(method)
        .uri(path)
        .header("host", "test");
    for (k, v) in headers {
        rb = rb.header(*k, *v);
    }
    let req = rb
        .body(http_body_util::Full::new(Bytes::from(
            body.unwrap_or_default(),
        )))
        .unwrap();
    let resp = sender.send_request(req).await.unwrap();
    let (parts, body) = resp.into_parts();
    Stream {
        status: parts.status.as_u16(),
        headers: parts.headers,
        body,
        buf: vec![],
        _conn: guard,
    }
}

impl Stream {
    /// The next complete line of the body and the moment it arrived.
    pub async fn next_line(&mut self) -> Option<(Instant, String)> {
        loop {
            if let Some(nl) = self.buf.iter().position(|c| *c == b'\n') {
                let line: Vec<u8> = self.buf.drain(..=nl).collect();
                return Some((
                    Instant::now(),
                    String::from_utf8_lossy(&line).trim_end().to_string(),
                ));
            }
            match self.body.frame().await {
                Some(Ok(f)) => {
                    if let Ok(d) = f.into_data() {
                        self.buf.extend_from_slice(&d);
                    }
                }
                _ => {
                    if self.buf.is_empty() {
                        return None;
                    }
                    let l = String::from_utf8_lossy(&std::mem::take(&mut self.buf)).to_string();
                    return Some((Instant::now(), l));
                }
            }
        }
    }

    pub async fn finish(mut self) -> Reply {
        let mut all = std::mem::take(&mut self.buf);
        while let Some(Ok(f)) = self.body.frame().await {
            if let Ok(d) = f.into_data() {
                all.extend_from_slice(&d);
            }
        }
        Reply {
            status: self.status,
            headers: self.headers.clone(),
            body: Bytes::from(all),
        }
    }
}

pub async fn call(
    addr: SocketAddr,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<String>,
) -> Reply {
    open(addr, method, path, headers, body).await.finish().await
}

pub async fn until(timeout: Duration, mut f: impl FnMut() -> bool) -> bool {
    let end = Instant::now() + timeout;
    loop {
        if f() {
            return true;
        }
        if Instant::now() > end {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

// ---- dispatcher setup ----------------------------------------------------------------------

pub fn key(name: &str) -> String {
    format!("key-{name}")
}

pub fn backend(
    name: &str,
    addr: SocketAddr,
    max: usize,
    reserve: usize,
    models: &[(&str, u64, bool)],
) -> Value {
    let mut m = serde_json::Map::new();
    for (n, ctx, embed) in models {
        m.insert(n.to_string(), json!({"context": ctx, "embed": embed}));
    }
    json!({
        "name": name,
        "url": format!("http://{addr}"),
        "maxInFlight": max,
        "reserveInteractive": reserve,
        "embedMaxInFlight": 2,
        "models": m,
    })
}

/// A config with short durations; `over` replaces top-level keys.
pub fn cfg(backends: Vec<Value>, over: Value) -> Value {
    let mut c = json!({
        "listen": 0,
        "keepAlive": "2h",
        "longPromptTokens": 200,
        "longAgingSeconds": 1,
        "defaultNumPredict": 200,
        "deadlineSeconds": {"interactive": 30, "batch": 30},
        "upstreamMaxSeconds": 30,
        "drainSeconds": 20,
        "probeSeconds": 1,
        "backends": backends,
    });
    if let Value::Object(o) = over {
        for (k, v) in o {
            c[k] = v;
        }
    }
    c
}

pub fn clients() -> Value {
    let mk = |name: &str, classes: Value, default: &str, max_q: u64| json!({"name": name, "keySha256": sha256_hex(key(name).as_bytes()), "classes": classes, "defaultClass": default, "maxQueued": max_q});
    json!({"clients": [
        mk("alpha", json!(["interactive", "batch"]), "batch", 50),
        mk("beta", json!(["interactive", "batch"]), "batch", 50),
        mk("gamma", json!(["batch"]), "batch", 50),
        mk("small", json!(["interactive", "batch"]), "batch", 2),
    ]})
}

pub struct Disp {
    pub addr: SocketAddr,
    pub server: Option<ollama_dispatch::Server>,
    pub lines: Arc<Mutex<Vec<String>>>,
}

pub async fn start(cfg: Value) -> Disp {
    let cfg = Config::from_json(&cfg.to_string()).expect("config");
    let tmp =
        std::env::temp_dir().join(format!("od-test-{}-{}.json", std::process::id(), rand_id()));
    std::fs::write(&tmp, clients().to_string()).unwrap();
    let cl = load_clients(tmp.to_str().unwrap()).expect("clients");
    let _ = std::fs::remove_file(&tmp);
    let lines = Arc::new(Mutex::new(Vec::new()));
    let l2 = lines.clone();
    let log = Log::with_sink(move |s| l2.lock().unwrap().push(s.to_string()));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let server = ollama_dispatch::start(cfg, cl, log, Some(listener))
        .await
        .expect("start");
    Disp {
        addr: server.addr,
        server: Some(server),
        lines,
    }
}

pub fn rand_id() -> u64 {
    static N: AtomicU64 = AtomicU64::new(0);
    N.fetch_add(1, Ordering::SeqCst) * 1_000_003
        + std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos() as u64
}

impl Disp {
    pub async fn post(
        &self,
        client: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &Value,
    ) -> Reply {
        self.open_post(client, path, headers, body)
            .await
            .finish()
            .await
    }

    pub async fn open_post(
        &self,
        client: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &Value,
    ) -> Stream {
        let auth = format!("Bearer {}", key(client));
        let mut h: Vec<(&str, &str)> = vec![
            ("authorization", auth.as_str()),
            ("content-type", "application/json"),
        ];
        h.extend_from_slice(headers);
        open(self.addr, "POST", path, &h, Some(body.to_string())).await
    }

    pub async fn get(&self, client: &str, path: &str) -> Reply {
        let auth = format!("Bearer {}", key(client));
        call(
            self.addr,
            "GET",
            path,
            &[("authorization", auth.as_str())],
            None,
        )
        .await
    }

    pub async fn status(&self) -> Value {
        self.get("alpha", "/status").await.json()
    }

    /// Queued requests of one client in a lane/class, from /status.
    pub async fn queued(&self, lane: &str, class: &str, client: &str) -> u64 {
        self.status().await["queues"][lane][class][client]
            .as_u64()
            .unwrap_or(0)
    }

    pub async fn wait_queued(&self, lane: &str, class: &str, client: &str, n: u64) {
        for _ in 0..500 {
            if self.queued(lane, class, client).await == n {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("queue {lane}/{class}/{client} never reached {n}");
    }

    pub async fn stop(mut self) {
        if let Some(s) = self.server.take() {
            s.shutdown().await;
        }
    }
}

/// An Ollama chat body. `pad` characters of filler make a long request without affecting the marker.
pub fn chat_body(model: &str, marker: &str, pad: usize, stream: Option<bool>) -> Value {
    let mut msgs = vec![];
    if pad > 0 {
        msgs.push(json!({"role": "system", "content": "x".repeat(pad)}));
    }
    msgs.push(json!({"role": "user", "content": marker}));
    let mut b = json!({"model": model, "messages": msgs});
    if let Some(s) = stream {
        b["stream"] = json!(s);
    }
    b
}

pub fn pos(events: &[Ev], kind: Kind, name: &str) -> usize {
    events
        .iter()
        .position(|e| e.kind == kind && e.name == name)
        .unwrap_or_else(|| panic!("no {kind:?} for {name} in {events:?}"))
}
