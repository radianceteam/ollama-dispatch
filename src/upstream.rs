//! Streaming calls to Ollama: one fresh connection per attempt, explicit timeouts, retry only
//! when Ollama cannot have received the request, and abort when the client goes away.
//!
//! Timeouts: connect 10 s, `upstreamMaxSeconds` for the whole call (connect, prefill, generation),
//! 5 s for probes. Nothing else limits a response, so a long prefill is never cut by a default.

use crate::config::BackendCfg;
use crate::http::{full, Body, Resp};
use crate::scheduler::{Job, Kind, Shared, Slot};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::rt::{Read, ReadBufCursor, Write};
use hyper::{Method, Request, Uri};
use hyper_rustls::{HttpsConnector, HttpsConnectorBuilder};
use hyper_util::client::legacy::connect::HttpConnector;
use serde_json::{json, Value};
use std::error::Error as StdError;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tower_service::Service;

pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(5);
pub const MAX_ATTEMPTS: u32 = 3;

pub type Connector = HttpsConnector<HttpConnector>;

pub fn make_connector() -> Connector {
    let mut http = HttpConnector::new();
    http.enforce_http(false);
    http.set_nodelay(true);
    http.set_connect_timeout(Some(CONNECT_TIMEOUT));
    HttpsConnectorBuilder::new()
        .with_webpki_roots()
        .https_or_http()
        .enable_http1()
        .wrap_connector(http)
}

pub struct Endpoint {
    pub uri: Uri,
    pub host_header: String,
    pub prefix: String,
    pub token: Option<String>,
}

impl Endpoint {
    pub fn from_cfg(b: &BackendCfg) -> Result<Endpoint, String> {
        let u: Uri = b
            .url
            .parse()
            .map_err(|e| format!("backend {}: {e}", b.name))?;
        let scheme = u.scheme_str().unwrap_or("http").to_string();
        let authority = u
            .authority()
            .ok_or_else(|| format!("backend {}: url has no host", b.name))?
            .clone();
        let uri = Uri::builder()
            .scheme(scheme.as_str())
            .authority(authority.clone())
            .path_and_query("/")
            .build()
            .map_err(|e| format!("backend {}: {e}", b.name))?;
        Ok(Endpoint {
            uri,
            host_header: authority.to_string(),
            prefix: u.path().trim_end_matches('/').to_string(),
            token: b.token.clone(),
        })
    }
}

/// Wraps the socket to learn whether any byte of the request left us.
struct CountIo<T> {
    inner: T,
    wrote: Arc<AtomicBool>,
}

impl<T: Read + Unpin> Read for CountIo<T> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: ReadBufCursor<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl<T: Write + Unpin> Write for CountIo<T> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        let r = Pin::new(&mut self.inner).poll_write(cx, buf);
        if let Poll::Ready(Ok(n)) = &r {
            if *n > 0 {
                self.wrote.store(true, Ordering::SeqCst);
            }
        }
        r
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        let r = Pin::new(&mut self.inner).poll_write_vectored(cx, bufs);
        if let Poll::Ready(Ok(n)) = &r {
            if *n > 0 {
                self.wrote.store(true, Ordering::SeqCst);
            }
        }
        r
    }
}

/// The connection task. Dropping this closes the socket, which is how Ollama learns that the
/// client is gone and stops computing.
pub struct Conn {
    task: JoinHandle<()>,
}

impl Drop for Conn {
    fn drop(&mut self) {
        self.task.abort();
    }
}

#[derive(Debug)]
pub enum UpError {
    /// Refused, or reset before any byte of the request was written: Ollama cannot have it.
    Retryable(String),
    /// `upstreamMaxSeconds` passed.
    Timeout,
    Failed(String),
}

fn io_kind(e: &(dyn StdError + 'static)) -> Option<io::ErrorKind> {
    let mut cur: Option<&(dyn StdError + 'static)> = Some(e);
    while let Some(c) = cur {
        if let Some(io) = c.downcast_ref::<io::Error>() {
            return Some(io.kind());
        }
        cur = c.source();
    }
    None
}

fn reset_like(e: &hyper::Error) -> bool {
    e.is_canceled()
        || e.is_closed()
        || e.is_incomplete_message()
        || matches!(
            io_kind(e),
            Some(
                io::ErrorKind::ConnectionReset
                    | io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionAborted
                    | io::ErrorKind::UnexpectedEof
            )
        )
}

/// Open a connection and send one request; resolves when the response head arrives.
pub async fn send(
    shared: &Shared,
    b: usize,
    method: Method,
    path: &str,
    body: Bytes,
    deadline: Instant,
) -> Result<(hyper::http::response::Parts, Incoming, Conn), UpError> {
    let ep = &shared.endpoints[b];
    let fut = async {
        let mut connector = shared.connector.clone();
        std::future::poll_fn(|cx| connector.poll_ready(cx))
            .await
            .map_err(|e| UpError::Failed(format!("connector: {e}")))?;
        let io = match tokio::time::timeout(CONNECT_TIMEOUT, connector.call(ep.uri.clone())).await {
            Err(_) => {
                return Err(UpError::Failed(
                    "connecting to the model server timed out after 10 s".into(),
                ))
            }
            Ok(Err(e)) => {
                let src: &(dyn StdError + 'static) = &*e;
                return Err(if io_kind(src) == Some(io::ErrorKind::ConnectionRefused) {
                    UpError::Retryable("connection refused".into())
                } else {
                    UpError::Failed(format!("cannot connect to the model server: {e}"))
                });
            }
            Ok(Ok(io)) => io,
        };
        let wrote = Arc::new(AtomicBool::new(false));
        let io = CountIo {
            inner: io,
            wrote: wrote.clone(),
        };
        let (mut sender, conn) = hyper::client::conn::http1::handshake::<_, Full<Bytes>>(io)
            .await
            .map_err(|e| UpError::Failed(format!("handshake: {e}")))?;
        let conn = Conn {
            task: tokio::spawn(async move {
                let _ = conn.await;
            }),
        };
        let mut rb = Request::builder()
            .method(method)
            .uri(format!("{}{}", ep.prefix, path))
            .header("host", ep.host_header.as_str())
            .header("content-type", "application/json");
        if let Some(t) = &ep.token {
            rb = rb.header("authorization", format!("Bearer {t}"));
        }
        let req = rb
            .body(Full::new(body))
            .map_err(|e| UpError::Failed(format!("bad request: {e}")))?;
        match sender.send_request(req).await {
            Ok(resp) => {
                let (parts, inc) = resp.into_parts();
                Ok((parts, inc, conn))
            }
            Err(e) => {
                if !wrote.load(Ordering::SeqCst) && reset_like(&e) {
                    Err(UpError::Retryable(
                        "connection reset before the request was sent".into(),
                    ))
                } else {
                    Err(UpError::Failed(format!(
                        "the connection to the model server failed: {e}"
                    )))
                }
            }
        }
    };
    match tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), fut).await {
        Ok(r) => r,
        Err(_) => Err(UpError::Timeout),
    }
}

/// A short GET (probes, `/api/ps`). Whole call limited to `limit`.
pub async fn get(
    shared: &Shared,
    b: usize,
    path: &str,
    limit: Duration,
) -> Result<(u16, Bytes), String> {
    let work = async {
        let (parts, body, _conn) = send(
            shared,
            b,
            Method::GET,
            path,
            Bytes::new(),
            Instant::now() + limit,
        )
        .await
        .map_err(|e| format!("{e:?}"))?;
        let bytes = http_body_util::Limited::new(body, 8 * 1024 * 1024)
            .collect()
            .await
            .map_err(|e| e.to_string())?
            .to_bytes();
        Ok::<_, String>((parts.status.as_u16(), bytes))
    };
    match tokio::time::timeout(limit, work).await {
        Ok(r) => r,
        Err(_) => Err("timed out".into()),
    }
}

// ---- the response going to the client ---------------------------------------------------

struct Out {
    resp_tx: Option<oneshot::Sender<Resp>>,
    body_tx: Option<mpsc::Sender<Bytes>>,
}

type Headers = Vec<(&'static str, String)>;

fn build(status: u16, headers: &Headers, body: Body) -> Resp {
    let mut b = hyper::Response::builder().status(status);
    for (k, v) in headers {
        b = b.header(*k, v.as_str());
    }
    b.body(body)
        .unwrap_or_else(|_| full(500, "text/plain", "internal error"))
}

impl Out {
    async fn gone(&mut self) {
        if let Some(t) = &self.body_tx {
            t.closed().await;
        } else if let Some(r) = self.resp_tx.as_mut() {
            r.closed().await;
        } else {
            std::future::pending::<()>().await;
        }
    }

    fn started(&self) -> bool {
        self.body_tx.is_some()
    }

    fn answered(&self) -> bool {
        self.resp_tx.is_none()
    }

    /// Send the head now and stream the body through a channel.
    fn start(&mut self, status: u16, headers: &Headers) -> bool {
        let Some(tx) = self.resp_tx.take() else {
            return false;
        };
        let (btx, brx) = mpsc::channel(32);
        if tx.send(build(status, headers, Body::Chan(brx))).is_err() {
            return false;
        }
        self.body_tx = Some(btx);
        true
    }

    fn full(&mut self, status: u16, headers: &Headers, body: Bytes) -> bool {
        match self.resp_tx.take() {
            Some(tx) => tx
                .send(build(status, headers, Body::Full(Some(body))))
                .is_ok(),
            None => false,
        }
    }

    async fn chunk(&self, b: Bytes) -> bool {
        match &self.body_tx {
            Some(tx) => tx.send(b).await.is_ok(),
            None => false,
        }
    }

    fn end(&mut self) {
        self.body_tx = None;
    }
}

enum Next {
    Data(Bytes),
    End,
    Gone,
    Preempted,
    Timeout,
    Err(String),
}

async fn preempt_wait(rx: &mut oneshot::Receiver<()>) {
    if rx.await.is_err() {
        std::future::pending::<()>().await;
    }
}

async fn next_chunk(
    body: &mut Incoming,
    out: &mut Out,
    preempt_rx: &mut oneshot::Receiver<()>,
    deadline: Instant,
) -> Next {
    let dl = tokio::time::Instant::from_std(deadline);
    loop {
        tokio::select! {
            _ = out.gone() => return Next::Gone,
            _ = preempt_wait(preempt_rx) => return Next::Preempted,
            _ = tokio::time::sleep_until(dl) => return Next::Timeout,
            f = body.frame() => match f {
                None => return Next::End,
                Some(Err(e)) => return Next::Err(e.to_string()),
                Some(Ok(fr)) => {
                    if let Ok(d) = fr.into_data() {
                        if !d.is_empty() {
                            return Next::Data(d);
                        }
                    }
                }
            },
        }
    }
}

enum Outcome {
    Done,
    Gone,
    Preempted,
    Timeout,
    UpErr(String),
}

pub enum Flow {
    Finished,
    Requeue,
}

/// Run one admitted request to the end. Holds the slot until it returns.
pub async fn run(
    shared: Arc<Shared>,
    mut job: Job,
    mut slot: Slot,
    wait_ms: u64,
    mut preempt_rx: oneshot::Receiver<()>,
) {
    let started = Instant::now();
    match run_inner(
        &shared,
        &mut job,
        &mut slot,
        wait_ms,
        started,
        &mut preempt_rx,
    )
    .await
    {
        Flow::Finished => {
            job.access.run_ms = Some(started.elapsed().as_millis() as u64);
            drop(slot);
            drop(job);
        }
        Flow::Requeue => {
            drop(slot);
            shared.requeue(job);
        }
    }
}

async fn run_inner(
    shared: &Arc<Shared>,
    job: &mut Job,
    slot: &mut Slot,
    wait_ms: u64,
    started: Instant,
    preempt_rx: &mut oneshot::Receiver<()>,
) -> Flow {
    job.attempts += 1;
    let deadline = started + Duration::from_secs_f64(shared.cfg.upstream_max_seconds);
    let b = slot.backend;
    let bname = shared.cfg.backends[b].name.clone();

    if let Some(group) = shared.cfg.backends[b].gpu_group.clone() {
        let prep = {
            let closed = async {
                match job.resp_tx.as_mut() {
                    Some(t) => t.closed().await,
                    None => std::future::pending::<()>().await,
                }
            };
            tokio::select! {
                r = crate::gpu::prepare_gpu(shared, &group, b) => Some(Ok(r)),
                _ = closed => None,
                _ = preempt_wait(preempt_rx) => Some(Err(())),
            }
        };
        match prep {
            None => {
                mark_cancelled(shared, job);
                return Flow::Finished;
            }
            Some(Err(())) => {
                early_preempt(shared, job);
                return Flow::Finished;
            }
            Some(Ok(Err(e))) => {
                early_fail(shared, job, &Outcome::UpErr(e));
                return Flow::Finished;
            }
            Some(Ok(Ok(()))) => {}
        }
    }

    let sent = {
        let closed = async {
            match job.resp_tx.as_mut() {
                Some(t) => t.closed().await,
                None => std::future::pending::<()>().await,
            }
        };
        tokio::select! {
            r = send(shared, b, Method::POST, job.path, job.upstream_body.clone(), deadline) => Some(Ok(r)),
            _ = closed => None,
            _ = preempt_wait(preempt_rx) => Some(Err(())),
        }
    };

    let (parts, mut body, conn) = match sent {
        None => {
            mark_cancelled(shared, job);
            return Flow::Finished;
        }
        Some(Err(())) => {
            early_preempt(shared, job);
            return Flow::Finished;
        }
        Some(Ok(Err(UpError::Retryable(why)))) => {
            shared.set_health(b, false);
            shared.log.event(
                "upstream_retry",
                json!({"backend": bname, "attempt": job.attempts, "reason": why}),
            );
            if job.attempts < MAX_ATTEMPTS {
                return Flow::Requeue;
            }
            early_fail(
                shared,
                job,
                &Outcome::UpErr(format!(
                    "the model server refused the connection {} times",
                    job.attempts
                )),
            );
            return Flow::Finished;
        }
        Some(Ok(Err(UpError::Timeout))) => {
            early_fail(shared, job, &Outcome::Timeout);
            return Flow::Finished;
        }
        Some(Ok(Err(UpError::Failed(m)))) => {
            early_fail(shared, job, &Outcome::UpErr(m));
            return Flow::Finished;
        }
        Some(Ok(Ok(x))) => x,
    };
    let _conn = conn;
    let mut out = Out {
        resp_tx: job.resp_tx.take(),
        body_tx: None,
    };
    let status = parts.status.as_u16();
    let ctype = parts
        .headers
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let mut hdrs: Headers = vec![
        ("x-queue-wait-ms", wait_ms.to_string()),
        ("x-backend", bname),
    ];

    let outcome = if !(200..300).contains(&status) {
        // Ollama answered with an error: relay it as is.
        job.access.status = status;
        hdrs.push((
            "content-type",
            ctype.unwrap_or_else(|| "application/json".into()),
        ));
        match collect(&mut body, &mut out, preempt_rx, deadline, 1024 * 1024).await {
            Ok(bytes) => {
                out.full(status, &hdrs, Bytes::from(bytes));
                Outcome::Done
            }
            Err(o) => o,
        }
    } else {
        match job.kind {
            Kind::Chat | Kind::Generate => {
                ndjson(
                    job, slot, &mut out, &mut body, &mut hdrs, preempt_rx, deadline,
                )
                .await
            }
            Kind::V1Chat if job.client_stream => {
                sse(
                    job, slot, &mut out, &mut body, &mut hdrs, ctype, preempt_rx, deadline,
                )
                .await
            }
            Kind::V1Chat | Kind::Embed | Kind::V1Embed => {
                whole(
                    job, slot, &mut out, &mut body, &mut hdrs, ctype, status, preempt_rx, deadline,
                )
                .await
            }
        }
    };
    match outcome {
        Outcome::Done => {
            shared.note_completed();
            if job.access.status == 0 {
                job.access.status = status;
            }
        }
        Outcome::Gone => mark_cancelled(shared, job),
        Outcome::Preempted => preempt_out(shared, job, &mut out),
        other => fail(shared, job, &other, &mut out, deadline_secs(shared)),
    }
    Flow::Finished
}

fn deadline_secs(shared: &Shared) -> f64 {
    shared.cfg.upstream_max_seconds
}

fn early_fail(shared: &Shared, job: &mut Job, o: &Outcome) {
    let mut out = Out {
        resp_tx: job.resp_tx.take(),
        body_tx: None,
    };
    fail(shared, job, o, &mut out, deadline_secs(shared));
}

fn early_preempt(shared: &Shared, job: &mut Job) {
    let mut out = Out {
        resp_tx: job.resp_tx.take(),
        body_tx: None,
    };
    preempt_out(shared, job, &mut out);
}

fn preempt_out(shared: &Shared, job: &mut Job, out: &mut Out) {
    shared.note_preempted();
    let msg = "The request was preempted by a higher-priority workload sharing this GPU. Retry in a few seconds.";
    if out.started() {
        let line = if job.v1 {
            let v = json!({"error": {"message": msg, "type": "server_error", "code": "preempted"}});
            format!("data: {v}\n\n")
        } else {
            format!("{}\n", json!({"error": msg}))
        };
        if let Some(tx) = &out.body_tx {
            let _ = tx.try_send(Bytes::from(line));
        }
        out.end();
        if job.access.status == 0 {
            job.access.status = 200;
        }
    } else if !out.answered() {
        job.access.status = 503;
        if let Some(tx) = out.resp_tx.take() {
            let _ = tx.send(crate::http::error_response(
                job.v1,
                503,
                "preempted",
                msg,
                Some(5),
            ));
        }
    }
}

fn mark_cancelled(shared: &Shared, job: &mut Job) {
    job.access.cancelled = true;
    if job.access.status == 0 {
        job.access.status = 499;
    }
    shared.note_cancelled();
}

fn failure_message(o: &Outcome, max_secs: f64) -> String {
    match o {
        Outcome::Timeout => format!(
            "The model server did not finish within {max_secs} s (upstreamMaxSeconds); the request was aborted."
        ),
        Outcome::UpErr(e) => format!("The model server failed after the request was accepted: {e}"),
        _ => "unknown upstream failure".into(),
    }
}

/// Upstream failed after admission: 502 if nothing went out yet, otherwise an error line that ends the stream.
fn fail(shared: &Shared, job: &mut Job, o: &Outcome, out: &mut Out, max_secs: f64) {
    shared.note_502();
    let msg = failure_message(o, max_secs);
    if out.started() {
        let line = if job.v1 {
            let v = json!({"error": {"message": msg, "type": "server_error", "code": "upstream_error"}});
            format!("data: {v}\n\n")
        } else {
            format!("{}\n", json!({"error": msg}))
        };
        if let Some(tx) = &out.body_tx {
            let _ = tx.try_send(Bytes::from(line));
        }
        out.end();
        if job.access.status == 0 {
            job.access.status = 200;
        }
    } else if !out.answered() {
        job.access.status = 502;
        if let Some(tx) = out.resp_tx.take() {
            let _ = tx.send(crate::http::error_response(
                job.v1,
                502,
                "upstream_error",
                &msg,
                None,
            ));
        }
    }
}

async fn collect(
    body: &mut Incoming,
    out: &mut Out,
    preempt_rx: &mut oneshot::Receiver<()>,
    deadline: Instant,
    cap: usize,
) -> Result<Vec<u8>, Outcome> {
    let mut v = Vec::new();
    loop {
        match next_chunk(body, out, preempt_rx, deadline).await {
            Next::Data(d) => {
                if v.len() + d.len() > cap {
                    return Err(Outcome::UpErr(
                        "the answer is larger than the dispatcher accepts".into(),
                    ));
                }
                v.extend_from_slice(&d);
            }
            Next::End => return Ok(v),
            Next::Gone => return Err(Outcome::Gone),
            Next::Preempted => return Err(Outcome::Preempted),
            Next::Timeout => return Err(Outcome::Timeout),
            Next::Err(e) => return Err(Outcome::UpErr(e)),
        }
    }
}

fn set_stats_ollama(job: &mut Job, fin: &Value) {
    job.access.prompt_eval_count = fin.get("prompt_eval_count").and_then(Value::as_u64);
    job.access.eval_count = fin.get("eval_count").and_then(Value::as_u64);
    job.access.done_reason = fin
        .get("done_reason")
        .and_then(Value::as_str)
        .map(str::to_string);
}

fn set_stats_openai(job: &mut Job, v: &Value) {
    if let Some(u) = v.get("usage") {
        if !u.is_null() {
            job.access.prompt_eval_count = u.get("prompt_tokens").and_then(Value::as_u64);
            job.access.eval_count = u.get("completion_tokens").and_then(Value::as_u64);
        }
    }
    if let Some(r) = v
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("finish_reason"))
        .and_then(Value::as_str)
    {
        job.access.done_reason = Some(r.to_string());
    }
}

#[derive(Default)]
struct Nd {
    first: bool,
    fin: Option<Value>,
    content: String,
    thinking: String,
    tool_calls: Vec<Value>,
    role: Option<String>,
    err: Option<String>,
}

async fn nd_line(job: &mut Job, slot: &mut Slot, out: &Out, nd: &mut Nd, line: &[u8]) -> bool {
    let trimmed = line.trim_ascii();
    if trimmed.is_empty() {
        return true;
    }
    if !nd.first {
        nd.first = true;
        slot.prefill_done();
    }
    let generate = job.kind == Kind::Generate;
    if let Ok(v) = serde_json::from_slice::<Value>(trimmed) {
        if let Some(e) = v.get("error").and_then(Value::as_str) {
            nd.err = Some(e.to_string());
        }
        if generate {
            if let Some(s) = v.get("response").and_then(Value::as_str) {
                nd.content.push_str(s);
            }
            if let Some(s) = v.get("thinking").and_then(Value::as_str) {
                nd.thinking.push_str(s);
            }
        } else if let Some(m) = v.get("message") {
            if let Some(s) = m.get("content").and_then(Value::as_str) {
                nd.content.push_str(s);
            }
            if let Some(s) = m.get("thinking").and_then(Value::as_str) {
                nd.thinking.push_str(s);
            }
            if let Some(Value::Array(tc)) = m.get("tool_calls") {
                nd.tool_calls.extend(tc.iter().cloned());
            }
            if nd.role.is_none() {
                nd.role = m.get("role").and_then(Value::as_str).map(str::to_string);
            }
        }
        if v.get("done").and_then(Value::as_bool) == Some(true) {
            set_stats_ollama(job, &v);
            nd.fin = Some(v);
        }
    }
    if job.client_stream {
        let mut b = Vec::with_capacity(trimmed.len() + 1);
        b.extend_from_slice(trimmed);
        b.push(b'\n');
        return out.chunk(Bytes::from(b)).await;
    }
    true
}

async fn ndjson(
    job: &mut Job,
    slot: &mut Slot,
    out: &mut Out,
    body: &mut Incoming,
    hdrs: &mut Headers,
    preempt_rx: &mut oneshot::Receiver<()>,
    deadline: Instant,
) -> Outcome {
    hdrs.push((
        "content-type",
        if job.client_stream {
            "application/x-ndjson"
        } else {
            "application/json; charset=utf-8"
        }
        .into(),
    ));
    if job.client_stream && !out.start(200, hdrs) {
        return Outcome::Gone;
    }
    let mut nd = Nd::default();
    let mut buf: Vec<u8> = Vec::new();
    loop {
        match next_chunk(body, out, preempt_rx, deadline).await {
            Next::Data(d) => {
                buf.extend_from_slice(&d);
                while let Some(nl) = buf.iter().position(|c| *c == b'\n') {
                    let line: Vec<u8> = buf.drain(..=nl).collect();
                    if !nd_line(job, slot, &*out, &mut nd, &line).await {
                        return Outcome::Gone;
                    }
                }
            }
            Next::End => {
                if !nd_line(job, slot, &*out, &mut nd, &std::mem::take(&mut buf)).await {
                    return Outcome::Gone;
                }
                break;
            }
            Next::Gone => return Outcome::Gone,
            Next::Preempted => return Outcome::Preempted,
            Next::Timeout => return Outcome::Timeout,
            Next::Err(e) => return Outcome::UpErr(e),
        }
    }
    if job.client_stream {
        if nd.fin.is_none() {
            return Outcome::UpErr("the stream ended before the answer was complete".into());
        }
        job.access.status = 200;
        out.end();
        return Outcome::Done;
    }
    let Some(mut fin) = nd.fin.take() else {
        if let Some(e) = nd.err {
            job.access.status = 500;
            out.full(500, hdrs, Bytes::from(json!({"error": e}).to_string()));
            return Outcome::Done;
        }
        return Outcome::UpErr("the stream ended before the answer was complete".into());
    };
    if let Some(o) = fin.as_object_mut() {
        if job.kind == Kind::Generate {
            o.insert(
                "response".into(),
                Value::String(std::mem::take(&mut nd.content)),
            );
            if !nd.thinking.is_empty() {
                o.insert(
                    "thinking".into(),
                    Value::String(std::mem::take(&mut nd.thinking)),
                );
            }
        } else {
            let mut msg = match o.remove("message") {
                Some(Value::Object(m)) => m,
                _ => serde_json::Map::new(),
            };
            msg.insert(
                "role".into(),
                Value::String(nd.role.take().unwrap_or_else(|| "assistant".into())),
            );
            msg.insert(
                "content".into(),
                Value::String(std::mem::take(&mut nd.content)),
            );
            if !nd.thinking.is_empty() {
                msg.insert(
                    "thinking".into(),
                    Value::String(std::mem::take(&mut nd.thinking)),
                );
            }
            if !nd.tool_calls.is_empty() {
                msg.insert(
                    "tool_calls".into(),
                    Value::Array(std::mem::take(&mut nd.tool_calls)),
                );
            }
            o.insert("message".into(), Value::Object(msg));
        }
    }
    job.access.status = 200;
    out.full(200, hdrs, Bytes::from(fin.to_string()));
    Outcome::Done
}

#[allow(clippy::too_many_arguments)]
async fn sse(
    job: &mut Job,
    slot: &mut Slot,
    out: &mut Out,
    body: &mut Incoming,
    hdrs: &mut Headers,
    ctype: Option<String>,
    preempt_rx: &mut oneshot::Receiver<()>,
    deadline: Instant,
) -> Outcome {
    hdrs.push((
        "content-type",
        ctype.unwrap_or_else(|| "text/event-stream".into()),
    ));
    hdrs.push(("cache-control", "no-cache".into()));
    if !out.start(200, hdrs) {
        return Outcome::Gone;
    }
    let mut first = false;
    let mut tail: Vec<u8> = Vec::new();
    loop {
        match next_chunk(body, out, preempt_rx, deadline).await {
            Next::Data(d) => {
                if !first {
                    first = true;
                    slot.prefill_done();
                }
                // Look at complete lines for the usage block, without holding the whole stream.
                tail.extend_from_slice(&d);
                while let Some(nl) = tail.iter().position(|c| *c == b'\n') {
                    let line: Vec<u8> = tail.drain(..=nl).collect();
                    if let Some(rest) = line.strip_prefix(b"data:") {
                        let rest = rest.trim_ascii();
                        if rest.starts_with(b"{") {
                            if let Ok(v) = serde_json::from_slice::<Value>(rest) {
                                set_stats_openai(job, &v);
                            }
                        }
                    }
                }
                if tail.len() > 1024 * 1024 {
                    tail.clear();
                }
                if !out.chunk(d).await {
                    return Outcome::Gone;
                }
            }
            Next::End => break,
            Next::Gone => return Outcome::Gone,
            Next::Preempted => return Outcome::Preempted,
            Next::Timeout => return Outcome::Timeout,
            Next::Err(e) => return Outcome::UpErr(e),
        }
    }
    job.access.status = 200;
    out.end();
    Outcome::Done
}

#[allow(clippy::too_many_arguments)]
async fn whole(
    job: &mut Job,
    slot: &mut Slot,
    out: &mut Out,
    body: &mut Incoming,
    hdrs: &mut Headers,
    ctype: Option<String>,
    status: u16,
    preempt_rx: &mut oneshot::Receiver<()>,
    deadline: Instant,
) -> Outcome {
    let bytes = match collect(body, out, preempt_rx, deadline, 512 * 1024 * 1024).await {
        Ok(b) => b,
        Err(o) => return o,
    };
    slot.prefill_done();
    if bytes.len() <= 4 * 1024 * 1024 {
        if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
            if job.v1 {
                set_stats_openai(job, &v);
            } else {
                set_stats_ollama(job, &v);
            }
        }
    }
    hdrs.push((
        "content-type",
        ctype.unwrap_or_else(|| "application/json".into()),
    ));
    job.access.status = status;
    out.full(status, hdrs, Bytes::from(bytes));
    Outcome::Done
}
