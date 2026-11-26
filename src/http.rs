//! The response body type and the error shapes.

use bytes::Bytes;
use http_body_util::BodyExt;
use hyper::body::{Body as HyperBody, Frame, SizeHint};
use hyper::Response;
use serde_json::json;
use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};
use tokio::sync::mpsc;

/// Either a complete body, or a stream fed by the task that talks to Ollama. Dropping the stream
/// variant (the client went away) is what tells that task to drop the upstream connection.
pub enum Body {
    Full(Option<Bytes>),
    Chan(mpsc::Receiver<Bytes>),
}

impl HyperBody for Body {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        match &mut *self {
            Body::Full(b) => Poll::Ready(
                b.take()
                    .filter(|b| !b.is_empty())
                    .map(|b| Ok(Frame::data(b))),
            ),
            Body::Chan(rx) => rx.poll_recv(cx).map(|o| o.map(|b| Ok(Frame::data(b)))),
        }
    }

    fn is_end_stream(&self) -> bool {
        match self {
            Body::Full(b) => b.as_ref().is_none_or(|b| b.is_empty()),
            Body::Chan(_) => false,
        }
    }

    fn size_hint(&self) -> SizeHint {
        match self {
            Body::Full(Some(b)) => SizeHint::with_exact(b.len() as u64),
            Body::Full(None) => SizeHint::with_exact(0),
            Body::Chan(_) => SizeHint::default(),
        }
    }
}

pub type Resp = Response<Body>;

pub fn full(status: u16, content_type: &str, body: impl Into<Bytes>) -> Resp {
    Response::builder()
        .status(status)
        .header("content-type", content_type)
        .body(Body::Full(Some(body.into())))
        .unwrap_or_else(|_| Response::new(Body::Full(None)))
}

pub fn json_response(status: u16, v: &serde_json::Value) -> Resp {
    full(status, "application/json; charset=utf-8", v.to_string())
}

fn openai_type(status: u16) -> &'static str {
    match status {
        401 => "authentication_error",
        403 => "permission_error",
        429 => "rate_limit_error",
        500..=599 => "server_error",
        _ => "invalid_request_error",
    }
}

/// An error in Ollama's shape (`/api/*`) or OpenAI's (`/v1/*`).
pub fn error_response(
    v1: bool,
    status: u16,
    code: &str,
    msg: &str,
    retry_after: Option<u32>,
) -> Resp {
    let body = if v1 {
        json!({"error": {"message": msg, "type": openai_type(status), "code": code}})
    } else {
        json!({"error": msg})
    };
    let mut r = json_response(status, &body);
    if let Some(s) = retry_after {
        r.headers_mut()
            .insert("retry-after", hyper::header::HeaderValue::from(s));
    }
    r
}

/// Collect a request body into memory, refusing more than `limit` bytes.
pub async fn read_limited<B>(body: B, limit: usize) -> Result<Bytes, ReadError>
where
    B: HyperBody,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    let limited = http_body_util::Limited::new(body, limit);
    match limited.collect().await {
        Ok(c) => Ok(c.to_bytes()),
        Err(e) => {
            if e.downcast_ref::<http_body_util::LengthLimitError>()
                .is_some()
            {
                Err(ReadError::TooLarge)
            } else {
                Err(ReadError::Io(e.to_string()))
            }
        }
    }
}

#[derive(Debug)]
pub enum ReadError {
    TooLarge,
    Io(String),
}
