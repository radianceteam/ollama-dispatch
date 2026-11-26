//! Tests 11-14: deadlines, queue limits, disconnects, health and retry.

mod common;
use common::*;
use serde_json::json;
use std::time::{Duration, Instant};

const M: &str = "qwen:latest";

fn spawn_req(
    d: &Disp,
    client: &'static str,
    headers: Vec<(&'static str, &'static str)>,
    body: serde_json::Value,
) -> tokio::task::JoinHandle<(Reply, Duration)> {
    let addr = d.addr;
    tokio::spawn(async move {
        let t = Instant::now();
        let auth = format!("Bearer {}", key(client));
        let mut h: Vec<(&str, &str)> = vec![("authorization", auth.as_str())];
        h.extend(headers.iter().map(|(a, b)| (*a, *b)));
        let r = call(addr, "POST", "/api/chat", &h, Some(body.to_string())).await;
        (r, t.elapsed())
    })
}

async fn one(max: usize, over: serde_json::Value) -> (Mock, Disp) {
    let mock = Mock::start(&[M]).await;
    let c = cfg(
        vec![backend("b1", mock.addr, max, 0, &[(M, 32000, false)])],
        over,
    );
    let d = start(c).await;
    (mock, d)
}

#[tokio::test]
async fn t11_deadline_and_max_wait() {
    let (mock, d) = one(
        1,
        json!({"deadlineSeconds": {"interactive": 30, "batch": 2}}),
    )
    .await;
    let blk = spawn_req(
        &d,
        "alpha",
        vec![],
        chat_body(M, "blk|pf=3500", 0, Some(false)),
    );
    mock.wait_for(Kind::Start, "blk").await;
    let plain = spawn_req(&d, "beta", vec![], chat_body(M, "q1", 0, Some(false)));
    let short = spawn_req(
        &d,
        "beta",
        vec![("x-max-wait", "1")],
        chat_body(M, "q2", 0, Some(false)),
    );
    // X-Max-Wait can only lower the deadline: 100 s does not raise the 2 s of the class.
    let high = spawn_req(
        &d,
        "beta",
        vec![("x-max-wait", "100")],
        chat_body(M, "q3", 0, Some(false)),
    );
    let (r_short, t_short) = short.await.unwrap();
    let (r_plain, t_plain) = plain.await.unwrap();
    let (r_high, _) = high.await.unwrap();
    for r in [&r_short, &r_plain, &r_high] {
        assert_eq!(r.status, 503, "{}", r.text());
        assert_eq!(r.header("retry-after").as_deref(), Some("15"));
    }
    assert!(
        t_short < t_plain,
        "X-Max-Wait 1 must expire before the 2 s class deadline: {t_short:?} {t_plain:?}"
    );
    assert_eq!(blk.await.unwrap().0.status, 200);
    assert_eq!(
        mock.starts(),
        ["blk"],
        "expired requests must never reach the mock"
    );
    assert_eq!(d.status().await["counters"]["deadline503"], 3);
    d.stop().await;
}

#[tokio::test]
async fn t12_max_queued_is_429() {
    let (mock, d) = one(1, json!({})).await;
    let blk = spawn_req(
        &d,
        "small",
        vec![],
        chat_body(M, "blk|pf=1200", 0, Some(false)),
    );
    mock.wait_for(Kind::Start, "blk").await;
    let q1 = spawn_req(&d, "small", vec![], chat_body(M, "q1|pf=5", 0, Some(false)));
    d.wait_queued("chat", "batch", "small", 1).await;
    let q2 = spawn_req(&d, "small", vec![], chat_body(M, "q2|pf=5", 0, Some(false)));
    d.wait_queued("chat", "batch", "small", 2).await;
    let r = d
        .post(
            "small",
            "/api/chat",
            &[],
            &chat_body(M, "q3", 0, Some(false)),
        )
        .await;
    assert_eq!(r.status, 429);
    assert_eq!(r.header("retry-after").as_deref(), Some("10"));
    // Another client is not affected.
    let other = spawn_req(&d, "alpha", vec![], chat_body(M, "o1|pf=5", 0, Some(false)));
    d.wait_queued("chat", "batch", "alpha", 1).await;
    for h in [blk, q1, q2, other] {
        assert_eq!(h.await.unwrap().0.status, 200);
    }
    assert_eq!(d.status().await["counters"]["queueFull429"], 1);
    assert!(mock.find(Kind::Start, "q3").is_none());
    d.stop().await;
}

#[tokio::test]
async fn t13_client_disconnect_frees_the_slot() {
    let (mock, d) = one(1, json!({})).await;

    // Disconnect during prefill (no byte answered yet).
    let r1 = spawn_req(
        &d,
        "alpha",
        vec![],
        chat_body(M, "R1|pf=5000", 0, Some(false)),
    );
    mock.wait_for(Kind::Start, "R1").await;
    // A request that waits and is dropped while queued is removed.
    let rq = spawn_req(&d, "alpha", vec![], chat_body(M, "RQ|pf=5", 0, Some(false)));
    d.wait_queued("chat", "batch", "alpha", 1).await;
    let r2 = spawn_req(&d, "alpha", vec![], chat_body(M, "R2|pf=5", 0, Some(false)));
    d.wait_queued("chat", "batch", "alpha", 2).await;
    rq.abort();
    d.wait_queued("chat", "batch", "alpha", 1).await;
    let t = Instant::now();
    r1.abort();
    mock.wait_for(Kind::Abort, "R1").await;
    assert!(
        t.elapsed() < Duration::from_secs(1),
        "upstream closed too late: {:?}",
        t.elapsed()
    );
    // The slot is reused: R2 runs, RQ never did.
    assert_eq!(r2.await.unwrap().0.status, 200);
    assert!(mock.find(Kind::Start, "RQ").is_none());

    // Disconnect while streaming.
    let mut s = d
        .open_post(
            "alpha",
            "/api/chat",
            &[],
            &chat_body(M, "R3|pf=50|tok=200|tms=50", 0, None),
        )
        .await;
    assert!(s.next_line().await.is_some());
    let t = Instant::now();
    drop(s);
    mock.wait_for(Kind::Abort, "R3").await;
    assert!(
        t.elapsed() < Duration::from_secs(1),
        "upstream closed too late: {:?}",
        t.elapsed()
    );
    let r4 = d
        .post(
            "alpha",
            "/api/chat",
            &[],
            &chat_body(M, "R4", 0, Some(false)),
        )
        .await;
    assert_eq!(r4.status, 200);
    let st = d.status().await;
    assert_eq!(st["backends"][0]["inFlight"], 0);
    assert!(st["counters"]["cancelled"].as_u64().unwrap() >= 3);
    d.stop().await;
}

#[tokio::test]
async fn t14_probe_drops_dead_backend_and_retry_before_send() {
    let m1 = Mock::start(&[M]).await;
    let m2 = Mock::start(&[M]).await;
    let c = cfg(
        vec![
            backend("b1", m1.addr, 2, 0, &[(M, 8000, false)]),
            backend("b2", m2.addr, 2, 0, &[(M, 8000, false)]),
        ],
        json!({"probeSeconds": 1}),
    );
    let d = start(c).await;
    assert_eq!(d.status().await["backends"][0]["healthy"], true);

    // A backend that stops answering probes drops out within probeSeconds + 5 (plus slack).
    m1.set_probe(ProbeMode::Hang);
    let t = Instant::now();
    loop {
        if d.status().await["backends"][0]["healthy"] == false {
            break;
        }
        assert!(
            t.elapsed() < Duration::from_secs(8),
            "still healthy after {:?}",
            t.elapsed()
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    // Work goes to the other one meanwhile.
    let r = d
        .post(
            "alpha",
            "/api/chat",
            &[],
            &chat_body(M, "x1", 0, Some(false)),
        )
        .await;
    assert_eq!(r.header("x-backend").as_deref(), Some("b2"));
    // And it comes back after a good probe.
    m1.set_probe(ProbeMode::Ok);
    assert!(
        until(Duration::from_secs(8), || {
            d.lines
                .lock()
                .unwrap()
                .iter()
                .filter(|l| l.contains("\"healthy\":true"))
                .count()
                >= 2
        })
        .await
    );
    d.stop().await;

    // Refused connection before send: retried on another backend.
    let m1 = Mock::start(&[M]).await;
    let m2 = Mock::start(&[M]).await;
    let c = cfg(
        vec![
            backend("b1", m1.addr, 2, 0, &[(M, 8000, false)]),
            backend("b2", m2.addr, 2, 0, &[(M, 8000, false)]),
        ],
        json!({"probeSeconds": 60}),
    );
    let d = start(c).await;
    m1.kill();
    tokio::time::sleep(Duration::from_millis(50)).await;
    let r = d
        .post(
            "alpha",
            "/api/chat",
            &[],
            &chat_body(M, "retry", 0, Some(false)),
        )
        .await;
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.header("x-backend").as_deref(), Some("b2"));
    assert_eq!(m2.starts(), ["retry"]);
    assert_eq!(d.status().await["backends"][0]["healthy"], false);

    // A reset after the request was sent is never retried.
    let r = d
        .post(
            "alpha",
            "/api/chat",
            &[],
            &chat_body(M, "once|drop=1", 0, Some(false)),
        )
        .await;
    assert_eq!(r.status, 502, "{}", r.text());
    assert_eq!(
        m2.starts(),
        ["retry", "once"],
        "the request must not be sent twice"
    );
    assert_eq!(d.status().await["counters"]["upstream502"], 1);
    d.stop().await;
}
