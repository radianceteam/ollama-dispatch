//! Tests 6-10 and 15: admission order. They assert on the order of events seen by the mock.

mod common;
use common::*;
use serde_json::json;
use std::time::Duration;

const M: &str = "qwen:latest";

fn spawn_req(
    d: &Disp,
    client: &'static str,
    headers: Vec<(&'static str, &'static str)>,
    body: serde_json::Value,
) -> tokio::task::JoinHandle<Reply> {
    let addr = d.addr;
    tokio::spawn(async move {
        let auth = format!("Bearer {}", key(client));
        let mut h: Vec<(&str, &str)> = vec![("authorization", auth.as_str())];
        h.extend(headers.iter().map(|(a, b)| (*a, *b)));
        call(addr, "POST", "/api/chat", &h, Some(body.to_string())).await
    })
}

async fn one(max: usize, reserve: usize, over: serde_json::Value) -> (Mock, Disp) {
    let mock = Mock::start(&[M]).await;
    let c = cfg(
        vec![backend("b1", mock.addr, max, reserve, &[(M, 32000, false)])],
        over,
    );
    let d = start(c).await;
    (mock, d)
}

#[tokio::test]
async fn t06_interactive_before_queued_batch() {
    let (mock, d) = one(1, 0, json!({})).await;
    let a = spawn_req(
        &d,
        "alpha",
        vec![],
        chat_body(M, "A|pf=500", 0, Some(false)),
    );
    mock.wait_for(Kind::Start, "A").await;
    let b = spawn_req(&d, "alpha", vec![], chat_body(M, "B|pf=50", 0, Some(false)));
    d.wait_queued("chat", "batch", "alpha", 1).await;
    let c = spawn_req(
        &d,
        "alpha",
        vec![("x-priority", "interactive")],
        chat_body(M, "C|pf=50", 0, Some(false)),
    );
    d.wait_queued("chat", "interactive", "alpha", 1).await;
    for h in [a, b, c] {
        assert_eq!(h.await.unwrap().status, 200);
    }
    assert_eq!(mock.starts(), ["A", "C", "B"]);
    d.stop().await;
}

#[tokio::test]
async fn t07_reserved_slot_for_interactive() {
    let (mock, d) = one(4, 1, json!({})).await;
    let mut hs = vec![];
    for n in ["b1", "b2", "b3", "b4"] {
        hs.push(spawn_req(
            &d,
            "alpha",
            vec![],
            chat_body(M, &format!("{n}|pf=1500"), 0, Some(false)),
        ));
    }
    for n in ["b1", "b2", "b3"] {
        mock.wait_for(Kind::Start, n).await;
    }
    d.wait_queued("chat", "batch", "alpha", 1).await;
    let i = spawn_req(
        &d,
        "alpha",
        vec![("x-priority", "interactive")],
        chat_body(M, "I|pf=10", 0, Some(false)),
    );
    mock.wait_for(Kind::Start, "I").await;
    let ev = mock.events();
    assert!(
        !ev.iter().any(|e| e.kind == Kind::End),
        "interactive must start before any batch ends"
    );
    assert!(
        mock.find(Kind::Start, "b4").is_none(),
        "the fourth batch must still wait"
    );
    assert_eq!(i.await.unwrap().status, 200);
    for h in hs {
        assert_eq!(h.await.unwrap().status, 200);
    }
    d.stop().await;
}

#[tokio::test]
async fn t08_long_requests_yield_age_and_do_not_overlap() {
    // Part 1: yield to interactive work, then age through.
    let (mock, d) = one(4, 1, json!({})).await;
    let i1 = spawn_req(
        &d,
        "alpha",
        vec![("x-priority", "interactive")],
        chat_body(M, "I1|pf=1500", 0, Some(false)),
    );
    mock.wait_for(Kind::Start, "I1").await;
    let l = spawn_req(
        &d,
        "beta",
        vec![],
        chat_body(M, "L|pf=50", 1200, Some(false)),
    );
    d.wait_queued("chat", "batch", "beta", 1).await;
    tokio::time::sleep(Duration::from_millis(400)).await;
    assert!(
        mock.find(Kind::Start, "L").is_none(),
        "a long request must not start next to interactive work"
    );
    tokio::time::sleep(Duration::from_millis(300)).await;
    let i2 = spawn_req(
        &d,
        "alpha",
        vec![("x-priority", "interactive")],
        chat_body(M, "I2|pf=1500", 0, Some(false)),
    );
    mock.wait_for(Kind::Start, "L").await;
    // Started by aging while interactive load was still on.
    assert!(
        mock.find(Kind::End, "I2").is_none(),
        "L must start by aging, while I2 still runs"
    );
    for h in [i1, l, i2] {
        assert_eq!(h.await.unwrap().status, 200);
    }
    d.stop().await;

    // Part 2: two long prefills never overlap on one backend, but generation may.
    let (mock, d) = one(4, 1, json!({"longAgingSeconds": 100})).await;
    let l1 = spawn_req(
        &d,
        "alpha",
        vec![],
        chat_body(M, "L1|pf=600|tok=4|tms=300", 1200, Some(false)),
    );
    mock.wait_for(Kind::Start, "L1").await;
    let l2 = spawn_req(
        &d,
        "beta",
        vec![],
        chat_body(M, "L2|pf=100", 1200, Some(false)),
    );
    for h in [l1, l2] {
        assert_eq!(h.await.unwrap().status, 200);
    }
    let ev = mock.events();
    assert!(
        pos(&ev, Kind::FirstLine, "L1") < pos(&ev, Kind::Start, "L2"),
        "L2 started during L1's prefill"
    );
    assert!(
        pos(&ev, Kind::Start, "L2") < pos(&ev, Kind::End, "L1"),
        "L2 should start once L1 generates"
    );
    d.stop().await;
}

#[tokio::test]
async fn t09_no_head_of_line_blocking_across_backends() {
    let ma = Mock::start(&["ma:latest"]).await;
    let mb = Mock::start(&["mb:latest"]).await;
    let c = cfg(
        vec![
            backend("a", ma.addr, 1, 0, &[("ma:latest", 8000, false)]),
            backend("b", mb.addr, 1, 0, &[("mb:latest", 8000, false)]),
        ],
        json!({}),
    );
    let d = start(c).await;
    let r1 = spawn_req(
        &d,
        "alpha",
        vec![],
        chat_body("ma", "R1|pf=1200", 0, Some(false)),
    );
    ma.wait_for(Kind::Start, "R1").await;
    let r2 = spawn_req(
        &d,
        "alpha",
        vec![],
        chat_body("ma", "R2|pf=10", 0, Some(false)),
    );
    d.wait_queued("chat", "batch", "alpha", 1).await;
    let r3 = spawn_req(
        &d,
        "alpha",
        vec![],
        chat_body("mb", "R3|pf=10", 0, Some(false)),
    );
    mb.wait_for(Kind::Start, "R3").await;
    assert!(
        ma.find(Kind::End, "R1").is_none(),
        "R3 must run while R1 is still running"
    );
    assert!(ma.find(Kind::Start, "R2").is_none());
    for h in [r1, r2, r3] {
        assert_eq!(h.await.unwrap().status, 200);
    }
    d.stop().await;
}

#[tokio::test]
async fn t10_round_robin_between_clients() {
    let (mock, d) = one(1, 0, json!({})).await;
    let blocker = spawn_req(
        &d,
        "gamma",
        vec![],
        chat_body(M, "blk|pf=1500", 0, Some(false)),
    );
    mock.wait_for(Kind::Start, "blk").await;
    let mut hs = vec![];
    for i in 1..=10 {
        hs.push(spawn_req(
            &d,
            "alpha",
            vec![],
            chat_body(M, &format!("a{i}|pf=5"), 0, Some(false)),
        ));
        d.wait_queued("chat", "batch", "alpha", i).await;
    }
    for i in 1..=10 {
        hs.push(spawn_req(
            &d,
            "beta",
            vec![],
            chat_body(M, &format!("b{i}|pf=5"), 0, Some(false)),
        ));
        d.wait_queued("chat", "batch", "beta", i).await;
    }
    assert_eq!(blocker.await.unwrap().status, 200);
    for h in hs {
        assert_eq!(h.await.unwrap().status, 200);
    }
    let starts = mock.starts();
    assert_eq!(starts.len(), 21);
    let who: Vec<char> = starts[1..]
        .iter()
        .map(|s| s.chars().next().unwrap())
        .collect();
    for w in who.windows(2) {
        assert_ne!(w[0], w[1], "clients must alternate: {starts:?}");
    }
    // Within a client, arrival order.
    let a: Vec<&String> = starts.iter().filter(|s| s.starts_with('a')).collect();
    assert_eq!(a[0], "a1");
    assert_eq!(a[9], "a10");
    d.stop().await;
}

#[tokio::test]
async fn t15_embeddings_do_not_wait_behind_a_full_chat_lane() {
    let mock = Mock::start(&[M]).await;
    let c = cfg(
        vec![backend(
            "b1",
            mock.addr,
            1,
            0,
            &[(M, 8000, false), ("bge:latest", 8192, true)],
        )],
        json!({}),
    );
    let d = start(c).await;
    let blk = spawn_req(
        &d,
        "alpha",
        vec![],
        chat_body(M, "blk|pf=1500", 0, Some(false)),
    );
    mock.wait_for(Kind::Start, "blk").await;
    let r = d
        .post(
            "alpha",
            "/api/embed",
            &[],
            &json!({"model": "bge", "input": "emb|pf=10"}),
        )
        .await;
    assert_eq!(r.status, 200);
    assert!(
        mock.find(Kind::End, "blk").is_none(),
        "the embedding must finish while the chat is still running"
    );
    assert_eq!(blk.await.unwrap().status, 200);
    d.stop().await;
}
