//! Tests 16 and 18 run the real binary: SIGTERM handling and what really reaches stdout.

mod common;
use common::*;
use serde_json::{json, Value};
use std::io::Read;
use std::net::SocketAddr;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const M: &str = "qwen:latest";

struct Proc {
    child: Child,
    addr: SocketAddr,
    dir: std::path::PathBuf,
}

impl Drop for Proc {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn spawn_bin(mock: &Mock, max: usize) -> Proc {
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    let dir = std::env::temp_dir().join(format!("od-proc-{}-{}", std::process::id(), rand_id()));
    std::fs::create_dir_all(&dir).unwrap();
    let c = cfg(
        vec![backend("b1", mock.addr, max, 0, &[(M, 32000, false)])],
        json!({"listen": port}),
    );
    std::fs::write(dir.join("config.json"), c.to_string()).unwrap();
    std::fs::write(dir.join("clients.json"), clients().to_string()).unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_ollama-dispatch"))
        .args([
            "serve",
            "--config",
            dir.join("config.json").to_str().unwrap(),
            "--clients",
            dir.join("clients.json").to_str().unwrap(),
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let t = Instant::now();
    loop {
        if tokio::net::TcpStream::connect(addr).await.is_ok() {
            break;
        }
        assert!(
            t.elapsed() < Duration::from_secs(10),
            "the binary did not start"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    Proc { child, addr, dir }
}

fn sigterm(p: &Proc) {
    let ok = Command::new("kill")
        .args(["-TERM", &p.child.id().to_string()])
        .status()
        .unwrap()
        .success();
    assert!(ok);
}

async fn post(addr: SocketAddr, client: &str, body: Value) -> Reply {
    let auth = format!("Bearer {}", key(client));
    call(
        addr,
        "POST",
        "/api/chat",
        &[("authorization", auth.as_str())],
        Some(body.to_string()),
    )
    .await
}

#[tokio::test]
async fn t16_sigterm_drains() {
    let mock = Mock::start(&[M]).await;
    let mut p = spawn_bin(&mock, 1).await;
    let addr = p.addr;
    let running = tokio::spawn(async move {
        post(addr, "alpha", chat_body(M, "run|pf=1500", 0, Some(false))).await
    });
    mock.wait_for(Kind::Start, "run").await;
    let queued =
        tokio::spawn(
            async move { post(addr, "beta", chat_body(M, "wait|pf=5", 0, Some(false))).await },
        );
    // Wait until it is really queued.
    let auth = format!("Bearer {}", key("alpha"));
    for _ in 0..500 {
        let s = call(
            addr,
            "GET",
            "/status",
            &[("authorization", auth.as_str())],
            None,
        )
        .await
        .json();
        if s["queues"]["chat"]["batch"]["beta"] == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    sigterm(&p);
    // The queued one is refused at once; the process is still alive for the running one.
    let q = queued.await.unwrap();
    assert_eq!(q.status, 503, "{}", q.text());
    assert_eq!(q.header("retry-after").as_deref(), Some("15"));
    assert!(
        p.child.try_wait().unwrap().is_none(),
        "the process must wait for the running request"
    );
    // The running one completes with its full answer.
    let r = running.await.unwrap();
    assert_eq!(r.status, 200);
    assert_eq!(r.json()["message"]["content"], "w0 w1 w2 ");
    // Then the process exits cleanly.
    let t = Instant::now();
    let status = loop {
        if let Some(s) = p.child.try_wait().unwrap() {
            break s;
        }
        assert!(
            t.elapsed() < Duration::from_secs(10),
            "the process did not exit"
        );
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert!(status.success(), "{status:?}");
    assert!(mock.find(Kind::Start, "wait").is_none());
}

#[tokio::test]
async fn t18_logs_contain_no_payloads() {
    let mock = Mock::start(&[M]).await;
    let mut p = spawn_bin(&mock, 2).await;
    let addr = p.addr;
    let prompt = "SECRET-PROMPT-MARKER-4711";
    let answer = "SECRET-ANSWER-MARKER-0815";
    let r = post(
        addr,
        "alpha",
        chat_body(M, &format!("{prompt}|ans={answer}"), 0, Some(false)),
    )
    .await;
    assert_eq!(r.status, 200);
    assert!(r.text().contains(answer));
    let r = post(
        addr,
        "alpha",
        json!({"model": M, "messages": [{"role": "user", "content": prompt}], "stream": true}),
    )
    .await;
    assert_eq!(r.status, 200);
    // A refused one with a wrong key, a 404 and a 413.
    let r = call(
        addr,
        "POST",
        "/api/chat",
        &[("authorization", "Bearer WRONG-KEY-MARKER-99")],
        Some(format!("{{\"prompt\":\"{prompt}\"}}")),
    )
    .await;
    assert_eq!(r.status, 401);
    let r = post(addr, "alpha", chat_body("nope", prompt, 0, None)).await;
    assert_eq!(r.status, 404);
    let r = post(addr, "alpha", chat_body(M, &prompt.repeat(20000), 0, None)).await;
    assert_eq!(r.status, 413);

    sigterm(&p);
    let mut out = String::new();
    p.child
        .stdout
        .take()
        .unwrap()
        .read_to_string(&mut out)
        .unwrap();
    let _ = p.child.wait();

    for marker in [
        prompt,
        answer,
        "WRONG-KEY-MARKER",
        &key("alpha"),
        &ollama_dispatch::auth::sha256_hex(key("alpha").as_bytes()),
    ] {
        assert!(!out.contains(marker), "stdout contains {marker}:\n{out}");
    }
    let lines: Vec<Value> = out
        .lines()
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("not JSON: {l} ({e})")))
        .collect();
    let access: Vec<&Value> = lines.iter().filter(|l| l.get("event").is_none()).collect();
    assert_eq!(access.len(), 5, "{out}");
    for f in [
        "ts",
        "client",
        "class",
        "lane",
        "path",
        "model",
        "backend",
        "est",
        "promptEvalCount",
        "evalCount",
        "doneReason",
        "waitMs",
        "runMs",
        "status",
        "cancelled",
    ] {
        assert!(
            access[0].get(f).is_some(),
            "missing field {f}: {}",
            access[0]
        );
    }
    assert_eq!(access[0]["client"], "alpha");
    assert_eq!(access[0]["status"], 200);
    assert_eq!(access[0]["promptEvalCount"], 42);
    assert_eq!(access[0]["backend"], "b1");
    let statuses: Vec<u64> = access
        .iter()
        .map(|l| l["status"].as_u64().unwrap())
        .collect();
    assert!(statuses.contains(&401) && statuses.contains(&404) && statuses.contains(&413));
    assert!(lines
        .iter()
        .any(|l| l["event"] == "start" && l["clients"].is_array()));
}
