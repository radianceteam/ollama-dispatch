//! ollama-dispatch: a small dispatcher in front of one or more Ollama servers.

pub mod auth;
pub mod backends;
pub mod config;
pub mod estimate;
pub mod gpu;
pub mod handlers;
pub mod http;
pub mod log;
pub mod scheduler;
pub mod upstream;

use crate::config::{Client, Config};
use crate::log::Log;
use crate::scheduler::Shared;
use hyper::server::conn::http1;
use hyper_util::rt::TokioIo;
use serde_json::json;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::watch;
use tokio::task::{JoinHandle, JoinSet};

pub struct Server {
    pub addr: SocketAddr,
    pub shared: Arc<Shared>,
    stop_tx: watch::Sender<bool>,
    main: JoinHandle<()>,
}

/// Start serving. With `listener` None the configured port is bound on all interfaces.
/// Every backend is probed once before the first connection is accepted.
pub async fn start(
    cfg: Config,
    clients: Vec<Client>,
    log: Arc<Log>,
    listener: Option<TcpListener>,
) -> Result<Server, String> {
    let listener = match listener {
        Some(l) => l,
        None => TcpListener::bind(("0.0.0.0", cfg.listen))
            .await
            .map_err(|e| format!("cannot listen on port {}: {e}", cfg.listen))?,
    };
    let addr = listener.local_addr().map_err(|e| e.to_string())?;
    let drain = Duration::from_secs_f64(cfg.drain_seconds);
    let shared = Shared::new(cfg, clients, log.clone())?;
    backends::probe_all(&shared).await;
    log.event(
        "start",
        json!({
            "listen": addr.port(),
            "backends": shared.cfg.backends.iter().map(|b| b.name.clone()).collect::<Vec<_>>(),
            "clients": shared.clients.iter().map(|c| c.name.clone()).collect::<Vec<_>>(),
        }),
    );
    let probes = backends::spawn_probes(&shared);
    let (stop_tx, stop_rx) = watch::channel(false);
    let sh = shared.clone();
    let main = tokio::spawn(accept_loop(sh, listener, stop_rx, drain, probes));
    Ok(Server {
        addr,
        shared,
        stop_tx,
        main,
    })
}

async fn stopped(rx: &mut watch::Receiver<bool>) {
    let _ = rx.wait_for(|s| *s).await;
}

async fn accept_loop(
    shared: Arc<Shared>,
    listener: TcpListener,
    mut stop_rx: watch::Receiver<bool>,
    drain: Duration,
    probes: Vec<JoinHandle<()>>,
) {
    let mut conns: JoinSet<()> = JoinSet::new();
    let conn_rx = stop_rx.clone();
    loop {
        tokio::select! {
            _ = stopped(&mut stop_rx) => break,
            acc = listener.accept() => match acc {
                Ok((sock, _)) => {
                    let _ = sock.set_nodelay(true);
                    conns.spawn(serve_conn(shared.clone(), sock, conn_rx.clone()));
                }
                Err(_) => tokio::time::sleep(Duration::from_millis(50)).await,
            },
            Some(_) = conns.join_next(), if !conns.is_empty() => {}
        }
    }
    // Drain: stop accepting, refuse what is queued, let running requests finish.
    drop(listener);
    shared
        .log
        .event("drain_start", json!({"drainSeconds": drain.as_secs_f64()}));
    shared.begin_drain();
    let finished =
        tokio::time::timeout(drain, async { while conns.join_next().await.is_some() {} }).await;
    if finished.is_err() {
        shared
            .log
            .event("drain_timeout", json!({"running": shared.running()}));
        conns.abort_all();
    }
    for p in probes {
        p.abort();
    }
    shared.log.event("drain_done", json!({}));
}

async fn serve_conn(
    shared: Arc<Shared>,
    sock: tokio::net::TcpStream,
    mut stop_rx: watch::Receiver<bool>,
) {
    let io = TokioIo::new(sock);
    let svc = hyper::service::service_fn(move |req| handlers::handle(shared.clone(), req));
    // No timer is configured, so hyper applies no header-read or keep-alive timeout of its own.
    let conn = http1::Builder::new().serve_connection(io, svc);
    tokio::pin!(conn);
    tokio::select! {
        _ = &mut conn => return,
        _ = stopped(&mut stop_rx) => {}
    }
    conn.as_mut().graceful_shutdown();
    let _ = conn.await;
}

impl Server {
    /// Stop accepting, answer queued requests 503, wait up to `drainSeconds` for running ones.
    pub async fn shutdown(self) {
        let _ = self.stop_tx.send(true);
        let _ = self.main.await;
    }
}
