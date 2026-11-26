use ollama_dispatch::auth::sha256_hex;
use ollama_dispatch::config::{load_clients, Config};
use ollama_dispatch::log::Log;
use std::io::Read;

const USAGE: &str = "ollama-dispatch: a dispatcher in front of Ollama

Usage:
  ollama-dispatch serve [--config <path>] [--clients <path>]
      Paths also come from the env CONFIG_PATH and CLIENTS_PATH
      (defaults /etc/ollama-dispatch/config.json and /etc/ollama-dispatch/clients.json).
  ollama-dispatch new-key <client>
      Print a new random key and the clients.json entry holding its sha256.
  ollama-dispatch hash-key
      Read a key on stdin and print its sha256.";

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn random_key() -> Result<String, String> {
    let mut f = std::fs::File::open("/dev/urandom")
        .map_err(|e| format!("cannot open /dev/urandom: {e}"))?;
    let mut b = [0u8; 32];
    f.read_exact(&mut b)
        .map_err(|e| format!("cannot read /dev/urandom: {e}"))?;
    let mut s = String::from("odk_");
    for x in b {
        s.push_str(&format!("{x:02x}"));
    }
    Ok(s)
}

fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}");
    std::process::exit(1);
}

/// Writes CLI output without panicking when stdout is closed early (`... | head -1`).
fn print_quietly(s: &str) {
    use std::io::Write;
    let _ = std::io::stdout().lock().write_all(s.as_bytes());
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("serve") => serve(&args[1..]).await,
        Some("new-key") => {
            let Some(name) = args.get(1) else {
                fail("new-key needs a client name")
            };
            let key = random_key().unwrap_or_else(|e| fail(&e));
            let entry = serde_json::json!({
                "name": name,
                "keySha256": sha256_hex(key.as_bytes()),
                "classes": ["interactive", "batch"],
                "defaultClass": "batch",
                "maxQueued": 50,
            });
            print_quietly(&format!(
                "Key (give it to the client, it is not stored anywhere):\n{key}\n\n\
                 Entry for clients.json (adjust classes and limits):\n{}\n",
                serde_json::to_string_pretty(&entry).unwrap_or_default()
            ));
        }
        Some("hash-key") => {
            let mut s = String::new();
            if std::io::stdin().read_to_string(&mut s).is_err() {
                fail("cannot read stdin");
            }
            print_quietly(&format!("{}\n", sha256_hex(s.trim().as_bytes())));
        }
        _ => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    }
}

async fn serve(args: &[String]) {
    let cfg_path = flag(args, "--config")
        .or_else(|| std::env::var("CONFIG_PATH").ok())
        .unwrap_or_else(|| "/etc/ollama-dispatch/config.json".into());
    let clients_path = flag(args, "--clients")
        .or_else(|| std::env::var("CLIENTS_PATH").ok())
        .unwrap_or_else(|| "/etc/ollama-dispatch/clients.json".into());
    let cfg = Config::load(&cfg_path).unwrap_or_else(|e| fail(&e));
    let clients = load_clients(&clients_path).unwrap_or_else(|e| fail(&e));
    let server = ollama_dispatch::start(cfg, clients, Log::stdout(), None)
        .await
        .unwrap_or_else(|e| fail(&e));

    let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .unwrap_or_else(|e| fail(&format!("cannot install the SIGTERM handler: {e}")));
    tokio::select! {
        _ = term.recv() => {}
        _ = tokio::signal::ctrl_c() => {}
    }
    server.shutdown().await;
}
