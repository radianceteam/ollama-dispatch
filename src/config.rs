//! Load and validate the configuration and the clients file. Everything is checked at start so
//! that a mistake is reported with a clear message instead of surfacing at the first request.

use serde::Deserialize;
use std::collections::{BTreeMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    Interactive,
    Batch,
}

impl Class {
    pub fn idx(self) -> usize {
        match self {
            Class::Interactive => 0,
            Class::Batch => 1,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Class::Interactive => "interactive",
            Class::Batch => "batch",
        }
    }
    pub fn parse(s: &str) -> Option<Class> {
        match s {
            "interactive" => Some(Class::Interactive),
            "batch" => Some(Class::Batch),
            _ => None,
        }
    }
    pub const ALL: [Class; 2] = [Class::Interactive, Class::Batch];
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct CharsPerToken {
    pub cyrillic: f64,
    pub other: f64,
}

impl Default for CharsPerToken {
    fn default() -> Self {
        CharsPerToken {
            cyrillic: 2.9,
            other: 4.0,
        }
    }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Deadlines {
    pub interactive: f64,
    pub batch: f64,
}

impl Default for Deadlines {
    fn default() -> Self {
        Deadlines {
            interactive: 120.0,
            batch: 900.0,
        }
    }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct ModelCfg {
    pub context: u64,
    #[serde(default)]
    pub embed: bool,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PreemptCfg {
    #[serde(default)]
    pub docker_label: Option<String>,
    #[serde(default = "d_docker_socket")]
    pub docker_socket: String,
    #[serde(default = "d_docker_signal")]
    pub docker_signal: String,
    #[serde(default)]
    pub http_hook: Option<String>,
    #[serde(default)]
    pub http_hook_token_env: Option<String>,
    #[serde(default = "d_preempt_timeout")]
    pub timeout_seconds: f64,
    #[serde(default = "d_settle_millis")]
    pub settle_millis: u64,
    /// Resolved from `httpHookTokenEnv` at load time; never serialised or logged.
    #[serde(skip)]
    pub http_hook_token: Option<String>,
}

fn d_docker_socket() -> String {
    "/var/run/docker.sock".into()
}
fn d_docker_signal() -> String {
    "SIGKILL".into()
}
fn d_preempt_timeout() -> f64 {
    10.0
}
fn d_settle_millis() -> u64 {
    300
}

#[derive(Deserialize, Clone, Debug, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GpuGroupCfg {
    #[serde(default)]
    pub preempt: Option<PreemptCfg>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct BackendCfg {
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub token_env: Option<String>,
    #[serde(default = "d_max_in_flight")]
    pub max_in_flight: usize,
    #[serde(default = "d_reserve")]
    pub reserve_interactive: usize,
    #[serde(default = "d_embed_max")]
    pub embed_max_in_flight: usize,
    #[serde(default)]
    pub gpu_group: Option<String>,
    #[serde(default)]
    pub gpu_priority: i32,
    #[serde(default)]
    pub unload_on_yield: bool,
    pub models: BTreeMap<String, ModelCfg>,
    /// Resolved from `tokenEnv` at load time; never serialised or logged.
    #[serde(skip)]
    pub token: Option<String>,
}

fn d_max_in_flight() -> usize {
    4
}
fn d_reserve() -> usize {
    1
}
fn d_embed_max() -> usize {
    2
}

#[derive(Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Config {
    #[serde(default = "d_listen")]
    pub listen: u16,
    #[serde(default = "d_keep_alive")]
    pub keep_alive: String,
    #[serde(default = "d_max_body")]
    pub max_body_bytes: usize,
    #[serde(default = "d_long_tokens")]
    pub long_prompt_tokens: u64,
    #[serde(default = "d_aging")]
    pub long_aging_seconds: f64,
    #[serde(default)]
    pub chars_per_token: CharsPerToken,
    #[serde(default = "d_num_predict")]
    pub default_num_predict: u64,
    /// Safety margin (a fraction) added to the token estimate by the context guard.
    #[serde(default = "d_guard_margin")]
    pub guard_margin: f64,
    #[serde(default)]
    pub deadline_seconds: Deadlines,
    #[serde(default = "d_upstream_max")]
    pub upstream_max_seconds: f64,
    #[serde(default = "d_drain")]
    pub drain_seconds: f64,
    #[serde(default = "d_probe")]
    pub probe_seconds: f64,
    #[serde(default)]
    pub gpu_groups: BTreeMap<String, GpuGroupCfg>,
    pub backends: Vec<BackendCfg>,
}

fn d_listen() -> u16 {
    8080
}
fn d_keep_alive() -> String {
    "2h".into()
}
fn d_max_body() -> usize {
    16 * 1024 * 1024
}
fn d_long_tokens() -> u64 {
    4000
}
fn d_aging() -> f64 {
    45.0
}
fn d_guard_margin() -> f64 {
    0.10
}
fn d_num_predict() -> u64 {
    2048
}
fn d_upstream_max() -> f64 {
    900.0
}
fn d_drain() -> f64 {
    280.0
}
fn d_probe() -> f64 {
    10.0
}

/// A model name without a tag means `:latest`.
pub fn normalize_model(name: &str) -> String {
    let name = name.trim();
    let last = name.rsplit('/').next().unwrap_or(name);
    if last.contains(':') {
        name.to_string()
    } else {
        format!("{name}:latest")
    }
}

impl Config {
    pub fn load(path: &str) -> Result<Config, String> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read config file {path}: {e}"))?;
        Config::from_json(&text).map_err(|e| format!("config file {path}: {e}"))
    }

    pub fn from_json(text: &str) -> Result<Config, String> {
        let mut cfg: Config =
            serde_json::from_str(text).map_err(|e| format!("invalid JSON: {e}"))?;
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&mut self) -> Result<(), String> {
        if self.keep_alive.trim().is_empty() {
            return Err("keepAlive must not be empty (for example \"2h\")".into());
        }
        if self.max_body_bytes == 0 {
            return Err("maxBodyBytes must be above 0".into());
        }
        if self.long_prompt_tokens == 0 {
            return Err("longPromptTokens must be above 0".into());
        }
        if self.default_num_predict == 0 {
            return Err("defaultNumPredict must be above 0".into());
        }
        if !self.guard_margin.is_finite() || !(0.0..=1.0).contains(&self.guard_margin) {
            return Err("guardMargin must be a fraction from 0 to 1 (for example 0.10)".into());
        }
        for (what, v) in [
            ("longAgingSeconds", self.long_aging_seconds),
            (
                "deadlineSeconds.interactive",
                self.deadline_seconds.interactive,
            ),
            ("deadlineSeconds.batch", self.deadline_seconds.batch),
            ("upstreamMaxSeconds", self.upstream_max_seconds),
            ("drainSeconds", self.drain_seconds),
            ("probeSeconds", self.probe_seconds),
            ("charsPerToken.cyrillic", self.chars_per_token.cyrillic),
            ("charsPerToken.other", self.chars_per_token.other),
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{what} must be a number above 0"));
            }
        }
        if self.backends.is_empty() {
            return Err("backends must list at least one backend".into());
        }
        for (gname, gcfg) in &mut self.gpu_groups {
            if gname.trim().is_empty() {
                return Err("gpuGroups keys must not be empty".into());
            }
            if let Some(p) = &mut gcfg.preempt {
                if p.docker_label
                    .as_deref()
                    .map(str::trim)
                    .unwrap_or("")
                    .is_empty()
                    && p.http_hook
                        .as_deref()
                        .map(str::trim)
                        .unwrap_or("")
                        .is_empty()
                {
                    return Err(format!(
                        "gpuGroup {gname}: preempt requires dockerLabel and/or httpHook"
                    ));
                }
                if !p.timeout_seconds.is_finite() || p.timeout_seconds <= 0.0 {
                    return Err(format!(
                        "gpuGroup {gname}: preempt.timeoutSeconds must be a number above 0"
                    ));
                }
                if p.docker_label.is_some() {
                    if p.docker_socket.trim().is_empty() {
                        return Err(format!(
                            "gpuGroup {gname}: preempt.dockerSocket must not be empty"
                        ));
                    }
                    if p.docker_signal.trim().is_empty() {
                        return Err(format!(
                            "gpuGroup {gname}: preempt.dockerSignal must not be empty"
                        ));
                    }
                }
                if let Some(hook) = &p.http_hook {
                    let uri: hyper::Uri = hook
                        .parse()
                        .map_err(|e| format!("gpuGroup {gname}: invalid preempt.httpHook: {e}"))?;
                    match uri.scheme_str() {
                        Some("http") | Some("https") => {}
                        _ => {
                            return Err(format!(
                                "gpuGroup {gname}: preempt.httpHook must start with http:// or https://"
                            ))
                        }
                    }
                    if uri.host().is_none() {
                        return Err(format!("gpuGroup {gname}: preempt.httpHook has no host"));
                    }
                }
                if let Some(env) = &p.http_hook_token_env {
                    match std::env::var(env) {
                        Ok(v) if !v.is_empty() => p.http_hook_token = Some(v),
                        _ => {
                            return Err(format!(
                                "gpuGroup {gname}: httpHookTokenEnv names {env}, but that environment variable is not set"
                            ))
                        }
                    }
                }
            }
        }
        let mut names = HashSet::new();
        for b in &mut self.backends {
            if b.name.trim().is_empty() {
                return Err("every backend needs a name".into());
            }
            if !names.insert(b.name.clone()) {
                return Err(format!("backend name \"{}\" is used twice", b.name));
            }
            let uri: hyper::Uri = b
                .url
                .parse()
                .map_err(|e| format!("backend {}: invalid url: {e}", b.name))?;
            match uri.scheme_str() {
                Some("http") | Some("https") => {}
                _ => {
                    return Err(format!(
                        "backend {}: url must start with http:// or https://",
                        b.name
                    ))
                }
            }
            if uri.host().is_none() {
                return Err(format!("backend {}: url has no host", b.name));
            }
            if b.max_in_flight == 0 {
                return Err(format!(
                    "backend {}: maxInFlight must be at least 1",
                    b.name
                ));
            }
            if b.reserve_interactive >= b.max_in_flight {
                return Err(format!(
                    "backend {}: reserveInteractive ({}) must be below maxInFlight ({}), or batch requests could never run",
                    b.name, b.reserve_interactive, b.max_in_flight
                ));
            }
            if b.embed_max_in_flight == 0 {
                return Err(format!(
                    "backend {}: embedMaxInFlight must be at least 1",
                    b.name
                ));
            }
            if b.models.is_empty() {
                return Err(format!(
                    "backend {}: models must pin at least one model",
                    b.name
                ));
            }
            let mut models = BTreeMap::new();
            for (m, mc) in std::mem::take(&mut b.models) {
                if m.trim().is_empty() {
                    return Err(format!("backend {}: empty model name", b.name));
                }
                if mc.context == 0 {
                    return Err(format!(
                        "backend {}: model {m}: context must be above 0",
                        b.name
                    ));
                }
                if models.insert(normalize_model(&m), mc).is_some() {
                    return Err(format!("backend {}: model {m} is pinned twice", b.name));
                }
            }
            b.models = models;
            if let Some(g) = &b.gpu_group {
                if !self.gpu_groups.contains_key(g) {
                    return Err(format!(
                        "backend {}: gpuGroup \"{g}\" is not defined in gpuGroups",
                        b.name
                    ));
                }
            }
            if let Some(env) = &b.token_env {
                match std::env::var(env) {
                    Ok(v) if !v.is_empty() => b.token = Some(v),
                    _ => {
                        return Err(format!(
                            "backend {}: tokenEnv names {env}, but that environment variable is not set",
                            b.name
                        ))
                    }
                }
            }
        }
        Ok(())
    }

    /// Every pinned model with the smallest context among the backends that pin it.
    pub fn pinned_models(&self) -> BTreeMap<String, ModelCfg> {
        let mut out: BTreeMap<String, ModelCfg> = BTreeMap::new();
        for b in &self.backends {
            for (m, mc) in &b.models {
                out.entry(m.clone())
                    .and_modify(|e| {
                        e.context = e.context.min(mc.context);
                        e.embed = e.embed && mc.embed;
                    })
                    .or_insert_with(|| mc.clone());
            }
        }
        out
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ClientsFile {
    clients: Vec<RawClient>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct RawClient {
    name: String,
    key_sha256: String,
    classes: Vec<String>,
    default_class: String,
    #[serde(default = "d_max_queued")]
    max_queued: usize,
}

fn d_max_queued() -> usize {
    50
}

#[derive(Clone, Debug)]
pub struct Client {
    pub name: String,
    pub key_hash: [u8; 32],
    pub classes: Vec<Class>,
    pub default_class: Class,
    pub max_queued: usize,
}

impl Client {
    pub fn allows(&self, c: Class) -> bool {
        self.classes.contains(&c)
    }
}

pub fn parse_hex32(s: &str) -> Option<[u8; 32]> {
    let s = s.trim();
    if s.len() != 64 || !s.is_ascii() {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

pub fn load_clients(path: &str) -> Result<Vec<Client>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read clients file {path}: {e}"))?;
    parse_clients(&text).map_err(|e| format!("clients file {path}: {e}"))
}

pub fn parse_clients(text: &str) -> Result<Vec<Client>, String> {
    let f: ClientsFile = serde_json::from_str(text).map_err(|e| format!("invalid JSON: {e}"))?;
    if f.clients.is_empty() {
        return Err("clients must list at least one client".into());
    }
    let mut names = HashSet::new();
    let mut hashes = HashSet::new();
    let mut out = Vec::new();
    for c in f.clients {
        if c.name.trim().is_empty() {
            return Err("every client needs a name".into());
        }
        if !names.insert(c.name.clone()) {
            return Err(format!("client name \"{}\" is used twice", c.name));
        }
        let key_hash = parse_hex32(&c.key_sha256).ok_or_else(|| {
            format!(
                "client {}: keySha256 must be 64 hex characters (the sha256 of the key, not the key; see `ollama-dispatch new-key`)",
                c.name
            )
        })?;
        if !hashes.insert(key_hash) {
            return Err(format!(
                "client {}: its key hash is used by another client",
                c.name
            ));
        }
        if c.classes.is_empty() {
            return Err(format!("client {}: classes must not be empty", c.name));
        }
        let mut classes = Vec::new();
        for s in &c.classes {
            let cl = Class::parse(s).ok_or_else(|| {
                format!(
                    "client {}: unknown class \"{s}\" (use interactive or batch)",
                    c.name
                )
            })?;
            if !classes.contains(&cl) {
                classes.push(cl);
            }
        }
        let default_class = Class::parse(&c.default_class).ok_or_else(|| {
            format!(
                "client {}: unknown defaultClass \"{}\"",
                c.name, c.default_class
            )
        })?;
        if !classes.contains(&default_class) {
            return Err(format!(
                "client {}: defaultClass must be one of its classes",
                c.name
            ));
        }
        if c.max_queued == 0 {
            return Err(format!("client {}: maxQueued must be at least 1", c.name));
        }
        out.push(Client {
            name: c.name,
            key_hash,
            classes,
            default_class,
            max_queued: c.max_queued,
        });
    }
    Ok(out)
}
